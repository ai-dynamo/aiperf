// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Shared command slot, retained observers, phase admission and private evidence.

mod adapter;
pub(super) mod admission;
mod archive;
mod compose_images;
pub use adapter::TaskCommandAdapterProcess;
mod deadlines;
mod native_restore;
mod windows;
pub use windows::TaskWindowOwner;
mod io;
mod protocol;
pub use protocol::PreparedExternalDriverCommand;
mod session;
pub use session::TaskCommandSession;
mod spool;
pub use spool::CommandOutputSpool;
pub(super) mod transfer;

use std::{
    cell::{Cell, RefCell},
    collections::BTreeMap,
    rc::Rc,
    time::Duration,
};

use crate::execution::contracts::RetainedOutputStream;
use crate::model::wire::task::protocol::{CommandPurpose, CommandRequest, InstallRequest};
use crate::model::wire::task::runtime::{
    CommandObservation, CommandState, OwnedTaskIdentity, SettlementCause, TargetObservation,
    TaskCommand, TaskCommandContext, TaskPathProtections, TaskRole, TaskRuntimeError,
};
use aiperf_core::clock::Clock;
use aiperf_core::clock::ClockDeadline;
use aiperf_core::clock::timeout;
use aiperf_core::model::agent::spec::MAX_PARALLEL_TOOL_CALLS;
use tokio::sync::{Notify, mpsc};

use super::{
    LocalBoxFuture, LocalReader, PreparedTaskOpen, TaskContextRequest, TaskMechanism,
    lifecycle::nanos,
};
use crate::execution::Deadline;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    HarnessReady,
    AgentActive,
    Quiescing,
    AgentClosed,
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Slot {
    Starting,
    Running,
    Settling,
    Terminal,
    NotStarted,
    Uncertain,
}

pub(super) struct TaskLife {
    pub is_closed: Cell<bool>,
    pub changed: Notify,
    pub custody_is_faulted: Option<Rc<Cell<bool>>>,
    private_roots: RefCell<Vec<Rc<transfer::PrivateRootControl>>>,
    private_transfers: Cell<usize>,
    private_preparation_failed: Cell<bool>,
    private_changed: Notify,
}
impl TaskLife {
    pub fn new() -> Self {
        Self {
            is_closed: Cell::new(false),
            changed: Notify::new(),
            custody_is_faulted: None,
            private_roots: RefCell::new(Vec::new()),
            private_transfers: Cell::new(0),
            private_preparation_failed: Cell::new(false),
            private_changed: Notify::new(),
        }
    }
}

pub(in crate::execution::task_runtime) struct TaskResourceState {
    mechanism: Rc<dyn TaskMechanism>,
    /// Original qualified preparation stays with every live runtime/window.
    _preparation: Rc<dyn std::any::Any>,
    /// Retained exact identity. Restart-following re-binds adopt the
    /// mechanism's re-observed identity through this cell: same container
    /// generation under a moved start generation, or a proven recreate
    /// re-resolution. The cell is shared with the environment guard so a
    /// followed recreate keeps the close/cleanup path on the live generation.
    identity: Rc<RefCell<OwnedTaskIdentity>>,
    role: TaskRole,
    clock: Rc<dyn Clock>,
    reaper: Rc<aiperf_workloads::agent::api::environment::EnvironmentReaper>,
    life: Rc<TaskLife>,
    /// Live custody recording shared with the factory's open path; followed
    /// restart transitions observed by `verify_identity` are committed here.
    recording: Option<super::lifecycle::ResourceRecording>,
    /// Retained command records, oldest first. Agent tool calls may run
    /// concurrently up to [`MAX_PARALLEL_TOOL_CALLS`], so this is a bounded
    /// pool rather than one slot: a settled record stays retained for polling
    /// until a new command needs its place.
    current: RefCell<Vec<Rc<CommandRecord>>>,
    /// Monotonic start-generation epoch: bumped each time the identity gate
    /// adopts a followed restart transition. A command record carries the
    /// epoch its helper attached at, so a transition proves dead only the
    /// lineages attached before it — never one that attaches afterward.
    restart_epoch: Cell<u64>,
    /// Monotonic per-resource label counter. The model-visible command label
    /// must be deterministic and must not expose the start-frame nonce, so it
    /// is this counter rather than the command's wire identity.
    label_seq: Cell<u64>,
    /// Settled AGENT results the pool had to drop because nothing delivered
    /// could be evicted. A Harness probe's eviction is not counted: the model
    /// never owned its result, and counting it would report a loss that did not
    /// happen. The poll reports the count, on both its populated and its
    /// empty-poll path, so a real loss is never silent. Reset when a window
    /// advances, so a successor step does not inherit it.
    dropped_owed: Cell<u64>,
    transfer: Cell<bool>,
    bootstrap: RefCell<Option<Rc<TaskRuntime>>>,
}

struct RuntimeState {
    context: Option<TaskCommandContext>,
    // Raw public inputs preserve HOME provenance when phase users are resolved.
    context_request: Option<TaskContextRequest>,
    agent_secret_environment:
        std::collections::BTreeMap<String, aiperf_workloads::agent::api::environment::SecretValue>,
    // Provider/control credentials are withheld even from live observations.
    redactions: aiperf_core::model::exchange::redact::SecretValues,
    resource: Rc<TaskResourceState>,
    agent_environment:
        RefCell<BTreeMap<String, aiperf_workloads::agent::api::environment::SecretValue>>,
    verifier_environment:
        RefCell<BTreeMap<String, aiperf_workloads::agent::api::environment::SecretValue>>,
    readiness_environment:
        RefCell<Option<BTreeMap<String, aiperf_workloads::agent::api::environment::SecretValue>>>,
    // Task provenance never joins the provider/client credential authority.
    diagnostic_redactions: RefCell<aiperf_core::model::exchange::redact::SecretValues>,
    agent_capture_redactions: RefCell<Option<aiperf_core::model::exchange::redact::SecretValues>>,
    persistence_secrets: RefCell<Option<aiperf_core::model::exchange::redact::PersistenceSecrets>>,
    phase: Cell<Phase>,
    is_activated: Cell<bool>,
    budget: RefCell<Option<ClockDeadline>>,
    is_retired: Cell<bool>,
    // Propagated only by the original TaskWindowOwner after genuine quiescence.
    // Neither an authored step ordinal nor a serialized identity creates lineage.
    lineage: Rc<()>,
    window_sequence: u64,
}

impl TaskResourceState {
    /// Journal and adopt a mechanism-reported restart transition (shared by
    /// every command/transfer identity gate so no inspection consumes the
    /// evidence silently). The identity must already match the retained pin.
    /// A followed restart proves dead only a lineage whose helper attached
    /// before the transition — the restart kills the container's processes.
    /// A record that has not yet attached (or attached at the post-transition
    /// generation) is never marked: a restart observed before attachment
    /// cannot prove the subsequently launched lineage dead.
    pub(super) fn adopt_observed_transition(
        &self,
        retained: &OwnedTaskIdentity,
        observed: &TargetObservation,
    ) -> Result<(), TaskRuntimeError> {
        let epoch = self.restart_epoch.get() + 1;
        match (&observed.restart, &observed.recreate) {
            (None, None) => {
                if observed.identity != *retained {
                    // A changed generation without re-resolution evidence
                    // never binds.
                    return Err(TaskRuntimeError::Identity);
                }
                return Ok(());
            }
            (Some(_), Some(_)) => return Err(TaskRuntimeError::Identity),
            (Some(transition), None) => {
                // A restart never moves the identity; a claimed restart over
                // a moved generation is foreign.
                if observed.identity != *retained {
                    return Err(TaskRuntimeError::Identity);
                }
                if let Some(recording) = &self.recording {
                    recording.restarted(&observed.identity, transition, self.clock.now_ns())?;
                }
            }
            (None, Some(transition)) => {
                // A recreate must chain from the retained pin exactly;
                // anything else is a foreign generation and fails closed.
                if transition.previous_identity != *retained {
                    return Err(TaskRuntimeError::Identity);
                }
                if let Some(recording) = &self.recording {
                    recording.recreated(transition, &observed.identity, self.clock.now_ns())?;
                }
            }
        }
        *self.identity.borrow_mut() = observed.identity.clone();
        // Every retained record is judged on its own attachment: a transition
        // kills the processes of the generation a given helper attached into,
        // so one record's attachment never decides another's lineage.
        for current in self.current.borrow().iter() {
            let attached_key = current.attached_generation.borrow().clone();
            // A restart kills the attached container's processes; a retired
            // recreate kills the previous generation's processes. A followed
            // but still-running replacement never releases lineage fences.
            let kills = match &observed.recreate {
                Some(transition) => {
                    transition.previous_generation_retired
                        && attached_key.as_ref().is_some_and(|key| {
                            *key == (
                                transition.previous_identity.generation.clone(),
                                transition.previous_identity.container_generation.clone(),
                            )
                        })
                }
                None => attached_key.as_ref().is_some_and(|key| {
                    *key == (
                        retained.generation.clone(),
                        retained.container_generation.clone(),
                    )
                }),
            };
            if kills
                && current
                    .attached_epoch
                    .get()
                    .is_some_and(|attached| attached < epoch)
            {
                // The proven transition (restart or retired recreate) kills
                // every process of the generation this command's helper
                // attached into.
                current.lineage_dead.set(true);
            }
        }
        // Only lineage-killing transitions advance the epoch.
        if observed.restart.is_some()
            || observed
                .recreate
                .as_ref()
                .is_some_and(|transition| transition.previous_generation_retired)
        {
            self.restart_epoch.set(epoch);
        }
        Ok(())
    }
}

impl RuntimeState {
    fn new(
        resource: Rc<TaskResourceState>,
        context: Option<TaskCommandContext>,
        context_request: Option<TaskContextRequest>,
        agent_secret_environment: std::collections::BTreeMap<
            String,
            aiperf_workloads::agent::api::environment::SecretValue,
        >,
        redactions: aiperf_core::model::exchange::redact::SecretValues,
    ) -> Self {
        Self {
            context,
            context_request,
            agent_secret_environment,
            redactions,
            resource,
            agent_environment: RefCell::new(BTreeMap::new()),
            verifier_environment: RefCell::new(BTreeMap::new()),
            readiness_environment: RefCell::new(None),
            diagnostic_redactions: RefCell::new(Default::default()),
            agent_capture_redactions: RefCell::new(None),
            persistence_secrets: RefCell::new(None),
            phase: Cell::new(Phase::HarnessReady),
            is_activated: Cell::new(false),
            budget: RefCell::new(None),
            is_retired: Cell::new(false),
            lineage: Rc::new(()),
            window_sequence: 0,
        }
    }
}

/// Concrete worker-local task operations, never a provider implementation trait.
pub struct TaskRuntime {
    state: Rc<RuntimeState>,
}

impl TaskRuntime {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        mechanism: Rc<dyn TaskMechanism>,
        prepared: PreparedTaskOpen,
        ready: TargetObservation,
        context_request: Option<TaskContextRequest>,
        clock: Rc<dyn Clock>,
        reaper: Rc<aiperf_workloads::agent::api::environment::EnvironmentReaper>,
        life: Rc<TaskLife>,
        recording: Option<super::lifecycle::ResourceRecording>,
        identity: Rc<RefCell<OwnedTaskIdentity>>,
    ) -> Self {
        Self {
            state: Rc::new(RuntimeState::new(
                Rc::new(TaskResourceState {
                    mechanism,
                    _preparation: prepared.provider,
                    identity,
                    role: prepared.role,
                    clock,
                    reaper,
                    life,
                    recording,
                    current: RefCell::new(Vec::new()),
                    restart_epoch: Cell::new(0),
                    label_seq: Cell::new(0),
                    dropped_owed: Cell::new(0),
                    transfer: Cell::new(false),
                    bootstrap: RefCell::new(None),
                }),
                ready.context,
                context_request,
                prepared.inputs.agent_secret_environment,
                aiperf_core::model::exchange::redact::SecretValues::new(
                    prepared
                        .inputs
                        .control_redactions
                        .iter()
                        .map(|value| value.exposed().to_owned()),
                ),
            )),
        }
    }

    /// Retained outer bootstrap authority, sharing this task's exact close owner.
    /// Available only to trusted lifecycle work, never the model tool catalog.
    pub fn bootstrap(&self) -> Option<Rc<TaskRuntime>> {
        if self.state.is_retired.get() {
            return None;
        }
        self.state.resource.bootstrap.borrow().clone()
    }

    pub(super) fn retain_bootstrap(&self, bootstrap: Rc<TaskRuntime>) {
        *self.state.resource.bootstrap.borrow_mut() = Some(bootstrap);
    }

    /// Shared resource state, for the task_runtime test suites driving
    /// transfer helpers directly.
    #[cfg(test)]
    pub(in crate::execution::task_runtime) fn resource_state(&self) -> &Rc<TaskResourceState> {
        &self.state.resource
    }

    /// Backend-owned readiness timeout behavior; never inferred from labels.
    pub fn healthcheck_timeout_disposition(&self) -> super::HealthcheckTimeoutDisposition {
        self.state
            .resource
            .mechanism
            .healthcheck_timeout_disposition()
    }

    /// Exact resource incarnation admitted at readiness, as currently
    /// retained: a followed same-generation restart re-binds this value to
    /// the mechanism's re-observed identity. Returns a snapshot.
    pub fn identity(&self) -> OwnedTaskIdentity {
        self.state.resource.identity.borrow().clone()
    }

    /// Whether the mechanism that stamped this task's backend identity admits
    /// keyed capture. Read from the retained mechanism, never inferred from a
    /// backend string, and never an authorization by itself.
    pub fn admits_keyed_capture(&self) -> bool {
        self.state.resource.mechanism.admits_keyed_capture()
    }

    /// This task's exact provider-reserved command-authority paths and
    /// task-owned writable mount targets, derived by the retained mechanism
    /// from the readiness-admitted identity. Ungated like [`Self::identity`]:
    /// the mechanism's own retained-preparation identity proof is the
    /// authority, and an unprovable mapping is its explicit error.
    pub fn path_protections(&self) -> Result<TaskPathProtections, TaskRuntimeError> {
        self.state
            .resource
            .mechanism
            .path_protections(&self.state.resource.identity.borrow())
    }

    /// Provider-resolved authored context. Absence is refusal, never implicit root.
    pub fn command_context(&self) -> Result<&TaskCommandContext, TaskRuntimeError> {
        self.ensure_open()?;
        self.state
            .context
            .as_ref()
            .ok_or(TaskRuntimeError::Admission)
    }

    /// Lower literal argv using the immutable provider-resolved authored context.
    pub fn command(
        &self,
        purpose: CommandPurpose,
        argv: Vec<String>,
    ) -> Result<TaskCommand, TaskRuntimeError> {
        let cx = self.command_context()?;
        Ok(TaskCommand {
            purpose,
            argv,
            cwd: cx.cwd.clone(),
            environment: cx.environment.clone(),
            uid: cx.uid,
            gid: cx.gid,
            groups: cx.groups.clone(),
            stdin: Vec::new(),
            lifetime: None,
        })
    }

    /// Activate Agent admission exactly once. None explicitly means unbounded.
    /// The phase clock may exclude suspension; authored command lifetimes and
    /// transport observations retain the runtime's real clock.
    pub fn activate_agent(&self, budget: Option<ClockDeadline>) -> Result<(), TaskRuntimeError> {
        self.ensure_open()?;
        if self.state.is_activated.get() {
            return Err(TaskRuntimeError::AlreadyActivated);
        }
        if self.state.resource.role != TaskRole::Agent
            || self.state.phase.get() != Phase::HarnessReady
        {
            return Err(TaskRuntimeError::Phase);
        }
        if self.has_live_command() {
            return Err(TaskRuntimeError::Busy);
        }
        if budget.as_ref().is_some_and(|b| b.remaining_ns().is_none()) {
            return Err(TaskRuntimeError::Deadline);
        }
        self.state.is_activated.set(true);
        *self.state.budget.borrow_mut() = budget;
        self.state.phase.set(Phase::AgentActive);
        Ok(())
    }

    /// The original activated Agent allowance, retaining its clock/start and
    /// absence for untimed runs. Reading it never activates or restarts a window.
    pub fn agent_allowance(&self) -> Result<Option<ClockDeadline>, TaskRuntimeError> {
        self.ensure_open()?;
        if self.state.phase.get() != Phase::AgentActive {
            return Err(TaskRuntimeError::Phase);
        }
        Ok(self.state.budget.borrow().clone())
    }

    /// Whether one retained record still owns admission: it has not reached a
    /// terminal or never-started slot, and a failed one has not had its lineage
    /// proven dead.
    fn is_live(record: &CommandRecord) -> bool {
        !matches!(record.slot.get(), Slot::Terminal | Slot::NotStarted)
            && !(record.error.get().is_some() && record.lineage_dead.get())
    }

    /// The retained records that still own admission, oldest first.
    fn live_records(&self) -> Vec<Rc<CommandRecord>> {
        self.state
            .resource
            .current
            .borrow()
            .iter()
            .filter(|record| Self::is_live(record))
            .cloned()
            .collect()
    }

    /// Whether any command or transfer still owns admission, including
    /// uncertainty. A command whose driver failed without proven settlement
    /// keeps its place fenced — an orphaned remote lineage must never overlap
    /// freeze/verify — until the identity gate proves the lineage dead through
    /// a followed restart transition (a container restart kills its processes).
    pub fn has_live_command(&self) -> bool {
        self.state.resource.transfer.get() || !self.live_records().is_empty()
    }

    /// How many retained commands still own admission.
    ///
    /// The dispatcher compares this against the session's
    /// `max_parallel_tool_calls` policy; the runtime's own capacity check below
    /// is only the ceiling that bounds retained output.
    pub fn live_command_count(&self) -> usize {
        self.live_records().len()
    }

    /// Whether the pool is below its ceiling and can retain one more command.
    ///
    /// This is the memory bound, not the session policy: the dispatcher refuses
    /// a new command once [`Self::live_command_count`] reaches the session's
    /// `max_parallel_tool_calls`, which is never above
    /// [`MAX_PARALLEL_TOOL_CALLS`].
    pub fn has_command_capacity(&self) -> bool {
        self.live_command_count() < MAX_PARALLEL_TOOL_CALLS
    }

    /// Re-prove the resource identity after a command failure. A followed
    /// restart transition proves the failed command's lineage died and
    /// releases its slot; anything else keeps the fence. No-op for a live or
    /// already-proven command.
    pub async fn reprove_failed_command(
        &self,
        admission: &Deadline,
    ) -> Result<(), TaskRuntimeError> {
        let fenced = self.state.resource.current.borrow().iter().any(|r| {
            r.error.get().is_some()
                && !r.lineage_dead.get()
                && !matches!(r.slot.get(), Slot::Terminal | Slot::NotStarted)
        });
        if fenced {
            let remaining = admission
                .remaining()
                .map_err(|_| TaskRuntimeError::Deadline)?;
            timeout(
                &self.state.resource.clock,
                nanos(remaining),
                io::verify_identity(&self.state),
            )
            .await
            .map_err(|_| TaskRuntimeError::Deadline)??;
        }
        Ok(())
    }

    /// The most recently started retained command, including abandoned starts
    /// and terminal output. This is not a second dispatcher registry and never
    /// replays Start.
    pub fn active_session(&self) -> Option<TaskCommandSession> {
        self.active_sessions().pop()
    }

    /// Every retained command, oldest first, including terminal output.
    ///
    /// The dispatchers' polls do NOT use this: they take
    /// [`Self::live_agent_sessions`] plus [`Self::undelivered_sessions`], so a
    /// settled result is delivered once and a Harness probe never surfaces.
    /// This is the unfiltered view, for callers that want every record.
    pub fn active_sessions(&self) -> Vec<TaskCommandSession> {
        if self.state.is_retired.get() {
            return Vec::new();
        }
        self.state
            .resource
            .current
            .borrow()
            .iter()
            .map(|record| TaskCommandSession {
                record: record.clone(),
                runtime: self.state.clone(),
            })
            .collect()
    }

    /// Mark one command's terminal result as shown to the model.
    ///
    /// A poll reports live records plus settled-but-undelivered ones, so a
    /// settled sibling is delivered exactly once and a later poll never
    /// re-reports it as current. Unknown ids are ignored: the record may have
    /// been evicted, and nothing is fabricated for it.
    pub fn mark_command_delivered(&self, command_id: &str) {
        for record in self.state.resource.current.borrow().iter() {
            if record.id == command_id {
                record.is_delivered.set(true);
            }
        }
    }

    /// Live agent commands, oldest first: the model's own to poll.
    ///
    /// A Harness probe shares the pool but is not the model's to see, so it is
    /// excluded here even while live.
    ///
    /// A record the model has already been shown is NOT excluded. Excluding it
    /// would contradict `live_command_count`, which keeps counting it toward
    /// admission: `bash` would be refused with "Use bash_poll to observe the
    /// running commands first" while `bash_poll` answered "There is no running
    /// command to poll" — a contradiction the model can see. Re-reporting a
    /// fenced command is the lesser cost.
    pub fn live_agent_sessions(&self) -> Vec<TaskCommandSession> {
        if self.state.is_retired.get() {
            return Vec::new();
        }
        self.state
            .resource
            .current
            .borrow()
            .iter()
            .filter(|record| record.purpose == CommandPurpose::Agent && Self::is_live(record))
            .map(|record| TaskCommandSession {
                record: record.clone(),
                runtime: self.state.clone(),
            })
            .collect()
    }

    /// Take the count of settled results the pool had to drop because nothing
    /// delivered could be evicted, resetting it.
    ///
    /// The poll reports it, so a result the model never saw is stated rather
    /// than silently lost.
    pub fn take_dropped_owed(&self) -> u64 {
        let count = self.state.resource.dropped_owed.get();
        self.state.resource.dropped_owed.set(0);
        count
    }

    /// Agent commands that have settled but whose terminal result the model has
    /// not yet been shown, oldest first.
    pub fn undelivered_sessions(&self) -> Vec<TaskCommandSession> {
        if self.state.is_retired.get() {
            return Vec::new();
        }
        self.state
            .resource
            .current
            .borrow()
            .iter()
            .filter(|record| {
                record.purpose == CommandPurpose::Agent
                    && !Self::is_live(record)
                    && !record.is_delivered.get()
            })
            .map(|record| TaskCommandSession {
                record: record.clone(),
                runtime: self.state.clone(),
            })
            .collect()
    }

    /// Register Starting before returning the future. Caller cancellation and
    /// admission timeout retain the same slot and original supervisor.
    pub fn start<'a>(
        &'a self,
        command: TaskCommand,
        admission: &'a Deadline,
    ) -> LocalBoxFuture<'a, Result<TaskCommandSession, TaskRuntimeError>> {
        self.start_registered(command, None, None, None, None, None, admission)
    }

    /// Stream trusted Harness stdin through the registered command supervisor.
    /// The reader survives canceled observations; successful observation requires
    /// complete input and wire EOF, not merely a successful remote process exit.
    pub fn start_harness_with_stdin<'a>(
        &'a self,
        command: TaskCommand,
        input: LocalReader,
        admission: &'a Deadline,
    ) -> LocalBoxFuture<'a, Result<TaskCommandSession, TaskRuntimeError>> {
        if command.purpose != CommandPurpose::Harness {
            return Box::pin(async { Err(TaskRuntimeError::Phase) });
        }
        if !command.stdin.is_empty() {
            return Box::pin(async { Err(TaskRuntimeError::Admission) });
        }
        self.start_registered(command, None, None, Some(input), None, None, admission)
    }

    /// Start a Verifier command under its retained native phase allowance.
    /// Authored command lifetime and transport admission remain independent.
    pub fn start_verifier<'a>(
        &'a self,
        command: TaskCommand,
        allowance: ClockDeadline,
        admission: &'a Deadline,
    ) -> LocalBoxFuture<'a, Result<TaskCommandSession, TaskRuntimeError>> {
        if command.purpose != CommandPurpose::Verifier {
            return Box::pin(async { Err(TaskRuntimeError::Phase) });
        }
        self.start_registered(command, None, Some(allowance), None, None, None, admission)
    }

    /// Install a payload and start its command under one indivisible slot.
    /// Command lifetime starts before staging, not after it.
    pub fn start_staged<'a>(
        &'a self,
        command: TaskCommand,
        request: InstallRequest,
        input: LocalReader,
        admission: &'a Deadline,
    ) -> LocalBoxFuture<'a, Result<TaskCommandSession, TaskRuntimeError>> {
        self.start_registered(
            command,
            Some((request, input)),
            None,
            None,
            None,
            None,
            admission,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn start_registered<'a>(
        &'a self,
        command: TaskCommand,
        staging: Option<(InstallRequest, LocalReader)>,
        allowance: Option<ClockDeadline>,
        stdin: Option<LocalReader>,
        raw_stdout: Option<RefCell<spool::RawStdout>>,
        root_binding: Option<Rc<transfer::RootCommandBinding>>,
        admission: &'a Deadline,
    ) -> LocalBoxFuture<'a, Result<TaskCommandSession, TaskRuntimeError>> {
        let registered = admission
            .remaining()
            .map_err(|_| TaskRuntimeError::NotStartedDeadline)
            .and_then(|_| {
                self.register(
                    command,
                    staging,
                    allowance,
                    raw_stdout,
                    stdin,
                    false,
                    root_binding,
                )
            });
        Box::pin(async move {
            let session = registered?;
            // Every failure from here on leaves a record this caller can never
            // receive a result for: the model is told the command failed, so no
            // later poll may re-report it as current, and its eventual eviction
            // must not be counted as a loss the model had. The record marked is
            // THIS one. Marking "the newest agent record" instead would pick a
            // different command whenever a concurrent registration landed after
            // this one, suppressing a sibling's terminal result without counting
            // it.
            let started = async {
                let remaining = admission
                    .remaining()
                    .map_err(|_| TaskRuntimeError::Deadline)?;
                timeout(
                    &self.state.resource.clock,
                    nanos(remaining),
                    session.await_started(),
                )
                .await
                .map_err(|_| TaskRuntimeError::Deadline)??;
                Ok(())
            };
            match started.await {
                Ok(()) => Ok(session),
                Err(error) => {
                    self.mark_command_delivered(session.command_id());
                    Err(error)
                }
            }
        })
    }

    /// Bind authored Agent values before activation without treating them as
    /// provider credentials. Harness and Verifier commands never inherit them.
    pub fn set_agent_environment(
        &self,
        environment: BTreeMap<String, aiperf_workloads::agent::api::environment::SecretValue>,
    ) -> Result<(), TaskRuntimeError> {
        self.ensure_open()?;
        if self.state.resource.role != TaskRole::Agent
            || self.state.phase.get() != Phase::HarnessReady
        {
            return Err(TaskRuntimeError::Phase);
        }
        if self.has_live_command() {
            return Err(TaskRuntimeError::Busy);
        }
        *self.state.agent_environment.borrow_mut() = environment;
        Ok(())
    }

    /// Snapshot actual original-window capture provenance for trusted persistence
    /// owners only. This adds no model/client credential or execution authority,
    /// infers nothing from environment names and performs no ambient lookup.
    pub fn capture_redactions(
        &self,
    ) -> Result<aiperf_core::model::exchange::redact::SecretValues, TaskRuntimeError> {
        self.ensure_open()?;
        if self.state.resource.role != TaskRole::Agent {
            return Err(TaskRuntimeError::Phase);
        }
        if let Some(values) = self.state.agent_capture_redactions.borrow().as_ref() {
            return Ok(values.clone());
        }
        let mut values = self
            .state
            .redactions
            .union(&self.state.diagnostic_redactions.borrow());
        if let Some(scope) = self.state.persistence_secrets.borrow().as_ref() {
            values = values.union(&scope.snapshot().map_err(|_| TaskRuntimeError::Admission)?);
        }
        Ok(values)
    }

    /// Retain known private task values for diagnostic copies only. The binding
    /// owner supplies provenance; ordinary public literals such as COUNT=1 do
    /// not become secrets merely because execution uses a private environment map.
    pub fn retain_diagnostic_redactions(
        &self,
        values: &[aiperf_workloads::agent::api::environment::SecretValue],
    ) -> Result<(), TaskRuntimeError> {
        self.retain_diagnostic_provenance(&aiperf_core::model::exchange::redact::SecretValues::new(
            values.iter().map(|value| value.exposed().to_owned()),
        ))
    }

    /// Retain a private persistence snapshot without delivering any environment
    /// values or adding provider/client authority (for fresh verification).
    pub fn retain_diagnostic_provenance(
        &self,
        values: &aiperf_core::model::exchange::redact::SecretValues,
    ) -> Result<(), TaskRuntimeError> {
        self.ensure_open()?;
        if self.has_live_command() {
            return Err(TaskRuntimeError::Busy);
        }
        if let Some(scope) = self.state.persistence_secrets.borrow().as_ref() {
            scope
                .extend(values)
                .map_err(|_| TaskRuntimeError::Admission)?;
        }
        let mut current = self.state.diagnostic_redactions.borrow_mut();
        *current = current.union(values);
        Ok(())
    }

    /// Bind the trial's writer-only provenance before Agent activation.
    /// This does not add any value to a model/client credential authority.
    pub fn bind_persistence_secrets(
        &self,
        secrets: aiperf_core::model::exchange::redact::PersistenceSecrets,
    ) -> Result<(), TaskRuntimeError> {
        self.ensure_open()?;
        if self.state.is_activated.get() || self.state.persistence_secrets.borrow().is_some() {
            return Err(TaskRuntimeError::Phase);
        }
        if self.has_live_command() {
            return Err(TaskRuntimeError::Busy);
        }
        secrets
            .extend(&self.state.diagnostic_redactions.borrow())
            .map_err(|_| TaskRuntimeError::Admission)?;
        *self.state.persistence_secrets.borrow_mut() = Some(secrets);
        Ok(())
    }

    /// Refuse semantic model output without its private-value persistence owner.
    pub fn admit_semantic_output(&self) -> Result<(), TaskRuntimeError> {
        self.ensure_open()?;
        if !self.state.diagnostic_redactions.borrow().is_empty()
            && self.state.persistence_secrets.borrow().is_none()
        {
            return Err(TaskRuntimeError::Admission);
        }
        Ok(())
    }

    /// Associate actual stream/merge cut provenance with this tool's existing
    /// identity before returning semantic output. No fragment dictionary exists.
    pub fn retain_tool_output(
        &self,
        planned_seq: Option<u64>,
        call: &str,
        command: &str,
        bytes: &[u8],
        cuts: &[usize],
        is_diagnostic: bool,
    ) -> Result<Vec<u8>, TaskRuntimeError> {
        if !is_diagnostic {
            self.admit_semantic_output()?;
        }
        let scope = self.state.persistence_secrets.borrow().clone();
        let provenance = if is_diagnostic {
            None
        } else {
            scope.as_ref().map(|scope| (scope, command))
        };
        let controls = if is_diagnostic {
            std::borrow::Cow::Owned(
                self.state
                    .redactions
                    .union(&self.state.diagnostic_redactions.borrow()),
            )
        } else {
            std::borrow::Cow::Borrowed(&self.state.redactions)
        };
        if let Some((scope, _)) = provenance {
            scope
                .retain_tool_output(planned_seq, call, command, bytes, cuts)
                .map_err(|_| TaskRuntimeError::Admission)?;
        }
        let mut output = Vec::new();
        let mut start = 0;
        for (index, end) in cuts
            .iter()
            .copied()
            .chain(std::iter::once(bytes.len()))
            .enumerate()
        {
            if end < start || end > bytes.len() {
                return Err(TaskRuntimeError::Admission);
            }
            output.extend(project_segment(
                &bytes[start..end],
                &controls,
                index > 0,
                index < cuts.len(),
                provenance,
            )?);
            start = end;
        }
        if let Some((scope, _)) = provenance {
            // A provider replacement may itself intersect a private task value.
            scope
                .retain_tool_output(planned_seq, call, command, bytes, &[])
                .map_err(|_| TaskRuntimeError::Admission)?;
        }
        Ok(output)
    }

    /// Scope authored readiness baseline values to Harness probes. Dropping the
    /// guard, including cancellation, removes the overlay, not diagnostic redactions.
    pub fn scope_readiness_environment(
        &self,
        environment: BTreeMap<String, aiperf_workloads::agent::api::environment::SecretValue>,
    ) -> Result<impl Drop, TaskRuntimeError> {
        self.ensure_open()?;
        if self.has_live_command() || self.state.readiness_environment.borrow().is_some() {
            return Err(TaskRuntimeError::Busy);
        }
        struct Scope(Rc<RuntimeState>);
        impl Drop for Scope {
            fn drop(&mut self) {
                self.0.readiness_environment.borrow_mut().take();
            }
        }
        *self.state.readiness_environment.borrow_mut() = Some(environment);
        Ok(Scope(self.state.clone()))
    }

    /// Admit private verifier variables before a command starts. They never enter
    /// the container's startup environment or an Agent/Harness command.
    pub fn set_verifier_environment(
        &self,
        environment: BTreeMap<String, aiperf_workloads::agent::api::environment::SecretValue>,
    ) -> Result<(), TaskRuntimeError> {
        self.ensure_open()?;
        if self.has_live_command() {
            return Err(TaskRuntimeError::Busy);
        }
        *self.state.verifier_environment.borrow_mut() = environment;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn register(
        &self,
        mut command: TaskCommand,
        staging: Option<(InstallRequest, LocalReader)>,
        allowance: Option<ClockDeadline>,
        raw_stdout: Option<RefCell<spool::RawStdout>>,
        stdin: Option<LocalReader>,
        has_protocol: bool,
        root_binding: Option<Rc<transfer::RootCommandBinding>>,
    ) -> Result<TaskCommandSession, TaskRuntimeError> {
        self.ensure_open()?;
        self.admit_purpose(command.purpose)?;
        if let Some(binding) = &root_binding {
            if command.purpose != CommandPurpose::Agent {
                return Err(TaskRuntimeError::Phase);
            }
            binding.check(&self.state)?;
        }
        // Credentials travel only inside protected helper stdin for Agent commands.
        // Keep the immutable public context clean for resolve, Harness and Verifier,
        // including in-place verification on the same physical task.
        if command.purpose == CommandPurpose::Agent {
            command.environment.extend(
                self.state
                    .agent_environment
                    .borrow()
                    .iter()
                    .map(|(name, value)| (name.clone(), value.exposed().to_owned())),
            );
            // The provider credential wins a same-name task override, as it did
            // when the trial constructed one merged secret environment.
            command.environment.extend(
                self.state
                    .agent_secret_environment
                    .iter()
                    .map(|(name, value)| (name.clone(), value.exposed().to_owned())),
            );
        }
        if command.purpose == CommandPurpose::Harness
            && let Some(environment) = self.state.readiness_environment.borrow().as_ref()
        {
            command.environment.extend(
                environment
                    .iter()
                    .map(|(name, value)| (name.clone(), value.exposed().to_owned())),
            );
        }
        if command.purpose == CommandPurpose::Verifier {
            command.environment.extend(
                self.state
                    .verifier_environment
                    .borrow()
                    .iter()
                    .map(|(name, value)| (name.clone(), value.exposed().to_owned())),
            );
        }
        if staging
            .as_ref()
            .is_some_and(|(request, _)| request.uid != command.uid || request.gid != command.gid)
        {
            return Err(TaskRuntimeError::Admission);
        }
        // Agent tool calls may overlap up to the pool's capacity; the batching
        // rule caps a turn's shared batch at the same number, so a refusal here
        // means an earlier batch is still live. Every other purpose keeps the
        // strict single-command rule: transfers, Harness probes and Verifier
        // runs are sequential by construction, and a transfer must never
        // overlap a live command.
        if command.purpose == CommandPurpose::Agent {
            if self.state.resource.transfer.get() || !self.has_command_capacity() {
                return Err(TaskRuntimeError::Busy);
            }
        } else if self.has_live_command() {
            return Err(TaskRuntimeError::Busy);
        }
        let request = CommandRequest {
            task: self.identity().task_id.clone(),
            // The live handle that polling, cancellation, settlement evidence
            // and terminal records bind to: independent OS entropy per
            // command, so no two commands of one task generation share one.
            command: aiperf_core::rng::os_entropy::hex::<16>()
                .map_err(|_| TaskRuntimeError::Admission)?,
            purpose: command.purpose,
            argv: command.argv,
            cwd: command.cwd,
            environment: command.environment,
            uid: command.uid,
            gid: command.gid,
            groups: command.groups,
        };
        request
            .validate()
            .map_err(|_| TaskRuntimeError::Admission)?;
        let payload = request.encode().map_err(|_| TaskRuntimeError::Admission)?;
        let parent_allowance = if request.purpose == CommandPurpose::Agent {
            self.state.budget.borrow().clone()
        } else {
            None
        };
        if [&allowance, &parent_allowance]
            .into_iter()
            .flatten()
            .any(|budget| budget.remaining_ns().is_none())
        {
            return Err(TaskRuntimeError::NotStartedDeadline);
        }
        let deadlines = deadlines::CommandDeadlines::new(
            self.state.resource.clock.clone(),
            command.lifetime,
            allowance,
            parent_allowance,
        );
        let (protocol_stdin, protocol_input) = if has_protocol {
            let (sender, receiver) = mpsc::channel(1);
            (Some(sender), Some(receiver))
        } else {
            (None, None)
        };
        // Only agent commands take a label, so the number the model sees is
        // deterministic: a Harness probe (a healthcheck retry, a skill
        // discovery) shares this runtime and would otherwise shift the first
        // label by however many retries the timing happened to need.
        let label_seq = if command.purpose == CommandPurpose::Agent {
            let next = self.state.resource.label_seq.get().saturating_add(1);
            self.state.resource.label_seq.set(next);
            Some(next)
        } else {
            None
        };
        let record = Rc::new(CommandRecord {
            root_binding,
            id: request.command.clone(),
            slot: Cell::new(Slot::Starting),
            is_started: Cell::new(false),
            needs_reconciliation: Cell::new(false),
            stdout: RefCell::new(RetainedOutputStream::default()),
            stderr: RefCell::new(RetainedOutputStream::default()),
            raw_stdout,
            output_loss: Cell::new(Default::default()),
            protocol_stdin,
            protocol_input: RefCell::new(protocol_input),
            is_protocol_stdin_closed: Cell::new(false),
            protocol_queued: Cell::new(0),
            protocol_sent: Cell::new(0),
            protocol_stdout: has_protocol
                .then(|| RefCell::new(Ok(RetainedOutputStream::default()))),
            terminal: Cell::new(None),
            error: Cell::new(None),
            writer_error: Cell::new(None),
            attached_epoch: Cell::new(None),
            attached_generation: RefCell::new(None),
            lineage_dead: Cell::new(false),
            is_delivered: Cell::new(false),
            purpose: command.purpose,
            label_seq: label_seq.unwrap_or(0),
            // Finite streamed transfers require wire EOF. Interactive input is
            // complete when every accepted chunk reached the original writer;
            // a child may exit naturally before the host closes its stdin.
            stdin_complete: Cell::new(stdin.is_none()),
            changed: Notify::new(),
            stop_cause: Cell::new(None),
            stop_changed: Notify::new(),
        });
        {
            let mut current = self.state.resource.current.borrow_mut();
            // Make room by evicting a settled record. A live record is
            // never evicted, so a live command can never lose its place to a
            // new one. Retention is separate from concurrency: two entirely
            // sequential commands also leave two settled records here, and the
            // pool grows to its ceiling by retention alone.
            while current.len() >= MAX_PARALLEL_TOOL_CALLS {
                // Prefer a record the model has already been shown; a settled
                // record still owed is dropped only when nothing delivered can
                // go. That fallback drops an owed AGENT result, which is a real
                // loss: it is counted and the next poll reports it, on both the
                // populated and the empty-poll path. Refusing instead would
                // break flows that legitimately start several commands without
                // polling (three task-runtime tests).
                let index = current
                    .iter()
                    .position(|record| !Self::is_live(record) && record.is_delivered.get())
                    .or_else(|| {
                        // Nothing delivered can go, so a settled record must be
                        // dropped to make room. Prefer one the model never
                        // owned: a Harness probe's result is not its, so
                        // evicting that costs it nothing. Only when every
                        // settled record is an owed Agent result must one of
                        // those go, and that is a real loss the poll reports.
                        // Searching for the Agent record FIRST would keep the
                        // free probe and discard the model's own result, then
                        // bill the model for the discard.
                        let free = current.iter().position(|record| {
                            !Self::is_live(record) && record.purpose != CommandPurpose::Agent
                        });
                        let owed = || {
                            current.iter().position(|record| {
                                !Self::is_live(record) && record.purpose == CommandPurpose::Agent
                            })
                        };
                        if free.is_none() && owed().is_some() {
                            self.state
                                .resource
                                .dropped_owed
                                .set(self.state.resource.dropped_owed.get().saturating_add(1));
                        }
                        free.or_else(owed)
                    });
                let Some(index) = index else {
                    return Err(TaskRuntimeError::Busy);
                };
                current.remove(index);
            }
            current.push(record.clone());
        }
        let runtime = self.state.clone();
        let owned = record.clone();
        let stdin = stdin.unwrap_or_else(|| Box::new(std::io::Cursor::new(command.stdin)));
        tokio::task::spawn_local(async move {
            let closed = runtime.resource.life.changed.notified();
            let result = if runtime.resource.life.is_closed.get() {
                Err(TaskRuntimeError::Closed)
            } else {
                tokio::select! {
                    biased;
                    result = io::drive_command(&runtime, &owned, request, payload, stdin, deadlines, staging) => result,
                    _ = closed => Err(TaskRuntimeError::Closed),
                }
            };
            if let Err(error) = result {
                let error = match (error, owned.writer_error.get()) {
                    (error, Some(writer)) if error.is_uncertain() => writer,
                    (error, _) => error,
                };
                let error =
                    if error == TaskRuntimeError::Deadline && !owned.needs_reconciliation.get() {
                        TaskRuntimeError::NotStartedDeadline
                    } else {
                        error
                    };
                owned.error.set(Some(error));
                // No command terminal is fabricated. Only the shared driver can
                // know that no Start or unsettled transfer was ever attempted.
                owned.slot.set(if owned.needs_reconciliation.get() {
                    Slot::Uncertain
                } else {
                    Slot::NotStarted
                });
                owned.changed.notify_waiters();
            }
        });
        Ok(TaskCommandSession {
            record,
            runtime: self.state.clone(),
        })
    }

    /// Permanently close Agent admission, settle only its currently live command,
    /// then validate the exact resource generation before minting a freeze barrier.
    pub fn quiesce_agent<'a>(
        &'a self,
        cleanup: &'a Deadline,
    ) -> LocalBoxFuture<'a, Result<TaskQuiescence, TaskRuntimeError>> {
        let admission = self.ensure_open().and_then(|()| {
            if self.state.resource.role != TaskRole::Agent {
                return Err(TaskRuntimeError::Phase);
            }
            self.state.phase.set(Phase::Quiescing);
            if self.state.resource.transfer.get()
                && self.state.resource.life.private_transfers.get() == 0
            {
                return Err(TaskRuntimeError::Busy);
            }
            Ok(())
        });
        Box::pin(async move {
            admission?;
            let remaining = cleanup
                .remaining()
                .map_err(|_| TaskRuntimeError::Deadline)?;
            timeout(
                &self.state.resource.clock,
                nanos(remaining),
                transfer::wait_private_transfers(&self.state.resource.life),
            )
            .await
            .map_err(|_| TaskRuntimeError::Deadline)?;
            if self.state.resource.transfer.get() {
                return Err(TaskRuntimeError::Uncertain);
            }
            // Prove the identity first: a followed restart transition marks a
            // failed retained command's lineage dead. A command whose lineage
            // was never proven dead must still settle before the freeze
            // barrier — an orphaned remote lineage never overlaps verification.
            let remaining = cleanup
                .remaining()
                .map_err(|_| TaskRuntimeError::Deadline)?;
            timeout(
                &self.state.resource.clock,
                nanos(remaining),
                io::verify_identity(&self.state),
            )
            .await
            .map_err(|_| TaskRuntimeError::Deadline)??;
            // Every live command settles before the freeze barrier, not just
            // one: an orphaned remote lineage never overlaps verification.
            let live: Vec<_> = self
                .active_sessions()
                .into_iter()
                .filter(|session| {
                    session.record.slot.get() != Slot::NotStarted
                        && !(session.record.error.get().is_some()
                            && session.record.lineage_dead.get())
                })
                .collect();
            for session in live {
                let result = session
                    .settle_with(
                        SettlementCause::Quiescence,
                        cleanup
                            .remaining()
                            .map_err(|_| TaskRuntimeError::Deadline)?,
                    )
                    .await;
                if session.record.slot.get() != Slot::NotStarted {
                    result?;
                }
            }
            let remaining = cleanup
                .remaining()
                .map_err(|_| TaskRuntimeError::Deadline)?;
            timeout(
                &self.state.resource.clock,
                nanos(remaining),
                io::verify_identity(&self.state),
            )
            .await
            .map_err(|_| TaskRuntimeError::Deadline)??;
            self.ensure_open()?;
            self.state.phase.set(Phase::AgentClosed);
            // The closed Agent history keeps its own handle. In-place
            // verification may retain additional private values, never extend
            // Agent model-history/trajectory provenance retrospectively.
            if let Some(scope) = self.state.persistence_secrets.borrow_mut().take() {
                let values = scope.snapshot().map_err(|_| TaskRuntimeError::Admission)?;
                let mut retained = self.state.diagnostic_redactions.borrow_mut();
                *retained = retained.union(&values);
            }
            let mut captured = self.state.agent_capture_redactions.borrow_mut();
            if captured.is_none() {
                *captured = Some(
                    self.state
                        .redactions
                        .union(&self.state.diagnostic_redactions.borrow()),
                );
            }
            drop(captured);
            Ok(TaskQuiescence {
                window: self.state.clone(),
                identity: self.identity(),
            })
        })
    }

    /// Observe actual lifecycle closure, not merely a queued guard-close request.
    #[cfg(test)]
    pub(in crate::execution::task_runtime) async fn wait_lifecycle_close_for_test(&self) {
        let life = &self.state.resource.life;
        loop {
            let changed = life.changed.notified();
            if life.is_closed.get() {
                return;
            }
            changed.await;
        }
    }

    /// Validate the actual original closed Agent boundary before application
    /// archival. Pending private-root custody is permitted, never granted by q.
    pub async fn validate_quiescence(
        &self,
        quiescence: &TaskQuiescence,
        deadline: &Deadline,
    ) -> Result<(), TaskRuntimeError> {
        self.ensure_open()?;
        let check = || {
            if !Rc::ptr_eq(&quiescence.window, &self.state)
                || quiescence.identity() != &self.identity()
            {
                return Err(TaskRuntimeError::Identity);
            }
            if self.state.resource.role != TaskRole::Agent
                || self.state.phase.get() != Phase::AgentClosed
            {
                return Err(TaskRuntimeError::Phase);
            }
            if self.has_live_command() {
                return Err(TaskRuntimeError::Busy);
            }
            Ok(())
        };
        check()?;
        timeout(
            &self.state.resource.clock,
            nanos(
                deadline
                    .remaining()
                    .map_err(|_| TaskRuntimeError::Deadline)?,
            ),
            io::verify_identity(&self.state),
        )
        .await
        .map_err(|_| TaskRuntimeError::Deadline)??;
        self.ensure_open()?;
        check()
    }

    /// Require original resource retirement after archival, before any collection,
    /// snapshot, verifier or successor can consume this exact quiescence.
    pub async fn validate_quiesced_resources(
        &self,
        quiescence: &TaskQuiescence,
        deadline: &Deadline,
    ) -> Result<(), TaskRuntimeError> {
        self.validate_quiescence(quiescence, deadline).await?;
        if self.has_unretired_private_roots() {
            return Err(TaskRuntimeError::Uncertain);
        }
        Ok(())
    }

    fn has_unretired_private_roots(&self) -> bool {
        let life = &self.state.resource.life;
        life.private_transfers.get() != 0
            || life.private_preparation_failed.get()
            || life
                .private_roots
                .borrow()
                .iter()
                .any(|root| !root.retired.get())
    }

    fn ensure_open(&self) -> Result<(), TaskRuntimeError> {
        self.state.resource.ensure_open()?;
        if self.state.is_retired.get() {
            Err(TaskRuntimeError::Closed)
        } else {
            Ok(())
        }
    }
    fn admit_purpose(&self, purpose: CommandPurpose) -> Result<(), TaskRuntimeError> {
        if purpose == CommandPurpose::Verifier && self.has_unretired_private_roots() {
            return Err(TaskRuntimeError::Uncertain);
        }
        let permitted = match purpose {
            CommandPurpose::Harness => matches!(
                self.state.phase.get(),
                Phase::HarnessReady | Phase::AgentClosed
            ),
            CommandPurpose::Agent => self.state.phase.get() == Phase::AgentActive,
            CommandPurpose::Verifier => {
                self.state.phase.get() == Phase::AgentClosed
                    || (self.state.resource.role == TaskRole::Verifier
                        && self.state.phase.get() == Phase::HarnessReady)
            }
        };
        if permitted {
            Ok(())
        } else {
            Err(TaskRuntimeError::Phase)
        }
    }

    /// Start one finite Agent protocol dialogue through the existing command slot.
    /// Raw stdout is bounded and untruncated; only explicit close sends child EOF.
    /// Unsupported providers refuse without opening a helper transport.
    pub fn start_agent_protocol<'a>(
        &'a self,
        command: TaskCommand,
        admission: &'a Deadline,
    ) -> LocalBoxFuture<'a, Result<TaskCommandSession, TaskRuntimeError>> {
        self.start_agent_protocol_with_deadline(command, None, admission)
    }

    fn start_agent_protocol_with_deadline<'a>(
        &'a self,
        command: TaskCommand,
        allowance: Option<ClockDeadline>,
        admission: &'a Deadline,
    ) -> LocalBoxFuture<'a, Result<TaskCommandSession, TaskRuntimeError>> {
        let registered = (|| {
            if command.purpose != CommandPurpose::Agent {
                return Err(TaskRuntimeError::Phase);
            }
            if !self.state.resource.mechanism.supports_agent_protocol() {
                return Err(TaskRuntimeError::Unsupported);
            }
            if !command.stdin.is_empty() || command.lifetime.is_none_or(|value| value.is_zero()) {
                return Err(TaskRuntimeError::Admission);
            }
            admission
                .remaining()
                .map_err(|_| TaskRuntimeError::NotStartedDeadline)?;
            self.register(command, None, allowance, None, None, true, None)
        })();
        Box::pin(async move {
            let session = registered?;
            // Every failure from here on leaves a record this caller can never
            // receive a result for: the model is told the command failed, so no
            // later poll may re-report it as current, and its eventual eviction
            // must not be counted as a loss the model had. The record marked is
            // THIS one. Marking "the newest agent record" instead would pick a
            // different command whenever a concurrent registration landed after
            // this one, suppressing a sibling's terminal result without counting
            // it.
            let started = async {
                let remaining = admission
                    .remaining()
                    .map_err(|_| TaskRuntimeError::Deadline)?;
                timeout(
                    &self.state.resource.clock,
                    nanos(remaining),
                    session.await_started(),
                )
                .await
                .map_err(|_| TaskRuntimeError::Deadline)??;
                Ok(())
            };
            match started.await {
                Ok(()) => Ok(session),
                Err(error) => {
                    self.mark_command_delivered(session.command_id());
                    Err(error)
                }
            }
        })
    }
}

/// A private-constructor exact command terminal or lineage settlement token.
pub struct CommandSettlementEvidence {
    identity: OwnedTaskIdentity,
    command_id: String,
    state: CommandState,
    output_loss: crate::model::wire::task::protocol::CommandOutputLoss,
}
impl CommandSettlementEvidence {
    /// Exact task generation.
    pub fn identity(&self) -> &OwnedTaskIdentity {
        &self.identity
    }
    /// Exact command generation.
    pub fn command_id(&self) -> &str {
        &self.command_id
    }
    /// Terminal disposition; normal exit does not claim detached descendants died.
    pub fn state(&self) -> CommandState {
        self.state
    }
    /// Protected stream loss, independent of authentic process settlement.
    pub fn output_loss(&self) -> crate::model::wire::task::protocol::CommandOutputLoss {
        self.output_loss
    }
}

/// An Agent command-admission barrier, not a whole-filesystem or daemon freeze.
pub struct TaskQuiescence {
    identity: OwnedTaskIdentity,
    window: Rc<RuntimeState>,
}
impl TaskQuiescence {
    /// Exact task generation observed after command settlement.
    pub fn identity(&self) -> &OwnedTaskIdentity {
        &self.identity
    }
}

struct CommandRecord {
    root_binding: Option<Rc<transfer::RootCommandBinding>>,
    id: String,
    slot: Cell<Slot>,
    is_started: Cell<bool>,
    needs_reconciliation: Cell<bool>,
    stdout: RefCell<RetainedOutputStream>,
    stderr: RefCell<RetainedOutputStream>,
    raw_stdout: Option<RefCell<spool::RawStdout>>,
    output_loss: Cell<crate::model::wire::task::protocol::CommandOutputLoss>,
    protocol_stdin: Option<mpsc::Sender<Option<Vec<u8>>>>,
    protocol_input: RefCell<Option<mpsc::Receiver<Option<Vec<u8>>>>>,
    is_protocol_stdin_closed: Cell<bool>,
    protocol_queued: Cell<u64>,
    protocol_sent: Cell<u64>,
    protocol_stdout: Option<RefCell<Result<RetainedOutputStream, TaskRuntimeError>>>,
    terminal: Cell<Option<CommandState>>,
    error: Cell<Option<TaskRuntimeError>>,
    writer_error: Cell<Option<TaskRuntimeError>>,
    /// The resource's restart epoch when this command's helper attached.
    /// `None` until attachment: a restart observed before attachment cannot
    /// prove the subsequently launched lineage dead.
    attached_epoch: Cell<Option<u64>>,
    /// The container generation the helper attached into, proven by the
    /// post-attach verification: `(identity.generation,
    /// identity.container_generation)`. A retired recreate kills only
    /// lineages attached to the previous generation.
    attached_generation: RefCell<Option<(String, Option<String>)>>,
    /// A followed restart transition proved this command's lineage dead: its
    /// helper attached before the transition, and a container restart kills
    /// its processes. Set only by the shared identity gate at adoption time.
    lineage_dead: Cell<bool>,
    /// Whether the model has already been shown this command's terminal
    /// result. A poll reports live records plus settled-but-undelivered ones,
    /// so a settled sibling is delivered exactly once and never re-reported as
    /// current. Set only by the dispatcher, at the point the observation is
    /// handed to the runner.
    is_delivered: Cell<bool>,
    /// The purpose this command was admitted for. Only agent commands are
    /// the model's to see: a Harness probe (a healthcheck, a skill
    /// discovery) shares the pool but must never appear in a poll.
    purpose: CommandPurpose,
    /// Deterministic per-session label for the model, never the wire identity.
    label_seq: u64,
    stdin_complete: Cell<bool>,
    changed: Notify,
    stop_cause: Cell<Option<SettlementCause>>,
    stop_changed: Notify,
}

fn redact(
    stream: &RetainedOutputStream,
    controls: &aiperf_core::model::exchange::redact::SecretValues,
    has_source_eof: bool,
    persistence: Option<(
        &aiperf_core::model::exchange::redact::PersistenceSecrets,
        &str,
    )>,
) -> Result<Vec<u8>, TaskRuntimeError> {
    let bytes = stream.retained();
    if let Some(cut) = stream.omitted_at() {
        let mut head = project_segment(&bytes[..cut], controls, false, true, persistence)?;
        head.extend(project_segment(
            &bytes[cut..],
            controls,
            true,
            !has_source_eof,
            persistence,
        )?);
        Ok(head)
    } else {
        project_segment(&bytes, controls, false, !has_source_eof, persistence)
    }
}

fn project_segment(
    segment: &[u8],
    controls: &aiperf_core::model::exchange::redact::SecretValues,
    prefix_cut: bool,
    suffix_cut: bool,
    persistence: Option<(
        &aiperf_core::model::exchange::redact::PersistenceSecrets,
        &str,
    )>,
) -> Result<Vec<u8>, TaskRuntimeError> {
    let capture = |bytes: &[u8], cut| {
        persistence.map_or(Ok(()), |(scope, command)| {
            scope
                .capture_command_cut(command, bytes, cut)
                .map_err(|_| TaskRuntimeError::Admission)
        })
    };
    let (output, spans) =
        controls.redact_output_segment(segment, prefix_cut, suffix_cut, b"[REDACTED]");
    // Protect only visible windows next to genuine retained/control cuts.
    // Fragment bytes are used transiently, never retained as global needles.
    let mut cursor = 0;
    for (start, end) in spans {
        let visible = &segment[cursor..start];
        if prefix_cut || cursor > 0 {
            capture(visible, 0)?;
        }
        capture(visible, visible.len())?;
        cursor = end;
    }
    let visible = &segment[cursor..];
    if prefix_cut || cursor > 0 {
        capture(visible, 0)?;
    }
    if suffix_cut {
        capture(visible, visible.len())?;
    }
    Ok(output)
}

impl TaskResourceState {
    fn ensure_open(&self) -> Result<(), TaskRuntimeError> {
        if self.life.is_closed.get() {
            Err(TaskRuntimeError::Closed)
        } else if self
            .life
            .custody_is_faulted
            .as_ref()
            .is_some_and(|fault| fault.get())
        {
            Err(TaskRuntimeError::Uncertain)
        } else {
            Ok(())
        }
    }
}
