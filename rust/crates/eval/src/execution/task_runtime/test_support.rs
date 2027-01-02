// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Byte-level fake mechanism below the real factory/runtime, shared by consumer tests.

use std::{
    cell::{Cell, RefCell},
    collections::{BTreeMap, BTreeSet, VecDeque},
    rc::Rc,
};

use crate::model::wire::task::protocol::{
    self as task_protocol, CommandRequest, FrameKind, InstallRequest, ResolveRequest, ResolvedUser,
    StartedIdentity,
};
use crate::model::wire::task::runtime::{
    DeletionObservation, HelperExit, HelperMode, OwnedTaskIdentity, TargetObservation,
    TaskCommandContext, TaskPathProtections, TaskRuntimeError,
};
use tokio::sync::{Notify, oneshot};

use super::{
    HelperTransport, LocalBoxFuture, LocalReader, LocalWriter, PreparedTaskOpen,
    TaskAdmissionRequest, TaskContextRequest, TaskMechanism,
    transport::{read_frame, send_frame},
};

/// One scripted helper command. Defaults to a successful empty ordinary exit.
#[derive(Clone, Default)]
pub struct FakeCommand {
    /// Authored stdout (framed by the fake helper).
    pub stdout: Vec<u8>,
    /// Disk-backed stdout fixture, streamed after any small inline prefix.
    pub stdout_file: Option<Rc<tempfile::NamedTempFile>>,
    /// Authored stderr.
    pub stderr: Vec<u8>,
    /// Explicit protected dropped/undrained tail observation, not authored output.
    pub output_loss: task_protocol::CommandOutputLoss,
    /// Ordinary child exit code; 124/137 are not deadline results.
    pub exit_code: u32,
    /// Keep the command live until release or an exact Stop frame.
    pub is_held: bool,
    /// End transport without an authoritative terminal frame.
    pub omit_terminal: bool,
    /// Emit the scripted prefix before EOF and echo each incremental stdin chunk.
    pub is_interactive: bool,
}

/// Protected restore boundary at which one fake helper may pause.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum NativeRestoreBoundary {
    /// After native metadata, before consuming its first payload frame.
    Payload,
    /// After the complete native inventory, before its completion response.
    Completion,
}

struct NativeRestorePause {
    boundary: NativeRestoreBoundary,
    reached: oneshot::Sender<()>,
    release: oneshot::Receiver<()>,
}

/// Actual protected private-root control boundary used by cancellation fixtures.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PrivateRootBoundary {
    /// Installation input was consumed, before the actual readiness frame.
    BeforeReady,
    /// Native archive bytes were sent, before its protected completion.
    ArchiveCompletion,
    /// The actual retirement control arrived, before acknowledgment/status.
    Retirement,
}

struct PrivateRootPause {
    boundary: PrivateRootBoundary,
    reached: oneshot::Sender<()>,
    release: oneshot::Receiver<()>,
}

struct State {
    identity: RefCell<Option<OwnedTaskIdentity>>,
    bootstrap_identity: RefCell<Option<OwnedTaskIdentity>>,
    context: RefCell<TaskCommandContext>,
    command_base: RefCell<Option<TaskContextRequest>>,
    queue: RefCell<VecDeque<FakeCommand>>,
    export_files: RefCell<BTreeMap<String, Vec<u8>>>,
    private_root_pause: RefCell<Option<PrivateRootPause>>,
    private_root_retirements: Cell<usize>,
    live_roots: RefCell<BTreeSet<String>>,
    native_restore_requests: Cell<usize>,
    native_restore_pause: RefCell<Option<NativeRestorePause>>,
    native_restored_members: RefCell<Vec<Vec<task_protocol::PrivateArchiveMember>>>,
    startup: RefCell<Option<crate::model::wire::task::topology::TaskStartupPlan>>,
    next_transport: RefCell<Option<HelperTransport>>,
    commands: RefCell<Vec<CommandRequest>>,
    command_stdin: RefCell<Vec<Vec<u8>>>,
    installs: RefCell<Vec<(InstallRequest, Vec<u8>)>>,
    exports: RefCell<Vec<(String, Vec<String>)>>,
    release: Notify,
    create_release: Notify,
    attach_release: Notify,
    inspect_release: Notify,
    is_inspect_held: Cell<bool>,
    is_create_held: Cell<bool>,
    is_attach_held: Cell<bool>,
    is_install_held: Cell<bool>,
    install_release: Notify,
    is_context_held: Cell<bool>,
    is_admitted: Cell<bool>,
    is_ready: Cell<bool>,
    context_release: Notify,
    contexts: Cell<usize>,
    deleted_targets: RefCell<Vec<OwnedTaskIdentity>>,
    is_replaced: Cell<bool>,
    restarts: Cell<u64>,
    pinned_restarts: Cell<u64>,
    restart_at: Cell<Option<usize>>,
    not_ready_at: Cell<Option<usize>>,
    recreations: Cell<u64>,
    pinned_recreations: Cell<u64>,
    recreate_retired: Cell<bool>,
    recreate_absent: Cell<bool>,
    recreate_on_attach: Cell<bool>,
    /// The currently pinned start observation: (`StartedAt`, `RestartCount`).
    pinned_start: RefCell<(String, u64)>,
    is_status_success: Cell<bool>,
    creates: Cell<usize>,
    inspections: Cell<usize>,
    attachments: Cell<usize>,
    helper_modes: RefCell<Vec<HelperMode>>,
    attach_targets: RefCell<Vec<String>>,
    healthcheck_timeout: Cell<super::HealthcheckTimeoutDisposition>,
    has_agent_protocol: Cell<bool>,
    admits_keyed_capture: Cell<bool>,
    deletes: Cell<usize>,
    stops: Cell<usize>,
}

/// Scripted raw byte provider. It does not replace any runtime state machine.
#[derive(Clone)]
pub struct FakeMechanism {
    state: Rc<State>,
}
impl Default for FakeMechanism {
    fn default() -> Self {
        Self::new()
    }
}
impl FakeMechanism {
    /// Construct an explicitly root-context synthetic task for deterministic tests.
    pub fn new() -> Self {
        Self {
            state: Rc::new(State {
                identity: RefCell::new(None),
                bootstrap_identity: RefCell::new(None),
                context: RefCell::new(TaskCommandContext {
                    cwd: "/work".into(),
                    environment: Default::default(),
                    uid: 0,
                    gid: 0,
                    groups: vec![],
                }),
                command_base: RefCell::new(None),
                queue: RefCell::new(VecDeque::new()),
                export_files: RefCell::new(BTreeMap::new()),
                private_root_pause: RefCell::new(None),
                private_root_retirements: Cell::new(0),
                live_roots: RefCell::new(BTreeSet::new()),
                native_restore_requests: Cell::new(0),
                native_restore_pause: RefCell::new(None),
                native_restored_members: RefCell::new(Vec::new()),
                startup: RefCell::new(None),
                next_transport: RefCell::new(None),
                commands: RefCell::new(Vec::new()),
                command_stdin: RefCell::new(Vec::new()),
                installs: RefCell::new(Vec::new()),
                exports: RefCell::new(Vec::new()),
                release: Notify::new(),
                create_release: Notify::new(),
                attach_release: Notify::new(),
                inspect_release: Notify::new(),
                is_inspect_held: Cell::new(false),
                is_create_held: Cell::new(false),
                is_attach_held: Cell::new(false),
                is_install_held: Cell::new(false),
                install_release: Notify::new(),
                is_context_held: Cell::new(false),
                is_admitted: Cell::new(true),
                is_ready: Cell::new(true),
                context_release: Notify::new(),
                contexts: Cell::new(0),
                deleted_targets: RefCell::new(Vec::new()),
                is_replaced: Cell::new(false),
                restarts: Cell::new(0),
                pinned_restarts: Cell::new(0),
                restart_at: Cell::new(None),
                not_ready_at: Cell::new(None),
                recreations: Cell::new(0),
                pinned_recreations: Cell::new(0),
                recreate_retired: Cell::new(true),
                recreate_absent: Cell::new(true),
                recreate_on_attach: Cell::new(false),
                pinned_start: RefCell::new(("fake-start-0".to_owned(), 0)),
                is_status_success: Cell::new(true),
                creates: Cell::new(0),
                inspections: Cell::new(0),
                attachments: Cell::new(0),
                helper_modes: RefCell::new(Vec::new()),
                attach_targets: RefCell::new(Vec::new()),
                healthcheck_timeout: Cell::new(super::HealthcheckTimeoutDisposition::Abort),
                has_agent_protocol: Cell::new(false),
                admits_keyed_capture: Cell::new(false),
                deletes: Cell::new(0),
                stops: Cell::new(0),
            }),
        }
    }
    /// Expose an exact file through the real framed export consumer.
    pub fn set_export_file(&self, path: String, bytes: Vec<u8>) {
        self.state.export_files.borrow_mut().insert(path, bytes);
    }
    /// Pause the next original root control without changing runtime evidence.
    pub fn pause_private_root(
        &self,
        boundary: PrivateRootBoundary,
    ) -> (oneshot::Receiver<()>, oneshot::Sender<()>) {
        let (reached, observation) = oneshot::channel();
        let (release, continuation) = oneshot::channel();
        *self.state.private_root_pause.borrow_mut() = Some(PrivateRootPause {
            boundary,
            reached,
            release: continuation,
        });
        (observation, release)
    }

    /// Number of actual original-root retirement controls received.
    pub fn private_root_retirements(&self) -> usize {
        self.state.private_root_retirements.get()
    }

    /// Count actual protected native-restore controls received by the fake helper.
    pub fn native_restore_requests(&self) -> usize {
        self.state.native_restore_requests.get()
    }
    /// Pause the next restore at an actual framed boundary, without changing
    /// runtime state, clock, settlement or source-capture authority.
    pub fn pause_native_restore(
        &self,
        boundary: NativeRestoreBoundary,
    ) -> (oneshot::Receiver<()>, oneshot::Sender<()>) {
        let (reached, observation) = oneshot::channel();
        let (release, continuation) = oneshot::channel();
        *self.state.native_restore_pause.borrow_mut() = Some(NativeRestorePause {
            boundary,
            reached,
            release: continuation,
        });
        (observation, release)
    }
    /// Native metadata actually accepted by completed fake restore operations.
    pub fn native_restored_members(&self) -> Vec<Vec<task_protocol::PrivateArchiveMember>> {
        self.state.native_restored_members.borrow().clone()
    }
    /// Provide an explicit topology startup plan for factory integration fixtures.
    pub fn set_startup_plan(&self, plan: crate::model::wire::task::topology::TaskStartupPlan) {
        *self.state.startup.borrow_mut() = Some(plan);
    }
    /// Select an oracle backend's typed readiness timeout behavior for a fixture.
    pub fn set_healthcheck_timeout_disposition(
        &self,
        policy: super::HealthcheckTimeoutDisposition,
    ) {
        self.state.healthcheck_timeout.set(policy);
    }
    /// Select the fake provider's explicit effect-free protocol capability.
    pub fn set_agent_protocol_support(&self, supported: bool) {
        self.state.has_agent_protocol.set(supported);
    }
    /// Select whether the fake backend identity admits keyed capture.
    pub fn set_admits_keyed_capture(&self, admits: bool) {
        self.state.admits_keyed_capture.set(admits);
    }
    /// Queue one scripted command; transfers do not consume command scripts.
    pub fn push_command(&self, command: FakeCommand) {
        self.state.queue.borrow_mut().push_back(command);
    }
    /// Supply adversarial raw IO/status for exactly the next helper attachment.
    pub fn set_next_transport(&self, transport: HelperTransport) {
        *self.state.next_transport.borrow_mut() = Some(transport);
    }
    /// All actual Start requests seen by the fake helper.
    pub fn commands(&self) -> Vec<CommandRequest> {
        self.state.commands.borrow().clone()
    }
    /// Bytes received in the existing Stdin frames for each started command.
    pub fn command_stdin(&self) -> Vec<Vec<u8>> {
        self.state.command_stdin.borrow().clone()
    }
    /// Payload installations, for asserting large scripts stayed out of argv.
    pub fn installs(&self) -> Vec<(InstallRequest, Vec<u8>)> {
        self.state.installs.borrow().clone()
    }
    /// Every framed export request as `(root, selected paths)`, in request
    /// order, for asserting a path was never read rather than never accepted.
    pub fn exports(&self) -> Vec<(String, Vec<String>)> {
        self.state.exports.borrow().clone()
    }
    /// Release the current held command normally, without Stop.
    pub fn release(&self) {
        self.state.release.notify_one();
    }
    /// Hold/release resource creation to test pending-open cancellation custody.
    pub fn hold_create(&self, is_held: bool) {
        self.state.is_create_held.set(is_held);
        if !is_held {
            self.state.create_release.notify_one();
        }
    }
    /// Hold/release helper attachment to test canceled starts.
    pub fn hold_attach(&self, is_held: bool) {
        self.state.is_attach_held.set(is_held);
        if !is_held {
            self.state.attach_release.notify_one();
        }
    }
    /// Hold/release the plain install helper's terminal frame after it has
    /// consumed the complete authenticated DATA stream, for framed-install
    /// custody controls past source EOF.
    pub fn hold_install(&self, is_held: bool) {
        self.state.is_install_held.set(is_held);
        if !is_held {
            self.state.install_release.notify_waiters();
        }
    }
    /// Hold/release identity inspection to test lifecycle observation cancellation.
    pub fn hold_inspect(&self, is_held: bool) {
        self.state.is_inspect_held.set(is_held);
        if !is_held {
            self.state.inspect_release.notify_waiters();
        }
    }
    /// Set admission/readiness observations without changing the exact resource identity.
    pub fn set_readiness(&self, is_admitted: bool, is_ready: bool) {
        self.state.is_admitted.set(is_admitted);
        self.state.is_ready.set(is_ready);
    }
    /// Hold/release the immutable public context preparation.
    pub fn hold_context(&self, is_held: bool) {
        self.state.is_context_held.set(is_held);
        if !is_held {
            self.state.context_release.notify_one();
        }
    }
    /// Number of public context preparation calls.
    pub fn contexts(&self) -> usize {
        self.state.contexts.get()
    }
    /// Exact identities passed to owned cleanup.
    pub fn deleted_targets(&self) -> Vec<OwnedTaskIdentity> {
        self.state.deleted_targets.borrow().clone()
    }
    /// Simulate an exact resource-generation replacement.
    pub fn replace_generation(&self) {
        self.state.is_replaced.set(true);
    }
    /// Simulate one same-generation restart: the next identity inspection
    /// reports a moved start generation exactly once (as a mechanism that
    /// re-bound its exec target would), then pins it.
    pub fn restart(&self) {
        self.state.restarts.set(self.state.restarts.get() + 1);
    }
    /// Report a moved start generation on the n-th inspection (1-based), as a
    /// restart landing exactly then.
    pub fn restart_at_inspection(&self, n: usize) {
        self.state.restart_at.set(Some(n));
    }
    /// Simulate one recreate: the next identity inspection re-resolves the
    /// target to a fresh container generation (same ownership), reporting the
    /// recreate transition once, then pins it.
    pub fn recreate(&self) {
        self.state.recreate_retired.set(true);
        self.state.recreate_absent.set(true);
        self.state.recreations.set(self.state.recreations.get() + 1);
    }
    /// Simulate a recreate whose old generation is NOT proven retired (the
    /// old container still runs): followed, but never releases lineage
    /// fences, and the predecessor stays in cleanup custody.
    pub fn recreate_unretired(&self) {
        self.state.recreate_retired.set(false);
        self.state.recreate_absent.set(false);
        self.state.recreations.set(self.state.recreations.get() + 1);
    }
    /// Simulate a recreate whose old generation is stopped but still exists:
    /// its lineage is dead (fence released) but custody must still delete it.
    pub fn recreate_stopped(&self) {
        self.state.recreate_retired.set(true);
        self.state.recreate_absent.set(false);
        self.state.recreations.set(self.state.recreations.get() + 1);
    }
    /// Land a recreate while the next helper stream opens: the attach still
    /// addresses the snapshot generation, and the attach's own post-attach
    /// proof is the next inspection to observe the transition — the exact
    /// window nth-inspection counting cannot address. `retired` controls
    /// whether the old generation is proven retired (lineage dead, absent)
    /// or still runs.
    pub fn recreate_on_next_attach(&self, retired: bool) {
        self.state.recreate_retired.set(retired);
        self.state.recreate_absent.set(retired);
        self.state.recreate_on_attach.set(true);
    }
    /// Report not-ready on exactly the n-th inspection (1-based), as a
    /// restart down window observed at that instant.
    pub fn not_ready_at_inspection(&self, n: usize) {
        self.state.not_ready_at.set(Some(n));
    }
    /// Simulate missing/failed independent transport completion status.
    pub fn set_status_success(&self, is_success: bool) {
        self.state.is_status_success.set(is_success);
    }
    /// Set a genuinely observed authored command context.
    pub fn set_context(&self, context: TaskCommandContext) {
        *self.state.context.borrow_mut() = context;
    }
    /// Select raw provider command defaults independently of initial authored inputs.
    pub fn set_command_context_base(&self, context: TaskContextRequest) {
        *self.state.command_base.borrow_mut() = Some(context);
    }
    /// Number of actual provider create calls.
    pub fn creates(&self) -> usize {
        self.state.creates.get()
    }
    /// Number of provider identity inspection requests.
    pub fn inspections(&self) -> usize {
        self.state.inspections.get()
    }
    /// Number of helper attachment requests, including held attachments.
    pub fn attachments(&self) -> usize {
        self.state.attachments.get()
    }
    /// Fixed helper modes requested, in attachment order.
    pub fn helper_modes(&self) -> Vec<HelperMode> {
        self.state.helper_modes.borrow().clone()
    }
    /// The generation each helper attachment addressed, in attachment order.
    pub fn attach_generations(&self) -> Vec<String> {
        self.state.attach_targets.borrow().clone()
    }
    /// Number of owned deletes.
    pub fn deletes(&self) -> usize {
        self.state.deletes.get()
    }
    /// Number of Stop frames (normal completion must not send one).
    pub fn stops(&self) -> usize {
        self.state.stops.get()
    }
}

impl TaskMechanism for FakeMechanism {
    fn supports_agent_protocol(&self) -> bool {
        self.state.has_agent_protocol.get()
    }
    fn healthcheck_timeout_disposition(&self) -> super::HealthcheckTimeoutDisposition {
        self.state.healthcheck_timeout.get()
    }
    /// The scripted backend's keyed-capture capability, defaulting to the
    /// trait's refusal and configurable where a proof needs a keyed identity.
    fn admits_keyed_capture(&self) -> bool {
        self.state.admits_keyed_capture.get()
    }
    /// This scripted byte-level fake mounts nothing and has no helper
    /// executable: the explicit empty inventory, never a real provider's answer.
    fn path_protections(
        &self,
        _: &OwnedTaskIdentity,
    ) -> Result<TaskPathProtections, TaskRuntimeError> {
        Ok(TaskPathProtections::scripted_fake())
    }
    fn startup_plan(
        &self,
        _: &PreparedTaskOpen,
    ) -> Result<Option<crate::model::wire::task::topology::TaskStartupPlan>, TaskRuntimeError> {
        Ok(self.state.startup.borrow().clone())
    }
    fn activate_service<'a>(
        &'a self,
        _: &'a PreparedTaskOpen,
        outer: &'a OwnedTaskIdentity,
        observed: &'a crate::model::wire::task::topology::ServiceActivation,
    ) -> LocalBoxFuture<'a, Result<TargetObservation, TaskRuntimeError>> {
        Box::pin(async move {
            *self.state.bootstrap_identity.borrow_mut() = Some(outer.clone());
            let mut identity = outer.clone();
            identity.container = observed.service.clone();
            identity.container_generation = Some(observed.container_id.clone());
            identity.image = observed.image_id.clone();
            *self.state.identity.borrow_mut() = Some(identity.clone());
            Ok(TargetObservation {
                identity,
                is_admitted: true,
                is_ready: true,
                context: None,
                restart: None,
                recreate: None,
            })
        })
    }
    fn admit(
        &self,
        request: TaskAdmissionRequest<'_>,
    ) -> Result<PreparedTaskOpen, TaskRuntimeError> {
        Ok(PreparedTaskOpen {
            source_install: None,
            topology: None,
            identity: OwnedTaskIdentity {
                task_id: request.task_id.into(),
                backend: "fake".into(),
                site: "local".into(),
                resource: request.task_id.into(),
                generation: String::new(),
                container_generation: None,
                container: "task".into(),
                image: request.spec.image.clone(),
            },
            role: request.role,
            inputs: Default::default(),
            provider: Rc::new(()),
        })
    }
    fn create<'a>(
        &'a self,
        open: &'a PreparedTaskOpen,
    ) -> LocalBoxFuture<'a, Result<TargetObservation, TaskRuntimeError>> {
        Box::pin(async move {
            self.state.creates.set(self.state.creates.get() + 1);
            if self.state.is_create_held.get() {
                self.state.create_release.notified().await;
            }
            let mut identity = open.identity.clone();
            if identity.generation.is_empty() {
                identity.generation = "fake-generation-1".into();
            }
            *self.state.identity.borrow_mut() = Some(identity.clone());
            Ok(TargetObservation {
                identity,
                is_admitted: self.state.is_admitted.get(),
                is_ready: self.state.is_ready.get(),
                context: self
                    .state
                    .command_base
                    .borrow()
                    .is_none()
                    .then(|| self.state.context.borrow().clone()),
                restart: None,
                recreate: None,
            })
        })
    }
    fn inspect<'a>(
        &'a self,
        target: &'a OwnedTaskIdentity,
    ) -> LocalBoxFuture<'a, Result<TargetObservation, TaskRuntimeError>> {
        self.state.inspections.set(self.state.inspections.get() + 1);
        if self.state.restart_at.get() == Some(self.state.inspections.get()) {
            self.state.restarts.set(self.state.restarts.get() + 1);
        }
        Box::pin(async move {
            if self.state.is_inspect_held.get() {
                self.state.inspect_release.notified().await;
            }
            let bootstrap = self.state.bootstrap_identity.borrow();
            let mut identity = if bootstrap.as_ref() == Some(target) {
                target.clone()
            } else {
                self.state
                    .identity
                    .borrow()
                    .clone()
                    .unwrap_or_else(|| target.clone())
            };
            if self.state.is_replaced.get() {
                identity.generation = "replacement".into();
            }
            let mut recreate = None;
            if self.state.recreations.get() != self.state.pinned_recreations.get() {
                self.state
                    .pinned_recreations
                    .set(self.state.recreations.get());
                self.state.pinned_restarts.set(self.state.restarts.get());
                let previous = identity.clone();
                identity.generation = format!("fake-recreation-{}", self.state.recreations.get());
                *self.state.identity.borrow_mut() = Some(identity.clone());
                let pinned = self.state.pinned_start.borrow().clone();
                let observed_start = format!("fake-recreated-{}", self.state.recreations.get());
                recreate = Some(crate::model::wire::task::runtime::RecreateTransition {
                    previous_identity: previous.clone(),
                    previous_image_id: previous.image.clone(),
                    observed_image_id: identity.image.clone(),
                    previous_generation_retired: self.state.recreate_retired.get(),
                    previous_generation_absent: self.state.recreate_absent.get(),
                    previous_started_at: pinned.0.clone(),
                    observed_started_at: observed_start.clone(),
                    previous_restart_count: pinned.1,
                    observed_restart_count: 0,
                });
                *self.state.pinned_start.borrow_mut() = (observed_start, 0);
            }
            let restart = if self.state.restarts.get() != self.state.pinned_restarts.get() {
                let pinned = self.state.pinned_start.borrow().clone();
                let observed_start = format!("fake-start-{}", self.state.restarts.get());
                let transition = crate::model::wire::task::runtime::RestartTransition {
                    previous_started_at: pinned.0.clone(),
                    observed_started_at: observed_start.clone(),
                    previous_restart_count: pinned.1,
                    observed_restart_count: self.state.restarts.get(),
                };
                self.state.pinned_restarts.set(self.state.restarts.get());
                *self.state.pinned_start.borrow_mut() = (observed_start, self.state.restarts.get());
                Some(transition)
            } else {
                None
            };
            let is_ready = self.state.is_ready.get()
                && self.state.not_ready_at.get() != Some(self.state.inspections.get());
            Ok(TargetObservation {
                identity,
                is_admitted: self.state.is_admitted.get(),
                is_ready,
                context: self
                    .state
                    .command_base
                    .borrow()
                    .is_none()
                    .then(|| self.state.context.borrow().clone()),
                restart,
                recreate,
            })
        })
    }

    fn command_context_base<'a>(
        &'a self,
        target: &'a OwnedTaskIdentity,
    ) -> LocalBoxFuture<'a, Result<TaskContextRequest, TaskRuntimeError>> {
        self.state.contexts.set(self.state.contexts.get() + 1);
        Box::pin(async move {
            if self.state.is_context_held.get() {
                self.state.context_release.notified().await;
            }
            let observed = self.inspect(target).await?;
            if observed.identity != *target || !observed.is_ready {
                return Err(TaskRuntimeError::Identity);
            }
            if let Some(request) = self.state.command_base.borrow().as_ref() {
                return Ok(request.clone());
            }
            let context = self.state.context.borrow();
            Ok(TaskContextRequest {
                user: super::TaskUserResolution::BackendDefault,
                cwd: context.cwd.clone(),
                environment: context.environment.clone(),
                home_policy: super::TaskHomePolicy::Preserve,
            })
        })
    }
    fn baseline_context<'a>(
        &'a self,
        _: &'a OwnedTaskIdentity,
    ) -> LocalBoxFuture<'a, Result<TaskContextRequest, TaskRuntimeError>> {
        self.state.contexts.set(self.state.contexts.get() + 1);
        Box::pin(async move {
            let context = self.state.context.borrow();
            Ok(TaskContextRequest {
                user: super::TaskUserResolution::Lookup(context.uid.to_string()),
                cwd: context.cwd.clone(),
                environment: context.environment.clone(),
                home_policy: super::TaskHomePolicy::Preserve,
            })
        })
    }
    fn open_helper_stream<'a>(
        &'a self,
        target: &'a OwnedTaskIdentity,
        mode: HelperMode,
    ) -> LocalBoxFuture<'a, Result<HelperTransport, TaskRuntimeError>> {
        self.state.attachments.set(self.state.attachments.get() + 1);
        self.state.helper_modes.borrow_mut().push(mode);
        self.state
            .attach_targets
            .borrow_mut()
            .push(target.generation.clone());
        if mode == HelperMode::CommandV2 && self.state.recreate_on_attach.replace(false) {
            self.state.recreations.set(self.state.recreations.get() + 1);
        }
        Box::pin(async move {
            if self.state.is_attach_held.get() {
                self.state.attach_release.notified().await;
            }
            if let Some(transport) = self.state.next_transport.borrow_mut().take() {
                return Ok(transport);
            }
            let (client, helper) = tokio::io::duplex(128 * 1024);
            let (output, input) = tokio::io::split(client);
            let (reader, writer) = tokio::io::split(helper);
            let state = self.state.clone();
            let (sent, received) = oneshot::channel();
            let job = tokio::task::spawn_local(async move {
                let mut writer: LocalWriter = Box::new(writer);
                let result = match mode {
                    HelperMode::CommandV2 => serve(Box::new(reader), writer, &state).await,
                    HelperMode::CurrentIdentityV2 => {
                        let user = {
                            let context = state.context.borrow();
                            ResolvedUser {
                                uid: context.uid,
                                gid: context.gid,
                                groups: context.groups.clone(),
                                home: if context.uid == 0 {
                                    "/root"
                                } else {
                                    "/home/proofuser"
                                }
                                .into(),
                                shell: "/bin/sh".into(),
                            }
                        };
                        let payload = user.encode().map_err(|_| TaskRuntimeError::Protocol);
                        match payload {
                            Ok(payload) => {
                                send_frame(&mut writer, FrameKind::Resolved, &payload).await
                            }
                            Err(error) => Err(error),
                        }
                    }
                };
                let _ = sent.send(result.map(|()| HelperExit {
                    is_success: state.is_status_success.get(),
                }));
            });
            Ok(HelperTransport {
                input: Box::new(input),
                output: Box::new(output),
                stderr: Box::new(tokio::io::empty()),
                completion: Box::pin(async move {
                    received.await.map_err(|_| TaskRuntimeError::Transport)?
                }),
                custody: Box::new(FakeCustody(job)),
            })
        })
    }
    fn delete<'a>(
        &'a self,
        target: &'a OwnedTaskIdentity,
    ) -> LocalBoxFuture<'a, Result<DeletionObservation, TaskRuntimeError>> {
        Box::pin(async move {
            // The current generation plus every superseded generation of the
            // recreate lineage are legitimate delete targets (predecessors are
            // addressed by ID at cleanup, never name-resolved).
            let known_current = self
                .state
                .identity
                .borrow()
                .as_ref()
                .map(|id| id.generation.clone());
            let in_lineage = target.generation == "fake-generation-1"
                || target.generation.starts_with("fake-recreation-");
            if known_current
                .as_ref()
                .is_some_and(|id| *id != target.generation)
                && !in_lineage
            {
                return Err(TaskRuntimeError::Identity);
            }
            self.state.deletes.set(self.state.deletes.get() + 1);
            self.state.deleted_targets.borrow_mut().push(target.clone());
            Ok(DeletionObservation { is_absent: true })
        })
    }
}
struct FakeCustody(tokio::task::JoinHandle<()>);
impl Drop for FakeCustody {
    fn drop(&mut self) {
        self.0.abort();
    }
}

async fn pause_native_restore(state: &State, boundary: NativeRestoreBoundary) {
    let pause = {
        let mut pending = state.native_restore_pause.borrow_mut();
        if pending
            .as_ref()
            .is_some_and(|pause| pause.boundary == boundary)
        {
            pending.take()
        } else {
            None
        }
    };
    if let Some(pause) = pause {
        let _ = pause.reached.send(());
        let _ = pause.release.await;
    }
}

async fn pause_private_root(state: &State, boundary: PrivateRootBoundary) {
    let pause = {
        let mut pending = state.private_root_pause.borrow_mut();
        if pending
            .as_ref()
            .is_some_and(|pause| pause.boundary == boundary)
        {
            pending.take()
        } else {
            None
        }
    };
    if let Some(pause) = pause {
        let _ = pause.reached.send(());
        let _ = pause.release.await;
    }
}

async fn serve(
    mut input: LocalReader,
    mut output: LocalWriter,
    state: &State,
) -> Result<(), TaskRuntimeError> {
    let first = read_frame(&mut input)
        .await?
        .ok_or(TaskRuntimeError::Protocol)?;
    match first.kind {
        FrameKind::Start => {
            let request =
                CommandRequest::decode(&first.payload).map_err(|_| TaskRuntimeError::Protocol)?;
            state.commands.borrow_mut().push(request.clone());
            let input_ordinal = state.command_stdin.borrow().len();
            state.command_stdin.borrow_mut().push(Vec::new());
            let script = state.queue.borrow_mut().pop_front().unwrap_or_default();
            let started = StartedIdentity {
                task: request.task,
                command: request.command,
                supervisor_pid: 10,
                supervisor_start: 100,
                leader_pid: 11,
                leader_start: 101,
            };
            send_frame(
                &mut output,
                FrameKind::Started,
                &started.encode().map_err(|_| TaskRuntimeError::Protocol)?,
            )
            .await?;
            if script.is_interactive {
                for chunk in script.stdout.chunks(task_protocol::MAX_FRAME_BYTES) {
                    send_frame(&mut output, FrameKind::Stdout, chunk).await?;
                }
            }
            let mut stopped = false;
            loop {
                let frame = read_frame(&mut input)
                    .await?
                    .ok_or(TaskRuntimeError::Protocol)?;
                match frame.kind {
                    FrameKind::Stdin => {
                        state.command_stdin.borrow_mut()[input_ordinal]
                            .extend_from_slice(&frame.payload);
                        if script.is_interactive {
                            send_frame(&mut output, FrameKind::Stdout, &frame.payload).await?;
                        }
                    }
                    FrameKind::StdinEof => break,
                    FrameKind::Stop => {
                        stopped = true;
                        break;
                    }
                    _ => return Err(TaskRuntimeError::Protocol),
                }
            }
            if script.is_held && !stopped {
                tokio::select! {
                    _ = state.release.notified() => {},
                    frame = read_frame(&mut input) => {
                        if frame?.is_some_and(|f| f.kind == FrameKind::Stop) { stopped = true; }
                        else { return Err(TaskRuntimeError::Protocol); }
                    },
                }
            }
            if stopped {
                state.stops.set(state.stops.get() + 1);
            }
            if !script.is_interactive {
                for chunk in script.stdout.chunks(task_protocol::MAX_FRAME_BYTES) {
                    send_frame(&mut output, FrameKind::Stdout, chunk).await?;
                }
            }
            if let Some(file) = script.stdout_file {
                use tokio::io::AsyncReadExt;
                let mut file = tokio::fs::File::from_std(
                    file.reopen().map_err(|_| TaskRuntimeError::Transport)?,
                );
                let mut bytes = [0; task_protocol::MAX_FRAME_BYTES];
                loop {
                    let count = file
                        .read(&mut bytes)
                        .await
                        .map_err(|_| TaskRuntimeError::Transport)?;
                    if count == 0 {
                        break;
                    }
                    send_frame(&mut output, FrameKind::Stdout, &bytes[..count]).await?;
                }
            }
            for chunk in script.stderr.chunks(task_protocol::MAX_FRAME_BYTES) {
                send_frame(&mut output, FrameKind::Stderr, chunk).await?;
            }
            if !script.omit_terminal {
                if !script.output_loss.is_empty() {
                    let loss = script
                        .output_loss
                        .encode()
                        .map_err(|_| TaskRuntimeError::Protocol)?;
                    send_frame(&mut output, FrameKind::OutputIncomplete, &loss).await?;
                }
                send_frame(
                    &mut output,
                    if stopped {
                        FrameKind::Settled
                    } else {
                        FrameKind::Exited
                    },
                    &if stopped { 137u32 } else { script.exit_code }.to_be_bytes(),
                )
                .await?;
            }
        }
        FrameKind::Export => {
            use sha2::{Digest, Sha256};
            let request = task_protocol::ExportRequest::decode(&first.payload)
                .map_err(|_| TaskRuntimeError::Protocol)?;
            state
                .exports
                .borrow_mut()
                .push((request.root.clone(), request.paths.clone()));
            let mut members = Vec::new();
            let mut bytes = Vec::new();
            for name in request.paths {
                let path = format!("{}/{}", request.root.trim_end_matches('/'), name);
                if let Some(content) = state.export_files.borrow().get(&path) {
                    members.push(task_protocol::TransferMember {
                        path: name,
                        kind: task_protocol::MemberKind::File,
                        mode: 0o600,
                        length: content.len() as u64,
                        sha256: Sha256::digest(content).into(),
                    });
                    bytes.extend_from_slice(content);
                }
            }
            send_frame(
                &mut output,
                FrameKind::TransferManifest,
                &task_protocol::encode_members(&members).map_err(|_| TaskRuntimeError::Protocol)?,
            )
            .await?;
            for chunk in bytes.chunks(task_protocol::MAX_FRAME_BYTES) {
                send_frame(&mut output, FrameKind::TransferData, chunk).await?;
            }
            send_frame(&mut output, FrameKind::TransferComplete, &[]).await?;
        }
        FrameKind::Install | FrameKind::InstallPrivateRoot => {
            use sha2::Digest;
            let request =
                InstallRequest::decode(&first.payload).map_err(|_| TaskRuntimeError::Protocol)?;
            if first.kind == FrameKind::InstallPrivateRoot {
                request
                    .validate_private_root()
                    .map_err(|_| TaskRuntimeError::Protocol)?;
                if state.live_roots.borrow().contains(&request.root) {
                    return Err(TaskRuntimeError::Refused);
                }
            }
            let total: u64 = request.members.iter().map(|member| member.length).sum();
            let mut bytes = Vec::new();
            while (bytes.len() as u64) < total {
                let frame = read_frame(&mut input)
                    .await?
                    .ok_or(TaskRuntimeError::Protocol)?;
                if frame.kind != FrameKind::TransferData {
                    return Err(TaskRuntimeError::Protocol);
                }
                bytes.extend(frame.payload);
            }
            if bytes.len() as u64 != total {
                return Err(TaskRuntimeError::Protocol);
            }
            let completed = read_frame(&mut input)
                .await?
                .ok_or(TaskRuntimeError::Protocol)?;
            if completed.kind != FrameKind::TransferComplete || !completed.payload.is_empty() {
                return Err(TaskRuntimeError::Protocol);
            }
            let root = request.root.clone();
            state.live_roots.borrow_mut().insert(root.clone());
            state.installs.borrow_mut().push((request, bytes));
            if first.kind == FrameKind::InstallPrivateRoot {
                pause_private_root(state, PrivateRootBoundary::BeforeReady).await;
                send_frame(&mut output, FrameKind::PrivateRootReady, &[]).await?;
                loop {
                    let control = read_frame(&mut input)
                        .await?
                        .ok_or(TaskRuntimeError::Protocol)?;
                    match control.kind {
                        FrameKind::Export => {
                            let request = task_protocol::ExportRequest::decode(&control.payload)
                                .map_err(|_| TaskRuntimeError::Protocol)?;
                            if request.root != root
                                || request.paths.is_empty()
                                || request.paths.iter().any(|path| path == ".")
                            {
                                return Err(TaskRuntimeError::Protocol);
                            }
                            let mut members = Vec::new();
                            let mut bytes = Vec::new();
                            let mut directories = BTreeSet::new();
                            let is_selected = |path: &str| {
                                request.paths.iter().any(|selected| {
                                    path == selected
                                        || path
                                            .strip_prefix(selected)
                                            .is_some_and(|suffix| suffix.starts_with('/'))
                                })
                            };
                            // The real helper inventories directory selections recursively.
                            // Match whole path components, not sibling/root lookalikes.
                            for (absolute, content) in state.export_files.borrow().iter() {
                                let Some(path) = absolute.strip_prefix(&format!("{root}/")) else {
                                    continue;
                                };
                                if is_selected(path) {
                                    for (index, _) in path.match_indices('/') {
                                        let parent = &path[..index];
                                        if is_selected(parent) {
                                            directories.insert(parent.to_owned());
                                        }
                                    }
                                    members.push(task_protocol::PrivateArchiveMember {
                                        member: task_protocol::TransferMember {
                                            path: path.to_owned(),
                                            kind: task_protocol::MemberKind::File,
                                            mode: 0o600,
                                            length: content.len() as u64,
                                            sha256: sha2::Sha256::digest(content).into(),
                                        },
                                        modified_seconds: 123,
                                        modified_nanoseconds: 456,
                                        uid: 0,
                                        gid: 0,
                                    });
                                    bytes.extend_from_slice(content);
                                }
                            }
                            for path in directories {
                                members.push(task_protocol::PrivateArchiveMember {
                                    member: task_protocol::TransferMember {
                                        path,
                                        kind: task_protocol::MemberKind::Dir,
                                        mode: 0o700,
                                        length: 0,
                                        sha256: [0; 32],
                                    },
                                    modified_seconds: 123,
                                    modified_nanoseconds: 456,
                                    uid: 0,
                                    gid: 0,
                                });
                            }
                            members.sort_by(|left, right| left.member.path.cmp(&right.member.path));
                            send_frame(
                                &mut output,
                                FrameKind::PrivateArchiveOmissions,
                                &task_protocol::encode_private_archive_omissions(&[])
                                    .map_err(|_| TaskRuntimeError::Protocol)?,
                            )
                            .await?;
                            send_frame(
                                &mut output,
                                FrameKind::PrivateArchiveManifest,
                                &task_protocol::encode_private_archive_members(&members)
                                    .map_err(|_| TaskRuntimeError::Protocol)?,
                            )
                            .await?;
                            for chunk in bytes.chunks(task_protocol::MAX_FRAME_BYTES) {
                                send_frame(&mut output, FrameKind::TransferData, chunk).await?;
                            }
                            pause_private_root(state, PrivateRootBoundary::ArchiveCompletion).await;
                            send_frame(&mut output, FrameKind::TransferComplete, &[]).await?;
                        }
                        FrameKind::RestorePrivateRoot => {
                            state
                                .native_restore_requests
                                .set(state.native_restore_requests.get() + 1);
                            let mut restored = Vec::new();
                            let mut contents = Vec::new();
                            let mut seen = std::collections::BTreeSet::new();
                            let mut aborted = false;
                            'restore: loop {
                                let frame = read_frame(&mut input)
                                    .await?
                                    .ok_or(TaskRuntimeError::Protocol)?;
                                if frame.kind == FrameKind::TransferComplete {
                                    break;
                                }
                                if frame.kind == FrameKind::Stop {
                                    aborted = true;
                                    break;
                                }
                                if frame.kind != FrameKind::PrivateArchiveManifest {
                                    return Err(TaskRuntimeError::Protocol);
                                }
                                let metadata =
                                    task_protocol::decode_private_archive_members(&frame.payload)
                                        .map_err(|_| TaskRuntimeError::Protocol)?;
                                if metadata.is_empty() {
                                    return Err(TaskRuntimeError::Protocol);
                                }
                                for member in metadata {
                                    if member.member.path == "."
                                        || !seen.insert(member.member.path.clone())
                                    {
                                        return Err(TaskRuntimeError::Protocol);
                                    }
                                    pause_native_restore(state, NativeRestoreBoundary::Payload)
                                        .await;
                                    let mut bytes = Vec::new();
                                    let mut remaining = member.member.length;
                                    while remaining != 0 {
                                        let data = read_frame(&mut input)
                                            .await?
                                            .ok_or(TaskRuntimeError::Protocol)?;
                                        if data.kind == FrameKind::Stop {
                                            aborted = true;
                                            break 'restore;
                                        }
                                        if data.kind != FrameKind::TransferData
                                            || data.payload.is_empty()
                                            || data.payload.len() as u64 > remaining
                                        {
                                            return Err(TaskRuntimeError::Protocol);
                                        }
                                        remaining -= data.payload.len() as u64;
                                        bytes.extend(data.payload);
                                    }
                                    if member.member.kind != task_protocol::MemberKind::Dir
                                        && <[u8; 32]>::from(sha2::Sha256::digest(&bytes))
                                            != member.member.sha256
                                    {
                                        return Err(TaskRuntimeError::Protocol);
                                    }
                                    contents.push(bytes);
                                    restored.push(member);
                                }
                            }
                            if aborted {
                                send_frame(&mut output, FrameKind::Failed, &[]).await?;
                            } else {
                                {
                                    let mut files = state.export_files.borrow_mut();
                                    for (metadata, bytes) in restored.iter().zip(contents) {
                                        if metadata.member.kind != task_protocol::MemberKind::Dir {
                                            files.insert(
                                                format!("{root}/{}", metadata.member.path),
                                                bytes,
                                            );
                                        }
                                    }
                                }
                                state.native_restored_members.borrow_mut().push(restored);
                                pause_native_restore(state, NativeRestoreBoundary::Completion)
                                    .await;
                                send_frame(&mut output, FrameKind::TransferComplete, &[]).await?;
                            }
                        }
                        FrameKind::RetirePrivateRoot => {
                            state
                                .private_root_retirements
                                .set(state.private_root_retirements.get() + 1);
                            pause_private_root(state, PrivateRootBoundary::Retirement).await;
                            state.live_roots.borrow_mut().remove(&root);
                            let prefix = format!("{root}/");
                            state
                                .export_files
                                .borrow_mut()
                                .retain(|path, _| path != &root && !path.starts_with(&prefix));
                            break;
                        }
                        _ => return Err(TaskRuntimeError::Protocol),
                    }
                }
            }
            if first.kind == FrameKind::Install {
                while state.is_install_held.get() {
                    state.install_release.notified().await;
                }
            }
            send_frame(&mut output, FrameKind::TransferComplete, &[]).await?;
        }
        FrameKind::Resolve => {
            let request =
                ResolveRequest::decode(&first.payload).map_err(|_| TaskRuntimeError::Protocol)?;
            let (uid, gid) = if request.name == "root" || request.name == "0" {
                (0, 0)
            } else if request.name == "alice" || request.name == "1000" {
                (1000, 1000)
            } else {
                return Err(TaskRuntimeError::Admission);
            };
            let user = ResolvedUser {
                uid,
                gid,
                groups: vec![],
                home: if uid == 0 { "/root" } else { "/home/proofuser" }.into(),
                shell: "/bin/sh".into(),
            };
            send_frame(
                &mut output,
                FrameKind::Resolved,
                &user.encode().map_err(|_| TaskRuntimeError::Protocol)?,
            )
            .await?;
        }
        _ => return Err(TaskRuntimeError::Protocol),
    }
    Ok(())
}
