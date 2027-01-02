// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Docker command request/response contracts: build/create/start/exec/copy/remove, sessions, retained output, adapter processes.

use crate::execution::contracts::adapter_supervision::{
    AdapterExit, AdapterProcess, AdapterSupervisionError, CancelReason,
};

use super::*;

/// A redacted Docker image-build request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DockerBuildRequest {
    pub(super) public_arguments: Vec<String>,
    network_lease: Option<String>,
    pub(super) deadline: Option<Duration>,
}

impl DockerBuildRequest {
    /// Creates a request from non-secret Docker arguments.
    pub fn new(arguments: impl IntoIterator<Item = impl Into<String>>) -> Self {
        Self {
            public_arguments: arguments.into_iter().map(Into::into).collect(),
            network_lease: None,
            deadline: None,
        }
    }

    /// Returns Docker arguments that may appear in diagnostics.
    pub fn public_arguments(&self) -> &[String] {
        &self.public_arguments
    }

    /// Associates the build with its provider-managed network lease.
    pub fn with_network_lease(mut self, network_lease: impl Into<String>) -> Self {
        self.network_lease = Some(network_lease.into());
        self
    }

    /// Returns the provider-managed network lease, when the build requires one.
    pub fn network_lease(&self) -> Option<&str> {
        self.network_lease.as_deref()
    }

    /// Bounds the host Docker build operation.
    pub fn with_deadline(mut self, deadline: Duration) -> Self {
        self.deadline = Some(deadline);
        self
    }

    /// Returns the host build deadline when the plan configures one.
    pub const fn deadline(&self) -> Option<Duration> {
        self.deadline
    }
}

/// A redacted Docker image-push request.
///
/// Publication pushes a locally built image to the registry reference the
/// prepared-registry contract will bind it to. The credential is never an
/// argument: the caller supplies an explicit `DOCKER_CONFIG` directory, so the
/// value stays out of argv, diagnostics and retained artifacts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DockerPushRequest {
    pub(super) public_arguments: Vec<String>,
    pub(super) deadline: Option<Duration>,
    /// Directory holding the explicit `config.json` the push authenticates
    /// with. A path, never a credential value: the runner sets `DOCKER_CONFIG`
    /// to it, so no secret enters argv, diagnostics or retained artifacts.
    pub(super) docker_config: Option<std::path::PathBuf>,
}

impl DockerPushRequest {
    /// Creates a request from non-secret Docker arguments.
    pub fn new(arguments: impl IntoIterator<Item = impl Into<String>>) -> Self {
        Self {
            public_arguments: arguments.into_iter().map(Into::into).collect(),
            deadline: None,
            docker_config: None,
        }
    }

    /// Returns Docker arguments that may appear in diagnostics.
    pub fn public_arguments(&self) -> &[String] {
        &self.public_arguments
    }

    /// Binds the explicit credential directory the push authenticates with.
    pub fn with_docker_config(mut self, directory: impl Into<std::path::PathBuf>) -> Self {
        self.docker_config = Some(directory.into());
        self
    }

    /// Returns the explicit credential directory, when one is bound.
    pub fn docker_config(&self) -> Option<&std::path::Path> {
        self.docker_config.as_deref()
    }

    /// Bounds the host Docker push operation.
    pub fn with_deadline(mut self, deadline: Duration) -> Self {
        self.deadline = Some(deadline);
        self
    }

    /// Returns the host push deadline when the plan configures one.
    pub const fn deadline(&self) -> Option<Duration> {
        self.deadline
    }
}

/// Publication tags a locally held image at the registry reference it is about
/// to push. A prebuilt or overridden task image arrives under its own upstream
/// name, so the published reference has to be attached before the push; the
/// operation is daemon-local and carries no credential.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DockerTagRequest {
    pub(super) public_arguments: Vec<String>,
    pub(super) deadline: Option<Duration>,
}

impl DockerTagRequest {
    /// Creates a request from non-secret Docker arguments.
    pub fn new(arguments: impl IntoIterator<Item = impl Into<String>>) -> Self {
        Self {
            public_arguments: arguments.into_iter().map(Into::into).collect(),
            deadline: None,
        }
    }

    /// Returns Docker arguments that may appear in diagnostics.
    pub fn public_arguments(&self) -> &[String] {
        &self.public_arguments
    }

    /// Bounds the host Docker tag operation.
    pub fn with_deadline(mut self, deadline: Duration) -> Self {
        self.deadline = Some(deadline);
        self
    }

    /// Returns the host tag deadline when the plan configures one.
    pub const fn deadline(&self) -> Option<Duration> {
        self.deadline
    }
}

/// A redacted Docker container-create request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DockerCreateRequest {
    pub(super) public_arguments: Vec<String>,
    network_lease: Option<String>,
    pub(super) deadline: Option<Duration>,
    pub(super) creation_target: Option<String>,
    pub(super) creation_phase: Option<EvalExecutionPhase>,
}

impl DockerCreateRequest {
    /// Creates a request from non-secret Docker arguments.
    pub fn new(arguments: impl IntoIterator<Item = impl Into<String>>) -> Self {
        Self {
            public_arguments: arguments.into_iter().map(Into::into).collect(),
            network_lease: None,
            deadline: None,
            creation_target: None,
            creation_phase: None,
        }
    }

    /// Returns Docker arguments that may appear in diagnostics.
    pub fn public_arguments(&self) -> &[String] {
        &self.public_arguments
    }

    /// Associates the container with its provider-managed network lease.
    pub fn with_network_lease(mut self, network_lease: impl Into<String>) -> Self {
        self.network_lease = Some(network_lease.into());
        self
    }

    /// Returns the provider-managed network lease, when the container requires one.
    pub fn network_lease(&self) -> Option<&str> {
        self.network_lease.as_deref()
    }

    /// Bounds container creation by the enclosing phase deadline.
    pub fn with_deadline(mut self, deadline: Duration) -> Self {
        self.deadline = Some(deadline);
        self
    }

    /// Returns the host creation deadline when one is configured.
    pub const fn deadline(&self) -> Option<Duration> {
        self.deadline
    }

    /// Identifies a bounded create so its exact resource can be compensated if
    /// the Docker client times out after the daemon has accepted the request.
    pub fn with_creation_identity(
        mut self,
        target: impl Into<String>,
        phase: EvalExecutionPhase,
    ) -> Self {
        self.creation_target = Some(target.into());
        self.creation_phase = Some(phase);
        self
    }

    /// Returns the exact container name that must be compensated on timeout.
    pub fn creation_target(&self) -> Option<&str> {
        self.creation_target.as_deref()
    }

    /// Returns the phase that owns this bounded create.
    pub const fn creation_phase(&self) -> Option<EvalExecutionPhase> {
        self.creation_phase
    }
}

/// A Docker container-start request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DockerStartRequest {
    pub(super) container: String,
    pub(super) deadline: Option<Duration>,
}

impl DockerStartRequest {
    /// Creates a container-start request.
    pub fn new(container: impl Into<String>) -> Self {
        Self {
            container: container.into(),
            deadline: None,
        }
    }

    /// Returns the container identifier.
    pub fn container(&self) -> &str {
        &self.container
    }

    /// Bounds container startup by the enclosing phase deadline.
    pub fn with_deadline(mut self, deadline: Duration) -> Self {
        self.deadline = Some(deadline);
        self
    }

    /// Returns the host startup deadline when one is configured.
    pub const fn deadline(&self) -> Option<Duration> {
        self.deadline
    }
}

/// A Docker command execution request whose secrets cannot be rendered.
#[derive(Debug)]
pub struct DockerExecRequest {
    pub(super) container: String,
    pub(super) public_arguments: Vec<String>,
    pub(super) public_environment: BTreeMap<EnvName, String>,
    pub(super) secret_environment: BTreeMap<EnvName, SecretValue>,
    pub(super) phase: EvalExecutionPhase,
    pub(super) user: Option<String>,
    pub(super) workdir: Option<String>,
    network_lease: String,
    pub(super) deadline: Option<Duration>,
}

/// Bounded outcome of one Docker command whose container exit status is meaningful to a caller.
#[derive(Debug, PartialEq, Eq)]
pub struct DockerExecOutput {
    pub(super) exit_code: i32,
    pub(super) stdout: Vec<u8>,
    pub(super) stderr: Vec<u8>,
    is_timed_out: bool,
}

impl DockerExecOutput {
    /// Retains the bounded process outcome without interpreting either output stream.
    pub fn new(exit_code: i32, stdout: Vec<u8>, stderr: Vec<u8>) -> Self {
        Self {
            exit_code,
            stdout,
            stderr,
            is_timed_out: false,
        }
    }

    /// Retains a command timeout only after remote termination has been proven.
    pub fn command_timeout(stdout: Vec<u8>, stderr: Vec<u8>) -> Self {
        Self {
            exit_code: 124,
            stdout,
            stderr,
            is_timed_out: true,
        }
    }

    /// Distinguishes a recovered deadline from an ordinary process exit 124.
    pub const fn is_timed_out(&self) -> bool {
        self.is_timed_out
    }

    /// Returns the task process exit status.
    pub const fn exit_code(&self) -> i32 {
        self.exit_code
    }

    /// Returns bounded standard output bytes.
    pub fn stdout(&self) -> &[u8] {
        &self.stdout
    }

    /// Returns bounded standard error bytes.
    pub fn stderr(&self) -> &[u8] {
        &self.stderr
    }
}

/// Cumulative bounded output from one still-running or authenticated exited command.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DockerCommandObservation {
    /// The original command is still running; no exit status is implied.
    Running {
        /// Bounded cumulative standard output.
        stdout: RetainedOutputStream,
        /// Bounded cumulative standard error.
        stderr: RetainedOutputStream,
    },
    /// The original host client and protected completion stream both finished.
    Exited {
        /// Authenticated authored command exit status.
        exit_code: i32,
        /// Bounded cumulative standard output.
        stdout: RetainedOutputStream,
        /// Bounded cumulative standard error.
        stderr: RetainedOutputStream,
    },
}

/// Owned supervision of one command across model turns and observation timeouts.
///
/// This worker-local, non-`Send` capability and its futures must be driven on a
/// `tokio::task::LocalSet`. The native CLI eval driver provides that executor
/// (`aiperf`'s eval driver, `eval::run`); providers can keep an owned local
/// supervisor alive between observations.
#[async_trait(?Send)]
pub trait DockerCommandSession {
    /// Waits at most this budget without terminating the command. Cancelling this
    /// future must not cancel the supervisor or reset its original deframer.
    async fn observe(
        &mut self,
        wait: Duration,
    ) -> Result<DockerCommandObservation, EvalExecutionError>;

    /// Terminates the recorded group and proves original authenticated completion
    /// before the task container can be reused. Cancelling this wait leaves cleanup owned.
    async fn settle(&mut self) -> Result<(), EvalExecutionError>;
}

/// Worker-local provider future that starts an owned continuing command session.
pub type DockerCommandSessionStartFuture<'a> =
    Pin<Box<dyn Future<Output = Result<Box<dyn DockerCommandSession>, EvalExecutionError>> + 'a>>;

/// One verifier output stream retained for the trial record.
///
/// Diagnostic only: retention never fails or changes the verifier outcome. It
/// keeps the exact first [`Self::HEAD_BYTES`] and last [`Self::TAIL_BYTES`]
/// bytes, so a test runner's trailing summary survives a verbose run, and
/// counts every observed byte so any omission is explicit rather than silent.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RetainedOutputStream {
    head: Vec<u8>,
    tail: std::collections::VecDeque<u8>,
    observed_bytes: u64,
    is_withheld: bool,
    is_redacted: bool,
}

impl RetainedOutputStream {
    /// Bytes retained from the start of the stream.
    pub const HEAD_BYTES: usize = 64 * 1024;
    /// Bytes retained from the end of the stream.
    pub const TAIL_BYTES: usize = 448 * 1024;

    /// Appends observed bytes, keeping only the bounded head and tail. A
    /// withheld stream keeps counting but never retains content again.
    ///
    /// Retention assumes every push precedes the single `Self::rewrite`:
    /// the engine pushes the whole stream and redacts once at its end. A
    /// caller that pushed after a successful rewrite would retain unredacted
    /// bytes, and because [`Self::omitted_bytes`] is computed from raw
    /// head/tail positions its accounting and [`Self::omitted_at`] could then
    /// misstate the retained layout. Production never does this.
    pub fn push(&mut self, mut bytes: &[u8]) {
        self.observed_bytes = self.observed_bytes.saturating_add(bytes.len() as u64);
        if self.is_withheld {
            return;
        }
        let head_room = Self::HEAD_BYTES.saturating_sub(self.head.len());
        let (head, rest) = bytes.split_at(head_room.min(bytes.len()));
        self.head.extend_from_slice(head);
        bytes = rest;
        if bytes.len() >= Self::TAIL_BYTES {
            self.tail.clear();
            bytes = &bytes[bytes.len() - Self::TAIL_BYTES..];
        }
        let overflow = (self.tail.len() + bytes.len()).saturating_sub(Self::TAIL_BYTES);
        self.tail.drain(..overflow);
        self.tail.extend(bytes);
    }

    /// Rewrites the retained head and tail (for example, secret redaction).
    ///
    /// The closure receives the head, the tail and whether omitted bytes sit
    /// between them; without an omission the two are one contiguous run.
    /// `None` withholds the stream's content while keeping its byte accounting.
    /// A rewrite may change the retained length (a redaction marker is longer
    /// or shorter than what it replaces), so afterwards `retained().len()`
    /// need not equal `observed_bytes - omitted_bytes`.
    pub fn rewrite(
        &mut self,
        rewrite: impl FnOnce(Vec<u8>, Vec<u8>, bool) -> Option<(Vec<u8>, Vec<u8>)>,
    ) {
        let is_cut = self.omitted_bytes() > 0;
        let before = self.retained();
        let head = std::mem::take(&mut self.head);
        let tail = std::mem::take(&mut self.tail).into();
        match rewrite(head, tail, is_cut) {
            Some((head, tail)) if !self.is_withheld => {
                self.head = head;
                self.tail = tail.into();
                self.is_redacted = self.retained() != before;
            }
            _ => self.is_withheld = true,
        }
    }

    /// Retained bytes in stream order: the head, then the tail.
    pub fn retained(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(self.head.len() + self.tail.len());
        bytes.extend_from_slice(&self.head);
        bytes.extend(self.tail.iter());
        bytes
    }

    /// Total bytes the verifier wrote to this stream.
    pub const fn observed_bytes(&self) -> u64 {
        self.observed_bytes
    }

    /// Observed bytes never retained: those between the head and the tail, or
    /// every observed byte once withheld. Counted before any rewrite.
    pub fn omitted_bytes(&self) -> u64 {
        if self.is_withheld {
            return self.observed_bytes;
        }
        let raw = (Self::HEAD_BYTES as u64).saturating_add(Self::TAIL_BYTES as u64);
        self.observed_bytes.saturating_sub(raw)
    }

    /// Offset into [`Self::retained`] where omitted bytes would have been.
    pub fn omitted_at(&self) -> Option<usize> {
        (!self.is_withheld && self.omitted_bytes() > 0).then_some(self.head.len())
    }

    /// Whether content was withheld because it could not be safely rewritten.
    pub const fn is_withheld(&self) -> bool {
        self.is_withheld
    }

    /// Whether a rewrite (secret redaction) changed the retained bytes. Only
    /// when this is false and nothing was withheld does
    /// `observed_bytes == retained().len() + omitted_bytes` hold exactly.
    pub const fn is_redacted(&self) -> bool {
        self.is_redacted
    }
}

/// Bounded verifier stdout and stderr retained beside a scored outcome.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RetainedVerifierOutput {
    /// Retained verifier standard output.
    pub stdout: RetainedOutputStream,
    /// Retained verifier standard error.
    pub stderr: RetainedOutputStream,
}

/// A verifier exit status with whatever output the provider could retain.
#[derive(Debug, PartialEq, Eq)]
pub struct RetainedVerifierExec {
    pub(super) exit_code: i32,
    pub(super) output: Option<RetainedVerifierOutput>,
}

impl RetainedVerifierExec {
    /// Pairs an inspected verifier status with retained output, if any.
    pub fn new(exit_code: i32, output: Option<RetainedVerifierOutput>) -> Self {
        Self { exit_code, output }
    }

    /// Returns the inspected verifier exit status.
    pub const fn exit_code(&self) -> i32 {
        self.exit_code
    }

    /// Consumes the result into its status and retained output.
    pub fn into_parts(self) -> (i32, Option<RetainedVerifierOutput>) {
        (self.exit_code, self.output)
    }
}

/// Identifies one labelled task container for a streaming `docker exec -i` client.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DockerAdapterSpawnerRequest {
    pub(super) container: String,
    pub(super) project: ComposeProjectId,
    pub(super) user: Option<String>,
    pub(super) workdir: Option<String>,
    pub(super) admitted_driver: Option<(String, String)>,
    shared_task_container: bool,
}

impl DockerAdapterSpawnerRequest {
    /// Binds a streaming adapter to one container resolved from its owning project.
    pub fn new(
        container: impl Into<String>,
        project: ComposeProjectId,
    ) -> Result<Self, EvalExecutionError> {
        let container = container.into();
        if container.trim().is_empty() {
            return Err(EvalExecutionError::InvalidRecipe("adapter container"));
        }
        Ok(Self {
            container,
            project,
            user: None,
            workdir: None,
            admitted_driver: None,
            shared_task_container: false,
        })
    }

    pub fn admitted_driver(&self) -> Option<&(String, String)> {
        self.admitted_driver.as_ref()
    }

    /// Pins the container user for every adapter child spawned through this lease.
    pub fn with_user(mut self, user: Option<&str>) -> Self {
        self.user = user.map(ToOwned::to_owned);
        self
    }

    /// Pins the container workdir for every adapter child spawned through this lease.
    pub fn with_workdir(mut self, workdir: Option<&str>) -> Self {
        self.workdir = workdir.map(ToOwned::to_owned);
        self
    }

    /// Marks that the spawned adapter execs into the main task container, whose
    /// exact teardown the owning capture lease already performs with generation
    /// proofs; the adapter lease must not docker-kill it.
    pub fn with_shared_task_container(mut self, shared: bool) -> Self {
        self.shared_task_container = shared;
        self
    }

    /// Whether the adapter execs into the shared main task container.
    pub fn shares_task_container(&self) -> bool {
        self.shared_task_container
    }

    /// Borrows the previously labelled task container identity.
    pub fn container(&self) -> &str {
        &self.container
    }

    /// Borrows the project whose ownership labels selected this container.
    pub fn project(&self) -> &ComposeProjectId {
        &self.project
    }

    /// Borrows the requested user, if any.
    pub fn user(&self) -> Option<&str> {
        self.user.as_deref()
    }

    /// Borrows the requested workdir, if any.
    pub fn workdir(&self) -> Option<&str> {
        self.workdir.as_deref()
    }
}

/// A task-owned remote container lease for one supervised adapter client.
///
/// The lease is deliberately separate from the local `docker exec` client:
/// closing that client alone does not stop code already running in the task
/// container. Implementations must terminate only the previously validated
/// task-owned container represented by this lease.
#[async_trait(?Send)]
pub trait DockerAdapterLease {
    /// Terminates the exact task-owned remote container within the supplied budget.
    async fn terminate(&self, deadline: Duration) -> Result<(), AdapterSupervisionError>;
    /// Starts best-effort termination when `Drop` cannot await the provider.
    fn fence(&self);
    /// Whether the adapter execs into the shared main task container, whose
    /// teardown the owning capture lease performs with generation proofs. A
    /// shared lease must never docker-kill the container; instead its reap
    /// closes the exec client's stdin to force remote EOF and bounds its wait.
    fn is_shared_task_container(&self) -> bool {
        false
    }
}

/// Couples a local streaming client to its exact task-owned remote container lease.
///
/// A remote termination is required before this wrapper allows the local client
/// to report `Reaped`, so fencing only the host-side `docker exec` process can
/// never leave its remote adapter runnable.
pub struct DockerAdapterProcess {
    client: Box<dyn AdapterProcess>,
    lease: Rc<dyn DockerAdapterLease>,
    has_terminated_remote: bool,
}

/// Upper bound on a shared-container reap. The remote side of a shared exec is
/// owned by the capture lease (never docker-killed here), so a hung exec client
/// must not block the full agent budget: the reap closes the client's stdin to
/// force remote EOF, then waits at most this short bound before reporting the
/// fast typed failure.
pub(super) const SHARED_CONTAINER_REAP_BOUND: Duration = Duration::from_secs(10);

impl DockerAdapterProcess {
    /// Binds one local streaming client to its validated task-owned container lease.
    pub fn new(client: Box<dyn AdapterProcess>, lease: Rc<dyn DockerAdapterLease>) -> Self {
        Self {
            client,
            lease,
            has_terminated_remote: false,
        }
    }

    async fn terminate_remote(
        &mut self,
        deadline: Duration,
    ) -> Result<(), AdapterSupervisionError> {
        if self.has_terminated_remote {
            return Ok(());
        }
        self.lease.terminate(deadline).await?;
        self.has_terminated_remote = true;
        Ok(())
    }
}

#[async_trait(?Send)]
impl AdapterProcess for DockerAdapterProcess {
    async fn write_frame(
        &mut self,
        frame: &[u8],
        deadline: Duration,
    ) -> Result<(), AdapterSupervisionError> {
        self.client.write_frame(frame, deadline).await
    }

    async fn read_stdout_frame(
        &mut self,
        max_bytes: usize,
        deadline: Duration,
    ) -> Result<Vec<u8>, AdapterSupervisionError> {
        self.client.read_stdout_frame(max_bytes, deadline).await
    }

    async fn drain_stderr(&mut self, max_bytes: usize) -> Result<Vec<u8>, AdapterSupervisionError> {
        self.client.drain_stderr(max_bytes).await
    }

    async fn cancel(
        &mut self,
        reason: CancelReason,
        deadline: Duration,
    ) -> Result<(), AdapterSupervisionError> {
        let client = self.client.cancel(reason, deadline).await;
        let remote = self.terminate_remote(deadline).await;
        match (client, remote) {
            (Ok(()), Ok(())) => Ok(()),
            (Err(error), Ok(())) | (Ok(()), Err(error)) => Err(error),
            (Err(primary), Err(recovery)) => Err(AdapterSupervisionError::Recovery {
                primary: Box::new(primary),
                recovery: Box::new(recovery),
            }),
        }
    }

    async fn reap(&mut self, deadline: Duration) -> Result<AdapterExit, AdapterSupervisionError> {
        self.terminate_remote(deadline).await?;
        if self.lease.is_shared_task_container() {
            // The shared main container is owned by the capture lease and must
            // never be docker-killed here. Close the exec client's stdin so the
            // remote side observes EOF and can exit on its own, then wait a
            // short bound for a natural exit so its status code names the
            // attach failure (126/127 = exec refused, nonzero = started then
            // died). A still-attached exec falls back to a bounded reap so it
            // drains fast instead of blocking the full agent budget.
            self.client.close_stdin().await?;
            let bound = deadline.min(SHARED_CONTAINER_REAP_BOUND);
            if let Some(status) = self.client.await_exit(bound).await? {
                return Ok(AdapterExit::Exited {
                    status: Some(status),
                });
            }
            return self.client.reap(bound).await;
        }
        self.client.reap(deadline).await
    }

    fn fence(&mut self) {
        self.client.fence();
        self.lease.fence();
    }
}

impl DockerExecRequest {
    /// Creates a command request with literal and secret environments kept separate.
    pub fn new(
        container: impl Into<String>,
        arguments: impl IntoIterator<Item = impl Into<String>>,
        public_environment: BTreeMap<EnvName, String>,
        secret_environment: BTreeMap<EnvName, SecretValue>,
    ) -> Self {
        Self {
            container: container.into(),
            public_arguments: arguments.into_iter().map(Into::into).collect(),
            public_environment,
            secret_environment,
            phase: EvalExecutionPhase::Agent,
            user: None,
            workdir: None,
            network_lease: String::new(),
            deadline: None,
        }
    }

    /// Returns the container identifier.
    pub fn container(&self) -> &str {
        &self.container
    }

    /// Returns non-secret command arguments.
    pub fn public_arguments(&self) -> &[String] {
        &self.public_arguments
    }

    /// Returns literal environment bindings.
    pub fn public_environment(&self) -> &BTreeMap<EnvName, String> {
        &self.public_environment
    }

    /// Returns secret environment variable names without their values.
    pub fn secret_names(&self) -> Vec<&str> {
        self.secret_environment.keys().map(String::as_str).collect()
    }

    /// Adds the resolved phase policy to this execution request.
    pub fn with_phase(
        mut self,
        phase: EvalExecutionPhase,
        user: Option<&str>,
        workdir: Option<&str>,
        network_lease: impl Into<String>,
        deadline: Option<Duration>,
    ) -> Self {
        self.phase = phase;
        self.user = user.map(ToOwned::to_owned);
        self.workdir = workdir.map(ToOwned::to_owned);
        self.network_lease = network_lease.into();
        self.deadline = deadline;
        self
    }

    /// Returns the command phase this request belongs to.
    pub const fn phase(&self) -> EvalExecutionPhase {
        self.phase
    }

    /// Returns the authored effective user, if one was supplied.
    pub fn user(&self) -> Option<&str> {
        self.user.as_deref()
    }

    /// Returns the resolved working directory, if one was supplied.
    pub fn workdir(&self) -> Option<&str> {
        self.workdir.as_deref()
    }

    /// Returns the provider-managed network lease for this phase.
    pub fn network_lease(&self) -> &str {
        &self.network_lease
    }

    /// Returns the optional phase command deadline.
    pub const fn deadline(&self) -> Option<Duration> {
        self.deadline
    }

    pub fn secret_environment(&self) -> &BTreeMap<EnvName, SecretValue> {
        &self.secret_environment
    }
}

/// A Docker copy request containing only safe public arguments.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DockerCopyRequest {
    pub(super) public_arguments: Vec<String>,
    pub(super) deadline: Option<Duration>,
    task_target: Option<String>,
}

impl DockerCopyRequest {
    pub fn task_target(&self) -> Option<&str> {
        self.task_target.as_deref()
    }

    /// Creates a copy request from non-secret Docker arguments.
    pub fn new(arguments: impl IntoIterator<Item = impl Into<String>>) -> Self {
        Self {
            public_arguments: arguments.into_iter().map(Into::into).collect(),
            deadline: None,
            task_target: None,
        }
    }

    /// Returns Docker arguments that may appear in diagnostics.
    pub fn public_arguments(&self) -> &[String] {
        &self.public_arguments
    }

    pub fn with_task_target(mut self, container: &str) -> Self {
        self.task_target = Some(container.to_owned());
        self
    }

    /// Bounds host file transfer by the enclosing phase deadline.
    pub fn with_deadline(mut self, deadline: Duration) -> Self {
        self.deadline = Some(deadline);
        self
    }

    /// Returns the host transfer deadline when one is configured.
    pub const fn deadline(&self) -> Option<Duration> {
        self.deadline
    }
}

/// A Docker container or image removal request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DockerRemoveRequest {
    pub(super) public_arguments: Vec<String>,
    pub(super) deadline: Option<Duration>,
    owned_image_trial: Option<String>,
}

impl DockerRemoveRequest {
    /// Creates a removal request from non-secret Docker arguments.
    pub fn new(arguments: impl IntoIterator<Item = impl Into<String>>) -> Self {
        Self {
            public_arguments: arguments.into_iter().map(Into::into).collect(),
            deadline: None,
            owned_image_trial: None,
        }
    }

    /// Returns Docker arguments that may appear in diagnostics.
    pub fn public_arguments(&self) -> &[String] {
        &self.public_arguments
    }

    /// Removes only a trial-labelled exact tag, never an image ID.
    pub fn owned_image_tag(tag: &str, trial: &str) -> Self {
        let mut request = Self::new(["image", "rm", "--no-prune", tag]);
        request.owned_image_trial = Some(trial.to_owned());
        request
    }

    /// Returns the label value required before this tag may be removed.
    pub fn owned_image_trial(&self) -> Option<&str> {
        self.owned_image_trial.as_deref()
    }

    /// Bounds this exact-resource removal operation.
    pub fn with_deadline(mut self, deadline: Duration) -> Self {
        self.deadline = Some(deadline);
        self
    }

    /// Returns the removal deadline, if one was configured.
    pub const fn deadline(&self) -> Option<Duration> {
        self.deadline
    }
}
