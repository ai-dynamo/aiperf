// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The Docker [`AgentEnvironmentFactory`]: one sealed task container per
//! environment, opened over the merged per-call command authority.
//!
//! Construction is the command-authority preflight: when the static helper
//! bytes are empty (the
//! degraded build), [`DockerAgentEnvironmentFactory::new`] fails with
//! [`EnvironmentError::CommandAuthorityUnavailable`] before any trial or
//! container exists — without it, every command would refuse as
//! `TerminalUncertainty` and the run would burn trials before saying why.
//!
//! Every created container carries the run label
//! (`aiperf.agent.environment.run`) and the worker label
//! (`aiperf.agent.environment.worker`), so eval's teardown/resume label sweep
//! — and this factory's [`AgentEnvironmentFactory::sweep`] — remain the
//! orphan backstop behind the reaper's bounded queue.

use crate::execution::contracts::execution::RUN_LABEL;
use std::cell::Cell;
use std::rc::Rc;
#[cfg(test)]
use std::sync::Arc;
use std::thread::sleep;
use std::time::Duration;

use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;
use aiperf_engine::kernel::agent::admission::PROBE_TIMEOUT_NS;
use aiperf_workloads::agent::api::environment::{
    AgentEnvironment, AgentEnvironmentFactory, AgentEnvironmentGuard, EnvLabel, EnvironmentError,
    EnvironmentMetadata, EnvironmentOpenContext, ResolvedEnvironmentSpec,
};
use aiperf_workloads::agent::api::tool::ToolDispatcher;
use async_trait::async_trait;

use crate::docker::environment_docker::sandbox_dispatcher::{
    SandboxToolDispatcher, SandboxToolDispatcherConfig,
};
use crate::docker::runtime::{
    classify_invisible_bind_source, material_root_override, trial_tempdir_in,
};
use crate::docker::{
    DockerCliRuntime, append_authority_mounts, append_workspace_bind, command_authority_available,
};
use crate::execution::Deadline;
#[cfg(test)]
use crate::execution::contracts::execution::DockerCommandCleanupFence;
use crate::execution::contracts::execution::{
    ContainerLabelProbe, DockerCreateRequest, DockerRemoveRequest, DockerRuntime,
    DockerStartRequest,
};
use crate::model::wire::execution_error::{EvalExecutionError, EvalExecutionPhase};

/// The per-worker label key, for diagnostics only.
const WORKER_LABEL: &str = "aiperf.agent.environment.worker";
/// The composed container name stays well inside daemon path limits.
const MAX_CONTAINER_NAME_LEN: usize = 200;
/// The worker id is a name component; keep it short enough for the label.
const MAX_WORKER_ID_LEN: usize = 32;

/// Executes the provider's synchronous lifecycle calls off the worker's
/// LocalSet.
///
/// The production provider is the host Docker CLI: it is stateless over a
/// fresh real clock, so each call constructs it on the blocking thread (the
/// worker's `Rc<dyn Clock>` is `!Send` and cannot cross). Blocking the worker
/// on a multi-second `docker create`/`rm` would stall the whole LocalSet and
/// defeat the reaper's clock bound, which can no longer interrupt the call.
/// An injected provider's calls run inline on the worker instead; the CLI
/// constructor is the production path.
#[derive(Clone)]
pub(crate) enum LifecycleBackend {
    /// The host Docker CLI provider, constructed per call on the blocking
    /// thread.
    Cli,
    /// An injected provider runs inline on the worker (tests, specialists).
    Inline(Rc<dyn DockerRuntime>),
    /// Test hook: a fake provider constructed on the blocking thread, so the
    /// cancellation-safety machinery is exercisable without a daemon.
    #[cfg(any(test, feature = "test-util"))]
    BlockingFake(std::sync::Arc<dyn Fn() -> Box<dyn DockerRuntime> + Send + Sync>),
}

#[derive(Clone)]
pub(crate) struct LifecycleExec {
    backend: LifecycleBackend,
}

impl LifecycleExec {
    /// Lifecycle execution over an injected provider, inline on the worker
    /// (the sandbox dispatcher's staged-payload copies in tests).
    #[cfg(test)]
    pub(crate) fn inline(runtime: Rc<dyn DockerRuntime>) -> Self {
        Self {
            backend: LifecycleBackend::Inline(runtime),
        }
    }

    fn is_cli_backed(&self) -> bool {
        matches!(self.backend, LifecycleBackend::Cli)
    }

    pub(crate) async fn call<F, T>(&self, f: F) -> Result<T, EvalExecutionError>
    where
        F: FnOnce(&dyn DockerRuntime) -> Result<T, EvalExecutionError> + Send + 'static,
        T: Send + 'static,
    {
        match &self.backend {
            LifecycleBackend::Inline(runtime) => f(runtime.as_ref()),
            LifecycleBackend::Cli => Self::join(
                tokio::task::spawn_blocking(move || {
                    f(&DockerCliRuntime::agent_environment_runtime(
                        RealClock::new(),
                    ))
                })
                .await,
            ),
            #[cfg(any(test, feature = "test-util"))]
            LifecycleBackend::BlockingFake(construct) => {
                let construct = construct.clone();
                Self::join(tokio::task::spawn_blocking(move || f(construct().as_ref())).await)
            }
        }
    }

    /// Runs one non-provider blocking step (staging writes) off the LocalSet
    /// on the CLI path, inline for injected providers.
    async fn offload<F, T>(&self, f: F) -> Result<T, EnvironmentError>
    where
        F: FnOnce() -> Result<T, EnvironmentError> + Send + 'static,
        T: Send + 'static,
    {
        match &self.backend {
            LifecycleBackend::Inline(_) => f(),
            _ => tokio::task::spawn_blocking(f)
                .await
                .map_err(|_| EnvironmentError::Open("environment staging worker".to_owned()))?,
        }
    }

    /// Flattens a blocking call: a JoinError means the worker pool failed
    /// (spawn_blocking never cancels the closure); the provider's own error
    /// passes through.
    fn join<T>(
        result: Result<Result<T, EvalExecutionError>, tokio::task::JoinError>,
    ) -> Result<T, EvalExecutionError> {
        result.map_err(|_| {
            EvalExecutionError::ProcessFailure("environment lifecycle worker".to_owned())
        })?
    }

    /// Spawns one provisioning call on a blocking thread and returns the join
    /// handle for the abandonment supervisor.
    ///
    /// Only called on the blocking backends: `provision_supervised` routes
    /// the inline backend away first, and an inline provider completes its
    /// call synchronously, leaving nothing abandonable.
    #[expect(
        clippy::unreachable,
        reason = "invariant: supervised provisioning never runs on the inline backend"
    )]
    fn spawn_blocking_raw<F>(&self, f: F) -> tokio::task::JoinHandle<Result<(), EvalExecutionError>>
    where
        F: FnOnce(&dyn DockerRuntime) -> Result<(), EvalExecutionError> + Send + 'static,
    {
        match &self.backend {
            LifecycleBackend::Cli => tokio::task::spawn_blocking(move || {
                f(&DockerCliRuntime::agent_environment_runtime(
                    RealClock::new(),
                ))
            }),
            #[cfg(any(test, feature = "test-util"))]
            LifecycleBackend::BlockingFake(construct) => {
                let construct = construct.clone();
                tokio::task::spawn_blocking(move || f(construct().as_ref()))
            }
            LifecycleBackend::Inline(_) => {
                unreachable!("supervised provisioning never runs on the inline backend")
            }
        }
    }

    /// Whether failed-open compensation may remove a probed incumbent: only
    /// backends whose probe proves label ownership (the CLI provider and its
    /// test-shaped fake). An inline-injected provider never removes.
    fn is_compensating_backend(&self) -> bool {
        !matches!(self.backend, LifecycleBackend::Inline(_))
    }
}

/// Construction inputs for [`DockerAgentEnvironmentFactory`].
pub struct DockerAgentEnvironmentFactoryConfig {
    /// Worker identity, used to keep container names unique across the
    /// workers of one run on a shared daemon. A stricter charset than
    /// [`EnvLabel`]: ASCII alphanumerics plus `'_'` and `'.'`, never `'-'`,
    /// so the `{worker}-{sequence}` name split stays unambiguous next to a
    /// label that may itself contain `'-'`.
    pub worker_id: String,
    /// Bound on each create/start provider call while opening.
    pub open_timeout: Duration,
    /// Bound on the container removal inside an environment's close.
    pub close_timeout: Duration,
    /// The observation byte bound handed to each environment's dispatcher.
    pub observation_bytes: usize,
}

/// Opens sealed Docker task containers as agent environments.
///
/// Worker-local: hold as `Rc`, share across the worker's trials. The
/// factory never resolves model secrets and never admits a credential into a
/// container; commands run with the dispatcher's fixed public environment
/// plus the spec's task-authored bindings.
pub struct DockerAgentEnvironmentFactory {
    runtime: Rc<dyn DockerRuntime>,
    lifecycle: LifecycleExec,
    worker_id: String,
    sequence: Cell<u64>,
    open_timeout: Duration,
    close_timeout: Duration,
    observation_bytes: usize,
    /// Test hook: fired by each provisioning supervisor after a SUCCESSFUL
    /// report send, so a regression can prove delivery before cancelling.
    #[cfg(any(test, feature = "test-util"))]
    delivery_observer: Option<Rc<dyn Fn()>>,
}

impl DockerAgentEnvironmentFactory {
    /// Creates a factory over an injected provider, after the
    /// command-authority preflight.
    ///
    /// An injected provider's lifecycle calls run inline on the worker; the
    /// [`cli`](Self::cli) constructor is the production path, which runs them
    /// on blocking threads.
    ///
    /// # Errors
    ///
    /// [`EnvironmentError::CommandAuthorityUnavailable`] when this build's
    /// static command-authority helper bytes are empty, before any trial or
    /// container exists. This reads the same compiled-in bytes the
    /// per-command admission refuses on, so preflight and admission cannot
    /// disagree.
    pub fn new(
        runtime: Rc<dyn DockerRuntime>,
        config: DockerAgentEnvironmentFactoryConfig,
    ) -> Result<Self, EnvironmentError> {
        Self::with_authority_availability(
            runtime.clone(),
            config,
            command_authority_available(),
            LifecycleBackend::Inline(runtime),
        )
    }

    /// Test-only: an injected provider whose lifecycle calls run on blocking
    /// threads, exercising the same cancellation-safety machinery as the CLI
    /// path without a daemon.
    #[cfg(any(test, feature = "test-util"))]
    #[doc(hidden)]
    pub fn with_blocking_fake(
        runtime: Rc<dyn DockerRuntime>,
        construct: std::sync::Arc<dyn Fn() -> Box<dyn DockerRuntime> + Send + Sync>,
        config: DockerAgentEnvironmentFactoryConfig,
    ) -> Result<Self, EnvironmentError> {
        Self::with_authority_availability(
            runtime,
            config,
            command_authority_available(),
            LifecycleBackend::BlockingFake(construct),
        )
    }

    /// Test hook: observe each provisioning supervisor's successful report
    /// send, so the delivered-but-unconsumed regression can prove the delivery
    /// happened before the cancellation.
    #[cfg(any(test, feature = "test-util"))]
    #[doc(hidden)]
    pub fn set_delivery_observer(&mut self, observer: Rc<dyn Fn()>) {
        self.delivery_observer = Some(observer);
    }

    /// Creates a factory over the host Docker CLI provider, running the
    /// provider's synchronous lifecycle calls on blocking threads.
    pub fn cli(
        clock: Rc<dyn Clock>,
        config: DockerAgentEnvironmentFactoryConfig,
    ) -> Result<Self, EnvironmentError> {
        Self::with_authority_availability(
            Rc::new(DockerCliRuntime::agent_environment_runtime(clock)),
            config,
            command_authority_available(),
            LifecycleBackend::Cli,
        )
    }

    fn with_authority_availability(
        runtime: Rc<dyn DockerRuntime>,
        config: DockerAgentEnvironmentFactoryConfig,
        authority_available: bool,
        backend: LifecycleBackend,
    ) -> Result<Self, EnvironmentError> {
        if !authority_available {
            return Err(EnvironmentError::CommandAuthorityUnavailable);
        }
        // The worker id becomes the `{worker}-{sequence}` name component;
        // excluding '-' keeps that split unambiguous next to the
        // length-prefixed label. It is also bounded so the composed name fits.
        if config.worker_id.len() > MAX_WORKER_ID_LEN
            || config.worker_id.is_empty()
            || !config
                .worker_id
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'.'))
        {
            return Err(EnvironmentError::InvalidSpec("worker id".to_owned()));
        }
        if config.open_timeout.is_zero() || config.close_timeout.is_zero() {
            return Err(EnvironmentError::InvalidSpec(
                "open/close timeouts must be nonzero".to_owned(),
            ));
        }
        if config.observation_bytes == 0 {
            return Err(EnvironmentError::InvalidSpec(
                "observation bound must be nonzero".to_owned(),
            ));
        }
        Ok(Self {
            lifecycle: LifecycleExec { backend },
            runtime,
            worker_id: config.worker_id,
            sequence: Cell::new(0),
            open_timeout: config.open_timeout,
            close_timeout: config.close_timeout,
            observation_bytes: config.observation_bytes,
            #[cfg(any(test, feature = "test-util"))]
            delivery_observer: None,
        })
    }
}

#[async_trait(?Send)]
impl AgentEnvironmentFactory for DockerAgentEnvironmentFactory {
    async fn open(
        &self,
        spec: &ResolvedEnvironmentSpec,
        cx: EnvironmentOpenContext<'_>,
    ) -> Result<AgentEnvironmentGuard, EnvironmentError> {
        // The profile-side session budget arrives on the context (the owning
        // spec's budget-ordering obligation: the owner starts the session's
        // wall budget before opening so provisioning consumes it). Adopt it as
        // the agent-phase deadline so command deadlines clamp to what remains.
        let agent_deadline = cx.agent_deadline.map(|live| {
            Deadline::from_started(
                live.clock().clone(),
                EvalExecutionPhase::Agent,
                live.started_ns(),
                Duration::from_nanos(live.timeout_ns()),
            )
        });
        self.open_inner(spec, cx, agent_deadline).await
    }

    /// The run-label sweep: removes every container and every owned network
    /// still carrying this run's label and returns how many were removed.
    ///
    /// This is the orphan backstop behind the reaper's bounded queue and any
    /// process crash; eval's trial teardown and resume paths and the
    /// `aiperf profile` environment sidecar call it. The network pass covers
    /// a crashed run's leftover bridge, which the container pass never sees.
    /// List and remove both run through the
    /// host CLI provider on a blocking thread, so the sweep is only offered
    /// by the CLI-backed factory.
    async fn sweep(&self, label: &EnvLabel) -> Result<usize, EnvironmentError> {
        if !self.lifecycle.is_cli_backed() {
            return Err(EnvironmentError::Unsupported(
                "the run-label sweep on a non-CLI provider",
            ));
        }
        // The sweep itself belongs to the Docker provider (`sweep_run_label`),
        // so a task mechanism source outside this factory runs the identical
        // two passes.
        crate::docker::sweep_run_label(label.as_str(), self.open_timeout, self.close_timeout)
            .await
            .map_err(|error| match error {
                crate::docker::RunLabelSweepError::Worker => {
                    EnvironmentError::Close("label sweep worker".to_owned())
                }
                crate::docker::RunLabelSweepError::Execution(error) => {
                    EnvironmentError::Close(error.to_string())
                }
            })
    }

    /// The admission breaker's probe: the host daemon answers `docker
    /// version` (the eval suite's Docker probe, the same check). An injected
    /// provider has no daemon to ask and reports healthy.
    async fn probe(&self, clock: &Rc<dyn Clock>) -> bool {
        if !self.lifecycle.is_cli_backed() {
            return true;
        }
        docker_daemon_answers(clock).await
    }
}

/// Whether the host Docker daemon answers `docker version` within
/// [`PROBE_TIMEOUT_NS`] on `clock`: the admission breaker's Docker probe for
/// both the eval suite scheduler and `aiperf profile`'s agent workload.
///
/// A CLI call that outlives the bound keeps its blocking thread until the
/// CLI's own timeout; the probe reports unhealthy at the bound regardless.
pub async fn docker_daemon_answers(clock: &Rc<dyn Clock>) -> bool {
    tracing::debug!("probing the Docker daemon for admission health");
    let started = std::time::Instant::now();
    let check = tokio::task::spawn_blocking(|| {
        std::process::Command::new("docker")
            .args(["version", "--format", "{{.Server.Version}}"])
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .is_ok_and(|status| status.success())
    });
    let healthy = tokio::select! {
        result = check => result.unwrap_or(false),
        () = clock.clone().sleep(PROBE_TIMEOUT_NS) => false,
    };
    tracing::debug!(healthy, elapsed = ?started.elapsed(), "docker daemon probe finished");
    healthy
}

impl DockerAgentEnvironmentFactory {
    /// Opens an environment with the trial's agent budget already started.
    ///
    /// The caller starts the Agent deadline at the budget's true start and
    /// hands it in live, so provisioning (create/start) consumes the budget;
    /// a command deadline strictly earlier than the remaining budget is
    /// recoverable, and budget exhaustion itself stays terminal.
    pub async fn open_with_agent_deadline(
        &self,
        spec: &ResolvedEnvironmentSpec,
        cx: EnvironmentOpenContext<'_>,
        deadline: Deadline,
    ) -> Result<AgentEnvironmentGuard, EnvironmentError> {
        self.open_inner(spec, cx, Some(deadline)).await
    }

    async fn open_inner(
        &self,
        spec: &ResolvedEnvironmentSpec,
        cx: EnvironmentOpenContext<'_>,
        agent_deadline: Option<Deadline>,
    ) -> Result<AgentEnvironmentGuard, EnvironmentError> {
        // The image lands in `docker create`'s option-bearing argv: an
        // option-leading or control/whitespace-carrying value would be parsed
        // as flags, not as the image. Refuse it as malformed input.
        if spec.image.is_empty()
            || spec.image.starts_with('-')
            || spec
                .image
                .bytes()
                .any(|byte| byte.is_ascii_control() || byte.is_ascii_whitespace())
        {
            return Err(EnvironmentError::InvalidSpec("image".to_owned()));
        }
        if !std::path::Path::new(&spec.workdir).is_absolute() {
            return Err(EnvironmentError::InvalidSpec("workdir".to_owned()));
        }
        if spec.network_lease.is_empty() {
            return Err(EnvironmentError::InvalidSpec("network lease".to_owned()));
        }
        if spec.accelerators.tpu.is_some() {
            return Err(EnvironmentError::Unsupported(
                "Docker does not support TPU allocation",
            ));
        }
        if spec.accelerators.gpu_count() > 0
            && spec
                .accelerators
                .gpu_types
                .as_ref()
                .is_some_and(|types| !types.is_empty())
        {
            tracing::warn!("Docker cannot select a GPU type; ignoring gpu_types as Harbor does");
        }
        let sequence = self.sequence.get().saturating_add(1);
        self.sequence.set(sequence);
        // The run label is part of the name, so a create conflict can only
        // name this run's own container. The label's length prefix decodes
        // the first split (labels may carry '-'); the worker id excludes '-'
        // (validated at construction), so `{worker}-{sequence}` splits
        // uniquely at its last '-'.
        let container = format!(
            "aiperf-agent-env-{}-{}-{}-{sequence}",
            cx.label.as_str().len(),
            cx.label.as_str(),
            self.worker_id
        );
        if container.len() > MAX_CONTAINER_NAME_LEN {
            return Err(EnvironmentError::InvalidSpec(
                "composed container name".to_owned(),
            ));
        }

        // Staging (the tempdir and the authority write) runs off the LocalSet
        // on the CLI path. It consumes only the workspace binding, so only
        // that crosses to the blocking thread.
        let staging_workspace = spec.workspace.clone();
        let material_root = material_root_override();
        let (arguments, staging) = self
            .lifecycle
            .offload(move || stage_authority(staging_workspace.as_ref(), material_root.as_deref()))
            .await?;
        let mut create_arguments = vec![
            "create".to_owned(),
            "--init".to_owned(),
            "--name".to_owned(),
            container.clone(),
            "--network".to_owned(),
            spec.network_lease.clone(),
            "--label".to_owned(),
            format!("{RUN_LABEL}={}", cx.label.as_str()),
            "--label".to_owned(),
            format!("{WORKER_LABEL}={}", self.worker_id),
            "--pull".to_owned(),
            "never".to_owned(),
            "--no-healthcheck".to_owned(),
            // Every tool command execs in the workdir; setting it at create
            // has the runtime create it when the image lacks it, so an
            // arbitrary image (an `aiperf profile` Docker sandbox) does not lose
            // every command to a missing `/testbed`.
            "--workdir".to_owned(),
            spec.workdir.clone(),
        ];
        if let Some(platform) = &spec.image_platform {
            create_arguments.extend(["--platform".to_owned(), platform.clone()]);
        }
        if let Some(cpus) = spec.cpus {
            create_arguments.extend(["--cpus".to_owned(), cpus.to_string()]);
        }
        if let Some(memory_bytes) = spec.memory_bytes {
            create_arguments.extend(["--memory".to_owned(), memory_bytes.to_string()]);
        }
        if spec.accelerators.gpu_count() > 0 {
            create_arguments.extend([
                "--gpus".to_owned(),
                spec.accelerators.gpu_count().to_string(),
            ]);
        }
        create_arguments.extend(arguments);
        create_arguments.push(spec.image.clone());
        create_arguments.extend(["sleep".to_owned(), "infinity".to_owned()]);

        // Provisioning registers with the reaper: teardown (drain) completes
        // only after this registration and any abandonment compensation are
        // done, so a cancelled open can never finish untracked behind a
        // teardown that already swept.
        let pending = cx.reaper.register_pending_work();
        let mut ownership =
            ProvisioningOwnership::new(self, pending.clone(), container.clone(), cx.label.clone());
        let open_timeout = self.open_timeout;
        let create_request = DockerCreateRequest::new(create_arguments)
            .with_network_lease(spec.network_lease.clone())
            .with_deadline(open_timeout);
        tracing::debug!(
            container = %container,
            image = %spec.image,
            "creating the agent environment container"
        );
        let create_started = std::time::Instant::now();
        if let Err(error) = self
            .provision_supervised(&pending, &ownership, cx.label, &container, move |runtime| {
                runtime.create(&create_request)
            })
            .await
        {
            // The call reported its error to this live caller (the report
            // receiver was intact), so the abandonment supervisor did not
            // compensate; the failed open compensates here, supervised so a
            // cancelled open cannot strand the compensation either.
            ownership.compensate_live_error().await;
            return Err(EnvironmentError::Open(
                classify_invisible_bind_source(error).to_string(),
            ));
        }
        let start_container = container.clone();
        if let Err(error) = self
            .provision_supervised(&pending, &ownership, cx.label, &container, move |runtime| {
                runtime.start(&DockerStartRequest::new(start_container).with_deadline(open_timeout))
            })
            .await
        {
            ownership.compensate_live_error().await;
            return Err(EnvironmentError::Open(error.to_string()));
        }
        tracing::debug!(
            container = %container,
            elapsed = ?create_started.elapsed(),
            "agent environment container created and started"
        );

        let dispatcher = Rc::new(SandboxToolDispatcher::new(
            self.runtime.clone(),
            cx.clock.clone(),
            SandboxToolDispatcherConfig {
                container: container.clone(),
                network_lease: spec.network_lease.clone(),
                workdir: spec.workdir.clone(),
                user: spec.user.clone(),
                environment: spec.environment.clone(),
                secret_environment: spec.secret_environment.clone(),
                max_observation_bytes: self.observation_bytes,
                agent_deadline,
                lifecycle: self.lifecycle.clone(),
            },
        ));
        let environment = DockerAgentEnvironment {
            lifecycle: self.lifecycle.clone(),
            container,
            dispatcher,
            metadata: EnvironmentMetadata {
                backend_identity: "docker-cli".to_owned(),
            },
            staging,
            close_timeout: self.close_timeout,
        };
        // The guard owns the container from here; provisioning ownership ends.
        // (No await between the last delivered call and this point, so no
        // cancellation window remains.)
        ownership.disarm();
        Ok(AgentEnvironmentGuard::new(Box::new(environment), &cx))
    }
}

/// Ownership of one in-flight provisioning, held by the open future.
///
/// The per-call supervisors own each provider call until its outcome is
/// DELIVERED; that leaves the window between a delivered success and the
/// container's transfer to the constructed guard, during which a cancelled
/// open would drop the delivered result with the future and compensate
/// nothing. This guard covers exactly that window: armed before the first
/// provider call and disarmed only at guard construction, a drop while armed
/// with no call in flight runs the ownership-proven compensation as a
/// detached task registered with the reaper (teardown awaits it). The claim
/// flag makes compensation exactly-once across this guard and the per-call
/// supervisors.
///
/// Worker-local like the factory: dropping the open future off the worker's
/// `LocalSet` panics (the compensation is `spawn_local`), the same contract
/// the factory's `Rc` already imposes.
struct ProvisioningOwnership {
    lifecycle: LifecycleExec,
    close_timeout: Duration,
    container: String,
    label: EnvLabel,
    is_claimed: Rc<Cell<bool>>,
    in_flight: Rc<Cell<usize>>,
    pending: aiperf_workloads::agent::api::environment::PendingWork,
    is_armed: bool,
}

impl ProvisioningOwnership {
    fn new(
        factory: &DockerAgentEnvironmentFactory,
        pending: aiperf_workloads::agent::api::environment::PendingWork,
        container: String,
        label: EnvLabel,
    ) -> Self {
        Self {
            lifecycle: factory.lifecycle.clone(),
            close_timeout: factory.close_timeout,
            container,
            label,
            is_claimed: Rc::new(Cell::new(false)),
            in_flight: Rc::new(Cell::new(0)),
            pending,
            is_armed: true,
        }
    }

    /// Ownership transferred to the constructed environment guard.
    fn disarm(&mut self) {
        self.is_armed = false;
    }

    /// The live-error path: a provider call reported its error to this live
    /// caller, so the per-call supervisor did not compensate. Claim
    /// exactly-once and run the compensation supervised, so a caller dropped
    /// during the await cannot strand it.
    async fn compensate_live_error(&mut self) {
        if self.is_claimed.replace(true) || !self.lifecycle.is_compensating_backend() {
            return;
        }
        DockerAgentEnvironmentFactory::compensate_supervised(
            &self.lifecycle,
            self.close_timeout,
            &self.container,
            &self.label,
            self.pending.clone(),
        )
        .await;
    }
}

impl Drop for ProvisioningOwnership {
    fn drop(&mut self) {
        // A call still in flight is owned by its supervisor: its report send
        // fails against this dropped future and the supervisor compensates.
        // This guard covers only the delivered-but-unconsumed window.
        if !self.is_armed
            || self.in_flight.get() > 0
            || self.is_claimed.replace(true)
            || !self.lifecycle.is_compensating_backend()
        {
            return;
        }
        let lifecycle = self.lifecycle.clone();
        let close_timeout = self.close_timeout;
        let container = self.container.clone();
        let label = self.label.clone();
        let pending = self.pending.clone();
        tokio::task::spawn_local(async move {
            DockerAgentEnvironmentFactory::compensate_failed_open(
                &lifecycle,
                close_timeout,
                &container,
                &label,
            )
            .await;
            drop(pending);
        });
    }
}

impl DockerAgentEnvironmentFactory {
    /// Runs one provisioning call so a dropped open future cannot strand it.
    ///
    /// On the blocking backends the call runs under a supervisor: the
    /// supervisor owns the call's outcome until it is DELIVERED. When the
    /// caller's open future is dropped mid-call the report send fails and the
    /// supervisor performs the ownership-proven compensation itself (claimed
    /// exactly once against the open's [`ProvisioningOwnership`]) and only
    /// then releases its pending-open registration, so teardown (which awaits
    /// registrations in `EnvironmentReaper::drain`) cannot overtake the
    /// compensation. An inline-injected provider completes the call
    /// synchronously, so nothing is abandonable there.
    async fn provision_supervised(
        &self,
        pending: &aiperf_workloads::agent::api::environment::PendingWork,
        ownership: &ProvisioningOwnership,
        label: &EnvLabel,
        container: &str,
        op: impl FnOnce(&dyn DockerRuntime) -> Result<(), EvalExecutionError> + Send + 'static,
    ) -> Result<(), EvalExecutionError> {
        if let LifecycleBackend::Inline(runtime) = &self.lifecycle.backend {
            // The inline call completes synchronously inside this call, so a
            // dropped open future cannot strand a half-finished operation;
            // and injected providers never compensate by removal.
            return op(runtime.as_ref());
        }
        let (sender, receiver) = tokio::sync::oneshot::channel();
        ownership.in_flight.set(ownership.in_flight.get() + 1);
        let join = self.lifecycle.spawn_blocking_raw(op);
        let supervisor_pending = pending.clone();
        let in_flight = ownership.in_flight.clone();
        let is_claimed = ownership.is_claimed.clone();
        let lifecycle = self.lifecycle.clone();
        let close_timeout = self.close_timeout;
        let container = container.to_owned();
        let label = label.clone();
        #[cfg(any(test, feature = "test-util"))]
        let observer = self.delivery_observer.clone();
        tokio::task::spawn_local(async move {
            let outcome = LifecycleExec::join(join.await);
            in_flight.set(in_flight.get().saturating_sub(1));
            let delivery = sender.send(outcome);
            #[cfg(any(test, feature = "test-util"))]
            if delivery.is_ok()
                && let Some(observer) = &observer
            {
                observer();
            }
            if delivery.is_err() && !is_claimed.replace(true) {
                // The open future was dropped while the operation was in
                // flight: it may have completed. Compensate under the same
                // ownership proof, then release the registration.
                Self::compensate_failed_open(&lifecycle, close_timeout, &container, &label).await;
            }
            drop(supervisor_pending);
        });
        receiver.await.map_err(|_| {
            EvalExecutionError::ProcessFailure("environment provisioning supervisor".to_owned())
        })?
    }

    /// Runs the ownership-proven compensation as a detached task whose
    /// completion the live caller awaits through a report. Dropping the open
    /// future during the await cannot strand the compensation, and the
    /// pending-open registration it carries keeps teardown behind it.
    async fn compensate_supervised(
        lifecycle: &LifecycleExec,
        close_timeout: Duration,
        container: &str,
        label: &EnvLabel,
        pending: aiperf_workloads::agent::api::environment::PendingWork,
    ) {
        let (sender, receiver) = tokio::sync::oneshot::channel::<()>();
        let lifecycle = lifecycle.clone();
        let container = container.to_owned();
        let label = label.clone();
        tokio::task::spawn_local(async move {
            Self::compensate_failed_open(&lifecycle, close_timeout, &container, &label).await;
            let _ = sender.send(());
            drop(pending);
        });
        let _ = receiver.await;
    }

    /// Compensates a failed open without ever deleting another run's
    /// container: the incumbent's run label is probed through the provider,
    /// and only a proven same-run leftover is removed. Anything foreign,
    /// unlabelled, unreadable, or uncertain is left to the labelled sweep —
    /// never an unverified rm. The daemon-local window between the probe and
    /// the removal is residual: only resources carrying this run's label are
    /// ever removed, and the labelled sweep remains the backstop.
    async fn compensate_failed_open(
        lifecycle: &LifecycleExec,
        close_timeout: Duration,
        container: &str,
        label: &EnvLabel,
    ) {
        if !lifecycle.is_compensating_backend() {
            return;
        }
        let probe_container = container.to_owned();
        let probe = lifecycle
            .call(move |runtime| {
                container_label_probe_settling(runtime, &probe_container, RUN_LABEL, close_timeout)
            })
            .await;
        match incumbent_disposition(&probe, label) {
            IncumbentDisposition::NothingToRemove => {}
            IncumbentDisposition::RemoveOwned => {
                let name = container.to_owned();
                let removed = lifecycle
                    .call(move |runtime| {
                        runtime.remove(
                            &DockerRemoveRequest::new(["rm", "--force", "--volumes", &name])
                                .with_deadline(close_timeout),
                        )
                    })
                    .await;
                if let Err(error) = removed {
                    tracing::warn!(container = %container, %error, "owned leftover removal failed; the label sweep remains the backstop");
                }
            }
            IncumbentDisposition::LeaveToSweep => {
                tracing::warn!(
                    container = %container,
                    "failed-open compensation refused: the incumbent is foreign, unlabelled, or uncertain; leaving it to the label sweep"
                );
            }
        }
    }
}

/// One opened Docker task container.
///
/// Owns the container's removal: [`AgentEnvironment::close`] settles the
/// dispatcher's outstanding command-cleanup fences first (a failed settle
/// warns and still removes — the removal is the stronger cleanup), removes
/// the container through the lifecycle seam under the factory's close bound,
/// and only then drops the environment-owned staging directory, whose path
/// the removed container's mounts referenced.
pub struct DockerAgentEnvironment {
    lifecycle: LifecycleExec,
    container: String,
    dispatcher: Rc<SandboxToolDispatcher>,
    metadata: EnvironmentMetadata,
    staging: Option<tempfile::TempDir>,
    close_timeout: Duration,
}

#[async_trait(?Send)]
impl AgentEnvironment for DockerAgentEnvironment {
    fn tool_dispatcher(&self) -> Option<Rc<dyn ToolDispatcher>> {
        Some(self.dispatcher.clone())
    }

    fn metadata(&self) -> &EnvironmentMetadata {
        &self.metadata
    }

    async fn close(self: Box<Self>) -> Result<(), EnvironmentError> {
        tracing::debug!(container = %self.container, "closing the agent environment container");
        let close_started = std::time::Instant::now();
        if let Err(error) = self.dispatcher.settle_command_cleanup().await {
            tracing::warn!(
                container = %self.container,
                %error,
                "command-cleanup settlement failed at close; removing the container is the stronger cleanup"
            );
        }
        let container = self.container.clone();
        let close_timeout = self.close_timeout;
        self.lifecycle
            .call(move |runtime| {
                runtime.remove(
                    &DockerRemoveRequest::new(["rm", "--force", "--volumes", &container])
                        .with_deadline(close_timeout),
                )
            })
            .await
            .map_err(|error| EnvironmentError::Close(error.to_string()))?;
        tracing::debug!(
            container = %self.container,
            elapsed = ?close_started.elapsed(),
            "agent environment container closed"
        );
        // The staging drop is a synchronous recursive delete on the worker,
        // bounded by construction: the directory holds only the staged
        // command-authority payload (one fixed-size helper file), never
        // task-authored content, so there is no unbounded tree to walk.
        drop(self.staging);
        Ok(())
    }
}

/// Stages the workspace bind and the immutable command authority (run off the
/// LocalSet on the CLI path): the authority stages into the task workspace
/// when the trial materialized one and into an environment-owned staging
/// directory otherwise; the readonly mount and alias mask are the authority's
/// either way. Task containers carry no capability drops or
/// no-new-privileges (Harbor parity). Returns the
/// create-argv tail and the environment-owned staging directory when one was
/// created.
///
/// The staging directory is a bind source the Docker daemon must resolve on
/// its own filesystem, so it is allocated like every other per-trial
/// material directory: under the operator's `AIPERF_EVAL_MATERIAL_ROOT`
/// (`material_root`, validated private and no-follow) when set, and the
/// process TMPDIR otherwise. A process-local TMPDIR is invisible to a
/// containerized or remote daemon; the override is the only remedy.
fn stage_authority(
    workspace_binding: Option<&(std::path::PathBuf, String)>,
    material_root: Option<&std::path::Path>,
) -> Result<(Vec<String>, Option<tempfile::TempDir>), EnvironmentError> {
    let mut arguments = Vec::new();
    let (workspace, target, staging) = match workspace_binding {
        Some((host, target)) => (host.clone(), Some(target.clone()), None),
        None => {
            let directory = trial_tempdir_in(material_root, "aiperf-agent-env-")
                .map_err(|error| EnvironmentError::Open(error.to_string()))?;
            (directory.path().to_path_buf(), None, Some(directory))
        }
    };
    if let Some(target) = &target {
        append_workspace_bind(&mut arguments, &workspace, target)
            .map_err(|error| EnvironmentError::Open(error.to_string()))?;
    }
    append_authority_mounts(&mut arguments, &workspace, target.as_deref())
        .map_err(|error| EnvironmentError::Open(error.to_string()))?;
    Ok((arguments, staging))
}

/// Probes the incumbent's label with late-create settlement, mirroring the
/// provider's discipline (`crate::docker::process`'s
/// `compensate_late_create_with`): a kill-shorn CLI create can leave the
/// daemon-side creation outstanding, so one `Absent` sample is not settled
/// — absence must persist through a 100 ms quiet window with two consecutive
/// samples before concluding the name is free. A `Present` answer returns
/// immediately; a probe error propagates (and maps to sweep-only). Runs on
/// the lifecycle seam's blocking thread.
fn container_label_probe_settling(
    runtime: &dyn DockerRuntime,
    container: &str,
    label_key: &str,
    timeout: Duration,
) -> Result<ContainerLabelProbe, EvalExecutionError> {
    const PROBE_POLL: Duration = Duration::from_millis(10);
    const PROBE_SETTLE: Duration = Duration::from_millis(100);
    let clock = aiperf_core::clock::RealClock::new();
    let start_ns = clock.now_ns();
    let budget_ns = timeout.as_nanos() as i64;
    let quiet_since_ns = start_ns;
    let mut consecutive_absences = 0_u8;
    loop {
        let elapsed_ns = clock.now_ns().saturating_sub(start_ns);
        let remaining_ns = budget_ns.saturating_sub(elapsed_ns);
        if remaining_ns <= 0 {
            return Err(EvalExecutionError::ProcessFailure(
                "environment label probe settlement exceeded its deadline".to_owned(),
            ));
        }
        let remaining = Duration::from_nanos(remaining_ns as u64);
        match runtime.container_label_probe(container, label_key, remaining)? {
            present @ ContainerLabelProbe::Present(_) => return Ok(present),
            ContainerLabelProbe::Absent
                if clock.now_ns().saturating_sub(quiet_since_ns)
                    >= PROBE_SETTLE.as_nanos() as i64 =>
            {
                consecutive_absences = consecutive_absences.saturating_add(1);
                if consecutive_absences == 2 {
                    return Ok(ContainerLabelProbe::Absent);
                }
            }
            ContainerLabelProbe::Absent => consecutive_absences = 0,
        }
        sleep(PROBE_POLL);
    }
}

/// What a failed open may do about a container occupying its exact name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum IncumbentDisposition {
    /// No container carries the name; nothing to compensate.
    NothingToRemove,
    /// The incumbent provably carries this run's label (a leftover of this
    /// run, e.g. a crashed predecessor on resume): removal is verified.
    RemoveOwned,
    /// Foreign, unlabelled, or uncertain: leave the incumbent untouched; the
    /// labelled sweep is the only backstop.
    LeaveToSweep,
}

fn incumbent_disposition(
    probe: &Result<ContainerLabelProbe, EvalExecutionError>,
    label: &EnvLabel,
) -> IncumbentDisposition {
    match probe {
        Ok(ContainerLabelProbe::Absent) => IncumbentDisposition::NothingToRemove,
        Ok(ContainerLabelProbe::Present(Some(value))) if value == label.as_str() => {
            IncumbentDisposition::RemoveOwned
        }
        Ok(ContainerLabelProbe::Present(_)) => IncumbentDisposition::LeaveToSweep,
        Err(_) => IncumbentDisposition::LeaveToSweep,
    }
}

#[cfg(test)]
#[path = "policy_tests.rs"]
mod tests;
