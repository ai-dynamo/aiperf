// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Docker-backed, trace-local recorded-agent tool sandboxes.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, VecDeque};
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use async_trait::async_trait;
use bytes::{Bytes, BytesMut};
use tokio::io::AsyncReadExt;
use tokio::process::{Child, ChildStdout, Command};
use tokio::sync::Mutex;

use crate::graph::driver::{TraceAgentInvocationContext, TraceIdentity};
use crate::graph::supplement::TraceBackendIdentity;
use aiperf_core::clock::Clock;
use aiperf_core::rng::os_entropy::{EntropySource, OsEntropy};

use super::{
    ContainerLifecycleBounds, EnvironmentRecipe, EnvironmentToolDispatcher,
    GuardedToolCommandPolicy, LocalSessionSandbox, ProvisionedWorkspace, ResolvedTraceEnvironment,
    RestoredNetwork, SandboxCreateContext, SegmentWorkspaceProvisioner, ToolCommandResult,
    ToolDispatchContext, ToolDispatchError, ToolDispatchRequest, ToolDispatchResult,
    ToolDispatcher, ToolDispatcherFactory, ToolExecutionBackend, ToolSandbox,
    ToolSandboxCapabilities, ToolSandboxError, ToolSandboxFactory, TraceEnvironmentError,
    TraceOpenContext, WorkspaceProvisioner, frame,
    policy::{HeredocDelimiter, heredoc_delimiters, refuses_containment_admission},
};

/// Docker label key whose value is the exact replay run or trace-invocation cleanup label.
pub const CONTAINER_RUN_LABEL_KEY: &str = "aiperf.recorded-agent.run-label";

const PINCHBENCH_IMAGE_LABELS: [(&str, &str); 5] = [
    (
        "com.nvidia.aiperf.recorded-agent.provenance-sha256",
        "12c4fb372b40e9cd7ce1c7f9259de75f8f321438ef16b3a2c47ac155a21926ba",
    ),
    ("com.nvidia.aiperf.recorded-agent.recipe", "pinchbench-v1"),
    (
        "com.nvidia.aiperf.recorded-agent.requirements-sha256",
        "17a418834c62104f9636d921e6a87bd9b5da071da2ee6cf4425bda0c8b46fcb0",
    ),
    (
        "org.opencontainers.image.base.digest",
        "sha256:86d3e4424d5e963e60594a3a6b4d597cc4d41f5152fe67a97a40dca9ea092475",
    ),
    (
        "org.opencontainers.image.revision",
        "b8897f5de1664ad6de9cd669a96c3ba5d379e81e",
    ),
];
const PINCHBENCH_RUNTIME_VERIFICATION: &str = r#"set -eu
command -v bash
command -v find
command -v git
command -v jq
command -v pdftotext
command -v rg
python /usr/share/aiperf/recorded-agent-pinchbench/verify_image_provenance.py \
  --provenance /usr/share/aiperf/recorded-agent-pinchbench/image-provenance.json \
  --requirements-input /usr/share/aiperf/recorded-agent-pinchbench/requirements.in \
  --requirements-lock /usr/share/aiperf/recorded-agent-pinchbench/requirements.lock \
  --base-image python:3.12-slim@sha256:86d3e4424d5e963e60594a3a6b4d597cc4d41f5152fe67a97a40dca9ea092475 \
  --debian-snapshot 20260814T171253Z \
  --source-date-epoch 1786727573 \
  --image-provenance-sha256 12c4fb372b40e9cd7ce1c7f9259de75f8f321438ef16b3a2c47ac155a21926ba \
  --open-lab-revision b8897f5de1664ad6de9cd669a96c3ba5d379e81e \
  --installed"#;

const TERMINAL_PREFIX: &[u8] = b"\0aiperf-terminal:";
// Container creation and start are cold-path daemon calls: image layer setup and
// bind-mount preparation on a loaded host routinely outlast the removal bound,
// and a premature deadline fails the whole trace for a transient daemon stall.
const CONTAINER_LIFECYCLE_TIMEOUT_NS: u64 = 60_000_000_000;
/// Removal bound for run-scoped cleanup, which has no trace environment whose
/// configured stop bound it could read and no later pass to retry it: a breach
/// here leaks the container to the operator.
const RUN_CLEANUP_REMOVE_TIMEOUT_NS: u64 = 10_000_000_000;
static CONTAINER_SEQUENCE: AtomicU64 = AtomicU64::new(0);
const DEFAULT_TOOL_OUTPUT_LIMIT: usize = 1 << 20;
type DockerRuntimeFactory =
    dyn Fn(Rc<dyn Clock>, ContainerLifecycleBounds) -> Rc<dyn ContainerRuntime> + Send + Sync;

/// Native dispatcher composition with stock Local/Docker selection or an injected sandbox factory.
#[derive(Clone)]
pub struct NativeToolDispatcherFactory {
    output_limit: usize,
    runtime: Arc<DockerRuntimeFactory>,
    sandbox_factory: Option<Arc<dyn ToolSandboxFactory>>,
}

impl Default for NativeToolDispatcherFactory {
    fn default() -> Self {
        Self {
            output_limit: DEFAULT_TOOL_OUTPUT_LIMIT,
            runtime: Arc::new(|clock, lifecycle| {
                Rc::new(DockerCliRuntime::with_binary_and_timeouts(
                    "docker",
                    clock,
                    lifecycle.exec_reap_timeout_ns(),
                    CONTAINER_LIFECYCLE_TIMEOUT_NS,
                ))
            }),
            sandbox_factory: None,
        }
    }
}

impl std::fmt::Debug for NativeToolDispatcherFactory {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("NativeToolDispatcherFactory")
            .field("output_limit", &self.output_limit)
            .finish_non_exhaustive()
    }
}

impl NativeToolDispatcherFactory {
    /// Set the combined output byte limit for stock or injected sandboxes.
    #[must_use]
    pub fn with_output_limit(mut self, output_limit: usize) -> Self {
        self.output_limit = output_limit.max(1);
        self
    }

    /// Supply backend-neutral sandbox creation while retaining native policy,
    /// workspace provisioning and lifecycle custody.
    ///
    /// Capabilities are checked before provisioning. The factory receives the
    /// frozen recipe and worker-local resources and may refuse construction;
    /// refusal never falls back to a stock backend.
    #[must_use]
    pub fn with_sandbox_factory(mut self, factory: Arc<dyn ToolSandboxFactory>) -> Self {
        self.sandbox_factory = Some(factory);
        self
    }

    /// Build a factory around an injected worker-local Docker process boundary.
    ///
    /// The trace's [`ContainerLifecycleBounds`] are handed to the closure so an
    /// injected runtime observes the same configured deadlines as the stock one.
    pub fn with_runtime_factory(
        output_limit: usize,
        runtime: impl Fn(Rc<dyn Clock>, ContainerLifecycleBounds) -> Rc<dyn ContainerRuntime>
        + Send
        + Sync
        + 'static,
    ) -> Self {
        Self {
            output_limit: output_limit.max(1),
            runtime: Arc::new(runtime),
            sandbox_factory: None,
        }
    }
}

impl ToolDispatcherFactory for NativeToolDispatcherFactory {
    fn create(&self, _trace_id: &str) -> Result<Rc<dyn ToolDispatcher>, ToolDispatchError> {
        Ok(Rc::new(DeferredNativeToolDispatcher {
            output_limit: self.output_limit,
            runtime: self.runtime.clone(),
            sandbox_factory: self.sandbox_factory.clone(),
            is_open: Cell::new(false),
            inner: RefCell::new(None),
            provisioned_workspace: RefCell::new(None),
        }))
    }
}

/// Alias of [`NativeToolDispatcherFactory`].
pub type DockerToolDispatcherFactory = NativeToolDispatcherFactory;

/// Trace-local dispatcher whose sandbox cannot be selected before `TraceOpenContext`.
struct DeferredNativeToolDispatcher {
    output_limit: usize,
    runtime: Arc<DockerRuntimeFactory>,
    sandbox_factory: Option<Arc<dyn ToolSandboxFactory>>,
    is_open: Cell<bool>,
    inner: RefCell<Option<Rc<dyn ToolDispatcher>>>,
    provisioned_workspace: RefCell<Option<ProvisionedWorkspace>>,
}

/// Local-backend adapter that rewrites the authored mount path to the staged temp root.
///
/// Docker can mount the staged Pinch workspace at `/workspace` directly. The
/// host-local backend cannot bind an arbitrary absolute path into the process
/// namespace, so replay commands authored against `/workspace/...` must be
/// rewritten to the worker-local provisioned root before they hit the shell.
struct RebasedLocalToolSandbox {
    inner: LocalSessionSandbox,
    authored_workdir: String,
    provisioned_root: PathBuf,
}

impl RebasedLocalToolSandbox {
    fn new(
        inner: LocalSessionSandbox,
        authored_workdir: String,
        provisioned_root: PathBuf,
    ) -> Self {
        Self {
            inner,
            authored_workdir,
            provisioned_root,
        }
    }

    fn rewrite_command(&self, command: &str) -> String {
        let mut delimiters = VecDeque::<HeredocDelimiter>::new();
        let mut rewritten = String::with_capacity(command.len());
        for line in command.split_inclusive('\n') {
            if let Some(delimiter) = delimiters.front() {
                rewritten.push_str(line);
                let body_line = line.strip_suffix('\n').unwrap_or(line);
                let body_line = body_line.strip_suffix('\r').unwrap_or(body_line);
                let candidate = if delimiter.strips_tabs {
                    body_line.trim_start_matches('\t')
                } else {
                    body_line
                };
                if candidate == delimiter.value.as_str() {
                    delimiters.pop_front();
                }
                continue;
            }
            delimiters.extend(heredoc_delimiters(line));
            self.rewrite_path_tokens(line, &mut rewritten);
        }
        rewritten
    }

    fn rewrite_path_tokens(&self, command: &str, rewritten: &mut String) {
        let root = self.authored_workdir.as_str();
        let replacement = self.provisioned_root.to_string_lossy();
        let mut remainder = command;
        while let Some(offset) = remainder.find(root) {
            let (prefix, candidate) = remainder.split_at(offset);
            let suffix = &candidate[root.len()..];
            let preceding = prefix.chars().next_back();
            let following = suffix.chars().next();
            let has_path_boundary_before = preceding.is_none_or(|character| {
                !character.is_ascii_alphanumeric() && !matches!(character, '_' | '-' | '.' | '/')
            });
            let has_path_boundary_after = following.is_none_or(|character| {
                matches!(
                    character,
                    '/' | ':' | ';' | ',' | ')' | '(' | '|' | '&' | '>' | '<'
                ) || character.is_whitespace()
                    || matches!(character, '\'' | '"')
            });
            rewritten.push_str(prefix);
            if has_path_boundary_before && has_path_boundary_after {
                rewritten.push_str(&replacement);
            } else {
                rewritten.push_str(root);
            }
            remainder = suffix;
        }
        rewritten.push_str(remainder);
    }
}

#[async_trait(?Send)]
impl ToolSandbox for RebasedLocalToolSandbox {
    fn backend_identity(&self) -> TraceBackendIdentity {
        self.inner.backend_identity()
    }

    async fn open(&self) -> Result<(), ToolSandboxError> {
        self.inner.open().await
    }

    async fn run(
        &self,
        command: &str,
        timeout_ns: Option<u64>,
    ) -> Result<ToolCommandResult, ToolSandboxError> {
        let rewritten = self.rewrite_command(command);
        self.inner.run(&rewritten, timeout_ns).await
    }

    fn recovers_timed_out_commands(&self) -> bool {
        self.inner.recovers_timed_out_commands()
    }

    async fn recycle(&self) -> Result<(), ToolSandboxError> {
        self.inner.recycle().await
    }

    async fn close(&self) -> Result<(), ToolSandboxError> {
        self.inner.close().await
    }
}

impl DeferredNativeToolDispatcher {
    async fn open_dispatcher(
        &self,
        dispatcher: Rc<dyn ToolDispatcher>,
        workspace: Option<ProvisionedWorkspace>,
        context: TraceOpenContext<'_>,
    ) -> Result<(), ToolDispatchError> {
        // Establish cleanup custody before the first effectful open await.
        self.is_open.set(false);
        self.provisioned_workspace.replace(workspace);
        self.inner.replace(Some(dispatcher.clone()));
        dispatcher.open_trace(context).await?;
        self.is_open.set(true);
        Ok(())
    }
}

#[async_trait(?Send)]
impl ToolDispatcher for DeferredNativeToolDispatcher {
    fn backend_identity(&self) -> TraceBackendIdentity {
        self.inner
            .borrow()
            .as_ref()
            .map_or(TraceBackendIdentity::Local, |dispatcher| {
                dispatcher.backend_identity()
            })
    }

    async fn open_trace(&self, context: TraceOpenContext<'_>) -> Result<(), ToolDispatchError> {
        if self.inner.borrow().is_some() {
            return Err(ToolDispatchError::new(
                "native tool dispatcher trace is already open",
            ));
        }
        let Some(environment) = context.environment else {
            if context.workspace.is_some() {
                return Err(ToolDispatchError::new(
                    "trace workspace was provided without a resolved environment",
                ));
            }
            return Ok(());
        };
        if context.workspace != Some(&environment.workspace) {
            return Err(ToolDispatchError::new(
                "trace-open workspace does not match its resolved environment recipe",
            ));
        }
        let capabilities = self.sandbox_factory.as_ref().map_or_else(
            || match environment.backend {
                ToolExecutionBackend::Local => ToolSandboxCapabilities {
                    has_persistent_workspace: true,
                    has_workspace_materialization: true,
                    has_network_disabled: false,
                    has_timeout_recycle: true,
                },
                ToolExecutionBackend::Docker => ToolSandboxCapabilities {
                    has_persistent_workspace: true,
                    has_workspace_materialization: true,
                    has_network_disabled: true,
                    has_timeout_recycle: true,
                },
            },
            |factory| factory.capabilities(),
        );
        capabilities.validate(environment)?;
        if let Some(factory) = &self.sandbox_factory {
            factory.validate_recipe(environment)?;
        }
        let mut provisioned_workspace = if environment.workspace.mount_workspace {
            Some(
                SegmentWorkspaceProvisioner::new(context.segments)
                    .provision(&environment.workspace)
                    .await?,
            )
        } else {
            None
        };
        let sandbox: Rc<dyn ToolSandbox> = if let Some(factory) = &self.sandbox_factory {
            factory.create(SandboxCreateContext {
                trace: context.trace,
                environment,
                run_label: context.invocation.cleanup_label(),
                workspace_root: provisioned_workspace
                    .as_ref()
                    .map(|workspace| workspace.root.as_path()),
                clock: context.clock,
                output_limit: self.output_limit,
            })?
        } else {
            match environment.backend {
                ToolExecutionBackend::Local => {
                    let mut workspace = environment.workspace.clone();
                    // The existence stat stays off the reactor: this is an async
                    // dispatch path, so the host-directory probe runs on tokio's
                    // blocking pool (`Path::is_dir` semantics: false on error).
                    if provisioned_workspace.is_none()
                        && !tokio::fs::metadata(&workspace.workdir)
                            .await
                            .map(|metadata| metadata.is_dir())
                            .unwrap_or(false)
                    {
                        // A local replay whose recorded container workdir does not
                        // exist on this host (a bare trajectory's `/workspace`,
                        // any host without it): the raw recorded path is a
                        // container fact, never a local spawn requirement.
                        // Provision an empty per-trace root and rebase onto it —
                        // the same mechanism a staged workspace uses — so the
                        // recorded workdir's path tokens still resolve and two
                        // concurrent trials never share a directory. (A host
                        // tools opt-in that names an existing recorded workdir
                        // keeps the host directory: that is what the operator
                        // opted into.)
                        provisioned_workspace = Some(
                            SegmentWorkspaceProvisioner::new(context.segments)
                                .provision(&crate::graph::tools::WorkspaceSpec {
                                    files: Vec::new(),
                                    workdir: workspace.workdir.clone(),
                                    interpreter: workspace.interpreter.clone(),
                                    mount_workspace: true,
                                    command_timeout_ns: workspace.command_timeout_ns,
                                })
                                .await?,
                        );
                    }
                    if let Some(provisioned) = provisioned_workspace.as_ref() {
                        let authored_workdir = workspace.workdir.clone();
                        workspace.workdir = provisioned.root.to_string_lossy().into_owned();
                        workspace.mount_workspace = false;
                        Rc::new(RebasedLocalToolSandbox::new(
                            LocalSessionSandbox::with_tokio_processes(
                                workspace,
                                context.clock.clone(),
                                self.output_limit,
                            ),
                            authored_workdir,
                            provisioned.root.clone(),
                        ))
                    } else {
                        Rc::new(LocalSessionSandbox::with_tokio_processes(
                            workspace,
                            context.clock.clone(),
                            self.output_limit,
                        ))
                    }
                }
                ToolExecutionBackend::Docker => Rc::new(DockerSessionSandbox::new_for_invocation(
                    environment.clone(),
                    provisioned_workspace
                        .as_ref()
                        .map(|workspace| workspace.root.clone()),
                    context.trace.clone(),
                    context.invocation.clone(),
                    context.clock.clone(),
                    (self.runtime)(context.clock.clone(), environment.lifecycle),
                    self.output_limit,
                )?),
            }
        };
        let dispatcher: Rc<dyn ToolDispatcher> = Rc::new(EnvironmentToolDispatcher::new(
            sandbox,
            Rc::new(GuardedToolCommandPolicy),
        ));
        self.open_dispatcher(dispatcher, provisioned_workspace, context)
            .await
    }

    async fn dispatch(
        &self,
        request: ToolDispatchRequest,
        context: &ToolDispatchContext,
    ) -> Result<ToolDispatchResult, ToolDispatchError> {
        if !self.is_open.get() {
            return Err(ToolDispatchError::new(
                "recorded-agent tool dispatch has no open environment",
            ));
        }
        let dispatcher = self.inner.borrow().clone().ok_or_else(|| {
            ToolDispatchError::new("recorded-agent tool dispatch has no open environment")
        })?;
        dispatcher.dispatch(request, context).await
    }

    async fn close_trace(&self, trace: &TraceIdentity) -> Result<(), ToolDispatchError> {
        self.is_open.set(false);
        let Some(dispatcher) = self.inner.borrow().clone() else {
            self.provisioned_workspace.take();
            return Ok(());
        };
        // Failed or cancelled close retains the same owner and workspace.
        dispatcher.close_trace(trace).await?;
        self.inner.take();
        self.provisioned_workspace.take();
        Ok(())
    }
}

/// Opaque Docker container identifier returned by container creation.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct ContainerId(String);

impl ContainerId {
    /// Construct an identifier from the Docker runtime's opaque response.
    #[must_use]
    pub fn new(value: impl Into<String>) -> Self {
        Self(value.into())
    }

    /// Borrow the opaque Docker identifier.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// One bind mount visible to a trace-owned container.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ContainerMount {
    /// Worker-local workspace source path.
    pub host_path: PathBuf,
    /// Recipe-authored container destination.
    pub container_path: String,
}

/// Fully argv-safe detached-container creation inputs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ContainerCreateSpec {
    /// Recipe-selected image, inspected before creation.
    pub image: String,
    /// Sanitized unique name used for operator diagnosis and pre-create cleanup.
    pub name: String,
    /// Persisted labels used for recovery cleanup.
    pub labels: BTreeMap<String, String>,
    /// The environment recipe the container restores; only an eval run's
    /// sealed manifest may restore routable networking.
    pub kind: EnvironmentRecipe,
    /// Whether Docker must disable all container networking.
    pub has_network_disabled: bool,
    /// Explicit Docker platform selected by the resolved recipe.
    pub platform: Option<String>,
    /// Explicit recipe mounts; SWE-Bench intentionally has none.
    pub mounts: Vec<ContainerMount>,
    /// Recipe-authored current working directory.
    pub workdir: String,
    /// Container user restored from the task's authored binding.
    pub user: Option<String>,
    /// Literal public environment bindings set on every command.
    pub environment: BTreeMap<String, String>,
    /// CPU bound restored without narrowing the task's authored quantities.
    pub cpus: Option<aiperf_core::host_probe::cpu::CpuLimit>,
    /// MiB memory bound restored from the task's authored limits.
    pub memory_mb: Option<u64>,
}

impl ContainerCreateSpec {
    /// Compose an exact Docker creation contract from resolved worker-local inputs.
    pub fn from_environment(
        environment: &ResolvedTraceEnvironment,
        workspace_root: Option<PathBuf>,
        trace: &TraceIdentity,
        replay_label: &str,
    ) -> Result<Self, ToolSandboxError> {
        Self::from_cleanup_label(
            environment,
            workspace_root,
            trace,
            replay_label,
            "aiperf-recorded-agent",
        )
    }

    /// Compose a Docker creation contract from a trace-local invocation scope.
    pub fn from_invocation(
        environment: &ResolvedTraceEnvironment,
        workspace_root: Option<PathBuf>,
        trace: &TraceIdentity,
        invocation: &TraceAgentInvocationContext,
    ) -> Result<Self, ToolSandboxError> {
        Self::from_cleanup_label(
            environment,
            workspace_root,
            trace,
            invocation.cleanup_label(),
            "aiperf-native-graph-agent",
        )
    }

    fn from_cleanup_label(
        environment: &ResolvedTraceEnvironment,
        workspace_root: Option<PathBuf>,
        trace: &TraceIdentity,
        cleanup_label: &str,
        container_name_prefix: &str,
    ) -> Result<Self, ToolSandboxError> {
        let mut mounts = Vec::new();
        if environment.workspace.mount_workspace {
            let root = workspace_root.ok_or_else(|| {
                ToolSandboxError::new(
                    "Docker sandbox recipe requires a provisioned workspace mount",
                )
            })?;
            // No existence stat here: the path is logged for diagnosis and a
            // missing mount root fails at `docker create` — a blocking
            // `is_dir()` would run on the reactor for an advisory field.
            tracing::debug!(root = %root.display(), "docker workspace mount root");
            mounts.push(ContainerMount {
                host_path: root,
                container_path: environment.workspace.workdir.clone(),
            });
        }
        let label = cleanup_label.trim();
        if label.is_empty() {
            return Err(ToolSandboxError::new(
                "Docker cleanup requires a nonempty invocation label",
            ));
        }
        let sequence = CONTAINER_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let trace_slug = sanitize_container_component(&trace.trace_id);
        let name = format!("{container_name_prefix}-{trace_slug}-{sequence:x}");
        Ok(Self {
            image: environment.image.clone(),
            name,
            labels: BTreeMap::from([(CONTAINER_RUN_LABEL_KEY.to_string(), label.to_string())]),
            kind: environment.kind,
            // The resolved environment carries the network policy: restored
            // eval environments replay the task's authored public agent
            // phase; every other recipe stays network=none.
            has_network_disabled: environment.network != RestoredNetwork::Public,
            platform: environment.platform.clone(),
            mounts,
            workdir: environment.workspace.workdir.clone(),
            user: environment.user.clone(),
            environment: environment.environment.clone(),
            cpus: environment.resources.and_then(|resources| resources.cpus),
            memory_mb: environment
                .resources
                .and_then(|resources| resources.memory_mb),
        })
    }
}

/// Async output handle for one argv-only `docker exec -i` invocation.
#[async_trait(?Send)]
pub trait FramedCommandIo {
    /// Append the next stdout bytes and return their count.
    async fn read(&mut self, output: &mut BytesMut) -> Result<usize, ToolSandboxError>;
    /// Reap or abandon this exec invocation after its terminal frame or recycle.
    async fn close(&mut self) -> Result<(), ToolSandboxError>;
}

/// Daemon-reported immutable image facts used for guarded task admission.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DockerImageInspection {
    /// Exact content-addressed image configuration selected by the daemon.
    pub id: String,
    /// Repository digests the daemon associates with the selected local image.
    pub repo_digests: Vec<String>,
    /// Operating system and architecture of the selected image manifest.
    pub platform: String,
    /// Provenance labels carried by the resolved local image configuration.
    pub labels: BTreeMap<String, String>,
}

/// Injectable Docker process boundary used by the sandbox and cleanup hooks.
#[async_trait(?Send)]
pub trait ContainerRuntime {
    /// Refuse a missing or otherwise unusable recipe image before measurement.
    async fn inspect_image(&self, image: &str) -> Result<(), ToolSandboxError>;
    /// Resolve daemon-reported image facts when the runtime can prove them.
    ///
    /// Existing injected runtimes may only establish image presence. Guarded Open
    /// Lab environments reject that weaker proof rather than assuming descriptor
    /// facts are true.
    async fn inspect_image_facts(
        &self,
        image: &str,
    ) -> Result<Option<DockerImageInspection>, ToolSandboxError> {
        self.inspect_image(image).await?;
        Ok(None)
    }
    /// The daemon's native `os/arch` platform when the runtime can prove it.
    /// Weaker injected runtimes return `None`; a proven value lets the
    /// restored-environment preflight refuse a foreign-arch image instead of
    /// running it under emulation.
    async fn daemon_platform(&self) -> Result<Option<String>, ToolSandboxError> {
        Ok(None)
    }
    /// Create one detached recipe container without starting it.
    async fn create(&self, spec: &ContainerCreateSpec) -> Result<ContainerId, ToolSandboxError>;
    /// Start one already created detached container.
    async fn start(&self, id: &ContainerId) -> Result<(), ToolSandboxError>;
    /// Open one stdin-attached exec process using the supplied argv without a shell.
    async fn open_exec(
        &self,
        id: &ContainerId,
        argv: &[OsString],
    ) -> Result<Box<dyn FramedCommandIo>, ToolSandboxError>;
    /// Force-remove one known container with an explicit cleanup bound.
    async fn force_remove(&self, id: &ContainerId, timeout_ns: u64)
    -> Result<(), ToolSandboxError>;
    /// Start best-effort removal when a container guard is dropped without disarming.
    fn force_remove_on_drop(&self, _id: &ContainerId) {}
    /// Return only containers carrying this exact label key and value.
    async fn list_by_label(
        &self,
        key: &str,
        value: &str,
    ) -> Result<Vec<ContainerId>, ToolSandboxError>;
}

/// Stock argv-only Docker CLI runtime with Clock-bounded daemon commands.
#[derive(Clone)]
pub struct DockerCliRuntime {
    binary: PathBuf,
    clock: Rc<dyn Clock>,
    command_timeout_ns: u64,
    lifecycle_timeout_ns: u64,
}

impl DockerCliRuntime {
    /// Construct the production Docker CLI runtime on this trace's clock.
    #[must_use]
    pub fn new(clock: Rc<dyn Clock>) -> Self {
        Self::with_binary_and_timeouts(
            "docker",
            clock,
            ContainerLifecycleBounds::default().exec_reap_timeout_ns(),
            CONTAINER_LIFECYCLE_TIMEOUT_NS,
        )
    }

    /// Construct a CLI runtime whose every daemon call shares one testable bound.
    #[must_use]
    pub fn with_uniform_timeout(
        binary: impl Into<PathBuf>,
        clock: Rc<dyn Clock>,
        command_timeout_ns: u64,
    ) -> Self {
        Self::with_binary_and_timeouts(binary, clock, command_timeout_ns, command_timeout_ns)
    }

    /// Construct a CLI runtime with separately injected exec and lifecycle bounds.
    ///
    /// `command_timeout_ns` bounds reaping a killed `docker exec` — the session
    /// shell's shutdown grace — while the longer `lifecycle_timeout_ns` bounds
    /// the cold container creation and start path.
    #[must_use]
    pub fn with_binary_and_timeouts(
        binary: impl Into<PathBuf>,
        clock: Rc<dyn Clock>,
        command_timeout_ns: u64,
        lifecycle_timeout_ns: u64,
    ) -> Self {
        Self {
            binary: binary.into(),
            clock,
            command_timeout_ns: command_timeout_ns.max(1),
            lifecycle_timeout_ns: lifecycle_timeout_ns.max(1),
        }
    }

    /// Exercise the original CLI runner without changing operation or argv in process proofs.
    #[cfg(any(test, feature = "test-util"))]
    #[doc(hidden)]
    pub async fn run_for_probe(
        &self,
        operation: &str,
        args: impl IntoIterator<Item = OsString>,
    ) -> Result<Vec<u8>, ToolSandboxError> {
        self.run(operation, args).await
    }

    async fn run(
        &self,
        operation: &str,
        args: impl IntoIterator<Item = OsString>,
    ) -> Result<Vec<u8>, ToolSandboxError> {
        run_docker(
            &self.binary,
            self.clock.clone(),
            self.lifecycle_timeout_ns,
            operation,
            args,
        )
        .await
    }
}

#[async_trait(?Send)]
impl ContainerRuntime for DockerCliRuntime {
    async fn inspect_image(&self, image: &str) -> Result<(), ToolSandboxError> {
        self.inspect_image_facts(image).await.map(|_| ())
    }

    async fn daemon_platform(&self) -> Result<Option<String>, ToolSandboxError> {
        // One version probe per daemon per process: sandbox opens for every
        // trial share the answer.
        static CACHE: std::sync::OnceLock<std::sync::Mutex<BTreeMap<PathBuf, String>>> =
            std::sync::OnceLock::new();
        let cache = CACHE.get_or_init(|| std::sync::Mutex::new(BTreeMap::new()));
        if let Some(platform) = cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&self.binary)
        {
            return Ok(Some(platform.clone()));
        }
        let output = self
            .run(
                "Docker version",
                [
                    OsString::from("version"),
                    OsString::from("--format"),
                    OsString::from("{{.Server.Os}}/{{.Server.Arch}}"),
                ],
            )
            .await?;
        let platform = String::from_utf8_lossy(&output).trim().to_owned();
        if platform.split('/').count() != 2 {
            return Err(ToolSandboxError::new(
                "Docker version did not report the daemon's native platform",
            ));
        }
        cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(self.binary.clone(), platform.clone());
        Ok(Some(platform))
    }

    async fn inspect_image_facts(
        &self,
        image: &str,
    ) -> Result<Option<DockerImageInspection>, ToolSandboxError> {
        let output = self
            .run(
                "Docker image inspect",
                [
                    OsString::from("image"),
                    OsString::from("inspect"),
                    OsString::from("--format"),
                    OsString::from(
                        "{{println .Id}}{{println (json .RepoDigests)}}{{println (printf \"%s/%s\" .Os .Architecture)}}{{json (index .Config \"Labels\")}}",
                    ),
                    OsString::from(image),
                ],
            )
            .await?;
        let output = std::str::from_utf8(&output).map_err(|error| {
            ToolSandboxError::new(format!(
                "Docker image inspect returned non-UTF-8 facts: {error}"
            ))
        })?;
        let mut lines = output.trim().lines();
        let id = lines.next().ok_or_else(|| {
            ToolSandboxError::new("Docker image inspect returned incomplete image facts")
        })?;
        let repo_digests = lines.next().ok_or_else(|| {
            ToolSandboxError::new("Docker image inspect returned incomplete image facts")
        })?;
        let platform = lines.next().ok_or_else(|| {
            ToolSandboxError::new("Docker image inspect returned incomplete image facts")
        })?;
        let labels = lines.next().ok_or_else(|| {
            ToolSandboxError::new("Docker image inspect returned incomplete image facts")
        })?;
        if lines.next().is_some() {
            return Err(ToolSandboxError::new(
                "Docker image inspect returned unexpected image facts",
            ));
        }
        let repo_digests = serde_json::from_str::<Vec<String>>(repo_digests).map_err(|error| {
            ToolSandboxError::new(format!(
                "Docker image inspect returned invalid digest facts: {error}"
            ))
        })?;
        let labels = serde_json::from_str::<Option<BTreeMap<String, String>>>(labels)
            .map_err(|error| {
                ToolSandboxError::new(format!(
                    "Docker image inspect returned invalid image label facts: {error}"
                ))
            })?
            .unwrap_or_default();
        if !id.starts_with("sha256:") || id.len() != 71 {
            return Err(ToolSandboxError::new(
                "Docker image inspect returned an invalid image id",
            ));
        }
        let platform = platform.trim();
        if platform.is_empty() || platform.split('/').count() != 2 {
            return Err(ToolSandboxError::new(
                "Docker image inspect returned an invalid image platform",
            ));
        }
        Ok(Some(DockerImageInspection {
            id: id.to_owned(),
            repo_digests,
            platform: platform.to_owned(),
            labels,
        }))
    }

    async fn create(&self, spec: &ContainerCreateSpec) -> Result<ContainerId, ToolSandboxError> {
        // The routable-network guard: only an eval run's sealed task manifest
        // may restore a public agent phase, and the spec's deserialization
        // already re-validated that authority. Every other recipe is
        // network=none, and this refuse-by-default check is the last line.
        if !spec.has_network_disabled && spec.kind != EnvironmentRecipe::EvalRun {
            return Err(ToolSandboxError::new(
                "routable tool-container networking is restored only from a sealed eval task manifest",
            ));
        }
        let mut create = vec![
            OsString::from("create"),
            OsString::from("--name"),
            OsString::from(&spec.name),
        ];
        if spec.has_network_disabled {
            create.push(OsString::from("--network"));
            create.push(OsString::from("none"));
        }
        create.push(OsString::from("--workdir"));
        create.push(OsString::from(&spec.workdir));
        if let Some(platform) = &spec.platform {
            create.push(OsString::from("--platform"));
            create.push(OsString::from(platform));
        }
        if let Some(user) = &spec.user {
            create.push(OsString::from(format!("--user={user}")));
        }
        for (key, value) in &spec.environment {
            create.push(OsString::from(format!("--env={key}={value}")));
        }
        if let Some(cpus) = spec.cpus {
            create.push(OsString::from(format!("--cpus={cpus}")));
        }
        if let Some(memory_mb) = spec.memory_mb {
            create.push(OsString::from(format!("--memory={memory_mb}m")));
        }
        for (key, value) in &spec.labels {
            create.push(OsString::from("--label"));
            create.push(OsString::from(format!("{key}={value}")));
        }
        for mount in &spec.mounts {
            create.push(OsString::from("--mount"));
            create.push(OsString::from(format!(
                "type=bind,src={},dst={}",
                mount.host_path.display(),
                mount.container_path
            )));
        }
        create.push(OsString::from(&spec.image));
        create.push(OsString::from("sleep"));
        create.push(OsString::from("infinity"));
        let id = String::from_utf8(self.run("Docker create", create).await?).map_err(|error| {
            ToolSandboxError::new(format!("Docker returned a non-UTF-8 container id: {error}"))
        })?;
        let id = id.trim();
        if id.is_empty() {
            return Err(ToolSandboxError::new(
                "Docker create returned an empty container id",
            ));
        }
        Ok(ContainerId::new(id))
    }

    async fn start(&self, id: &ContainerId) -> Result<(), ToolSandboxError> {
        self.run(
            "Docker start",
            [OsString::from("start"), OsString::from(id.as_str())],
        )
        .await
        .map(|_| ())
    }

    async fn open_exec(
        &self,
        id: &ContainerId,
        argv: &[OsString],
    ) -> Result<Box<dyn FramedCommandIo>, ToolSandboxError> {
        let mut command = Command::new(&self.binary);
        command.arg("exec").arg("-i").arg(id.as_str()).args(argv);
        command.stdin(std::process::Stdio::null());
        command.stdout(std::process::Stdio::piped());
        command.stderr(std::process::Stdio::null());
        let mut child = spawn_docker_command(&mut command, &self.clock)
            .await
            .map_err(|error| {
                ToolSandboxError::new(format!(
                    "cannot start Docker exec for {}: {error}",
                    id.as_str()
                ))
            })?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| ToolSandboxError::new("Docker exec did not expose stdout"))?;
        Ok(Box::new(DockerExecIo {
            child,
            stdout,
            clock: self.clock.clone(),
            command_timeout_ns: self.command_timeout_ns,
        }))
    }

    async fn force_remove(
        &self,
        id: &ContainerId,
        timeout_ns: u64,
    ) -> Result<(), ToolSandboxError> {
        run_docker(
            &self.binary,
            self.clock.clone(),
            timeout_ns.max(1),
            "Docker rm --force",
            [
                OsString::from("rm"),
                OsString::from("--force"),
                OsString::from(id.as_str()),
            ],
        )
        .await
        .map(|_| ())
    }

    fn force_remove_on_drop(&self, id: &ContainerId) {
        let mut command = std::process::Command::new(&self.binary);
        command
            .arg("rm")
            .arg("--force")
            .arg(id.as_str())
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null());
        if let Err(error) = command.spawn() {
            tracing::warn!(
                error = %error,
                container_id = id.as_str(),
                "could not launch Docker cleanup after trace-open cancellation"
            );
        }
    }

    async fn list_by_label(
        &self,
        key: &str,
        value: &str,
    ) -> Result<Vec<ContainerId>, ToolSandboxError> {
        let output = self
            .run(
                "Docker ps",
                [
                    OsString::from("ps"),
                    OsString::from("--all"),
                    OsString::from("--quiet"),
                    OsString::from("--filter"),
                    OsString::from(format!("label={key}={value}")),
                ],
            )
            .await?;
        let output = String::from_utf8(output).map_err(|error| {
            ToolSandboxError::new(format!("Docker listed non-UTF-8 container ids: {error}"))
        })?;
        Ok(output
            .lines()
            .map(str::trim)
            .filter(|id| !id.is_empty())
            .map(ContainerId::new)
            .collect())
    }
}

struct DockerExecIo {
    child: Child,
    stdout: ChildStdout,
    clock: Rc<dyn Clock>,
    command_timeout_ns: u64,
}

#[async_trait(?Send)]
impl FramedCommandIo for DockerExecIo {
    async fn read(&mut self, output: &mut BytesMut) -> Result<usize, ToolSandboxError> {
        self.stdout.read_buf(output).await.map_err(|error| {
            ToolSandboxError::new(format!("cannot read Docker exec output: {error}"))
        })
    }

    async fn close(&mut self) -> Result<(), ToolSandboxError> {
        if let Some(status) = self.child.try_wait().map_err(|error| {
            ToolSandboxError::new(format!("cannot inspect Docker exec status: {error}"))
        })? {
            if status.success() {
                return Ok(());
            }
            return Err(ToolSandboxError::new(format!(
                "Docker exec exited unsuccessfully: {status}"
            )));
        }
        self.child.start_kill().map_err(|error| {
            ToolSandboxError::new(format!("cannot terminate Docker exec: {error}"))
        })?;
        wait_for_child(
            &mut self.child,
            self.clock.clone(),
            self.command_timeout_ns,
            "Docker exec",
        )
        .await
    }
}

async fn inspect_docker_sandbox(
    runtime: &dyn ContainerRuntime,
    environment: &ResolvedTraceEnvironment,
) -> Result<Option<DockerImageInspection>, TraceEnvironmentError> {
    ToolSandboxCapabilities {
        has_persistent_workspace: true,
        has_workspace_materialization: true,
        has_network_disabled: true,
        has_timeout_recycle: true,
    }
    .validate(environment)?;
    let inspection = runtime
        .inspect_image_facts(&environment.image)
        .await
        .map_err(|error| {
            TraceEnvironmentError::new(format!("Docker image preflight failed: {error}"))
        })?;
    if environment.kind == EnvironmentRecipe::PinchBench && environment.platform.is_some() {
        let inspection = inspection.ok_or_else(|| {
            TraceEnvironmentError::new(
                "Docker image preflight failed: Docker runtime did not report canonical PinchBench image facts",
            )
        })?;
        if inspection.platform != environment.platform.as_deref().unwrap_or_default() {
            return Err(TraceEnvironmentError::new(
                "Docker image preflight failed: daemon image platform does not match canonical PinchBench",
            ));
        }
        if PINCHBENCH_IMAGE_LABELS
            .iter()
            .any(|(key, value)| inspection.labels.get(*key).map(String::as_str) != Some(*value))
        {
            return Err(TraceEnvironmentError::new(
                "Docker image preflight failed: daemon image provenance does not match canonical PinchBench",
            ));
        }
        return Ok(Some(inspection));
    }
    // A restored eval image whose platform is provably not the daemon's
    // native platform fails before measured work: emulation is never
    // replayed silently. Runtimes that cannot prove the daemon platform
    // defer to the daemon's own create/start failure.
    if environment.kind == EnvironmentRecipe::EvalRun
        && let Some(image_inspection) = inspection.as_ref()
        && let Some(daemon_platform) = runtime.daemon_platform().await.map_err(|error| {
            TraceEnvironmentError::new(format!("Docker daemon preflight failed: {error}"))
        })?
        && image_inspection.platform != daemon_platform
    {
        return Err(TraceEnvironmentError::new(format!(
            "Docker image preflight failed: restored image platform {} is not the daemon's native platform {daemon_platform}",
            image_inspection.platform
        )));
    }
    if environment.kind != EnvironmentRecipe::OpenLab {
        return Ok(inspection);
    }
    let inspection = inspection.ok_or_else(|| {
        TraceEnvironmentError::new(
            "Docker image preflight failed: Docker runtime did not report an image identity and platform",
        )
    })?;
    if inspection.platform != environment.platform.as_deref().unwrap_or_default() {
        return Err(TraceEnvironmentError::new(
            "Docker image preflight failed: daemon image platform does not match the guarded Open Lab platform",
        ));
    }
    if !inspection
        .repo_digests
        .iter()
        .any(|digest| digest == &environment.image)
    {
        return Err(TraceEnvironmentError::new(
            "Docker image preflight failed: daemon image digests do not include the guarded Open Lab image",
        ));
    }
    Ok(Some(inspection))
}

/// Validate Docker's required isolation capabilities and resolve its image now.
pub async fn preflight_docker_sandbox(
    runtime: &dyn ContainerRuntime,
    environment: &ResolvedTraceEnvironment,
) -> Result<(), TraceEnvironmentError> {
    inspect_docker_sandbox(runtime, environment)
        .await
        .map(|_| ())
}

/// Force-remove only containers belonging to this exact persisted replay run.
///
/// Run-scoped cleanup outlives every trace environment, so it uses
/// `RUN_CLEANUP_REMOVE_TIMEOUT_NS` rather than one trace's configured deadline.
pub async fn cleanup_recorded_agent_containers(
    runtime: &dyn ContainerRuntime,
    replay_label: &str,
) -> Result<(), ToolSandboxError> {
    let label = replay_label.trim();
    if label.is_empty() {
        return Err(ToolSandboxError::new(
            "refusing Docker cleanup for an empty replay run label",
        ));
    }
    for id in runtime
        .list_by_label(CONTAINER_RUN_LABEL_KEY, label)
        .await?
    {
        runtime
            .force_remove(&id, RUN_CLEANUP_REMOVE_TIMEOUT_NS)
            .await?;
    }
    Ok(())
}

enum ContainerState {
    Idle,
    Live(ContainerId),
}

struct ContainerOpeningGuard<'a> {
    runtime: &'a dyn ContainerRuntime,
    cleanup_target: Option<ContainerId>,
    stop_timeout_ns: u64,
}

impl<'a> ContainerOpeningGuard<'a> {
    fn new(runtime: &'a dyn ContainerRuntime, container_name: &str, stop_timeout_ns: u64) -> Self {
        Self {
            runtime,
            cleanup_target: Some(ContainerId::new(container_name)),
            stop_timeout_ns,
        }
    }

    fn created(&mut self, id: ContainerId) {
        self.cleanup_target = Some(id);
    }

    fn disarm(&mut self) -> Result<ContainerId, ToolSandboxError> {
        self.cleanup_target.take().ok_or_else(|| {
            ToolSandboxError::new("Docker opening guard lost its container identity")
        })
    }

    async fn cleanup(&mut self) -> Result<(), ToolSandboxError> {
        let id = self.disarm()?;
        self.runtime.force_remove(&id, self.stop_timeout_ns).await
    }
}

impl Drop for ContainerOpeningGuard<'_> {
    fn drop(&mut self) {
        if let Some(id) = self.cleanup_target.take() {
            self.runtime.force_remove_on_drop(&id);
        }
    }
}

struct ContainerRemovalGuard<'a> {
    runtime: &'a dyn ContainerRuntime,
    cleanup_target: Option<ContainerId>,
}

impl<'a> ContainerRemovalGuard<'a> {
    fn new(runtime: &'a dyn ContainerRuntime, id: ContainerId) -> Self {
        Self {
            runtime,
            cleanup_target: Some(id),
        }
    }

    fn target(&self) -> Result<&ContainerId, ToolSandboxError> {
        self.cleanup_target.as_ref().ok_or_else(|| {
            ToolSandboxError::new("Docker removal guard lost its container identity")
        })
    }

    fn disarm(&mut self) -> Result<ContainerId, ToolSandboxError> {
        self.cleanup_target.take().ok_or_else(|| {
            ToolSandboxError::new("Docker removal guard lost its container identity")
        })
    }
}

impl Drop for ContainerRemovalGuard<'_> {
    fn drop(&mut self) {
        if let Some(id) = self.cleanup_target.take() {
            self.runtime.force_remove_on_drop(&id);
        }
    }
}

/// One trace-owned Docker container and its independently framed exec commands.
pub struct DockerSessionSandbox {
    environment: ResolvedTraceEnvironment,
    create_spec: ContainerCreateSpec,
    clock: Rc<dyn Clock>,
    runtime: Rc<dyn ContainerRuntime>,
    output_limit: usize,
    container: RefCell<ContainerState>,
    canonical_pinchbench_image_id: RefCell<Option<String>>,
    command_gate: Mutex<()>,
}

/// Worker-local factory retaining the Docker owners for one trace composition.
#[derive(Clone)]
pub struct DockerSandboxFactory {
    runtime: Rc<dyn ContainerRuntime>,
    clock: Rc<dyn Clock>,
    output_limit: usize,
}

impl DockerSandboxFactory {
    /// Freeze worker-local Docker dependencies before trace-specific creation.
    pub fn new(
        runtime: Rc<dyn ContainerRuntime>,
        clock: Rc<dyn Clock>,
        output_limit: usize,
    ) -> Self {
        Self {
            runtime,
            clock,
            output_limit,
        }
    }

    /// Create one Docker sandbox from already resolved and provisioned inputs.
    pub fn create(
        &self,
        environment: ResolvedTraceEnvironment,
        workspace_root: Option<PathBuf>,
        trace: TraceIdentity,
        replay_label: String,
    ) -> Result<Rc<DockerSessionSandbox>, ToolSandboxError> {
        Ok(Rc::new(DockerSessionSandbox::new(
            environment,
            workspace_root,
            trace,
            replay_label,
            self.clock.clone(),
            self.runtime.clone(),
            self.output_limit,
        )?))
    }
}

impl DockerSessionSandbox {
    /// Construct one sandbox without probing Docker; [`ToolSandbox::open`] preflights it.
    pub fn new(
        environment: ResolvedTraceEnvironment,
        workspace_root: Option<PathBuf>,
        trace: TraceIdentity,
        replay_label: String,
        clock: Rc<dyn Clock>,
        runtime: Rc<dyn ContainerRuntime>,
        output_limit: usize,
    ) -> Result<Self, ToolSandboxError> {
        let create_spec = ContainerCreateSpec::from_environment(
            &environment,
            workspace_root,
            &trace,
            &replay_label,
        )?;
        Ok(Self {
            environment,
            create_spec,
            clock,
            runtime,
            output_limit,
            container: RefCell::new(ContainerState::Idle),
            canonical_pinchbench_image_id: RefCell::new(None),
            command_gate: Mutex::new(()),
        })
    }

    /// Construct one sandbox from a non-replay trace invocation scope.
    pub fn new_for_invocation(
        environment: ResolvedTraceEnvironment,
        workspace_root: Option<PathBuf>,
        trace: TraceIdentity,
        invocation: TraceAgentInvocationContext,
        clock: Rc<dyn Clock>,
        runtime: Rc<dyn ContainerRuntime>,
        output_limit: usize,
    ) -> Result<Self, ToolSandboxError> {
        let create_spec = ContainerCreateSpec::from_invocation(
            &environment,
            workspace_root,
            &trace,
            &invocation,
        )?;
        Ok(Self {
            environment,
            create_spec,
            clock,
            runtime,
            output_limit,
            container: RefCell::new(ContainerState::Idle),
            canonical_pinchbench_image_id: RefCell::new(None),
            command_gate: Mutex::new(()),
        })
    }

    /// Construct the stock Docker CLI-backed sandbox.
    pub fn with_docker_cli(
        environment: ResolvedTraceEnvironment,
        workspace_root: Option<PathBuf>,
        trace: TraceIdentity,
        replay_label: String,
        clock: Rc<dyn Clock>,
        output_limit: usize,
    ) -> Result<Self, ToolSandboxError> {
        Self::new(
            environment,
            workspace_root,
            trace,
            replay_label,
            clock.clone(),
            Rc::new(DockerCliRuntime::new(clock.clone())),
            output_limit,
        )
    }

    async fn verify_canonical_pinchbench(&self, id: &ContainerId) -> Result<(), ToolSandboxError> {
        let sentinel = frame::mint_sentinel()?;
        let argv = command_argv(
            &self.environment.workspace.interpreter,
            PINCHBENCH_RUNTIME_VERIFICATION,
            &sentinel,
        )?;
        let mut io = self.runtime.open_exec(id, &argv).await?;
        let result = terminal_result(
            &mut *io,
            &sentinel,
            Some(self.environment.workspace.command_timeout_ns),
            self.clock.clone(),
            self.output_limit,
        )
        .await;
        match result {
            Ok(CommandEnd::Completed {
                output,
                exit_code: 0,
                ..
            }) => {
                io.close().await?;
                if !output.is_empty() {
                    tracing::debug!(
                        image_id = %id.as_str(),
                        output = %String::from_utf8_lossy(&output),
                        "verified canonical PinchBench image capabilities"
                    );
                }
                Ok(())
            }
            Ok(CommandEnd::Completed {
                output, exit_code, ..
            }) => {
                let _ = io.close().await;
                Err(ToolSandboxError::new(format!(
                    "canonical PinchBench image capability verification exited with {exit_code}: {}",
                    String::from_utf8_lossy(&output).trim()
                )))
            }
            Ok(CommandEnd::TimedOut { output, .. }) => {
                let _ = io.close().await;
                Err(ToolSandboxError::new(format!(
                    "canonical PinchBench image capability verification timed out: {}",
                    String::from_utf8_lossy(&output).trim()
                )))
            }
            Err(error) => {
                let _ = io.close().await;
                Err(ToolSandboxError::new(format!(
                    "canonical PinchBench image capability verification failed: {error}"
                )))
            }
        }
    }

    async fn open_unlocked(&self) -> Result<(), ToolSandboxError> {
        if matches!(*self.container.borrow(), ContainerState::Live(_)) {
            return Ok(());
        }
        let verify_pinchbench = self.environment.kind == EnvironmentRecipe::PinchBench
            && self.environment.platform.is_some();
        let admitted_pinchbench_image_id = verify_pinchbench
            .then(|| self.canonical_pinchbench_image_id.borrow().clone())
            .flatten();
        let inspection = if admitted_pinchbench_image_id.is_some() {
            None
        } else {
            inspect_docker_sandbox(self.runtime.as_ref(), &self.environment)
                .await
                .map_err(|error| ToolSandboxError::new(error.to_string()))?
        };
        let mut create_spec = self.create_spec.clone();
        if verify_pinchbench {
            create_spec.image = match admitted_pinchbench_image_id {
                Some(image_id) => image_id,
                None => inspection
                    .as_ref()
                    .ok_or_else(|| {
                        ToolSandboxError::new(
                            "canonical PinchBench image inspection did not return an image id",
                        )
                    })?
                    .id
                    .clone(),
            };
        }
        let mut opening = ContainerOpeningGuard::new(
            self.runtime.as_ref(),
            &create_spec.name,
            self.environment.lifecycle.stop_timeout_ns,
        );
        let id = self.runtime.create(&create_spec).await?;
        opening.created(id.clone());
        if let Err(start_error) = self.runtime.start(&id).await {
            let cleanup = opening.cleanup().await;
            return match cleanup {
                Ok(()) => Err(start_error),
                Err(cleanup_error) => Err(ToolSandboxError::new(format!(
                    "{start_error}; Docker cleanup after failed container start also failed: {cleanup_error}"
                ))),
            };
        }
        if verify_pinchbench
            && let Err(verification_error) = self.verify_canonical_pinchbench(&id).await
        {
            let cleanup = opening.cleanup().await;
            return match cleanup {
                Ok(()) => Err(verification_error),
                Err(cleanup_error) => Err(ToolSandboxError::new(format!(
                    "{verification_error}; Docker cleanup after failed PinchBench verification also failed: {cleanup_error}"
                ))),
            };
        }
        if verify_pinchbench && self.canonical_pinchbench_image_id.borrow().is_none() {
            self.canonical_pinchbench_image_id
                .replace(Some(create_spec.image.clone()));
        }
        self.container
            .replace(ContainerState::Live(opening.disarm()?));
        Ok(())
    }

    fn live_container(&self) -> Result<ContainerId, ToolSandboxError> {
        match &*self.container.borrow() {
            ContainerState::Live(id) => Ok(id.clone()),
            ContainerState::Idle => Err(ToolSandboxError::new(
                "Docker sandbox has no live container after open",
            )),
        }
    }

    async fn remove_unlocked(&self) -> Result<(), ToolSandboxError> {
        let previous = std::mem::replace(&mut *self.container.borrow_mut(), ContainerState::Idle);
        let ContainerState::Live(id) = previous else {
            return Ok(());
        };
        let mut removal = ContainerRemovalGuard::new(self.runtime.as_ref(), id);
        let fence_ns = self.environment.lifecycle.removal_fence_ns();
        let result = {
            let remove = self.runtime.force_remove(
                removal.target()?,
                self.environment.lifecycle.stop_timeout_ns,
            );
            tokio::pin!(remove);
            let timeout = self.clock.clone().sleep(fence_ns);
            tokio::pin!(timeout);
            tokio::select! {
                biased;
                result = &mut remove => Some(result),
                () = &mut timeout => None,
            }
        };
        match result {
            Some(Ok(())) => {
                removal.disarm()?;
                Ok(())
            }
            Some(Err(error)) => Err(error),
            None => Err(ToolSandboxError::new(timeout_message(
                "Docker container cleanup fence",
                fence_ns.unsigned_abs(),
                &[],
            ))),
        }
    }

    /// Run one command with its terminal-frame sentinel minted from `entropy`.
    ///
    /// Admission, sentinel minting and argv construction all precede
    /// `open_unlocked`, so a refusal or an entropy failure never creates a
    /// container. Production passes [`OsEntropy`] through [`ToolSandbox::run`].
    async fn run_minting(
        &self,
        command: &str,
        timeout_ns: Option<u64>,
        entropy: &mut impl EntropySource,
    ) -> Result<ToolCommandResult, ToolSandboxError> {
        let _command_turn = self.command_gate.lock().await;
        if refuses_containment_admission(command) {
            return Err(ToolSandboxError::new(
                "recorded-agent replay refused sandbox admission: detaching command or unresolved containment analysis; command content redacted",
            ));
        }
        // Everything that can refuse the command precedes the first provider
        // call: a refused or unframeable command never creates a container.
        let sentinel = frame::mint_sentinel_from(entropy)?;
        let argv = command_argv(&self.environment.workspace.interpreter, command, &sentinel)?;
        self.open_unlocked().await?;
        let id = self.live_container()?;
        let started_ns = self.clock.now_ns();
        let mut io = self.runtime.open_exec(&id, &argv).await?;
        let timeout_ns = timeout_ns.or(Some(self.environment.workspace.command_timeout_ns));
        match terminal_result(
            &mut *io,
            &sentinel,
            timeout_ns,
            self.clock.clone(),
            self.output_limit,
        )
        .await
        {
            Ok(CommandEnd::Completed {
                output,
                exit_code,
                is_output_truncated,
            }) => {
                io.close().await?;
                Ok(ToolCommandResult {
                    output: Bytes::from(output),
                    exit_code,
                    duration_ns: frame::elapsed_ns(started_ns, self.clock.now_ns()),
                    is_timed_out: false,
                    is_output_truncated,
                })
            }
            Ok(CommandEnd::TimedOut {
                output,
                is_output_truncated,
            }) => {
                let duration_ns = frame::elapsed_ns(started_ns, self.clock.now_ns());
                self.recycle_unlocked().await?;
                let _ = io.close().await;
                Ok(ToolCommandResult {
                    output: Bytes::from(output),
                    exit_code: 124,
                    duration_ns,
                    is_timed_out: true,
                    is_output_truncated,
                })
            }
            Err(error) => {
                let _ = io.close().await;
                let _ = self.remove_unlocked().await;
                Err(error)
            }
        }
    }

    async fn recycle_unlocked(&self) -> Result<(), ToolSandboxError> {
        self.remove_unlocked().await?;
        self.open_unlocked().await
    }
}

#[async_trait(?Send)]
impl ToolSandbox for DockerSessionSandbox {
    fn backend_identity(&self) -> TraceBackendIdentity {
        TraceBackendIdentity::Docker(self.environment.image.clone())
    }

    async fn open(&self) -> Result<(), ToolSandboxError> {
        let _command_turn = self.command_gate.lock().await;
        self.open_unlocked().await
    }

    async fn run(
        &self,
        command: &str,
        timeout_ns: Option<u64>,
    ) -> Result<ToolCommandResult, ToolSandboxError> {
        self.run_minting(command, timeout_ns, &mut OsEntropy).await
    }

    fn recovers_timed_out_commands(&self) -> bool {
        true
    }

    async fn recycle(&self) -> Result<(), ToolSandboxError> {
        let _command_turn = self.command_gate.lock().await;
        self.recycle_unlocked().await
    }

    async fn close(&self) -> Result<(), ToolSandboxError> {
        let _command_turn = self.command_gate.lock().await;
        self.remove_unlocked().await
    }
}

enum CommandEnd {
    Completed {
        output: Vec<u8>,
        exit_code: i32,
        is_output_truncated: bool,
    },
    TimedOut {
        output: Vec<u8>,
        is_output_truncated: bool,
    },
}

async fn terminal_result(
    io: &mut dyn FramedCommandIo,
    sentinel: &str,
    timeout_ns: Option<u64>,
    clock: Rc<dyn Clock>,
    output_limit: usize,
) -> Result<CommandEnd, ToolSandboxError> {
    let timeout_ns = timeout_ns.filter(|timeout| *timeout > 0);
    let timer = timeout_ns.map(|timeout| clock.clone().sleep(timeout.min(i64::MAX as u64) as i64));
    tokio::pin!(timer);
    let frame_prefix = [TERMINAL_PREFIX, sentinel.as_bytes(), b":"].concat();
    let mut wire = BytesMut::new();
    let mut output = Vec::new();
    let mut is_output_truncated = false;
    loop {
        let mut chunk = BytesMut::with_capacity(4096);
        let read = async {
            let count = io.read(&mut chunk).await?;
            Ok::<_, ToolSandboxError>((count, chunk))
        };
        let (count, chunk) = match timer.as_mut().as_pin_mut() {
            Some(timer) => tokio::select! {
                result = read => result?,
                () = timer => {
                    frame::capture_output(&wire, &mut output, &mut is_output_truncated, output_limit);
                    return Ok(CommandEnd::TimedOut { output, is_output_truncated });
                }
            },
            None => read.await?,
        };
        if count == 0 {
            return Err(ToolSandboxError::new(
                "Docker exec reached EOF before its terminal frame",
            ));
        }
        wire.extend_from_slice(&chunk);
        if let Some(exit_code) = frame::consume_terminal_frame(
            &mut wire,
            &frame_prefix,
            &mut output,
            &mut is_output_truncated,
            output_limit,
            "Docker exec",
        )? {
            return Ok(CommandEnd::Completed {
                output,
                exit_code,
                is_output_truncated,
            });
        }
    }
}

fn command_argv(
    interpreter: &[String],
    command: &str,
    sentinel: &str,
) -> Result<Vec<OsString>, ToolSandboxError> {
    if interpreter.is_empty() {
        return Err(ToolSandboxError::new(
            "Docker sandbox recipe has no command interpreter",
        ));
    }
    let interpreter_command = interpreter
        .iter()
        .map(|argument| shell_quote(argument))
        .collect::<Vec<_>>()
        .join(" ");
    let command = shell_quote(command);
    let script = format!(
        "exec 2>&1\n{interpreter_command} {command}\nstatus=$?\nprintf '\\0aiperf-terminal:{sentinel}:%d\\0' \"$status\"\nexit 0"
    );
    let mut argv = Vec::with_capacity(interpreter.len() + 1);
    argv.extend(interpreter.iter().map(OsString::from));
    argv.push(OsString::from(script));
    Ok(argv)
}

/// Quote one argument for the outer shell, allowing a nested interpreter to
/// evaluate even a command with unbalanced quoting and return its status.
fn shell_quote(value: &str) -> String {
    format!("'{}'", value.replace('\'', "'\\''"))
}

fn sanitize_container_component(raw: &str) -> String {
    let mut value = String::new();
    let mut previous_was_separator = false;
    for character in raw.chars() {
        if character.is_ascii_alphanumeric() {
            value.push(character.to_ascii_lowercase());
            previous_was_separator = false;
        } else if !previous_was_separator {
            value.push('-');
            previous_was_separator = true;
        }
    }
    let value = value.trim_matches('-');
    if value.is_empty() {
        "trace".to_string()
    } else {
        value.chars().take(48).collect()
    }
}

/// Trial count and spacing for absorbing a transient ETXTBSY on spawn; see
/// `spawn_docker_command`.
const SPAWN_ETXTBSY_RETRIES: u32 = 4;
const SPAWN_ETXTBSY_DELAY_NS: i64 = 25_000_000;

/// Spawn a Docker CLI child, absorbing a transient ETXTBSY. Exec of a binary
/// can race its own replacement — a package upgrade swapping `docker`, or a
/// test double published moments earlier on overlayfs — and the kernel
/// refuses while any writer holds the inode. The window closes when the
/// writer finishes, so a short bounded retry converts it into a delay.
async fn spawn_docker_command(
    command: &mut Command,
    clock: &Rc<dyn Clock>,
) -> std::io::Result<Child> {
    let mut retries = SPAWN_ETXTBSY_RETRIES;
    loop {
        match command.spawn() {
            Err(error) if error.raw_os_error() == Some(libc::ETXTBSY) && retries > 0 => {
                retries -= 1;
                clock.clone().sleep(SPAWN_ETXTBSY_DELAY_NS).await;
            }
            result => return result,
        }
    }
}

/// Run one argv-only Docker CLI invocation under an explicit clock deadline.
///
/// `operation` names the invocation for every failure this can report, so a
/// deadline breach identifies the failing subcommand rather than "Docker CLI".
async fn run_docker(
    binary: &Path,
    clock: Rc<dyn Clock>,
    timeout_ns: u64,
    operation: &str,
    args: impl IntoIterator<Item = OsString>,
) -> Result<Vec<u8>, ToolSandboxError> {
    let mut command = Command::new(binary);
    command.args(args);
    command.stdout(std::process::Stdio::piped());
    command.stderr(std::process::Stdio::piped());
    command.kill_on_drop(true);
    let mut child = spawn_docker_command(&mut command, &clock)
        .await
        .map_err(|error| ToolSandboxError::new(format!("cannot run {operation}: {error}")))?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| ToolSandboxError::new(format!("{operation} did not expose stdout")))?;
    let stderr = child
        .stderr
        .take()
        .ok_or_else(|| ToolSandboxError::new(format!("{operation} did not expose stderr")))?;
    // Both buffers outlive the awaited reader so a deadline breach can still
    // report whatever the daemon had already written before it stalled.
    let mut output = Vec::new();
    let mut error_output = Vec::new();
    let completed = {
        let wait = async {
            let mut stdout = stdout;
            let mut stderr = stderr;
            let (status, output_result, error_result) = tokio::join!(
                child.wait(),
                stdout.read_to_end(&mut output),
                stderr.read_to_end(&mut error_output),
            );
            let status = status.map_err(|error| {
                ToolSandboxError::new(format!("cannot wait for {operation}: {error}"))
            })?;
            output_result.map_err(|error| {
                ToolSandboxError::new(format!("cannot read {operation} stdout: {error}"))
            })?;
            error_result.map_err(|error| {
                ToolSandboxError::new(format!("cannot read {operation} stderr: {error}"))
            })?;
            Ok::<_, ToolSandboxError>(status)
        };
        tokio::pin!(wait);
        tokio::select! {
            result = &mut wait => Some(result?),
            () = clock.clone().sleep(timeout_ns.min(i64::MAX as u64) as i64) => None,
        }
    };
    let Some(status) = completed else {
        let _ = child.start_kill();
        let _ = wait_for_child(&mut child, clock, timeout_ns, operation).await;
        return Err(ToolSandboxError::new(timeout_message(
            operation,
            timeout_ns,
            &error_output,
        )));
    };
    if status.success() {
        Ok(output)
    } else {
        let stderr = String::from_utf8_lossy(&error_output);
        Err(ToolSandboxError::new(format!(
            "{operation} exited with {}: {}",
            status,
            stderr.trim()
        )))
    }
}

/// Render the operator-facing deadline breach for one named Docker invocation.
///
/// The text carries the operation, the exact budget it exceeded, and any
/// partial stderr, so the failure can be diagnosed without re-running the
/// subcommand by hand against a leftover container.
fn timeout_message(operation: &str, timeout_ns: u64, stderr: &[u8]) -> String {
    let seconds = timeout_ns as f64 / 1_000_000_000.0;
    let mut message = format!("{operation} timed out after {seconds:.3}s ({timeout_ns} ns budget)");
    let stderr = String::from_utf8_lossy(stderr);
    let stderr = stderr.trim();
    if !stderr.is_empty() {
        message.push_str("; stderr: ");
        message.push_str(stderr);
    }
    message
}

async fn wait_for_child(
    child: &mut Child,
    clock: Rc<dyn Clock>,
    timeout_ns: u64,
    operation: &str,
) -> Result<(), ToolSandboxError> {
    tokio::select! {
        result = child.wait() => result
            .map(|_| ())
            .map_err(|error| ToolSandboxError::new(format!("cannot reap {operation}: {error}"))),
        () = clock.sleep(timeout_ns.min(i64::MAX as u64) as i64) => Err(ToolSandboxError::new(format!("{operation} timed out while reaping"))),
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use aiperf_core::clock::SimClock;

    use super::*;

    struct CustodyDispatcher {
        is_open_cancelled: bool,
        close_mode: std::cell::Cell<u8>,
        close_calls: std::cell::Cell<usize>,
        dispatch_calls: std::cell::Cell<usize>,
    }

    #[async_trait(?Send)]
    impl ToolDispatcher for CustodyDispatcher {
        async fn open_trace(
            &self,
            _context: TraceOpenContext<'_>,
        ) -> Result<(), ToolDispatchError> {
            if self.is_open_cancelled {
                std::future::pending().await
            } else {
                Err(ToolDispatchError::new("injected open failure"))
            }
        }

        async fn dispatch(
            &self,
            _request: ToolDispatchRequest,
            _context: &ToolDispatchContext,
        ) -> Result<ToolDispatchResult, ToolDispatchError> {
            self.dispatch_calls.set(self.dispatch_calls.get() + 1);
            Err(ToolDispatchError::new("custody test executes no commands"))
        }

        async fn close_trace(&self, _trace: &TraceIdentity) -> Result<(), ToolDispatchError> {
            self.close_calls.set(self.close_calls.get() + 1);
            match self.close_mode.get() {
                0 => Err(ToolDispatchError::new("injected close failure")),
                1 => std::future::pending().await,
                _ => Ok(()),
            }
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn deferred_dispatcher_retains_open_and_close_custody_with_workspace() {
        for is_open_cancelled in [false, true] {
            for is_close_cancelled in [false, true] {
                let native = DeferredNativeToolDispatcher {
                    output_limit: DEFAULT_TOOL_OUTPUT_LIMIT,
                    runtime: Arc::new(|_, _| Rc::new(RecordingRuntime::default())),
                    sandbox_factory: None,
                    is_open: Cell::new(false),
                    inner: RefCell::new(None),
                    provisioned_workspace: RefCell::new(None),
                };
                let dispatcher = Rc::new(CustodyDispatcher {
                    is_open_cancelled,
                    close_mode: std::cell::Cell::new(u8::from(is_close_cancelled)),
                    close_calls: std::cell::Cell::new(0),
                    dispatch_calls: std::cell::Cell::new(0),
                });
                let trace = TraceIdentity {
                    run_id: "custody".into(),
                    trajectory_id: "custody".into(),
                    trace_id: "custody".into(),
                };
                let invocation =
                    TraceAgentInvocationContext::from_replay_label("custody", &trace, 0);
                let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
                let segments = aiperf_core::segment_store::LayeredSegmentStore::default();
                let spec = crate::graph::tools::WorkspaceSpec {
                    files: Vec::new(),
                    workdir: "/workspace".into(),
                    interpreter: vec!["sh".into(), "-c".into()],
                    mount_workspace: true,
                    command_timeout_ns: 1_000_000,
                };
                let workspace = SegmentWorkspaceProvisioner::new(&segments)
                    .provision(&spec)
                    .await
                    .unwrap();
                let root = workspace.root.clone();
                let context = || TraceOpenContext {
                    trace: &trace,
                    environment: None,
                    workspace: None,
                    clock: &clock,
                    segments: &segments,
                    invocation: &invocation,
                };
                {
                    let mut opening = Box::pin(native.open_dispatcher(
                        dispatcher.clone(),
                        Some(workspace),
                        context(),
                    ));
                    if is_open_cancelled {
                        assert!(futures::poll!(opening.as_mut()).is_pending());
                    } else {
                        assert!(opening.await.is_err());
                    }
                }
                assert!(root.is_dir());
                assert!(native.inner.borrow().is_some());
                assert!(
                    native
                        .dispatch(
                            ToolDispatchRequest::new("unsettled", "printf hello"),
                            &ToolDispatchContext::default()
                        )
                        .await
                        .is_err()
                );
                assert_eq!(
                    dispatcher.dispatch_calls.get(),
                    0,
                    "unsettled owners cannot receive commands"
                );
                assert!(
                    native
                        .open_trace(context())
                        .await
                        .unwrap_err()
                        .to_string()
                        .contains("already open")
                );
                {
                    let mut closing = Box::pin(native.close_trace(&trace));
                    if is_close_cancelled {
                        assert!(futures::poll!(closing.as_mut()).is_pending());
                    } else {
                        assert!(closing.await.is_err());
                    }
                }
                assert_eq!(dispatcher.close_calls.get(), 1);
                assert!(root.is_dir());
                assert!(native.inner.borrow().is_some());
                assert!(
                    native
                        .dispatch(
                            ToolDispatchRequest::new("unsettled", "printf hello"),
                            &ToolDispatchContext::default()
                        )
                        .await
                        .is_err()
                );
                assert_eq!(
                    dispatcher.dispatch_calls.get(),
                    0,
                    "unsettled owners cannot receive commands"
                );
                dispatcher.close_mode.set(2);
                native.close_trace(&trace).await.unwrap();
                assert_eq!(
                    dispatcher.close_calls.get(),
                    2,
                    "retry must reach the same owner"
                );
                assert!(native.inner.borrow().is_none());
                assert!(native.provisioned_workspace.borrow().is_none());
                assert!(!root.exists());
            }
        }
    }

    #[cfg(unix)]
    async fn execute_generated_wrapper(argv: &[OsString], sentinel: &str) -> (i32, Vec<u8>, bool) {
        let mut command = Command::new(&argv[0]);
        command
            .args(&argv[1..])
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null());
        let mut child = command.spawn().expect("spawn generated shell wrapper");
        let stdout = child.stdout.take().expect("wrapper stdout");
        let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
        let mut io = DockerExecIo {
            child,
            stdout,
            clock: clock.clone(),
            command_timeout_ns: 1_000_000_000,
        };
        let end = terminal_result(&mut io, sentinel, None, clock, 16 * 1024)
            .await
            .expect("generated wrapper emits a terminal frame");
        let CommandEnd::Completed {
            output,
            exit_code,
            is_output_truncated,
        } = end
        else {
            panic!("generated wrapper timed out");
        };
        io.close().await.expect("wrapper reaped");
        (exit_code, output, is_output_truncated)
    }

    #[cfg(unix)]
    #[tokio::test(flavor = "current_thread")]
    async fn malformed_recorded_quoting_returns_a_terminal_status_frame() {
        let sentinel = "malformed";
        let argv = command_argv(
            &["bash".into(), "-c".into()],
            "sed -i 'unterminated",
            sentinel,
        )
        .expect("malformed command remains frameable");
        assert_eq!(argv.len(), 3);
        assert_eq!(
            argv[..2].to_vec(),
            vec![OsString::from("bash"), OsString::from("-c")]
        );

        let (exit_code, output, is_output_truncated) =
            execute_generated_wrapper(&argv, sentinel).await;
        assert_eq!(exit_code, 2);
        assert!(!is_output_truncated);
        assert!(!output.is_empty());
    }

    #[cfg(unix)]
    #[tokio::test(flavor = "current_thread")]
    async fn ordinary_recorded_command_returns_status_and_output() {
        let sentinel = "ordinary";
        let argv = command_argv(
            &["bash".into(), "-c".into()],
            "printf 'ordinary output'",
            sentinel,
        )
        .expect("ordinary command remains frameable");
        assert_eq!(argv.len(), 3);
        assert_eq!(
            argv[..2].to_vec(),
            vec![OsString::from("bash"), OsString::from("-c")]
        );

        let (exit_code, output, is_output_truncated) =
            execute_generated_wrapper(&argv, sentinel).await;
        assert_eq!(exit_code, 0);
        assert!(!is_output_truncated);
        assert!(String::from_utf8_lossy(&output).contains("ordinary output"));
    }

    #[cfg(unix)]
    #[tokio::test(flavor = "current_thread")]
    async fn canonical_verification_preserves_interpreter_argv_shape() {
        let runtime = Rc::new(RecordingRuntime::default());
        let sandbox = sandbox(&runtime, bash());
        let id = ContainerId::new("canonical-verification");
        sandbox
            .verify_canonical_pinchbench(&id)
            .await
            .expect_err("the recording runtime refuses canonical verification");

        let argv = runtime.exec_argv.borrow();
        assert_eq!(argv.len(), 3);
        assert_eq!(
            argv[..2].to_vec(),
            vec![OsString::from("bash"), OsString::from("-lc")]
        );
        assert!(
            argv[2]
                .to_string_lossy()
                .starts_with("exec 2>&1\n'bash' '-lc' ")
        );
    }

    const REFUSED_COMMAND: &str = "nohup sleep 100 &";
    const ENTROPY_FAILURE: &str = "injected entropy failure";

    /// Records every provider call; none may succeed, so a call that does
    /// happen is both counted and visible as a distinct error.
    #[derive(Default)]
    struct RecordingRuntime {
        calls: RefCell<Vec<&'static str>>,
        exec_argv: RefCell<Vec<OsString>>,
    }

    impl RecordingRuntime {
        fn record<T>(&self, call: &'static str) -> Result<T, ToolSandboxError> {
            self.calls.borrow_mut().push(call);
            Err(ToolSandboxError::new(format!(
                "unexpected provider call: {call}"
            )))
        }
    }

    #[async_trait(?Send)]
    impl ContainerRuntime for RecordingRuntime {
        async fn inspect_image(&self, _image: &str) -> Result<(), ToolSandboxError> {
            self.record("inspect_image")
        }

        async fn create(
            &self,
            _spec: &ContainerCreateSpec,
        ) -> Result<ContainerId, ToolSandboxError> {
            self.record("create")
        }

        async fn start(&self, _id: &ContainerId) -> Result<(), ToolSandboxError> {
            self.record("start")
        }

        async fn open_exec(
            &self,
            _id: &ContainerId,
            argv: &[OsString],
        ) -> Result<Box<dyn FramedCommandIo>, ToolSandboxError> {
            *self.exec_argv.borrow_mut() = argv.to_vec();
            self.record("open_exec")
        }

        async fn force_remove(
            &self,
            _id: &ContainerId,
            _timeout_ns: u64,
        ) -> Result<(), ToolSandboxError> {
            self.record("force_remove")
        }

        async fn list_by_label(
            &self,
            _key: &str,
            _value: &str,
        ) -> Result<Vec<ContainerId>, ToolSandboxError> {
            self.record("list_by_label")
        }
    }

    /// Counts fills and always fails.
    #[derive(Default)]
    struct FailingEntropy {
        fills: usize,
    }

    impl EntropySource for FailingEntropy {
        type Error = &'static str;

        fn fill(&mut self, _dest: &mut [u8]) -> Result<(), Self::Error> {
            self.fills += 1;
            Err(ENTROPY_FAILURE)
        }
    }

    fn sandbox(runtime: &Rc<RecordingRuntime>, interpreter: Vec<String>) -> DockerSessionSandbox {
        DockerSessionSandbox::new(
            ResolvedTraceEnvironment {
                kind: EnvironmentRecipe::SweBench,
                backend: ToolExecutionBackend::Docker,
                image: "recipe-image:v1".to_string(),
                platform: None,
                workspace: super::super::WorkspaceSpec {
                    files: Vec::new(),
                    workdir: "/testbed".to_string(),
                    interpreter,
                    mount_workspace: false,
                    command_timeout_ns: 30_000_000_000,
                },
                lifecycle: ContainerLifecycleBounds::default(),
                user: None,
                environment: BTreeMap::new(),
                resources: None,
                network: RestoredNetwork::Disabled,
            },
            None,
            TraceIdentity {
                run_id: "run".to_string(),
                trajectory_id: "trajectory".to_string(),
                trace_id: "trace".to_string(),
            },
            "replay-label".to_string(),
            Rc::new(SimClock::new()),
            runtime.clone(),
            1 << 20,
        )
        .expect("the sandbox is constructible")
    }

    fn bash() -> Vec<String> {
        vec!["bash".to_string(), "-lc".to_string()]
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_failed_sentinel_mint_creates_no_container() {
        let runtime = Rc::new(RecordingRuntime::default());
        let sandbox = sandbox(&runtime, bash());
        let mut entropy = FailingEntropy::default();

        let error = sandbox
            .run_minting("echo hello", None, &mut entropy)
            .await
            .expect_err("a failed mint refuses the command");

        assert!(
            error.to_string().contains(ENTROPY_FAILURE),
            "the entropy failure is the reported cause: {error}"
        );
        assert_eq!(entropy.fills, 1, "one sentinel mint was attempted");
        assert!(
            runtime.calls.borrow().is_empty(),
            "no provider call may precede a sentinel: {:?}",
            runtime.calls.borrow()
        );
        assert!(matches!(*sandbox.container.borrow(), ContainerState::Idle));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_refused_command_neither_mints_nor_creates_a_container() {
        let runtime = Rc::new(RecordingRuntime::default());
        let sandbox = sandbox(&runtime, bash());
        let mut entropy = FailingEntropy::default();

        let error = sandbox
            .run_minting(REFUSED_COMMAND, None, &mut entropy)
            .await
            .expect_err("admission refuses a detaching command");

        assert!(
            error.to_string().contains("refused sandbox admission"),
            "admission, not entropy, is the reported cause: {error}"
        );
        assert_eq!(entropy.fills, 0, "a refused command mints nothing");
        assert!(runtime.calls.borrow().is_empty());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn an_unframeable_command_creates_no_container() {
        let runtime = Rc::new(RecordingRuntime::default());
        let sandbox = sandbox(&runtime, Vec::new());

        let error = sandbox
            .run_minting("echo hello", None, &mut OsEntropy)
            .await
            .expect_err("a recipe without an interpreter cannot frame a command");

        assert!(
            error.to_string().contains("no command interpreter"),
            "{error}"
        );
        assert!(runtime.calls.borrow().is_empty());
    }
}
