// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Contract coverage for the Docker recorded-agent tool sandbox.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, VecDeque};
use std::ffi::OsString;
use std::future::pending;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use bytes::{Bytes, BytesMut};
use futures::future::{AbortHandle, Abortable};

use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;
use aiperf_core::clock::SimClock;
use aiperf_core::rng::RngRoot;
use aiperf_core::segment_store::LayeredSegmentBuilder;
use aiperf_workloads::graph::driver::{TraceAgentInvocationContext, TraceIdentity};
use aiperf_workloads::graph::recorded_agent::DEFAULT_PINCHBENCH_COMMAND_TIMEOUT_NS;
use aiperf_workloads::graph::replay::ReplayRunIdentity;
use aiperf_workloads::graph::replay::{
    ReplayArtifactPaths, ReplayTraceSupplement, TraceTerminalReason, write_replay_artifacts,
};
use aiperf_workloads::graph::supplement::TraceToolMeasurement;
use aiperf_workloads::graph::tools::{
    CONTAINER_RUN_LABEL_KEY, ContainerCreateSpec, ContainerId, ContainerLifecycleBounds,
    ContainerRuntime, DockerSessionSandbox, DockerToolDispatcherFactory, EnvironmentRecipe,
    EnvironmentToolDispatcher, FramedCommandIo, GuardedToolCommandPolicy, ResolvedTraceEnvironment,
    ToolCommandResult, ToolDispatchContext, ToolDispatchRequest, ToolDispatcher,
    ToolDispatcherFactory, ToolExecutionBackend, ToolSandbox, ToolSandboxError, TraceOpenContext,
    WorkspaceFile, WorkspaceSpec, cleanup_recorded_agent_containers, preflight_docker_sandbox,
};

use aiperf_engine::capture::control_hooks::cleanup_recorded_agent_docker_on_shutdown;
use aiperf_engine::runtime::application::preflight_recorded_agent_docker_environments;

struct FakeIo {
    output: VecDeque<Bytes>,
}

#[async_trait(?Send)]
impl FramedCommandIo for FakeIo {
    async fn read(&mut self, output: &mut BytesMut) -> Result<usize, ToolSandboxError> {
        let chunk = match self.output.pop_front() {
            Some(chunk) => chunk,
            None => pending().await,
        };
        let count = chunk.len();
        output.extend_from_slice(&chunk);
        Ok(count)
    }

    async fn close(&mut self) -> Result<(), ToolSandboxError> {
        Ok(())
    }
}

struct FakeRuntime {
    created: RefCell<Vec<ContainerCreateSpec>>,
    exec_argv: RefCell<Vec<Vec<OsString>>>,
    remove_count: Cell<u8>,
    next_id: Cell<u8>,
    has_suspended_create: Cell<bool>,
    has_start_failure: Cell<bool>,
    has_suspended_start: Cell<bool>,
    has_remove_failure: Cell<bool>,
    outputs: RefCell<VecDeque<Vec<Bytes>>>,
    inspected_images: RefCell<Vec<String>>,
    label_queries: RefCell<Vec<(String, String)>>,
    listed: RefCell<Vec<ContainerId>>,
}

#[derive(Default)]
struct SharedRuntimeState {
    created: Vec<ContainerCreateSpec>,
    removed: usize,
}

struct SharedRuntime {
    state: Arc<Mutex<SharedRuntimeState>>,
}

#[async_trait(?Send)]
impl ContainerRuntime for SharedRuntime {
    async fn inspect_image(&self, _image: &str) -> Result<(), ToolSandboxError> {
        Ok(())
    }

    async fn create(&self, spec: &ContainerCreateSpec) -> Result<ContainerId, ToolSandboxError> {
        self.state.lock().unwrap().created.push(spec.clone());
        Ok(ContainerId::new("shared-container"))
    }

    async fn start(&self, _id: &ContainerId) -> Result<(), ToolSandboxError> {
        Ok(())
    }

    async fn open_exec(
        &self,
        _id: &ContainerId,
        _argv: &[OsString],
    ) -> Result<Box<dyn FramedCommandIo>, ToolSandboxError> {
        Err(ToolSandboxError::new("test does not execute a command"))
    }

    async fn force_remove(
        &self,
        _id: &ContainerId,
        _timeout_ns: u64,
    ) -> Result<(), ToolSandboxError> {
        self.state.lock().unwrap().removed += 1;
        Ok(())
    }

    fn force_remove_on_drop(&self, _id: &ContainerId) {
        self.state.lock().unwrap().removed += 1;
    }

    async fn list_by_label(
        &self,
        _key: &str,
        _value: &str,
    ) -> Result<Vec<ContainerId>, ToolSandboxError> {
        Ok(Vec::new())
    }
}

struct LocalCaptureSandbox;

#[async_trait(?Send)]
impl ToolSandbox for LocalCaptureSandbox {
    async fn open(&self) -> Result<(), ToolSandboxError> {
        Ok(())
    }

    async fn run(
        &self,
        _command: &str,
        _timeout_ns: Option<u64>,
    ) -> Result<ToolCommandResult, ToolSandboxError> {
        Ok(ToolCommandResult::completed(0, Bytes::new()))
    }

    async fn recycle(&self) -> Result<(), ToolSandboxError> {
        Ok(())
    }

    async fn close(&self) -> Result<(), ToolSandboxError> {
        Ok(())
    }
}

impl FakeRuntime {
    fn new(outputs: impl IntoIterator<Item = Vec<Bytes>>) -> Self {
        Self {
            created: RefCell::new(Vec::new()),
            exec_argv: RefCell::new(Vec::new()),
            remove_count: Cell::new(0),
            next_id: Cell::new(0),
            has_suspended_create: Cell::new(false),
            has_start_failure: Cell::new(false),
            has_suspended_start: Cell::new(false),
            has_remove_failure: Cell::new(false),
            outputs: RefCell::new(outputs.into_iter().collect()),
            inspected_images: RefCell::new(Vec::new()),
            label_queries: RefCell::new(Vec::new()),
            listed: RefCell::new(Vec::new()),
        }
    }

    fn with_listed(self, containers: impl IntoIterator<Item = ContainerId>) -> Self {
        self.listed.replace(containers.into_iter().collect());
        self
    }

    fn with_start_failure(self) -> Self {
        self.has_start_failure.set(true);
        self
    }

    fn with_suspended_start(self) -> Self {
        self.has_suspended_start.set(true);
        self
    }

    fn with_suspended_create(self) -> Self {
        self.has_suspended_create.set(true);
        self
    }

    fn with_remove_failure(self) -> Self {
        self.has_remove_failure.set(true);
        self
    }
}

#[async_trait(?Send)]
impl ContainerRuntime for FakeRuntime {
    async fn inspect_image(&self, image: &str) -> Result<(), ToolSandboxError> {
        self.inspected_images.borrow_mut().push(image.to_string());
        Ok(())
    }

    async fn create(&self, spec: &ContainerCreateSpec) -> Result<ContainerId, ToolSandboxError> {
        self.created.borrow_mut().push(spec.clone());
        if self.has_suspended_create.get() {
            return pending().await;
        }
        let sequence = self.next_id.get();
        self.next_id.set(sequence.saturating_add(1));
        Ok(ContainerId::new(format!("container-{sequence}")))
    }

    async fn start(&self, _id: &ContainerId) -> Result<(), ToolSandboxError> {
        if self.has_suspended_start.get() {
            return pending().await;
        }
        if self.has_start_failure.get() {
            return Err(ToolSandboxError::new("fake Docker start failed"));
        }
        Ok(())
    }

    async fn open_exec(
        &self,
        _id: &ContainerId,
        argv: &[OsString],
    ) -> Result<Box<dyn FramedCommandIo>, ToolSandboxError> {
        self.exec_argv.borrow_mut().push(argv.to_vec());
        let mut output = self
            .outputs
            .borrow_mut()
            .pop_front()
            .unwrap_or_default()
            .into_iter()
            .flatten()
            .collect::<Vec<_>>();
        if !output.is_empty() {
            let script = argv
                .last()
                .expect("Docker exec command includes the framed script")
                .to_string_lossy();
            let marker = script
                .split("aiperf-terminal:")
                .nth(1)
                .and_then(|tail| tail.split(":%d\\0").next())
                .expect("framed script includes one terminal marker");
            output.extend_from_slice(b"\0aiperf-terminal:");
            output.extend_from_slice(marker.as_bytes());
            output.extend_from_slice(b":0\0");
        }
        Ok(Box::new(FakeIo {
            output: if !output.is_empty() {
                VecDeque::from([Bytes::from(output)])
            } else {
                Default::default()
            },
        }))
    }

    async fn force_remove(
        &self,
        _id: &ContainerId,
        _timeout_ns: u64,
    ) -> Result<(), ToolSandboxError> {
        self.remove_count
            .set(self.remove_count.get().saturating_add(1));
        if self.has_remove_failure.get() {
            return Err(ToolSandboxError::new("fake Docker removal failed"));
        }
        Ok(())
    }

    fn force_remove_on_drop(&self, _id: &ContainerId) {
        self.remove_count
            .set(self.remove_count.get().saturating_add(1));
    }

    async fn list_by_label(
        &self,
        key: &str,
        value: &str,
    ) -> Result<Vec<ContainerId>, ToolSandboxError> {
        self.label_queries
            .borrow_mut()
            .push((key.to_string(), value.to_string()));
        Ok(self.listed.borrow().clone())
    }
}

#[tokio::test(flavor = "current_thread")]
async fn cancellation_while_docker_create_is_pending_removes_by_name_once() {
    let runtime = Rc::new(FakeRuntime::new([]).with_suspended_create());
    let sandbox = Rc::new(
        DockerSessionSandbox::new(
            swe_environment(),
            None,
            trace(),
            ReplayRunIdentity::mint(RngRoot::new(Some(4)), "persisted-run")
                .label()
                .to_owned(),
            RealClock::new(),
            runtime.clone(),
            1024,
        )
        .expect("sandbox is constructed"),
    );
    let (abort, registration) = AbortHandle::new_pair();
    let mut opening = Box::pin(Abortable::new(sandbox.open(), registration));
    tokio::select! {
        biased;
        result = &mut opening => panic!("open unexpectedly completed: {result:?}"),
        () = tokio::task::yield_now() => {}
    }
    assert_eq!(runtime.created.borrow().len(), 1);

    abort.abort();
    assert!(opening.as_mut().await.is_err());
    drop(opening);
    assert_eq!(runtime.remove_count.get(), 1);
    sandbox.close().await.expect("close remains idempotent");
    assert_eq!(runtime.remove_count.get(), 1);
}

#[tokio::test(flavor = "current_thread")]
async fn cancellation_while_docker_start_is_pending_removes_the_created_container_once() {
    let runtime = Rc::new(FakeRuntime::new([]).with_suspended_start());
    let sandbox = Rc::new(
        DockerSessionSandbox::new(
            swe_environment(),
            None,
            trace(),
            ReplayRunIdentity::mint(RngRoot::new(Some(5)), "persisted-run")
                .label()
                .to_owned(),
            RealClock::new(),
            runtime.clone(),
            1024,
        )
        .expect("sandbox is constructed"),
    );
    let (abort, registration) = AbortHandle::new_pair();
    let mut opening = Box::pin(Abortable::new(sandbox.open(), registration));
    tokio::select! {
        biased;
        result = &mut opening => panic!("open unexpectedly completed: {result:?}"),
        () = tokio::task::yield_now() => {}
    }
    assert_eq!(runtime.created.borrow().len(), 1);

    abort.abort();
    assert!(opening.as_mut().await.is_err());
    drop(opening);
    assert_eq!(runtime.remove_count.get(), 1);
    sandbox.close().await.expect("close remains idempotent");
    assert_eq!(runtime.remove_count.get(), 1);
}

fn pinch_environment() -> ResolvedTraceEnvironment {
    ResolvedTraceEnvironment {
        kind: EnvironmentRecipe::PinchBench,
        backend: aiperf_workloads::graph::tools::ToolExecutionBackend::Docker,
        image: "aiperf-recorded-agent-pinchbench:v1".into(),
        platform: None,
        workspace: WorkspaceSpec {
            files: Vec::new(),
            workdir: "/workspace".into(),
            interpreter: vec!["bash".into(), "-lc".into()],
            mount_workspace: true,
            command_timeout_ns: 30_000_000_000,
        },
        lifecycle: ContainerLifecycleBounds::default(),
        user: None,
        environment: std::collections::BTreeMap::new(),
        resources: None,
        network: aiperf_workloads::graph::tools::RestoredNetwork::Disabled,
    }
}

fn swe_environment() -> ResolvedTraceEnvironment {
    ResolvedTraceEnvironment {
        kind: EnvironmentRecipe::SweBench,
        backend: aiperf_workloads::graph::tools::ToolExecutionBackend::Docker,
        image: "swebench/task:latest".into(),
        platform: None,
        workspace: WorkspaceSpec::image_native(
            "/testbed",
            vec!["bash".into(), "-c".into()],
            60_000_000_000,
        ),
        lifecycle: ContainerLifecycleBounds::default(),
        user: None,
        environment: std::collections::BTreeMap::new(),
        resources: None,
        network: aiperf_workloads::graph::tools::RestoredNetwork::Disabled,
    }
}

fn trace() -> TraceIdentity {
    TraceIdentity {
        run_id: "run".into(),
        trajectory_id: "trajectory".into(),
        trace_id: "trace / untrusted".into(),
    }
}

#[tokio::test(flavor = "current_thread")]
async fn dispatch_capture_uses_local_docker_and_mixed_backend_labels() {
    let docker_runtime = Rc::new(FakeRuntime::new([vec![Bytes::from_static(b"docker")]]));
    let docker = Rc::new(
        DockerSessionSandbox::new(
            pinch_environment(),
            Some(PathBuf::from("/tmp/pinch-workspace")),
            trace(),
            ReplayRunIdentity::mint(RngRoot::new(Some(29)), "replay-run-29")
                .label()
                .to_owned(),
            RealClock::new(),
            docker_runtime,
            4096,
        )
        .expect("valid Docker sandbox"),
    );
    let docker_dispatcher =
        EnvironmentToolDispatcher::new(docker, Rc::new(GuardedToolCommandPolicy));
    let docker_result = docker_dispatcher
        .dispatch(
            ToolDispatchRequest::new("docker-call", "printf docker"),
            &ToolDispatchContext::default(),
        )
        .await
        .expect("Docker tool dispatch completes");
    let local_dispatcher = EnvironmentToolDispatcher::new(
        Rc::new(LocalCaptureSandbox),
        Rc::new(GuardedToolCommandPolicy),
    );
    let local_result = local_dispatcher
        .dispatch(
            ToolDispatchRequest::new("local-call", "printf local"),
            &ToolDispatchContext::default(),
        )
        .await
        .expect("local tool dispatch completes");
    let artifact_dir = tempfile::tempdir().expect("artifact directory");
    let tool_path = artifact_dir.path().join("tool-time.json");
    let tools = vec![
        TraceToolMeasurement::new(
            local_result.duration_ns as f64 / 1_000_000_000.0,
            local_dispatcher.backend_identity().artifact_label(),
        )
        .with_call_index(0),
        TraceToolMeasurement::new(
            docker_result.duration_ns as f64 / 1_000_000_000.0,
            docker_dispatcher.backend_identity().artifact_label(),
        )
        .with_call_index(1),
    ];
    write_replay_artifacts(
        &ReplayArtifactPaths {
            tool_time_path: Some(tool_path.clone()),
            ..ReplayArtifactPaths::default()
        },
        &[ReplayTraceSupplement {
            trace_id: "trace".into(),
            trajectory_id: "trajectory".into(),
            worker_id: 0,
            completed: true,
            terminal_reason: TraceTerminalReason::Exhausted,
            failure_cause: None,
            calls: Vec::new(),
            tools,
            trace_wall_ms: 1.0,
            warmup: None,
        }],
    )
    .expect("capture writes strict tool-time artifact");
    let tool_time: serde_json::Value =
        serde_json::from_slice(&std::fs::read(tool_path).expect("tool-time artifact"))
            .expect("strict tool-time JSON");
    assert_eq!(tool_time["backend"], "mixed");
    assert_eq!(
        docker_dispatcher.backend_identity().artifact_label(),
        "docker:aiperf-recorded-agent-pinchbench:v1"
    );
    assert_eq!(
        local_dispatcher.backend_identity().artifact_label(),
        "local"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn docker_uses_recipe_argv_network_none_and_exact_run_label() {
    // This catches a Docker backend that weakens isolation, mounts a Pinch
    // workspace somewhere other than its recipe path, or derives cleanup scope
    // from an untrusted trace id rather than the controller-minted run identity.
    let runtime = Rc::new(FakeRuntime::new([vec![Bytes::from_static(b"result")]]));
    let identity = ReplayRunIdentity::mint(RngRoot::new(Some(17)), "  replay-run-17  ");
    let sandbox = DockerSessionSandbox::new(
        pinch_environment(),
        Some(PathBuf::from("/tmp/pinch-workspace")),
        trace(),
        identity.label().to_owned(),
        RealClock::new(),
        runtime.clone(),
        4096,
    )
    .expect("valid Pinch recipe creates a Docker sandbox");

    sandbox
        .open()
        .await
        .expect("container starts before timing");
    let result = sandbox
        .run("printf result", None)
        .await
        .expect("framed docker exec completes");

    assert_eq!(result.output, Bytes::from_static(b"result"));
    {
        let created = runtime.created.borrow();
        assert_eq!(created.len(), 1);
        assert!(created[0].has_network_disabled);
        assert_eq!(created[0].workdir, "/workspace");
        assert_eq!(created[0].image, "aiperf-recorded-agent-pinchbench:v1");
        assert_eq!(created[0].mounts.len(), 1);
        assert_eq!(
            created[0].mounts[0].host_path,
            PathBuf::from("/tmp/pinch-workspace")
        );
        assert_eq!(created[0].mounts[0].container_path, "/workspace");
        assert_eq!(
            created[0].labels,
            BTreeMap::from([(
                "aiperf.recorded-agent.run-label".to_string(),
                "replay-run-17".to_string(),
            )])
        );
        assert!(
            created[0]
                .name
                .starts_with("aiperf-recorded-agent-trace-untrusted-")
        );
    }
    let recipe_argv = {
        let argv = runtime.exec_argv.borrow();
        assert_eq!(argv.len(), 1);
        assert_eq!(argv[0][0], OsString::from("bash"));
        assert_eq!(argv[0][1], OsString::from("-lc"));
        let script = argv[0][2].to_string_lossy();
        assert!(script.contains("\n'bash' '-lc' 'printf result'\n"));
        argv[0].clone()
    };
    let output = tokio::process::Command::new(&recipe_argv[0])
        .args(&recipe_argv[1..])
        .output()
        .await
        .expect("recipe argv runs without Docker");
    assert!(output.status.success());
    assert!(output.stdout.starts_with(b"result\0aiperf-terminal:"));
    assert!(output.stdout.ends_with(b":0\0"));
}

#[tokio::test(flavor = "current_thread")]
async fn failed_container_start_force_removes_the_created_orphan() {
    // This catches a split Docker create/start path that returns the start
    // error while leaving the just-created detached container behind.
    let runtime = Rc::new(FakeRuntime::new([]).with_start_failure());
    let sandbox = DockerSessionSandbox::new(
        pinch_environment(),
        Some(PathBuf::from("/tmp/pinch-workspace")),
        trace(),
        ReplayRunIdentity::mint(RngRoot::new(Some(20)), "replay-run-20")
            .label()
            .to_owned(),
        RealClock::new(),
        runtime.clone(),
        4096,
    )
    .expect("valid Pinch recipe creates a Docker sandbox");

    let error = sandbox
        .open()
        .await
        .expect_err("failed Docker start rejects the sandbox");

    assert!(error.to_string().contains("start failed"));
    assert_eq!(runtime.created.borrow().len(), 1);
    assert_eq!(runtime.remove_count.get(), 1);
}

#[tokio::test(flavor = "current_thread")]
async fn failed_container_close_falls_back_once_and_remains_idempotent() {
    let runtime = Rc::new(FakeRuntime::new([]).with_remove_failure());
    let sandbox = DockerSessionSandbox::new(
        swe_environment(),
        None,
        trace(),
        ReplayRunIdentity::mint(RngRoot::new(Some(4)), "persisted-run")
            .label()
            .to_owned(),
        RealClock::new(),
        runtime.clone(),
        1024,
    )
    .expect("sandbox is constructed");
    sandbox.open().await.expect("sandbox opens");

    let error = sandbox
        .close()
        .await
        .expect_err("awaited Docker removal fails");
    assert!(error.to_string().contains("fake Docker removal failed"));
    assert_eq!(runtime.remove_count.get(), 2);
    sandbox
        .close()
        .await
        .expect("closed sandbox remains idempotent");
    assert_eq!(runtime.remove_count.get(), 2);
}

#[tokio::test(flavor = "current_thread")]
async fn docker_recipe_wrapper_emits_a_terminal_frame_after_raw_shell_exit() {
    // This catches appending the terminal frame after a raw command that calls
    // `exit`, which leaves Docker exec at EOF and misclassifies a normal
    // nonzero tool result as sandbox infrastructure failure.
    let runtime = Rc::new(FakeRuntime::new([vec![Bytes::from_static(b"begin")]]));
    let sandbox = DockerSessionSandbox::new(
        pinch_environment(),
        Some(PathBuf::from("/tmp/pinch-workspace")),
        trace(),
        ReplayRunIdentity::mint(RngRoot::new(Some(22)), "replay-run-22")
            .label()
            .to_owned(),
        RealClock::new(),
        runtime.clone(),
        4096,
    )
    .expect("valid Pinch recipe creates a Docker sandbox");

    sandbox
        .open()
        .await
        .expect("container starts before timing");
    let result = sandbox
        .run("printf begin; exit 7", None)
        .await
        .expect("fake framed command completes");
    assert_eq!(result.exit_code, 0);
    let argv = runtime.exec_argv.borrow()[0].clone();
    let output = tokio::process::Command::new(&argv[0])
        .args(&argv[1..])
        .output()
        .await
        .expect("recipe argv executes without Docker");
    assert!(output.status.success());
    assert!(output.stdout.starts_with(b"begin\0aiperf-terminal:"));
    assert!(output.stdout.ends_with(b":7\0"));
}

#[tokio::test(flavor = "current_thread")]
async fn timeout_recycles_container_and_close_force_removes_once() {
    // This catches a timeout that leaves descendants in the old container or a
    // non-idempotent close that widens cleanup beyond the active container.
    let runtime = Rc::new(FakeRuntime::new([
        Vec::new(),
        vec![Bytes::from_static(b"next")],
    ]));
    let sandbox = DockerSessionSandbox::new(
        pinch_environment(),
        Some(PathBuf::from("/tmp/pinch-workspace")),
        trace(),
        ReplayRunIdentity::mint(RngRoot::new(Some(18)), "replay-run-18")
            .label()
            .to_owned(),
        RealClock::new(),
        runtime.clone(),
        4096,
    )
    .expect("valid Pinch recipe creates a Docker sandbox");

    sandbox.open().await.expect("first container starts");
    let timed_out = sandbox
        .run("sleep forever", Some(1))
        .await
        .expect("timeout recovers the sandbox");
    assert!(timed_out.is_timed_out);
    let next = sandbox
        .run("printf next", None)
        .await
        .expect("recycled container accepts next command");
    assert_eq!(next.output, Bytes::from_static(b"next"));
    sandbox
        .close()
        .await
        .expect("close removes active container");
    sandbox.close().await.expect("second close is idempotent");

    assert_eq!(runtime.created.borrow().len(), 2);
    assert_eq!(runtime.remove_count.get(), 2);
}

#[tokio::test(flavor = "current_thread")]
async fn authored_node_timeout_outranks_the_resolved_recipe_command_deadline() {
    // This catches a sandbox that reads the recipe deadline unconditionally, or
    // one that ignores the resolved recipe bound now that
    // dataset.graph.command_timeout_seconds can set it. The precedence order is
    // as authored ToolNode.timeout_ns > command_timeout_seconds > recipe default.
    let mut environment = pinch_environment();
    // An unreachably short resolved bound: every command under it times out.
    environment.workspace.command_timeout_ns = 1;
    assert_ne!(
        environment.workspace.command_timeout_ns,
        DEFAULT_PINCHBENCH_COMMAND_TIMEOUT_NS
    );
    let runtime = Rc::new(FakeRuntime::new([
        Vec::new(),
        vec![Bytes::from_static(b"authored")],
    ]));
    let sandbox = DockerSessionSandbox::new(
        environment,
        Some(PathBuf::from("/tmp/pinch-workspace")),
        trace(),
        ReplayRunIdentity::mint(RngRoot::new(Some(44)), "replay-run-44")
            .label()
            .to_owned(),
        RealClock::new(),
        runtime.clone(),
        4096,
    )
    .expect("valid Pinch recipe creates a Docker sandbox");
    sandbox.open().await.expect("first container starts");

    // No authored deadline: the resolved recipe bound is what the sandbox enforces.
    let recipe_bound = sandbox
        .run("sleep forever", None)
        .await
        .expect("timeout recovers the sandbox");
    assert!(
        recipe_bound.is_timed_out,
        "the resolved recipe deadline must be the enforced fallback"
    );

    // An authored node deadline replaces it rather than being clamped by it.
    let authored = sandbox
        .run("printf authored", Some(600_000_000_000))
        .await
        .expect("the authored deadline lets the command complete");
    assert!(!authored.is_timed_out);
    assert_eq!(authored.output, Bytes::from_static(b"authored"));

    sandbox.close().await.expect("close removes the container");
}

#[tokio::test(flavor = "current_thread")]
async fn stock_dispatcher_materializes_pinch_segments_before_mounting_workspace() {
    let mut pool = LayeredSegmentBuilder::new();
    let content = pool
        .intern_raw(b"product workspace bytes\n")
        .expect("workspace bytes are interned");
    let segments = pool.freeze().expect("seal test store");
    let workspace = WorkspaceSpec {
        files: vec![WorkspaceFile {
            destination: "nested/input.txt".into(),
            content,
            is_executable: false,
        }],
        workdir: "/workspace".into(),
        interpreter: vec!["bash".into(), "-lc".into()],
        mount_workspace: true,
        command_timeout_ns: 30_000_000_000,
    };
    let environment = ResolvedTraceEnvironment {
        kind: EnvironmentRecipe::PinchBench,
        backend: aiperf_workloads::graph::tools::ToolExecutionBackend::Docker,
        image: "aiperf-recorded-agent-pinchbench:v1".into(),
        platform: None,
        workspace: workspace.clone(),
        lifecycle: ContainerLifecycleBounds::default(),
        user: None,
        environment: std::collections::BTreeMap::new(),
        resources: None,
        network: aiperf_workloads::graph::tools::RestoredNetwork::Disabled,
    };
    let trace = TraceIdentity {
        run_id: "worker-origin".into(),
        trajectory_id: "trajectory".into(),
        trace_id: "trace".into(),
    };
    let state = Arc::new(Mutex::new(SharedRuntimeState::default()));
    let observed_clock_ns = Arc::new(Mutex::new(None));
    let runtime_state = state.clone();
    let runtime_clock_ns = observed_clock_ns.clone();
    let dispatcher = DockerToolDispatcherFactory::with_runtime_factory(1024, move |clock, _| {
        *runtime_clock_ns.lock().unwrap() = Some(clock.now_ns());
        Rc::new(SharedRuntime {
            state: runtime_state.clone(),
        })
    })
    .create(&trace.trace_id)
    .expect("stock dispatcher is created");
    let sim_clock = Rc::new(SimClock::new());
    sim_clock.advance_to(987_654_321);
    let clock: Rc<dyn Clock> = sim_clock;
    let run_identity = ReplayRunIdentity::for_checkpoint(
        "controller-persisted-run",
        "root",
        "manifest",
        BTreeMap::new(),
        BTreeMap::new(),
        "cache namespace",
    );
    let invocation =
        TraceAgentInvocationContext::from_replay_label(run_identity.label(), &trace, 0);

    dispatcher
        .open_trace(TraceOpenContext {
            trace: &trace,
            environment: Some(&environment),
            workspace: Some(&workspace),
            clock: &clock,
            segments: &segments,
            invocation: &invocation,
        })
        .await
        .expect("Pinch workspace is materialized and mounted");

    let mount_root = state.lock().unwrap().created[0].mounts[0].host_path.clone();
    assert_eq!(
        std::fs::read(mount_root.join("nested/input.txt")).expect("mounted file exists"),
        b"product workspace bytes\n"
    );
    assert_eq!(*observed_clock_ns.lock().unwrap(), Some(987_654_321));
    assert_eq!(
        state.lock().unwrap().created[0]
            .labels
            .get(CONTAINER_RUN_LABEL_KEY)
            .map(String::as_str),
        Some("controller-persisted-run")
    );
    dispatcher
        .close_trace(&trace)
        .await
        .expect("stock dispatcher closes");
    assert_eq!(state.lock().unwrap().removed, 1);
}

#[tokio::test(flavor = "current_thread")]
async fn stock_dispatcher_virtualizes_absolute_workspace_paths_for_local_recipes() {
    let mut pool = LayeredSegmentBuilder::new();
    let content = pool
        .intern_raw(b"local product bytes\n")
        .expect("workspace bytes are interned");
    let segments = pool.freeze().expect("seal test store");
    let workspace = WorkspaceSpec {
        files: vec![WorkspaceFile {
            destination: "input.txt".into(),
            content,
            is_executable: false,
        }],
        workdir: "/workspace".into(),
        interpreter: vec!["bash".into(), "-lc".into()],
        mount_workspace: true,
        command_timeout_ns: 5_000_000_000,
    };
    let environment = ResolvedTraceEnvironment {
        kind: EnvironmentRecipe::PinchBench,
        backend: ToolExecutionBackend::Local,
        image: String::new(),
        platform: None,
        workspace: workspace.clone(),
        lifecycle: ContainerLifecycleBounds::default(),
        user: None,
        environment: std::collections::BTreeMap::new(),
        resources: None,
        network: aiperf_workloads::graph::tools::RestoredNetwork::Disabled,
    };
    let trace = trace();
    let clock: Rc<dyn Clock> = RealClock::new();
    let run_identity = ReplayRunIdentity::mint(RngRoot::new(Some(31)), "local-product");
    let invocation =
        TraceAgentInvocationContext::from_replay_label(run_identity.label(), &trace, 0);
    let dispatcher = DockerToolDispatcherFactory::with_runtime_factory(1024, |_, _| {
        panic!("local recipe must not construct a Docker runtime")
    })
    .create(&trace.trace_id)
    .expect("stock dispatcher is created");

    dispatcher
        .open_trace(TraceOpenContext {
            trace: &trace,
            environment: Some(&environment),
            workspace: Some(&workspace),
            clock: &clock,
            segments: &segments,
            invocation: &invocation,
        })
        .await
        .expect("local recipe opens without Docker");
    assert_eq!(
        dispatcher.backend_identity(),
        aiperf_workloads::graph::supplement::TraceBackendIdentity::Local
    );
    let result = dispatcher
        .dispatch(
            ToolDispatchRequest::new(
                "local-write",
                "printf 'corrected product bytes\\n' > /workspace/input.txt",
            ),
            &ToolDispatchContext::default(),
        )
        .await
        .expect("absolute workspace write executes in the materialized workspace");
    assert_eq!(result.exit_code, 0);
    assert!(result.output.is_empty());
    let result = dispatcher
        .dispatch(
            ToolDispatchRequest::new("local-read", "cat /workspace/input.txt"),
            &ToolDispatchContext::default(),
        )
        .await
        .expect("absolute workspace read observes the prior command effect");
    assert_eq!(result.exit_code, 0);
    assert_eq!(
        result.output,
        Bytes::from_static(b"corrected product bytes\n")
    );
    let literal = dispatcher
        .dispatch(
            ToolDispatchRequest::new("local-literal", "printf %s '/workspace-old'"),
            &ToolDispatchContext::default(),
        )
        .await
        .expect("literal path-like output executes");
    assert_eq!(literal.output, Bytes::from_static(b"/workspace-old"));
    let heredoc = dispatcher
        .dispatch(
            ToolDispatchRequest::new(
                "local-heredoc",
                "cat > /workspace/heredoc.txt << 'EOF'\n/workspace/input.txt\n/workspace-old\nEOF",
            ),
            &ToolDispatchContext::default(),
        )
        .await
        .expect("Pinch-style here-document writes inside the rebased workspace");
    assert_eq!(heredoc.exit_code, 0);
    let heredoc = dispatcher
        .dispatch(
            ToolDispatchRequest::new("local-heredoc-read", "cat /workspace/heredoc.txt"),
            &ToolDispatchContext::default(),
        )
        .await
        .expect("here-document output remains readable");
    assert_eq!(
        heredoc.output,
        Bytes::from_static(b"/workspace/input.txt\n/workspace-old\n")
    );
    dispatcher
        .close_trace(&trace)
        .await
        .expect("local recipe closes");
}

#[tokio::test(flavor = "current_thread")]
async fn stock_dispatcher_preserves_swe_heredoc_body_while_rebasing_testbed() {
    let mut pool = LayeredSegmentBuilder::new();
    let content = pool
        .intern_raw(b"seed\n")
        .expect("workspace bytes are interned");
    let segments = pool.freeze().expect("seal test store");
    let workspace = WorkspaceSpec {
        files: vec![WorkspaceFile {
            destination: "seed.txt".into(),
            content,
            is_executable: false,
        }],
        workdir: "/testbed".into(),
        interpreter: vec!["bash".into(), "-lc".into()],
        mount_workspace: true,
        command_timeout_ns: 5_000_000_000,
    };
    let environment = ResolvedTraceEnvironment {
        kind: EnvironmentRecipe::SweBench,
        backend: ToolExecutionBackend::Local,
        image: String::new(),
        platform: None,
        workspace: workspace.clone(),
        lifecycle: ContainerLifecycleBounds::default(),
        user: None,
        environment: std::collections::BTreeMap::new(),
        resources: None,
        network: aiperf_workloads::graph::tools::RestoredNetwork::Disabled,
    };
    let trace = trace();
    let clock: Rc<dyn Clock> = RealClock::new();
    let run_identity = ReplayRunIdentity::mint(RngRoot::new(Some(32)), "local-swe-heredoc");
    let invocation =
        TraceAgentInvocationContext::from_replay_label(run_identity.label(), &trace, 0);
    let dispatcher = DockerToolDispatcherFactory::with_runtime_factory(1024, |_, _| {
        panic!("local recipe must not construct a Docker runtime")
    })
    .create(&trace.trace_id)
    .expect("stock dispatcher is created");

    dispatcher
        .open_trace(TraceOpenContext {
            trace: &trace,
            environment: Some(&environment),
            workspace: Some(&workspace),
            clock: &clock,
            segments: &segments,
            invocation: &invocation,
        })
        .await
        .expect("local SWE recipe opens without Docker");
    let written = dispatcher
        .dispatch(
            ToolDispatchRequest::new(
                "swe-heredoc",
                "cd /testbed && cat > temp_fix.py << 'EOF'\nprint('/testbed')\nprint('/testbed-old')\nEOF",
            ),
            &ToolDispatchContext::default(),
        )
        .await
        .expect("SWE-style here-document writes inside the rebased testbed");
    assert_eq!(written.exit_code, 0);
    let read = dispatcher
        .dispatch(
            ToolDispatchRequest::new("swe-heredoc-read", "cat /testbed/temp_fix.py"),
            &ToolDispatchContext::default(),
        )
        .await
        .expect("SWE here-document output remains readable");
    assert_eq!(
        read.output,
        Bytes::from_static(b"print('/testbed')\nprint('/testbed-old')\n")
    );
    dispatcher
        .close_trace(&trace)
        .await
        .expect("local SWE recipe closes");
}

#[tokio::test(flavor = "current_thread")]
async fn preflight_and_restart_cleanup_scope_docker_to_the_exact_run_label() {
    // This catches startup that skips image validation or restart cleanup that
    // filters a broad prefix and could remove another replay run's container.
    let runtime =
        Rc::new(FakeRuntime::new([]).with_listed([ContainerId::new("orphaned-recorded-agent")]));
    let identity = ReplayRunIdentity::mint(RngRoot::new(Some(19)), "  replay-run-19  ");

    preflight_docker_sandbox(runtime.as_ref(), &pinch_environment())
        .await
        .expect("Docker preflight inspects the resolved recipe image");
    cleanup_recorded_agent_containers(runtime.as_ref(), identity.label())
        .await
        .expect("label-scoped restart cleanup removes matching containers");

    assert_eq!(
        runtime.inspected_images.borrow().as_slice(),
        ["aiperf-recorded-agent-pinchbench:v1"]
    );
    assert_eq!(
        runtime.label_queries.borrow().as_slice(),
        [(
            CONTAINER_RUN_LABEL_KEY.to_string(),
            "replay-run-19".to_string()
        )]
    );
    assert_eq!(runtime.remove_count.get(), 1);
}

#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn docker_cli_calls_are_clock_bounded() {
    // This catches a Docker CLI invocation whose `output().await` can hold a
    // preflight or recovery path forever when the daemon command stops making
    // progress.
    use aiperf_workloads::graph::tools::DockerCliRuntime;
    use std::os::unix::fs::PermissionsExt as _;

    let script_root = tempfile::tempdir().expect("temporary fake Docker binary root");
    let script = script_root.path().join("docker");
    std::fs::write(&script, b"#!/bin/sh\nwhile :; do :; done\n")
        .expect("fake Docker binary is written");
    let mut permissions = std::fs::metadata(&script)
        .expect("fake Docker binary metadata exists")
        .permissions();
    permissions.set_mode(0o755);
    std::fs::set_permissions(&script, permissions).expect("fake Docker binary is executable");
    let runtime =
        DockerCliRuntime::with_uniform_timeout(PathBuf::from(&script), RealClock::new(), 1_000_000);

    let error = runtime
        .inspect_image("unreachable-image")
        .await
        .expect_err("hung Docker CLI invocation reaches its clock deadline");
    assert!(error.to_string().contains("timed out"));
}

#[tokio::test(flavor = "current_thread")]
async fn application_preflight_and_shutdown_cleanup_use_the_docker_run_identity_scope() {
    // This catches product composition that exposes a Docker seam but never
    // performs preflight or uses an unscoped cleanup path on shutdown.
    let runtime = Rc::new(FakeRuntime::new([]).with_listed([ContainerId::new("shutdown-orphan")]));
    let identity = ReplayRunIdentity::mint(RngRoot::new(Some(21)), "replay-run-21");

    preflight_recorded_agent_docker_environments(runtime.as_ref(), [&pinch_environment()])
        .await
        .expect("application preflight validates the selected recipe");
    cleanup_recorded_agent_docker_on_shutdown(runtime.as_ref(), &identity)
        .await
        .expect("shutdown cleanup selects only the exact run label");

    assert_eq!(
        runtime.inspected_images.borrow().as_slice(),
        ["aiperf-recorded-agent-pinchbench:v1"]
    );
    assert_eq!(
        runtime.label_queries.borrow().as_slice(),
        [(
            CONTAINER_RUN_LABEL_KEY.to_string(),
            "replay-run-21".to_string(),
        )]
    );
    assert_eq!(runtime.remove_count.get(), 1);
}

#[tokio::test(flavor = "current_thread")]
async fn application_preflight_deduplicates_equivalent_recorded_agent_docker_recipes() {
    let runtime = Rc::new(FakeRuntime::new([]));
    let first = pinch_environment();
    let mut equivalent = pinch_environment();
    equivalent.workspace.command_timeout_ns = 1;
    let distinct = swe_environment();

    preflight_recorded_agent_docker_environments(
        runtime.as_ref(),
        [&first, &equivalent, &distinct],
    )
    .await
    .expect("equivalent Docker recipes share one image preflight");

    assert_eq!(
        runtime.inspected_images.borrow().as_slice(),
        [
            "aiperf-recorded-agent-pinchbench:v1",
            "swebench/task:latest"
        ]
    );
}

/// Records the removal deadline every Docker cleanup call actually requested.
struct RemovalTimeoutRecordingRuntime {
    removal_timeouts: Arc<Mutex<Vec<u64>>>,
}

#[async_trait(?Send)]
impl ContainerRuntime for RemovalTimeoutRecordingRuntime {
    async fn inspect_image(&self, _image: &str) -> Result<(), ToolSandboxError> {
        Ok(())
    }

    async fn create(&self, _spec: &ContainerCreateSpec) -> Result<ContainerId, ToolSandboxError> {
        Ok(ContainerId::new("lifecycle-container"))
    }

    async fn start(&self, _id: &ContainerId) -> Result<(), ToolSandboxError> {
        Ok(())
    }

    async fn open_exec(
        &self,
        _id: &ContainerId,
        _argv: &[OsString],
    ) -> Result<Box<dyn FramedCommandIo>, ToolSandboxError> {
        Err(ToolSandboxError::new("test does not execute a command"))
    }

    async fn force_remove(
        &self,
        _id: &ContainerId,
        timeout_ns: u64,
    ) -> Result<(), ToolSandboxError> {
        self.removal_timeouts.lock().unwrap().push(timeout_ns);
        Ok(())
    }

    async fn list_by_label(
        &self,
        _key: &str,
        _value: &str,
    ) -> Result<Vec<ContainerId>, ToolSandboxError> {
        Ok(Vec::new())
    }
}

#[tokio::test(flavor = "current_thread")]
async fn configured_container_lifecycle_deadlines_reach_the_docker_sandbox() {
    // This catches the dead-configuration shape: dataset.graph's
    // container_stop_timeout_seconds and session_close_grace_seconds are
    // validated and documented, but a sandbox that uses its own hardcoded
    // removal bound makes a user-set value silently do nothing. Both values here
    // are deliberately non-default; asserting the default would prove nothing.
    let lifecycle = ContainerLifecycleBounds::from_seconds(2.5, 0.25)
        .expect("positive finite seconds convert to container deadlines");
    assert_eq!(lifecycle.stop_timeout_ns, 2_500_000_000);
    assert_eq!(lifecycle.session_close_grace_ns, 250_000_000);
    assert_ne!(
        lifecycle,
        ContainerLifecycleBounds::default(),
        "the test must exercise a configuration that differs from the default"
    );

    let mut environment = swe_environment();
    environment.lifecycle = lifecycle;
    let workspace = environment.workspace.clone();
    let removal_timeouts = Arc::new(Mutex::new(Vec::new()));
    let injected_bounds = Arc::new(Mutex::new(Vec::new()));

    let factory_timeouts = removal_timeouts.clone();
    let factory_bounds = injected_bounds.clone();
    let trace = trace();
    let dispatcher = DockerToolDispatcherFactory::with_runtime_factory(1024, move |_, bounds| {
        factory_bounds.lock().unwrap().push(bounds);
        Rc::new(RemovalTimeoutRecordingRuntime {
            removal_timeouts: factory_timeouts.clone(),
        })
    })
    .create(&trace.trace_id)
    .expect("stock dispatcher is created");

    let clock: Rc<dyn Clock> = RealClock::new();
    let segments = LayeredSegmentBuilder::new()
        .freeze()
        .expect("seal empty test store");
    let run_identity = ReplayRunIdentity::mint(RngRoot::new(Some(41)), "lifecycle-run");
    let invocation =
        TraceAgentInvocationContext::from_replay_label(run_identity.label(), &trace, 0);

    dispatcher
        .open_trace(TraceOpenContext {
            trace: &trace,
            environment: Some(&environment),
            workspace: Some(&workspace),
            clock: &clock,
            segments: &segments,
            invocation: &invocation,
        })
        .await
        .expect("the configured recipe opens its container");
    dispatcher
        .close_trace(&trace)
        .await
        .expect("the configured recipe closes its container");

    assert_eq!(
        removal_timeouts.lock().unwrap().as_slice(),
        [2_500_000_000],
        "container removal must use the configured stop deadline"
    );
    assert_eq!(
        injected_bounds.lock().unwrap().as_slice(),
        [lifecycle],
        "the session-close grace must be injected into the container runtime"
    );
}
