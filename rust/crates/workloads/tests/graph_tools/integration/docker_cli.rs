// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Docker CLI process and lifecycle integration fixtures.

use aiperf_core::clock::Clock;
#[cfg(unix)]
use aiperf_core::clock::SimClock;
#[cfg(unix)]
use aiperf_core::clock::real_clock::RealClock;
use aiperf_core::rng::RngRoot;
use aiperf_workloads::graph::driver::{TraceAgentInvocationContext, TraceIdentity};
use aiperf_workloads::graph::replay::ReplayRunIdentity;
use aiperf_workloads::graph::tools::*;
use async_trait::async_trait;
use bytes::BytesMut;
use std::future::{Future, pending, ready};
#[cfg(unix)]
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::{cell::RefCell, collections::BTreeMap, ffi::OsString, rc::Rc};

// Independent expected provenance labels for the public preflight boundary.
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

const DEFAULT_TOOL_OUTPUT_LIMIT: usize = 1 << 20;

/// Clock whose every sleep is already elapsed, firing deadlines without waiting.
struct ElapsedClock;

impl Clock for ElapsedClock {
    fn now_ns(&self) -> i64 {
        0
    }

    fn sleep(self: Rc<Self>, _duration_ns: i64) -> Pin<Box<dyn Future<Output = ()>>> {
        Box::pin(ready(()))
    }

    fn drive(
        self: std::rc::Rc<Self>,
        body: std::pin::Pin<Box<dyn std::future::Future<Output = ()> + '_>>,
    ) -> aiperf_core::clock::RunOutcome {
        aiperf_core::clock::drive_local(body)
    }
}

struct PendingClock;

impl Clock for PendingClock {
    fn now_ns(&self) -> i64 {
        0
    }

    fn sleep(self: Rc<Self>, _duration_ns: i64) -> Pin<Box<dyn Future<Output = ()>>> {
        Box::pin(pending())
    }

    fn drive(
        self: std::rc::Rc<Self>,
        body: std::pin::Pin<Box<dyn std::future::Future<Output = ()> + '_>>,
    ) -> aiperf_core::clock::RunOutcome {
        aiperf_core::clock::drive_local(body)
    }
}

/// Runtime whose container removal never completes, holding the cleanup fence open.
struct StalledRemovalRuntime;

#[async_trait(?Send)]
impl ContainerRuntime for StalledRemovalRuntime {
    async fn inspect_image(&self, _image: &str) -> Result<(), ToolSandboxError> {
        Ok(())
    }

    async fn create(&self, _spec: &ContainerCreateSpec) -> Result<ContainerId, ToolSandboxError> {
        Ok(ContainerId::new("stalled-container"))
    }

    async fn start(&self, _id: &ContainerId) -> Result<(), ToolSandboxError> {
        Ok(())
    }

    async fn open_exec(
        &self,
        _id: &ContainerId,
        _argv: &[OsString],
    ) -> Result<Box<dyn FramedCommandIo>, ToolSandboxError> {
        Err(ToolSandboxError::new("this test runs no command"))
    }

    async fn force_remove(
        &self,
        _id: &ContainerId,
        _timeout_ns: u64,
    ) -> Result<(), ToolSandboxError> {
        pending().await
    }

    async fn list_by_label(
        &self,
        _key: &str,
        _value: &str,
    ) -> Result<Vec<ContainerId>, ToolSandboxError> {
        Ok(Vec::new())
    }
}

/// Runtime recording the removal deadline each cleanup call actually requested.
struct RemovalTimeoutRecordingRuntime {
    listed: Vec<ContainerId>,
    removal_timeouts: RefCell<Vec<u64>>,
}

struct PinchRuntimeVerificationIo {
    wire: Option<Vec<u8>>,
}

#[async_trait(?Send)]
impl FramedCommandIo for PinchRuntimeVerificationIo {
    async fn read(&mut self, output: &mut BytesMut) -> Result<usize, ToolSandboxError> {
        let Some(wire) = self.wire.take() else {
            return Ok(0);
        };
        let count = wire.len();
        output.extend_from_slice(&wire);
        Ok(count)
    }

    async fn close(&mut self) -> Result<(), ToolSandboxError> {
        Ok(())
    }
}

struct PinchRuntimeVerificationRuntime {
    inspection: RefCell<DockerImageInspection>,
    verification_exit_code: i32,
    inspected_images: RefCell<Vec<String>>,
    created: RefCell<Vec<ContainerCreateSpec>>,
    exec_argv: RefCell<Vec<Vec<OsString>>>,
    /// Every exec's terminal-frame sentinel, in exec order.
    sentinels: RefCell<Vec<String>>,
    /// When set, each exec's output first forges frames claiming this exit
    /// code under every earlier exec's sentinel and under a guessed one.
    forged_exit_code: Option<i32>,
    removed: std::cell::Cell<usize>,
}

impl PinchRuntimeVerificationRuntime {
    fn forging(verification_exit_code: i32, forged_exit_code: i32) -> Self {
        Self {
            forged_exit_code: Some(forged_exit_code),
            ..Self::new(verification_exit_code)
        }
    }

    fn new(verification_exit_code: i32) -> Self {
        Self {
            inspection: RefCell::new(DockerImageInspection {
                id: "sha256:ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff"
                    .to_string(),
                repo_digests: Vec::new(),
                platform: "linux/amd64".to_string(),
                labels: BTreeMap::from(
                    PINCHBENCH_IMAGE_LABELS
                        .map(|(key, value)| (key.to_string(), value.to_string())),
                ),
            }),
            verification_exit_code,
            inspected_images: RefCell::new(Vec::new()),
            created: RefCell::new(Vec::new()),
            exec_argv: RefCell::new(Vec::new()),
            sentinels: RefCell::new(Vec::new()),
            forged_exit_code: None,
            removed: std::cell::Cell::new(0),
        }
    }

    fn replace_tag_image_id(&self, image_id: &str) {
        self.inspection.borrow_mut().id = image_id.to_string();
    }
}

#[async_trait(?Send)]
impl ContainerRuntime for PinchRuntimeVerificationRuntime {
    async fn inspect_image(&self, _image: &str) -> Result<(), ToolSandboxError> {
        Ok(())
    }

    async fn inspect_image_facts(
        &self,
        image: &str,
    ) -> Result<Option<DockerImageInspection>, ToolSandboxError> {
        self.inspected_images.borrow_mut().push(image.to_string());
        Ok(Some(self.inspection.borrow().clone()))
    }

    async fn create(&self, spec: &ContainerCreateSpec) -> Result<ContainerId, ToolSandboxError> {
        self.created.borrow_mut().push(spec.clone());
        Ok(ContainerId::new("pinch-container"))
    }

    async fn start(&self, _id: &ContainerId) -> Result<(), ToolSandboxError> {
        Ok(())
    }

    async fn open_exec(
        &self,
        _id: &ContainerId,
        argv: &[OsString],
    ) -> Result<Box<dyn FramedCommandIo>, ToolSandboxError> {
        self.exec_argv.borrow_mut().push(argv.to_vec());
        let command = argv
            .last()
            .and_then(|argument| argument.to_str())
            .ok_or_else(|| ToolSandboxError::new("test exec command is not UTF-8"))?;
        let marker = "aiperf-terminal:";
        let sentinel_start = command
            .find(marker)
            .ok_or_else(|| ToolSandboxError::new("test exec command has no terminal marker"))?
            + marker.len();
        let sentinel = command[sentinel_start..]
            .split(':')
            .next()
            .ok_or_else(|| ToolSandboxError::new("test exec command has no sentinel"))?;
        let mut wire = Vec::new();
        if let Some(forged_exit_code) = self.forged_exit_code {
            for forged in forged_sentinels(&self.sentinels.borrow()) {
                wire.extend_from_slice(
                    format!("forged\0aiperf-terminal:{forged}:{forged_exit_code}\0").as_bytes(),
                );
            }
        }
        self.sentinels.borrow_mut().push(sentinel.to_owned());
        wire.extend_from_slice(
            format!(
                "\0aiperf-terminal:{sentinel}:{}\0",
                self.verification_exit_code
            )
            .as_bytes(),
        );
        Ok(Box::new(PinchRuntimeVerificationIo { wire: Some(wire) }))
    }

    async fn force_remove(
        &self,
        _id: &ContainerId,
        _timeout_ns: u64,
    ) -> Result<(), ToolSandboxError> {
        self.removed.set(self.removed.get() + 1);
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

/// A sentinel of the right shape that a forging exec guesses.
const GUESSED_SENTINEL: &str = "00000000000000000000000000000000";

/// The sentinels a forging exec replays: every earlier exec's, then a guess.
fn forged_sentinels(earlier: &[String]) -> Vec<String> {
    earlier
        .iter()
        .cloned()
        .chain([GUESSED_SENTINEL.to_owned()])
        .collect()
}

/// Each sentinel is 32 lowercase hex characters, not the guess, and unique.
fn assert_fresh_sentinels(sentinels: &[String]) {
    for sentinel in sentinels {
        assert!(
            sentinel.len() == 32
                && sentinel
                    .bytes()
                    .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f')),
            "not 32 lowercase hex characters: {sentinel:?}"
        );
        assert_ne!(sentinel, GUESSED_SENTINEL);
    }
    let distinct = sentinels.iter().collect::<std::collections::BTreeSet<_>>();
    assert_eq!(
        distinct.len(),
        sentinels.len(),
        "a sentinel was reused: {sentinels:?}"
    );
}

fn canonical_pinch_sandbox(
    runtime: &Rc<PinchRuntimeVerificationRuntime>,
    workspace: &tempfile::TempDir,
    label: &str,
) -> DockerSessionSandbox {
    DockerSessionSandbox::new(
        canonical_pinch_environment(),
        Some(workspace.path().to_path_buf()),
        TraceIdentity {
            run_id: "run".to_string(),
            trajectory_id: "trajectory".to_string(),
            trace_id: "trace".to_string(),
        },
        ReplayRunIdentity::mint(RngRoot::new(Some(13)), label)
            .label()
            .to_owned(),
        Rc::new(PendingClock),
        runtime.clone(),
        DEFAULT_TOOL_OUTPUT_LIMIT,
    )
    .expect("canonical PinchBench sandbox is constructible")
}

fn canonical_pinch_environment() -> ResolvedTraceEnvironment {
    ResolvedTraceEnvironment {
        kind: EnvironmentRecipe::PinchBench,
        backend: ToolExecutionBackend::Docker,
        image: "aiperf-recorded-agent-pinchbench:v1".to_string(),
        platform: Some("linux/amd64".to_string()),
        workspace: aiperf_workloads::graph::tools::WorkspaceSpec {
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
        network: RestoredNetwork::Disabled,
    }
}

#[async_trait(?Send)]
impl ContainerRuntime for RemovalTimeoutRecordingRuntime {
    async fn inspect_image(&self, _image: &str) -> Result<(), ToolSandboxError> {
        Ok(())
    }

    async fn create(&self, _spec: &ContainerCreateSpec) -> Result<ContainerId, ToolSandboxError> {
        Err(ToolSandboxError::new("this test creates no container"))
    }

    async fn start(&self, _id: &ContainerId) -> Result<(), ToolSandboxError> {
        Ok(())
    }

    async fn open_exec(
        &self,
        _id: &ContainerId,
        _argv: &[OsString],
    ) -> Result<Box<dyn FramedCommandIo>, ToolSandboxError> {
        Err(ToolSandboxError::new("this test runs no command"))
    }

    async fn force_remove(
        &self,
        _id: &ContainerId,
        timeout_ns: u64,
    ) -> Result<(), ToolSandboxError> {
        self.removal_timeouts.borrow_mut().push(timeout_ns);
        Ok(())
    }

    async fn list_by_label(
        &self,
        _key: &str,
        _value: &str,
    ) -> Result<Vec<ContainerId>, ToolSandboxError> {
        Ok(self.listed.clone())
    }
}

#[tokio::test(flavor = "current_thread")]
async fn openlab_preflight_refuses_unverified_image_identity() {
    let environment = ResolvedTraceEnvironment::guarded_openlab_docker(
        "registry.example/openlab/replay@sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "linux/amd64",
        "linux/amd64",
        "linux/amd64",
        aiperf_workloads::graph::tools::WorkspaceSpec {
            files: Vec::new(),
            workdir: "/workspace".into(),
            interpreter: vec!["bash".into(), "-lc".into()],
            mount_workspace: true,
            command_timeout_ns: 30_000_000_000,
        },
        ContainerLifecycleBounds::default(),
    )
    .expect("guarded environment is syntactically valid");

    let error = preflight_docker_sandbox(&StalledRemovalRuntime, &environment)
        .await
        .expect_err("an Open Lab image needs a runtime digest and platform proof");
    assert_eq!(
        error.to_string(),
        "Docker image preflight failed: Docker runtime did not report an image identity and platform"
    );
}

#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn canonical_pinchbench_preflight_requires_build_checked_provenance() {
    let environment = canonical_pinch_environment();
    let script_root = tempfile::tempdir().expect("temporary fake Docker binary root");
    let script = script_root.path().join("docker");
    let write_script = |id: &str, platform: &str, labels: &BTreeMap<&str, &str>| {
        let labels = serde_json::to_string(labels).expect("labels serialize");
        publish_executable_script(
            &script,
            &format!("#!/bin/sh\nprintf '%s\\n' '{id}' '[]' '{platform}' '{labels}'\n"),
        );
    };

    write_script(
        "sha256:ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
        "linux/amd64",
        &BTreeMap::new(),
    );
    let runtime =
        DockerCliRuntime::with_uniform_timeout(script.clone(), RealClock::new(), 1_000_000_000);
    let error = preflight_docker_sandbox(&runtime, &environment)
        .await
        .expect_err("an unlabeled image must be refused");
    assert!(error.to_string().contains("provenance"), "{error}");

    write_script(
        "sha256:ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
        "linux/arm64",
        &BTreeMap::from(PINCHBENCH_IMAGE_LABELS),
    );
    let runtime =
        DockerCliRuntime::with_uniform_timeout(script.clone(), RealClock::new(), 1_000_000_000);
    let error = preflight_docker_sandbox(&runtime, &environment)
        .await
        .expect_err("a build-checked image for another platform must be refused");
    assert!(error.to_string().contains("platform"));

    write_script(
        "sha256:ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
        "linux/amd64",
        &BTreeMap::from(PINCHBENCH_IMAGE_LABELS),
    );
    let runtime = DockerCliRuntime::with_uniform_timeout(script, RealClock::new(), 1_000_000_000);
    preflight_docker_sandbox(&runtime, &environment)
        .await
        .expect("the exact platform and build-checked labels admit a source-built image");
}

#[tokio::test(flavor = "current_thread")]
async fn canonical_pinchbench_open_freezes_inspected_id_and_verifies_capabilities() {
    let runtime = Rc::new(PinchRuntimeVerificationRuntime::new(0));
    let workspace = tempfile::tempdir().expect("temporary workspace");
    let sandbox = DockerSessionSandbox::new(
        canonical_pinch_environment(),
        Some(workspace.path().to_path_buf()),
        TraceIdentity {
            run_id: "run".to_string(),
            trajectory_id: "trajectory".to_string(),
            trace_id: "trace".to_string(),
        },
        ReplayRunIdentity::mint(RngRoot::new(Some(7)), "pinch-verification")
            .label()
            .to_owned(),
        Rc::new(PendingClock),
        runtime.clone(),
        DEFAULT_TOOL_OUTPUT_LIMIT,
    )
    .expect("canonical PinchBench sandbox is constructible");

    sandbox
        .open()
        .await
        .expect("verified canonical PinchBench image opens");

    let created = runtime.created.borrow();
    assert_eq!(created.len(), 1);
    assert_eq!(
        created[0].image,
        runtime.inspection.borrow().id,
        "Docker create must use the ID returned by the immediately preceding inspection"
    );
    let exec_argv = runtime.exec_argv.borrow();
    assert_eq!(exec_argv.len(), 1);
    let verifier = exec_argv[0]
        .last()
        .and_then(|argument| argument.to_str())
        .expect("verification command is UTF-8");
    assert!(
        verifier.contains("/usr/share/aiperf/recorded-agent-pinchbench/verify_image_provenance.py")
    );
    assert!(verifier.contains("--installed"));
}

#[tokio::test(flavor = "current_thread")]
async fn canonical_pinchbench_recycle_keeps_the_first_admitted_image_id() {
    let first_image_id = "sha256:ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff";
    let replacement_image_id =
        "sha256:eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee";
    let runtime = Rc::new(PinchRuntimeVerificationRuntime::new(0));
    let workspace = tempfile::tempdir().expect("temporary workspace");
    let sandbox = DockerSessionSandbox::new(
        canonical_pinch_environment(),
        Some(workspace.path().to_path_buf()),
        TraceIdentity {
            run_id: "run".to_string(),
            trajectory_id: "trajectory".to_string(),
            trace_id: "trace".to_string(),
        },
        ReplayRunIdentity::mint(RngRoot::new(Some(11)), "pinch-image-freeze")
            .label()
            .to_owned(),
        Rc::new(PendingClock),
        runtime.clone(),
        DEFAULT_TOOL_OUTPUT_LIMIT,
    )
    .expect("canonical PinchBench sandbox is constructible");

    sandbox
        .open()
        .await
        .expect("the first canonical PinchBench container opens");
    runtime.replace_tag_image_id(replacement_image_id);
    sandbox
        .recycle()
        .await
        .expect("the canonical PinchBench container recycles");

    let created = runtime.created.borrow();
    let created_images = created
        .iter()
        .map(|spec| spec.image.as_str())
        .collect::<Vec<_>>();
    assert_eq!(created_images, vec![first_image_id, first_image_id]);
    assert_eq!(
        runtime.inspected_images.borrow().as_slice(),
        ["aiperf-recorded-agent-pinchbench:v1"],
        "recycle must not resolve the mutable tag again"
    );
    assert_eq!(runtime.exec_argv.borrow().len(), 2);
}

#[tokio::test(flavor = "current_thread")]
async fn canonical_pinchbench_open_removes_container_when_capability_verification_fails() {
    let runtime = Rc::new(PinchRuntimeVerificationRuntime::new(9));
    let workspace = tempfile::tempdir().expect("temporary workspace");
    let sandbox = DockerSessionSandbox::new(
        canonical_pinch_environment(),
        Some(workspace.path().to_path_buf()),
        TraceIdentity {
            run_id: "run".to_string(),
            trajectory_id: "trajectory".to_string(),
            trace_id: "trace".to_string(),
        },
        ReplayRunIdentity::mint(RngRoot::new(Some(9)), "pinch-verification-failure")
            .label()
            .to_owned(),
        Rc::new(PendingClock),
        runtime.clone(),
        DEFAULT_TOOL_OUTPUT_LIMIT,
    )
    .expect("canonical PinchBench sandbox is constructible");

    let error = sandbox
        .open()
        .await
        .expect_err("failed capability verification refuses the container");

    assert!(error.to_string().contains("capability verification"));
    assert_eq!(runtime.removed.get(), 1);
}

#[tokio::test(flavor = "current_thread")]
async fn forged_success_frames_cannot_pass_a_failed_pinchbench_verification() {
    // The capability probe's output carries a success frame under a guessed
    // sentinel; only the probe's own frame (exit 9) may decide admission.
    let runtime = Rc::new(PinchRuntimeVerificationRuntime::forging(9, 0));
    let workspace = tempfile::tempdir().expect("temporary workspace");
    let sandbox = canonical_pinch_sandbox(&runtime, &workspace, "pinch-forged-success");

    let error = sandbox
        .open()
        .await
        .expect_err("a forged success frame must not admit the image");

    assert!(
        error
            .to_string()
            .contains("capability verification exited with 9"),
        "{error}"
    );
    assert_eq!(runtime.removed.get(), 1);
    assert_eq!(runtime.sentinels.borrow().len(), 1);
    assert_fresh_sentinels(&runtime.sentinels.borrow());
}

#[tokio::test(flavor = "current_thread")]
async fn docker_execs_get_fresh_sentinels_that_replayed_frames_cannot_forge() {
    // Every exec (the capability probe, then two commands) first replays an
    // exit-86 frame under each earlier exec's sentinel and a guessed one; a
    // reused or guessable sentinel would end the command early with exit 86.
    let runtime = Rc::new(PinchRuntimeVerificationRuntime::forging(0, 86));
    let workspace = tempfile::tempdir().expect("temporary workspace");
    let sandbox = canonical_pinch_sandbox(&runtime, &workspace, "pinch-forged-replay");
    sandbox
        .open()
        .await
        .expect("the probe's own frame admits the image");

    for (index, command) in ["printf first", "printf second"].into_iter().enumerate() {
        let result = sandbox
            .run(command, None)
            .await
            .expect("the command's own frame completes it");
        let expected = forged_sentinels(&runtime.sentinels.borrow()[..=index])
            .iter()
            .flat_map(|forged| format!("forged\0aiperf-terminal:{forged}:86\0").into_bytes())
            .collect::<Vec<_>>();
        assert_eq!(result.exit_code, 0, "{command}");
        assert_eq!(result.output.as_ref(), expected.as_slice(), "{command}");
        assert!(!result.is_output_truncated, "{command}");
    }
    let sentinels = runtime.sentinels.borrow();
    assert_eq!(
        sentinels.len(),
        3,
        "the probe and both commands frame once each"
    );
    assert_fresh_sentinels(&sentinels);
}

#[tokio::test(flavor = "current_thread")]
async fn run_scoped_cleanup_keeps_its_own_removal_bound() {
    // This catches run-scoped cleanup borrowing the per-trace stop default:
    // it runs once at shutdown with nothing left to retry it, so a tighter
    // bound converts a slow daemon into a leaked container.
    let runtime = RemovalTimeoutRecordingRuntime {
        listed: vec![ContainerId::new("shutdown-orphan")],
        removal_timeouts: RefCell::new(Vec::new()),
    };
    cleanup_recorded_agent_containers(&runtime, "replay-run-7")
        .await
        .expect("label-scoped cleanup removes the listed container");

    assert_eq!(
        runtime.removal_timeouts.borrow().as_slice(),
        [10_000_000_000],
        "run-scoped cleanup must not inherit the per-trace stop default"
    );
    assert!(
        runtime.removal_timeouts.borrow()[0] > ContainerLifecycleBounds::default().stop_timeout_ns
    );
}

#[cfg(unix)]
fn publish_executable_script(path: &Path, body: &str) {
    use std::os::unix::fs::PermissionsExt as _;

    // Exec of a just-written file can fail ETXTBSY while the filesystem
    // still holds the write (observed on this container's overlayfs under
    // full-suite load), and an in-place rewrite can truncate text a
    // previous fake process is still running. Rename publishes a fresh
    // dentry that was never open for writing, atomically on both counts.
    let staging = path.with_extension("staging");
    std::fs::write(&staging, body).expect("fake Docker binary is written");
    std::fs::set_permissions(&staging, std::fs::Permissions::from_mode(0o755))
        .expect("fake Docker binary is executable");
    std::fs::rename(&staging, path).expect("fake Docker binary is published");
}

#[cfg(unix)]
fn hanging_docker_binary(directory: &Path, body: &str) -> PathBuf {
    let script = directory.join("docker");
    publish_executable_script(
        &script,
        &format!("#!/bin/sh\n{body}\nwhile :; do :; done\n"),
    );
    script
}

#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn docker_timeouts_name_the_subcommand_budget_and_partial_stderr() {
    // This catches a bare "Docker CLI timed out" that cannot tell an operator
    // which lifecycle subcommand stalled, under what budget, or what the
    // daemon had already reported before the deadline fired.
    let script_root = tempfile::tempdir().expect("temporary fake Docker binary root");
    let script = hanging_docker_binary(script_root.path(), "echo 'daemon is unresponsive' >&2");
    let runtime = DockerCliRuntime::with_uniform_timeout(script, RealClock::new(), 250_000_000);

    let error = runtime
        .start(&ContainerId::new("container-under-test"))
        .await
        .expect_err("a hung Docker start reaches its clock deadline");

    let message = error.to_string();
    assert!(
        message.contains("Docker start timed out after 0.250s (250000000 ns budget)"),
        "timeout must name the subcommand and its budget: {message}"
    );
    assert!(
        message.contains("stderr: daemon is unresponsive"),
        "timeout must retain stderr produced before the deadline: {message}"
    );
    assert!(
        !message.contains("Docker CLI timed out"),
        "the timeout message must not fall back to the unnamed text: {message}"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn container_cleanup_fence_reports_the_configured_budget() {
    // This catches a hand-copied fence budget: the fence is derived from the
    // configured stop bound, so a non-default configuration must not leave
    // the operator-facing message claiming a budget nobody waited for.
    use aiperf_workloads::graph::tools::{EnvironmentRecipe, WorkspaceSpec};

    let lifecycle = ContainerLifecycleBounds {
        stop_timeout_ns: 3_000_000_000,
        session_close_grace_ns: 250_000_000,
    };
    let environment = ResolvedTraceEnvironment {
        kind: EnvironmentRecipe::SweBench,
        backend: ToolExecutionBackend::Docker,
        image: "swebench/task:latest".to_string(),
        platform: None,
        workspace: WorkspaceSpec::image_native(
            "/testbed",
            vec!["bash".to_string(), "-c".to_string()],
            60_000_000_000,
        ),
        lifecycle,
        user: None,
        environment: std::collections::BTreeMap::new(),
        resources: None,
        network: RestoredNetwork::Disabled,
    };
    let trace = TraceIdentity {
        run_id: "run".to_string(),
        trajectory_id: "trajectory".to_string(),
        trace_id: "trace".to_string(),
    };
    let invocation = TraceAgentInvocationContext::from_replay_label("test", &trace, 0);
    let clock: Rc<dyn Clock> = Rc::new(ElapsedClock);
    let sandbox = DockerSessionSandbox::new_for_invocation(
        environment,
        None,
        trace,
        invocation,
        clock,
        Rc::new(StalledRemovalRuntime),
        DEFAULT_TOOL_OUTPUT_LIMIT,
    )
    .expect("the invocation sandbox is constructible");

    sandbox.open().await.expect("the fake container opens");
    let error = sandbox
        .close()
        .await
        .expect_err("a stalled removal reaches the cleanup fence");

    let message = error.to_string();
    assert_eq!(
        message,
        format!(
            "Docker container cleanup fence timed out after 6.000s ({} ns budget)",
            lifecycle.removal_fence_ns().unsigned_abs(),
        ),
        "the fence must render its own configured budget"
    );
    assert!(
        message.contains("6000000000"),
        "the fence budget must follow the configured stop bound: {message}"
    );
}

#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn docker_exec_runs_the_injected_binary() {
    // This catches a hardcoded `docker` in the exec path: every lifecycle call
    // honors the injected binary, so a caller that stubs Docker believes it has
    // contained the exec too while it silently reaches the host daemon.
    let script_root = tempfile::tempdir().expect("temporary fake Docker binary root");
    let script = hanging_docker_binary(script_root.path(), "echo \"fake-docker argv: $*\"");
    let runtime = DockerCliRuntime::with_uniform_timeout(script, RealClock::new(), 250_000_000);

    let mut io = runtime
        .open_exec(
            &ContainerId::new("container-under-test"),
            &[
                OsString::from("/bin/sh"),
                OsString::from("-c"),
                OsString::from("true"),
            ],
        )
        .await
        .expect("the injected binary starts an exec process");
    let mut wire = BytesMut::new();
    // The fake writes one short line, but a pipe read may still split it.
    for _ in 0..8 {
        if wire.contains(&b'\n') {
            break;
        }
        let count = io
            .read(&mut wire)
            .await
            .expect("the injected exec process is readable");
        assert!(count > 0, "the injected exec process must not close early");
    }
    let _ = io.close().await;

    let rendered = String::from_utf8_lossy(&wire).into_owned();
    assert!(
        rendered.contains("fake-docker argv: exec -i container-under-test /bin/sh -c true"),
        "exec must run the injected binary with the exec argv: {rendered}"
    );
}

#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn docker_image_inspection_reports_daemon_digest_and_platform() {
    let script_root = tempfile::tempdir().expect("temporary fake Docker binary root");
    let script = script_root.path().join("docker");
    let image = "registry.example/openlab/replay@sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    let id = "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    publish_executable_script(
        &script,
        &format!("#!/bin/sh\nprintf '%s\\n' '{id}' '[\"{image}\"]' 'linux/amd64' 'null'\n"),
    );
    let runtime = DockerCliRuntime::with_uniform_timeout(script, RealClock::new(), 1_000_000_000);

    let facts = runtime
        .inspect_image_facts(image)
        .await
        .expect("daemon facts parse")
        .expect("Docker CLI reports daemon facts");
    assert_eq!(facts.id, id);
    assert_eq!(facts.repo_digests, [image]);
    assert_eq!(facts.platform, "linux/amd64");
    assert!(facts.labels.is_empty());
}

#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn docker_image_inspection_requests_a_real_template_line_break() {
    let script_root = tempfile::tempdir().expect("temporary fake Docker binary root");
    let script = script_root.path().join("docker");
    let image = "registry.example/openlab/replay@sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    let id = "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    publish_executable_script(
        &script,
        &format!(
            "#!/bin/sh\nif [ \"$4\" != '{{{{println .Id}}}}{{{{println (json .RepoDigests)}}}}{{{{println (printf \"%s/%s\" .Os .Architecture)}}}}{{{{json (index .Config \"Labels\")}}}}' ]; then\n  printf '%s\\n' \"unexpected inspect template: $4\" >&2\n  exit 1\nfi\nprintf '%s\\n' '{id}' '[\"{image}\"]' 'linux/amd64' '{{}}'\n"
        ),
    );
    let runtime = DockerCliRuntime::with_uniform_timeout(script, RealClock::new(), 1_000_000_000);

    let facts = runtime
        .inspect_image_facts(image)
        .await
        .expect("Docker inspect must receive a template that emits four lines")
        .expect("Docker CLI reports daemon facts");
    assert_eq!(facts.id, id);
    assert_eq!(facts.repo_digests, [image]);
    assert_eq!(facts.platform, "linux/amd64");
    assert!(facts.labels.is_empty());
}

#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn docker_create_preserves_digest_pinned_image_and_platform() {
    let script_root = tempfile::tempdir().expect("temporary fake Docker binary root");
    let script = script_root.path().join("docker");
    publish_executable_script(&script, "#!/bin/sh\nprintf '%s\\n' \"$*\"\n");
    let runtime = DockerCliRuntime::with_uniform_timeout(script, RealClock::new(), 1_000_000_000);
    let image = "registry.example/openlab/replay@sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    let spec = ContainerCreateSpec {
        image: image.to_owned(),
        name: "aiperf-openlab-test-0".to_owned(),
        labels: BTreeMap::new(),
        kind: EnvironmentRecipe::OpenLab,
        has_network_disabled: true,
        platform: Some("linux/amd64".to_owned()),
        mounts: Vec::new(),
        workdir: "/workspace".to_owned(),
        user: None,
        environment: BTreeMap::new(),
        cpus: None,
        memory_mb: None,
    };

    let id = runtime
        .create(&spec)
        .await
        .expect("fake Docker create returns its argv as an accepted ID");
    assert_eq!(
        id.as_str(),
        format!(
            "create --name aiperf-openlab-test-0 --network none --workdir /workspace --platform linux/amd64 {image} sleep infinity"
        )
    );
}

#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn docker_create_carries_restored_user_environment_resources_and_public_network() {
    // This catches a restored eval environment silently dropping the
    // task's authored fields at the Docker boundary.
    let script_root = tempfile::tempdir().expect("temporary fake Docker binary root");
    let script = script_root.path().join("docker");
    publish_executable_script(&script, "#!/bin/sh\nprintf '%s\\n' \"$*\"\n");
    let runtime = DockerCliRuntime::with_uniform_timeout(script, RealClock::new(), 1_000_000_000);
    let image = "registry.example/eval/task@sha256:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
    let spec = ContainerCreateSpec {
        image: image.to_owned(),
        name: "aiperf-eval-replay-test-0".to_owned(),
        labels: BTreeMap::new(),
        kind: EnvironmentRecipe::EvalRun,
        has_network_disabled: false,
        platform: None,
        mounts: Vec::new(),
        workdir: "/testbed".to_owned(),
        user: Some("agent".to_owned()),
        environment: BTreeMap::from([("RUST_BACKTRACE".to_owned(), "1".to_owned())]),
        cpus: Some(aiperf_core::host_probe::cpu::CpuLimit::try_from(2_u64).unwrap()),
        memory_mb: Some(1024),
    };

    let id = runtime
        .create(&spec)
        .await
        .expect("fake Docker create returns its argv as an accepted ID");
    assert_eq!(
        id.as_str(),
        format!(
            "create --name aiperf-eval-replay-test-0 --workdir /testbed --user=agent --env=RUST_BACKTRACE=1 --cpus=2 --memory=1024m {image} sleep infinity"
        )
    );
}

#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn eval_restored_foreign_platform_image_fails_preflight_before_create() {
    // The daemon is linux/amd64 while the restored image is linux/arm64:
    // a missing native variant fails in preflight, never silently under
    // emulation (the whole-system replay record's platform gate).
    let script_root = tempfile::tempdir().expect("temporary fake Docker binary root");
    let script = script_root.path().join("docker");
    publish_executable_script(
        &script,
        "#!/bin/sh\nif [ \"$1\" = \"image\" ]; then\n  printf '%s\\n' 'sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa'\n  printf '%s\\n' '[]'\n  printf '%s\\n' 'linux/arm64'\n  printf '%s\\n' '{}'\nelse\n  printf '%s\\n' 'linux/amd64'\nfi\n",
    );
    let runtime = DockerCliRuntime::with_uniform_timeout(&script, RealClock::new(), 1_000_000_000);
    let environment = ResolvedTraceEnvironment::eval_restored_docker(
        "registry.example/eval/task@sha256:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
        aiperf_workloads::graph::tools::WorkspaceSpec::image_native(
            "/testbed",
            vec!["bash".into(), "-lc".into()],
            60_000_000_000,
        ),
        ContainerLifecycleBounds::default(),
        aiperf_workloads::graph::tools::EnvironmentRestoration::default(),
    )
    .expect("digest-pinned restored environment");
    let error = preflight_docker_sandbox(&runtime, &environment)
        .await
        .expect_err("a foreign-arch restored image fails before measured work");
    assert!(
        error
            .to_string()
            .contains("not the daemon's native platform"),
        "unexpected error: {error}"
    );
}

#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn docker_create_refuses_public_network_outside_a_sealed_eval_manifest() {
    let runtime = DockerCliRuntime::with_uniform_timeout(
        std::path::Path::new("/bin/true"),
        RealClock::new(),
        1_000_000_000,
    );
    let spec = ContainerCreateSpec {
        image: "aiperf-recorded-agent-pinchbench:v1".to_owned(),
        name: "aiperf-openlab-test-0".to_owned(),
        labels: BTreeMap::new(),
        kind: EnvironmentRecipe::OpenLab,
        has_network_disabled: false,
        platform: None,
        mounts: Vec::new(),
        workdir: "/workspace".to_owned(),
        user: None,
        environment: BTreeMap::new(),
        cpus: None,
        memory_mb: None,
    };
    let error = runtime
        .create(&spec)
        .await
        .expect_err("public networking outside a sealed eval manifest is refused");
    assert!(
        error.to_string().contains("sealed eval task manifest"),
        "refusal names the manifest authority: {error}"
    );
}

#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn docker_create_timeout_is_distinguishable_from_start() {
    // Keep a parallel sibling's fork from temporarily inheriting our writable
    // executable descriptor before its own exec closes CLOEXEC descriptors.
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::docker_create_timeout_is_distinguishable_from_start"
        ),
        &[],
    ) {
        return;
    }

    // Each lifecycle call carries its own label so a timeout names its
    // subcommand.
    let script_root = tempfile::tempdir().expect("temporary fake Docker binary root");
    let script = hanging_docker_binary(script_root.path(), ":");
    let clock = Rc::new(SimClock::new());
    let runtime = DockerCliRuntime::with_uniform_timeout(script, clock.clone(), 100_000_000);
    let spec = ContainerCreateSpec {
        image: "aiperf-recorded-agent-pinchbench:v1".to_string(),
        name: "aiperf-native-graph-agent-test-0".to_string(),
        labels: BTreeMap::new(),
        kind: EnvironmentRecipe::PinchBench,
        has_network_disabled: true,
        platform: None,
        mounts: Vec::new(),
        workdir: "/workspace".to_string(),
        user: None,
        environment: BTreeMap::new(),
        cpus: None,
        memory_mb: None,
    };

    let mut create = std::pin::pin!(runtime.create(&spec));
    assert!(futures::poll!(create.as_mut()).is_pending());
    assert_eq!(clock.next_event_time(), Some(100_000_000));
    clock.advance_to(99_999_999);
    assert!(futures::poll!(create.as_mut()).is_pending());
    clock.advance_to(100_000_000);
    let error = tokio::time::timeout(std::time::Duration::from_secs(10), create)
        .await
        .expect("the killed OS child must be reaped")
        .expect_err("a hung Docker create reaches its exact virtual deadline");
    assert_eq!(clock.now_ns(), 100_000_000);

    let message = error.to_string();
    assert!(
        message.contains("Docker create timed out after 0.100s"),
        "create must be named distinctly from start: {message}"
    );
}

#[cfg(all(unix, feature = "test-util"))]
#[tokio::test(flavor = "current_thread")]
async fn docker_spawn_absorbs_a_transient_etxtbsy_window() {
    // Keep a parallel sibling's fork from temporarily inheriting our writable
    // executable descriptor before its own exec closes CLOEXEC descriptors.
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::docker_spawn_absorbs_a_transient_etxtbsy_window"
        ),
        &[],
    ) {
        return;
    }

    // A writer holding the script makes execve fail ETXTBSY until it
    // closes. Poll each failed spawn at exactly 0ms, 25ms and 50ms;
    // close the writer at 60ms, before the retry at 75ms. No OS scheduling
    // latency consumes any of these virtual retry intervals.
    let script_root = tempfile::tempdir().expect("temporary fake Docker binary root");
    let script = script_root.path().join("docker");
    publish_executable_script(&script, "#!/bin/sh\nprintf '%s\\n' \"$*\"\n");
    let writer = std::fs::OpenOptions::new()
        .write(true)
        .open(&script)
        .expect("the script opens for writing");
    let clock = Rc::new(SimClock::new());
    let runtime = DockerCliRuntime::with_uniform_timeout(script, clock.clone(), 1_000_000_000);

    let mut run = std::pin::pin!(runtime.run_for_probe("Docker ps", [OsString::from("ps")]));
    for at in [0, 25_000_000, 50_000_000] {
        clock.advance_to(at);
        assert!(futures::poll!(run.as_mut()).is_pending());
        assert_eq!(clock.next_event_time(), Some(at + 25_000_000));
    }
    clock.advance_to(60_000_000);
    drop(writer);
    assert!(futures::poll!(run.as_mut()).is_pending());
    assert_eq!(clock.next_event_time(), Some(75_000_000));
    clock.advance_to(75_000_000);
    let output = tokio::time::timeout(std::time::Duration::from_secs(10), run)
        .await
        .expect("the released executable must run on the host")
        .expect("the bounded retry outlasts the writer's window");
    assert_eq!(clock.now_ns(), 75_000_000);
    assert_eq!(String::from_utf8_lossy(&output), "ps\n");
}

#[cfg(all(unix, feature = "test-util"))]
#[tokio::test(flavor = "current_thread")]
async fn docker_spawn_reports_etxtbsy_after_the_bounded_retries() {
    // Keep a parallel sibling's fork from temporarily inheriting our writable
    // executable descriptor before its own exec closes CLOEXEC descriptors.
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::docker_spawn_reports_etxtbsy_after_the_bounded_retries"
        ),
        &[],
    ) {
        return;
    }

    // A writer that never lets go must still surface the spawn failure,
    // named by operation, once the retries are spent.
    let script_root = tempfile::tempdir().expect("temporary fake Docker binary root");
    let script = script_root.path().join("docker");
    publish_executable_script(&script, "#!/bin/sh\nprintf '%s\\n' \"$*\"\n");
    let _writer = std::fs::OpenOptions::new()
        .write(true)
        .open(&script)
        .expect("the script opens for writing");
    let clock = Rc::new(SimClock::new());
    let runtime = DockerCliRuntime::with_uniform_timeout(script, clock.clone(), 1_000_000_000);

    let mut run = std::pin::pin!(runtime.run_for_probe("Docker ps", [OsString::from("ps")]));
    for at in [0, 25_000_000, 50_000_000, 75_000_000] {
        clock.advance_to(at);
        assert!(futures::poll!(run.as_mut()).is_pending());
        assert_eq!(clock.next_event_time(), Some(at + 25_000_000));
    }
    clock.advance_to(100_000_000);
    let error = run
        .await
        .expect_err("a permanent writer exhausts exactly four retries");
    assert_eq!(clock.now_ns(), 100_000_000);
    let message = error.to_string();
    assert!(
        message.contains("cannot run Docker ps"),
        "the exhausted retry still names the operation: {message}"
    );
    assert!(
        message.contains("Text file busy"),
        "the exhausted retry keeps the underlying cause: {message}"
    );
}
