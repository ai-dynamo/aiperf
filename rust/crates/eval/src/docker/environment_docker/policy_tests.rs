// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pure environment policy and clock-driven inline lifecycle controls.
use super::*;
use std::cell::RefCell;

use crate::execution::contracts::execution::{
    DockerBuildRequest, DockerCopyRequest, DockerExecOutput, DockerExecRequest, DockerRuntime,
};
use crate::model::wire::execution_error::EvalExecutionPhase;
use crate::model::wire::plan::ProviderCapabilities;

fn config() -> DockerAgentEnvironmentFactoryConfig {
    DockerAgentEnvironmentFactoryConfig {
        worker_id: "worker_0".to_owned(),
        open_timeout: Duration::from_secs(30),
        close_timeout: Duration::from_secs(30),
        observation_bytes: 10_000,
    }
}

/// A provider double whose every method is unreachable: a factory that
/// refuses construction must never reach the provider.
struct NoopRuntime;

impl DockerRuntime for NoopRuntime {
    fn capabilities(&self) -> ProviderCapabilities {
        ProviderCapabilities::none()
    }

    fn build(&self, _: &DockerBuildRequest) -> Result<(), EvalExecutionError> {
        panic!("a refused factory never builds")
    }

    fn create(&self, _: &DockerCreateRequest) -> Result<(), EvalExecutionError> {
        panic!("a refused factory never creates a container")
    }

    fn start(&self, _: &DockerStartRequest) -> Result<(), EvalExecutionError> {
        panic!("a refused factory never starts a container")
    }

    fn exec(&self, _: &DockerExecRequest) -> Result<(), EvalExecutionError> {
        panic!("a refused factory never executes")
    }

    fn copy(&self, _: &DockerCopyRequest) -> Result<(), EvalExecutionError> {
        panic!("a refused factory never copies")
    }

    fn remove(&self, _: &DockerRemoveRequest) -> Result<(), EvalExecutionError> {
        panic!("a refused factory never removes")
    }
}

#[test]
fn preflight_refusal_precedes_any_attempt_or_container() {
    // The degraded build (empty static helper bytes): factory
    // construction fails with the typed configuration error, and no
    // provider interaction happens on the way out.
    let result = DockerAgentEnvironmentFactory::with_authority_availability(
        Rc::new(NoopRuntime),
        config(),
        false,
        LifecycleBackend::Cli,
    );
    assert_eq!(
        result.err(),
        Some(EnvironmentError::CommandAuthorityUnavailable)
    );

    // The constructor's preflight reads the same compiled-in bytes the
    // per-command admission refuses on: on this build they agree.
    let available = command_authority_available();
    assert_eq!(
        DockerAgentEnvironmentFactory::new(Rc::new(NoopRuntime), config()).is_ok(),
        available,
        "factory construction and the compiled-in authority bytes agree"
    );
}

#[test]
fn invalid_construction_inputs_refuse() {
    let too_long = "w".repeat(MAX_WORKER_ID_LEN + 1);
    for bad in ["", "bad worker", "worker\n", "worker-0", too_long.as_str()] {
        let mut config = config();
        config.worker_id = bad.to_owned();
        assert!(
            DockerAgentEnvironmentFactory::with_authority_availability(
                Rc::new(NoopRuntime),
                config,
                true,
                LifecycleBackend::Cli,
            )
            .is_err(),
            "worker id {bad:?} refused"
        );
    }
    let mut zero_open = config();
    zero_open.open_timeout = Duration::ZERO;
    assert!(
        DockerAgentEnvironmentFactory::with_authority_availability(
            Rc::new(NoopRuntime),
            zero_open,
            true,
            LifecycleBackend::Cli,
        )
        .is_err()
    );
}

#[test]
fn incumbent_disposition_matrix() {
    let label = EnvLabel::new("run-1").expect("valid label");
    let absent = Ok(ContainerLabelProbe::Absent);
    assert_eq!(
        incumbent_disposition(&absent, &label),
        IncumbentDisposition::NothingToRemove
    );
    let owned = Ok(ContainerLabelProbe::Present(Some("run-1".to_owned())));
    assert_eq!(
        incumbent_disposition(&owned, &label),
        IncumbentDisposition::RemoveOwned
    );
    for foreign in [
        Ok(ContainerLabelProbe::Present(Some("run-2".to_owned()))),
        Ok(ContainerLabelProbe::Present(None)),
        Err(EvalExecutionError::ProcessFailure("uncertain".to_owned())),
    ] {
        assert_eq!(
            incumbent_disposition(&foreign, &label),
            IncumbentDisposition::LeaveToSweep,
            "{foreign:?} must never be removed"
        );
    }
}

/// An option-leading or control-carrying image would be parsed as
/// `docker create` flags, not as the image: refused before any provider
/// call (the NoopRuntime's unreachable methods prove none happened).
#[tokio::test(flavor = "current_thread")]
async fn option_leading_image_is_refused_before_any_provider_call() {
    use aiperf_workloads::agent::api::environment::EnvironmentReaper;

    tokio::task::LocalSet::new()
        .run_until(async {
            let clock: Rc<dyn Clock> = crate::docker::frozen_clock::FrozenClock::new();
            let reaper = EnvironmentReaper::new(clock.clone(), 4, 30_000_000_000);
            let factory = DockerAgentEnvironmentFactory::new(Rc::new(NoopRuntime), config())
                .expect("authority present on this build");
            let label = EnvLabel::new("runx").expect("valid label");
            for image in [
                "--privileged",
                "-v",
                "img with space",
                "img\n",
                "",
                "img\ttag",
            ] {
                let mut spec = spec("sha256:proof");
                spec.image = image.to_owned();
                let result = factory
                    .open(
                        &spec,
                        EnvironmentOpenContext {
                            reaper: &reaper,
                            clock: &clock,
                            label: &label,
                            agent_deadline: None,
                        },
                    )
                    .await;
                let error = result.err();
                assert!(
                    matches!(error, Some(EnvironmentError::InvalidSpec(field)) if field == "image"),
                    "image {image:?} must refuse as InvalidSpec(image)"
                );
            }
            reaper.drain().await;
        })
        .await;
}

#[test]
fn cpus_formatting() {
    for (millis, expected) in [(1000, "1"), (1500, "1.5"), (250, "0.25"), (1, "0.001")] {
        let cpus = aiperf_core::host_probe::cpu::CpuLimit::from_millicores(
            std::num::NonZeroU32::new(millis).unwrap(),
        );
        assert_eq!(cpus.to_string(), expected);
    }
    assert_eq!(
        aiperf_core::host_probe::cpu::CpuLimit::try_from(0.0001)
            .unwrap()
            .to_string(),
        "0.0001"
    );
}

/// Records lifecycle calls and answers exec from a script, for open-path
/// tests over an injected provider.
struct RecordingRuntime {
    created: RefCell<Vec<Vec<String>>>,
    started: RefCell<Vec<String>>,
    exec_requests: RefCell<Vec<(Vec<String>, Option<Duration>)>>,
    /// Advances the clock INSIDE provisioning, so a budget test proves
    /// the elapsed time is consumed by the open itself.
    advance_inside_provisioning: RefCell<Option<(Rc<aiperf_core::clock::SimClock>, i64)>>,
    setup_fence: RefCell<Option<Arc<DockerCommandCleanupFence>>>,
    removed: Cell<bool>,
}

impl RecordingRuntime {
    fn new() -> Self {
        Self {
            created: RefCell::new(Vec::new()),
            started: RefCell::new(Vec::new()),
            exec_requests: RefCell::new(Vec::new()),
            advance_inside_provisioning: RefCell::new(None),
            setup_fence: RefCell::new(None),
            removed: Cell::new(false),
        }
    }

    fn advance_clock_inside_provisioning(
        &self,
        clock: Rc<aiperf_core::clock::SimClock>,
        to_ns: i64,
    ) {
        *self.advance_inside_provisioning.borrow_mut() = Some((clock, to_ns));
    }
}

impl DockerRuntime for RecordingRuntime {
    fn capabilities(&self) -> ProviderCapabilities {
        ProviderCapabilities::none()
    }

    fn build(&self, _: &DockerBuildRequest) -> Result<(), EvalExecutionError> {
        panic!("no build during environment open")
    }

    fn create(&self, request: &DockerCreateRequest) -> Result<(), EvalExecutionError> {
        if let Some((clock, to_ns)) = &*self.advance_inside_provisioning.borrow() {
            clock.advance_to(*to_ns);
        }
        self.created
            .borrow_mut()
            .push(request.public_arguments().to_vec());
        Ok(())
    }

    fn start(&self, request: &DockerStartRequest) -> Result<(), EvalExecutionError> {
        self.started
            .borrow_mut()
            .push(request.container().to_owned());
        Ok(())
    }

    fn exec(&self, _: &DockerExecRequest) -> Result<(), EvalExecutionError> {
        panic!("sandbox commands use captured live execution")
    }

    fn exec_captured_async<'a>(
        &'a self,
        request: &'a DockerExecRequest,
        cleanup: &'a mut Option<Arc<DockerCommandCleanupFence>>,
    ) -> std::pin::Pin<
        Box<dyn std::future::Future<Output = Result<DockerExecOutput, EvalExecutionError>> + 'a>,
    > {
        Box::pin(async move {
            let fence = self.setup_fence.borrow().clone();
            if let Some(fence) = fence {
                struct TransferOnDrop<'a> {
                    slot: &'a mut Option<Arc<DockerCommandCleanupFence>>,
                    fence: Arc<DockerCommandCleanupFence>,
                }
                impl Drop for TransferOnDrop<'_> {
                    fn drop(&mut self) {
                        *self.slot = Some(self.fence.clone());
                    }
                }
                let _transfer = TransferOnDrop {
                    slot: cleanup,
                    fence,
                };
                std::future::pending::<()>().await;
            }
            self.exec_captured(request)
        })
    }

    fn exec_live_command_async<'a>(
        &'a self,
        request: &'a DockerExecRequest,
        _is_command_deadline: bool,
        _cleanup: &'a mut Option<Arc<DockerCommandCleanupFence>>,
    ) -> std::pin::Pin<
        Box<dyn std::future::Future<Output = Result<DockerExecOutput, EvalExecutionError>> + 'a>,
    > {
        self.exec_requests
            .borrow_mut()
            .push((request.public_arguments().to_vec(), request.deadline()));
        Box::pin(async move { Ok(DockerExecOutput::new(0, Vec::new(), Vec::new())) })
    }

    fn copy(&self, request: &DockerCopyRequest) -> Result<(), EvalExecutionError> {
        // The staged-payload copy is transport: prove the
        // host file the dispatcher wrote is readable, exactly what
        // `docker cp` requires.
        let arguments = request.public_arguments();
        std::fs::read(&arguments[1]).map_err(|error| {
            EvalExecutionError::ProcessFailure(format!("staging source unreadable: {error}"))
        })?;
        Ok(())
    }

    fn remove(&self, _: &DockerRemoveRequest) -> Result<(), EvalExecutionError> {
        self.removed.set(true);
        Ok(())
    }
}

fn spec(image: &str) -> ResolvedEnvironmentSpec {
    ResolvedEnvironmentSpec {
        image_platform: None,
        accelerators: Default::default(),
        image: image.to_owned(),
        workdir: "/testbed".to_owned(),
        environment: Default::default(),
        secret_environment: Default::default(),
        network_lease: "none".to_owned(),
        user: None,
        cpus: None,
        memory_bytes: None,
        workspace: None,
    }
}

/// The environment-owned authority staging directory is a bind
/// source the daemon must resolve, so it honors the operator's material
/// root exactly as every other per-trial directory does. A daemon that
/// shares only that root admits the create.
#[cfg(unix)]
#[test]
fn environment_owned_staging_lands_under_the_material_root() {
    use crate::docker::daemon_view::SeparateFilesystemDaemon;

    let root = tempfile::tempdir().expect("material root");
    // The material root is validated private (owner-only), as an operator's must be.
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(root.path(), std::fs::Permissions::from_mode(0o700))
            .expect("private material root");
    }
    let (arguments, staging) =
        stage_authority(None, Some(root.path())).expect("stage under the material root");
    let staging = staging.expect("environment-owned staging without a workspace");
    let canonical_root = std::fs::canonicalize(root.path()).expect("canonical root");
    assert!(
        std::fs::canonicalize(staging.path())
            .expect("canonical staging")
            .starts_with(&canonical_root),
        "staging escaped the material root: {}",
        staging.path().display()
    );
    let daemon = SeparateFilesystemDaemon::sharing(root.path());
    daemon
        .admit_create(&arguments)
        .expect("a daemon sharing only the material root sees every bind source");
    assert!(daemon.auto_created.borrow().is_empty());
    assert!(!arguments.iter().any(|argument| argument == "--volume"));
}

/// A task workspace binds through a fail-closed `--mount`, never
/// `--volume`, so a daemon that cannot see it refuses the create instead
/// of silently auto-creating an empty, divergent workspace.
#[cfg(unix)]
#[test]
fn workspace_binding_is_a_fail_closed_mount() {
    use crate::docker::daemon_view::SeparateFilesystemDaemon;

    let shared = tempfile::tempdir().expect("daemon-visible root");
    let workspace = shared.path().join("work");
    std::fs::create_dir(&workspace).expect("workspace");
    let binding = (workspace.clone(), "/testbed".to_owned());
    let (arguments, staging) =
        stage_authority(Some(&binding), None).expect("stage into the workspace");
    assert!(staging.is_none(), "the workspace owns the staging");
    assert!(!arguments.iter().any(|argument| argument == "--volume"));
    let canonical = std::fs::canonicalize(&workspace).expect("canonical workspace");
    assert!(arguments.windows(2).any(|pair| {
        pair[0] == "--mount"
            && pair[1] == format!("type=bind,source={},target=/testbed", canonical.display())
    }));
    SeparateFilesystemDaemon::sharing(shared.path())
        .admit_create(&arguments)
        .expect("a sharing daemon admits the workspace bind");
    let elsewhere = tempfile::tempdir().expect("unrelated daemon root");
    let blind = SeparateFilesystemDaemon::sharing(elsewhere.path());
    let refusal = blind
        .admit_create(&arguments)
        .expect_err("invisible workspace");
    assert!(
        refusal
            .to_string()
            .contains("bind source path does not exist")
    );
    assert!(blind.auto_created.borrow().is_empty());
}

/// A create the daemon refuses for an invisible bind source
/// fails the open with the operator remedy named, not an opaque command
/// failure. The staging here is the process default (or an inherited
/// override); the double shares neither, as a containerized daemon would.
#[cfg(unix)]
#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn invisible_bind_source_fails_the_open_naming_the_material_root() {
    use aiperf_workloads::agent::api::environment::EnvironmentReaper;

    use crate::docker::daemon_view::SeparateFilesystemDaemon;

    if !command_authority_available() {
        eprintln!("static command-authority helper unavailable: factory open not exercised");
        return;
    }
    tokio::task::LocalSet::new()
        .run_until(async {
            let unrelated = tempfile::tempdir().expect("daemon root");
            let daemon = Rc::new(SeparateFilesystemDaemon::sharing(unrelated.path()));
            let clock: Rc<dyn Clock> = crate::docker::test_clock::FixtureClock::new();
            let reaper = EnvironmentReaper::new(clock.clone(), 4, 30_000_000_000);
            let factory = DockerAgentEnvironmentFactory::new(daemon.clone(), config())
                .expect("authority present on this build");
            let label = EnvLabel::new("run-invisible").expect("valid label");
            let error = factory
                .open(
                    &spec("sha256:proof"),
                    EnvironmentOpenContext {
                        reaper: &reaper,
                        clock: &clock,
                        label: &label,
                        agent_deadline: None,
                    },
                )
                .await
                .err()
                .expect("the daemon refuses the invisible authority source");
            let EnvironmentError::Open(reason) = error else {
                panic!("open failure expected, got {error:?}");
            };
            assert!(reason.contains("AIPERF_EVAL_MATERIAL_ROOT"), "{reason}");
            assert!(
                reason.contains("bind source path does not exist"),
                "{reason}"
            );
            assert!(daemon.accepted.borrow().is_empty());
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn selected_platform_reaches_environment_create_without_reinterpretation() {
    use aiperf_workloads::agent::api::environment::EnvironmentReaper;
    if !command_authority_available() {
        eprintln!("static command-authority helper unavailable: platform create not exercised");
        return;
    }
    tokio::task::LocalSet::new()
        .run_until(async {
            for platform in [None, Some(""), Some("linux/arm64/v8")] {
                let runtime = Rc::new(RecordingRuntime::new());
                let clock: Rc<dyn Clock> = crate::docker::test_clock::FixtureClock::new();
                let reaper = EnvironmentReaper::new(clock.clone(), 4, 5_000_000_000);
                let factory =
                    DockerAgentEnvironmentFactory::new(runtime.clone(), config()).unwrap();
                let label = EnvLabel::new("platform-selection").unwrap();
                let mut spec = spec("sha256:proof");
                spec.image_platform = platform.map(str::to_owned);
                let guard = factory
                    .open(
                        &spec,
                        EnvironmentOpenContext {
                            reaper: &reaper,
                            clock: &clock,
                            label: &label,
                            agent_deadline: None,
                        },
                    )
                    .await
                    .unwrap();
                {
                    let created = runtime.created.borrow();
                    assert_eq!(created.len(), 1);
                    let argv = &created[0];
                    let selected: Vec<_> = argv
                        .windows(2)
                        .filter(|pair| pair[0] == "--platform")
                        .map(|pair| pair[1].as_str())
                        .collect();
                    assert_eq!(selected, platform.into_iter().collect::<Vec<_>>());
                    let image = argv.iter().position(|arg| arg == "sha256:proof").unwrap();
                    if let Some(option) = argv.iter().position(|arg| arg == "--platform") {
                        assert!(option < image);
                    }
                    assert_eq!(&argv[image + 1..], ["sleep", "infinity"]);
                }
                guard.close().await.unwrap();
                reaper.drain().await;
                assert_eq!(reaper.leaked_environments(), 0);
            }
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn provisioning_consumes_the_agent_budget() {
    use aiperf_core::model::agent::tool::ToolCall;
    use aiperf_core::model::agent::tool::ToolTermination;
    use aiperf_workloads::agent::api::cancel::CancelLatch;
    use aiperf_workloads::agent::api::environment::EnvironmentReaper;
    use aiperf_workloads::agent::api::tool::ToolCallContext;
    use bytes::Bytes;

    tokio::task::LocalSet::new()
        .run_until(async {
            let sim = Rc::new(aiperf_core::clock::SimClock::new());
            let reaper = EnvironmentReaper::new(sim.clone(), 4, 5_000_000_000);
            let runtime = Rc::new(RecordingRuntime::new());
            // Provisioning itself consumes 120 s of the budget: the clock
            // advances inside the fake's create, before the open returns.
            runtime.advance_clock_inside_provisioning(sim.clone(), 120_000_000_000);
            let factory = DockerAgentEnvironmentFactory::new(runtime.clone(), config())
                .expect("authority present on this build");
            let label = EnvLabel::new("run-x").expect("valid label");
            // The budget starts before the environment opens.
            let budget = Deadline::from_phase_timeout(
                sim.clone(),
                EvalExecutionPhase::Agent,
                Duration::from_secs(600),
            );
            let sim_clock: Rc<dyn Clock> = sim.clone();
            let guard = factory
                .open_with_agent_deadline(
                    &spec("sha256:proof"),
                    EnvironmentOpenContext {
                        reaper: &reaper,
                        clock: &sim_clock,
                        label: &label,
                        agent_deadline: None,
                    },
                    budget,
                )
                .await
                .unwrap_or_else(|error| panic!("open environment: {error}"));
            assert_eq!(runtime.created.borrow().len(), 1);
            assert_eq!(runtime.started.borrow().len(), 1);
            assert!(
                runtime.created.borrow()[0]
                    .iter()
                    .any(|arg| arg == &format!("{RUN_LABEL}=run-x")),
                "the created container carries the run label"
            );
            assert!(
                runtime.created.borrow()[0]
                    .windows(2)
                    .any(|pair| pair[0] == "--workdir" && pair[1] == "/testbed"),
                "the workdir is set at create, so the runtime creates it when the image \
                     lacks it"
            );

            // The 120 s were consumed during the open itself (the fake's
            // create advanced the clock): the dispatch reads the live
            // remaining budget, so a 600 s request is bounded by exactly
            // 480 s — proving provisioning consumed the ORIGINAL budget.
            let dispatcher = guard.environment().tool_dispatcher().expect("dispatcher");
            let stop = CancelLatch::new();
            let call = ToolCall {
                call_id: aiperf_core::model::exchange::wire::ToolCallId::new("c1")
                    .expect("valid call id"),
                name: crate::execution::environment::sandbox_commands::TERMINAL_BASH_TOOL
                    .to_owned(),
                args: Bytes::from_static(b"{\"command\":\"echo ok\"}"),
            };
            let outcome = dispatcher
                .dispatch(
                    &call,
                    &ToolCallContext {
                        max_parallel_tool_calls:
                            aiperf_core::model::agent::limits::ParallelToolCallLimit::SERIAL,
                        planned_seq: None,
                        stop: &stop,
                        timeout_ns: Some(600_000_000_000),
                    },
                )
                .await;
            assert_eq!(outcome.termination, ToolTermination::Exited { code: 0 });
            assert_eq!(
                runtime.exec_requests.borrow()[0].1,
                Some(Duration::from_secs(480)),
                "the dispatched deadline is the budget minus the provisioning elapsed"
            );

            guard.close().await.expect("close");
            reaper.drain().await;
            assert_eq!(reaper.leaked_environments(), 0);
        })
        .await;
}
