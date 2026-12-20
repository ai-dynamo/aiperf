// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Tests for Docker-backed execution, split by theme.

mod adapter_workspace;
mod bounded_diagnostic_tests;
mod bounded_labels;
mod bounded_output;
mod build_cleanup;
mod cancel_settlement;
mod lease_fence;
mod naming_networks;
mod prebuilt_preflight;
mod reward_archives;
mod verifier_runtime;
mod verifier_transactions;

use super::*;
use crate::model::report::vocabulary::CauseCode;
#[cfg(unix)]
use std::path::Path;
use std::{
    cell::{Cell, RefCell},
    collections::{BTreeMap, VecDeque},
    fs,
    io::{self, Read},
    process::Command,
    rc::Rc,
    time::Duration,
};
// Workspace-mode helpers are exercised only by the cfg(unix) tests below.
use super::BoundedDockerLabels;
use super::{
    DockerBuildRequest, DockerCliRuntime, DockerCopyRequest, DockerCreateRequest, DockerExecOutput,
    DockerExecProcess, DockerExecState, DockerProcessSandbox, DockerRemoveRequest,
    DockerRemoveStatus, DockerRuntime, DockerStartRequest, DockerStepSession, EvalExecutionError,
    EvalExecutionPhase, HarborSandboxRecipe, ScriptedClock, ScriptedWait,
    adapter_ownership_arguments, classify_bounded_remove_result, compensate_late_create_with,
    compose_ownership_filters, compose_stop_arguments, confirm_owned_image_label,
    docker_cli_native_graph_no_egress_profile, docker_container_name, docker_image_name,
    docker_trial_suffix, drive_docker_exec, is_exact_missing_image_diagnostic,
    parse_owned_adapter_container_id, read_optional_reward_archive, read_reward_with_runtime,
    redact_docker_output, reports_absent_resource, run_docker_exec_without_deadline,
};
#[cfg(unix)]
use super::{prepare_writable_workspace, reap_fenced_docker_client, writable_workspace_root};

use crate::docker::{ComposeProjectId, DockerAdapterSpawnerRequest, ModelEndpointIsolationProof};
use crate::model::wire::plan::{BenchmarkStepPlan, ProviderCapabilities, VerifierPlan};
use crate::model::wire::verifier::VerifierMode;
use crate::source::import::{HarborImporter, HarborSource, NativeSourceAcquirer};
use aiperf_core::clock::SimClock;

/// Publishes a complete shim from a separate process. No writable script
/// descriptor exists in this multithreaded test process, so sibling spawns
/// cannot inherit one and keep the executable inode text-busy after close.
/// Renaming alone would not prevent that inherited-descriptor race.
#[cfg(unix)]
fn write_executable_shim(path: &Path, contents: &str) {
    use std::io::Write as _;
    use std::process::Stdio;

    let staging = path.with_extension(format!("staging-{}", std::process::id()));
    let mut command = Command::new("/bin/sh");
    command
        .args([
            "-c",
            "cat > \"$1\" && chmod 755 \"$1\" && mv -f \"$1\" \"$2\"",
            "publish-shim",
        ])
        .arg(&staging)
        .arg(path)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = super::spawn_host_command_retried(&mut command).expect("spawn shim publisher");
    child
        .stdin
        .take()
        .unwrap()
        .write_all(contents.as_bytes())
        .expect("send shim contents");
    let output = child.wait_with_output().expect("reap shim publisher");
    assert!(output.status.success(), "shim publication: {output:?}");
}

fn exit_status(code: i32) -> std::process::ExitStatus {
    // Raw wait status on Unix, the plain exit code on Windows.
    #[cfg(not(windows))]
    {
        use std::os::unix::process::ExitStatusExt;
        std::process::ExitStatus::from_raw(code << 8)
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::ExitStatusExt;
        std::process::ExitStatus::from_raw(code as u32)
    }
}

#[test]
fn bounded_docker_labels_compose_one_static_label_per_class() {
    const LABELS: BoundedDockerLabels = bounded_docker_labels!("bounded boundary");
    assert_eq!(LABELS.base, "bounded boundary");
    assert_eq!(LABELS.timeout, "bounded boundary timed out");
    assert_eq!(LABELS.nonzero_exit, "bounded boundary exited nonzero");
    assert_eq!(
        LABELS.output_bound,
        "bounded boundary exceeded its output bound"
    );
    assert_eq!(
        LABELS.spawn,
        "bounded boundary could not be spawned, read, or reaped"
    );
    // No class wears the unqualified boundary label, and no two classes
    // share a label.
    let classes = [
        LABELS.timeout,
        LABELS.nonzero_exit,
        LABELS.output_bound,
        LABELS.spawn,
    ];
    for (index, label) in classes.iter().enumerate() {
        assert_ne!(*label, LABELS.base);
        assert!(classes[..index].iter().all(|earlier| earlier != label));
    }
}

#[test]
fn bounded_docker_labels_finish_maps_each_failure_class() {
    const LABELS: BoundedDockerLabels = bounded_docker_labels!("bounded boundary");
    // A successful exit yields the bounded output itself.
    let output = b"bounded output".to_vec();
    assert_eq!(
        LABELS
            .finish(Ok(exit_status(0)), output.clone())
            .expect("a zero exit carries the bounded output"),
        output
    );
    // A non-success exit wears the nonzero-exit label.
    assert_eq!(
        LABELS.finish(Ok(exit_status(1)), Vec::new()),
        Err(EvalExecutionError::UnsupportedEnforcement(
            "bounded boundary exited nonzero"
        ))
    );
    // Every pump failure class wears its own label; nothing reaches for
    // the unqualified boundary label.
    let classes = [
        (
            EvalExecutionError::Timeout {
                phase: EvalExecutionPhase::CollectionHook,
                timeout: Duration::from_secs(10),
            },
            "bounded boundary timed out",
        ),
        (
            EvalExecutionError::BoundedOutputTooLarge,
            "bounded boundary exceeded its output bound",
        ),
        (
            EvalExecutionError::ProcessSpawn("fixture spawn failure".to_owned()),
            "bounded boundary could not be spawned, read, or reaped",
        ),
        (
            EvalExecutionError::ProcessFailure("fixture pipe failure".to_owned()),
            "bounded boundary could not be spawned, read, or reaped",
        ),
        (
            EvalExecutionError::TerminalUncertainty {
                phase: EvalExecutionPhase::CollectionHook,
                container: "fixture container".to_owned(),
                reason: "fixture reap failure".to_owned(),
            },
            "bounded boundary could not be spawned, read, or reaped",
        ),
        (
            EvalExecutionError::RuntimeContext("fixture virtual clock"),
            "bounded boundary could not be spawned, read, or reaped",
        ),
        (
            EvalExecutionError::ArtifactCollection("fixture sink failure".to_owned()),
            "bounded boundary could not be spawned, read, or reaped",
        ),
    ];
    for (error, label) in classes {
        let class = format!("{error:?}");
        assert_eq!(
            LABELS.finish(Err(error), Vec::new()),
            Err(EvalExecutionError::UnsupportedEnforcement(label)),
            "failure class {class} must wear its own fixed label",
        );
    }
}

#[test]
fn inspect_fixed_json_with_an_exhausted_deadline_wears_the_timeout_label() {
    let runtime = DockerCliRuntime::agent_environment_runtime(
        crate::docker::frozen_clock::FrozenClock::new(),
    );
    // The zero deadline short-circuits before any spawn, so this never
    // touches a Docker daemon.
    let error = runtime
        .inspect_fixed_json(
            &["container".to_owned(), "ls".to_owned()],
            Duration::ZERO,
            1024,
            bounded_docker_labels!("fixture bounded inspection"),
        )
        .expect_err("an exhausted deadline refuses the bounded call");
    assert_eq!(
        error,
        EvalExecutionError::UnsupportedEnforcement("fixture bounded inspection timed out")
    );
}

struct ImageCleanupRuntime {
    calls: RefCell<Vec<Vec<String>>>,
    fail_container: bool,
    partial_create: bool,
    advance_clock_on_remove: Option<Rc<SimClock>>,
}

impl DockerRuntime for ImageCleanupRuntime {
    fn capabilities(&self) -> ProviderCapabilities {
        ProviderCapabilities::none()
    }

    fn build(&self, _: &DockerBuildRequest) -> Result<(), EvalExecutionError> {
        panic!("cleanup does not build")
    }

    fn create(&self, request: &DockerCreateRequest) -> Result<(), EvalExecutionError> {
        assert!(self.partial_create, "only the adapter fixture creates");
        self.calls
            .borrow_mut()
            .push(request.public_arguments().to_vec());
        Err(EvalExecutionError::ProcessFailure(
            "Docker create failed after allocating adapter".to_owned(),
        ))
    }

    fn start(&self, _: &DockerStartRequest) -> Result<(), EvalExecutionError> {
        panic!("cleanup does not start")
    }

    fn exec(&self, _: &super::DockerExecRequest) -> Result<(), EvalExecutionError> {
        panic!("cleanup does not exec")
    }

    fn copy(&self, _: &DockerCopyRequest) -> Result<(), EvalExecutionError> {
        panic!("cleanup does not copy")
    }

    fn remove(&self, request: &DockerRemoveRequest) -> Result<(), EvalExecutionError> {
        self.calls
            .borrow_mut()
            .push(request.public_arguments().to_vec());
        if let Some(clock) = &self.advance_clock_on_remove {
            clock.advance_to(i64::MAX);
        }
        if request
            .public_arguments()
            .first()
            .is_some_and(|arg| arg == "image")
        {
            assert_eq!(request.owned_image_trial(), Some("aiperf-eval:trial"));
        }
        if self.fail_container
            && request
                .public_arguments()
                .first()
                .is_some_and(|arg| arg == "rm")
        {
            Err(EvalExecutionError::ContainerTeardown {
                container: "task".to_owned(),
                reason: "container still exists".to_owned(),
            })
        } else {
            Ok(())
        }
    }
}

const BOUND_TEST_IMAGE_ID: &str =
    "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

const SWAPPED_TEST_IMAGE_ID: &str =
    "sha256:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

#[derive(Default)]
struct ImageBindingRuntime {
    calls: RefCell<Vec<String>>,
    tag_inspections: Cell<usize>,
    swap_before_create: Cell<usize>,
    wrong_started_image: bool,
}

impl DockerRuntime for ImageBindingRuntime {
    fn capabilities(&self) -> ProviderCapabilities {
        ProviderCapabilities::none()
            .with_docker()
            .with_image_source()
            .with_resource_limits()
            .with_users()
            .with_phase_env()
            .with_workdir()
            .with_phase_timeouts()
            .with_healthchecks()
            .with_separate_verifier()
            .with_no_network()
            .with_public_network()
    }

    fn build_platform(&self) -> Result<(String, String), EvalExecutionError> {
        self.calls.borrow_mut().push("platform".to_owned());
        Ok(("linux".to_owned(), "amd64".to_owned()))
    }

    fn build_image_id(&self, request: &DockerBuildRequest) -> Result<String, EvalExecutionError> {
        self.build(request)?;
        Ok(BOUND_TEST_IMAGE_ID.to_owned())
    }

    fn build(&self, request: &DockerBuildRequest) -> Result<(), EvalExecutionError> {
        let args = request.public_arguments();
        assert!(
            args.windows(2)
                .any(|pair| pair == ["--platform", "linux/amd64"])
        );
        assert!(args.windows(2).any(|pair| pair[0] == "--tag"));
        self.calls.borrow_mut().push("build".to_owned());
        if let Some(deadline) = request.deadline() {
            self.calls
                .borrow_mut()
                .push(format!("build-deadline:{}", deadline.as_nanos()));
        }
        Ok(())
    }

    fn inspect_local_image(
        &self,
        _: &str,
        deadline: Duration,
    ) -> Result<super::DockerLocalImageIdentity, EvalExecutionError> {
        assert!(!deadline.is_zero());
        let inspection = self.tag_inspections.get() + 1;
        self.tag_inspections.set(inspection);
        self.calls
            .borrow_mut()
            .push(format!("inspect-tag:{inspection}"));
        let image_id = if inspection == self.swap_before_create.get() {
            SWAPPED_TEST_IMAGE_ID
        } else {
            BOUND_TEST_IMAGE_ID
        };
        Ok(super::DockerLocalImageIdentity::new(
            image_id.to_owned(),
            "linux".to_owned(),
            "amd64".to_owned(),
        ))
    }

    fn inspect_started_image(
        &self,
        container: &str,
        deadline: Duration,
    ) -> Result<String, EvalExecutionError> {
        assert!(!deadline.is_zero());
        self.calls
            .borrow_mut()
            .push(format!("inspect-started:{container}"));
        Ok(if self.wrong_started_image {
            SWAPPED_TEST_IMAGE_ID
        } else {
            BOUND_TEST_IMAGE_ID
        }
        .to_owned())
    }

    fn create(&self, request: &DockerCreateRequest) -> Result<(), EvalExecutionError> {
        let args = request.public_arguments();
        assert_eq!(args[args.len() - 3], BOUND_TEST_IMAGE_ID);
        self.calls.borrow_mut().push(format!("create:{}", args[2]));
        Ok(())
    }

    fn start(&self, request: &DockerStartRequest) -> Result<(), EvalExecutionError> {
        self.calls
            .borrow_mut()
            .push(format!("start:{}", request.container()));
        Ok(())
    }

    fn exec(&self, _: &super::DockerExecRequest) -> Result<(), EvalExecutionError> {
        panic!("image binding must be verified before task work")
    }

    fn copy(&self, _: &DockerCopyRequest) -> Result<(), EvalExecutionError> {
        panic!("image binding must be verified before verifier copy")
    }

    fn remove(&self, request: &DockerRemoveRequest) -> Result<(), EvalExecutionError> {
        let args = request.public_arguments();
        if args.first().is_some_and(|arg| arg == "image") {
            assert_eq!(args[1..3], ["rm", "--no-prune"]);
            assert_ne!(args[3], BOUND_TEST_IMAGE_ID);
            assert_eq!(request.owned_image_trial(), Some(args[3].as_str()));
        }
        self.calls.borrow_mut().push(format!("remove:{}", args[0]));
        Ok(())
    }
}

fn imported_plan_with_network(
    network: &str,
) -> (tempfile::TempDir, crate::source::import::ImportedTask) {
    let temporary = tempfile::tempdir().expect("create task fixture");
    let task_root = temporary.path().join("task");
    fs::create_dir_all(task_root.join("environment")).expect("create environment directory");
    fs::create_dir_all(task_root.join("tests")).expect("create tests directory");
    fs::write(task_root.join("environment/Dockerfile"), "FROM scratch\n")
        .expect("write Dockerfile");
    fs::write(task_root.join("instruction.md"), "Do work.\n").expect("write instruction");
    fs::write(task_root.join("tests/test.sh"), "exit 0\n").expect("write verifier");
    fs::write(
            task_root.join("task.toml"),
            format!(
                "schema_version = \"1.0\"\n\n[task]\nname = \"example/network-proof\"\n\n[environment]\nnetwork = \"{network}\"\n\n[agent]\nnetwork = \"{network}\"\n"
            ),
        )
        .expect("write task manifest");
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task_root.to_string_lossy()).expect("local source"))
        .expect("import task fixture");
    (temporary, imported)
}

#[tokio::test(flavor = "current_thread")]
async fn docker_verifier_transaction_uses_the_selected_test_root() {
    struct Runtime {
        copied_tests: RefCell<Vec<String>>,
        commands: RefCell<Vec<&'static str>>,
        fail_permissions: Cell<bool>,
    }

    impl DockerRuntime for Runtime {
        fn capabilities(&self) -> ProviderCapabilities {
            ProviderCapabilities::none()
        }

        fn build(&self, _: &DockerBuildRequest) -> Result<(), EvalExecutionError> {
            panic!("transaction fixture begins after environment acquisition")
        }

        fn create(&self, _: &DockerCreateRequest) -> Result<(), EvalExecutionError> {
            panic!("transaction fixture uses a shared verifier")
        }

        fn start(&self, _: &DockerStartRequest) -> Result<(), EvalExecutionError> {
            panic!("transaction fixture uses a shared verifier")
        }

        fn exec(&self, request: &super::DockerExecRequest) -> Result<(), EvalExecutionError> {
            if request.public_arguments() == super::verifier_script_permissions_command() {
                assert!(!self.copied_tests.borrow().is_empty());
                assert_eq!(request.user(), Some("root"));
                assert_eq!(request.phase(), EvalExecutionPhase::Verifier);
                assert!(request.public_environment().is_empty());
                assert!(request.secret_names().is_empty());
                self.commands.borrow_mut().push("chmod");
                if self.fail_permissions.get() {
                    return Err(EvalExecutionError::ProcessFailure(
                        "chmod failed".to_owned(),
                    ));
                }
            }
            Ok(())
        }

        fn exec_verifier(
            &self,
            request: &super::DockerExecRequest,
        ) -> Result<i32, EvalExecutionError> {
            assert_eq!(request.public_arguments(), super::verifier_command());
            assert_eq!(self.commands.borrow().last(), Some(&"chmod"));
            self.commands.borrow_mut().push("verify");
            Ok(0)
        }

        fn exec_verifier_captured(
            &self,
            request: &super::DockerExecRequest,
        ) -> Result<DockerExecOutput, EvalExecutionError> {
            self.exec_verifier(request)?;
            Ok(DockerExecOutput::new(0, b"verified".to_vec(), Vec::new()))
        }

        fn copy(&self, request: &DockerCopyRequest) -> Result<(), EvalExecutionError> {
            let arguments = request.public_arguments();
            assert!(
                !arguments
                    .get(2)
                    .is_some_and(|target| target.ends_with(":/tests")),
                "verifier tests install through the normalized archive"
            );
            Ok(())
        }

        #[cfg(unix)]
        fn install_verifier_tests(
            &self,
            _: &str,
            source: &Path,
            _: Option<Duration>,
        ) -> Result<(), EvalExecutionError> {
            self.copied_tests
                .borrow_mut()
                .push(source.to_string_lossy().into_owned());
            Ok(())
        }

        fn copy_archive(&self, _: &str, source: &str) -> Result<Box<dyn Read>, EvalExecutionError> {
            if source.ends_with("reward.json") {
                return Err(EvalExecutionError::ArtifactNotFound(
                    "reward.json".to_owned(),
                ));
            }
            let mut archive = tar::Builder::new(Vec::new());
            let mut header = tar::Header::new_gnu();
            header.set_size(2);
            header.set_mode(0o644);
            header.set_cksum();
            archive
                .append_data(&mut header, "reward.txt", &b"1\n"[..])
                .map_err(|error| EvalExecutionError::ArtifactCollection(error.to_string()))?;
            Ok(Box::new(io::Cursor::new(archive.into_inner().map_err(
                |error| EvalExecutionError::ArtifactCollection(error.to_string()),
            )?)))
        }

        fn remove(&self, _: &DockerRemoveRequest) -> Result<(), EvalExecutionError> {
            Ok(())
        }
    }

    let (temporary, imported) = imported_plan_with_network("no-network");
    let source_root = temporary.path().join("task");
    fs::create_dir(source_root.join("selected-tests")).expect("create selected test root");
    fs::write(source_root.join("selected-tests/test.sh"), "exit 0\n")
        .expect("write selected verifier");
    let plan = imported.package.execution_plan();
    let step = BenchmarkStepPlan::new(
        "selected".to_owned(),
        plan.steps()[0].instruction().to_owned(),
        "selected-tests".to_owned(),
        plan.agent.clone(),
        plan.verifier.clone(),
        Vec::new(),
    );
    let runtime = Runtime {
        copied_tests: RefCell::new(Vec::new()),
        commands: RefCell::new(Vec::new()),
        fail_permissions: Cell::new(false),
    };
    let mut containers = Vec::new();
    let recipe = super::HarborSandboxRecipe::for_standard_task(
        "sha256:0000000000000000000000000000000000000000000000000000000000000000",
        None,
    )
    .expect("standard recipe");
    let mut session = DockerStepSession {
        clock: Rc::new(SimClock::new()),
        runtime: &runtime,
        recipe: &recipe,
        source_root: &source_root,
        environment: plan.environment(),
        image: "fixture-image",
        binding: None,
        agent_container: "fixture-agent",
        secrets: &super::HostSecretProvider,
        containers: &mut containers,
        artifact_collection: None,
    };
    runtime.fail_permissions.set(true);
    super::run_docker_verifier(
        &mut session,
        &step,
        &[],
        super::VerifierOutputMode::Captured,
    )
    .expect_err("failed root preparation must skip verifier and reward");
    assert_eq!(runtime.commands.borrow().as_slice(), ["chmod"]);
    runtime.fail_permissions.set(false);
    let captured = super::run_docker_verifier(
        &mut session,
        &step,
        &[],
        super::VerifierOutputMode::Captured,
    )
    .expect("captured verifier uses the same launcher");
    assert_eq!(captured.reward.metrics["reward"], 1.0);
    assert_eq!(captured.output.unwrap().stdout(), b"verified");
    assert_eq!(
        runtime.copied_tests.borrow().as_slice(),
        vec![source_root.join("selected-tests").display().to_string(); 2]
    );
    assert_eq!(
        runtime.commands.borrow().as_slice(),
        ["chmod", "chmod", "verify"]
    );
}

struct FakeDockerExec {
    clock: Rc<ScriptedClock>,
    states: VecDeque<DockerExecState>,
    advance_terminal_to: Option<i64>,
    kill_fails: bool,
    terminal_observed: bool,
    was_killed: Cell<bool>,
}

struct CompletedDockerExec;

impl DockerExecProcess for CompletedDockerExec {
    fn try_wait(&mut self) -> Result<DockerExecState, String> {
        Ok(DockerExecState::Succeeded)
    }

    fn kill(&mut self) -> Result<(), String> {
        Ok(())
    }
}

impl FakeDockerExec {
    fn new(clock: Rc<ScriptedClock>, states: impl IntoIterator<Item = DockerExecState>) -> Self {
        Self {
            clock,
            states: states.into_iter().collect(),
            advance_terminal_to: None,
            kill_fails: false,
            terminal_observed: false,
            was_killed: Cell::new(false),
        }
    }

    fn advance_terminal_to(mut self, time_ns: i64) -> Self {
        self.advance_terminal_to = Some(time_ns);
        self
    }

    fn kill_fails(mut self) -> Self {
        self.kill_fails = true;
        self
    }
}

impl DockerExecProcess for FakeDockerExec {
    fn try_wait(&mut self) -> Result<DockerExecState, String> {
        let state = self.states.pop_front().unwrap_or(DockerExecState::Running);
        if state != DockerExecState::Running {
            self.states.push_front(state.clone());
            if !self.terminal_observed {
                self.terminal_observed = true;
                if let Some(time_ns) = self.advance_terminal_to {
                    self.clock.set(time_ns);
                }
            }
        }
        Ok(state)
    }

    fn kill(&mut self) -> Result<(), String> {
        self.was_killed.set(true);
        if self.terminal_observed {
            Err("cannot kill an observed terminal child".to_owned())
        } else if self.kill_fails {
            Err("simulated kill failure".to_owned())
        } else {
            Ok(())
        }
    }
}
