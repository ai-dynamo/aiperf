// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Deterministic ordinary Harbor transaction and completion-lineage tests.

#[path = "../../../tests/docker/support/egress_binding.rs"]
mod egress_binding;
use super::*;
use crate::model::wire::plan::ProviderCapabilities;
use aiperf_core::clock::SimClock;
use egress_binding::EgressTaskFixture;

const IMAGE: &str = "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

/// Exact create argv per container creation, with its network lease.
type CreateLog = Rc<RefCell<Vec<(Option<String>, Vec<String>)>>>;

struct Runtime {
    events: Rc<RefCell<Vec<String>>>,
    creates: CreateLog,
    installed_network: Option<String>,
    fail_cleanup: bool,
    fail_reserved_cleanup: bool,
    fail_command_cleanup: bool,
    holds_command_cleanup: bool,
    command_fence: RefCell<Option<Arc<DockerCommandCleanupFence>>>,
    fail_hook: bool,
    time_out_hook: bool,
    fail_verifier_create: bool,
    reward: &'static [u8],
    exit_status: i32,
    no_reward: bool,
    verifier_environment: RefCell<BTreeMap<String, String>>,
    missing_workdir: Option<&'static str>,
    workdir_created: Cell<bool>,
}

impl Default for Runtime {
    fn default() -> Self {
        Self {
            events: Rc::new(RefCell::new(Vec::new())),
            creates: Rc::new(RefCell::new(Vec::new())),
            installed_network: None,
            fail_cleanup: false,
            fail_reserved_cleanup: false,
            fail_command_cleanup: false,
            holds_command_cleanup: false,
            command_fence: RefCell::new(None),
            fail_hook: false,
            time_out_hook: false,
            fail_verifier_create: false,
            reward: b"{\"reward\":0}",
            exit_status: 1,
            no_reward: false,
            verifier_environment: RefCell::new(BTreeMap::new()),
            missing_workdir: None,
            workdir_created: Cell::new(false),
        }
    }
}

impl DockerRuntime for Runtime {
    fn task_network_lease(&self, container: &str) -> Option<String> {
        (container == "task")
            .then(|| self.installed_network.clone())
            .flatten()
    }
    fn capabilities(&self) -> ProviderCapabilities {
        DockerCliRuntime {
            clock: Rc::new(SimClock::new()),
            native_graph_model_secrets: None,
            cancellation: None,
            run_label: None,
        }
        .capabilities()
    }
    fn ensure_harbor_task_absent(
        &self,
        _: &str,
        remaining: Option<Duration>,
    ) -> Result<(), EvalExecutionError> {
        let _ = remaining;
        self.events.borrow_mut().push("task-absent".to_owned());
        Ok(())
    }
    fn build_platform(&self) -> Result<(String, String), EvalExecutionError> {
        Ok(("linux".to_owned(), "amd64".to_owned()))
    }
    fn build_image_id(&self, request: &DockerBuildRequest) -> Result<String, EvalExecutionError> {
        self.build(request)?;
        Ok(IMAGE.to_owned())
    }
    fn build(&self, _: &DockerBuildRequest) -> Result<(), EvalExecutionError> {
        self.events.borrow_mut().push("build".to_owned());
        Ok(())
    }
    fn inspect_local_image(
        &self,
        _: &str,
        _: Duration,
    ) -> Result<DockerLocalImageIdentity, EvalExecutionError> {
        Ok(DockerLocalImageIdentity::new(
            IMAGE.to_owned(),
            "linux".to_owned(),
            "amd64".to_owned(),
        ))
    }
    fn inspect_started_image(&self, _: &str, _: Duration) -> Result<String, EvalExecutionError> {
        Ok(IMAGE.to_owned())
    }
    fn create(&self, request: &DockerCreateRequest) -> Result<(), EvalExecutionError> {
        // The task container is created before collection; only the verifier container is
        // created after it. Failing creates that follow a completed collection isolates the
        // verifier stage.
        let verifier_stage = self.events.borrow().iter().any(|event| event == "collect");
        self.creates.borrow_mut().push((
            request.network_lease().map(ToOwned::to_owned),
            request.public_arguments().to_vec(),
        ));
        self.events.borrow_mut().push("create".to_owned());
        if self.fail_verifier_create && verifier_stage {
            return Err(EvalExecutionError::ProcessFailure(
                "verifier create failed".to_owned(),
            ));
        }
        Ok(())
    }
    fn start(&self, _: &DockerStartRequest) -> Result<(), EvalExecutionError> {
        Ok(())
    }
    fn exec(&self, request: &DockerExecRequest) -> Result<(), EvalExecutionError> {
        let args = request.public_arguments();
        if let Some(target) = self.missing_workdir {
            if request.workdir() == Some(target) && !self.workdir_created.get() {
                return Err(EvalExecutionError::ProcessFailure(
                    "fixture cwd absent".into(),
                ));
            }
            if args == prepare_workdir_arguments(target, "bench") {
                assert_eq!(request.user(), Some("root"));
                assert_eq!(request.workdir(), Some("/"));
                assert_eq!(request.phase(), EvalExecutionPhase::Agent);
                assert_eq!(request.network_lease(), "none");
                assert_eq!(request.deadline(), Some(Duration::from_secs(2)));
                assert!(request.public_environment().is_empty());
                assert!(request.secret_names().is_empty());
                self.workdir_created.set(true);
            } else if args == ["true"] {
                assert!(self.workdir_created.get());
                assert_eq!(request.user(), Some("bench"));
                assert_eq!(request.workdir(), Some(target));
            }
        }
        if request.phase() == EvalExecutionPhase::CollectionHook {
            assert!(request.secret_names().is_empty());
            if let Some(network) = &self.installed_network {
                assert_eq!(request.network_lease(), network);
                assert!(request.public_environment().is_empty());
            }
            assert!(request.public_environment().is_empty());
            self.events.borrow_mut().push(format!(
                "hook:{}:{}",
                request.user().unwrap_or(""),
                args.join(" ")
            ));
            if self.fail_hook {
                return Err(EvalExecutionError::ProcessFailure(
                    "hook exited 2".to_owned(),
                ));
            }
            if self.time_out_hook {
                return Err(EvalExecutionError::Timeout {
                    phase: EvalExecutionPhase::CollectionHook,
                    timeout: std::time::Duration::from_secs(5),
                });
            }
        }
        if args
            .iter()
            .any(|argument| argument.contains("/logs/verifier"))
        {
            self.events.borrow_mut().push("reserved-files".to_owned());
            if self.fail_reserved_cleanup
                && self
                    .events
                    .borrow()
                    .iter()
                    .any(|event| event == "reward-read")
            {
                return Err(EvalExecutionError::ProcessFailure(
                    "reserved cleanup failed".to_owned(),
                ));
            }
        }
        Ok(())
    }
    fn exec_verifier(&self, request: &DockerExecRequest) -> Result<i32, EvalExecutionError> {
        assert_eq!(request.public_arguments().len(), 4);
        assert_eq!(request.public_arguments()[0], "/bin/sh");
        assert_eq!(request.public_arguments()[1], "-c");
        assert_eq!(request.public_arguments()[3], "/tests/test.sh");
        self.events.borrow_mut().push("verify".to_owned());
        Ok(self.exit_status)
    }
    fn exec_verifier_retained(
        &self,
        request: &DockerExecRequest,
    ) -> Result<super::super::RetainedVerifierExec, EvalExecutionError> {
        let status = self.exec_verifier(request)?;
        *self.verifier_environment.borrow_mut() = request.public_environment().clone();
        let mut output = super::super::RetainedVerifierOutput::default();
        output.stdout.push(b"verifier stdout");
        output.stderr.push(b"verifier stderr");
        Ok(super::super::RetainedVerifierExec::new(
            status,
            Some(output),
        ))
    }
    fn exec_captured_async<'a>(
        &'a self,
        request: &'a DockerExecRequest,
        pending: &'a mut Option<Arc<DockerCommandCleanupFence>>,
    ) -> std::pin::Pin<
        Box<dyn std::future::Future<Output = Result<DockerExecOutput, EvalExecutionError>> + 'a>,
    > {
        Box::pin(async move {
            self.events.borrow_mut().push("command".to_owned());
            let fence = Arc::new(DockerCommandCleanupFence::new(
                request.container().to_owned(),
                EvalExecutionPhase::Agent,
            ));
            if self.holds_command_cleanup {
                *self.command_fence.borrow_mut() = Some(fence.clone());
            } else {
                fence.complete(if self.fail_command_cleanup {
                    Err(EvalExecutionError::TerminalUncertainty {
                        phase: EvalExecutionPhase::Agent,
                        container: request.container().to_owned(),
                        reason: "fixture reap failed".to_owned(),
                    })
                } else {
                    Ok(())
                });
            }
            *pending = Some(fence);
            Ok(DockerExecOutput::new(0, b"command output".to_vec(), vec![]))
        })
    }
    fn copy(&self, _: &DockerCopyRequest) -> Result<(), EvalExecutionError> {
        Ok(())
    }
    #[cfg(unix)]
    fn install_verifier_tests(
        &self,
        _: &str,
        source: &std::path::Path,
        _: Option<Duration>,
    ) -> Result<(), EvalExecutionError> {
        assert!(source.is_dir(), "verifier test tree must be staged");
        self.events.borrow_mut().push("install-tests".to_owned());
        Ok(())
    }
    fn copy_archive(&self, _: &str, source: &str) -> Result<Box<dyn Read>, EvalExecutionError> {
        let bytes = if source.ends_with("reward.json") {
            self.events.borrow_mut().push("reward-read".to_owned());
            if self.no_reward {
                // A fenced verifier killed mid-run never wrote a reward.
                return Err(EvalExecutionError::ArtifactNotFound(source.to_owned()));
            }
            self.reward
        } else if source.ends_with("result.txt") {
            self.events.borrow_mut().push("collect".to_owned());
            b"workspace result"
        } else {
            return Err(EvalExecutionError::ArtifactNotFound(source.to_owned()));
        };
        let mut archive = tar::Builder::new(Vec::new());
        let mut header = tar::Header::new_gnu();
        header.set_size(bytes.len() as u64);
        header.set_mode(0o644);
        header.set_cksum();
        archive
            .append_data(&mut header, Path::new(source).file_name().unwrap(), bytes)
            .unwrap();
        Ok(Box::new(io::Cursor::new(archive.into_inner().unwrap())))
    }
    fn remove(&self, request: &DockerRemoveRequest) -> Result<(), EvalExecutionError> {
        self.events
            .borrow_mut()
            .push(format!("remove:{}", request.public_arguments()[0]));
        if self.fail_cleanup {
            Err(EvalExecutionError::ProcessFailure(
                "fixture owned cleanup failed".to_owned(),
            ))
        } else {
            Ok(())
        }
    }
}

fn bound_task_with_hooks(mode: &str, environment: &str, hooks: &str) -> EgressTaskFixture {
    bound_task_with_agent(mode, environment, hooks, "")
}

pub(super) fn bound_task_with_agent(
    mode: &str,
    environment: &str,
    hooks: &str,
    agent: &str,
) -> EgressTaskFixture {
    let root = tempfile::tempdir().unwrap();
    fs::create_dir_all(root.path().join("environment")).unwrap();
    fs::create_dir_all(root.path().join("tests")).unwrap();
    // An unauthored network is Harbor-default public; default these fixtures to no-network.
    let network = if environment.contains("network") {
        ""
    } else {
        "network = \"no-network\"\n"
    };
    let manifest = format!(
        "schema_version = \"1.0\"\nartifacts = [\"/work/result.txt\"]\n[environment]\nworkdir = \"/work\"\n{network}{environment}\n[agent]\ntimeout_sec = 3.0\n{agent}\n[verifier]\ntimeout_sec = 3.0\nenvironment_mode = \"{mode}\"\n{hooks}"
    );
    for (path, content) in [
        ("task.toml", manifest.as_str()),
        ("instruction.md", "Solve the task."),
        ("environment/Dockerfile", "FROM scratch\n"),
        ("tests/test.sh", "exit 1\n"),
    ] {
        fs::write(root.path().join(path), content).unwrap();
    }
    let imported =
        crate::source::import::HarborImporter::new(&crate::source::import::NativeSourceAcquirer)
            .import(
                &crate::source::import::HarborSource::local(root.path().to_string_lossy()).unwrap(),
            )
            .unwrap();
    EgressTaskFixture::new(imported)
}

fn recipe() -> HarborSandboxRecipe {
    HarborSandboxRecipe::for_standard_task(IMAGE, None).unwrap()
}

fn verifier_readiness_environment(
    command: Option<&str>,
) -> crate::model::wire::plan::EnvironmentPlan {
    use crate::source::import::{HarborImporter, HarborSource, NativeSourceAcquirer};

    let root = tempfile::tempdir().unwrap();
    fs::create_dir(root.path().join("environment")).unwrap();
    fs::create_dir(root.path().join("tests")).unwrap();
    let healthcheck = command.map_or_else(String::new, |command| {
        format!(
            "[environment.healthcheck]\ncommand = [\"{command}\"]\ntimeout_sec = 2\nretries = 1\n"
        )
    });
    for (path, contents) in [
        (
            "task.toml",
            format!(
                "schema_version = \"1.0\"\n[environment]\nworkdir = \"/tmp\"\nnetwork = \"no-network\"\n{healthcheck}[verifier]\nenvironment_mode = \"separate\"\n"
            ),
        ),
        ("instruction.md", "Agent-only instruction.\n".to_owned()),
        ("environment/Dockerfile", "FROM alpine:3.20\n".to_owned()),
        ("tests/test.sh", "exit 0\n".to_owned()),
    ] {
        fs::write(root.path().join(path), contents).unwrap();
    }
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(root.path().to_string_lossy()).unwrap())
        .unwrap();
    imported
        .package
        .execution_plan()
        .verifier()
        .environment()
        .clone()
}

#[test]
fn verifier_readiness_creation_stages_authority_without_agent_instructions() {
    for command in [None, Some("true")] {
        for target in [None, Some("/work")] {
            let environment = verifier_readiness_environment(command);
            let runtime = Runtime::default();
            let workspace = tempfile::tempdir().unwrap();
            create_planned_container(
                &runtime,
                "verifier-default",
                IMAGE,
                ContainerWorkspace::at_workdir(workspace.path(), target),
                &environment,
                "none",
                None,
                Some(Duration::from_secs(10)),
            )
            .unwrap();
            let creates = runtime.creates.borrow();
            let arguments = &creates[0].1;
            let has_authority = arguments.windows(2).any(|pair| {
                pair[0] == "--mount"
                    && pair[1].ends_with(&format!(
                        "target={},readonly",
                        crate::docker::command_timeout::AUTHORITY_TARGET
                    ))
            });
            let expected =
                command.is_some() && crate::docker::command_timeout::command_authority_available();
            assert_eq!(has_authority, expected);
            assert_eq!(
                arguments.contains(&"--tmpfs".to_owned()),
                expected && target.is_some()
            );
            assert!(
                !arguments
                    .iter()
                    .any(|argument| argument.starts_with("AIPERF_EVAL_INSTRUCTION="))
            );
        }
    }
}

#[test]
fn workdir_preparation_admits_absent_targets_before_nonroot_execution() {
    let bound = bound_task_with_agent("separate", "", "", "user = \"bench\"");
    let plan = bound.execution_plan();
    let target = "/absent; touch /escape";
    let budget = Some(Duration::from_secs(2));
    let runtime = Runtime {
        missing_workdir: Some(target),
        ..Runtime::default()
    };
    let arguments = prepare_workdir_arguments(target, "bench");
    let impossible =
        DockerExecRequest::new("task", arguments, Default::default(), Default::default())
            .with_phase(
                EvalExecutionPhase::Agent,
                Some("root"),
                Some(target),
                "none",
                budget,
            );
    assert!(matches!(
        runtime.exec(&impossible),
        Err(EvalExecutionError::ProcessFailure(_))
    ));
    assert!(!runtime.workdir_created.get());
    let prepare = prepare_workdir_with_deadline;
    prepare(
        &runtime,
        "task",
        plan.environment(),
        plan.agent(),
        EvalExecutionPhase::Agent,
        Some(target),
        "none",
        budget,
    )
    .unwrap();
    assert!(runtime.workdir_created.get());
    runtime
        .exec(
            &DockerExecRequest::new(
                "task",
                vec!["true".to_owned()],
                Default::default(),
                Default::default(),
            )
            .with_phase(
                EvalExecutionPhase::Agent,
                Some("bench"),
                Some(target),
                "none",
                budget,
            ),
        )
        .unwrap();
}

fn collect_step(
    runtime: &Runtime,
    bound: &EgressTaskFixture,
) -> Result<Vec<(String, ArtifactDigest)>, EvalExecutionError> {
    let plan = bound.execution_plan();
    let recipe = recipe();
    let source = tempfile::tempdir().unwrap();
    let mut containers = Vec::new();
    let mut session = DockerStepSession {
        clock: Rc::new(SimClock::new()),
        runtime,
        recipe: &recipe,
        source_root: source.path(),
        environment: plan.environment(),
        image: IMAGE,
        binding: None,
        agent_container: "task",
        secrets: &HostSecretProvider,
        containers: &mut containers,
        artifact_collection: None,
    };
    session.collect_artifacts(&plan.steps()[0])
}

const ALLOWLIST: &str = "network = \"allowlist\"\nallowed_hosts = [\"example.com\"]";
const HOOK: &str = "[[verifier.collect]]\ncommand = [\"git\", \"diff\"]\ntimeout_sec = 5\n";

#[test]
fn timed_out_collection_hook_is_typed_and_never_freezes() {
    let runtime = Runtime {
        time_out_hook: true,
        ..Runtime::default()
    };
    let error = collect_step(&runtime, &bound_task_with_hooks("separate", "", HOOK)).unwrap_err();
    assert!(matches!(
        error,
        EvalExecutionError::Timeout {
            phase: EvalExecutionPhase::CollectionHook,
            ..
        }
    ));
    assert_eq!(error.classified_trial_cause(), None);
    assert!(
        !runtime
            .events
            .borrow()
            .iter()
            .any(|event| event == "collect")
    );
}

#[test]
fn collection_hooks_receive_no_phase_environment_when_the_task_sets_one() {
    // The fake runtime's exec asserts that every hook request has empty public and secret maps.
    let runtime = Runtime::default();
    let bound = bound_task_with_hooks(
        "separate",
        "[environment.env]\nPUBLIC_VALUE = \"visible\"\nHOST_SECRET = \"${HOME}\"",
        HOOK,
    );
    assert!(!bound.execution_plan().environment().env().is_empty());
    collect_step(&runtime, &bound).unwrap();
    assert_eq!(runtime.events.borrow()[0], "hook::git diff");
}

#[test]
fn collection_hooks_admit_an_installed_allowlist_namespace_without_proxy_or_ca_env() {
    let runtime = Runtime {
        installed_network: Some("container:trusted-allowlist-namespace".to_owned()),
        ..Runtime::default()
    };
    let artifacts = collect_step(
        &runtime,
        &bound_task_with_hooks("separate", ALLOWLIST, HOOK),
    )
    .unwrap();
    assert_eq!(artifacts.len(), 1);
    let events = runtime.events.borrow();
    assert!(events.iter().any(|event| event.starts_with("hook:")));
    assert_eq!(events.last().unwrap(), "collect");
}

#[test]
fn collection_hooks_refuse_uninstalled_allowlist_egress_but_hookless_allowlists_collect() {
    let runtime = Runtime::default();
    let error = collect_step(
        &runtime,
        &bound_task_with_hooks("separate", ALLOWLIST, HOOK),
    )
    .unwrap_err();
    assert!(matches!(
        error,
        EvalExecutionError::UnsupportedEnforcement("collection hooks under allowlist egress")
    ));
    assert!(runtime.events.borrow().is_empty());

    let artifacts =
        collect_step(&runtime, &bound_task_with_hooks("separate", ALLOWLIST, "")).unwrap();
    assert_eq!(artifacts.len(), 1);
    assert_eq!(*runtime.events.borrow(), ["collect"]);
}
