// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Planned container creation, naming, workdir and verifier file preparation.

use super::*;
use crate::model::wire::plan::{EnvironmentPlan, PhasePlan};

pub(super) fn docker_image_name(suffix: &str, process_id: u32, run_id: u64) -> String {
    #[cfg(test)]
    if let Some(name) = l2_proof_resource_name(
        suffix,
        process_id,
        run_id,
        std::env::var("AIPERF_L2_PROOF_IMAGE_REV9").ok().as_deref(),
        true,
    ) {
        return name;
    }
    format!("aiperf-eval:{suffix}-{process_id}-{run_id}")
}

pub(super) fn docker_container_name(suffix: &str, process_id: u32, run_id: u64) -> String {
    #[cfg(test)]
    if let Some(name) = l2_proof_resource_name(
        suffix,
        process_id,
        run_id,
        std::env::var("AIPERF_L2_PROOF_IMAGE_REV9").ok().as_deref(),
        false,
    ) {
        return name;
    }
    format!("aiperf-eval-{suffix}-{process_id}-{run_id}")
}

// Full-trial proofs retain production execution while attributing exact test resources to L2.
#[cfg(test)]
pub(super) fn l2_proof_resource_name(
    suffix: &str,
    process_id: u32,
    run_id: u64,
    revision: Option<&str>,
    is_image: bool,
) -> Option<String> {
    let revision = revision.filter(|revision| !revision.is_empty())?;
    let name = format!("aiperf-l2-{suffix}-{process_id}-{run_id}");
    Some(if is_image {
        format!("{name}:local-{revision}")
    } else {
        name
    })
}

/// Workspace inputs owned by the original container create operation.
pub struct ContainerWorkspace<'a> {
    pub(super) path: &'a std::path::Path,
    pub(super) target: Option<&'a str>,
    trial_label: Option<&'a str>,
}

impl<'a> ContainerWorkspace<'a> {
    /// Bind the original workspace with an optional in-container workdir.
    pub fn at_workdir(path: &'a std::path::Path, workdir: Option<&'a str>) -> Self {
        Self {
            path,
            target: workdir,
            trial_label: None,
        }
    }

    pub(super) fn with_trial_label(mut self, trial_label: &'a str) -> Self {
        self.trial_label = Some(trial_label);
        self
    }
}

/// Create a container through the original planned workspace and authority boundary.
// All parameters are required; a builder struct would add more complexity than it removes.
#[allow(clippy::too_many_arguments)]
pub fn create_planned_container(
    runtime: &dyn DockerRuntime,
    container: &str,
    image: &str,
    workspace: ContainerWorkspace<'_>,
    environment: &EnvironmentPlan,
    network_lease: &str,
    instruction: Option<&str>,
    deadline: Option<Duration>,
) -> Result<(), EvalExecutionError> {
    let mut arguments = vec![
        "create".to_owned(),
        "--init".to_owned(),
        "--name".to_owned(),
        container.to_owned(),
        "--network".to_owned(),
        network_lease.to_owned(),
    ];
    if let Some(trial_label) = workspace.trial_label {
        arguments.extend([
            "--label".to_owned(),
            format!("aiperf.eval.trial={trial_label}"),
        ]);
    }
    if let Some(target) = workspace.target {
        super::super::command_timeout::append_workspace_bind(
            &mut arguments,
            workspace.path,
            target,
        )?;
    }
    // Fresh verifiers carry no agent instruction but still need readiness authority.
    if instruction.is_some() || environment.healthcheck().is_some() {
        super::super::command_timeout::append_authority_mounts(
            &mut arguments,
            workspace.path,
            workspace.target,
        )?;
    }
    // Each authored dimension maps to its own Docker flag
    // (Harbor defines them independently).
    if let Some(resources) = environment.resources() {
        if let Some(cpus) = resources.cpus() {
            arguments.extend(["--cpus".to_owned(), cpus.to_string()]);
        }
        if let Some(memory_mb) = resources.memory_mb() {
            arguments.extend(["--memory".to_owned(), format!("{memory_mb}m")]);
        }
    }
    if let Some(instruction) = instruction {
        arguments.extend([
            "--env".to_owned(),
            format!("AIPERF_EVAL_INSTRUCTION={instruction}"),
        ]);
    }
    arguments.push(image.to_owned());
    // Keepalive: the image's ENTRYPOINT is preserved on every path and only
    // its CMD is replaced, matching the canonical task runtime
    // (task_mechanism.rs) and Harbor's compose behavior.
    arguments.extend(["sleep".to_owned(), "infinity".to_owned()]);
    let request = match deadline {
        Some(deadline) => DockerCreateRequest::new(arguments)
            .with_network_lease(network_lease)
            .with_deadline(deadline)
            .with_creation_identity(container, EvalExecutionPhase::Verifier),
        None => DockerCreateRequest::new(arguments)
            .with_network_lease(network_lease)
            .with_creation_identity(container, EvalExecutionPhase::Agent),
    };
    match runtime.create(&request) {
        Ok(()) => Ok(()),
        Err(error)
            if request.creation_target().is_some()
                && matches!(
                    error,
                    EvalExecutionError::Timeout { .. }
                        | EvalExecutionError::TerminalUncertainty { .. }
                ) =>
        {
            let cleanup = runtime.compensate_create_timeout(
                &request,
                crate::execution::compose::project::TERMINAL_COMPOSE_CLEANUP_DEADLINE,
            );
            match cleanup {
                Ok(()) => Err(error),
                Err(cleanup_error) => Err(EvalExecutionError::ContainerTeardown {
                    container: container.to_owned(),
                    reason: format!("{error}; cleanup: {cleanup_error}"),
                }),
            }
        }
        Err(error) => Err(crate::docker::runtime::classify_invisible_bind_source(
            error,
        )),
    }
}

// All parameters are required; a builder struct would add more complexity than it removes.
#[allow(clippy::too_many_arguments)]
pub(super) fn prepare_workdir_with_deadline(
    runtime: &dyn DockerRuntime,
    container: &str,
    environment: &EnvironmentPlan,
    phase: &PhasePlan,
    execution_phase: EvalExecutionPhase,
    workdir: Option<&str>,
    network_lease: &str,
    deadline: Option<Duration>,
) -> Result<(), EvalExecutionError> {
    let Some(workdir) = workdir else {
        return Ok(());
    };
    let Some(user) = phase.user().or(environment.user()) else {
        return Ok(());
    };
    if user == "root" {
        return Ok(());
    }
    runtime.exec(
        &DockerExecRequest::new(
            container,
            prepare_workdir_arguments(workdir, user),
            Default::default(),
            Default::default(),
        )
        .with_phase(
            execution_phase,
            Some("root"),
            Some("/"),
            network_lease,
            deadline.or(phase.timeout()),
        ),
    )
}

// Harbor executes the file through bash, honoring real shebangs and interpreting ENOEXEC
// scripts (including canary-prefixed bash scripts). Minimal sh-only images retain POSIX execution.
pub fn verifier_command() -> [String; 4] {
    [
        "/bin/sh",
        "-c",
        "if command -v bash >/dev/null 2>&1; then exec bash -c \"$0\"; else exec /bin/sh \"$0\"; fi",
        "/tests/test.sh",
    ]
    .map(str::to_owned)
}

pub fn verifier_script_permissions_command() -> [String; 3] {
    ["chmod", "+x", "/tests/test.sh"].map(str::to_owned)
}

// Tests are copied into writable container storage. Prepare as root without phase secrets,
// then execute as the configured verifier user; failures must not masquerade as task scores.
pub(super) fn prepare_verifier_script_with_deadline(
    runtime: &dyn DockerRuntime,
    container: &str,
    network_lease: &str,
    deadline: Option<Duration>,
) -> Result<(), EvalExecutionError> {
    runtime.exec(
        &DockerExecRequest::new(
            container,
            verifier_script_permissions_command(),
            Default::default(),
            Default::default(),
        )
        .with_phase(
            EvalExecutionPhase::Verifier,
            Some("root"),
            None,
            network_lease,
            deadline,
        ),
    )
}

pub(super) fn prepare_verifier_files_with_deadline(
    runtime: &dyn DockerRuntime,
    container: &str,
    network_lease: &str,
    deadline: Option<Duration>,
) -> Result<(), EvalExecutionError> {
    runtime.exec(
        &DockerExecRequest::new(
            container,
            [
                "/bin/sh".to_owned(),
                "-c".to_owned(),
                "rm -rf /tests /logs/verifier && mkdir -p /logs/verifier && chmod 0777 /logs/verifier"
                    .to_owned(),
            ],
            Default::default(),
            Default::default(),
        )
        .with_phase(
            EvalExecutionPhase::Verifier,
            Some("root"),
            None,
            network_lease,
            deadline,
        ),
    )
}

pub(super) fn clear_verifier_files(
    runtime: &dyn DockerRuntime,
    container: &str,
    network_lease: &str,
    deadline: Duration,
) -> Result<(), EvalExecutionError> {
    runtime.exec(
        &DockerExecRequest::new(
            container,
            [
                "/bin/sh".to_owned(),
                "-c".to_owned(),
                "rm -rf /tests /logs/verifier".to_owned(),
            ],
            Default::default(),
            Default::default(),
        )
        .with_phase(
            EvalExecutionPhase::Verifier,
            Some("root"),
            None,
            network_lease,
            Some(deadline),
        ),
    )
}

pub(super) fn verifier_cleanup_deadline(deadline: &Option<Deadline>) -> Duration {
    deadline
        .as_ref()
        .and_then(|deadline| deadline.remaining().ok())
        .unwrap_or(crate::execution::compose::project::TERMINAL_COMPOSE_CLEANUP_DEADLINE)
}

pub(super) fn transfer_verifier_artifacts(
    runtime: &dyn DockerRuntime,
    container: &str,
    source: &std::path::Path,
    workdir: Option<&str>,
    network_lease: &str,
    deadline: Option<&Deadline>,
) -> Result<(), EvalExecutionError> {
    let target = match workdir {
        Some(workdir) => workdir.to_owned(),
        None => match deadline.map(Deadline::remaining).transpose()? {
            Some(remaining) => runtime.container_workdir_bounded(container, remaining)?,
            None => runtime.container_workdir(container)?,
        },
    };
    if !target.starts_with('/') {
        return Err(EvalExecutionError::InvalidWorkspace(format!(
            "container workdir must be absolute: {target}"
        )));
    }
    runtime.exec(
        &DockerExecRequest::new(
            container,
            ["mkdir".to_owned(), "-p".to_owned(), target.clone()],
            Default::default(),
            Default::default(),
        )
        .with_phase(
            EvalExecutionPhase::Verifier,
            Some("root"),
            None,
            network_lease,
            deadline.map(Deadline::remaining).transpose()?,
        ),
    )?;
    let request = DockerCopyRequest::new([
        "cp".to_owned(),
        format!("{}/.", source.display()),
        format!("{container}:{target}"),
    ])
    .with_task_target(container);
    let request = match deadline.map(Deadline::remaining).transpose()? {
        Some(deadline) => request.with_deadline(deadline),
        None => request,
    };
    runtime.copy(&request)
}

pub fn validated_verifier_exit_status(status: i32) -> Result<i32, EvalExecutionError> {
    if (0..=255).contains(&status) {
        Ok(status)
    } else {
        Err(EvalExecutionError::ClassifiedTrial(
            ClassifiedTrialFailure::new(
                CauseCode::VerifierFailed,
                "Docker verifier did not report a valid task exit status",
            ),
        ))
    }
}

/// The ordinary Harbor route's task create over a daemon that does
/// not share this process's TMPDIR (the dev-host canary's containerized
/// client). Both binds must fail the create closed rather than let the daemon
/// silently auto-create an empty workspace on its own host, and the failure
/// names the material-root remedy.
#[cfg(all(test, unix))]
#[expect(
    clippy::expect_used,
    reason = "panic-lint ratchet: test code under cfg(all(test, ...)), which clippy does not treat as test code"
)]
mod daemon_visibility_tests {
    use super::*;
    use crate::docker::daemon_view::SeparateFilesystemDaemon;
    use crate::source::import::{HarborImporter, HarborSource, NativeSourceAcquirer};

    fn environment_fixture() -> (tempfile::TempDir, crate::source::import::ImportedTask) {
        let temporary = tempfile::tempdir().expect("create task fixture");
        let task_root = temporary.path().join("task");
        fs::create_dir_all(task_root.join("environment")).expect("environment directory");
        fs::create_dir_all(task_root.join("tests")).expect("tests directory");
        fs::write(task_root.join("environment/Dockerfile"), "FROM scratch\n").expect("Dockerfile");
        fs::write(task_root.join("instruction.md"), "Do work.\n").expect("instruction");
        fs::write(task_root.join("tests/test.sh"), "exit 0\n").expect("verifier");
        fs::write(
            task_root.join("task.toml"),
            "schema_version = \"1.0\"\n\n[task]\nname = \"example/daemon-view\"\n\n\
             [environment]\nworkdir = \"/work\"\nnetwork = \"no-network\"\n",
        )
        .expect("task manifest");
        let imported = HarborImporter::new(&NativeSourceAcquirer)
            .import(&HarborSource::local(task_root.to_string_lossy()).expect("local source"))
            .expect("import task fixture");
        (temporary, imported)
    }

    fn create_task(
        daemon: &SeparateFilesystemDaemon,
        trial_dir: &Path,
        environment: &EnvironmentPlan,
    ) -> Result<(), EvalExecutionError> {
        prepare_writable_workspace(trial_dir)?;
        let work = writable_workspace_root(trial_dir);
        create_planned_container(
            daemon,
            "aiperf-daemon-view",
            "sha256:proof",
            ContainerWorkspace::at_workdir(&work, Some("/work")),
            environment,
            "none",
            Some("Do work."),
            None,
        )
    }

    #[test]
    fn invisible_workspace_fails_closed_and_names_the_material_root() {
        let (_task, imported) = environment_fixture();
        let environment = imported.package.execution_plan().environment();
        let shared = tempfile::tempdir().expect("daemon-visible material root");
        let daemon = SeparateFilesystemDaemon::sharing(shared.path());
        // The trial directory in this process's TMPDIR, outside the shared root.
        let local = tempfile::tempdir().expect("process-local trial directory");
        let error = create_task(&daemon, local.path(), environment).expect_err("invisible");
        assert!(
            matches!(
                &error,
                EvalExecutionError::Materialization(reason)
                    if reason.contains(crate::docker::runtime::MATERIAL_ROOT_ENV)
                        && reason.contains("bind source path does not exist")
            ),
            "{error}"
        );
        assert!(
            daemon.auto_created.borrow().is_empty(),
            "a hidden workspace must never be silently auto-created on the daemon host"
        );
        assert!(daemon.accepted.borrow().is_empty());
    }

    #[test]
    fn workspace_under_the_material_root_is_admitted_without_auto_creation() {
        let (_task, imported) = environment_fixture();
        let environment = imported.package.execution_plan().environment();
        let shared = tempfile::tempdir().expect("daemon-visible material root");
        // The material root is validated private (owner-only), as an operator's must be.
        fs::set_permissions(shared.path(), fs::Permissions::from_mode(0o700))
            .expect("private material root");
        let daemon = SeparateFilesystemDaemon::sharing(shared.path());
        let trial = crate::docker::runtime::trial_tempdir_in(Some(shared.path()), ".tmp")
            .expect("trial directory under the material root");
        create_task(&daemon, trial.path(), environment).expect("visible workspace admitted");
        assert!(daemon.auto_created.borrow().is_empty());
        let accepted = daemon.accepted.borrow();
        let [arguments] = accepted.as_slice() else {
            panic!("exactly one create expected");
        };
        assert!(!arguments.iter().any(|argument| argument == "--volume"));
        let work = fs::canonicalize(writable_workspace_root(trial.path())).expect("work");
        assert!(arguments.windows(2).any(|pair| {
            pair[0] == "--mount"
                && pair[1] == format!("type=bind,source={},target=/work", work.display())
        }));
    }
}
