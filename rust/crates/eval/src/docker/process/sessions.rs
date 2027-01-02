// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Docker and Compose step sessions plus verifier transaction orchestration.

use super::*;
use crate::docker::networks::{installed_task_network, network_lease};
use crate::model::wire::plan::{ArtifactSpec, EnvironmentPlan};

pub(super) struct PreparedComposeLease<'a> {
    /// Original-venue, post-start Compose image observation. It grants no image
    /// import, Fresh admission, or startup authority.
    pub(super) _image_inventory:
        crate::execution::contracts::compose_images::inventory::ComposeImageInputInventory,
    pub(super) _materialized: crate::source::import::MaterializedSource,
    pub(super) _workspace: TempDir,
    pub(super) source_root: std::path::PathBuf,
    pub(super) verifier_prefix: String,
    pub(super) environment: EnvironmentPlan,
    pub(super) lease: ComposeProjectLease<'a>,
}

pub(super) struct ComposeStepSession<'a> {
    pub(super) clock: Rc<dyn Clock>,
    pub(super) runtime: &'a dyn DockerRuntime,
    pub(super) recipe: &'a HarborSandboxRecipe,
    pub(super) source_root: std::path::PathBuf,
    pub(super) verifier_prefix: String,
    pub(super) environment: &'a EnvironmentPlan,
    pub(super) lease: &'a mut dyn TaskEnvironmentLease,
    pub(super) secrets: &'a dyn SecretProvider,
    pub(super) artifact_collection: Option<TempDir>,
}

pub(super) struct ComposeStepSessionParams<'a> {
    pub(super) clock: Rc<dyn Clock>,
    pub(super) runtime: &'a dyn DockerRuntime,
    pub(super) recipe: &'a HarborSandboxRecipe,
    pub(super) source_root: std::path::PathBuf,
    pub(super) verifier_prefix: String,
    pub(super) environment: &'a EnvironmentPlan,
    pub(super) lease: &'a mut dyn TaskEnvironmentLease,
    pub(super) secrets: &'a dyn SecretProvider,
}

impl<'a> ComposeStepSession<'a> {
    pub(super) fn new(params: ComposeStepSessionParams<'a>) -> Self {
        Self {
            clock: params.clock,
            runtime: params.runtime,
            recipe: params.recipe,
            source_root: params.source_root,
            verifier_prefix: params.verifier_prefix,
            environment: params.environment,
            lease: params.lease,
            secrets: params.secrets,
            artifact_collection: None,
        }
    }

    pub(super) fn collect_artifacts_with_deadline(
        &mut self,
        step: &BenchmarkStepPlan,
        deadline: Deadline,
    ) -> Result<Vec<(String, ArtifactDigest)>, EvalExecutionError> {
        self.artifact_collection = None;
        let collection = tempfile::tempdir()
            .map_err(|error| EvalExecutionError::ArtifactCollection(error.to_string()))?;
        let has_terminal_evidence = !step.collect_hooks().is_empty()
            || step
                .artifacts()
                .iter()
                .any(|artifact| artifact.service() != "main");
        let artifacts = if has_terminal_evidence {
            collect_service_evidence(
                self.lease,
                step.collect_hooks(),
                step.artifacts(),
                collection.path(),
                deadline,
            )?
        } else {
            collect_service_artifacts(self.lease, step.artifacts(), collection.path(), deadline)?
        };
        self.artifact_collection = Some(collection);
        Ok(artifacts)
    }

    pub(super) fn run_separate_verifier(
        &mut self,
        step: &BenchmarkStepPlan,
        artifacts: &[(String, ArtifactDigest)],
        deadline: Option<Deadline>,
    ) -> Result<RewardDocument, EvalExecutionError> {
        let verifier = step.verifier();
        let remaining =
            |deadline: &Option<Deadline>| deadline.as_ref().map(Deadline::remaining).transpose();
        let is_captured = self.environment.network().allowed_hosts().is_some();
        let workspace = if is_captured {
            crate::docker::runtime::trial_tempdir("aiperf-capture-verifier-")?
        } else {
            tempfile::tempdir()
                .map_err(|error| EvalExecutionError::Materialization(error.to_string()))?
        };
        // Private 0700 trial root; only the inner `work` dir is bind-mounted.
        prepare_writable_workspace(workspace.path())?;
        let workspace_root = writable_workspace_root(workspace.path());
        let collection =
            self.artifact_collection
                .as_ref()
                .ok_or(EvalExecutionError::InvalidRecipe(
                    "Compose artifact collection",
                ))?;
        if let Some(deadline) = deadline.as_ref() {
            transfer_artifacts_bounded(collection.path(), &workspace_root, artifacts, deadline)?;
        } else {
            super::super::transfer_artifacts(collection.path(), &workspace_root, artifacts)?;
        }
        let image = self.lease.main_image_id()?.to_owned();
        let name = format!("{}-verifier-{}", self.verifier_prefix, step.name());
        let verifier_network = network_lease(verifier.environment().network())?;
        let verifier_workdir = self
            .recipe
            .resolve_workdir(verifier.environment().workdir());
        if let Some(workdir) = verifier_workdir {
            validate_verifier_artifact_staging(workdir, step.artifacts())?;
        }
        self.lease.register_verifier_container(&name);
        let mut creator_failed = false;
        let outcome = (|| {
            let created = create_planned_container(
                self.runtime,
                &name,
                &image,
                ContainerWorkspace::at_workdir(&workspace_root, None).with_trial_label(&image),
                verifier.environment(),
                verifier_network,
                None,
                remaining(&deadline)?,
            );
            if let Err(error) = created {
                creator_failed = true;
                return Err(error);
            }
            let start = match remaining(&deadline)? {
                Some(deadline) => DockerStartRequest::new(&name).with_deadline(deadline),
                None => DockerStartRequest::new(&name),
            };
            if let Err(error) = self.runtime.start(&start) {
                creator_failed = true;
                return Err(error);
            }
            let effective_workdir = match verifier_workdir {
                Some(workdir) => workdir.to_owned(),
                None => match remaining(&deadline)? {
                    Some(deadline) => self.runtime.container_workdir_bounded(&name, deadline)?,
                    None => self.runtime.container_workdir(&name)?,
                },
            };
            validate_verifier_artifact_staging(&effective_workdir, step.artifacts())?;
            transfer_verifier_artifacts(
                self.runtime,
                &name,
                &workspace_root,
                Some(&effective_workdir),
                verifier_network,
                deadline.as_ref(),
            )?;
            prepare_workdir_with_deadline(
                self.runtime,
                &name,
                verifier.environment(),
                verifier.phase(),
                EvalExecutionPhase::Verifier,
                verifier_workdir,
                verifier_network,
                remaining(&deadline)?,
            )?;
            if let Some(healthcheck) = verifier.environment().healthcheck() {
                run_healthcheck_with_deadline(
                    self.clock.clone(),
                    self.runtime,
                    &name,
                    verifier.environment(),
                    verifier_workdir,
                    healthcheck,
                    verifier_network,
                    self.secrets,
                    deadline.as_ref(),
                )?;
            }
            prepare_verifier_state(
                self.runtime,
                &name,
                verifier_network,
                remaining(&deadline)?,
                verifier.environment().image_source.bundles_tests(),
            )?;
            if !verifier.environment().image_source.bundles_tests() {
                self.runtime.install_verifier_tests(
                    &name,
                    &self.source_root.join(step.verifier_test_root()),
                    remaining(&deadline)?,
                )?;
            }
            prepare_verifier_script_with_deadline(
                self.runtime,
                &name,
                verifier_network,
                remaining(&deadline)?,
            )?;
            let (exit_status, captured_output) = if is_captured {
                let output = execute_planned_phase_captured_with_deadline(
                    self.runtime,
                    &name,
                    EvalExecutionPhase::Verifier,
                    &verifier_command(),
                    verifier.environment(),
                    verifier.phase(),
                    verifier_workdir,
                    self.secrets,
                    remaining(&deadline)?,
                )?;
                (output.exit_code(), Some(output))
            } else {
                let exit_status = execute_planned_phase_with_deadline(
                    self.runtime,
                    &name,
                    EvalExecutionPhase::Verifier,
                    &verifier_command(),
                    verifier.environment(),
                    verifier.phase(),
                    verifier_workdir,
                    self.secrets,
                    remaining(&deadline)?,
                )?;
                (exit_status, None)
            };
            let reward_workspace = tempfile::tempdir()
                .map_err(|error| EvalExecutionError::Materialization(error.to_string()))?;
            read_reward_with_runtime(
                self.runtime,
                &name,
                &reward_workspace,
                deadline.as_ref(),
                exit_status,
            )
            .map_err(|error| {
                annotate_verifier_reward_failure_with_output(error, captured_output.as_ref())
            })
        })();
        let cleanup = self.runtime.remove(
            &DockerRemoveRequest::new(["rm", "--force", "--volumes", &name])
                .with_deadline(verifier_cleanup_deadline(&deadline)),
        );
        // A removed name cannot prove a failed daemon-side creator is finished.
        // Public/uncaptured behavior is unchanged; captured registrations stay
        // pending and the staging owner survives a failed create/start request.
        if cleanup.is_ok() && !(is_captured && creator_failed) {
            self.lease.confirm_verifier_container_absent(&name);
        }
        let outcome = if is_captured && creator_failed {
            let _ = workspace.keep();
            outcome.map_err(|source| EvalExecutionError::PostTrialCleanupUncertain {
                source: Box::new(source),
            })
        } else {
            outcome
        };
        combine_primary_and_cleanup(outcome, cleanup, name)
    }

    fn run_shared_verifier(
        &mut self,
        step: &BenchmarkStepPlan,
    ) -> Result<RewardDocument, EvalExecutionError> {
        let verifier = step.verifier();
        let main = self.lease.main_service().clone();
        let deadline = verifier.phase().timeout().map(|timeout| {
            Deadline::from_phase_timeout(self.clock.clone(), EvalExecutionPhase::Verifier, timeout)
        });
        let remaining =
            |deadline: &Option<Deadline>| deadline.as_ref().map(Deadline::remaining).transpose();
        self.lease.exec(ServiceExecRequest {
            service: &main,
            arguments: &[
                "/bin/sh".to_owned(),
                "-c".to_owned(),
                "rm -rf /tests /logs/verifier && mkdir -p /logs/verifier && chmod 0777 /logs/verifier"
                    .to_owned(),
            ],
            public_environment: Default::default(),
            secret_environment: Default::default(),
            phase: EvalExecutionPhase::Verifier,
            user: Some("root"),
            workdir: None,
            deadline: remaining(&deadline)?,
        })?;
        let source = format!(
            "{}/.",
            self.source_root.join(step.verifier_test_root()).display()
        );
        if let Some(copy_deadline) = remaining(&deadline)? {
            self.lease
                .copy_into_bounded(&main, &source, "/tests", copy_deadline)?;
        } else {
            self.lease.copy_into(&main, &source, "/tests")?;
        }
        let resolved =
            resolve_phase_environment(verifier.environment(), verifier.phase(), self.secrets)?;
        let verifier_workdir = self
            .recipe
            .resolve_workdir(verifier.environment().workdir());
        prepare_lease_workdir_for_user(
            self.lease,
            &main,
            verifier.phase().user().or(verifier.environment().user()),
            EvalExecutionPhase::Verifier,
            verifier_workdir,
            remaining(&deadline)?,
        )?;
        self.lease.exec(ServiceExecRequest {
            service: &main,
            arguments: &verifier_script_permissions_command(),
            public_environment: Default::default(),
            secret_environment: Default::default(),
            phase: EvalExecutionPhase::Verifier,
            user: Some("root"),
            workdir: None,
            deadline: remaining(&deadline)?,
        })?;
        let exit_status = self
            .lease
            .exec_verifier(ServiceExecRequest {
                service: &main,
                arguments: &verifier_command(),
                public_environment: resolved.public().clone(),
                secret_environment: resolved.secrets().clone(),
                phase: EvalExecutionPhase::Verifier,
                user: verifier.phase().user().or(verifier.environment().user()),
                workdir: verifier_workdir,
                deadline: remaining(&deadline)?,
            })
            .and_then(validated_verifier_exit_status)?;
        read_reward_from_lease(self.lease, &main, deadline.as_ref(), exit_status)
    }
}

impl BenchmarkStepSession for ComposeStepSession<'_> {
    /// Pinned Harbor `_prepare_step` on the Compose lease: upload the step's
    /// authored `workdir/` overlay, run its `setup.sh`, then its readiness
    /// healthcheck, all before the step's agent phase.
    fn prepare_step(&mut self, step: &BenchmarkStepPlan) -> Result<(), EvalExecutionError> {
        let workdir = self.recipe.resolve_workdir(self.environment.workdir());
        let main = self.lease.main_service().clone();
        let step_workdir = self
            .source_root
            .join("steps")
            .join(step.name())
            .join("workdir");
        if step_workdir.is_dir() {
            let Some(target) = workdir else {
                return Err(EvalExecutionError::InvalidWorkspace(
                    "a step workdir overlay requires an authored environment workdir".to_owned(),
                ));
            };
            let source = format!("{}/.", step_workdir.display());
            self.lease.copy_into(&main, &source, target)?;
            prepare_lease_workdir_for_user(
                self.lease,
                &main,
                step.agent().user().or(self.environment.user()),
                EvalExecutionPhase::Agent,
                workdir,
                None,
            )?;
            if step_workdir.join("setup.sh").is_file() {
                let script = format!("{}/setup.sh", target.trim_end_matches('/'));
                self.lease
                    .exec(ServiceExecRequest {
                        service: &main,
                        arguments: &["bash".to_owned(), script],
                        public_environment: Default::default(),
                        secret_environment: Default::default(),
                        phase: EvalExecutionPhase::Agent,
                        user: step.agent().user().or(self.environment.user()),
                        workdir,
                        deadline: None,
                    })
                    .map_err(|error| {
                        EvalExecutionError::ProcessFailure(format!(
                            "step '{}' setup.sh failed: {error}",
                            step.name()
                        ))
                    })?;
            }
        }
        if let Some(healthcheck) = step.healthcheck() {
            // See the Docker session: the step's agent user owns the probe.
            let mut step_environment = self.environment.clone();
            step_environment.user = step
                .agent()
                .user()
                .map(str::to_owned)
                .or_else(|| self.environment.user().map(str::to_owned));
            let deadline = Deadline::from_timeout(self.clock.clone(), step.collection_timeout());
            run_lease_healthcheck(
                self.clock.clone(),
                self.lease,
                &step_environment,
                healthcheck,
                &deadline,
                self.secrets,
            )?;
        }
        Ok(())
    }

    fn run_agent(
        &mut self,
        step: &BenchmarkStepPlan,
        command: &[String],
    ) -> Result<(), EvalExecutionError> {
        if command.is_empty() || command.iter().any(|part| part.trim().is_empty()) {
            return Err(EvalExecutionError::InvalidCommand);
        }
        let resolved = resolve_phase_environment(self.environment, step.agent(), self.secrets)?;
        let mut public_environment = resolved.public().clone();
        let mut secret_environment = resolved.secrets().clone();
        public_environment.insert(
            "AIPERF_EVAL_INSTRUCTION".to_owned(),
            step.instruction().to_owned(),
        );
        secret_environment.remove("AIPERF_EVAL_INSTRUCTION");
        let workdir = self.recipe.resolve_workdir(self.environment.workdir());
        let main = self.lease.main_service().clone();
        let deadline = step.agent().timeout().map(|timeout| {
            Deadline::from_phase_timeout(self.clock.clone(), EvalExecutionPhase::Agent, timeout)
        });
        let remaining =
            |deadline: &Option<Deadline>| deadline.as_ref().map(Deadline::remaining).transpose();
        prepare_lease_workdir_for_user(
            self.lease,
            &main,
            step.agent().user().or(self.environment.user()),
            EvalExecutionPhase::Agent,
            workdir,
            remaining(&deadline)?,
        )?;
        self.lease.exec(ServiceExecRequest {
            service: &main,
            arguments: command,
            public_environment,
            secret_environment,
            phase: EvalExecutionPhase::Agent,
            user: step.agent().user().or(self.environment.user()),
            workdir,
            deadline: remaining(&deadline)?,
        })
    }

    fn collect_artifacts(
        &mut self,
        step: &BenchmarkStepPlan,
    ) -> Result<Vec<(String, ArtifactDigest)>, EvalExecutionError> {
        let deadline = Deadline::from_timeout(self.clock.clone(), step.collection_timeout());
        self.collect_artifacts_with_deadline(step, deadline)
    }

    fn run_verifier(
        &mut self,
        step: &BenchmarkStepPlan,
        artifacts: &[(String, ArtifactDigest)],
    ) -> Result<RewardDocument, EvalExecutionError> {
        if step.verifier().mode() == VerifierMode::Shared {
            let result = self.run_shared_verifier(step);
            self.artifact_collection = None;
            return result;
        }
        let deadline = step.verifier().phase().timeout().map(|timeout| {
            Deadline::from_phase_timeout(self.clock.clone(), EvalExecutionPhase::Verifier, timeout)
        });
        let has_non_main_evidence = step
            .artifacts()
            .iter()
            .any(|artifact| artifact.service() != "main")
            || step
                .collect_hooks()
                .iter()
                .any(|hook| hook.service().as_str() != "main");
        if has_non_main_evidence {
            let cleanup_timeout = deadline
                .as_ref()
                .map(Deadline::remaining)
                .transpose()?
                .unwrap_or(crate::execution::compose::project::TERMINAL_COMPOSE_CLEANUP_DEADLINE);
            self.lease
                .teardown_after_terminal_failure(cleanup_timeout)?;
        }
        let result = self.run_separate_verifier(step, artifacts, deadline);
        self.artifact_collection = None;
        result
    }
}

/// Uploads the authored `steps/<name>/workdir/` tree into the container's
/// environment workdir (Harbor `_upload_step_workdir`: contents merge into the
/// resolved workdir, created as root when absent).
pub(super) fn upload_step_workdir(
    runtime: &dyn DockerRuntime,
    container: &str,
    source: &std::path::Path,
    workdir: Option<&str>,
    network_lease: &str,
) -> Result<(), EvalExecutionError> {
    let target = match workdir {
        Some(workdir) => workdir.to_owned(),
        None => runtime.container_workdir(container)?,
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
            EvalExecutionPhase::Agent,
            Some("root"),
            None,
            network_lease,
            None,
        ),
    )?;
    runtime.copy(
        &DockerCopyRequest::new([
            "cp".to_owned(),
            format!("{}/.", source.display()),
            format!("{container}:{target}"),
        ])
        .with_task_target(container),
    )
}

pub(super) fn bound_image_for_create<'a>(
    runtime: &dyn DockerRuntime,
    binding: &'a DockerUnverifiedNativeBinding,
    deadline: Option<Duration>,
) -> Result<&'a str, EvalExecutionError> {
    binding.image_id_for_create(runtime, deadline.unwrap_or(Duration::from_secs(30)))
}

pub(super) fn verify_bound_started(
    runtime: &dyn DockerRuntime,
    binding: &DockerUnverifiedNativeBinding,
    container: &str,
    deadline: Option<Duration>,
) -> Result<(), EvalExecutionError> {
    binding.verify_started(
        runtime,
        container,
        deadline.unwrap_or(Duration::from_secs(30)),
    )
}

pub(super) struct DockerStepSession<'a> {
    pub(super) clock: Rc<dyn Clock>,
    pub(super) runtime: &'a dyn DockerRuntime,
    pub(super) recipe: &'a HarborSandboxRecipe,
    pub(super) source_root: &'a std::path::Path,
    pub(super) environment: &'a EnvironmentPlan,
    pub(super) image: &'a str,
    pub(super) binding: Option<&'a DockerUnverifiedNativeBinding>,
    pub(super) agent_container: &'a str,
    pub(super) secrets: &'a dyn SecretProvider,
    pub(super) containers: &'a mut Vec<String>,
    pub(super) artifact_collection: Option<TempDir>,
}

#[derive(Debug)]
pub(super) struct DockerVerifierExecution {
    pub(super) reward: RewardDocument,
    #[cfg(test)]
    pub(super) output: Option<DockerExecOutput>,
}

/// What a verifier transaction keeps of the verifier's own output streams.
/// Strict output capture is exercised by provider-level regression tests.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum VerifierOutputMode {
    /// Discards both streams.
    Discard,
    /// Strictly captures both streams for provider diagnostic assertions.
    #[cfg(test)]
    Captured,
}
impl DockerStepSession<'_> {
    fn run_collect_hooks(
        &self,
        step: &BenchmarkStepPlan,
        deadline: &Deadline,
        preserve_fatal_hook_errors: bool,
    ) -> Result<(), EvalExecutionError> {
        let network = match step.collect_hooks() {
            [] => String::new(),
            _ => installed_task_network(self.runtime, self.agent_container, step.agent().network())
                .map_err(|_| {
                    EvalExecutionError::UnsupportedEnforcement(
                        "collection hooks under allowlist egress",
                    )
                })?,
        };
        for hook in step.collect_hooks() {
            let timeout = hook.timeout().min(deadline.remaining()?);
            self.runtime
                .exec(
                    &DockerExecRequest::new(
                        self.agent_container,
                        hook.command().iter().cloned(),
                        BTreeMap::new(),
                        BTreeMap::new(),
                    )
                    .with_phase(
                        EvalExecutionPhase::CollectionHook,
                        hook.user(),
                        None,
                        network.as_str(),
                        Some(timeout),
                    ),
                )
                .map_err(|error| match error {
                    error
                        if preserve_fatal_hook_errors
                            && !matches!(
                                &error,
                                EvalExecutionError::ProcessFailure(_)
                                    | EvalExecutionError::ProcessSpawn(_)
                                    | EvalExecutionError::BoundedOutputTooLarge
                                    | EvalExecutionError::Timeout {
                                        phase: EvalExecutionPhase::CollectionHook,
                                        ..
                                    }
                            ) =>
                    {
                        error
                    }
                    EvalExecutionError::Timeout { timeout, .. } => EvalExecutionError::Timeout {
                        phase: EvalExecutionPhase::CollectionHook,
                        timeout,
                    },
                    error => EvalExecutionError::CollectionHook {
                        service: hook.service().as_str().to_owned(),
                        reason: error.to_string(),
                    },
                })?;
        }
        Ok(())
    }

    fn collect_artifacts_with_hook_boundary(
        &mut self,
        step: &BenchmarkStepPlan,
        preserve_fatal_hook_errors: bool,
    ) -> Result<Vec<(String, ArtifactDigest)>, EvalExecutionError> {
        self.artifact_collection = None;
        let deadline = Deadline::from_timeout(self.clock.clone(), step.collection_timeout());
        self.run_collect_hooks(step, &deadline, preserve_fatal_hook_errors)?;
        let collection = tempfile::tempdir()
            .map_err(|error| EvalExecutionError::ArtifactCollection(error.to_string()))?;
        let artifacts = collect_artifacts_bounded(
            self.runtime,
            self.agent_container,
            step.artifacts(),
            collection.path(),
            deadline,
        )?;
        self.artifact_collection = Some(collection);
        Ok(artifacts)
    }
}

impl BenchmarkStepSession for DockerStepSession<'_> {
    /// Pinned Harbor `_prepare_step`: upload the step's
    /// authored `workdir/` overlay into the environment workdir, run its
    /// `setup.sh` when present, then run the step's readiness healthcheck.
    /// Any failure aborts the sequence before the step's agent runs.
    fn prepare_step(&mut self, step: &BenchmarkStepPlan) -> Result<(), EvalExecutionError> {
        let workdir = self.recipe.resolve_workdir(self.environment.workdir());
        let step_workdir = self
            .source_root
            .join("steps")
            .join(step.name())
            .join("workdir");
        if step_workdir.is_dir() {
            upload_step_workdir(
                self.runtime,
                self.agent_container,
                &step_workdir,
                workdir,
                network_lease(self.environment.network())?,
            )?;
            prepare_workdir_with_deadline(
                self.runtime,
                self.agent_container,
                self.environment,
                step.agent(),
                EvalExecutionPhase::Agent,
                workdir,
                network_lease(self.environment.network())?,
                None,
            )?;
            if step_workdir.join("setup.sh").is_file() {
                let target = match workdir {
                    Some(workdir) => workdir.to_owned(),
                    None => self.runtime.container_workdir(self.agent_container)?,
                };
                let script = format!("{}/setup.sh", target.trim_end_matches('/'));
                self.runtime
                    .exec(
                        &DockerExecRequest::new(
                            self.agent_container,
                            ["bash".to_owned(), script],
                            BTreeMap::new(),
                            BTreeMap::new(),
                        )
                        .with_phase(
                            EvalExecutionPhase::Agent,
                            step.agent().user().or(self.environment.user()),
                            workdir,
                            network_lease(self.environment.network())?,
                            None,
                        ),
                    )
                    .map_err(|error| {
                        EvalExecutionError::ProcessFailure(format!(
                            "step '{}' setup.sh failed: {error}",
                            step.name()
                        ))
                    })?;
            }
        }
        if let Some(healthcheck) = step.healthcheck() {
            // Pinned Harbor runs the step healthcheck under the step's agent
            // user (`with_default_user`), not the environment baseline.
            let mut step_environment = self.environment.clone();
            step_environment.user = step
                .agent()
                .user()
                .map(str::to_owned)
                .or_else(|| self.environment.user().map(str::to_owned));
            run_healthcheck(
                self.clock.clone(),
                self.runtime,
                self.agent_container,
                &step_environment,
                workdir,
                healthcheck,
                network_lease(self.environment.network())?,
                self.secrets,
            )?;
        }
        Ok(())
    }

    fn run_agent(
        &mut self,
        step: &BenchmarkStepPlan,
        command: &[String],
    ) -> Result<(), EvalExecutionError> {
        let baseline_network = network_lease(self.environment.network())?;
        let workdir = self.recipe.resolve_workdir(self.environment.workdir());
        let deadline = step.agent().timeout().map(|timeout| {
            Deadline::from_phase_timeout(self.clock.clone(), EvalExecutionPhase::Agent, timeout)
        });
        let remaining =
            |deadline: &Option<Deadline>| deadline.as_ref().map(Deadline::remaining).transpose();
        prepare_workdir_with_deadline(
            self.runtime,
            self.agent_container,
            self.environment,
            step.agent(),
            EvalExecutionPhase::Agent,
            workdir,
            baseline_network,
            remaining(&deadline)?,
        )?;
        if command.is_empty() || command.iter().any(|part| part.trim().is_empty()) {
            return Err(EvalExecutionError::InvalidCommand);
        }
        let resolved = resolve_phase_environment(self.environment, step.agent(), self.secrets)?;
        let mut public_environment = resolved.public().clone();
        let mut secret_environment = resolved.secrets().clone();
        public_environment.insert(
            "AIPERF_EVAL_INSTRUCTION".to_owned(),
            step.instruction().to_owned(),
        );
        secret_environment.remove("AIPERF_EVAL_INSTRUCTION");
        let step_network = network_lease(step.agent().network())?;
        self.runtime.exec(
            &DockerExecRequest::new(
                self.agent_container,
                command.iter().cloned(),
                public_environment,
                secret_environment,
            )
            .with_phase(
                EvalExecutionPhase::Agent,
                step.agent().user().or(self.environment.user()),
                workdir,
                step_network,
                remaining(&deadline)?,
            ),
        )
    }

    fn collect_artifacts(
        &mut self,
        step: &BenchmarkStepPlan,
    ) -> Result<Vec<(String, ArtifactDigest)>, EvalExecutionError> {
        self.collect_artifacts_with_hook_boundary(step, false)
    }

    fn run_verifier(
        &mut self,
        step: &BenchmarkStepPlan,
        artifacts: &[(String, ArtifactDigest)],
    ) -> Result<RewardDocument, EvalExecutionError> {
        run_docker_verifier(self, step, artifacts, VerifierOutputMode::Discard)
            .map(|execution| execution.reward)
    }
}

pub(super) fn run_docker_verifier(
    session: &mut DockerStepSession<'_>,
    step: &BenchmarkStepPlan,
    artifacts: &[(String, ArtifactDigest)],
    output_mode: VerifierOutputMode,
) -> Result<DockerVerifierExecution, EvalExecutionError> {
    let verifier = step.verifier();
    let deadline = verifier.phase().timeout().map(|timeout| {
        Deadline::from_phase_timeout(session.clock.clone(), EvalExecutionPhase::Verifier, timeout)
    });
    let remaining =
        |deadline: &Option<Deadline>| deadline.as_ref().map(Deadline::remaining).transpose();
    let verifier_workspace = if verifier.mode() == VerifierMode::Separate {
        let workspace = tempfile::tempdir()
            .map_err(|error| EvalExecutionError::Materialization(error.to_string()))?;
        // Private 0700 trial root; only the inner `work` dir is bind-mounted.
        prepare_writable_workspace(workspace.path())?;
        let workspace_root = writable_workspace_root(workspace.path());
        let collection =
            session
                .artifact_collection
                .as_ref()
                .ok_or(EvalExecutionError::InvalidRecipe(
                    "multi-step artifact collection",
                ))?;
        if let Some(deadline) = deadline.as_ref() {
            transfer_artifacts_bounded(collection.path(), &workspace_root, artifacts, deadline)?;
        } else {
            super::super::transfer_artifacts(collection.path(), &workspace_root, artifacts)?;
        }
        Some(workspace)
    } else {
        None
    };
    let verifier_name = if let Some(workspace) = verifier_workspace.as_ref() {
        let workspace_root = writable_workspace_root(workspace.path());
        let name = format!("{}-verifier-{}", session.agent_container, step.name());
        let verifier_workdir = session
            .recipe
            .resolve_workdir(verifier.environment().workdir());
        if let Some(workdir) = verifier_workdir {
            validate_verifier_artifact_staging(workdir, step.artifacts())?;
        }
        let binding = session
            .binding
            .ok_or(EvalExecutionError::UnsupportedEnforcement(
                "Docker image identity binding",
            ))?;
        session.containers.push(name.clone());
        let verifier_network =
            installed_task_network(session.runtime, &name, verifier.environment().network())?;
        let task_workspace =
            ContainerWorkspace::at_workdir(&workspace_root, None).with_trial_label(session.image);
        create_planned_container(
            session.runtime,
            &name,
            bound_image_for_create(session.runtime, binding, remaining(&deadline)?)?,
            task_workspace,
            verifier.environment(),
            &verifier_network,
            None,
            remaining(&deadline)?,
        )?;
        let start = match remaining(&deadline)? {
            Some(deadline) => DockerStartRequest::new(&name).with_deadline(deadline),
            None => DockerStartRequest::new(&name),
        };
        session.runtime.start(&start)?;
        verify_bound_started(session.runtime, binding, &name, remaining(&deadline)?)?;
        if !step.artifacts().is_empty() {
            let effective_verifier_workdir = match verifier_workdir {
                Some(workdir) => workdir.to_owned(),
                None => match remaining(&deadline)? {
                    Some(deadline) => session.runtime.container_workdir_bounded(&name, deadline)?,
                    None => session.runtime.container_workdir(&name)?,
                },
            };
            validate_verifier_artifact_staging(&effective_verifier_workdir, step.artifacts())?;
            transfer_verifier_artifacts(
                session.runtime,
                &name,
                &workspace_root,
                Some(&effective_verifier_workdir),
                &verifier_network,
                deadline.as_ref(),
            )?;
        }
        prepare_workdir_with_deadline(
            session.runtime,
            &name,
            verifier.environment(),
            verifier.phase(),
            EvalExecutionPhase::Verifier,
            verifier_workdir,
            &verifier_network,
            remaining(&deadline)?,
        )?;
        if let Some(healthcheck) = verifier.environment().healthcheck() {
            run_healthcheck_with_deadline(
                session.clock.clone(),
                session.runtime,
                &name,
                verifier.environment(),
                verifier_workdir,
                healthcheck,
                &verifier_network,
                session.secrets,
                deadline.as_ref(),
            )?;
        }
        name
    } else {
        session.agent_container.to_owned()
    };
    let verifier_network =
        installed_task_network(session.runtime, &verifier_name, verifier.phase().network())?;
    let verifier_workdir = session
        .recipe
        .resolve_workdir(verifier.environment().workdir());
    let prepare_shared_workdir = || {
        if verifier.mode() == VerifierMode::Shared {
            prepare_workdir_with_deadline(
                session.runtime,
                &verifier_name,
                verifier.environment(),
                verifier.phase(),
                EvalExecutionPhase::Verifier,
                verifier_workdir,
                &verifier_network,
                remaining(&deadline)?,
            )?;
        }
        Ok::<(), EvalExecutionError>(())
    };
    let outcome = (|| {
        prepare_verifier_state(
            session.runtime,
            &verifier_name,
            &verifier_network,
            remaining(&deadline)?,
            verifier.environment().image_source.bundles_tests(),
        )?;
        if !verifier.environment().image_source.bundles_tests() {
            session.runtime.install_verifier_tests(
                &verifier_name,
                &session.source_root.join(step.verifier_test_root()),
                remaining(&deadline)?,
            )?;
        }
        prepare_shared_workdir()?;
        prepare_verifier_script_with_deadline(
            session.runtime,
            &verifier_name,
            &verifier_network,
            remaining(&deadline)?,
        )?;
        let (exit_status, _output): (i32, Option<DockerExecOutput>) = match output_mode {
            #[cfg(test)]
            VerifierOutputMode::Captured => {
                let output = execute_planned_phase_captured_with_deadline(
                    session.runtime,
                    &verifier_name,
                    EvalExecutionPhase::Verifier,
                    &verifier_command(),
                    verifier.environment(),
                    verifier.phase(),
                    verifier_workdir,
                    session.secrets,
                    remaining(&deadline)?,
                )?;
                (output.exit_code(), Some(output))
            }
            VerifierOutputMode::Discard => {
                let exit_status = execute_planned_phase_with_deadline(
                    session.runtime,
                    &verifier_name,
                    EvalExecutionPhase::Verifier,
                    &verifier_command(),
                    verifier.environment(),
                    verifier.phase(),
                    verifier_workdir,
                    session.secrets,
                    remaining(&deadline)?,
                )?;
                (exit_status, None)
            }
        };
        let (reward, _, _) = read_reward_archive_evidence_with_runtime(
            session.runtime,
            &verifier_name,
            deadline.as_ref(),
            exit_status,
        )?;
        Ok(DockerVerifierExecution {
            reward,
            #[cfg(test)]
            output: _output,
        })
    })();
    let cleanup = if verifier.mode() == VerifierMode::Shared {
        clear_verifier_files(
            session.runtime,
            &verifier_name,
            &verifier_network,
            verifier_cleanup_deadline(&deadline),
        )
    } else {
        Ok(())
    };
    session.artifact_collection = None;
    combine_primary_and_cleanup(outcome, cleanup, verifier_name)
}

fn validate_verifier_artifact_staging(
    workdir: &str,
    artifacts: &[ArtifactSpec],
) -> Result<(), EvalExecutionError> {
    let collision = verifier_artifact_target_collision(workdir, artifacts)
        .map_err(EvalExecutionError::InvalidWorkspace)?;
    if let Some(target) = collision {
        return Err(EvalExecutionError::InvalidWorkspace(format!(
            "artifact destination overlaps a reserved verifier path: {target:?}"
        )));
    }
    Ok(())
}

pub(super) fn validate_shared_verifier_workdir(
    runtime: &dyn DockerRuntime,
    plan: &BenchmarkExecutionPlan,
    container: Option<&str>,
    explicit_workdir: Option<&str>,
) -> Result<(), EvalExecutionError> {
    if !plan.uses_shared_verifier() {
        return Ok(());
    }
    if let Some(workdir) = explicit_workdir {
        return validate_shared_verifier_workdir_path(workdir);
    }
    let Some(container) = container else {
        return Ok(());
    };
    let workdir = runtime.container_workdir(container)?;
    validate_shared_verifier_workdir_path(&workdir)
}

fn validate_shared_verifier_workdir_path(workdir: &str) -> Result<(), EvalExecutionError> {
    if shared_workdir_conflicts_reserved_verifier_path(workdir)
        .map_err(EvalExecutionError::InvalidWorkspace)?
    {
        return Err(EvalExecutionError::InvalidWorkspace(format!(
            "shared verifier workdir occupies a reserved verifier path: {workdir:?}"
        )));
    }
    Ok(())
}

/// The trial image tag and container name suffix: the source-digest coordinate
/// followed by an independent OS-random incarnation. Trial cleanup removes the
/// image and container by these names, so the process id and sequence the
/// callers append are never the only uniqueness across processes or hosts.
pub(super) fn docker_trial_suffix(source_digest: &str) -> Result<String, EvalExecutionError> {
    let digest = source_digest
        .chars()
        .filter(|character| character.is_ascii_alphanumeric())
        .take(32)
        .collect::<String>();
    let incarnation = aiperf_core::rng::os_entropy::hex::<16>()
        .map_err(crate::execution::contracts::execution::resource_entropy_refusal)?;
    Ok(format!("{digest}-{incarnation}"))
}

pub(super) fn docker_run_names(
    package: &HarborTaskPackage,
) -> Result<(String, String), EvalExecutionError> {
    let safe_suffix = docker_trial_suffix(package.source_digest().as_str())?;
    let run_id = NEXT_DOCKER_RUN_ID.fetch_add(1, Ordering::Relaxed);
    Ok((
        docker_image_name(&safe_suffix, std::process::id(), run_id),
        docker_container_name(&safe_suffix, std::process::id(), run_id),
    ))
}

fn prepare_verifier_state(
    runtime: &dyn DockerRuntime,
    container: &str,
    network: &str,
    deadline: Option<Duration>,
    bundled: bool,
) -> Result<(), EvalExecutionError> {
    if !bundled {
        return prepare_verifier_files_with_deadline(runtime, container, network, deadline);
    }
    runtime.exec(
        &DockerExecRequest::new(
            container,
            [
                "/bin/sh",
                "-c",
                "rm -rf /logs/verifier && mkdir -p /logs/verifier && chmod 0777 /logs/verifier",
            ],
            Default::default(),
            Default::default(),
        )
        .with_phase(
            EvalExecutionPhase::Verifier,
            Some("root"),
            None,
            network,
            deadline,
        ),
    )
}
