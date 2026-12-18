// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! The Docker process sandbox: container lifecycle for conventional task execution.

use crate::execution::contracts::adapter_supervision::AdapterLifecycleDeadlines;
use crate::execution::contracts::external_driver::PreparedExternalDriverCapability;
use crate::execution::contracts::resolved_trial::ResolvedTrial;

use super::*;
use crate::docker::networks::{build_network_lease, network_lease};

/// Executes a conventional task in a task-built Docker environment.
pub struct DockerProcessSandbox {
    clock: Rc<dyn Clock>,
}

impl std::fmt::Debug for DockerProcessSandbox {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("DockerProcessSandbox")
            .finish_non_exhaustive()
    }
}

impl Default for DockerProcessSandbox {
    fn default() -> Self {
        Self::new()
    }
}

impl DockerProcessSandbox {
    /// Creates a Docker-backed task executor.
    pub fn new() -> Self {
        Self::with_clock(RealClock::new())
    }

    /// Creates a Docker-backed task executor using the supplied execution clock.
    pub fn with_clock(clock: Rc<dyn Clock>) -> Self {
        Self { clock }
    }

    /// Preflights and mints one secret-free external Driver spawn before provisioning.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_external_driver_spawn_with_runtime(
        &self,
        runtime: &dyn DockerRuntime,
        package: &HarborTaskPackage,
        trial: &ResolvedTrial,
        plan: &BenchmarkExecutionPlan,
        prepared_driver: Option<PreparedExternalDriverCapability>,
        container: &str,
        project: ComposeProjectId,
        deadlines: AdapterLifecycleDeadlines,
    ) -> Result<ExternalDriverDockerSpawnOperation, EvalExecutionError> {
        prepare_external_driver_spawn(
            runtime,
            package,
            trial,
            plan,
            prepared_driver,
            container,
            project,
            BTreeMap::new(),
            deadlines,
        )
    }

    /// Builds the task environment, executes an external agent, and runs the plan's verifier.
    pub fn execute(
        &self,
        recipe: &HarborSandboxRecipe,
        package: &HarborTaskPackage,
        agent_command: &[String],
        verifier_mode: VerifierMode,
    ) -> Result<LocalExecutionResult, EvalExecutionError> {
        if package.execution_plan().is_multi_step() {
            return Err(EvalExecutionError::UnsupportedMultiStep);
        }
        if verifier_mode != package.execution_plan().verifier().mode() {
            return Err(EvalExecutionError::InvalidRecipe("verifier mode"));
        }
        let runtime = DockerCliRuntime {
            clock: self.clock.clone(),
            native_graph_model_secrets: None,
            cancellation: None,
            run_label: None,
        };
        self.execute_with_runtime(
            &runtime,
            recipe,
            package,
            package.execution_plan(),
            agent_command,
            &HostSecretProvider,
        )
    }

    /// Executes an explicit step layout in one persistent Docker agent environment.
    pub fn execute_multi_step(
        &self,
        recipe: &HarborSandboxRecipe,
        package: &HarborTaskPackage,
        agent_command: &[String],
    ) -> Result<MultiStepExecutionResult, EvalExecutionError> {
        if !package.execution_plan().is_multi_step() {
            return Err(EvalExecutionError::InvalidRecipe(
                "multi-step execution plan",
            ));
        }
        let runtime = DockerCliRuntime {
            clock: self.clock.clone(),
            native_graph_model_secrets: None,
            cancellation: None,
            run_label: None,
        };
        self.execute_multi_step_with_runtime(
            &runtime,
            recipe,
            package,
            package.execution_plan(),
            agent_command,
            &HostSecretProvider,
        )
    }

    /// Executes an explicit step layout through an injectable Docker provider.
    pub fn execute_multi_step_with_runtime(
        &self,
        runtime: &dyn DockerRuntime,
        recipe: &HarborSandboxRecipe,
        package: &HarborTaskPackage,
        plan: &BenchmarkExecutionPlan,
        agent_command: &[String],
        secrets: &dyn SecretProvider,
    ) -> Result<MultiStepExecutionResult, EvalExecutionError> {
        if !package.execution_plan().is_multi_step() || !plan.is_multi_step() {
            return Err(EvalExecutionError::InvalidRecipe(
                "multi-step execution plan",
            ));
        }
        if !package.is_standard_directory() {
            return Err(EvalExecutionError::Materialization(
                "Docker execution requires a standard task directory".to_owned(),
            ));
        }
        refuse_unstaged_image_assets(package)?;
        preflight_docker(runtime, plan)?;
        let _adapter_authorization =
            resolve_native_graph_adapter_authorization(runtime, package, plan)?;
        if plan.compose().is_some() {
            return self.execute_compose_multi_step_with_runtime(
                runtime,
                recipe,
                package,
                plan,
                agent_command,
                secrets,
            );
        }
        let environment = plan.environment();
        if !runtime.supports_phase_network_transitions()
            && plan.steps().iter().any(|step| {
                step.agent().network() != environment.network()
                    || step.verifier().phase().network() != step.verifier().environment().network()
            })
        {
            return Err(EvalExecutionError::UnsupportedEnforcement(
                "phase network transition",
            ));
        }
        let environment_workdir = recipe.resolve_workdir(environment.workdir());
        validate_shared_verifier_workdir(runtime, plan, None, environment_workdir)?;
        let materialized_source = package.materialize_source()?;
        let (source_root, environment_root) =
            standard_task_roots(package, materialized_source.root())?;

        let workspace = tempfile::tempdir()
            .map_err(|error| EvalExecutionError::Materialization(error.to_string()))?;
        let (image, container) = docker_run_names(package)?;
        let mut containers = vec![container.clone()];
        let outcome = (|| {
            let baseline_network = network_lease(environment.network())?;
            let build_network = build_network_lease(environment.network())?;
            let binding = if let Some(reference) = environment.image_source.reference() {
                prepare_prebuilt_task_image(runtime, reference, &package.source_digest())
            } else {
                build_bound_task_image(
                    runtime,
                    &environment_root,
                    &image,
                    build_network,
                    &package.source_digest(),
                    Some(package_build_deadline(package)),
                )
            }?;
            create_planned_container(
                runtime,
                &container,
                bound_image_for_create(runtime, &binding, None)?,
                ContainerWorkspace::at_workdir(workspace.path(), environment_workdir)
                    .with_trial_label(&image),
                environment,
                baseline_network,
                None,
                None,
            )?;
            runtime.start(&DockerStartRequest::new(&container))?;
            verify_bound_started(runtime, &binding, &container, None)?;
            validate_shared_verifier_workdir(runtime, plan, Some(&container), environment_workdir)?;
            if let Some(healthcheck) = environment.healthcheck() {
                run_healthcheck(
                    self.clock.clone(),
                    runtime,
                    &container,
                    environment,
                    environment_workdir,
                    healthcheck,
                    baseline_network,
                    secrets,
                )?;
            }

            let mut session = DockerStepSession {
                clock: self.clock.clone(),
                runtime,
                recipe,
                source_root,
                environment,
                image: &image,
                binding: Some(&binding),
                agent_container: &container,
                secrets,
                containers: &mut containers,
                artifact_collection: None,
            };
            let mut result = execute_benchmark_steps(
                plan,
                agent_command,
                package.source_digest(),
                &mut session,
            )?;
            result.image_binding = Some(binding);
            Ok(result)
        })();
        finish_with_cleanup(self.clock.clone(), runtime, containers, &image, outcome)
    }

    /// Executes a normalized standard task through an injectable Docker provider.
    ///
    /// This boundary keeps provider preflight and every plan-derived phase policy
    /// observable without exposing shell command construction to the importer.
    pub fn execute_with_runtime(
        &self,
        runtime: &dyn DockerRuntime,
        recipe: &HarborSandboxRecipe,
        package: &HarborTaskPackage,
        plan: &BenchmarkExecutionPlan,
        agent_command: &[String],
        secrets: &dyn SecretProvider,
    ) -> Result<LocalExecutionResult, EvalExecutionError> {
        if package.execution_plan().is_multi_step() || plan.is_multi_step() {
            return Err(EvalExecutionError::UnsupportedMultiStep);
        }
        if !package.is_standard_directory() {
            return self.execute_legacy_with_runtime(
                runtime,
                recipe,
                package,
                plan,
                agent_command,
                secrets,
            );
        }
        refuse_unstaged_image_assets(package)?;
        preflight_docker(runtime, plan)?;
        let _adapter_authorization =
            resolve_native_graph_adapter_authorization(runtime, package, plan)?;
        if plan.compose().is_some() {
            return self.execute_compose_with_runtime(
                runtime,
                recipe,
                package,
                plan,
                agent_command,
                secrets,
            );
        }
        let environment = plan.environment();
        let verifier = plan.verifier();
        if !runtime.supports_phase_network_transitions()
            && (plan.agent().network() != environment.network()
                || verifier.phase().network() != verifier.environment().network())
        {
            return Err(EvalExecutionError::UnsupportedEnforcement(
                "phase network transition",
            ));
        }
        let environment_workdir = recipe.resolve_workdir(environment.workdir());
        validate_shared_verifier_workdir(runtime, plan, None, environment_workdir)?;
        let materialized_source = package.materialize_source()?;
        let (source_root, environment_root) =
            standard_task_roots(package, materialized_source.root())?;

        let workspace = tempfile::tempdir()
            .map_err(|error| EvalExecutionError::Materialization(error.to_string()))?;
        let safe_suffix = docker_trial_suffix(package.source_digest().as_str())?;
        let run_id = NEXT_DOCKER_RUN_ID.fetch_add(1, Ordering::Relaxed);
        let image = docker_image_name(&safe_suffix, std::process::id(), run_id);
        let container = docker_container_name(&safe_suffix, std::process::id(), run_id);
        let mut containers = vec![container.clone()];

        let outcome = (|| {
            let baseline_network = network_lease(environment.network())?;
            let build_network = build_network_lease(environment.network())?;
            let binding = if let Some(reference) = environment.image_source.reference() {
                prepare_prebuilt_task_image(runtime, reference, &package.source_digest())
            } else {
                build_bound_task_image(
                    runtime,
                    &environment_root,
                    &image,
                    build_network,
                    &package.source_digest(),
                    Some(package_build_deadline(package)),
                )
            }?;
            create_planned_container(
                runtime,
                &container,
                bound_image_for_create(runtime, &binding, None)?,
                ContainerWorkspace::at_workdir(workspace.path(), environment_workdir)
                    .with_trial_label(&image),
                environment,
                baseline_network,
                Some(package.instruction()),
                None,
            )?;
            runtime.start(&DockerStartRequest::new(&container))?;
            verify_bound_started(runtime, &binding, &container, None)?;
            validate_shared_verifier_workdir(runtime, plan, Some(&container), environment_workdir)?;

            if let Some(healthcheck) = environment.healthcheck() {
                run_healthcheck(
                    self.clock.clone(),
                    runtime,
                    &container,
                    environment,
                    environment_workdir,
                    healthcheck,
                    baseline_network,
                    secrets,
                )?;
            }

            let agent_deadline = plan.agent().timeout().map(|timeout| {
                Deadline::from_phase_timeout(self.clock.clone(), EvalExecutionPhase::Agent, timeout)
            });
            let remaining = |deadline: &Option<Deadline>| {
                deadline.as_ref().map(Deadline::remaining).transpose()
            };
            // No package can select a rollout, so this host-owned workspace is
            // always prepared.
            prepare_workdir_with_deadline(
                runtime,
                &container,
                environment,
                plan.agent(),
                EvalExecutionPhase::Agent,
                environment_workdir,
                baseline_network,
                remaining(&agent_deadline)?,
            )?;
            execute_planned_phase_with_deadline(
                runtime,
                &container,
                EvalExecutionPhase::Agent,
                agent_command,
                environment,
                plan.agent(),
                environment_workdir,
                secrets,
                remaining(&agent_deadline)?,
            )?;
            let step = plan
                .steps()
                .first()
                .ok_or(EvalExecutionError::InvalidRecipe("Docker benchmark step"))?;
            let mut session = DockerStepSession {
                clock: self.clock.clone(),
                runtime,
                recipe,
                source_root,
                environment,
                image: &image,
                binding: Some(&binding),
                agent_container: &container,
                secrets,
                containers: &mut containers,
                artifact_collection: None,
            };
            let artifacts = session.collect_artifacts(step)?;
            let reward = session.run_verifier(step, &artifacts)?;
            Ok(LocalExecutionResult {
                artifacts,
                reward,
                verifier: package.source_digest(),
                image_binding: Some(binding.clone()),
                shared_execution_receipt: None,
                verifier_output: None,
            })
        })();
        finish_with_cleanup(self.clock.clone(), runtime, containers, &image, outcome)
    }

    fn execute_legacy_with_runtime(
        &self,
        runtime: &dyn DockerRuntime,
        recipe: &HarborSandboxRecipe,
        package: &HarborTaskPackage,
        plan: &BenchmarkExecutionPlan,
        agent_command: &[String],
        secrets: &dyn SecretProvider,
    ) -> Result<LocalExecutionResult, EvalExecutionError> {
        refuse_unstaged_image_assets(package)?;
        preflight_docker(runtime, plan)?;
        let _adapter_authorization =
            resolve_native_graph_adapter_authorization(runtime, package, plan)?;
        let environment = plan.environment();
        let verifier = plan.verifier();
        let environment_workdir = recipe.resolve_workdir(environment.workdir());
        let workspace = tempfile::tempdir()
            .map_err(|error| EvalExecutionError::Materialization(error.to_string()))?;
        let (trial, container) = docker_run_names(package)?;
        let mut containers = vec![container.clone()];
        let outcome = (|| {
            let agent_network = network_lease(environment.network())?;
            create_planned_container(
                runtime,
                &container,
                &recipe.image,
                ContainerWorkspace::at_workdir(workspace.path(), environment_workdir)
                    .with_trial_label(&trial),
                environment,
                agent_network,
                Some(package.instruction()),
                None,
            )?;
            runtime.start(&DockerStartRequest::new(&container))?;
            execute_planned_phase_with_deadline(
                runtime,
                &container,
                EvalExecutionPhase::Agent,
                agent_command,
                environment,
                plan.agent(),
                environment_workdir,
                secrets,
                plan.agent().timeout(),
            )?;
            let artifact_workspace = tempfile::tempdir()
                .map_err(|error| EvalExecutionError::ArtifactCollection(error.to_string()))?;
            let collection_timeout = plan
                .steps()
                .first()
                .ok_or(EvalExecutionError::InvalidRecipe("Docker benchmark step"))?
                .collection_timeout();
            let artifacts = collect_artifacts_bounded(
                runtime,
                &container,
                plan.artifacts(),
                artifact_workspace.path(),
                Deadline::from_timeout(self.clock.clone(), collection_timeout),
            )?;
            let verifier_deadline = verifier.phase().timeout().map(|timeout| {
                Deadline::from_phase_timeout(
                    self.clock.clone(),
                    EvalExecutionPhase::Verifier,
                    timeout,
                )
            });
            let remaining = |deadline: &Option<Deadline>| {
                deadline.as_ref().map(Deadline::remaining).transpose()
            };
            let verifier_workdir = recipe.resolve_workdir(verifier.environment().workdir());
            let verifier_network = network_lease(verifier.phase().network())?;
            let verifier_container = if verifier.mode() == VerifierMode::Separate {
                let verifier_workspace = tempfile::tempdir()
                    .map_err(|error| EvalExecutionError::Materialization(error.to_string()))?;
                set_path_mode(verifier_workspace.path(), 0o755)
                    .map_err(|error| EvalExecutionError::ArtifactCollection(error.to_string()))?;
                if let Some(deadline) = verifier_deadline.as_ref() {
                    transfer_artifacts_bounded(
                        artifact_workspace.path(),
                        verifier_workspace.path(),
                        &artifacts,
                        deadline,
                    )?;
                } else {
                    super::super::transfer_artifacts(
                        artifact_workspace.path(),
                        verifier_workspace.path(),
                        &artifacts,
                    )?;
                }
                let name = format!("{container}-verifier");
                containers.push(name.clone());
                create_planned_container(
                    runtime,
                    &name,
                    &recipe.image,
                    ContainerWorkspace::at_workdir(verifier_workspace.path(), verifier_workdir)
                        .with_trial_label(&trial),
                    verifier.environment(),
                    network_lease(verifier.environment().network())?,
                    None,
                    remaining(&verifier_deadline)?,
                )?;
                let start = match remaining(&verifier_deadline)? {
                    Some(deadline) => DockerStartRequest::new(&name).with_deadline(deadline),
                    None => DockerStartRequest::new(&name),
                };
                runtime.start(&start)?;
                if !plan.artifacts().is_empty() {
                    transfer_verifier_artifacts(
                        runtime,
                        &name,
                        verifier_workspace.path(),
                        verifier_workdir,
                        verifier_network,
                        verifier_deadline.as_ref(),
                    )?;
                }
                Some((name, verifier_workspace))
            } else {
                None
            };
            let verifier_name = verifier_container
                .as_ref()
                .map_or(container.as_str(), |(name, _)| name.as_str());
            prepare_verifier_files_with_deadline(
                runtime,
                verifier_name,
                verifier_network,
                remaining(&verifier_deadline)?,
            )?;
            let exit_status = execute_planned_phase_with_deadline(
                runtime,
                verifier_name,
                EvalExecutionPhase::Verifier,
                package.verifier_command(),
                verifier.environment(),
                verifier.phase(),
                verifier_workdir,
                secrets,
                remaining(&verifier_deadline)?,
            )?;
            let reward = read_reward_archive_with_runtime(
                runtime,
                verifier_name,
                verifier_deadline.as_ref(),
                exit_status,
            )?;
            let verifier = ArtifactDigest::parse(package.verifier())
                .map_err(|error| EvalExecutionError::Materialization(error.to_string()))?;
            Ok(LocalExecutionResult {
                artifacts,
                reward,
                verifier,
                image_binding: None,
                shared_execution_receipt: None,
                verifier_output: None,
            })
        })();
        let cleanup = remove_containers_with_deadline(self.clock.clone(), runtime, containers);
        combine_primary_and_cleanup(
            outcome,
            cleanup.map_or(Ok(()), Err),
            "Docker evaluation containers",
        )
    }

    fn execute_compose_with_runtime(
        &self,
        runtime: &dyn DockerRuntime,
        recipe: &HarborSandboxRecipe,
        package: &HarborTaskPackage,
        plan: &BenchmarkExecutionPlan,
        agent_command: &[String],
        secrets: &dyn SecretProvider,
    ) -> Result<LocalExecutionResult, EvalExecutionError> {
        let mut prepared = self.prepare_compose_lease(runtime, recipe, package, plan, secrets)?;
        let outcome = (|| {
            let step = plan
                .steps()
                .first()
                .ok_or(EvalExecutionError::InvalidRecipe("Compose benchmark step"))?;
            let mut session = ComposeStepSession::new(ComposeStepSessionParams {
                clock: self.clock.clone(),
                runtime,
                recipe,
                source_root: prepared.source_root,
                verifier_prefix: prepared.verifier_prefix.clone(),
                environment: &prepared.environment,
                lease: &mut prepared.lease,
                secrets,
            });
            session.run_agent(step, agent_command)?;
            let artifacts = session.collect_artifacts(step)?;
            let reward = session.run_verifier(step, &artifacts)?;
            Ok(LocalExecutionResult {
                artifacts,
                reward,
                verifier: package.source_digest(),
                image_binding: None,
                shared_execution_receipt: None,
                verifier_output: None,
            })
        })();
        let cleanup = if outcome.is_err() {
            prepared.lease.teardown_after_terminal_failure(
                crate::execution::compose::project::TERMINAL_COMPOSE_CLEANUP_DEADLINE,
            )
        } else {
            prepared.lease.teardown()
        };
        let image_cleanup = prepared
            .lease
            .cleanup_images(crate::execution::compose::project::TERMINAL_COMPOSE_CLEANUP_DEADLINE);
        let cleanup = combine_primary_and_cleanup(
            cleanup,
            image_cleanup,
            prepared.lease.project().as_str().to_owned(),
        );
        combine_primary_and_cleanup(
            outcome,
            cleanup,
            prepared.lease.project().as_str().to_owned(),
        )
    }

    fn execute_compose_multi_step_with_runtime(
        &self,
        runtime: &dyn DockerRuntime,
        recipe: &HarborSandboxRecipe,
        package: &HarborTaskPackage,
        plan: &BenchmarkExecutionPlan,
        agent_command: &[String],
        secrets: &dyn SecretProvider,
    ) -> Result<MultiStepExecutionResult, EvalExecutionError> {
        let mut prepared = self.prepare_compose_lease(runtime, recipe, package, plan, secrets)?;
        let outcome = {
            let mut session = ComposeStepSession::new(ComposeStepSessionParams {
                clock: self.clock.clone(),
                runtime,
                recipe,
                source_root: prepared.source_root,
                verifier_prefix: prepared.verifier_prefix.clone(),
                environment: &prepared.environment,
                lease: &mut prepared.lease,
                secrets,
            });
            execute_benchmark_steps(plan, agent_command, package.source_digest(), &mut session)
        };
        let cleanup = if outcome.is_err() {
            prepared.lease.teardown_after_terminal_failure(
                crate::execution::compose::project::TERMINAL_COMPOSE_CLEANUP_DEADLINE,
            )
        } else {
            prepared.lease.teardown()
        };
        let image_cleanup = prepared
            .lease
            .cleanup_images(crate::execution::compose::project::TERMINAL_COMPOSE_CLEANUP_DEADLINE);
        let cleanup = combine_primary_and_cleanup(
            cleanup,
            image_cleanup,
            prepared.lease.project().as_str().to_owned(),
        );
        combine_primary_and_cleanup(
            outcome,
            cleanup,
            prepared.lease.project().as_str().to_owned(),
        )
    }

    fn prepare_compose_lease<'a>(
        &self,
        runtime: &'a dyn DockerRuntime,
        recipe: &HarborSandboxRecipe,
        package: &HarborTaskPackage,
        plan: &BenchmarkExecutionPlan,
        secrets: &dyn SecretProvider,
    ) -> Result<PreparedComposeLease<'a>, EvalExecutionError> {
        let compose = plan
            .compose()
            .ok_or(EvalExecutionError::InvalidRecipe("Compose project plan"))?;
        let start_deadline = Deadline::from_phase_timeout(
            self.clock.clone(),
            EvalExecutionPhase::Healthcheck,
            compose.build_timeout(),
        );
        let compose_runtime =
            runtime
                .compose_runtime()
                .ok_or(EvalExecutionError::UnsupportedEnforcement(
                    "Docker Compose runtime",
                ))?;
        let mut environment = plan.environment().clone();
        environment.workdir = recipe
            .resolve_workdir(environment.workdir())
            .map(ToOwned::to_owned);
        let materialized = package.materialize_source()?;
        let (source_root, environment_root) = standard_task_roots(package, materialized.root())?;
        let source_root = source_root.to_path_buf();
        let workspace = tempfile::tempdir()
            .map_err(|error| EvalExecutionError::Materialization(error.to_string()))?;
        // Private 0700 trial root; only the inner `work` dir is bind-mounted.
        prepare_writable_workspace(workspace.path())?;
        let workspace_root = writable_workspace_root(workspace.path());
        let (image, _) = docker_run_names(package)?;
        let mut lease = ComposeProjectLease::reserve_with_clock(
            compose_runtime,
            self.clock.clone(),
            compose,
            package.source_digest().as_str(),
            source_root.to_string_lossy(),
            image.clone(),
            start_deadline.clone(),
        )?;
        let mut labels = lease.project().ownership_labels();
        labels.insert("aiperf.eval.trial".to_owned(), image.clone());
        let overlay = fs::read(source_root.join(compose.definition_path()))
            .map_err(|error| EvalExecutionError::Materialization(error.to_string()))?;
        // Keep the helper outside `work`, the only writable container bind, so
        // the task cannot replace its host source through a workspace alias.
        let command_authority_source =
            if super::super::command_timeout::command_authority_available() {
                super::super::command_timeout::append_authority_mounts(
                    &mut Vec::new(),
                    workspace.path(),
                    None,
                )?;
                Some(
                    workspace
                        .path()
                        .join(super::super::command_timeout::AUTHORITY_SOURCE_DIRECTORY),
                )
            } else {
                None
            };
        let generated = preflight_compose_configuration(
            super::super::docker_runtime::ComposePreflightRequest {
                runtime,
                plan,
                environment: &environment,
                environment_root: &environment_root,
                project: lease.project().clone(),
                project_directory: &source_root,
                image_tag: &image,
                project_labels: &labels,
                workspace: &workspace_root,
                authored_overlay: &overlay,
                command_authority_source: command_authority_source.as_deref(),
                deadline: start_deadline.remaining()?,
            },
        )?;
        if let Some(owned_overlay) = generated.owned_overlay() {
            fs::write(source_root.join(compose.definition_path()), owned_overlay)
                .map_err(|error| EvalExecutionError::Materialization(error.to_string()))?;
        }
        // Retained before `into_bytes` consumes the rendered main compose; the
        // inventory observation below still needs the authored service contexts.
        let image_contexts = generated.image_contexts().to_vec();
        fs::write(
            source_root.join("aiperf.generated.compose.yaml"),
            generated.into_bytes(),
        )
        .map_err(|error| EvalExecutionError::Materialization(error.to_string()))?;
        if let Err(error) = runtime.build(
            &DockerBuildRequest::new([
                "build",
                "--network",
                "default",
                "--label",
                &format!("aiperf.eval.trial={image}"),
                "--tag",
                &image,
                environment_root.to_string_lossy().as_ref(),
            ])
            .with_network_lease("default")
            .with_deadline(start_deadline.remaining()?),
        ) {
            let error = classify_docker_build_failure(error);
            let teardown = lease.teardown_after_terminal_failure(
                crate::execution::compose::project::TERMINAL_COMPOSE_CLEANUP_DEADLINE,
            );
            let image_cleanup = lease.cleanup_images(
                crate::execution::compose::project::TERMINAL_COMPOSE_CLEANUP_DEADLINE,
            );
            let cleanup = combine_primary_and_cleanup(
                teardown,
                image_cleanup,
                lease.project().as_str().to_owned(),
            );
            return combine_primary_and_cleanup::<PreparedComposeLease<'a>>(
                Err(error),
                cleanup,
                lease.project().as_str(),
            );
        }
        lease.start()?;
        let image_inventory =
            crate::execution::compose::image_inventory::observe_original_compose_image_inputs(
                runtime,
                lease.project().as_str(),
                &image_contexts,
                lease.start_deadline(),
            )?;
        let readiness_deadline = lease.start_deadline().clone();
        let preparation = (|| {
            let main = lease.main_service().clone();
            prepare_lease_workdir_for_user(
                &mut lease,
                &main,
                environment.user(),
                EvalExecutionPhase::Healthcheck,
                environment.workdir(),
                Some(readiness_deadline.remaining()?),
            )?;
            if let Some(healthcheck) = environment.healthcheck() {
                run_lease_healthcheck(
                    self.clock.clone(),
                    &mut lease,
                    &environment,
                    healthcheck,
                    &readiness_deadline,
                    secrets,
                )?;
            }
            readiness_deadline.remaining()?;
            Ok::<(), EvalExecutionError>(())
        })();
        if let Err(error) = preparation {
            return Err(lease.cleanup_after_preparation_failure(error));
        }
        Ok(PreparedComposeLease {
            _image_inventory: image_inventory,
            _materialized: materialized,
            _workspace: workspace,
            source_root,
            verifier_prefix: lease.project().as_str().to_owned(),
            environment,
            lease,
        })
    }
}

/// The environment build budget Harbor grants this package on the
/// plain-Dockerfile path: the authored `[environment].build_timeout_sec`,
/// else Harbor's 600 s default. Compose plans
/// never reach the plain build (their project plan carries the value), and
/// `native_graph` packages author no plain-path value, so they build under
/// the default.
fn package_build_deadline(package: &HarborTaskPackage) -> Duration {
    package
        .provenance()
        .and_then(|provenance| provenance.advisory_environment.build_timeout)
        .unwrap_or(HarborTaskPackage::DEFAULT_ENVIRONMENT_BUILD_TIMEOUT)
}

fn refuse_unstaged_image_assets(package: &HarborTaskPackage) -> Result<(), EvalExecutionError> {
    let root = &package.execution_plan().environment().image_source;
    if package.execution_plan().steps().iter().any(|step| {
        let selected = &step.verifier().environment().image_source;
        selected.digest() != root.digest() || selected.context_path() != root.context_path()
    }) {
        return Err(EvalExecutionError::UnsupportedEnforcement(
            "independent verifier image requires canonical eval trial runtime",
        ));
    }

    if package
        .execution_plan()
        .environment()
        .image_source
        .reference()
        .is_some()
    {
        let materialized = package.materialize_source()?;
        let environment = materialized.root().join("environment");
        if environment.is_dir()
            && !environment.join("Dockerfile").is_file()
            && !environment.join("docker-compose.yaml").is_file()
            && std::fs::read_dir(&environment)
                .map_err(|error| EvalExecutionError::Materialization(error.to_string()))?
                .next()
                .is_some()
        {
            return Err(EvalExecutionError::UnsupportedEnforcement(
                "environment asset upload requires canonical eval trial runtime",
            ));
        }
        if package.execution_plan().compose().is_some() {
            return Err(EvalExecutionError::UnsupportedEnforcement(
                "prebuilt main image in Compose execution",
            ));
        }
    }
    Ok(())
}
