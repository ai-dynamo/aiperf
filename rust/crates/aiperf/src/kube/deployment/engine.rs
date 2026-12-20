// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The existing suite engine composed from immutable acquired inputs, never host checkouts.

use std::{
    collections::BTreeMap,
    os::unix::fs::{DirBuilderExt, OpenOptionsExt},
    path::Path,
};

use crate::kube::deployment::contracts::deployment::EvalBootstrap;
use aiperf_eval::capture::run_config::{DatasetConfig, EvalRunConfig};
use aiperf_eval::execution::task::{
    harbor::BoundHarborTask,
    image::registry::{PreparedRegistryImages, attach_registry_images},
};
use aiperf_eval::kubernetes::{
    KubernetesPreparedImage, KubernetesRunCustody, KubernetesTaskMechanismSource,
};
use aiperf_eval::model::wire::executable_dataset::ExecutableDatasetLock;
use aiperf_eval::model::wire::import::HarborDatasetSourceLimits;
use aiperf_eval::runs::scheduler::{
    EvalRunOutcome, EvalRunServices, HostCapacity, plan_document, run_eval_run,
};
use aiperf_eval::source::inputs::AcquiredInputs;

/// Closed preparation/execution category; untrusted config and model diagnostics are not retained.
#[derive(Debug, thiserror::Error)]
pub enum EngineError {
    /// Immutable bootstrap and acquired inputs do not match.
    #[error("controller engine input binding failed")]
    Binding,
    /// An authored config or task needs an unsupported or invalid execution mechanism.
    #[error("controller engine task preparation failed")]
    Preparation,
    /// Protected input persistence failed; no partial input becomes a suite.
    #[error("controller engine input persistence failed")]
    Persistence,
    /// The eval run did not complete its durable lifecycle; no terminal receipt is implied.
    #[error("controller engine eval run execution failed")]
    Execution,
    /// Trusted execution quiesced but its protected terminal evidence could not be established.
    #[error("controller engine terminal evidence failed")]
    Terminal,
}

/// Validated task/config/image composition retaining all acquired source leases.
/// This is not a grant: the native role must establish live writer authority first.
pub struct PreparedControllerEvalRun {
    inputs: AcquiredInputs,
    config: EvalRunConfig,
    tasks: Vec<BoundHarborTask>,
    images: Vec<KubernetesPreparedImage>,
    dind: Option<KubernetesPreparedImage>,
    bootstrap: EvalBootstrap,
}

impl PreparedControllerEvalRun {
    /// Reacquire the complete lock before selecting, then bind prepared task images.
    /// Kubernetes placement must equal the administrator-admitted bootstrap.
    pub fn prepare(
        bootstrap: EvalBootstrap,
        inputs: AcquiredInputs,
        task_environment: BTreeMap<String, aiperf_workloads::agent::api::environment::SecretValue>,
    ) -> Result<Self, EngineError> {
        bootstrap.validate().map_err(|_| EngineError::Binding)?;
        if inputs.manifest_sha256() != bootstrap.spec.input.input_manifest_sha256
            || inputs.manifest().config().sha256 != bootstrap.spec.execution.policy_sha256
            || inputs.manifest().prepared_images().sha256
                != bootstrap.spec.runtime.prepared_images_sha256
        {
            return Err(EngineError::Binding);
        }
        let mut config: EvalRunConfig =
            serde_yaml::from_slice(&inputs.config_bytes().map_err(|_| EngineError::Binding)?)
                .map_err(|_| EngineError::Preparation)?;
        config.task_environment.extend(task_environment);
        config.validate().map_err(|_| EngineError::Preparation)?;
        let placement = config
            .sandbox
            .as_ref()
            .and_then(|sandbox| sandbox.kubernetes.as_ref())
            .ok_or(EngineError::Binding)?;
        if placement.namespace != bootstrap.slot.workload_namespace.name
            || placement.helper != bootstrap.slot.helper
            || placement
                .image_pull_secrets
                .iter()
                .any(|name| !bootstrap.slot.task_image_pull_secrets.contains(name))
        {
            return Err(EngineError::Binding);
        }
        let DatasetConfig::Harbor {
            tasks: names,
            selected_ordinals,
            max_source_bytes,
            max_source_entries,
            ..
        } = &config.dataset
        else {
            return Err(EngineError::Preparation);
        };
        let imported = inputs
            .reacquire(HarborDatasetSourceLimits {
                bytes: *max_source_bytes,
                entries: *max_source_entries,
            })
            .map_err(|_| EngineError::Preparation)?;
        let overlays = inputs
            .compose_overlays()
            .map_err(|_| EngineError::Binding)?;
        let sandbox = config.sandbox.as_ref().ok_or(EngineError::Binding)?;
        if overlays.len() != sandbox.extra_docker_compose.len() {
            return Err(EngineError::Binding);
        }
        let lock = inputs.lock();
        let selection = match lock {
            ExecutableDatasetLock::V1(lock) => Some(
                match selected_ordinals {
                    Some(ordinals) => lock.select_ordinals(names, ordinals, None),
                    None => lock.select(names, None),
                }
                .map_err(|_| EngineError::Preparation)?,
            ),
            ExecutableDatasetLock::V2(selected) => {
                lock.selection_identity_for(names)
                    .map_err(|_| EngineError::Preparation)?;
                if selected_ordinals
                    .as_ref()
                    .is_some_and(|ordinals| ordinals.as_slice() != selected.selection().ordinals())
                {
                    return Err(EngineError::Preparation);
                }
                None
            }
        };
        let ordinals = match (lock, &selection) {
            (ExecutableDatasetLock::V1(_), Some(selection)) => selection.ordinals(),
            (ExecutableDatasetLock::V2(lock), None) => lock.selection().ordinals(),
            _ => return Err(EngineError::Preparation),
        };
        let tasks = ordinals.iter().map(|ordinal| {
                let source = imported.get(ordinal).ok_or(EngineError::Binding)?;
                let identity = match (lock, &selection) {
                    (ExecutableDatasetLock::V1(lock), Some(selection)) => aiperf_eval::execution::task::source_identity::TaskSourceIdentity::from_v1(lock, selection, *ordinal),
                    (ExecutableDatasetLock::V2(lock), None) => aiperf_eval::execution::task::source_identity::TaskSourceIdentity::from_v2(lock, *ordinal),
                    _ => return Err(EngineError::Preparation),
                }.map_err(|_| EngineError::Preparation)?;
                let source = aiperf_eval::execution::task::harbor::OriginalHarborTask::materialize(source.clone())
                    .map_err(|_| EngineError::Preparation)?;
                let task = source.bind_step(identity, 0, None)
                    .map_err(|_| EngineError::Preparation)?;
                task.into_program_bindings()
                    .map_err(|_| EngineError::Preparation)?
                    .into_iter()
                    .map(|mut task| {
                task.configure_compose(sandbox, overlays.clone())
                    .map_err(|_| EngineError::Preparation)?;
                // Pure provider policy precedes image metadata and task effects;
                // the verifier's independent definition may differ from the agent.
                for (environment, uses_compose) in [
                    (task.agent_readiness(), task.topology().is_some()),
                    (task.verifier_readiness(), task.verifier_uses_compose()),
                ] {
                    if let Some(environment) = environment {
                        aiperf_eval::kubernetes::validate_accelerators(
                            &environment.accelerators,
                            uses_compose,
                        ).map_err(|_| EngineError::Preparation)?;
                    }
                }
                task.resolve_task_environment(&config, |_| None)
                    .map_err(|_| EngineError::Preparation)?;
                task.bind_timeout_multipliers(config.run_or_default().timeout_multipliers)
                    .map_err(|_| EngineError::Preparation)?;
                if let Some(provider) = config.agent.provider {
                    // Harbor's capability gate (`c3cc0d2`
                    // `_validate_agent_capabilities`) and the task's
                    // authored registration, resolved against the admitted
                    // (controller-projected) task environment before any pod
                    // provisions.
                    aiperf_eval::execution::environment::provider_registration::check_task_registration_support(
                        Some(provider),
                        config.agent.version.as_deref(),
                        task.inputs.mcp_servers(),
                        task.inputs.skills_dir(),
                    )
                    .map_err(|_| EngineError::Preparation)?;
                    let registration = aiperf_eval::execution::environment::provider_registration::task_registration(
                        provider,
                        task.inputs.mcp_servers(),
                        task.inputs.skills_dir(),
                    );
                    let mut environment = BTreeMap::new();
                    environment.extend(registration.environment);
                    let mut secret = BTreeMap::new();
                    let resolution =
                        aiperf_eval::execution::environment::provider_registration::resolve_mcp_header_templates(
                            &registration.header_templates,
                            // Detached authority is exactly the admitted,
                            // controller-projected task environment — never the
                            // controller process environment, which would smuggle
                            // ambient model/service credentials into task pods.
                            |name| {
                                config
                                    .task_environment
                                    .get(name)
                                    .map(|value| value.exposed().to_owned())
                            },
                        )
                        .map_err(|_| EngineError::Preparation)?;
                    secret.extend(resolution.carriers);
                    task.inputs.set_provider_environment(
                        provider,
                        config.agent.version.clone(),
                        environment,
                        secret,
                        resolution.secrets,
                    );
                }
                Ok(task)
                    })
                    .collect::<Result<Vec<_>, EngineError>>()
            })
            .collect::<Result<Vec<_>, _>>()?;
        let lengths = tasks.iter().map(Vec::len).collect::<Vec<_>>();
        let mut tasks = tasks.into_iter().flatten().collect::<Vec<_>>();
        let metadata = PreparedRegistryImages::from_slice(
            &inputs
                .prepared_images_bytes()
                .map_err(|_| EngineError::Binding)?,
        )
        .map_err(|_| EngineError::Preparation)?;
        attach_registry_images(&mut tasks, &metadata).map_err(|_| EngineError::Preparation)?;
        for task in &mut tasks {
            aiperf_eval::execution::task::image::workdir::resolve(task, None)
                .map_err(|_| EngineError::Preparation)?;
        }
        if placement.dind_image != bootstrap.spec.runtime.dind_image {
            return Err(EngineError::Binding);
        }
        let dind = match &bootstrap.spec.runtime.dind_image {
            Some(identity) => {
                let (_, manifest_json, config_json) = metadata
                    .image_metadata()
                    .find(|(image, _, _)| *image == identity)
                    .ok_or(EngineError::Binding)?;
                Some(
                    KubernetesPreparedImage::from_verified_metadata(
                        identity.clone(),
                        manifest_json.as_bytes(),
                        config_json.as_bytes(),
                    )
                    .map_err(|_| EngineError::Preparation)?,
                )
            }
            None => None,
        };
        let mut images = BTreeMap::new();
        for (identity, manifest_json, config_json) in metadata.image_metadata() {
            if !tasks.iter().any(|task| {
                matches!(&task.image, aiperf_eval::execution::task::image::TaskImage::Registry(prepared)
                    if &prepared.identity == identity)
                    || task
                        .verifier
                        .as_ref()
                        .and_then(|verifier| verifier.registry_image.as_ref())
                        .is_some_and(|prepared| &prepared.identity == identity)
            }) {
                continue;
            }
            let reference = identity.image_reference();
            let image = KubernetesPreparedImage::from_verified_metadata(
                identity.clone(),
                manifest_json.as_bytes(),
                config_json.as_bytes(),
            )
            .map_err(|_| EngineError::Preparation)?;
            images.entry(reference).or_insert(image);
        }
        let mut bindings = tasks.into_iter();
        let tasks = lengths
            .into_iter()
            .map(|length| {
                BoundHarborTask::from_prepared_bindings(bindings.by_ref().take(length).collect())
                    .map_err(|_| EngineError::Preparation)
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            inputs,
            config,
            tasks,
            images: images.into_values().collect(),
            dind,
            bootstrap,
        })
    }

    /// Build worker-local Kubernetes clients from an explicitly admitted connection.
    /// No host kubeconfig, current context, Docker or source-network fallback is used.
    pub fn task_source(
        &self,
        custody: std::sync::Arc<KubernetesRunCustody>,
    ) -> Result<KubernetesTaskMechanismSource, EngineError> {
        let placement = self
            .config
            .sandbox
            .as_ref()
            .and_then(|sandbox| sandbox.kubernetes.as_ref())
            .ok_or(EngineError::Binding)?;
        KubernetesTaskMechanismSource::for_run(
            custody,
            placement.context.clone(),
            self.bootstrap.slot.helper.clone(),
            self.images.clone(),
            self.dind.clone(),
        )
        .and_then(|source| source.with_image_pull_secrets(placement.image_pull_secrets.clone()))
        .map_err(|_| EngineError::Preparation)
    }

    /// Compose production services from this exact configuration and task source.
    /// The role must inject its admitted model credentials, pause reader and progress.
    pub fn services(
        &self,
        custody: std::sync::Arc<KubernetesRunCustody>,
    ) -> Result<EvalRunServices, EngineError> {
        let source = std::sync::Arc::new(self.task_source(custody)?);
        Ok(aiperf_eval::runs::scheduler::services::task_services(
            &self.config,
            source,
        ))
    }

    /// Run the unchanged native suite with explicit model and pause authority.
    /// Caller-owned services provide the admitted Kubernetes task source and
    /// durable progress hook. This result alone is not a result/release receipt.
    pub async fn run(
        mut self,
        run_dir: &Path,
        mut services: EvalRunServices,
    ) -> Result<EvalRunOutcome, EngineError> {
        if services.endpoint_secrets.is_none()
            || services.budget_pauses.is_none()
            || !matches!(
                services.provider,
                aiperf_eval::runs::scheduler::trial_worker::ProviderSelection::Task(_)
            )
        {
            return Err(EngineError::Binding);
        }
        let run_dir = std::path::absolute(run_dir).map_err(|_| EngineError::Persistence)?;
        if aiperf_core::fsio::path::first_symlink_component(&run_dir).is_some() {
            return Err(EngineError::Persistence);
        }
        let parent = run_dir.parent().ok_or(EngineError::Persistence)?;
        // The native role owns this epoch directory under its admitted PVC.
        // The eval run itself must exclusively create run_dir and initialize custody.
        let material = parent.join("inputs");
        self.persist_inputs(&material)?;
        let DatasetConfig::Harbor {
            lock,
            repositories,
            fetch,
            ..
        } = &mut self.config.dataset
        else {
            return Err(EngineError::Preparation);
        };
        *lock = material.join("dataset.lock.json");
        repositories.clear();
        *fetch = false;
        if let Some(placement) = self
            .config
            .sandbox
            .as_mut()
            .and_then(|sandbox| sandbox.kubernetes.as_mut())
        {
            placement.prepared_images = material.join("prepared-images.json");
        }
        services.host = self.host_capacity();
        let selected_count = self.tasks.len();
        let mut by_ordinal = self
            .tasks
            .into_iter()
            .map(|task| (task.manifest.ordinal, task))
            .collect::<BTreeMap<_, _>>();
        if by_ordinal.len() != selected_count {
            return Err(EngineError::Binding);
        }
        let DatasetConfig::Harbor { tasks: names, .. } = &self.config.dataset else {
            return Err(EngineError::Preparation);
        };
        let mut by_name = BTreeMap::<&str, Vec<&BoundHarborTask>>::new();
        for task in by_ordinal.values() {
            by_name.entry(&task.manifest.name).or_default().push(task);
        }
        let mut ordered = Vec::with_capacity(by_ordinal.len());
        for name in names {
            if let Some(members) = by_name.remove(name.as_str()) {
                ordered.extend(members);
            }
        }
        if ordered.len() != by_ordinal.len() {
            return Err(EngineError::Binding);
        }
        let execution_ids = aiperf_eval::model::wire::task::identity::execution_task_ids(
            ordered
                .iter()
                .map(|task| (task.manifest.name.as_str(), task.manifest.ordinal)),
        );
        let ordinals: Vec<_> = ordered.iter().map(|task| task.manifest.ordinal).collect();
        let plan = plan_document(self.config, &ordered).map_err(|_| EngineError::Preparation)?;
        drop(ordered);
        drop(by_name);
        let tasks = execution_ids
            .into_iter()
            .zip(ordinals)
            .map(|(id, ordinal)| {
                by_ordinal
                    .remove(&ordinal)
                    .map(|task| (id, task))
                    .ok_or(EngineError::Binding)
            })
            .collect::<Result<BTreeMap<_, _>, _>>()?;
        if tasks.len() != selected_count || !by_ordinal.is_empty() {
            return Err(EngineError::Binding);
        }
        // Keep immutable acquired sources alive through all task/verifier cleanup.
        let outcome = run_eval_run(&run_dir, plan, tasks, services)
            .await
            .map_err(|_| EngineError::Execution);
        drop(self.inputs);
        outcome
    }

    fn host_capacity(&self) -> HostCapacity {
        let capacity = &self.bootstrap.spec.execution.task_capacity;
        HostCapacity {
            cpu_millis: capacity.cpu_millis,
            memory_bytes: capacity.memory_bytes,
            max_trial_slots: Some(capacity.pods as usize),
        }
    }

    fn persist_inputs(&self, directory: &Path) -> Result<(), EngineError> {
        std::fs::DirBuilder::new()
            .mode(0o700)
            .create(directory)
            .map_err(|_| EngineError::Persistence)?;
        let write = |name: &str, bytes: &[u8]| {
            aiperf_core::fsio::artifact_file::write_create_new(&directory.join(name), bytes)
                .map_err(|_| EngineError::Persistence)
        };
        write(
            "authored-config.yaml",
            &self
                .inputs
                .config_bytes()
                .map_err(|_| EngineError::Binding)?,
        )?;
        write(
            "dataset.lock.json",
            &self.inputs.lock_bytes().map_err(|_| EngineError::Binding)?,
        )?;
        write(
            "prepared-images.json",
            &self
                .inputs
                .prepared_images_bytes()
                .map_err(|_| EngineError::Binding)?,
        )?;
        for file in self.inputs.dataset_files() {
            let authored = file
                .path
                .strip_prefix("dataset-files/")
                .ok_or(EngineError::Binding)?;
            let mut source = self
                .inputs
                .open_dataset_file(authored)
                .map_err(|_| EngineError::Binding)?;
            let target = directory.join(&file.path);
            let parent = target.parent().ok_or(EngineError::Persistence)?;
            std::fs::create_dir_all(parent).map_err(|_| EngineError::Persistence)?;
            let mut output = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
                .open(&target)
                .map_err(|_| EngineError::Persistence)?;
            let copied =
                std::io::copy(&mut source, &mut output).map_err(|_| EngineError::Persistence)?;
            if copied != file.bytes {
                return Err(EngineError::Binding);
            }
            output.sync_all().map_err(|_| EngineError::Persistence)?;
            for ancestor in parent
                .ancestors()
                .take_while(|path| path.starts_with(directory))
            {
                std::fs::File::open(ancestor)
                    .and_then(|file| file.sync_all())
                    .map_err(|_| EngineError::Persistence)?;
            }
        }
        let mut archive = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
            .open(directory.join("sources.tar.gz"))
            .map_err(|_| EngineError::Persistence)?;
        let receipt = aiperf_eval::source::inputs::write_archive(&self.inputs, &mut archive)
            .map_err(|_| EngineError::Persistence)?;
        archive.sync_all().map_err(|_| EngineError::Persistence)?;
        write(
            "archive-receipt.json",
            &serde_json::to_vec(&receipt).map_err(|_| EngineError::Persistence)?,
        )?;
        std::fs::File::open(directory)
            .and_then(|file| file.sync_all())
            .map_err(|_| EngineError::Persistence)?;
        std::fs::File::open(directory.parent().ok_or(EngineError::Persistence)?)
            .and_then(|file| file.sync_all())
            .map_err(|_| EngineError::Persistence)?;
        Ok(())
    }
}

#[cfg(test)]
#[path = "engine_tests.rs"]
mod tests;
