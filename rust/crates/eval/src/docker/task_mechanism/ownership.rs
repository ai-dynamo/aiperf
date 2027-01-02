// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Original descriptor-bound Docker ownership, independent of task admission.
//! Protected bindings are locators/data; only actual retained journal and file
//! custody plus a newly qualified daemon connection permit cleanup effects.

mod material;

use std::{collections::BTreeMap, fs::File};

use crate::execution::{
    Deadline,
    task_custody::recording::{
        TaskResourceAdmissionScope, TaskResourceCleanupBackend, TaskResourceCleanupTarget,
        TaskResourceRecoveryScope, TaskResourceScopeRetention,
    },
    task_runtime::LocalBoxFuture,
};
use crate::model::wire::task::runtime::{
    DeletionObservation, TaskRole, TaskRuntimeError, TrialExecutionContext,
};
use aiperf_core::clock::timeout;
use aiperf_core::fsio::artifact_file;
use aiperf_workloads::agent::api::environment::EnvLabel;
use serde::{Deserialize, Serialize};

use super::{
    DOCKER_TASK_BACKEND, DockerTaskMechanism, MAX_DIAGNOSTIC_BYTES, PreparedDockerTask,
    PreparedMaterial, outcome_reports_absent, verify_image_identity,
};
use material::{FileIdentity, HeldMaterial, MaterialBinding, read_private};

const PREFIX: &str = "docker-task-ownership-";
const SUFFIX: &str = ".json";
const SCHEMA: &str = "aiperf.eval.docker-task-ownership/1";

/// Read-only original binding projections for the external ownership proofs.
#[cfg(any(test, feature = "test-util"))]
#[doc(hidden)]
pub mod probe {
    use super::*;
    use std::path::PathBuf;

    /// Original protected binding fields decoded by the production record grammar.
    pub struct BindingProbe {
        /// Exact trial execution identity.
        pub execution: TrialExecutionContext,
        /// Bound task role.
        pub role: TaskRole,
        /// Original run ownership label.
        pub run_label: String,
        /// Qualified daemon identity.
        pub site: String,
        /// Root derived by the production material-binding decoder.
        pub material_root: Result<PathBuf, TaskRuntimeError>,
    }

    /// Derive the actual protected binding filename without filesystem effects.
    pub fn binding_name(task_id: &str) -> Result<String, TaskRuntimeError> {
        super::binding_name(task_id)
    }

    /// Bounded-read the actual protected file using the production reader.
    pub fn read_private(file: &File) -> Result<Vec<u8>, TaskRuntimeError> {
        super::read_private(file)
    }

    /// Decode and project the original strict binding record.
    pub fn parse_binding(bytes: &[u8]) -> Result<BindingProbe, TaskRuntimeError> {
        let binding: Binding =
            serde_json::from_slice(bytes).map_err(|_| TaskRuntimeError::Identity)?;
        Ok(BindingProbe {
            material_root: material::root_path(&binding.material),
            execution: binding.execution,
            role: binding.role,
            run_label: binding.run_label,
            site: binding.site,
        })
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Binding {
    schema: String,
    execution: TrialExecutionContext,
    role: TaskRole,
    task_id: String,
    run_label: String,
    site: String,
    resource: String,
    material: MaterialBinding,
}

struct TaskBinding {
    record: Binding,
    name: String,
    file: File,
    bytes: Vec<u8>,
    material: HeldMaterial,
}

/// Actual original role-directory/file/material custody, never a decoded DTO.
/// This retains the same original journal lock without borrowing mutable recovery.
pub struct OriginalDockerRunOwnership {
    scope: TaskResourceScopeRetention,
    bindings: BTreeMap<String, TaskBinding>,
}

pub(super) fn validate_unstaged_material_scope(
    scope: &TaskResourceAdmissionScope,
    prepared: &PreparedDockerTask,
) -> Result<(), TaskRuntimeError> {
    let Some((root, target)) = &prepared.workspace else {
        return Ok(());
    };
    let root = super::validate_authority_staging(root, Some(target))
        .map_err(|_| TaskRuntimeError::Admission)?;
    let directory =
        artifact_file::open_directory_no_follow(&root).map_err(|_| TaskRuntimeError::Identity)?;
    let workspace = FileIdentity::of(&directory)?;
    // Refuse actual writable ancestry before authority-source or marker writes.
    // Binding and recovery retain the same check after material is established.
    scope.with_directory(|role| material::ensure_role_outside(role, &workspace))
}

impl OriginalDockerRunOwnership {
    pub(super) fn bind_new(
        scope: &TaskResourceAdmissionScope,
        prepared: &PreparedDockerTask,
        role: TaskRole,
        material: &PreparedMaterial,
    ) -> Result<Self, TaskRuntimeError> {
        if prepared.execution.as_ref() != Some(scope.execution()) || role != scope.role() {
            return Err(TaskRuntimeError::Identity);
        }
        let scope = scope.retain()?;
        let site = prepared
            .qualified_site
            .get()
            .ok_or(TaskRuntimeError::Identity)?
            .clone();
        let (material_binding, held) = HeldMaterial::bind_new(
            &material.root,
            prepared
                .workspace
                .as_ref()
                .map(|(_, target)| target.as_str()),
        )?;
        let record = Binding {
            schema: SCHEMA.into(),
            execution: scope.execution().clone(),
            role,
            task_id: prepared.identity.task_id.clone(),
            run_label: prepared.label.clone(),
            site,
            resource: prepared.identity.resource.clone(),
            material: material_binding,
        };
        let name = binding_name(&record.task_id)?;
        let bytes = serde_json::to_vec(&record).map_err(|_| TaskRuntimeError::Identity)?;
        let file = scope.with_directory(|directory| {
            material::ensure_role_unexposed(directory, &record.material)?;
            artifact_file::write_create_new_at(directory, &name, &bytes)
                .map_err(|_| TaskRuntimeError::Uncertain)?;
            directory
                .sync_all()
                .map_err(|_| TaskRuntimeError::Uncertain)?;
            artifact_file::open_regular_file_at(directory, &name)
                .map_err(|_| TaskRuntimeError::Uncertain)
        })?;
        let task_id = record.task_id.clone();
        let ownership = Self {
            scope,
            bindings: BTreeMap::from([(
                task_id,
                TaskBinding {
                    record,
                    name,
                    file,
                    bytes,
                    material: held,
                },
            )]),
        };
        ownership.revalidate()?;
        Ok(ownership)
    }

    fn recover(
        scope: &TaskResourceRecoveryScope,
        site: &str,
        deadline: &Deadline,
    ) -> Result<Self, TaskRuntimeError> {
        let scope = scope.retain()?;
        let bindings = scope.with_directory(|directory| {
            let mut bindings = BTreeMap::new();
            for name in artifact_file::directory::names(directory)
                .map_err(|_| TaskRuntimeError::Uncertain)?
            {
                deadline
                    .remaining()
                    .map_err(|_| TaskRuntimeError::Deadline)?;
                if !name.as_encoded_bytes().starts_with(PREFIX.as_bytes()) {
                    continue;
                }
                let name = name.to_str().ok_or(TaskRuntimeError::Identity)?.to_owned();
                let task_id = name
                    .strip_prefix(PREFIX)
                    .and_then(|name| name.strip_suffix(SUFFIX))
                    .ok_or(TaskRuntimeError::Identity)?;
                if binding_name(task_id)? != name {
                    return Err(TaskRuntimeError::Identity);
                }
                let file = artifact_file::open_regular_file_at(directory, &name)
                    .map_err(|_| TaskRuntimeError::Uncertain)?;
                let bytes = read_private(&file)?;
                let record: Binding =
                    serde_json::from_slice(&bytes).map_err(|_| TaskRuntimeError::Identity)?;
                if record.schema != SCHEMA
                    || record.execution != *scope.execution()
                    || record.role != scope.role()
                    || record.task_id != task_id
                    || record.site != site
                    || record.resource
                        != format!("aiperf-task-{}-{}", record.run_label, record.task_id)
                    || EnvLabel::new(record.run_label.clone()).is_err()
                {
                    return Err(TaskRuntimeError::Identity);
                }
                material::ensure_role_unexposed(directory, &record.material)?;
                let material = HeldMaterial::recover(&record.material)?;
                if bindings
                    .insert(
                        record.task_id.clone(),
                        TaskBinding {
                            record,
                            name,
                            file,
                            bytes,
                            material,
                        },
                    )
                    .is_some()
                {
                    return Err(TaskRuntimeError::Identity);
                }
            }
            Ok(bindings)
        })?;
        let ownership = Self { scope, bindings };
        ownership.revalidate()?;
        Ok(ownership)
    }

    pub(super) fn validate_admission_scope(
        &self,
        scope: &TaskResourceAdmissionScope,
    ) -> Result<(), TaskRuntimeError> {
        if self.scope.execution() != scope.execution() || self.scope.role() != scope.role() {
            return Err(TaskRuntimeError::Identity);
        }
        let requested = scope.with_directory(FileIdentity::of)?;
        let original = self.scope.with_directory(FileIdentity::of)?;
        if requested != original {
            return Err(TaskRuntimeError::Identity);
        }
        self.revalidate()
    }

    /// Recheck actual original journal, immutable binding files and material.
    /// This is not an atomic exclusion guarantee against a same-UID operator.
    pub fn revalidate(&self) -> Result<(), TaskRuntimeError> {
        self.scope.with_directory(|directory| {
            for binding in self.bindings.values() {
                material::ensure_role_unexposed(directory, &binding.record.material)?;
                let named = artifact_file::open_regular_file_at(directory, &binding.name)
                    .map_err(|_| TaskRuntimeError::Uncertain)?;
                if FileIdentity::of(&named)? != FileIdentity::of(&binding.file)?
                    || read_private(&named)? != binding.bytes
                {
                    return Err(TaskRuntimeError::Identity);
                }
                binding.material.revalidate(&binding.record.material)?;
            }
            Ok(())
        })
    }
}

fn binding_name(task_id: &str) -> Result<String, TaskRuntimeError> {
    if !super::is_name_token(task_id) || task_id.len() > super::MAX_TASK_ID_LEN {
        return Err(TaskRuntimeError::Identity);
    }
    Ok(format!("{PREFIX}{task_id}{SUFFIX}"))
}

/// Cleanup-only provider, retaining actual ownership with an empty prepared map.
/// It cannot admit/start a task, reconstruct a runtime or grant command authority.
pub struct DockerTaskCleanup<'a> {
    mechanism: &'a DockerTaskMechanism,
    ownership: OriginalDockerRunOwnership,
    deadline: Deadline,
}

impl DockerTaskMechanism {
    /// Qualify a NEW real connection and existing original protected bindings.
    /// An unrecorded binding/site is never repaired from journal identities.
    pub async fn qualify_cleanup<'a>(
        &'a self,
        scope: &TaskResourceRecoveryScope,
        deadline: &Deadline,
    ) -> Result<DockerTaskCleanup<'a>, TaskRuntimeError> {
        let remaining = deadline
            .remaining()
            .map_err(|_| TaskRuntimeError::Deadline)?;
        let connection = timeout(&self.clock, nanos(remaining), self.qualified_connection())
            .await
            .map_err(|_| TaskRuntimeError::Deadline)??;
        let ownership = OriginalDockerRunOwnership::recover(scope, &connection.site, deadline)?;
        deadline
            .remaining()
            .map_err(|_| TaskRuntimeError::Deadline)?;
        Ok(DockerTaskCleanup {
            mechanism: self,
            ownership,
            deadline: deadline.clone(),
        })
    }
}

impl TaskResourceCleanupBackend for DockerTaskCleanup<'_> {
    fn delete<'a>(
        &'a self,
        target: TaskResourceCleanupTarget<'a>,
    ) -> LocalBoxFuture<'a, Result<DeletionObservation, TaskRuntimeError>> {
        Box::pin(async move {
            self.ownership.revalidate()?;
            let remaining = self
                .deadline
                .remaining()
                .map_err(|_| TaskRuntimeError::Deadline)?;
            let result = timeout(&self.mechanism.clock, nanos(remaining), async {
                let identity = target.identity();
                let binding = self
                    .ownership
                    .bindings
                    .get(&identity.task_id)
                    .ok_or(TaskRuntimeError::Identity)?;
                if target.execution() != self.ownership.scope.execution()
                    || target.role() != self.ownership.scope.role()
                    || identity.backend != DOCKER_TASK_BACKEND
                    || identity.site != binding.record.site
                    || identity.resource != binding.record.resource
                    || identity.container != identity.resource
                    || identity.container_generation.is_some()
                {
                    return Err(TaskRuntimeError::Identity);
                }
                // An empty-generation create can still be in flight after a crash.
                // A name-only absence cannot prove no later daemon-side effect.
                if identity.generation.is_empty() {
                    return Err(TaskRuntimeError::Uncertain);
                }
                if !crate::model::wire::image::is_sha256_hex(&identity.generation) {
                    return Err(TaskRuntimeError::Identity);
                }
                if let Some(record) = self
                    .mechanism
                    .inspect_container(&identity.generation)
                    .await?
                {
                    if record.id != identity.generation
                        || record.task_label.as_deref() != Some(identity.task_id.as_str())
                        || record.run_label.as_deref() != Some(binding.record.run_label.as_str())
                        || (target.is_current() && record.name != format!("/{}", identity.resource))
                    {
                        return Err(TaskRuntimeError::Identity);
                    }
                    verify_image_identity(&identity.image, &record)?;
                    binding
                        .material
                        .verify_mounts(&binding.record.material, &record.mounts)?;
                    self.ownership.revalidate()?;
                    let removed = self
                        .mechanism
                        .run_cli(
                            &["rm", "--force", "--volumes", &identity.generation],
                            MAX_DIAGNOSTIC_BYTES,
                        )
                        .await?;
                    if !removed.status.success()
                        && !outcome_reports_absent(&removed, &identity.generation)
                    {
                        return Err(TaskRuntimeError::Transport);
                    }
                }
                Ok(DeletionObservation {
                    is_absent: self
                        .mechanism
                        .inspect_container(&identity.generation)
                        .await?
                        .is_none(),
                })
            })
            .await
            .map_err(|_| TaskRuntimeError::Deadline);
            self.ownership.revalidate()?;
            result?
        })
    }
}

fn nanos(duration: std::time::Duration) -> i64 {
    i64::try_from(duration.as_nanos()).unwrap_or(i64::MAX)
}
