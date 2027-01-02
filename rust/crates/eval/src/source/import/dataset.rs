// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Acquisition behavior for executable Harbor dataset locks: member acquisition
//! and exact reacquisition over the lock values in `crate::model::wire::import`.

use std::collections::HashMap;

use crate::model::wire::import::{
    HarborDatasetLockV1, HarborDatasetMemberV1, HarborDatasetMetadataLockV1,
    HarborDatasetSourceLimits, HarborImportError,
};

use super::{HarborImporter, ImportedTask, SourceAcquirer, acquire_release_sources};

/// Acquires and normalizes every member before returning an executable lock or any task.
/// Exact URL mappings are operator provenance, not upstream authentication.
pub fn acquire_dataset_lock(
    metadata: HarborDatasetMetadataLockV1,
    repositories: &HashMap<String, String>,
    acquirer: &dyn SourceAcquirer,
    limits: HarborDatasetSourceLimits,
) -> Result<(HarborDatasetLockV1, Vec<ImportedTask>), HarborImportError> {
    let mut members = Vec::new();
    let mut tasks = Vec::new();
    acquire_release_sources(
        &metadata,
        repositories,
        acquirer,
        limits.bytes,
        limits.entries,
        |member, acquired| {
            let source = super::HarborSource::pinned_git(
                repositories.get(member.git_url()).ok_or_else(|| {
                    HarborImportError::InvalidPackage("repository mapping".to_owned())
                })?,
                member.git_commit_id(),
                format!("{}/task.toml", member.path()),
            )?;
            let harbor_sha256 = acquired.harbor_sha256()?;
            let default_task_name = member.default_task_name();
            let imported = HarborImporter::import_acquired(
                &source,
                acquired.clone(),
                Some(&default_task_name),
            )?;
            members.push(HarborDatasetMemberV1 {
                ordinal: member.ordinal(),
                name: member.name().to_owned(),
                harbor_sha256,
                source_digest: imported.report.source_digest.clone(),
                normalized_package_digest: imported.report.normalized_digest.clone(),
            });
            tasks.push(imported);
            Ok(())
        },
    )?;
    let lock = HarborDatasetLockV1::from_acquired_members(metadata, members)?;
    Ok((lock, tasks))
}

/// Reacquires all exact locked commits and refuses changed source or executable identities.
pub fn reacquire_dataset_lock(
    lock: &HarborDatasetLockV1,
    repositories: &HashMap<String, String>,
    acquirer: &dyn SourceAcquirer,
    limits: HarborDatasetSourceLimits,
) -> Result<Vec<ImportedTask>, HarborImportError> {
    lock.to_json_bytes()?;
    let (observed, tasks) =
        acquire_dataset_lock(lock.metadata().clone(), repositories, acquirer, limits)?;
    if observed != *lock {
        return Err(HarborImportError::InvalidPackage(
            "locked member source/package digest mismatch".to_owned(),
        ));
    }
    Ok(tasks)
}
