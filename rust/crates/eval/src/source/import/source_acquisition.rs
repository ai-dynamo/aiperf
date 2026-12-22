// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Ordered, bounded source-only acquisition from a validated registry metadata lock.

use std::collections::{HashMap, HashSet};

use aiperf_core::digest::artifact_digest::ArtifactDigest;

use super::{AcquiredSource, HarborSource, SourceAcquirer};
use crate::model::wire::import::{
    HarborDatasetMetadataLockV1, HarborImportError, HarborRegistryMember,
};

/// One task-tree source receipt; it does not attest publisher or executable package identity.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HarborAcquiredSourceRecord {
    /// Ordinal in the unchanged metadata lock.
    pub ordinal: u32,
    /// Original task name.
    pub name: String,
    /// Digest over the complete acquired tree, including non-executable files.
    pub source_digest: ArtifactDigest,
    /// Sum of retained file payload bytes, excluding archive and Git overhead.
    pub source_bytes: u64,
    /// Number of retained files and directories.
    pub source_entries: usize,
}

/// Acquires every member in order without retaining earlier task trees.
///
/// `repositories` maps exact locked URLs to caller-supplied local checkouts; matching a
/// URL string does not authenticate the checkout's upstream. The callback may stage a
/// tree in a private location; the caller owns rollback if a later member fails. Aggregate
/// limits cover retained tree contents, not transient Git listing bytes or subprocess time.
/// This owner constructs pinned Git task-manifest sources and requires a complete
/// `task.toml` tree from every acquirer, including caller-supplied implementations.
pub fn acquire_release_sources(
    lock: &HarborDatasetMetadataLockV1,
    repositories: &HashMap<String, String>,
    acquirer: &dyn SourceAcquirer,
    max_source_bytes: u64,
    max_source_entries: usize,
    mut on_source: impl FnMut(&HarborRegistryMember, &AcquiredSource) -> Result<(), HarborImportError>,
) -> Result<Vec<HarborAcquiredSourceRecord>, HarborImportError> {
    lock.to_json_bytes()
        .map_err(|error| HarborImportError::InvalidPackage(error.to_string()))?;
    if max_source_bytes == 0 || max_source_entries == 0 {
        return Err(HarborImportError::InvalidSource(
            "source acquisition budget",
        ));
    }
    let urls = lock
        .members()
        .iter()
        .map(HarborRegistryMember::git_url)
        .collect::<HashSet<_>>();
    if repositories.len() != urls.len()
        || urls.iter().any(|url| {
            repositories
                .get(*url)
                .is_none_or(|repository| repository.trim().is_empty())
        })
    {
        return Err(HarborImportError::InvalidSource("task repository mapping"));
    }

    let mut records = Vec::with_capacity(lock.members().len());
    let mut total_bytes = 0_u64;
    let mut total_entries = 0_usize;
    for member in lock.members() {
        let repository = repositories
            .get(member.git_url())
            .ok_or(HarborImportError::InvalidSource("task repository mapping"))?;
        let source = HarborSource::pinned_git(
            repository,
            member.git_commit_id(),
            format!("{}/task.toml", member.path()),
        )?;
        let acquired = acquirer.acquire_artifact(&source)?;
        if !acquired.is_tree() || acquired.primary_path() != "task.toml" {
            return Err(HarborImportError::InvalidPackage(
                "registry member must acquire a task.toml tree".to_owned(),
            ));
        }
        let (source_bytes, source_entries) = acquired.source_usage();
        total_bytes = total_bytes.checked_add(source_bytes).ok_or_else(|| {
            HarborImportError::InvalidPackage("release source byte budget exceeded".to_owned())
        })?;
        total_entries = total_entries.checked_add(source_entries).ok_or_else(|| {
            HarborImportError::InvalidPackage("release source entry budget exceeded".to_owned())
        })?;
        if total_bytes > max_source_bytes || total_entries > max_source_entries {
            return Err(HarborImportError::InvalidPackage(
                "release source budget exceeded".to_owned(),
            ));
        }
        on_source(member, &acquired)?;
        records.push(HarborAcquiredSourceRecord {
            ordinal: member.ordinal(),
            name: member.name().to_owned(),
            source_digest: acquired.source_digest(),
            source_bytes,
            source_entries,
        });
    }
    Ok(records)
}
