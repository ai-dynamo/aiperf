// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Strict, metadata-only locks for an exact Git-backed Harbor registry release:
//! the resolution behavior that reads pinned registry bytes into the lock
//! values owned by `crate::model::wire::import::registry`.
//!
//! Acceptance follows the pinned Harbor oracle: authored
//! registry rows may carry dataset-level metrics and unknown fields, task paths are
//! normalized lexically, commit ids are 40- or 64-digit hex of either case, and Git
//! URLs keep every network form Harbor clones (https/http/ssh/git and scp-like, any
//! host or port). HTTP userinfo stays in an invocation-private authority owner;
//! the lock stores its redacted identity plus opaque root naming context only
//! when redaction would otherwise lose it. SSH usernames remain public identity. Local-authority forms (`file://`, bare paths) are refused so a
//! shared registry identity cannot borrow the runner's filesystem. AIPerf's own
//! additions beyond the oracle are the exactness of a pinned lock (every member
//! names a full commit) and this artifact's digest; Harbor's mutable ref resolution
//! and local/package task rows remain out of scope for this seam. Duplicate
//! (name, version) release rows follow the designated JSON backend,
//! which keys `datasets[name][version]` by dict assignment:
//! the last row wins. Member names and paths need not be unique: each pinned
//! member retains its original ordinal, and name selectors match every member
//! carrying that authored label.

use std::collections::BTreeMap;

use serde::Deserialize;
use serde_json::value::RawValue;
use sha2::{Digest, Sha256};

use crate::model::wire::import::registry::{
    DuplicateKeys, HarborDatasetMetadataLockV1, HarborMetricConfig, HarborMetricType,
    HarborRegistryLockError, HarborRegistryMember, canonical_json, normalize_task_path,
    redact_git_url, validate_commit,
};
use crate::model::wire::import::source_transport::HarborGitTransport;

use super::source_transport::{HarborGitCredentials, HarborRegistryResolution};

/// The oracle ignores extra fields only in authored metric configurations, not in
/// AIPerf's persisted lock contract.
#[derive(Deserialize)]
struct RegistryMetricConfig {
    #[serde(rename = "type", default)]
    metric_type: HarborMetricType,
    #[serde(default)]
    kwargs: BTreeMap<String, Box<RawValue>>,
}

/// One authored Harbor `registry.json` release row (`DatasetSpec`). Like the
/// oracle's pydantic model, unknown fields are ignored rather than refused.
#[derive(Deserialize)]
struct RegistryRelease {
    name: String,
    version: String,
    /// Authored description; read by serde but not carried into the metadata lock,
    /// whose identity covers only execution-relevant metadata.
    #[serde(rename = "description")]
    _description: String,
    tasks: Vec<RegistryTask>,
    #[serde(default)]
    metrics: Vec<RegistryMetricConfig>,
}

/// One authored Harbor registry task row (`RegistryTaskId`). The pinned lock
/// requires the Git forms; oracle rows without `git_url`/`git_commit_id` (local or
/// ref-resolved tasks) are refused at this seam, not silently coerced.
#[derive(Deserialize)]
struct RegistryTask {
    name: String,
    git_url: String,
    git_commit_id: String,
    path: String,
}

/// Resolves `NAME[@VERSION]` from pinned registry bytes before task acquisition.
/// Bare names follow Harbor: head first, then greatest PEP 440 version, else lexical maximum.
pub fn resolve_metadata_lock_reference(
    bytes: &[u8],
    registry_git_url: &str,
    registry_git_commit: &str,
    reference: &str,
) -> Result<HarborDatasetMetadataLockV1, HarborRegistryLockError> {
    resolve_reference(bytes, registry_git_url, registry_git_commit, reference)
        .map(|resolved| resolved.metadata)
}

/// Resolve one release from exact pinned `registry.json` bytes without fetching any task.
pub fn resolve_metadata_lock(
    bytes: &[u8],
    registry_git_url: &str,
    registry_git_commit: &str,
    name: &str,
    version: &str,
) -> Result<HarborDatasetMetadataLockV1, HarborRegistryLockError> {
    resolve_release(
        bytes,
        registry_git_url,
        registry_git_commit,
        decode_registry(bytes)?,
        name,
        version,
    )
    .map(|resolved| resolved.metadata)
}

pub(super) fn resolve_reference(
    bytes: &[u8],
    registry_git_url: &str,
    registry_git_commit: &str,
    reference: &str,
) -> Result<HarborRegistryResolution, HarborRegistryLockError> {
    let releases = decode_registry(bytes)?;
    if let Some((name, version)) = reference.split_once('@') {
        return resolve_release(
            bytes,
            registry_git_url,
            registry_git_commit,
            releases,
            name,
            version,
        );
    }
    let versions = releases
        .iter()
        .filter(|release| release.name == reference)
        .map(|release| release.version.as_str())
        .collect::<Vec<_>>();
    let selected = if versions.contains(&"head") {
        Some("head")
    } else {
        versions
            .iter()
            .filter_map(|version| {
                version
                    .parse::<pep440_rs::Version>()
                    .ok()
                    .map(|parsed| (parsed, *version))
            })
            .reduce(|best, candidate| {
                if candidate.0 > best.0 {
                    candidate
                } else {
                    best
                }
            })
            .map(|(_, version)| version)
            .or_else(|| versions.iter().copied().max())
    }
    .ok_or(HarborRegistryLockError::ReleaseNotFound)?
    .to_owned();
    resolve_release(
        bytes,
        registry_git_url,
        registry_git_commit,
        releases,
        reference,
        &selected,
    )
}

fn resolve_release(
    bytes: &[u8],
    registry_git_url: &str,
    registry_git_commit: &str,
    releases: Vec<RegistryRelease>,
    name: &str,
    version: &str,
) -> Result<HarborRegistryResolution, HarborRegistryLockError> {
    let registry_git_url = redact_git_url(registry_git_url)?;
    validate_commit(registry_git_commit)?;
    // JsonRegistryClient assigns datasets[name][version]: the last matching row wins.
    let release = releases
        .into_iter()
        .rev()
        .find(|release| release.name == name && release.version == version)
        .ok_or(HarborRegistryLockError::ReleaseNotFound)?;
    let mut credentials = HarborGitCredentials::default();
    let members = release
        .tasks
        .into_iter()
        .enumerate()
        .map(|(ordinal, task)| {
            validate_commit(&task.git_commit_id)?;
            let path = normalize_task_path(&task.path)?;
            let transport = HarborGitTransport::parse(&task.git_url)?;
            let root_default_task_name = (path == "." && transport.public_url() != task.git_url)
                .then(|| {
                    crate::model::wire::import::source_name::git_task_cache_name(
                        &task.git_url,
                        Some(&task.git_commit_id),
                        &path,
                    )
                });
            let git_url = transport.public_url().to_owned();
            credentials.retain(transport)?;
            Ok(HarborRegistryMember::not_acquired(
                u32::try_from(ordinal).map_err(|_| {
                    HarborRegistryLockError::Invalid("member ordinal representation")
                })?,
                task.name,
                git_url,
                task.git_commit_id,
                path,
                root_default_task_name,
            ))
        })
        .collect::<Result<Vec<_>, HarborRegistryLockError>>()?;
    let metadata = HarborDatasetMetadataLockV1::from_registry_fields(
        registry_git_url,
        registry_git_commit.to_owned(),
        format!("{:x}", Sha256::digest(bytes)),
        name.to_owned(),
        version.to_owned(),
        release
            .metrics
            .into_iter()
            .map(|metric| HarborMetricConfig {
                metric_type: metric.metric_type,
                kwargs: metric.kwargs,
            })
            .collect(),
        members,
    )?;
    Ok(HarborRegistryResolution {
        metadata,
        credentials,
    })
}

fn decode_registry(bytes: &[u8]) -> Result<Vec<RegistryRelease>, HarborRegistryLockError> {
    let decode = || -> Result<Vec<RegistryRelease>, serde_json::Error> {
        let value: Box<RawValue> = serde_json::from_slice(bytes)?;
        let canonical = canonical_json(&value, DuplicateKeys::LastWins)?;
        serde_json::from_str(canonical.get())
    };
    decode().map_err(|_| HarborRegistryLockError::InvalidRegistryJson)
}

#[cfg(test)]
mod tests {
    /// Resolution populates the root default-name context that
    /// `HarborRegistryMember::default_task_name` renders.
    #[test]
    fn registry_aliases_keep_the_normalized_git_source_default_name() {
        let revision = "a".repeat(40);
        let registry = serde_json::to_vec(&serde_json::json!([{
            "name": "root-names", "version": "1.0", "description": "source names",
            "tasks": [
                {"name": "first-label", "git_url": "https://example.org/harbor/tasks.git", "git_commit_id": revision, "path": "."},
                {"name": "second-label", "git_url": "https://example.org/harbor/tasks.git", "git_commit_id": revision, "path": "nested/.."},
                {"name": "third-label", "git_url": "https://example.org/harbor/tasks.git", "git_commit_id": revision, "path": "nested/task"}
            ]
        }])).unwrap();
        let metadata = super::resolve_metadata_lock(
            &registry,
            "https://example.org/registry.git",
            &revision,
            "root-names",
            "1.0",
        )
        .unwrap();
        assert_eq!(
            metadata.members()[0].default_task_name(),
            "hfyuPJBF4pwTYkW5dpi8hd"
        );
        assert_eq!(
            metadata.members()[1].default_task_name(),
            "hfyuPJBF4pwTYkW5dpi8hd"
        );
        assert_eq!(metadata.members()[2].default_task_name(), "task");
    }
}
