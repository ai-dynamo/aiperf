// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Harbor reference resolution without task downloads or execution ownership.

pub mod snapshot;

use std::collections::{HashMap, HashSet};

use crate::model::wire::dataset::{
    DatasetFile, DatasetLockError, DatasetMetric, DatasetProvenance, DatasetRelease,
    DatasetReleaseMember, DatasetTaskSource,
};
use crate::source::hub::{HubClient, HubError, models::LegacyDataset, transport::HubTransport};

/// Resolution errors retain the owning boundary without exposing remote response bodies.
#[derive(Debug)]
pub enum RegistryError {
    /// Native Hub transport/protocol failure.
    Hub(HubError),
    /// Invalid resolved immutable metadata.
    Contract(DatasetLockError),
    /// Requested version does not exist.
    NotFound,
    /// Authored source is unavailable or cannot be represented honestly.
    Source(&'static str),
    /// An offline request found no validated snapshot for the exact selector.
    OfflineSnapshotMissing {
        /// The exact selector the operator requested.
        selector: String,
        /// The cache root searched, when the store can name one.
        location: Option<String>,
    },
    /// Harbor refuses a dataset containing inaccessible task edges.
    InaccessibleTasks(usize),
}
impl std::fmt::Display for RegistryError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Hub(error) => error.fmt(f),
            Self::Contract(error) => error.fmt(f),
            Self::NotFound => f.write_str("Harbor dataset/version not found"),
            Self::Source(reason) => write!(f, "Harbor dataset source: {reason}"),
            Self::OfflineSnapshotMissing { selector, location } => match location {
                Some(location) => write!(
                    f,
                    "Harbor dataset source: --offline: no validated cached snapshot for selector \
                     '{selector}' under {location}; run once online to populate the cache"
                ),
                None => write!(
                    f,
                    "Harbor dataset source: --offline: no validated cached snapshot for selector \
                     '{selector}'; run once online to populate the cache"
                ),
            },
            Self::InaccessibleTasks(count) => {
                write!(f, "Harbor dataset contains {count} inaccessible tasks")
            }
        }
    }
}
impl std::error::Error for RegistryError {}
impl From<HubError> for RegistryError {
    fn from(error: HubError) -> Self {
        Self::Hub(error)
    }
}
impl From<DatasetLockError> for RegistryError {
    fn from(error: DatasetLockError) -> Self {
        Self::Contract(error)
    }
}

/// Metadata plus user-visible notices; no field claims task acquisition.
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResolvedDataset {
    /// Complete immutable ordered membership.
    pub release: DatasetRelease,
    /// Authored description, not part of task execution identity.
    pub description: String,
    /// Yanked-version and exact-duplicate notices, matching Harbor's consumption policy.
    pub warnings: Vec<String>,
}

/// Resolves mutable Git refs once; the source owner supplies sanitized Git custody.
pub trait GitRefResolver {
    /// Returns a full commit object identity, never an unresolved ref.
    fn resolve(&mut self, url: &str, reference: &str) -> Result<String, RegistryError>;
}

/// Selects Harbor's default version: head, greatest PEP 440 version, then lexical max.
/// Equivalent parsed versions retain the first upstream spelling.
pub fn default_version(versions: &[String]) -> Result<&str, RegistryError> {
    if versions.iter().any(|version| version == "head") {
        return Ok("head");
    }
    versions
        .iter()
        .filter_map(|version| {
            version
                .parse::<pep440_rs::Version>()
                .ok()
                .map(|parsed| (parsed, version.as_str()))
        })
        .reduce(|best, candidate| {
            if candidate.0 > best.0 {
                candidate
            } else {
                best
            }
        })
        .map(|(_, version)| version)
        .or_else(|| versions.iter().map(String::as_str).max())
        .ok_or(RegistryError::NotFound)
}

/// Resolves namespaced references through the package service, as in Harbor.
/// Bare names use the legacy service; neither route silently falls back.
pub fn resolve<T: HubTransport>(
    hub: &HubClient<T>,
    reference: &str,
    refs: &mut impl GitRefResolver,
) -> Result<ResolvedDataset, RegistryError> {
    let (name, requested) = reference
        .split_once('@')
        .map_or((reference, None), |(name, version)| (name, Some(version)));
    if name.contains('/') {
        return resolve_package(hub, name, requested.unwrap_or("latest"));
    }
    let versions = if requested.is_none() {
        hub.legacy_versions(name)?
    } else {
        Vec::new()
    };
    let version = match requested {
        Some(version) => version,
        None => default_version(&versions)?,
    };
    let dataset = hub.legacy_dataset(name, version)?;
    resolve_legacy(dataset, hub.legacy_service().as_str(), refs)
}

/// Converts the oracle's exact-tuple-deduplicated Git membership into immutable metadata.
pub fn resolve_legacy(
    dataset: LegacyDataset,
    service: &str,
    refs: &mut impl GitRefResolver,
) -> Result<ResolvedDataset, RegistryError> {
    let mut seen = HashSet::new();
    let mut pins = HashMap::new();
    let mut members = Vec::new();
    let mut duplicate_count = 0;
    for task in dataset.tasks {
        let key = (
            task.name.clone(),
            task.git_url.clone(),
            task.git_commit_id.clone(),
            task.path.clone(),
        );
        if !seen.insert(key) {
            duplicate_count += 1;
            continue;
        }
        let url = task
            .git_url
            .ok_or(RegistryError::Source("remote task has no Git repository"))?;
        let path = normalize_git_path(&task.path)?;
        // Preserve authored spelling (including None) before acquisition pins the ref.
        let root_filter_name = (path == ".").then(|| {
            crate::model::wire::import::source_name::git_task_cache_name(
                &url,
                task.git_commit_id.as_deref(),
                &path,
            )
        });
        let reference = task.git_commit_id.as_deref().unwrap_or("HEAD");
        let commit = if matches!(reference.len(), 40 | 64)
            && reference.bytes().all(|byte| byte.is_ascii_hexdigit())
        {
            reference.to_ascii_lowercase()
        } else {
            let key = (url.clone(), reference.to_owned());
            if let Some(pin) = pins.get(&key) {
                String::clone(pin)
            } else {
                let pin = refs.resolve(&url, reference)?;
                pins.insert(key, pin.clone());
                pin
            }
        };
        let ordinal = u32::try_from(members.len())
            .map_err(|_| RegistryError::Source("membership exceeds ordinal representation"))?;
        members.push(DatasetReleaseMember {
            ordinal,
            name: task.name,
            source: DatasetTaskSource::Git { url, commit, path },
            root_filter_name,
        });
    }
    let release = DatasetRelease::new(
        dataset.name,
        dataset.version,
        DatasetProvenance::Hub {
            service: service.to_owned(),
        },
        members,
        Vec::new(),
        dataset
            .metrics
            .into_iter()
            .map(|metric| DatasetMetric {
                name: metric.name,
                kwargs: metric.kwargs,
            })
            .collect(),
    )?;
    Ok(ResolvedDataset {
        release,
        description: dataset.description.unwrap_or_default(),
        warnings: if duplicate_count == 0 {
            Vec::new()
        } else {
            vec![format!(
                "Ignored {duplicate_count} exact duplicate Harbor task entries"
            )]
        },
    })
}

fn normalize_git_path(path: &str) -> Result<String, RegistryError> {
    if path.starts_with('/') || path.contains(['\\', ':']) {
        return Err(RegistryError::Source("unsafe Git task path"));
    }
    let mut parts = Vec::new();
    for part in path.split('/') {
        match part {
            "" | "." => {}
            ".." => {
                if parts.pop().is_none() {
                    return Err(RegistryError::Source("escaping Git task path"));
                }
            }
            _ => parts.push(part),
        }
    }
    Ok(if parts.is_empty() {
        ".".to_owned()
    } else {
        parts.join("/")
    })
}

fn resolve_package<T: HubTransport>(
    hub: &HubClient<T>,
    name: &str,
    reference: &str,
) -> Result<ResolvedDataset, RegistryError> {
    let dataset = hub.package_dataset(name, reference)?;
    let unavailable = dataset
        .tasks
        .iter()
        .filter(|edge| edge.task_version.is_none())
        .count();
    if unavailable != 0 {
        return Err(RegistryError::InaccessibleTasks(unavailable));
    }
    let mut members = Vec::new();
    for edge in dataset.tasks {
        let task = edge
            .task_version
            .ok_or(RegistryError::InaccessibleTasks(1))?;
        let ordinal = u32::try_from(members.len())
            .map_err(|_| RegistryError::Source("membership exceeds ordinal representation"))?;
        members.push(DatasetReleaseMember {
            ordinal,
            name: task.package.name.clone(),
            source: DatasetTaskSource::Package {
                name: format!("{}/{}", task.package.org.name, task.package.name),
                content_hash: task.content_hash,
            },
            root_filter_name: None,
        });
    }
    let warnings = if dataset.version.yanked_at.is_some() {
        vec![format!(
            "Dataset {name}@{reference} is yanked{}",
            dataset
                .version
                .yanked_reason
                .as_deref()
                .map(|reason| format!(": {reason}"))
                .unwrap_or_default()
        )]
    } else {
        Vec::new()
    };
    let release = DatasetRelease::new(
        dataset.name,
        format!("sha256:{}", dataset.version.content_hash),
        DatasetProvenance::Package {
            service: hub.package_service().as_str().to_owned(),
            content_hash: dataset.version.content_hash,
            revision: dataset.version.revision,
        },
        members,
        dataset
            .files
            .into_iter()
            .map(|file| DatasetFile {
                path: file.path,
                storage_path: file.storage_path,
                content_hash: file.content_hash,
            })
            .collect(),
        Vec::new(),
    )?;
    Ok(ResolvedDataset {
        release,
        description: dataset.version.description.unwrap_or_default(),
        warnings,
    })
}
