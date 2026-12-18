// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Upstream-facing DTOs. Unknown upstream fields remain forward-compatible as in Harbor.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// A discovered dataset, before task source acquisition.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DatasetSummary {
    /// Bare legacy name or org/name package reference.
    pub name: String,
    /// Exact legacy version, or absent until a package version is resolved.
    pub version: Option<String>,
    /// Authored description when supplied by the service.
    pub description: String,
    /// Published task count, if available without resolving a package.
    pub task_count: Option<usize>,
}

/// One legacy registry task. Optional Git fields retain Harbor's inheritance semantics.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LegacyTask {
    /// Authored task name, without an ASCII-only restriction.
    pub name: String,
    /// Source repository, or absent for a local/inherited source.
    #[serde(default)]
    pub git_url: Option<String>,
    /// SHA or unresolved ref to pin before executable locking.
    #[serde(default)]
    pub git_commit_id: Option<String>,
    /// Authored repository-relative task path.
    pub path: String,
}

/// Authored metric metadata in either the RPC or JSON-registry spelling.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Metric {
    /// Upstream metric identifier.
    #[serde(alias = "type", alias = "metric_name")]
    pub name: String,
    /// Authored arguments.
    #[serde(default)]
    pub kwargs: BTreeMap<String, serde_json::Value>,
}

/// One complete bare-name release returned by the live legacy Hub.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LegacyDataset {
    /// Exact dataset name.
    pub name: String,
    /// Exact resolved version.
    pub version: String,
    /// Optional authored description.
    #[serde(default)]
    pub description: Option<String>,
    /// Registry order, before exact-tuple deduplication by the resolver.
    #[serde(default)]
    pub tasks: Vec<LegacyTask>,
    /// Authored metrics; never silently discarded by execution.
    #[serde(default)]
    pub metrics: Vec<Metric>,
}

/// Package organization identity.
#[derive(Clone, Debug, Deserialize)]
pub struct Organization {
    /// Exact organization spelling.
    pub name: String,
}

/// Package identity nested in version and membership responses.
#[derive(Clone, Debug, Deserialize)]
pub struct PackageIdentity {
    /// Package-local name.
    pub name: String,
    /// Owning organization.
    pub org: Organization,
}

/// Resolved dataset-version metadata. Extra upstream fields remain tolerated.
#[derive(Clone, Debug, Deserialize)]
pub struct DatasetVersion {
    /// Immutable version row identity.
    pub id: String,
    /// Registry-asserted dataset content SHA-256.
    pub content_hash: String,
    /// Monotonic revision when present.
    pub revision: Option<u64>,
    /// Authored description.
    pub description: Option<String>,
    /// Yanked versions are still readable, with a warning.
    pub yanked_at: Option<String>,
    /// Upstream yanking explanation.
    pub yanked_reason: Option<String>,
}

/// One visible task version in a dataset membership edge.
#[derive(Clone, Debug, Deserialize)]
pub struct TaskVersion {
    /// Registry-asserted task content SHA-256.
    pub content_hash: String,
    /// Namespaced package identity.
    pub package: PackageIdentity,
}

/// A membership edge, including a redacted inaccessible task when present.
#[derive(Clone, Debug, Deserialize)]
pub struct DatasetTaskEdge {
    /// Stable ordering key used by Harbor's paginated query.
    pub task_version_id: String,
    /// Absent when the caller cannot access the referenced task.
    pub task_version: Option<TaskVersion>,
}

/// One dataset-level file in package storage.
#[derive(Clone, Debug, Deserialize)]
pub struct DatasetFile {
    /// Dataset-relative filename.
    pub path: String,
    /// Bucket-relative source location.
    pub storage_path: String,
    /// Registry-asserted file-byte SHA-256.
    pub content_hash: String,
}

/// A task digest resolved to its immutable storage object.
#[derive(Clone, Debug, Deserialize)]
pub struct TaskArchive {
    /// Version row identity.
    pub id: String,
    /// Bucket-relative tar.gz archive path.
    pub archive_path: String,
    /// Registry-asserted uncompressed task-content identity.
    pub content_hash: String,
    /// Monotonic revision when present.
    pub revision: Option<u64>,
    /// Yanked versions remain downloadable.
    pub yanked_at: Option<String>,
    /// Upstream yanking explanation.
    pub yanked_reason: Option<String>,
}

/// Complete package dataset metadata; task archives have not been fetched.
pub struct PackageDataset {
    /// Exact org/name requested from the package service.
    pub name: String,
    /// Resolved tag/revision/digest row.
    pub version: DatasetVersion,
    /// Every ordered membership edge, including inaccessible ones.
    pub tasks: Vec<DatasetTaskEdge>,
    /// Dataset-level files.
    pub files: Vec<DatasetFile>,
}
