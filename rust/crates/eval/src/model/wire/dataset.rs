// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Source-neutral Harbor releases and executable locks for acquired selections.
//!
//! Resolution pins the complete ordered membership without claiming that task
//! content has been acquired. An executable lock additionally binds an exact
//! selection to computed source and normalized-package identities.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashSet};

use aiperf_core::digest::artifact_digest::ArtifactDigest;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use url::Url;

const SCHEMA: &str = "harbor-dataset-lock-v2";

/// A refusal at the resolved-release or acquired-selection boundary.
#[derive(Debug)]
pub enum DatasetLockError {
    /// Malformed or structurally inconsistent input.
    Invalid(&'static str),
    /// Recorded content differs from the canonical identity.
    Integrity,
}

impl std::fmt::Display for DatasetLockError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Invalid(reason) => write!(f, "invalid Harbor dataset lock: {reason}"),
            Self::Integrity => f.write_str("Harbor dataset lock integrity mismatch"),
        }
    }
}

impl std::error::Error for DatasetLockError {}

type Result<T> = std::result::Result<T, DatasetLockError>;

/// The registry authority and immutable resolution recorded for a release.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum DatasetProvenance {
    /// An anonymous legacy Hub response, pinned by the release digest.
    Hub {
        /// HTTPS service origin, never a credential-bearing URL.
        service: String,
    },
    /// A namespaced package pinned by its registry-asserted content identity.
    Package {
        /// HTTPS package service origin.
        service: String,
        /// Resolved dataset version content SHA-256, without a prefix.
        content_hash: String,
        /// Monotonic upstream revision when the registry supplies one.
        revision: Option<u64>,
    },
}

/// An immutable task source; neither variant contains a local cache path.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum DatasetTaskSource {
    /// A task tree at an exact commit and repository-relative directory.
    Git {
        /// Original HTTPS task repository URL.
        url: String,
        /// Resolved full lowercase Git commit.
        commit: String,
        /// Repository-relative task directory.
        path: String,
    },
    /// A content-addressed task in the package registry.
    Package {
        /// Exact org/name package identity.
        name: String,
        /// Registry-asserted task content SHA-256, not the archive SHA-256.
        content_hash: String,
    },
}

/// One member in the complete resolved release, before acquisition.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DatasetReleaseMember {
    /// Original zero-based registry ordinal.
    pub ordinal: u32,
    /// Safe task-local name, not a namespaced package reference.
    pub name: String,
    /// Immutable source identity.
    pub source: DatasetTaskSource,
    /// Authored GitTaskId-derived directory identity for a repository-root filter.
    /// Kept separately because acquisition pins normalize or replace the authored ref.
    /// Absent in older external snapshots; omitted bytes retain their original digest.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub root_filter_name: Option<String>,
}

impl DatasetReleaseMember {
    /// Selectable identity, independent of safe execution and artifact names.
    ///
    /// Root Git members use their authored GitTaskId-derived directory name.
    /// Older snapshots lack that context and use a resolved-source-derived fallback;
    /// callers must disclose that weaker provenance with [`Self::uses_resolved_root_filter_name`].
    pub fn filter_name(&self) -> Cow<'_, str> {
        match &self.source {
            DatasetTaskSource::Package { name, .. } => Cow::Borrowed(name.as_str()),
            DatasetTaskSource::Git { url, commit, path } if path == "." => {
                self.root_filter_name.as_deref().map_or_else(
                    || {
                        Cow::Owned(
                            crate::model::wire::import::source_name::git_task_cache_name(
                                url,
                                Some(commit),
                                path,
                            ),
                        )
                    },
                    Cow::Borrowed,
                )
            }
            DatasetTaskSource::Git { path, .. } => Cow::Borrowed(
                std::path::Path::new(path)
                    .file_name()
                    .and_then(|name| name.to_str())
                    .unwrap_or(""),
            ),
        }
    }

    /// Whether a root filter uses a resolved-source fallback without authored context.
    pub fn uses_resolved_root_filter_name(&self) -> bool {
        matches!(&self.source, DatasetTaskSource::Git { path, .. } if path == ".")
            && self.root_filter_name.is_none()
    }
}

/// A dataset-level file retained independently from task content.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DatasetFile {
    /// Dataset-relative output path.
    pub path: String,
    /// Package bucket-relative source path.
    pub storage_path: String,
    /// Registry-asserted file-byte SHA-256.
    pub content_hash: String,
}

/// Authored dataset metric metadata; consumers must not silently discard it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DatasetMetric {
    /// Upstream metric identifier.
    pub name: String,
    /// Authored metric arguments in stable key order.
    pub kwargs: BTreeMap<String, serde_json::Value>,
}

/// Complete resolved membership, with no assertion of downloaded task content.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DatasetRelease {
    name: String,
    version: String,
    provenance: DatasetProvenance,
    members: Vec<DatasetReleaseMember>,
    files: Vec<DatasetFile>,
    metrics: Vec<DatasetMetric>,
    digest_sha256: String,
}

impl DatasetRelease {
    /// Seals admitted membership and registry provenance without acquiring tasks.
    pub fn new(
        name: String,
        version: String,
        provenance: DatasetProvenance,
        members: Vec<DatasetReleaseMember>,
        files: Vec<DatasetFile>,
        metrics: Vec<DatasetMetric>,
    ) -> Result<Self> {
        let mut release = Self {
            name,
            version,
            provenance,
            members,
            files,
            metrics,
            digest_sha256: String::new(),
        };
        release.validate()?;
        release.digest_sha256 = release.compute_digest()?;
        Ok(release)
    }

    /// Exact resolved dataset identity.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Resolved release version or package content reference.
    pub fn version(&self) -> &str {
        &self.version
    }

    /// Original registry authority and resolution evidence.
    pub fn provenance(&self) -> &DatasetProvenance {
        &self.provenance
    }

    /// Complete ordered membership, including tasks not selected for acquisition.
    pub fn members(&self) -> &[DatasetReleaseMember] {
        &self.members
    }

    /// Declared dataset-level files.
    pub fn files(&self) -> &[DatasetFile] {
        &self.files
    }

    /// Authored metrics, not an instruction to execute downloaded host code.
    pub fn metrics(&self) -> &[DatasetMetric] {
        &self.metrics
    }

    /// Source-neutral resolved metadata identity.
    pub fn digest_sha256(&self) -> &str {
        &self.digest_sha256
    }

    /// Reopens an integrity-checked bounded resolved snapshot entirely offline.
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self> {
        let release: Self = decode(bytes)?;
        release.verify()?;
        Ok(release)
    }

    /// Encodes an integrity-checked snapshot for atomic cache publication.
    pub fn to_json_bytes(&self) -> Result<Vec<u8>> {
        self.verify()?;
        encode(self)
    }

    /// Selects exact ordered members, preserving same-name distinct sources and first-N limits.
    pub fn select_ordinals(
        &self,
        ordinals: &[u32],
        sample: Option<usize>,
    ) -> Result<DatasetSelection> {
        self.verify()?;
        if ordinals.windows(2).any(|pair| pair[0] >= pair[1])
            || ordinals
                .iter()
                .any(|ordinal| *ordinal as usize >= self.members.len())
        {
            return Err(invalid("selected member ordinals"));
        }
        let mut ordinals = ordinals.to_vec();
        if let Some(count) = sample {
            if count == 0 || count > ordinals.len() {
                return Err(invalid("sample count"));
            }
            ordinals.sort_by_cached_key(|ordinal| {
                let mut hash = Sha256::new();
                hash.update(b"aiperf:harbor-dataset-sample-v2\0");
                hash.update(self.digest_sha256.as_bytes());
                hash.update(ordinal.to_be_bytes());
                (hash.finalize().to_vec(), *ordinal)
            });
            ordinals.truncate(count);
            ordinals.sort_unstable();
        }
        Ok(DatasetSelection::new(&self.digest_sha256, ordinals))
    }

    fn verify(&self) -> Result<()> {
        self.validate()?;
        if self.digest_sha256 != self.compute_digest()? {
            return Err(DatasetLockError::Integrity);
        }
        Ok(())
    }

    fn validate(&self) -> Result<()> {
        validate_dataset_name(&self.name)?;
        validate_text(&self.version, 256)?;
        match &self.provenance {
            DatasetProvenance::Hub { service } => validate_url(service)?,
            DatasetProvenance::Package {
                service,
                content_hash,
                ..
            } => {
                validate_url(service)?;
                validate_sha256(content_hash)?;
            }
        }
        if self.members.len() > u32::MAX as usize {
            return Err(invalid("member ordinal representation"));
        }
        for (index, member) in self.members.iter().enumerate() {
            validate_task_name(&member.name)?;
            if member.ordinal as usize != index {
                return Err(invalid("member ordinal/name"));
            }
            if member.root_filter_name.as_ref().is_some_and(|name| {
                !matches!(&member.source, DatasetTaskSource::Git { path, .. } if path == ".")
                    || name.len() != 22
                    || !name.bytes().all(|byte| {
                        b"23456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz".contains(&byte)
                    })
            }) {
                return Err(invalid("root filter naming context"));
            }
            match &member.source {
                DatasetTaskSource::Git { url, commit, path } => {
                    validate_url(url)?;
                    validate_commit(commit)?;
                    if path != "." {
                        validate_path(path)?;
                    }
                }
                DatasetTaskSource::Package { name, content_hash } => {
                    validate_package_name(name)?;
                    validate_sha256(content_hash)?;
                    if !matches!(self.provenance, DatasetProvenance::Package { .. }) {
                        return Err(invalid("package source without package service authority"));
                    }
                }
            }
        }
        let mut paths = HashSet::new();
        for file in &self.files {
            validate_path(&file.path)?;
            validate_path(&file.storage_path)?;
            validate_sha256(&file.content_hash)?;
            if !paths.insert(&file.path) {
                return Err(invalid("duplicate dataset file"));
            }
        }
        for metric in &self.metrics {
            validate_text(&metric.name, 256)?;
        }
        Ok(())
    }

    fn compute_digest(&self) -> Result<String> {
        digest(
            b"aiperf:harbor-dataset-release-v2\0",
            &(
                &self.name,
                &self.version,
                &self.provenance,
                &self.members,
                &self.files,
                &self.metrics,
            ),
        )
    }
}

/// A metadata-derived ordered selection, independent of acquisition receipts.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DatasetSelection {
    ordinals: Vec<u32>,
    digest_sha256: String,
}

impl DatasetSelection {
    fn new(metadata_digest: &str, ordinals: Vec<u32>) -> Self {
        let mut hash = Sha256::new();
        hash.update(b"aiperf:harbor-dataset-selection-v2\0");
        hash.update(metadata_digest.as_bytes());
        hash.update((ordinals.len() as u64).to_be_bytes());
        for ordinal in &ordinals {
            hash.update(ordinal.to_be_bytes());
        }
        Self {
            ordinals,
            digest_sha256: format!("{:x}", hash.finalize()),
        }
    }

    /// Selected upstream ordinals in original registry order.
    pub fn ordinals(&self) -> &[u32] {
        &self.ordinals
    }

    /// Identity consumed by the immutable suite plan.
    pub fn digest_sha256(&self) -> &str {
        &self.digest_sha256
    }
}

/// Computed identities for one acquired member, not registry-only assertions.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AcquiredDatasetMember {
    /// Original registry ordinal.
    pub ordinal: u32,
    /// Original task name.
    pub name: String,
    /// Calculated Harbor task-content SHA-256.
    pub harbor_sha256: String,
    /// Complete retained raw source identity.
    pub source_digest: ArtifactDigest,
    /// Normalized executable-package identity.
    pub normalized_package_digest: ArtifactDigest,
}

/// An executable acquired subset of a complete resolved Harbor release.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DatasetLockV2 {
    schema: String,
    release: DatasetRelease,
    selection: DatasetSelection,
    acquired: Vec<AcquiredDatasetMember>,
    digest_sha256: String,
}

impl DatasetLockV2 {
    /// Seals exactly one receipt per selected member in upstream order.
    pub fn new(
        release: DatasetRelease,
        selection: DatasetSelection,
        acquired: Vec<AcquiredDatasetMember>,
    ) -> Result<Self> {
        let mut lock = Self {
            schema: SCHEMA.to_owned(),
            release,
            selection,
            acquired,
            digest_sha256: String::new(),
        };
        lock.validate()?;
        lock.digest_sha256 = lock.compute_digest()?;
        Ok(lock)
    }

    /// Full resolved metadata, including unacquired member source identities.
    pub fn release(&self) -> &DatasetRelease {
        &self.release
    }

    /// The exact executable selection.
    pub fn selection(&self) -> &DatasetSelection {
        &self.selection
    }

    /// Acquired receipts only; an absent ordinal is not runnable.
    pub fn acquired(&self) -> &[AcquiredDatasetMember] {
        &self.acquired
    }

    /// Looks up a prepared member by its original release ordinal.
    pub fn member(&self, ordinal: u32) -> Option<&AcquiredDatasetMember> {
        self.acquired
            .iter()
            .find(|member| member.ordinal == ordinal)
    }

    /// Identity binding resolution, selection and acquired executable content.
    pub fn digest_sha256(&self) -> &str {
        &self.digest_sha256
    }

    /// Strict bounded offline reopening; mutable registry lookup is never needed.
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self> {
        let lock: Self = decode(bytes)?;
        lock.validate()?;
        if lock.digest_sha256 != lock.compute_digest()? {
            return Err(DatasetLockError::Integrity);
        }
        Ok(lock)
    }

    /// Canonical publication bytes after integrity validation.
    pub fn to_json_bytes(&self) -> Result<Vec<u8>> {
        self.validate()?;
        if self.digest_sha256 != self.compute_digest()? {
            return Err(DatasetLockError::Integrity);
        }
        encode(self)
    }

    fn validate(&self) -> Result<()> {
        self.release.verify()?;
        let ordinals = self.selection.ordinals();
        if self.schema != SCHEMA
            || ordinals.len() != self.acquired.len()
            || ordinals.windows(2).any(|pair| pair[0] >= pair[1])
            || self.selection
                != DatasetSelection::new(self.release.digest_sha256(), ordinals.to_vec())
        {
            return Err(invalid("schema/selection/acquired membership"));
        }
        for (ordinal, acquired) in ordinals.iter().zip(&self.acquired) {
            let member = self
                .release
                .members
                .get(*ordinal as usize)
                .ok_or_else(|| invalid("selected ordinal"))?;
            if acquired.ordinal != *ordinal || acquired.name != member.name {
                return Err(invalid("acquired member identity"));
            }
            validate_sha256(&acquired.harbor_sha256)?;
            if let DatasetTaskSource::Package { content_hash, .. } = &member.source
                && content_hash != &acquired.harbor_sha256
            {
                return Err(DatasetLockError::Integrity);
            }
        }
        Ok(())
    }

    fn compute_digest(&self) -> Result<String> {
        digest(
            b"aiperf:harbor-dataset-lock-v2\0",
            &(&self.schema, &self.release, &self.selection, &self.acquired),
        )
    }
}

fn validate_text(value: &str, limit: usize) -> Result<()> {
    if value.is_empty()
        || value.len() > limit
        || value.trim() != value
        || value.chars().any(char::is_control)
    {
        return Err(invalid("identity text"));
    }
    Ok(())
}

/// Admits a task-local name usable as one output path component.
pub fn validate_task_name(value: &str) -> Result<()> {
    validate_text(value, usize::MAX)?;
    if value == "." || value == ".." || value.contains(['/', '\\', ':']) {
        return Err(invalid("task name"));
    }
    Ok(())
}

fn validate_dataset_name(value: &str) -> Result<()> {
    validate_text(value, 511)?;
    for component in value.split('/') {
        validate_task_name(component)?;
    }
    if value.split('/').count() > 2 {
        return Err(invalid("dataset name"));
    }
    Ok(())
}

fn validate_package_name(value: &str) -> Result<()> {
    validate_dataset_name(value)?;
    if value.split('/').count() != 2 || value.contains("..") {
        return Err(invalid("package name"));
    }
    Ok(())
}

/// Admits a normalized relative path without traversal or platform aliases.
pub fn validate_path(value: &str) -> Result<()> {
    validate_text(value, 4096)?;
    if value.contains('\\')
        || value.contains(':')
        || value
            .split('/')
            .any(|part| part.is_empty() || part == "." || part == "..")
    {
        return Err(invalid("relative path"));
    }
    Ok(())
}

/// Admits credential-free HTTPS registry/source URLs (loopback HTTP for local Hub development).
pub fn validate_url(value: &str) -> Result<()> {
    let url = Url::parse(value).map_err(|_| invalid("source URL"))?;
    let loopback = matches!(
        url.host_str(),
        Some("localhost" | "127.0.0.1" | "[::1]" | "::1")
    );
    if !(url.scheme() == "https" || url.scheme() == "http" && loopback)
        || url.host_str().is_none()
        || !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
    {
        return Err(invalid("source URL"));
    }
    Ok(())
}

/// Admits a lowercase SHA-256 content identity without a prefix.
pub fn validate_sha256(value: &str) -> Result<()> {
    if !crate::model::wire::image::is_sha256_hex(value) {
        return Err(invalid("SHA-256"));
    }
    Ok(())
}

fn validate_commit(value: &str) -> Result<()> {
    if !is_hex(value, 40) && !is_hex(value, 64) {
        return Err(invalid("immutable Git commit"));
    }
    Ok(())
}

fn is_hex(value: &str, length: usize) -> bool {
    value.len() == length
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn digest(domain: &[u8], value: &impl Serialize) -> Result<String> {
    let bytes = serde_json::to_vec(value).map_err(|_| invalid("canonical JSON"))?;
    let mut hash = Sha256::new();
    hash.update(domain);
    hash.update(bytes);
    Ok(format!("{:x}", hash.finalize()))
}

fn decode<T: serde::de::DeserializeOwned>(bytes: &[u8]) -> Result<T> {
    serde_json::from_slice(bytes).map_err(|_| invalid("strict JSON"))
}

fn encode(value: &impl Serialize) -> Result<Vec<u8>> {
    let bytes = serde_json::to_vec_pretty(value).map_err(|_| invalid("canonical JSON"))?;
    Ok(bytes)
}

fn invalid(reason: &'static str) -> DatasetLockError {
    DatasetLockError::Invalid(reason)
}
