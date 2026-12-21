// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Immutable input material, not an evaluator or deployment owner; publication is explicit.

mod archive;
mod inventory;
pub mod oci;
mod overlays;
pub mod registry;

use crate::source::import::reacquire_dataset_lock;
use std::{
    collections::{BTreeMap, HashMap},
    fs::File,
    path::Path,
};

use crate::model::wire::dataset::{DatasetFile, DatasetLockV2, DatasetTaskSource};
use crate::model::wire::executable_dataset::ExecutableDatasetLock;
use crate::model::wire::import::{HarborDatasetSourceLimits, HarborImportError};
use crate::source::import::{
    AcquiredSource, HarborImporter, HarborSource, ImportedTask, SourceAcquirer, acquire_source_tree,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tempfile::TempDir;

pub use archive::{ArchiveReceipt, read_archive, write_archive};
pub use inventory::InputEntry;
pub use overlays::capture_compose_overlays;

use crate::model::wire::task::topology::ComposeOverlay;

/// Platform-independent native input artifact payload, not a container image layer.
pub const INPUT_MEDIA_TYPE: &str = "application/vnd.nvidia.aiperf.eval-input.v1.tar+gzip";
/// Closed input inventory schema.
pub const INPUT_SCHEMA: &str = "aiperf.eval.input-bundle/1";
/// Acquired-selection bundle payload with independently retained dataset files.
pub const INPUT_MEDIA_TYPE_V2: &str = "application/vnd.nvidia.aiperf.eval-input.v2.tar+gzip";

/// Exact codec selected by the bundle schema and verified OCI media triple.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputFormat {
    /// Complete V1 release, retaining the original wire bytes.
    V1,
    /// V2 acquired original ordinals plus dataset-level files.
    V2,
}

impl InputFormat {
    /// The platform-independent archive media type.
    pub const fn media_type(self) -> &'static str {
        match self {
            Self::V1 => INPUT_MEDIA_TYPE,
            Self::V2 => INPUT_MEDIA_TYPE_V2,
        }
    }
}
/// First archive member, externally bound by the deployment's input-manifest digest.
pub const MANIFEST_PATH: &str = "input-manifest.json";
const CONFIG_PATH: &str = "config.yaml";
const LOCK_PATH: &str = "harbor-lock.json";
const IMAGES_PATH: &str = "prepared-images.json";

/// Content-free integrity or filesystem failure before an input becomes executable.
#[derive(Debug, thiserror::Error)]
pub enum InputError {
    /// A closed validation rule was violated; the reason is never input content.
    #[error("invalid eval input bundle: {0}")]
    Invalid(&'static str),
    /// A private staging or bounded stream operation failed.
    #[error("eval input staging or stream operation failed")]
    Io(std::io::ErrorKind),
}

impl From<std::io::Error> for InputError {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error.kind())
    }
}

/// Exact bytes of a metadata file; not a normalized policy or image identity.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct InputFile {
    /// Canonical inventory-relative path.
    pub path: String,
    /// Exact payload length.
    pub bytes: u64,
    /// Bare SHA-256 of the exact bytes.
    pub sha256: String,
}

/// Ordinal source location; all origin and content identities stay in the full lock.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SourceRoot {
    /// Original lock ordinal, never a selected-subset ordinal.
    pub ordinal: u32,
    /// Private bundle-relative root preserving the complete acquired tree.
    pub root: String,
}

/// Closed immutable inventories; neither format changes the owning lock's identity.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "schema", deny_unknown_fields)]
pub enum InputManifest {
    /// Complete V1 release; field order and omitted empty overlays retain its wire bytes.
    #[serde(rename = "aiperf.eval.input-bundle/1", rename_all = "camelCase")]
    V1 {
        /// Exact authoring bytes.
        config: InputFile,
        /// Original executable lock bytes.
        lock: InputFile,
        /// Exact prepared-image metadata.
        prepared_images: InputFile,
        /// Authored overlay precedence, including duplicates.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        compose_overlays: Vec<InputFile>,
        /// Existing executable-lock digest domain.
        lock_sha256: String,
        /// Complete release in original ordinal order.
        sources: Vec<SourceRoot>,
        /// Canonical directory and file inventory.
        entries: Vec<InputEntry>,
    },
    /// Complete immutable acquired selection, never all unacquired release members.
    #[serde(rename = "aiperf.eval.input-bundle/2", rename_all = "camelCase")]
    V2 {
        /// Exact authoring bytes.
        config: InputFile,
        /// Original V2 lock, including full resolved release and metric metadata.
        lock: InputFile,
        /// Exact prepared-image metadata.
        prepared_images: InputFile,
        /// Authored overlay precedence, including duplicates.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        compose_overlays: Vec<InputFile>,
        /// Original V2 executable-lock digest, not an archive SHA-256.
        lock_sha256: String,
        /// Acquired sources keyed by their original release ordinals.
        sources: Vec<SourceRoot>,
        /// Dataset files bound independently to the resolved release.
        dataset_files: Vec<InputFile>,
        /// Canonical directory and file inventory.
        entries: Vec<InputEntry>,
    },
}

impl InputManifest {
    /// Version fixed by the closed schema discriminator.
    pub fn format(&self) -> InputFormat {
        match self {
            Self::V1 { .. } => InputFormat::V1,
            Self::V2 { .. } => InputFormat::V2,
        }
    }
    /// Exact authoring descriptor.
    pub fn config(&self) -> &InputFile {
        match self {
            Self::V1 { config, .. } | Self::V2 { config, .. } => config,
        }
    }
    /// Original lock-byte descriptor.
    pub fn lock(&self) -> &InputFile {
        match self {
            Self::V1 { lock, .. } | Self::V2 { lock, .. } => lock,
        }
    }
    /// Exact prepared-image descriptor.
    pub fn prepared_images(&self) -> &InputFile {
        match self {
            Self::V1 {
                prepared_images, ..
            }
            | Self::V2 {
                prepared_images, ..
            } => prepared_images,
        }
    }
    /// Ordered authored overlays.
    pub fn compose_overlays(&self) -> &[InputFile] {
        match self {
            Self::V1 {
                compose_overlays, ..
            }
            | Self::V2 {
                compose_overlays, ..
            } => compose_overlays,
        }
    }
    /// Existing domain-separated executable identity.
    pub fn lock_sha256(&self) -> &str {
        match self {
            Self::V1 { lock_sha256, .. } | Self::V2 { lock_sha256, .. } => lock_sha256,
        }
    }
    /// Captured original ordinal roots.
    pub fn sources(&self) -> &[SourceRoot] {
        match self {
            Self::V1 { sources, .. } | Self::V2 { sources, .. } => sources,
        }
    }
    /// Independently captured dataset files; absent from V1.
    pub fn dataset_files(&self) -> &[InputFile] {
        match self {
            Self::V1 { .. } => &[],
            Self::V2 { dataset_files, .. } => dataset_files,
        }
    }
    /// Canonical archive inventory.
    pub fn entries(&self) -> &[InputEntry] {
        match self {
            Self::V1 { entries, .. } | Self::V2 { entries, .. } => entries,
        }
    }
}

/// Invocation-borrowed source custody, never serialized or retained as caller paths.
pub enum CaptureSources<'a> {
    /// Existing full-release V1 acquisition through the original source owner.
    FullRelease {
        /// Exact original URL to source-provider mapping.
        repositories: &'a HashMap<String, String>,
        /// Caller-owned provider, used only during V1 capture.
        acquirer: &'a dyn SourceAcquirer,
    },
    /// Already acquired V2 snapshots and independently described dataset files.
    AcquiredSelection {
        /// Exactly the acquired original ordinals, not vector positions.
        sources: &'a BTreeMap<u32, &'a AcquiredSource>,
        /// Original release file descriptors and their retained bytes.
        files: &'a [(&'a DatasetFile, &'a [u8])],
    },
}

/// Capture inputs validated by their semantic owners; no publication is performed.
pub struct CaptureRequest<'a> {
    /// Exact config bytes, never resolved environment credential values.
    pub config: &'a [u8],
    /// Complete strict executable lock bytes.
    pub lock: &'a [u8],
    /// Prepared-image metadata bytes.
    pub prepared_images: &'a [u8],
    /// Previously acquired ordered overlays, never host paths for detached replay.
    pub compose_overlays: &'a [ComposeOverlay],
    /// Borrowed source custody matching the decoded lock schema.
    pub sources: CaptureSources<'a>,
    /// Explicit retained-source bounds: full V1 release or V2 acquired selection/files.
    pub source_limits: HarborDatasetSourceLimits,
}

/// Private staging lease after inventory and complete lock validation.
/// Landed paths and source handles are deliberately not serializable.
pub struct AcquiredInputs {
    root: TempDir,
    manifest: InputManifest,
    manifest_bytes: Vec<u8>,
    lock: ExecutableDatasetLock,
}

impl AcquiredInputs {
    /// Validated inventory, distinct from registry and Harbor identities.
    pub fn manifest(&self) -> &InputManifest {
        &self.manifest
    }
    /// Exact manifest bytes whose digest is externally bound.
    pub fn manifest_bytes(&self) -> &[u8] {
        &self.manifest_bytes
    }
    /// Bare SHA-256 of the exact manifest bytes.
    pub fn manifest_sha256(&self) -> String {
        sha256(&self.manifest_bytes)
    }
    /// Complete validated executable lock, never a selection projection.
    pub fn lock(&self) -> &ExecutableDatasetLock {
        &self.lock
    }
    /// Codec fixed by the validated manifest and lock schema.
    pub fn format(&self) -> InputFormat {
        self.manifest.format()
    }
    /// Original digest-bound lock bytes, without re-encoding.
    pub fn lock_bytes(&self) -> Result<Vec<u8>, InputError> {
        self.read_metadata(self.manifest.lock())
    }
    /// Captured dataset-file descriptors; no host paths or remote authority.
    pub fn dataset_files(&self) -> &[InputFile] {
        self.manifest.dataset_files()
    }
    /// Opens one original dataset file with measured length and hash verification.
    /// The returned descriptor owns its inode independently of the staging pathname.
    pub fn open_dataset_file(&self, authored_path: &str) -> Result<File, InputError> {
        let ExecutableDatasetLock::V2(lock) = &self.lock else {
            return Err(InputError::Invalid("dataset file requires V2"));
        };
        let file = lock
            .release()
            .files()
            .iter()
            .find(|file| file.path == authored_path)
            .ok_or(InputError::Invalid("unknown dataset file"))?;
        let path = dataset_file_path(&file.path);
        let descriptor = self
            .dataset_files()
            .iter()
            .find(|entry| entry.path == path)
            .ok_or(InputError::Invalid("missing dataset file"))?;
        if descriptor.sha256 != file.content_hash {
            return Err(InputError::Invalid("dataset file identity"));
        }
        inventory::open_verified_file(&self.root.path().join(path), descriptor)
    }
    /// Exact authoring bytes, not credential-environment resolution.
    pub fn config_bytes(&self) -> Result<Vec<u8>, InputError> {
        self.read_metadata(self.manifest.config())
    }
    /// Exact prepared-image bytes for validation by their owning layer.
    pub fn prepared_images_bytes(&self) -> Result<Vec<u8>, InputError> {
        self.read_metadata(self.manifest.prepared_images())
    }
    /// Read every ordered overlay from digest-bound private staging, never author paths.
    pub fn compose_overlays(&self) -> Result<Vec<ComposeOverlay>, InputError> {
        self.manifest
            .compose_overlays()
            .iter()
            .enumerate()
            .map(|(ordinal, file)| {
                if file.path != overlays::overlay_path(ordinal) {
                    return Err(InputError::Invalid("overlay ordinal"));
                }
                Ok(ComposeOverlay {
                    source: file.path.clone(),
                    bytes: self.read_metadata(file)?,
                })
            })
            .collect()
    }
    /// Source adapter that cannot fall back to Git, network or caller paths.
    pub fn source_acquirer(&self) -> BundleSourceAcquirer<'_> {
        BundleSourceAcquirer { inputs: self }
    }
    /// Verifies all captured membership before binding; keys are original ordinals.
    /// V1 covers the full release; V2 covers exactly its immutable acquired selection.
    pub fn reacquire(
        &self,
        limits: HarborDatasetSourceLimits,
    ) -> Result<BTreeMap<u32, ImportedTask>, InputError> {
        if limits.bytes == 0 || limits.entries == 0 {
            return Err(InputError::Invalid("source budget"));
        }
        validate_sources(self)?;
        match &self.lock {
            ExecutableDatasetLock::V1(lock) => {
                let bindings = lock
                    .metadata()
                    .members()
                    .iter()
                    .map(|member| (member.git_url().to_owned(), member.git_url().to_owned()))
                    .collect();
                let tasks =
                    reacquire_dataset_lock(lock, &bindings, &self.source_acquirer(), limits)
                        .map_err(|_| InputError::Invalid("complete executable lock differs"))?;
                Ok(lock
                    .members()
                    .iter()
                    .zip(tasks)
                    .map(|(member, task)| (member.ordinal, task))
                    .collect())
            }
            ExecutableDatasetLock::V2(lock) => {
                let mut tasks = BTreeMap::new();
                let mut usage = (0, 0);
                for member in lock.acquired() {
                    let source = acquire_source_tree(
                        &self.root.path().join(source_root(member.ordinal)),
                        "task.toml",
                    )
                    .map_err(|_| InputError::Invalid("source snapshot"))?;
                    account(&mut usage, source.source_usage(), limits)?;
                    let task = verify_selected_source(lock, member.ordinal, &source)?;
                    tasks.insert(member.ordinal, task);
                }
                for file in self.dataset_files() {
                    let authored = file
                        .path
                        .strip_prefix(DATASET_FILES_PREFIX)
                        .ok_or(InputError::Invalid("dataset file path"))?;
                    self.open_dataset_file(authored)?;
                    account(&mut usage, (file.bytes, 1), limits)?;
                }
                Ok(tasks)
            }
        }
    }
    fn read_metadata(&self, file: &InputFile) -> Result<Vec<u8>, InputError> {
        let bytes = inventory::read_file(&self.root.path().join(&file.path), file.bytes)?;
        if sha256(&bytes) != file.sha256 {
            return Err(InputError::Invalid("metadata digest"));
        }
        Ok(bytes)
    }
}

/// Captures retained source custody without a source-neutral transport fallback.
pub fn capture(request: CaptureRequest<'_>) -> Result<AcquiredInputs, InputError> {
    let lock = ExecutableDatasetLock::from_json_bytes(request.lock)
        .map_err(|_| InputError::Invalid("executable lock"))?;
    let root = tempfile::tempdir()?;
    let config = write_metadata(root.path(), CONFIG_PATH, request.config)?;
    let locked = write_metadata(root.path(), LOCK_PATH, request.lock)?;
    let prepared_images = write_metadata(root.path(), IMAGES_PATH, request.prepared_images)?;
    let compose_overlays =
        overlays::stage_overlays(root.path(), request.compose_overlays, request.source_limits)?;
    std::fs::create_dir(root.path().join("sources"))?;
    let mut roots = Vec::new();
    let mut dataset_files = Vec::new();
    match (&lock, request.sources) {
        (
            ExecutableDatasetLock::V1(lock),
            CaptureSources::FullRelease {
                repositories,
                acquirer,
            },
        ) => {
            let tasks = reacquire_dataset_lock(lock, repositories, acquirer, request.source_limits)
                .map_err(|_| InputError::Invalid("locked source acquisition"))?;
            for (member, task) in lock.members().iter().zip(&tasks) {
                let relative = source_root(member.ordinal);
                let destination = root.path().join(&relative);
                std::fs::create_dir(&destination)?;
                task.package
                    .materialize_source_into(&destination)
                    .map_err(|_| InputError::Invalid("retained source materialization"))?;
                roots.push(SourceRoot {
                    ordinal: member.ordinal,
                    root: relative,
                });
            }
        }
        (ExecutableDatasetLock::V2(lock), CaptureSources::AcquiredSelection { sources, files }) => {
            if sources
                .keys()
                .copied()
                .ne(lock.acquired().iter().map(|member| member.ordinal))
            {
                return Err(InputError::Invalid("acquired source membership"));
            }
            let mut usage = (0, 0);
            for (ordinal, source) in sources {
                verify_selected_source(lock, *ordinal, source)?;
                account(&mut usage, source.source_usage(), request.source_limits)?;
                let relative = source_root(*ordinal);
                let destination = root.path().join(&relative);
                std::fs::create_dir(&destination)?;
                source.materialize_into(&destination)?;
                roots.push(SourceRoot {
                    ordinal: *ordinal,
                    root: relative,
                });
            }
            if files.len() != lock.release().files().len() {
                return Err(InputError::Invalid("dataset file membership"));
            }
            let mut seen = std::collections::BTreeSet::new();
            for (file, bytes) in files {
                if !lock.release().files().contains(file)
                    || !seen.insert(&file.path)
                    || sha256(bytes) != file.content_hash
                {
                    return Err(InputError::Invalid("dataset file identity"));
                }
                account(&mut usage, (bytes.len() as u64, 1), request.source_limits)?;
                let path = dataset_file_path(&file.path);
                let destination = root.path().join(&path);
                if let Some(parent) = destination.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                dataset_files.push(write_metadata(root.path(), &path, bytes)?);
            }
            dataset_files.sort_by(|a, b| a.path.cmp(&b.path));
        }
        _ => return Err(InputError::Invalid("capture source schema")),
    }
    let entries = inventory::inventory(root.path())?;
    let manifest = match &lock {
        ExecutableDatasetLock::V1(_) => InputManifest::V1 {
            config,
            lock: locked,
            prepared_images,
            compose_overlays,
            lock_sha256: lock.digest_sha256().to_owned(),
            sources: roots,
            entries,
        },
        ExecutableDatasetLock::V2(_) => InputManifest::V2 {
            config,
            lock: locked,
            prepared_images,
            compose_overlays,
            lock_sha256: lock.digest_sha256().to_owned(),
            sources: roots,
            dataset_files,
            entries,
        },
    };
    let manifest_bytes =
        serde_json::to_vec(&manifest).map_err(|_| InputError::Invalid("manifest encoding"))?;
    inventory::write_new(&root.path().join(MANIFEST_PATH), &manifest_bytes, false)?;
    inventory::sync_directories(root.path())?;
    let inputs = AcquiredInputs {
        root,
        manifest,
        manifest_bytes,
        lock,
    };
    inputs.reacquire(request.source_limits)?;
    Ok(inputs)
}

/// Original-origin source adapter over a validated private bundle.
pub struct BundleSourceAcquirer<'a> {
    inputs: &'a AcquiredInputs,
}

impl SourceAcquirer for BundleSourceAcquirer<'_> {
    fn acquire(&self, source: &HarborSource) -> Result<Vec<u8>, HarborImportError> {
        self.acquire_artifact(source)
            .map(|artifact| artifact.primary_bytes().to_vec())
    }
    fn acquire_artifact(&self, source: &HarborSource) -> Result<AcquiredSource, HarborImportError> {
        let HarborSource::PinnedGit {
            repository,
            revision,
            package_path,
        } = source
        else {
            return Err(HarborImportError::InvalidSource(
                "bundle requires a locked Git origin",
            ));
        };
        let ExecutableDatasetLock::V1(lock) = &self.inputs.lock else {
            return Err(HarborImportError::InvalidSource("V1 Git bundle required"));
        };
        let ordinal = lock
            .metadata()
            .members()
            .iter()
            .find(|member| {
                member.git_url() == repository
                    && member.git_commit_id() == revision
                    && format!("{}/task.toml", member.path()) == *package_path
            })
            .map(|member| member.ordinal())
            .ok_or(HarborImportError::InvalidSource(
                "origin is not in the complete bundle lock",
            ))?;
        acquire_source_tree(
            &self.inputs.root.path().join(source_root(ordinal)),
            "task.toml",
        )
    }
}

fn validate_sources(inputs: &AcquiredInputs) -> Result<(), InputError> {
    let expected = match (&inputs.lock, inputs.format()) {
        (ExecutableDatasetLock::V1(lock), InputFormat::V1) => lock
            .members()
            .iter()
            .map(|member| (member.ordinal, &member.source_digest))
            .collect::<Vec<_>>(),
        (ExecutableDatasetLock::V2(lock), InputFormat::V2) => lock
            .acquired()
            .iter()
            .map(|member| (member.ordinal, &member.source_digest))
            .collect::<Vec<_>>(),
        _ => return Err(InputError::Invalid("manifest and lock schema")),
    };
    if inputs.manifest.sources().len() != expected.len()
        || inputs.manifest.lock_sha256() != inputs.lock.digest_sha256()
    {
        return Err(InputError::Invalid("source membership"));
    }
    for (source, (ordinal, digest)) in inputs.manifest.sources().iter().zip(expected) {
        if source.ordinal != ordinal || source.root != source_root(ordinal) {
            return Err(InputError::Invalid("source ordinal"));
        }
        let acquired = acquire_source_tree(&inputs.root.path().join(&source.root), "task.toml")
            .map_err(|_| InputError::Invalid("source snapshot"))?;
        if acquired.source_digest() != *digest {
            return Err(InputError::Invalid("raw source digest"));
        }
    }
    if let ExecutableDatasetLock::V2(lock) = &inputs.lock {
        let mut expected = lock
            .release()
            .files()
            .iter()
            .map(|file| (dataset_file_path(&file.path), file.content_hash.as_str()))
            .collect::<BTreeMap<_, _>>();
        for file in inputs.dataset_files() {
            if expected.remove(&file.path) != Some(file.sha256.as_str()) {
                return Err(InputError::Invalid("dataset file membership"));
            }
        }
        if !expected.is_empty() {
            return Err(InputError::Invalid("missing dataset files"));
        }
    }
    Ok(())
}

fn verify_selected_source(
    lock: &DatasetLockV2,
    ordinal: u32,
    source: &AcquiredSource,
) -> Result<ImportedTask, InputError> {
    let receipt = lock
        .member(ordinal)
        .ok_or(InputError::Invalid("unacquired source ordinal"))?;
    let member = lock
        .release()
        .members()
        .get(ordinal as usize)
        .ok_or(InputError::Invalid("unknown source ordinal"))?;
    if receipt.name != member.name || source.source_digest() != receipt.source_digest {
        return Err(InputError::Invalid("acquired source identity"));
    }
    let hash = match &member.source {
        DatasetTaskSource::Git { url, commit, path } => {
            HarborSource::pinned_git(
                url,
                commit,
                if path == "." {
                    "task.toml".to_owned()
                } else {
                    format!("{path}/task.toml")
                },
            )
            .map_err(|_| InputError::Invalid("Git source identity"))?;
            source.harbor_sha256()
        }
        DatasetTaskSource::Package { content_hash, .. } => {
            if receipt.harbor_sha256 != *content_hash {
                return Err(InputError::Invalid("published package identity"));
            }
            source.published_harbor_sha256()
        }
    };
    if hash.map_err(|_| InputError::Invalid("Harbor content identity"))? != receipt.harbor_sha256 {
        return Err(InputError::Invalid("Harbor content identity"));
    }
    let imported = HarborImporter::import_named_acquired(source.clone(), &member.name)
        .map_err(|_| InputError::Invalid("acquired source normalization"))?;
    if imported.report.normalized_digest != receipt.normalized_package_digest {
        return Err(InputError::Invalid("normalized package identity"));
    }
    Ok(imported)
}

fn account(
    usage: &mut (u64, usize),
    next: (u64, usize),
    limits: HarborDatasetSourceLimits,
) -> Result<(), InputError> {
    usage.0 = usage
        .0
        .checked_add(next.0)
        .ok_or(InputError::Invalid("source byte overflow"))?;
    usage.1 = usage
        .1
        .checked_add(next.1)
        .ok_or(InputError::Invalid("source entry overflow"))?;
    if usage.0 > limits.bytes || usage.1 > limits.entries {
        return Err(InputError::Invalid("source budget"));
    }
    Ok(())
}

const DATASET_FILES_PREFIX: &str = "dataset-files/";
fn dataset_file_path(authored: &str) -> String {
    format!("{DATASET_FILES_PREFIX}{authored}")
}

fn source_root(ordinal: u32) -> String {
    format!("sources/{ordinal:08}")
}
fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
fn write_metadata(root: &Path, path: &str, bytes: &[u8]) -> Result<InputFile, InputError> {
    inventory::write_new(&root.join(path), bytes, false)?;
    Ok(InputFile {
        path: path.into(),
        bytes: bytes.len() as u64,
        sha256: sha256(bytes),
    })
}
