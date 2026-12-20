// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Capability-scoped, descriptor-validated evaluation artifact storage.

use std::{
    collections::{BTreeMap, BTreeSet},
    ffi::CString,
    fmt::{self, Display, Formatter},
    fs::{self, DirBuilder, File, OpenOptions},
    io::{self, Read, Seek, SeekFrom, Write},
    os::{
        fd::{AsRawFd, FromRawFd},
        unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt, PermissionsExt},
    },
    path::{Path, PathBuf},
};

#[cfg(target_os = "linux")]
use std::ffi::CStr;

use serde::{Deserialize, Serialize};

use aiperf_core::digest::artifact_digest::ArtifactDigest;

/// Per-trial artifact limits enforced before an adapter receives a capability.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ArtifactQuota {
    /// Maximum retained frozen artifacts plus live upload reservations.
    pub max_artifacts: usize,
    /// Maximum bytes retained or reserved by this trial.
    pub max_total_bytes: u64,
    /// Maximum bytes in one upload reservation.
    pub max_artifact_bytes: u64,
    /// Maximum live download capabilities.
    pub max_download_handles: usize,
}

/// Opaque one-shot capability that permits one bounded upload.
#[derive(Clone, Debug, Deserialize, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(transparent)]
pub struct ArtifactUploadHandle(String);

impl ArtifactUploadHandle {
    /// Returns the opaque wire token for the protocol ledger.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Opaque one-shot capability that permits one validated download.
#[derive(Clone, Debug, Deserialize, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(transparent)]
pub struct ArtifactDownloadHandle(String);

impl ArtifactDownloadHandle {
    /// Returns the opaque wire token for the protocol ledger.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Immutable artifact identity retained by the Rust-owned store.
#[derive(Clone, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(deny_unknown_fields)]
pub struct FrozenArtifact {
    digest: ArtifactDigest,
    length: u64,
}

impl FrozenArtifact {
    /// Returns the canonical BLAKE3 identity.
    pub fn digest(&self) -> &ArtifactDigest {
        &self.digest
    }

    /// Returns the exact verified byte length.
    pub fn length(&self) -> u64 {
        self.length
    }
}

/// Immutable content identity paired with the only Rust-issued child read capability.
#[derive(Clone, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(deny_unknown_fields)]
pub struct FrozenArtifactReference {
    download: ArtifactDownloadHandle,
    artifact: FrozenArtifact,
}

impl FrozenArtifactReference {
    /// Binds one opaque download capability to its verified frozen-content descriptor.
    pub fn new(download: ArtifactDownloadHandle, artifact: FrozenArtifact) -> Self {
        Self { download, artifact }
    }

    /// Borrows the store-issued one-shot download capability.
    pub fn download(&self) -> &ArtifactDownloadHandle {
        &self.download
    }

    /// Borrows the verified frozen-content descriptor.
    pub fn artifact(&self) -> &FrozenArtifact {
        &self.artifact
    }
}

/// Canonical frozen-artifact selection passed between isolated phases.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct FrozenArtifactManifest {
    artifacts: Vec<FrozenArtifact>,
}

/// Rust-owned artifact state for one isolated trial.
pub struct TrialArtifactStore {
    root: PathBuf,
    staging_root: PathBuf,
    frozen_root: PathBuf,
    staging_dir: File,
    frozen_dir: File,
    quota: ArtifactQuota,
    uploads: BTreeMap<String, UploadEntry>,
    downloads: BTreeMap<String, ArtifactDigest>,
    frozen: BTreeMap<ArtifactDigest, FrozenArtifact>,
    frozen_refcounts: BTreeMap<ArtifactDigest, usize>,
    reserved_bytes: u64,
    is_closed: bool,
}

struct UploadEntry {
    file: File,
    declared_bytes: u64,
    state: UploadState,
}

enum UploadState {
    Staged { written_bytes: u64 },
    Poisoned,
    PublishCleanupPending { published_name: String },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct FileIdentity {
    device: u64,
    inode: u64,
    length: u64,
    modified_seconds: i64,
    modified_nanoseconds: i64,
    changed_seconds: i64,
    changed_nanoseconds: i64,
}

impl TrialArtifactStore {
    /// Creates a private store below a caller-provided trusted trial directory.
    pub fn new(parent: &Path, quota: ArtifactQuota) -> Result<Self, ArtifactError> {
        validate_quota(quota)?;
        let parent_metadata = fs::symlink_metadata(parent).map_err(io_error)?;
        if parent_metadata.file_type().is_symlink() || !parent_metadata.is_dir() {
            return Err(ArtifactError::Io(
                "artifact parent directory validation failed".to_owned(),
            ));
        }

        let root = parent.join(format!("native-graph-artifacts-{}", new_capability()?));
        create_private_directory(&root)?;
        let staging_root = root.join("staging");
        let frozen_root = root.join("frozen");
        let directories = (|| {
            create_private_directory(&staging_root)?;
            create_private_directory(&frozen_root)?;
            Ok((
                open_private_directory(&staging_root)?,
                open_private_directory(&frozen_root)?,
            ))
        })();
        let (staging_dir, frozen_dir) = match directories {
            Ok(directories) => directories,
            Err(error) => {
                cleanup_empty_directories([&frozen_root, &staging_root, &root]);
                return Err(error);
            }
        };

        Ok(Self {
            root,
            staging_root,
            frozen_root,
            staging_dir,
            frozen_dir,
            quota,
            uploads: BTreeMap::new(),
            downloads: BTreeMap::new(),
            frozen: BTreeMap::new(),
            frozen_refcounts: BTreeMap::new(),
            reserved_bytes: 0,
            is_closed: false,
        })
    }

    /// Reserves a byte-exact upload and returns its only write capability.
    pub fn begin_upload(
        &mut self,
        declared_bytes: u64,
    ) -> Result<ArtifactUploadHandle, ArtifactError> {
        self.ensure_open()?;
        if declared_bytes > self.quota.max_artifact_bytes {
            return Err(ArtifactError::ArtifactBytesQuotaExceeded {
                limit: self.quota.max_artifact_bytes,
                requested: declared_bytes,
            });
        }
        let requested_total = self
            .reserved_bytes
            .checked_add(retained_bytes(&self.frozen)?)
            .and_then(|total| total.checked_add(declared_bytes))
            .ok_or(ArtifactError::UploadLengthOverflow)?;
        if requested_total > self.quota.max_total_bytes {
            return Err(ArtifactError::TotalBytesQuotaExceeded {
                limit: self.quota.max_total_bytes,
                requested: requested_total,
            });
        }
        if self
            .frozen
            .len()
            .checked_add(self.uploads.len())
            .ok_or(ArtifactError::UploadLengthOverflow)?
            >= self.quota.max_artifacts
        {
            return Err(ArtifactError::ArtifactCountQuotaExceeded {
                limit: self.quota.max_artifacts,
            });
        }

        let handle = ArtifactUploadHandle(new_capability()?);
        let file = open_new_regular_file_at(&self.staging_dir, handle.as_str())?;
        if let Err(error) = validate_open_regular(&file, 0) {
            let _ = unlink_file_at(&self.staging_dir, handle.as_str());
            return Err(ArtifactError::StagingValidation(error));
        }
        self.reserved_bytes = self
            .reserved_bytes
            .checked_add(declared_bytes)
            .ok_or(ArtifactError::UploadLengthOverflow)?;
        self.uploads.insert(
            handle.0.clone(),
            UploadEntry {
                file,
                declared_bytes,
                state: UploadState::Staged { written_bytes: 0 },
            },
        );
        Ok(handle)
    }

    /// Appends bytes from a child stream and poisons the capability after any partial failure.
    pub fn write_upload(
        &mut self,
        upload: &ArtifactUploadHandle,
        reader: &mut dyn Read,
    ) -> Result<(), ArtifactError> {
        self.ensure_open()?;
        let write_result = {
            let entry = self.known_upload_mut(upload)?;
            let written_bytes = match entry.state {
                UploadState::Staged { written_bytes } => written_bytes,
                UploadState::Poisoned => return Err(ArtifactError::UploadPoisoned),
                UploadState::PublishCleanupPending { .. } => {
                    return Err(ArtifactError::UploadCleanupPending);
                }
            };
            write_staging_bytes(&mut entry.file, entry.declared_bytes, written_bytes, reader)
        };
        match write_result {
            Ok(written_bytes) => {
                let entry = self.known_upload_mut(upload)?;
                entry.state = UploadState::Staged { written_bytes };
                Ok(())
            }
            Err(error) => {
                self.poison_upload(upload)?;
                Err(error)
            }
        }
    }

    /// Rehashes one complete staging descriptor and atomically links it into frozen storage.
    pub fn commit_upload(
        &mut self,
        upload: &ArtifactUploadHandle,
    ) -> Result<FrozenArtifact, ArtifactError> {
        self.commit_upload_with_link(upload, link_file_at)
    }

    fn commit_upload_with_link(
        &mut self,
        upload: &ArtifactUploadHandle,
        mut link: impl FnMut(&File, &File, &str, &File, &str) -> io::Result<()>,
    ) -> Result<FrozenArtifact, ArtifactError> {
        self.ensure_open()?;
        let (declared_bytes, written_bytes) = self.staged_upload(upload)?;
        if written_bytes != declared_bytes {
            self.poison_upload(upload)?;
            return Err(ArtifactError::LengthMismatch {
                expected: declared_bytes,
                actual: written_bytes,
            });
        }
        let digest = {
            let entry = self.known_upload_mut(upload)?;
            rehash_staging_file(&mut entry.file, declared_bytes)
        };
        let digest = match digest {
            Ok(digest) => digest,
            Err(error) => {
                self.poison_upload(upload)?;
                return Err(error);
            }
        };
        let name = digest_filename(&digest)?;
        let artifact = FrozenArtifact {
            digest: digest.clone(),
            length: declared_bytes,
        };

        let link_result = {
            let entry = self.known_upload(upload)?;
            link(
                &entry.file,
                &self.staging_dir,
                upload.as_str(),
                &self.frozen_dir,
                name,
            )
        };
        let is_new_link = match link_result {
            Ok(()) => {
                if let Err(error) = self.frozen_dir.sync_all().map_err(io_error) {
                    return Err(self.rollback_published_link(upload, name, error));
                }
                // Resolve and validate inside the rollback boundary: even a future
                // upload-state change must not leave a newly published link behind.
                let source_identity = self.known_upload(upload).and_then(|entry| {
                    validate_open_regular(&entry.file, declared_bytes)
                        .map_err(ArtifactError::StagingValidation)
                });
                let source_identity = match source_identity {
                    Ok(identity) => identity,
                    Err(error) => return Err(self.rollback_published_link(upload, name, error)),
                };
                if let Err(error) = validate_frozen_file_at(
                    &self.frozen_dir,
                    name,
                    &artifact,
                    Some(source_identity),
                ) {
                    return Err(self.rollback_published_link(upload, name, error));
                }
                true
            }
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {
                validate_frozen_file_at(&self.frozen_dir, name, &artifact, None)?;
                false
            }
            Err(error) => return Err(io_error(error)),
        };

        if let Err(error) = unlink_file_at(&self.staging_dir, upload.as_str())
            .and_then(|()| self.staging_dir.sync_all().map_err(io_error))
        {
            if is_new_link {
                return Err(self.rollback_published_link(upload, name, error));
            }
            return Err(error);
        }
        self.uploads.remove(upload.as_str());
        self.reserved_bytes = self.reserved_bytes.saturating_sub(declared_bytes);
        self.frozen
            .entry(digest.clone())
            .or_insert_with(|| artifact.clone());
        *self.frozen_refcounts.entry(digest).or_insert(0) += 1;
        Ok(artifact)
    }

    /// Revokes an upload and removes only directly named store entries before releasing quota.
    pub fn abort_upload(&mut self, upload: &ArtifactUploadHandle) -> Result<(), ArtifactError> {
        self.ensure_open()?;
        let (declared_bytes, published_name) = {
            let entry = self.known_upload(upload)?;
            let published_name = match &entry.state {
                UploadState::PublishCleanupPending { published_name } => {
                    Some(published_name.clone())
                }
                UploadState::Staged { .. } | UploadState::Poisoned => None,
            };
            (entry.declared_bytes, published_name)
        };
        if let Some(published_name) = published_name {
            // A later deduplicated commit may depend on even the same inode.
            let is_adopted = self.frozen_refcounts.iter().any(|(digest, count)| {
                *count > 0 && digest_filename(digest) == Ok(published_name.as_str())
            });
            if !is_adopted {
                let source = self
                    .known_upload(upload)?
                    .file
                    .metadata()
                    .map_err(io_error)?;
                unlink_matching_file_at(&self.frozen_dir, &published_name, &source)?;
            }
            self.frozen_dir.sync_all().map_err(io_error)?;
        }
        unlink_file_at(&self.staging_dir, upload.as_str())?;
        self.staging_dir.sync_all().map_err(io_error)?;
        self.uploads.remove(upload.as_str());
        self.reserved_bytes = self.reserved_bytes.saturating_sub(declared_bytes);
        Ok(())
    }

    /// Issues one opaque, one-shot read capability for a known frozen artifact.
    pub fn issue_download(
        &mut self,
        artifact: &FrozenArtifact,
    ) -> Result<ArtifactDownloadHandle, ArtifactError> {
        self.ensure_open()?;
        self.ensure_known_frozen(artifact)?;
        if self.downloads.len() >= self.quota.max_download_handles {
            return Err(ArtifactError::DownloadHandleLimit {
                limit: self.quota.max_download_handles,
            });
        }
        let handle = ArtifactDownloadHandle(new_capability()?);
        self.downloads
            .insert(handle.0.clone(), artifact.digest.clone());
        Ok(handle)
    }

    /// Issues one immutable reference whose capability and descriptor came from this store.
    pub fn issue_reference(
        &mut self,
        artifact: &FrozenArtifact,
    ) -> Result<FrozenArtifactReference, ArtifactError> {
        let download = self.issue_download(artifact)?;
        Ok(FrozenArtifactReference::new(download, artifact.clone()))
    }

    /// Validates the complete frozen descriptor before delivering any bytes and consumes its grant.
    pub fn copy_download(
        &mut self,
        download: &ArtifactDownloadHandle,
        writer: &mut dyn Write,
    ) -> Result<(), ArtifactError> {
        self.ensure_open()?;
        let digest = self
            .downloads
            .remove(download.as_str())
            .ok_or(ArtifactError::UnknownDownloadHandle)?;
        let artifact = self
            .frozen
            .get(&digest)
            .cloned()
            .ok_or(ArtifactError::UnknownFrozenArtifact)?;
        let bytes = read_frozen_file_at(&self.frozen_dir, digest_filename(&digest)?, &artifact)?;
        writer.write_all(&bytes).map_err(io_error)
    }

    /// Revokes one exact immutable reference before its child capability can be replayed.
    pub fn revoke_reference(
        &mut self,
        reference: &FrozenArtifactReference,
    ) -> Result<(), ArtifactError> {
        self.ensure_open()?;
        let digest = self
            .downloads
            .get(reference.download().as_str())
            .ok_or(ArtifactError::UnknownDownloadHandle)?;
        if digest != reference.artifact().digest() {
            return Err(ArtifactError::ArtifactReferenceMismatch);
        }
        self.downloads.remove(reference.download().as_str());
        Ok(())
    }

    /// Revokes a reference that was never dispatched and reclaims its artifact-count quota.
    ///
    /// Unlike [`Self::revoke_reference`], this decrements the digest's commit refcount and, only
    /// once it reaches zero, permanently forgets the frozen artifact. The refcount — not the live
    /// `downloads` map, which a consumed or never-issued reference need not appear in — is what
    /// tracks how many logical [`commit_upload`](Self::commit_upload) calls still depend on this
    /// digest, so a byte-for-byte content collision between two distinct commits never frees the
    /// shared frozen file out from under the surviving one. Callers must only use this for a
    /// capability that was admitted but never delivered anywhere else (an undispatched action),
    /// never for a delivered output another reader may still read back by digest.
    #[cfg(any(test, feature = "test-util"))]
    pub fn forget_undispatched_reference(
        &mut self,
        reference: &FrozenArtifactReference,
    ) -> Result<(), ArtifactError> {
        self.revoke_reference(reference)?;
        let digest = reference.artifact().digest();
        match self.frozen_refcounts.get_mut(digest) {
            Some(count) if *count > 1 => {
                *count -= 1;
                Ok(())
            }
            _ => {
                self.frozen_refcounts.remove(digest);
                unlink_file_at(&self.frozen_dir, digest_filename(digest)?)?;
                self.frozen_dir.sync_all().map_err(io_error)?;
                self.frozen.remove(digest);
                Ok(())
            }
        }
    }

    /// Reads complete verified frozen bytes without issuing a child capability.
    pub fn read_frozen(&self, artifact: &FrozenArtifact) -> Result<Vec<u8>, ArtifactError> {
        self.ensure_known_frozen(artifact)?;
        read_frozen_file_at(
            &self.frozen_dir,
            digest_filename(&artifact.digest)?,
            artifact,
        )
    }

    /// Freezes a canonical, duplicate-free selection of known artifacts.
    pub fn freeze_manifest(
        &self,
        artifacts: impl IntoIterator<Item = FrozenArtifact>,
    ) -> Result<FrozenArtifactManifest, ArtifactError> {
        let mut selected = BTreeSet::new();
        for artifact in artifacts {
            self.ensure_known_frozen(&artifact)?;
            if selected.contains(&artifact) {
                return Err(ArtifactError::DuplicateFrozenArtifact);
            }
            if selected.len() >= self.quota.max_artifacts {
                return Err(ArtifactError::ArtifactCountQuotaExceeded {
                    limit: self.quota.max_artifacts,
                });
            }
            selected.insert(artifact);
        }
        Ok(FrozenArtifactManifest {
            artifacts: selected.into_iter().collect(),
        })
    }

    /// Removes direct store-owned entries without traversing replacement directories.
    pub fn close(&mut self) -> Result<(), ArtifactError> {
        if self.is_closed {
            return Ok(());
        }
        self.downloads.clear();
        let uploads = self
            .uploads
            .keys()
            .cloned()
            .map(ArtifactUploadHandle)
            .collect::<Vec<_>>();
        for upload in uploads {
            self.abort_upload(&upload)?;
        }
        let frozen = self.frozen.values().cloned().collect::<Vec<_>>();
        for artifact in frozen {
            unlink_file_at(&self.frozen_dir, digest_filename(&artifact.digest)?)?;
        }
        self.frozen_dir.sync_all().map_err(io_error)?;
        self.frozen.clear();
        self.frozen_refcounts.clear();
        fs::remove_dir(&self.staging_root).map_err(io_error)?;
        fs::remove_dir(&self.frozen_root).map_err(io_error)?;
        fs::remove_dir(&self.root).map_err(io_error)?;
        self.is_closed = true;
        Ok(())
    }

    fn ensure_open(&self) -> Result<(), ArtifactError> {
        if self.is_closed {
            Err(ArtifactError::StoreClosed)
        } else {
            Ok(())
        }
    }

    fn known_upload(&self, upload: &ArtifactUploadHandle) -> Result<&UploadEntry, ArtifactError> {
        self.uploads
            .get(upload.as_str())
            .ok_or(ArtifactError::UnknownUploadHandle)
    }

    fn known_upload_mut(
        &mut self,
        upload: &ArtifactUploadHandle,
    ) -> Result<&mut UploadEntry, ArtifactError> {
        self.uploads
            .get_mut(upload.as_str())
            .ok_or(ArtifactError::UnknownUploadHandle)
    }

    fn staged_upload(&self, upload: &ArtifactUploadHandle) -> Result<(u64, u64), ArtifactError> {
        let entry = self.known_upload(upload)?;
        match entry.state {
            UploadState::Staged { written_bytes } => Ok((entry.declared_bytes, written_bytes)),
            UploadState::Poisoned => Err(ArtifactError::UploadPoisoned),
            UploadState::PublishCleanupPending { .. } => Err(ArtifactError::UploadCleanupPending),
        }
    }

    fn poison_upload(&mut self, upload: &ArtifactUploadHandle) -> Result<(), ArtifactError> {
        self.known_upload_mut(upload)?.state = UploadState::Poisoned;
        Ok(())
    }

    fn rollback_published_link(
        &mut self,
        upload: &ArtifactUploadHandle,
        published_name: &str,
        publish_error: ArtifactError,
    ) -> ArtifactError {
        match unlink_file_at(&self.frozen_dir, published_name)
            .and_then(|()| self.frozen_dir.sync_all().map_err(io_error))
        {
            Ok(()) => publish_error,
            Err(rollback_error) => {
                if let Ok(entry) = self.known_upload_mut(upload) {
                    entry.state = UploadState::PublishCleanupPending {
                        published_name: published_name.to_owned(),
                    };
                }
                ArtifactError::PublishRollback {
                    publish: publish_error.to_string(),
                    rollback: rollback_error.to_string(),
                }
            }
        }
    }

    fn ensure_known_frozen(&self, artifact: &FrozenArtifact) -> Result<(), ArtifactError> {
        if self.frozen.get(&artifact.digest) == Some(artifact) {
            Ok(())
        } else {
            Err(ArtifactError::UnknownFrozenArtifact)
        }
    }
}

impl Drop for TrialArtifactStore {
    fn drop(&mut self) {
        if let Err(error) = self.close() {
            tracing::error!(error = %error, component = "native_graph_artifacts", "artifact store cleanup failed during drop");
        }
    }
}

/// NativeGraph artifact-store failure.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ArtifactError {
    /// The configured resource quota was internally inconsistent.
    InvalidQuota,
    /// A requested upload was larger than the per-artifact maximum.
    ArtifactBytesQuotaExceeded {
        /// The limit.
        limit: u64,
        /// The requested.
        requested: u64,
    },
    /// An upload reservation would exceed the trial-wide byte maximum.
    TotalBytesQuotaExceeded {
        /// The limit.
        limit: u64,
        /// The requested.
        requested: u64,
    },
    /// An upload reservation or frozen manifest selection would exceed the entry maximum.
    ArtifactCountQuotaExceeded {
        /// The limit.
        limit: usize,
    },
    /// A read capability would exceed the active-grant maximum.
    DownloadHandleLimit {
        /// The limit.
        limit: usize,
    },
    /// The supplied upload capability is unknown or already revoked.
    UnknownUploadHandle,
    /// The supplied download capability is unknown or already revoked.
    UnknownDownloadHandle,
    /// The supplied frozen artifact was not created by this store.
    UnknownFrozenArtifact,
    /// A capability did not name the descriptor it was issued for.
    ArtifactReferenceMismatch,
    /// A commit observed an incomplete staged stream.
    LengthMismatch {
        /// The expected.
        expected: u64,
        /// The actual.
        actual: u64,
    },
    /// A streamed write exceeded its granted length.
    UploadLengthExceeded {
        /// The expected.
        expected: u64,
        /// The actual.
        actual: u64,
    },
    /// A byte accounting operation overflowed.
    UploadLengthOverflow,
    /// A failed source, destination, or descriptor check poisoned the upload.
    UploadPoisoned,
    /// Publication needs cleanup before the upload can be reused or aborted.
    UploadCleanupPending,
    /// A frozen manifest named one artifact twice.
    DuplicateFrozenArtifact,
    /// A closed store received another operation.
    StoreClosed,
    /// A staging or frozen descriptor failed identity, length, or digest validation.
    StagingValidation(String),
    /// Publication failed and the new frozen link could not be rolled back.
    PublishRollback {
        /// The publish.
        publish: String,
        /// The rollback.
        rollback: String,
    },
    /// The OS random source could not mint an unguessable capability; nothing
    /// was issued, reserved or created.
    EntropyUnavailable,
    /// A filesystem operation failed without disclosing a store path.
    Io(String),
}

impl Display for ArtifactError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidQuota => formatter.write_str("artifact quota must be nonzero and bounded"),
            Self::ArtifactBytesQuotaExceeded { limit, requested } => {
                write!(formatter, "artifact bytes {requested} exceed limit {limit}")
            }
            Self::TotalBytesQuotaExceeded { limit, requested } => {
                write!(
                    formatter,
                    "artifact bytes {requested} exceed total limit {limit}"
                )
            }
            Self::ArtifactCountQuotaExceeded { limit } => {
                write!(formatter, "artifact count exceeds limit {limit}")
            }
            Self::DownloadHandleLimit { limit } => {
                write!(formatter, "download capability count exceeds limit {limit}")
            }
            Self::UnknownUploadHandle => formatter.write_str("unknown artifact upload handle"),
            Self::UnknownDownloadHandle => formatter.write_str("unknown artifact download handle"),
            Self::UnknownFrozenArtifact => formatter.write_str("unknown frozen artifact"),
            Self::ArtifactReferenceMismatch => {
                formatter.write_str("artifact capability does not match frozen descriptor")
            }
            Self::LengthMismatch { expected, actual } => {
                write!(
                    formatter,
                    "artifact length {actual} does not equal {expected}"
                )
            }
            Self::UploadLengthExceeded { expected, actual } => {
                write!(formatter, "artifact length {actual} exceeds {expected}")
            }
            Self::UploadLengthOverflow => {
                formatter.write_str("artifact length accounting overflow")
            }
            Self::UploadPoisoned => formatter.write_str("artifact upload was poisoned"),
            Self::UploadCleanupPending => formatter.write_str("artifact upload cleanup is pending"),
            Self::DuplicateFrozenArtifact => formatter.write_str("frozen artifact is duplicated"),
            Self::StoreClosed => formatter.write_str("artifact store is closed"),
            Self::EntropyUnavailable => {
                formatter.write_str("the OS random source could not mint an artifact capability")
            }
            Self::StagingValidation(error) => {
                write!(formatter, "artifact descriptor validation failed: {error}")
            }
            Self::PublishRollback { publish, rollback } => {
                write!(
                    formatter,
                    "artifact publish failed ({publish}) and rollback failed ({rollback})"
                )
            }
            Self::Io(error) => write!(formatter, "artifact store I/O failed: {error}"),
        }
    }
}

impl std::error::Error for ArtifactError {}

fn validate_quota(quota: ArtifactQuota) -> Result<(), ArtifactError> {
    if quota.max_artifacts == 0
        || quota.max_total_bytes == 0
        || quota.max_artifact_bytes == 0
        || quota.max_artifact_bytes > quota.max_total_bytes
        || quota.max_download_handles == 0
    {
        return Err(ArtifactError::InvalidQuota);
    }
    Ok(())
}

fn retained_bytes(frozen: &BTreeMap<ArtifactDigest, FrozenArtifact>) -> Result<u64, ArtifactError> {
    frozen.values().try_fold(0_u64, |total, artifact| {
        total
            .checked_add(artifact.length)
            .ok_or(ArtifactError::UploadLengthOverflow)
    })
}

/// One unguessable 256-bit bearer capability from the OS CSPRNG (also the
/// private store root's name), minted before any reservation or filesystem
/// effect so a refusal issues nothing.
fn new_capability() -> Result<String, ArtifactError> {
    aiperf_core::rng::os_entropy::hex::<32>().map_err(|_| ArtifactError::EntropyUnavailable)
}

fn create_private_directory(path: &Path) -> Result<(), ArtifactError> {
    DirBuilder::new()
        .mode(0o700)
        .create(path)
        .map_err(io_error)?;
    fs::set_permissions(path, fs::Permissions::from_mode(0o700)).map_err(io_error)?;
    let metadata = fs::symlink_metadata(path).map_err(io_error)?;
    if metadata.file_type().is_symlink() || !metadata.is_dir() {
        return Err(ArtifactError::Io(
            "artifact directory validation failed".to_owned(),
        ));
    }
    Ok(())
}

fn cleanup_empty_directories(paths: impl IntoIterator<Item = impl AsRef<Path>>) {
    for path in paths {
        let _ = fs::remove_dir(path);
    }
}

fn open_private_directory(path: &Path) -> Result<File, ArtifactError> {
    OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_CLOEXEC | libc::O_DIRECTORY | libc::O_NOFOLLOW)
        .open(path)
        .map_err(io_error)
}

fn name_as_c_string(name: &str) -> Result<CString, ArtifactError> {
    if name.is_empty() || name.contains('/') {
        return Err(ArtifactError::StagingValidation(
            "artifact entry name is invalid".to_owned(),
        ));
    }
    CString::new(name).map_err(|_| {
        ArtifactError::StagingValidation("artifact entry name contains NUL".to_owned())
    })
}

fn open_new_regular_file_at(directory: &File, name: &str) -> Result<File, ArtifactError> {
    let name = name_as_c_string(name)?;
    // The directory descriptor is retained by the store; the returned descriptor owns this file.
    let descriptor = unsafe {
        libc::openat(
            directory.as_raw_fd(),
            name.as_ptr(),
            libc::O_CREAT | libc::O_EXCL | libc::O_RDWR | libc::O_CLOEXEC | libc::O_NOFOLLOW,
            0o600,
        )
    };
    if descriptor < 0 {
        return Err(io_error(io::Error::last_os_error()));
    }
    // `openat` returned a unique owned descriptor on the successful branch above.
    Ok(unsafe { File::from_raw_fd(descriptor) })
}

fn open_existing_regular_file_at(directory: &File, name: &str) -> Result<File, ArtifactError> {
    let name = name_as_c_string(name)?;
    // The directory descriptor cannot be redirected by replacement of its path.
    let descriptor = unsafe {
        libc::openat(
            directory.as_raw_fd(),
            name.as_ptr(),
            // Validation rejects special files after open; a FIFO must not block it.
            libc::O_RDONLY | libc::O_CLOEXEC | libc::O_NOFOLLOW | libc::O_NONBLOCK,
        )
    };
    if descriptor < 0 {
        return Err(io_error(io::Error::last_os_error()));
    }
    // `openat` returned a unique owned descriptor on the successful branch above.
    Ok(unsafe { File::from_raw_fd(descriptor) })
}

#[cfg(target_os = "linux")]
fn link_file_at(
    source: &File,
    source_directory: &File,
    source_name: &str,
    target_directory: &File,
    target_name: &str,
) -> io::Result<()> {
    let target_name = name_as_c_string(target_name).map_err(artifact_error_to_io)?;
    link_file_at_with(source, source_directory, source_name, |fd, name, flags| {
        // SAFETY: retained descriptors are live; both names are NUL-terminated.
        // linkat never replaces an existing destination.
        let result = unsafe {
            libc::linkat(
                fd,
                name.as_ptr(),
                target_directory.as_raw_fd(),
                target_name.as_ptr(),
                flags,
            )
        };
        if result == 0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error())
        }
    })
}

#[cfg(target_os = "linux")]
fn link_file_at_with(
    source: &File,
    source_directory: &File,
    source_name: &str,
    mut link: impl FnMut(libc::c_int, &CStr, libc::c_int) -> io::Result<()>,
) -> io::Result<()> {
    // AT_EMPTY_PATH can require CAP_DAC_READ_SEARCH; the procfd route supplies
    // the unprivileged retained-inode equivalent.
    let error = match link(source.as_raw_fd(), c"", libc::AT_EMPTY_PATH) {
        Ok(()) => return Ok(()),
        Err(error)
            if matches!(
                error.raw_os_error(),
                Some(libc::ENOENT | libc::EPERM | libc::EOPNOTSUPP | libc::ENOSYS)
            ) =>
        {
            let proc_source = CString::new(format!("/proc/self/fd/{}", source.as_raw_fd()))
                .map_err(|_| io::Error::from(io::ErrorKind::InvalidInput))?;
            match link(libc::AT_FDCWD, &proc_source, libc::AT_SYMLINK_FOLLOW) {
                Ok(()) => return Ok(()),
                Err(error)
                    if matches!(
                        error.raw_os_error(),
                        Some(
                            libc::ENOENT
                                | libc::ENOTDIR
                                | libc::EACCES
                                | libc::EPERM
                                | libc::EOPNOTSUPP
                                | libc::ENOSYS
                        )
                    ) =>
                {
                    error
                }
                Err(error) => return Err(error),
            }
        }
        Err(error) => return Err(error),
    };
    // Staging is already named, private and directory-pinned. The caller checks
    // the linked inode AND digest before issuing an artifact capability. Unlike
    // descriptor publication, this path detects rather than prevents substitution.
    let name = name_as_c_string(source_name).map_err(artifact_error_to_io)?;
    link(source_directory.as_raw_fd(), &name, 0)?;
    tracing::warn!(error = %error, "native graph artifact publication uses named-source identity detection, not substitution prevention");
    Ok(())
}

#[cfg(target_os = "macos")]
fn link_file_at(
    source: &File,
    _source_directory: &File,
    _source_name: &str,
    target_directory: &File,
    target_name: &str,
) -> io::Result<()> {
    let target_name = name_as_c_string(target_name).map_err(artifact_error_to_io)?;
    let mut source_path = [0 as libc::c_char; libc::PATH_MAX as usize];
    // macOS has no `AT_EMPTY_PATH`; resolve the retained descriptor's current path, then link it
    // into the retained target directory. The caller validates the published inode against the
    // still-open source descriptor and rolls the link back before accepting it if they differ.
    let result = unsafe {
        libc::fcntl(
            source.as_raw_fd(),
            libc::F_GETPATH,
            source_path.as_mut_ptr(),
        )
    };
    if result < 0 {
        return Err(io::Error::last_os_error());
    }
    let result = unsafe {
        libc::linkat(
            libc::AT_FDCWD,
            source_path.as_ptr(),
            target_directory.as_raw_fd(),
            target_name.as_ptr(),
            0,
        )
    };
    if result == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

fn unlink_matching_file_at(
    directory: &File,
    name: &str,
    source: &fs::Metadata,
) -> Result<(), ArtifactError> {
    let c_name = name_as_c_string(name)?;
    let mut target = std::mem::MaybeUninit::<libc::stat>::uninit();
    // SAFETY: the directory and C string are live; fstatat initializes `target` on success.
    let result = unsafe {
        libc::fstatat(
            directory.as_raw_fd(),
            c_name.as_ptr(),
            target.as_mut_ptr(),
            libc::AT_SYMLINK_NOFOLLOW,
        )
    };
    if result != 0 {
        let error = io::Error::last_os_error();
        return if error.kind() == io::ErrorKind::NotFound {
            Ok(())
        } else {
            Err(io_error(error))
        };
    }
    // SAFETY: successful fstatat initialized every field read here.
    let target = unsafe { target.assume_init() };
    #[cfg(target_os = "linux")]
    let target_device = target.st_dev;
    // macOS dev_t is signed 32-bit; match MetadataExt's u64 representation.
    #[cfg(target_os = "macos")]
    let target_device = target.st_dev as u64;
    if target_device == source.dev() && target.st_ino == source.ino() {
        // Identity detection, not atomic exclusion of same-UID directory mutation.
        unlink_file_at(directory, name)?;
    }
    Ok(())
}

fn unlink_file_at(directory: &File, name: &str) -> Result<(), ArtifactError> {
    let name = name_as_c_string(name)?;
    // `unlinkat` names one direct child of the retained private directory and never recurses.
    let result = unsafe { libc::unlinkat(directory.as_raw_fd(), name.as_ptr(), 0) };
    if result == 0 {
        return Ok(());
    }
    let error = io::Error::last_os_error();
    if error.kind() == io::ErrorKind::NotFound {
        Ok(())
    } else {
        Err(io_error(error))
    }
}

fn write_staging_bytes(
    file: &mut File,
    declared_bytes: u64,
    written_bytes: u64,
    reader: &mut dyn Read,
) -> Result<u64, ArtifactError> {
    validate_open_regular(file, written_bytes).map_err(ArtifactError::StagingValidation)?;
    file.seek(SeekFrom::End(0)).map_err(io_error)?;
    let mut total = written_bytes;
    let mut buffer = [0_u8; 16 * 1024];
    loop {
        let count = reader.read(&mut buffer).map_err(io_error)?;
        if count == 0 {
            return Ok(total);
        }
        total = total
            .checked_add(u64::try_from(count).map_err(|_| ArtifactError::UploadLengthOverflow)?)
            .ok_or(ArtifactError::UploadLengthOverflow)?;
        if total > declared_bytes {
            return Err(ArtifactError::UploadLengthExceeded {
                expected: declared_bytes,
                actual: total,
            });
        }
        file.write_all(&buffer[..count]).map_err(io_error)?;
    }
}

fn rehash_staging_file(
    file: &mut File,
    expected_length: u64,
) -> Result<ArtifactDigest, ArtifactError> {
    let before =
        validate_open_regular(file, expected_length).map_err(ArtifactError::StagingValidation)?;
    file.sync_all().map_err(io_error)?;
    file.seek(SeekFrom::Start(0)).map_err(io_error)?;
    let mut hasher = blake3::Hasher::new();
    let mut length = 0_u64;
    let mut buffer = [0_u8; 16 * 1024];
    loop {
        let count = file.read(&mut buffer).map_err(io_error)?;
        if count == 0 {
            break;
        }
        length = length
            .checked_add(u64::try_from(count).map_err(|_| ArtifactError::UploadLengthOverflow)?)
            .ok_or(ArtifactError::UploadLengthOverflow)?;
        hasher.update(&buffer[..count]);
    }
    let after =
        validate_open_regular(file, expected_length).map_err(ArtifactError::StagingValidation)?;
    if before != after || length != expected_length {
        return Err(ArtifactError::StagingValidation(
            "staging descriptor changed during validation".to_owned(),
        ));
    }
    ArtifactDigest::parse(format!("blake3:{}", hasher.finalize().to_hex()))
        .map_err(|error| ArtifactError::StagingValidation(error.to_string()))
}

fn validate_frozen_file_at(
    directory: &File,
    name: &str,
    artifact: &FrozenArtifact,
    expected_identity: Option<FileIdentity>,
) -> Result<(), ArtifactError> {
    let mut file = open_existing_regular_file_at(directory, name)?;
    let identity =
        validate_open_regular(&file, artifact.length).map_err(ArtifactError::StagingValidation)?;
    if expected_identity.is_some_and(|expected| expected != identity) {
        return Err(ArtifactError::StagingValidation(
            "published descriptor does not match the retained upload descriptor".to_owned(),
        ));
    }
    read_validated_bytes(&mut file, artifact).map(|_| ())
}

fn read_frozen_file_at(
    directory: &File,
    name: &str,
    artifact: &FrozenArtifact,
) -> Result<Vec<u8>, ArtifactError> {
    let mut file = open_existing_regular_file_at(directory, name)?;
    read_validated_bytes(&mut file, artifact)
}

fn read_validated_bytes(
    file: &mut File,
    artifact: &FrozenArtifact,
) -> Result<Vec<u8>, ArtifactError> {
    let before =
        validate_open_regular(file, artifact.length).map_err(ArtifactError::StagingValidation)?;
    let capacity = usize::try_from(artifact.length).map_err(|_| {
        ArtifactError::StagingValidation("artifact length cannot fit in memory".to_owned())
    })?;
    let mut bytes = Vec::with_capacity(capacity);
    file.seek(SeekFrom::Start(0)).map_err(io_error)?;
    let mut hasher = blake3::Hasher::new();
    let mut length = 0_u64;
    let mut buffer = [0_u8; 16 * 1024];
    loop {
        let count = file.read(&mut buffer).map_err(io_error)?;
        if count == 0 {
            break;
        }
        length = length
            .checked_add(u64::try_from(count).map_err(|_| ArtifactError::UploadLengthOverflow)?)
            .ok_or(ArtifactError::UploadLengthOverflow)?;
        bytes.extend_from_slice(&buffer[..count]);
        hasher.update(&buffer[..count]);
    }
    let after =
        validate_open_regular(file, artifact.length).map_err(ArtifactError::StagingValidation)?;
    if before != after || length != artifact.length {
        return Err(ArtifactError::StagingValidation(
            "frozen descriptor changed during validation".to_owned(),
        ));
    }
    let actual = ArtifactDigest::parse(format!("blake3:{}", hasher.finalize().to_hex()))
        .map_err(|error| ArtifactError::StagingValidation(error.to_string()))?;
    if actual != artifact.digest {
        return Err(ArtifactError::StagingValidation(
            "frozen descriptor digest mismatch".to_owned(),
        ));
    }
    Ok(bytes)
}

fn validate_open_regular(file: &File, expected_length: u64) -> Result<FileIdentity, String> {
    let metadata = file.metadata().map_err(|error| error.to_string())?;
    if !metadata.file_type().is_file() || metadata.nlink() == 0 || metadata.len() != expected_length
    {
        return Err("artifact descriptor is not the expected regular file".to_owned());
    }
    Ok(FileIdentity {
        device: metadata.dev(),
        inode: metadata.ino(),
        length: metadata.len(),
        modified_seconds: metadata.mtime(),
        modified_nanoseconds: metadata.mtime_nsec(),
        changed_seconds: metadata.ctime(),
        changed_nanoseconds: metadata.ctime_nsec(),
    })
}

fn digest_filename(digest: &ArtifactDigest) -> Result<&str, ArtifactError> {
    digest.as_str().strip_prefix("blake3:").ok_or_else(|| {
        ArtifactError::StagingValidation("artifact digest lacks blake3 prefix".to_owned())
    })
}

fn artifact_error_to_io(error: ArtifactError) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, error.to_string())
}

fn io_error(error: io::Error) -> ArtifactError {
    ArtifactError::Io(error.to_string())
}

/// Timing-free access to the original frozen-file boundary for OS integration proof.
#[cfg(any(test, feature = "test-util"))]
#[doc(hidden)]
pub struct FrozenFileBoundaryProbe;

#[cfg(any(test, feature = "test-util"))]
impl FrozenFileBoundaryProbe {
    /// Open the same private directory custody used by the artifact store.
    pub fn open_directory(path: &Path) -> Result<File, ArtifactError> {
        open_private_directory(path)
    }

    /// Validate a named frozen member through the production descriptor checks.
    pub fn validate(
        directory: &File,
        name: &str,
        artifact: &FrozenArtifact,
    ) -> Result<(), ArtifactError> {
        validate_frozen_file_at(directory, name, artifact, None)
    }

    /// Read a named frozen member through the production descriptor checks.
    pub fn read(
        directory: &File,
        name: &str,
        artifact: &FrozenArtifact,
    ) -> Result<Vec<u8>, ArtifactError> {
        read_frozen_file_at(directory, name, artifact)
    }
}

impl FrozenArtifactManifest {
    /// Returns canonical immutable artifacts in digest order.
    pub fn artifacts(&self) -> &[FrozenArtifact] {
        &self.artifacts
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    fn quota(max_artifacts: usize) -> ArtifactQuota {
        ArtifactQuota {
            max_artifacts,
            max_total_bytes: 1024,
            max_artifact_bytes: 256,
            max_download_handles: 8,
        }
    }

    fn freeze(store: &mut TrialArtifactStore, bytes: &[u8]) -> FrozenArtifactReference {
        let upload = store
            .begin_upload(bytes.len() as u64)
            .expect("fixture upload capability is issued");
        store
            .write_upload(&upload, &mut Cursor::new(bytes.to_vec()))
            .expect("fixture bytes are uploaded");
        let artifact = store
            .commit_upload(&upload)
            .expect("fixture artifact is frozen");
        store
            .issue_reference(&artifact)
            .expect("fixture reference is issued")
    }

    /// Every capability is an independent 256-bit OS-random bearer token: no
    /// upload, download or store root can be guessed from another.
    #[test]
    fn capabilities_are_independent_256_bit_tokens() {
        let parent = tempfile::tempdir().unwrap();
        let mut store = TrialArtifactStore::new(parent.path(), quota(4)).unwrap();
        let sibling = TrialArtifactStore::new(parent.path(), quota(4)).unwrap();
        let reference = freeze(&mut store, b"frozen");
        let upload = store.begin_upload(3).unwrap();
        let download = store.issue_download(reference.artifact()).unwrap();
        let root_token = |store: &TrialArtifactStore| {
            store
                .root
                .file_name()
                .and_then(|name| name.to_str())
                .and_then(|name| name.strip_prefix("native-graph-artifacts-"))
                .unwrap()
                .to_owned()
        };
        let tokens = [
            root_token(&store),
            root_token(&sibling),
            reference.download().as_str().to_owned(),
            upload.as_str().to_owned(),
            download.as_str().to_owned(),
        ];
        for token in &tokens {
            assert_eq!(token.len(), 64, "{token:?}");
            assert!(
                token
                    .bytes()
                    .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f')),
                "{token:?}"
            );
        }
        assert_eq!(tokens.iter().collect::<BTreeSet<_>>().len(), tokens.len());
    }

    #[cfg(target_os = "linux")]
    fn injected_link(
        source: &File,
        source_directory: &File,
        source_name: &str,
        target_directory: &File,
        target_name: &str,
        errors: &[i32],
    ) -> io::Result<()> {
        let target_name = CString::new(target_name).unwrap();
        let mut errors = errors.iter();
        link_file_at_with(source, source_directory, source_name, |fd, name, flags| {
            if let Some(&error) = errors.next() {
                return Err(io::Error::from_raw_os_error(error));
            }
            // SAFETY: test-owned live descriptors and valid C strings.
            let result = unsafe {
                libc::linkat(
                    fd,
                    name.as_ptr(),
                    target_directory.as_raw_fd(),
                    target_name.as_ptr(),
                    flags,
                )
            };
            if result == 0 {
                Ok(())
            } else {
                Err(io::Error::last_os_error())
            }
        })
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn descriptor_procfd_and_named_publication_preserve_validated_artifact_bytes() {
        for errors in [
            vec![],
            vec![libc::ENOENT],
            vec![libc::EPERM],
            vec![libc::ENOENT, libc::ENOENT],
            vec![libc::EPERM, libc::EACCES],
            vec![libc::EOPNOTSUPP],
            vec![libc::ENOENT, libc::ENOTDIR],
            vec![libc::ENOENT, libc::EPERM],
            vec![libc::ENOENT, libc::EOPNOTSUPP],
            vec![libc::ENOENT, libc::ENOSYS],
            vec![libc::ENOSYS],
        ] {
            let root = tempfile::tempdir().unwrap();
            let mut store = TrialArtifactStore::new(root.path(), quota(2)).unwrap();
            let upload = store.begin_upload(4).unwrap();
            store
                .write_upload(&upload, &mut Cursor::new(b"safe"))
                .unwrap();
            let artifact = store
                .commit_upload_with_link(&upload, |source, staging, name, frozen, target| {
                    injected_link(source, staging, name, frozen, target, &errors)
                })
                .unwrap();
            assert_eq!(store.read_frozen(&artifact).unwrap(), b"safe", "{errors:?}");
            let reference = store.issue_reference(&artifact).unwrap();
            assert_eq!(reference.artifact().length(), 4);
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn publication_routes_and_warns_only_after_successful_named_link() {
        #[derive(Clone, Default)]
        struct Capture(std::sync::Arc<std::sync::Mutex<Vec<String>>>);
        impl tracing::field::Visit for Capture {
            fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
                if field.name() == "message" {
                    self.0.lock().unwrap().push(format!("{value:?}"));
                }
            }
        }
        impl tracing::Subscriber for Capture {
            fn enabled(&self, _: &tracing::Metadata<'_>) -> bool {
                true
            }
            fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
                tracing::span::Id::from_u64(1)
            }
            fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
            fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
            fn event(&self, event: &tracing::Event<'_>) {
                assert_eq!(*event.metadata().level(), tracing::Level::WARN);
                event.record(&mut self.clone());
            }
            fn enter(&self, _: &tracing::span::Id) {}
            fn exit(&self, _: &tracing::span::Id) {}
        }
        let capture = Capture::default();
        let dispatch = tracing::Dispatch::new(capture.clone());
        // Keeping two dispatches disables tracing-core 0.1.36's JustOne fast path
        // for newly acquired rebuilders. A registrar that already acquired JustOne
        // can still race the dispatch rebuild and cache Never; this is not exclusion.
        let _registration_guard = tracing::Dispatch::new(capture.clone());
        let root = tempfile::tempdir().unwrap();
        let directory = open_private_directory(root.path()).unwrap();
        let source = open_new_regular_file_at(&directory, "source").unwrap();
        let mut cases = vec![(vec![], vec!["descriptor"], None, false)];
        for first in [libc::ENOENT, libc::EPERM, libc::EOPNOTSUPP, libc::ENOSYS] {
            cases.push((vec![first], vec!["descriptor", "procfd"], None, false));
            for procfd in [
                libc::ENOENT,
                libc::ENOTDIR,
                libc::EACCES,
                libc::EPERM,
                libc::EOPNOTSUPP,
                libc::ENOSYS,
            ] {
                cases.push((
                    vec![first, procfd],
                    vec!["descriptor", "procfd", "named"],
                    None,
                    true,
                ));
            }
        }
        for terminal in [libc::EINVAL, libc::EISDIR, libc::EIO, libc::EEXIST] {
            cases.push((vec![terminal], vec!["descriptor"], Some(terminal), false));
            cases.push((
                vec![libc::ENOENT, terminal],
                vec!["descriptor", "procfd"],
                Some(terminal),
                false,
            ));
        }
        for terminal in [
            libc::EEXIST,
            libc::EINVAL,
            libc::EISDIR,
            libc::EIO,
            libc::ENOENT,
            libc::ENOTDIR,
            libc::EACCES,
            libc::EPERM,
            libc::EOPNOTSUPP,
            libc::ENOSYS,
        ] {
            cases.push((
                vec![libc::ENOENT, libc::ENOENT, terminal],
                vec!["descriptor", "procfd", "named"],
                Some(terminal),
                false,
            ));
        }
        for (errors, expected_routes, expected_error, warns) in cases {
            capture.0.lock().unwrap().clear();
            let mut routes = Vec::new();
            let result = tracing::dispatcher::with_default(&dispatch, || {
                link_file_at_with(&source, &directory, "source", |fd, name, flags| {
                    let route = match flags {
                        libc::AT_EMPTY_PATH => {
                            assert_eq!(fd, source.as_raw_fd());
                            assert_eq!(name, c"");
                            "descriptor"
                        }
                        libc::AT_SYMLINK_FOLLOW => {
                            assert_eq!(fd, libc::AT_FDCWD);
                            assert_eq!(
                                name.to_bytes(),
                                format!("/proc/self/fd/{}", source.as_raw_fd()).as_bytes()
                            );
                            "procfd"
                        }
                        0 => {
                            assert_eq!(fd, directory.as_raw_fd());
                            assert_eq!(name, c"source");
                            "named"
                        }
                        _ => panic!("unexpected flags: {flags}"),
                    };
                    let index = routes.len();
                    routes.push(route);
                    errors
                        .get(index)
                        .map_or(Ok(()), |&errno| Err(io::Error::from_raw_os_error(errno)))
                })
            });
            assert_eq!(routes, expected_routes, "{errors:?}");
            if expected_error.is_none() {
                assert!(result.is_ok(), "{errors:?}: {result:?}");
            }
            assert_eq!(
                result.err().and_then(|error| error.raw_os_error()),
                expected_error
            );
            let messages = capture.0.lock().unwrap();
            if warns {
                assert_eq!(
                    messages.as_slice(),
                    [
                        "native graph artifact publication uses named-source identity detection, not substitution prevention"
                    ]
                );
            } else {
                assert!(messages.is_empty(), "{errors:?}: {messages:?}");
            }
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn publication_does_not_downgrade_integrity_errors_or_replace_existing_bytes() {
        for errors in [
            vec![libc::EIO],
            vec![libc::EINVAL],
            vec![libc::EISDIR],
            vec![libc::ENOENT, libc::EIO],
            vec![libc::ENOENT, libc::ENOENT, libc::EIO],
        ] {
            let root = tempfile::tempdir().unwrap();
            let mut store = TrialArtifactStore::new(root.path(), quota(1)).unwrap();
            let upload = store.begin_upload(4).unwrap();
            store
                .write_upload(&upload, &mut Cursor::new(b"safe"))
                .unwrap();
            assert!(
                store
                    .commit_upload_with_link(&upload, |source, staging, name, frozen, target| {
                        injected_link(source, staging, name, frozen, target, &errors)
                    })
                    .is_err()
            );
            assert!(store.frozen.is_empty());
            store.abort_upload(&upload).unwrap();
        }
        let root = tempfile::tempdir().unwrap();
        let directory = open_private_directory(root.path()).unwrap();
        let source = open_new_regular_file_at(&directory, "source").unwrap();
        fs::write(root.path().join("target"), b"foreign").unwrap();
        for errors in [vec![], vec![libc::ENOENT], vec![libc::ENOENT, libc::ENOENT]] {
            let error = injected_link(&source, &directory, "source", &directory, "target", &errors)
                .unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::AlreadyExists);
            assert_eq!(fs::read(root.path().join("target")).unwrap(), b"foreign");
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn named_publication_detects_same_bytes_on_a_substituted_source_inode() {
        for retain_original_name in [false, true] {
            let root = tempfile::tempdir().unwrap();
            let mut store = TrialArtifactStore::new(root.path(), quota(1)).unwrap();
            let upload = store.begin_upload(4).unwrap();
            store
                .write_upload(&upload, &mut Cursor::new(b"safe"))
                .unwrap();
            let result =
                store.commit_upload_with_link(&upload, |source, staging, name, frozen, target| {
                    let target = CString::new(target).unwrap();
                    link_file_at_with(source, staging, name, |fd, source_name, flags| {
                        if flags != 0 {
                            return Err(io::Error::from_raw_os_error(libc::ENOENT));
                        }
                        if retain_original_name {
                            // Keep the retained descriptor valid (nlink > 0) so the
                            // test reaches the published-inode comparison, not only
                            // the original descriptor's unlinked-inode refusal.
                            // SAFETY: live test directory and valid direct-child names.
                            let moved = unsafe {
                                libc::renameat(
                                    staging.as_raw_fd(),
                                    source_name.as_ptr(),
                                    staging.as_raw_fd(),
                                    c"retained-original".as_ptr(),
                                )
                            };
                            assert_eq!(moved, 0, "{}", io::Error::last_os_error());
                        } else {
                            unlink_file_at(staging, name).unwrap();
                        }
                        let mut replacement = open_new_regular_file_at(staging, name).unwrap();
                        replacement.write_all(b"safe").unwrap();
                        replacement.sync_all().unwrap();
                        // SAFETY: test-owned live descriptors and valid C strings.
                        let result = unsafe {
                            libc::linkat(
                                fd,
                                source_name.as_ptr(),
                                frozen.as_raw_fd(),
                                target.as_ptr(),
                                flags,
                            )
                        };
                        if result == 0 {
                            Ok(())
                        } else {
                            Err(io::Error::last_os_error())
                        }
                    })
                });
            assert!(
                matches!(result, Err(ArtifactError::StagingValidation(_))),
                "{result:?}"
            );
            assert!(
                store.frozen.is_empty(),
                "no capability may authorize substituted bytes"
            );
            assert!(fs::read_dir(&store.frozen_root).unwrap().next().is_none());
            store.abort_upload(&upload).unwrap();
        }
    }

    fn pending_upload(store: &mut TrialArtifactStore) -> (ArtifactUploadHandle, String) {
        let upload = store.begin_upload(4).unwrap();
        store
            .write_upload(&upload, &mut Cursor::new(b"safe"))
            .unwrap();
        let digest = ArtifactDigest::parse(format!("blake3:{}", blake3::hash(b"safe"))).unwrap();
        let name = digest_filename(&digest).unwrap().to_owned();
        // A directory makes real unlinkat rollback fail even when the test runs as root.
        fs::create_dir(store.frozen_root.join(&name)).unwrap();
        let error = store.rollback_published_link(
            &upload,
            &name,
            ArtifactError::StagingValidation("injected publication failure".to_owned()),
        );
        assert!(matches!(error, ArtifactError::PublishRollback { .. }));
        assert_eq!(
            store.commit_upload(&upload),
            Err(ArtifactError::UploadCleanupPending)
        );
        fs::remove_dir(store.frozen_root.join(&name)).unwrap();
        (upload, name)
    }

    #[test]
    fn abort_pending_publication_preserves_foreign_names_and_releases_only_upload_quota() {
        for bytes in [b"safe".as_slice(), b"foreign".as_slice()] {
            let root = tempfile::tempdir().unwrap();
            let mut store = TrialArtifactStore::new(root.path(), quota(2)).unwrap();
            let (upload, name) = pending_upload(&mut store);
            let target = store.frozen_root.join(&name);
            fs::write(&target, bytes).unwrap();
            store.abort_upload(&upload).unwrap();
            assert_eq!(fs::read(&target).unwrap(), bytes);
            assert!(store.uploads.is_empty());
            assert_eq!(store.reserved_bytes, 0);
            assert!(store.frozen.is_empty(), "foreign bytes gain no capability");
            assert_eq!(
                store.abort_upload(&upload),
                Err(ArtifactError::UnknownUploadHandle)
            );
            // Foreign entries are not store-owned; the fixture removes its own entry.
            fs::remove_file(target).unwrap();
            store.close().unwrap();
        }
    }

    #[test]
    fn abort_pending_publication_preserves_adopted_same_or_different_inode() {
        for same_inode in [true, false] {
            let root = tempfile::tempdir().unwrap();
            let mut store = TrialArtifactStore::new(root.path(), quota(3)).unwrap();
            let (upload, name) = pending_upload(&mut store);
            let target = store.frozen_root.join(&name);
            if same_inode {
                fs::hard_link(store.staging_root.join(upload.as_str()), &target).unwrap();
            } else {
                fs::write(&target, b"safe").unwrap();
            }
            // Actual commit_upload EEXIST validation adopts this published name.
            let surviving = freeze(&mut store, b"safe");
            store.abort_upload(&upload).unwrap();
            assert_eq!(store.read_frozen(surviving.artifact()).unwrap(), b"safe");
            let mut downloaded = Vec::new();
            store
                .copy_download(surviving.download(), &mut downloaded)
                .unwrap();
            assert_eq!(downloaded, b"safe");
            assert_eq!(store.frozen_refcounts[surviving.artifact().digest()], 1);
            assert_eq!(store.reserved_bytes, 0);
            store.close().unwrap();
        }
    }

    #[test]
    fn abort_pending_publication_removes_owned_unadopted_link_or_accepts_missing_name() {
        for present in [true, false] {
            let root = tempfile::tempdir().unwrap();
            let mut store = TrialArtifactStore::new(root.path(), quota(2)).unwrap();
            let (upload, name) = pending_upload(&mut store);
            let target = store.frozen_root.join(&name);
            if present {
                fs::hard_link(store.staging_root.join(upload.as_str()), &target).unwrap();
            }
            store.abort_upload(&upload).unwrap();
            assert!(!target.exists());
            assert!(store.uploads.is_empty());
            assert_eq!(store.reserved_bytes, 0);
            store.close().unwrap();
        }
    }

    #[test]
    fn abort_pending_publication_does_not_follow_a_symlink_to_its_own_inode() {
        let root = tempfile::tempdir().unwrap();
        let mut store = TrialArtifactStore::new(root.path(), quota(2)).unwrap();
        let (upload, name) = pending_upload(&mut store);
        let target = store.frozen_root.join(&name);
        let staged = store.staging_root.join(upload.as_str());
        std::os::unix::fs::symlink(&staged, &target).unwrap();
        store.abort_upload(&upload).unwrap();
        assert_eq!(fs::read_link(&target).unwrap(), staged);
        assert!(
            !target.exists(),
            "the preserved foreign symlink is now dangling"
        );
        fs::remove_file(target).unwrap();
        store.close().unwrap();
    }

    #[test]
    fn abort_pending_metadata_failure_retains_capability_and_quota_until_retry() {
        let root = tempfile::tempdir().unwrap();
        let mut store = TrialArtifactStore::new(root.path(), quota(2)).unwrap();
        let (upload, _) = pending_upload(&mut store);
        // A regular descriptor deterministically makes fstatat return ENOTDIR.
        let directory = std::mem::replace(&mut store.frozen_dir, tempfile::tempfile().unwrap());
        let result = store.abort_upload(&upload);
        store.frozen_dir = directory;
        assert!(matches!(result, Err(ArtifactError::Io(_))), "{result:?}");
        assert_eq!(store.reserved_bytes, 4);
        assert!(store.staging_root.join(upload.as_str()).exists());
        assert_eq!(
            store.commit_upload(&upload),
            Err(ArtifactError::UploadCleanupPending)
        );
        store.abort_upload(&upload).unwrap();
        assert_eq!(store.reserved_bytes, 0);
        store.close().unwrap();
    }

    #[test]
    fn forget_undispatched_reference_reclaims_the_artifact_count_quota() {
        let root = tempfile::tempdir().expect("temporary artifact root");
        let mut store =
            TrialArtifactStore::new(root.path(), quota(1)).expect("store is constructed");

        let rejected = freeze(&mut store, b"admitted-then-rejected");
        assert_eq!(
            store.begin_upload(4),
            Err(ArtifactError::ArtifactCountQuotaExceeded { limit: 1 })
        );

        store
            .forget_undispatched_reference(&rejected)
            .expect("undispatched reference is forgotten");

        let upload = store
            .begin_upload(4)
            .expect("quota slot was reclaimed after forgetting the rejected action");
        store
            .write_upload(&upload, &mut Cursor::new(b"next".to_vec()))
            .expect("fixture bytes are uploaded");
        store.commit_upload(&upload).expect("fixture is frozen");
    }

    #[test]
    fn forget_undispatched_reference_keeps_a_content_identical_artifact_readable() {
        let root = tempfile::tempdir().expect("temporary artifact root");
        let mut store =
            TrialArtifactStore::new(root.path(), quota(2)).expect("store is constructed");

        let rejected = freeze(&mut store, b"duplicate-bytes");
        let surviving = freeze(&mut store, b"duplicate-bytes");
        assert_eq!(rejected.artifact().digest(), surviving.artifact().digest());

        store
            .forget_undispatched_reference(&rejected)
            .expect("undispatched reference is forgotten");

        let bytes = store
            .read_frozen(surviving.artifact())
            .expect("the surviving commit's content remains readable by digest");
        assert_eq!(bytes, b"duplicate-bytes");
    }
}
