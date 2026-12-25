// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Fail-closed evaluation artifact contracts for platforms without descriptor-relative storage.

use std::{
    fmt::{self, Display, Formatter},
    io::{Read, Write},
    path::Path,
};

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
    _unconstructible: (),
}

impl TrialArtifactStore {
    /// Refuses to create a store where descriptor-relative no-follow operations are unavailable.
    pub fn new(_parent: &Path, quota: ArtifactQuota) -> Result<Self, ArtifactError> {
        validate_quota(quota)?;
        Err(unsupported_platform())
    }

    /// Refuses uploads because secure artifact storage is unavailable on this platform.
    pub fn begin_upload(
        &mut self,
        _declared_bytes: u64,
    ) -> Result<ArtifactUploadHandle, ArtifactError> {
        Err(unsupported_platform())
    }

    /// Refuses uploads because secure artifact storage is unavailable on this platform.
    pub fn write_upload(
        &mut self,
        _upload: &ArtifactUploadHandle,
        _reader: &mut dyn Read,
    ) -> Result<(), ArtifactError> {
        Err(unsupported_platform())
    }

    /// Refuses publication because secure artifact storage is unavailable on this platform.
    pub fn commit_upload(
        &mut self,
        _upload: &ArtifactUploadHandle,
    ) -> Result<FrozenArtifact, ArtifactError> {
        Err(unsupported_platform())
    }

    /// Refuses upload mutation because secure artifact storage is unavailable on this platform.
    pub fn abort_upload(&mut self, _upload: &ArtifactUploadHandle) -> Result<(), ArtifactError> {
        Err(unsupported_platform())
    }

    /// Refuses capability issuance because secure artifact storage is unavailable on this platform.
    pub fn issue_download(
        &mut self,
        _artifact: &FrozenArtifact,
    ) -> Result<ArtifactDownloadHandle, ArtifactError> {
        Err(unsupported_platform())
    }

    /// Refuses capability issuance because secure artifact storage is unavailable on this platform.
    pub fn issue_reference(
        &mut self,
        _artifact: &FrozenArtifact,
    ) -> Result<FrozenArtifactReference, ArtifactError> {
        Err(unsupported_platform())
    }

    /// Refuses reads because secure artifact storage is unavailable on this platform.
    pub fn copy_download(
        &mut self,
        _download: &ArtifactDownloadHandle,
        _writer: &mut dyn Write,
    ) -> Result<(), ArtifactError> {
        Err(unsupported_platform())
    }

    /// Refuses capability mutation because secure artifact storage is unavailable on this platform.
    pub fn revoke_reference(
        &mut self,
        _reference: &FrozenArtifactReference,
    ) -> Result<(), ArtifactError> {
        Err(unsupported_platform())
    }

    /// Refuses capability mutation because secure artifact storage is unavailable on this platform.
    #[cfg(any(test, feature = "test-util"))]
    pub fn forget_undispatched_reference(
        &mut self,
        _reference: &FrozenArtifactReference,
    ) -> Result<(), ArtifactError> {
        Err(unsupported_platform())
    }

    /// Refuses reads because secure artifact storage is unavailable on this platform.
    pub fn read_frozen(&self, _artifact: &FrozenArtifact) -> Result<Vec<u8>, ArtifactError> {
        Err(unsupported_platform())
    }

    /// Refuses manifest creation because secure artifact storage is unavailable on this platform.
    pub fn freeze_manifest(
        &self,
        _artifacts: impl IntoIterator<Item = FrozenArtifact>,
    ) -> Result<FrozenArtifactManifest, ArtifactError> {
        Err(unsupported_platform())
    }

    /// No resources can be opened by the fail-closed implementation.
    pub fn close(&mut self) -> Result<(), ArtifactError> {
        Ok(())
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
            Self::PublishRollback { publish, rollback } => write!(
                formatter,
                "artifact publish failed ({publish}) and rollback failed ({rollback})"
            ),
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

fn unsupported_platform() -> ArtifactError {
    ArtifactError::Io(
        "secure NativeGraph artifact storage is unavailable on this platform".to_owned(),
    )
}

impl FrozenArtifactManifest {
    /// Returns canonical immutable artifacts in digest order.
    pub fn artifacts(&self) -> &[FrozenArtifact] {
        &self.artifacts
    }
}
