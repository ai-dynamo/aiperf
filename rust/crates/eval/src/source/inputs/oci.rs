// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Digest-bound platform-independent OCI metadata, not registry transport or publication.

use std::io::Read;

use crate::model::wire::image::is_sha256_digest;
use crate::model::wire::image::is_sha256_hex;
use crate::model::wire::input::EvalInput;
use serde::{Deserialize, Serialize};

use crate::source::inputs::{
    AcquiredInputs, ArchiveReceipt, InputError, InputFormat, read_archive, sha256,
};

/// Standard OCI image-manifest envelope, used here for a non-image artifact.
pub const MANIFEST_MEDIA_TYPE: &str = "application/vnd.oci.image.manifest.v1+json";
/// Eval input artifact identity; it is not a runnable image or filesystem image layer.
pub const ARTIFACT_TYPE: &str = "application/vnd.nvidia.aiperf.eval-input.v1";
/// Config descriptor containing the exact archive receipt.
pub const CONFIG_MEDIA_TYPE: &str = "application/vnd.nvidia.aiperf.eval-input.config.v1+json";
/// Acquired-selection artifact identity, distinct from complete-release V1.
pub const ARTIFACT_TYPE_V2: &str = "application/vnd.nvidia.aiperf.eval-input.v2";
/// V2 receipt config media type.
pub const CONFIG_MEDIA_TYPE_V2: &str = "application/vnd.nvidia.aiperf.eval-input.config.v2+json";

impl InputFormat {
    const fn artifact_type(self) -> &'static str {
        match self {
            Self::V1 => ARTIFACT_TYPE,
            Self::V2 => ARTIFACT_TYPE_V2,
        }
    }
    const fn config_media_type(self) -> &'static str {
        match self {
            Self::V1 => CONFIG_MEDIA_TYPE,
            Self::V2 => CONFIG_MEDIA_TYPE_V2,
        }
    }
}
/// Byte bound applied before parsing an OCI manifest.
pub const MAX_MANIFEST_BYTES: usize = 4 * 1024 * 1024;
/// Byte bound applied before acquiring or parsing the receipt config.
pub const MAX_CONFIG_BYTES: u64 = 64 * 1024;

/// OCI descriptor vocabulary; only a verified manifest establishes its authority.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ArtifactDescriptor {
    media_type: String,
    digest: String,
    size: u64,
}

impl ArtifactDescriptor {
    /// The exact permitted media type.
    pub fn media_type(&self) -> &str {
        &self.media_type
    }
    /// SHA-256 digest with its algorithm prefix.
    pub fn digest(&self) -> &str {
        &self.digest
    }
    /// Exact descriptor payload length.
    pub fn size(&self) -> u64 {
        self.size
    }
}

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Manifest {
    schema_version: u32,
    media_type: String,
    artifact_type: String,
    config: ArtifactDescriptor,
    layers: Vec<ArtifactDescriptor>,
}

/// Exact deterministic metadata bytes prepared for an explicitly authorized publisher.
/// Constructing these bytes performs no registry operation.
pub struct InputArtifactMetadata {
    manifest: Vec<u8>,
    config: Vec<u8>,
}

impl InputArtifactMetadata {
    /// Build the platform-independent envelope for an already-produced archive receipt.
    pub fn from_archive(format: InputFormat, receipt: &ArchiveReceipt) -> Result<Self, InputError> {
        validate_receipt_shape(receipt)?;
        let config =
            serde_json::to_vec(receipt).map_err(|_| InputError::Invalid("OCI config encoding"))?;
        let manifest = Manifest {
            schema_version: 2,
            media_type: MANIFEST_MEDIA_TYPE.into(),
            artifact_type: format.artifact_type().into(),
            config: ArtifactDescriptor {
                media_type: format.config_media_type().into(),
                digest: format!("sha256:{}", sha256(&config)),
                size: config.len() as u64,
            },
            layers: vec![ArtifactDescriptor {
                media_type: format.media_type().into(),
                digest: format!("sha256:{}", receipt.compressed_sha256),
                size: receipt.compressed_bytes,
            }],
        };
        let manifest = serde_json::to_vec(&manifest)
            .map_err(|_| InputError::Invalid("OCI manifest encoding"))?;
        Ok(Self { manifest, config })
    }
    /// Exact OCI manifest bytes, separate from the archive's input manifest.
    pub fn manifest_bytes(&self) -> &[u8] {
        &self.manifest
    }
    /// Exact ArchiveReceipt config bytes.
    pub fn config_bytes(&self) -> &[u8] {
        &self.config
    }
    /// Immutable OCI manifest identity, not a tag or input-manifest digest.
    pub fn manifest_digest(&self) -> String {
        format!("sha256:{}", sha256(&self.manifest))
    }
}

/// Manifest verified against the externally pinned OCI reference before blob acquisition.
pub struct InputArtifactManifest {
    reference: EvalInput,
    manifest: Manifest,
    format: InputFormat,
}

impl InputArtifactManifest {
    /// Verify the exact pinned manifest bytes and closed non-image artifact layout.
    pub fn verify(reference: &EvalInput, bytes: &[u8]) -> Result<Self, InputError> {
        reference
            .validate()
            .map_err(|_| InputError::Invalid("input reference"))?;
        if bytes.len() > MAX_MANIFEST_BYTES
            || format!("sha256:{}", sha256(bytes)) != reference.manifest_digest
        {
            return Err(InputError::Invalid("OCI manifest bytes or digest"));
        }
        let manifest: Manifest =
            serde_json::from_slice(bytes).map_err(|_| InputError::Invalid("OCI manifest JSON"))?;
        let format = match manifest.artifact_type.as_str() {
            ARTIFACT_TYPE => InputFormat::V1,
            ARTIFACT_TYPE_V2 => InputFormat::V2,
            _ => return Err(InputError::Invalid("OCI input artifact type")),
        };
        if manifest.schema_version != 2
            || manifest.media_type != MANIFEST_MEDIA_TYPE
            || manifest.layers.len() != 1
            || !valid_descriptor(
                &manifest.config,
                format.config_media_type(),
                MAX_CONFIG_BYTES,
            )
            || !valid_descriptor(
                &manifest.layers[0],
                format.media_type(),
                reference.max_compressed_bytes,
            )
        {
            return Err(InputError::Invalid("OCI input artifact layout"));
        }
        Ok(Self {
            reference: reference.clone(),
            manifest,
            format,
        })
    }
    /// Receipt config blob admitted for exact bounded registry acquisition.
    pub fn config(&self) -> &ArtifactDescriptor {
        &self.manifest.config
    }
    /// The one archive blob; never an image-index choice or external URL descriptor.
    pub fn payload(&self) -> &ArtifactDescriptor {
        &self.manifest.layers[0]
    }
    /// Bind exact config bytes, archive receipt and payload descriptor before extraction.
    pub fn verify_config(self, bytes: &[u8]) -> Result<VerifiedInputArtifact, InputError> {
        let descriptor = &self.manifest.config;
        if bytes.len() as u64 != descriptor.size
            || format!("sha256:{}", sha256(bytes)) != descriptor.digest
        {
            return Err(InputError::Invalid("OCI config bytes or digest"));
        }
        let receipt: ArchiveReceipt =
            serde_json::from_slice(bytes).map_err(|_| InputError::Invalid("OCI receipt JSON"))?;
        validate_receipt_shape(&receipt)?;
        let payload = &self.manifest.layers[0];
        if payload.digest != format!("sha256:{}", receipt.compressed_sha256)
            || payload.size != receipt.compressed_bytes
            || receipt.input_manifest_sha256 != self.reference.input_manifest_sha256
            || receipt.expanded_bytes > self.reference.max_expanded_bytes
            || receipt.entries > self.reference.max_entries
        {
            return Err(InputError::Invalid("OCI receipt and input binding"));
        }
        Ok(VerifiedInputArtifact {
            reference: self.reference,
            format: self.format,
            receipt,
            payload: payload.clone(),
        })
    }
}

/// Registry-manifest/config identity established; archive bytes still require verification.
pub struct VerifiedInputArtifact {
    reference: EvalInput,
    format: InputFormat,
    receipt: ArchiveReceipt,
    payload: ArtifactDescriptor,
}

impl VerifiedInputArtifact {
    /// Descriptor for streamed exact-length/digest payload acquisition.
    pub fn payload(&self) -> &ArtifactDescriptor {
        &self.payload
    }
    /// Verify and acquire the complete locked bundle under its retained reference.
    pub fn acquire(self, payload: impl Read) -> Result<AcquiredInputs, InputError> {
        read_archive(self.format, payload, &self.reference, &self.receipt)
    }
}

fn valid_descriptor(descriptor: &ArtifactDescriptor, media_type: &str, maximum: u64) -> bool {
    descriptor.media_type == media_type
        && is_sha256_digest(&descriptor.digest)
        && descriptor.size > 0
        && descriptor.size <= maximum
}

fn validate_receipt_shape(receipt: &ArchiveReceipt) -> Result<(), InputError> {
    if !is_sha256_hex(&receipt.compressed_sha256)
        || !is_sha256_hex(&receipt.input_manifest_sha256)
        || receipt.compressed_bytes == 0
        || receipt.expanded_bytes == 0
        || receipt.entries == 0
        || receipt.compressed_bytes > i64::MAX as u64
        || receipt.expanded_bytes > i64::MAX as u64
    {
        return Err(InputError::Invalid("OCI archive receipt shape"));
    }
    Ok(())
}
