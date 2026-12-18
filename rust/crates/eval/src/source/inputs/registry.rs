// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Explicit registry publication and acquisition with private whole-lock validation.

use std::{
    io::{Read, Seek, SeekFrom},
    time::Duration,
};

use crate::model::wire::executable_dataset::ExecutableDatasetLock;
use crate::model::wire::input::EvalInput;
use crate::oci::{BlobRequest, RegistryClient, RegistryCredentials, RegistryError};
use serde::Serialize as _;

use crate::source::inputs::{
    AcquiredInputs, ArchiveReceipt, InputError, InputFormat, InputManifest,
    oci::{
        ArtifactDescriptor, InputArtifactManifest, InputArtifactMetadata, MANIFEST_MEDIA_TYPE,
        MAX_CONFIG_BYTES, MAX_MANIFEST_BYTES,
    },
};

/// Closed acquisition/publication or bundle validation failure; diagnostics are content-free.
#[derive(Debug, thiserror::Error)]
pub enum AcquisitionError {
    /// The independently owned registry transport refused or failed the request.
    #[error("eval input registry operation failed: {0}")]
    Registry(#[from] RegistryError),
    /// Immutable metadata, private staging or complete source validation failed.
    #[error("eval input bundle validation failed: {0}")]
    Input(#[from] InputError),
}

/// Verified immutable publication identities. Source BLAKE3 identities remain in
/// the complete executable Harbor lock, never conflated with any SHA-256 layer.
#[derive(Clone, Debug, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PublicationReceipt {
    /// Digest-pinned acquisition reference with independent archive ceilings.
    pub reference: EvalInput,
    /// Exact compressed archive and first-member input-manifest identities.
    pub archive: ArchiveReceipt,
    /// OCI receipt-config descriptor, not the authoring configuration.
    pub config: ArtifactDescriptor,
    /// OCI archive payload descriptor, not the OCI manifest digest.
    pub payload: ArtifactDescriptor,
    /// Complete exact-byte inventory including every raw ordinal source tree.
    pub input_manifest: InputManifest,
    /// Full executable lock retaining Harbor source/package/content identities.
    #[serde(serialize_with = "serialize_lock")]
    pub harbor_lock: ExecutableDatasetLock,
}

fn serialize_lock<S: serde::Serializer>(
    lock: &ExecutableDatasetLock,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    match lock {
        ExecutableDatasetLock::V1(lock) => lock.serialize(serializer),
        ExecutableDatasetLock::V2(lock) => lock.serialize(serializer),
    }
}

/// Explicitly authorize publication to the reference's repository by invoking this
/// operation. Capturing, encoding and acquiring never call this implicitly.
/// Private staging and whole-lock validation precede any registry effect; existing
/// blobs/manifests are adopted only after exact digest/length readback verification.
/// Prepared-image bytes remain exact and are validated by their owning layer.
pub async fn publish(
    reference: &EvalInput,
    format: InputFormat,
    receipt: &ArchiveReceipt,
    mut payload: impl Read + Seek,
    credentials: Option<RegistryCredentials>,
    additional_roots_pem: Option<&[u8]>,
    transport_timeout: Duration,
) -> Result<PublicationReceipt, AcquisitionError> {
    let metadata = InputArtifactMetadata::from_archive(format, receipt)?;
    let manifest = InputArtifactManifest::verify(reference, metadata.manifest_bytes())?;
    let config = manifest.config().clone();
    let descriptor = manifest.payload().clone();
    let verified = manifest.verify_config(metadata.config_bytes())?;
    payload.seek(SeekFrom::Start(0)).map_err(InputError::from)?;
    let mut staged = tempfile::tempfile().map_err(InputError::from)?;
    let copied = std::io::copy(
        &mut payload.take(receipt.compressed_bytes.saturating_add(1)),
        &mut staged,
    )
    .map_err(InputError::from)?;
    if copied != receipt.compressed_bytes {
        return Err(InputError::Invalid("publication payload length").into());
    }
    staged.seek(SeekFrom::Start(0)).map_err(InputError::from)?;
    let acquired = verified.acquire(&mut staged)?;
    let (registry, repository) = reference
        .repository
        .split_once('/')
        .ok_or(InputError::Invalid("input registry origin"))?;
    let client = RegistryClient::new(
        &format!("https://{registry}"),
        credentials,
        transport_timeout,
        additional_roots_pem,
    )?;
    client
        .publish_blob(
            repository,
            BlobRequest {
                digest: config.digest(),
                size: config.size(),
                maximum: MAX_CONFIG_BYTES,
            },
            &mut std::io::Cursor::new(metadata.config_bytes()),
        )
        .await?;
    client
        .publish_blob(
            repository,
            BlobRequest {
                digest: descriptor.digest(),
                size: descriptor.size(),
                maximum: reference.max_compressed_bytes,
            },
            &mut staged,
        )
        .await?;
    client
        .publish_manifest(
            repository,
            &reference.manifest_digest,
            metadata.manifest_bytes(),
            MAX_MANIFEST_BYTES as u64,
            MANIFEST_MEDIA_TYPE,
        )
        .await?;
    Ok(PublicationReceipt {
        reference: reference.clone(),
        archive: receipt.clone(),
        config,
        payload: descriptor,
        input_manifest: acquired.manifest().clone(),
        harbor_lock: acquired.lock().clone(),
    })
}

/// Acquire one immutable input artifact from its own explicit registry origin.
/// The caller admits credential-file provenance and any additional TLS roots.
/// No ambient credentials, source checkout fallback or publication is performed.
/// Archive validation is synchronous preparation work after bounded streaming.
pub async fn acquire(
    reference: &EvalInput,
    credentials: Option<RegistryCredentials>,
    additional_roots_pem: Option<&[u8]>,
    transport_timeout: Duration,
) -> Result<AcquiredInputs, AcquisitionError> {
    reference
        .validate()
        .map_err(|_| InputError::Invalid("input reference"))?;
    let (registry, repository) = reference
        .repository
        .split_once('/')
        .ok_or(InputError::Invalid("input registry origin"))?;
    let client = RegistryClient::new(
        &format!("https://{registry}"),
        credentials,
        transport_timeout,
        additional_roots_pem,
    )?;
    let manifest = client
        .manifest(
            repository,
            &reference.manifest_digest,
            MAX_MANIFEST_BYTES as u64,
            MANIFEST_MEDIA_TYPE,
        )
        .await?;
    let manifest = InputArtifactManifest::verify(reference, &manifest)?;
    let descriptor = manifest.config();
    let mut config = Vec::new();
    client
        .blob_to(
            repository,
            BlobRequest {
                digest: descriptor.digest(),
                size: descriptor.size(),
                maximum: MAX_CONFIG_BYTES,
            },
            &mut config,
        )
        .await?;
    let verified = manifest.verify_config(&config)?;
    let descriptor = verified.payload();
    let mut payload = tempfile::tempfile().map_err(InputError::from)?;
    client
        .blob_to(
            repository,
            BlobRequest {
                digest: descriptor.digest(),
                size: descriptor.size(),
                maximum: reference.max_compressed_bytes,
            },
            &mut payload,
        )
        .await?;
    payload.seek(SeekFrom::Start(0)).map_err(InputError::from)?;
    Ok(verified.acquire(payload)?)
}
