// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Controller-owned bundle writer.
//!
//! Bundle construction is controller-owned and occurs after worker evidence has
//! been merged; the terminal bundle has one writer and one manifest. This
//! module is the generic write side an execution owner calls once its
//! `PlaybackEventCapture` reaches a terminal event; it never reconstructs
//! timing or causality itself.
//!
//! [`write_bundle`] documents the platform-specific publication custody and
//! durability contract. Publication preserves existing data but is not atomic
//! and does not roll back; a returned error alone does not establish whether
//! readers accept the retained files.

use std::fs;
use std::path::Path;

use crate::playback::bundle::{
    ARTIFACTS_FILE, ArtifactDescriptor, BundleError, LEDGER_FILE, MANIFEST_FILE,
    MAX_ARTIFACTS_BYTES, MAX_LEDGER_BYTES, MAX_MANIFEST_BYTES, MAX_ROW_BYTES, MAX_TOTAL_BYTES,
    Manifest, PlaybackEventV1, SCHEMA_VERSION, validate_detail, validate_digest, validate_identity,
};

/// Bundle write failure.
#[derive(Debug, thiserror::Error)]
pub enum WriteError {
    /// An I/O error occurred while writing the bundle.
    #[error("bundle write I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// A row or the manifest failed to serialize, or the manifest bytes were
    /// re-parsed before reader validation and did not deserialize.
    #[error("bundle serialization error: {0}")]
    Serialize(#[from] serde_json::Error),
    /// An event or artifact descriptor failed its bounded contract before it
    /// could reach disk. JSON's number grammar has no NaN/Infinity token, so
    /// this defense-in-depth check is what actually stops a non-finite value
    /// or an oversized/blank identity from a producer that bypassed the
    /// capture seam; serializing it directly would otherwise silently emit
    /// `null` or an unbounded string rather than erroring.
    #[error(transparent)]
    Invalid(#[from] BundleError),
    /// The encoded bundle would not pass the reader's own validation, so
    /// publishing it would produce a directory [`crate::playback::decode::read_bundle`]
    /// refuses. The writer refuses what its own reader refuses instead of
    /// deferring the failure to read time, after the run.
    #[error("bundle would not pass reader validation: {0}")]
    InvalidBundle(crate::playback::decode::DecodeError),
}

/// Immutable, pre-validated inputs for one terminal bundle.
pub struct BundleContent<'a> {
    pub bundle_id: &'a str,
    pub execution_id: &'a str,
    pub source_definition_digest: &'a str,
    pub source_kind: &'a str,
    pub result_state: &'a str,
    pub integrity_state: &'a str,
    pub comparability: bool,
    pub redaction_policy: &'a str,
    pub events: &'a [PlaybackEventV1],
    pub artifacts: &'a [ArtifactDescriptor],
}

/// Write a validated, terminal bundle directory.
///
/// The encoded files are validated against the reader's own contract before any
/// byte is published, so a successful return is a directory [`crate::playback::decode::read_bundle`]
/// accepts; publication I/O failures remain the only way a returned error
/// leaves a partial directory (see the custody contract below).
///
/// Writes `ledger.jsonl` and `artifacts.json` first, computes their digests and
/// the canonical ledger identity, then writes `manifest.json` last so a reader
/// that observes only a partial directory never sees a manifest without its
/// selected files.
///
/// Publication integrity (shared `aiperf_core::fsio::artifact_file` helpers, Unix):
/// the leaf directory is opened no-follow — with trailing separators stripped
/// so a symlink leaf is still refused — and held by descriptor, each file is
/// created `O_EXCL`/`O_NOFOLLOW` at mode `0o600`, written in full and fsynced
/// before the next begins, and the leaf directory is synced last. Existing
/// data is never truncated: a colliding name fails with
/// [`std::io::ErrorKind::AlreadyExists`]. Intermediate components of `root`
/// are created and resolved by path (the caller owns a trusted output root);
/// no-follow custody begins at the leaf. On non-Unix hosts only pathname
/// create-new applies — no no-follow, descriptor custody, or final directory
/// sync. This is not atomic directory publication and there is no rollback:
/// already-written files remain after an error. Readers reject an absent or
/// truncated manifest, but an error syncing a fully written manifest or the
/// directory can leave a complete, readable bundle without established file
/// or directory-entry durability. An error alone does not establish reader
/// rejection. Re-publication over retained entries requires explicit removal.
pub fn write_bundle(root: &Path, content: &BundleContent<'_>) -> Result<(), WriteError> {
    let files = encode_bundle(content)?;
    publish_files(root, &files)
}

/// Publish encoded files under retained leaf-directory custody: no-follow leaf
/// open, create-new no-follow file creation, per-file fsync, directory sync.
#[cfg(unix)]
fn publish_files(root: &Path, files: &EncodedBundleFiles) -> Result<(), WriteError> {
    use aiperf_core::fsio::artifact_file::open_directory_no_follow;
    use aiperf_core::fsio::artifact_file::write_create_new_at;

    // Intermediate components keep the caller's trusted path resolution;
    // custody begins at the no-follow leaf open.
    fs::create_dir_all(root)?;
    let directory = open_directory_no_follow(root).map_err(publication_io)?;
    for (name, bytes) in files {
        write_create_new_at(&directory, name, bytes).map_err(publication_io)?;
    }
    directory.sync_all()?;
    Ok(())
}

/// Publish encoded files where descriptor custody and no-follow opens are
/// unavailable; create-new is preserved so existing data is never truncated.
#[cfg(not(unix))]
fn publish_files(root: &Path, files: &EncodedBundleFiles) -> Result<(), WriteError> {
    fs::create_dir_all(root)?;
    for (name, bytes) in files {
        aiperf_core::fsio::artifact_file::write_create_new(&root.join(name), bytes)
            .map_err(publication_io)?;
    }
    Ok(())
}

/// Map the shared helpers' `anyhow` report onto the public error shape. Every
/// reachable failure at this seam is an I/O failure — the three bundle file
/// names are fixed constants that always pass entry-name validation — so the
/// public variants are unchanged and producers keep classifying every
/// publication failure as `PlaybackArtifactFailure::PublicationFailed`.
fn publication_io(error: anyhow::Error) -> WriteError {
    match error.downcast::<std::io::Error>() {
        Ok(error) => WriteError::Io(error),
        Err(error) => WriteError::Io(std::io::Error::other(error)),
    }
}

/// Encoded bundle files in publication order, with the manifest last.
pub type EncodedBundleFiles = [(&'static str, Vec<u8>); 3];

/// Encode validated terminal bundle inputs without selecting paths or performing I/O.
///
/// The manifest identities and digest, the ledger ordering and terminal
/// contract, and the artifact sort order are checked against the same rules
/// [`crate::playback::decode::read_bundle`] enforces, so the writer cannot publish a
/// bundle its own reader refuses.
pub fn encode_bundle(content: &BundleContent<'_>) -> Result<EncodedBundleFiles, WriteError> {
    for event in content.events {
        validate_identity("event_id", &event.event_id)?;
        for parent in &event.parent_event_ids {
            validate_identity("parent_event_id", parent)?;
        }
        validate_detail(&event.detail)?;
    }
    for artifact in content.artifacts {
        validate_identity("role", &artifact.role)?;
        validate_digest("digest", &artifact.digest)?;
    }

    let ledger_bytes = encode_ledger(content.events)?;
    let artifacts_bytes = serde_json::to_vec(content.artifacts)?;
    if artifacts_bytes.len() as u64 > MAX_ARTIFACTS_BYTES {
        return Err(BundleError::SizeLimit(ARTIFACTS_FILE).into());
    }

    let ledger_identity = crate::playback::decode::ledger_identity(&ledger_bytes);
    let manifest = Manifest {
        schema_version: SCHEMA_VERSION,
        bundle_id: content.bundle_id.to_owned(),
        execution_id: content.execution_id.to_owned(),
        source_definition_digest: content.source_definition_digest.to_owned(),
        source_kind: content.source_kind.to_owned(),
        result_state: content.result_state.to_owned(),
        integrity_state: content.integrity_state.to_owned(),
        comparability: content.comparability,
        redaction_policy: content.redaction_policy.to_owned(),
        files: vec![
            crate::playback::bundle::FileDigest {
                path: LEDGER_FILE.to_owned(),
                digest: blake3::hash(&ledger_bytes).to_hex().to_string(),
                length: ledger_bytes.len() as u64,
            },
            crate::playback::bundle::FileDigest {
                path: ARTIFACTS_FILE.to_owned(),
                digest: blake3::hash(&artifacts_bytes).to_hex().to_string(),
                length: artifacts_bytes.len() as u64,
            },
        ],
        event_count: content.events.len() as u64,
        ledger_identity,
    };
    // The writer must refuse what its own reader refuses. The manifest fields
    // are producer-supplied and must be validated before they enter the manifest:
    // a blank or non-digest identity would publish a directory
    // `read_bundle` then rejects. The ledger and artifact bytes are validated
    // against the same reader contract for the same reason: a noncontiguous
    // sequence, an unknown parent, a missing terminal event, or an unsorted
    // artifact index must fail here, where the producer can still label the
    // optional playback artifact, rather than at read time after the run.
    let manifest_bytes = serde_json::to_vec_pretty(&manifest)?;
    let manifest: Manifest = serde_json::from_slice(&manifest_bytes)?;
    crate::playback::decode::validate_manifest(&manifest).map_err(WriteError::InvalidBundle)?;
    crate::playback::decode::validate_ledger_and_artifacts(
        &manifest,
        &ledger_bytes,
        &artifacts_bytes,
        |_| {},
    )
    .map_err(WriteError::InvalidBundle)?;
    if manifest_bytes.len() as u64 > MAX_MANIFEST_BYTES {
        return Err(BundleError::SizeLimit(MANIFEST_FILE).into());
    }
    if ledger_bytes.len() as u64 + artifacts_bytes.len() as u64 + manifest_bytes.len() as u64
        > MAX_TOTAL_BYTES
    {
        return Err(BundleError::SizeLimit("bundle").into());
    }
    Ok([
        (LEDGER_FILE, ledger_bytes),
        (ARTIFACTS_FILE, artifacts_bytes),
        (MANIFEST_FILE, manifest_bytes),
    ])
}

/// Encode canonical, newline-delimited JSONL rows in sequence order.
fn encode_ledger(events: &[PlaybackEventV1]) -> Result<Vec<u8>, WriteError> {
    let mut bytes = Vec::new();
    for event in events {
        let row = serde_json::to_vec(event)?;
        if row.len() > MAX_ROW_BYTES {
            return Err(BundleError::SizeLimit("ledger row").into());
        }
        if bytes.len() as u64 + row.len() as u64 + 1 > MAX_LEDGER_BYTES {
            return Err(BundleError::SizeLimit(LEDGER_FILE).into());
        }
        bytes.extend_from_slice(&row);
        bytes.push(b'\n');
    }
    Ok(bytes)
}
