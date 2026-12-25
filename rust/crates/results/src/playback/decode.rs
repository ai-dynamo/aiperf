// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Bounded, no-follow bundle reader and validator.
//!
//! The reader canonicalizes the bundle root, opens every manifest-selected file
//! once with no-follow semantics, bounds every file and the total input bytes,
//! verifies every digest, and recomputes the canonical ledger identity from the
//! exact newline-delimited rows. It never follows a symlinked bundle file,
//! resolves external URLs, or opens a file the manifest did not select.

use std::collections::BTreeSet;
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::{Component, Path, PathBuf};

use crate::playback::bundle::{
    ARTIFACTS_FILE, Bundle, EventKind, LEDGER_FILE, MANIFEST_FILE, MAX_ARTIFACTS_BYTES,
    MAX_EVENT_COUNT, MAX_LEDGER_BYTES, MAX_MANIFEST_BYTES, MAX_PARENT_COUNT, MAX_ROW_BYTES,
    MAX_TOTAL_BYTES, Manifest, PlaybackEventV1, SCHEMA_VERSION, validate_detail, validate_digest,
    validate_identity,
};

/// Decode or validation failure.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum DecodeError {
    /// A path component is not a plain normal component.
    #[error("bundle path contains a non-normal component: {0}")]
    UnsafePath(String),
    /// A file is missing from the bundle directory.
    #[error("bundle file is missing: {0}")]
    MissingFile(String),
    /// A file is not a regular file.
    #[error("bundle entry is not a regular file: {0}")]
    NotRegularFile(String),
    /// A file exceeds its fixed byte bound.
    #[error("bundle file exceeds its byte bound: {0}")]
    TooLarge(String),
    /// The total selected bytes exceed the bundle bound.
    #[error("bundle total bytes exceed the bound")]
    TotalTooLarge,
    /// A manifest-selected file digest or length does not match.
    #[error("bundle file digest mismatch: {0}")]
    DigestMismatch(String),
    /// The manifest is malformed or nonconforming.
    #[error("invalid bundle manifest: {0}")]
    InvalidManifest(String),
    /// A ledger row is malformed or nonconforming.
    #[error("invalid bundle ledger row {0}: {1}")]
    InvalidRow(u64, String),
    /// The ledger fails a closed ordering or terminal contract.
    #[error("invalid bundle ledger: {0}")]
    InvalidLedger(String),
    /// The artifacts file is malformed or nonconforming.
    #[error("invalid bundle artifacts: {0}")]
    InvalidArtifacts(String),
    /// The recomputed ledger identity does not match the manifest.
    #[error("bundle ledger identity mismatch")]
    LedgerIdentityMismatch,
    /// An I/O error occurred while reading the bundle.
    #[error("bundle I/O error: {0}")]
    Io(String),
}

/// Read and fully validate a bundle directory, returning the decoded bundle.
pub fn read_bundle(root: &Path) -> Result<Bundle, DecodeError> {
    let root = canonicalize_root(root)?;
    let manifest_bytes = read_file(&root, MANIFEST_FILE, MAX_MANIFEST_BYTES)?;
    let manifest: Manifest = serde_json::from_slice(&manifest_bytes)
        .map_err(|error| DecodeError::InvalidManifest(error.to_string()))?;
    validate_manifest(&manifest)?;

    let ledger_bytes = read_file(&root, LEDGER_FILE, MAX_LEDGER_BYTES)?;
    let artifacts_bytes = read_file(&root, ARTIFACTS_FILE, MAX_ARTIFACTS_BYTES)?;

    // Verify every manifest-selected file before trusting its contents. The
    // ledger and artifacts are already in hand, so they are digested from the
    // bytes read above instead of being re-opened, re-read and re-hashed.
    let mut total = manifest_bytes.len() as u64;
    for file in &manifest.files {
        let owned;
        let bytes: &[u8] = if file.path == LEDGER_FILE {
            &ledger_bytes
        } else if file.path == ARTIFACTS_FILE {
            &artifacts_bytes
        } else {
            owned = read_file(&root, &file.path, MAX_TOTAL_BYTES)?;
            &owned
        };
        if bytes.len() as u64 != file.length {
            return Err(DecodeError::DigestMismatch(file.path.clone()));
        }
        if blake3::hash(bytes).to_hex().to_string() != file.digest {
            return Err(DecodeError::DigestMismatch(file.path.clone()));
        }
        total += bytes.len() as u64;
    }
    if total > MAX_TOTAL_BYTES {
        return Err(DecodeError::TotalTooLarge);
    }

    let mut events = Vec::new();
    let artifacts =
        validate_ledger_and_artifacts(&manifest, &ledger_bytes, &artifacts_bytes, |event| {
            events.push(event);
        })?;

    Ok(Bundle {
        manifest,
        events,
        artifacts,
    })
}

/// Validate the ledger and artifact bytes against the reader's contract.
///
/// `read_bundle` calls this after it has verified every manifest-selected file's
/// length and digest. `encode_bundle` calls it on the exact bytes it is about to
/// publish, so the writer refuses exactly what the reader refuses instead of
/// publishing a directory no reader accepts. The reader retains events through
/// `on_event`; the writer discards each decoded row immediately rather than
/// allocating a second complete event vector. Known IDs remain necessary to
/// validate parent references.
pub(crate) fn validate_ledger_and_artifacts(
    manifest: &Manifest,
    ledger_bytes: &[u8],
    artifacts_bytes: &[u8],
    on_event: impl FnMut(PlaybackEventV1),
) -> Result<Vec<crate::playback::bundle::ArtifactDescriptor>, DecodeError> {
    let event_count = decode_ledger(ledger_bytes, on_event)?;
    if event_count != manifest.event_count {
        return Err(DecodeError::InvalidLedger(format!(
            "event count {} does not match manifest {}",
            event_count, manifest.event_count
        )));
    }
    let identity = ledger_identity(ledger_bytes);
    if identity != manifest.ledger_identity {
        return Err(DecodeError::LedgerIdentityMismatch);
    }
    decode_artifacts(artifacts_bytes)
}

/// Canonicalize the bundle root and reject a root that is not a directory.
///
/// Canonicalization resolves symlinks in `root` itself; the no-follow guarantee
/// covers the manifest-selected files, not the root.
fn canonicalize_root(root: &Path) -> Result<PathBuf, DecodeError> {
    let canonical = root
        .canonicalize()
        .map_err(|error| DecodeError::Io(error.to_string()))?;
    if !canonical.is_dir() {
        return Err(DecodeError::NotRegularFile(canonical.display().to_string()));
    }
    Ok(canonical)
}

/// Open one manifest-selected file once, no-follow, bounded.
fn read_file(root: &Path, relative: &str, limit: u64) -> Result<Vec<u8>, DecodeError> {
    let path = safe_join(root, relative)?;
    let metadata =
        std::fs::symlink_metadata(&path).map_err(|error| DecodeError::Io(error.to_string()))?;
    if metadata.file_type().is_symlink() {
        return Err(DecodeError::NotRegularFile(relative.to_owned()));
    }
    if !metadata.is_file() {
        return Err(DecodeError::NotRegularFile(relative.to_owned()));
    }
    if metadata.len() > limit {
        return Err(DecodeError::TooLarge(relative.to_owned()));
    }
    let mut file = File::open(&path).map_err(|error| DecodeError::Io(error.to_string()))?;
    let mut bytes = Vec::with_capacity(metadata.len() as usize);
    file.by_ref()
        .take(limit + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| DecodeError::Io(error.to_string()))?;
    if bytes.len() as u64 > limit {
        return Err(DecodeError::TooLarge(relative.to_owned()));
    }
    Ok(bytes)
}

/// Join a manifest-relative path onto the root, rejecting any non-normal component.
fn safe_join(root: &Path, relative: &str) -> Result<PathBuf, DecodeError> {
    let relative_path = Path::new(relative);
    let mut joined = root.to_path_buf();
    for component in relative_path.components() {
        match component {
            Component::Normal(part) => joined.push(part),
            _ => return Err(DecodeError::UnsafePath(relative.to_owned())),
        }
    }
    Ok(joined)
}

pub(crate) fn validate_manifest(manifest: &Manifest) -> Result<(), DecodeError> {
    if manifest.schema_version != SCHEMA_VERSION {
        return Err(DecodeError::InvalidManifest(format!(
            "unsupported schema version {}",
            manifest.schema_version
        )));
    }
    for (field, value) in [
        ("bundle_id", manifest.bundle_id.as_str()),
        ("execution_id", manifest.execution_id.as_str()),
        (
            "source_definition_digest",
            manifest.source_definition_digest.as_str(),
        ),
        ("source_kind", manifest.source_kind.as_str()),
        ("result_state", manifest.result_state.as_str()),
        ("integrity_state", manifest.integrity_state.as_str()),
        ("redaction_policy", manifest.redaction_policy.as_str()),
    ] {
        validate_identity(field, value)
            .map_err(|error| DecodeError::InvalidManifest(error.to_string()))?;
    }
    validate_digest(
        "source_definition_digest",
        &manifest.source_definition_digest,
    )
    .map_err(|error| DecodeError::InvalidManifest(error.to_string()))?;
    validate_digest("ledger_identity", &manifest.ledger_identity)
        .map_err(|error| DecodeError::InvalidManifest(error.to_string()))?;
    if manifest.event_count > MAX_EVENT_COUNT as u64 {
        return Err(DecodeError::InvalidManifest(
            "event count exceeds bound".to_owned(),
        ));
    }
    let mut seen = BTreeSet::new();
    for file in &manifest.files {
        validate_identity("file.path", &file.path)
            .map_err(|error| DecodeError::InvalidManifest(error.to_string()))?;
        validate_digest("file.digest", &file.digest)
            .map_err(|error| DecodeError::InvalidManifest(error.to_string()))?;
        if !seen.insert(file.path.as_str()) {
            return Err(DecodeError::InvalidManifest(format!(
                "duplicate file entry {}",
                file.path
            )));
        }
    }
    // The reader always reads the ledger and the artifact index, so a manifest
    // that does not select them would let their bytes reach `inspect` and the
    // rendered page without any length or digest verification. All three bundle
    // files are manifest-selected by contract.
    for required in [LEDGER_FILE, ARTIFACTS_FILE] {
        if !seen.contains(required) {
            return Err(DecodeError::InvalidManifest(format!(
                "manifest does not select required file {required}"
            )));
        }
    }
    Ok(())
}

/// Decode and validate the canonical JSONL ledger.
fn decode_ledger(
    bytes: &[u8],
    mut on_event: impl FnMut(PlaybackEventV1),
) -> Result<u64, DecodeError> {
    let mut event_count = 0_u64;
    let mut known_ids = BTreeSet::new();
    let mut last_offset_ns = 0_u64;
    let mut terminal_seen = false;

    for (index, line) in BufReader::new(bytes).lines().enumerate() {
        let line = line.map_err(|error| DecodeError::Io(error.to_string()))?;
        if line.len() > MAX_ROW_BYTES {
            return Err(DecodeError::InvalidRow(
                index as u64,
                "row exceeds byte bound".to_owned(),
            ));
        }
        let event: PlaybackEventV1 = serde_json::from_str(&line)
            .map_err(|error| DecodeError::InvalidRow(index as u64, error.to_string()))?;
        validate_row(
            &event,
            index as u64,
            &mut known_ids,
            &mut last_offset_ns,
            &mut terminal_seen,
        )?;
        event_count += 1;
        on_event(event);
    }
    if event_count > MAX_EVENT_COUNT as u64 {
        return Err(DecodeError::InvalidLedger(
            "event count exceeds bound".to_owned(),
        ));
    }
    if !terminal_seen {
        return Err(DecodeError::InvalidLedger(
            "ledger has no terminal event".to_owned(),
        ));
    }
    Ok(event_count)
}

fn validate_row(
    event: &PlaybackEventV1,
    index: u64,
    known_ids: &mut BTreeSet<String>,
    last_offset_ns: &mut u64,
    terminal_seen: &mut bool,
) -> Result<(), DecodeError> {
    let field = |message: String| DecodeError::InvalidRow(index, message);

    if *terminal_seen {
        return Err(field("event follows a terminal event".to_owned()));
    }
    if event.sequence != index {
        return Err(field(format!(
            "noncontiguous sequence {} at index {}",
            event.sequence, index
        )));
    }
    if event.offset_ns < *last_offset_ns {
        return Err(field("offset moved backward".to_owned()));
    }
    *last_offset_ns = event.offset_ns;

    validate_identity("event_id", &event.event_id).map_err(|error| field(error.to_string()))?;
    // Duplicate identity is reported before the self-reference so a row that is
    // both broken ways names the more fundamental problem.
    if known_ids.contains(&event.event_id) {
        return Err(field("duplicate event id".to_owned()));
    }
    // A parent is admitted only against the already-admitted ID set, and the
    // event's own ID enters that set below. Check the self-reference first, or
    // an event naming itself as its parent would pass the `known_ids` test and
    // publish a one-node cycle the contract fails closed on.
    if event
        .parent_event_ids
        .iter()
        .any(|parent| parent == &event.event_id)
    {
        return Err(field("event lists itself as a parent".to_owned()));
    }
    known_ids.insert(event.event_id.clone());
    if event.parent_event_ids.len() > MAX_PARENT_COUNT {
        return Err(field("parent count exceeds bound".to_owned()));
    }
    let mut prev: Option<&str> = None;
    for parent in &event.parent_event_ids {
        validate_identity("parent_event_id", parent).map_err(|error| field(error.to_string()))?;
        if !known_ids.contains(parent) {
            return Err(field(format!("unknown parent {parent:?}")));
        }
        if let Some(previous) = prev
            && previous >= parent.as_str()
        {
            return Err(field("parents not lexicographically ordered".to_owned()));
        }
        prev = Some(parent.as_str());
    }
    validate_detail(&event.detail).map_err(|error| field(error.to_string()))?;
    if event.detail.kind() == EventKind::ExecutionTerminal {
        *terminal_seen = true;
    }
    Ok(())
}

/// Decode and validate the sorted artifact descriptors.
fn decode_artifacts(
    bytes: &[u8],
) -> Result<Vec<crate::playback::bundle::ArtifactDescriptor>, DecodeError> {
    let artifacts: Vec<crate::playback::bundle::ArtifactDescriptor> = serde_json::from_slice(bytes)
        .map_err(|error| DecodeError::InvalidArtifacts(error.to_string()))?;
    let mut prev: Option<&str> = None;
    for artifact in &artifacts {
        validate_identity("role", &artifact.role)
            .map_err(|error| DecodeError::InvalidArtifacts(error.to_string()))?;
        validate_digest("digest", &artifact.digest)
            .map_err(|error| DecodeError::InvalidArtifacts(error.to_string()))?;
        if let Some(previous) = prev
            && previous >= artifact.digest.as_str()
        {
            return Err(DecodeError::InvalidArtifacts(
                "artifact descriptors not sorted".to_owned(),
            ));
        }
        prev = Some(artifact.digest.as_str());
    }
    Ok(artifacts)
}

/// Canonical BLAKE3 identity over the exact newline-delimited ledger rows.
#[must_use]
pub fn ledger_identity(ledger_bytes: &[u8]) -> String {
    blake3::hash(ledger_bytes).to_hex().to_string()
}
