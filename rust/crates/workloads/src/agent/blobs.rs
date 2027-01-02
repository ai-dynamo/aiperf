// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The blob-rehydration seam used by trajectory replay.
//!
//! A trajectory on disk holds only [`BlobRef`]s; replaying it for resume or
//! import rehydrates payloads from the trial's `blobs/` store through a
//! [`BlobResolver`]. The filesystem resolver is an import/resume-side tool,
//! never called by the measurement runner. It verifies lengths and digests.

use bytes::Bytes;

use aiperf_core::model::agent::trajectory::BlobRef;
use aiperf_core::model::agent::trajectory::MAX_BLOB_PAYLOAD_BYTES;

/// Resolves a stored blob reference to its payload bytes.
pub trait BlobResolver {
    /// Return the payload bytes for `reference`.
    ///
    /// Implementations are expected to verify the payload against the
    /// reference's declared length; the state machine re-checks the length
    /// and rejects a mismatch.
    fn resolve(&self, reference: &BlobRef) -> Result<Bytes, BlobResolveError>;
}

/// Why a blob could not be resolved.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum BlobResolveErrorKind {
    /// No payload exists for the reference's sequence number.
    #[error("no payload stored for the referenced sequence number")]
    NotFound,
    /// The reference is elided: the payload was never retained (a redacted
    /// export is not replayable).
    #[error("the referenced payload was elided")]
    Elided,
    /// Storage was unavailable, unsafe, oversized, or failed integrity checks.
    #[error("blob storage failed validation")]
    Invalid,
}

/// A blob resolution failure, carrying the reference that failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("cannot resolve blob {reference:?}: {kind}")]
pub struct BlobResolveError {
    /// The reference that failed.
    pub reference: BlobRef,
    /// Why it failed.
    pub kind: BlobResolveErrorKind,
}

/// Bounded no-follow filesystem resolver for completed Full trajectories.
/// This synchronous importer performs integrity hashing off measurement paths.
pub struct FileBlobResolver {
    blobs: crate::agent::trajectory_fs::Directory,
    entries: std::collections::HashMap<u32, crate::agent::trajectory::BlobIndexEntry>,
}
impl FileBlobResolver {
    /// Open and validate a bounded JSONL index. Diagnostic errors never echo
    /// payloads or filesystem paths. Summary/Off output is not replayable.
    pub fn open(path: &std::path::Path) -> Result<Self, std::io::Error> {
        Self::open_directory(crate::agent::trajectory_fs::Directory::open(path)?)
            .map(|(resolver, _)| resolver)
    }
    /// Copies an original closed trajectory and its complete validated blob
    /// store into fresh held destination custody. This is byte preservation,
    /// not a public projection or a source of private runtime/replay authority.
    /// Both directories remain anchored if their descriptive labels change;
    /// existing destination leaves are never overwritten. A partial failed
    /// publication is not a successful copy and must not be advertised.
    ///
    /// # Errors
    ///
    /// Missing or unsafe entries, original digest disagreement, invalid blob
    /// references, existing destination entries or any write/sync failure.
    #[cfg(unix)]
    pub fn copy_closed_at(
        source: &std::fs::File,
        destination: &std::fs::File,
        original: &aiperf_core::model::agent::trajectory::TrajectoryRef,
    ) -> Result<(), std::io::Error> {
        use crate::agent::trajectory_fs::Directory;
        use sha2::{Digest, Sha256};
        use std::io::{Read, Write};

        if original.sha256.len() != 64
            || !original
                .sha256
                .bytes()
                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
        {
            return Err(std::io::ErrorKind::InvalidData.into());
        }
        let (resolver, index) = Self::open_directory(Directory::at(source)?)?;
        let source = Directory::at(source)?;
        let destination = Directory::at(destination)?;
        let mut trajectory = source.file("trajectory.jsonl", false)?;
        let length = trajectory.metadata()?.len();
        // Bound copying by this held file's observed length, not a new workload cap.
        let mut input = Read::by_ref(&mut trajectory).take(length.saturating_add(1));
        let mut output = destination.file("trajectory.jsonl", true)?;
        let mut hash = Sha256::new();
        let mut copied = 0u64;
        let mut buffer = [0u8; 64 * 1024];
        loop {
            let count = input.read(&mut buffer)?;
            if count == 0 {
                break;
            }
            copied = copied
                .checked_add(count as u64)
                .ok_or(std::io::ErrorKind::InvalidData)?;
            hash.update(&buffer[..count]);
            output.write_all(&buffer[..count])?;
        }
        if copied != length || format!("{:x}", hash.finalize()) != original.sha256 {
            return Err(std::io::ErrorKind::InvalidData.into());
        }
        output.sync_all()?;
        let blobs = destination.child("blobs", true)?;
        let mut entries = resolver.entries.iter().collect::<Vec<_>>();
        entries.sort_by_key(|(sequence, _)| **sequence);
        let mut written = std::collections::HashSet::new();
        for (sequence, entry) in entries {
            let reference = BlobRef::Stored {
                blob_seq: *sequence,
                len: entry.len,
            };
            let payload = resolver
                .resolve(&reference)
                .map_err(|_| std::io::ErrorKind::InvalidData)?;
            if written.insert(&entry.sha256) {
                let mut file = blobs.file(&entry.sha256, true)?;
                file.write_all(&payload)?;
                file.sync_all()?;
            }
        }
        blobs.sync()?;
        let mut file = destination.file("blobs.idx", true)?;
        file.write_all(&index)?;
        file.sync_all()?;
        destination.sync()
    }

    /// Iterate the validated index rows, for readers that verify the whole
    /// store (not only the references a log happens to name).
    #[doc(hidden)]
    pub fn entries(
        &self,
    ) -> impl Iterator<Item = (u32, &crate::agent::trajectory::BlobIndexEntry)> {
        self.entries.iter().map(|(seq, entry)| (*seq, entry))
    }

    /// Open beneath original retained directory custody without reopening its
    /// descriptive pathname. Reuses the same bounded no-follow index parser and
    /// payload validation as `open`; it grants no recovery or grading authority.
    #[cfg(unix)]
    pub fn open_at(directory: &std::fs::File) -> Result<Self, std::io::Error> {
        Self::open_directory(crate::agent::trajectory_fs::Directory::at(directory)?)
            .map(|(resolver, _)| resolver)
    }

    fn open_directory(
        directory: crate::agent::trajectory_fs::Directory,
    ) -> Result<(Self, Vec<u8>), std::io::Error> {
        use std::io::Read;
        let index = directory.file("blobs.idx", false)?;
        if index.metadata()?.len() > 64 * 1024 * 1024 {
            return Err(std::io::ErrorKind::InvalidData.into());
        }
        let mut data = Vec::new();
        index.take(64 * 1024 * 1024 + 1).read_to_end(&mut data)?;
        if data.len() > 64 * 1024 * 1024 {
            return Err(std::io::ErrorKind::InvalidData.into());
        }
        let mut entries = std::collections::HashMap::new();
        for line in data
            .split(|byte| *byte == b'\n')
            .filter(|line| !line.is_empty())
        {
            let entry = decode_index_row(line)?;
            if entry.len > MAX_BLOB_PAYLOAD_BYTES || entries.insert(entry.blob_seq, entry).is_some()
            {
                return Err(std::io::ErrorKind::InvalidData.into());
            }
        }
        Ok((
            Self {
                blobs: directory.child("blobs", false)?,
                entries,
            },
            data,
        ))
    }
}
fn decode_index_row(
    line: &[u8],
) -> Result<crate::agent::trajectory::BlobIndexEntry, std::io::Error> {
    if line.len() > 256 {
        return Err(std::io::ErrorKind::InvalidData.into());
    }
    let entry: crate::agent::trajectory::BlobIndexEntry =
        serde_json::from_slice(line).map_err(|_| std::io::ErrorKind::InvalidData)?;
    if entry.sha256.len() != 64
        || !entry
            .sha256
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return Err(std::io::ErrorKind::InvalidData.into());
    }
    Ok(entry)
}

/// Validates one single-report index frame against its actual stored reference
/// and independently expected exact report SHA-256. The caller must bound `index`
/// to the index frame: this reads to its EOF, never a following payload frame.
/// Reuses the original row decoder without limiting or reading the payload.
/// This establishes no payload hash, source provenance, custody or authority.
///
/// # Errors
///
/// I/O failure, extra or oversized rows, an invalid original row, a nonzero or
/// elided reference, or sequence/length/digest disagreement.
pub fn validate_single_blob_index(
    index: &mut dyn std::io::Read,
    reference: &BlobRef,
    expected_report_sha256: &str,
) -> Result<(), std::io::Error> {
    let BlobRef::Stored { blob_seq: 0, len } = *reference else {
        return Err(std::io::ErrorKind::InvalidData.into());
    };
    let mut bytes = [0; 258];
    let mut length = 0;
    while length < bytes.len() {
        let count = match index.read(&mut bytes[length..]) {
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            result => result?,
        };
        if count == 0 {
            break;
        }
        length += count;
    }
    if length > 257 {
        return Err(std::io::ErrorKind::InvalidData.into());
    }
    let line = bytes[..length]
        .strip_suffix(b"\n")
        .unwrap_or(&bytes[..length]);
    if line.contains(&b'\n') {
        return Err(std::io::ErrorKind::InvalidData.into());
    }
    let entry = decode_index_row(line)?;
    if entry.blob_seq != 0 || entry.len != len || entry.sha256 != expected_report_sha256 {
        return Err(std::io::ErrorKind::InvalidData.into());
    }
    Ok(())
}

/// Decode the original single-store writer's one row using the shared schema
/// and row validation, without allocating or limiting its payload. This is ONLY
/// for the single-row store covenant, not arbitrary multirow trajectory indices.
/// The caller owns no-follow acquisition, snapshots and original entry/digest
/// correspondence before/after streaming. This parser grants none of that proof.
#[cfg(unix)]
#[doc(hidden)]
pub fn read_single_blob_index(
    index: &std::fs::File,
) -> Result<crate::agent::trajectory::BlobIndexEntry, std::io::Error> {
    let metadata = index.metadata()?;
    // Existing row bound plus the writer's one newline, not a payload limit.
    if !metadata.is_file() || metadata.len() > 257 {
        return Err(std::io::ErrorKind::InvalidData.into());
    }
    let mut bytes = [0; 258];
    let mut length = 0;
    while length < bytes.len() {
        let count = aiperf_core::fsio::artifact_file::read_held_at(
            index,
            &mut bytes[length..],
            length as u64,
        )?;
        if count == 0 {
            break;
        }
        length += count;
    }
    if length as u64 != metadata.len() || index.metadata()?.len() != metadata.len() {
        return Err(std::io::ErrorKind::InvalidData.into());
    }
    let line = bytes[..length]
        .strip_suffix(b"\n")
        .unwrap_or(&bytes[..length]);
    if line.contains(&b'\n') {
        return Err(std::io::ErrorKind::InvalidData.into());
    }
    decode_index_row(line)
}

impl BlobResolver for FileBlobResolver {
    fn resolve(&self, reference: &BlobRef) -> Result<Bytes, BlobResolveError> {
        use sha2::{Digest, Sha256};
        use std::io::Read;
        let fail = |kind| BlobResolveError {
            reference: *reference,
            kind,
        };
        let BlobRef::Stored { blob_seq, len } = reference else {
            return Err(fail(BlobResolveErrorKind::Elided));
        };
        let entry = self
            .entries
            .get(blob_seq)
            .ok_or_else(|| fail(BlobResolveErrorKind::NotFound))?;
        if entry.len != *len {
            return Err(fail(BlobResolveErrorKind::Invalid));
        }
        let file = self
            .blobs
            .file(&entry.sha256, false)
            .map_err(|_| fail(BlobResolveErrorKind::Invalid))?;
        if file
            .metadata()
            .map_err(|_| fail(BlobResolveErrorKind::Invalid))?
            .len()
            != *len
        {
            return Err(fail(BlobResolveErrorKind::Invalid));
        }
        let mut data = Vec::new();
        file.take(len.saturating_add(1))
            .read_to_end(&mut data)
            .map_err(|_| fail(BlobResolveErrorKind::Invalid))?;
        if data.len() as u64 != *len || format!("{:x}", Sha256::digest(&data)) != entry.sha256 {
            return Err(fail(BlobResolveErrorKind::Invalid));
        }
        Ok(Bytes::from(data))
    }
}

impl BlobResolver for crate::agent::trajectory::MemoryTrajectorySink {
    fn resolve(&self, reference: &BlobRef) -> Result<Bytes, BlobResolveError> {
        if matches!(reference, BlobRef::Elided { .. }) {
            return Err(BlobResolveError {
                reference: *reference,
                kind: BlobResolveErrorKind::Elided,
            });
        }
        self.records()
            .iter()
            .flat_map(|record| record.blobs())
            .find(|blob| blob.reference() == *reference)
            .and_then(|blob| blob.payload().cloned())
            .ok_or(BlobResolveError {
                reference: *reference,
                kind: BlobResolveErrorKind::NotFound,
            })
    }
}

#[cfg(test)]
mod stream_index_tests;
