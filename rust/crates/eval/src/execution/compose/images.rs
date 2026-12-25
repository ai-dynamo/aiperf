// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Held Compose image DATA, separate from provider and original runtime custody.
//! Retention checks shape and lengths only. Complete checked reads authenticate
//! bytes, not source coverage, configuration/archive correspondence or admission.
//! Synchronous data inspection belongs under the caller's existing I/O custody.
//! The private framed-install adapter uses the actual worker's reaper for bounded
//! positional I/O; no public data value opens a daemon or imports images.

pub(crate) mod stream;

use std::{fmt, fs::File, io, io::Read, sync::Arc};

use crate::execution::contracts::compose_images::ComposeImageHandoffDescriptor;
use crate::model::wire::artifact_capture::ArtifactCaptureFileIdentity;
use sha2::{Digest, Sha256};

const READ_CHUNK_BYTES: usize = 64 * 1024;

/// Already-held original or readmitted bytes, never a pathname lookup request.
/// Acquisition/no-follow and private-file custody remain the producer's obligation.
#[derive(Clone)]
pub struct ComposeImageFiles {
    /// Exact original image-configuration bytes, not an inspect-output projection.
    pub configuration: Option<Arc<File>>,
    /// Exact complete OCI index, when present in the actual original export.
    pub index: Option<Arc<File>>,
    /// Complete original image archive; never materialized into a controller tree.
    pub archive: Arc<File>,
}

/// Retained disk-backed image data; cloning grants no runtime or cleanup authority.
///
/// The provider still authenticates its actual image/source observations and the
/// original owner still proves the publication fence. Reader EOF authenticates
/// only byte correspondence; no decoded or retained value admits execution.
#[derive(Clone)]
pub struct ComposeImagePayloads {
    descriptor: ComposeImageHandoffDescriptor,
    files: Vec<ComposeImageFiles>,
}

impl fmt::Debug for ComposeImagePayloads {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ComposeImagePayloads")
            .field("payloads", &self.files.len())
            .field("services", &self.descriptor.services.len())
            .finish_non_exhaustive()
    }
}

/// Complete held DATA authenticated against its sealed original inventory. This
/// grants no Docker or task authority; a Fresh provider must still own import,
/// inspection and topology admission.
pub struct AuthenticatedComposeImagePayloads(ComposeImagePayloads);

impl fmt::Debug for AuthenticatedComposeImagePayloads {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AuthenticatedComposeImagePayloads")
            .field("payloads", &self.0.files.len())
            .field("services", &self.0.descriptor.services.len())
            .finish_non_exhaustive()
    }
}

impl AuthenticatedComposeImagePayloads {
    /// The sealed original description matched by the completed held-file reads.
    #[cfg(any(test, feature = "test-util"))]
    pub fn descriptor(&self) -> &ComposeImageHandoffDescriptor {
        self.0.descriptor()
    }

    /// Open one independently positioned original archive after all sealed DATA
    /// authenticated. A consumer must retain its own import/EOF evidence.
    #[cfg(any(test, feature = "test-util"))]
    pub fn archive_reader(&self, index: usize) -> io::Result<ComposeImageReader> {
        self.0.archive_reader(index)
    }
}

impl ComposeImagePayloads {
    /// Retain files after shape, count and regular-file length checks only.
    /// This performs no bulk reads and is NOT completed byte authentication.
    #[cfg(any(test, feature = "test-util"))]
    pub fn retain(
        descriptor: ComposeImageHandoffDescriptor,
        files: Vec<ComposeImageFiles>,
    ) -> io::Result<Self> {
        descriptor.validate().map_err(|_| invalid())?;
        if files.len() != descriptor.payloads.len() {
            return Err(invalid());
        }
        for (files, identity) in files.iter().zip(&descriptor.payloads) {
            check_optional(
                files.configuration.as_ref(),
                identity.configuration.observed_identity(),
            )?;
            check_optional(files.index.as_ref(), identity.index.as_ref())?;
            check_length(&files.archive, &identity.archive)?;
        }
        Ok(Self { descriptor, files })
    }

    /// Original descriptive observations, not an independently authenticated scope.
    pub fn descriptor(&self) -> &ComposeImageHandoffDescriptor {
        &self.descriptor
    }

    /// Open a known configuration reader; unobserved provenance returns None,
    /// never a fake digest or a failure of ordinary authored execution.
    pub fn configuration_reader(&self, index: usize) -> io::Result<Option<ComposeImageReader>> {
        let files = self.files.get(index).ok_or_else(invalid)?;
        let identity = self.descriptor.payloads.get(index).ok_or_else(invalid)?;
        optional_reader(
            files.configuration.as_ref(),
            identity.configuration.observed_identity(),
        )
    }

    /// Read the exact complete exported OCI index when one was present.
    /// This observation alone does not identify the original selected child.
    pub fn index_reader(&self, index: usize) -> io::Result<Option<ComposeImageReader>> {
        let files = self.files.get(index).ok_or_else(invalid)?;
        let identity = self.descriptor.payloads.get(index).ok_or_else(invalid)?;
        optional_reader(files.index.as_ref(), identity.index.as_ref())
    }

    /// Open an independent positional archive reader; full EOF is required before
    /// publication/import ACK. No shared file cursor is rewound or advanced.
    pub fn archive_reader(&self, index: usize) -> io::Result<ComposeImageReader> {
        let files = self.files.get(index).ok_or_else(invalid)?;
        let identity = self.descriptor.payloads.get(index).ok_or_else(invalid)?;
        ComposeImageReader::new(files.archive.clone(), identity.archive.clone())
    }

    /// Stream-check all retained bytes under the caller's actual I/O custody.
    /// The checkpoint must preserve that owner's cancellation/deadline semantics;
    /// it runs before each bounded read, not just before or after a whole image.
    /// This proves no provider observation or configuration/archive relationship.
    pub fn verify_bytes(&self, mut checkpoint: impl FnMut() -> io::Result<()>) -> io::Result<()> {
        let mut buffer = [0_u8; READ_CHUNK_BYTES];
        for index in 0..self.files.len() {
            for mut reader in [
                self.configuration_reader(index)?,
                self.index_reader(index)?,
                Some(self.archive_reader(index)?),
            ]
            .into_iter()
            .flatten()
            {
                loop {
                    checkpoint()?;
                    if reader.read(&mut buffer)? == 0 {
                        break;
                    }
                }
            }
        }
        Ok(())
    }

    /// Authenticate every held byte under the caller's existing custody before
    /// crossing an original close/publication fence. There is no current lookup,
    /// pull, build, import, task creation or Fresh admission on this path.
    pub fn authenticate(
        self,
        checkpoint: impl FnMut() -> io::Result<()>,
    ) -> io::Result<AuthenticatedComposeImagePayloads> {
        self.verify_bytes(checkpoint)?;
        Ok(AuthenticatedComposeImagePayloads(self))
    }
}

/// Positional byte reader, authenticated only after a successful full EOF read.
/// Each read is bounded independently of image size; a short consumer cannot
/// substitute partial bytes for a complete image. Same-UID atomic immutability
/// is not claimed: new imports must finish their own checked transfer before use.
pub struct ComposeImageReader {
    file: Arc<File>,
    expected: ArtifactCaptureFileIdentity,
    position: u64,
    hash: Sha256,
}

impl ComposeImageReader {
    fn new(file: Arc<File>, expected: ArtifactCaptureFileIdentity) -> io::Result<Self> {
        check_length(&file, &expected)?;
        Ok(Self {
            file,
            expected,
            position: 0,
            hash: Sha256::new(),
        })
    }
}

impl Read for ComposeImageReader {
    fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
        if output.is_empty() {
            return Ok(0);
        }
        if self.position == self.expected.length {
            check_length(&self.file, &self.expected)?;
            let actual: [u8; 32] = self.hash.clone().finalize().into();
            if actual != self.expected.sha256 {
                return Err(invalid());
            }
            return Ok(0);
        }
        let count = output
            .len()
            .min(READ_CHUNK_BYTES)
            .min((self.expected.length - self.position).min(usize::MAX as u64) as usize);
        let count = loop {
            match aiperf_core::fsio::artifact_file::read_held_at(
                &self.file,
                &mut output[..count],
                self.position,
            ) {
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                result => break result?,
            }
        };
        if count == 0 {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        self.hash.update(&output[..count]);
        self.position = self
            .position
            .checked_add(count as u64)
            .ok_or_else(invalid)?;
        Ok(count)
    }
}

#[cfg(any(test, feature = "test-util"))]
fn check_optional(
    file: Option<&Arc<File>>,
    identity: Option<&ArtifactCaptureFileIdentity>,
) -> io::Result<()> {
    match (file, identity) {
        (None, None) => Ok(()),
        (Some(file), Some(identity)) => check_length(file, identity),
        _ => Err(invalid()),
    }
}

fn optional_reader(
    file: Option<&Arc<File>>,
    identity: Option<&ArtifactCaptureFileIdentity>,
) -> io::Result<Option<ComposeImageReader>> {
    match (file, identity) {
        (None, None) => Ok(None),
        (Some(file), Some(identity)) => {
            ComposeImageReader::new(file.clone(), identity.clone()).map(Some)
        }
        _ => Err(invalid()),
    }
}

fn check_length(file: &File, identity: &ArtifactCaptureFileIdentity) -> io::Result<()> {
    let metadata = file.metadata()?;
    if !metadata.is_file() || metadata.len() != identity.length {
        return Err(invalid());
    }
    Ok(())
}

fn invalid() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        "original Compose image data differs",
    )
}

#[cfg(test)]
pub(crate) mod tests;
