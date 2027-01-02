// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Private staged archives, streamed under the original run-directory descriptor.

use super::InputArtifactIdentity;
use aiperf_core::digest::artifact_digest::ArtifactDigest;
use anyhow::{Context, Result, bail};
use std::{
    fs::File,
    io::{self, Read, Seek},
    os::unix::fs::{FileExt, PermissionsExt},
};

pub(super) struct InputArchive {
    file: File,
    identity: InputArtifactIdentity,
}

struct ArchiveReader<'a> {
    file: &'a File,
    position: u64,
    length: u64,
}

impl Read for ArchiveReader<'_> {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        if buffer.is_empty() {
            return Ok(0);
        }
        let remaining = self.length - self.position;
        if remaining == 0 {
            return Ok(0);
        }
        let count = remaining.min(buffer.len() as u64) as usize;
        let read = self.file.read_at(&mut buffer[..count], self.position)?;
        if read == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "staged input archive is incomplete",
            ));
        }
        self.position += read as u64;
        Ok(read)
    }
}

impl InputArchive {
    pub(super) fn capture(write: impl FnOnce(&mut File) -> Result<()>) -> Result<Self> {
        let mut file = tempfile::tempfile().context("creating retained input archive custody")?;
        file.set_permissions(std::fs::Permissions::from_mode(0o600))?;
        write(&mut file)?;
        let bytes = file.metadata()?.len();
        file.rewind()?;
        let digest = ArtifactDigest::from_reader(&mut file)?;
        Ok(Self {
            file,
            identity: InputArtifactIdentity { digest, bytes },
        })
    }

    pub(super) fn identity(&self) -> &InputArtifactIdentity {
        &self.identity
    }

    pub(super) fn publish(&self, directory: &File, name: &str) -> Result<()> {
        use aiperf_core::fsio::artifact_file::create_new_file_at;
        let mut output = create_new_file_at(directory, name)?;
        let copied = io::copy(
            &mut ArchiveReader {
                file: &self.file,
                position: 0,
                length: self.identity.bytes,
            },
            &mut output,
        )?;
        if copied != self.identity.bytes {
            bail!("retained input archive length changed");
        }
        output.sync_all()?;
        Ok(())
    }
}
