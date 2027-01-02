// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Data-only validation and positional reads of original private native archives.

use std::{collections::BTreeSet, fs::File};

use crate::model::wire::task::protocol::{self as task_protocol, MemberKind};
use crate::model::wire::task::runtime::TaskRuntimeError;
use sha2::{Digest, Sha256};

use super::command::transfer::PrivateRootArchive;

#[cfg(all(test, unix))]
#[expect(
    clippy::unwrap_used,
    clippy::unreachable,
    reason = "panic-lint ratchet: test code under cfg(all(test, ...)), which clippy does not treat as test code"
)]
mod tests;

impl PrivateRootArchive {
    /// Validate held native metadata, exact payload length and every member digest.
    /// Names, ownership, modes, timestamps and raw link bytes remain unchanged.
    /// This validates data only, not source provenance, retirement or restore
    /// authority; restoration still requires the original runtime and live root.
    pub fn validate_native_data(&self) -> Result<(), TaskRuntimeError> {
        let mut paths = BTreeSet::new();
        let mut expected_length = 0u64;
        for member in &self.members {
            // The protocol bounds each metadata frame, not the complete archive.
            task_protocol::encode_private_archive_members(std::slice::from_ref(member))
                .map_err(|_| TaskRuntimeError::Protocol)?;
            if !paths.insert(member.member.path.as_str()) {
                return Err(TaskRuntimeError::Protocol);
            }
            expected_length = expected_length
                .checked_add(member.member.length)
                .ok_or(TaskRuntimeError::Protocol)?;
        }
        if native_file_length(&self.payload)? != expected_length {
            return Err(TaskRuntimeError::Protocol);
        }
        let mut buffer = [0u8; task_protocol::MAX_FRAME_BYTES];
        let mut base = 0u64;
        for member in &self.members {
            if member.member.kind != MemberKind::Dir {
                let mut digest = Sha256::new();
                let mut position = 0u64;
                while position < member.member.length {
                    let length =
                        (member.member.length - position).min(buffer.len() as u64) as usize;
                    let count =
                        read_position(&self.payload, base + position, &mut buffer[..length])?;
                    digest.update(&buffer[..count]);
                    position += count as u64;
                }
                if <[u8; 32]>::from(digest.finalize()) != member.member.sha256 {
                    return Err(TaskRuntimeError::Protocol);
                }
            }
            // The complete inventory sum was checked before reading any bytes.
            base += member.member.length;
        }
        if native_file_length(&self.payload)? != expected_length {
            return Err(TaskRuntimeError::Protocol);
        }
        Ok(())
    }

    /// Read a bounded member-relative range from the original anonymous file.
    /// Directory reads and exact member EOF return zero. Link targets are inert
    /// bytes, never followed. No shared file cursor or ambient path is consulted.
    /// Call `validate_native_data` before restore; the original helper must still
    /// validate transferred bytes and its actual destination authority.
    pub fn read_member_at(
        &self,
        ordinal: usize,
        offset: u64,
        buffer: &mut [u8],
    ) -> Result<usize, TaskRuntimeError> {
        let member = self
            .members
            .get(ordinal)
            .ok_or(TaskRuntimeError::Protocol)?;
        task_protocol::encode_private_archive_members(std::slice::from_ref(member))
            .map_err(|_| TaskRuntimeError::Protocol)?;
        let base = self.members[..ordinal]
            .iter()
            .try_fold(0u64, |base, member| {
                base.checked_add(member.member.length)
                    .ok_or(TaskRuntimeError::Protocol)
            })?;
        let end = base
            .checked_add(member.member.length)
            .ok_or(TaskRuntimeError::Protocol)?;
        if end > native_file_length(&self.payload)? || offset > member.member.length {
            return Err(TaskRuntimeError::Protocol);
        }
        let length = (member.member.length - offset).min(buffer.len() as u64) as usize;
        if length == 0 {
            return Ok(0);
        }
        read_position(&self.payload, base + offset, &mut buffer[..length])
    }

    // Sequential restore already owns checked member boundaries. Keep its
    // absolute cursor independent of the descriptor cursor without rescanning
    // every preceding member for each frame; recheck private custody and length.
    pub(in crate::execution::task_runtime) fn read_checked_payload_at(
        &self,
        expected_length: u64,
        offset: u64,
        buffer: &mut [u8],
    ) -> Result<usize, TaskRuntimeError> {
        if native_file_length(&self.payload)? != expected_length
            || offset
                .checked_add(buffer.len() as u64)
                .is_none_or(|end| end > expected_length)
        {
            return Err(TaskRuntimeError::Protocol);
        }
        if buffer.is_empty() {
            return Ok(0);
        }
        read_position(&self.payload, offset, buffer)
    }
}

fn native_file_length(file: &File) -> Result<u64, TaskRuntimeError> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};
        let metadata = file.metadata().map_err(|_| TaskRuntimeError::Transport)?;
        if !metadata.is_file()
            || metadata.nlink() != 0
            || metadata.permissions().mode() & 0o077 != 0
        {
            return Err(TaskRuntimeError::Admission);
        }
        Ok(metadata.len())
    }
    #[cfg(not(unix))]
    {
        let _ = file;
        // The original anonymous raw-file producer requires this same proof.
        Err(TaskRuntimeError::Unsupported)
    }
}

fn read_position(file: &File, offset: u64, buffer: &mut [u8]) -> Result<usize, TaskRuntimeError> {
    loop {
        match aiperf_core::fsio::artifact_file::read_held_at(file, buffer, offset) {
            Ok(0) => return Err(TaskRuntimeError::Protocol),
            Ok(count) => return Ok(count),
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => return Err(TaskRuntimeError::Transport),
        }
    }
}
