// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded original-byte reads over already held terminal control descriptors.

use anyhow::{Context, Result, bail};
use std::{fs::File, io::Read};

pub(super) fn read_control_bytes(file: File, max: u64) -> Result<Vec<u8>> {
    if !file.metadata()?.is_file() {
        bail!("original terminal control input must be a regular file");
    }
    let mut bytes = Vec::new();
    file.take(max.saturating_add(1)).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > max {
        bail!("original terminal control input exceeds its bound");
    }
    Ok(bytes)
}

/// Opens only a host-selected control leaf beneath held custody; missing stays absent.
pub(super) fn read_optional_control_bytes_at(
    directory: &File,
    name: &str,
    max_bytes: u64,
) -> Result<Option<Vec<u8>>> {
    let file = match aiperf_core::fsio::artifact_file::open_regular_file_at(directory, name) {
        Ok(file) => file,
        Err(error)
            if error
                .downcast_ref::<std::io::Error>()
                .is_some_and(|source| source.kind() == std::io::ErrorKind::NotFound) =>
        {
            return Ok(None);
        }
        Err(error) => return Err(error).context("reading original terminal control"),
    };
    Ok(Some(read_control_bytes(file, max_bytes)?))
}
