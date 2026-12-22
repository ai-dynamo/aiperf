// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Descriptive dataset-level files bound to an independently retained executable lock.

use crate::model::wire::{
    dataset::DatasetFile, executable_dataset::ExecutableDatasetLock,
    import::HarborDatasetSourceLimits,
};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    io::{Read, Write},
};

const MANIFEST: &str = "dataset-context.json";

#[derive(Serialize)]
struct Metadata<'a> {
    schema: &'static str,
    lock_sha256: &'a str,
    files: usize,
}

fn files(lock: &ExecutableDatasetLock) -> &[DatasetFile] {
    match lock {
        ExecutableDatasetLock::V1(_) => &[],
        ExecutableDatasetLock::V2(lock) => lock.release().files(),
    }
}

fn metadata(lock: &ExecutableDatasetLock) -> Result<Vec<u8>, DatasetContextError> {
    serde_json::to_vec(&Metadata {
        schema: "aiperf.eval.dataset-context/1",
        lock_sha256: lock.digest_sha256(),
        files: files(lock).len(),
    })
    .map_err(|_| DatasetContextError::Invalid("dataset context metadata"))
}

/// Streams the original shared files exactly once, without reopening any origin.
/// Numeric members keep authored paths descriptive, not filesystem extraction targets.
pub fn write_dataset_context(
    lock: &ExecutableDatasetLock,
    retained: &BTreeMap<String, Vec<u8>>,
    output: impl Write,
) -> Result<(), DatasetContextError> {
    let expected = files(lock);
    if retained.len() != expected.len()
        || expected.iter().any(|file| {
            retained
                .get(&file.path)
                .is_none_or(|bytes| sha256(bytes) != file.content_hash)
        })
    {
        return Err(DatasetContextError::Invalid(
            "dataset context membership or content",
        ));
    }
    let metadata = metadata(lock)?;
    let mut archive = tar::Builder::new(output);
    append(
        &mut archive,
        MANIFEST,
        false,
        metadata.len() as u64,
        0o644,
        metadata.as_slice(),
    )?;
    for (index, file) in expected.iter().enumerate() {
        let bytes = retained
            .get(&file.path)
            .ok_or(DatasetContextError::Invalid("dataset context membership"))?;
        append(
            &mut archive,
            &format!("files/{index}"),
            false,
            bytes.len() as u64,
            0o644,
            bytes.as_slice(),
        )?;
    }
    archive.finish()?;
    Ok(())
}

/// Reloads descriptive shared files against the original lock and acquisition budgets.
/// This does not mint execution, credential, or interrupted-run recovery authority.
pub fn read_dataset_context(
    lock: &ExecutableDatasetLock,
    input: impl Read,
    limits: HarborDatasetSourceLimits,
) -> Result<BTreeMap<String, Vec<u8>>, DatasetContextError> {
    let expected = files(lock);
    if expected.len() > limits.entries {
        return Err(DatasetContextError::Invalid("dataset context entry budget"));
    }
    let metadata = metadata(lock)?;
    let mut archive = tar::Archive::new(input);
    let mut entries = archive.entries()?.raw(true);
    let mut manifest = entries.next().ok_or(DatasetContextError::Invalid(
        "dataset context metadata missing",
    ))??;
    check_entry(&manifest, MANIFEST)?;
    if manifest.size() != metadata.len() as u64 {
        return Err(DatasetContextError::Invalid(
            "dataset context metadata length",
        ));
    }
    let mut observed = vec![0; metadata.len()];
    manifest.read_exact(&mut observed)?;
    if observed != metadata {
        return Err(DatasetContextError::Invalid(
            "dataset context lock identity",
        ));
    }
    drop(manifest);
    let mut retained = BTreeMap::new();
    let mut total = 0_u64;
    for (index, file) in expected.iter().enumerate() {
        let mut entry = entries
            .next()
            .ok_or(DatasetContextError::Invalid("dataset context file missing"))??;
        check_entry(&entry, &format!("files/{index}"))?;
        let length = entry.size();
        total = total
            .checked_add(length)
            .ok_or(DatasetContextError::Invalid(
                "dataset context byte overflow",
            ))?;
        if total > limits.bytes {
            return Err(DatasetContextError::Invalid("dataset context byte budget"));
        }
        let length = usize::try_from(length)
            .map_err(|_| DatasetContextError::Invalid("dataset context file length"))?;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(length)
            .map_err(|_| DatasetContextError::Io(std::io::ErrorKind::OutOfMemory))?;
        entry.read_to_end(&mut bytes)?;
        if bytes.len() != length || sha256(&bytes) != file.content_hash {
            return Err(DatasetContextError::Invalid("dataset context file content"));
        }
        retained.insert(file.path.clone(), bytes);
    }
    if entries.next().transpose()?.is_some() {
        return Err(DatasetContextError::Invalid("dataset context extra member"));
    }
    // entries() consumed the first zero block; the canonical writer emits two.
    let mut input = archive.into_inner();
    let mut terminator = [0; 512];
    input.read_exact(&mut terminator)?;
    let mut extra = [0; 1];
    if terminator != [0; 512] || input.read(&mut extra)? != 0 {
        return Err(DatasetContextError::Invalid(
            "dataset context trailing bytes",
        ));
    }
    Ok(retained)
}

fn check_entry<R: Read>(
    entry: &tar::Entry<'_, R>,
    expected: &str,
) -> Result<(), DatasetContextError> {
    if !entry.header().entry_type().is_file()
        || entry.path_bytes().as_ref() != expected.as_bytes()
        || entry.header().mode()? != 0o644
    {
        return Err(DatasetContextError::Invalid("dataset context member"));
    }
    Ok(())
}

/// Content-free shared-file integrity or stream failure.
#[derive(Debug, thiserror::Error)]
pub enum DatasetContextError {
    /// A closed validation rule was violated; the reason is never input content.
    #[error("invalid retained dataset context: {0}")]
    Invalid(&'static str),
    /// A private staging or bounded stream operation failed.
    #[error("retained dataset context stream operation failed")]
    Io(std::io::ErrorKind),
}

impl From<std::io::Error> for DatasetContextError {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error.kind())
    }
}

fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn append<W: Write>(
    archive: &mut tar::Builder<W>,
    path: &str,
    directory: bool,
    bytes: u64,
    mode: u32,
    input: impl Read,
) -> Result<(), DatasetContextError> {
    let mut header = tar::Header::new_gnu();
    header.set_entry_type(if directory {
        tar::EntryType::Directory
    } else {
        tar::EntryType::Regular
    });
    header.set_uid(0);
    header.set_gid(0);
    header.set_mtime(0);
    header.set_mode(mode);
    header.set_size(bytes);
    header.set_cksum();
    archive.append_data(&mut header, path, input)?;
    Ok(())
}
