// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Protected no-replace seal persistence under the suite writer's retained lock.

use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use aiperf_core::fsio::artifact_file::create_new_file;
use aiperf_core::fsio::artifact_file::open_no_follow;
use aiperf_eval::runs::scheduler::RunDirLock;

use crate::kube::deployment::seals::SealError;

pub(crate) const MAX_SEAL_BYTES: u64 = 64 << 20;

fn sync(path: &Path) -> Result<(), SealError> {
    File::open(path)
        .and_then(|file| file.sync_all())
        .map_err(|_| SealError::Persistence)
}

fn directory(lock: &RunDirLock, create: bool) -> Result<PathBuf, SealError> {
    let root = lock.root();
    if aiperf_core::fsio::path::first_symlink_component(root).is_some() {
        return Err(SealError::Persistence);
    }
    let directory = root.join("detached");
    if create {
        let mut builder = fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        match builder.create(&directory) {
            Ok(()) => sync(root)?,
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(_) => return Err(SealError::Persistence),
        }
    }
    if !fs::symlink_metadata(&directory)
        .map_err(|_| SealError::Persistence)?
        .is_dir()
    {
        return Err(SealError::Persistence);
    }
    Ok(directory)
}

pub(crate) fn read(lock: &RunDirLock, name: &str) -> Result<Option<Vec<u8>>, SealError> {
    // A missing seal is different from a malformed/symlinked seal directory.
    match fs::symlink_metadata(lock.root().join("detached")) {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(_) => return Err(SealError::Persistence),
        Ok(_) => {}
    }
    let path = directory(lock, false)?.join(name);
    let file = match open_no_follow(&path) {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(_) => return Err(SealError::Persistence),
    };
    let mut bytes = Vec::new();
    file.take(MAX_SEAL_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|_| SealError::Persistence)?;
    if bytes.len() as u64 > MAX_SEAL_BYTES {
        return Err(SealError::Integrity);
    }
    Ok(Some(bytes))
}

pub(crate) fn persist(lock: &RunDirLock, name: &str, bytes: &[u8]) -> Result<(), SealError> {
    if bytes.len() as u64 > MAX_SEAL_BYTES {
        return Err(SealError::Integrity);
    }
    let directory = directory(lock, true)?;
    let path = directory.join(name);
    if let Some(existing) = read(lock, name)? {
        if existing != bytes {
            return Err(SealError::Conflict);
        }
        open_no_follow(&path)
            .and_then(|file| file.sync_all())
            .map_err(|_| SealError::Persistence)?;
        sync(&directory)?;
        return sync(lock.root());
    }
    let pending = directory.join(format!(".{name}.pending"));
    match fs::symlink_metadata(&pending) {
        Ok(metadata) if metadata.is_file() => {
            fs::remove_file(&pending).map_err(|_| SealError::Persistence)?;
        }
        Ok(_) => return Err(SealError::Persistence),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(_) => return Err(SealError::Persistence),
    }
    let mut file = create_new_file(&pending).map_err(|_| SealError::Persistence)?;
    file.write_all(bytes)
        .and_then(|()| file.sync_all())
        .map_err(|_| SealError::Persistence)?;
    fs::hard_link(&pending, &path).map_err(|_| SealError::Persistence)?;
    sync(&directory)?;
    fs::remove_file(&pending).map_err(|_| SealError::Persistence)?;
    sync(&directory)?;
    sync(lock.root())
}
