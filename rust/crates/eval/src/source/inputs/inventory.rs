// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Canonical source inventory and private no-follow staging operations.

use std::{
    fs::{File, OpenOptions},
    io::{Read, Seek, SeekFrom, Write},
    path::{Component, Path, PathBuf},
};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::source::inputs::InputError;

/// One decoded inventory member; directories and executable bits are identity-bearing.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum InputEntry {
    /// An explicit directory, including empty source directories.
    Directory {
        /// Canonical bundle-relative path.
        path: String,
    },
    /// An exact regular file, never a link or special node.
    File {
        /// Canonical bundle-relative path.
        path: String,
        /// Whether any source executable bit was set.
        executable: bool,
        /// Exact payload bytes.
        bytes: u64,
        /// Bare SHA-256 of the file payload.
        sha256: String,
    },
}

impl InputEntry {
    /// Canonical relative path, shared by directories and files.
    pub fn path(&self) -> &str {
        match self {
            Self::Directory { path } | Self::File { path, .. } => path,
        }
    }
}

pub(crate) fn validate_path(path: &str) -> Result<(), InputError> {
    let components = Path::new(path)
        .components()
        .map(|part| match part {
            Component::Normal(part) => part.to_str().ok_or(InputError::Invalid("non-UTF-8 path")),
            _ => Err(InputError::Invalid("non-relative inventory path")),
        })
        .collect::<Result<Vec<_>, _>>()?;
    if components.is_empty() || path.contains('\0') || components.join("/") != path {
        return Err(InputError::Invalid("non-canonical inventory path"));
    }
    Ok(())
}

pub(crate) fn open_file(path: &Path) -> Result<File, InputError> {
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK);
    }
    let file = options.open(path)?;
    if !file.metadata()?.is_file() {
        return Err(InputError::Invalid("non-regular input file"));
    }
    Ok(file)
}

pub(crate) fn open_verified_file(
    path: &Path,
    expected: &crate::source::inputs::InputFile,
) -> Result<File, InputError> {
    let mut file = open_file(path)?;
    if file.metadata()?.len() != expected.bytes {
        return Err(InputError::Invalid("file length"));
    }
    let mut hash = Sha256::new();
    let mut remaining = expected.bytes;
    let mut buffer = [0_u8; 65536];
    while remaining != 0 {
        let permitted = buffer.len().min(remaining.min(usize::MAX as u64) as usize);
        let count = file.read(&mut buffer[..permitted])?;
        if count == 0 {
            return Err(InputError::Invalid("file length changed"));
        }
        hash.update(&buffer[..count]);
        remaining -= count as u64;
    }
    if file.read(&mut [0_u8; 1])? != 0 || format!("{:x}", hash.finalize()) != expected.sha256 {
        return Err(InputError::Invalid("file digest or length changed"));
    }
    file.seek(SeekFrom::Start(0))?;
    Ok(file)
}

pub(crate) fn read_file(path: &Path, expected: u64) -> Result<Vec<u8>, InputError> {
    let file = open_file(path)?;
    if file.metadata()?.len() != expected {
        return Err(InputError::Invalid("file length"));
    }
    let mut bytes = Vec::new();
    file.take(expected.saturating_add(1))
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 != expected {
        return Err(InputError::Invalid("file length changed"));
    }
    Ok(bytes)
}

pub(crate) fn write_new(path: &Path, bytes: &[u8], executable: bool) -> Result<(), InputError> {
    let mut file = create_file(path)?;
    file.write_all(bytes)?;
    finish_file(&file, executable)
}

pub(crate) fn create_file(path: &Path) -> Result<File, InputError> {
    let mut options = OpenOptions::new();
    options.create_new(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC);
    }
    Ok(options.open(path)?)
}

pub(crate) fn finish_file(file: &File, executable: bool) -> Result<(), InputError> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        file.set_permissions(std::fs::Permissions::from_mode(if executable {
            0o755
        } else {
            0o644
        }))?;
    }
    #[cfg(not(unix))]
    let _ = executable;
    file.sync_all()?;
    Ok(())
}

pub(crate) fn inventory(root: &Path) -> Result<Vec<InputEntry>, InputError> {
    let mut pending = vec![PathBuf::new()];
    let mut entries = Vec::new();
    while let Some(relative) = pending.pop() {
        for entry in std::fs::read_dir(root.join(&relative))? {
            let entry = entry?;
            let relative = relative.join(entry.file_name());
            let name = relative
                .to_str()
                .ok_or(InputError::Invalid("non-UTF-8 path"))?
                .to_owned();
            validate_path(&name)?;
            let metadata = std::fs::symlink_metadata(entry.path())?;
            if metadata.is_dir() {
                entries.push(InputEntry::Directory { path: name });
                pending.push(relative);
            } else if metadata.is_file() {
                let mut file = open_file(&entry.path())?;
                let opened = file.metadata()?;
                if opened.len() != metadata.len() {
                    return Err(InputError::Invalid("source file changed"));
                }
                let mut hash = Sha256::new();
                let mut bytes = 0_u64;
                let mut buffer = [0_u8; 16 * 1024];
                loop {
                    let read = file.read(&mut buffer)?;
                    if read == 0 {
                        break;
                    }
                    bytes = bytes
                        .checked_add(read as u64)
                        .ok_or(InputError::Invalid("file length overflow"))?;
                    if bytes > opened.len() {
                        return Err(InputError::Invalid("source file grew"));
                    }
                    hash.update(&buffer[..read]);
                }
                if bytes != opened.len() {
                    return Err(InputError::Invalid("source file shrank"));
                }
                #[cfg(unix)]
                let executable = {
                    use std::os::unix::fs::PermissionsExt;
                    opened.permissions().mode() & 0o111 != 0
                };
                #[cfg(not(unix))]
                let executable = false;
                entries.push(InputEntry::File {
                    path: name,
                    executable,
                    bytes,
                    sha256: format!("{:x}", hash.finalize()),
                });
            } else {
                return Err(InputError::Invalid("source links or special nodes"));
            }
        }
    }
    entries.sort_by(|left, right| left.path().cmp(right.path()));
    Ok(entries)
}

pub(crate) fn sync_directories(root: &Path) -> Result<(), InputError> {
    let mut directories = inventory(root)?
        .into_iter()
        .filter_map(|entry| match entry {
            InputEntry::Directory { path } => Some(root.join(path)),
            _ => None,
        })
        .collect::<Vec<_>>();
    directories.push(root.to_path_buf());
    directories.sort_by_key(|path| std::cmp::Reverse(path.components().count()));
    for directory in directories {
        let mut options = OpenOptions::new();
        options.read(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.custom_flags(libc::O_NOFOLLOW | libc::O_DIRECTORY | libc::O_CLOEXEC);
        }
        options.open(directory)?.sync_all()?;
    }
    Ok(())
}
