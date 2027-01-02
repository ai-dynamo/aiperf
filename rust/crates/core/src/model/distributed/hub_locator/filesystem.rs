// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Descriptor-relative Linux I/O for public SLURM locator records.

use std::ffi::{CStr, CString};
use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::os::fd::{AsRawFd, FromRawFd};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::Component;
use std::sync::atomic::{AtomicU64, Ordering};

use super::{EndpointFile, HubLocatorError, MAX_RECORD_BYTES};

fn name(bytes: &[u8]) -> Result<CString, HubLocatorError> {
    CString::new(bytes).map_err(|_| HubLocatorError::Invalid("path encoding"))
}

fn open_at(parent: &File, name: &CStr, flags: i32, mode: u32) -> Result<File, HubLocatorError> {
    // SAFETY: valid live directory descriptor and NUL-terminated name; the
    // returned descriptor is owned only by the new File on success.
    let fd = unsafe {
        libc::openat(
            parent.as_raw_fd(),
            name.as_ptr(),
            flags,
            mode as libc::c_uint,
        )
    };
    if fd < 0 {
        return Err(std::io::Error::last_os_error().into());
    }
    Ok(unsafe { File::from_raw_fd(fd) })
}

fn open_directory(locator: &EndpointFile) -> Result<File, HubLocatorError> {
    let flags = libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC;
    let mut directory = OpenOptions::new()
        .read(true)
        .custom_flags(flags)
        .open("/")?;
    for component in locator.directory.components() {
        match component {
            Component::RootDir => {}
            Component::Normal(part) => {
                directory = open_at(&directory, &name(part.as_bytes())?, flags, 0)?;
            }
            _ => return Err(HubLocatorError::Invalid("shared job directory")),
        }
    }
    let metadata = directory.metadata()?;
    // SAFETY: geteuid has no arguments and does not transfer ownership.
    if metadata.uid() != unsafe { libc::geteuid() } || metadata.mode() & 0o022 != 0 {
        return Err(HubLocatorError::Invalid(
            "shared job directory ownership/permissions",
        ));
    }
    Ok(directory)
}

pub(super) fn read_once(locator: &EndpointFile) -> Result<Option<Vec<u8>>, HubLocatorError> {
    let directory = open_directory(locator)?;
    let file_name = name(locator.scope.file_name().as_bytes())?;
    let file = match open_at(
        &directory,
        &file_name,
        libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC,
        0,
    ) {
        Ok(file) => file,
        Err(HubLocatorError::Io(error)) if error.kind() == std::io::ErrorKind::NotFound => {
            return Ok(None);
        }
        Err(error) => return Err(error),
    };
    let metadata = file.metadata()?;
    // SAFETY: geteuid has no arguments and does not transfer ownership.
    if !metadata.is_file()
        || metadata.len() > MAX_RECORD_BYTES as u64
        || metadata.uid() != unsafe { libc::geteuid() }
        || metadata.mode() & 0o022 != 0
    {
        return Err(HubLocatorError::Invalid(
            "record type/size/ownership/permissions",
        ));
    }
    let mut bytes = Vec::new();
    file.take(MAX_RECORD_BYTES as u64 + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() > MAX_RECORD_BYTES {
        return Err(HubLocatorError::Invalid("record size"));
    }
    Ok(Some(bytes))
}

struct Temporary<'a> {
    directory: &'a File,
    name: CString,
    file: File,
}

impl Drop for Temporary<'_> {
    fn drop(&mut self) {
        // SAFETY: both descriptors/name stay live throughout unlinkat. Never
        // removes the published destination, only our create-new temporary.
        unsafe {
            libc::unlinkat(self.directory.as_raw_fd(), self.name.as_ptr(), 0);
        }
    }
}

fn create_temporary(directory: &File) -> Result<Temporary<'_>, HubLocatorError> {
    static SEQUENCE: AtomicU64 = AtomicU64::new(0);
    // Same-user processes are inside the authority boundary of the launcher-owned
    // directory. O_EXCL handles concurrent publishers and refuses planted names.
    for _ in 0..128 {
        let sequence = SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let name = name(format!(".aiperf-hub-{}-{sequence}.tmp", std::process::id()).as_bytes())?;
        match open_at(
            directory,
            &name,
            libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            0o644,
        ) {
            Ok(file) => {
                return Ok(Temporary {
                    directory,
                    name,
                    file,
                });
            }
            Err(HubLocatorError::Io(error))
                if error.kind() == std::io::ErrorKind::AlreadyExists =>
            {
                continue;
            }
            Err(error) => return Err(error),
        }
    }
    Err(HubLocatorError::Invalid(
        "temporary publication namespace exhausted",
    ))
}

pub(super) fn publish(locator: &EndpointFile, bytes: &[u8]) -> Result<(), HubLocatorError> {
    let directory = open_directory(locator)?;
    let mut temporary = create_temporary(&directory)?;
    temporary.file.write_all(bytes)?;
    temporary.file.sync_all()?;
    let destination = name(locator.scope.file_name().as_bytes())?;
    // Hard-link publication is atomic and create-new, including on ordinary NFS
    // shared directories. Readers cannot see a partial file; no rename replaces
    // a stale record or follows an existing destination symlink.
    // SAFETY: pinned directory descriptor and both names remain live.
    if unsafe {
        libc::linkat(
            directory.as_raw_fd(),
            temporary.name.as_ptr(),
            directory.as_raw_fd(),
            destination.as_ptr(),
            0,
        )
    } != 0
    {
        return Err(std::io::Error::last_os_error().into());
    }
    drop(temporary);
    directory.sync_all()?;
    Ok(())
}
