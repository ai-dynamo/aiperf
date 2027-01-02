// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Descriptor-relative no-follow trajectory storage (writer/importer only).

use std::fs::File;
use std::io;
#[cfg(unix)]
use std::os::{
    fd::{AsRawFd, FromRawFd, IntoRawFd},
    unix::ffi::OsStrExt,
};
use std::path::Path;

#[doc(hidden)]
pub struct Directory(File);
impl Directory {
    #[cfg(unix)]
    pub fn open(path: &Path) -> io::Result<Self> {
        use std::os::unix::fs::OpenOptionsExt;
        if !path.is_absolute() {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        let root = std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC)
            .open("/")?;
        let mut directory = Self(root);
        for part in path.components() {
            match part {
                std::path::Component::RootDir => {}
                std::path::Component::Normal(name) => {
                    let name = std::ffi::CString::new(name.as_bytes())
                        .map_err(|_| io::ErrorKind::InvalidInput)?;
                    let fd = unsafe {
                        libc::openat(
                            directory.0.as_raw_fd(),
                            name.as_ptr(),
                            libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                        )
                    };
                    if fd < 0 {
                        return Err(io::Error::last_os_error());
                    }
                    // Successful openat yields a newly owned descriptor.
                    directory = Self(unsafe { File::from_raw_fd(fd) });
                }
                _ => return Err(io::ErrorKind::InvalidInput.into()),
            }
        }
        Ok(directory)
    }
    #[cfg(not(unix))]
    pub fn open(_: &Path) -> io::Result<Self> {
        Err(io::ErrorKind::Unsupported.into())
    }

    /// Wraps an already-held directory descriptor (the caller's retained
    /// custody), cloned so the caller's handle stays open. The no-follow
    /// properties were established when the caller opened the descriptor;
    /// its pathname is never reopened.
    #[cfg(unix)]
    pub fn at(directory: &File) -> io::Result<Self> {
        Ok(Self(directory.try_clone()?))
    }

    #[cfg(unix)]
    pub fn child(&self, name: &str, create: bool) -> io::Result<Self> {
        let name = component(name)?;
        if create && unsafe { libc::mkdirat(self.0.as_raw_fd(), name.as_ptr(), 0o700) } != 0 {
            return Err(io::Error::last_os_error());
        }
        let fd = unsafe {
            libc::openat(
                self.0.as_raw_fd(),
                name.as_ptr(),
                libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            )
        };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(Self(unsafe { File::from_raw_fd(fd) }))
    }
    #[cfg(not(unix))]
    pub fn child(&self, _: &str, _: bool) -> io::Result<Self> {
        Err(io::ErrorKind::Unsupported.into())
    }

    #[cfg(unix)]
    pub fn file(&self, name: &str, create: bool) -> io::Result<File> {
        let name = component(name)?;
        let flags = if create {
            libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL
        } else {
            libc::O_RDONLY
        };
        let fd = unsafe {
            libc::openat(
                self.0.as_raw_fd(),
                name.as_ptr(),
                flags | libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK,
                0o600,
            )
        };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        let file = unsafe { File::from_raw_fd(fd) };
        if !file.metadata()?.is_file() {
            return Err(io::ErrorKind::InvalidData.into());
        }
        Ok(file)
    }
    #[cfg(not(unix))]
    pub fn file(&self, _: &str, _: bool) -> io::Result<File> {
        Err(io::ErrorKind::Unsupported.into())
    }

    #[cfg(unix)]
    pub fn verify_file_entry(&self, name: &str, original: &File) -> io::Result<()> {
        same_inode(original, &self.file(name, false)?)
    }

    #[cfg(unix)]
    pub fn verify_child_entry(&self, name: &str, original: &Self) -> io::Result<()> {
        same_inode(&original.0, &self.child(name, false)?.0)
    }

    /// The held directory descriptor (for descriptor-relative readers that
    /// compose with other custody holders).
    #[cfg(unix)]
    pub fn as_file(&self) -> &File {
        &self.0
    }

    /// List this directory's entries as (name, is_file), read
    /// descriptor-relative beneath the held descriptor (fdopendir/readdir on
    /// a cloned descriptor — the directory's pathname is never resolved).
    /// Entry types other than a regular file read as `false` (never trusted
    /// as content).
    #[cfg(unix)]
    pub fn list(&self) -> io::Result<Vec<(String, bool)>> {
        let cloned = self.0.try_clone()?;
        let fd = cloned.into_raw_fd();
        // fdopendir takes ownership of the descriptor on success; on failure
        // it leaves the descriptor open, so close it explicitly.
        let entries = unsafe { libc::fdopendir(fd) };
        if entries.is_null() {
            let error = io::Error::last_os_error();
            unsafe { libc::close(fd) };
            return Err(error);
        }
        let mut out = Vec::new();
        loop {
            let entry = unsafe { libc::readdir(entries) };
            if entry.is_null() {
                break;
            }
            let entry = unsafe { &*entry };
            let name = unsafe { std::ffi::CStr::from_ptr(entry.d_name.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            if name == "." || name == ".." {
                continue;
            }
            out.push((name, entry.d_type == libc::DT_REG));
        }
        unsafe { libc::closedir(entries) };
        Ok(out)
    }

    pub fn sync(&self) -> io::Result<()> {
        self.0.sync_all()
    }
}
#[cfg(unix)]
fn same_inode(original: &File, named: &File) -> io::Result<()> {
    use std::os::unix::fs::MetadataExt as _;
    let original = original.metadata()?;
    let named = named.metadata()?;
    if original.dev() != named.dev() || original.ino() != named.ino() {
        return Err(io::ErrorKind::InvalidData.into());
    }
    Ok(())
}

#[cfg(unix)]
fn component(name: &str) -> io::Result<std::ffi::CString> {
    if name.is_empty() || name == "." || name == ".." || name.contains('/') {
        return Err(io::ErrorKind::InvalidInput.into());
    }
    std::ffi::CString::new(name).map_err(|_| io::ErrorKind::InvalidInput.into())
}
