// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Sorted directory names from an owned held descriptor, never a reopened pathname.

use std::{
    ffi::{CStr, OsString},
    fs::File,
    io,
    os::{
        fd::{AsRawFd, FromRawFd, IntoRawFd},
        unix::ffi::{OsStrExt, OsStringExt},
    },
};

/// Enumerates the same held inode through a fresh description without changing its offset.
pub fn names(directory: &File) -> io::Result<Vec<OsString>> {
    DirectoryStream::open(open_dir_snapshot(directory.as_raw_fd())?)?.read_entries()
}

struct DirectoryStream(*mut libc::DIR);

impl DirectoryStream {
    fn open(directory: File) -> io::Result<Self> {
        let descriptor = directory.into_raw_fd();
        // SAFETY: `descriptor` is a valid owned directory descriptor. On success,
        // `fdopendir` takes ownership and `DirectoryStream::drop` closes it.
        let stream = unsafe { libc::fdopendir(descriptor) };
        if stream.is_null() {
            let error = io::Error::last_os_error();
            // SAFETY: `fdopendir` did not take ownership on failure, so rebuilding
            // the `File` transfers the still-owned descriptor back to RAII cleanup.
            drop(unsafe { File::from_raw_fd(descriptor) });
            return Err(error);
        }
        Ok(Self(stream))
    }

    /// Enumerates every entry, sorted by name for deterministic capture order.
    fn read_entries(&mut self) -> io::Result<Vec<OsString>> {
        let mut entries = Vec::new();
        loop {
            set_errno(0);
            // SAFETY: `self.0` remains a live `DIR*` owned by this stream, and the
            // returned pointer is consumed before the next `readdir` call.
            let entry = unsafe { libc::readdir(self.0) };
            if entry.is_null() {
                let error = current_errno();
                if error == 0 {
                    break;
                }
                return Err(io::Error::from_raw_os_error(error));
            }
            // SAFETY: POSIX guarantees that `d_name` is NUL-terminated for the
            // lifetime of the current directory entry.
            let name = unsafe { CStr::from_ptr((*entry).d_name.as_ptr()) }.to_bytes();
            if name == b"." || name == b".." {
                continue;
            }
            entries.push(OsString::from_vec(name.to_vec()));
        }
        entries.sort_by(|left, right| left.as_bytes().cmp(right.as_bytes()));
        Ok(entries)
    }
}

impl Drop for DirectoryStream {
    fn drop(&mut self) {
        // SAFETY: this stream uniquely owns the live `DIR*` returned by fdopendir.
        let _ = unsafe { libc::closedir(self.0) };
    }
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn errno_pointer() -> *mut libc::c_int {
    // SAFETY: libc exposes the calling thread's errno location on these targets.
    unsafe { libc::__errno_location() }
}

#[cfg(any(
    target_os = "macos",
    target_os = "ios",
    target_os = "freebsd",
    target_os = "dragonfly",
    target_os = "openbsd",
    target_os = "netbsd"
))]
fn errno_pointer() -> *mut libc::c_int {
    // SAFETY: libc exposes the calling thread's errno location on these targets.
    unsafe { libc::__error() }
}

fn set_errno(value: libc::c_int) {
    // SAFETY: `errno_pointer` returns this thread's writable errno cell.
    unsafe { *errno_pointer() = value };
}

fn current_errno() -> libc::c_int {
    // SAFETY: `errno_pointer` returns this thread's readable errno cell.
    unsafe { *errno_pointer() }
}

fn open_dir_snapshot(dir: std::os::fd::RawFd) -> io::Result<File> {
    let dot = c".";
    // SAFETY: `dir` is a live directory descriptor owned by the caller for this
    // call, and a nonnegative result is a fresh descriptor moved once.
    let raw = unsafe {
        libc::openat(
            dir,
            dot.as_ptr(),
            libc::O_RDONLY | libc::O_DIRECTORY | libc::O_CLOEXEC,
        )
    };
    if raw < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: a nonnegative `openat` result is a fresh descriptor moved once.
    Ok(unsafe { File::from_raw_fd(raw) })
}
