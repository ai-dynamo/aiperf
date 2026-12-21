// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Beneath-root file resolution for public egress reads.
//!
//! Two disciplines, chosen by layout:
//!
//! - [`read_strict`] refuses every symlink component, intermediate or leaf, by
//!   walking beneath a caller-pinned root with per-component `O_NOFOLLOW`
//!   opens (on Unix; a metadata-checked walk elsewhere). Public generations
//!   and the results store contain no legitimate symlinks, so any link is a
//!   swap trial and fails closed.
//! - [`read_projected`] exists only for a Kubernetes projected token: it pins
//!   the projection root, then follows only relative internal links (the
//!   `..data` rotation pair) that stay beneath it, bounded in hops, before the
//!   same strict leaf open. Absolute targets, `..` escapes and non-regular
//!   leaves are refused.

use std::fs::{self, File};
use std::io::{self, Read, Seek, Write};

use aiperf_eval::model::report::generation::PublicBlob;
use sha2::{Digest, Sha256};
use std::path::{Component, Path, PathBuf};

/// Maximum internal-link hops accepted beneath a projected token root.
const MAX_PROJECTION_HOPS: u32 = 8;

fn invalid_input() -> io::Error {
    io::ErrorKind::InvalidInput.into()
}

fn invalid_data() -> io::Error {
    io::ErrorKind::InvalidData.into()
}

/// Route segments are validated by callers; an interior-NUL, separator or
/// dot component here is a programming error surfaced as refusal.
fn checked_components(components: &[&str]) -> io::Result<()> {
    if components.is_empty()
        || components.iter().any(|component| {
            component.is_empty()
                || matches!(*component, "." | "..")
                || component.contains(['/', '\0'])
        })
    {
        return Err(invalid_input());
    }
    Ok(())
}

/// Pins a strict-read root: absolute, and neither the root nor any ancestor
/// may be a symlink. A linked root would silently redirect the beneath-root
/// walk to an external tree, so it refuses instead of following.
#[cfg(not(unix))]
fn pin_root(root: &Path) -> io::Result<PathBuf> {
    let absolute = std::path::absolute(root)?;
    for ancestor in absolute.ancestors() {
        if fs::symlink_metadata(ancestor)?.file_type().is_symlink() {
            return Err(invalid_data());
        }
    }
    Ok(absolute)
}

#[cfg(unix)]
fn open_at(directory: &File, name: &str, flags: i32) -> io::Result<File> {
    use std::os::unix::io::{AsRawFd, FromRawFd};
    let name = std::ffi::CString::new(name).map_err(|_| invalid_input())?;
    // SAFETY: `directory` is a live owned descriptor and `name` is
    // NUL-terminated; the returned descriptor is immediately owned by File.
    let fd = unsafe { libc::openat(directory.as_raw_fd(), name.as_ptr(), flags) };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `fd` is a freshly returned, uniquely owned descriptor.
    Ok(unsafe { File::from_raw_fd(fd) })
}

/// Opens the leaf `root/components...` with no symlink component followed.
/// The root is pinned first: it and every ancestor must be real directories
/// (a linked root would redirect the walk to an external tree). Intermediate
/// components must be directories; the leaf must be a regular file (verified
/// by fstat on the opened descriptor, closing any check/open race).
#[cfg(unix)]
pub(crate) fn open_strict(root: &Path, components: &[&str]) -> io::Result<File> {
    use std::os::unix::io::FromRawFd as _;
    checked_components(components)?;
    let root = std::path::absolute(root)?;
    // Start at the filesystem root and pin every ancestor by descriptor. A
    // metadata check followed by an absolute open can follow a swapped ancestor.
    let root_name = std::ffi::CString::new("/").map_err(|_| invalid_input())?;
    // SAFETY: `root_name` is NUL-terminated and the descriptor is owned below.
    let root_fd = unsafe {
        libc::open(
            root_name.as_ptr(),
            libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
        )
    };
    if root_fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `root_fd` is a freshly returned, uniquely owned descriptor.
    let mut directory = unsafe { File::from_raw_fd(root_fd) };
    for component in root.components() {
        match component {
            Component::RootDir | Component::CurDir => {}
            Component::Normal(name) => {
                directory = open_at(
                    &directory,
                    name.to_str().ok_or_else(invalid_input)?,
                    libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                )?;
            }
            _ => return Err(invalid_input()),
        }
    }
    let Some((leaf, parents)) = components.split_last() else {
        return Err(invalid_input());
    };
    let flags = libc::O_RDONLY | libc::O_CLOEXEC | libc::O_NOFOLLOW | libc::O_NONBLOCK;
    for component in parents {
        directory = open_at(&directory, component, flags | libc::O_DIRECTORY)?;
    }
    let leaf = open_at(&directory, leaf, flags)?;
    if !leaf.metadata()?.is_file() {
        return Err(invalid_data());
    }
    Ok(leaf)
}

/// Portable weaker form for non-Unix builds: pinned root, metadata-checked
/// walk, then a plain open. Production results-service/controller paths are
/// Linux.
#[cfg(not(unix))]
pub(crate) fn open_strict(root: &Path, components: &[&str]) -> io::Result<File> {
    checked_components(components)?;
    let root = pin_root(root)?;
    let mut path = root;
    for component in components {
        path.push(component);
        let metadata = fs::symlink_metadata(&path)?;
        if metadata.file_type().is_symlink() {
            return Err(invalid_data());
        }
    }
    if !fs::symlink_metadata(&path)?.is_file() {
        return Err(invalid_data());
    }
    File::open(path)
}

/// Bounded strict read of `root/components...`; never follows a symlink.
pub(crate) fn read_strict(root: &Path, components: &[&str], limit: u64) -> io::Result<Vec<u8>> {
    let file = open_strict(root, components)?;
    let mut bytes = Vec::new();
    file.take(limit + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > limit {
        return Err(invalid_data());
    }
    Ok(bytes)
}

/// Verify an exact member through its regular descriptor, leaving it rewound.
pub(crate) fn verify_file(file: &mut File, expected: &PublicBlob) -> io::Result<bool> {
    let metadata = file.metadata()?;
    if !metadata.is_file() || metadata.len() > expected.bytes {
        return Err(invalid_data());
    }
    if metadata.len() != expected.bytes {
        return Ok(false);
    }
    file.rewind()?;
    let mut hash = Sha256::new();
    let mut remaining = expected.bytes;
    let mut buffer = [0; 64 * 1024];
    while remaining != 0 {
        let limit = remaining.min(buffer.len() as u64) as usize;
        let count = file.read(&mut buffer[..limit])?;
        if count == 0 {
            return Ok(false);
        }
        hash.update(&buffer[..count]);
        remaining -= count as u64;
    }
    if file.read(&mut buffer[..1])? != 0 {
        return Err(invalid_data());
    }
    file.rewind()?;
    Ok(format!("{:x}", hash.finalize()) == expected.sha256)
}

/// Copies exactly the admitted bytes into an anonymous private snapshot. The
/// returned descriptor is rewound and cannot change through the source pathname.
pub(crate) fn snapshot_file(mut input: File, expected: &PublicBlob) -> io::Result<File> {
    let metadata = input.metadata()?;
    if !metadata.is_file() || metadata.len() != expected.bytes {
        return Err(invalid_data());
    }
    input.rewind()?;
    let mut output = tempfile::tempfile()?;
    let mut hash = Sha256::new();
    let mut remaining = expected.bytes;
    let mut buffer = [0; 64 * 1024];
    while remaining != 0 {
        let limit = remaining.min(buffer.len() as u64) as usize;
        let count = input.read(&mut buffer[..limit])?;
        if count == 0 {
            return Err(invalid_data());
        }
        output.write_all(&buffer[..count])?;
        hash.update(&buffer[..count]);
        remaining -= count as u64;
    }
    if input.read(&mut buffer[..1])? != 0 || format!("{:x}", hash.finalize()) != expected.sha256 {
        return Err(invalid_data());
    }
    output.rewind()?;
    Ok(output)
}

/// Resolves `relative` beneath a pinned root, following only relative links
/// whose targets remain beneath it (Kubernetes' `..data` rotation pair) with
/// a bounded hop count. Every other escape refuses.
fn resolve_beneath(root: &Path, relative: &Path) -> io::Result<PathBuf> {
    let root = root.canonicalize()?;
    if !root.is_dir() {
        return Err(invalid_data());
    }
    let mut pending: Vec<std::ffi::OsString> = relative
        .components()
        .map(|component| match component {
            Component::Normal(part) => Ok(part.to_owned()),
            _ => Err(invalid_input()),
        })
        .collect::<Result<_, _>>()?;
    if pending.is_empty() {
        return Err(invalid_input());
    }
    let mut current = root.clone();
    let mut hops = 0_u32;
    let mut index = 0_usize;
    while index < pending.len() {
        let candidate = current.join(&pending[index]);
        let metadata = fs::symlink_metadata(&candidate)?;
        if metadata.file_type().is_symlink() {
            hops += 1;
            if hops > MAX_PROJECTION_HOPS {
                return Err(invalid_data());
            }
            let target = fs::read_link(&candidate)?;
            if target.is_absolute() {
                return Err(invalid_data());
            }
            let mut parts = Vec::new();
            for component in target.components() {
                match component {
                    Component::Normal(part) => parts.push(part.to_owned()),
                    Component::CurDir => {}
                    Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                        return Err(invalid_data());
                    }
                }
            }
            pending.splice(index..=index, parts);
            continue;
        }
        current = candidate;
        index += 1;
    }
    if !current.starts_with(&root) {
        return Err(invalid_data());
    }
    Ok(current)
}

/// Bounded read of a Kubernetes projected file (`root/file_name`), accepting
/// only the projection's internal `..data` links beneath the pinned root.
pub(crate) fn read_projected(root: &Path, file_name: &str, limit: u64) -> io::Result<Vec<u8>> {
    if file_name.is_empty() || file_name.contains(['/', '\0']) || matches!(file_name, "." | "..") {
        return Err(invalid_input());
    }
    let root = root.canonicalize()?;
    let resolved = resolve_beneath(&root, Path::new(file_name))?;
    let relative = resolved.strip_prefix(&root).map_err(|_| invalid_data())?;
    let components = relative
        .components()
        .map(|component| match component {
            Component::Normal(part) => part.to_str().ok_or_else(invalid_input),
            _ => Err(invalid_input()),
        })
        .collect::<Result<Vec<_>, _>>()?;
    let file = open_strict(&root, &components)?;
    let mut bytes = Vec::new();
    file.take(limit + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > limit {
        return Err(invalid_data());
    }
    Ok(bytes)
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[test]
    fn strict_reads_refuse_every_symlink_component() {
        let root = tempfile::tempdir().unwrap();
        let root = root.path().canonicalize().unwrap();
        fs::create_dir_all(root.join("generations")).unwrap();
        fs::write(root.join("generations/0.json"), b"manifest").unwrap();
        assert_eq!(
            read_strict(&root, &["generations", "0.json"], 1024).unwrap(),
            b"manifest"
        );
        let outside = tempfile::tempdir().unwrap();
        fs::write(outside.path().join("escape"), b"secret").unwrap();
        // Leaf link: refused.
        std::os::unix::fs::symlink(
            outside.path().join("escape"),
            root.join("generations/1.json"),
        )
        .unwrap();
        assert!(read_strict(&root, &["generations", "1.json"], 1024).is_err());
        // Intermediate directory link: refused.
        std::os::unix::fs::symlink(outside.path(), root.join("blobs")).unwrap();
        assert!(read_strict(&root, &["blobs", "escape"], 1024).is_err());
        // Dot and separator components are refused before any filesystem walk.
        assert!(read_strict(&root, &["..", "etc"], 1024).is_err());
        assert!(read_strict(&root, &["generations/0.json"], 1024).is_err());
        assert!(read_strict(&root, &[], 1024).is_err());
    }

    #[test]
    fn projected_reads_follow_only_confined_internal_links() {
        let root = tempfile::tempdir().unwrap();
        let root = root.path().canonicalize().unwrap();
        // Kubernetes layout: token -> ..data/token, ..data -> ..timestamp/.
        fs::create_dir_all(root.join("..2026_10_19")).unwrap();
        fs::write(root.join("..2026_10_19/token"), b"header.payload.signature").unwrap();
        std::os::unix::fs::symlink("..2026_10_19", root.join("..data")).unwrap();
        std::os::unix::fs::symlink("..data/token", root.join("token")).unwrap();
        assert_eq!(
            read_projected(&root, "token", 1024).unwrap(),
            b"header.payload.signature"
        );
        // Rotation swaps the link target; resolution follows it.
        fs::create_dir_all(root.join("..2026_10_20")).unwrap();
        fs::write(
            root.join("..2026_10_20/token"),
            b"rotated.payload.signature",
        )
        .unwrap();
        fs::remove_file(root.join("..data")).unwrap();
        std::os::unix::fs::symlink("..2026_10_20", root.join("..data")).unwrap();
        assert_eq!(
            read_projected(&root, "token", 1024).unwrap(),
            b"rotated.payload.signature"
        );
        // Absolute and parent escapes refuse.
        fs::remove_file(root.join("token")).unwrap();
        std::os::unix::fs::symlink("/etc/hostname", root.join("token")).unwrap();
        assert!(read_projected(&root, "token", 1024).is_err());
        std::fs::remove_file(root.join("token")).unwrap();
        std::os::unix::fs::symlink("../outside", root.join("token")).unwrap();
        assert!(read_projected(&root, "token", 1024).is_err());
        // A non-regular leaf refuses.
        std::fs::remove_file(root.join("token")).unwrap();
        std::os::unix::fs::symlink("..data", root.join("token")).unwrap();
        assert!(read_projected(&root, "token", 1024).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn projected_reads_refuse_fifo_leaves_without_blocking() {
        use std::os::unix::{ffi::OsStrExt as _, fs::FileTypeExt as _};
        let root = tempfile::tempdir().unwrap();
        let root = root.path().canonicalize().unwrap();
        let fifo = root.join("token");
        let path = std::ffi::CString::new(fifo.as_os_str().as_bytes()).unwrap();
        // SAFETY: path is a fresh NUL-terminated CString beneath a tempdir.
        assert_eq!(unsafe { libc::mkfifo(path.as_ptr(), 0o600) }, 0);
        assert!(fs::symlink_metadata(&fifo).unwrap().file_type().is_fifo());
        assert!(read_projected(&root, "token", 1024).is_err());
    }
}
