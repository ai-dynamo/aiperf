// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Descriptor-anchored paths and atomic same-directory renames for the
//! no-follow custody of source staging and the persistent source cache.
//!
//! Custody pins every directory with an `O_DIRECTORY | O_NOFOLLOW`
//! descriptor, but directory listing, `tempdir_in` and Git child processes
//! take paths. Linux names the open descriptor itself through
//! `/proc/<pid>/fd/<fd>`, which stays bound to the pinned inode however its
//! ancestors are renamed.
//!
//! macOS has no procfs, so its anchored path is the descriptor's current
//! `F_GETPATH` name, re-opened component by component from `/` without
//! following symlinks and accepted only when it reaches the pinned inode
//! through trusted directories: each owned by root or this user and not
//! writable by group or others unless sticky. Under POSIX ownership and mode
//! permissions, absent additional ACL grants, no other non-root principal can
//! then rename or replace any component, so later path-only use reaches the
//! same directory. Access-control lists are not inspected: a Darwin ACL
//! `delete`/`delete_child` grant can let another principal rename entries
//! even under a sticky directory. Unlike the Linux binding, a rename by this
//! user or root between resolution and use is not excluded either; both
//! already control the custody tree. Other Unix hosts refuse.

use std::{ffi::CStr, fs::File, io, os::fd::AsRawFd, path::PathBuf};

/// A path through which path-only consumers reach exactly the pinned
/// `directory`, including child processes (the process ID, not `self`).
#[cfg(target_os = "linux")]
pub(super) fn anchored_path(directory: &File) -> io::Result<PathBuf> {
    Ok(PathBuf::from(format!(
        "/proc/{}/fd/{}",
        std::process::id(),
        directory.as_raw_fd()
    )))
}

/// A path through which path-only consumers reach the pinned `directory`:
/// its current name, re-opened through trusted, symlink-free directories to
/// the same inode.
#[cfg(target_os = "macos")]
pub(super) fn anchored_path(directory: &File) -> io::Result<PathBuf> {
    use std::os::unix::{ffi::OsStrExt, fs::MetadataExt};

    let mut buffer = [0 as libc::c_char; libc::PATH_MAX as usize];
    // SAFETY: F_GETPATH writes a NUL-terminated name of at most PATH_MAX
    // bytes into the live, PATH_MAX-sized buffer.
    if unsafe { libc::fcntl(directory.as_raw_fd(), libc::F_GETPATH, buffer.as_mut_ptr()) } < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: a successful F_GETPATH NUL-terminated the buffer.
    let name = unsafe { CStr::from_ptr(buffer.as_ptr()) };
    let path = PathBuf::from(std::ffi::OsStr::from_bytes(name.to_bytes()));
    let resolved = open_trusted(&path)?.metadata()?;
    let pinned = directory.metadata()?;
    if resolved.dev() != pinned.dev() || resolved.ino() != pinned.ino() {
        return Err(io::Error::other(
            "pinned directory no longer resolves through its current path",
        ));
    }
    Ok(path)
}

/// Opens the directory at absolute `path` one `O_NOFOLLOW` component at a
/// time from `/`, refusing any directory another principal could rename
/// entries in.
#[cfg(target_os = "macos")]
fn open_trusted(path: &std::path::Path) -> io::Result<File> {
    use std::os::{
        fd::FromRawFd,
        unix::{ffi::OsStrExt, fs::MetadataExt},
    };

    let open = |parent: libc::c_int, name: &CStr| {
        // SAFETY: a live directory descriptor (or AT_FDCWD) and a
        // NUL-terminated name; a successful descriptor is owned exactly once.
        let fd = unsafe {
            libc::openat(
                parent,
                name.as_ptr(),
                libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            )
        };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: openat returned this new descriptor.
        let directory = unsafe { File::from_raw_fd(fd) };
        let metadata = directory.metadata()?;
        // SAFETY: geteuid has no preconditions.
        if !is_trusted_directory(metadata.uid(), metadata.mode(), unsafe { libc::geteuid() }) {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "a pinned directory's ancestor is owned by another user or writable by group or others",
            ));
        }
        Ok(directory)
    };
    let mut directory = open(libc::AT_FDCWD, c"/")?;
    for component in path.components() {
        match component {
            std::path::Component::RootDir => {}
            std::path::Component::Normal(name) => {
                let name = std::ffi::CString::new(name.as_bytes())?;
                directory = open(directory.as_raw_fd(), &name)?;
            }
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "an anchored path must be absolute and normal",
                ));
            }
        }
    }
    Ok(directory)
}

/// Whether no principal but root and `euid` can rename entries in a
/// directory of this owner and mode: owned by one of them and not writable by
/// group or others, unless sticky (where only an entry's owner may rename it,
/// and every walked entry is itself checked).
///
/// This is the one predicate for "another principal cannot replace an entry
/// here". Staging-name writers in this crate (`write_new_lock`,
/// `source_tree::open_private_directory`) share it so a sticky directory such
/// as `/tmp` is not refused for a hazard the sticky bit already removes.
pub(super) fn is_trusted_directory(uid: u32, mode: u32, euid: u32) -> bool {
    (uid == 0 || uid == euid) && (mode & 0o022 == 0 || mode & 0o1000 != 0)
}

/// Hosts without procfs or `F_GETPATH` cannot anchor a path to a descriptor.
#[cfg(not(any(target_os = "linux", target_os = "macos")))]
pub(super) fn anchored_path(_directory: &File) -> io::Result<PathBuf> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "descriptor-anchored paths need Linux procfs or macOS F_GETPATH",
    ))
}

/// Atomically exchanges the entries `first` and `second` of the pinned
/// `directory`: both names exist at every instant, even across process death.
#[cfg(target_os = "linux")]
pub(super) fn exchange_at(directory: &File, first: &CStr, second: &CStr) -> io::Result<()> {
    let fd = directory.as_raw_fd();
    // SAFETY: both NUL-terminated single-component names are relative to the
    // same live pinned descriptor.
    let status = unsafe {
        libc::syscall(
            libc::SYS_renameat2,
            fd,
            first.as_ptr(),
            fd,
            second.as_ptr(),
            libc::RENAME_EXCHANGE,
        )
    };
    if status < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// Atomically exchanges the entries `first` and `second` of the pinned
/// `directory` (`RENAME_SWAP`): both names exist at every instant.
#[cfg(target_os = "macos")]
pub(super) fn exchange_at(directory: &File, first: &CStr, second: &CStr) -> io::Result<()> {
    let fd = directory.as_raw_fd();
    // SAFETY: both NUL-terminated single-component names are relative to the
    // same live pinned descriptor.
    let status =
        unsafe { libc::renameatx_np(fd, first.as_ptr(), fd, second.as_ptr(), libc::RENAME_SWAP) };
    if status < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// Hosts without an atomic-exchange rename refuse rather than emulate it.
#[cfg(not(any(target_os = "linux", target_os = "macos")))]
pub(super) fn exchange_at(_directory: &File, _first: &CStr, _second: &CStr) -> io::Result<()> {
    Err(io::Error::from_raw_os_error(libc::ENOSYS))
}

/// Renames `from` to `to` within the pinned `directory`, refusing with
/// [`io::ErrorKind::AlreadyExists`] rather than replacing an existing `to`.
#[cfg(target_os = "linux")]
pub(super) fn rename_noreplace_at(directory: &File, from: &CStr, to: &CStr) -> io::Result<()> {
    let fd = directory.as_raw_fd();
    // SAFETY: both NUL-terminated single-component names are relative to the
    // same live pinned descriptor.
    let status =
        unsafe { libc::renameat2(fd, from.as_ptr(), fd, to.as_ptr(), libc::RENAME_NOREPLACE) };
    if status < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// Renames `from` to `to` within the pinned `directory` (`RENAME_EXCL`),
/// refusing with [`io::ErrorKind::AlreadyExists`] rather than replacing `to`.
#[cfg(target_os = "macos")]
pub(super) fn rename_noreplace_at(directory: &File, from: &CStr, to: &CStr) -> io::Result<()> {
    let fd = directory.as_raw_fd();
    // SAFETY: both NUL-terminated single-component names are relative to the
    // same live pinned descriptor.
    let status =
        unsafe { libc::renameatx_np(fd, from.as_ptr(), fd, to.as_ptr(), libc::RENAME_EXCL) };
    if status < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// Hosts without a no-replace rename refuse rather than race a check.
#[cfg(not(any(target_os = "linux", target_os = "macos")))]
pub(super) fn rename_noreplace_at(_directory: &File, _from: &CStr, _to: &CStr) -> io::Result<()> {
    Err(io::Error::from_raw_os_error(libc::ENOSYS))
}

/// Whether a failed [`exchange_at`] means the filesystem or kernel lacks
/// atomic exchange, rather than an ordinary rename failure.
pub(super) fn is_unsupported_exchange(error: &io::Error) -> bool {
    #[cfg(target_os = "macos")]
    let unsupported = matches!(
        error.raw_os_error(),
        Some(libc::EINVAL | libc::ENOSYS | libc::ENOTSUP | libc::EOPNOTSUPP)
    );
    // Linux ENOTSUP and EOPNOTSUPP are one value.
    #[cfg(not(target_os = "macos"))]
    let unsupported = matches!(
        error.raw_os_error(),
        Some(libc::EINVAL | libc::ENOSYS | libc::EOPNOTSUPP)
    );
    unsupported
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        fs::OpenOptions,
        os::unix::fs::{OpenOptionsExt, PermissionsExt},
        path::Path,
    };

    fn private_tempdir() -> tempfile::TempDir {
        let directory = tempfile::tempdir().unwrap();
        std::fs::set_permissions(directory.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
        directory
    }

    fn pin(path: &Path) -> File {
        OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC)
            .open(path)
            .unwrap()
    }

    fn c(name: &str) -> std::ffi::CString {
        std::ffi::CString::new(name).unwrap()
    }

    #[test]
    fn anchored_path_reaches_the_pinned_directory() {
        let root = private_tempdir();
        let pinned = pin(root.path());
        let anchored = anchored_path(&pinned).unwrap();
        std::fs::write(anchored.join("written"), b"through the anchor").unwrap();
        assert_eq!(
            std::fs::read(root.path().join("written")).unwrap(),
            b"through the anchor"
        );
        let names = std::fs::read_dir(&anchored)
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect::<Vec<_>>();
        assert_eq!(names, ["written"]);
    }

    #[test]
    fn anchored_path_follows_the_pinned_inode_across_a_rename() {
        let root = private_tempdir();
        std::fs::create_dir(root.path().join("before")).unwrap();
        let pinned = pin(&root.path().join("before"));
        std::fs::rename(root.path().join("before"), root.path().join("after")).unwrap();
        // A same-named replacement at the old path is never the anchor's target.
        std::fs::create_dir(root.path().join("before")).unwrap();
        std::fs::write(anchored_path(&pinned).unwrap().join("value"), b"pinned").unwrap();
        assert_eq!(
            std::fs::read(root.path().join("after/value")).unwrap(),
            b"pinned"
        );
        assert!(!root.path().join("before/value").exists());
    }

    #[test]
    fn anchored_path_survives_the_replacement_of_an_ancestor() {
        let root = private_tempdir();
        std::fs::create_dir_all(root.path().join("ancestor/pinned")).unwrap();
        let pinned = pin(&root.path().join("ancestor/pinned"));
        std::fs::rename(root.path().join("ancestor"), root.path().join("moved")).unwrap();
        // The replacement at the old path is never the anchor's target.
        std::fs::create_dir_all(root.path().join("ancestor/pinned")).unwrap();
        std::fs::write(anchored_path(&pinned).unwrap().join("value"), b"pinned").unwrap();
        assert_eq!(
            std::fs::read(root.path().join("moved/pinned/value")).unwrap(),
            b"pinned"
        );
        assert!(!root.path().join("ancestor/pinned/value").exists());
    }

    #[test]
    fn only_root_or_owner_controlled_directories_are_trusted() {
        let euid = 501;
        for (uid, mode, is_trusted) in [
            (0, 0o755, true),
            (euid, 0o700, true),
            (0, 0o1777, true),
            (1234, 0o755, false),
            (1234, 0o1777, false),
            (0, 0o775, false),
            (euid, 0o757, false),
        ] {
            assert_eq!(
                is_trusted_directory(uid, mode, euid),
                is_trusted,
                "uid {uid} mode {mode:o}"
            );
        }
    }

    /// Without procfs, macOS re-resolves the anchored name, so an ancestor
    /// another principal could rename entries in is refused.
    #[cfg(target_os = "macos")]
    #[test]
    fn anchored_path_refuses_an_ancestor_other_principals_can_rename_in() {
        let root = private_tempdir();
        let shared = root.path().join("shared");
        std::fs::create_dir_all(shared.join("pinned")).unwrap();
        let pinned = pin(&shared.join("pinned"));
        std::fs::set_permissions(&shared, std::fs::Permissions::from_mode(0o770)).unwrap();
        assert_eq!(
            anchored_path(&pinned).unwrap_err().kind(),
            io::ErrorKind::PermissionDenied
        );
        std::fs::set_permissions(&shared, std::fs::Permissions::from_mode(0o1770)).unwrap();
        anchored_path(&pinned).unwrap();
    }

    #[test]
    fn exchange_swaps_both_entries_atomically() {
        let root = private_tempdir();
        std::fs::create_dir(root.path().join("live")).unwrap();
        std::fs::create_dir(root.path().join("stage")).unwrap();
        std::fs::write(root.path().join("live/value"), b"old").unwrap();
        std::fs::write(root.path().join("stage/value"), b"new").unwrap();
        exchange_at(&pin(root.path()), &c("stage"), &c("live")).unwrap();
        assert_eq!(
            std::fs::read(root.path().join("live/value")).unwrap(),
            b"new"
        );
        assert_eq!(
            std::fs::read(root.path().join("stage/value")).unwrap(),
            b"old"
        );
        let missing = exchange_at(&pin(root.path()), &c("absent"), &c("live")).unwrap_err();
        assert_eq!(missing.kind(), io::ErrorKind::NotFound);
        assert!(!is_unsupported_exchange(&missing));
    }

    #[test]
    fn noreplace_rename_publishes_once_and_never_replaces() {
        let root = private_tempdir();
        let pinned = pin(root.path());
        std::fs::create_dir(root.path().join("staged")).unwrap();
        std::fs::write(root.path().join("staged/value"), b"first").unwrap();
        rename_noreplace_at(&pinned, &c("staged"), &c("published")).unwrap();
        assert_eq!(
            std::fs::read(root.path().join("published/value")).unwrap(),
            b"first"
        );
        std::fs::create_dir(root.path().join("again")).unwrap();
        let refused = rename_noreplace_at(&pinned, &c("again"), &c("published")).unwrap_err();
        assert_eq!(refused.kind(), io::ErrorKind::AlreadyExists);
        assert_eq!(
            std::fs::read(root.path().join("published/value")).unwrap(),
            b"first"
        );
        assert!(root.path().join("again").is_dir());
    }

    #[test]
    fn unsupported_exchange_classification_is_errno_exact() {
        for code in [libc::EINVAL, libc::ENOSYS, libc::EOPNOTSUPP] {
            assert!(is_unsupported_exchange(&io::Error::from_raw_os_error(code)));
        }
        #[cfg(target_os = "macos")]
        assert!(is_unsupported_exchange(&io::Error::from_raw_os_error(
            libc::ENOTSUP
        )));
        for code in [libc::EACCES, libc::ENOENT, libc::EEXIST, libc::EXDEV] {
            assert!(!is_unsupported_exchange(&io::Error::from_raw_os_error(
                code
            )));
        }
    }
}
