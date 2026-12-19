// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Private atomic replacement of one artifact leaf: descriptor-relative on
//! Unix, with path-based staging on Windows and other non-Unix platforms.
//!
//! The record (`records`), accuracy (`export`), and Parquet artifact sinks of
//! `aiperf-results` publish through this primitive. Each sink names its own
//! temporary family, so `<prefix>.<pid>.<seq>.tmp` stays distinguishable in an
//! artifact directory.

#[cfg(unix)]
use std::fs::{File, OpenOptions};
#[cfg(unix)]
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;

/// Atomically replace a validated artifact leaf in `artifact_dir` without ever
/// writing through a symlink at the destination name.
///
/// The artifact directory itself may be a symlink, like every other sink's
/// root. After it opens, the check, temporary create, and `renameat` are all
/// relative to that descriptor, so the destination is never re-resolved. A
/// non-regular destination is refused; the temporary file is removed on
/// failure. `temporary_prefix` names the temporary as
/// `<prefix>.<pid>.<seq>.tmp`.
#[cfg(unix)]
pub fn publish(
    artifact_dir: &Path,
    filename: &str,
    temporary_prefix: &str,
    write: impl FnOnce(&mut std::fs::File) -> std::io::Result<()>,
) -> std::io::Result<()> {
    use std::ffi::CString;
    use std::os::fd::{AsRawFd, FromRawFd};
    use std::sync::atomic::{AtomicU64, Ordering};

    static SEQUENCE: AtomicU64 = AtomicU64::new(0);
    /// Bounded retries for a colliding temporary name.
    const TEMPORARY_ATTEMPTS: usize = 8;
    crate::model::report::export_config::export_artifact_path(artifact_dir, filename)
        .map_err(|error| std::io::Error::new(std::io::ErrorKind::InvalidInput, error))?;
    let destination = CString::new(filename)
        .map_err(|error| std::io::Error::new(std::io::ErrorKind::InvalidInput, error))?;

    let mut root_options = OpenOptions::new();
    root_options.read(true);
    root_options.custom_flags(libc::O_DIRECTORY | libc::O_CLOEXEC);
    let root = root_options.open(artifact_dir)?;

    ensure_regular_or_absent(&root, &destination, filename)?;

    let mut temporary = None;
    for _ in 0..TEMPORARY_ATTEMPTS {
        let name = CString::new(format!(
            "{temporary_prefix}.{}.{}.tmp",
            std::process::id(),
            SEQUENCE.fetch_add(1, Ordering::Relaxed)
        ))
        .map_err(|error| std::io::Error::new(std::io::ErrorKind::InvalidInput, error))?;
        // SAFETY: `name` is NUL-terminated and outlives the call.
        let fd = unsafe {
            libc::openat(
                root.as_raw_fd(),
                name.as_ptr(),
                libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                0o600 as libc::c_uint,
            )
        };
        if fd >= 0 {
            // SAFETY: openat returned a newly owned descriptor.
            temporary = Some((name, unsafe { File::from_raw_fd(fd) }));
            break;
        }
        let error = std::io::Error::last_os_error();
        if error.kind() != std::io::ErrorKind::AlreadyExists {
            return Err(error);
        }
    }
    let (temporary_name, mut temporary_file) = temporary.ok_or_else(temporary_exhausted)?;

    let published = (|| {
        write(&mut temporary_file)?;
        temporary_file.sync_all()?;
        drop(temporary_file);
        // SAFETY: both names are NUL-terminated and resolved relative to the
        // same directory descriptor.
        let renamed = unsafe {
            libc::renameat(
                root.as_raw_fd(),
                temporary_name.as_ptr(),
                root.as_raw_fd(),
                destination.as_ptr(),
            )
        };
        if renamed == 0 {
            Ok(())
        } else {
            Err(std::io::Error::last_os_error())
        }
    })();
    if let Err(error) = published {
        // SAFETY: `temporary_name` is NUL-terminated.
        unsafe { libc::unlinkat(root.as_raw_fd(), temporary_name.as_ptr(), 0) };
        return Err(error);
    }
    // The artifact is already published; directory durability is best effort, as
    // for every other local artifact sink.
    let _ = root.sync_all();
    Ok(())
}

/// Best-effort Windows atomic replacement with path-based staging.
/// The authored root may be a symlink/junction, but a non-regular
/// destination leaf is refused. The path-based check and temporary create have
/// a documented residual alias race; rename uses an opened root handle. The
/// temporary file is removed on failure. After rename, a directory-flush
/// failure is disclosed as degraded crash durability, not failed publication.
#[cfg(not(unix))]
pub fn publish(
    artifact_dir: &Path,
    filename: &str,
    temporary_prefix: &str,
    write: impl FnOnce(&mut std::fs::File) -> std::io::Result<()>,
) -> std::io::Result<()> {
    use std::os::windows::fs::OpenOptionsExt;
    use std::sync::atomic::{AtomicU64, Ordering};

    static SEQUENCE: AtomicU64 = AtomicU64::new(0);
    /// Bounded retries for a colliding temporary name.
    const TEMPORARY_ATTEMPTS: usize = 8;

    let destination =
        crate::model::report::export_config::export_artifact_path(artifact_dir, filename)
            .map_err(|error| std::io::Error::new(std::io::ErrorKind::InvalidInput, error))?;
    match std::fs::symlink_metadata(&destination) {
        Ok(metadata) if !metadata.file_type().is_file() => {
            return Err(non_regular_destination(filename));
        }
        Ok(_) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(error),
    }

    let mut temporary = None;
    for _ in 0..TEMPORARY_ATTEMPTS {
        let path = artifact_dir.join(format!(
            "{temporary_prefix}.{}.{}.tmp",
            std::process::id(),
            SEQUENCE.fetch_add(1, Ordering::Relaxed)
        ));
        // The NT rename that publishes through this handle requires DELETE
        // access on it; std's write-only default omits it, so request the
        // shared write-only/delete mask without unnecessary read-data access.
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .access_mode(crate::fsio::windows_nt::write_only_delete_file_access())
            .open(&path)
        {
            Ok(file) => {
                temporary = Some((path, file));
                break;
            }
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(error) => return Err(error),
        }
    }
    let (temporary_path, mut temporary_file) = temporary.ok_or_else(temporary_exhausted)?;

    let result = (|| {
        write(&mut temporary_file)?;
        temporary_file.sync_all()?;
        let parent =
            crate::fsio::windows_nt::open_directory_path_for_writes_following(artifact_dir)?;
        crate::fsio::windows_nt::rename_replace(
            &temporary_file,
            &parent,
            std::ffi::OsStr::new(filename),
        )?;
        drop(temporary_file);
        // The rename already published the complete, file-synced generation.
        // Unsupported/failed directory flushing weakens crash durability; it
        // cannot truthfully turn that committed replacement into a failure.
        disclose_directory_sync_degradation(parent.sync_all());
        Ok(())
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&temporary_path);
    }
    result
}

/// Remove an earlier run's regular artifact without following a destination link.
/// A missing directory/leaf is harmless; unsafe leaves are refused even when the
/// new run will not publish anything.
#[cfg(unix)]
pub fn discard_previous(artifact_dir: &Path, filename: &str) -> std::io::Result<()> {
    use std::ffi::CString;
    use std::os::fd::AsRawFd;

    crate::model::report::export_config::export_artifact_path(artifact_dir, filename)
        .map_err(|error| std::io::Error::new(std::io::ErrorKind::InvalidInput, error))?;
    let destination = CString::new(filename)
        .map_err(|error| std::io::Error::new(std::io::ErrorKind::InvalidInput, error))?;
    let root = match OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECTORY | libc::O_CLOEXEC)
        .open(artifact_dir)
    {
        Ok(root) => root,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error),
    };
    ensure_regular_or_absent(&root, &destination, filename)?;
    // SAFETY: the validated NUL-terminated leaf is resolved relative to the
    // opened directory. unlinkat removes the leaf itself, never a link target.
    if unsafe { libc::unlinkat(root.as_raw_fd(), destination.as_ptr(), 0) } != 0 {
        let error = std::io::Error::last_os_error();
        if error.kind() != std::io::ErrorKind::NotFound {
            return Err(error);
        }
    }
    let _ = root.sync_all();
    Ok(())
}

#[cfg(unix)]
fn ensure_regular_or_absent(
    root: &File,
    destination: &std::ffi::CString,
    filename: &str,
) -> std::io::Result<()> {
    use std::os::fd::AsRawFd;

    let mut existing = std::mem::MaybeUninit::<libc::stat>::uninit();
    // SAFETY: `destination` is NUL-terminated and `existing` is a valid out
    // pointer that fstatat fully initializes on success.
    let stat = unsafe {
        libc::fstatat(
            root.as_raw_fd(),
            destination.as_ptr(),
            existing.as_mut_ptr(),
            libc::AT_SYMLINK_NOFOLLOW,
        )
    };
    if stat == 0 {
        // SAFETY: fstatat returned success, so the buffer is initialized.
        let mode = unsafe { existing.assume_init() }.st_mode;
        if mode & libc::S_IFMT != libc::S_IFREG {
            return Err(non_regular_destination(filename));
        }
    } else {
        let error = std::io::Error::last_os_error();
        if error.kind() != std::io::ErrorKind::NotFound {
            return Err(error);
        }
    }
    Ok(())
}

/// Best-effort removal on platforms without directory-descriptor operations;
/// the same path re-resolution race as non-Unix publication remains.
#[cfg(not(unix))]
pub fn discard_previous(artifact_dir: &Path, filename: &str) -> std::io::Result<()> {
    let destination =
        crate::model::report::export_config::export_artifact_path(artifact_dir, filename)
            .map_err(|error| std::io::Error::new(std::io::ErrorKind::InvalidInput, error))?;
    match std::fs::symlink_metadata(&destination) {
        Ok(metadata) if !metadata.file_type().is_file() => {
            return Err(non_regular_destination(filename));
        }
        Ok(_) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error),
    }
    match std::fs::remove_file(destination) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error),
    }
}

#[cfg(any(windows, test))]
fn disclose_directory_sync_degradation(result: std::io::Result<()>) {
    if let Err(error) = result {
        tracing::warn!(
            %error,
            "Artifact replacement is published, but directory sync failed; crash durability is not established."
        );
    }
}

fn non_regular_destination(filename: &str) -> std::io::Error {
    std::io::Error::new(
        std::io::ErrorKind::InvalidInput,
        format!("refusing to replace non-regular {filename} in the artifact directory"),
    )
}

fn temporary_exhausted() -> std::io::Error {
    std::io::Error::other("could not allocate a unique artifact temporary file")
}

#[cfg(test)]
mod tests {
    #[test]
    fn committed_replacement_discloses_directory_sync_degradation_without_failing() {
        let ((), logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
            super::disclose_directory_sync_degradation(Err(std::io::Error::new(
                std::io::ErrorKind::Unsupported,
                "fixture directory sync is unsupported",
            )));
        });
        assert!(logs.contains("replacement is published"), "{logs}");
        assert!(
            logs.contains("crash durability is not established"),
            "{logs}"
        );
        assert!(
            logs.contains("fixture directory sync is unsupported"),
            "{logs}"
        );
    }

    #[cfg(windows)]
    #[test]
    fn restricted_write_only_acl_allows_artifact_publication() {
        use std::io::{Read as _, Write as _};
        use std::os::windows::fs::OpenOptionsExt as _;

        use aiperf_test_support::windows_acl::{
            TraverseOnlyImpersonation, assert_acl_only_user, grant_acl, set_acl,
        };

        // Restore even on assertion failure so tempfile can remove the fixture.
        struct RestoreAcl {
            directory: std::path::PathBuf,
            user: String,
        }
        impl Drop for RestoreAcl {
            fn drop(&mut self) {
                set_acl(&self.directory, &self.user, "F");
                for entry in std::fs::read_dir(&self.directory).unwrap() {
                    set_acl(&entry.unwrap().path(), &self.user, "F");
                }
            }
        }

        let identity = std::process::Command::new("whoami").output().unwrap();
        assert!(identity.status.success());
        let user = String::from_utf8(identity.stdout)
            .unwrap()
            .trim()
            .to_owned();
        assert!(!user.is_empty());
        let fixture = tempfile::tempdir().unwrap();
        let directory = fixture.path().join("artifacts");
        std::fs::create_dir(&directory).unwrap();
        let restore = RestoreAcl {
            directory: directory.clone(),
            user: user.clone(),
        };
        set_acl(&directory, &user, "WD,X,RA,DC,S");
        // New files can be written, synced, renamed and deleted, but not read.
        grant_acl(&directory, &user, "IO)(OI)(WD,AD,WA,RA,DE,S", false);
        assert_acl_only_user(&directory, &user);
        let impersonation = TraverseOnlyImpersonation::new().unwrap();
        let control = directory.join("read-access-control");
        // NT may grant a creator the requested creation-handle rights. Probe
        // the inherited DACL only after closing that handle and reopening.
        drop(
            std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .access_mode(crate::fsio::windows_nt::write_only_delete_file_access())
                .open(&control)
                .unwrap(),
        );
        assert_eq!(
            std::fs::OpenOptions::new()
                .write(true)
                .access_mode(crate::fsio::windows_nt::writable_file_access())
                .open(&control)
                .unwrap_err()
                .kind(),
            std::io::ErrorKind::PermissionDenied,
            "the inherited ACL must deny a read-data reopen"
        );
        let mut writer = std::fs::OpenOptions::new()
            .write(true)
            .access_mode(crate::fsio::windows_nt::write_only_delete_file_access())
            .open(&control)
            .expect("the same ACL must admit the writer-only reopen");
        writer.write_all(b"ACL probe").unwrap();
        writer.sync_all().unwrap();
        assert_eq!(
            writer.read(&mut [0_u8; 1]).unwrap_err().kind(),
            std::io::ErrorKind::PermissionDenied
        );
        drop(writer);
        std::fs::remove_file(&control).unwrap();
        for (filename, prefix) in [
            ("accuracy.csv", ".accuracy-artifact"),
            ("records.jsonl", ".record-artifact"),
        ] {
            for bytes in [b"first generation".as_slice(), b"replacement".as_slice()] {
                super::publish(&directory, filename, prefix, |file| {
                    file.write_all(bytes)?;
                    // Check the actual creation handle too: inherited ACLs do
                    // not prove which rights the publisher requested for it.
                    assert_eq!(
                        file.read(&mut [0_u8; 1]).unwrap_err().kind(),
                        std::io::ErrorKind::PermissionDenied,
                        "the production staging handle must not grant read-data access"
                    );
                    Ok(())
                })
                .unwrap();
            }
            assert_eq!(
                std::fs::read(directory.join(filename)).unwrap_err().kind(),
                std::io::ErrorKind::PermissionDenied
            );
        }
        drop(impersonation);
        drop(restore);
        for filename in ["accuracy.csv", "records.jsonl"] {
            assert_eq!(
                std::fs::read(directory.join(filename)).unwrap(),
                b"replacement"
            );
        }
        assert_eq!(std::fs::read_dir(&directory).unwrap().count(), 2);
    }

    #[cfg(windows)]
    #[test]
    fn authored_junction_root_replaces_regular_leaf_and_refuses_a_directory_leaf() {
        use std::io::Write as _;

        let root = tempfile::tempdir().unwrap();
        let target = root.path().join("target");
        let alias = root.path().join("authored-junction");
        std::fs::create_dir(&target).unwrap();
        let linked = std::process::Command::new("cmd")
            .args(["/C", "mklink", "/J"])
            .arg(&alias)
            .arg(&target)
            .output()
            .unwrap();
        assert!(
            linked.status.success(),
            "{}",
            String::from_utf8_lossy(&linked.stderr)
        );
        std::fs::write(target.join("records.jsonl"), b"old generation").unwrap();
        super::publish(&alias, "records.jsonl", ".record-artifact", |file| {
            file.write_all(b"new generation")
        })
        .unwrap();
        assert_eq!(
            std::fs::read(target.join("records.jsonl")).unwrap(),
            b"new generation"
        );
        std::fs::create_dir(target.join("directory-leaf")).unwrap();
        let error = super::publish(&alias, "directory-leaf", ".record-artifact", |_| {
            panic!("a directory leaf must be refused before invoking the writer")
        })
        .unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::InvalidInput);
        assert_eq!(std::fs::read_dir(&target).unwrap().count(), 2);
    }
}
