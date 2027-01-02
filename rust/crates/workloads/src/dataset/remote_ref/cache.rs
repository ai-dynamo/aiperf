// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! On-disk cache layout and crash-safe writers for remote dataset downloads.
//!
//! One exact version of one reference owns one directory:
//!
//! ```text
//! <root>/<scheme>/<sha256(canonical)[..32]>/<readable-version>-<sha256(version)[..16]>/
//! ```
//!
//! The readable prefix of the version directory is a debugging aid only; the
//! digest of the raw version keeps distinct versions from colliding after
//! sanitizing (`a:b` and `a/b` both become `a_b`).
//!
//! Every write goes through a uniquely named temporary in the same directory
//! and a rename, so a reader never observes a partially written file and a
//! failed write leaves nothing behind.

use std::io;
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

use super::RemoteRef;
use crate::dataset::error::{DatasetError, Result};

/// The environment variable naming the remote cache root.
pub const REMOTE_CACHE_DIR_ENV: &str = "AIPERF_DATASET_REMOTE_CACHE_DIR";

/// Longest readable prefix kept in a version directory name.
const VERSION_NAME_MAX_CHARS: usize = 48;

/// Root of the remote-dataset cache.
///
/// `AIPERF_DATASET_REMOTE_CACHE_DIR` when set and non-empty (a leading `~` is
/// expanded); otherwise `~/.cache/aiperf/remote`, the oracle's default.
pub fn remote_cache_root() -> PathBuf {
    if let Some(raw) = aiperf_core::env::read_raw_os(REMOTE_CACHE_DIR_ENV)
        .filter(|value| !value.is_empty())
        .and_then(|value| value.to_str().map(str::to_owned))
    {
        return aiperf_core::fsio::path::expand_home_tilde(&raw);
    }
    aiperf_core::fsio::path::expand_home_tilde("~")
        .join(".cache")
        .join("aiperf")
        .join("remote")
}

/// The cache root, proven trustworthy for this process.
///
/// The index's containment check proves a recorded path is inside the cache
/// directory; it does not prove the directory itself is trustworthy. When
/// `AIPERF_DATASET_REMOTE_CACHE_DIR` names a shared location (a PVC, `/tmp`, a
/// group-writable mount), a co-tenant can plant bytes, a matching index entry,
/// or a symlink in the deterministic entry directory. Refuse a root that is a
/// symlink, is not owned by the effective user, or is group- or world-writable.
///
/// A missing root is accepted: there is nothing to trust yet, and
/// [`prepare_cache_root`] creates it private before the first write.
pub fn verified_cache_root() -> Result<PathBuf> {
    let root = remote_cache_root();
    verify_cache_root(&root)?;
    Ok(root)
}

/// The cache root, proven trustworthy and created private when absent.
///
/// The root is re-checked after creation because another process can win the
/// create race; a directory this process did not create is only accepted when
/// it passes the same owner and permission check.
pub fn prepare_cache_root() -> Result<PathBuf> {
    let root = remote_cache_root();
    prepare_cache_root_at(&root)?;
    Ok(root)
}

/// Prove and prepare an explicitly selected cache root.
///
/// Resolver constructors accept an injected root for tests and embedders, so
/// they use this helper rather than the environment-reading wrapper above.
pub(crate) fn prepare_cache_root_at(root: &Path) -> Result<()> {
    verify_cache_root(root)?;
    if !root.exists() {
        create_private_dir_all(root).map_err(|error| {
            DatasetError::Validation(format!(
                "Cannot use the remote dataset cache at {}: {error}. Set \
                 {REMOTE_CACHE_DIR_ENV} to a writable location, then retry",
                root.display()
            ))
        })?;
    }
    verify_cache_root(root)
}

/// Refuse a cache root this process cannot trust.
///
/// The owner and group/world-writable checks are Unix-only; on other platforms
/// only the symlink and directory-shape checks apply.
pub(crate) fn verify_cache_root(root: &Path) -> Result<()> {
    let metadata = match std::fs::symlink_metadata(root) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(error) => {
            return Err(untrusted_cache_root(
                root,
                &format!("it cannot be inspected ({error})"),
            ));
        }
    };
    if metadata.file_type().is_symlink() {
        return Err(untrusted_cache_root(root, "it is a symbolic link"));
    }
    if !metadata.is_dir() {
        return Err(untrusted_cache_root(root, "it is not a directory"));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if metadata.mode() & 0o022 != 0 {
            return Err(untrusted_cache_root(root, "it is group- or world-writable"));
        }
        // SAFETY: `geteuid` takes no arguments and cannot fail.
        let effective_uid = unsafe { libc::geteuid() };
        if metadata.uid() != effective_uid {
            return Err(untrusted_cache_root(
                root,
                "it is not owned by the current user",
            ));
        }
    }
    Ok(())
}

fn untrusted_cache_root(root: &Path, reason: &str) -> DatasetError {
    DatasetError::Validation(format!(
        "Cannot use the remote dataset cache at {}: {reason}. The cache directory must be \
         private to the current user; set {REMOTE_CACHE_DIR_ENV} to a directory you own that is \
         not group- or world-writable",
        root.display()
    ))
}

/// Create `path` and its parents with owner-only permissions on Unix.
fn create_private_dir_all(path: &Path) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        std::fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(path)
    }
    #[cfg(not(unix))]
    {
        std::fs::create_dir_all(path)
    }
}

/// Directory holding the downloaded bytes of one exact version of `reference`.
///
/// Fails when the reference is unpinned: an entry is keyed by version, and an
/// unpinned reference has none. Also fails when the cache root is not
/// trustworthy (see [`verified_cache_root`]).
pub fn entry_dir(reference: &RemoteRef) -> Result<PathBuf> {
    let Some(version) = reference.resolved_version() else {
        return Err(DatasetError::Validation(format!(
            "{} has no resolved version; resolve it before materializing",
            reference.display()
        )));
    };
    Ok(verified_cache_root()?
        .join(reference.scheme().as_str())
        .join(digest(&reference.canonical(), 32))
        .join(version_dir_name(version)))
}

/// First `length` hex characters of the SHA-256 of `value`; stable cache-key material.
pub fn digest(value: &str, length: usize) -> String {
    let hex = sha256_hex(value.as_bytes());
    hex[..length.min(hex.len())].to_owned()
}

/// Filesystem-safe name for a version or ETag, including on Windows.
///
/// ETags carry quotes, slashes, and colons, none of which are safe in a path
/// component on every supported platform.
pub fn version_dir_name(version: &str) -> String {
    let readable: String = version
        .chars()
        .take(VERSION_NAME_MAX_CHARS)
        .map(|character| {
            if character.is_ascii_alphanumeric() || matches!(character, '.' | '_' | '-') {
                character
            } else {
                '_'
            }
        })
        .collect();
    format!("{readable}-{}", digest(version, 16))
}

/// Lowercase hex SHA-256 of `bytes`.
pub fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

/// The sha256 of a regular file on disk, read in 1 MiB blocks.
///
/// The shared no-follow open refuses a planted link or special file instead of
/// hashing its target or blocking on a FIFO.
#[cfg(any(test, feature = "test-util"))]
pub fn file_sha256(path: &Path) -> io::Result<String> {
    use std::io::Read;

    let mut file = aiperf_core::fsio::artifact_file::open_no_follow(path)?;
    let mut hasher = Sha256::new();
    let mut block = vec![0_u8; 1 << 20];
    loop {
        let read = file.read(&mut block)?;
        if read == 0 {
            break;
        }
        hasher.update(&block[..read]);
    }
    Ok(hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect())
}

/// Write `bytes` to `path` through a uniquely named temporary and a rename.
///
/// The temporary's bounded name (`<pid>-<ordinal>`, never reused in a process)
/// does not derive from the destination's name,
/// so a maximum-length destination component still has room for the staging
/// file. A failed write or rename removes the temporary, so a full disk or a
/// refused rename leaves no partial file behind.
pub fn write_atomically(path: &Path, bytes: &[u8]) -> io::Result<()> {
    use std::io::Write;

    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    // The create is exclusive, so a temporary another process already holds is
    // skipped rather than truncated or followed.
    let (name, mut file) =
        aiperf_core::fsio::staging_name::create_staged("aiperf-cache", |name| {
            std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(path.with_file_name(name))
        })?;
    let temporary = path.with_file_name(name);
    if let Err(error) = file.write_all(bytes) {
        drop(file);
        let _ = std::fs::remove_file(&temporary);
        return Err(error);
    }
    drop(file);
    if let Err(error) = std::fs::rename(&temporary, path) {
        let _ = std::fs::remove_file(&temporary);
        return Err(error);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_version_name_is_filesystem_safe_and_collision_resistant() {
        let colon = version_dir_name("a:b");
        let slash = version_dir_name("a/b");
        assert_ne!(colon, slash);
        assert!(!colon.contains(':'));
        assert!(!slash.contains('/'));
    }

    #[test]
    fn a_long_version_keeps_a_bounded_readable_prefix() {
        let name = version_dir_name(&"x".repeat(200));
        let (readable, digest) = name.rsplit_once('-').expect("name carries a digest");
        assert_eq!(readable.len(), VERSION_NAME_MAX_CHARS);
        assert_eq!(digest.len(), 16);
    }

    #[test]
    fn the_digest_is_the_sha256_prefix() {
        assert_eq!(
            digest("abc", 8),
            "ba7816bf",
            "sha256(\"abc\") is ba7816bf8f01cfea..."
        );
    }

    #[test]
    fn an_entry_directory_is_keyed_by_canonical_identity_and_version() {
        let reference = RemoteRef::new("https://example.test/data.jsonl")
            .unwrap()
            .with_version("etag:abc");
        let entry = entry_dir(&reference).expect("pinned reference has an entry");
        let root = remote_cache_root();
        assert!(entry.starts_with(&root), "{}", entry.display());
        assert!(entry.parent().unwrap().parent().unwrap().ends_with("https"));
    }

    #[test]
    fn an_unpinned_reference_has_no_entry() {
        let reference = RemoteRef::new("https://example.test/data.jsonl").unwrap();
        assert!(entry_dir(&reference).is_err());
    }

    #[test]
    fn an_atomic_write_leaves_only_the_destination() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("nested").join("data.jsonl");
        write_atomically(&path, b"payload").unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"payload");
        let names: Vec<String> = std::fs::read_dir(path.parent().unwrap())
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(names, ["data.jsonl"]);
    }

    #[test]
    fn concurrent_atomic_writes_leave_only_their_destinations() {
        let directory = tempfile::tempdir().unwrap();
        std::thread::scope(|scope| {
            for worker in 0..8 {
                let directory = directory.path();
                scope.spawn(move || {
                    for round in 0..8 {
                        write_atomically(
                            &directory.join(format!("data-{worker}-{round}")),
                            format!("{worker}-{round}").as_bytes(),
                        )
                        .unwrap();
                    }
                });
            }
        });
        let names: Vec<String> = std::fs::read_dir(directory.path())
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(names.len(), 64, "{names:?}");
        assert!(names.iter().all(|name| name.starts_with("data-")));
    }

    #[test]
    fn a_refused_rename_removes_only_the_temporary() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("data.jsonl");
        std::fs::create_dir_all(path.join("occupied")).unwrap();
        assert!(write_atomically(&path, b"payload").is_err());
        let names: Vec<String> = std::fs::read_dir(directory.path())
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(names, ["data.jsonl"]);
    }

    #[test]
    fn a_staged_name_held_by_another_writer_is_skipped_not_truncated() {
        use aiperf_core::fsio::staging_name::{force_ordinals_from, staging_name};
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("data.jsonl");
        let pid = std::process::id();
        for ordinal in 40..43 {
            std::fs::write(
                directory
                    .path()
                    .join(staging_name("aiperf-cache", pid, ordinal)),
                b"foreign",
            )
            .unwrap();
        }
        let forced = force_ordinals_from(40);
        write_atomically(&path, b"payload").unwrap();
        assert_eq!(forced.next_ordinal(), 44, "three held names, one free");
        drop(forced);
        assert_eq!(std::fs::read(&path).unwrap(), b"payload");
        for ordinal in 40..43 {
            assert_eq!(
                std::fs::read(
                    directory
                        .path()
                        .join(staging_name("aiperf-cache", pid, ordinal))
                )
                .unwrap(),
                b"foreign"
            );
        }
    }

    #[test]
    fn exhausted_staged_names_fail_closed_without_writing() {
        use aiperf_core::fsio::staging_name::{
            MAX_STAGING_ATTEMPTS, force_ordinals_from, staging_name,
        };
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("data.jsonl");
        let pid = std::process::id();
        for ordinal in 0..u64::from(MAX_STAGING_ATTEMPTS) {
            std::fs::write(
                directory
                    .path()
                    .join(staging_name("aiperf-cache", pid, ordinal)),
                b"foreign",
            )
            .unwrap();
        }
        let forced = force_ordinals_from(0);
        let error = write_atomically(&path, b"never").unwrap_err();
        assert_eq!(forced.next_ordinal(), u64::from(MAX_STAGING_ATTEMPTS));
        drop(forced);
        assert_eq!(error.kind(), io::ErrorKind::AlreadyExists);
        assert!(!path.exists());
    }

    #[cfg(unix)]
    #[test]
    fn an_atomic_write_accepts_a_maximum_length_file_name() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("n".repeat(255));
        write_atomically(&path, b"payload").unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"payload");
        let names: Vec<String> = std::fs::read_dir(directory.path())
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(names, ["n".repeat(255)]);
    }

    #[test]
    fn the_file_digest_matches_the_in_memory_digest() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("data");
        std::fs::write(&path, b"payload").unwrap();
        assert_eq!(file_sha256(&path).unwrap(), sha256_hex(b"payload"));
    }

    #[test]
    fn a_missing_cache_root_has_nothing_to_refuse() {
        let directory = tempfile::tempdir().unwrap();
        let missing = directory.path().join("not-created");
        verify_cache_root(&missing).expect("an absent root is accepted");
    }

    #[test]
    fn a_private_cache_root_is_accepted() {
        let directory = tempfile::tempdir().unwrap();
        verify_cache_root(directory.path()).expect("a private root is accepted");
    }

    #[cfg(unix)]
    #[test]
    fn a_world_writable_cache_root_is_refused() {
        use std::os::unix::fs::PermissionsExt;

        let directory = tempfile::tempdir().unwrap();
        std::fs::set_permissions(directory.path(), std::fs::Permissions::from_mode(0o777)).unwrap();
        let error = verify_cache_root(directory.path()).unwrap_err().to_string();
        assert!(error.contains("group- or world-writable"), "{error}");
        assert!(error.contains("AIPERF_DATASET_REMOTE_CACHE_DIR"), "{error}");
    }

    #[cfg(unix)]
    #[test]
    fn a_group_writable_cache_root_is_refused() {
        use std::os::unix::fs::PermissionsExt;

        let directory = tempfile::tempdir().unwrap();
        std::fs::set_permissions(directory.path(), std::fs::Permissions::from_mode(0o770)).unwrap();
        let error = verify_cache_root(directory.path()).unwrap_err().to_string();
        assert!(error.contains("group- or world-writable"), "{error}");
    }

    #[cfg(unix)]
    #[test]
    fn a_symlinked_cache_root_is_refused() {
        let directory = tempfile::tempdir().unwrap();
        let real = directory.path().join("real");
        std::fs::create_dir(&real).unwrap();
        let link = directory.path().join("link");
        std::os::unix::fs::symlink(&real, &link).unwrap();
        let error = verify_cache_root(&link).unwrap_err().to_string();
        assert!(error.contains("symbolic link"), "{error}");
    }

    #[cfg(unix)]
    #[test]
    fn a_symlinked_cache_file_fails_verification() {
        let directory = tempfile::tempdir().unwrap();
        let target = directory.path().join("target");
        std::fs::write(&target, b"payload").unwrap();
        let link = directory.path().join("link");
        std::os::unix::fs::symlink(&target, &link).unwrap();
        assert!(
            file_sha256(&link).is_err(),
            "a symlinked cache file must not verify"
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_created_cache_root_is_private() {
        use std::os::unix::fs::MetadataExt;

        let directory = tempfile::tempdir().unwrap();
        let root = directory.path().join("nested").join("cache");
        create_private_dir_all(&root).unwrap();
        let metadata = std::fs::symlink_metadata(&root).unwrap();
        assert_eq!(metadata.mode() & 0o077, 0, "root must be owner-only");
        verify_cache_root(&root).expect("the created root is trustworthy");
    }
}
