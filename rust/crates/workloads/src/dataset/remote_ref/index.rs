// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Index of materialized remote sources, so later stages resolve paths with no
//! network access.
//!
//! The index is a small JSON document per (reference, version) pair. It records
//! the credential-free canonical identity, the pinned version, the local path,
//! and the digest and size of every downloaded file. Offline mode and a warm
//! cache both read it; a missing, truncated, or superseded entry is a miss, so
//! the caller re-materializes instead of failing every later run.

use std::path::{Path, PathBuf};

use super::RemoteRef;
use super::cache::{digest, verified_cache_root, write_atomically};
use crate::dataset::error::{DatasetError, Result};

/// One downloaded file and its digest.
#[derive(Clone, Debug, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
pub struct RemoteFile {
    /// Path relative to the repo/bucket root, or the URL file name.
    pub path: String,
    /// Lowercase hex sha256 of the downloaded bytes.
    pub sha256: String,
    /// Downloaded size in bytes.
    pub size_bytes: u64,
}

/// A materialized source: a probe's pinned version plus the bytes on disk.
#[derive(Clone, Debug, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
pub struct IndexEntry {
    /// Credential-free canonical identity of the reference.
    pub canonical: String,
    /// Exact version the entry holds.
    pub resolved_version: String,
    /// Local file or directory holding the data.
    pub local_path: PathBuf,
    /// Every downloaded data file with its digest.
    pub files: Vec<RemoteFile>,
    /// sha256 of the manifest bytes accepted when the entry was written.
    #[serde(default)]
    pub manifest_sha256: Option<String>,
}

impl IndexEntry {
    /// Whether every recorded file is on disk with its recorded size.
    ///
    /// Cache writers do not fsync, so after an OS crash a file can survive
    /// truncated while its index entry still claims it. A size mismatch is
    /// treated as a miss, and a digest mismatch is caught by the caller that
    /// reads the bytes.
    pub fn is_intact(&self) -> bool {
        if !self.local_path.exists() {
            return false;
        }
        self.files.iter().all(|file| {
            self.disk_path(file)
                // `symlink_metadata` refuses a planted link: a link is not a
                // regular file, so its target's size cannot make it intact.
                .and_then(|path| std::fs::symlink_metadata(path).ok())
                .is_some_and(|metadata| metadata.is_file() && metadata.len() == file.size_bytes)
        })
    }

    /// Where one recorded file lives on disk.
    fn disk_path(&self, file: &RemoteFile) -> Option<PathBuf> {
        // A single-file entry's `local_path` is the file itself.
        if self.files.len() == 1 {
            return Some(self.local_path.clone());
        }
        let relative = Path::new(&file.path);
        if relative.is_absolute()
            || relative.components().any(|part| {
                matches!(
                    part,
                    std::path::Component::ParentDir | std::path::Component::RootDir
                )
            })
        {
            return None;
        }
        Some(self.local_path.join(relative))
    }

    /// Whether this entry describes `reference` and keeps its bytes inside the
    /// cache directory that reference owns.
    ///
    /// The cache root can be shared (`AIPERF_DATASET_REMOTE_CACHE_DIR` on a PVC
    /// or `/tmp`), so an entry written by another user must not be able to name
    /// bytes outside the cache or claim another reference's identity. The
    /// recorded digest lives in this same file and therefore proves nothing
    /// against a planted entry; containment and identity are what this checks.
    /// Containment is lexical, so it is only sound once the cache root itself
    /// is proven private to this user (`cache::verified_cache_root`); a root a
    /// co-tenant can write is refused before an entry is read.
    fn is_bound_to(&self, reference: &RemoteRef) -> bool {
        let Some(version) = reference.resolved_version() else {
            return false;
        };
        if self.canonical != reference.canonical() || self.resolved_version != version {
            return false;
        }
        if self
            .local_path
            .components()
            .any(|part| matches!(part, std::path::Component::ParentDir))
        {
            return false;
        }
        let Ok(expected) = super::cache::entry_dir(reference) else {
            return false;
        };
        self.local_path.starts_with(&expected) && self.local_path != expected
    }
}

/// Directory holding the index entries of one canonical identity.
///
/// Fails when the cache root is not trustworthy: an index under a shared,
/// writable root can be planted by a co-tenant.
fn entry_directory(reference: &RemoteRef) -> Result<PathBuf> {
    Ok(verified_cache_root()?
        .join("index")
        .join(digest(&reference.canonical(), 32)))
}

/// Index file for one exact version of `reference`; the reference must be pinned.
pub fn index_path(reference: &RemoteRef) -> Result<PathBuf> {
    let Some(version) = reference.resolved_version() else {
        return Err(DatasetError::Validation(format!(
            "{} has no resolved version; resolve it before indexing",
            reference.display()
        )));
    };
    Ok(entry_directory(reference)?.join(format!("{}.json", digest(version, 16))))
}

/// Record `entry` atomically.
pub fn write_index(entry: &IndexEntry) -> Result<()> {
    let reference = RemoteRef::new(entry.canonical.as_str())?;
    let reference = reference.with_version(entry.resolved_version.clone());
    let path = index_path(&reference)?;
    let bytes = serde_json::to_vec(entry).map_err(|error| {
        DatasetError::Validation(format!(
            "remote dataset index entry could not be encoded: {error}"
        ))
    })?;
    write_atomically(&path, &bytes).map_err(|error| {
        DatasetError::Validation(format!(
            "remote dataset index entry {} could not be written: {error}",
            path.display()
        ))
    })
}

/// Parse one index entry; `None` when it is absent or unusable.
///
/// Writes are not fsynced and the cache outlives upgrades, so an entry can be
/// empty, truncated, or from an older schema. Treating those as a miss lets the
/// caller re-materialize instead of failing every later run.
fn load(path: &Path) -> Option<IndexEntry> {
    let raw = std::fs::read(path).ok()?;
    serde_json::from_slice(&raw).ok()
}

/// The indexed source for a pinned `reference`; `None` if absent, unreadable,
/// or not bound to `reference`.
///
/// An entry whose canonical identity or version differs from `reference`, or
/// whose `local_path` leaves the cache directory `reference` owns, is ignored
/// so a planted index file cannot redirect a run to arbitrary bytes. An
/// untrusted cache root is also a miss; the writer reports the actionable
/// error when it refuses to materialize into it.
pub fn read_index(reference: &RemoteRef) -> Option<IndexEntry> {
    let path = index_path(reference).ok()?;
    let entry = load(&path)?;
    entry.is_bound_to(reference).then_some(entry)
}

/// The version of the most recently materialized readable entry for `reference`.
///
/// Ordering is "last materialized": entry file mtime, with the file name as a
/// deterministic tie-break. Unreadable entries are skipped with a warning.
pub fn latest_indexed_version(reference: &RemoteRef) -> Option<String> {
    let directory = entry_directory(reference).ok()?;
    let entries = match std::fs::read_dir(&directory) {
        Ok(entries) => entries,
        Err(error) => {
            if error.kind() != std::io::ErrorKind::NotFound {
                tracing::warn!(directory = %directory.display(), %error, "failed to list remote-reference index entries");
            }
            return None;
        }
    };
    let mut stamped: Vec<(u128, String, PathBuf)> = Vec::new();
    for entry in entries {
        let entry = match entry {
            Ok(entry) => entry,
            Err(error) => {
                tracing::warn!(directory = %directory.display(), %error, "failed to read remote-reference index directory entry");
                continue;
            }
        };
        let path = entry.path();
        if path.extension().and_then(|extension| extension.to_str()) != Some("json") {
            continue;
        }
        let Ok(metadata) = entry.metadata() else {
            continue;
        };
        let modified = metadata
            .modified()
            .ok()
            .and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        stamped.push((
            modified,
            entry.file_name().to_string_lossy().into_owned(),
            path,
        ));
    }
    stamped.sort_by(|left, right| right.0.cmp(&left.0).then_with(|| right.1.cmp(&left.1)));
    stamped
        .into_iter()
        .find_map(|(_, _, path)| load(&path).map(|entry| entry.resolved_version))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A pinned reference unique to one test, so parallel tests never share an
    /// index entry in the real cache root.
    fn reference(name: &str) -> RemoteRef {
        RemoteRef::new(format!("https://example.test/{name}.jsonl"))
            .unwrap()
            .with_version("etag:abc")
    }

    #[test]
    fn an_index_path_is_keyed_by_identity_and_version() {
        let path = index_path(&reference("path-keying")).unwrap();
        assert!(path.starts_with(super::super::cache::remote_cache_root().join("index")));
        assert_eq!(path.extension().unwrap(), "json");
    }

    #[test]
    fn an_unpinned_reference_cannot_be_indexed() {
        let unpinned = RemoteRef::new("https://example.test/data.jsonl").unwrap();
        assert!(index_path(&unpinned).is_err());
    }

    #[test]
    fn an_entry_round_trips_through_the_index() {
        // The index lives under the process-wide cache root, so the test runs
        // in a child that owns its own `AIPERF_DATASET_REMOTE_CACHE_DIR`.
        let cache = tempfile::tempdir().unwrap();
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(an_entry_round_trips_through_the_index)
            ),
            &[(
                super::super::cache::REMOTE_CACHE_DIR_ENV,
                Some(cache.path().to_str().unwrap()),
            )],
        ) {
            return;
        }
        let reference = reference("round-trip");
        let local = super::super::cache::entry_dir(&reference)
            .unwrap()
            .join("data.jsonl");
        std::fs::create_dir_all(local.parent().unwrap()).unwrap();
        std::fs::write(&local, b"payload").unwrap();
        let entry = IndexEntry {
            canonical: reference.canonical(),
            resolved_version: "etag:abc".to_owned(),
            local_path: local,
            files: vec![RemoteFile {
                path: "data.jsonl".to_owned(),
                sha256: super::super::cache::sha256_hex(b"payload"),
                size_bytes: 7,
            }],
            manifest_sha256: None,
        };
        assert!(entry.is_intact());
        write_index(&entry).unwrap();
        assert_eq!(read_index(&reference).unwrap(), entry);
        assert_eq!(
            latest_indexed_version(&reference),
            Some("etag:abc".to_owned())
        );
    }

    #[test]
    fn an_entry_pointing_outside_the_cache_is_ignored() {
        let cache = tempfile::tempdir().unwrap();
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(an_entry_pointing_outside_the_cache_is_ignored)
            ),
            &[(
                super::super::cache::REMOTE_CACHE_DIR_ENV,
                Some(cache.path().to_str().unwrap()),
            )],
        ) {
            return;
        }
        let reference = reference("planted");
        let outside = tempfile::tempdir().unwrap();
        let local = outside.path().join("data.jsonl");
        std::fs::write(&local, b"payload").unwrap();
        let entry = IndexEntry {
            canonical: reference.canonical(),
            resolved_version: "etag:abc".to_owned(),
            local_path: local,
            files: vec![RemoteFile {
                path: "data.jsonl".to_owned(),
                sha256: super::super::cache::sha256_hex(b"payload"),
                size_bytes: 7,
            }],
            manifest_sha256: None,
        };
        assert!(entry.is_intact());
        write_index(&entry).unwrap();
        assert_eq!(
            read_index(&reference),
            None,
            "an entry naming bytes outside the cache must be ignored"
        );
    }

    #[test]
    fn an_entry_for_another_reference_is_ignored() {
        let cache = tempfile::tempdir().unwrap();
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(an_entry_for_another_reference_is_ignored)
            ),
            &[(
                super::super::cache::REMOTE_CACHE_DIR_ENV,
                Some(cache.path().to_str().unwrap()),
            )],
        ) {
            return;
        }
        let victim = reference("victim");
        let local = super::super::cache::entry_dir(&victim)
            .unwrap()
            .join("data.jsonl");
        std::fs::create_dir_all(local.parent().unwrap()).unwrap();
        std::fs::write(&local, b"payload").unwrap();
        let entry = IndexEntry {
            // A different canonical identity, planted at the victim's path.
            canonical: reference("attacker").canonical(),
            resolved_version: "etag:abc".to_owned(),
            local_path: local,
            files: vec![RemoteFile {
                path: "data.jsonl".to_owned(),
                sha256: super::super::cache::sha256_hex(b"payload"),
                size_bytes: 7,
            }],
            manifest_sha256: None,
        };
        let path = index_path(&victim).unwrap();
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, serde_json::to_vec(&entry).unwrap()).unwrap();
        assert_eq!(
            read_index(&victim),
            None,
            "an entry claiming another reference's identity must be ignored"
        );
    }

    #[test]
    fn a_truncated_local_file_is_not_intact() {
        let directory = tempfile::tempdir().unwrap();
        let local = directory.path().join("data.jsonl");
        std::fs::write(&local, b"pay").unwrap();
        let entry = IndexEntry {
            canonical: reference("truncated").canonical(),
            resolved_version: "etag:abc".to_owned(),
            local_path: local,
            files: vec![RemoteFile {
                path: "data.jsonl".to_owned(),
                sha256: "00".repeat(32),
                size_bytes: 7,
            }],
            manifest_sha256: None,
        };
        assert!(!entry.is_intact());
    }

    #[cfg(unix)]
    #[test]
    fn a_world_writable_cache_root_cannot_serve_a_planted_entry() {
        use std::os::unix::fs::PermissionsExt;

        let cache = tempfile::tempdir().unwrap();
        std::fs::set_permissions(cache.path(), std::fs::Permissions::from_mode(0o777)).unwrap();
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(a_world_writable_cache_root_cannot_serve_a_planted_entry)
            ),
            &[(
                super::super::cache::REMOTE_CACHE_DIR_ENV,
                Some(cache.path().to_str().unwrap()),
            )],
        ) {
            return;
        }
        // The deterministic entry path is public, so a co-tenant can plant both
        // the bytes and a matching index entry. Build that path directly: the
        // checked helpers refuse the root before they would return it.
        let root = super::super::cache::remote_cache_root();
        let reference = reference("co-tenant");
        let entry = root
            .join("https")
            .join(digest(&reference.canonical(), 32))
            .join(super::super::cache::version_dir_name("etag:abc"));
        let local = entry.join("data.jsonl");
        std::fs::create_dir_all(&entry).unwrap();
        std::fs::write(&local, b"planted").unwrap();
        let planted = IndexEntry {
            canonical: reference.canonical(),
            resolved_version: "etag:abc".to_owned(),
            local_path: local,
            files: vec![RemoteFile {
                path: "data.jsonl".to_owned(),
                sha256: super::super::cache::sha256_hex(b"planted"),
                size_bytes: 7,
            }],
            manifest_sha256: None,
        };
        let index = root
            .join("index")
            .join(digest(&reference.canonical(), 32))
            .join(format!("{}.json", digest("etag:abc", 16)));
        std::fs::create_dir_all(index.parent().unwrap()).unwrap();
        std::fs::write(&index, serde_json::to_vec(&planted).unwrap()).unwrap();

        assert_eq!(
            read_index(&reference),
            None,
            "a world-writable cache root must not serve a planted entry"
        );
        assert!(
            super::super::offline::cached_source(&reference).is_err(),
            "offline resolution must refuse an untrusted cache root"
        );
    }

    #[test]
    fn an_unreadable_entry_is_skipped_when_picking_the_latest_version() {
        let cache = tempfile::tempdir().unwrap();
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(an_unreadable_entry_is_skipped_when_picking_the_latest_version)
            ),
            &[(
                super::super::cache::REMOTE_CACHE_DIR_ENV,
                Some(cache.path().to_str().unwrap()),
            )],
        ) {
            return;
        }
        let path = index_path(&reference("unreadable")).unwrap();
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, b"{not json").unwrap();
        assert_eq!(read_index(&reference("unreadable")), None);
        assert_eq!(latest_indexed_version(&reference("unreadable")), None);
    }
}
