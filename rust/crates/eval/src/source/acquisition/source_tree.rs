// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Private, bounded, source-only release staging and its offline
//! inspection: `aiperf eval dataset acquire --output` and `aiperf eval
//! dataset inspect --artifact`. Staging copies each locked member's raw
//! source tree at its exact commit without parsing any task file.

use std::{
    collections::HashMap,
    ffi::{CStr, CString, OsStr},
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    os::{
        fd::{AsRawFd, FromRawFd},
        unix::{
            ffi::OsStrExt,
            fs::{MetadataExt, OpenOptionsExt, PermissionsExt},
        },
    },
    path::{Path, PathBuf},
};

use crate::model::wire::import::HarborDatasetSourceLimits;
use crate::source::import::{
    HarborSource, NativeSourceAcquirer, SourceAcquirer, acquire_release_sources,
};
use aiperf_core::digest::artifact_digest::ArtifactDigest;
use anyhow::Context as _;
use serde::{Deserialize, Serialize};

use super::{LockDocument, validate_limits};

const SCHEMA: &str = "harbor-dataset-source-receipt-v1";

/// The staged artifact's receipt (`harbor-dataset-source-receipt-v1`).
#[derive(Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Receipt {
    schema: String,
    metadata_lock_sha256: String,
    max_source_bytes: u64,
    max_source_entries: usize,
    total_source_bytes: u64,
    total_source_entries: usize,
    members: Vec<MemberReceipt>,
}

#[derive(Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct MemberReceipt {
    ordinal: u32,
    name: String,
    git_url: String,
    git_commit_id: String,
    path: String,
    source_digest: ArtifactDigest,
    source_bytes: u64,
    source_entries: usize,
}

impl Receipt {
    /// The command's one-line summary.
    pub fn summary(&self) -> serde_json::Value {
        serde_json::json!({
            "kind": SCHEMA,
            "metadata_lock_sha256": self.metadata_lock_sha256,
            "task_count": self.members.len(),
            "total_source_bytes": self.total_source_bytes,
            "total_source_entries": self.total_source_entries,
        })
    }
}

/// The metadata-lock bytes an artifact stages: a metadata-only lock's exact
/// file bytes, or an executable lock's canonical embedded metadata.
fn staged_metadata_bytes(lock: &LockDocument, lock_bytes: &[u8]) -> anyhow::Result<Vec<u8>> {
    Ok(match lock {
        LockDocument::Metadata(_) => lock_bytes.to_vec(),
        LockDocument::Executable(lock) => lock.metadata().to_json_bytes()?,
        LockDocument::Selected(_) => anyhow::bail!("V2 locks use selected-source artifacts"),
    })
}

/// An executable lock records each member's raw source digest; a staged
/// tree must reproduce it.
fn check_locked_sources(lock: &LockDocument, members: &[MemberReceipt]) -> anyhow::Result<()> {
    if let LockDocument::Executable(lock) = lock
        && (lock.members().len() != members.len()
            || lock
                .members()
                .iter()
                .zip(members)
                .any(|(locked, staged)| locked.source_digest != staged.source_digest))
    {
        anyhow::bail!("staged source digest differs from the executable lock");
    }
    Ok(())
}

pub(crate) fn open_private_directory(path: &Path) -> anyhow::Result<File> {
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(path)
        .context("unable to open private directory")?;
    let metadata = file.metadata()?;
    // A sticky directory already denies the staging-name rename to every
    // principal but the entry's owner and root, so a shared scratch root such
    // as `/tmp` is accepted; a non-sticky group/other-writable one is refused.
    // SAFETY: geteuid has no pointer arguments or caller preconditions.
    if !super::pinned_dir::is_trusted_directory(metadata.uid(), metadata.mode(), unsafe {
        libc::geteuid()
    }) {
        anyhow::bail!(
            "directory {} must be owned by this user or root and not writable by group or others \
             unless sticky; fix with: chmod 700 {}",
            path.display(),
            path.display()
        );
    }
    Ok(file)
}

fn name(path: &Path) -> anyhow::Result<CString> {
    let name = path
        .file_name()
        .ok_or_else(|| anyhow::anyhow!("artifact path requires a filename"))?;
    CString::new(name.as_bytes()).context("artifact filename contains NUL")
}

fn anchored(directory: &File) -> anyhow::Result<PathBuf> {
    super::pinned_dir::anchored_path(directory).context("unable to anchor a pinned directory path")
}

/// Creates the private staging directory under the pinned `parent`,
/// returning its name and path. The anchor is resolved first, so a refused
/// anchor (an untrusted macOS ancestor) leaves nothing behind to clean up.
fn create_staging(parent: &File) -> anyhow::Result<(CString, PathBuf)> {
    let anchor = anchored(parent)?;
    // mkdirat is exclusive: a taken name advances to the next staging name.
    let (staging, ()) = aiperf_core::fsio::staging_name::create_staged("aiperf-source", |name| {
        let name = CString::new(name).map_err(std::io::Error::other)?;
        // SAFETY: the pinned directory descriptor and the one-component NUL-terminated name are live.
        if unsafe { libc::mkdirat(parent.as_raw_fd(), name.as_ptr(), 0o700) } < 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(())
    })
    .context("unable to create private source staging directory")?;
    let staging = CString::new(staging)?;
    let staged = anchor.join(OsStr::from_bytes(staging.to_bytes()));
    Ok((staging, staged))
}

fn new_file(directory: &Path, file_name: &str, bytes: &[u8]) -> anyhow::Result<()> {
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(directory.join(file_name))?;
    file.write_all(bytes)?;
    file.sync_all()?;
    Ok(())
}

fn sync_tree(path: &Path) -> anyhow::Result<()> {
    for entry in fs::read_dir(path)? {
        let entry = entry?;
        let kind = entry.file_type()?;
        if kind.is_dir() {
            sync_tree(&entry.path())?;
        } else if kind.is_file() {
            OpenOptions::new()
                .read(true)
                .custom_flags(libc::O_NOFOLLOW)
                .open(entry.path())?
                .sync_all()?;
        } else {
            anyhow::bail!("source tree contains unsupported entry");
        }
    }
    File::open(path)?.sync_all()?;
    Ok(())
}

/// Stages every locked member's source tree and the receipt into the new
/// private directory `output`, published atomically without replacing any
/// entry; nothing is published on any failure.
pub fn acquire(
    lock: &LockDocument,
    lock_bytes: &[u8],
    repositories: &HashMap<String, String>,
    limits: HarborDatasetSourceLimits,
    output: &Path,
) -> anyhow::Result<Receipt> {
    let (max_bytes, max_entries) = (limits.bytes, limits.entries);
    validate_limits(max_bytes, max_entries)?;
    let metadata = lock.metadata()?;
    let staged_lock = staged_metadata_bytes(lock, lock_bytes)?;
    let parent_path = output
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let parent = open_private_directory(parent_path)?;
    let destination = name(output)?;
    let (staging, staged) = create_staging(&parent)?;
    let mut published = false;
    let result = (|| -> anyhow::Result<Receipt> {
        let task_root = staged.join("tasks");
        fs::create_dir(&task_root)?;
        fs::set_permissions(&task_root, fs::Permissions::from_mode(0o700))?;
        let mut members = Vec::with_capacity(metadata.members().len());
        let records = acquire_release_sources(
            metadata,
            repositories,
            &NativeSourceAcquirer,
            max_bytes,
            max_entries,
            |member, source| {
                let ordinal = member.ordinal();
                let task = task_root.join(format!("{ordinal:08}"));
                fs::create_dir(&task).map_err(|error| {
                    crate::model::wire::import::HarborImportError::Unavailable(error.to_string())
                })?;
                fs::set_permissions(&task, fs::Permissions::from_mode(0o700)).map_err(|error| {
                    crate::model::wire::import::HarborImportError::Unavailable(error.to_string())
                })?;
                source.materialize_into(&task).map_err(|error| {
                    crate::model::wire::import::HarborImportError::Unavailable(error.to_string())
                })?;
                members.push(MemberReceipt {
                    ordinal,
                    name: member.name().to_owned(),
                    git_url: member.git_url().to_owned(),
                    git_commit_id: member.git_commit_id().to_owned(),
                    path: member.path().to_owned(),
                    source_digest: source.source_digest(),
                    source_bytes: source.source_usage().0,
                    source_entries: source.source_usage().1,
                });
                Ok(())
            },
        )?;
        let total_source_bytes = records
            .iter()
            .try_fold(0_u64, |sum, record| sum.checked_add(record.source_bytes))
            .context("source byte overflow")?;
        let total_source_entries = records
            .iter()
            .try_fold(0_usize, |sum, record| {
                sum.checked_add(record.source_entries)
            })
            .context("source entry overflow")?;
        let receipt = Receipt {
            schema: SCHEMA.to_owned(),
            metadata_lock_sha256: metadata.digest_sha256().to_owned(),
            max_source_bytes: max_bytes,
            max_source_entries: max_entries,
            total_source_bytes,
            total_source_entries,
            members,
        };
        let encoded = serde_json::to_vec_pretty(&receipt)?;
        check_locked_sources(lock, &receipt.members)?;
        new_file(&staged, "metadata-lock.json", &staged_lock)?;
        new_file(&staged, "receipt.json", &encoded)?;
        sync_tree(&staged)?;
        super::pinned_dir::rename_noreplace_at(&parent, &staging, &destination).with_context(
            || {
                format!(
                    "unable to publish source artifact to {}; an existing entry is never replaced",
                    output.display()
                )
            },
        )?;
        published = true;
        parent
            .sync_all()
            .context("source artifact published, but parent directory durability is unknown")?;
        Ok(receipt)
    })();
    if !published && let Err(error) = fs::remove_dir_all(&staged) {
        return Err(match result {
            Ok(_) => anyhow::Error::new(error),
            Err(primary) => primary.context(format!("owned staging cleanup also failed: {error}")),
        });
    }
    result
}

pub(super) fn publish_output(
    output: &Path,
    write: impl FnOnce(&Path) -> anyhow::Result<()>,
) -> anyhow::Result<()> {
    let parent_path = output
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let parent = open_private_directory(parent_path)?;
    let destination = name(output)?;
    let (staging, staged) = create_staging(&parent)?;
    let mut published = false;
    let result = (|| {
        write(&staged)?;
        sync_tree(&staged)?;
        super::pinned_dir::rename_noreplace_at(&parent, &staging, &destination).with_context(
            || {
                format!(
                    "unable to publish source artifact to {}; an existing entry is never replaced",
                    output.display()
                )
            },
        )?;
        published = true;
        parent.sync_all()?;
        Ok(())
    })();
    if !published {
        fs::remove_dir_all(&staged).context("unable to clean owned dataset export staging")?;
    }
    result
}

pub(crate) fn read_child(directory: &File, child: &CStr, limit: u64) -> anyhow::Result<Vec<u8>> {
    // SAFETY: the directory descriptor and NUL-terminated name are live; successful descriptor is uniquely owned.
    let descriptor = unsafe {
        libc::openat(
            directory.as_raw_fd(),
            child.as_ptr(),
            libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC,
        )
    };
    if descriptor < 0 {
        return Err(std::io::Error::last_os_error())
            .context("unable to read source artifact document");
    }
    // SAFETY: openat returned a checked, newly owned descriptor above.
    let file = unsafe { File::from_raw_fd(descriptor) };
    let metadata = file.metadata()?;
    if !metadata.is_file() || metadata.len() > limit {
        anyhow::bail!("source artifact document is not an admitted regular file");
    }
    let mut bytes = Vec::new();
    file.take(metadata.len().saturating_add(1))
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 != metadata.len() {
        anyhow::bail!("source artifact document changed size while being read");
    }
    Ok(bytes)
}

/// Revalidates a staged artifact against `lock` offline, without Git.
pub fn inspect(lock: &LockDocument, lock_bytes: &[u8], artifact: &Path) -> anyhow::Result<Receipt> {
    let metadata = lock.metadata()?;
    let original = staged_metadata_bytes(lock, lock_bytes)?;
    let root = open_artifact(artifact)?;
    inspect_root(lock, metadata, &original, &root)
}

pub(crate) fn open_artifact(artifact: &Path) -> anyhow::Result<File> {
    let parent_path = artifact
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    // Name the artifact on both open failures: an operator holding several
    // staged trees cannot act on "unable to open source artifact" alone, and
    // the missing-parent and missing-artifact cases are otherwise the same
    // sentence.
    let parent = open_private_directory(parent_path)
        .with_context(|| format!("unable to open source artifact {}", artifact.display()))?;
    let artifact_name = name(artifact)?;
    // SAFETY: both descriptor and one-component NUL-terminated name remain live.
    let descriptor = unsafe {
        libc::openat(
            parent.as_raw_fd(),
            artifact_name.as_ptr(),
            libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
        )
    };
    if descriptor < 0 {
        return Err(std::io::Error::last_os_error())
            .with_context(|| format!("unable to open source artifact {}", artifact.display()));
    }
    // SAFETY: openat returned a checked, newly owned directory descriptor.
    let root = unsafe { File::from_raw_fd(descriptor) };
    let root_metadata = root.metadata()?;
    // SAFETY: geteuid has no pointer arguments or caller preconditions.
    if root_metadata.uid() != unsafe { libc::geteuid() } || root_metadata.mode() & 0o077 != 0 {
        anyhow::bail!("source artifact must be caller-owned and private");
    }
    Ok(root)
}

fn inspect_root(
    lock: &LockDocument,
    metadata: &crate::model::wire::import::HarborDatasetMetadataLockV1,
    original: &[u8],
    root: &File,
) -> anyhow::Result<Receipt> {
    let stored_lock = read_child(root, c"metadata-lock.json", u64::MAX)?;
    let stored =
        crate::model::wire::import::HarborDatasetMetadataLockV1::from_json_bytes(&stored_lock)?;
    if stored != *metadata || stored_lock != original {
        anyhow::bail!("source artifact metadata differs from original lock");
    }
    let receipt: Receipt = serde_json::from_slice(&read_child(root, c"receipt.json", u64::MAX)?)?;
    validate_limits(receipt.max_source_bytes, receipt.max_source_entries)?;
    if receipt.schema != SCHEMA
        || receipt.metadata_lock_sha256 != metadata.digest_sha256()
        || receipt.members.len() != metadata.members().len()
    {
        anyhow::bail!("source receipt metadata mismatch");
    }
    let task_root = anchored(root)?.join("tasks");
    let tasks = open_private_directory(&task_root)?;
    if fs::read_dir(anchored(&tasks)?)?.count() != receipt.members.len() {
        anyhow::bail!("source artifact task count mismatch");
    }
    if fs::read_dir(anchored(root)?)?.count() != 3 {
        anyhow::bail!("source artifact contains unexpected top-level entries");
    }
    let mut bytes = 0_u64;
    let mut entries = 0_usize;
    for (member, recorded) in metadata.members().iter().zip(&receipt.members) {
        if recorded.ordinal != member.ordinal()
            || recorded.name != member.name()
            || recorded.git_url != member.git_url()
            || recorded.git_commit_id != member.git_commit_id()
            || recorded.path != member.path()
        {
            anyhow::bail!("source receipt member metadata mismatch");
        }
        let task_path = anchored(&tasks)?.join(format!("{:08}", member.ordinal()));
        let directory = open_private_directory(&task_path)?;
        // The final `.` resolves a Linux proc-fd link to the pinned directory
        // before source capture checks the root's file type (a macOS anchor is
        // already that directory's name); descendants stay fd-anchored.
        let source = NativeSourceAcquirer.acquire_artifact(&HarborSource::local(
            anchored(&directory)?.join(".").to_string_lossy(),
        )?)?;
        let (source_bytes, source_entries) = source.source_usage();
        if source.source_digest() != recorded.source_digest
            || source_bytes != recorded.source_bytes
            || source_entries != recorded.source_entries
        {
            anyhow::bail!("source artifact tree digest or usage mismatch");
        }
        bytes = bytes
            .checked_add(source_bytes)
            .context("source byte overflow")?;
        entries = entries
            .checked_add(source_entries)
            .context("source entry overflow")?;
        if bytes > receipt.max_source_bytes || entries > receipt.max_source_entries {
            anyhow::bail!("source artifact exceeds recorded limits");
        }
    }
    if bytes != receipt.total_source_bytes || entries != receipt.total_source_entries {
        anyhow::bail!("source receipt aggregate mismatch");
    }
    check_locked_sources(lock, &receipt.members)?;
    Ok(receipt)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_export_publication_race_names_and_preserves_its_destination() {
        let root = tempfile::tempdir().unwrap();
        let output = root.path().join("racing-destination");
        let error = publish_output(&output, |_| {
            fs::create_dir(&output)?;
            fs::write(output.join("retained"), b"other publisher")?;
            Ok(())
        })
        .unwrap_err();
        let message = format!("{error:#}");
        assert!(message.contains(&output.display().to_string()), "{message}");
        assert!(
            message.contains("unable to publish source artifact to"),
            "{message}"
        );
        assert!(
            message.contains("an existing entry is never replaced"),
            "{message}"
        );
        assert_eq!(
            fs::read(output.join("retained")).unwrap(),
            b"other publisher"
        );
        assert_eq!(fs::read_dir(root.path()).unwrap().count(), 1);
    }

    #[test]
    fn staging_is_created_private_under_its_anchor() {
        let root = tempfile::tempdir().unwrap();
        fs::set_permissions(root.path(), fs::Permissions::from_mode(0o700)).unwrap();
        let parent = open_private_directory(root.path()).unwrap();
        let (name, staged) = create_staging(&parent).unwrap();
        assert!(name.to_str().unwrap().starts_with(".aiperf-source."));
        let metadata = fs::symlink_metadata(&staged).unwrap();
        assert!(metadata.is_dir());
        assert_eq!(metadata.permissions().mode() & 0o777, 0o700);
    }

    #[test]
    fn staging_skips_exactly_the_occupied_names_and_leaves_them_intact() {
        let root = tempfile::tempdir().unwrap();
        fs::set_permissions(root.path(), fs::Permissions::from_mode(0o700)).unwrap();
        let pid = std::process::id();
        for ordinal in 5_000..5_003 {
            fs::write(
                root.path()
                    .join(format!(".aiperf-source.{pid}-{ordinal}.tmp")),
                b"foreign",
            )
            .unwrap();
        }
        let parent = open_private_directory(root.path()).unwrap();
        let forced = aiperf_core::fsio::staging_name::force_ordinals_from(5_000);
        let (name, staged) = create_staging(&parent).unwrap();
        assert_eq!(
            forced.next_ordinal(),
            5_004,
            "three real collisions, one win"
        );
        assert_eq!(
            name.to_str().unwrap(),
            format!(".aiperf-source.{pid}-5003.tmp")
        );
        assert!(fs::symlink_metadata(&staged).unwrap().is_dir());
        for ordinal in 5_000..5_003 {
            assert_eq!(
                fs::read(
                    root.path()
                        .join(format!(".aiperf-source.{pid}-{ordinal}.tmp"))
                )
                .unwrap(),
                b"foreign"
            );
        }
    }

    #[test]
    fn concurrent_staging_directories_get_distinct_names() {
        let root = tempfile::tempdir().unwrap();
        fs::set_permissions(root.path(), fs::Permissions::from_mode(0o700)).unwrap();
        let parent = open_private_directory(root.path()).unwrap();
        let names: std::collections::BTreeSet<_> = std::thread::scope(|scope| {
            (0..16)
                .map(|_| scope.spawn(|| create_staging(&parent).unwrap().0))
                .collect::<Vec<_>>()
                .into_iter()
                .map(|handle| handle.join().unwrap())
                .collect()
        });
        assert_eq!(names.len(), 16);
        assert_eq!(fs::read_dir(root.path()).unwrap().count(), 16);
    }

    #[test]
    fn a_sticky_shared_directory_is_accepted_for_staging() {
        // 1777 is `/tmp`: group/other-writable but sticky, so another
        // principal cannot rename the staging entry. The staging-name hazard
        // is already removed, so the shared scratch root must not be refused.
        let root = tempfile::tempdir().unwrap();
        let shared = root.path().join("sticky");
        fs::create_dir(&shared).unwrap();
        fs::set_permissions(&shared, fs::Permissions::from_mode(0o1777)).unwrap();

        let parent = open_private_directory(&shared).unwrap();
        let (name, staged) = create_staging(&parent).unwrap();
        assert!(name.to_str().unwrap().starts_with(".aiperf-source."));
        assert!(fs::symlink_metadata(&staged).unwrap().is_dir());
    }

    #[test]
    fn a_non_sticky_shared_directory_is_refused_for_staging() {
        // The hazard the guard exists for: a group/other-writable directory
        // where another principal CAN rename the staging entry.
        let root = tempfile::tempdir().unwrap();
        let shared = root.path().join("shared");
        fs::create_dir(&shared).unwrap();
        fs::set_permissions(&shared, fs::Permissions::from_mode(0o777)).unwrap();

        let error = open_private_directory(&shared).unwrap_err();

        assert!(
            format!("{error:#}").contains("not writable by group or others"),
            "{error:#}"
        );
    }

    /// A refused anchor (an ancestor another principal could rename entries
    /// in) leaves no staging directory behind.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_refused_anchor_leaves_no_staging_directory() {
        let root = tempfile::tempdir().unwrap();
        let shared = root.path().join("shared");
        fs::create_dir(&shared).unwrap();
        fs::set_permissions(&shared, fs::Permissions::from_mode(0o770)).unwrap();
        let parent_path = shared.join("parent");
        fs::create_dir(&parent_path).unwrap();
        fs::set_permissions(&parent_path, fs::Permissions::from_mode(0o700)).unwrap();
        let parent = open_private_directory(&parent_path).unwrap();
        let error = create_staging(&parent).unwrap_err();
        assert!(format!("{error:#}").contains("anchor"), "{error:#}");
        assert_eq!(
            fs::read_dir(&parent_path).unwrap().count(),
            0,
            "nothing was staged"
        );
    }
}
