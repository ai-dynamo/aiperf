// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Archive building, staging, and member-wise comparison for the Harbor Hub
//! upload (pinned oracle @ `bfc6c005e9a572ba22fd7e2d3b414bf014ae1ab0`).
//!
//! Membership is allowlist-only: trial archives carry the pinned trial
//! entries at the archive root plus per-step `agent|verifier|artifacts`
//! under `steps/<name>/` (sorted step order); job archives carry the
//! job-level allowlist plus every trial subdir (children with `result.json`,
//! sorted) re-filtered through the trial allowlist under a
//! `<job_dir.name>/` prefix. Everything else in the directories is left out,
//! the oracle's own scratch/secret leak guard.
//!
//! Local crash recovery is the `.harbor-upload/` archive + `.tus-url`
//! sidecar pair: an archive is rebuilt unless both exist. The sidecar content
//! is a bearer-equivalent capability URL and is treated as sensitive material
//! (written 0600 by the TUS layer, deleted on completion). Reuse validates the
//! pair with the same no-follow rule as creation: both members must be real
//! files inside a real staging directory, and a planted link is refused, never
//! opened through.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use sha2::{Digest as _, Sha256};

/// Per-trial archive allowlist (`_TRIAL_ARCHIVE_INCLUDES`). `lock.json` is
/// required; the rest are skipped when absent.
const TRIAL_ARCHIVE_INCLUDES: &[&str] = &[
    "config.json",
    "lock.json",
    "result.json",
    "analysis.md",
    "agent",
    "user-agent",
    "user-agent-inputs",
    "verifier",
    "artifacts",
    "trial.log",
    "exception.txt",
];

/// Per-step allowlist under `steps/<name>/` (`_STEP_ARCHIVE_INCLUDES`).
const STEP_ARCHIVE_INCLUDES: &[&str] = &["agent", "verifier", "artifacts"];

/// Job-level archive allowlist (`_JOB_ARCHIVE_INCLUDES`).
const JOB_ARCHIVE_INCLUDES: &[&str] = &[
    "config.json",
    "lock.json",
    "result.json",
    "analysis.md",
    "job.log",
];

/// The staging directory name inside each trial/job dir.
const STAGING_DIR: &str = ".harbor-upload";

/// The required-lock message prefix. The oracle's finalize-suppression
/// classifier matches this exact text
/// (`_is_missing_required_trial_lock_error`); natively the missing-lock class
/// is structural ([`ArchiveError::MissingLock`]), with the message kept for
/// operators.
pub(crate) const MISSING_LOCK_MESSAGE: &str = "Trial lock file is required for upload:";

/// One archive-building failure. Never carries file content.
#[derive(Debug)]
pub(crate) enum ArchiveError {
    /// The trial's required `lock.json` is absent.
    MissingLock,
    /// A read or write beneath the tree failed.
    Io(&'static str),
}

impl std::fmt::Display for ArchiveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MissingLock => write!(f, "{MISSING_LOCK_MESSAGE} lock.json"),
            Self::Io(stage) => write!(f, "archive {stage} failed"),
        }
    }
}

/// The `.tus-url` sidecar path for an upload file: the file's own name plus
/// the suffix.
pub(crate) fn sidecar_for(file: &Path) -> PathBuf {
    let mut name = file.as_os_str().to_owned();
    name.push(".tus-url");
    PathBuf::from(name)
}

/// Adds one allowlisted path (file, symlink, or directory tree) to the tar.
fn add_entry(
    tar: &mut tar::Builder<flate2::write::GzEncoder<fs::File>>,
    path: &Path,
    arcname: &Path,
) -> Result<(), ArchiveError> {
    let metadata = fs::symlink_metadata(path).map_err(|_| ArchiveError::Io("entry stat"))?;
    if metadata.is_dir() {
        tar.append_dir_all(arcname, path)
            .map_err(|_| ArchiveError::Io("directory append"))?;
    } else {
        tar.append_path_with_name(path, arcname)
            .map_err(|_| ArchiveError::Io("file append"))?;
    }
    Ok(())
}

/// Resolve every directory entry or fail the archive: a partial member list
/// must never verify or upload as a complete archive.
fn directory_entry_paths(
    entries: fs::ReadDir,
    label: &'static str,
) -> Result<Vec<PathBuf>, ArchiveError> {
    entries
        .map(|entry| {
            entry
                .map(|entry| entry.path())
                .map_err(|_| ArchiveError::Io(label))
        })
        .collect()
}

/// Adds the trial allowlist entries of `trial_dir` under `arcname_prefix`
/// (`_add_trial_archive_entries`): the trial entries at the prefix root, then
/// per-step entries in sorted step order. The missing-lock check fires even
/// when the caller already read the lock — the archive is independently
/// consumed.
fn add_trial_entries(
    tar: &mut tar::Builder<flate2::write::GzEncoder<fs::File>>,
    trial_dir: &Path,
    arcname_prefix: &Path,
) -> Result<(), ArchiveError> {
    if !trial_dir.join("lock.json").exists() {
        return Err(ArchiveError::MissingLock);
    }
    for name in TRIAL_ARCHIVE_INCLUDES {
        let path = trial_dir.join(name);
        if path.exists() {
            add_entry(tar, &path, &arcname_prefix.join(name))?;
        }
    }
    let steps_dir = trial_dir.join("steps");
    if !steps_dir.is_dir() {
        return Ok(());
    }
    let mut steps: Vec<PathBuf> = directory_entry_paths(
        fs::read_dir(&steps_dir).map_err(|_| ArchiveError::Io("steps listing"))?,
        "steps entry",
    )?
    .into_iter()
    .filter(|path| path.is_dir())
    .collect();
    steps.sort_unstable();
    for step in steps {
        let step_name = step.file_name().ok_or(ArchiveError::Io("step name"))?;
        for name in STEP_ARCHIVE_INCLUDES {
            let path = step.join(name);
            if path.exists() {
                add_entry(
                    tar,
                    &path,
                    &arcname_prefix.join("steps").join(step_name).join(name),
                )?;
            }
        }
    }
    Ok(())
}

/// Finishes a gzip tar writer, propagating encoder errors.
fn finish(tar: tar::Builder<flate2::write::GzEncoder<fs::File>>) -> Result<(), ArchiveError> {
    let encoder = tar
        .into_inner()
        .map_err(|_| ArchiveError::Io("tar finish"))?;
    encoder
        .finish()
        .map_err(|_| ArchiveError::Io("gzip finish"))?;
    Ok(())
}

/// Opens a staging archive for writing: create-or-truncate with no-follow.
/// A planted symlink at the staging path (or a symlinked `.harbor-upload`
/// staging directory, which `create_dir_all` happily accepts through) is
/// refused rather than silently overwriting its target — the archive would
/// otherwise destroy an arbitrary file the user can path to.
fn create_staging_file(archive: &Path) -> Result<fs::File, ArchiveError> {
    if let Some(parent) = archive.parent() {
        fs::create_dir_all(parent).map_err(|_| ArchiveError::Io("staging mkdir"))?;
        let metadata =
            fs::symlink_metadata(parent).map_err(|_| ArchiveError::Io("staging stat"))?;
        if !metadata.is_dir() || metadata.file_type().is_symlink() {
            return Err(ArchiveError::Io(
                "staging directory is not a real directory",
            ));
        }
    }
    if let Ok(metadata) = fs::symlink_metadata(archive)
        && metadata.file_type().is_symlink()
    {
        return Err(ArchiveError::Io("staging path is a symlink"));
    }
    let mut options = fs::OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options.custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC);
    }
    options
        .open(archive)
        .map_err(|_| ArchiveError::Io("archive create"))
}

/// Builds `trial.tar.gz` for one trial (`_create_trial_archive_file`).
/// Symlinks are preserved as symlinks (python tarfile's `dereference=False`
/// default): a planted link never smuggles outside content into the archive
/// as a regular member.
pub(crate) fn build_trial_archive(trial_dir: &Path, archive: &Path) -> Result<(), ArchiveError> {
    let file = create_staging_file(archive)?;
    let encoder = flate2::write::GzEncoder::new(file, flate2::Compression::default());
    let mut tar = tar::Builder::new(encoder);
    tar.follow_symlinks(false);
    add_trial_entries(&mut tar, trial_dir, Path::new(""))?;
    finish(tar)
}

/// Builds `job.tar.gz` for the whole job dir (`_create_job_archive_file` /
/// `_add_job_archive_entries`): the job-level allowlist plus every child dir
/// holding a `result.json` (sorted), each re-filtered through the trial
/// allowlist under a `<job_dir.name>/` prefix. Symlinks are preserved as
/// symlinks, exactly as the oracle's tarfile default preserves them.
pub(crate) fn build_job_archive(job_dir: &Path, archive: &Path) -> Result<(), ArchiveError> {
    let root = job_dir
        .file_name()
        .ok_or(ArchiveError::Io("job dir name"))?
        .to_owned();
    let root = Path::new(&root);
    let file = create_staging_file(archive)?;
    let encoder = flate2::write::GzEncoder::new(file, flate2::Compression::default());
    let mut tar = tar::Builder::new(encoder);
    tar.follow_symlinks(false);
    for name in JOB_ARCHIVE_INCLUDES {
        let path = job_dir.join(name);
        if path.exists() {
            add_entry(&mut tar, &path, &root.join(name))?;
        }
    }
    let mut children: Vec<PathBuf> = directory_entry_paths(
        fs::read_dir(job_dir).map_err(|_| ArchiveError::Io("job dir listing"))?,
        "job dir entry",
    )?
    .into_iter()
    .filter(|path| path.is_dir() && path.join("result.json").exists())
    .collect();
    children.sort_unstable();
    for child in children {
        let child_name = child
            .file_name()
            .ok_or(ArchiveError::Io("trial dir name"))?;
        add_trial_entries(&mut tar, &child, &root.join(child_name))?;
    }
    finish(tar)
}

/// The staging path for a trial archive and its sidecar:
/// `<trial_dir>/.harbor-upload/trial.tar.gz`.
pub(crate) fn trial_staging(trial_dir: &Path) -> PathBuf {
    trial_dir.join(STAGING_DIR).join("trial.tar.gz")
}

/// The staging path for the job archive.
pub(crate) fn job_staging(job_dir: &Path) -> PathBuf {
    job_dir.join(STAGING_DIR).join("job.tar.gz")
}

/// The oracle's reuse rule: a staged archive is reused only when its
/// `.tus-url` sidecar also exists; a lone
/// sidecar or archive is discarded and the archive rebuilt. The reuse
/// decision applies the same no-follow validation as creation
/// ([`create_staging_file`]): the pair is reusable only as real files inside
/// a real staging directory — a planted link at the archive path (or a
/// linked staging directory resolving the pair outside the tree) is refused,
/// never stat-ed and uploaded through, and an unusable sidecar is discarded
/// and rebuilt rather than followed. Returns `Ok(true)` when the caller must
/// (re)build.
pub(crate) fn needs_rebuild(archive: &Path) -> Result<bool, ArchiveError> {
    let sidecar = sidecar_for(archive);
    let archive_meta = fs::symlink_metadata(archive).ok();
    let sidecar_meta = fs::symlink_metadata(&sidecar).ok();
    let (Some(archive_meta), Some(sidecar_meta)) = (archive_meta, sidecar_meta) else {
        // An incomplete pair is rebuilt; a lone sidecar is stale and
        // discarded first.
        let _ = fs::remove_file(&sidecar);
        return Ok(true);
    };
    if let Some(parent) = archive.parent() {
        let metadata =
            fs::symlink_metadata(parent).map_err(|_| ArchiveError::Io("staging stat"))?;
        if !metadata.is_dir() || metadata.file_type().is_symlink() {
            return Err(ArchiveError::Io(
                "staging directory is not a real directory",
            ));
        }
    }
    if archive_meta.file_type().is_symlink() {
        // A planted staging link must never be opened through: refuse rather
        // than upload the link's target.
        return Err(ArchiveError::Io("staging path is a symlink"));
    }
    if !archive_meta.is_file() {
        return Err(ArchiveError::Io("staging path is not a regular file"));
    }
    if !sidecar_meta.is_file() || sidecar_meta.file_type().is_symlink() {
        // An unusable sidecar is a stale one: discarded, never followed, and
        // the archive rebuilt (the same rule as a missing sidecar).
        let _ = fs::remove_file(&sidecar);
        return Ok(true);
    }
    Ok(false)
}

/// Deletes the staged archive and sidecar after a successful commit and
/// removes the staging dir when empty.
pub(crate) fn cleanup_staging(archive: &Path) {
    let _ = fs::remove_file(archive);
    let _ = fs::remove_file(sidecar_for(archive));
    if let Some(parent) = archive.parent() {
        let _ = fs::remove_dir(parent);
    }
}

/// One archive member for the byte-level verification: regular files by
/// content digest, symlinks by target, directories by presence.
///
/// A regular file is held as its SHA-256 digest rather than its bytes: the
/// comparison is equality, and the verification holds both sides (a
/// downloaded archive's members and the local tree's) live at once, so
/// retaining the content would peak at the sum of both trees' decompressed
/// size.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum ArchiveMember {
    /// Regular file content digest.
    File([u8; 32]),
    /// Symlink target.
    Symlink(String),
    /// Directory entry.
    Directory,
    /// Any other entry kind (compared by kind only).
    Other,
}

/// The verification's decompression bound: total decompressed bytes per
/// archive (a gzip stream expands far beyond its compressed size).
pub(crate) const MAX_ARCHIVE_MEMBER_BYTES: u64 = 2 * 1024 * 1024 * 1024;
/// The verification's member count bound.
pub(crate) const MAX_ARCHIVE_MEMBERS: u64 = 100_000;

/// Extracts the member map of a `.tar.gz` archive, bounded against
/// decompression expansion. Paths are the tar's own (forward-slash) names.
pub(crate) fn archive_members(
    bytes: &[u8],
) -> Result<BTreeMap<String, ArchiveMember>, ArchiveError> {
    let decoder = flate2::read::GzDecoder::new(bytes);
    let mut archive = tar::Archive::new(decoder);
    let mut members = BTreeMap::new();
    let mut total: u64 = 0;
    let mut count: u64 = 0;
    for entry in archive
        .entries()
        .map_err(|_| ArchiveError::Io("tar read"))?
    {
        let mut entry = entry.map_err(|_| ArchiveError::Io("tar entry"))?;
        count += 1;
        if count > MAX_ARCHIVE_MEMBERS {
            return Err(ArchiveError::Io("archive member bound"));
        }
        let path = entry
            .path()
            .map_err(|_| ArchiveError::Io("tar entry path"))?
            .to_string_lossy()
            .into_owned();
        let path = path.trim_end_matches('/').to_owned();
        let header = entry.header();
        let member = if header.entry_type().is_dir() {
            ArchiveMember::Directory
        } else if header.entry_type().is_symlink() || header.entry_type().is_hard_link() {
            let target = entry
                .link_name()
                .map_err(|_| ArchiveError::Io("tar link name"))?
                .map(|target| target.to_string_lossy().into_owned())
                .unwrap_or_default();
            ArchiveMember::Symlink(target)
        } else if header.entry_type().is_file() {
            let size = header
                .size()
                .map_err(|_| ArchiveError::Io("tar entry size"))?;
            total = total
                .checked_add(size)
                .ok_or(ArchiveError::Io("archive byte bound"))?;
            if total > MAX_ARCHIVE_MEMBER_BYTES {
                return Err(ArchiveError::Io("archive byte bound"));
            }
            let mut hasher = Sha256::new();
            std::io::copy(&mut entry, &mut hasher)
                .map_err(|_| ArchiveError::Io("tar entry read"))?;
            ArchiveMember::File(hasher.finalize().into())
        } else {
            ArchiveMember::Other
        };
        members.insert(path, member);
    }
    Ok(members)
}

/// The member map a trial dir would archive, read back from disk (the local
/// side of the byte-level verification), under the same arcnames the builder
/// emits.
pub(crate) fn trial_dir_members(
    trial_dir: &Path,
    arcname_prefix: &Path,
) -> Result<BTreeMap<String, ArchiveMember>, ArchiveError> {
    let mut members = BTreeMap::new();
    add_trial_members(trial_dir, arcname_prefix, &mut members)?;
    Ok(members)
}

/// Walks one trial dir's allowlist into the member map.
fn add_trial_members(
    trial_dir: &Path,
    arcname_prefix: &Path,
    members: &mut BTreeMap<String, ArchiveMember>,
) -> Result<(), ArchiveError> {
    if !trial_dir.join("lock.json").exists() {
        return Err(ArchiveError::MissingLock);
    }
    for name in TRIAL_ARCHIVE_INCLUDES {
        let path = trial_dir.join(name);
        if path.exists() {
            read_entry(&path, &arcname_prefix.join(name), members)?;
        }
    }
    let steps_dir = trial_dir.join("steps");
    if steps_dir.is_dir() {
        let mut steps: Vec<PathBuf> = directory_entry_paths(
            fs::read_dir(&steps_dir).map_err(|_| ArchiveError::Io("steps listing"))?,
            "steps entry",
        )?
        .into_iter()
        .filter(|path| path.is_dir())
        .collect();
        steps.sort_unstable();
        for step in steps {
            let step_name = step.file_name().ok_or(ArchiveError::Io("step name"))?;
            for name in STEP_ARCHIVE_INCLUDES {
                let path = step.join(name);
                if path.exists() {
                    read_entry(
                        &path,
                        &arcname_prefix.join("steps").join(step_name).join(name),
                        members,
                    )?;
                }
            }
        }
    }
    Ok(())
}

/// The member map a job dir would archive (the byte-level verification's
/// local side for the finalized job archive).
pub(crate) fn job_dir_members(
    job_dir: &Path,
) -> Result<BTreeMap<String, ArchiveMember>, ArchiveError> {
    let root = job_dir
        .file_name()
        .ok_or(ArchiveError::Io("job dir name"))?
        .to_owned();
    let root = Path::new(&root);
    let mut members = BTreeMap::new();
    for name in JOB_ARCHIVE_INCLUDES {
        let path = job_dir.join(name);
        if path.exists() {
            read_entry(&path, &root.join(name), &mut members)?;
        }
    }
    let mut children: Vec<PathBuf> = directory_entry_paths(
        fs::read_dir(job_dir).map_err(|_| ArchiveError::Io("job dir listing"))?,
        "job dir entry",
    )?
    .into_iter()
    .filter(|path| path.is_dir() && path.join("result.json").exists())
    .collect();
    children.sort_unstable();
    for child in children {
        let child_name = child
            .file_name()
            .ok_or(ArchiveError::Io("trial dir name"))?;
        add_trial_members(&child, &root.join(child_name), &mut members)?;
    }
    Ok(members)
}

/// Reads one allowlisted disk entry into the member map.
fn read_entry(
    path: &Path,
    arcname: &Path,
    members: &mut BTreeMap<String, ArchiveMember>,
) -> Result<(), ArchiveError> {
    let metadata = fs::symlink_metadata(path).map_err(|_| ArchiveError::Io("entry stat"))?;
    let key = arcname.to_string_lossy().into_owned();
    if metadata.file_type().is_symlink() {
        let target = fs::read_link(path).map_err(|_| ArchiveError::Io("link read"))?;
        members.insert(
            key.trim_end_matches('/').to_owned(),
            ArchiveMember::Symlink(target.to_string_lossy().into_owned()),
        );
        return Ok(());
    }
    if metadata.is_dir() {
        members.insert(key.clone(), ArchiveMember::Directory);
        let mut children: Vec<PathBuf> = directory_entry_paths(
            fs::read_dir(path).map_err(|_| ArchiveError::Io("dir listing"))?,
            "dir entry",
        )?;
        children.sort_unstable();
        for child in children {
            let child_name = child.file_name().ok_or(ArchiveError::Io("entry name"))?;
            read_entry(&child, &arcname.join(child_name), members)?;
        }
        return Ok(());
    }
    if metadata.is_file() {
        if metadata.len() > MAX_ARCHIVE_MEMBER_BYTES {
            return Err(ArchiveError::Io("archive byte bound"));
        }
        let mut file = fs::File::open(path).map_err(|_| ArchiveError::Io("file read"))?;
        let mut hasher = Sha256::new();
        std::io::copy(&mut file, &mut hasher).map_err(|_| ArchiveError::Io("file read"))?;
        members.insert(key, ArchiveMember::File(hasher.finalize().into()));
    }
    Ok(())
}
