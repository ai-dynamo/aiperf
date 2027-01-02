// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Windows capability-safe profile artifact access.
//!
//! Every descendant is opened relative to an already-open directory handle.
//! Pathname validation followed by an ambient reopen is deliberately avoided:
//! a root or staging pathname may be renamed or replaced without redirecting
//! reads, writes, publication, or cleanup.

use std::ffi::OsStr;
use std::fs::File;
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};

use aiperf_core::fsio::staged_dir::{
    PublishError, ReservationStrength, reserve_private_directory_at,
};
use aiperf_core::fsio::windows_nt;
use aiperf_core::fsio::windows_nt::DELETE_ACCESS;
use aiperf_core::fsio::windows_nt::FILE_ATTRIBUTE_DIRECTORY;
use aiperf_core::fsio::windows_nt::FILE_ATTRIBUTE_NORMAL;
use aiperf_core::fsio::windows_nt::FILE_CREATE;
use aiperf_core::fsio::windows_nt::FILE_CREATED;
use aiperf_core::fsio::windows_nt::FILE_DIRECTORY_FILE;
use aiperf_core::fsio::windows_nt::FILE_NON_DIRECTORY_FILE;
use aiperf_core::fsio::windows_nt::FILE_OPEN;
use aiperf_core::fsio::windows_nt::FILE_OPEN_IF;
use aiperf_core::fsio::windows_nt::FILE_READ_ATTRIBUTES;
use aiperf_core::fsio::windows_nt::FILE_READ_DATA;
use aiperf_core::fsio::windows_nt::SYNCHRONIZE_ACCESS;
use anyhow::{Context, Result, bail, ensure};

use super::{durability_unknown, is_missing_artifact};

type ParentNameAndCreated = (File, PathBuf, Vec<(std::ffi::OsString, File)>);

/// Exclusively create a staging file beside `leaf` under a collision-checked
/// `pid-ordinal` name. Creation is
/// relative to the retained `parent` handle; no pathname takes part.
fn create_unique_staging_file(parent: &File, leaf: &OsStr) -> Result<File> {
    let (_, (file, _)) =
        aiperf_core::fsio::staging_name::create_staged(&leaf.to_string_lossy(), |name| {
            windows_nt::open_relative(
                parent,
                OsStr::new(name),
                windows_nt::writable_file_access(),
                FILE_CREATE,
                FILE_NON_DIRECTORY_FILE,
                FILE_ATTRIBUTE_NORMAL,
            )
        })
        .context("create handle-relative artifact staging file")?;
    Ok(file)
}

/// Exclusively create the pair staging directory under a collision-checked
/// `pid-ordinal` name, relative to the retained `parent` handle.
fn create_unique_pair_staging_directory(parent: &File) -> Result<File> {
    let (_, (staging, _)) =
        aiperf_core::fsio::staging_name::create_staged("aggregate.staging", |name| {
            windows_nt::open_relative(
                parent,
                OsStr::new(name),
                windows_nt::directory_access(),
                FILE_CREATE,
                FILE_DIRECTORY_FILE,
                FILE_ATTRIBUTE_DIRECTORY,
            )
        })
        .context("create handle-relative pair staging directory")?;
    Ok(staging)
}

/// A root directory capability used for every profile artifact operation.
pub struct WindowsArtifactRoot {
    directory: File,
    history_parent: Option<File>,
}

/// Access for a synchronous append-only handle.
///
/// Omitting `FILE_WRITE_DATA` makes Windows append every write at EOF, including
/// writes through other open handles. Seeking to EOF would be racy. The other
/// rights remain for journal reads, attributes, flushing, and created-handle
/// cleanup.
fn append_file_access() -> u32 {
    windows_nt::writable_file_access() & !windows_nt::FILE_WRITE_DATA
}

impl WindowsArtifactRoot {
    pub fn open(path: &Path) -> Result<Self> {
        // The shared primitive rejects a NUL-bearing path and refuses a reparse
        // point at the final component, so this is the one pathname-addressed
        // operation and everything below it is handle-relative.
        let directory = windows_nt::open_directory_path(path)
            .with_context(|| format!("open pinned artifact root {}", path.display()))?;
        Ok(Self {
            directory,
            history_parent: None,
        })
    }

    fn components(relative: &Path) -> Result<Vec<&OsStr>> {
        let components = relative
            .components()
            .map(|component| match component {
                Component::Normal(component) => Ok(component),
                _ => bail!("artifact-relative path must contain only normal components"),
            })
            .collect::<Result<Vec<_>>>()?;
        ensure!(!components.is_empty(), "artifact-relative path is empty");
        Ok(components)
    }

    fn open_directory(&self, relative: &Path, create: bool) -> Result<File> {
        self.open_directory_tracking_created(relative, create)
            .map(|(directory, _)| directory)
    }

    /// Flush a directory through the pinned artifact namespace. Adaptive
    /// recovery uses this to re-establish rename durability before accepting an
    /// already-visible aggregate generation as complete.
    pub fn sync_directory(&self, relative: &Path) -> Result<()> {
        let directory = if relative.as_os_str().is_empty() {
            self.directory
                .try_clone()
                .context("clone pinned artifact root for durability sync")?
        } else {
            self.open_directory(relative, false)
                .context("open artifact directory for durability sync")?
        };
        directory
            .sync_all()
            .map_err(anyhow::Error::from)
            .map_err(durability_unknown)
    }

    /// [`Self::open_directory`], also reporting the components this call
    /// created, outermost first.
    ///
    /// A caller that creates archive-side parents and then fails must be able
    /// to undo exactly what it created: an empty `run-NNNN` parent tree reads as
    /// an archived run whose artifacts are missing. A walk that fails partway
    /// removes what it created before returning the error.
    fn open_directory_tracking_created(
        &self,
        relative: &Path,
        create: bool,
    ) -> Result<(File, Vec<(std::ffi::OsString, File)>)> {
        self.open_directory_with_durability(relative, create, false)
    }

    /// Establish every journal ancestor before any benchmark can run.
    pub fn ensure_durable_directory(&self, relative: &Path) -> Result<()> {
        self.open_directory_with_durability(relative, true, true)
            .map(drop)
    }

    fn open_directory_with_durability(
        &self,
        relative: &Path,
        create: bool,
        durable: bool,
    ) -> Result<(File, Vec<(std::ffi::OsString, File)>)> {
        let mut directory = self
            .directory
            .try_clone()
            .context("clone pinned artifact root handle")?;
        let mut created = Vec::new();
        let walked = (|| -> Result<File> {
            for component in Self::components(relative)? {
                let disposition = if create { FILE_OPEN_IF } else { FILE_OPEN };
                let (next, information) = windows_nt::open_relative(
                    &directory,
                    component,
                    windows_nt::directory_access(),
                    disposition,
                    FILE_DIRECTORY_FILE,
                    FILE_ATTRIBUTE_DIRECTORY,
                )
                .with_context(|| {
                    format!("open handle-relative artifact directory {component:?}")
                })?;
                windows_nt::ensure_kind(&next, true)
                    .context("validate artifact directory handle")?;
                if durable {
                    next.sync_all().context("sync artifact directory inode")?;
                    directory
                        .sync_all()
                        .context("sync artifact directory parent")?;
                    #[cfg(test)]
                    super::JOURNAL_DURABILITY_EVENTS.with(|events| {
                        events
                            .borrow_mut()
                            .push(format!("directory:{}", component.to_string_lossy()))
                    });
                }
                if information == FILE_CREATED {
                    // Retain the handle so the move can sync this parent after
                    // the rename without re-resolving its name.
                    match next.try_clone() {
                        Ok(retained) => created.push((component.to_os_string(), retained)),
                        Err(error) => {
                            // The directory this call just created is empty;
                            // set its delete disposition on the pinned handle.
                            let _ = windows_nt::delete(&next);
                            return Err(error).context("retain created artifact directory");
                        }
                    }
                }
                directory = next;
            }
            Ok(directory)
        })();
        match walked {
            Ok(directory) => Ok((directory, created)),
            Err(error) => {
                // A walk that failed partway must not leave the parents it had
                // already created.
                self.remove_created_directories(created);
                Err(error)
            }
        }
    }

    /// Best-effort removal of directory components this call created below the
    /// pinned root, deepest first.
    ///
    /// The delete disposition is set on the retained handle that pins each
    /// created directory, and each handle is closed before its parent is
    /// processed so an empty child is gone when the parent is. Windows refuses
    /// a directory that is not empty, so a name another writer has since
    /// populated is left alone. Cleanup never replaces the caller's original
    /// error.
    fn remove_created_directories(&self, created: Vec<(std::ffi::OsString, File)>) {
        for (_, directory) in created.into_iter().rev() {
            let _ = windows_nt::delete(&directory);
            drop(directory);
        }
    }

    fn parent_and_name(&self, relative: &Path, create: bool) -> Result<(File, PathBuf)> {
        self.parent_and_name_tracking_created(relative, create)
            .map(|(parent, name, _)| (parent, name))
    }

    /// [`Self::parent_and_name`], also reporting the parent components this
    /// call created.
    fn parent_and_name_tracking_created(
        &self,
        relative: &Path,
        create: bool,
    ) -> Result<ParentNameAndCreated> {
        let components = Self::components(relative)?;
        let (name, parents) = components
            .split_last()
            .context("artifact-relative path is empty")?;
        let (parent, created) = if parents.is_empty() {
            (
                self.directory
                    .try_clone()
                    .context("clone pinned artifact root handle")?,
                Vec::new(),
            )
        } else {
            self.open_directory_tracking_created(&parents.iter().collect::<PathBuf>(), create)?
        };
        Ok((parent, PathBuf::from(name), created))
    }

    pub fn ensure_directory(&self, relative: &Path) -> Result<()> {
        self.open_directory(relative, true).map(drop)
    }

    pub fn create_history_generation(&self) -> Result<(Self, PathBuf)> {
        let (history, created) =
            self.open_directory_tracking_created(Path::new(".aiperf-history"), true)?;
        if !created.is_empty() {
            // The artifact root names `.aiperf-history`; sync it so a crash
            // after the first nested move cannot lose the history directory
            // that now holds the moved artifact. A filesystem without a
            // directory flush degrades to unknown durability instead of
            // aborting the rotation.
            super::sync_history_name_parent(&self.directory, "artifact root naming history")?;
            #[cfg(test)]
            super::note_history_root_sync();
        }
        for index in 1..=u32::MAX {
            let leaf = format!("run-{index:04}");
            match reserve_private_directory_at(&history, OsStr::new(&leaf)) {
                Ok((directory, strength)) => {
                    if strength == ReservationStrength::ExclusiveCreate {
                        // Say which guarantee was established rather than
                        // implying the no-replace one.
                        tracing::warn!(
                            generation = %leaf,
                            "filesystem has no atomic no-replace directory rename; the history \
                             generation was reserved with an exclusive create"
                        );
                    }
                    return Ok((
                        Self {
                            directory,
                            history_parent: Some(history),
                        },
                        Path::new(".aiperf-history").join(leaf),
                    ));
                }
                Err(PublishError::DestinationExists(_)) => continue,
                Err(error) => return Err(error).context("reserve artifact history generation"),
            }
        }
        bail!("artifact history generation space exhausted")
    }

    /// Sync a newly nonempty generation and the history parent that names it.
    fn sync_history_generation(&self) -> Result<()> {
        self.directory
            .sync_all()
            .context("sync artifact history generation")?;
        if let Some(history_parent) = &self.history_parent {
            super::sync_history_name_parent(history_parent, "artifact history parent")?;
            #[cfg(test)]
            super::note_history_parent_sync();
        }
        Ok(())
    }

    pub fn archive_file(&self, relative: &Path, archive: &Self) -> Result<()> {
        let (parent, name) = self.parent_and_name(relative, false)?;
        let (file, _) = windows_nt::open_relative(
            &parent,
            name.as_os_str(),
            FILE_READ_DATA | FILE_READ_ATTRIBUTES | DELETE_ACCESS | SYNCHRONIZE_ACCESS,
            FILE_OPEN,
            FILE_NON_DIRECTORY_FILE,
            FILE_ATTRIBUTE_NORMAL,
        )
        .context("open archive source handle")?;
        windows_nt::ensure_kind(&file, false)?;
        let (target, destination, created) =
            archive.parent_and_name_tracking_created(relative, true)?;
        let moved = windows_nt::rename_no_replace(&file, &target, destination.as_os_str())
            .with_context(|| format!("archive artifact {}", relative.display()));
        if let Err(error) = moved {
            // The generation keeps its reserved number, but it must not keep an
            // empty parent tree: that reads as an archived run whose artifacts
            // are missing. Release the target handle so the deepest created
            // parent is removed before its parent is processed.
            drop(target);
            archive.remove_created_directories(created);
            return Err(error);
        }
        archive.sync_history_generation()?;
        if created.is_empty() {
            target
                .sync_all()
                .context("sync archived artifact directory")?;
        } else {
            // A nested destination created a chain of parents; each one that
            // gained a child entry must be synced, including the immediate
            // target that names the moved entry.
            super::sync_created_destination_parents(&created)?;
        }
        parent
            .sync_all()
            .context("sync original artifact directory")
    }

    /// Whether `relative` names an existing real directory.
    ///
    /// A missing entry is reported as absent. A substituted non-directory is an
    /// error rather than "absent": the caller rotates what it finds, and a
    /// replacement must not be silently left in place to collide with a
    /// write-once publication later.
    pub fn directory_exists(&self, relative: &Path) -> Result<bool> {
        match self.open_directory(relative, false) {
            Ok(_) => Ok(true),
            Err(error) if is_missing_artifact(&error) => Ok(false),
            Err(error) => Err(error),
        }
    }

    /// Move one whole descendant directory subtree into `archive`, preserving
    /// its internal layout. The directory counterpart of
    /// [`Self::archive_file`], for artifact generations whose write-once
    /// publication unit is a directory rather than a leaf.
    pub fn archive_directory(&self, relative: &Path, archive: &Self) -> Result<()> {
        let (parent, name) = self.parent_and_name(relative, false)?;
        let (directory, _) = windows_nt::open_relative(
            &parent,
            name.as_os_str(),
            FILE_READ_ATTRIBUTES | DELETE_ACCESS | SYNCHRONIZE_ACCESS,
            FILE_OPEN,
            FILE_DIRECTORY_FILE,
            FILE_ATTRIBUTE_DIRECTORY,
        )
        .context("open archive source directory handle")?;
        windows_nt::ensure_kind(&directory, true)?;
        let (target, destination, created) =
            archive.parent_and_name_tracking_created(relative, true)?;
        let moved = windows_nt::rename_no_replace(&directory, &target, destination.as_os_str())
            .with_context(|| format!("archive artifact directory {}", relative.display()));
        if let Err(error) = moved {
            // The generation keeps its reserved number, but it must not keep an
            // empty parent tree: that reads as an archived run whose artifacts
            // are missing. Release the target handle so the deepest created
            // parent is removed before its parent is processed.
            drop(target);
            archive.remove_created_directories(created);
            return Err(error);
        }
        archive.sync_history_generation()?;
        if created.is_empty() {
            target
                .sync_all()
                .context("sync archived artifact directory")?;
        } else {
            // A nested destination created a chain of parents; each one that
            // gained a child entry must be synced, including the immediate
            // target that names the moved entry.
            super::sync_created_destination_parents(&created)?;
        }
        parent
            .sync_all()
            .context("sync original artifact directory")
    }

    pub fn open_file(&self, relative: &Path) -> Result<File> {
        let (parent, name) = self.parent_and_name(relative, false)?;
        let (file, _) = windows_nt::open_relative(
            &parent,
            name.as_os_str(),
            FILE_READ_DATA | FILE_READ_ATTRIBUTES | SYNCHRONIZE_ACCESS,
            FILE_OPEN,
            FILE_NON_DIRECTORY_FILE,
            FILE_ATTRIBUTE_NORMAL,
        )
        .context("open handle-relative artifact file")?;
        windows_nt::ensure_kind(&file, false).context("validate artifact file handle")?;
        Ok(file)
    }

    pub fn read_bounded(&self, relative: &Path, limit: usize) -> Result<Vec<u8>> {
        let mut file = self.open_file(relative)?;
        ensure!(
            file.metadata()?.len() <= limit as u64,
            "artifact {} exceeds the {limit} byte limit",
            relative.display()
        );
        let mut bytes = Vec::new();
        Read::by_ref(&mut file)
            .take(limit as u64 + 1)
            .read_to_end(&mut bytes)
            .context("read bounded handle-relative artifact")?;
        ensure!(
            bytes.len() <= limit,
            "artifact {} exceeds the {limit} byte limit",
            relative.display()
        );
        Ok(bytes)
    }

    pub fn publish_new_atomic(&self, relative: &Path, bytes: &[u8]) -> Result<()> {
        let (parent, destination) = self.parent_and_name(relative, false)?;
        let mut file = create_unique_staging_file(&parent, destination.as_os_str())?;
        if let Err(error) = windows_nt::ensure_kind(&file, false) {
            let _ = windows_nt::delete(&file);
            return Err(error).context("validate artifact staging handle");
        }
        let result = (|| -> Result<()> {
            file.write_all(bytes)
                .context("write handle-relative artifact staging file")?;
            file.sync_all()
                .context("sync handle-relative artifact staging file")?;
            windows_nt::rename_no_replace(&file, &parent, destination.as_os_str())
                .context("publish handle-relative artifact without replacement")
        })();
        if result.is_err() {
            let _ = windows_nt::delete(&file);
        }
        result
    }

    /// Atomically REPLACE one artifact leaf: stage, sync, rename onto the
    /// destination. Unlike [`Self::publish_new_atomic`] the destination may
    /// already exist — the sweep controller rewrites `search_history.json`
    /// after every search iteration.
    pub fn publish_replace_atomic(&self, relative: &Path, bytes: &[u8]) -> Result<()> {
        let (parent, destination) = self.parent_and_name(relative, false)?;
        let mut file = create_unique_staging_file(&parent, destination.as_os_str())?;
        if let Err(error) = windows_nt::ensure_kind(&file, false) {
            let _ = windows_nt::delete(&file);
            return Err(error).context("validate artifact staging handle");
        }
        let result = (|| -> Result<()> {
            file.write_all(bytes)
                .context("write handle-relative artifact staging file")?;
            file.sync_all()
                .context("sync handle-relative artifact staging file")?;
            windows_nt::rename_replace(&file, &parent, destination.as_os_str())
                .context("publish handle-relative artifact with replacement")
        })();
        if result.is_err() {
            let _ = windows_nt::delete(&file);
        }
        result
    }

    pub fn publish_atomic_pair(&self, relative: &Path, files: [(&str, &[u8]); 2]) -> Result<()> {
        let (parent, destination) = self.parent_and_name(relative, false)?;
        for (filename, _) in &files {
            let path = Path::new(filename);
            ensure!(
                matches!(path.components().next(), Some(Component::Normal(_)))
                    && path.components().count() == 1,
                "pair artifact filename must be one normal component"
            );
        }
        let staging = create_unique_pair_staging_directory(&parent)?;
        if let Err(error) = windows_nt::ensure_kind(&staging, true) {
            let _ = windows_nt::delete(&staging);
            return Err(error).context("validate pair staging directory handle");
        }
        let mut is_published = false;
        let result = (|| -> Result<()> {
            for (filename, bytes) in files {
                let (mut file, _) = windows_nt::open_relative(
                    &staging,
                    OsStr::new(filename),
                    windows_nt::writable_file_access(),
                    FILE_CREATE,
                    FILE_NON_DIRECTORY_FILE,
                    FILE_ATTRIBUTE_NORMAL,
                )
                .with_context(|| format!("create handle-relative pair artifact {filename}"))?;
                windows_nt::ensure_kind(&file, false)
                    .context("validate staged pair artifact handle")?;
                file.write_all(bytes)
                    .with_context(|| format!("write staged pair artifact {filename}"))?;
                file.sync_all()
                    .with_context(|| format!("sync staged pair artifact {filename}"))?;
                // Windows cannot rename the staging directory while this child
                // file handle is open. The synced handle closes here.
            }
            staging
                .sync_all()
                .context("sync handle-relative pair staging directory")?;
            windows_nt::rename_no_replace(&staging, &parent, destination.as_os_str())
                .context("atomically publish handle-relative artifact pair")?;
            is_published = true;
            parent
                .sync_all()
                .map_err(anyhow::Error::from)
                .map_err(durability_unknown)
        })();
        if result.is_err() && !is_published {
            for (filename, _) in &files {
                if let Ok((file, _)) = windows_nt::open_relative(
                    &staging,
                    OsStr::new(filename),
                    windows_nt::writable_file_access(),
                    FILE_OPEN,
                    FILE_NON_DIRECTORY_FILE,
                    FILE_ATTRIBUTE_NORMAL,
                ) {
                    let _ = windows_nt::delete(&file);
                }
            }
            let _ = windows_nt::delete(&staging);
        }
        result
    }

    pub(super) fn open_or_create_append_file(&self, relative: &Path) -> Result<(File, bool)> {
        let (parent, name) = self.parent_and_name(relative, false)?;
        let (file, information) = windows_nt::open_relative(
            &parent,
            name.as_os_str(),
            append_file_access(),
            FILE_OPEN_IF,
            FILE_NON_DIRECTORY_FILE,
            FILE_ATTRIBUTE_NORMAL,
        )
        .context("open or create handle-relative append artifact")?;
        if let Err(error) = windows_nt::ensure_kind(&file, false) {
            if information == FILE_CREATED {
                let _ = windows_nt::delete(&file);
            }
            return Err(error).context("validate append artifact handle");
        }
        file.sync_all().context("sync append artifact inode")?;
        super::sync_append_parent(&parent)?;
        Ok((file, information == FILE_CREATED))
    }

    fn open_existing_journal_file(
        &self,
        relative: &Path,
        access: u32,
    ) -> Result<File, aiperf_workloads::resolve::planner::PlannerError> {
        let (parent, name) = self.parent_and_name(relative, false).map_err(|error| {
            aiperf_workloads::resolve::planner::PlannerError::JournalIo(std::io::Error::other(
                error,
            ))
        })?;
        let (file, _) = windows_nt::open_relative(
            &parent,
            name.as_os_str(),
            access,
            FILE_OPEN,
            FILE_NON_DIRECTORY_FILE,
            FILE_ATTRIBUTE_NORMAL,
        )
        .map_err(aiperf_workloads::resolve::planner::PlannerError::JournalIo)?;
        windows_nt::ensure_kind(&file, false)
            .map_err(aiperf_workloads::resolve::planner::PlannerError::JournalIo)?;
        Ok(file)
    }

    /// Truncate a validated torn tail with temporary write-data authority, then
    /// return a new append-only handle for replay and all subsequent appends.
    pub(super) fn recover_planner_journal(
        &self,
        relative: &Path,
        file: File,
        committed_length: u64,
    ) -> Result<File, aiperf_workloads::resolve::planner::PlannerError> {
        let identity = windows_nt::file_identity(&file)
            .map_err(aiperf_workloads::resolve::planner::PlannerError::JournalIo)?;
        let recovery =
            self.open_existing_journal_file(relative, windows_nt::writable_file_access())?;
        if windows_nt::file_identity(&recovery)
            .map_err(aiperf_workloads::resolve::planner::PlannerError::JournalIo)?
            != identity
        {
            return Err(aiperf_workloads::resolve::planner::PlannerError::JournalIo(
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "planner journal changed identity before truncation",
                ),
            ));
        }
        recovery
            .set_len(committed_length)
            .map_err(aiperf_workloads::resolve::planner::PlannerError::JournalIo)?;
        recovery
            .sync_data()
            .map_err(aiperf_workloads::resolve::planner::PlannerError::JournalIo)?;
        drop(recovery);

        let reopened = self.open_existing_journal_file(relative, append_file_access())?;
        if windows_nt::file_identity(&reopened)
            .map_err(aiperf_workloads::resolve::planner::PlannerError::JournalIo)?
            != identity
        {
            return Err(aiperf_workloads::resolve::planner::PlannerError::JournalIo(
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "planner journal changed identity after truncation",
                ),
            ));
        }
        drop(file);
        Ok(reopened)
    }
}

#[cfg(test)]
mod tests {
    use super::super::HISTORY_PARENT_SYNCS;
    use super::*;

    #[test]
    fn a_collision_preserves_the_existing_generation_and_uses_the_next_index() {
        let root = tempfile::tempdir().unwrap();
        let history = root.path().join(".aiperf-history");
        let generation = history.join("run-0001");
        std::fs::create_dir_all(&generation).unwrap();
        std::fs::write(generation.join("artifact"), b"successor").unwrap();
        let source = WindowsArtifactRoot::open(root.path()).unwrap();

        let (_reserved, relative) = source.create_history_generation().unwrap();

        assert_eq!(relative, Path::new(".aiperf-history/run-0002"));
        assert_eq!(
            std::fs::read(generation.join("artifact")).unwrap(),
            b"successor"
        );
    }

    #[test]
    fn artifact_moves_sync_history_parent_for_leaf_and_nested_subtree() {
        let root = tempfile::tempdir().unwrap();
        let source = WindowsArtifactRoot::open(root.path()).unwrap();
        std::fs::write(root.path().join("leaf.txt"), b"leaf").unwrap();
        let (archive, _) = source.create_history_generation().unwrap();
        HISTORY_PARENT_SYNCS.with(|syncs| syncs.set(0));
        source
            .archive_file(Path::new("leaf.txt"), &archive)
            .unwrap();
        HISTORY_PARENT_SYNCS.with(|syncs| assert_eq!(syncs.get(), 1));
        assert_eq!(
            std::fs::read(root.path().join(".aiperf-history/run-0001/leaf.txt")).unwrap(),
            b"leaf"
        );

        std::fs::create_dir_all(root.path().join("nested/tree")).unwrap();
        std::fs::write(root.path().join("nested/tree/artifact.txt"), b"subtree").unwrap();
        let (archive, _) = source.create_history_generation().unwrap();
        HISTORY_PARENT_SYNCS.with(|syncs| syncs.set(0));
        source
            .archive_directory(Path::new("nested/tree"), &archive)
            .unwrap();
        HISTORY_PARENT_SYNCS.with(|syncs| assert_eq!(syncs.get(), 1));
        assert_eq!(
            std::fs::read(
                root.path()
                    .join(".aiperf-history/run-0002/nested/tree/artifact.txt")
            )
            .unwrap(),
            b"subtree"
        );
    }
}
