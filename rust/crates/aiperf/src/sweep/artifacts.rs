// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Capability-safe filesystem access for profile artifacts.

#[cfg(unix)]
use std::io::Write;
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt as _;
use std::path::Path;
#[cfg(unix)]
use std::path::{Component, PathBuf};

#[cfg(unix)]
use aiperf_core::fsio::staged_dir::{
    PublishError, ReservationStrength, reserve_private_directory_at,
};
use aiperf_workloads::resolve::planner::{JournalEvent, PlannerJournal};
use anyhow::{Context, Result};
#[cfg(unix)]
use anyhow::{bail, ensure};

#[cfg(windows)]
mod windows_artifacts;
#[cfg(windows)]
pub use windows_artifacts::WindowsArtifactRoot as PinnedArtifactRoot;

/// Descriptor-pinned access to artifacts owned by one profile invocation.
/// Descendant names are never resolved through an ambient pathname.
#[cfg(any(unix, windows))]
#[derive(Debug, thiserror::Error)]
#[error("durability unknown after aggregate publication")]
struct DurabilityUnknown {
    #[source]
    source: anyhow::Error,
}

#[cfg(any(unix, windows))]
fn durability_unknown(source: anyhow::Error) -> anyhow::Error {
    anyhow::Error::new(DurabilityUnknown { source })
}

#[cfg(any(unix, windows))]
fn is_missing_artifact(error: &anyhow::Error) -> bool {
    error
        .chain()
        .find_map(|cause| cause.downcast_ref::<std::io::Error>())
        .is_some_and(|cause| cause.kind() == std::io::ErrorKind::NotFound)
}

#[cfg(test)]
thread_local! {
    static JOURNAL_DURABILITY_EVENTS: std::cell::RefCell<Vec<String>> = const { std::cell::RefCell::new(Vec::new()) };
    static JOURNAL_FAIL_PARENT_SYNC: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static HISTORY_PARENT_SYNCS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static HISTORY_ROOT_SYNCS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static CREATED_PARENT_SYNCS: std::cell::RefCell<Vec<String>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

#[cfg(test)]
fn note_history_parent_sync() {
    HISTORY_PARENT_SYNCS.with(|syncs| syncs.set(syncs.get() + 1));
}

#[cfg(test)]
fn note_history_root_sync() {
    HISTORY_ROOT_SYNCS.with(|syncs| syncs.set(syncs.get() + 1));
}

#[cfg(test)]
fn note_created_parent_sync(name: &std::ffi::OsStr) {
    CREATED_PARENT_SYNCS.with(|names| names.borrow_mut().push(name.to_string_lossy().into_owned()));
}

#[cfg(any(unix, windows))]
fn sync_append_parent(parent: &std::fs::File) -> Result<()> {
    #[cfg(test)]
    if JOURNAL_FAIL_PARENT_SYNC.with(std::cell::Cell::get) {
        anyhow::bail!("injected journal parent sync failure");
    }
    parent.sync_all().context("sync append artifact parent")?;
    #[cfg(test)]
    JOURNAL_DURABILITY_EVENTS.with(|events| events.borrow_mut().push("append-parent".to_owned()));
    Ok(())
}

/// Sync every destination parent this move created, deepest first.
///
/// A rename makes the moved entry durable only when the directory that now
/// names it is synced. A nested destination creates a chain of parents, so each
/// parent that gained a child entry is synced, starting with the parent that
/// received the moved entry and walking outward to the shallowest created
/// parent. Deepest first is the same order `remove_created_directories` and
/// `sync_history_generation` use, so one crash-ordering rule covers the chain:
/// the directory that names the entry is persisted before the parents that name
/// it. The generation root is synced by the caller's history-generation sync.
///
/// Unlike the two history-name parent syncs, this one has no degraded mode: a
/// directory that names a moved artifact must be durable before the move is
/// reported successful, so any failure here, including an unsupported directory
/// `fsync`, is returned. A rerun that creates `logs/` or `phases/profiling/`
/// inside the generation reaches it on its first nested move.
#[cfg(any(unix, windows))]
fn sync_created_destination_parents(
    created: &[(std::ffi::OsString, std::fs::File)],
) -> anyhow::Result<()> {
    for (name, directory) in created.iter().rev() {
        directory
            .sync_all()
            .with_context(|| format!("sync archived artifact parent {}", name.to_string_lossy()))?;
        #[cfg(test)]
        note_created_parent_sync(name);
    }
    Ok(())
}

/// Whether a directory sync failure means this filesystem cannot `fsync` a
/// directory, rather than an I/O failure.
#[cfg(any(unix, windows))]
fn is_directory_sync_unsupported(error: &std::io::Error) -> bool {
    let Some(code) = error.raw_os_error() else {
        return false;
    };
    #[cfg(unix)]
    {
        // EINVAL: the filesystem does not implement the operation.
        [libc::EINVAL, libc::ENOTSUP, libc::EOPNOTSUPP].contains(&code)
    }
    #[cfg(windows)]
    {
        // ERROR_INVALID_FUNCTION (1) / ERROR_NOT_SUPPORTED (50): the
        // filesystem does not implement a directory flush.
        [1, 50].contains(&code)
    }
}

/// Sync a directory that names a history entry, tolerating a filesystem without
/// directory `fsync`.
///
/// Exactly two syncs degrade this way: the artifact-root sync that makes a newly
/// created `.aiperf-history` durable, and the history-parent sync that makes a
/// nonempty generation durable. `fsync` on a directory is not universal (some
/// network and FUSE filesystems answer `EINVAL`/`EOPNOTSUPP`), so an unsupported
/// answer degrades history-name durability to unknown and is announced at WARN
/// instead of aborting a rotation that otherwise works; any other failure,
/// including `EIO` and `ENOSPC`, is still returned.
///
/// Every other directory sync on this path stays fatal and is reported: the
/// nonempty generation root and the moved artifact's original parent (in
/// `sync_history_generation` and `archive_file`), and every nested destination
/// parent a move created (in `sync_created_destination_parents`). Neither
/// reservation path syncs the final parent: an empty generation defers name
/// durability to the first artifact move.
#[cfg(any(unix, windows))]
fn sync_history_name_parent(directory: &std::fs::File, what: &str) -> anyhow::Result<()> {
    match directory.sync_all() {
        Ok(()) => Ok(()),
        Err(error) if is_directory_sync_unsupported(&error) => {
            tracing::warn!(
                directory = what,
                error = %error,
                "filesystem cannot sync a directory; history name durability is unknown"
            );
            Ok(())
        }
        Err(error) => Err(error).with_context(|| format!("sync {what}")),
    }
}

#[cfg(unix)]
pub struct PinnedArtifactRoot {
    directory: std::fs::File,
    history_parent: Option<std::fs::File>,
}

#[cfg(unix)]
struct UnixNamedEntryCleanup<'a> {
    parent: &'a std::fs::File,
    entry: &'a std::fs::File,
    name: std::ffi::CString,
    child_names: Vec<std::ffi::CString>,
    is_directory: bool,
    is_armed: bool,
}

#[cfg(unix)]
impl<'a> UnixNamedEntryCleanup<'a> {
    fn new(
        parent: &'a std::fs::File,
        entry: &'a std::fs::File,
        name: std::ffi::CString,
        child_names: Vec<std::ffi::CString>,
        is_directory: bool,
    ) -> Self {
        Self {
            parent,
            entry,
            name,
            child_names,
            is_directory,
            is_armed: true,
        }
    }

    fn disarm(&mut self) {
        self.is_armed = false;
    }
}

#[cfg(unix)]
impl Drop for UnixNamedEntryCleanup<'_> {
    fn drop(&mut self) {
        use std::os::fd::AsRawFd;

        if !self.is_armed {
            return;
        }
        for name in &self.child_names {
            // SAFETY: cleanup is relative to the descriptor-pinned directory.
            unsafe { libc::unlinkat(self.entry.as_raw_fd(), name.as_ptr(), 0) };
        }
        if !unix_named_entry_matches(self.parent, &self.name, self.entry, self.is_directory) {
            return;
        }
        let flags = if self.is_directory {
            libc::AT_REMOVEDIR
        } else {
            0
        };
        // SAFETY: this is best-effort pre-commit cleanup in the trusted
        // run-owned namespace. A detected replacement is retained.
        unsafe { libc::unlinkat(self.parent.as_raw_fd(), self.name.as_ptr(), flags) };
    }
}

#[cfg(unix)]
fn unix_named_entry_matches(
    parent: &std::fs::File,
    name: &std::ffi::CStr,
    expected: &std::fs::File,
    is_directory: bool,
) -> bool {
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
    use std::os::unix::fs::MetadataExt;

    let kind_flags = if is_directory {
        libc::O_DIRECTORY
    } else {
        libc::O_NONBLOCK
    };
    // SAFETY: parent and name remain live, and a successful openat returns a
    // new descriptor which is adopted exactly once below.
    let descriptor = unsafe {
        libc::openat(
            parent.as_raw_fd(),
            name.as_ptr(),
            libc::O_RDONLY | libc::O_CLOEXEC | libc::O_NOFOLLOW | kind_flags,
        )
    };
    if descriptor < 0 {
        return false;
    }
    // SAFETY: the successful openat descriptor is uniquely owned.
    let named = std::fs::File::from(unsafe { OwnedFd::from_raw_fd(descriptor) });
    let Ok(expected) = expected.metadata() else {
        return false;
    };
    let Ok(named) = named.metadata() else {
        return false;
    };
    expected.dev() == named.dev() && expected.ino() == named.ino()
}

#[cfg(unix)]
impl PinnedArtifactRoot {
    pub fn open(path: &Path) -> Result<Self> {
        use std::os::unix::fs::OpenOptionsExt;

        let mut options = std::fs::OpenOptions::new();
        options
            .read(true)
            .custom_flags(libc::O_CLOEXEC | libc::O_DIRECTORY | libc::O_NOFOLLOW);
        let directory = options
            .open(path)
            .with_context(|| format!("open pinned artifact root {}", path.display()))?;
        Ok(Self {
            directory,
            history_parent: None,
        })
    }

    fn components<'a>(&self, relative: &'a Path) -> Result<Vec<&'a std::ffi::OsStr>> {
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

    fn open_directory(&self, relative: &Path, create: bool) -> Result<std::fs::File> {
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
    ) -> Result<(std::fs::File, Vec<(std::ffi::OsString, std::fs::File)>)> {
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
    ) -> Result<(std::fs::File, Vec<(std::ffi::OsString, std::fs::File)>)> {
        use std::ffi::CString;
        use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
        use std::os::unix::ffi::OsStrExt;

        let mut directory = self
            .directory
            .try_clone()
            .context("clone pinned artifact root")?;
        let mut created = Vec::new();
        let walked = (|| -> Result<std::fs::File> {
            for component in self.components(relative)? {
                let name = CString::new(component.as_bytes())
                    .context("artifact directory component contains NUL")?;
                let mut created_now = false;
                if create {
                    // SAFETY: both arguments are live for the duration of mkdirat.
                    let result =
                        unsafe { libc::mkdirat(directory.as_raw_fd(), name.as_ptr(), 0o700) };
                    if result < 0 {
                        let error = std::io::Error::last_os_error();
                        if error.kind() != std::io::ErrorKind::AlreadyExists {
                            return Err(error)
                                .context("create descriptor-relative artifact directory");
                        }
                    } else {
                        created_now = true;
                    }
                }
                // SAFETY: directory is live and name is one NUL-terminated component.
                let descriptor = unsafe {
                    libc::openat(
                        directory.as_raw_fd(),
                        name.as_ptr(),
                        libc::O_RDONLY | libc::O_CLOEXEC | libc::O_DIRECTORY | libc::O_NOFOLLOW,
                    )
                };
                if descriptor < 0 {
                    let error = std::io::Error::last_os_error();
                    if created_now {
                        // SAFETY: a retained parent descriptor and a checked
                        // single component; AT_REMOVEDIR removes only an empty
                        // directory.
                        unsafe {
                            libc::unlinkat(
                                directory.as_raw_fd(),
                                name.as_ptr(),
                                libc::AT_REMOVEDIR,
                            );
                        }
                    }
                    return Err(error).context("open descriptor-relative artifact directory");
                }
                // SAFETY: a successful openat returns a uniquely owned descriptor.
                let child = std::fs::File::from(unsafe { OwnedFd::from_raw_fd(descriptor) });
                if durable {
                    // Persist the child inode before the directory entry that
                    // names it. Repeat on existing entries: an earlier failed
                    // sync may have left a visible but non-durable directory.
                    child.sync_all().context("sync artifact directory inode")?;
                    directory
                        .sync_all()
                        .context("sync artifact directory parent")?;
                    #[cfg(test)]
                    JOURNAL_DURABILITY_EVENTS.with(|events| {
                        events
                            .borrow_mut()
                            .push(format!("directory:{}", component.to_string_lossy()))
                    });
                }
                if created_now {
                    // Retain the descriptor so the move can sync this parent
                    // after the rename without re-resolving its name.
                    match child.try_clone() {
                        Ok(retained) => created.push((component.to_os_string(), retained)),
                        Err(error) => {
                            // SAFETY: as above; the directory this call just
                            // created is empty and is removed by name.
                            unsafe {
                                libc::unlinkat(
                                    directory.as_raw_fd(),
                                    name.as_ptr(),
                                    libc::AT_REMOVEDIR,
                                );
                            }
                            return Err(error).context("retain created artifact directory");
                        }
                    }
                }
                directory = child;
            }
            Ok(directory)
        })();
        match walked {
            Ok(directory) => Ok((directory, created)),
            Err(error) => {
                // A walk that failed partway must not leave the parents it had
                // already created.
                self.remove_created_directories(&created);
                Err(error)
            }
        }
    }

    /// Best-effort removal of directory components this call created below the
    /// pinned root, deepest first.
    ///
    /// `AT_REMOVEDIR` removes only an empty directory, so a name another writer
    /// has since populated — including one that already holds a moved subtree —
    /// is left alone. Cleanup never replaces the caller's original error.
    fn remove_created_directories(&self, created: &[(std::ffi::OsString, std::fs::File)]) {
        use std::ffi::CString;
        use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
        use std::os::unix::ffi::OsStrExt;

        let Ok(mut directory) = self.directory.try_clone() else {
            return;
        };
        let mut chain: Vec<(std::fs::File, CString)> = Vec::with_capacity(created.len());
        for (component, _) in created {
            let Ok(name) = CString::new(component.as_bytes()) else {
                break;
            };
            // SAFETY: directory is live and name is one NUL-terminated component.
            let descriptor = unsafe {
                libc::openat(
                    directory.as_raw_fd(),
                    name.as_ptr(),
                    libc::O_RDONLY | libc::O_CLOEXEC | libc::O_DIRECTORY | libc::O_NOFOLLOW,
                )
            };
            if descriptor < 0 {
                break;
            }
            // SAFETY: a successful openat returns a uniquely owned descriptor.
            let child = std::fs::File::from(unsafe { OwnedFd::from_raw_fd(descriptor) });
            chain.push((directory, name));
            directory = child;
        }
        for (parent, name) in chain.iter().rev() {
            // SAFETY: a retained parent descriptor and a checked single
            // component; `AT_REMOVEDIR` removes only an empty directory.
            unsafe { libc::unlinkat(parent.as_raw_fd(), name.as_ptr(), libc::AT_REMOVEDIR) };
        }
    }

    pub fn ensure_directory(&self, relative: &Path) -> Result<()> {
        self.open_directory(relative, true).map(drop)
    }

    /// Reserve a fresh history generation without following or replacing names.
    ///
    /// Staging and the no-replace publication are shared with `aiperf_core::fsio`.
    /// Failure before publication can retain hidden staging but never the empty
    /// generation name. Neither reservation path syncs the final parent, so the
    /// create is the last step that can fail after the name is published; a
    /// create step that fails there removes the still-empty generation, and no
    /// post-publication failure can strand `run-NNNN`.
    pub fn create_history_generation(&self) -> Result<(Self, PathBuf)> {
        let (history, created) =
            self.open_directory_tracking_created(Path::new(".aiperf-history"), true)?;
        if !created.is_empty() {
            // The artifact root names `.aiperf-history`; sync it so a crash
            // after the first nested move cannot lose the history directory
            // that now holds the moved artifact. A filesystem without a
            // directory fsync degrades to unknown durability instead of
            // aborting the rotation.
            sync_history_name_parent(&self.directory, "artifact root naming history")?;
            #[cfg(test)]
            note_history_root_sync();
        }
        for index in 1..=u32::MAX {
            let leaf = format!("run-{index:04}");
            match reserve_private_directory_at(&history, std::ffi::OsStr::new(&leaf)) {
                Ok((directory, strength)) => {
                    if strength == ReservationStrength::ExclusiveCreate {
                        // The exclusive create is the compatible reservation on
                        // filesystems without a directory no-replace rename; say
                        // so rather than implying the stronger guarantee.
                        tracing::warn!(
                            generation = %leaf,
                            "filesystem has no atomic no-replace directory rename; the history \
                             generation was reserved with an exclusive create"
                        );
                    }
                    let relative = Path::new(".aiperf-history").join(leaf);
                    return Ok((
                        Self {
                            directory,
                            history_parent: Some(history),
                        },
                        relative,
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
            sync_history_name_parent(history_parent, "artifact history parent")?;
            #[cfg(test)]
            note_history_parent_sync();
        }
        Ok(())
    }

    /// Move one regular leaf, preserving descendant directories and unknown files.
    pub fn archive_file(&self, relative: &Path, archive: &Self) -> Result<()> {
        use std::ffi::CString;
        use std::os::fd::AsRawFd;
        use std::os::unix::ffi::OsStrExt;

        let file = self.open_file(relative)?;
        let components = self.components(relative)?;
        let (leaf, parents) = components.split_last().context("empty artifact path")?;
        let parent = if parents.is_empty() {
            self.directory.try_clone()?
        } else {
            self.open_directory(&parents.iter().collect::<PathBuf>(), false)?
        };
        let (target, created) = if parents.is_empty() {
            (archive.directory.try_clone()?, Vec::new())
        } else {
            archive.open_directory_tracking_created(&parents.iter().collect::<PathBuf>(), true)?
        };
        let name = CString::new(leaf.as_bytes()).context("artifact leaf contains NUL")?;
        let moved = (|| -> Result<()> {
            ensure!(
                unix_named_entry_matches(&parent, &name, &file, false),
                "artifact changed before archival"
            );
            renameat_noreplace(parent.as_raw_fd(), &name, target.as_raw_fd(), &name)
                .with_context(|| format!("archive artifact {}", relative.display()))
        })();
        if moved.is_err() {
            // The generation keeps its reserved number, but it must not keep an
            // empty parent tree: that reads as an archived run whose artifacts
            // are missing.
            archive.remove_created_directories(&created);
        }
        moved?;
        archive.sync_history_generation()?;
        if created.is_empty() {
            target
                .sync_all()
                .context("sync archived artifact directory")?;
        } else {
            // A nested destination created a chain of parents; each one that
            // gained a child entry must be synced, including the immediate
            // target that names the moved entry.
            sync_created_destination_parents(&created)?;
        }
        parent
            .sync_all()
            .context("sync original artifact directory")
    }

    /// Whether `relative` names an existing real directory.
    ///
    /// A missing entry is reported as absent. A symlink or a non-directory is
    /// an error rather than "absent": the caller rotates what it finds, and a
    /// substituted entry must not be silently left in place to collide with a
    /// write-once publication later.
    pub fn directory_exists(&self, relative: &Path) -> Result<bool> {
        match self.open_directory(relative, false) {
            Ok(_) => Ok(true),
            Err(error) if is_missing_artifact(&error) => Ok(false),
            Err(error) => Err(error),
        }
    }

    /// Move one whole descendant directory subtree into `archive`, preserving
    /// its internal layout.
    ///
    /// This is the directory counterpart of [`Self::archive_file`], for
    /// artifact generations whose write-once publication unit is a directory
    /// rather than a leaf. The no-follow open proves the entry is a real
    /// directory; the no-replace rename never overwrites an archive entry.
    pub fn archive_directory(&self, relative: &Path, archive: &Self) -> Result<()> {
        use std::ffi::CString;
        use std::os::fd::AsRawFd;
        use std::os::unix::ffi::OsStrExt;

        let directory = self.open_directory(relative, false)?;
        let components = self.components(relative)?;
        let (leaf, parents) = components.split_last().context("empty artifact path")?;
        let parent = if parents.is_empty() {
            self.directory.try_clone()?
        } else {
            self.open_directory(&parents.iter().collect::<PathBuf>(), false)?
        };
        let (target, created) = if parents.is_empty() {
            (archive.directory.try_clone()?, Vec::new())
        } else {
            archive.open_directory_tracking_created(&parents.iter().collect::<PathBuf>(), true)?
        };
        let name = CString::new(leaf.as_bytes()).context("artifact leaf contains NUL")?;
        let moved = (|| -> Result<()> {
            ensure!(
                unix_named_entry_matches(&parent, &name, &directory, true),
                "artifact directory changed before archival"
            );
            renameat_noreplace(parent.as_raw_fd(), &name, target.as_raw_fd(), &name)
                .with_context(|| format!("archive artifact directory {}", relative.display()))
        })();
        if moved.is_err() {
            // The generation keeps its reserved number, but it must not keep an
            // empty parent tree: that reads as an archived run whose artifacts
            // are missing.
            archive.remove_created_directories(&created);
        }
        moved?;
        archive.sync_history_generation()?;
        if created.is_empty() {
            target
                .sync_all()
                .context("sync archived artifact directory")?;
        } else {
            // A nested destination created a chain of parents; each one that
            // gained a child entry must be synced, including the immediate
            // target that names the moved entry.
            sync_created_destination_parents(&created)?;
        }
        parent
            .sync_all()
            .context("sync original artifact directory")
    }

    pub fn open_file(&self, relative: &Path) -> Result<std::fs::File> {
        use std::ffi::CString;
        use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
        use std::os::unix::ffi::OsStrExt;

        let components = self.components(relative)?;
        let (name, parents) = components
            .split_last()
            .context("artifact-relative file path is empty")?;
        let parent = if parents.is_empty() {
            self.directory
                .try_clone()
                .context("clone pinned artifact root")?
        } else {
            let parent = parents.iter().collect::<PathBuf>();
            self.open_directory(&parent, false)?
        };
        let name = CString::new(name.as_bytes()).context("artifact filename contains NUL")?;
        // O_NONBLOCK makes opening a hostile FIFO/device non-blocking; fstat below
        // then rejects everything except a regular file.
        // SAFETY: parent is live and name is one NUL-terminated component.
        let descriptor = unsafe {
            libc::openat(
                parent.as_raw_fd(),
                name.as_ptr(),
                libc::O_RDONLY | libc::O_CLOEXEC | libc::O_NOFOLLOW | libc::O_NONBLOCK,
            )
        };
        if descriptor < 0 {
            return Err(std::io::Error::last_os_error())
                .context("open descriptor-relative artifact file");
        }
        // SAFETY: a successful openat returns a uniquely owned descriptor.
        let file = std::fs::File::from(unsafe { OwnedFd::from_raw_fd(descriptor) });
        ensure!(file.metadata()?.is_file(), "artifact is not a regular file");
        Ok(file)
    }

    pub fn read_bounded(&self, relative: &Path, limit: usize) -> Result<Vec<u8>> {
        use aiperf_core::fsio::artifact_file::BoundedReadError;
        use aiperf_core::fsio::artifact_file::read_open_file_bounded;
        let file = self.open_file(relative)?;
        read_open_file_bounded(file, limit as u64).map_err(|error| match error {
            BoundedReadError::TooLarge { .. } => anyhow::anyhow!(
                "artifact {} exceeds the {limit} byte limit",
                relative.display()
            ),
            BoundedReadError::SizeChanged => anyhow::anyhow!(
                "artifact {} changed size while being read",
                relative.display()
            ),
            BoundedReadError::Metadata(error) => error.into(),
            BoundedReadError::Open(error) | BoundedReadError::Read(error) => {
                anyhow::Error::new(error).context("read bounded descriptor-relative artifact")
            }
        })
    }

    pub fn publish_new_atomic(&self, relative: &Path, bytes: &[u8]) -> Result<()> {
        use std::ffi::CString;
        use std::os::fd::AsRawFd;
        use std::os::unix::ffi::OsStrExt;

        let components = self.components(relative)?;
        let (name, parents) = components
            .split_last()
            .context("artifact-relative output path is empty")?;
        let parent = if parents.is_empty() {
            self.directory
                .try_clone()
                .context("clone pinned artifact root")?
        } else {
            let parent = parents.iter().collect::<PathBuf>();
            self.open_directory(&parent, false)?
        };
        let destination =
            CString::new(name.as_bytes()).context("artifact filename contains NUL")?;
        let (temporary, mut file) = create_unique_staging_file(&parent, name)?;
        let result = (|| -> Result<()> {
            file.write_all(bytes)
                .context("write artifact staging file")?;
            file.sync_all().context("sync artifact staging file")?;
            // linkat without replacement is the atomic publication point. It
            // refuses an existing regular file, symlink, or raced destination.
            // SAFETY: all descriptors and C strings remain live through the call.
            let linked = unsafe {
                libc::linkat(
                    parent.as_raw_fd(),
                    temporary.as_ptr(),
                    parent.as_raw_fd(),
                    destination.as_ptr(),
                    0,
                )
            };
            if linked < 0 {
                return Err(std::io::Error::last_os_error())
                    .context("publish descriptor-relative artifact");
            }
            parent.sync_all().context("sync artifact parent directory")
        })();
        // SAFETY: parent is live and temporary names only our unique staging inode.
        unsafe { libc::unlinkat(parent.as_raw_fd(), temporary.as_ptr(), 0) };
        result
    }

    /// Atomically REPLACE one artifact leaf: stage, sync, rename onto the
    /// destination. Unlike [`Self::publish_new_atomic`] the destination may
    /// already exist — the sweep controller rewrites `search_history.json`
    /// after every search iteration.
    pub fn publish_replace_atomic(&self, relative: &Path, bytes: &[u8]) -> Result<()> {
        use std::ffi::CString;
        use std::os::fd::AsRawFd;
        use std::os::unix::ffi::OsStrExt;

        let components = self.components(relative)?;
        let (name, parents) = components
            .split_last()
            .context("artifact-relative output path is empty")?;
        let parent = if parents.is_empty() {
            self.directory
                .try_clone()
                .context("clone pinned artifact root")?
        } else {
            let parent = parents.iter().collect::<PathBuf>();
            self.open_directory(&parent, false)?
        };
        let destination =
            CString::new(name.as_bytes()).context("artifact filename contains NUL")?;
        let (temporary, mut file) = create_unique_staging_file(&parent, name)?;
        let result = (|| -> Result<()> {
            file.write_all(bytes)
                .context("write artifact staging file")?;
            file.sync_all().context("sync artifact staging file")?;
            // Plain renameat is the atomic replacement point: it substitutes
            // the staged inode for any existing destination leaf without
            // following it.
            renameat_replace(parent.as_raw_fd(), &temporary, &destination)
                .context("publish descriptor-relative artifact")?;
            parent.sync_all().context("sync artifact parent directory")
        })();
        // SAFETY: parent is live and temporary names only our unique staging inode.
        unsafe { libc::unlinkat(parent.as_raw_fd(), temporary.as_ptr(), 0) };
        result
    }

    pub fn publish_atomic_pair(&self, relative: &Path, files: [(&str, &[u8]); 2]) -> Result<()> {
        self.publish_atomic_pair_with_hooks(relative, files, || Ok(()), || Ok(()))
    }

    #[cfg(test)]
    fn publish_atomic_pair_with_post_commit<F>(
        &self,
        relative: &Path,
        files: [(&str, &[u8]); 2],
        after_commit: F,
    ) -> Result<()>
    where
        F: FnOnce() -> Result<()>,
    {
        self.publish_atomic_pair_with_hooks(relative, files, || Ok(()), after_commit)
    }

    fn publish_atomic_pair_with_hooks<F, G>(
        &self,
        relative: &Path,
        files: [(&str, &[u8]); 2],
        before_publication: F,
        after_commit: G,
    ) -> Result<()>
    where
        F: FnOnce() -> Result<()>,
        G: FnOnce() -> Result<()>,
    {
        use std::ffi::CString;
        use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
        use std::os::unix::ffi::OsStrExt;

        let components = self.components(relative)?;
        let (destination, parents) = components
            .split_last()
            .context("artifact-relative pair directory is empty")?;
        let parent = if parents.is_empty() {
            self.directory
                .try_clone()
                .context("clone pinned artifact root")?
        } else {
            let parent = parents.iter().collect::<PathBuf>();
            self.open_directory(&parent, false)?
        };
        let destination =
            CString::new(destination.as_bytes()).context("pair directory name contains NUL")?;
        let names = files.each_ref().map(|(name, _)| -> Result<CString> {
            let path = Path::new(name);
            ensure!(
                matches!(path.components().next(), Some(Component::Normal(_)))
                    && path.components().count() == 1,
                "pair artifact filename must be one normal component"
            );
            CString::new(name.as_bytes()).context("pair artifact filename contains NUL")
        });
        let [first_name, second_name] = names;
        let names = [first_name?, second_name?];
        let staging_name = create_unique_pair_staging_directory(&parent)?;
        // SAFETY: parent and staging name remain live and mkdirat just created
        // this directory without following a descendant link.
        let staging_descriptor = unsafe {
            libc::openat(
                parent.as_raw_fd(),
                staging_name.as_ptr(),
                libc::O_RDONLY | libc::O_CLOEXEC | libc::O_DIRECTORY | libc::O_NOFOLLOW,
            )
        };
        if staging_descriptor < 0 {
            let error = std::io::Error::last_os_error();
            return Err(error).context("open descriptor-relative pair staging directory");
        }
        // SAFETY: a successful openat returns one uniquely owned descriptor.
        let staging = std::fs::File::from(unsafe { OwnedFd::from_raw_fd(staging_descriptor) });
        let mut staging_cleanup = UnixNamedEntryCleanup::new(
            &parent,
            &staging,
            staging_name.clone(),
            names.to_vec(),
            true,
        );
        for ((_, bytes), name) in files.iter().zip(names.iter()) {
            // SAFETY: staging and each single-component filename remain live.
            let descriptor = unsafe {
                libc::openat(
                    staging.as_raw_fd(),
                    name.as_ptr(),
                    libc::O_WRONLY
                        | libc::O_CREAT
                        | libc::O_EXCL
                        | libc::O_CLOEXEC
                        | libc::O_NOFOLLOW,
                    0o600,
                )
            };
            if descriptor < 0 {
                return Err(std::io::Error::last_os_error())
                    .context("create descriptor-relative staged pair artifact");
            }
            // SAFETY: a successful openat returns one uniquely owned descriptor.
            let mut file = std::fs::File::from(unsafe { OwnedFd::from_raw_fd(descriptor) });
            file.write_all(bytes)
                .context("write descriptor-relative staged pair artifact")?;
            file.sync_all()
                .context("sync descriptor-relative staged pair artifact")?;
        }
        staging
            .sync_all()
            .context("sync descriptor-relative pair staging directory")?;
        before_publication()?;
        renameat_noreplace(
            parent.as_raw_fd(),
            &staging_name,
            parent.as_raw_fd(),
            &destination,
        )
        .with_context(|| {
            // The refusal below names only the leaf, so the artifact-relative
            // path is added here to make the message locatable.
            format!(
                "atomically publish descriptor-relative artifact pair {}",
                relative.display()
            )
        })?;
        // The public directory now names the complete generation. Never let a
        // later error delete it: parent-directory fsync is post-commit and can
        // only establish durability, not safely undo the visible rename.
        staging_cleanup.disarm();
        after_commit().map_err(durability_unknown)?;
        parent
            .sync_all()
            .map_err(anyhow::Error::from)
            .map_err(durability_unknown)
    }

    pub(crate) fn open_or_create_append_file(
        &self,
        relative: &Path,
    ) -> Result<(std::fs::File, bool)> {
        use std::ffi::CString;
        use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
        use std::os::unix::ffi::OsStrExt;

        let components = self.components(relative)?;
        let (name, parents) = components
            .split_last()
            .context("artifact-relative append path is empty")?;
        let parent = if parents.is_empty() {
            self.directory
                .try_clone()
                .context("clone pinned artifact root")?
        } else {
            let parent = parents.iter().collect::<PathBuf>();
            self.open_directory(&parent, false)?
        };
        let name = CString::new(name.as_bytes()).context("artifact filename contains NUL")?;
        let create_flags = libc::O_RDWR
            | libc::O_APPEND
            | libc::O_CREAT
            | libc::O_EXCL
            | libc::O_CLOEXEC
            | libc::O_NOFOLLOW;
        // SAFETY: parent is live and name is one NUL-terminated component.
        let mut descriptor =
            unsafe { libc::openat(parent.as_raw_fd(), name.as_ptr(), create_flags, 0o600) };
        let created = descriptor >= 0;
        if descriptor < 0 {
            let error = std::io::Error::last_os_error();
            if error.kind() != std::io::ErrorKind::AlreadyExists {
                return Err(error).context("create descriptor-relative append artifact");
            }
            // SAFETY: parent is live and name is one NUL-terminated component.
            descriptor = unsafe {
                libc::openat(
                    parent.as_raw_fd(),
                    name.as_ptr(),
                    libc::O_RDWR
                        | libc::O_APPEND
                        | libc::O_CLOEXEC
                        | libc::O_NOFOLLOW
                        | libc::O_NONBLOCK,
                )
            };
            if descriptor < 0 {
                return Err(std::io::Error::last_os_error())
                    .context("open descriptor-relative append artifact");
            }
        }
        // SAFETY: a successful openat returns a uniquely owned descriptor.
        let file = std::fs::File::from(unsafe { OwnedFd::from_raw_fd(descriptor) });
        ensure!(
            file.metadata()?.is_file(),
            "append artifact is not a regular file"
        );
        // Returning this capability admits journal appends and benchmark
        // effects. Persist the inode and its name first, including on reopen
        // after an earlier failed directory sync.
        file.sync_all().context("sync append artifact inode")?;
        sync_append_parent(&parent)?;
        Ok((file, created))
    }
}

/// Exclusively create an owner-private staging file beside `leaf` under a
/// collision-checked `pid-ordinal` name.
#[cfg(unix)]
fn create_unique_staging_file(
    parent: &std::fs::File,
    leaf: &std::ffi::OsStr,
) -> Result<(std::ffi::CString, std::fs::File)> {
    use std::ffi::CString;
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};

    let (name, file) =
        aiperf_core::fsio::staging_name::create_staged(&leaf.to_string_lossy(), |name| {
            let name = CString::new(name).map_err(std::io::Error::other)?;
            // SAFETY: parent is live and name is a single NUL-terminated component.
            let descriptor = unsafe {
                libc::openat(
                    parent.as_raw_fd(),
                    name.as_ptr(),
                    libc::O_WRONLY
                        | libc::O_CREAT
                        | libc::O_EXCL
                        | libc::O_CLOEXEC
                        | libc::O_NOFOLLOW,
                    0o600,
                )
            };
            if descriptor < 0 {
                return Err(std::io::Error::last_os_error());
            }
            // SAFETY: a successful openat returns a uniquely owned descriptor.
            Ok(std::fs::File::from(unsafe {
                OwnedFd::from_raw_fd(descriptor)
            }))
        })
        .context("create descriptor-relative artifact staging file")?;
    let name = CString::new(name).context("temporary artifact name contains NUL")?;
    Ok((name, file))
}

/// Exclusively create the owner-private pair staging directory under a
/// collision-checked `pid-ordinal` name.
#[cfg(unix)]
fn create_unique_pair_staging_directory(parent: &std::fs::File) -> Result<std::ffi::CString> {
    use std::ffi::CString;
    use std::os::fd::AsRawFd;

    let (name, ()) = aiperf_core::fsio::staging_name::create_staged("aggregate.staging", |name| {
        let name = CString::new(name).map_err(std::io::Error::other)?;
        // SAFETY: parent and the single-component staging name remain live.
        let created = unsafe { libc::mkdirat(parent.as_raw_fd(), name.as_ptr(), 0o700) };
        if created < 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(())
    })
    .context("create descriptor-relative pair staging directory")?;
    CString::new(name).context("pair staging directory name contains NUL")
}

#[cfg(unix)]
fn renameat_replace(
    parent: std::os::fd::RawFd,
    source: &std::ffi::CStr,
    destination: &std::ffi::CStr,
) -> std::io::Result<()> {
    // SAFETY: both names are single-component C strings and parent is live.
    // Plain renameat substitutes the staged leaf for any existing destination
    // without following it.
    let result = unsafe { libc::renameat(parent, source.as_ptr(), parent, destination.as_ptr()) };
    if result == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

#[cfg(target_os = "linux")]
fn renameat_noreplace(
    parent: std::os::fd::RawFd,
    source: &std::ffi::CStr,
    destination_parent: std::os::fd::RawFd,
    destination: &std::ffi::CStr,
) -> std::io::Result<()> {
    // SAFETY: both names are single-component C strings and parent is live.
    let result = unsafe {
        libc::renameat2(
            parent,
            source.as_ptr(),
            destination_parent,
            destination.as_ptr(),
            libc::RENAME_NOREPLACE,
        )
    };
    finish_noreplace_rename(
        if result == 0 {
            Ok(())
        } else {
            Err(std::io::Error::last_os_error())
        },
        parent,
        source,
        destination_parent,
        destination,
    )
}

#[cfg(target_os = "linux")]
fn finish_noreplace_rename(
    result: std::io::Result<()>,
    parent: std::os::fd::RawFd,
    source: &std::ffi::CStr,
    destination_parent: std::os::fd::RawFd,
    destination: &std::ffi::CStr,
) -> std::io::Result<()> {
    use std::os::unix::ffi::OsStrExt;

    match result {
        Ok(()) => return Ok(()),
        Err(error) if aiperf_core::fsio::artifact_file::is_noreplace_unsupported(&error) => {}
        Err(error) => return Err(error),
    }
    // NFS rejects RENAME_NOREPLACE with EINVAL. linkat retains destination
    // exclusivity for regular leaves; directories still fail rather than use a
    // replacing rename. The two-step move can retain both names after failure.
    let expected = match named_regular_identity(parent, source) {
        Ok(expected) => expected,
        Err(error) => {
            // Only a directory is known to have no fallback, and only it should
            // be reported as a filesystem limit. Checking the type directly
            // avoids inferring it from the error kind, which is broad enough to
            // catch an unrelated failure.
            if named_entry_is_directory(parent, source) {
                return Err(
                    aiperf_core::fsio::artifact_file::no_replace_directory_unsupported(
                        Path::new(std::ffi::OsStr::from_bytes(destination.to_bytes())),
                        &error,
                    ),
                );
            }
            return Err(error);
        }
    };
    // SAFETY: both parent descriptors and single-component names remain live.
    if unsafe {
        libc::linkat(
            parent,
            source.as_ptr(),
            destination_parent,
            destination.as_ptr(),
            0,
        )
    } < 0
    {
        return Err(std::io::Error::last_os_error());
    }
    if named_regular_identity(destination_parent, destination)? != expected
        || named_regular_identity(parent, source)? != expected
    {
        return Err(std::io::Error::other(
            "archive leaf changed after fallback link; both names retained",
        ));
    }
    // SAFETY: unlink is source-relative; never roll back a mutable destination.
    if unsafe { libc::unlinkat(parent, source.as_ptr(), 0) } < 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

/// Whether `name` under `parent` is a directory, without following a symlink.
#[cfg(target_os = "linux")]
fn named_entry_is_directory(parent: std::os::fd::RawFd, name: &std::ffi::CStr) -> bool {
    let mut metadata = std::mem::MaybeUninit::<libc::stat>::uninit();
    // SAFETY: live parent/name, correctly sized writable stat storage; no links followed.
    if unsafe {
        libc::fstatat(
            parent,
            name.as_ptr(),
            metadata.as_mut_ptr(),
            libc::AT_SYMLINK_NOFOLLOW,
        )
    } < 0
    {
        return false;
    }
    // SAFETY: successful fstatat initialized the complete stat structure.
    let metadata = unsafe { metadata.assume_init() };
    metadata.st_mode & libc::S_IFMT == libc::S_IFDIR
}

#[cfg(target_os = "linux")]
fn named_regular_identity(
    parent: std::os::fd::RawFd,
    name: &std::ffi::CStr,
) -> std::io::Result<(libc::dev_t, libc::ino_t)> {
    let mut metadata = std::mem::MaybeUninit::<libc::stat>::uninit();
    // SAFETY: live parent/name, correctly sized writable stat storage; no links followed.
    if unsafe {
        libc::fstatat(
            parent,
            name.as_ptr(),
            metadata.as_mut_ptr(),
            libc::AT_SYMLINK_NOFOLLOW,
        )
    } < 0
    {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: successful fstatat initialized the complete stat structure.
    let metadata = unsafe { metadata.assume_init() };
    if metadata.st_mode & libc::S_IFMT != libc::S_IFREG {
        return Err(std::io::Error::other(
            "no-replace link fallback requires a regular leaf",
        ));
    }
    Ok((metadata.st_dev, metadata.st_ino))
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
fn renameat_noreplace(
    parent: std::os::fd::RawFd,
    source: &std::ffi::CStr,
    destination_parent: std::os::fd::RawFd,
    destination: &std::ffi::CStr,
) -> std::io::Result<()> {
    // SAFETY: both names are single-component C strings and parent is live.
    let result = unsafe {
        libc::renameatx_np(
            parent,
            source.as_ptr(),
            destination_parent,
            destination.as_ptr(),
            libc::RENAME_EXCL,
        )
    };
    if result == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

#[cfg(all(
    unix,
    not(any(target_os = "linux", target_os = "macos", target_os = "ios"))
))]
fn renameat_noreplace(
    _parent: std::os::fd::RawFd,
    _source: &std::ffi::CStr,
    _destination_parent: std::os::fd::RawFd,
    _destination: &std::ffi::CStr,
) -> std::io::Result<()> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "no-replace aggregate publication is unsupported on this platform",
    ))
}

#[cfg(unix)]
pub fn open_or_create_planner_journal(
    artifacts: &PinnedArtifactRoot,
) -> Result<(PlannerJournal, Vec<JournalEvent>)> {
    artifacts.ensure_durable_directory(Path::new("adaptive_search"))?;
    let (file, created) =
        artifacts.open_or_create_append_file(Path::new("adaptive_search/planner.journal"))?;
    if created {
        Ok((
            PlannerJournal::from_created_file(file)
                .context("adopt native adaptive planner journal descriptor")?,
            Vec::new(),
        ))
    } else {
        PlannerJournal::from_open_file(file).context("open native adaptive planner journal")
    }
}

#[cfg(not(any(unix, windows)))]
pub struct PinnedArtifactRoot;

#[cfg(not(any(unix, windows)))]
impl PinnedArtifactRoot {
    fn unsupported<T>() -> Result<T> {
        bail!("capability-safe profile artifact access is unsupported on this platform")
    }

    pub fn open(_path: &Path) -> Result<Self> {
        Self::unsupported()
    }

    pub fn ensure_directory(&self, _relative: &Path) -> Result<()> {
        Self::unsupported()
    }

    pub fn ensure_durable_directory(&self, _relative: &Path) -> Result<()> {
        Self::unsupported()
    }

    pub fn create_history_generation(&self) -> Result<(Self, std::path::PathBuf)> {
        Self::unsupported()
    }

    pub fn archive_file(&self, _relative: &Path, _archive: &Self) -> Result<()> {
        Self::unsupported()
    }

    pub fn directory_exists(&self, _relative: &Path) -> Result<bool> {
        Self::unsupported()
    }

    pub fn archive_directory(&self, _relative: &Path, _archive: &Self) -> Result<()> {
        Self::unsupported()
    }

    pub fn open_file(&self, _relative: &Path) -> Result<std::fs::File> {
        Self::unsupported()
    }

    pub fn read_bounded(&self, _relative: &Path, _limit: usize) -> Result<Vec<u8>> {
        Self::unsupported()
    }

    pub fn publish_new_atomic(&self, _relative: &Path, _bytes: &[u8]) -> Result<()> {
        Self::unsupported()
    }

    pub fn publish_replace_atomic(&self, _relative: &Path, _bytes: &[u8]) -> Result<()> {
        Self::unsupported()
    }

    pub fn publish_atomic_pair(&self, _relative: &Path, _files: [(&str, &[u8]); 2]) -> Result<()> {
        Self::unsupported()
    }

    pub(crate) fn open_or_create_append_file(
        &self,
        _relative: &Path,
    ) -> Result<(std::fs::File, bool)> {
        Self::unsupported()
    }
}

#[cfg(windows)]
pub fn open_or_create_planner_journal(
    artifacts: &PinnedArtifactRoot,
) -> Result<(PlannerJournal, Vec<JournalEvent>)> {
    artifacts.ensure_durable_directory(Path::new("adaptive_search"))?;
    let journal = Path::new("adaptive_search/planner.journal");
    let (file, created) = artifacts.open_or_create_append_file(journal)?;
    if created {
        Ok((
            PlannerJournal::from_created_file(file)
                .context("adopt native adaptive planner journal file")?,
            Vec::new(),
        ))
    } else {
        PlannerJournal::from_open_file_with_recovery(file, |file, committed_length| {
            artifacts.recover_planner_journal(journal, file, committed_length)
        })
        .context("open native adaptive planner journal")
    }
}

#[cfg(not(any(unix, windows)))]
pub fn open_or_create_planner_journal(
    artifacts: &PinnedArtifactRoot,
) -> Result<(PlannerJournal, Vec<JournalEvent>)> {
    artifacts.ensure_durable_directory(Path::new("adaptive_search"))?;
    let (file, created) =
        artifacts.open_or_create_append_file(Path::new("adaptive_search/planner.journal"))?;
    if created {
        Ok((
            PlannerJournal::from_created_file(file)
                .context("adopt native adaptive planner journal file")?,
            Vec::new(),
        ))
    } else {
        PlannerJournal::from_open_file(file).context("open native adaptive planner journal")
    }
}

/// Open the sweep log for appends through the pinned no-follow artifact
/// boundary (`logs/aiperf.log` must resolve to a regular file inside the
/// pinned root — no symlink or special-file escape, matching the artifact
/// boundary every other per-run writer uses). This helper lives here, next
/// to `open_or_create_planner_journal`, because the Windows
/// `open_or_create_append_file` is `pub(crate)` on both platforms: this
/// module is the only scope where both expose it.
#[cfg(any(unix, windows))]
pub fn open_or_create_sweep_log(pinned: &PinnedArtifactRoot) -> Result<(std::fs::File, bool)> {
    pinned.ensure_directory(Path::new("logs"))?;
    let (file, created) = pinned.open_or_create_append_file(Path::new("logs/aiperf.log"))?;
    #[cfg(unix)]
    if !created {
        // A prior log may have been created with a permissive umask. Child
        // diagnostics can carry endpoint credentials, so an existing log is
        // tightened to owner-only mode on every rebind instead of remaining
        // world-readable. Failure to tighten fails the rebind closed.
        file.set_permissions(std::fs::Permissions::from_mode(0o600))?;
    }
    Ok((file, created))
}

/// Another live run already holds this artifact directory.
#[derive(Debug, thiserror::Error)]
#[error(
    "another AIPerf run is already writing to {directory}: wait for it to finish, or pass a \
     different --artifact-dir"
)]
pub struct RunDirectoryBusy {
    /// The artifact directory the other run holds.
    pub directory: std::path::PathBuf,
}

/// The artifact directory's advisory lock failed for a reason other than
/// contention, so the run refuses to write without exclusive access.
///
/// Only a filesystem that reports advisory locking as unimplemented yields an
/// unlocked hold ([`lock_run_directory`]); every other failure — an exhausted
/// kernel lock table (`ENOLCK`), an unreachable network lock manager, an I/O
/// error — fails closed, because proceeding would produce a bundle with no
/// exclusivity whose report may describe a different run.
#[derive(Debug, thiserror::Error)]
#[error(
    "cannot lock artifact directory {directory}: {source}; the run refuses to write without \
     exclusive access — retry, or pass a different --artifact-dir"
)]
pub struct RunDirectoryLockFailed {
    /// The artifact directory whose lock failed.
    pub directory: std::path::PathBuf,
    /// The operating-system error that refused the lock.
    #[source]
    pub source: std::io::Error,
}

/// One profile invocation's exclusive hold on its artifact directory.
///
/// The lock is an OS advisory lock on a regular anchor file
/// ([`aiperf_core::fsio::artifact_file::RUN_LOCK_NAME`]), so the kernel releases it
/// when the holder exits. A crashed or killed run therefore never leaves a stale
/// lock behind and the next run in the same directory proceeds normally; there
/// is no timeout and no PID liveness probe to get wrong.
///
/// A filesystem that reports advisory locking as unimplemented yields an
/// *unlocked* hold: the run proceeds without exclusive access, and
/// [`RunDirectoryLock::warn_if_unlocked`] records that in the run's log. Any
/// other lock failure refuses the run ([`RunDirectoryLockFailed`]).
#[derive(Debug)]
pub struct RunDirectoryLock {
    directory: std::path::PathBuf,
    state: RunDirectoryLockState,
}

#[derive(Debug)]
enum RunDirectoryLockState {
    /// The anchor is locked through this descriptor.
    Held(std::fs::File),
    /// The filesystem reports advisory locking as unimplemented (not
    /// contention, and not a lock that failed on a lock-capable filesystem).
    Unsupported(std::io::Error),
}

impl RunDirectoryLock {
    /// Whether this invocation actually holds the directory exclusively.
    pub fn is_held(&self) -> bool {
        matches!(self.state, RunDirectoryLockState::Held(_))
    }

    /// Warn that this run has no exclusive access to its artifact directory.
    ///
    /// A no-op when the lock is held. Call it after the run's log file is
    /// bound: the lock is taken before any run log exists (and, across the
    /// trials of one invocation, while the previous trial's log is still
    /// bound), so a warning emitted at acquisition would reach the console
    /// only, or the wrong run's log. Calling it once per bound run log records
    /// the degraded state in every run's own log.
    pub fn warn_if_unlocked(&self) {
        if let RunDirectoryLockState::Unsupported(error) = &self.state {
            tracing::warn!(
                directory = %self.directory.display(),
                %error,
                "artifact directory lock unavailable; running without exclusive access"
            );
        }
    }
}

impl Drop for RunDirectoryLock {
    fn drop(&mut self) {
        // Close-on-exec does not stop a concurrently forked child from
        // retaining this open file description until it execs, and the lock
        // would go with it. Unlock the description at the ownership boundary.
        if let RunDirectoryLockState::Held(anchor) = &self.state
            && let Err(error) = anchor.unlock()
        {
            tracing::warn!(
                directory = %self.directory.display(),
                %error,
                "failed to release the artifact directory lock; closing its descriptor"
            );
        }
    }
}

/// Take the artifact directory's exclusive run lock.
///
/// Two runs sharing one artifact directory write the same fixed-name artifacts
/// (`profile_export.jsonl`, `inputs.json`, the authoritative report) with
/// truncating opens, so the surviving bundle mixes both runs' records while its
/// report describes only one of them. This refuses only that case.
///
/// The caller takes it once per invocation, on the `--artifact-dir` root, and
/// holds it across every trial: the trials of a multi-run, sweep or adaptive
/// invocation run in subdirectories of that root, and the root itself carries
/// invocation-level artifacts (sampling design, planner journal, aggregates).
///
/// Returns [`RunDirectoryBusy`] when another live run holds the directory, and
/// [`RunDirectoryLockFailed`] when the lock itself failed on a filesystem that
/// may support locks. Only a filesystem that reports advisory locking as
/// unimplemented (`EOPNOTSUPP`/`ENOTSUP`/`ENOSYS`, `ERROR_NOT_SUPPORTED` or
/// `ERROR_INVALID_FUNCTION` on Windows) yields an unlocked hold: the run
/// proceeds rather than failing a legitimate benchmark over a lock the
/// filesystem does not implement, and the caller reports it with
/// [`RunDirectoryLock::warn_if_unlocked`].
pub fn lock_run_directory(artifact_dir: &Path) -> Result<RunDirectoryLock> {
    let anchor = open_run_lock_anchor(artifact_dir)?;
    let state = match anchor.try_lock() {
        Ok(()) => RunDirectoryLockState::Held(anchor),
        Err(std::fs::TryLockError::WouldBlock) => {
            return Err(anyhow::Error::new(RunDirectoryBusy {
                directory: artifact_dir.to_path_buf(),
            }));
        }
        Err(std::fs::TryLockError::Error(error)) if lock_error_is_unsupported(&error) => {
            RunDirectoryLockState::Unsupported(error)
        }
        // A lock that failed on a filesystem that may well support locks:
        // `ENOLCK` from an exhausted kernel lock table, an unreachable network
        // lock manager, `EIO`. Proceeding unlocked here would write a bundle
        // with no exclusivity at all, so refuse instead.
        Err(std::fs::TryLockError::Error(source)) => {
            return Err(anyhow::Error::new(RunDirectoryLockFailed {
                directory: artifact_dir.to_path_buf(),
                source,
            }));
        }
    };
    Ok(RunDirectoryLock {
        directory: artifact_dir.to_path_buf(),
        state,
    })
}

/// Whether a failed `try_lock` means this filesystem implements no advisory
/// locks at all, rather than that the lock itself failed.
///
/// Only the errnos that say the operation is unimplemented count. Everything
/// else, `ENOLCK` included, is a failed lock: POSIX defines `ENOLCK` as a
/// system-imposed limit on simultaneous locks being exceeded, and a network
/// mount whose lock manager is unreachable reports it too, so neither is
/// evidence that a mount cannot lock.
fn lock_error_is_unsupported(error: &std::io::Error) -> bool {
    #[cfg(unix)]
    {
        let unimplemented = [libc::EOPNOTSUPP, libc::ENOTSUP, libc::ENOSYS];
        error
            .raw_os_error()
            .is_some_and(|code| unimplemented.contains(&code))
    }
    #[cfg(windows)]
    {
        // `ERROR_INVALID_FUNCTION` and `ERROR_NOT_SUPPORTED`: the filesystem
        // does not implement `LockFileEx`.
        const ERROR_INVALID_FUNCTION: i32 = 1;
        const ERROR_NOT_SUPPORTED: i32 = 50;
        matches!(
            error.raw_os_error(),
            Some(ERROR_INVALID_FUNCTION | ERROR_NOT_SUPPORTED)
        )
    }
    #[cfg(not(any(unix, windows)))]
    {
        matches!(error.kind(), std::io::ErrorKind::Unsupported)
    }
}

/// Open the anchor, creating it when absent, and admit only an empty regular
/// file reached without following a link at the leaf, with a single link on
/// unix (the link count is not checked where the platform does not expose it).
///
/// The anchor gets umask-default permissions like every other profile
/// artifact, not owner-only ones: artifact directories are routinely shared by
/// a group, and a private anchor would refuse the next member's rerun in a
/// directory that member can otherwise write. For the same reason the eval run
/// lock's owner and mode checks do not apply here. A user who may not open an
/// existing anchor for writing locks it through a read-only descriptor; an
/// advisory lock needs no write access.
fn open_run_lock_anchor(artifact_dir: &Path) -> Result<std::fs::File> {
    let path = artifact_dir.join(aiperf_core::fsio::artifact_file::RUN_LOCK_NAME);
    #[cfg(not(unix))]
    {
        // Off unix the open below follows a link at the leaf, so refuse a
        // planted one first (the shared reader platform limit applies).
        match std::fs::symlink_metadata(&path) {
            Ok(metadata) if !metadata.is_file() => return Err(anchor_refused(&path)),
            Ok(_) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => {
                return Err(error)
                    .with_context(|| format!("inspect run lock anchor {}", path.display()));
            }
        }
    }
    let anchor = match run_lock_anchor_options(true).open(&path) {
        Ok(anchor) => anchor,
        Err(error) if error.kind() == std::io::ErrorKind::PermissionDenied => {
            run_lock_anchor_options(false)
                .open(&path)
                .map_err(|_| error)
                .with_context(|| {
                    format!(
                        "open run lock anchor {}: this user cannot open it; fix the artifact \
                         directory's permissions or pass a different --artifact-dir",
                        path.display()
                    )
                })?
        }
        Err(error) => {
            return Err(error).with_context(|| format!("open run lock anchor {}", path.display()));
        }
    };
    let metadata = anchor
        .metadata()
        .with_context(|| format!("inspect run lock anchor {}", path.display()))?;
    #[cfg(unix)]
    let is_single_link = {
        use std::os::unix::fs::MetadataExt as _;
        metadata.nlink() == 1
    };
    #[cfg(not(unix))]
    let is_single_link = true;
    if !metadata.is_file() || metadata.len() != 0 || !is_single_link {
        return Err(anchor_refused(&path));
    }
    Ok(anchor)
}

fn run_lock_anchor_options(writable: bool) -> std::fs::OpenOptions {
    let mut options = std::fs::OpenOptions::new();
    // No truncation: the anchor is an empty file whose only purpose is to be
    // locked, and a concurrent holder must not have it rewritten underneath it.
    options.read(true).truncate(false);
    if writable {
        options.write(true).create(true);
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        // No-follow at the leaf; non-blocking so a planted FIFO cannot stall
        // the open before the regular-file admission refuses it.
        options.custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK);
    }
    options
}

fn anchor_refused(path: &Path) -> anyhow::Error {
    anyhow::anyhow!(
        "run lock anchor {} is not an empty, singly linked regular file; remove it or pass a \
         different --artifact-dir",
        path.display()
    )
}

#[cfg(test)]
mod tests {
    #[cfg(any(unix, windows))]
    #[test]
    fn journal_namespace_is_durable_before_effect_admission() {
        use super::*;
        let root = tempfile::tempdir().unwrap();
        let artifacts = PinnedArtifactRoot::open(root.path()).unwrap();
        JOURNAL_DURABILITY_EVENTS.with(|events| events.borrow_mut().clear());
        artifacts
            .ensure_durable_directory(Path::new("nested/ancestor"))
            .unwrap();
        let (_file, created) = artifacts
            .open_or_create_append_file(Path::new("nested/ancestor/journal"))
            .unwrap();
        assert!(created);
        JOURNAL_DURABILITY_EVENTS.with(|events| {
            assert_eq!(
                *events.borrow(),
                ["directory:nested", "directory:ancestor", "append-parent"]
            )
        });

        JOURNAL_FAIL_PARENT_SYNC.with(|fail| fail.set(true));
        let refused = open_or_create_planner_journal(&artifacts);
        JOURNAL_FAIL_PARENT_SYNC.with(|fail| fail.set(false));
        assert!(
            refused.is_err(),
            "no journal capability may admit benchmark effects after a failed parent sync"
        );
        // The visible empty file left by the failed sync must be re-synced on
        // reopen, not mistaken for evidence that its name was durable.
        JOURNAL_DURABILITY_EVENTS.with(|events| events.borrow_mut().clear());
        let (_journal, replay) = open_or_create_planner_journal(&artifacts).unwrap();
        assert!(replay.is_empty());
        JOURNAL_DURABILITY_EVENTS.with(|events| {
            assert_eq!(
                *events.borrow(),
                ["directory:adaptive_search", "append-parent"]
            )
        });
    }

    use super::*;
    #[cfg(unix)]
    use std::collections::BTreeMap;
    use std::path::Path;

    #[cfg(unix)]
    use crate::sweep::publish::{publish_static_cell_confidence, publish_static_sweep_aggregate};
    #[cfg(unix)]
    use crate::sweep::recipe::{
        RecipePostProcess, RecipePostProcessKind, publish_recipe_post_process,
    };
    #[cfg(unix)]
    use aiperf_core::model::report::aggregate_output::RunSummaryObservation;
    #[cfg(unix)]
    use aiperf_core::model::report::aggregate_output::SweepCellAggregate;
    #[cfg(unix)]
    use aiperf_workloads::resolve::config::sweep::ParameterSweepMode;
    #[cfg(windows)]
    use aiperf_workloads::resolve::planner::PlannerJournal;
    #[cfg(unix)]
    use anyhow::bail;
    #[cfg(unix)]
    use serde_json::Value;
    #[cfg(unix)]
    use serde_json::json;

    /// Only "this filesystem cannot sync a directory" degrades history
    /// durability; a real I/O failure still fails the rotation.
    #[cfg(unix)]
    #[test]
    fn only_unsupported_directory_syncs_degrade_history_durability() {
        for code in [libc::EINVAL, libc::ENOTSUP, libc::EOPNOTSUPP] {
            assert!(
                is_directory_sync_unsupported(&std::io::Error::from_raw_os_error(code)),
                "{code} must be reported as an unsupported directory sync"
            );
        }
        assert!(!is_directory_sync_unsupported(
            &std::io::Error::from_raw_os_error(libc::EIO)
        ));
        assert!(!is_directory_sync_unsupported(&std::io::Error::other(
            "no operating-system code"
        )));
    }

    /// One artifact directory admits one live run at a time, and the lock is
    /// released when the holder goes away.
    ///
    /// Two concurrent `aiperf profile` runs sharing an artifact directory both
    /// open `profile_export.jsonl` with `O_TRUNC`, so the surviving bundle holds
    /// one run's records under the other run's report. The second holder must be
    /// refused, and the refusal must name the directory; a crashed holder must
    /// not wedge the directory, which is why the lock is an OS advisory lock
    /// rather than a marker file with a timeout.
    #[test]
    fn run_directory_lock_refuses_a_second_holder_and_releases_on_drop() {
        let root = tempfile::tempdir().unwrap();
        let first = lock_run_directory(root.path()).expect("first lock");
        assert!(first.is_held(), "the filesystem supports advisory locks");
        let refused = lock_run_directory(root.path())
            .expect_err("a second concurrent holder must be refused");
        let busy = refused
            .downcast_ref::<RunDirectoryBusy>()
            .unwrap_or_else(|| panic!("expected RunDirectoryBusy, got {refused:#}"));
        assert_eq!(busy.directory, root.path());
        assert!(
            refused
                .to_string()
                .contains(&root.path().display().to_string()),
            "the refusal must name the directory: {refused}"
        );
        drop(first);
        assert!(
            lock_run_directory(root.path())
                .expect("relock after release")
                .is_held(),
            "the lock must be released when the holder drops"
        );
    }

    /// Only a filesystem that reports advisory locking as unimplemented may
    /// run unlocked; every other lock failure fails closed.
    ///
    /// The unlocked arm exists for mounts that do not implement advisory locks,
    /// not as a catch-all: `ENOLCK` (an exhausted kernel lock table, or a
    /// network mount whose lock manager is unreachable) and ordinary I/O errors
    /// are failed locks on a filesystem that may well support locks, and
    /// proceeding there would write a bundle with no exclusivity at all.
    #[test]
    fn only_an_unimplemented_lock_counts_as_an_unsupported_filesystem() {
        #[cfg(unix)]
        {
            for code in [libc::EOPNOTSUPP, libc::ENOTSUP, libc::ENOSYS] {
                assert!(
                    lock_error_is_unsupported(&std::io::Error::from_raw_os_error(code)),
                    "errno {code} means the filesystem implements no advisory locks"
                );
            }
            for code in [libc::ENOLCK, libc::EIO, libc::EBADF, libc::EACCES] {
                assert!(
                    !lock_error_is_unsupported(&std::io::Error::from_raw_os_error(code)),
                    "errno {code} is a failed lock, not an unsupported filesystem"
                );
            }
        }
        #[cfg(windows)]
        {
            for code in [1, 50] {
                assert!(
                    lock_error_is_unsupported(&std::io::Error::from_raw_os_error(code)),
                    "win32 error {code} means the filesystem implements no advisory locks"
                );
            }
            for code in [5, 33, 87] {
                assert!(
                    !lock_error_is_unsupported(&std::io::Error::from_raw_os_error(code)),
                    "win32 error {code} is a failed lock, not an unsupported filesystem"
                );
            }
        }
    }

    /// A group-shared artifact directory must not refuse the next member's
    /// rerun: an anchor this user may not open for writing is locked through a
    /// read-only descriptor, which still excludes a concurrent holder.
    #[cfg(unix)]
    #[test]
    fn run_directory_lock_takes_an_anchor_this_user_cannot_write() {
        use std::os::unix::fs::PermissionsExt as _;
        let root = tempfile::tempdir().unwrap();
        drop(lock_run_directory(root.path()).expect("create the anchor"));
        let anchor = root
            .path()
            .join(aiperf_core::fsio::artifact_file::RUN_LOCK_NAME);
        std::fs::set_permissions(&anchor, std::fs::Permissions::from_mode(0o444)).unwrap();
        let held = lock_run_directory(root.path())
            .expect("a read-only anchor must still be lockable, not a fatal open error");
        assert!(held.is_held());
        let refused = lock_run_directory(root.path())
            .expect_err("a read-only descriptor's lock must still exclude a second holder");
        assert!(
            refused.downcast_ref::<RunDirectoryBusy>().is_some(),
            "{refused:#}"
        );
    }

    /// The anchor is admitted only as an empty, singly linked regular file
    /// reached without following a link, and refusing one never touches what
    /// sits at the anchor's name.
    #[cfg(unix)]
    #[test]
    fn run_directory_lock_refuses_an_anchor_that_is_not_an_empty_private_leaf() {
        let anchor_of = |root: &Path| root.join(aiperf_core::fsio::artifact_file::RUN_LOCK_NAME);

        let non_empty = tempfile::tempdir().unwrap();
        std::fs::write(anchor_of(non_empty.path()), b"user data\n").unwrap();
        let refused = lock_run_directory(non_empty.path()).expect_err("a non-empty anchor");
        assert!(refused.to_string().contains("not an empty"), "{refused:#}");
        assert_eq!(
            std::fs::read(anchor_of(non_empty.path())).unwrap(),
            b"user data\n"
        );

        let hard_linked = tempfile::tempdir().unwrap();
        let other = hard_linked.path().join("other");
        std::fs::write(&other, b"").unwrap();
        std::fs::hard_link(&other, anchor_of(hard_linked.path())).unwrap();
        let refused = lock_run_directory(hard_linked.path()).expect_err("a hard-linked anchor");
        assert!(refused.to_string().contains("not an empty"), "{refused:#}");

        let symlinked = tempfile::tempdir().unwrap();
        let target = symlinked.path().join("target");
        std::fs::write(&target, b"").unwrap();
        std::os::unix::fs::symlink(&target, anchor_of(symlinked.path())).unwrap();
        lock_run_directory(symlinked.path()).expect_err("a symlinked anchor");
        assert!(
            std::fs::symlink_metadata(anchor_of(symlinked.path()))
                .unwrap()
                .file_type()
                .is_symlink()
        );

        let directory = tempfile::tempdir().unwrap();
        std::fs::create_dir(anchor_of(directory.path())).unwrap();
        lock_run_directory(directory.path()).expect_err("a directory anchor");
        assert!(anchor_of(directory.path()).is_dir());
    }

    /// A failed staged reservation must not leave an empty final generation.
    ///
    /// An empty `run-NNNN` reads as an archived run whose artifacts are missing
    /// and burns one index on every retry. Failure may retain hidden staging,
    /// but the final name stays absent and a later attempt reuses the index.
    ///
    /// The staged open is made to fail with `EACCES`: a restrictive umask leaves
    /// the freshly created staging directory unreadable. Root bypasses that
    /// permission check, so a privileged body first hands the two directories to
    /// an unprivileged uid and drops to it. `umask` and `setuid` are both
    /// process-global, so the body runs in a fresh process.
    #[cfg(unix)]
    #[test]
    fn failed_history_generation_reservation_leaves_no_empty_generation() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::failed_history_generation_reservation_leaves_no_empty_generation"
            ),
            &[],
        ) {
            return;
        }
        use std::os::unix::ffi::OsStrExt;
        use std::os::unix::fs::PermissionsExt;
        let root = tempfile::tempdir().unwrap();
        let history = root.path().join(".aiperf-history");
        std::fs::create_dir(&history).unwrap();
        // SAFETY: a plain process attribute read.
        if unsafe { libc::geteuid() } == 0 {
            for path in [root.path(), history.as_path()] {
                let name = std::ffi::CString::new(path.as_os_str().as_bytes()).unwrap();
                // SAFETY: a NUL-terminated live path and numeric ids.
                assert_eq!(
                    unsafe { libc::chown(name.as_ptr(), 65534, 65534) },
                    0,
                    "chown {}",
                    path.display()
                );
            }
            // SAFETY: an isolated child process; the group id precedes the user id.
            assert_eq!(unsafe { libc::setgid(65534) }, 0, "setgid");
            assert_eq!(unsafe { libc::setuid(65534) }, 0, "setuid");
        }
        let pinned = PinnedArtifactRoot::open(root.path()).unwrap();
        // SAFETY: a plain process attribute, and the isolated child owns it.
        let previous = unsafe { libc::umask(0o777) };
        let reserved = pinned.create_history_generation();
        // SAFETY: restores the mask the isolated child inherited.
        unsafe { libc::umask(previous) };
        assert!(
            reserved.is_err(),
            "the unreadable staging directory must fail the reservation"
        );
        assert!(
            !history.join("run-0001").exists(),
            "failed reservation published an empty generation"
        );
        let leftovers: Vec<_> = std::fs::read_dir(&history)
            .unwrap()
            .map(|entry| entry.unwrap())
            .collect();
        assert!(
            leftovers.iter().all(|entry| entry
                .file_name()
                .to_string_lossy()
                .starts_with(".aiperf-staging-")),
            "failed reservation left non-staging residue: {leftovers:?}"
        );
        for entry in leftovers {
            std::fs::set_permissions(entry.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
            std::fs::remove_dir_all(entry.path()).unwrap();
        }

        let (_reserved, relative) = pinned.create_history_generation().unwrap();
        assert_eq!(relative, Path::new(".aiperf-history/run-0001"));
        assert!(history.join("run-0001").is_dir());
    }

    #[cfg(unix)]
    #[test]
    fn artifact_moves_sync_every_created_destination_parent() {
        let root = tempfile::tempdir().unwrap();
        let source = PinnedArtifactRoot::open(root.path()).unwrap();
        let reset_syncs = || {
            HISTORY_PARENT_SYNCS.with(|syncs| syncs.set(0));
            CREATED_PARENT_SYNCS.with(|names| names.borrow_mut().clear());
        };

        // A leaf at the generation root creates no destination parent; the
        // immediate target is the generation root, synced as the history parent.
        std::fs::write(root.path().join("leaf.txt"), b"leaf").unwrap();
        let (archive, _) = source.create_history_generation().unwrap();
        reset_syncs();
        source
            .archive_file(Path::new("leaf.txt"), &archive)
            .unwrap();
        HISTORY_PARENT_SYNCS.with(|syncs| assert_eq!(syncs.get(), 1));
        CREATED_PARENT_SYNCS.with(|names| assert!(names.borrow().is_empty()));
        assert_eq!(
            std::fs::read(root.path().join(".aiperf-history/run-0001/leaf.txt")).unwrap(),
            b"leaf"
        );

        // A descendant directory creates one destination parent above the leaf.
        std::fs::create_dir_all(root.path().join("nested/tree")).unwrap();
        std::fs::write(root.path().join("nested/tree/artifact.txt"), b"subtree").unwrap();
        let (archive, _) = source.create_history_generation().unwrap();
        reset_syncs();
        source
            .archive_directory(Path::new("nested/tree"), &archive)
            .unwrap();
        HISTORY_PARENT_SYNCS.with(|syncs| assert_eq!(syncs.get(), 1));
        CREATED_PARENT_SYNCS.with(|names| {
            assert_eq!(*names.borrow(), vec!["nested".to_string()]);
        });
        assert_eq!(
            std::fs::read(
                root.path()
                    .join(".aiperf-history/run-0002/nested/tree/artifact.txt")
            )
            .unwrap(),
            b"subtree"
        );

        // A two-component destination creates a chain: every parent that gained
        // a child entry must be synced, not just the immediate target.
        std::fs::create_dir_all(root.path().join("phases/profiling")).unwrap();
        std::fs::write(
            root.path()
                .join("phases/profiling/profile_export_aiperf.csv"),
            b"profile",
        )
        .unwrap();
        let (archive, _) = source.create_history_generation().unwrap();
        reset_syncs();
        source
            .archive_file(
                Path::new("phases/profiling/profile_export_aiperf.csv"),
                &archive,
            )
            .unwrap();
        HISTORY_PARENT_SYNCS.with(|syncs| assert_eq!(syncs.get(), 1));
        // Deepest first: the parent that received the entry is synced before
        // the parents that name it.
        CREATED_PARENT_SYNCS.with(|names| {
            assert_eq!(
                *names.borrow(),
                vec!["profiling".to_string(), "phases".to_string()]
            );
        });
        assert_eq!(
            std::fs::read(
                root.path()
                    .join(".aiperf-history/run-0003/phases/profiling/profile_export_aiperf.csv")
            )
            .unwrap(),
            b"profile"
        );
    }

    #[cfg(unix)]
    #[test]
    fn first_history_creation_syncs_the_artifact_root_naming_it() {
        let root = tempfile::tempdir().unwrap();
        let source = PinnedArtifactRoot::open(root.path()).unwrap();
        HISTORY_ROOT_SYNCS.with(|syncs| syncs.set(0));
        let _ = source.create_history_generation().unwrap();
        HISTORY_ROOT_SYNCS.with(|syncs| assert_eq!(syncs.get(), 1));
        // The history directory already exists, so a later generation does not
        // re-sync the artifact root that names it.
        let _ = source.create_history_generation().unwrap();
        HISTORY_ROOT_SYNCS.with(|syncs| assert_eq!(syncs.get(), 1));
    }

    #[cfg(unix)]
    #[test]
    fn interrupted_rotation_keeps_a_nested_move_durable() {
        let root = tempfile::tempdir().unwrap();
        let source = PinnedArtifactRoot::open(root.path()).unwrap();
        std::fs::create_dir_all(root.path().join("phases/profiling")).unwrap();
        std::fs::write(
            root.path()
                .join("phases/profiling/profile_export_aiperf.csv"),
            b"profile",
        )
        .unwrap();
        HISTORY_ROOT_SYNCS.with(|syncs| syncs.set(0));
        let (archive, _) = source.create_history_generation().unwrap();
        HISTORY_ROOT_SYNCS.with(|syncs| assert_eq!(syncs.get(), 1));
        HISTORY_PARENT_SYNCS.with(|syncs| syncs.set(0));
        CREATED_PARENT_SYNCS.with(|names| names.borrow_mut().clear());
        // Rotation is interrupted after its first nested archive: no top-level
        // move follows, so the root and every created parent must already be
        // durable for the moved artifact to survive.
        source
            .archive_file(
                Path::new("phases/profiling/profile_export_aiperf.csv"),
                &archive,
            )
            .unwrap();
        HISTORY_PARENT_SYNCS.with(|syncs| assert_eq!(syncs.get(), 1));
        // Deepest first: the parent that received the entry is synced before
        // the parents that name it.
        CREATED_PARENT_SYNCS.with(|names| {
            assert_eq!(
                *names.borrow(),
                vec!["profiling".to_string(), "phases".to_string()]
            );
        });
        assert_eq!(
            std::fs::read(
                root.path()
                    .join(".aiperf-history/run-0001/phases/profiling/profile_export_aiperf.csv")
            )
            .unwrap(),
            b"profile"
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn injected_nfs_noreplace_fallback_moves_leaf_without_replacing_collisions() {
        use std::os::fd::AsRawFd;
        use std::os::unix::fs::MetadataExt;
        let root = tempfile::tempdir().unwrap();
        let archive = tempfile::tempdir().unwrap();
        let source = PinnedArtifactRoot::open(root.path()).unwrap();
        let destination = PinnedArtifactRoot::open(archive.path()).unwrap();
        let leaf = c"aiperf-v2.json";
        std::fs::write(root.path().join("aiperf-v2.json"), b"owned").unwrap();
        let original = std::fs::metadata(root.path().join("aiperf-v2.json")).unwrap();
        finish_noreplace_rename(
            Err(std::io::Error::from_raw_os_error(libc::EINVAL)),
            source.directory.as_raw_fd(),
            leaf,
            destination.directory.as_raw_fd(),
            leaf,
        )
        .unwrap();
        assert!(!root.path().join("aiperf-v2.json").exists());
        let moved = std::fs::metadata(archive.path().join("aiperf-v2.json")).unwrap();
        assert_eq!((original.dev(), original.ino()), (moved.dev(), moved.ino()));
        std::fs::write(root.path().join("aiperf-v2.json"), b"second").unwrap();
        let collision = finish_noreplace_rename(
            Err(std::io::Error::from_raw_os_error(libc::EINVAL)),
            source.directory.as_raw_fd(),
            leaf,
            destination.directory.as_raw_fd(),
            leaf,
        )
        .unwrap_err();
        assert_eq!(collision.raw_os_error(), Some(libc::EEXIST));
        assert_eq!(
            std::fs::read(root.path().join("aiperf-v2.json")).unwrap(),
            b"second"
        );
        assert_eq!(
            std::fs::read(archive.path().join("aiperf-v2.json")).unwrap(),
            b"owned"
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn injected_nfs_noreplace_refusal_on_a_directory_names_the_remedy() {
        use std::os::fd::AsRawFd;
        let root = tempfile::tempdir().unwrap();
        let archive = tempfile::tempdir().unwrap();
        let source = PinnedArtifactRoot::open(root.path()).unwrap();
        let destination = PinnedArtifactRoot::open(archive.path()).unwrap();
        let leaf = c"generation";
        std::fs::create_dir(root.path().join("generation")).unwrap();
        let refused = finish_noreplace_rename(
            Err(std::io::Error::from_raw_os_error(libc::EINVAL)),
            source.directory.as_raw_fd(),
            leaf,
            destination.directory.as_raw_fd(),
            leaf,
        )
        .unwrap_err();
        // A directory has no `linkat` fallback, so the refusal is the whole
        // behaviour and it has to name the remedy rather than the bare errno.
        assert_eq!(refused.kind(), std::io::ErrorKind::Unsupported);
        assert!(refused.to_string().contains("RENAME_NOREPLACE"));
        // Nothing was moved, and nothing was created at the destination.
        assert!(root.path().join("generation").is_dir());
        assert!(!archive.path().join("generation").exists());
    }

    #[cfg(unix)]
    #[test]
    fn recipe_artifacts_refuse_symlinked_parent_and_final_destination() {
        use std::os::unix::fs::symlink;

        let aggregate = json!({"per_combination_metrics": [
            {"parameters": {"concurrency": 1}, "metrics": {"request_latency_p99": {"mean": 10.0}}},
            {"parameters": {"concurrency": 2}, "metrics": {"request_latency_p99": {"mean": 13.0}}},
        ]});
        let post_process = RecipePostProcess {
            kind: RecipePostProcessKind::DegradationKnee {
                threshold: 0.2,
                metric: "request_latency".to_owned(),
                stat: "p99".to_owned(),
            },
            filters: Vec::new(),
            tiers: Vec::new(),
        };
        let artifacts = tempfile::tempdir().expect("artifact root");
        let outside = tempfile::tempdir().expect("outside directory");
        std::fs::write(
            outside.path().join("profile_export_aiperf_sweep.json"),
            serde_json::to_vec(&aggregate).unwrap(),
        )
        .unwrap();
        symlink(outside.path(), artifacts.path().join("sweep_aggregate")).unwrap();
        let pinned = PinnedArtifactRoot::open(artifacts.path()).unwrap();
        assert!(
            publish_recipe_post_process(&pinned, Path::new("sweep_aggregate"), &post_process)
                .is_err()
        );

        let artifacts = tempfile::tempdir().expect("artifact root");
        let sweep = artifacts.path().join("sweep_aggregate");
        std::fs::create_dir(&sweep).unwrap();
        std::fs::write(
            sweep.join("profile_export_aiperf_sweep.json"),
            serde_json::to_vec(&aggregate).unwrap(),
        )
        .unwrap();
        let outside_file = outside.path().join("outside.json");
        std::fs::write(&outside_file, b"unchanged").unwrap();
        symlink(&outside_file, sweep.join("degradation_knee.json")).unwrap();
        let pinned = PinnedArtifactRoot::open(artifacts.path()).unwrap();
        assert!(
            publish_recipe_post_process(&pinned, Path::new("sweep_aggregate"), &post_process)
                .is_err()
        );
        assert_eq!(std::fs::read(outside_file).unwrap(), b"unchanged");
    }

    #[cfg(unix)]
    #[test]
    fn adaptive_artifacts_refuse_symlinked_journal_and_oversized_summary() {
        use std::os::unix::fs::symlink;

        let artifacts = tempfile::tempdir().expect("artifact root");
        let outside = tempfile::tempdir().expect("outside directory");
        symlink(outside.path(), artifacts.path().join("adaptive_search")).unwrap();
        let pinned = PinnedArtifactRoot::open(artifacts.path()).unwrap();
        assert!(
            pinned
                .open_directory(Path::new("adaptive_search"), true)
                .is_err()
        );

        let artifacts = tempfile::tempdir().expect("artifact root");
        let adaptive = artifacts.path().join("adaptive_search");
        std::fs::create_dir(&adaptive).unwrap();
        let outside_journal = outside.path().join("journal");
        std::fs::write(&outside_journal, b"").unwrap();
        symlink(&outside_journal, adaptive.join("planner.journal")).unwrap();
        let pinned = PinnedArtifactRoot::open(artifacts.path()).unwrap();
        assert!(open_or_create_planner_journal(&pinned).is_err());

        let trial = artifacts.path().join("adaptive_search/trial_00000000");
        std::fs::create_dir(&trial).unwrap();
        let summary = std::fs::File::create(trial.join("profile_export_aiperf.json")).unwrap();
        summary.set_len(64 * 1024 * 1024 + 1).unwrap();
        let error = pinned
            .read_bounded(
                Path::new("adaptive_search/trial_00000000/profile_export_aiperf.json"),
                64 * 1024 * 1024,
            )
            .expect_err("oversized adaptive summary must be refused");
        assert!(error.to_string().contains("exceeds"));
    }

    #[cfg(unix)]
    #[test]
    fn pinned_artifact_root_survives_path_replacement_race() {
        use std::os::unix::fs::symlink;

        let container = tempfile::tempdir().expect("artifact container");
        let root = container.path().join("root");
        let moved = container.path().join("moved-root");
        let outside = tempfile::tempdir().expect("outside directory");
        std::fs::create_dir(&root).unwrap();
        std::fs::write(root.join("summary.json"), b"safe").unwrap();
        std::fs::write(outside.path().join("summary.json"), b"outside").unwrap();

        let pinned = PinnedArtifactRoot::open(&root).unwrap();
        std::fs::rename(&root, &moved).unwrap();
        symlink(outside.path(), &root).unwrap();

        assert_eq!(
            pinned.read_bounded(Path::new("summary.json"), 16).unwrap(),
            b"safe"
        );
        pinned
            .publish_new_atomic(Path::new("result.json"), b"pinned")
            .unwrap();
        assert_eq!(std::fs::read(moved.join("result.json")).unwrap(), b"pinned");
        assert!(!outside.path().join("result.json").exists());
    }

    /// Concurrent publishers in one pinned directory never share a staging
    /// name: every file, replacement and pair lands intact, and no staging
    /// entry survives.
    #[test]
    fn concurrent_publications_use_distinct_staging_names_and_leave_no_residue() {
        let artifacts = tempfile::tempdir().expect("artifact root");
        let pinned = PinnedArtifactRoot::open(artifacts.path()).expect("pin artifact root");
        std::thread::scope(|scope| {
            for worker in 0..8_u32 {
                let pinned = &pinned;
                scope.spawn(move || {
                    for round in 0..8_u32 {
                        pinned
                            .publish_new_atomic(
                                Path::new(&format!("new-{worker}-{round}.json")),
                                b"new",
                            )
                            .expect("publish new");
                        pinned
                            .publish_replace_atomic(
                                Path::new(&format!("replace-{worker}.json")),
                                format!("{round}").as_bytes(),
                            )
                            .expect("publish replace");
                        pinned
                            .publish_atomic_pair(
                                Path::new(&format!("pair-{worker}-{round}")),
                                [("a.json", b"a".as_slice()), ("b.csv", b"b".as_slice())],
                            )
                            .expect("publish pair");
                    }
                });
            }
        });
        let names: Vec<String> = std::fs::read_dir(artifacts.path())
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(names.len(), 8 * 8 + 8 + 8 * 8, "{names:?}");
        assert!(
            names.iter().all(|name| !name.starts_with('.')),
            "staging entries survived: {names:?}"
        );
        for worker in 0..8 {
            assert_eq!(
                std::fs::read(artifacts.path().join(format!("replace-{worker}.json"))).unwrap(),
                b"7"
            );
        }
    }

    /// Names another writer holds at the exact ordinals this thread will claim
    /// are skipped, never truncated or adopted: the forced range makes the
    /// collision real for each of the three staged publications.
    #[test]
    fn staged_names_held_by_another_writer_are_skipped_not_clobbered() {
        use aiperf_core::fsio::staging_name::{force_ordinals_from, staging_name};
        let artifacts = tempfile::tempdir().expect("artifact root");
        let pinned = PinnedArtifactRoot::open(artifacts.path()).expect("pin artifact root");
        let pid = std::process::id();
        let hold_files = |stem: &str, ordinals: std::ops::Range<u64>| {
            for ordinal in ordinals {
                std::fs::write(
                    artifacts.path().join(staging_name(stem, pid, ordinal)),
                    b"foreign",
                )
                .unwrap();
            }
        };

        hold_files("new.json", 100..103);
        let forced = force_ordinals_from(100);
        pinned
            .publish_new_atomic(Path::new("new.json"), b"new")
            .expect("publish past held names");
        assert_eq!(forced.next_ordinal(), 104, "three held names, one free");
        drop(forced);

        hold_files("replace.json", 200..203);
        let forced = force_ordinals_from(200);
        pinned
            .publish_replace_atomic(Path::new("replace.json"), b"replace")
            .expect("replace past held names");
        assert_eq!(forced.next_ordinal(), 204);
        drop(forced);

        for ordinal in 300..303 {
            let held = artifacts
                .path()
                .join(staging_name("aggregate.staging", pid, ordinal));
            std::fs::create_dir(&held).unwrap();
            std::fs::write(held.join("sentinel"), b"foreign").unwrap();
        }
        let forced = force_ordinals_from(300);
        pinned
            .publish_atomic_pair(
                Path::new("pair"),
                [("a.json", b"a".as_slice()), ("b.csv", b"b".as_slice())],
            )
            .expect("publish pair past held staging directories");
        assert_eq!(forced.next_ordinal(), 304);
        drop(forced);

        assert_eq!(
            std::fs::read(artifacts.path().join("new.json")).unwrap(),
            b"new"
        );
        assert_eq!(
            std::fs::read(artifacts.path().join("replace.json")).unwrap(),
            b"replace"
        );
        assert_eq!(
            std::fs::read(artifacts.path().join("pair").join("b.csv")).unwrap(),
            b"b"
        );
        for ordinal in 100..103 {
            assert_eq!(
                std::fs::read(
                    artifacts
                        .path()
                        .join(staging_name("new.json", pid, ordinal))
                )
                .unwrap(),
                b"foreign"
            );
        }
        for ordinal in 300..303 {
            assert_eq!(
                std::fs::read(
                    artifacts
                        .path()
                        .join(staging_name("aggregate.staging", pid, ordinal))
                        .join("sentinel")
                )
                .unwrap(),
                b"foreign"
            );
        }
    }

    /// When every candidate in the retry budget is held the publication fails
    /// closed with `AlreadyExists` and publishes, truncates and removes nothing.
    #[test]
    fn exhausted_staging_names_fail_closed_without_publishing() {
        use aiperf_core::fsio::staging_name::{
            MAX_STAGING_ATTEMPTS, force_ordinals_from, staging_name,
        };
        let artifacts = tempfile::tempdir().expect("artifact root");
        let pinned = PinnedArtifactRoot::open(artifacts.path()).expect("pin artifact root");
        let pid = std::process::id();
        let attempts = u64::from(MAX_STAGING_ATTEMPTS);
        for ordinal in 0..attempts {
            std::fs::write(
                artifacts
                    .path()
                    .join(staging_name("blocked.json", pid, ordinal)),
                b"foreign",
            )
            .unwrap();
        }
        let forced = force_ordinals_from(0);
        let error = pinned
            .publish_new_atomic(Path::new("blocked.json"), b"never")
            .expect_err("every staged name is held");
        assert_eq!(forced.next_ordinal(), attempts);
        drop(forced);
        assert!(
            error
                .chain()
                .filter_map(|cause| cause.downcast_ref::<std::io::Error>())
                .any(|cause| cause.kind() == std::io::ErrorKind::AlreadyExists),
            "{error:#}"
        );
        assert!(!artifacts.path().join("blocked.json").exists());
        assert_eq!(
            std::fs::read_dir(artifacts.path()).unwrap().count() as u64,
            attempts
        );
        assert_eq!(
            std::fs::read(artifacts.path().join(staging_name("blocked.json", pid, 7))).unwrap(),
            b"foreign"
        );
    }

    #[test]
    fn pinned_atomic_pair_publishes_one_complete_directory_generation() {
        let artifacts = tempfile::tempdir().expect("artifact root");
        let pinned = PinnedArtifactRoot::open(artifacts.path()).expect("pin artifact root");
        pinned
            .publish_atomic_pair(
                Path::new("sweep_aggregate"),
                [
                    ("profile_export_aiperf_sweep.json", b"{}".as_slice()),
                    ("profile_export_aiperf_sweep.csv", b"a,b\r\n".as_slice()),
                ],
            )
            .expect("publish complete pair");
        let sweep = artifacts.path().join("sweep_aggregate");
        assert_eq!(
            std::fs::read(sweep.join("profile_export_aiperf_sweep.json")).unwrap(),
            b"{}"
        );
        assert_eq!(
            std::fs::read(sweep.join("profile_export_aiperf_sweep.csv")).unwrap(),
            b"a,b\r\n"
        );

        let existing = artifacts.path().join("existing");
        std::fs::create_dir(&existing).expect("create existing generation");
        std::fs::write(existing.join("sentinel"), b"preserved").unwrap();
        let error = pinned
            .publish_atomic_pair(
                Path::new("existing"),
                [
                    ("first.json", b"first".as_slice()),
                    ("second.csv", b"second".as_slice()),
                ],
            )
            .expect_err("an existing generation must refuse replacement");
        assert_eq!(
            error
                .downcast_ref::<std::io::Error>()
                .map(std::io::Error::kind),
            Some(std::io::ErrorKind::AlreadyExists),
            "{error:#}"
        );
        assert!(
            error
                .chain()
                .any(|cause| cause.to_string().contains("atomically publish")),
            "{error:#}"
        );
        assert_eq!(
            std::fs::read(existing.join("sentinel")).unwrap(),
            b"preserved"
        );
        assert!(!existing.join("first.json").exists());
        assert!(!existing.join("second.csv").exists());
        assert!(std::fs::read_dir(artifacts.path()).unwrap().all(|entry| {
            let name = entry.unwrap().file_name();
            !aiperf_core::fsio::staging_name::is_staging_name(
                &name.to_string_lossy(),
                "aggregate.staging",
            )
        }));
    }

    #[cfg(windows)]
    #[test]
    fn windows_pinned_backend_keeps_using_the_open_root_handle_after_path_replacement() {
        let container = tempfile::tempdir().expect("artifact container");
        let root = container.path().join("root");
        let moved = container.path().join("moved-root");
        std::fs::create_dir(&root).expect("create artifact root");
        let artifacts = PinnedArtifactRoot::open(&root).expect("open pinned backend");
        artifacts
            .ensure_directory(Path::new("adaptive_search"))
            .expect("create adaptive directory");
        let (file, created) = artifacts
            .open_or_create_append_file(Path::new("adaptive_search/planner.journal"))
            .expect("create planner journal");
        assert!(created);
        drop(PlannerJournal::from_created_file(file).expect("adopt created journal"));
        let (file, created) = artifacts
            .open_or_create_append_file(Path::new("adaptive_search/planner.journal"))
            .expect("reopen planner journal");
        assert!(!created);
        let (_, replay) = PlannerJournal::from_open_file(file).expect("replay planner journal");
        assert!(replay.is_empty());
        std::fs::write(root.join("input.json"), b"input").expect("write readable artifact");
        assert_eq!(
            artifacts
                .read_bounded(Path::new("input.json"), 16)
                .expect("read bounded artifact"),
            b"input"
        );
        artifacts
            .publish_new_atomic(Path::new("single.json"), b"single")
            .expect("publish one artifact");
        artifacts
            .publish_atomic_pair(
                Path::new("pair"),
                [("first.json", b"first"), ("second.csv", b"second")],
            )
            .expect("publish artifact pair");

        std::fs::rename(&root, &moved).expect("replace original root inode");
        std::fs::create_dir(&root).expect("create replacement root");
        artifacts
            .ensure_directory(Path::new("still-pinned"))
            .expect("create beneath opened root handle");
        assert!(moved.join("still-pinned").is_dir());
        assert!(!root.join("still-pinned").exists());
    }

    #[cfg(windows)]
    #[test]
    fn windows_planner_recovery_truncates_valid_unterminated_tail_and_appends() {
        let root = tempfile::tempdir().expect("artifact root");
        let artifacts = PinnedArtifactRoot::open(root.path()).expect("open pinned backend");
        artifacts
            .ensure_directory(Path::new("adaptive_search"))
            .expect("create adaptive directory");
        let journal_path = root.path().join("adaptive_search/planner.journal");
        let (mut journal, replay) =
            open_or_create_planner_journal(&artifacts).expect("create planner journal");
        assert!(replay.is_empty());
        journal
            .append(JournalEvent::SessionContractPersisted {
                resume_fingerprint: "test-fingerprint".to_owned(),
                planner: "optuna".into(),
                planner_config: std::collections::BTreeMap::new(),
                seed: 42,
                dimensions: Vec::new(),
                observation_schema: aiperf_core::planner_protocol::ObservationSchema {
                    objectives: Vec::new(),
                    constraints: Vec::new(),
                },
            })
            .expect("commit contract");
        journal
            .append(JournalEvent::SessionInitialized {
                planner: "optuna".into(),
                planner_config: std::collections::BTreeMap::new(),
                helper_identity: "test-helper".into(),
                helper_dependencies: std::collections::BTreeMap::new(),
            })
            .expect("commit session identity");
        let committed_length = journal_path.metadata().unwrap().len();
        journal
            .append(JournalEvent::SearchCompleted {
                reason: "interrupted-before-commit".into(),
                exit_code: 0,
            })
            .expect("write valid third record");
        drop(journal);

        // Removing only its newline leaves a complete, checksummed but
        // unterminated record: recovery must discard that entire tail.
        let torn_length = journal_path.metadata().unwrap().len();
        std::fs::OpenOptions::new()
            .write(true)
            .open(&journal_path)
            .expect("open journal for torn-tail fixture")
            .set_len(torn_length - 1)
            .expect("remove final newline");
        let (mut recovered, replay) =
            open_or_create_planner_journal(&artifacts).expect("recover torn journal");
        assert!(matches!(
            replay.as_slice(),
            [
                JournalEvent::SessionContractPersisted { .. },
                JournalEvent::SessionInitialized { .. }
            ]
        ));
        assert_eq!(journal_path.metadata().unwrap().len(), committed_length);

        recovered
            .append(JournalEvent::SearchCompleted {
                reason: "after-recovery".into(),
                exit_code: 0,
            })
            .expect("append through downgraded handle");
        drop(recovered);
        let (_journal, replay) =
            open_or_create_planner_journal(&artifacts).expect("replay recovered append");
        match replay.as_slice() {
            [
                JournalEvent::SessionContractPersisted { .. },
                JournalEvent::SessionInitialized { .. },
                JournalEvent::SearchCompleted { reason, .. },
            ] if reason == "after-recovery" => {}
            events => panic!("unexpected recovered replay: {events:?}"),
        }
    }

    #[cfg(unix)]
    #[test]
    fn pinned_pair_prepublication_failure_removes_owned_staging_generation() {
        let artifacts = tempfile::tempdir().expect("artifact root");
        let root = artifacts.path();
        let pinned = PinnedArtifactRoot::open(root).expect("open pinned root");

        let result = pinned.publish_atomic_pair_with_hooks(
            Path::new("published"),
            [
                ("first.json", b"first".as_slice()),
                ("second.csv", b"second".as_slice()),
            ],
            || bail!("injected prepublication failure"),
            || Ok(()),
        );

        assert!(result.is_err());
        assert!(!root.join("published").exists());
        assert!(
            std::fs::read_dir(root).unwrap().all(|entry| {
                let name = entry.unwrap().file_name();
                !aiperf_core::fsio::staging_name::is_staging_name(
                    &name.to_string_lossy(),
                    "aggregate.staging",
                )
            }),
            "an ordinary failure must not leave an owned staging directory behind"
        );
    }

    #[cfg(unix)]
    #[test]
    fn pinned_pair_parent_sync_failure_retains_complete_generation() {
        let artifacts = tempfile::tempdir().expect("artifact root");
        let root = artifacts.path();
        let pinned = PinnedArtifactRoot::open(root).expect("open pinned root");

        let error = pinned
            .publish_atomic_pair_with_post_commit(
                Path::new("published"),
                [
                    ("first.json", b"first".as_slice()),
                    ("second.csv", b"second".as_slice()),
                ],
                || bail!("injected parent sync failure"),
            )
            .expect_err("post-rename parent sync failure must be indeterminate");

        assert!(
            error
                .to_string()
                .contains("durability unknown after aggregate publication"),
            "{error:#}"
        );
        assert!(
            error.downcast_ref::<DurabilityUnknown>().is_some(),
            "post-commit failure must retain its typed durability state: {error:#}"
        );
        assert_eq!(
            std::fs::read(root.join("published/first.json")).unwrap(),
            b"first"
        );
        assert_eq!(
            std::fs::read(root.join("published/second.csv")).unwrap(),
            b"second"
        );
    }
    #[cfg(unix)]
    #[test]
    fn static_recipe_publication_stays_on_root_pinned_before_path_replacement() {
        use aiperf_core::model::report::aggregate_output::SummaryMetricObservation;
        use aiperf_core::model::report::aggregate_output::SummaryStat;
        use std::os::unix::fs::symlink;

        let cell = |concurrency: u64, latency: f64| {
            SweepCellAggregate::from_single_observation(
                format!("concurrency-{concurrency}"),
                vec![(
                    "phases.profiling.concurrency".to_owned(),
                    Value::from(concurrency),
                )],
                RunSummaryObservation {
                    dataset_provenance: None,

                    submission: None,

                    metrics: BTreeMap::from([(
                        "request_latency".to_owned(),
                        SummaryMetricObservation {
                            unit: "ms".to_owned(),
                            stats: BTreeMap::from([
                                (SummaryStat::Avg, latency),
                                (SummaryStat::P99, latency),
                            ]),
                        },
                    )]),
                },
                Vec::new(),
            )
        };
        let post_process = RecipePostProcess {
            kind: RecipePostProcessKind::DegradationKnee {
                threshold: 0.2,
                metric: "request_latency".to_owned(),
                stat: "p99".to_owned(),
            },
            filters: Vec::new(),
            tiers: Vec::new(),
        };

        let container = tempfile::tempdir().expect("artifact container");
        let root = container.path().join("root");
        let moved = container.path().join("moved-root");
        let outside = tempfile::tempdir().expect("replacement directory");
        std::fs::create_dir(&root).expect("create original artifact root");
        let pinned = PinnedArtifactRoot::open(&root).expect("pin original artifact root");
        std::fs::rename(&root, &moved).expect("move pinned artifact root");
        symlink(outside.path(), &root).expect("replace artifact root pathname");

        publish_static_sweep_aggregate(
            &root,
            Some(&pinned),
            false,
            ParameterSweepMode::Independent,
            0.95,
            vec![cell(1, 10.0), cell(2, 13.0)],
            &[],
            None,
            false,
        )
        .expect("publish aggregate through pinned root");
        publish_recipe_post_process(&pinned, Path::new("sweep_aggregate"), &post_process)
            .expect("publish recipe through the same pinned root");

        let sweep = moved.join("sweep_aggregate");
        assert!(sweep.join("profile_export_aiperf_sweep.json").is_file());
        assert!(sweep.join("profile_export_aiperf_sweep.csv").is_file());
        let degradation: Value = serde_json::from_slice(
            &std::fs::read(sweep.join("degradation_knee.json")).expect("read pinned recipe output"),
        )
        .expect("decode pinned recipe output");
        assert_eq!(degradation["baseline_concurrency"], 1);
        assert_eq!(degradation["knee_concurrency"], 2);
        assert!(
            !outside.path().join("sweep_aggregate").exists(),
            "replacement root must receive no aggregate or recipe artifacts"
        );
    }

    #[cfg(unix)]
    #[test]
    fn per_cell_confidence_publication_uses_pinned_root_after_path_replacement() {
        use std::os::unix::fs::symlink;

        let container = tempfile::tempdir().expect("artifact container");
        let root = container.path().join("root");
        let moved = container.path().join("moved-root");
        let outside = tempfile::tempdir().expect("replacement directory");
        std::fs::create_dir(&root).expect("create original artifact root");
        let pinned = PinnedArtifactRoot::open(&root).expect("pin original artifact root");
        std::fs::rename(&root, &moved).expect("move pinned artifact root");
        symlink(outside.path(), &root).expect("replace artifact root pathname");
        let aggregate = aiperf_core::model::report::aggregate_output::ConfidenceAggregate {
            dataset_provenance: None,

            submission: None,

            num_runs: 1,
            num_successful_runs: 1,
            failed_runs: Vec::new(),
            confidence_level: 0.95,
            run_labels: vec!["run_0001".to_owned()],
            single_run: true,
            cooldown_seconds: 0.0,
            metrics: BTreeMap::new(),
        };

        publish_static_cell_confidence(&pinned, Path::new("aggregate/concurrency_1"), &aggregate)
            .expect("publish per-cell confidence through pinned root");

        assert!(
            moved
                .join("aggregate/concurrency_1/profile_export_aiperf_aggregate.json")
                .is_file()
        );
        assert!(
            moved
                .join("aggregate/concurrency_1/profile_export_aiperf_aggregate.csv")
                .is_file()
        );
        assert!(!outside.path().join("aggregate").exists());
    }
}
