// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Atomic **no-replace** publication of a freshly created private directory.
//!
//! A fresh run root must be created and pinned inside a held owner-private staging directory
//! on the destination's own filesystem and only then installed at its final
//! name, and only if that name is absent.
//!
//! Exclusive `create_dir` followed by a no-follow open and a device/inode
//! comparison is explicitly **insufficient**: replacing the path between the
//! create and the open makes both observations name the successor, so the
//! comparison passes against a directory this process does not own. The
//! adversary here is pathname substitution, and the harm is adopting another
//! root's evidence and later writing to or cleaning up a directory that was
//! never ours.
//!
//! # Why staging closes it
//!
//! The staged entry is created inside a directory this process has just
//! created, owns (mode `0700` on Unix) and holds open, so the create-to-open
//! window is inside a namespace that no other actor can reach by pathname and
//! that no operation here addresses by name. The install is then a single
//! kernel rename that either creates the destination entry or fails because it
//! already exists — never a replace, never a copy, never an
//! `exists`-then-rename. The installed entry is re-checked against the pinned
//! descriptor afterwards, so a destination substituted after the rename is
//! refused rather than adopted.
//!
//! # Supported platforms
//!
//! - Linux: `renameat2(..., RENAME_NOREPLACE)`.
//! - macOS: `renameatx_np(..., RENAME_EXCL)`.
//! - Windows: `NtSetInformationFile` with `FileRenameInformation`, which names
//!   the destination parent by retained handle and the source by the pinned
//!   entry handle, with `ReplaceIfExists` zero. No pathname takes part in the
//!   install, so an existing destination fails rather than being replaced.
//!
//! On Windows the staging directory and the staged entry are created relative
//! to retained handles (`NtCreateFile` with `RootDirectory`) and cleanup sets
//! the delete disposition on the descriptor that pins the entry, so no name is
//! resolved at any point in the arm. The staging directory still inherits its
//! parent's ACL rather than being given an owner-only one, so another principal
//! with access to the destination's parent can reach the staging namespace and
//! can remove it; it cannot redirect the create, the install or the cleanup,
//! because none of them resolves a name. See `crate::fsio::windows_nt`.
//!
//! Every other target refuses with [`PublishError::UnsupportedPlatform`]
//! **before** creating anything, and a filesystem that cannot honour the
//! no-replace flag refuses with [`PublishError::UnsupportedFilesystem`]. For
//! staging and publication there is deliberately no fallback: an unproved
//! publication is worse than a refusal, because the caller would go on to write
//! and clean up a root it cannot prove it owns.
//!
//! [`reserve_private_directory_at`] is the one deliberate exception. A history
//! rotation that only reserves an empty generation name must keep working on
//! NFS and Lustre, which cannot rename a directory no-replace, so a reservation
//! falls back to an exclusive create and reports the weaker
//! [`ReservationStrength::ExclusiveCreate`] guarantee instead of implying the
//! no-replace one. That fallback publishes an empty directory and never moves a
//! leaf into a name it adopted.

use std::ffi::{OsStr, OsString};
use std::fs;
use std::path::{Path, PathBuf};

#[cfg(windows)]
use crate::fsio::windows_nt;

/// Whether this target has an atomic no-replace directory publication.
///
/// A caller that must refuse *before* any effect checks this first; the
/// per-filesystem question can only be answered by attempting the rename.
pub const ATOMIC_NO_REPLACE_PUBLICATION: bool =
    cfg!(any(target_os = "linux", target_os = "macos", windows));

/// The single-component name the staged directory carries inside its staging
/// directory. Runtime-only: it is never persisted, and the final name is the
/// caller's.
const STAGED_ENTRY: &str = "root";

/// The destination name is taken.
#[cfg(windows)]
const ERROR_ALREADY_EXISTS: i32 = 183;
/// The destination name is taken, reported by the file-flavoured status.
#[cfg(windows)]
const ERROR_FILE_EXISTS: i32 = 80;
/// The filesystem does not support the operation at all.
#[cfg(windows)]
const ERROR_NOT_SUPPORTED: i32 = 50;
/// The filesystem does not implement the operation.
#[cfg(windows)]
const ERROR_INVALID_FUNCTION: i32 = 1;

/// Why a private directory could not be published atomically.
#[derive(Debug, thiserror::Error)]
pub enum PublishError {
    /// This target has no atomic no-replace directory publication.
    #[error(
        "atomic no-replace directory publication is unavailable on this target; refusing rather \
         than publishing a root whose ownership cannot be proved"
    )]
    UnsupportedPlatform,
    /// The filesystem or kernel cannot honour the no-replace flag.
    #[error(
        "the filesystem refused atomic no-replace publication ({0}); refusing rather than \
         overwriting an existing destination"
    )]
    UnsupportedFilesystem(std::io::Error),
    /// The destination name is already taken.
    #[error("the destination {0} already exists")]
    DestinationExists(PathBuf),
    /// The entry now at the destination is not the one that was staged.
    #[error("the installed directory is not the one that was staged")]
    IdentityChanged,
    /// The destination has no single-component file name to install under.
    #[error("the destination {0} has no single-component file name")]
    InvalidDestination(PathBuf),
    /// No private staging directory name was free within the retry budget.
    ///
    /// This is deliberately distinct from a taken destination: a caller that
    /// retries the next generation index on [`Self::DestinationExists`] must not
    /// retry a staging-name famine, which would walk every candidate index.
    #[error("no free private staging directory name was available after {attempts} attempts")]
    StagingExhausted {
        /// How many candidate names were tried.
        attempts: u32,
    },
    /// The underlying filesystem operation failed.
    #[error(transparent)]
    Io(#[from] std::io::Error),
}

/// Why an explicit post-install rollback could not complete.
#[derive(Debug, thiserror::Error)]
pub enum RollbackError {
    /// The no-replace rename never took effect; the destination was untouched.
    #[error("the installation rename did not take effect")]
    NotInstalled,
    /// The destination is missing or does not prove the installed identity.
    /// A successor is never removed.
    #[error("the installed destination is gone or was substituted")]
    Replaced,
    /// This platform cannot condition directory removal on the retained inode.
    /// No installed name is removed; inspection or a fresh destination is needed.
    #[error(
        "installed-directory removal refused: inode-conditional removal is unavailable; destination may hold an incomplete bundle and private staging may remain"
    )]
    UnverifiableRemoval,
    /// The installed identity was verified, but filesystem cleanup failed.
    #[error("installed directory cleanup failed")]
    Cleanup(#[source] PublishError),
}

/// Staging cleanup after a verified, durable directory installation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StagingCleanup {
    /// No safe removal was performed. Staging may remain; inspect manually.
    Deferred {
        /// Observational label only: not a pathname-to-inode binding, integrity
        /// guarantee, or authorization to remove whichever entry now occupies it.
        observed_path: PathBuf,
    },
    /// Windows accepted deletion on the pinned staging handle. Physical removal
    /// waits for the last handle to close.
    HandleDeleteRequested,
}

/// A verified installed directory and its explicit staging-cleanup disposition.
#[derive(Debug)]
#[must_use = "consume the installed directory and disclose deferred staging cleanup"]
pub struct PublishedDirectory {
    /// Duplicate of the descriptor that pins the installed directory.
    pub directory: fs::File,
    /// Whether staging cleanup was safely requested or remains deferred.
    pub staging_cleanup: StagingCleanup,
}

/// A private directory created and pinned inside a held staging directory, not
/// yet installed at its final name.
///
/// Dropping without an installation rename attempts to remove the empty owned
/// child through the held staging descriptor, never the destination. Unix always
/// retains the staging directory itself: even before installation, another parent
/// writer can replace its name. Stage-only success therefore leaves empty staging;
/// failures can retain nonempty staging. Once a rename takes effect, Unix Drop
/// leaves both names alone. Windows requests deletion on the pinned handles.
pub struct StagedDirectory {
    /// The pinned descriptor of the directory that will receive the entry.
    parent: fs::File,
    /// The pinned descriptor of the staging directory holding the staged entry.
    staging: fs::File,
    /// The staging directory's single-component name inside `parent`.
    staging_name: String,
    /// The pinned descriptor of the staged directory itself.
    held: fs::File,
    /// The single-component name the entry will be installed under.
    name: OsString,
    /// The destination, for refusal messages only.
    destination: PathBuf,
    /// Set once the entry is installed at the destination.
    is_installed: bool,
    /// Tracks the rename effect even if a later install operation fails.
    /// A Unix Drop must defer name-based cleanup after this effect.
    rename_took_effect: bool,
    #[cfg(test)]
    fail_after_rename: bool,
    #[cfg(test)]
    after_rollback_verify: Option<fn(&StagedDirectory)>,
    #[cfg(test)]
    before_staging_cleanup: Option<fn(&StagedDirectory)>,
}

impl StagedDirectory {
    /// Create and pin a new private directory staged for `destination`.
    ///
    /// The staging directory is created inside `destination`'s own parent, so
    /// the install is a same-filesystem rename. `destination`'s parent must
    /// already exist; this creates nothing outside the staging directory.
    ///
    /// # Errors
    ///
    /// [`PublishError::UnsupportedPlatform`] before any effect on a target with
    /// no atomic no-replace publication, and [`PublishError::Io`] when the
    /// parent cannot be opened or the staging directory cannot be created.
    pub fn stage_for(destination: &Path) -> Result<Self, PublishError> {
        if !ATOMIC_NO_REPLACE_PUBLICATION {
            return Err(PublishError::UnsupportedPlatform);
        }
        let name = destination
            .file_name()
            .ok_or_else(|| PublishError::InvalidDestination(destination.to_path_buf()))?;
        let parent_path = destination
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let parent = open_directory_no_follow(parent_path)?;
        Self::stage_in(parent, name, destination.to_path_buf())
    }

    /// Stage one private child beneath an already retained destination parent.
    ///
    /// Unlike [`Self::stage_for`], this never reopens the parent by pathname.
    pub fn stage_in_directory(parent: &fs::File, name: &OsStr) -> Result<Self, PublishError> {
        if !ATOMIC_NO_REPLACE_PUBLICATION {
            return Err(PublishError::UnsupportedPlatform);
        }
        let parent = parent.try_clone()?;
        Self::stage_in(parent, name, PathBuf::from(name))
    }

    fn stage_in(
        parent: fs::File,
        name: &OsStr,
        destination: PathBuf,
    ) -> Result<Self, PublishError> {
        let (staging_name, staging) = create_staging_directory(&parent)?;
        let held = create_private_directory(&staging, OsStr::new(STAGED_ENTRY))?;
        // The staged entry is inside a directory this process just created and
        // holds, so this comparison is a consistency check on our own work
        // rather than the fence itself; the fence is the staging namespace.
        verify_entry(&held, &staging, OsStr::new(STAGED_ENTRY))?;
        Ok(Self {
            parent,
            staging,
            staging_name,
            held,
            name: name.to_os_string(),
            destination,
            is_installed: false,
            rename_took_effect: false,
            #[cfg(test)]
            fail_after_rename: false,
            #[cfg(test)]
            after_rollback_verify: None,
            #[cfg(test)]
            before_staging_cleanup: None,
        })
    }

    /// The pinned descriptor of the staged directory.
    #[must_use]
    pub fn held(&self) -> &fs::File {
        &self.held
    }

    /// Install the staged directory at its destination, only if that name is
    /// absent, returning its pinned descriptor and cleanup disposition.
    /// Unix does not remove the now-empty staging directory by its mutable parent
    /// name. A successful installation is not a claim that staging is removed.
    ///
    /// # Errors
    ///
    /// [`PublishError::DestinationExists`] when the name is taken,
    /// [`PublishError::UnsupportedFilesystem`] when the filesystem cannot
    /// honour the no-replace flag, and [`PublishError::IdentityChanged`] when
    /// the entry at the destination is not the staged one. None of these
    /// removes or overwrites whatever is at the destination.
    pub fn install(&mut self) -> Result<PublishedDirectory, PublishError> {
        self.publish_no_replace()?;
        self.rename_took_effect = true;
        #[cfg(test)]
        if self.fail_after_rename {
            return Err(
                std::io::Error::other("forced failure after real installation rename").into(),
            );
        }
        // The rename is atomic and preserves the inode, so the installed entry
        // must be the pinned one. A mismatch means the destination was
        // substituted concurrently: refuse, and never remove the successor.
        verify_entry(&self.held, &self.parent, OsStr::new(&self.name))?;
        // Durability of the installed entry: the rename is only durable once
        // the receiving directory is synced.
        self.parent.sync_all()?;
        self.is_installed = true;
        #[cfg(test)]
        if let Some(hook) = self.before_staging_cleanup {
            hook(self);
        }
        // Parent-relative unlink cannot condition removal on the held inode.
        // Keep publication success separate from staging cleanup on Unix.
        let observed_path = self
            .destination
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."))
            .join(&self.staging_name);
        #[cfg(unix)]
        let staging_cleanup = StagingCleanup::Deferred { observed_path };
        #[cfg(not(unix))]
        let staging_cleanup = match remove_staging_directory(
            &self.parent,
            &self.staging,
            OsStr::new(&self.staging_name),
        ) {
            Ok(()) => StagingCleanup::HandleDeleteRequested,
            Err(_) => StagingCleanup::Deferred { observed_path },
        };
        Ok(PublishedDirectory {
            directory: self.held.try_clone()?,
            staging_cleanup,
        })
    }

    /// Install an empty reservation without a post-publication fallible step.
    ///
    /// The returned handle is cloned before the no-replace rename. After that
    /// rename this method performs no verification, sync, allocation, or cleanup
    /// that can fail the reservation and leave an empty final name behind.
    /// The empty reservation's parent is deliberately not synced: the caller
    /// must establish durability when it writes the first artifact. A staging
    /// failure publishes no new final name and can retain only private staging.
    /// A destination collision preserves the existing destination unchanged, and
    /// the caller may try another index. No successor is removed.
    pub fn install_unsynced_reservation(mut self) -> Result<fs::File, PublishError> {
        let directory = self.held.try_clone()?;
        #[cfg(test)]
        if forced_install::unsupported_no_replace() {
            return Err(PublishError::UnsupportedFilesystem(std::io::Error::from(
                std::io::ErrorKind::Unsupported,
            )));
        }
        self.publish_no_replace()?;
        self.rename_took_effect = true;
        self.is_installed = true;
        #[cfg(not(unix))]
        let _ =
            remove_staging_directory(&self.parent, &self.staging, OsStr::new(&self.staging_name));
        Ok(directory)
    }

    /// Consume this publisher to remove its empty installed directory.
    ///
    /// Only valid after the no-replace rename took effect, including when
    /// `install` subsequently failed. Callers must first remove their files
    /// through retained custody. A missing or replaced destination is an error;
    /// rollback never adopts or follows a successor.
    ///
    /// # Errors
    ///
    /// [`RollbackError::NotInstalled`] before the no-replace rename took effect;
    /// [`RollbackError::Replaced`] when the destination is gone or does not
    /// prove the installed identity; [`RollbackError::Cleanup`] for other
    /// cleanup failures, including nonempty contents. Unix returns
    /// [`RollbackError::UnverifiableRemoval`] without removing an installed name:
    /// a held parent descriptor cannot prevent its writer from substituting a
    /// successor between identity verification and name-based removal. The
    /// destination may hold an incomplete bundle and private staging may remain;
    /// inspect manually or use a fresh destination, not a same-name retry.
    /// Windows deletes the retained directory handle itself.
    pub fn rollback_install(self) -> Result<(), RollbackError> {
        if !self.rename_took_effect {
            return Err(RollbackError::NotInstalled);
        }
        verify_entry(&self.held, &self.parent, OsStr::new(&self.name))
            .map_err(|_| RollbackError::Replaced)?;
        #[cfg(test)]
        if let Some(hook) = self.after_rollback_verify {
            hook(&self);
        }
        #[cfg(unix)]
        {
            // unlinkat(AT_REMOVEDIR) names the parent's current child, not the
            // inode we verified. Neither supported Unix arm has a conditional
            // unlink-by-inode primitive, so leave all post-install names alone.
            Err(RollbackError::UnverifiableRemoval)
        }
        #[cfg(not(unix))]
        {
            // Windows deletes pinned handles; a successor at the installed name is
            // never addressed by either removal.
            remove_staging_directory(&self.parent, &self.held, OsStr::new(&self.name))
                .map_err(RollbackError::Cleanup)?;
            remove_staging_directory(&self.parent, &self.staging, OsStr::new(&self.staging_name))
                .map_err(RollbackError::Cleanup)?;
            self.parent
                .sync_all()
                .map_err(|error| RollbackError::Cleanup(error.into()))?;
            Ok(())
        }
    }

    /// Atomically install the staged entry at its destination, only if that
    /// name is absent.
    ///
    /// Linux's `RENAME_NOREPLACE` and macOS's `RENAME_EXCL` name the source
    /// inside the retained staging descriptor. Windows renames the pinned entry
    /// handle into the retained destination-parent handle, so the source side
    /// resolves no name at all.
    #[cfg(target_os = "linux")]
    fn publish_no_replace(&self) -> Result<(), PublishError> {
        use std::os::fd::AsRawFd;
        let from = entry_name(OsStr::new(STAGED_ENTRY))?;
        let to = entry_name(OsStr::new(&self.name))?;
        // SAFETY: both descriptors are retained for the call and both names are
        // checked single components; `renameat2` reads only those.
        let result = unsafe {
            libc::renameat2(
                self.staging.as_raw_fd(),
                from.as_ptr(),
                self.parent.as_raw_fd(),
                to.as_ptr(),
                libc::RENAME_NOREPLACE,
            )
        };
        classify_rename(result, &self.destination)
    }

    /// Atomically install the staged entry at its destination, only if that
    /// name is absent.
    #[cfg(target_os = "macos")]
    fn publish_no_replace(&self) -> Result<(), PublishError> {
        use std::os::fd::AsRawFd;
        let from = entry_name(OsStr::new(STAGED_ENTRY))?;
        let to = entry_name(OsStr::new(&self.name))?;
        // SAFETY: both descriptors are retained for the call and both names are
        // checked single components; `renameatx_np` reads only those.
        let result = unsafe {
            libc::renameatx_np(
                self.staging.as_raw_fd(),
                from.as_ptr(),
                self.parent.as_raw_fd(),
                to.as_ptr(),
                libc::RENAME_EXCL,
            )
        };
        classify_rename(result, &self.destination)
    }

    /// Atomically install the staged entry at its destination, only if that
    /// name is absent.
    #[cfg(windows)]
    fn publish_no_replace(&self) -> Result<(), PublishError> {
        windows_nt::rename_no_replace(&self.held, &self.parent, OsStr::new(&self.name))
            .map_err(|error| classify_nt_rename(error, &self.destination))
    }

    /// Refuse a target with no atomic no-replace publication, before any effect.
    #[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
    fn publish_no_replace(&self) -> Result<(), PublishError> {
        Err(PublishError::UnsupportedPlatform)
    }
}

#[cfg(unix)]
fn destination_exists(directory: &fs::File, name: &OsStr) -> Result<bool, PublishError> {
    use std::os::fd::AsRawFd;
    let encoded = entry_name(name)?;
    let mut ignored = std::mem::MaybeUninit::<libc::stat>::uninit();
    // SAFETY: the retained parent and checked name outlive `fstatat`; the output
    // buffer is valid and only the success result is inspected.
    let result = unsafe {
        libc::fstatat(
            directory.as_raw_fd(),
            encoded.as_ptr(),
            ignored.as_mut_ptr(),
            libc::AT_SYMLINK_NOFOLLOW,
        )
    };
    if result == 0 {
        return Ok(true);
    }
    let error = std::io::Error::last_os_error();
    if error.kind() == std::io::ErrorKind::NotFound {
        return Ok(false);
    }
    Err(PublishError::Io(error))
}

#[cfg(windows)]
fn destination_exists(directory: &fs::File, name: &OsStr) -> Result<bool, PublishError> {
    match windows_nt::open_relative(
        directory,
        name,
        windows_nt::FILE_READ_ATTRIBUTES | windows_nt::SYNCHRONIZE_ACCESS,
        windows_nt::FILE_OPEN,
        0,
        windows_nt::FILE_ATTRIBUTE_NORMAL,
    ) {
        Ok(_) => Ok(true),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(PublishError::Io(error)),
    }
}

#[cfg(not(any(unix, windows)))]
fn destination_exists(_directory: &fs::File, _name: &OsStr) -> Result<bool, PublishError> {
    Err(PublishError::UnsupportedPlatform)
}

/// The publication guarantee a [`reserve_private_directory_at`] reservation
/// established.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReservationStrength {
    /// The staged entry was installed with an atomic no-replace directory
    /// rename, so a destination created concurrently is refused by the kernel
    /// even if it appears between the precheck and the install.
    NoReplaceRename,
    /// The filesystem has no directory no-replace rename (NFS, Lustre and
    /// similar answer `EINVAL`/`EOPNOTSUPP`), so the name was reserved with an
    /// exclusive create. A taken name is still refused atomically, but an actor
    /// that can modify the parent could substitute the entry between the create
    /// and the open, and this reservation would adopt the successor. Callers
    /// should report this weaker guarantee rather than assume the no-replace
    /// one.
    ExclusiveCreate,
}

/// Reserve one private child at `name` without leaving an empty final directory
/// when staging or publication fails.
///
/// A settled existing destination is refused before any staging is allocated.
/// The no-replace rename remains the authority if a destination appears after
/// that precheck, so a true publication race leaves at most one staged residue.
/// This is the descriptor-relative reservation counterpart of
/// [`StagedDirectory::stage_for`] plus
/// [`StagedDirectory::install_unsynced_reservation`]. A no-replace reservation
/// does not sync the final parent; callers establish durability with their first
/// artifact write. Private staging can remain after failure or success.
///
/// A filesystem that cannot publish a staged directory no-replace falls back to
/// an exclusive create instead of refusing, because a history rotation into an
/// existing run directory must keep working on those filesystems; the returned
/// [`ReservationStrength`] says which guarantee was established. Neither path
/// syncs the final parent for an empty reservation, so the create is the last
/// step that can fail after the name is published; a create step that does fail
/// removes the still-empty child, and no reservation failure can strand an
/// empty generation name.
pub fn reserve_private_directory_at(
    directory: &fs::File,
    name: &OsStr,
) -> Result<(fs::File, ReservationStrength), PublishError> {
    if !ATOMIC_NO_REPLACE_PUBLICATION {
        return Err(PublishError::UnsupportedPlatform);
    }
    if destination_exists(directory, name)? {
        return Err(PublishError::DestinationExists(PathBuf::from(name)));
    }
    match StagedDirectory::stage_in_directory(directory, name)
        .and_then(StagedDirectory::install_unsynced_reservation)
    {
        Ok(directory) => Ok((directory, ReservationStrength::NoReplaceRename)),
        Err(PublishError::UnsupportedFilesystem(_)) => reserve_exclusive_directory(directory, name)
            .map(|directory| (directory, ReservationStrength::ExclusiveCreate)),
        Err(error) => Err(error),
    }
}

/// Reserve `name` with an exclusive create on a filesystem that cannot publish
/// a staged directory no-replace.
///
/// The create is itself exclusive, so a taken name is still refused and a
/// settled collision still reports [`PublishError::DestinationExists`] for the
/// caller to retry at the next index. It does not close the create-to-open
/// window the staged install closes; see [`ReservationStrength::ExclusiveCreate`].
///
/// Like the no-replace path, the reservation does not sync the final parent: an
/// empty generation defers name durability to the caller's first artifact move,
/// so the create is the last step that can fail after the name is published. A
/// create step that does fail there removes the still-empty child before
/// returning, because the caller is told no generation was reserved and holds no
/// descriptor for one: leaving the published name behind would strand exactly
/// the empty generation a failed rotation must not leave.
fn reserve_exclusive_directory(
    directory: &fs::File,
    name: &OsStr,
) -> Result<fs::File, PublishError> {
    match create_private_directory(directory, name) {
        Ok(created) => Ok(created),
        Err(PublishError::Io(error)) if error.kind() == std::io::ErrorKind::AlreadyExists => {
            Err(PublishError::DestinationExists(PathBuf::from(name)))
        }
        // Every other failure removed whatever child this call had already
        // published; a name it never published is never touched.
        Err(error) => Err(error),
    }
}

impl Drop for StagedDirectory {
    fn drop(&mut self) {
        if self.is_installed {
            return;
        }
        #[cfg(unix)]
        if self.rename_took_effect {
            // A post-install failure must not reintroduce name-based cleanup
            // through Drop after explicit rollback refused it.
            return;
        }
        let _ = remove_staged_entry(&self.staging, &self.held);
        // Even pre-install Drop cannot bind a parent entry's name to our held
        // staging inode. Unix retains that entry; Windows deletes by handle.
        #[cfg(not(unix))]
        let _ =
            remove_staging_directory(&self.parent, &self.staging, OsStr::new(&self.staging_name));
    }
}

/// How many candidate staging names one reservation tries before reporting
/// [`PublishError::StagingExhausted`].
///
/// A taken staging name is an entry some other writer left behind — a
/// *successful* Unix installation retains its staging leaf on purpose, so the
/// next process sharing this parent inherits every name its predecessors used,
/// and a crashed writer leaves one too. Exhaustion therefore means the parent's
/// name space for this pid is genuinely congested; the retry budget is a
/// deliberate stop against walking an unbounded index range, not evidence that
/// the directory is corrupted. The time-seeded base below is what keeps a fresh
/// process out of its predecessors' range, so the budget is only reached when
/// many processes really did collide.
const STAGING_ATTEMPTS: u32 = 64;

/// The process-wide staging ordinal counter, advanced without wrapping.
///
/// It is initialised on first use from [`staging_ordinal_base`] rather than
/// from a literal, so a fresh process can be placed in an ordinal range no
/// earlier process on the same directory reached.
static NEXT_STAGING: std::sync::OnceLock<std::sync::atomic::AtomicU64> = std::sync::OnceLock::new();

/// The ordinal a fresh process starts its staging sequence from.
///
/// Retained staging leaves make a zero-based start unsafe: pid 1 containers
/// sharing one results volume would each begin at zero and walk the previous
/// container's leaves until [`STAGING_ATTEMPTS`] ran out and publication failed
/// for good. [`super::staging_name`] already owns the time-seeded base for the
/// same reason, so this site reuses it instead of inventing a second sequence.
fn staging_ordinal_base() -> u64 {
    super::staging_name::process_ordinal_base()
}

/// The process-wide counter, seeded once from [`staging_ordinal_base`].
fn staging_counter() -> &'static std::sync::atomic::AtomicU64 {
    NEXT_STAGING.get_or_init(|| std::sync::atomic::AtomicU64::new(staging_ordinal_base()))
}

/// Thread-local ordinal override so a test can make a known staging-name range
/// collide instead of racing the process-wide counter.
#[cfg(test)]
mod forced_staging {
    use std::cell::Cell;

    thread_local! {
        static NEXT: Cell<Option<u64>> = const { Cell::new(None) };
    }

    /// Claim from the forced sequence when this thread has one.
    pub(super) fn claim() -> Option<std::io::Result<u64>> {
        NEXT.with(|next| {
            let current = next.get()?;
            Some(match current.checked_add(1) {
                Some(following) => {
                    next.set(Some(following));
                    Ok(current)
                }
                None => Err(std::io::Error::other("staging identity counter exhausted")),
            })
        })
    }

    /// Ends the override for this thread when dropped.
    #[cfg(unix)]
    pub(super) struct ForcedOrdinals(());

    #[cfg(unix)]
    impl Drop for ForcedOrdinals {
        fn drop(&mut self) {
            NEXT.with(|next| next.set(None));
        }
    }

    /// Force this thread's staging ordinals to start at `start`.
    ///
    /// # Panics
    ///
    /// When this thread already holds a [`ForcedOrdinals`] guard.
    #[cfg(unix)]
    pub(super) fn force_ordinals_from(start: u64) -> ForcedOrdinals {
        NEXT.with(|next| {
            assert!(next.get().is_none(), "staging ordinals are already forced");
            next.set(Some(start));
        });
        ForcedOrdinals(())
    }
}

/// Thread-local test hook that makes the no-replace install answer as an
/// unsupported filesystem, so the exclusive-create fallback is observable.
#[cfg(test)]
mod forced_install {
    use std::cell::Cell;

    thread_local! {
        static FORCED: Cell<bool> = const { Cell::new(false) };
    }

    /// Whether this thread forced the unsupported-filesystem answer.
    pub(super) fn unsupported_no_replace() -> bool {
        FORCED.with(Cell::get)
    }

    /// Ends the override for this thread when dropped.
    #[cfg(unix)]
    pub(super) struct ForcedUnsupportedInstall(());

    #[cfg(unix)]
    impl Drop for ForcedUnsupportedInstall {
        fn drop(&mut self) {
            FORCED.with(|forced| forced.set(false));
        }
    }

    /// Force the no-replace install to report an unsupported filesystem.
    ///
    /// # Panics
    ///
    /// When this thread already holds a [`ForcedUnsupportedInstall`] guard.
    #[cfg(unix)]
    pub(super) fn force_unsupported_install() -> ForcedUnsupportedInstall {
        FORCED.with(|forced| {
            assert!(
                !forced.get(),
                "the unsupported-install override is already forced"
            );
            forced.set(true);
        });
        ForcedUnsupportedInstall(())
    }
}

/// Thread-local test hook that makes the step pinning a just-created child fail,
/// so the post-create cleanup is observable without an opener that fails after a
/// successful exclusive create.
#[cfg(test)]
mod forced_create_pin {
    use std::cell::Cell;

    thread_local! {
        static FORCED: Cell<Option<i32>> = const { Cell::new(None) };
    }

    /// The errno the pin step must report for this thread, if forced.
    #[cfg(unix)]
    pub(super) fn failure() -> Option<i32> {
        FORCED.with(Cell::get)
    }

    /// Ends the override for this thread when dropped.
    #[cfg(unix)]
    pub(super) struct ForcedCreatePinFailure(());

    #[cfg(unix)]
    impl Drop for ForcedCreatePinFailure {
        fn drop(&mut self) {
            FORCED.with(|forced| forced.set(None));
        }
    }

    /// Force the pin step to fail with `code`.
    ///
    /// # Panics
    ///
    /// When this thread already holds a [`ForcedCreatePinFailure`] guard.
    #[cfg(unix)]
    pub(super) fn force(code: i32) -> ForcedCreatePinFailure {
        FORCED.with(|forced| {
            assert!(
                forced.get().is_none(),
                "the create pin step is already forced"
            );
            forced.set(Some(code));
        });
        ForcedCreatePinFailure(())
    }
}

/// Claim a runtime-only staging ordinal without wrapping or resetting on cleanup.
///
/// The counter is a parameter so a test can drive its own sequence instead of
/// racing the process-wide [`NEXT_STAGING`]; production always passes that
/// static.
fn claim_staging_ordinal(next: &std::sync::atomic::AtomicU64) -> Result<u64, PublishError> {
    use std::sync::atomic::Ordering;
    #[cfg(test)]
    if let Some(claimed) = forced_staging::claim() {
        return claimed.map_err(PublishError::Io);
    }
    next.try_update(Ordering::Relaxed, Ordering::Relaxed, |next| {
        next.checked_add(1)
    })
    .map_err(|_| std::io::Error::other("staging identity counter exhausted").into())
}

/// Create one staging directory inside `parent`, retrying on a taken name.
fn create_staging_directory(parent: &fs::File) -> Result<(String, fs::File), PublishError> {
    create_staging_directory_from(parent, staging_counter())
}

/// Create one staging directory inside `parent` from `next`'s ordinal sequence.
///
/// The counter is a parameter so a test can start a sequence where a fresh
/// process would instead of racing the process-wide [`NEXT_STAGING`].
fn create_staging_directory_from(
    parent: &fs::File,
    next: &std::sync::atomic::AtomicU64,
) -> Result<(String, fs::File), PublishError> {
    for _ in 0..STAGING_ATTEMPTS {
        let ordinal = claim_staging_ordinal(next)?;
        let name = format!(".aiperf-staging-{}-{ordinal}", std::process::id());
        match create_private_directory(parent, OsStr::new(&name)) {
            Ok(directory) => return Ok((name, directory)),
            Err(PublishError::Io(error)) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                continue;
            }
            Err(error) => return Err(error),
        }
    }
    Err(PublishError::StagingExhausted {
        attempts: STAGING_ATTEMPTS,
    })
}

/// Open one directory without following a final symlink.
#[cfg(unix)]
fn open_directory_no_follow(path: &Path) -> Result<fs::File, PublishError> {
    use std::os::unix::fs::OpenOptionsExt;
    Ok(fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_CLOEXEC | libc::O_DIRECTORY | libc::O_NOFOLLOW)
        .open(path)?)
}

/// Open one directory without following a final reparse point.
///
/// This is the arm's only pathname-addressed operation, and it exists to
/// establish the first retained handle; everything after it is expressed
/// against that handle. [`windows_nt::open_directory_path`] opens a junction or
/// symlink at the final component instead of traversing it, so it is observed
/// and refused — the `O_NOFOLLOW` behaviour above.
#[cfg(windows)]
fn open_directory_no_follow(path: &Path) -> Result<fs::File, PublishError> {
    windows_nt::open_directory_path(path).map_err(PublishError::Io)
}

/// Whether a retained handle names a directory that is not a reparse point.
#[cfg(windows)]
fn is_plain_directory(directory: &fs::File) -> Result<bool, PublishError> {
    let attributes = windows_nt::attributes(directory).map_err(PublishError::Io)?;
    Ok(attributes.is_directory() && !attributes.is_reparse_point())
}

#[cfg(not(any(unix, windows)))]
fn open_directory_no_follow(_path: &Path) -> Result<fs::File, PublishError> {
    Err(PublishError::UnsupportedPlatform)
}

/// Exclusively create one owner-private child directory and pin it.
///
/// Once `mkdirat` publishes the name, every failure removes the still-empty
/// child before returning: the caller receives no descriptor for it, so it
/// cannot clean the name up later, and a published reservation with nothing
/// under it reads as an archived generation whose artifacts are missing.
#[cfg(unix)]
fn create_private_directory(parent: &fs::File, name: &OsStr) -> Result<fs::File, PublishError> {
    use std::os::fd::AsRawFd;
    let encoded = entry_name(name)?;
    // SAFETY: a retained parent descriptor and a checked single component;
    // `mkdirat` is exclusive and reads only those.
    if unsafe { libc::mkdirat(parent.as_raw_fd(), encoded.as_ptr(), 0o700) } < 0 {
        // Nothing was published, so a name that is already taken is never
        // removed by the cleanup below.
        return Err(PublishError::Io(std::io::Error::last_os_error()));
    }
    match pin_created_directory(parent, &encoded) {
        Ok(directory) => Ok(directory),
        Err(error) => {
            remove_empty_child(parent, name, None);
            Err(error)
        }
    }
}

/// Open the child `mkdirat` just published and prove it is a directory.
///
/// Any failure here leaves the published name behind unless the caller removes
/// it; [`create_private_directory`] is that caller.
#[cfg(unix)]
fn pin_created_directory(
    parent: &fs::File,
    encoded: &std::ffi::CStr,
) -> Result<fs::File, PublishError> {
    use std::os::fd::{AsRawFd, FromRawFd};
    #[cfg(test)]
    if let Some(code) = forced_create_pin::failure() {
        return Err(PublishError::Io(std::io::Error::from_raw_os_error(code)));
    }
    // SAFETY: the parent descriptor is retained for the call and the name is a
    // checked single component.
    let descriptor = unsafe {
        libc::openat(
            parent.as_raw_fd(),
            encoded.as_ptr(),
            libc::O_RDONLY | libc::O_CLOEXEC | libc::O_NOFOLLOW | libc::O_DIRECTORY,
        )
    };
    if descriptor < 0 {
        return Err(PublishError::Io(std::io::Error::last_os_error()));
    }
    // `openat` returned a unique owned descriptor on the successful branch.
    let directory = unsafe { fs::File::from_raw_fd(descriptor) };
    if !directory.metadata()?.is_dir() {
        return Err(PublishError::IdentityChanged);
    }
    Ok(directory)
}

/// Exclusively create one child directory and pin it.
///
/// The create is relative to the retained parent handle — the `mkdirat`
/// equivalent — so no pathname names the new directory. It is exclusive, and a
/// taken name is reported as `AlreadyExists`, which the staging-name retry
/// depends on. Once `FILE_CREATE` succeeds a later failure sets the delete
/// disposition on the pinned child, so the published name is not left empty.
#[cfg(windows)]
fn create_private_directory(parent: &fs::File, name: &OsStr) -> Result<fs::File, PublishError> {
    let (directory, _) = windows_nt::open_relative(
        parent,
        name,
        windows_nt::directory_access(),
        windows_nt::FILE_CREATE,
        windows_nt::FILE_DIRECTORY_FILE,
        windows_nt::FILE_ATTRIBUTE_DIRECTORY,
    )
    .map_err(PublishError::Io)?;
    if let Err(error) = windows_nt::ensure_kind(&directory, true) {
        remove_empty_child(parent, name, Some(&directory));
        return Err(PublishError::Io(error));
    }
    Ok(directory)
}

#[cfg(not(any(unix, windows)))]
fn create_private_directory(_parent: &fs::File, _name: &OsStr) -> Result<fs::File, PublishError> {
    Err(PublishError::UnsupportedPlatform)
}

/// Best-effort removal of a just-created child that is still empty.
///
/// `pinned` is the descriptor the create returned, or `None` where the create
/// failed before returning one. Unix removes the retained parent's current entry
/// and `AT_REMOVEDIR` refuses anything that is not an empty directory, so
/// a successor another writer has since populated is left alone. Windows sets
/// the delete disposition on the descriptor that pins the child and never
/// resolves a name; a Windows create that fails after publication always has
/// that descriptor. Cleanup never replaces the caller's error.
#[cfg(unix)]
fn remove_empty_child(parent: &fs::File, name: &OsStr, _pinned: Option<&fs::File>) {
    use std::os::fd::AsRawFd;
    let Ok(encoded) = entry_name(name) else {
        return;
    };
    // SAFETY: a retained parent descriptor and a checked single component;
    // `unlinkat` reads only those.
    unsafe {
        libc::unlinkat(parent.as_raw_fd(), encoded.as_ptr(), libc::AT_REMOVEDIR);
    }
}

#[cfg(windows)]
fn remove_empty_child(_parent: &fs::File, _name: &OsStr, pinned: Option<&fs::File>) {
    if let Some(child) = pinned {
        let _ = windows_nt::delete(child);
    }
}

/// Require that `name` under `parent` is the directory `held` pins.
#[cfg(unix)]
fn verify_entry(held: &fs::File, parent: &fs::File, name: &OsStr) -> Result<(), PublishError> {
    use std::os::fd::{AsRawFd, FromRawFd};
    use std::os::unix::fs::MetadataExt;
    let encoded = entry_name(name)?;
    // SAFETY: the parent descriptor is retained for the call and the name is a
    // checked single component.
    let descriptor = unsafe {
        libc::openat(
            parent.as_raw_fd(),
            encoded.as_ptr(),
            libc::O_RDONLY | libc::O_CLOEXEC | libc::O_NOFOLLOW | libc::O_DIRECTORY,
        )
    };
    if descriptor < 0 {
        return Err(PublishError::Io(std::io::Error::last_os_error()));
    }
    // SAFETY: `openat` returned a unique owned descriptor on the successful branch.
    let named = unsafe { fs::File::from_raw_fd(descriptor) };
    let held = held.metadata()?;
    let named = named.metadata()?;
    if !held.is_dir() || !named.is_dir() || held.dev() != named.dev() || held.ino() != named.ino() {
        return Err(PublishError::IdentityChanged);
    }
    Ok(())
}

/// Require that `name` under `parent` is the directory `held` pins.
///
/// The entry is opened relative to the retained parent handle, so the recheck
/// observes the name's current occupant without a pathname being resolved.
#[cfg(windows)]
fn verify_entry(held: &fs::File, parent: &fs::File, name: &OsStr) -> Result<(), PublishError> {
    let (named, _) = windows_nt::open_relative(
        parent,
        name,
        windows_nt::directory_access(),
        windows_nt::FILE_OPEN,
        windows_nt::FILE_DIRECTORY_FILE,
        windows_nt::FILE_ATTRIBUTE_DIRECTORY,
    )
    .map_err(PublishError::Io)?;
    windows_nt::ensure_kind(&named, true).map_err(PublishError::Io)?;
    let held_identity = windows_nt::file_identity(held).map_err(PublishError::Io)?;
    let named_identity = windows_nt::file_identity(&named).map_err(PublishError::Io)?;
    if !is_plain_directory(held)? || held_identity != named_identity {
        return Err(PublishError::IdentityChanged);
    }
    Ok(())
}

#[cfg(not(any(unix, windows)))]
fn verify_entry(_held: &fs::File, _parent: &fs::File, _name: &OsStr) -> Result<(), PublishError> {
    Err(PublishError::UnsupportedPlatform)
}

/// Remove one entry (directory only) relative to a retained descriptor.
#[cfg(unix)]
fn remove_entry_at(parent: &fs::File, name: &OsStr) -> Result<(), PublishError> {
    use std::os::fd::AsRawFd;
    let encoded = entry_name(name)?;
    // SAFETY: a retained parent descriptor and a checked single component;
    // `unlinkat` reads only those.
    if unsafe { libc::unlinkat(parent.as_raw_fd(), encoded.as_ptr(), libc::AT_REMOVEDIR) } < 0 {
        return Err(PublishError::Io(std::io::Error::last_os_error()));
    }
    Ok(())
}

/// Remove the staged entry from its staging directory.
#[cfg(unix)]
fn remove_staged_entry(staging: &fs::File, _held: &fs::File) -> Result<(), PublishError> {
    remove_entry_at(staging, OsStr::new(STAGED_ENTRY))
}

/// Remove the staged entry from its staging directory.
///
/// The delete disposition is set on the descriptor that pins the entry itself,
/// so no name is resolved and a successor that took the name is never removed.
#[cfg(windows)]
fn remove_staged_entry(_staging: &fs::File, held: &fs::File) -> Result<(), PublishError> {
    windows_nt::delete(held).map_err(PublishError::Io)
}

/// Remove the staging directory from the destination's parent.
///
/// The delete disposition is set on the descriptor that pins the staging
/// directory itself, so the parent's name for it is never resolved.
#[cfg(windows)]
fn remove_staging_directory(
    _parent: &fs::File,
    staging: &fs::File,
    _name: &OsStr,
) -> Result<(), PublishError> {
    windows_nt::delete(staging).map_err(PublishError::Io)
}

#[cfg(not(any(unix, windows)))]
fn remove_staged_entry(_staging: &fs::File, _held: &fs::File) -> Result<(), PublishError> {
    Err(PublishError::UnsupportedPlatform)
}

#[cfg(not(any(unix, windows)))]
fn remove_staging_directory(
    _parent: &fs::File,
    _staging: &fs::File,
    _name: &OsStr,
) -> Result<(), PublishError> {
    Err(PublishError::UnsupportedPlatform)
}

/// Classify one rename result without ever falling back to an overwrite.
#[cfg(any(target_os = "linux", target_os = "macos"))]
fn classify_rename(result: libc::c_int, destination: &Path) -> Result<(), PublishError> {
    if result == 0 {
        return Ok(());
    }
    let error = std::io::Error::last_os_error();
    match error.raw_os_error() {
        Some(libc::EEXIST) => Err(PublishError::DestinationExists(destination.to_path_buf())),
        // The kernel or the filesystem cannot honour the no-replace flag.
        // Overwriting here would silently adopt whatever is at the
        // destination, so the refusal is the whole behavior.
        Some(libc::ENOSYS | libc::EINVAL | libc::EOPNOTSUPP) => {
            Err(PublishError::UnsupportedFilesystem(error))
        }
        _ => Err(PublishError::Io(error)),
    }
}

/// Classify one NT rename failure without ever falling back to an overwrite.
#[cfg(windows)]
fn classify_nt_rename(error: std::io::Error, destination: &Path) -> PublishError {
    match error.raw_os_error() {
        Some(ERROR_ALREADY_EXISTS | ERROR_FILE_EXISTS) => {
            PublishError::DestinationExists(destination.to_path_buf())
        }
        // The filesystem cannot rename a directory at all. Overwriting is not
        // an alternative, so the refusal is the whole behavior.
        Some(ERROR_NOT_SUPPORTED | ERROR_INVALID_FUNCTION) => {
            PublishError::UnsupportedFilesystem(error)
        }
        _ => PublishError::Io(error),
    }
}

/// The single-component entry-name rule, owned by the artifact-file module so
/// the rule has one definition; this only re-labels its refusal.
#[cfg(unix)]
fn entry_name(name: &OsStr) -> Result<std::ffi::CString, PublishError> {
    crate::fsio::artifact_file::artifact_entry_name(name)
        .map_err(|_| PublishError::InvalidDestination(PathBuf::from(name)))
}

#[cfg(all(test, unix))]
mod tests {
    use std::os::unix::fs::MetadataExt;

    use super::*;

    fn destination(root: &Path, name: &str) -> PathBuf {
        root.join(name)
    }

    #[test]
    fn a_staged_directory_installs_at_an_absent_name_with_its_identity_intact() {
        let temporary = tempfile::tempdir().unwrap();
        let target = destination(temporary.path(), "run");
        let mut staged = StagedDirectory::stage_for(&target).unwrap();
        let held = staged.held().metadata().unwrap();
        let installed = staged.install().unwrap();
        let installed_metadata = installed.directory.metadata().unwrap();
        assert!(target.is_dir());
        assert_eq!(held.dev(), installed_metadata.dev());
        assert_eq!(held.ino(), installed_metadata.ino());
        assert!(matches!(
            &installed.staging_cleanup,
            StagingCleanup::Deferred { .. }
        ));
        let staging = temporary.path().join(&staged.staging_name);
        let named_staging = staging.metadata().unwrap();
        let held_staging = staged.staging.metadata().unwrap();
        assert_eq!(named_staging.dev(), held_staging.dev());
        assert_eq!(named_staging.ino(), held_staging.ino());
        assert_eq!(named_staging.mode() & 0o777, 0o700);
        assert_eq!(named_staging.uid(), unsafe { libc::geteuid() });
        assert_eq!(std::fs::read_dir(&staging).unwrap().count(), 0);
        drop(staged);
        assert!(
            staging.is_dir(),
            "successful publication does not silently name-unlink staging"
        );
    }

    #[test]
    fn an_existing_destination_is_refused_and_left_untouched() {
        let temporary = tempfile::tempdir().unwrap();
        let target = destination(temporary.path(), "run");
        std::fs::create_dir(&target).unwrap();
        std::fs::write(target.join("evidence"), b"successor").unwrap();
        let mut staged = StagedDirectory::stage_for(&target).unwrap();
        let error = staged.install().unwrap_err();
        assert!(
            matches!(error, PublishError::DestinationExists(_)),
            "{error}"
        );
        // The successor is neither replaced nor removed.
        assert_eq!(
            std::fs::read(target.join("evidence")).unwrap(),
            b"successor"
        );
    }

    /// The adversarial case the exclusive-mkdir approach cannot survive: the
    /// destination appears between the staged create and the install.
    #[test]
    fn a_destination_created_after_staging_is_refused_and_never_adopted() {
        let temporary = tempfile::tempdir().unwrap();
        let target = destination(temporary.path(), "run");
        let mut staged = StagedDirectory::stage_for(&target).unwrap();
        // A concurrent actor wins the name with its own directory.
        std::fs::create_dir(&target).unwrap();
        std::fs::write(target.join("evidence"), b"another root").unwrap();
        let error = staged.install().unwrap_err();
        assert!(
            matches!(error, PublishError::DestinationExists(_)),
            "{error}"
        );
        assert_eq!(
            std::fs::read(target.join("evidence")).unwrap(),
            b"another root"
        );
    }

    /// A destination substituted *after* the install is refused by the identity
    /// recheck rather than adopted, even when the successor is byte-identical.
    #[test]
    fn a_destination_replaced_after_install_is_detected_by_identity() {
        let temporary = tempfile::tempdir().unwrap();
        let target = destination(temporary.path(), "run");
        let mut staged = StagedDirectory::stage_for(&target).unwrap();
        let _published = staged.install().unwrap();
        // A successor with identical contents but a different inode.
        std::fs::remove_dir(&target).unwrap();
        std::fs::create_dir(&target).unwrap();
        std::fs::write(target.join("plan.json"), b"{}").unwrap();
        let error = verify_entry(staged.held(), &staged.parent, OsStr::new("run")).unwrap_err();
        assert!(matches!(error, PublishError::IdentityChanged), "{error}");
    }

    #[test]
    fn dropping_without_installing_leaves_the_destination_absent() {
        let temporary = tempfile::tempdir().unwrap();
        let target = destination(temporary.path(), "run");
        let staged = StagedDirectory::stage_for(&target).unwrap();
        let staging = temporary.path().join(&staged.staging_name);
        let held_staging = staged.staging.metadata().unwrap();
        assert!(!target.exists());
        drop(staged);
        assert!(!target.exists(), "a dropped staging leaves no destination");
        let named_staging = staging.metadata().unwrap();
        assert_eq!(named_staging.dev(), held_staging.dev());
        assert_eq!(named_staging.ino(), held_staging.ino());
        assert_eq!(
            std::fs::read_dir(&staging).unwrap().count(),
            0,
            "owned empty child is removed"
        );
        assert_eq!(
            std::fs::read_dir(temporary.path()).unwrap().count(),
            1,
            "only deferred staging remains"
        );
    }

    #[test]
    fn a_destination_without_a_file_name_is_refused() {
        // `StagedDirectory` deliberately has no `Debug`, so the refusal is
        // matched rather than unwrapped.
        let error = match StagedDirectory::stage_for(Path::new("/")) {
            Ok(_) => panic!("a destination with no file name must be refused"),
            Err(error) => error,
        };
        assert!(
            matches!(error, PublishError::InvalidDestination(_)),
            "{error}"
        );
    }

    #[test]
    fn the_staged_directory_is_owner_private() {
        let temporary = tempfile::tempdir().unwrap();
        let target = destination(temporary.path(), "run");
        let staged = StagedDirectory::stage_for(&target).unwrap();
        let metadata = staged.held().metadata().unwrap();
        assert_eq!(metadata.mode() & 0o777, 0o700);
        assert_eq!(metadata.uid(), unsafe { libc::geteuid() });
    }

    #[test]
    fn dropping_uninstalled_stage_preserves_parent_name_successors_and_cleans_owned_child() {
        for populated in [false, true] {
            let root = tempfile::tempdir().unwrap();
            let target = root.path().join("run");
            let staged = StagedDirectory::stage_for(&target).unwrap();
            let staging = root.path().join(&staged.staging_name);
            let displaced = staging.with_extension("displaced");
            let original_staging = staged.staging.metadata().unwrap();
            std::fs::rename(&staging, &displaced).unwrap();
            std::fs::create_dir(&staging).unwrap();
            if populated {
                std::fs::write(staging.join("successor"), b"not ours").unwrap();
            }
            let successor = staging.metadata().unwrap();
            drop(staged);
            let after = staging.metadata().unwrap();
            assert_eq!(
                (after.dev(), after.ino()),
                (successor.dev(), successor.ino())
            );
            assert_eq!(displaced.metadata().unwrap().ino(), original_staging.ino());
            assert_eq!(
                std::fs::read_dir(&displaced).unwrap().count(),
                0,
                "Drop still removes the empty owned root through retained staging custody"
            );
            assert!(!displaced.join(STAGED_ENTRY).exists());
            assert!(!target.exists());
            if populated {
                assert_eq!(
                    std::fs::read(staging.join("successor")).unwrap(),
                    b"not ours"
                );
            } else {
                assert_eq!(std::fs::read_dir(&staging).unwrap().count(), 0);
            }
        }
    }

    #[test]
    fn dropping_uninstalled_nonempty_stage_preserves_retained_contents() {
        let root = tempfile::tempdir().unwrap();
        let target = root.path().join("run");
        let staged = StagedDirectory::stage_for(&target).unwrap();
        let staging = root.path().join(&staged.staging_name);
        let sentinel = staging.join(STAGED_ENTRY).join("captured");
        std::fs::write(&sentinel, b"retained evidence").unwrap();
        drop(staged);
        assert!(!target.exists());
        assert_eq!(std::fs::read(sentinel).unwrap(), b"retained evidence");
    }
}

#[cfg(all(test, windows))]
mod windows_tests {
    use super::*;

    fn destination(root: &Path, name: &str) -> PathBuf {
        root.join(name)
    }

    /// The pinned handle's volume serial number and file index, which is the
    /// identity the install and the recheck both compare.
    #[expect(
        clippy::unwrap_used,
        reason = "panic-lint ratchet: windows-only test helper under cfg(all(test, ...)), which clippy does not treat as test code"
    )]
    fn identity(file: &fs::File) -> windows_nt::FileIdentity {
        windows_nt::file_identity(file).unwrap()
    }

    #[test]
    fn a_staged_directory_installs_at_an_absent_name_with_its_identity_intact() {
        let temporary = tempfile::tempdir().unwrap();
        let target = destination(temporary.path(), "run");
        let mut staged = StagedDirectory::stage_for(&target).unwrap();
        let held = identity(staged.held());
        let installed = identity(&staged.install().unwrap().directory);
        assert!(target.is_dir());
        assert_eq!(held, installed);
        // No staging directory survives a successful install.
        let leftovers: Vec<_> = std::fs::read_dir(temporary.path())
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .filter(|name| name.to_string_lossy().starts_with(".aiperf-staging-"))
            .collect();
        assert!(leftovers.is_empty(), "{leftovers:?}");
    }

    #[test]
    fn an_existing_destination_is_refused_and_left_untouched() {
        let temporary = tempfile::tempdir().unwrap();
        let target = destination(temporary.path(), "run");
        std::fs::create_dir(&target).unwrap();
        std::fs::write(target.join("evidence"), b"successor").unwrap();
        let mut staged = StagedDirectory::stage_for(&target).unwrap();
        let error = staged.install().unwrap_err();
        assert!(
            matches!(error, PublishError::DestinationExists(_)),
            "{error}"
        );
        // The successor is neither replaced nor removed.
        assert_eq!(
            std::fs::read(target.join("evidence")).unwrap(),
            b"successor"
        );
    }

    /// The adversarial case the exclusive-mkdir approach cannot survive: the
    /// destination appears between the staged create and the install.
    #[test]
    fn a_destination_created_after_staging_is_refused_and_never_adopted() {
        let temporary = tempfile::tempdir().unwrap();
        let target = destination(temporary.path(), "run");
        let mut staged = StagedDirectory::stage_for(&target).unwrap();
        // A concurrent actor wins the name with its own directory.
        std::fs::create_dir(&target).unwrap();
        std::fs::write(target.join("evidence"), b"another root").unwrap();
        let error = staged.install().unwrap_err();
        assert!(
            matches!(error, PublishError::DestinationExists(_)),
            "{error}"
        );
        assert_eq!(
            std::fs::read(target.join("evidence")).unwrap(),
            b"another root"
        );
    }

    /// A destination substituted *after* the install is refused by the identity
    /// recheck rather than adopted, even when the successor is byte-identical.
    #[test]
    fn a_destination_replaced_after_install_is_detected_by_identity() {
        let temporary = tempfile::tempdir().unwrap();
        let target = destination(temporary.path(), "run");
        let mut staged = StagedDirectory::stage_for(&target).unwrap();
        let _published = staged.install().unwrap();
        // A successor with identical contents but a different file index.
        std::fs::remove_dir(&target).unwrap();
        std::fs::create_dir(&target).unwrap();
        std::fs::write(target.join("plan.json"), b"{}").unwrap();
        let error = verify_entry(staged.held(), &staged.parent, OsStr::new("run")).unwrap_err();
        assert!(matches!(error, PublishError::IdentityChanged), "{error}");
    }

    #[test]
    fn dropping_without_installing_leaves_the_destination_absent() {
        let temporary = tempfile::tempdir().unwrap();
        let target = destination(temporary.path(), "run");
        {
            let staged = StagedDirectory::stage_for(&target).unwrap();
            assert!(!target.exists());
            drop(staged);
        }
        assert!(!target.exists(), "a dropped staging leaves no root");
        let leftovers: Vec<_> = std::fs::read_dir(temporary.path())
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect();
        assert!(leftovers.is_empty(), "{leftovers:?}");
    }

    #[test]
    fn a_destination_without_a_file_name_is_refused() {
        // `StagedDirectory` deliberately has no `Debug`, so the refusal is
        // matched rather than unwrapped.
        let error = match StagedDirectory::stage_for(Path::new("/")) {
            Ok(_) => panic!("a destination with no file name must be refused"),
            Err(error) => error,
        };
        assert!(
            matches!(error, PublishError::InvalidDestination(_)),
            "{error}"
        );
    }

    /// A name that is not one plain component of the parent's namespace is
    /// refused before any handle-relative operation is attempted, so path and
    /// stream separators and the `.`/`..` components are never reinterpreted.
    #[test]
    fn a_name_that_is_not_one_plain_component_is_refused() {
        let temporary = tempfile::tempdir().unwrap();
        let parent = windows_nt::open_directory_path(temporary.path()).unwrap();
        let entry = std::fs::File::create(temporary.path().join("entry")).unwrap();
        for name in [
            "",
            ".",
            "..",
            "a\\b",
            "a/b",
            "..\\outside",
            "../outside",
            "stream:name",
        ] {
            let error = windows_nt::open_relative(
                &parent,
                OsStr::new(name),
                windows_nt::directory_access(),
                windows_nt::FILE_OPEN,
                windows_nt::FILE_DIRECTORY_FILE,
                windows_nt::FILE_ATTRIBUTE_DIRECTORY,
            )
            .unwrap_err();
            assert_eq!(error.kind(), std::io::ErrorKind::InvalidInput, "{name:?}");
            for result in [
                windows_nt::rename_no_replace(&entry, &parent, OsStr::new(name)),
                windows_nt::rename_replace(&entry, &parent, OsStr::new(name)),
            ] {
                let error = result.unwrap_err();
                assert_eq!(error.kind(), std::io::ErrorKind::InvalidInput, "{name:?}");
            }
        }
    }
}

#[cfg(all(test, any(target_os = "linux", target_os = "macos", windows)))]
mod rollback_tests {
    use super::*;

    #[cfg(windows)]
    #[test]
    fn rollback_after_real_rename_failure_leaves_parent_clean() {
        let root = tempfile::tempdir().unwrap();
        let target = root.path().join("run");
        let mut staged = StagedDirectory::stage_for(&target).unwrap();
        staged.fail_after_rename = true;
        assert!(staged.install().is_err());
        assert!(target.is_dir(), "failure must occur AFTER the real rename");
        staged.rollback_install().unwrap();
        assert!(!target.exists());
        assert_eq!(std::fs::read_dir(root.path()).unwrap().count(), 0);
    }

    #[cfg(windows)]
    #[test]
    fn rollback_after_successful_install_removes_the_empty_destination() {
        let root = tempfile::tempdir().unwrap();
        let target = root.path().join("run");
        let mut staged = StagedDirectory::stage_for(&target).unwrap();
        drop(staged.install().unwrap());
        staged.rollback_install().unwrap();
        assert!(!target.exists());
        assert_eq!(std::fs::read_dir(root.path()).unwrap().count(), 0);
    }

    #[test]
    fn rollback_before_rename_is_an_error() {
        let root = tempfile::tempdir().unwrap();
        let target = root.path().join("run");
        let staged = StagedDirectory::stage_for(&target).unwrap();
        let staging = root.path().join(&staged.staging_name);
        assert!(matches!(
            staged.rollback_install(),
            Err(RollbackError::NotInstalled)
        ));
        assert!(!target.exists());
        #[cfg(unix)]
        {
            assert_eq!(std::fs::read_dir(&staging).unwrap().count(), 0);
            assert_eq!(std::fs::read_dir(root.path()).unwrap().count(), 1);
        }
        #[cfg(windows)]
        {
            assert!(!staging.exists());
            assert_eq!(std::fs::read_dir(root.path()).unwrap().count(), 0);
        }
    }

    #[test]
    fn rollback_refuses_a_replaced_destination() {
        let root = tempfile::tempdir().unwrap();
        let target = root.path().join("run");
        let mut staged = StagedDirectory::stage_for(&target).unwrap();
        drop(staged.install().unwrap());
        std::fs::remove_dir(&target).unwrap();
        std::fs::create_dir(&target).unwrap();
        std::fs::write(target.join("successor"), b"not ours").unwrap();
        assert!(matches!(
            staged.rollback_install(),
            Err(RollbackError::Replaced)
        ));
        assert_eq!(
            std::fs::read(target.join("successor")).unwrap(),
            b"not ours"
        );
    }

    #[cfg(windows)]
    #[test]
    fn rollback_reports_nonempty_cleanup_without_removing_contents() {
        let root = tempfile::tempdir().unwrap();
        let target = root.path().join("run");
        let mut staged = StagedDirectory::stage_for(&target).unwrap();
        drop(staged.install().unwrap());
        std::fs::write(target.join("retained"), b"caller must remove files first").unwrap();
        assert!(matches!(
            staged.rollback_install(),
            Err(RollbackError::Cleanup(_))
        ));
        assert_eq!(
            std::fs::read(target.join("retained")).unwrap(),
            b"caller must remove files first"
        );
    }

    #[cfg(all(test, unix))]
    #[test]
    fn rollback_uses_retained_parent_after_ancestor_replacement() {
        let root = tempfile::tempdir().unwrap();
        let parent = root.path().join("parent");
        std::fs::create_dir(&parent).unwrap();
        let target = parent.join("run");
        let mut staged = StagedDirectory::stage_for(&target).unwrap();
        drop(staged.install().unwrap());
        let displaced = root.path().join("displaced");
        std::fs::rename(&parent, &displaced).unwrap();
        std::fs::create_dir(&parent).unwrap();
        std::fs::create_dir(&target).unwrap();
        std::fs::write(target.join("successor"), b"not ours").unwrap();
        assert!(matches!(
            staged.rollback_install(),
            Err(RollbackError::UnverifiableRemoval)
        ));
        assert!(displaced.join("run").exists());
        assert_eq!(
            std::fs::read(target.join("successor")).unwrap(),
            b"not ours"
        );
    }

    #[test]
    fn rollback_refuses_a_missing_destination() {
        let root = tempfile::tempdir().unwrap();
        let target = root.path().join("run");
        let mut staged = StagedDirectory::stage_for(&target).unwrap();
        drop(staged.install().unwrap());
        std::fs::remove_dir(&target).unwrap();
        assert!(matches!(
            staged.rollback_install(),
            Err(RollbackError::Replaced)
        ));
    }

    #[cfg(unix)]
    #[test]
    fn unix_post_rename_failure_retains_destination_and_staging_without_claiming_cleanup() {
        let root = tempfile::tempdir().unwrap();
        let target = root.path().join("run");
        let mut staged = StagedDirectory::stage_for(&target).unwrap();
        let staging = root.path().join(&staged.staging_name);
        let held = staged.held().metadata().unwrap();
        staged.fail_after_rename = true;
        assert!(staged.install().is_err());
        assert!(matches!(
            staged.rollback_install(),
            Err(RollbackError::UnverifiableRemoval)
        ));
        use std::os::unix::fs::MetadataExt;
        assert_eq!(target.metadata().unwrap().ino(), held.ino());
        assert_eq!(target.metadata().unwrap().dev(), held.dev());
        assert!(
            staging.is_dir(),
            "Drop must not name-unlink staging after refusal"
        );
    }

    #[cfg(unix)]
    #[test]
    fn unix_post_install_drop_retains_staging_after_real_rename_failure() {
        let root = tempfile::tempdir().unwrap();
        let target = root.path().join("run");
        let mut staged = StagedDirectory::stage_for(&target).unwrap();
        let staging = root.path().join(&staged.staging_name);
        staged.fail_after_rename = true;
        assert!(staged.install().is_err());
        drop(staged);
        assert!(target.is_dir());
        assert!(staging.is_dir());
    }

    #[cfg(unix)]
    #[test]
    fn unix_rollback_preserves_empty_and_populated_successors_swapped_after_verification() {
        use std::os::unix::fs::MetadataExt;
        for populated in [false, true] {
            let root = tempfile::tempdir().unwrap();
            let target = root.path().join("run");
            let mut staged = StagedDirectory::stage_for(&target).unwrap();
            let _published = staged.install().unwrap();
            let held = staged.held().metadata().unwrap();
            staged.after_rollback_verify = Some(|staged| {
                std::fs::rename(
                    &staged.destination,
                    staged.destination.with_extension("displaced"),
                )
                .unwrap();
                std::fs::create_dir(&staged.destination).unwrap();
                // Record the successor's inode outside it, so the empty case
                // stays empty at the exact point an unlinkat would remove it.
                let inode = staged.destination.metadata().unwrap().ino();
                std::fs::write(
                    staged.destination.with_extension("inode"),
                    inode.to_string(),
                )
                .unwrap();
            });
            // The second hook adds contents while keeping the same race point.
            if populated {
                staged.after_rollback_verify = Some(|staged| {
                    std::fs::rename(
                        &staged.destination,
                        staged.destination.with_extension("displaced"),
                    )
                    .unwrap();
                    std::fs::create_dir(&staged.destination).unwrap();
                    let inode = staged.destination.metadata().unwrap().ino();
                    std::fs::write(
                        staged.destination.with_extension("inode"),
                        inode.to_string(),
                    )
                    .unwrap();
                    std::fs::write(staged.destination.join("successor"), b"not ours").unwrap();
                });
            }
            assert!(matches!(
                staged.rollback_install(),
                Err(RollbackError::UnverifiableRemoval)
            ));
            let successor_inode: u64 = std::fs::read_to_string(target.with_extension("inode"))
                .unwrap()
                .parse()
                .unwrap();
            assert_eq!(target.metadata().unwrap().ino(), successor_inode);
            assert_eq!(
                target.with_extension("displaced").metadata().unwrap().ino(),
                held.ino()
            );
            if populated {
                assert_eq!(
                    std::fs::read(target.join("successor")).unwrap(),
                    b"not ours"
                );
            } else {
                assert_eq!(std::fs::read_dir(&target).unwrap().count(), 0);
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn unix_rollback_refusal_does_not_drop_a_substituted_staging_name() {
        use std::os::unix::fs::MetadataExt;
        let root = tempfile::tempdir().unwrap();
        let target = root.path().join("run");
        let mut staged = StagedDirectory::stage_for(&target).unwrap();
        let staging = root.path().join(&staged.staging_name);
        staged.fail_after_rename = true;
        assert!(staged.install().is_err());
        staged.after_rollback_verify = Some(|staged| {
            let staging = staged
                .destination
                .parent()
                .unwrap()
                .join(&staged.staging_name);
            std::fs::rename(&staging, staging.with_extension("displaced")).unwrap();
            std::fs::create_dir(&staging).unwrap();
            let inode = staging.metadata().unwrap().ino();
            std::fs::write(staging.with_extension("inode"), inode.to_string()).unwrap();
        });
        assert!(matches!(
            staged.rollback_install(),
            Err(RollbackError::UnverifiableRemoval)
        ));
        let successor_inode: u64 = std::fs::read_to_string(staging.with_extension("inode"))
            .unwrap()
            .parse()
            .unwrap();
        assert_eq!(staging.metadata().unwrap().ino(), successor_inode);
        assert!(target.is_dir());
    }

    #[cfg(unix)]
    #[test]
    fn unix_success_defers_cleanup_without_deleting_a_substituted_empty_staging_directory() {
        use std::os::unix::fs::MetadataExt;
        let root = tempfile::tempdir().unwrap();
        let target = root.path().join("run");
        let mut staged = StagedDirectory::stage_for(&target).unwrap();
        let staging = root.path().join(&staged.staging_name);
        let original_root = staged.held().metadata().unwrap();
        let original_staging = staged.staging.metadata().unwrap();
        staged.before_staging_cleanup = Some(|staged| {
            let staging = staged
                .destination
                .parent()
                .unwrap()
                .join(&staged.staging_name);
            std::fs::rename(&staging, staging.with_extension("displaced")).unwrap();
            std::fs::create_dir(&staging).unwrap();
            let inode = staging.metadata().unwrap().ino();
            std::fs::write(staging.with_extension("inode"), inode.to_string()).unwrap();
        });
        let published = staged.install().unwrap();
        assert!(matches!(
            &published.staging_cleanup,
            StagingCleanup::Deferred { .. }
        ));
        drop(staged);
        let successor_inode: u64 = std::fs::read_to_string(staging.with_extension("inode"))
            .unwrap()
            .parse()
            .unwrap();
        assert_eq!(staging.metadata().unwrap().ino(), successor_inode);
        assert_eq!(std::fs::read_dir(&staging).unwrap().count(), 0);
        assert_eq!(
            staging
                .with_extension("displaced")
                .metadata()
                .unwrap()
                .ino(),
            original_staging.ino()
        );
        assert_eq!(
            published.directory.metadata().unwrap().ino(),
            original_root.ino()
        );
        assert_eq!(target.metadata().unwrap().ino(), original_root.ino());
    }

    #[cfg(unix)]
    #[test]
    fn unix_retained_staging_does_not_exhaust_the_bounded_collision_retry_space() {
        let root = tempfile::tempdir().unwrap();
        for index in 0..65 {
            let target = root.path().join(format!("run-{index}"));
            let mut staged = StagedDirectory::stage_for(&target).unwrap();
            let published = staged.install().unwrap();
            assert!(matches!(
                &published.staging_cleanup,
                StagingCleanup::Deferred { .. }
            ));
            assert!(target.is_dir());
        }
        assert_eq!(std::fs::read_dir(root.path()).unwrap().count(), 130);
    }

    /// A fresh process must not inherit an earlier process's used-up range.
    ///
    /// Containers that share one results volume each see pid 1, and every
    /// successful Unix install deliberately retains its staging leaf. The
    /// one-process test above therefore cannot observe this: a later container
    /// starts at the same base and walks names an earlier container already
    /// occupies.
    #[cfg(unix)]
    #[test]
    fn a_fresh_process_finds_a_free_staging_name_after_earlier_processes_retained_theirs() {
        let root = tempfile::tempdir().unwrap();
        let parent = open_directory_no_follow(root.path()).unwrap();
        // Every name a fresh process tries first, already retained by an
        // earlier process that saw this same process id on the shared volume.
        for ordinal in 0..u64::from(STAGING_ATTEMPTS) {
            std::fs::create_dir(
                root.path()
                    .join(format!(".aiperf-staging-{}-{ordinal}", std::process::id())),
            )
            .unwrap();
        }

        let fresh = std::sync::atomic::AtomicU64::new(staging_ordinal_base());
        let (name, directory) = create_staging_directory_from(&parent, &fresh)
            .expect("a fresh process must not inherit an earlier process's occupied range");

        assert!(root.path().join(&name).is_dir());
        drop(directory);
    }

    #[test]
    fn the_process_counter_is_seeded_past_the_retry_budget() {
        // The production counter, not a test-built one: a zero-based start would
        // walk a predecessor's retained leaves and exhaust the retry budget.
        assert!(
            staging_counter().load(std::sync::atomic::Ordering::Relaxed)
                >= u64::from(STAGING_ATTEMPTS),
            "a fresh process must start outside the range earlier processes retained"
        );
    }

    #[test]
    fn staging_ordinal_allocation_is_unique_under_contention() {
        use std::sync::atomic::{AtomicU64, Ordering};
        let next = AtomicU64::new(0);
        let mut ordinals = std::thread::scope(|scope| {
            let workers = (0..8)
                .map(|_| {
                    scope.spawn(|| {
                        (0..16)
                            .map(|_| claim_staging_ordinal(&next).unwrap())
                            .collect::<Vec<_>>()
                    })
                })
                .collect::<Vec<_>>();
            workers
                .into_iter()
                .flat_map(|worker| worker.join().unwrap())
                .collect::<Vec<_>>()
        });
        ordinals.sort_unstable();
        assert_eq!(ordinals, (0..128_u64).collect::<Vec<_>>());
        assert_eq!(next.load(Ordering::Relaxed), 128);
    }

    #[test]
    fn staging_ordinal_exhaustion_never_wraps_or_reuses_an_identity() {
        use std::sync::atomic::{AtomicU64, Ordering};
        let next = AtomicU64::new(u64::MAX - 1);
        assert_eq!(claim_staging_ordinal(&next).unwrap(), u64::MAX - 1);
        let error = claim_staging_ordinal(&next).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("staging identity counter exhausted")
        );
        assert_eq!(next.load(Ordering::Relaxed), u64::MAX);
        assert!(claim_staging_ordinal(&next).is_err());
        assert_eq!(next.load(Ordering::Relaxed), u64::MAX);
    }
}

#[cfg(all(test, any(target_os = "linux", target_os = "macos", windows)))]
mod reservation_tests {
    use super::*;

    #[test]
    fn a_taken_reservation_preserves_the_existing_generation() {
        let root = tempfile::tempdir().unwrap();
        let parent = open_directory_no_follow(root.path()).unwrap();
        let generation = root.path().join("run-0001");
        std::fs::create_dir(&generation).unwrap();
        std::fs::write(generation.join("artifact"), b"successor").unwrap();

        let error = reserve_private_directory_at(&parent, OsStr::new("run-0001")).unwrap_err();

        assert!(matches!(error, PublishError::DestinationExists(_)));
        assert_eq!(
            std::fs::read(generation.join("artifact")).unwrap(),
            b"successor"
        );
    }

    #[test]
    fn settled_collisions_do_not_accumulate_staging_directories() {
        let root = tempfile::tempdir().unwrap();
        let parent = open_directory_no_follow(root.path()).unwrap();
        for index in 1..=4 {
            let name = format!("run-{index:04}");
            drop(reserve_private_directory_at(&parent, OsStr::new(&name)).unwrap());
        }
        let initial_entries = std::fs::read_dir(root.path()).unwrap().count();

        for _ in 0..4 {
            for index in 1..=4 {
                let name = format!("run-{index:04}");
                let error = reserve_private_directory_at(&parent, OsStr::new(&name)).unwrap_err();
                assert!(matches!(error, PublishError::DestinationExists(_)));
            }
        }

        assert_eq!(
            std::fs::read_dir(root.path()).unwrap().count(),
            initial_entries,
            "settled collisions allocated new staging directories"
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_staging_name_famine_is_reported_as_exhaustion_not_a_taken_destination() {
        let root = tempfile::tempdir().unwrap();
        let parent = open_directory_no_follow(root.path()).unwrap();
        // Force a known ordinal range and occupy every name the reservation will
        // try, so the retry budget is exhausted deterministically.
        let start = 500_000;
        let _forced = forced_staging::force_ordinals_from(start);
        for offset in 0..STAGING_ATTEMPTS {
            let ordinal = start + u64::from(offset);
            let name = format!(".aiperf-staging-{}-{ordinal}", std::process::id());
            std::fs::create_dir(root.path().join(name)).unwrap();
        }

        let error = reserve_private_directory_at(&parent, OsStr::new("run-0001")).unwrap_err();

        // Callers retry the next generation index only on `DestinationExists`;
        // conflating a famine with a taken name would walk every index.
        assert!(
            matches!(
                error,
                PublishError::StagingExhausted { attempts } if attempts == STAGING_ATTEMPTS
            ),
            "{error}"
        );
        assert!(!root.path().join("run-0001").exists());
    }

    /// A filesystem without a directory no-replace rename still reserves.
    ///
    /// The fallback is an exclusive create: it refuses a taken name and keeps
    /// reporting `DestinationExists`, so a caller still retries the next index,
    /// and it reports the weaker guarantee instead of implying the no-replace
    /// one. Refusing here would abort history rotation on NFS and Lustre.
    #[cfg(unix)]
    #[test]
    fn an_unsupported_directory_rename_falls_back_to_an_exclusive_reservation() {
        let root = tempfile::tempdir().unwrap();
        let parent = open_directory_no_follow(root.path()).unwrap();
        let _forced = forced_install::force_unsupported_install();

        let (_reserved, strength) =
            reserve_private_directory_at(&parent, OsStr::new("run-0001")).unwrap();

        assert_eq!(strength, ReservationStrength::ExclusiveCreate);
        assert!(root.path().join("run-0001").is_dir());

        let error = reserve_private_directory_at(&parent, OsStr::new("run-0001")).unwrap_err();
        assert!(
            matches!(error, PublishError::DestinationExists(_)),
            "a settled collision must still report the retryable variant: {error}"
        );
    }

    /// A reservation that fails after publishing its name removes the empty child.
    ///
    /// The exclusive-create fallback publishes `run-NNNN` when `mkdirat` succeeds;
    /// a network history root can then fail the open that would pin it (`EIO`).
    /// That name must not be left behind: the caller is told no generation was
    /// reserved and holds no descriptor for one, so discovery would read the empty
    /// directory as an archived generation whose artifacts are missing.
    #[cfg(unix)]
    #[test]
    fn a_failed_reservation_pin_removes_the_published_generation() {
        let root = tempfile::tempdir().unwrap();
        let parent = open_directory_no_follow(root.path()).unwrap();
        let failing = forced_create_pin::force(libc::EIO);

        // The fallback is the only reservation path with a post-publication
        // create step, so drive it directly; dispatch into it is covered by the
        // unsupported-rename control above.
        let error = reserve_exclusive_directory(&parent, OsStr::new("run-0001")).unwrap_err();

        assert!(
            matches!(&error, PublishError::Io(io) if io.raw_os_error() == Some(libc::EIO)),
            "{error}"
        );
        assert!(
            !root.path().join("run-0001").exists(),
            "a failed reservation must not leave an empty generation"
        );

        drop(failing);
        // The name is free again, so the same index is retryable.
        let _held = reserve_exclusive_directory(&parent, OsStr::new("run-0001")).unwrap();
        assert!(root.path().join("run-0001").is_dir());
    }

    #[cfg(windows)]
    #[test]
    fn a_failed_reservation_leaves_no_final_name_and_retries_the_same_index() {
        let root = tempfile::tempdir().unwrap();
        let history = root.path().join(".aiperf-history");
        std::fs::create_dir(&history).unwrap();
        let parent = windows_nt::open_directory_path_read(&history).unwrap();

        // A genuinely read-only parent handle cannot create the staged child.
        let error = reserve_private_directory_at(&parent, OsStr::new("run-0001"))
            .expect_err("child-create refusal must fail staging");
        assert!(matches!(error, PublishError::Io(_)));
        assert!(!history.join("run-0001").exists());
        drop(parent);

        let parent = open_directory_no_follow(&history).unwrap();
        let _held = reserve_private_directory_at(&parent, OsStr::new("run-0001")).unwrap();
        assert!(history.join("run-0001").is_dir());
    }
}
