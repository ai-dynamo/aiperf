// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Create-new, no-follow, owner-only run-directory artifact writers (the run
//! directory never overwrites an artifact), the no-follow regular-file reader
//! its consumers share, and a symlink-following bounded regular-file reader for
//! paths that may legitimately be symlinks (trust stores, Secret volumes, HF
//! cache snapshots, authored media) and so cannot use the no-follow one.

#[cfg(unix)]
pub mod directory;
#[cfg(windows)]
mod held_read_windows;

use std::fs;
use std::io::Write;
use std::path::Path;

#[cfg(unix)]
use anyhow::anyhow;
use anyhow::{Context, Result};

use crate::fsio::text::terminal_safe_path;

/// Leaf name of a run directory's advisory-lock anchor.
///
/// One owner for the spelling shared by the `aiperf profile` artifact-directory
/// lock (`aiperf::sweep::artifacts::lock_run_directory`) and the eval run
/// lock (`aiperf_eval::runs::scheduler::RunDirLock`), so one directory has one
/// anchor name across the product and artifact-path admission can reserve it.
///
/// Only the name is shared; the admission policies are not. The eval lock
/// admits an anchor only as `0600` state owned by the effective uid, while the
/// profile lock admits any regular empty anchor so a group-shared artifact
/// directory does not refuse the next member's rerun. An eval run pointed at a
/// directory whose anchor `aiperf profile` created therefore refuses it as
/// "not private owned state" rather than reporting contention; the reverse
/// direction (profile locking an eval-created `0600` anchor) is admitted.
pub const RUN_LOCK_NAME: &str = ".aiperf-run.lock";

/// [`RUN_LOCK_NAME`] for descriptor-relative `openat`/`fstatat` calls.
pub const RUN_LOCK_NAME_C: &std::ffi::CStr = c".aiperf-run.lock";

/// Whether `path` names a run directory's lock anchor.
///
/// The leaf comparison is exact on a case-sensitive filesystem. Windows and
/// macOS default to case-insensitive filesystems, where `.AIPERF-RUN.LOCK` is
/// the same directory entry as [`RUN_LOCK_NAME`]; there the comparison ignores
/// ASCII case, so artifact-path admission cannot reserve a spelling that
/// resolves to the anchor and let rotation move the inode a live run holds.
/// Only a single normal component is considered: the anchor is a root leaf, and
/// non-ASCII case folding is not attempted because the anchor name is ASCII.
#[must_use]
pub fn is_run_lock_anchor_path(path: &Path) -> bool {
    let mut components = path.components();
    let Some(std::path::Component::Normal(name)) = components.next() else {
        return false;
    };
    if components.next().is_some() {
        return false;
    }
    let Some(name) = name.to_str() else {
        return false;
    };
    #[cfg(any(windows, target_os = "macos"))]
    let is_anchor = name.eq_ignore_ascii_case(RUN_LOCK_NAME);
    #[cfg(not(any(windows, target_os = "macos")))]
    let is_anchor = name == RUN_LOCK_NAME;
    is_anchor
}

/// Mandatory cleanup uncertainty with already content-free original I/O causes.
/// Inspect the outer error for optional-resource classification, not its history.
///
/// `pub` rather than `pub(crate)`: `aiperf-results`' `redact_stream`
/// checks for this error type across the crate boundary.
#[derive(Debug)]
pub struct IoCleanupFailure {
    pub primary: std::io::Error,
    pub cleanup: std::io::Error,
}
impl std::fmt::Display for IoCleanupFailure {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "private file operation failed; cleanup failed ({:?})",
            self.cleanup.kind()
        )
    }
}
impl std::error::Error for IoCleanupFailure {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.primary)
    }
}

/// Recognizes proven local-resource I/O unavailability for optional artifact
/// publication. This does not classify path, identity, framing or cleanup faults.
/// Unknown causes, including platforms without the known Unix codes, stay false.
#[must_use]
pub fn is_resource_unavailable(error: &std::io::Error) -> bool {
    #[cfg(unix)]
    {
        matches!(
            error.raw_os_error(),
            Some(libc::ENOSPC | libc::EDQUOT | libc::EIO | libc::EMFILE | libc::ENFILE)
        )
    }
    #[cfg(not(unix))]
    {
        let _ = error;
        false
    }
}

/// Recognizes a filesystem that cannot honour `RENAME_NOREPLACE`.
///
/// `EINVAL` is what Lustre and NFS answer; `ENOSYS` and `EOPNOTSUPP` cover a
/// kernel or filesystem that does not implement the operation at all. This is
/// distinct from a taken destination, which reports `EEXIST`.
///
/// Unknown causes, including platforms without the known Unix codes, stay false.
#[must_use]
pub fn is_noreplace_unsupported(error: &std::io::Error) -> bool {
    #[cfg(unix)]
    {
        matches!(
            error.raw_os_error(),
            Some(libc::EINVAL | libc::ENOSYS | libc::EOPNOTSUPP)
        )
    }
    #[cfg(not(unix))]
    {
        let _ = error;
        false
    }
}

/// The actionable refusal for a directory that cannot be published atomically.
///
/// There is no directory-safe fallback: `linkat` cannot hard-link a directory,
/// and a replacing rename would silently adopt whatever already sits at the
/// destination. So the run stops, and the message has to say what the operator
/// can do instead — the bare errno names neither the mechanism nor the remedy.
///
/// `cause` is the original failure and is reported rather than paraphrased: a
/// shared filesystem rejecting the flag is the usual reason, but `ENOSYS` can
/// also come from an old kernel or a container's seccomp profile, where moving
/// the output would not help.
#[must_use]
pub fn no_replace_directory_unsupported(
    destination: &Path,
    cause: &std::io::Error,
) -> std::io::Error {
    std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        format!(
            "cannot atomically publish directory {} without risking replacement of an \
             existing entry: RENAME_NOREPLACE was refused ({cause}). Shared filesystems \
             such as Lustre and NFS are the usual cause and have no directory-safe \
             fallback; point the output at node-local storage and copy the results \
             afterwards",
            terminal_safe_path(destination)
        ),
    )
}

#[cfg(windows)]
fn invalid() -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidInput, "invalid held read offset")
}

/// Read a held regular file at an explicit offset without changing its cursor,
/// including cursors shared by cloned handles. Empty buffers and EOF return zero;
/// successful reads may be short. Unix and Windows do not reopen a pathname or
/// require a sharing-mode change, including for anonymous private Windows files.
///
/// Acquisition/no-follow, privacy, identity, immutability and member-range bounds
/// remain the caller's responsibility. This operation grants none of that custody.
pub fn read_held_at(file: &fs::File, bytes: &mut [u8], offset: u64) -> std::io::Result<usize> {
    if bytes.is_empty() {
        return Ok(0);
    }
    #[cfg(unix)]
    {
        std::os::unix::fs::FileExt::read_at(file, bytes, offset)
    }
    #[cfg(windows)]
    {
        let metadata = file.metadata()?;
        if !metadata.is_file() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "held read requires a regular file",
            ));
        }
        if offset >= metadata.len() {
            return Ok(0);
        }
        let count = bytes
            .len()
            .min((metadata.len() - offset).min(usize::MAX as u64) as usize);
        held_read_windows::Reader::new(file)?.read(&mut bytes[..count], offset)
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (file, offset);
        Err(std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            "held positional file reads unavailable",
        ))
    }
}

/// A create-new, no-follow writer for one run-directory artifact.
pub fn create_new_writer(path: &Path) -> Result<std::io::BufWriter<fs::File>> {
    create_new_file(path).map(std::io::BufWriter::new)
}

/// Flush and fsync one artifact writer.
pub fn finish_writer(writer: std::io::BufWriter<fs::File>, path: &Path) -> Result<()> {
    let file = writer
        .into_inner()
        .map_err(|error| error.into_error())
        .with_context(|| format!("flushing {}", terminal_safe_path(path)))?;
    file.sync_all()
        .with_context(|| format!("syncing {}", terminal_safe_path(path)))?;
    Ok(())
}

/// Create one artifact file: create-new (the run directory never overwrites),
/// no-follow, owner-only.
#[cfg(unix)]
pub fn create_new_file(path: &Path) -> Result<fs::File> {
    use std::os::unix::fs::OpenOptionsExt;
    fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .mode(0o600)
        .open(path)
        .with_context(|| {
            format!(
                "creating {} (create-new, no-follow)",
                terminal_safe_path(path)
            )
        })
}

/// Create one artifact file: create-new (the run directory never overwrites).
#[cfg(not(unix))]
pub fn create_new_file(path: &Path) -> Result<fs::File> {
    fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .with_context(|| format!("creating {} (create-new)", terminal_safe_path(path)))
}

/// Write one small JSON artifact in full (create-new, no-follow, fsync).
pub fn write_create_new(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut writer = create_new_writer(path)?;
    writer
        .write_all(bytes)
        .with_context(|| format!("writing {}", terminal_safe_path(path)))?;
    finish_writer(writer, path)
}

/// Opens one regular file for reading, rejecting symlink leaves atomically on Unix.
/// On other platforms the pre-open metadata check cannot prevent a concurrent leaf
/// replacement; see the path-resolution spec's shared-reader platform limit.
pub fn open_no_follow(path: &Path) -> std::io::Result<std::fs::File> {
    // Reject special files before open; on Unix NONBLOCK also closes the
    // check/open FIFO-swap hang. Regular artifact reads remain blocking.
    if !std::fs::symlink_metadata(path)?.is_file() {
        return Err(std::io::ErrorKind::InvalidData.into());
    }
    #[cfg(unix)]
    let file = {
        use std::os::unix::fs::OpenOptionsExt;
        std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK)
            .open(path)?
    };
    #[cfg(not(unix))]
    let file = std::fs::File::open(path)?;
    if !file.metadata()?.is_file() {
        return Err(std::io::ErrorKind::InvalidData.into());
    }
    Ok(file)
}

/// Why a bounded read (no-follow or regular-following) refused. Variants carry
/// no path or content; callers add their own subject so each keeps its error
/// vocabulary.
#[derive(Debug)]
pub enum BoundedReadError {
    /// The open (no-follow or regular-following) failed, or the opened file
    /// was refused: not a regular file, or not the file admitted before the
    /// open.
    Open(std::io::Error),
    /// The opened file's metadata could not be read.
    Metadata(std::io::Error),
    /// Reading the opened file failed.
    Read(std::io::Error),
    /// The file is larger than the byte limit, before or during the read.
    TooLarge {
        /// The byte limit that was exceeded.
        limit: u64,
        /// The size observed before the read, when the reader could know it.
        /// `None` when the limit was crossed during the read (a stream, or a
        /// file that grew) and no reliable size was sampled.
        actual: Option<u64>,
    },
    /// The file's length differs from the length sampled before reading,
    /// so the bytes read are not a consistent snapshot.
    SizeChanged,
}

impl std::fmt::Display for BoundedReadError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Open(error) => write!(formatter, "open failed: {error}"),
            Self::Metadata(error) => write!(formatter, "metadata failed: {error}"),
            Self::Read(error) => write!(formatter, "read failed: {error}"),
            Self::TooLarge {
                limit,
                actual: None,
            } => {
                write!(formatter, "exceeds {limit} bytes")
            }
            Self::TooLarge {
                limit,
                actual: Some(actual),
            } => write!(
                formatter,
                "artifact is {actual} bytes, over the {limit}-byte limit"
            ),
            Self::SizeChanged => formatter.write_str("changed size while being read"),
        }
    }
}

impl std::error::Error for BoundedReadError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Open(error) | Self::Metadata(error) | Self::Read(error) => Some(error),
            Self::TooLarge { .. } | Self::SizeChanged => None,
        }
    }
}

/// Reads one already-opened regular file in full, bounded by `limit`.
///
/// Fail-closed: a file whose length exceeds `limit` is refused before any
/// byte is read; otherwise at most `length + 1` bytes are read and the result
/// must equal the length sampled before reading. A file that grows, shrinks or is
/// truncated mid-read is refused as [`BoundedReadError::SizeChanged`] (or
/// [`BoundedReadError::TooLarge`] when it grew past `limit`) rather than
/// returned as a torn snapshot. The caller owns open-time custody (no-follow,
/// regular-file, FIFO safety); see [`open_no_follow`].
pub fn read_open_file_bounded(file: fs::File, limit: u64) -> Result<Vec<u8>, BoundedReadError> {
    let metadata = file.metadata().map_err(BoundedReadError::Metadata)?;
    if !metadata.is_file() {
        return Err(BoundedReadError::Open(
            std::io::ErrorKind::InvalidData.into(),
        ));
    }
    read_open_file_sampled(file, metadata.len(), limit)
}

/// Reads `file` in full against a `length` sampled from its descriptor before
/// the read, refusing a length over `limit` and a read that does not return
/// exactly `length` bytes.
fn read_open_file_sampled(
    file: fs::File,
    length: u64,
    limit: u64,
) -> Result<Vec<u8>, BoundedReadError> {
    use std::io::Read;
    if length > limit {
        return Err(BoundedReadError::TooLarge {
            limit,
            actual: Some(length),
        });
    }
    let mut bytes = Vec::with_capacity(usize::try_from(length).unwrap_or(0));
    file.take(length.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(BoundedReadError::Read)?;
    let read = bytes.len() as u64;
    if read > limit {
        return Err(BoundedReadError::TooLarge {
            limit,
            actual: None,
        });
    }
    if read != length {
        return Err(BoundedReadError::SizeChanged);
    }
    Ok(bytes)
}

/// Reads one regular file in full, never through a symlink and never blocking
/// on a swapped-in FIFO, bounded by `limit` (see [`open_no_follow`] and
/// [`read_open_file_bounded`]).
pub fn read_no_follow_bounded(path: &Path, limit: u64) -> Result<Vec<u8>, BoundedReadError> {
    let file = open_no_follow(path).map_err(BoundedReadError::Open)?;
    read_open_file_bounded(file, limit)
}

/// Reads one regular file in full, following symlinks, never blocking on or
/// reading anything else, bounded by `limit`.
///
/// For trusted inputs whose path is legitimately a symlink: OpenSSL CA hash
/// directories (`c_rehash` links), Kubernetes Secret volumes (`..data/`),
/// Hugging Face cache snapshots and authored local media. The target is
/// admitted first: it must be a regular file no larger than `limit`, so a
/// device or FIFO already at the path is refused before it is opened and
/// nothing is read from it. Admission and open are not atomic, so a device
/// substituted between the two can still be opened before the descriptor check
/// rejects it, although no byte is read. On Unix `O_NOCTTY` keeps a terminal
/// device from becoming the controlling terminal and `O_NONBLOCK` keeps a
/// substituted FIFO from blocking; other platforms use an ordinary open, so a
/// substituted device is opened with whatever side effects that open has. On
/// Unix the open uses `O_CLOEXEC | O_NONBLOCK | O_NOCTTY` without `O_NOFOLLOW`,
/// so a FIFO swapped in after admission opens immediately instead of waiting
/// for a writer. The opened descriptor must still be a regular file and have
/// the admitted length. It must also be the admitted file: on Unix the same
/// device and inode, and on Windows the same volume serial number and file
/// index, so a same-length path substitution between admission and open is
/// refused on both. A platform with no descriptor identity checks only the
/// regular-file type and the admitted length, so a same-length regular-file
/// substitution can be read there (see the path-resolution spec's shared-reader
/// platform limit). The read itself then refuses a size change (see
/// [`read_open_file_bounded`]). Use [`read_no_follow_bounded`] where a symlink
/// leaf must itself be refused.
pub fn read_regular_following_bounded(
    path: &Path,
    limit: u64,
) -> Result<Vec<u8>, BoundedReadError> {
    read_regular_following_bounded_with(path, limit, open_following_nonblocking)
}

/// Runs the public admission -> open -> descriptor-recheck sequence with an
/// injectable opener.
///
/// The public reader passes [`open_following_nonblocking`]. Tests inject an
/// opener that performs a substitution between admission and open, because that
/// race cannot be scheduled deterministically through the public entry point.
pub(crate) fn read_regular_following_bounded_with(
    path: &Path,
    limit: u64,
    open: impl FnOnce(&Path) -> std::io::Result<fs::File>,
) -> Result<Vec<u8>, BoundedReadError> {
    let admitted = admit_regular_following(path, limit)?;
    let file = open(path).map_err(BoundedReadError::Open)?;
    read_admitted_bounded(file, &admitted, limit)
}

/// The admitted symlink-resolved target: its metadata and, where the platform
/// exposes one, the stable identity the read descriptor must still match.
struct AdmittedFile {
    metadata: fs::Metadata,
    #[cfg(windows)]
    identity: crate::fsio::windows_nt::FileIdentity,
}

/// Admits `path`'s symlink-resolved target: a regular file within `limit`.
fn admit_regular_following(path: &Path, limit: u64) -> Result<AdmittedFile, BoundedReadError> {
    // Reject an obvious non-regular target without opening it.
    let metadata = fs::metadata(path).map_err(BoundedReadError::Open)?;
    if !metadata.is_file() {
        return Err(BoundedReadError::Open(
            std::io::ErrorKind::InvalidData.into(),
        ));
    }
    if metadata.len() > limit {
        return Err(BoundedReadError::TooLarge {
            limit,
            actual: Some(metadata.len()),
        });
    }
    #[cfg(windows)]
    let (metadata, identity) = {
        // Capture identity and metadata from one attribute-only handle, which
        // follows the symlink leaf and requests no data access. A substitution
        // between the metadata sample above and this open is admitted as the
        // object this handle pins, so identity and length describe one object.
        let handle = crate::fsio::windows_nt::open_attributes_following(path)
            .map_err(BoundedReadError::Open)?;
        let metadata = handle.metadata().map_err(BoundedReadError::Metadata)?;
        if !metadata.is_file() {
            return Err(BoundedReadError::Open(
                std::io::ErrorKind::InvalidData.into(),
            ));
        }
        if metadata.len() > limit {
            return Err(BoundedReadError::TooLarge {
                limit,
                actual: Some(metadata.len()),
            });
        }
        let identity =
            crate::fsio::windows_nt::file_identity(&handle).map_err(BoundedReadError::Metadata)?;
        (metadata, identity)
    };
    Ok(AdmittedFile {
        metadata,
        #[cfg(windows)]
        identity,
    })
}

/// Opens `path` for reading, following symlinks; on Unix a FIFO never blocks
/// and a terminal device is never made the controlling terminal.
fn open_following_nonblocking(path: &Path) -> std::io::Result<fs::File> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_CLOEXEC | libc::O_NONBLOCK | libc::O_NOCTTY)
            .open(path)
    }
    #[cfg(not(unix))]
    {
        fs::File::open(path)
    }
}

/// The refusal for a descriptor that is not the admitted object.
#[cfg(any(unix, windows))]
fn replaced_between_admission_and_open() -> BoundedReadError {
    BoundedReadError::Open(std::io::Error::new(
        std::io::ErrorKind::InvalidData,
        "file was replaced between admission and open",
    ))
}

/// Reads an opened descriptor only if it is still the admitted regular file.
///
/// The descriptor is always rechecked for regular-file type and admitted
/// length. On Unix it is additionally pinned to the admitted device and inode,
/// and on Windows to the admitted volume serial number and file index. A
/// platform with neither checks no descriptor identity, so a same-length
/// regular-file substitution is not detected there.
fn read_admitted_bounded(
    file: fs::File,
    admitted: &AdmittedFile,
    limit: u64,
) -> Result<Vec<u8>, BoundedReadError> {
    let opened = file.metadata().map_err(BoundedReadError::Metadata)?;
    if !opened.is_file() {
        return Err(BoundedReadError::Open(
            std::io::ErrorKind::InvalidData.into(),
        ));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if (opened.dev(), opened.ino()) != (admitted.metadata.dev(), admitted.metadata.ino()) {
            return Err(replaced_between_admission_and_open());
        }
    }
    #[cfg(windows)]
    {
        let opened_identity =
            crate::fsio::windows_nt::file_identity(&file).map_err(BoundedReadError::Metadata)?;
        if opened_identity != admitted.identity {
            return Err(replaced_between_admission_and_open());
        }
    }
    if opened.len() != admitted.metadata.len() {
        return Err(BoundedReadError::SizeChanged);
    }
    read_open_file_sampled(file, opened.len(), limit)
}

/// Reads a user-named file in full, capped at `limit` bytes, accepting any file
/// type — a FIFO from process substitution (`aiperf compare <(cmd) <(cmd)`)
/// included.
///
/// Unlike [`read_no_follow_bounded`] this refuses no file type and does not
/// reject a symlink: the CLI artifact consumers take a path the user names, and
/// feeding one from a process substitution is a supported way to compare two
/// freshly generated exports without writing intermediate files. The byte cap,
/// not the file type, is what bounds memory.
///
/// A regular file whose length is known up front is refused before any byte is
/// read, and the error names that length. A stream (FIFO, pipe, character
/// device) has no length to check, so it is read through the cap and refused as
/// [`BoundedReadError::TooLarge`] only if it exceeds it. Unlike
/// [`read_open_file_bounded`], this does not verify a stable file size: a
/// concurrently changed regular file can produce a torn snapshot. Paths must
/// remain under trusted operator custody; this is not a control-input reader.
pub fn read_stream_bounded(path: &Path, limit: u64) -> Result<Vec<u8>, BoundedReadError> {
    use std::io::Read;
    // `metadata` follows a symlink to its target, which is what the read does.
    // A FIFO reports a non-regular file type and is left to the capped read.
    if let Ok(metadata) = std::fs::metadata(path)
        && metadata.is_file()
        && metadata.len() > limit
    {
        return Err(BoundedReadError::TooLarge {
            limit,
            actual: Some(metadata.len()),
        });
    }
    let file = std::fs::File::open(path).map_err(BoundedReadError::Open)?;
    let mut bytes = Vec::new();
    file.take(limit.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(BoundedReadError::Read)?;
    if bytes.len() as u64 > limit {
        return Err(BoundedReadError::TooLarge {
            limit,
            actual: None,
        });
    }
    Ok(bytes)
}

/// Opens an operator-selected directory once for retained descriptor-relative custody.
#[cfg(unix)]
pub fn open_run_directory(path: &Path) -> Result<fs::File> {
    use std::os::unix::fs::OpenOptionsExt;
    fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_CLOEXEC | libc::O_DIRECTORY)
        .open(path)
        .with_context(|| {
            format!(
                "opening artifact directory {} (directory custody)",
                terminal_safe_path(path)
            )
        })
}

/// Refuses unavailable retained directory custody without a pathname fallback.
#[cfg(not(unix))]
pub fn open_run_directory(_path: &Path) -> Result<fs::File> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "descriptor-relative artifact custody is unavailable",
    )
    .into())
}

#[cfg(unix)]
fn child_directory_access_flags() -> libc::c_int {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    let access = libc::O_PATH;
    #[cfg(target_vendor = "apple")]
    let access = libc::O_SEARCH;
    #[cfg(not(any(target_os = "linux", target_os = "android", target_vendor = "apple")))]
    let access = libc::O_RDONLY;
    access
}

#[cfg(unix)]
pub(crate) fn artifact_entry_name(name: impl AsRef<std::ffi::OsStr>) -> Result<std::ffi::CString> {
    use std::os::unix::ffi::OsStrExt;
    let name = name.as_ref().as_bytes();
    if name.is_empty() || name == b"." || name == b".." || name.contains(&b'/') {
        return Err(anyhow!("artifact entry name is invalid"));
    }
    std::ffi::CString::new(name).map_err(|_| anyhow!("artifact entry name contains NUL"))
}

/// Creates one private regular artifact relative to retained directory custody.
#[cfg(unix)]
pub fn create_new_file_at(directory: &fs::File, name: &str) -> Result<fs::File> {
    create_new_file_at_mode(directory, std::ffi::OsStr::new(name), 0o600).map_err(Into::into)
}

#[cfg(unix)]
fn create_new_file_at_mode(
    directory: &fs::File,
    name: &std::ffi::OsStr,
    mode: libc::mode_t,
) -> std::io::Result<fs::File> {
    use std::os::fd::{AsRawFd, FromRawFd};
    let name = artifact_entry_name(name)
        .map_err(|error| std::io::Error::new(std::io::ErrorKind::InvalidInput, error))?;
    // SAFETY: the caller retains the directory descriptor and the checked name
    // outlives the call. A successful openat returns one uniquely owned file.
    let descriptor = unsafe {
        libc::openat(
            directory.as_raw_fd(),
            name.as_ptr(),
            libc::O_CREAT | libc::O_EXCL | libc::O_WRONLY | libc::O_CLOEXEC | libc::O_NOFOLLOW,
            mode as libc::c_uint,
        )
    };
    if descriptor < 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: `openat` returned a unique owned descriptor on the successful branch.
    Ok(unsafe { fs::File::from_raw_fd(descriptor) })
}

/// Writes one complete byte slice to a regular file beneath retained directory
/// custody, replacing its previous contents without following a symlink leaf.
///
/// Creation and opening are atomic with respect to the leaf: an absent name is
/// created exclusively with ordinary `0666 & umask` permissions; an existing
/// name is opened no-follow and checked as a regular file before truncation.
/// Existing files retain their identity, permissions, ownership, and read-only
/// open behavior. No pathname is reopened and no unbounded retry or buffering
/// is introduced. Unsupported platforms fail closed without a path fallback.
///
/// A failed new write is left in place on Unix: unlinking its former name could
/// delete a concurrent successor after a rename. Windows opens a second handle
/// with delete access, proves it pins the object the create handle holds, and
/// sets delete disposition on it, which removes exactly that object and never a
/// successor; failure to do so is reported as [`IoCleanupFailure`]. As with
/// [`std::fs::write`], an error while overwriting an existing file can leave a
/// partial rewrite; this helper does not claim atomic publication.
pub fn write_file_at(directory: &fs::File, name: &str, bytes: &[u8]) -> Result<()> {
    write_file_at_with(directory, name, |file| file.write_all(bytes))
}

fn write_file_at_with(
    directory: &fs::File,
    name: &str,
    write: impl FnOnce(&mut fs::File) -> std::io::Result<()>,
) -> Result<()> {
    let (mut file, created) = open_writable_file_at(directory, name)?;
    let outcome = (|| {
        if !file.metadata()?.is_file() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "held write target is not a regular file",
            ));
        }
        if !created {
            file.set_len(0)?;
        }
        write(&mut file)
    })();
    if let Err(primary) = outcome {
        #[cfg(windows)]
        if created && let Err(cleanup) = cleanup_created_file_at(directory, name, &file) {
            return Err(IoCleanupFailure { primary, cleanup }.into());
        }
        return Err(primary.into());
    }
    Ok(())
}

#[cfg(unix)]
fn open_writable_file_at(directory: &fs::File, name: &str) -> std::io::Result<(fs::File, bool)> {
    use std::os::fd::{AsRawFd, FromRawFd};
    let name = std::ffi::OsStr::new(name);
    match create_new_file_at_mode(directory, name, 0o666) {
        Ok(file) => return Ok((file, true)),
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
        Err(error) => return Err(error),
    }
    let name = artifact_entry_name(name)
        .map_err(|error| std::io::Error::new(std::io::ErrorKind::InvalidInput, error))?;
    // SAFETY: the retained parent and checked name outlive the call. NONBLOCK
    // prevents a swapped-in FIFO from hanging before the regular-file check.
    let descriptor = unsafe {
        libc::openat(
            directory.as_raw_fd(),
            name.as_ptr(),
            libc::O_WRONLY | libc::O_CLOEXEC | libc::O_NOFOLLOW | libc::O_NONBLOCK,
        )
    };
    if descriptor < 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: `openat` returned a unique owned descriptor on the successful branch.
    Ok((unsafe { fs::File::from_raw_fd(descriptor) }, false))
}

#[cfg(windows)]
fn open_writable_file_at(directory: &fs::File, name: &str) -> std::io::Result<(fs::File, bool)> {
    let name = std::ffi::OsStr::new(name);
    match crate::fsio::windows_nt::open_relative(
        directory,
        name,
        crate::fsio::windows_nt::write_only_file_access(),
        crate::fsio::windows_nt::FILE_CREATE,
        crate::fsio::windows_nt::FILE_NON_DIRECTORY_FILE,
        crate::fsio::windows_nt::FILE_ATTRIBUTE_NORMAL,
    ) {
        Ok((file, _)) => return Ok((file, true)),
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
        Err(error) => return Err(error),
    }
    let (file, _) = crate::fsio::windows_nt::open_relative(
        directory,
        name,
        crate::fsio::windows_nt::write_only_file_access(),
        crate::fsio::windows_nt::FILE_OPEN,
        crate::fsio::windows_nt::FILE_NON_DIRECTORY_FILE,
        crate::fsio::windows_nt::FILE_ATTRIBUTE_NORMAL,
    )?;
    crate::fsio::windows_nt::ensure_kind(&file, false)?;
    Ok((file, false))
}

#[cfg(not(any(unix, windows)))]
fn open_writable_file_at(_directory: &fs::File, _name: &str) -> std::io::Result<(fs::File, bool)> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "descriptor-relative no-follow writes are unavailable",
    ))
}

#[cfg(windows)]
fn cleanup_created_file_at(
    directory: &fs::File,
    name: &str,
    file: &fs::File,
) -> std::io::Result<()> {
    // The create handle deliberately requests no delete right, so a new file
    // can be created under an inheritable write-only parent ACL. Cleanup opens
    // a second handle with delete access and proves it pins the same object
    // before setting the delete disposition, so a successor at the name is
    // never removed.
    let name = std::ffi::OsStr::new(name);
    let (deletable, _) = match crate::fsio::windows_nt::open_relative(
        directory,
        name,
        crate::fsio::windows_nt::DELETE_ACCESS
            | crate::fsio::windows_nt::FILE_READ_ATTRIBUTES
            | crate::fsio::windows_nt::SYNCHRONIZE_ACCESS,
        crate::fsio::windows_nt::FILE_OPEN,
        crate::fsio::windows_nt::FILE_NON_DIRECTORY_FILE,
        crate::fsio::windows_nt::FILE_ATTRIBUTE_NORMAL,
    ) {
        Ok(handle) => handle,
        // The created name is already gone; there is no successor to remove.
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error),
    };
    if crate::fsio::windows_nt::file_identity(&deletable)?
        != crate::fsio::windows_nt::file_identity(file)?
    {
        return Err(std::io::Error::other(
            "created user file was replaced before cleanup; refusing to delete a successor",
        ));
    }
    crate::fsio::windows_nt::delete(&deletable)
}

/// Opens one regular artifact relative to retained custody, refusing links and special files.
#[cfg(unix)]
pub fn open_regular_file_at(
    directory: &fs::File,
    name: impl AsRef<std::ffi::OsStr>,
) -> Result<fs::File> {
    use std::os::fd::{AsRawFd, FromRawFd};
    let name = artifact_entry_name(name)?;
    // The directory descriptor cannot be redirected by replacement of its path.
    let descriptor = unsafe {
        libc::openat(
            directory.as_raw_fd(),
            name.as_ptr(),
            // Validation rejects special files after open; a FIFO must not block it.
            libc::O_RDONLY | libc::O_CLOEXEC | libc::O_NOFOLLOW | libc::O_NONBLOCK,
        )
    };
    if descriptor < 0 {
        return Err(std::io::Error::last_os_error().into());
    }
    // `openat` returned a unique owned descriptor on the successful branch above.
    let file = unsafe { fs::File::from_raw_fd(descriptor) };
    if !file.metadata()?.is_file() {
        return Err(std::io::Error::from(std::io::ErrorKind::InvalidData).into());
    }
    Ok(file)
}

/// Opens one regular artifact relative to retained custody, refusing links and special files.
#[cfg(windows)]
pub fn open_regular_file_at(
    directory: &fs::File,
    name: impl AsRef<std::ffi::OsStr>,
) -> Result<fs::File> {
    let (file, _) = crate::fsio::windows_nt::open_relative(
        directory,
        name.as_ref(),
        crate::fsio::windows_nt::readable_file_access(),
        crate::fsio::windows_nt::FILE_OPEN,
        crate::fsio::windows_nt::FILE_NON_DIRECTORY_FILE,
        crate::fsio::windows_nt::FILE_ATTRIBUTE_NORMAL,
    )?;
    crate::fsio::windows_nt::ensure_kind(&file, false)?;
    Ok(file)
}

/// Refuses descriptor-relative regular-file opens without a pathname fallback.
#[cfg(not(any(unix, windows)))]
pub fn open_regular_file_at(
    _directory: &fs::File,
    _name: impl AsRef<std::ffi::OsStr>,
) -> Result<fs::File> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "descriptor-relative regular-file opens are unavailable",
    )
    .into())
}

/// Writes, flushes and syncs one private artifact under retained directory custody.
#[cfg(unix)]
pub fn write_create_new_at(directory: &fs::File, name: &str, bytes: &[u8]) -> Result<()> {
    let mut writer = std::io::BufWriter::new(create_new_file_at(directory, name)?);
    let path = Path::new(name);
    writer
        .write_all(bytes)
        .with_context(|| format!("writing {}", terminal_safe_path(path)))?;
    finish_writer(writer, path)
}

/// Removes one non-directory entry relative to retained directory custody.
///
/// The name is a checked single component resolved against the held
/// directory, so a replaced parent path cannot redirect the removal. Without
/// `AT_REMOVEDIR`, `unlinkat` refuses a directory, and a symlink entry is
/// removed itself rather than its target.
#[cfg(unix)]
pub fn remove_file_at(directory: &fs::File, name: &str) -> Result<()> {
    use std::os::fd::AsRawFd;
    let encoded = artifact_entry_name(name)?;
    // SAFETY: a retained directory descriptor and a checked NUL-terminated
    // single component; `unlinkat` reads only those.
    if unsafe { libc::unlinkat(directory.as_raw_fd(), encoded.as_ptr(), 0) } < 0 {
        return Err::<(), _>(std::io::Error::last_os_error())
            .with_context(|| format!("removing artifact entry {name:?}"));
    }
    Ok(())
}

/// Reads the target of one symlink entry relative to retained directory custody.
///
/// The name is a checked single component resolved against the held
/// directory, so a replaced parent path cannot redirect the read. The read is
/// bounded by `PATH_MAX`: a target that fills the buffer is refused as
/// [`std::io::ErrorKind::InvalidData`] rather than returned truncated. An entry
/// that is not a symlink fails with the operating system's `EINVAL`; an
/// invalid name fails as [`std::io::ErrorKind::InvalidInput`].
#[cfg(unix)]
pub fn read_link_at(
    directory: &fs::File,
    name: impl AsRef<std::ffi::OsStr>,
) -> std::io::Result<std::ffi::OsString> {
    use std::os::fd::AsRawFd;
    use std::os::unix::ffi::OsStringExt;
    let name = artifact_entry_name(name)
        .map_err(|_| std::io::Error::from(std::io::ErrorKind::InvalidInput))?;
    let capacity = usize::try_from(libc::PATH_MAX).unwrap_or(4096);
    let mut target = vec![0_u8; capacity];
    // SAFETY: a retained directory descriptor, a checked NUL-terminated single
    // component, and a live buffer whose length is passed; `readlinkat` writes
    // at most that many bytes.
    let length = unsafe {
        libc::readlinkat(
            directory.as_raw_fd(),
            name.as_ptr(),
            target.as_mut_ptr().cast(),
            target.len(),
        )
    };
    let Ok(length) = usize::try_from(length) else {
        return Err(std::io::Error::last_os_error());
    };
    if length >= target.len() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "symlink target is not shorter than PATH_MAX",
        ));
    }
    target.truncate(length);
    Ok(std::ffi::OsString::from_vec(target))
}

/// Reads the target of one symlink or junction relative to retained directory
/// custody.
///
/// The entry is opened relative to the held directory with
/// `FILE_OPEN_REPARSE_POINT`, so a replaced parent path cannot redirect the
/// read and the reparse point itself, not its target, is examined. A relative
/// symlink's target is returned as stored; an absolute target's NT `\??\`
/// prefix is rewritten to the equivalent Win32 verbatim `\\?\` prefix, and any
/// other absolute spelling is returned unchanged. The read is bounded by the
/// largest reparse buffer Windows allows. Reparse data that is not a symlink
/// or junction fails as [`std::io::ErrorKind::InvalidData`]; an entry that is
/// not a reparse point fails with the operating system's error; an invalid
/// name fails as [`std::io::ErrorKind::InvalidInput`].
#[cfg(windows)]
pub fn read_link_at(
    directory: &fs::File,
    name: impl AsRef<std::ffi::OsStr>,
) -> std::io::Result<std::ffi::OsString> {
    use std::os::windows::ffi::OsStringExt;
    let (entry, _) = crate::fsio::windows_nt::open_relative(
        directory,
        name.as_ref(),
        crate::fsio::windows_nt::FILE_READ_ATTRIBUTES | crate::fsio::windows_nt::SYNCHRONIZE_ACCESS,
        crate::fsio::windows_nt::FILE_OPEN,
        0,
        0,
    )?;
    let data = crate::fsio::windows_nt::reparse_data(&entry)?;
    Ok(std::ffi::OsString::from_wide(&reparse_link_target(&data)?))
}

/// The UTF-16 target named by one `REPARSE_DATA_BUFFER`, for a symlink
/// (`IO_REPARSE_TAG_SYMLINK`) or junction (`IO_REPARSE_TAG_MOUNT_POINT`).
///
/// Every offset and length is checked against the returned data, so a
/// truncated or malformed buffer fails as
/// [`std::io::ErrorKind::InvalidData`] instead of reading past it.
#[cfg(any(windows, test))]
fn reparse_link_target(data: &[u8]) -> std::io::Result<Vec<u16>> {
    const IO_REPARSE_TAG_MOUNT_POINT: u32 = 0xA000_0003;
    const IO_REPARSE_TAG_SYMLINK: u32 = 0xA000_000C;
    const SYMLINK_FLAG_RELATIVE: u32 = 0x0000_0001;
    /// `ReparseTag`, `ReparseDataLength` and `Reserved`.
    const HEADER_BYTES: usize = 8;
    let invalid = |reason: &str| std::io::Error::new(std::io::ErrorKind::InvalidData, reason);
    let truncated = || invalid("reparse data is truncated");
    let u16_at = |offset: usize| {
        data.get(offset..offset + 2)
            .map(|bytes| u16::from_le_bytes([bytes[0], bytes[1]]))
            .ok_or_else(truncated)
    };
    let u32_at = |offset: usize| {
        data.get(offset..offset + 4)
            .map(|bytes| u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
            .ok_or_else(truncated)
    };
    let tag = u32_at(0)?;
    let end = HEADER_BYTES + usize::from(u16_at(4)?);
    if end > data.len() {
        return Err(truncated());
    }
    // `SubstituteNameOffset`/`Length` start both layouts; the symlink layout
    // adds a `Flags` word before its path buffer.
    let (path_buffer, relative) = match tag {
        IO_REPARSE_TAG_SYMLINK => (HEADER_BYTES + 12, u32_at(16)? & SYMLINK_FLAG_RELATIVE != 0),
        IO_REPARSE_TAG_MOUNT_POINT => (HEADER_BYTES + 8, false),
        _ => return Err(invalid("reparse point is not a symlink or junction")),
    };
    let offset = usize::from(u16_at(HEADER_BYTES)?);
    let length = usize::from(u16_at(HEADER_BYTES + 2)?);
    let start = path_buffer + offset;
    if length == 0 || !length.is_multiple_of(2) || start + length > end {
        return Err(invalid("reparse substitute name is malformed"));
    }
    let mut target = data[start..start + length]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|unit| u16::from_le_bytes(*unit))
        .collect::<Vec<_>>();
    if target.contains(&0) {
        return Err(invalid("reparse substitute name contains NUL"));
    }
    let nt_prefix = [
        u16::from(b'\\'),
        u16::from(b'?'),
        u16::from(b'?'),
        u16::from(b'\\'),
    ];
    if !relative && target.starts_with(&nt_prefix) {
        target[1] = u16::from(b'\\');
    }
    Ok(target)
}

/// Opens one native single-component directory beneath retained custody,
/// refusing symlinks without requiring UTF-8 or reopening its parent path.
#[cfg(unix)]
pub fn open_directory_at(
    directory: &fs::File,
    name: impl AsRef<std::ffi::OsStr>,
) -> Result<fs::File> {
    open_directory_at_with_flags(directory, name, libc::O_RDONLY)
}

/// Opens one native single-component directory for child creation and writes,
/// refusing symlinks without requiring directory read/list permission.
///
/// Linux uses `O_PATH` and macOS uses `O_SEARCH`; child operations still enforce
/// their own permissions. Other Unix targets retain the stricter read-open
/// requirement. This handle is not intended for listing or syncing.
#[cfg(unix)]
pub fn open_directory_at_for_writes(
    directory: &fs::File,
    name: impl AsRef<std::ffi::OsStr>,
) -> Result<fs::File> {
    open_directory_at_with_flags(directory, name, child_directory_access_flags())
}

#[cfg(unix)]
fn open_directory_at_with_flags(
    directory: &fs::File,
    name: impl AsRef<std::ffi::OsStr>,
    access: libc::c_int,
) -> Result<fs::File> {
    use std::os::fd::{AsRawFd, FromRawFd};
    let name = artifact_entry_name(name)?;
    // The directory descriptor cannot be redirected by replacement of its path.
    let descriptor = unsafe {
        libc::openat(
            directory.as_raw_fd(),
            name.as_ptr(),
            access | libc::O_CLOEXEC | libc::O_NOFOLLOW | libc::O_DIRECTORY,
        )
    };
    if descriptor < 0 {
        let error = std::io::Error::last_os_error();
        // `O_DIRECTORY` reports a symlinked entry as `ENOTDIR` while
        // `O_NOFOLLOW` reports it as `ELOOP`. Both flags are set, so the
        // refusal is the no-follow policy either way. Normalize a symlinked
        // entry to `ELOOP` so a caller can classify it as a link refusal
        // rather than a missing or wrong-type entry.
        if error.raw_os_error() == Some(libc::ENOTDIR)
            && directory_entry_is_symlink(directory, &name)
        {
            return Err(std::io::Error::from_raw_os_error(libc::ELOOP).into());
        }
        return Err(error.into());
    }
    // `openat` returned a unique owned descriptor on the successful branch above.
    let file = unsafe { fs::File::from_raw_fd(descriptor) };
    if !file.metadata()?.is_dir() {
        return Err(std::io::Error::from(std::io::ErrorKind::InvalidData).into());
    }
    Ok(file)
}

/// Opens one native single-component directory for child creation and writes,
/// without requesting listing, deletion, or directory-attribute-write access.
#[cfg(windows)]
pub fn open_directory_at_for_writes(
    directory: &fs::File,
    name: impl AsRef<std::ffi::OsStr>,
) -> Result<fs::File> {
    let (child, _) = crate::fsio::windows_nt::open_relative(
        directory,
        name.as_ref(),
        crate::fsio::windows_nt::write_directory_access(),
        crate::fsio::windows_nt::FILE_OPEN,
        crate::fsio::windows_nt::FILE_DIRECTORY_FILE,
        crate::fsio::windows_nt::FILE_ATTRIBUTE_DIRECTORY,
    )?;
    crate::fsio::windows_nt::ensure_kind(&child, true)?;
    Ok(child)
}

/// Refuses unavailable write-specific directory custody without a path fallback.
#[cfg(not(any(unix, windows)))]
pub fn open_directory_at_for_writes(
    directory: &fs::File,
    name: impl AsRef<std::ffi::OsStr>,
) -> Result<fs::File> {
    open_directory_at(directory, name)
}

/// Opens one native single-component directory beneath retained custody,
/// refusing symlinks without requiring UTF-8 or reopening its parent path.
#[cfg(windows)]
pub fn open_directory_at(
    directory: &fs::File,
    name: impl AsRef<std::ffi::OsStr>,
) -> Result<fs::File> {
    let (child, _) = crate::fsio::windows_nt::open_relative(
        directory,
        name.as_ref(),
        crate::fsio::windows_nt::directory_access(),
        crate::fsio::windows_nt::FILE_OPEN,
        crate::fsio::windows_nt::FILE_DIRECTORY_FILE,
        crate::fsio::windows_nt::FILE_ATTRIBUTE_DIRECTORY,
    )?;
    crate::fsio::windows_nt::ensure_kind(&child, true)?;
    Ok(child)
}

/// Refuses descriptor-relative directory opens without a pathname fallback.
#[cfg(not(any(unix, windows)))]
pub fn open_directory_at(
    _directory: &fs::File,
    _name: impl AsRef<std::ffi::OsStr>,
) -> Result<fs::File> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "descriptor-relative directory opens are unavailable",
    )
    .into())
}

/// Opens one directory under retained custody for a read-only walk.
///
/// Identical to [`open_directory_at`] on Unix, where the open is already
/// `O_RDONLY`; the Windows arm requests only list/traverse/attribute access, so
/// a directory that is listable but not writable is still walkable.
#[cfg(unix)]
pub fn open_directory_at_read(
    directory: &fs::File,
    name: impl AsRef<std::ffi::OsStr>,
) -> Result<fs::File> {
    open_directory_at(directory, name)
}

/// Opens one directory under retained custody for a read-only walk.
#[cfg(windows)]
pub fn open_directory_at_read(
    directory: &fs::File,
    name: impl AsRef<std::ffi::OsStr>,
) -> Result<fs::File> {
    let (child, _) = crate::fsio::windows_nt::open_relative(
        directory,
        name.as_ref(),
        crate::fsio::windows_nt::readable_directory_access(),
        crate::fsio::windows_nt::FILE_OPEN,
        crate::fsio::windows_nt::FILE_DIRECTORY_FILE,
        crate::fsio::windows_nt::FILE_ATTRIBUTE_DIRECTORY,
    )?;
    crate::fsio::windows_nt::ensure_kind(&child, true)?;
    Ok(child)
}

/// Refuses descriptor-relative directory opens without a pathname fallback.
#[cfg(not(any(unix, windows)))]
pub fn open_directory_at_read(
    _directory: &fs::File,
    _name: impl AsRef<std::ffi::OsStr>,
) -> Result<fs::File> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "descriptor-relative directory opens are unavailable",
    )
    .into())
}

/// Exclusively creates a child directory beneath retained custody with ordinary
/// `0777 & umask` permissions, matching [`std::fs::create_dir`].
///
/// The create and subsequent no-follow open are relative to the retained parent,
/// so replacing the parent's pathname cannot redirect either operation. As with
/// `create_dir`, this general helper does not fsync the parent. A failed open
/// leaves the newly created child in place: removing its name could delete a
/// concurrent empty-directory successor after a rename.
#[cfg(unix)]
pub fn create_directory_at(directory: &fs::File, name: &str) -> Result<fs::File> {
    create_directory_at_mode(directory, name, 0o777, false, true)
}

/// Opens one native single-component directory for child operations only,
/// refusing symlinks without requiring directory listing permission.
///
/// Linux uses `O_PATH` and macOS uses `O_SEARCH`; child opens still enforce
/// their own permissions. This handle is not intended for listing or syncing.
#[cfg(unix)]
pub fn open_directory_at_for_children(
    directory: &fs::File,
    name: impl AsRef<std::ffi::OsStr>,
) -> Result<fs::File> {
    open_directory_at_with_flags(directory, name, child_directory_access_flags())
}

/// Opens one native single-component directory for child operations only,
/// without requesting child creation, directory listing, or deletion access.
#[cfg(windows)]
pub fn open_directory_at_for_children(
    directory: &fs::File,
    name: impl AsRef<std::ffi::OsStr>,
) -> Result<fs::File> {
    let (child, _) = crate::fsio::windows_nt::open_relative(
        directory,
        name.as_ref(),
        crate::fsio::windows_nt::child_directory_access(),
        crate::fsio::windows_nt::FILE_OPEN,
        crate::fsio::windows_nt::FILE_DIRECTORY_FILE,
        crate::fsio::windows_nt::FILE_ATTRIBUTE_DIRECTORY,
    )?;
    crate::fsio::windows_nt::ensure_kind(&child, true)?;
    Ok(child)
}

/// Refuses unavailable descriptor-relative child custody without a path fallback.
#[cfg(not(any(unix, windows)))]
pub fn open_directory_at_for_children(
    directory: &fs::File,
    name: impl AsRef<std::ffi::OsStr>,
) -> Result<fs::File> {
    open_directory_at(directory, name)
}

/// Exclusively creates a private child directory and syncs its held parent.
///
/// A failure after the create leaves the child in place rather than removing a
/// name that a concurrent actor may have replaced. The returned child retains
/// the ordinary read-open used by private artifact consumers. Reservations that
/// require an absent final name after failure must instead use
/// [`crate::staged_dir::reserve_private_directory_at`], which has no
/// post-publication fallible step on either reservation path: a create step that
/// fails after the exclusive create published the name removes the still-empty
/// child before returning.
#[cfg(unix)]
pub fn create_private_directory_at(directory: &fs::File, name: &str) -> Result<fs::File> {
    create_directory_at_mode(directory, name, 0o700, true, false)
}

#[cfg(unix)]
fn create_directory_at_mode(
    directory: &fs::File,
    name: &str,
    mode: libc::mode_t,
    sync_parent: bool,
    for_writes: bool,
) -> Result<fs::File> {
    use std::os::fd::AsRawFd;
    let encoded = artifact_entry_name(name)?;
    // SAFETY: retained parent and a checked single component; mkdirat is exclusive.
    if unsafe { libc::mkdirat(directory.as_raw_fd(), encoded.as_ptr(), mode) } < 0 {
        return Err(std::io::Error::last_os_error().into());
    }
    let child = if for_writes {
        open_directory_at_for_writes(directory, name)
    } else {
        open_directory_at(directory, name)
    }?;
    if sync_parent {
        directory.sync_all()?;
    }
    Ok(child)
}

/// Exclusively creates a child directory beneath retained custody, matching
/// [`std::fs::create_dir`] by not syncing the parent.
#[cfg(windows)]
pub fn create_directory_at(directory: &fs::File, name: &str) -> Result<fs::File> {
    create_directory_at_impl(
        directory,
        name,
        false,
        crate::fsio::windows_nt::write_directory_access(),
    )
}

/// Exclusively creates a private child directory and syncs its held parent.
///
/// The create is relative to the retained parent handle — the `mkdirat`
/// equivalent — so it does not re-resolve the parent by path, and a taken name
/// is reported as `AlreadyExists`. `FILE_CREATE` never adopts an existing
/// entry, so a symlink or reparse point at the name is refused rather than
/// followed. The name is still reachable by path once created, exactly as on
/// Unix; see that arm for what that does and does not guarantee.
///
/// Like the Unix arm, this leaves the child behind if the parent `sync_all`
/// fails rather than risking removal of a concurrent successor. Reservations
/// requiring an absent final name after failure use
/// [`crate::staged_dir::reserve_private_directory_at`] instead.
#[cfg(windows)]
pub fn create_private_directory_at(directory: &fs::File, name: &str) -> Result<fs::File> {
    create_directory_at_impl(
        directory,
        name,
        true,
        crate::fsio::windows_nt::directory_access(),
    )
}

#[cfg(windows)]
fn create_directory_at_impl(
    directory: &fs::File,
    name: &str,
    sync_parent: bool,
    access: u32,
) -> Result<fs::File> {
    let (child, _) = crate::fsio::windows_nt::open_relative(
        directory,
        std::ffi::OsStr::new(name),
        access,
        crate::fsio::windows_nt::FILE_CREATE,
        crate::fsio::windows_nt::FILE_DIRECTORY_FILE,
        crate::fsio::windows_nt::FILE_ATTRIBUTE_DIRECTORY,
    )?;
    crate::fsio::windows_nt::ensure_kind(&child, true)?;
    if sync_parent {
        directory.sync_all()?;
    }
    Ok(child)
}

/// Refuses directory creation without descriptor-relative custody.
#[cfg(not(any(unix, windows)))]
pub fn create_directory_at(_directory: &fs::File, _name: &str) -> Result<fs::File> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "descriptor-relative directory creation is unavailable",
    )
    .into())
}

/// Refuses directory creation without descriptor-relative custody.
#[cfg(not(any(unix, windows)))]
pub fn create_private_directory_at(directory: &fs::File, name: &str) -> Result<fs::File> {
    create_directory_at(directory, name)
}

/// The errnos a directory open reports for a leaf that is not a directory.
///
/// Deliberately coarse: `ENOTDIR` is also what a non-directory *ancestor*
/// produces and `ELOOP` is also what a symlink loop anywhere in the path
/// produces. The no-follow distinction is the caller's `symlink_metadata`
/// check, not this predicate.
#[cfg(unix)]
fn is_directory_open_errno(error: &std::io::Error) -> bool {
    matches!(error.raw_os_error(), Some(libc::ENOTDIR | libc::ELOOP))
}

/// Whether the entry `name` inside retained `directory` custody is a symlink,
/// inspected without following it.
///
/// This only refines an open that already failed; it does not change which
/// entries are opened, and a failed inspection leaves the original error in
/// place.
#[cfg(unix)]
fn directory_entry_is_symlink(directory: &fs::File, name: &std::ffi::CStr) -> bool {
    use std::os::fd::AsRawFd;
    let mut status = std::mem::MaybeUninit::<libc::stat>::uninit();
    // SAFETY: `directory` retains a live descriptor and `name` is a checked
    // NUL-terminated single component. `fstatat` writes `status` only on
    // success, and `status` is read only on that branch.
    unsafe {
        if libc::fstatat(
            directory.as_raw_fd(),
            name.as_ptr(),
            status.as_mut_ptr(),
            libc::AT_SYMLINK_NOFOLLOW,
        ) != 0
        {
            return false;
        }
        let status = status.assume_init();
        (status.st_mode & libc::S_IFMT) == libc::S_IFLNK
    }
}

/// Opens a derived directory without following its final entry.
///
/// Trailing separators are stripped (keeping a bare root) before the open:
/// the kernel resolves a symlink leaf during path resolution when the path
/// ends in a separator, so `O_NOFOLLOW` would never see the link and the
/// open would silently follow it.
#[cfg(unix)]
pub fn open_directory_no_follow(path: &Path) -> Result<fs::File> {
    open_directory_no_follow_with_flags(path, libc::O_RDONLY)
}

/// Pins a directory for child creation and writes without requiring directory
/// read/list permission.
///
/// Linux uses `O_PATH` and macOS uses `O_SEARCH`; other Unix targets retain the
/// stricter read-open requirement. This handle is not intended for listing or
/// syncing.
#[cfg(unix)]
pub fn open_directory_no_follow_for_writes(path: &Path) -> Result<fs::File> {
    open_directory_no_follow_with_flags(path, child_directory_access_flags())
}

/// Pins a directory for child operations, without requiring directory listing.
///
/// Linux uses `O_PATH` and macOS uses `O_SEARCH`; child opens still enforce
/// their own permissions. Other Unix targets retain the stricter read-open
/// requirement. This handle is not intended for listing or syncing.
#[cfg(unix)]
pub fn open_directory_no_follow_for_children(path: &Path) -> Result<fs::File> {
    open_directory_no_follow_with_flags(path, child_directory_access_flags())
}

/// Pins a directory for writer-side child creation.
///
/// Linux uses `O_PATH` and macOS uses `O_SEARCH`; child opens still enforce the
/// directory's write/search permissions. Other Unix targets retain the stricter
/// read-open requirement. This handle is not intended for listing or syncing.
#[cfg(unix)]
pub fn open_directory_no_follow_for_child_writes(path: &Path) -> Result<fs::File> {
    open_directory_no_follow_with_flags(path, child_directory_access_flags())
}

#[cfg(unix)]
fn open_directory_no_follow_with_flags(path: &Path, access: libc::c_int) -> Result<fs::File> {
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::fs::OpenOptionsExt;
    let bytes = path.as_os_str().as_bytes();
    let mut end = bytes.len();
    while end > 1 && bytes[end - 1] == b'/' {
        end -= 1;
    }
    let trimmed = std::ffi::OsStr::from_bytes(&bytes[..end]);
    fs::OpenOptions::new()
        .read(true)
        .custom_flags(access | libc::O_CLOEXEC | libc::O_DIRECTORY | libc::O_NOFOLLOW)
        .open(trimmed)
        .map_err(|error| {
            // `O_DIRECTORY` refuses a leaf that is not a directory with
            // `ENOTDIR` and `O_NOFOLLOW` refuses a symlink leaf with `ELOOP`.
            // Both are accepted because the open sets both flags and the code
            // does not depend on which one a given kernel reports for a
            // symlinked leaf. The bare "Not a directory" reads as a path bug
            // when the refusal is actually the no-follow policy, so name the
            // policy when the leaf is a symlink. The stat is diagnostic only:
            // the open already failed, and the refusal does not depend on its
            // result.
            let policy = if is_directory_open_errno(&error)
                && fs::symlink_metadata(trimmed)
                    .map(|metadata| metadata.file_type().is_symlink())
                    .unwrap_or(false)
            {
                "; the directory is opened no-follow, so a symlink at this path is refused"
            } else {
                ""
            };
            anyhow::Error::new(error).context(format!(
                "opening artifact directory {} (directory custody){}",
                terminal_safe_path(path),
                policy
            ))
        })
}

/// Pins a directory for child creation and writes without requesting listing,
/// deletion, or directory-attribute-write access.
#[cfg(windows)]
pub fn open_directory_no_follow_for_writes(path: &Path) -> Result<fs::File> {
    Ok(crate::fsio::windows_nt::open_directory_path_for_writes(
        path,
    )?)
}

/// Refuses unavailable write-specific directory custody without a path fallback.
#[cfg(not(any(unix, windows)))]
pub fn open_directory_no_follow_for_writes(path: &Path) -> Result<fs::File> {
    open_directory_no_follow(path)
}

/// Opens a derived directory without following its final entry.
#[cfg(windows)]
pub fn open_directory_no_follow(path: &Path) -> Result<fs::File> {
    Ok(crate::fsio::windows_nt::open_directory_path(path)?)
}

/// Pins a directory for child operations with the minimal traverse/attribute mask.
///
/// The Windows arm mirrors the Unix `O_PATH`/`O_SEARCH` handle: it does not
/// request child creation, directory listing, or deletion access. This handle
/// is not intended for listing or syncing.
#[cfg(windows)]
pub fn open_directory_no_follow_for_children(path: &Path) -> Result<fs::File> {
    Ok(crate::fsio::windows_nt::open_directory_path_for_children(
        path,
    )?)
}

/// Pins a directory for writer-side child creation with the minimal
/// create-capable mask.
///
/// The Windows arm mirrors the Unix `O_PATH`/`O_SEARCH` handle: it requests
/// traversal, child creation and attribute reads only, so a directory whose ACL
/// grants write but not delete is still usable as a parent.
#[cfg(windows)]
pub fn open_directory_no_follow_for_child_writes(path: &Path) -> Result<fs::File> {
    Ok(crate::fsio::windows_nt::open_directory_path_for_child_writes(path)?)
}

/// Refuses unavailable directory custody rather than falling back to paths.
#[cfg(not(any(unix, windows)))]
pub fn open_directory_no_follow_for_children(path: &Path) -> Result<fs::File> {
    open_directory_no_follow(path)
}

/// Opens a derived directory for a read-only walk without following its final
/// entry.
///
/// Identical to [`open_directory_no_follow`] on Unix, where the open is already
/// `O_RDONLY`; the Windows arm requests only read access and strips trailing
/// separators, so a listable-but-not-writable directory is still walkable.
#[cfg(unix)]
pub fn open_directory_no_follow_read(path: &Path) -> Result<fs::File> {
    open_directory_no_follow(path)
}

/// Opens a derived directory for a read-only walk without following its final
/// entry.
#[cfg(windows)]
pub fn open_directory_no_follow_read(path: &Path) -> Result<fs::File> {
    Ok(crate::fsio::windows_nt::open_directory_path_read(path)?)
}

/// Refuses unavailable descriptor custody without a pathname fallback.
#[cfg(not(any(unix, windows)))]
pub fn open_directory_no_follow_read(_path: &Path) -> Result<fs::File> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "descriptor-relative artifact custody is unavailable",
    )
    .into())
}

/// Refuses unavailable descriptor custody without a pathname fallback.
#[cfg(not(any(unix, windows)))]
pub fn open_directory_no_follow(_path: &Path) -> Result<fs::File> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "descriptor-relative artifact custody is unavailable",
    )
    .into())
}

#[cfg(test)]
mod reparse_tests {
    use super::reparse_link_target;

    const SYMLINK: u32 = 0xA000_000C;
    const MOUNT_POINT: u32 = 0xA000_0003;

    fn wide(text: &str) -> Vec<u8> {
        text.encode_utf16().flat_map(u16::to_le_bytes).collect()
    }

    /// A `REPARSE_DATA_BUFFER` whose path buffer holds `substitute` then
    /// `print`, as Windows lays it out.
    fn buffer(tag: u32, flags: Option<u32>, substitute: &str, print: &str) -> Vec<u8> {
        let (substitute, print) = (wide(substitute), wide(print));
        let mut body = Vec::new();
        for value in [0, substitute.len(), substitute.len(), print.len()] {
            body.extend_from_slice(&u16::try_from(value).unwrap().to_le_bytes());
        }
        if let Some(flags) = flags {
            body.extend_from_slice(&flags.to_le_bytes());
        }
        body.extend_from_slice(&substitute);
        body.extend_from_slice(&print);
        let mut data = tag.to_le_bytes().to_vec();
        data.extend_from_slice(&u16::try_from(body.len()).unwrap().to_le_bytes());
        data.extend_from_slice(&[0, 0]);
        data.extend_from_slice(&body);
        data
    }

    fn text(units: &[u16]) -> String {
        String::from_utf16(units).unwrap()
    }

    #[test]
    fn reparse_targets_decode_symlinks_and_junctions() {
        let relative = buffer(SYMLINK, Some(1), "..\\images\\a.png", "..\\images\\a.png");
        assert_eq!(
            text(&reparse_link_target(&relative).unwrap()),
            "..\\images\\a.png"
        );
        let absolute = buffer(SYMLINK, Some(0), "\\??\\C:\\root\\a.png", "C:\\root\\a.png");
        assert_eq!(
            text(&reparse_link_target(&absolute).unwrap()),
            "\\\\?\\C:\\root\\a.png"
        );
        let junction = buffer(
            MOUNT_POINT,
            None,
            "\\??\\C:\\root\\images",
            "C:\\root\\images",
        );
        assert_eq!(
            text(&reparse_link_target(&junction).unwrap()),
            "\\\\?\\C:\\root\\images"
        );
        // A relative target is never rewritten, even when it looks NT-prefixed.
        let odd = buffer(SYMLINK, Some(1), "\\??\\x", "x");
        assert_eq!(text(&reparse_link_target(&odd).unwrap()), "\\??\\x");
    }

    #[test]
    fn reparse_targets_refuse_other_tags_and_malformed_buffers() {
        let kind = |data: &[u8]| reparse_link_target(data).unwrap_err().kind();
        let invalid = std::io::ErrorKind::InvalidData;
        // A cloud-files placeholder, for example, is not a link.
        assert_eq!(kind(&buffer(0x9000_001A, None, "x", "x")), invalid);
        let valid = buffer(SYMLINK, Some(1), "a.png", "a.png");
        for cut in 0..valid.len() {
            assert_eq!(kind(&valid[..cut]), invalid, "truncated at {cut}");
        }
        let mut overrun = valid.clone();
        overrun[10] = 0xFF; // SubstituteNameLength past the data
        assert_eq!(kind(&overrun), invalid);
        let mut odd_length = valid.clone();
        odd_length[10] = 3;
        assert_eq!(kind(&odd_length), invalid);
        assert_eq!(kind(&buffer(SYMLINK, Some(1), "", "x")), invalid);
        assert_eq!(kind(&buffer(SYMLINK, Some(1), "a\0b", "x")), invalid);
    }
}

#[cfg(all(test, unix))]
mod tests {
    use std::path::Path;

    use super::{
        RUN_LOCK_NAME, RUN_LOCK_NAME_C, create_new_file, create_new_file_at, finish_writer,
        is_directory_open_errno, is_noreplace_unsupported, is_resource_unavailable,
        open_directory_no_follow, read_link_at, remove_file_at,
    };

    #[test]
    fn read_link_at_reads_only_symlink_entries_relative_to_custody() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("file"), b"x").unwrap();
        std::os::unix::fs::symlink("../elsewhere/target", dir.path().join("link")).unwrap();
        let held = open_directory_no_follow(dir.path()).unwrap();

        assert_eq!(
            read_link_at(&held, "link").unwrap(),
            std::ffi::OsString::from("../elsewhere/target")
        );
        let not_link = read_link_at(&held, "file").unwrap_err();
        assert_eq!(not_link.raw_os_error(), Some(libc::EINVAL));
        let missing = read_link_at(&held, "missing").unwrap_err();
        assert_eq!(missing.kind(), std::io::ErrorKind::NotFound);
        let invalid = read_link_at(&held, "a/b").unwrap_err();
        assert_eq!(invalid.kind(), std::io::ErrorKind::InvalidInput);
    }

    #[test]
    fn no_follow_directory_diagnostic_accepts_both_kernel_errnos() {
        for errno in [libc::ENOTDIR, libc::ELOOP] {
            let error = std::io::Error::from_raw_os_error(errno);
            assert!(is_directory_open_errno(&error));
        }
        let permission = std::io::Error::from_raw_os_error(libc::EACCES);
        assert!(!is_directory_open_errno(&permission));
    }

    #[test]
    fn child_directory_open_reports_a_symlinked_entry_as_a_loop() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir(dir.path().join("real")).unwrap();
        std::fs::write(dir.path().join("file"), b"x").unwrap();
        std::os::unix::fs::symlink(dir.path().join("real"), dir.path().join("link")).unwrap();
        let handle = open_directory_no_follow(dir.path()).unwrap();

        assert!(super::open_directory_at_for_children(&handle, "real").is_ok());
        let link = super::open_directory_at_for_children(&handle, "link").unwrap_err();
        assert_eq!(
            link.downcast_ref::<std::io::Error>()
                .and_then(|error| error.raw_os_error()),
            Some(libc::ELOOP),
            "a symlinked entry must classify as a no-follow refusal: {link:#}"
        );
        let file = super::open_directory_at_for_children(&handle, "file").unwrap_err();
        assert_eq!(
            file.downcast_ref::<std::io::Error>()
                .and_then(|error| error.raw_os_error()),
            Some(libc::ENOTDIR),
            "a non-directory entry is not a link refusal: {file:#}"
        );
    }

    #[test]
    fn run_lock_name_spellings_agree() {
        assert_eq!(RUN_LOCK_NAME_C.to_str(), Ok(RUN_LOCK_NAME));
    }

    #[test]
    fn remove_file_at_removes_only_the_named_entry() {
        let dir = tempfile::tempdir().unwrap();
        let handle = open_directory_no_follow(dir.path()).unwrap();
        drop(create_new_file_at(&handle, "reserved").unwrap());
        std::fs::write(dir.path().join("neighbor"), b"kept").unwrap();
        remove_file_at(&handle, "reserved").unwrap();
        assert!(!dir.path().join("reserved").exists());
        assert_eq!(std::fs::read(dir.path().join("neighbor")).unwrap(), b"kept");
    }

    #[test]
    fn remove_file_at_reports_a_missing_entry() {
        let dir = tempfile::tempdir().unwrap();
        let handle = open_directory_no_follow(dir.path()).unwrap();
        let error = remove_file_at(&handle, "absent").unwrap_err();
        assert_eq!(
            error
                .downcast_ref::<std::io::Error>()
                .map(|error| error.kind()),
            Some(std::io::ErrorKind::NotFound),
            "{error:#}"
        );
    }

    #[test]
    fn remove_file_at_refuses_a_directory_and_a_multi_component_name() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir(dir.path().join("child")).unwrap();
        std::fs::write(dir.path().join("child").join("inner"), b"kept").unwrap();
        let handle = open_directory_no_follow(dir.path()).unwrap();
        assert!(remove_file_at(&handle, "child").is_err());
        assert!(remove_file_at(&handle, "child/inner").is_err());
        assert!(remove_file_at(&handle, "..").is_err());
        assert_eq!(
            std::fs::read(dir.path().join("child").join("inner")).unwrap(),
            b"kept"
        );
    }

    #[test]
    fn remove_file_at_removes_a_symlink_not_its_target() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("target");
        std::fs::write(&target, b"kept").unwrap();
        std::os::unix::fs::symlink(&target, dir.path().join("link")).unwrap();
        let handle = open_directory_no_follow(dir.path()).unwrap();
        remove_file_at(&handle, "link").unwrap();
        assert!(std::fs::symlink_metadata(dir.path().join("link")).is_err());
        assert_eq!(std::fs::read(&target).unwrap(), b"kept");
    }

    #[test]
    fn noreplace_unsupported_covers_the_filesystems_that_reject_the_flag() {
        // Lustre and NFS answer EINVAL; a kernel or filesystem without the
        // operation answers ENOSYS or EOPNOTSUPP.
        for code in [libc::EINVAL, libc::ENOSYS, libc::EOPNOTSUPP] {
            assert!(
                is_noreplace_unsupported(&std::io::Error::from_raw_os_error(code)),
                "{code} must read as unsupported"
            );
        }
    }

    #[test]
    fn noreplace_unsupported_leaves_a_taken_name_and_other_faults_alone() {
        // A taken destination is a different answer and must keep reporting as
        // one, so the caller can distinguish a collision from a filesystem limit.
        for code in [libc::EEXIST, libc::EXDEV, libc::EACCES, libc::ENOSPC] {
            assert!(
                !is_noreplace_unsupported(&std::io::Error::from_raw_os_error(code)),
                "{code} must not read as unsupported"
            );
        }
    }

    #[test]
    fn the_two_classifiers_stay_disjoint() {
        // `is_resource_unavailable` answers a different question; neither may
        // absorb the other's codes.
        for code in [libc::EINVAL, libc::ENOSYS, libc::EOPNOTSUPP] {
            assert!(!is_resource_unavailable(
                &std::io::Error::from_raw_os_error(code)
            ));
        }
        for code in [libc::ENOSPC, libc::EDQUOT, libc::EIO] {
            assert!(!is_noreplace_unsupported(
                &std::io::Error::from_raw_os_error(code)
            ));
        }
    }

    /// An authored artifact path can carry a newline, an ESC or a BEL, and
    /// every fsio context that names a path is console-bound. The flush
    /// context is the one the export-plan summary hits when a buffered write
    /// fails, so it must not echo the raw path.
    #[cfg(unix)]
    #[test]
    fn a_flush_failure_neutralizes_an_authored_path() {
        const AUTHORED: &str = "plan\u{1b}[2J\u{7}\nOK: 0 errors, 0 warning(s).json";
        let dir = tempfile::tempdir().unwrap();
        // A read-only descriptor accepts the buffered write and fails the
        // flush that `finish_writer` performs through `into_inner`.
        let readonly = dir.path().join("readonly");
        std::fs::write(&readonly, b"").unwrap();
        let file = std::fs::File::open(&readonly).unwrap();
        let mut writer = std::io::BufWriter::new(file);
        std::io::Write::write_all(&mut writer, b"buffered").unwrap();

        let error = finish_writer(writer, Path::new(AUTHORED)).expect_err("the flush must fail");
        let text = format!("{error:#}");

        assert!(
            !text.contains('\u{1b}'),
            "an authored escape sequence reached the diagnostic: {text:?}"
        );
        assert!(
            !text.contains('\u{7}'),
            "an authored BEL reached the diagnostic: {text:?}"
        );
        assert!(
            !text.lines().any(|line| line.starts_with("OK:")),
            "an authored newline forged a verdict line: {text:?}"
        );
        assert!(
            text.contains("plan\u{FFFD}[2J"),
            "the authored path must still be named with the hazard replaced: {text:?}"
        );
    }

    /// The directory-open context names the output directory, which is the
    /// authored `--output` path on the export-plan path.
    #[cfg(unix)]
    #[test]
    fn a_directory_open_failure_neutralizes_an_authored_path() {
        const AUTHORED: &str = "plan\u{1b}[2J\u{7}\nOK: 0 errors, 0 warning(s).";
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(AUTHORED);
        std::os::unix::fs::symlink(dir.path(), &path).unwrap();

        let error = open_directory_no_follow(&path).expect_err("a symlink is refused");
        let text = format!("{error:#}");

        assert!(
            !text.contains('\u{1b}'),
            "an authored escape sequence reached the diagnostic: {text:?}"
        );
        assert!(
            !text.contains('\u{7}'),
            "an authored BEL reached the diagnostic: {text:?}"
        );
        assert!(
            !text.lines().any(|line| line.starts_with("OK:")),
            "an authored newline forged a verdict line: {text:?}"
        );
        assert!(
            text.contains("plan\u{FFFD}[2J"),
            "the authored path must still be named with the hazard replaced: {text:?}"
        );
    }

    /// The create-new context names the reserved artifact file.
    #[cfg(unix)]
    #[test]
    fn a_create_new_failure_neutralizes_an_authored_path() {
        const AUTHORED: &str = "plan\u{1b}[2J\u{7}\nOK: 0 errors, 0 warning(s).json";
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(AUTHORED);
        std::fs::write(&path, b"stale").unwrap();

        let error = create_new_file(&path).expect_err("an existing file is refused");
        let text = format!("{error:#}");

        assert!(
            !text.contains('\u{1b}'),
            "an authored escape sequence reached the diagnostic: {text:?}"
        );
        assert!(
            !text.contains('\u{7}'),
            "an authored BEL reached the diagnostic: {text:?}"
        );
        assert!(
            !text.lines().any(|line| line.starts_with("OK:")),
            "an authored newline forged a verdict line: {text:?}"
        );
        assert!(
            text.contains("plan\u{FFFD}[2J"),
            "the authored path must still be named with the hazard replaced: {text:?}"
        );
    }

    /// A private-directory create that fails after `mkdirat` keeps its child.
    ///
    /// Removing the name would risk deleting a concurrent successor, so the
    /// helper leaves it in place and the refusal is not reported as cleanup.
    /// An `O_PATH` parent cannot be `fsync`ed, which makes the post-create
    /// parent sync fail deterministically after the child already exists.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_failed_private_directory_create_leaves_its_child_in_place() {
        let directory = tempfile::tempdir().unwrap();
        let root = open_directory_no_follow(directory.path()).unwrap();
        std::fs::create_dir(directory.path().join("holder")).unwrap();
        let holder = super::open_directory_at_for_writes(&root, "holder").unwrap();

        let error = super::create_private_directory_at(&holder, "reserved")
            .expect_err("an O_PATH parent cannot sync after the create");

        assert!(
            error
                .downcast_ref::<std::io::Error>()
                .is_some_and(|error| error.raw_os_error() == Some(libc::EBADF)),
            "the refusal must come from the parent sync: {error:#}"
        );
        assert!(
            directory.path().join("holder/reserved").is_dir(),
            "the created child must be left in place, not removed by name"
        );
    }
}

#[cfg(all(test, any(unix, windows)))]
mod write_file_at_tests {
    use super::{open_directory_no_follow, write_file_at, write_file_at_with};

    #[test]
    fn writes_new_files_and_truncates_existing_files_in_place() {
        let directory = tempfile::tempdir().unwrap();
        let handle = open_directory_no_follow(directory.path()).unwrap();
        let path = directory.path().join("user.json");

        write_file_at(&handle, "user.json", b"first").unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"first");
        write_file_at(&handle, "user.json", b"x").unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"x");
    }

    #[test]
    fn a_failed_new_write_never_removes_a_name_swap_successor() {
        let directory = tempfile::tempdir().unwrap();
        let handle = open_directory_no_follow(directory.path()).unwrap();
        let path = directory.path().join("partial.json");
        let original = directory.path().join("original.partial");

        let error = write_file_at_with(&handle, "partial.json", |file| {
            std::io::Write::write_all(file, b"partial")?;
            std::fs::rename(&path, &original)?;
            std::fs::write(&path, b"successor")?;
            Err(std::io::ErrorKind::WriteZero.into())
        })
        .unwrap_err();

        // The original object is renamed away from the name cleanup would open,
        // so neither arm deletes it: Unix never unlinks a named entry after a
        // failed write, and the Windows cleanup handle refuses the successor now
        // at the name instead of deleting it.
        assert_eq!(std::fs::read(&original).unwrap(), b"partial");
        assert_eq!(std::fs::read(&path).unwrap(), b"successor");
        #[cfg(unix)]
        assert_eq!(
            error
                .downcast_ref::<std::io::Error>()
                .map(std::io::Error::kind),
            Some(std::io::ErrorKind::WriteZero)
        );
        #[cfg(windows)]
        {
            // The primary write failure stays reachable through `primary`, and
            // the identity-checked cleanup refusal is surfaced rather than
            // silently dropped: `anyhow` does not traverse `source()`, so the
            // carrier is the concrete error type.
            let failure = error
                .downcast_ref::<super::IoCleanupFailure>()
                .expect("the cleanup refusal is surfaced as IoCleanupFailure");
            assert_eq!(failure.primary.kind(), std::io::ErrorKind::WriteZero);
            assert_eq!(failure.cleanup.kind(), std::io::ErrorKind::Other);
            assert!(
                failure
                    .cleanup
                    .to_string()
                    .contains("refusing to delete a successor"),
                "{failure}"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_symlink_leaf_is_refused_without_touching_its_target() {
        let directory = tempfile::tempdir().unwrap();
        let target = directory.path().join("outside.json");
        let link = directory.path().join("user.json");
        std::fs::write(&target, b"planted-target").unwrap();
        std::os::unix::fs::symlink(&target, &link).unwrap();
        let handle = open_directory_no_follow(directory.path()).unwrap();

        write_file_at(&handle, "user.json", b"must-not-write").unwrap_err();

        assert_eq!(std::fs::read(&target).unwrap(), b"planted-target");
        assert!(
            std::fs::symlink_metadata(link)
                .unwrap()
                .file_type()
                .is_symlink()
        );
    }

    #[cfg(windows)]
    #[test]
    fn a_symlink_leaf_is_refused_without_touching_its_target() {
        let directory = tempfile::tempdir().unwrap();
        let target = directory.path().join("outside.json");
        let link = directory.path().join("user.json");
        std::fs::write(&target, b"planted-target").unwrap();
        std::os::windows::fs::symlink_file(&target, &link).unwrap();
        let handle = open_directory_no_follow(directory.path()).unwrap();

        write_file_at(&handle, "user.json", b"must-not-write").unwrap_err();

        assert_eq!(std::fs::read(&target).unwrap(), b"planted-target");
        assert!(
            std::fs::symlink_metadata(link)
                .unwrap()
                .file_type()
                .is_symlink()
        );
    }

    #[cfg(windows)]
    #[expect(
        clippy::expect_used,
        reason = "panic-lint ratchet: windows-only test helper under cfg(all(test, ...)), which clippy does not treat as test code"
    )]
    fn set_acl(path: &std::path::Path, user: &str, permissions: &str) {
        let inherited = std::process::Command::new("icacls")
            .arg(path)
            .arg("/inheritance:r")
            .output()
            .expect("remove inherited ACL entries");
        assert!(
            inherited.status.success(),
            "icacls inheritance failed for {}: {}{}",
            path.display(),
            String::from_utf8_lossy(&inherited.stdout),
            String::from_utf8_lossy(&inherited.stderr)
        );
        let granted = std::process::Command::new("icacls")
            .arg(path)
            .arg("/grant:r")
            .arg(format!("{user}:({permissions})"))
            .output()
            .expect("set file ACL");
        assert!(
            granted.status.success(),
            "icacls grant failed for {}: {}{}",
            path.display(),
            String::from_utf8_lossy(&granted.stdout),
            String::from_utf8_lossy(&granted.stderr)
        );
    }

    #[cfg(windows)]
    #[test]
    fn an_existing_write_only_acl_allows_overwrite_without_read_or_delete() {
        let identity = std::process::Command::new("whoami")
            .output()
            .expect("read Windows identity");
        assert!(identity.status.success(), "whoami failed");
        let user = String::from_utf8(identity.stdout)
            .expect("Windows identity is UTF-8")
            .trim()
            .to_owned();
        assert!(!user.is_empty(), "whoami returned an empty identity");
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("write-only.json");
        std::fs::write(&path, b"old contents").unwrap();
        let handle = open_directory_no_follow(directory.path()).unwrap();

        // WD/WA/RA/S deliberately grants no RD or DE. The ordinary pathname
        // writer is the positive compatibility control for this exact ACL.
        set_acl(&path, &user, "WD,WA,RA,S");
        assert_eq!(
            std::fs::read(&path).unwrap_err().kind(),
            std::io::ErrorKind::PermissionDenied
        );
        std::fs::write(&path, b"pathname-control").unwrap();
        write_file_at(&handle, "write-only.json", b"held-write").unwrap();
        assert_eq!(
            std::fs::read(&path).unwrap_err().kind(),
            std::io::ErrorKind::PermissionDenied
        );

        set_acl(&path, &user, "F");
        assert_eq!(std::fs::read(&path).unwrap(), b"held-write");
    }
}

#[cfg(all(test, any(unix, windows)))]
#[expect(
    clippy::unwrap_used,
    reason = "panic-lint ratchet: test module under cfg(all(test, ...)), which clippy does not treat as test code"
)]
mod regular_following_tests {
    use std::path::Path;

    use super::{
        BoundedReadError, admit_regular_following, open_following_nonblocking,
        read_admitted_bounded, read_open_file_sampled, read_regular_following_bounded,
        read_regular_following_bounded_with,
    };

    #[cfg(unix)]
    fn make_fifo(path: &Path) {
        let c_path = std::ffi::CString::new(path.to_str().unwrap()).unwrap();
        // SAFETY: `c_path` is a valid NUL-terminated path for the call.
        assert_eq!(unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) }, 0);
    }

    #[cfg(unix)]
    fn symlink_file(target: &Path, link: &Path) {
        std::os::unix::fs::symlink(target, link).unwrap();
    }

    #[cfg(windows)]
    fn symlink_file(target: &Path, link: &Path) {
        std::os::windows::fs::symlink_file(target, link).unwrap();
    }

    #[cfg(unix)]
    fn symlink_dir(target: &Path, link: &Path) {
        std::os::unix::fs::symlink(target, link).unwrap();
    }

    #[cfg(windows)]
    fn symlink_dir(target: &Path, link: &Path) {
        std::os::windows::fs::symlink_dir(target, link).unwrap();
    }

    #[test]
    fn follows_a_relative_symlink_to_a_regular_file() {
        let directory = tempfile::tempdir().unwrap();
        let target = directory.path().join("target.pem");
        std::fs::write(&target, b"trusted").unwrap();
        let link = directory.path().join("0123abcd.0");
        symlink_file(Path::new("target.pem"), &link);
        assert_eq!(
            read_regular_following_bounded(&link, 1024).unwrap(),
            b"trusted"
        );
    }

    #[test]
    fn follows_a_symlink_chain() {
        let directory = tempfile::tempdir().unwrap();
        let target = directory.path().join("target.pem");
        std::fs::write(&target, b"trusted").unwrap();
        let first = directory.path().join("first.link");
        symlink_file(Path::new("target.pem"), &first);
        let second = directory.path().join("second.link");
        symlink_file(Path::new("first.link"), &second);
        assert_eq!(
            read_regular_following_bounded(&second, 1024).unwrap(),
            b"trusted"
        );
    }

    #[test]
    fn refuses_a_dangling_symlink() {
        let directory = tempfile::tempdir().unwrap();
        let link = directory.path().join("dangling.pem");
        symlink_file(Path::new("missing.pem"), &link);
        assert!(matches!(
            read_regular_following_bounded(&link, 1024),
            Err(BoundedReadError::Open(_))
        ));
    }

    #[test]
    fn refuses_a_symlink_loop() {
        let directory = tempfile::tempdir().unwrap();
        let link = directory.path().join("loop.pem");
        symlink_file(&link, &link);
        // Admission cannot resolve the target, so the loop is refused as an
        // open failure rather than being followed.
        assert!(matches!(
            read_regular_following_bounded(&link, 1024),
            Err(BoundedReadError::Open(_))
        ));
    }

    #[test]
    fn refuses_a_symlink_to_a_directory() {
        let directory = tempfile::tempdir().unwrap();
        let target = directory.path().join("images");
        std::fs::create_dir(&target).unwrap();
        let link = directory.path().join("images.link");
        symlink_dir(&target, &link);
        assert!(matches!(
            read_regular_following_bounded(&link, 1024),
            Err(BoundedReadError::Open(error)) if error.kind() == std::io::ErrorKind::InvalidData
        ));
    }

    #[cfg(unix)]
    #[test]
    fn refuses_a_character_device() {
        assert!(matches!(
            read_regular_following_bounded(Path::new("/dev/null"), 1024),
            Err(BoundedReadError::Open(_))
        ));
    }

    #[cfg(unix)]
    #[test]
    fn refuses_a_symlink_to_a_character_device() {
        let directory = tempfile::tempdir().unwrap();
        let link = directory.path().join("device.pem");
        symlink_file(Path::new("/dev/null"), &link);
        // Admission follows the link, sees a non-regular target and refuses
        // before the device is opened.
        assert!(matches!(
            read_regular_following_bounded(&link, 1024),
            Err(BoundedReadError::Open(error)) if error.kind() == std::io::ErrorKind::InvalidData
        ));
    }

    #[test]
    fn refuses_an_oversized_file_before_reading() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("large.pem");
        std::fs::write(&path, vec![b'x'; 2048]).unwrap();
        assert!(matches!(
            read_regular_following_bounded(&path, 1024),
            Err(BoundedReadError::TooLarge {
                limit: 1024,
                actual: Some(2048)
            })
        ));
    }

    #[test]
    fn refuses_a_symlink_to_an_oversized_file_before_reading() {
        let directory = tempfile::tempdir().unwrap();
        let target = directory.path().join("large.pem");
        std::fs::write(&target, vec![b'x'; 2048]).unwrap();
        let link = directory.path().join("0123abcd.0");
        symlink_file(Path::new("large.pem"), &link);
        assert!(matches!(
            read_regular_following_bounded(&link, 1024),
            Err(BoundedReadError::TooLarge {
                limit: 1024,
                actual: Some(2048)
            })
        ));
    }

    #[cfg(unix)]
    #[test]
    fn refuses_a_writerless_fifo_and_a_symlink_to_it_without_blocking() {
        let directory = tempfile::tempdir().unwrap();
        let fifo = directory.path().join("input.fifo");
        make_fifo(&fifo);
        assert!(matches!(
            read_regular_following_bounded(&fifo, 1024),
            Err(BoundedReadError::Open(_))
        ));
        let link = directory.path().join("link.fifo");
        symlink_file(&fifo, &link);
        assert!(matches!(
            read_regular_following_bounded(&link, 1024),
            Err(BoundedReadError::Open(_))
        ));
    }

    #[test]
    fn refuses_a_regular_file_substituted_after_admission() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("media.png");
        std::fs::write(&path, b"admitted").unwrap();
        let admitted = admit_regular_following(&path, 1024).unwrap();
        // Same length, different file: only the identity check can catch it.
        let replacement = directory.path().join("replacement.png");
        std::fs::write(&replacement, b"swapped!").unwrap();
        std::fs::rename(&replacement, &path).unwrap();
        let file = open_following_nonblocking(&path).unwrap();
        assert!(matches!(
            read_admitted_bounded(file, &admitted, 1024),
            Err(BoundedReadError::Open(error)) if error.kind() == std::io::ErrorKind::InvalidData
        ));
    }

    /// The public sequence refuses a same-length substitution. The substitution
    /// is injected through the opener because the race cannot be scheduled
    /// deterministically through the public entry point; the rest of the
    /// sequence is the public one.
    #[test]
    fn the_public_sequence_refuses_a_same_length_substitution() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("media.png");
        std::fs::write(&path, b"admitted").unwrap();
        let replacement = directory.path().join("replacement.png");
        std::fs::write(&replacement, b"swapped!").unwrap();
        let result = read_regular_following_bounded_with(&path, 1024, |path| {
            std::fs::rename(&replacement, path).unwrap();
            open_following_nonblocking(path)
        });
        assert!(matches!(
            result,
            Err(BoundedReadError::Open(error)) if error.kind() == std::io::ErrorKind::InvalidData
        ));
    }

    #[cfg(unix)]
    #[test]
    fn refuses_a_fifo_substituted_after_admission_without_blocking() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("media.png");
        std::fs::write(&path, b"admitted").unwrap();
        let admitted = admit_regular_following(&path, 1024).unwrap();
        std::fs::remove_file(&path).unwrap();
        make_fifo(&path);
        // The public reader runs exactly this admission -> open -> recheck
        // sequence; the swap is injected between the steps because the race
        // cannot be scheduled deterministically through the public entry point.
        let file = open_following_nonblocking(&path).unwrap();
        assert!(matches!(
            read_admitted_bounded(file, &admitted, 1024),
            Err(BoundedReadError::Open(error)) if error.kind() == std::io::ErrorKind::InvalidData
        ));
    }

    /// A device substituted after admission is opened — admission and open are
    /// separate steps — but the descriptor check rejects it before any byte is
    /// read. This is the residual side effect the public contract names.
    #[cfg(unix)]
    #[test]
    fn a_device_substituted_after_admission_is_opened_but_not_read() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("media.png");
        std::fs::write(&path, b"admitted").unwrap();
        let admitted = admit_regular_following(&path, 1024).unwrap();
        std::fs::remove_file(&path).unwrap();
        symlink_file(Path::new("/dev/null"), &path);
        let file = open_following_nonblocking(&path).unwrap();
        assert!(matches!(
            read_admitted_bounded(file, &admitted, 1024),
            Err(BoundedReadError::Open(error)) if error.kind() == std::io::ErrorKind::InvalidData
        ));
    }

    #[test]
    fn refuses_a_length_change_between_admission_and_open() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("media.png");
        std::fs::write(&path, b"admitted").unwrap();
        let admitted = admit_regular_following(&path, 1024).unwrap();
        // Same object, appended in place: identity matches, length does not.
        std::fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .and_then(|mut file| std::io::Write::write_all(&mut file, b"-more"))
            .unwrap();
        let file = open_following_nonblocking(&path).unwrap();
        assert!(matches!(
            read_admitted_bounded(file, &admitted, 1024),
            Err(BoundedReadError::SizeChanged)
        ));
    }

    #[test]
    fn refuses_a_shrink_between_admission_and_open() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("media.png");
        std::fs::write(&path, b"admitted").unwrap();
        let admitted = admit_regular_following(&path, 1024).unwrap();
        // Same object, truncated in place: identity matches, length does not.
        std::fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .and_then(|file| file.set_len(2))
            .unwrap();
        let file = open_following_nonblocking(&path).unwrap();
        assert!(matches!(
            read_admitted_bounded(file, &admitted, 1024),
            Err(BoundedReadError::SizeChanged)
        ));
    }

    #[test]
    fn refuses_a_size_change_during_the_read() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("media.png");
        std::fs::write(&path, b"admitted").unwrap();
        let sampled = std::fs::metadata(&path).unwrap().len();
        let grown = open_following_nonblocking(&path).unwrap();
        std::fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .and_then(|mut file| std::io::Write::write_all(&mut file, b"-more"))
            .unwrap();
        assert!(matches!(
            read_open_file_sampled(grown, sampled, 1024),
            Err(BoundedReadError::SizeChanged)
        ));
        let sampled = std::fs::metadata(&path).unwrap().len();
        let shrunk = open_following_nonblocking(&path).unwrap();
        std::fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .and_then(|file| file.set_len(2))
            .unwrap();
        assert!(matches!(
            read_open_file_sampled(shrunk, sampled, 1024),
            Err(BoundedReadError::SizeChanged)
        ));
    }
}
