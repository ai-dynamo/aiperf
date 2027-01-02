// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Export projections of an eval run directory (`aiperf eval export`).
//!
//! An export reads a run directory's evidence and writes one interchange
//! document or tree; each format owns its fidelity contract. Formats are
//! Sensitive by default: they write inside the protected run directory
//! (never the caller's working directory) with create-new, no-follow output.
//! The one exception is `harbor` (`export --format harbor`): the public
//! projection over the report rows, built under a field allowlist with a
//! whole-export private-identity refusal.

pub mod atif;
pub mod harbor;
pub(crate) mod timing;
pub mod upload;
pub(crate) mod upload_archive;

use std::fs;
use std::path::{Path, PathBuf};

/// The shared create-new, no-follow output-write failure. Each export format
/// maps it onto its own public error vocabulary (the wording users see stays
/// the format's own).
#[derive(Debug)]
pub(crate) enum OutputWriteError {
    /// The output path exists or is a symlink.
    NotCreateNew(String),
    /// The output could not be written.
    Io(String, std::io::ErrorKind),
}

/// One bounded, no-follow read of a run-directory file. `oversized` is the
/// caller's classification of a byte-budget trip (an authored artifact over
/// its bound reads differently from a valid-but-long log), and `on_io` maps
/// an open/read failure onto the caller's error vocabulary.
pub(crate) fn read_bounded<E>(
    path: &Path,
    cap: u64,
    oversized: E,
    on_io: impl Fn(std::io::ErrorKind) -> E,
) -> Result<Vec<u8>, E> {
    use aiperf_core::fsio::artifact_file::BoundedReadError;
    use aiperf_core::fsio::artifact_file::read_no_follow_bounded;
    read_no_follow_bounded(path, cap).map_err(|error| match error {
        BoundedReadError::TooLarge { .. } => oversized,
        BoundedReadError::SizeChanged => on_io(std::io::ErrorKind::InvalidData),
        BoundedReadError::Open(error)
        | BoundedReadError::Metadata(error)
        | BoundedReadError::Read(error) => on_io(error.kind()),
    })
}

/// The default output parent: `<run>/exports/`, created when absent and
/// refused when it is a symlink or a non-directory. The flag reports whether
/// this call created the directory, so a failed export can remove its own
/// empty parent and leave nothing behind.
pub(crate) fn ensure_exports_dir(run_dir: &Path) -> Result<(PathBuf, bool), OutputWriteError> {
    let exports = run_dir.join("exports");
    match fs::symlink_metadata(&exports) {
        Ok(metadata) if metadata.file_type().is_symlink() => Err(OutputWriteError::NotCreateNew(
            exports.display().to_string(),
        )),
        Ok(metadata) if metadata.is_dir() => Ok((exports, false)),
        Ok(_) => Err(OutputWriteError::NotCreateNew(
            exports.display().to_string(),
        )),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            fs::create_dir(&exports).map_err(|error| {
                OutputWriteError::Io(exports.display().to_string(), error.kind())
            })?;
            Ok((exports, true))
        }
        Err(error) => Err(OutputWriteError::Io(
            exports.display().to_string(),
            error.kind(),
        )),
    }
}

/// Write one output file create-new and no-follow, then fsync.
pub(crate) fn write_file_create_new(path: &Path, bytes: &[u8]) -> Result<(), OutputWriteError> {
    fn as_io_error(error: &anyhow::Error) -> Option<&std::io::Error> {
        error.downcast_ref::<std::io::Error>()
    }
    /// Whether the create-new open failed on a symlinked final component
    /// (O_NOFOLLOW's ELOOP). Off-Unix there is no O_NOFOLLOW: the create-new
    /// open alone applies there, and an existing path — including a symlink —
    /// already fails create-new, so no symlink refusal is distinguishable.
    fn is_symlink_refusal(error: &std::io::Error) -> bool {
        #[cfg(unix)]
        {
            error.raw_os_error() == Some(libc::ELOOP)
        }
        #[cfg(not(unix))]
        {
            let _ = error;
            false
        }
    }
    let mut file = aiperf_core::fsio::artifact_file::create_new_file(path).map_err(|error| {
        if as_io_error(&error).is_some_and(|io| {
            io.kind() == std::io::ErrorKind::AlreadyExists || is_symlink_refusal(io)
        }) {
            OutputWriteError::NotCreateNew(path.display().to_string())
        } else {
            OutputWriteError::Io(
                path.display().to_string(),
                as_io_error(&error).map_or(std::io::ErrorKind::Other, std::io::Error::kind),
            )
        }
    })?;
    use std::io::Write as _;
    file.write_all(bytes)
        .and_then(|()| file.sync_all())
        .map_err(|error| OutputWriteError::Io(path.display().to_string(), error.kind()))?;
    Ok(())
}
