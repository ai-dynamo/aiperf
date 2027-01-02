// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared path-safety checks for recorded-agent input ingestion.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

/// Walks `path` component by component and refuses if any prefix is a symlink.
///
/// Ingested recordings are never followed through a symlink: a recording
/// directory that turns out to alias outside its declared root must fail
/// closed rather than silently read attacker-controlled content.
///
/// Returns the offending path on failure rather than a formatted error, so
/// each caller can construct its own existing error type/message from it —
/// the two current call sites use different diagnostic text and one of them
/// requires a `&'static str` detail, so this function must not bake in a
/// formatted message of its own.
pub(super) fn reject_symlink_components(path: &Path) -> Result<(), PathBuf> {
    let mut current = PathBuf::new();
    for component in path.components() {
        current.push(component.as_os_str());
        if let Ok(metadata) = fs::symlink_metadata(&current)
            && metadata.file_type().is_symlink()
        {
            return Err(current);
        }
    }
    Ok(())
}

/// A `canonical_root_dir` failure, carrying enough detail for each caller to
/// build its own diagnostic message and error type.
pub(super) enum CanonicalRootError {
    /// A path component (possibly the root itself) is a symlink.
    Symlink(PathBuf),
    /// `fs::canonicalize` failed for the requested root.
    Canonicalize(PathBuf, io::Error),
    /// `fs::symlink_metadata` failed for the canonicalized root.
    Inspect(PathBuf, io::Error),
    /// The canonicalized root is not a directory (or is no longer one).
    NotDirectory(PathBuf),
}

/// Canonicalize a declared root directory used as a `starts_with` trust
/// boundary for every path resolved beneath it.
///
/// Two checks close two different windows. `reject_symlink_components`
/// refuses a symlink anywhere in the caller-supplied root before it is
/// resolved. The post-`canonicalize` `symlink_metadata` check (lstat, not
/// stat) then re-inspects the resolved root itself: `fs::canonicalize`
/// legitimately follows symlinks to produce its answer, so nothing stops the
/// filesystem from swapping the canonicalized path back into a symlink in
/// the instant between `canonicalize` returning and this function's caller
/// trusting the result. A directory check that follows symlinks (`Path::
/// is_dir`) would not observe that swap; `symlink_metadata` does, because it
/// reports the node's own type rather than what it currently points to.
pub(super) fn canonical_root_dir(root: &Path) -> Result<PathBuf, CanonicalRootError> {
    reject_symlink_components(root).map_err(CanonicalRootError::Symlink)?;
    let canonical = fs::canonicalize(root)
        .map_err(|error| CanonicalRootError::Canonicalize(root.to_path_buf(), error))?;
    let metadata = fs::symlink_metadata(&canonical)
        .map_err(|error| CanonicalRootError::Inspect(canonical.clone(), error))?;
    if !metadata.is_dir() {
        return Err(CanonicalRootError::NotDirectory(canonical));
    }
    Ok(canonical)
}
