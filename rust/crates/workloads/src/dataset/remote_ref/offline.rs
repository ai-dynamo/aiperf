// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Read the version-keyed index for cache-only embedding preparation.
//!
//! Online acquisition and ordinary remote resolution live in
//! `crate::dataset::remote`. An embedding host uses this reader to
//! validate an artifact populated through that index without
//! performing network access.

#[cfg(any(test, feature = "test-util"))]
use super::RemoteRef;
#[cfg(any(test, feature = "test-util"))]
use super::cache::{file_sha256, verified_cache_root};
#[cfg(any(test, feature = "test-util"))]
use super::index::{self, IndexEntry};
#[cfg(any(test, feature = "test-util"))]
use crate::dataset::error::{DatasetError, Result};

/// Whether a cached entry's bytes still match its index record.
#[cfg(any(test, feature = "test-util"))]
fn entry_verifies(entry: &IndexEntry) -> bool {
    let Some(recorded) = entry.files.first() else {
        return false;
    };
    let Ok(actual) = file_sha256(&entry.local_path) else {
        return false;
    };
    if actual != recorded.sha256 {
        tracing::warn!(
            path = %entry.local_path.display(),
            "cached dataset download does not match its recorded sha256"
        );
        return false;
    }
    true
}

/// The materialized source for `reference`, with no network access.
///
/// An unpinned reference resolves to the most recently materialized version.
#[cfg(any(test, feature = "test-util"))]
pub fn cached_source(reference: &RemoteRef) -> Result<IndexEntry> {
    // An untrusted root is refused with its own diagnostic instead of reading
    // as an ordinary cache miss.
    verified_cache_root()?;
    let version = match reference.resolved_version() {
        Some(version) => Some(version.to_owned()),
        None => index::latest_indexed_version(reference),
    };
    let Some(version) = version else {
        return Err(offline_error(reference, "it has never been downloaded"));
    };
    let pinned = reference.with_version(version);
    match index::read_index(&pinned) {
        // Offline there is no re-download to fall back on, so the bytes are
        // verified against the index here rather than trusted on size alone.
        Some(entry) if entry.is_intact() && entry_verifies(&entry) => Ok(entry),
        Some(_) => Err(offline_error(
            reference,
            "its cached copy is missing, incomplete, or does not match its recorded sha256",
        )),
        None => Err(offline_error(reference, "it is not in the local cache")),
    }
}

#[cfg(any(test, feature = "test-util"))]
fn offline_error(reference: &RemoteRef, what: &str) -> DatasetError {
    DatasetError::Validation(format!(
        "Cannot use {}: offline mode is on and {what}. Run once with network access, or unset \
         AIPERF_DATASET_REMOTE_OFFLINE / HF_HUB_OFFLINE",
        reference.display()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_uncached_reference_fails_offline() {
        let reference = RemoteRef::new("https://offline.invalid/data.jsonl").unwrap();
        let error = cached_source(&reference).unwrap_err().to_string();
        assert!(error.contains("offline mode is on"), "{error}");
        assert!(error.contains("AIPERF_DATASET_REMOTE_OFFLINE"), "{error}");
    }
}
