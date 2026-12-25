// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Reference cache-hit probe for same-process interleaved A/B against
//! `HttpDatasetFetcher::fetch`. Both legs must return the same bytes
//! before measurements begin.

use std::path::Path;
use std::path::PathBuf;

use bytes::Bytes;
use sha2::Digest;
use sha2::Sha256;
use tracing::{debug, warn};

/// Schema version of the cache-entry sidecar.
const CACHE_ENTRY_VERSION: u32 = 1;

/// Sidecar recording what a cache entry's bytes are.
#[derive(Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct CacheEntry {
    version: u32,
    sha256: String,
    size_bytes: u64,
}

/// Reference verified-cache reader.
pub fn read_verified_cache(cache_path: &Path) -> Option<Bytes> {
    let sidecar = sidecar_path(cache_path);
    let raw_sidecar = match std::fs::read(&sidecar) {
        Ok(raw) => raw,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            if cache_path.exists() {
                warn!(
                    path = %cache_path.display(),
                    sidecar = %sidecar.display(),
                    "dataset cache entry has bytes but no checksummed sidecar; ignoring it and \
                     downloading again. Delete the stale bytes, or re-seed the entry through the \
                     fetcher, to reuse it offline"
                );
            } else {
                tracing::trace!(
                    path = %sidecar.display(),
                    "dataset cache entry has no sidecar; treating it as a miss"
                );
            }
            return None;
        }
        Err(error) => {
            debug!(
                path = %sidecar.display(),
                %error,
                "dataset cache entry has no readable sidecar; treating it as a miss"
            );
            return None;
        }
    };
    let entry: CacheEntry = match serde_json::from_slice(&raw_sidecar) {
        Ok(entry) => entry,
        Err(error) => {
            debug!(
                path = %sidecar.display(),
                %error,
                "dataset cache sidecar is unreadable; treating it as a miss"
            );
            return None;
        }
    };
    if entry.version != CACHE_ENTRY_VERSION {
        debug!(
            path = %sidecar.display(),
            found = entry.version,
            supported = CACHE_ENTRY_VERSION,
            "dataset cache sidecar uses another schema version; treating it as a miss"
        );
        return None;
    }
    let bytes = match std::fs::read(cache_path) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            tracing::trace!(
                path = %cache_path.display(),
                "dataset cache entry bytes are missing; treating it as a miss"
            );
            return None;
        }
        Err(error) => {
            debug!(
                path = %cache_path.display(),
                %error,
                "dataset cache entry bytes are unreadable; treating it as a miss"
            );
            return None;
        }
    };
    if entry.size_bytes != bytes.len() as u64 {
        warn!(
            path = %cache_path.display(),
            recorded = entry.size_bytes,
            found = bytes.len(),
            "cached dataset download is truncated; downloading it again"
        );
        return None;
    }
    if entry.sha256 != sha256_hex(&bytes) {
        warn!(
            path = %cache_path.display(),
            "cached dataset download does not match its recorded sha256; downloading it again"
        );
        return None;
    }
    Some(Bytes::from(bytes))
}

/// The sidecar path of the entry at `cache_path` (same directory, `.json`).
fn sidecar_path(cache_path: &Path) -> PathBuf {
    cache_path.with_extension("json")
}

/// Reference digest formatting: one `format!` allocation per byte.
fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}
