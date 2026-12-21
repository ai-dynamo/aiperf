// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Exact-selector snapshot policy; the source owner supplies protected byte storage.

use crate::source::hub::{HubClient, transport::HubTransport};
use crate::source::registry::{GitRefResolver, RegistryError, ResolvedDataset};
use sha2::{Digest, Sha256};

/// Protected metadata storage, independent of filesystem or source acquisition.
pub trait SnapshotStore {
    /// Reads the exact authority/selector key; unsafe reads must not become misses.
    fn read(&self, key: &str) -> Result<Option<Vec<u8>>, RegistryError>;
    /// Atomically publishes validated bytes for this exact key.
    fn write(&self, key: &str, bytes: &[u8]) -> Result<(), RegistryError>;
    /// Human-readable cache location for diagnostics; `None` when the store has no
    /// filesystem location to name (an in-memory store, for example).
    fn describe_location(&self) -> Option<String> {
        None
    }
}

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Snapshot {
    selector: String,
    legacy_service: String,
    package_service: String,
    dataset: ResolvedDataset,
}

/// Online requests refresh mutable references; offline requests validate the last
/// exact-selector snapshot and never consult Hub or Git. An online failure is not
/// permission to substitute stale metadata silently.
pub fn resolve_cached<T: HubTransport>(
    hub: &HubClient<T>,
    reference: &str,
    refs: &mut impl GitRefResolver,
    store: &impl SnapshotStore,
    offline: bool,
) -> Result<ResolvedDataset, RegistryError> {
    let legacy_service = hub.legacy_service().as_str();
    let package_service = hub.package_service().as_str();
    let key = format!(
        "{:x}",
        Sha256::digest(
            format!("aiperf:harbor-snapshot-v1\0{legacy_service}\0{package_service}\0{reference}")
                .as_bytes()
        )
    );
    if offline {
        let bytes = store
            .read(&key)?
            .ok_or_else(|| RegistryError::OfflineSnapshotMissing {
                selector: reference.to_owned(),
                location: store.describe_location(),
            })?;
        let snapshot: Snapshot = serde_json::from_slice(&bytes)
            .map_err(|_| RegistryError::Source("invalid cached Harbor metadata"))?;
        if snapshot.selector != reference
            || snapshot.legacy_service != legacy_service
            || snapshot.package_service != package_service
        {
            return Err(RegistryError::Source(
                "cached Harbor metadata authority/selector mismatch",
            ));
        }
        snapshot.dataset.release.to_json_bytes()?;
        return Ok(snapshot.dataset);
    }
    let dataset = crate::source::registry::resolve(hub, reference, refs)?;
    dataset.release.to_json_bytes()?;
    let snapshot = Snapshot {
        selector: reference.to_owned(),
        legacy_service: legacy_service.to_owned(),
        package_service: package_service.to_owned(),
        dataset,
    };
    let bytes = serde_json::to_vec(&snapshot)
        .map_err(|_| RegistryError::Source("Harbor snapshot encoding failed"))?;
    store.write(&key, &bytes)?;
    Ok(snapshot.dataset)
}
