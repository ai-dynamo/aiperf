// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Exact exporter observables and measurement-interval ownership.

use serde_json::json;
use std::collections::BTreeMap;

/// One entry in the calibration's byte-exact artifact-tree observable.
pub(super) struct ArtifactTreeEntry<'a> {
    pub(super) path: &'a str,
    pub(super) kind: &'a str,
    pub(super) length: u64,
    pub(super) blake3: &'a str,
}

/// Serialize the fixed JCS key order with its required trailing newline.
pub(super) fn artifact_tree_observable_bytes(entry: ArtifactTreeEntry<'_>) -> Vec<u8> {
    // These fixed ASCII schema keys have the same ordering under UTF-8,
    // UTF-16, and Rust's `Ord`, so the map supplies JCS key order without
    // coupling the observable to Rust struct declaration order.
    let fields = BTreeMap::from([
        ("blake3", json!(entry.blake3)),
        ("kind", json!(entry.kind)),
        ("length", json!(entry.length)),
        ("path", json!(entry.path)),
    ]);
    let mut bytes = serde_json::to_vec(&[fields])
        .expect("serialize canonical exporter artifact-tree observable");
    bytes.push(b'\n');
    bytes
}

/// Finish the injected timing and allocation interval before observing exported artifacts.
pub(super) fn measure_exporter_interval<T, M>(
    exporter: impl FnOnce(),
    post_export: impl FnOnce() -> T,
    begin: impl FnOnce() -> M,
    end: impl FnOnce(M) -> u64,
) -> (
    u64,
    aiperf_core::host_probe::allocation_probe::AllocationSample,
    T,
) {
    let allocation_probe = aiperf_core::host_probe::allocation_probe::AllocationProbe::start();
    let start = begin();
    exporter();
    let elapsed = end(start);
    let sample = allocation_probe.finish();
    let post_export = post_export();
    (elapsed, sample, post_export)
}
