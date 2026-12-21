// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Whole-load import receipt:
//! `cargo bench -p aiperf-core --bench import_load`.
//!
//! Measures the **whole** content import the recorded-trace / WEKA merge drives
//! through [`StoreRelocation::import_all`]: a deterministic source store is
//! built once outside the measured region, and each measured iteration imports
//! every source node into a fresh target and freezes it. Nothing inside the
//! import is skipped, so a saving in one call site cannot be offset by a
//! regression in another without showing up here.
//!
//! The fixture is token-native: every row is a `TokenIds` node, so the measured
//! region exercises the token-array validation the import path performs on each
//! one, alongside message and raw nodes for the other import shapes.
//!
//! Primary instrument: allocation count and allocated bytes from the shared
//! counting global allocator. Those are deterministic integers, so a
//! before/after comparison is airtight. Wall-clock nanoseconds are reported per
//! iteration as a secondary signal; callers interleave repeated runs of the two
//! binaries and compare medians.
//!
//! A BLAKE3 checksum folds the census and every node's metadata and bytes, so a
//! behaviour change cannot pass as a speedup.
//!
//! Prints one JSON line per measured iteration, then one summary line:
//!
//! ```text
//! {"iteration":0,"allocation_count":..,"allocated_bytes":..,"nanoseconds":..,"checksum":".."}
//! {"summary":true,"iterations":N,"median_nanoseconds":..,"allocation_count":..,
//!  "allocated_bytes":..,"checksum":".."}
//! ```

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test/bench/example code"
)]

use std::time::Instant;

use aiperf_core::host_probe::allocation_probe::AllocationProbe;
use aiperf_core::host_probe::test_util::ThreadLocalCountingAllocator;
use aiperf_core::model::exchange::endpoint::Handle;
use aiperf_core::segment_store::segment::{ContentMetadata, SegmentStore};
use aiperf_core::segment_store::{LayeredSegmentBuilder, LayeredSegmentStore, StoreRelocation};

#[global_allocator]
static ALLOCATOR: ThreadLocalCountingAllocator = ThreadLocalCountingAllocator::new();

/// Token-native rows in the source store.
const TOKEN_NODES: usize = 2_000;
/// Authoritative token IDs per token-native row.
const TOKENS_PER_NODE: usize = 256;

/// Build the source store once, outside every measured region.
///
/// Every token-native wire is derived from its IDs by the local interning path,
/// which is exactly the shape a token-native dataset stages before a merge
/// imports it.
fn source() -> LayeredSegmentStore {
    let mut builder = LayeredSegmentBuilder::new();
    for node in 0..TOKEN_NODES {
        let ids: Vec<u32> = (0..TOKENS_PER_NODE)
            .map(|index| {
                (node as u32)
                    .wrapping_mul(1_000_003)
                    .wrapping_add(index as u32)
            })
            .collect();
        builder.intern_token_ids(&ids).expect("intern token ids");
        builder
            .intern_message(
                "user",
                format!("{{\"role\":\"user\",\"content\":\"row {node}\"}}").as_bytes(),
                [node as u32, 7],
            )
            .expect("intern message");
        builder
            .intern_raw(format!("{{\"seed\":{node},\"temperature\":0.7}}").as_bytes())
            .expect("intern raw");
    }
    builder.freeze().expect("freeze source")
}

/// Import every source node into a fresh target and freeze it.
fn import(source: &LayeredSegmentStore) -> LayeredSegmentStore {
    let mut target = LayeredSegmentBuilder::new();
    let mut relocation = StoreRelocation::new();
    relocation.import_all(source, &mut target).expect("import");
    target.freeze().expect("freeze target")
}

/// Fold the census and every node's metadata and bytes into one digest.
fn checksum(store: &LayeredSegmentStore) -> String {
    let mut hash = blake3::Hasher::new();
    hash.update(store.census().expect("census").to_string().as_bytes());
    hash.update(&(store.len() as u64).to_le_bytes());
    for handle in store.handles() {
        fold_node(&mut hash, store, handle);
    }
    hash.finalize().to_hex().to_string()
}

fn fold_node(hash: &mut blake3::Hasher, store: &LayeredSegmentStore, handle: Handle) {
    let node = store.required_node(handle).expect("node");
    hash.update(&handle.layer().to_le_bytes());
    hash.update(&handle.local().to_le_bytes());
    hash.update(node.kind_name().as_bytes());
    if let Some(role) = node.role() {
        hash.update(role.as_bytes());
    }
    if let Some(ids) = node.token_ids() {
        hash.update(&(ids.len() as u64).to_le_bytes());
        for id in ids {
            hash.update(&id.to_le_bytes());
        }
    }
    if let ContentMetadata::TraceHashIds {
        hash_ids,
        block_size,
    } = node.metadata
    {
        hash.update(&(block_size as u64).to_le_bytes());
        for id in hash_ids {
            hash.update(&id.to_le_bytes());
        }
    }
    if let Some(view) = node.bytes {
        let bytes = store.bytes(view).expect("bytes");
        hash.update(&(bytes.len() as u64).to_le_bytes());
        hash.update(bytes);
    }
}

fn median(mut values: Vec<u128>) -> u128 {
    values.sort_unstable();
    let middle = values.len() / 2;
    if values.len().is_multiple_of(2) {
        (values[middle - 1] + values[middle]) / 2
    } else {
        values[middle]
    }
}

fn main() {
    let iterations: usize = std::env::var("IMPORT_LOAD_ITERATIONS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(7);

    let source = source();
    // Warm up outside the measured region so first-touch page faults and lazy
    // initialisation are not attributed to an iteration.
    let warm = import(&source);
    let expected = checksum(&warm);
    drop(warm);

    let mut times = Vec::with_capacity(iterations);
    let mut allocation_count = 0_u64;
    let mut allocated_bytes = 0_u64;
    let mut observed = String::new();
    for iteration in 0..iterations {
        let probe = AllocationProbe::start();
        let started = Instant::now();
        let target = import(&source);
        let elapsed = started.elapsed();
        let sample = probe.finish();
        let digest = checksum(&target);
        drop(target);
        assert_eq!(digest, expected, "checksum changed between iterations");
        observed = digest;
        allocation_count = sample.allocation_count;
        allocated_bytes = sample.allocated_bytes;
        times.push(elapsed.as_nanos());
        println!(
            "{{\"iteration\":{iteration},\"allocation_count\":{},\"allocated_bytes\":{},\"nanoseconds\":{},\"checksum\":\"{observed}\"}}",
            sample.allocation_count,
            sample.allocated_bytes,
            elapsed.as_nanos()
        );
    }
    println!(
        "{{\"summary\":true,\"iterations\":{iterations},\"source_nodes\":{},\"token_nodes\":{TOKEN_NODES},\"tokens_per_node\":{TOKENS_PER_NODE},\"median_nanoseconds\":{},\"allocation_count\":{allocation_count},\"allocated_bytes\":{allocated_bytes},\"checksum\":\"{observed}\"}}",
        source.len(),
        median(times)
    );
}
