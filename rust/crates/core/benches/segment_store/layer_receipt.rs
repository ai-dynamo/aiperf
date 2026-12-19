// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! One-shape-per-process receipt for the segment store's interning paths.
//!
//! `cargo bench -p aiperf-core --bench layer_receipt`
//!
//! Every row is one shape, selected by `RECEIPT_SHAPE` and sized by
//! `RECEIPT_NODES`, and every row runs in its own process so `VmHWM` is that
//! shape's peak and nothing else's. The bench prints exactly one JSON line:
//!
//! ```text
//! {"shape":"sealed","nodes":2000000,"nanoseconds":..,"ns_per_node":..,
//!  "allocations":..,"allocations_per_node":..,"allocated_bytes":..,
//!  "peak_rss_bytes":..,"digest":".."}
//! ```
//!
//! Shapes:
//!
//! | shape | measures |
//! |-------|----------|
//! | `sealed` | interning a pinned base, then a private layer over it |
//! | `import` | importing an existing token-native store through `import_node` |
//! | `token_intern` | the same token arrays through `intern_token_ids` |
//!
//! `digest` folds the census, every node's canonical content id and its exact
//! bytes, so a behaviour change cannot pass as a speedup. `import` and
//! `token_intern` build the same content, so their digests must agree.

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
use aiperf_core::segment_store::segment::SegmentStore;
use aiperf_core::segment_store::{LayeredSegmentBuilder, LayeredSegmentStore};

#[global_allocator]
static ALLOCATOR: ThreadLocalCountingAllocator = ThreadLocalCountingAllocator::new();

const ALPHABET: &[u8] = b"abcdefghijklmnopqrstuvwxyz0123456789";
/// Authoritative IDs per token-native row.
const ROW_IDS: u32 = 128;

/// Distinct deterministic ASCII text of exactly `length` bytes.
fn text(index: u64, length: usize) -> String {
    let head = format!("row{index:09}-");
    if length <= head.len() {
        return head[..length].to_string();
    }
    let mut out = String::with_capacity(length);
    out.push_str(&head);
    let mut state = index
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    while out.len() < length {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        out.push(ALPHABET[(state >> 33) as usize % ALPHABET.len()] as char);
    }
    out
}

/// One token-native row's authoritative IDs.
fn row_ids(index: u64) -> Vec<u32> {
    (0..ROW_IDS).map(|id| (index as u32) * 13 + id).collect()
}

/// Intern a pinned base of half the rows, then a private layer over it.
fn sealed(nodes: usize) -> LayeredSegmentStore {
    let base = nodes / 2;
    let mut builder = LayeredSegmentBuilder::new();
    for index in 0..base as u64 {
        builder
            .intern_text_str("user", &text(index, 64), 12)
            .expect("intern base row");
    }
    builder.seal_base().expect("seal the base");
    for index in base as u64..nodes as u64 {
        builder
            .intern_text_str("user", &text(index, 64), 12)
            .expect("intern private row");
    }
    builder.freeze().expect("freeze")
}

/// A frozen token-native source store of `nodes` distinct rows.
fn token_source(nodes: usize) -> LayeredSegmentStore {
    let mut builder = LayeredSegmentBuilder::new();
    for index in 0..nodes as u64 {
        builder
            .intern_token_ids(row_ids(index))
            .expect("intern token row");
    }
    builder.freeze().expect("freeze")
}

/// Import every node of `source` into a fresh writer.
fn import(source: &LayeredSegmentStore) -> LayeredSegmentStore {
    let mut target = LayeredSegmentBuilder::new();
    for handle in source.handles() {
        target.import_node(source, handle).expect("import node");
    }
    target.freeze().expect("freeze")
}

/// Intern the same token arrays the source store holds, without importing.
fn token_intern(nodes: usize) -> LayeredSegmentStore {
    let mut builder = LayeredSegmentBuilder::new();
    for index in 0..nodes as u64 {
        builder
            .intern_token_ids(row_ids(index))
            .expect("intern token row");
    }
    builder.freeze().expect("freeze")
}

/// Fold the census, every node's canonical content id and its exact bytes.
fn digest(store: &LayeredSegmentStore) -> String {
    let mut hash = blake3::Hasher::new();
    hash.update(store.census().expect("census").to_string().as_bytes());
    hash.update(&(store.len() as u64).to_le_bytes());
    for handle in store.handles() {
        hash.update(&store.canonical_id(handle).expect("canonical id").as_bytes()[..]);
        let node = store.required_node(handle).expect("node");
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
        if let Some(view) = node.bytes {
            let bytes = store.bytes(view).expect("bytes");
            hash.update(&(bytes.len() as u64).to_le_bytes());
            hash.update(bytes);
        }
    }
    hash.finalize().to_hex().to_string()
}

/// This process's peak resident set size in bytes, or 0 where unavailable.
fn peak_rss_bytes() -> u64 {
    #[cfg(target_os = "linux")]
    {
        let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
        for line in status.lines() {
            if let Some(kib) = line.strip_prefix("VmHWM:") {
                let kib: u64 = kib
                    .trim()
                    .trim_end_matches(" kB")
                    .trim()
                    .parse()
                    .unwrap_or(0);
                return kib * 1024;
            }
        }
        0
    }
    #[cfg(not(target_os = "linux"))]
    {
        0
    }
}

fn main() {
    let shape = std::env::var("RECEIPT_SHAPE").unwrap_or_else(|_| "sealed".into());
    let nodes: usize = std::env::var("RECEIPT_NODES")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(100_000);

    // The source a shape measures against is built outside the measured region,
    // so only the shape's own work is attributed to it.
    let source = match shape.as_str() {
        "import" => Some(token_source(nodes)),
        _ => None,
    };
    let expected = source.as_ref().map(digest).unwrap_or_default();

    let probe = AllocationProbe::start();
    let started = Instant::now();
    let store = match shape.as_str() {
        "sealed" => sealed(nodes),
        "import" => import(source.as_ref().expect("import builds a source")),
        "token_intern" => token_intern(nodes),
        other => panic!("unknown RECEIPT_SHAPE {other}"),
    };
    let elapsed = started.elapsed();
    let sample = probe.finish();
    let observed = digest(&store);
    let produced = store.len();
    drop(store);

    if !expected.is_empty() {
        assert_eq!(
            observed, expected,
            "{shape}: imported content differs from the source it came from"
        );
    }

    let nanoseconds = elapsed.as_nanos();
    println!(
        "{{\"shape\":\"{shape}\",\"nodes\":{produced},\"nanoseconds\":{nanoseconds},\
         \"ns_per_node\":{:.3},\"allocations\":{},\"allocations_per_node\":{:.3},\
         \"allocated_bytes\":{},\"peak_rss_bytes\":{},\"digest\":\"{observed}\"}}",
        nanoseconds as f64 / produced as f64,
        sample.allocation_count,
        sample.allocation_count as f64 / produced as f64,
        sample.allocated_bytes,
        peak_rss_bytes(),
    );
}
