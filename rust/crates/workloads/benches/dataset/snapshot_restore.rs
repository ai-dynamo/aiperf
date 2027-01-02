// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! One-shape-per-process receipt for the prepared-dataset snapshot load.
//!
//! `cargo bench -p aiperf-workloads --bench dataset_snapshot_restore`
//!
//! The measured region is the product load path — decode the sealed snapshot
//! and restore the dataset from it — for a dataset of `RECEIPT_NODES` content
//! nodes. `RECEIPT_PHASE` splits it in two processes: `capture` builds and
//! encodes the snapshot and writes it to `RECEIPT_ARCHIVE`, and `load` (the
//! default) reads that file and measures only the load. Splitting them is what
//! makes `VmHWM` the load's peak: a process that also built the dataset would
//! report the build's high-water mark instead.
//!
//! The `load` phase prints exactly one JSON line:
//!
//! ```text
//! {"shape":"restore","nodes":..,"archive_bytes":..,"nanoseconds":..,
//!  "ns_per_node":..,"allocations":..,"allocated_bytes":..,
//!  "peak_rss_bytes":..,"peak_rss_ratio":..,"digest":".."}
//! ```
//!
//! `peak_rss_ratio` is peak RSS over archive size: the archive, the snapshot's
//! own copy of it, and one decoded payload are unavoidable, and a second
//! decoded payload is not.
//! `digest` folds the restored dataset's shape and every node's canonical
//! content id and exact bytes, so a load that returns different content cannot
//! pass as a speedup.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test/bench/example code"
)]

use std::sync::Arc;
use std::time::Instant;

use aiperf_core::host_probe::allocation_probe::AllocationProbe;
use aiperf_core::host_probe::test_util::ThreadLocalCountingAllocator;
use aiperf_core::segment_store::LayeredSegmentBuilder;
use aiperf_core::segment_store::program::ProgramArena;
use aiperf_workloads::dataset::model::{Conversation, ConversationContextMode, Turn};
use aiperf_workloads::dataset::runtime_dataset::DatasetOrigin;
use aiperf_workloads::dataset::{Dataset, PreparedDatasetSnapshot};

#[global_allocator]
static ALLOCATOR: ThreadLocalCountingAllocator = ThreadLocalCountingAllocator::new();

const ALPHABET: &[u8] = b"abcdefghijklmnopqrstuvwxyz0123456789";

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

/// A dataset of `nodes` single-body turns, each naming its own content node.
fn dataset(nodes: usize) -> Dataset {
    let mut store = LayeredSegmentBuilder::new();
    let mut conversation = Conversation::new("root");
    for index in 0..nodes as u64 {
        let body = store
            .intern_raw(text(index, 64).as_bytes())
            .expect("intern row");
        conversation.turns.push(Turn {
            body: smallvec::smallvec![body],
            timestamp_ms: Some(index as f64),
            delay_ms: Some(1.0),
            ..Turn::default()
        });
    }
    let segments = Arc::new(store.freeze().expect("freeze"));
    Dataset::new_with_origin(
        vec![conversation],
        segments,
        Arc::new(ProgramArena::default()),
        "sampling",
        ConversationContextMode::DeltasWithoutResponses,
        DatasetOrigin::General,
    )
    .expect("build the dataset")
}

/// Fold the dataset's shape and every node's canonical content id and bytes.
fn digest(dataset: &Dataset) -> String {
    let mut hash = blake3::Hasher::new();
    hash.update(&(dataset.conversations().len() as u64).to_le_bytes());
    let turns: usize = dataset
        .conversations()
        .iter()
        .map(|conversation| conversation.turns.len())
        .sum();
    hash.update(&(turns as u64).to_le_bytes());
    let store = dataset.segments();
    hash.update(&(store.len() as u64).to_le_bytes());
    for handle in store.handles() {
        hash.update(&store.canonical_id(handle).expect("canonical id").as_bytes()[..]);
        let node = store.required_node(handle).expect("node");
        hash.update(node.kind_name().as_bytes());
        if let Some(role) = node.role() {
            hash.update(role.as_bytes());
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
    let nodes: usize = std::env::var("RECEIPT_NODES")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(100_000);
    let phase = std::env::var("RECEIPT_PHASE").unwrap_or_else(|_| "load".into());
    let archive = std::env::var("RECEIPT_ARCHIVE")
        .unwrap_or_else(|_| format!("/tmp/segstore-receipt-{nodes}.snapshot"));

    if phase == "capture" {
        let captured = dataset(nodes);
        let expected = digest(&captured);
        let bytes = PreparedDatasetSnapshot::from_dataset(&captured)
            .expect("capture the snapshot")
            .encode()
            .expect("encode the snapshot");
        std::fs::write(&archive, &bytes).expect("write the archive");
        println!(
            "{{\"shape\":\"capture\",\"nodes\":{},\"archive_bytes\":{},\"digest\":\"{expected}\"}}",
            captured.segments().len(),
            bytes.len(),
        );
        return;
    }

    let bytes = std::fs::read(&archive).expect("read the archive the capture phase wrote");
    let archive_bytes = bytes.len() as u64;

    let probe = AllocationProbe::start();
    let started = Instant::now();
    let restored = PreparedDatasetSnapshot::decode_and_restore(&bytes).expect("restore");
    let elapsed = started.elapsed();
    let sample = probe.finish();
    let observed = digest(&restored);
    let produced = restored.segments().len();
    drop(restored);
    drop(bytes);

    // The capture phase prints the digest of what it sealed; passing it back
    // proves this load returned exactly that content.
    if let Ok(expected) = std::env::var("RECEIPT_EXPECTED_DIGEST") {
        assert_eq!(observed, expected, "restore returned different content");
    }

    let nanoseconds = elapsed.as_nanos();
    let peak = peak_rss_bytes();
    println!(
        "{{\"shape\":\"restore\",\"nodes\":{produced},\"archive_bytes\":{archive_bytes},\
         \"nanoseconds\":{nanoseconds},\"ns_per_node\":{:.3},\"allocations\":{},\
         \"allocated_bytes\":{},\"peak_rss_bytes\":{peak},\"peak_rss_ratio\":{:.3},\
         \"digest\":\"{observed}\"}}",
        nanoseconds as f64 / produced as f64,
        sample.allocation_count,
        sample.allocated_bytes,
        peak as f64 / archive_bytes as f64,
    );
}
