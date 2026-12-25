// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Whole-load segment-interning receipt:
//! `cargo bench -p aiperf-core --bench intern_load`.
//!
//! This measures the **whole** interning load a dataset loader drives, not one
//! sub-stage: a deterministic fixture of chat turns, media URLs, opaque extra
//! bodies and token-native rows is interned through the public
//! [`LayeredSegmentBuilder`] entry points, published in streaming windows with
//! `new_layer`, and finally frozen. Nothing inside the measured region is
//! skipped, so a saving in one call site cannot be offset by a regression in
//! another without showing up here.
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
use aiperf_core::segment_store::segment::{ContentMetadata, MediaKind, SegmentStore};
use aiperf_core::segment_store::{LayeredSegmentBuilder, LayeredSegmentStore};
use bytes::Bytes;

#[global_allocator]
static ALLOCATOR: ThreadLocalCountingAllocator = ThreadLocalCountingAllocator::new();

/// One authored record, built once outside the measured region.
enum Record {
    /// A chat message: role, exact wire bytes, authoritative token IDs.
    Message {
        role: &'static str,
        wire: Bytes,
        tokens: Vec<u32>,
    },
    /// A text field with its retained authoritative count.
    Text {
        role: &'static str,
        text: Bytes,
        token_count: u32,
    },
    /// A media URL.
    Media { kind: MediaKind, wire: Bytes },
    /// An opaque per-request body.
    Raw(Bytes),
    /// A token-native row whose JSON wire is derived from the IDs.
    TokenIds(Vec<u32>),
}

/// Deterministic fixture: `turns` conversation turns, each a user message, an
/// assistant message, a media URL and an extra body, plus one token-native row.
fn fixture(turns: usize) -> Vec<Record> {
    let mut records = Vec::with_capacity(turns * 5 + 1);
    records.push(Record::Message {
        role: "system",
        wire: Bytes::from_static(
            br#"{"role":"system","content":"You are a helpful assistant. Answer concisely and cite sources."}"#,
        ),
        tokens: (0..24).map(|index| 1000 + index).collect(),
    });
    // A small deterministic LCG keeps the fixture reproducible without a
    // dependency, and the varying lengths keep the packing path realistic.
    let mut state = 0x2545_F491_4F6C_DD1D_u64;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) as u32
    };
    for turn in 0..turns {
        let user_len = 40 + (next() % 160) as usize;
        let assistant_len = 80 + (next() % 320) as usize;
        let mut user_wire = Vec::with_capacity(user_len + 32);
        user_wire.extend_from_slice(br#"{"role":"user","content":""#);
        for index in 0..user_len {
            user_wire.push(b'a' + ((turn + index) % 26) as u8);
        }
        user_wire.extend_from_slice(b"\"}");
        let mut assistant_wire = Vec::with_capacity(assistant_len + 40);
        assistant_wire.extend_from_slice(br#"{"role":"assistant","content":""#);
        for index in 0..assistant_len {
            assistant_wire.push(b'A' + ((turn + index) % 26) as u8);
        }
        assistant_wire.extend_from_slice(b"\"}");
        let user_tokens: Vec<u32> = (0..(user_len as u32 / 4 + 1))
            .map(|index| (turn as u32) * 7 + index + 3)
            .collect();
        let assistant_tokens: Vec<u32> = (0..(assistant_len as u32 / 4 + 1))
            .map(|index| (turn as u32) * 11 + index + 3)
            .collect();
        records.push(Record::Message {
            role: "user",
            wire: Bytes::from(user_wire),
            tokens: user_tokens,
        });
        records.push(Record::Message {
            role: "assistant",
            wire: Bytes::from(assistant_wire),
            tokens: assistant_tokens,
        });
        records.push(Record::Text {
            role: "user",
            text: Bytes::from(format!(
                "Conversation {turn} context: the user is asking about topic {}.",
                turn % 97
            )),
            token_count: 12,
        });
        records.push(Record::Media {
            kind: MediaKind::Image,
            wire: Bytes::from(format!(
                "https://example.invalid/images/{turn:06}/render.png"
            )),
        });
        records.push(Record::Raw(Bytes::from(format!(
            r#"{{"seed":{turn},"temperature":0.7,"top_p":0.95}}"#
        ))));
        records.push(Record::TokenIds(
            (0..256).map(|index| (turn as u32) * 13 + index).collect(),
        ));
    }
    records
}

/// Intern every record, publishing a streaming window every `window` records.
///
/// `window == 0` is the default single-pass load (`LoadConfig::window_size` is
/// `None`), which keeps every node in one layer until the terminal freeze.
fn load(records: &[Record], window: usize) -> LayeredSegmentStore {
    let mut builder = LayeredSegmentBuilder::new();
    let mut published = 0_usize;
    for record in records {
        match record {
            Record::Message { role, wire, tokens } => {
                builder
                    .intern_message(role, wire, tokens)
                    .expect("intern message");
            }
            Record::Text {
                role,
                text,
                token_count,
            } => {
                builder
                    .intern_text(role, text, *token_count)
                    .expect("intern text");
            }
            Record::Media { kind, wire } => {
                builder.intern_media(*kind, wire).expect("intern media");
            }
            Record::Raw(wire) => {
                builder.intern_raw(wire).expect("intern raw");
            }
            Record::TokenIds(ids) => {
                builder.intern_token_ids(ids).expect("intern token ids");
            }
        }
        published += 1;
        if published.is_multiple_of(window) {
            builder.new_layer().expect("publish window");
        }
    }
    builder.freeze().expect("freeze")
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
    let iterations: usize = std::env::var("INTERN_LOAD_ITERATIONS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(7);
    let turns: usize = std::env::var("INTERN_LOAD_TURNS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(4_000);
    // 0 is the default single-pass load; a positive value publishes streaming
    // windows of that many records, as a windowed loader does.
    let window: usize = std::env::var("INTERN_LOAD_WINDOW")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(0);

    let records = fixture(turns);
    // Warm up outside the measured region so first-touch page faults and lazy
    // initialisation are not attributed to an iteration.
    let warm = load(&records, window);
    let expected = checksum(&warm);
    drop(warm);

    let mut times = Vec::with_capacity(iterations);
    let mut allocation_count = 0_u64;
    let mut allocated_bytes = 0_u64;
    let mut observed = String::new();
    for iteration in 0..iterations {
        let probe = AllocationProbe::start();
        let started = Instant::now();
        let store = load(&records, window);
        let elapsed = started.elapsed();
        let sample = probe.finish();
        let digest = checksum(&store);
        drop(store);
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
        "{{\"summary\":true,\"iterations\":{iterations},\"records\":{},\"window\":{window},\"median_nanoseconds\":{},\"allocation_count\":{allocation_count},\"allocated_bytes\":{allocated_bytes},\"checksum\":\"{observed}\"}}",
        records.len(),
        median(times)
    );
}
