// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Retained capacity includes interning/program indexes and deduplicated backing.

use aiperf_core::host_probe::memory_footprint::MemoryBasis;
use aiperf_core::host_probe::memory_footprint::MemoryFootprintSource;
use aiperf_core::host_probe::memory_footprint::MemoryTracker;
use aiperf_core::segment_store::LayeredSegmentBuilder;
use aiperf_core::segment_store::program::{ByteView, Hole, ProgramBuilder, PromptItem, SpliceKey};
use aiperf_core::segment_store::segment::SegmentStore;
use bytes::Bytes;

#[test]
fn builder_and_shared_snapshots_count_each_layer_once() {
    let mut builder = LayeredSegmentBuilder::new();
    builder.intern_raw(Bytes::from(vec![b'1'; 1024])).unwrap();
    // The unpublished writer has real retained state: exact-dedup candidates
    // and the open packing chunk's requested capacity.
    let mut tracker = MemoryTracker::default();
    builder.record_memory(&mut tracker);
    let mutable = tracker.finish();
    assert!(mutable.untracked_owners.is_empty());
    assert!(
        mutable
            .components
            .iter()
            .any(|row| row.name == "segments.builder.candidates"
                && row.elements == 1
                && row.basis == MemoryBasis::TableCapacityLowerBound)
    );
    assert!(
        mutable
            .components
            .iter()
            .any(|row| row.name == "segments.open_chunk" && row.accounted_bytes >= 1024)
    );
    // Once sealed, the shared layer owner and its chunk backing are counted
    // once across the builder and every shallow snapshot.
    let snapshot = builder.freeze_and_snapshot().unwrap();
    let mut tracker = MemoryTracker::default();
    tracker.inline_value("builder", &builder);
    builder.record_memory(&mut tracker);
    tracker.inline_value("snapshot", snapshot.as_ref());
    snapshot.record_store_memory(&mut tracker);
    let report = tracker.finish();
    assert!(report.untracked_owners.is_empty());
    assert!(report.accounted_bytes.unwrap() >= 1024);
    let payload = report
        .components
        .iter()
        .find(|row| row.name == "segments.chunk.bytes")
        .unwrap();
    assert_eq!(payload.accounted_bytes, 1024);
    assert_eq!(report.shared_objects, 1);
    for name in [
        "segments.nodes",
        "segments.chunks",
        "segments.layer.index",
        "segments.layers",
    ] {
        assert!(
            report
                .components
                .iter()
                .any(|row| row.name == name && row.elements > 0),
            "{name}"
        );
    }
}

#[test]
fn arena_accounts_nodes_items_hash_cons_buckets_collisions_holes_and_splice_trie() {
    let mut builder = LayeredSegmentBuilder::new();
    let handle = builder
        .intern_raw(Bytes::from_static(br#"{"id":"x"}"#))
        .unwrap();
    let wire = ByteView::new(&builder, handle).unwrap();
    let mut arena = ProgramBuilder::new();
    arena
        .node(
            None,
            &[PromptItem::Patched {
                wire,
                holes: vec![Hole {
                    range: 6..7,
                    value: 0,
                }]
                .into_boxed_slice(),
                from: SpliceKey(7),
            }],
            0,
            0,
            &builder,
        )
        .unwrap();
    let report = arena.memory_footprint();
    assert!(report.untracked_owners.is_empty());
    for name in [
        "program.nodes",
        "program.items",
        "program.hash_cons",
        "program.hash_cons.collisions",
        "program.patched.holes",
        "program.splice_trie.nodes",
    ] {
        let row = report
            .components
            .iter()
            .find(|row| row.name == name)
            .unwrap();
        assert!(row.elements > 0, "{name}");
        assert!(row.capacity >= row.elements, "{name}");
        assert!(row.accounted_bytes >= row.live_bytes, "{name}");
    }
    let frozen = arena.finish().memory_footprint();
    assert!(
        frozen
            .components
            .iter()
            .all(|row| !row.name.starts_with("program.hash_cons"))
    );
    assert!(frozen.accounted_bytes.unwrap() < report.accounted_bytes.unwrap());
}
