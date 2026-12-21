// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Resident inventory includes metadata clones and indexes, not only payloads.

use aiperf_core::host_probe::memory_footprint::MemoryFootprintSource;
use aiperf_core::segment_store::LayeredSegmentBuilder;
use aiperf_workloads::dataset::{
    Dataset,
    model::{Conversation, ConversationContextMode, Turn},
};
use bytes::Bytes;
use std::sync::Arc;

#[test]
fn dataset_counts_index_metadata_store_and_lowered_selection_owners() {
    let mut builder = LayeredSegmentBuilder::new();
    let handle = builder
        .intern_raw(Bytes::from_static(br#"[{"role":"user","content":"hi"}]"#))
        .unwrap();
    let mut conversation = Conversation::new("session");
    conversation.turns.push(Turn {
        role: Some("custom-Δ".into()),
        raw_messages: Some(handle),
        ..Turn::default()
    });
    let dataset = Dataset::new(
        vec![conversation],
        Arc::new(builder.freeze().unwrap()),
        Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
        "sequential",
        ConversationContextMode::DeltasWithResponses,
    )
    .unwrap();
    let report = dataset.memory_footprint();
    assert!(report.untracked_owners.is_empty());
    assert!(!report.overflowed);
    for name in [
        "dataset.session_index",
        "dataset.conversations",
        "dataset.metadata.conversations",
        "dataset.conversation.turns",
        "dataset.turn.role",
        "dataset.context_roots",
        "dataset.context_roots.starts",
        "dataset.context_roots.compiled_lineages",
        "dataset.context_selection.conversations",
        "dataset.context_selection.entries",
        "dataset.context_selection.token_prefix",
        "dataset.context_selection.missing_tokens",
    ] {
        assert!(
            report
                .components
                .iter()
                .any(|row| row.name == name && row.elements > 0),
            "{name}"
        );
    }
    assert!(report.components.iter().all(|row| {
        !row.name.starts_with("dataset.body_plan") && !row.name.starts_with("dataset.warmup_plans")
    }));
    assert!(
        report
            .components
            .iter()
            .all(|row| !row.name.starts_with("dataset.image_counts"))
    );
    let mut shared = aiperf_core::host_probe::memory_footprint::MemoryTracker::default();
    dataset.record_memory(&mut shared);
    dataset.clone().record_memory(&mut shared);
    let shared = shared.finish();
    for name in [
        "dataset.context_roots",
        "dataset.context_roots.starts",
        "dataset.context_roots.compiled_lineages",
    ] {
        let once = report
            .components
            .iter()
            .find(|row| row.name == name)
            .unwrap();
        let twice = shared
            .components
            .iter()
            .find(|row| row.name == name)
            .unwrap();
        assert_eq!(twice.elements, once.elements, "{name}");
        assert_eq!(twice.accounted_bytes, once.accounted_bytes, "{name}");
    }
    let entries = report
        .components
        .iter()
        .find(|row| row.name == "dataset.context_selection.entries")
        .unwrap();
    assert_eq!(entries.elements, 1);
    assert!(entries.capacity >= entries.elements);
    // Selection vectors are inline `SmallVec` storage: the row requests no heap
    // capacity of its own, so its live slots are accounted by the owning
    // `ConversationSelection` layout rather than by this row.
    assert_eq!(entries.accounted_bytes, 0);
    let prefix = report
        .components
        .iter()
        .find(|row| row.name == "dataset.context_selection.token_prefix")
        .unwrap();
    assert_eq!(prefix.elements, 2);
    assert_eq!(prefix.element_bytes, 16);
    assert_eq!(prefix.live_bytes, 32);
    assert!(prefix.capacity >= prefix.elements);
    let missing = report
        .components
        .iter()
        .find(|row| row.name == "dataset.context_selection.missing_tokens")
        .unwrap();
    assert_eq!(
        missing.elements, 1,
        "missing authored counts stay represented, not zero-filled evidence"
    );
    let selection_owner = report
        .components
        .iter()
        .find(|row| row.name == "dataset.context_selection.conversations")
        .unwrap();
    assert!(
        selection_owner.accounted_bytes
            >= entries.live_bytes + prefix.live_bytes + missing.live_bytes,
        "inline selection slots are accounted by their owning layout"
    );
    assert!(report.accounted_bytes.unwrap() > 32);
    let role = report
        .components
        .iter()
        .find(|row| row.name == "dataset.turn.role")
        .unwrap();
    assert!(role.live_bytes >= "custom-Δ".len() as u64);
    let store_report = {
        let mut tracker = aiperf_core::host_probe::memory_footprint::MemoryTracker::default();
        dataset.segments().record_store_memory(&mut tracker);
        tracker.finish()
    };
    for component in store_report
        .components
        .iter()
        .filter(|row| row.elements > 0)
    {
        assert!(
            report
                .components
                .iter()
                .any(|row| row.name == component.name
                    && row.accounted_bytes >= component.accounted_bytes),
            "store component {} is included",
            component.name
        );
    }
}
