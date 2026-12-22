// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Cursor setup work is independent of unrelated corpus programs.

use super::*;
use crate::segment_store::LayeredSegmentBuilder;

struct NoSplices;

impl SpliceSource for NoSplices {
    fn wires(&self, _: SpliceKey) -> &[Bytes] {
        &[]
    }

    fn counts(&self, _: SpliceKey) -> PromptCounts {
        PromptCounts::default()
    }

    fn hole_values(&self, _: SpliceKey) -> &[Bytes] {
        &[]
    }
}

struct CollectedBody<'a> {
    store: &'a dyn SegmentStore,
    bytes: Vec<u8>,
    messages: usize,
}

impl BodySink for CollectedBody<'_> {
    fn message(&mut self) {
        self.messages += 1;
    }

    fn view(&mut self, view: ByteView) {
        self.bytes
            .extend_from_slice(view.bytes(self.store).unwrap());
    }

    fn owned(&mut self, bytes: &Bytes) {
        self.bytes.extend_from_slice(bytes);
    }

    fn inline(&mut self, bytes: &[u8]) {
        self.bytes.extend_from_slice(bytes);
    }
}

fn add(
    builder: &mut ProgramBuilder,
    store: &mut LayeredSegmentBuilder,
    prefix: Option<ProgramId>,
    content: &str,
) -> ProgramId {
    let wire =
        serde_json::to_vec(&serde_json::json!({"role": "user", "content": content})).unwrap();
    let handle = store.intern_raw(Bytes::from(wire)).unwrap();
    let view = ByteView::new(store, handle).unwrap();
    builder
        .node(prefix, &[PromptItem::Seg(view)], 1, 0, store)
        .unwrap()
}

fn assert_reservation(arena: &ProgramArena) {
    let depth = arena
        .ids()
        .map(|id| arena.node(id).unwrap().depth)
        .max()
        .unwrap_or(0);
    let mut reference = Vec::<ProgramId>::new();
    reference.reserve_exact(depth);
    let cursor = arena.cursor();
    assert!(cursor.ancestors.is_empty());
    assert_eq!(cursor.ancestors.capacity(), reference.capacity());
}

#[test]
fn preparing_many_cursors_does_not_rescan_corpus_programs() {
    let mut store = LayeredSegmentBuilder::new();
    let mut builder = ProgramBuilder::new();
    for index in 0..128 {
        add(
            &mut builder,
            &mut store,
            None,
            &format!("unrelated-{index}"),
        );
    }
    let first = add(&mut builder, &mut store, None, "selected-first");
    let second = add(&mut builder, &mut store, Some(first), "selected-second");
    add(&mut builder, &mut store, Some(second), "selected-third");
    let arena = builder.finish();
    assert_eq!(arena.len(), 131);
    ARENA_ID_VISITS.with(|visits| visits.set(0));
    let cursors = (0..64).map(|_| arena.cursor()).collect::<Vec<_>>();
    assert!(
        cursors
            .iter()
            .all(|cursor| cursor.ancestors.capacity() >= 3)
    );
    assert_eq!(
        ARENA_ID_VISITS.with(|visits| visits.get()),
        0,
        "cursor preparation must not enumerate the corpus for each fresh session"
    );
}

#[test]
fn prepared_cursor_preserves_body_identity_counts_and_archive_bytes() {
    let mut store = LayeredSegmentBuilder::new();
    let mut builder = ProgramBuilder::new();
    let first = add(&mut builder, &mut store, None, "a");
    let second = add(&mut builder, &mut store, Some(first), "b");
    let third = add(&mut builder, &mut store, Some(second), "c");
    let arena = builder.finish();
    let wire = serde_json::to_vec(arena.as_ref()).unwrap();
    let identity = arena.canonical_id(third, &store).unwrap();
    let mut unprepared = ProgramCursor::default();
    let mut prepared = arena.cursor();
    let mut expected = CollectedBody {
        store: &store,
        bytes: Vec::new(),
        messages: 0,
    };
    let mut actual = CollectedBody {
        store: &store,
        bytes: Vec::new(),
        messages: 0,
    };
    let expected_counts = unprepared
        .evaluate(&arena, third, &NoSplices, &mut expected)
        .unwrap();
    let actual_counts = prepared
        .evaluate(&arena, third, &NoSplices, &mut actual)
        .unwrap();
    assert_eq!(actual.bytes, expected.bytes);
    assert_eq!(actual.messages, expected.messages);
    assert_eq!(actual_counts, expected_counts);
    assert_eq!(arena.canonical_id(third, &store).unwrap(), identity);
    assert_eq!(serde_json::to_vec(arena.as_ref()).unwrap(), wire);
    prepared.prepare(&arena);
    assert!(prepared.ancestors.is_empty());
    assert_reservation(&arena);
}

#[test]
fn cursor_reservation_tracks_publish_clone_overlay_import_restore_eviction_and_rollback() {
    let mut store = LayeredSegmentBuilder::new();
    let mut builder = ProgramBuilder::new();
    let first = add(&mut builder, &mut store, None, "base-a");
    let second = add(&mut builder, &mut store, Some(first), "base-b");
    let third = add(&mut builder, &mut store, Some(second), "base-c");
    assert_reservation(builder.arena());
    let base = builder.freeze_and_snapshot().unwrap();
    assert_reservation(&base);
    assert_reservation(&base.as_ref().clone());
    let mut imported = ProgramBuilder::new();
    let mapping = imported.import(&base, &store).unwrap();
    assert_eq!(imported.arena().node(mapping[&third]).unwrap().depth, 3);
    assert_reservation(imported.arena());
    store.new_layer().unwrap();
    let mut excluded = ProgramBuilder::over(base.clone(), store.write_layer()).unwrap();
    excluded.evict_below(store.write_layer()).unwrap();
    assert!(excluded.arena().is_empty());
    assert_reservation(excluded.arena());
    let old_view = base.own_items(first).unwrap().to_vec();
    let inaccessible = excluded.node(None, &old_view, 1, 0, &store).unwrap();
    assert!(excluded.arena().node(inaccessible).is_err());
    assert_reservation(excluded.arena());
    let mut retained = base.cursor();
    let retained_capacity = retained.ancestors.capacity();
    retained.prepare(excluded.arena());
    assert!(retained.ancestors.is_empty());
    assert_eq!(retained.ancestors.capacity(), retained_capacity);
    let mut overlay = ProgramBuilder::over(base.clone(), store.write_layer()).unwrap();
    add(&mut overlay, &mut store, Some(third), "deep-overlay");
    let independent = add(&mut overlay, &mut store, None, "independent-new-layer");
    assert_reservation(overlay.arena());
    overlay.freeze_and_snapshot().unwrap();
    overlay.evict_below(store.write_layer()).unwrap();
    assert_eq!(overlay.arena().len(), 1);
    assert_eq!(overlay.arena().node(independent).unwrap().depth, 1);
    assert_reservation(overlay.arena());
    assert_reservation(&base);
    let wire = serde_json::to_vec(overlay.arena()).unwrap();
    let restored: ProgramArena = serde_json::from_slice(&wire).unwrap();
    assert_eq!(serde_json::to_vec(&restored).unwrap(), wire);
    assert_reservation(&restored);
    let view = overlay.arena().own_items(independent).unwrap().to_vec();
    assert_eq!(
        overlay.node(None, &view, 1, 0, &store).unwrap(),
        independent
    );
    assert_reservation(overlay.arena());
    assert!(
        overlay
            .node(Some(independent), &view, u64::MAX, 0, &store)
            .is_err()
    );
    assert_reservation(overlay.arena());
    let result = overlay.try_transaction(|candidate| {
        candidate
            .node(Some(independent), &view, 1, 0, &store)
            .unwrap();
        Err::<(), ()>(())
    });
    assert!(result.is_err());
    assert_eq!(serde_json::to_vec(overlay.arena()).unwrap(), wire);
    assert_reservation(overlay.arena());
}
