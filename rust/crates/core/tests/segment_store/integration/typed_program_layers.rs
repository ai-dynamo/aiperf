// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Program-owned ancestry, cross-layer reachability and explicit typed interpretation.

use aiperf_core::segment_store::error::SegmentResult;
use aiperf_core::segment_store::program::{
    BodySink, ByteView, ProgramArena, ProgramBuilder, ProgramId, PromptCounts, PromptItem,
    SpliceKey, SpliceSource, TranscriptVisitor, visit_transcript,
};
use aiperf_core::segment_store::segment::ContentKind;
use aiperf_core::segment_store::{LayeredSegmentBuilder, SegmentStore};
use bytes::Bytes;
use std::sync::Arc;

struct Empty;
impl SpliceSource for Empty {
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
#[derive(Default)]
struct Sink {
    emitted: usize,
}
impl BodySink for Sink {
    fn message(&mut self) {
        self.emitted += 1;
    }
    fn view(&mut self, _: ByteView) {
        self.emitted += 1;
    }
    fn owned(&mut self, _: &Bytes) {
        self.emitted += 1;
    }
    fn inline(&mut self, _: &[u8]) {
        self.emitted += 1;
    }
}

#[test]
fn program_minimum_is_transitive_over_three_layers_and_content_references() {
    let mut store = LayeredSegmentBuilder::new();
    let mut programs = ProgramBuilder::new();
    let root_content = store.intern_raw(b"{}").unwrap();
    let root = programs
        .node(
            None,
            &[PromptItem::Seg(store.view(root_content).unwrap())],
            1,
            0,
            &store,
        )
        .unwrap();
    let first = store.freeze_with_programs(&mut programs).unwrap();
    let mut leaf = root;
    for _ in 0..3 {
        let local = store
            .intern_raw(format!("{{\"layer\":{}}}", store.write_layer()))
            .unwrap();
        leaf = programs
            .node(
                Some(leaf),
                &[PromptItem::Seg(store.view(local).unwrap())],
                1,
                0,
                &store,
            )
            .unwrap();
        assert_eq!(programs.arena().min_reachable_layer(leaf).unwrap(), 0);
        store.freeze_with_programs(&mut programs).unwrap();
    }
    assert_eq!(leaf.layer(), 3);
    assert_eq!(programs.arena().node(leaf).unwrap().counts.tokens, 4);
    assert_eq!(first.programs.node(root).unwrap().prefix, None);
    // Caller proves watermark. A live cross-layer leaf would keep it at zero.
    store.evict_with_programs(&mut programs, 0).unwrap();
    assert!(programs.arena().node(leaf).is_ok());
    // Once all those actions/pending prefixes settle, eviction removes their accessibility.
    store.evict_with_programs(&mut programs, 4).unwrap();
    assert!(programs.arena().node(leaf).is_err());
    assert!(store.node(root_content).is_none());
    assert_eq!(
        first
            .store
            .bytes(first.store.view(root_content).unwrap())
            .unwrap(),
        b"{}"
    );
    assert!(first.programs.node(root).is_ok());
}

#[test]
fn paired_publication_handles_empty_content_only_and_program_only_layers() {
    let mut store = LayeredSegmentBuilder::new();
    let mut programs = ProgramBuilder::new();
    let empty = store.freeze_with_programs(&mut programs).unwrap();
    assert!(empty.store.is_empty());
    assert!(empty.programs.is_empty());
    store.intern_raw(b"raw").unwrap();
    let content_only = store.freeze_with_programs(&mut programs).unwrap();
    assert_eq!(content_only.store.len(), 1);
    assert!(content_only.programs.is_empty());
    assert_eq!(store.write_layer(), programs.write_layer());
    let dynamic = programs
        .node(None, &[PromptItem::Splice(SpliceKey(3))], 0, 0, &store)
        .unwrap();
    let program_only = store.freeze_with_programs(&mut programs).unwrap();
    assert!(program_only.programs.node(dynamic).is_ok());
    assert_eq!(store.write_layer(), programs.write_layer());
    assert!(store.write_layer() > dynamic.layer());
}

#[test]
fn consuming_publication_matches_paired_snapshots_and_overlay_frontiers() {
    for shape in 0..5 {
        let mut store = LayeredSegmentBuilder::new();
        let mut programs = ProgramBuilder::new();
        if matches!(shape, 1 | 3 | 4) {
            let handle = store.intern_raw(b"[]").unwrap();
            if shape >= 3 {
                let root = programs
                    .node(None, &[PromptItem::Transcript(handle)], 7, 0, &store)
                    .unwrap();
                if shape == 4 {
                    store.freeze_with_programs(&mut programs).unwrap();
                    let extension = store.intern_raw(b"[{}]").unwrap();
                    programs
                        .node(
                            Some(root),
                            &[PromptItem::Transcript(extension)],
                            3,
                            0,
                            &store,
                        )
                        .unwrap();
                }
            }
        }
        if shape == 2 {
            programs
                .node(None, &[PromptItem::Splice(SpliceKey(3))], 0, 0, &store)
                .unwrap();
        }
        let mut reference_store = store.clone();
        let mut reference_programs = programs.clone();
        let expected = reference_store
            .freeze_with_programs(&mut reference_programs)
            .unwrap();
        let actual = store.finish_with_programs(programs).unwrap();
        assert_eq!(
            actual.store.snapshot_layout(),
            expected.store.snapshot_layout()
        );
        assert_eq!(
            actual.store.handles().collect::<Vec<_>>(),
            expected.store.handles().collect::<Vec<_>>(),
        );
        for handle in expected.store.handles() {
            let actual_view = actual.store.view(handle).unwrap();
            let expected_view = expected.store.view(handle).unwrap();
            assert_eq!(actual_view, expected_view);
            assert_eq!(
                actual.store.bytes(actual_view).unwrap(),
                expected.store.bytes(expected_view).unwrap(),
            );
        }
        assert_eq!(
            serde_json::to_vec(actual.programs.as_ref()).unwrap(),
            serde_json::to_vec(expected.programs.as_ref()).unwrap(),
        );
        actual.programs.validate(actual.store.as_ref()).unwrap();
        let frontier = actual.store.snapshot_layout().next_layer;
        let content_overlay = LayeredSegmentBuilder::over(actual.store.clone()).unwrap();
        let program_overlay = ProgramBuilder::over(actual.programs, frontier).unwrap();
        assert_eq!(content_overlay.write_layer(), program_overlay.write_layer());
    }
}

#[test]
fn consuming_publication_preserves_paired_validation_error() {
    let mut source = LayeredSegmentBuilder::new();
    let wire = source
        .intern_raw(br#"{"role":"user","content":"a longer source message"}"#)
        .unwrap();
    let mut programs = ProgramBuilder::new();
    programs
        .node(
            None,
            &[PromptItem::Seg(ByteView::new(&source, wire).unwrap())],
            0,
            0,
            &source,
        )
        .unwrap();
    let mut destination = LayeredSegmentBuilder::new();
    destination.intern_raw(b"{}").unwrap();
    let mut reference_store = destination.clone();
    let mut reference_programs = programs.clone();
    let expected = reference_store
        .freeze_with_programs(&mut reference_programs)
        .unwrap_err();
    let actual = destination.finish_with_programs(programs).unwrap_err();
    assert_eq!(actual.to_string(), expected.to_string());
}

#[test]
fn failed_paired_publication_restores_both_unpublished_writers() {
    let mut source = LayeredSegmentBuilder::new();
    let wire = source
        .intern_raw(Bytes::from_static(
            br#"{"role":"user","content":"a longer source message"}"#,
        ))
        .unwrap();
    let mut programs = ProgramBuilder::new();
    let root = programs
        .node(
            None,
            &[PromptItem::Seg(ByteView::new(&source, wire).unwrap())],
            0,
            0,
            &source,
        )
        .unwrap();
    let mut destination = LayeredSegmentBuilder::new();
    let marker = destination.intern_raw(Bytes::from_static(b"{}")).unwrap();
    let content_layer = destination.write_layer();
    let program_layer = programs.write_layer();
    let before = serde_json::to_vec(programs.arena()).unwrap();
    // The destination does not own the longer view. Paired validation must fail
    // without publishing either writer or losing their unpublished contents.
    assert!(destination.freeze_with_programs(&mut programs).is_err());
    assert_eq!(destination.write_layer(), content_layer);
    assert_eq!(programs.write_layer(), program_layer);
    assert_eq!(serde_json::to_vec(programs.arena()).unwrap(), before);
    assert!(programs.arena().node(root).is_ok());
    assert_eq!(
        destination
            .bytes(destination.view(marker).unwrap())
            .unwrap(),
        b"{}"
    );
}

#[test]
fn signed_hash_deltas_and_empty_extensions_resolve_through_programs_not_nodes() {
    let mut store = LayeredSegmentBuilder::new();
    let mut programs = ProgramBuilder::new();
    let first = store
        .intern_trace_hash_ids([i64::MIN, -4_i64, 0], 128)
        .unwrap();
    let root = programs
        .node(None, &[PromptItem::TraceHashIds(first)], 0, 0, &store)
        .unwrap();
    store.freeze_with_programs(&mut programs).unwrap();
    let second = store.intern_trace_hash_ids([0_i64, i64::MAX], 128).unwrap();
    let empty = store.intern_trace_hash_ids([], 128).unwrap();
    let leaf = programs
        .node(
            Some(root),
            &[
                PromptItem::TraceHashIds(second),
                PromptItem::TraceHashIds(empty),
            ],
            0,
            0,
            &store,
        )
        .unwrap();
    let snapshot = store.freeze_with_programs(&mut programs).unwrap();
    snapshot
        .programs
        .validate_trace_hash_ids(leaf, snapshot.store.as_ref())
        .unwrap();
    let (ids, size) = snapshot
        .programs
        .resolve_trace_hash_ids(leaf, snapshot.store.as_ref())
        .unwrap();
    assert_eq!(ids, [i64::MIN, -4, 0, 0, i64::MAX]);
    assert_eq!(size, 128);
    let (root_ids, _) = snapshot
        .programs
        .resolve_trace_hash_ids(root, snapshot.store.as_ref())
        .unwrap();
    assert_eq!(root_ids, [i64::MIN, -4, 0]);
    let mut sink = Sink::default();
    assert!(snapshot.programs.measure(leaf, &Empty).is_err());
    assert!(
        snapshot
            .programs
            .cursor()
            .evaluate(&snapshot.programs, leaf, &Empty, &mut sink)
            .is_err()
    );
    assert_eq!(
        sink.emitted, 0,
        "trace identities must fail before any HTTP bytes"
    );
    let restored: ProgramArena =
        serde_json::from_slice(&serde_json::to_vec(snapshot.programs.as_ref()).unwrap()).unwrap();
    restored.validate(snapshot.store.as_ref()).unwrap();
    assert_eq!(
        restored
            .resolve_trace_hash_ids(leaf, snapshot.store.as_ref())
            .unwrap(),
        (ids, size)
    );
}

#[test]
fn typed_transcripts_are_explicit_and_cannot_mix_trace_geometry_or_dynamic_data() {
    let mut store = LayeredSegmentBuilder::new();
    let mut programs = ProgramBuilder::new();
    let text = store.intern_text("user", "λ exact", 2).unwrap();
    let root = programs
        .node(None, &[PromptItem::Transcript(text)], 2, 0, &store)
        .unwrap();
    let trace = store.intern_trace_hash_ids([1_i64], 16).unwrap();
    assert!(
        programs
            .node(Some(root), &[PromptItem::TraceHashIds(trace)], 0, 0, &store)
            .is_err()
    );
    let trace_root = programs
        .node(None, &[PromptItem::TraceHashIds(trace)], 0, 0, &store)
        .unwrap();
    let incompatible = store.intern_trace_hash_ids([2_i64], 32).unwrap();
    assert!(
        programs
            .node(
                Some(trace_root),
                &[PromptItem::TraceHashIds(incompatible)],
                0,
                0,
                &store
            )
            .is_err()
    );
    assert!(
        programs
            .node(None, &[PromptItem::TraceHashIds(text)], 0, 0, &store)
            .is_err()
    );
    assert!(
        programs
            .node(None, &[PromptItem::Transcript(trace)], 0, 0, &store)
            .is_err()
    );
    assert!(
        programs
            .arena()
            .validate_trace_hash_ids(root, &store)
            .is_err()
    );
    assert!(
        programs
            .arena()
            .validate_trace_hash_ids(ProgramId::EMPTY, &store)
            .is_err()
    );
    struct Visitor<'a> {
        store: &'a dyn SegmentStore,
        bytes: Vec<u8>,
    }
    impl TranscriptVisitor for Visitor<'_> {
        fn wire(&mut self, kind: ContentKind, view: ByteView) -> SegmentResult<()> {
            assert_eq!(kind, ContentKind::Text);
            self.bytes.extend_from_slice(self.store.bytes(view)?);
            Ok(())
        }
        fn trace_hash_ids(&mut self, _: &[i64], _: usize) -> SegmentResult<()> {
            panic!("unexpected trace callback");
        }
    }
    let mut visitor = Visitor {
        store: &store,
        bytes: Vec::new(),
    };
    visit_transcript(programs.arena(), root, &store, &mut visitor).unwrap();
    assert_eq!(visitor.bytes, "λ exact".as_bytes());
    let mut sink = Sink::default();
    assert!(
        programs
            .arena()
            .cursor()
            .evaluate(programs.arena(), root, &Empty, &mut sink)
            .is_err()
    );
    assert_eq!(sink.emitted, 0);
}

#[test]
fn program_overlays_keep_published_ids_and_canonical_identity_ignores_placement() {
    let mut store = LayeredSegmentBuilder::new();
    let a = store.intern_raw(b"{\"a\":1}").unwrap();
    let mut builder = ProgramBuilder::new();
    let root = builder
        .node(
            None,
            &[PromptItem::Seg(store.view(a).unwrap())],
            1,
            0,
            &store,
        )
        .unwrap();
    let base = builder.finish();
    let identity = base.canonical_id(root, &store).unwrap();
    let mut overlay = ProgramBuilder::over(base.clone(), 3).unwrap();
    let leaf = overlay
        .node(
            Some(root),
            &[PromptItem::Seg(store.view(a).unwrap())],
            1,
            0,
            &store,
        )
        .unwrap();
    assert_eq!(leaf.layer(), 3);
    assert_eq!(overlay.arena().node(leaf).unwrap().prefix, Some(root));
    assert_eq!(base.len(), 1);
    assert_eq!(
        overlay.arena().canonical_id(root, &store).unwrap(),
        identity
    );
    assert!(ProgramBuilder::over(base.clone(), 0).is_err());
    let frozen = overlay.finish();
    frozen.validate(&store).unwrap();
    assert!(Arc::strong_count(&base) >= 1);
}
