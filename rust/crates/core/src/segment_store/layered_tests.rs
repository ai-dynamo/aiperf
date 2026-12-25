// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Store witnesses for exact content identity, layer/chunk ownership and program sharing.

use super::*;
use crate::model::exchange::endpoint::SegmentReader;
use crate::segment_store::segment::{ContentMetadata, SegmentStoreReader};

/// Sealing an empty writer publishes no layer.
///
/// `freeze` seals the open layer, but `new_layer` is a no-op when that layer
/// holds no nodes. An `over(base)` writer therefore freezes to a store with the
/// base's next layer unchanged, which is what lets a caller use `freeze` or
/// `published_snapshot` interchangeably as a shared base and still name the
/// base's frontier as the first owned layer.
#[test]
fn freezing_an_empty_over_writer_does_not_append_a_layer() {
    let mut writer = LayeredSegmentBuilder::new();
    writer.intern_raw(b"base").unwrap();
    let base = writer.freeze().unwrap();
    let next = base.snapshot_layout().next_layer;
    let frozen = LayeredSegmentBuilder::over(Arc::new(base))
        .unwrap()
        .freeze()
        .unwrap();
    assert_eq!(
        frozen.snapshot_layout().next_layer,
        next,
        "freezing an empty writer must not publish a layer"
    );
}

#[test]
fn intern_dedup_within_and_across_layers_uses_exact_content() {
    let mut builder = LayeredSegmentBuilder::new();
    let first = builder.intern_raw(b"same").unwrap();
    assert_eq!(first, builder.intern_raw(b"same").unwrap());
    assert_eq!((first.layer(), first.local()), (0, 0));
    let other = builder.intern_raw(b"other").unwrap();
    assert_ne!(first, other);
    builder.new_layer().unwrap();
    assert_eq!(builder.write_layer(), 1);
    assert_eq!(first, builder.intern_raw(b"same").unwrap());
    let last = builder.intern_raw(b"last").unwrap();
    assert_eq!((last.layer(), last.local()), (1, 0));
    let store = builder.freeze().unwrap();
    assert_eq!(store.handles().collect::<Vec<_>>(), [first, other, last]);
    assert_eq!(store.bytes(store.view(first).unwrap()).unwrap(), b"same");
    assert_eq!(store.bytes(store.view(last).unwrap()).unwrap(), b"last");
}

/// Caller-derived own counts are derived by scanning the store, so the caller
/// can hand that scan's proof to the import and the freeze does not repeat it.
#[test]
fn a_supplied_content_proof_skips_the_freeze_scan() {
    use crate::segment_store::program::{
        ProgramBuilder, PromptItem, reset_wire_grammar_checks, wire_grammar_checks,
    };

    let mut builder = LayeredSegmentBuilder::new();
    let handle = builder
        .intern_raw(br#"{"role":"user","content":"proven"}"#)
        .unwrap();
    let view = builder.view(handle).unwrap();
    let mut source = ProgramBuilder::new();
    source
        .node(None, &[PromptItem::Seg(view)], 1, 0, &builder)
        .unwrap();
    let source = source.finish();
    // Deriving the counts scans and grammar-validates every wire against
    // `builder`; that scan is exactly what the proof names.
    let counts = source.own_counts_map(&builder).unwrap();

    let mut programs = ProgramBuilder::new();
    programs
        .import_with_own_counts(&source, &builder, Some(&counts))
        .unwrap();
    reset_wire_grammar_checks();
    builder.freeze_with_programs(&mut programs).unwrap();
    assert_eq!(
        wire_grammar_checks(),
        0,
        "the import's proof already covers every wire the freeze would scan"
    );
}

/// A proof recorded against one store does not cover another store's bytes.
///
/// `OwnCounts` pairs the counts with the store they were derived against, so a
/// mismatch takes a deliberate lie. This pins the consequence: the freeze
/// re-scans rather than trusting a proof about a different store.
#[test]
fn a_proof_from_another_store_does_not_skip_the_freeze_scan() {
    use crate::segment_store::program::{
        ProgramBuilder, PromptItem, reset_wire_grammar_checks, wire_grammar_checks,
    };

    let mut scanned = LayeredSegmentBuilder::new();
    let handle = scanned
        .intern_raw(br#"{"role":"user","content":"mismatched"}"#)
        .unwrap();
    let view = scanned.view(handle).unwrap();
    let mut source = ProgramBuilder::new();
    source
        .node(None, &[PromptItem::Seg(view)], 1, 0, &scanned)
        .unwrap();
    let source = source.finish();
    // The proof is minted by the scan, so it names `scanned`.
    let counts = source.own_counts_map(&scanned).unwrap();

    // Import into a clone: same views, fresh identity. The recorded proof
    // cannot match it, so the freeze must re-scan.
    let mut target = scanned.clone();
    let mut programs = ProgramBuilder::new();
    programs
        .import_with_own_counts(&source, &target, Some(&counts))
        .unwrap();
    reset_wire_grammar_checks();
    target.freeze_with_programs(&mut programs).unwrap();
    assert_eq!(
        wire_grammar_checks(),
        1,
        "a proof minted by another store must not skip the freeze scan"
    );
}

/// Counts alone never carry a proof.
///
/// There is deliberately no constructor that pairs caller-supplied counts with
/// a store's identity: a proof is minted only by [`ProgramArena::own_counts_map`],
/// which scans the store it names. This pins the consequence on the remaining
/// constructor. `unproven` counts derived by a scan of one store, imported into
/// another, must re-scan exactly as a proof from another store does — so a
/// caller cannot launder counts into a proof for a store it never scanned.
#[test]
fn counts_without_a_matching_scan_do_not_skip_the_freeze_scan() {
    use crate::segment_store::program::{
        OwnCounts, ProgramBuilder, PromptItem, reset_wire_grammar_checks, wire_grammar_checks,
    };

    let mut scanned = LayeredSegmentBuilder::new();
    let handle = scanned
        .intern_raw(br#"{"role":"user","content":"unproven"}"#)
        .unwrap();
    let view = scanned.view(handle).unwrap();
    let mut source = ProgramBuilder::new();
    source
        .node(None, &[PromptItem::Seg(view)], 1, 0, &scanned)
        .unwrap();
    let source = source.finish();
    let counts = source.own_counts_map(&scanned).unwrap();

    // The same accounting with the scan's proof discarded. This is exactly the
    // state of counts a caller obtained some other way.
    let unproven = OwnCounts::unproven(counts.counts().clone());

    // Import into a clone: same views, fresh identity. Counts carry no proof,
    // so the freeze must re-scan.
    let mut target = scanned.clone();
    let mut programs = ProgramBuilder::new();
    programs
        .import_with_own_counts(&source, &target, Some(&unproven))
        .unwrap();
    reset_wire_grammar_checks();
    target.freeze_with_programs(&mut programs).unwrap();
    assert_eq!(
        wire_grammar_checks(),
        1,
        "counts with no matching scan must not skip the freeze scan"
    );
}

/// Counts scanned against the import target are the proof the freeze reuses.
///
/// This is the shape the parallel delta merge uses: relocate a shard's programs
/// onto the merged store, scan them against that same merged store, and import.
/// The proof names the merged store, so the freeze skips the scan it would
/// otherwise repeat.
#[test]
fn counts_scanned_against_the_import_target_skip_the_freeze_scan() {
    use crate::segment_store::program::{
        ProgramBuilder, PromptItem, reset_wire_grammar_checks, wire_grammar_checks,
    };

    let mut source_store = LayeredSegmentBuilder::new();
    let wire = source_store
        .intern_message("user", br#"{"role":"user","content":"merged"}"#, [1, 2])
        .unwrap();
    let mut source = ProgramBuilder::new();
    source
        .node(
            None,
            &[PromptItem::Seg(source_store.view(wire).unwrap())],
            2,
            0,
            &source_store,
        )
        .unwrap();
    let source_store = source_store.freeze().unwrap();
    let source_programs = source.freeze_and_snapshot().unwrap();

    let mut merged = LayeredSegmentBuilder::new();
    let mut relocation = StoreRelocation::new();
    relocation.import_all(&source_store, &mut merged).unwrap();
    let relocated = source_programs
        .relocate(&source_store, &merged, &relocation)
        .unwrap();

    // Scan the relocated programs against the store they will be imported into.
    let counts = relocated.own_counts_map(&merged).unwrap();
    let mut programs = ProgramBuilder::new();
    programs
        .import_with_own_counts(&relocated, &merged, Some(&counts))
        .unwrap();
    reset_wire_grammar_checks();
    merged.freeze_with_programs(&mut programs).unwrap();
    assert_eq!(
        wire_grammar_checks(),
        0,
        "counts scanned against the import target must skip the freeze scan"
    );
}

#[test]
fn import_under_precomputed_own_counts_matches_deriving_them() {
    use crate::segment_store::program::{OwnCounts, ProgramBuilder, PromptItem};

    let mut source_store = LayeredSegmentBuilder::new();
    let wire = source_store
        .intern_message("user", br#"{"role":"user","content":"hello"}"#, [1, 2])
        .unwrap();
    let mut source = ProgramBuilder::new();
    let root = source
        .node(
            None,
            &[PromptItem::Seg(source_store.view(wire).unwrap())],
            2,
            0,
            &source_store,
        )
        .unwrap();
    source
        .node(
            Some(root),
            &[PromptItem::Seg(source_store.view(wire).unwrap())],
            2,
            0,
            &source_store,
        )
        .unwrap();
    let source_store = source_store.freeze().unwrap();
    let source_programs = source.freeze_and_snapshot().unwrap();

    // Import the content and relocate the programs onto the merged store the way
    // the WEKA merge does, so every item view names merged coordinates.
    let mut merged = LayeredSegmentBuilder::new();
    let mut relocation = StoreRelocation::new();
    relocation.import_all(&source_store, &mut merged).unwrap();
    let relocated = source_programs
        .relocate(&source_store, &merged, &relocation)
        .unwrap();

    let mut derived = ProgramBuilder::new();
    derived.import(&relocated, &merged).unwrap();
    let derived_snapshot = derived.freeze_and_snapshot().unwrap();

    let mut precomputed = ProgramBuilder::new();
    let counts = relocated.own_counts_map(&merged).unwrap();
    precomputed
        .import_with_own_counts(&relocated, &merged, Some(&counts))
        .unwrap();
    let precomputed_snapshot = precomputed.freeze_and_snapshot().unwrap();

    assert_eq!(derived_snapshot, precomputed_snapshot);

    // A supplied count that disagrees with its source node is refused, so the
    // fast path can never admit an accounting the source did not produce.
    let mut wrong = ProgramBuilder::new();
    let bad_id = relocated
        .ids()
        .find(|id| *id != crate::segment_store::program::ProgramId::EMPTY)
        .unwrap();
    let mut tampered = counts.counts().clone();
    tampered.insert(
        bad_id,
        crate::segment_store::program::PromptCounts::default(),
    );
    let counts = OwnCounts::unproven(tampered);
    assert!(
        wrong
            .import_with_own_counts(&relocated, &merged, Some(&counts))
            .is_err()
    );
}

#[test]
fn sealing_partial_chunks_replaces_spare_capacity_without_changing_views() {
    for (target, used) in [
        (CHUNK_TARGET_BYTES, CHUNK_TARGET_BYTES * 3 / 4),
        (CHUNK_TARGET_BYTES, CHUNK_TARGET_BYTES),
        (MAX_CHUNK_BYTES, MAX_CHUNK_BYTES * 3 / 4),
        (MAX_CHUNK_BYTES, MAX_CHUNK_BYTES),
    ] {
        let mut builder = LayeredSegmentBuilder::with_chunk_target(target).unwrap();
        let payload = vec![b'x'; used];
        let handle = builder.intern_raw(&payload).unwrap();
        let view = builder.view(handle).unwrap();
        let open = builder.current.open.as_ref().unwrap().as_ptr();
        builder.seal_chunk();
        let sealed = builder.current.content.chunks[0].clone();
        assert_eq!(sealed.as_ref(), payload);
        if used == target {
            assert_eq!(sealed.as_ptr(), open);
        } else {
            assert_ne!(sealed.as_ptr(), open);
        }
        let next = builder.intern_raw(b"next").unwrap();
        builder.new_layer().unwrap();
        let store = builder.freeze().unwrap();
        assert_eq!(store.bytes(view).unwrap(), payload);
        assert_eq!(store.bytes(store.view(next).unwrap()).unwrap(), b"next");
        assert_eq!(sealed.as_ref(), payload);
        let archive = crate::segment_store::SegmentStoreArchive::encode(&store).unwrap();
        let restored = crate::segment_store::SegmentStoreArchive::decode(&archive).unwrap();
        assert_eq!(restored, store);
        assert_eq!(restored.bytes(view).unwrap(), payload);
    }
}

#[test]
fn forced_hash_collisions_confirm_every_metadata_field_and_byte() {
    let mut builder = LayeredSegmentBuilder::new();
    builder.force_collision = true;
    let message = builder.intern_message("user", b"{}", [1_u32]).unwrap();
    let duplicate = builder.intern_message("user", b"{}", [1_u32]).unwrap();
    assert_eq!(message, duplicate);
    let role = builder.intern_message("assistant", b"{}", [1_u32]).unwrap();
    let tokens = builder.intern_message("user", b"{}", [2_u32]).unwrap();
    let wire = builder
        .intern_message("user", b"{\"image\":1}", [1_u32])
        .unwrap();
    let raw = builder.intern_raw(b"{}").unwrap();
    let text = builder.intern_text("user", b"{}", 1).unwrap();
    let media = builder.intern_media(MediaKind::Image, b"{}").unwrap();
    let media_other = builder.intern_media(MediaKind::Video, b"{}").unwrap();
    let trace = builder.intern_trace_hash_ids([-1_i64, 0, 1], 16).unwrap();
    let trace_other = builder.intern_trace_hash_ids([-1_i64, 0, 1], 32).unwrap();
    let handles = [
        message,
        role,
        tokens,
        wire,
        raw,
        text,
        media,
        media_other,
        trace,
        trace_other,
    ];
    for (index, handle) in handles.iter().enumerate() {
        assert!(!handles[..index].contains(handle));
    }
    builder.new_layer().unwrap();
    assert_eq!(
        builder.intern_message("user", b"{}", [1_u32]).unwrap(),
        message
    );
    assert_eq!(
        builder.intern_trace_hash_ids([-1_i64, 0, 1], 16).unwrap(),
        trace
    );
    assert_eq!(
        builder.required_node(message).unwrap().token_ids(),
        Some(&[1_u32][..])
    );
}

#[test]
fn text_dedup_is_exact_wire_role_and_retained_count_not_lossy_token_hashing() {
    let mut builder = LayeredSegmentBuilder::new();
    let a = builder.intern_text("user", b"first wire", 2).unwrap();
    assert_eq!(a, builder.intern_text("user", b"first wire", 2).unwrap());
    assert_ne!(
        a,
        builder.intern_text("user", b"alternate wire", 2).unwrap()
    );
    assert_ne!(a, builder.intern_text("user", b"first wire", 3).unwrap());
    assert_ne!(a, builder.intern_text("system", b"first wire", 2).unwrap());
    assert!(builder.intern_text("user", [0xff], 1).is_err());
}

/// The `&str` entry point is a validation-free fast path, never a different
/// node: it must store the same bytes, role and retained count, and must dedup
/// with the byte-taking entry point in both directions.
///
/// The guard that keeps this honest is
/// [`text_dedup_is_exact_wire_role_and_retained_count_not_lossy_token_hashing`]:
/// it requires [`LayeredSegmentBuilder::intern_text`] to keep rejecting
/// non-UTF-8 bytes, so a fast path that skipped validation for *bytes* fails
/// there rather than here.
#[test]
fn intern_text_str_stores_the_same_node_as_intern_text() {
    let mut builder = LayeredSegmentBuilder::new();
    let text = "héllo — 世界 with a multi-byte tail";
    let by_str = builder.intern_text_str("user", text, 7).unwrap();
    let texts_after_str = builder.census().map(|census| census.text.count);
    let by_bytes = builder.intern_text("user", text.as_bytes(), 7).unwrap();
    assert_eq!(
        by_str, by_bytes,
        "the two entry points must dedup to one node"
    );
    assert_eq!(
        builder.census().map(|census| census.text.count),
        texts_after_str,
        "the byte path must not append a second node"
    );
    let node = builder.required_node(by_str).unwrap();
    assert_eq!(
        node.metadata,
        ContentMetadata::Text {
            role: "user",
            token_count: 7
        }
    );
    assert_eq!(
        builder.bytes(builder.view(by_str).unwrap()).unwrap(),
        text.as_bytes()
    );
    // Role and retained count still split the node, exactly as the byte path.
    assert_ne!(by_str, builder.intern_text_str("system", text, 7).unwrap());
    assert_ne!(by_str, builder.intern_text_str("user", text, 8).unwrap());
    // An empty `&str` is a real, dedupable node rather than an error.
    let empty = builder.intern_text_str("user", "", 0).unwrap();
    assert_eq!(empty, builder.intern_text_str("user", "", 0).unwrap());
    assert_eq!(builder.bytes(builder.view(empty).unwrap()).unwrap(), b"");
}

/// `intern_raw` copies its input into the chunk arena, so a borrowed `&str` and
/// an owned `Bytes` describing the same wire must land on one node with the
/// same bytes. The trace loader passes the borrowed form to avoid copying each
/// row's body twice.
#[test]
fn intern_raw_borrowed_and_owned_bytes_dedup_to_one_node() {
    let mut builder = LayeredSegmentBuilder::new();
    let payload = "{\"messages\":[{\"role\":\"user\",\"content\":\"héllo 世界\"}]}";
    let borrowed = builder.intern_raw(payload).unwrap();
    let owned = builder
        .intern_raw(Bytes::copy_from_slice(payload.as_bytes()))
        .unwrap();
    assert_eq!(
        borrowed, owned,
        "the borrowed and owned forms must dedup to one node"
    );
    assert_eq!(
        builder.bytes(builder.view(borrowed).unwrap()).unwrap(),
        payload.as_bytes()
    );
}

/// A caller-computed fingerprint must land on the node the byte path builds.
///
/// The prompt-list composer computes this key on its parallel fan-out and hands
/// it to the serial intern pass, so the two must agree exactly: same node, same
/// dedup identity, in both directions. A fingerprint that does not match the
/// metadata and bytes only costs a missed dedup — it can never admit different
/// content, which the second half of this test pins.
#[test]
fn intern_text_str_with_fingerprint_stores_the_same_node_as_intern_text_str() {
    let mut builder = LayeredSegmentBuilder::new();
    let text = "héllo — 世界 with a multi-byte tail";
    let fingerprint = builder.content_fingerprint(
        ContentMetadata::Text {
            role: "user",
            token_count: 7,
        },
        Some(text.as_bytes()),
    );
    let by_fingerprint = builder
        .intern_text_str_with_fingerprint("user", text, 7, fingerprint)
        .unwrap();
    let texts_after = builder.census().map(|census| census.text.count);
    let by_str = builder.intern_text_str("user", text, 7).unwrap();
    assert_eq!(
        by_fingerprint, by_str,
        "the fingerprinted entry point must dedup to the same node"
    );
    assert_eq!(
        builder.census().map(|census| census.text.count),
        texts_after,
        "the byte path must not append a second node"
    );
    let node = builder.required_node(by_fingerprint).unwrap();
    assert_eq!(
        node.metadata,
        ContentMetadata::Text {
            role: "user",
            token_count: 7
        }
    );
    assert_eq!(
        builder
            .bytes(builder.view(by_fingerprint).unwrap())
            .unwrap(),
        text.as_bytes()
    );

    // A wrong key misses the bucket; it must still store the exact bytes and
    // must never return a handle to a different node's content.
    let wrong = builder
        .intern_text_str_with_fingerprint("user", "different text", 7, fingerprint)
        .unwrap();
    assert_ne!(wrong, by_str, "a wrong key must not alias another node");
    assert_eq!(
        builder.bytes(builder.view(wrong).unwrap()).unwrap(),
        b"different text"
    );
    // Re-interning the same node through the byte path returns the ORIGINAL
    // handle, so the wrong-key node never shadows exact dedup.
    assert_eq!(builder.intern_text_str("user", text, 7).unwrap(), by_str);
}

/// Sealing a partial chunk must not change what the chunk stores.
///
/// The seal keeps the block when its unused tail is a small fraction of the
/// chunk target instead of copying to shrink it, and copies when the tail is
/// large. Every stored byte, view and census count has to be identical either
/// way, so both branches are exercised here.
#[test]
fn sealed_partial_chunk_retains_exact_stored_bytes() {
    for (used, keeps_allocation) in [
        // Slack of 1 KiB is far below the retained-slack allowance: no copy.
        (CHUNK_TARGET_BYTES - 1024, true),
        // Slack of a quarter of the target exceeds it: copy to shrink.
        (CHUNK_TARGET_BYTES / 4, false),
    ] {
        let mut builder = LayeredSegmentBuilder::new();
        let payload = vec![b'x'; used];
        let handle = builder.intern_raw(&payload).unwrap();
        let view = builder.view(handle).unwrap();
        let open = builder.current.open.as_ref().unwrap().as_ptr();
        builder.seal_chunk();
        let sealed = builder.current.content.chunks[0].clone();
        assert_eq!(sealed.as_ref(), payload, "stored bytes must be exact");
        if keeps_allocation {
            assert_eq!(
                sealed.as_ptr(),
                open,
                "a small slack must not force a copy of the chunk"
            );
        } else {
            assert_ne!(
                sealed.as_ptr(),
                open,
                "a large slack must be reclaimed by copying"
            );
        }
        let next = builder.intern_text_str("user", "beta", 1).unwrap();
        builder.new_layer().unwrap();
        let store = builder.freeze().unwrap();
        assert_eq!(store.bytes(view).unwrap(), payload);
        assert_eq!(store.bytes(store.view(next).unwrap()).unwrap(), b"beta");
        assert_eq!(sealed.as_ref(), payload);
    }
}

#[test]
fn token_arrays_retain_exact_whitespace_and_authoritative_ids() {
    let mut builder = LayeredSegmentBuilder::new();
    let exact = b" \n[ 0, 1 ,4294967295 ]\t";
    let ids = [0_u32, 1, u32::MAX];
    let handle = builder.intern_token_ids_with_wire(ids, exact).unwrap();
    assert_eq!(
        builder.required_node(handle).unwrap().token_ids(),
        Some(ids.as_slice())
    );
    assert_eq!(builder.bytes(builder.view(handle).unwrap()).unwrap(), exact);
    assert_eq!(
        builder.required_node(handle).unwrap().token_count(),
        Some(3)
    );
    assert_eq!(
        handle,
        builder.intern_token_ids_with_wire(ids, exact).unwrap()
    );
    assert_ne!(handle, builder.intern_token_ids(ids).unwrap());
    for wire in [
        b"[]".as_slice(),
        b"[1]",
        b"[-1]",
        b"[4294967296]",
        b"[1.5]",
        b"[true]",
        b"[1,]",
    ] {
        assert!(
            builder.intern_token_ids_with_wire(ids, wire).is_err(),
            "{wire:?}"
        );
    }
    assert!(builder.intern_token_ids([]).is_err());
    assert!(builder.intern_trace_hash_ids([1_i64], 0).is_err());
}

#[test]
fn boundary_reader_refuses_non_json_kinds_and_uses_explicit_preparation_copy() {
    let mut builder = LayeredSegmentBuilder::new();
    let message = builder
        .intern_message("tool", b"{ \"x\":1 }", [8_u32])
        .unwrap();
    let raw = builder.intern_raw(b"{\"raw\":true}").unwrap();
    let ids = builder.intern_token_ids([3_u32]).unwrap();
    let text = builder.intern_text("user", b"plain text", 2).unwrap();
    let media = builder.intern_media(MediaKind::Audio, [0_u8, 255]).unwrap();
    let trace = builder
        .intern_trace_hash_ids([i64::MIN, 0, i64::MAX], 128)
        .unwrap();
    let reader = SegmentStoreReader::new(&builder);
    assert_eq!(reader.wire(message), None);
    assert!(matches!(
        builder.shared(builder.view(message).unwrap()),
        Err(SegmentError::UnsealedChunk(_))
    ));
    assert!(builder.snapshot().is_err());
    let copy = SegmentStoreReader::for_preparation(&builder)
        .wire(message)
        .unwrap();
    for handle in [text, media, trace, Handle::new(999)] {
        assert_eq!(
            SegmentStoreReader::for_preparation(&builder).wire(handle),
            None
        );
    }
    assert!(builder.bytes(ByteView::from_parts(999, 0, 1)).is_err());
    assert!(
        builder
            .shared(ByteView::from_parts(0, u32::MAX, 2))
            .is_err()
    );
    builder.intern_raw(vec![b'z'; CHUNK_TARGET_BYTES]).unwrap();
    // Sealing the open chunk (without publishing a layer) flips preparation
    // from a bounded copy to a shared pin on the same bytes.
    let sealed = SegmentStoreReader::for_preparation(&builder)
        .wire(message)
        .unwrap();
    assert_eq!(sealed.as_ref(), copy.as_ref());
    assert_eq!(
        sealed.as_ptr(),
        builder
            .bytes(builder.view(message).unwrap())
            .unwrap()
            .as_ptr(),
        "preparation shares a sealed chunk instead of copying it"
    );
    let store = builder.freeze().unwrap();
    let reader = SegmentStoreReader::new(&store);
    assert_eq!(copy.as_ref(), b"{ \"x\":1 }");
    assert_eq!(reader.wire(message).unwrap(), copy);
    assert_eq!(reader.wire(raw).unwrap().as_ref(), b"{\"raw\":true}");
    assert_eq!(reader.wire(ids).unwrap().as_ref(), b"[3]");
    for handle in [text, media, trace] {
        assert_eq!(reader.wire(handle), None);
    }
}

#[test]
fn staging_chunk_target_bounds_every_chunk_at_the_floor() {
    let target = MIN_CHUNK_BYTES;
    let mut builder = LayeredSegmentBuilder::with_chunk_target(target).unwrap();
    // Distinct payloads: an exact-content duplicate would dedup instead of
    // packing, and the writer would never hold more than one staging chunk.
    let payloads: Vec<Vec<u8>> = (0..8u8)
        .map(|index| {
            let mut payload = vec![b's'; target / 4];
            payload[0] = b'0' + index;
            payload
        })
        .collect();
    let handles: Vec<_> = payloads
        .iter()
        .map(|payload| builder.intern_raw(payload).unwrap())
        .collect();
    let store = builder.freeze().unwrap();
    assert!(
        store.chunk_count() > 1,
        "the fixture must span more than one staging chunk"
    );
    for bytes in &store.layers[0].content.chunks {
        assert!(bytes.len() <= target);
    }
    for (handle, payload) in handles.into_iter().zip(&payloads) {
        assert_eq!(
            store.bytes(store.view(handle).unwrap()).unwrap(),
            payload.as_slice()
        );
    }
}

#[test]
fn standard_chunks_are_bounded_and_oversized_wires_are_separate() {
    let mut builder = LayeredSegmentBuilder::new();
    let a = builder
        .intern_raw(vec![b'a'; CHUNK_TARGET_BYTES / 2 + 1])
        .unwrap();
    let b = builder
        .intern_raw(vec![b'b'; CHUNK_TARGET_BYTES / 2 + 1])
        .unwrap();
    let big = builder.intern_raw(vec![b'x'; MAX_CHUNK_BYTES + 1]).unwrap();
    let c = builder.intern_raw(b"tail").unwrap();
    let store = builder.freeze().unwrap();
    let views = [a, b, big, c].map(|handle| store.view(handle).unwrap());
    assert!(views.windows(2).all(|pair| pair[0].chunk != pair[1].chunk));
    for bytes in &store.layers[0].content.chunks {
        assert!(bytes.len() <= CHUNK_TARGET_BYTES || bytes.len() == MAX_CHUNK_BYTES + 1);
    }
    assert_eq!(store.bytes(views[3]).unwrap(), b"tail");
    assert_eq!(std::mem::size_of::<ByteView>(), 12);
    assert!(LayeredSegmentBuilder::with_chunk_target(MIN_CHUNK_BYTES - 1).is_err());
    assert!(LayeredSegmentBuilder::with_chunk_target(MAX_CHUNK_BYTES + 1).is_err());
}

#[test]
fn retained_slice_pins_one_chunk_not_a_layer_or_entire_store() {
    let mut builder = LayeredSegmentBuilder::new();
    let a = builder.intern_raw(b"small").unwrap();
    builder.intern_raw(vec![b'x'; MAX_CHUNK_BYTES + 1]).unwrap();
    let store = builder.freeze().unwrap();
    let layer = Arc::downgrade(&store.layers[0].content);
    let view = store.view(a).unwrap();
    let pointer = store.bytes(view).unwrap().as_ptr();
    let retained = store.shared(view).unwrap();
    assert_eq!(retained.as_ptr(), pointer);
    drop(store);
    assert!(
        layer.upgrade().is_none(),
        "a Bytes slice must not retain typed arrays or unrelated chunks"
    );
    assert_eq!(retained.as_ref(), b"small");
    assert_eq!(retained.as_ptr(), pointer);
}

#[test]
fn overlays_share_layer_owners_and_do_not_rebuild_global_tables() {
    let mut builder = LayeredSegmentBuilder::new();
    let a = builder.intern_raw(b"a").unwrap();
    builder.new_layer().unwrap();
    let b = builder.intern_raw(b"b").unwrap();
    let base = Arc::new(builder.freeze().unwrap());
    let base_view = base.view(a).unwrap();
    let id = base.canonical_id(b).unwrap();
    let mut overlay = LayeredSegmentBuilder::over(base.clone()).unwrap();
    assert!(Arc::ptr_eq(
        &base.layers[0].content,
        &overlay.frozen.layers[0].content
    ));
    assert_eq!(overlay.intern_raw(b"a").unwrap(), a);
    let c = overlay.intern_raw(b"c").unwrap();
    assert_eq!(c.layer(), 2);
    let snapshot = overlay.freeze_and_snapshot().unwrap();
    assert_eq!(snapshot.bytes(base_view).unwrap(), b"a");
    assert_eq!(snapshot.canonical_id(b).unwrap(), id);
    assert_eq!(base.len(), 2);
    assert_eq!(snapshot.len(), 3);
    assert!(overlay.snapshot().is_ok());
}

#[test]
fn eviction_prunes_candidate_owners_without_recycling_views_and_old_snapshots_survive() {
    let mut builder = LayeredSegmentBuilder::new();
    let root = builder.intern_raw(b"root").unwrap();
    let old = builder.freeze_and_snapshot().unwrap();
    let old_view = old.view(root).unwrap();
    let next = builder.intern_raw(b"next").unwrap();
    builder.new_layer().unwrap();
    let highwater = builder.snapshot_layout();
    builder.evict_below(1).unwrap();
    assert!(builder.node(root).is_none());
    assert!(builder.bytes(old_view).is_err());
    assert!(builder.node(next).is_some());
    let repeated = builder.intern_raw(b"root").unwrap();
    assert_ne!(repeated, root);
    assert_eq!(repeated.layer(), highwater.next_layer);
    assert!(builder.view(repeated).unwrap().chunk >= highwater.next_chunk);
    assert_eq!(old.bytes(old_view).unwrap(), b"root");
    builder.evict_below(0).unwrap();
    assert!(builder.evict_below(builder.write_layer() + 1).is_err());
}

#[test]
fn transaction_restores_current_bytes_typed_arrays_indexes_and_publication_boundary() {
    let mut builder = LayeredSegmentBuilder::new();
    let a = builder.intern_raw(b"keep").unwrap();
    let before = builder.snapshot_layout();
    let result: std::result::Result<(), &str> = builder.try_transaction(|builder| {
        builder.intern_message("user", b"{}", [9_u32]).unwrap();
        builder.intern_trace_hash_ids([-3_i64], 16).unwrap();
        builder.new_layer().unwrap();
        builder.intern_raw(b"discard").unwrap();
        Err("stop")
    });
    assert_eq!(result, Err("stop"));
    assert_eq!(builder.snapshot_layout(), before);
    assert_eq!(builder.len(), 1);
    assert_eq!(builder.intern_raw(b"keep").unwrap(), a);
    assert_eq!(builder.intern_raw(b"discard").unwrap().local(), 1);
}

#[test]
fn nested_transaction_empty_failure_preserves_retained_content() {
    let mut builder = LayeredSegmentBuilder::new();
    let old = builder.intern_raw(b"old").unwrap();
    let result: std::result::Result<(), &str> = builder.try_transaction(|builder| {
        builder.new_layer().unwrap();
        let retained = builder.intern_raw(b"retained-new-layer").unwrap();
        let before = builder.snapshot_layout();
        let inner: std::result::Result<(), &str> = builder.try_transaction(|_| Err("inner"));
        assert_eq!(inner, Err("inner"));
        assert_eq!(builder.snapshot_layout(), before);
        assert_eq!(builder.len(), 2);
        assert_eq!(builder.bytes(builder.view(old).unwrap()).unwrap(), b"old");
        assert_eq!(
            builder.bytes(builder.view(retained).unwrap()).unwrap(),
            b"retained-new-layer"
        );
        assert_eq!(builder.intern_raw(b"retained-new-layer").unwrap(), retained);
        Ok(())
    });
    assert_eq!(result, Ok(()));
    assert_eq!(builder.freeze().unwrap().len(), 2);
}

#[test]
fn nested_transaction_publication_preserves_each_rollback_boundary() {
    for publish_outer in [false, true] {
        for commit_inner in [false, true] {
            let mut builder = LayeredSegmentBuilder::new();
            let old = builder.intern_raw(b"old").unwrap();
            let before = builder.snapshot_layout();
            let result: std::result::Result<(), &str> = builder.try_transaction(|builder| {
                if publish_outer {
                    builder.new_layer().unwrap();
                }
                let retained = builder.intern_raw(b"retained-new-layer").unwrap();
                let inner_layout = builder.snapshot_layout();
                let inner_layers = builder.published_snapshot();
                let inner: std::result::Result<(), &str> = builder.try_transaction(|builder| {
                    builder.intern_message("user", b"{}", [9_u32]).unwrap();
                    builder.new_layer().unwrap();
                    builder.evict_below(builder.write_layer()).unwrap();
                    builder.intern_raw(b"discarded").unwrap();
                    if commit_inner { Ok(()) } else { Err("inner") }
                });
                if !commit_inner {
                    assert_eq!(inner, Err("inner"));
                    assert_eq!(builder.snapshot_layout(), inner_layout);
                    assert_eq!(builder.published_snapshot(), inner_layers);
                    assert_eq!(builder.len(), 2);
                    assert_eq!(
                        builder.bytes(builder.view(retained).unwrap()).unwrap(),
                        b"retained-new-layer"
                    );
                    assert_eq!(builder.intern_raw(b"retained-new-layer").unwrap(), retained);
                }
                Err("outer")
            });
            assert_eq!(result, Err("outer"));
            assert_eq!(builder.snapshot_layout(), before);
            assert_eq!(builder.len(), 1);
            assert_eq!(builder.bytes(builder.view(old).unwrap()).unwrap(), b"old");
            assert_eq!(builder.intern_raw(b"old").unwrap(), old);
            assert_eq!(builder.freeze().unwrap().len(), 1);
        }
    }
}

#[test]
fn transaction_restores_layers_dropped_by_eviction() {
    let mut builder = LayeredSegmentBuilder::new();
    let zero = builder.intern_raw(b"zero").unwrap();
    builder.new_layer().unwrap();
    let one = builder.intern_raw(b"one").unwrap();
    builder.new_layer().unwrap();
    let two = builder.intern_raw(b"two").unwrap();
    let before = builder.published_snapshot();
    let result: std::result::Result<(), &str> = builder.try_transaction(|builder| {
        builder.evict_below(2).unwrap();
        assert!(builder.view(zero).is_err(), "the prefix is evicted");
        builder.intern_raw(b"discarded").unwrap();
        Err("stop")
    });
    assert_eq!(result, Err("stop"));
    assert_eq!(builder.published_snapshot(), before);
    assert_eq!(builder.len(), 3);
    assert_eq!(builder.bytes(builder.view(zero).unwrap()).unwrap(), b"zero");
    assert_eq!(builder.bytes(builder.view(one).unwrap()).unwrap(), b"one");
    assert_eq!(builder.bytes(builder.view(two).unwrap()).unwrap(), b"two");
    // The rejected intern must not survive the rollback.
    let store = builder.freeze().unwrap();
    assert_eq!(store.len(), 3);
}

#[test]
fn transaction_restores_one_removed_private_layer() {
    let mut builder = LayeredSegmentBuilder::new();
    builder.intern_raw(b"base").unwrap();
    let frontier = builder.seal_base().unwrap();
    let private = builder.intern_raw(b"private").unwrap();
    builder.new_layer().unwrap();
    let before = builder.published_snapshot();
    let result: std::result::Result<(), &str> = builder.try_transaction(|builder| {
        builder.remove_layer(frontier).unwrap();
        assert!(
            builder.view(private).is_err(),
            "the private layer is removed"
        );
        Err("stop")
    });
    assert_eq!(result, Err("stop"));
    assert_eq!(builder.published_snapshot(), before);
    assert_eq!(
        builder.bytes(builder.view(private).unwrap()).unwrap(),
        b"private"
    );
}

/// `node` scans every wire before it appends the node, so a freeze of a layer
/// built entirely from `node` calls has no grammar left to scan. Re-scanning
/// the same wire here would report 1.
#[test]
fn a_freeze_does_not_rescan_wires_node_already_proved() {
    use crate::segment_store::program::{
        ProgramBuilder, PromptItem, reset_wire_grammar_checks, wire_grammar_checks,
    };

    let mut builder = LayeredSegmentBuilder::new();
    let mut programs = ProgramBuilder::new();
    let first = builder
        .intern_raw(br#"{"role":"user","content":"first"}"#)
        .unwrap();
    let first_view = builder.view(first).unwrap();
    programs
        .node(None, &[PromptItem::Seg(first_view)], 1, 0, &builder)
        .unwrap();
    reset_wire_grammar_checks();
    builder.freeze_with_programs(&mut programs).unwrap();
    assert_eq!(
        wire_grammar_checks(),
        0,
        "node already scanned the wire it appended"
    );

    // A second layer appends one more message. The sealed first layer is an
    // immutable owner shared by `Arc`, and the appended layer carries its own
    // construction proof, so neither is scanned.
    let second = builder
        .intern_raw(br#"{"role":"user","content":"second"}"#)
        .unwrap();
    let second_view = builder.view(second).unwrap();
    programs
        .node(None, &[PromptItem::Seg(second_view)], 1, 0, &builder)
        .unwrap();
    reset_wire_grammar_checks();
    builder.freeze_with_programs(&mut programs).unwrap();
    assert_eq!(
        wire_grammar_checks(),
        0,
        "an appended layer carries its own grammar proof"
    );
}

/// A layer imported under caller-derived counts never read its payload bytes,
/// so only the freeze can prove its grammar — and only for the layer it
/// appended, never for a sealed one before it.
#[test]
fn successive_freezes_reprove_only_the_unproven_layers_they_appended() {
    use crate::segment_store::program::{
        OwnCounts, ProgramBuilder, PromptItem, reset_wire_grammar_checks, wire_grammar_checks,
    };
    use std::collections::HashMap;

    fn import(builder: &mut LayeredSegmentBuilder, programs: &mut ProgramBuilder, content: &[u8]) {
        let mut source = ProgramBuilder::new();
        let handle = builder.intern_raw(content).unwrap();
        let view = builder.view(handle).unwrap();
        let id = source
            .node(None, &[PromptItem::Seg(view)], 1, 0, builder)
            .unwrap();
        let source = source.finish();
        let counts = HashMap::from([(id, source.own_counts(id, builder).unwrap())]);
        // No proof: this witness exists to show the freeze scans a layer whose
        // import read no payload.
        let counts = OwnCounts::unproven(counts);
        programs
            .import_with_own_counts(&source, builder, Some(&counts))
            .unwrap();
    }

    let mut builder = LayeredSegmentBuilder::new();
    let mut programs = ProgramBuilder::new();
    import(
        &mut builder,
        &mut programs,
        br#"{"role":"user","content":"first"}"#,
    );
    reset_wire_grammar_checks();
    builder.freeze_with_programs(&mut programs).unwrap();
    assert_eq!(
        wire_grammar_checks(),
        1,
        "an imported layer never read its payload, so the freeze proves it"
    );

    import(
        &mut builder,
        &mut programs,
        br#"{"role":"user","content":"second"}"#,
    );
    reset_wire_grammar_checks();
    builder.freeze_with_programs(&mut programs).unwrap();
    assert_eq!(
        wire_grammar_checks(),
        1,
        "the sealed layer is not re-scanned on the next publication"
    );
}

/// A base arena's construction proof names the content writer it was proven
/// against. Frozen again with that writer, the proof is reused; frozen with any
/// other — even one layered over the same published content — the base layer is
/// scanned, because the proof is not evidence about that writer's bytes.
#[test]
fn a_base_layer_is_scanned_only_under_another_content_writer() {
    use crate::segment_store::program::{
        ProgramBuilder, PromptItem, reset_wire_grammar_checks, wire_grammar_checks,
    };

    let mut builder = LayeredSegmentBuilder::new();
    let mut programs = ProgramBuilder::new();
    let base_wire = builder
        .intern_raw(br#"{"role":"user","content":"base"}"#)
        .unwrap();
    let base_view = builder.view(base_wire).unwrap();
    programs
        .node(None, &[PromptItem::Seg(base_view)], 1, 0, &builder)
        .unwrap();
    builder.freeze_with_programs(&mut programs).unwrap();
    let base = programs.freeze_and_snapshot().unwrap();

    let mut same = ProgramBuilder::over(base.clone(), builder.write_layer()).unwrap();
    let added = builder
        .intern_raw(br#"{"role":"user","content":"added"}"#)
        .unwrap();
    let added_view = builder.view(added).unwrap();
    same.node(None, &[PromptItem::Seg(added_view)], 1, 0, &builder)
        .unwrap();
    reset_wire_grammar_checks();
    builder.freeze_with_programs(&mut same).unwrap();
    assert_eq!(
        wire_grammar_checks(),
        0,
        "the base layer was proven against this same writer"
    );

    let mut other = LayeredSegmentBuilder::over(Arc::new(builder.published_snapshot())).unwrap();
    let mut overlay = ProgramBuilder::over(base, other.write_layer()).unwrap();
    let added = other
        .intern_raw(br#"{"role":"user","content":"other"}"#)
        .unwrap();
    let added_view = other.view(added).unwrap();
    overlay
        .node(None, &[PromptItem::Seg(added_view)], 1, 0, &other)
        .unwrap();
    reset_wire_grammar_checks();
    other.freeze_with_programs(&mut overlay).unwrap();
    assert_eq!(
        wire_grammar_checks(),
        1,
        "the base layer is scanned for the new writer; the appended one is not"
    );
}

/// A construction proof is evidence only for the content store `node` read.
/// Here the program is appended against one store and frozen by another whose
/// identical view names a malformed wire, so the freeze must scan the layer and
/// refuse it rather than publish the malformed wire to the request path.
#[test]
fn a_construction_proof_is_not_trusted_by_a_different_content_store() {
    use crate::segment_store::program::{ProgramBuilder, PromptItem};

    let mut proven = LayeredSegmentBuilder::new();
    let good = proven.intern_raw(br#"{"x":1}"#).unwrap();
    let view = proven.view(good).unwrap();
    let mut programs = ProgramBuilder::new();
    programs
        .node(None, &[PromptItem::Seg(view)], 1, 0, &proven)
        .unwrap();

    let mut other = LayeredSegmentBuilder::new();
    let bad = other.intern_raw(br#"{"x":]}"#).unwrap();
    assert_eq!(
        other.view(bad).unwrap(),
        view,
        "the views collide by construction"
    );
    let error = other
        .freeze_with_programs(&mut programs)
        .expect_err("a malformed wire must not be published");
    assert!(
        error.to_string().contains("invalid compiled message"),
        "unexpected error: {error}"
    );
}

/// A content rollback rewinds the writer's cursors, so a later intern can take
/// a view the rolled-back body had assigned. A program node that survived the
/// rollback still names that view, but its construction proof read the old
/// bytes, so the writer must not vouch for it: the freeze scans and refuses the
/// malformed wire now at that view.
#[test]
fn a_content_rollback_voids_the_construction_proof() {
    use crate::segment_store::program::{ProgramBuilder, PromptItem};

    let mut builder = LayeredSegmentBuilder::new();
    let mut programs = ProgramBuilder::new();
    let mut proven = None;
    let rolled_back = builder.try_transaction(|builder| -> std::result::Result<(), ()> {
        let good = builder.intern_raw(br#"{"x":1}"#).unwrap();
        let view = builder.view(good).unwrap();
        programs
            .node(None, &[PromptItem::Seg(view)], 1, 0, builder)
            .unwrap();
        proven = Some(view);
        Err(())
    });
    assert!(rolled_back.is_err(), "the body fails by construction");

    let bad = builder.intern_raw(br#"{"x":]}"#).unwrap();
    assert_eq!(
        Some(builder.view(bad).unwrap()),
        proven,
        "the rollback lets the view be reused"
    );
    let error = builder
        .freeze_with_programs(&mut programs)
        .expect_err("a malformed wire must not be published");
    assert!(
        error.to_string().contains("invalid compiled message"),
        "unexpected error: {error}"
    );
}

/// A cloned writer is independent: it may intern different bytes at a view the
/// original assigned, so it never inherits the original's identity.
#[test]
fn a_cloned_content_writer_has_its_own_identity() {
    let builder = LayeredSegmentBuilder::new();
    let clone = builder.clone();
    assert!(builder.content_identity().is_some());
    assert_ne!(builder.content_identity(), clone.content_identity());
    assert_eq!(
        builder.published_snapshot().content_identity(),
        None,
        "a published snapshot makes no identity promise"
    );
}

/// A program rollback rewinds `next_layer`, so a later freeze reuses an ordinal
/// a rolled-back publication already recorded as proven. Production nests the
/// two transactions — `store.try_transaction(|s| programs.try_transaction(|p| ..))`
/// (`conversation.rs`, `agent_graph.rs`, `trie.rs`) — so this is the reachable
/// path, not a hypothetical one.
///
/// `ProgramBuilder::restore_transaction` must put the frontier back. With that
/// line removed the frontier still names the reused layer, the next freeze skips
/// it, and an unproven wire is published. This test fails in that case.
#[test]
fn a_rolled_back_program_transaction_reproves_the_reused_layer() {
    use crate::segment_store::program::{
        OwnCounts, ProgramBuilder, PromptItem, reset_wire_grammar_checks, wire_grammar_checks,
    };

    let mut builder = LayeredSegmentBuilder::new();
    let mut programs = ProgramBuilder::new();

    let first = builder
        .intern_raw(br#"{"role":"user","content":"first"}"#)
        .unwrap();
    let first_view = builder.view(first).unwrap();
    programs
        .node(None, &[PromptItem::Seg(first_view)], 1, 0, &builder)
        .unwrap();
    builder.freeze_with_programs(&mut programs).unwrap();

    // Nest the transactions the way production does: the program rollback rewinds
    // the ordinals while the content rollback removes what the body interned.
    let rolled_back = builder.try_transaction(|builder| {
        programs.try_transaction(|programs| -> std::result::Result<(), ()> {
            let second = builder
                .intern_raw(br#"{"role":"user","content":"second"}"#)
                .unwrap();
            let second_view = builder.view(second).unwrap();
            programs
                .node(None, &[PromptItem::Seg(second_view)], 1, 0, builder)
                .unwrap();
            builder.freeze_with_programs(programs).unwrap();
            Err(())
        })
    });
    assert!(rolled_back.is_err(), "the body fails by construction");

    // The program rollback rewound `next_layer`, so this node lands on the
    // ordinal the rolled-back publication had proven. It must be proven again.
    // Import it under caller-derived counts with no proof so the wire has no
    // construction proof and only the freeze can prove it.
    let third = builder
        .intern_raw(br#"{"role":"user","content":"third"}"#)
        .unwrap();
    let third_view = builder.view(third).unwrap();
    let mut source = ProgramBuilder::new();
    let source_id = source
        .node(None, &[PromptItem::Seg(third_view)], 1, 0, &builder)
        .unwrap();
    let source = source.finish();
    let counts = std::collections::HashMap::from([(
        source_id,
        source.own_counts(source_id, &builder).unwrap(),
    )]);
    let counts = OwnCounts::unproven(counts);
    programs
        .import_with_own_counts(&source, &builder, Some(&counts))
        .unwrap();
    reset_wire_grammar_checks();
    builder.freeze_with_programs(&mut programs).unwrap();
    assert_eq!(
        wire_grammar_checks(),
        1,
        "a layer that reuses a rolled-back ordinal must be proven again, not skipped"
    );
}

#[test]
fn transaction_restores_paired_eviction_of_content_and_programs() {
    use crate::segment_store::program::{ProgramBuilder, PromptItem};

    let mut builder = LayeredSegmentBuilder::new();
    let mut programs = ProgramBuilder::new();
    let zero = builder.intern_raw(b"zero").unwrap();
    let root = programs
        .node(None, &[PromptItem::Transcript(zero)], 0, 0, &builder)
        .unwrap();
    builder.freeze_with_programs(&mut programs).unwrap();
    let one = builder.intern_raw(b"one").unwrap();
    let tail = programs
        .node(Some(root), &[PromptItem::Transcript(one)], 0, 0, &builder)
        .unwrap();
    let before = builder.published_snapshot();
    let result: std::result::Result<(), &str> = builder.try_transaction(|builder| {
        programs.try_transaction(|programs| {
            let frontier = builder.write_layer().min(programs.write_layer());
            builder.evict_with_programs(programs, frontier).unwrap();
            assert!(programs.arena().node(root).is_err(), "the root is evicted");
            Err("stop")
        })
    });
    assert_eq!(result, Err("stop"));
    assert_eq!(builder.published_snapshot(), before);
    assert!(programs.arena().node(root).is_ok(), "the root is restored");
    assert!(programs.arena().node(tail).is_ok(), "the tail is restored");
    assert_eq!(builder.bytes(builder.view(zero).unwrap()).unwrap(), b"zero");
    assert_eq!(builder.bytes(builder.view(one).unwrap()).unwrap(), b"one");
}

#[test]
fn transaction_restores_the_open_chunk_a_body_sealed() {
    // A chunk target small enough that one intern overflows the open chunk, so
    // the body seals it and the rollback has to recover the retained bytes.
    let mut builder = LayeredSegmentBuilder::with_chunk_target(CHUNK_TARGET_BYTES).unwrap();
    let retained = builder.intern_raw(vec![b'r'; 1024]).unwrap();
    let result: std::result::Result<(), &str> = builder.try_transaction(|builder| {
        builder.intern_raw(vec![b'd'; CHUNK_TARGET_BYTES]).unwrap();
        Err("stop")
    });
    assert_eq!(result, Err("stop"));
    let view = builder.view(retained).unwrap();
    assert_eq!(builder.bytes(view).unwrap(), vec![b'r'; 1024].as_slice());
    let store = builder.freeze().unwrap();
    assert_eq!(store.len(), 1);
    assert_eq!(
        store.bytes(store.view(retained).unwrap()).unwrap(),
        vec![b'r'; 1024].as_slice()
    );
}

#[test]
fn imported_metadata_and_partial_views_preserve_every_exact_value() {
    let mut source = LayeredSegmentBuilder::new();
    let wire = source
        .intern_message("custom-role", b"{ \"id\":\"old\" }", [4_u32, 5])
        .unwrap();
    let ids = source
        .intern_token_ids_with_wire([0_u32, u32::MAX], b"[ 0,4294967295 ]")
        .unwrap();
    let trace = source
        .intern_trace_hash_ids([-4_i64, 0, i64::MAX], 128)
        .unwrap();
    let source = source.freeze().unwrap();
    let mut target = LayeredSegmentBuilder::new();
    target.intern_raw(b"unrelated").unwrap();
    let mut relocation = StoreRelocation::new();
    relocation.import_all(&source, &mut target).unwrap();
    let subview = source.view(wire).unwrap().slice(2..12).unwrap();
    assert_eq!(
        source.bytes(subview).unwrap(),
        target.bytes(relocation.view(subview).unwrap()).unwrap()
    );
    for handle in [wire, ids, trace] {
        let mapped = relocation.handle(handle).unwrap();
        assert_eq!(
            source.required_node(handle).unwrap().metadata,
            target.required_node(mapped).unwrap().metadata
        );
        assert_eq!(
            source.canonical_id(handle).unwrap(),
            target.canonical_id(mapped).unwrap()
        );
    }
    assert!(relocation.view(ByteView::from_parts(999, 0, 1)).is_err());
    let ContentMetadata::TraceHashIds {
        hash_ids,
        block_size,
    } = target
        .required_node(relocation.handle(trace).unwrap())
        .unwrap()
        .metadata
    else {
        panic!("typed trace metadata lost");
    };
    assert_eq!(hash_ids, [-4_i64, 0, i64::MAX]);
    assert_eq!(block_size, 128);
}

/// Adoption shares the staging payload instead of copying it, and still applies
/// the exact dedup a per-node import would.
#[test]
fn adoption_shares_payload_and_preserves_exact_dedup() {
    let mut source = LayeredSegmentBuilder::new();
    let shared = source
        .intern_message("user", b"{\"q\":1}", [7_u32, 8])
        .unwrap();
    let typed = source.intern_trace_hash_ids([-1_i64, 2], 64).unwrap();
    source.new_layer().unwrap();
    let raw = source.intern_raw(b"payload").unwrap();
    let source = source.freeze().unwrap();
    assert_eq!(source.len(), 3);

    // The target already owns one source node, so adoption must reuse it rather
    // than store a second copy.
    let mut target = LayeredSegmentBuilder::new();
    let existing = target
        .intern_message("user", b"{\"q\":1}", [7_u32, 8])
        .unwrap();
    let fingerprints = source
        .handles()
        .map(|handle| {
            let node = source.required_node(handle).unwrap();
            let bytes = node
                .bytes
                .map(|view| source.bytes(view))
                .transpose()
                .unwrap();
            target.content_fingerprint(node.metadata, bytes)
        })
        .collect::<Vec<_>>();
    let relocation = target
        .adopt_layers(&[AdoptionSource {
            store: &source,
            fingerprints: &fingerprints,
        }])
        .unwrap()
        .remove(0);

    // Exact dedup: the pre-existing node is reused and the other two are
    // adopted, so the target holds one node per distinct content value.
    assert_eq!(target.len(), 3);
    assert_eq!(target.handles().count(), 3);
    assert_eq!(relocation.handle(shared).unwrap(), existing);

    // Every source handle and view still resolves, and the adopted payload is
    // the same allocation rather than a copy.
    for handle in source.handles() {
        let mapped = relocation.handle(handle).unwrap();
        assert_eq!(
            source.required_node(handle).unwrap().metadata,
            target.required_node(mapped).unwrap().metadata
        );
        assert_eq!(
            source.canonical_id(handle).unwrap(),
            target.canonical_id(mapped).unwrap()
        );
        if let Some(view) = source.required_node(handle).unwrap().bytes {
            let mapped_view = relocation.view(view).unwrap();
            assert_eq!(
                source.bytes(view).unwrap(),
                target.bytes(mapped_view).unwrap()
            );
            if handle == shared {
                // A deduplicated node is readdressed to its owner, exactly as a
                // per-node import does, so equal content keeps one view.
                assert_eq!(mapped_view, target.view(existing).unwrap());
            } else {
                assert_eq!(
                    source.bytes(view).unwrap().as_ptr(),
                    target.bytes(mapped_view).unwrap().as_ptr(),
                    "adoption must share the staging chunk, not copy it"
                );
            }
        }
    }

    let frozen = target.freeze().unwrap();
    assert_eq!(frozen.len(), 3);
    assert_eq!(
        frozen
            .bytes(frozen.view(relocation.handle(raw).unwrap()).unwrap())
            .unwrap(),
        b"payload"
    );
    assert!(
        frozen
            .required_node(relocation.handle(typed).unwrap())
            .is_ok()
    );
}

/// Adoption must be indistinguishable from a per-node import, including the
/// cross-source dedup that decides which node owns a duplicated value.
#[test]
fn adoption_matches_a_per_node_import() {
    // Two staging stores that share one message, which is the shape a trace
    // merge has: each store is internally deduplicated, and the duplicate only
    // appears across stores.
    let mut first = LayeredSegmentBuilder::new();
    first.intern_message("user", b"{\"q\":1}", [7_u32]).unwrap();
    first.intern_raw(b"alpha").unwrap();
    let first = first.freeze().unwrap();

    let mut second = LayeredSegmentBuilder::new();
    second
        .intern_message("user", b"{\"q\":1}", [7_u32])
        .unwrap();
    second.intern_trace_hash_ids([1_i64, -2], 32).unwrap();
    let second = second.freeze().unwrap();

    let mut imported = LayeredSegmentBuilder::new();
    let mut import_first = StoreRelocation::new();
    import_first.import_all(&first, &mut imported).unwrap();
    let mut import_second = StoreRelocation::new();
    import_second.import_all(&second, &mut imported).unwrap();

    let mut adopted = LayeredSegmentBuilder::new();
    let fingerprints = |store: &LayeredSegmentStore| {
        store
            .handles()
            .map(|handle| {
                let node = store.required_node(handle).unwrap();
                let bytes = node
                    .bytes
                    .map(|view| store.bytes(view))
                    .transpose()
                    .unwrap();
                adopted.content_fingerprint(node.metadata, bytes)
            })
            .collect::<Vec<_>>()
    };
    let first_fingerprints = fingerprints(&first);
    let second_fingerprints = fingerprints(&second);
    let mut adopt_relocations = adopted
        .adopt_layers(&[
            AdoptionSource {
                store: &first,
                fingerprints: &first_fingerprints,
            },
            AdoptionSource {
                store: &second,
                fingerprints: &second_fingerprints,
            },
        ])
        .unwrap();

    assert_eq!(imported.len(), adopted.len());
    assert_eq!(imported.len(), 3, "one cross-source duplicate is collapsed");
    for (source, import_relocation, adopt_relocation) in [
        (&first, &import_first, adopt_relocations.remove(0)),
        (&second, &import_second, adopt_relocations.remove(0)),
    ] {
        for handle in source.handles() {
            let imported_handle = import_relocation.handle(handle).unwrap();
            let adopted_handle = adopt_relocation.handle(handle).unwrap();
            assert_eq!(
                imported.required_node(imported_handle).unwrap().metadata,
                adopted.required_node(adopted_handle).unwrap().metadata
            );
            assert_eq!(
                imported.canonical_id(imported_handle).unwrap(),
                adopted.canonical_id(adopted_handle).unwrap()
            );
            if let Some(view) = source.required_node(handle).unwrap().bytes {
                assert_eq!(
                    imported
                        .bytes(import_relocation.view(view).unwrap())
                        .unwrap(),
                    adopted.bytes(adopt_relocation.view(view).unwrap()).unwrap()
                );
            }
        }
    }
}

/// After `seal_base`, a later layer is private and `remove_layer` may drop it
/// while other layers stay live. Adoption must therefore not relocate a source
/// node onto a handle in such a layer, or the adopted layer would point at
/// content that does not resolve once that layer is removed.
#[test]
fn adoption_after_seal_base_is_refused() {
    // Once the base is sealed every later layer is private and `remove_layer`
    // may drop it while another stays live. Adoption both reads candidates
    // from and writes content into layers created during the call, so a later
    // source in the same batch could dedup against an earlier source's adopted
    // layer and take a relocation that dies with it. The combination is
    // refused rather than left to rest on an ordering invariant.
    let mut target = LayeredSegmentBuilder::new();
    target.intern_raw(b"base").unwrap();
    target.seal_base().unwrap();

    let mut source = LayeredSegmentBuilder::new();
    source.intern_raw(b"shared-wire").unwrap();
    let source = source.freeze().unwrap();
    let fingerprints = source
        .handles()
        .map(|handle| {
            let node = source.required_node(handle).unwrap();
            let bytes = node
                .bytes
                .map(|view| source.bytes(view))
                .transpose()
                .unwrap();
            target.content_fingerprint(node.metadata, bytes)
        })
        .collect::<Vec<_>>();

    let error = target
        .adopt_layers(&[AdoptionSource {
            store: &source,
            fingerprints: &fingerprints,
        }])
        .expect_err("adoption after seal_base must be refused");
    assert!(
        error.to_string().contains("after seal_base"),
        "unexpected error: {error}"
    );
}

/// A cross-store duplicate whose wire exceeds the standard chunk size must not
/// leave an unreferenced oversized chunk. Archive validation requires every
/// oversized chunk to be exactly one node's standalone allocation, so retaining
/// the discarded duplicate's chunk would make the merged store unarchivable.
#[test]
fn adoption_empties_an_unreferenced_oversized_chunk() {
    let wire = vec![b'x'; MAX_CHUNK_BYTES + 1];
    let mut first = LayeredSegmentBuilder::new();
    first.intern_raw(&wire).unwrap();
    let first = first.freeze().unwrap();
    let mut second = LayeredSegmentBuilder::new();
    second.intern_raw(&wire).unwrap();
    let second = second.freeze().unwrap();

    let mut target = LayeredSegmentBuilder::new();
    let fingerprints = |store: &LayeredSegmentStore| {
        store
            .handles()
            .map(|handle| {
                let node = store.required_node(handle).unwrap();
                let bytes = node
                    .bytes
                    .map(|view| store.bytes(view))
                    .transpose()
                    .unwrap();
                target.content_fingerprint(node.metadata, bytes)
            })
            .collect::<Vec<_>>()
    };
    let first_fingerprints = fingerprints(&first);
    let second_fingerprints = fingerprints(&second);
    let relocations = target
        .adopt_layers(&[
            AdoptionSource {
                store: &first,
                fingerprints: &first_fingerprints,
            },
            AdoptionSource {
                store: &second,
                fingerprints: &second_fingerprints,
            },
        ])
        .unwrap();

    // Cross-source dedup keeps one owner, so the second store's oversized chunk
    // is unreferenced after adoption.
    assert_eq!(target.len(), 1);
    let archive = crate::segment_store::SegmentStoreArchive::encode(&target).unwrap();
    let restored = crate::segment_store::SegmentStoreArchive::decode(&archive).unwrap();
    assert_eq!(restored.len(), 1);
    let second_handle = second.handles().next().unwrap();
    let mapped = relocations[1].handle(second_handle).unwrap();
    assert_eq!(
        restored.bytes(restored.view(mapped).unwrap()).unwrap(),
        wire
    );
}

#[test]
fn adoption_rejects_a_fingerprint_count_that_does_not_match_the_source() {
    let mut source = LayeredSegmentBuilder::new();
    source.intern_raw(b"one").unwrap();
    let source = source.freeze().unwrap();
    let mut target = LayeredSegmentBuilder::new();
    assert!(
        target
            .adopt_layers(&[AdoptionSource {
                store: &source,
                fingerprints: &[],
            }])
            .is_err()
    );
    assert_eq!(target.len(), 0);
}

/// A caller-supplied fingerprint is a candidate-bucket key, not an identity.
///
/// Importing under deliberately wrong fingerprints must still produce exactly
/// the right content; the only permitted consequence is a missed dedup, which
/// stores a second copy of each node.
#[test]
fn wrong_fingerprints_lose_dedup_but_never_corrupt_content() {
    let mut source = LayeredSegmentBuilder::new();
    source
        .intern_message("user", b"{\"q\":1}", [7_u32])
        .unwrap();
    source
        .intern_token_ids_with_wire([1_u32, 2], b"[1,2]")
        .unwrap();
    source.intern_raw(b"payload").unwrap();
    let source = source.freeze().unwrap();

    // A target that already holds the exact same content, so every source node
    // is a dedup candidate.
    let seeded_target = || {
        let mut target = LayeredSegmentBuilder::new();
        target
            .intern_message("user", b"{\"q\":1}", [7_u32])
            .unwrap();
        target
            .intern_token_ids_with_wire([1_u32, 2], b"[1,2]")
            .unwrap();
        target.intern_raw(b"payload").unwrap();
        target
    };

    // Correct fingerprints dedup every node against the seeded copy.
    let mut exact = seeded_target();
    let mut exact_relocation = StoreRelocation::new();
    exact_relocation.import_all(&source, &mut exact).unwrap();
    assert_eq!(exact.len(), source.len());

    // Invert each real fingerprint so no candidate bucket can match.
    let wrong = source
        .handles()
        .map(|handle| {
            let node = source.required_node(handle).unwrap();
            let bytes = node
                .bytes
                .map(|view| source.bytes(view))
                .transpose()
                .unwrap();
            !exact.content_fingerprint(node.metadata, bytes)
        })
        .collect::<Vec<_>>();

    let mut lossy = seeded_target();
    let mut lossy_relocation = StoreRelocation::new();
    lossy_relocation
        .import_all_with_fingerprints(&source, &mut lossy, &wrong)
        .unwrap();

    // Every dedup was missed, so the target holds a second copy of each node.
    assert_eq!(lossy.len(), source.len() * 2);
    for handle in source.handles() {
        let expected = source.required_node(handle).unwrap();
        let mapped = lossy_relocation.handle(handle).unwrap();
        let actual = lossy.required_node(mapped).unwrap();
        assert_eq!(expected.metadata, actual.metadata);
        assert_eq!(
            source.canonical_id(handle).unwrap(),
            lossy.canonical_id(mapped).unwrap()
        );
        match expected.bytes {
            Some(view) => assert_eq!(
                source.bytes(view).unwrap(),
                lossy.bytes(lossy.view(mapped).unwrap()).unwrap()
            ),
            None => assert!(actual.bytes.is_none()),
        }
    }
}

/// The fingerprint list is positional, so a short or long list is refused
/// before any node is imported.
#[test]
fn relocation_rejects_a_fingerprint_count_that_does_not_match_the_source() {
    let mut source = LayeredSegmentBuilder::new();
    source.intern_raw(b"one").unwrap();
    source.intern_raw(b"two").unwrap();
    let source = source.freeze().unwrap();
    let mut target = LayeredSegmentBuilder::new();
    let mut relocation = StoreRelocation::new();
    assert!(
        relocation
            .import_all_with_fingerprints(&source, &mut target, &[0_u64])
            .is_err()
    );
    assert_eq!(target.len(), 0);
    assert!(relocation.handle(Handle::from_parts(0, 0)).is_err());
}

#[test]
fn relocation_maps_a_subview_of_one_node_and_rejects_a_spanning_range() {
    let mut source = LayeredSegmentBuilder::new();
    let first = source.intern_raw(b"alpha").unwrap();
    let second = source.intern_raw(b"beta").unwrap();
    let source = source.freeze().unwrap();
    let first_view = source.view(first).unwrap();
    let second_view = source.view(second).unwrap();
    assert_eq!(first_view.chunk, second_view.chunk);
    assert_eq!(first_view.offset + first_view.len, second_view.offset);

    let mut target = LayeredSegmentBuilder::new();
    let mut relocation = StoreRelocation::new();
    relocation.import_all(&source, &mut target).unwrap();

    let mapped = relocation.view(first_view.slice(1..4).unwrap()).unwrap();
    assert_eq!(target.bytes(mapped).unwrap(), b"lph");
    assert_eq!(mapped.len(), 3);

    // A range that spans two imported nodes is contained by neither.
    let spanning = ByteView::from_parts(first_view.chunk, first_view.offset + 3, 4);
    assert!(relocation.view(spanning).is_err());
    // A range past the end of the last node is contained by none either.
    let past_end = ByteView::from_parts(second_view.chunk, second_view.offset + second_view.len, 1);
    assert!(relocation.view(past_end).is_err());
}

#[test]
fn four_workers_read_two_published_windows_while_writer_ingests_third() {
    let mut builder = LayeredSegmentBuilder::new();
    let first = (0..50)
        .map(|i| builder.intern_raw(format!("w0-{i}")).unwrap())
        .collect::<Vec<_>>();
    let window0 = builder.freeze_and_snapshot().unwrap();
    let second = (0..50)
        .map(|i| builder.intern_raw(format!("w1-{i}")).unwrap())
        .collect::<Vec<_>>();
    let window1 = builder.freeze_and_snapshot().unwrap();
    let mut readers = Vec::new();
    for index in 0..4 {
        let snapshot = if index < 2 {
            window0.clone()
        } else {
            window1.clone()
        };
        let handles = if index < 2 {
            first.clone()
        } else {
            second.clone()
        };
        readers.push(std::thread::spawn(move || {
            for handle in handles {
                assert!(
                    !snapshot
                        .bytes(snapshot.view(handle).unwrap())
                        .unwrap()
                        .is_empty()
                );
            }
        }));
    }
    for i in 0..50 {
        builder.intern_raw(format!("w2-{i}")).unwrap();
    }
    for reader in readers {
        reader.join().unwrap();
    }
    let all = builder.freeze().unwrap();
    assert_eq!(all.len(), 150);
    assert_eq!(window0.len(), 50);
    assert_eq!(window1.len(), 100);
}

#[test]
fn empty_publication_and_unknown_handles_are_checked() {
    let mut builder = LayeredSegmentBuilder::new();
    builder.new_layer().unwrap();
    assert_eq!(builder.write_layer(), 0);
    assert!(builder.freeze_and_snapshot().unwrap().is_empty());
    assert!(builder.required_node(Handle::from_parts(99, 0)).is_err());
    let mut a = LayeredSegmentBuilder::new();
    a.intern_raw(b"unrelated").unwrap();
    let h = a.intern_raw(b"exact").unwrap();
    let mut b = LayeredSegmentBuilder::new();
    let other = b.intern_raw(b"exact").unwrap();
    assert_eq!(a.canonical_id(h).unwrap(), b.canonical_id(other).unwrap());
}

/// A paired freeze that fails validation must leave both writers exactly as
/// they were: no layer consumed, no snapshot escaped, and both live tails still
/// resolvable. The rollback checkpoint is bounded (frozen high-water marks plus
/// the live tail), so this also pins that the cheap checkpoint restores the same
/// state the previous full clone did.
#[test]
fn freeze_with_programs_restores_both_writers_after_a_validation_failure() {
    use crate::segment_store::program::{ProgramBuilder, PromptItem};

    // A published writer holding a program root over its own content.
    let mut source = LayeredSegmentBuilder::new();
    let mut programs = ProgramBuilder::default();
    let first = source
        .intern_raw(br#"{"role":"user","content":"first"}"#)
        .unwrap();
    let first_root = programs
        .node(None, &[PromptItem::Transcript(first)], 0, 0, &source)
        .unwrap();
    let published = source.freeze_with_programs(&mut programs).unwrap();
    assert!(published.programs.node(first_root).is_ok());

    // A second root over content that only the source writer can reach.
    let second = source
        .intern_raw(br#"{"role":"user","content":"second"}"#)
        .unwrap();
    let second_root = programs
        .node(
            Some(first_root),
            &[PromptItem::Transcript(second)],
            0,
            0,
            &source,
        )
        .unwrap();

    // A target writer whose store cannot satisfy that program set.
    let mut target = LayeredSegmentBuilder::new();
    let decoy = target.intern_raw(b"decoy").unwrap();
    let target_layer = target.write_layer();
    let target_len = target.len();
    let program_layers = programs.arena().len();
    let program_layer = programs.write_layer();

    let error = target.freeze_with_programs(&mut programs).unwrap_err();
    assert!(
        matches!(
            error,
            SegmentError::UnknownHandle(_) | SegmentError::Validation(_)
        ),
        "a program set the paired store cannot satisfy must be refused, got {error:?}"
    );

    // Both writers are exactly as they were: the failed freeze consumed no
    // layer and left no residue in either live tail.
    assert_eq!(target.write_layer(), target_layer);
    assert_eq!(target.len(), target_len);
    assert!(
        target.node(decoy).is_some(),
        "the content live tail must survive rollback"
    );
    assert_eq!(programs.arena().len(), program_layers);
    assert_eq!(programs.write_layer(), program_layer);
    assert!(
        programs.arena().node(second_root).is_ok(),
        "the program live tail must survive rollback"
    );

    // The same program set publishes cleanly against the writer that does hold
    // the referenced content, proving the rollback left both writers usable.
    let pair = source.freeze_with_programs(&mut programs).unwrap();
    assert!(pair.programs.node(second_root).is_ok());
    assert!(pair.store.node(second).is_some());
}

/// Single-layer removal for lazily planned trees: one tree's layer goes while
/// the pinned base and another live tree's layer stay reachable, the removed
/// handles, byte views and program views resolve to nothing in the writer and
/// in every later snapshot, and the ordinal is never recycled.
#[test]
fn a_removed_layer_is_unreachable_while_the_base_and_other_layers_stay_live() {
    use crate::segment_store::program::{ProgramBuilder, PromptItem};

    let mut store = LayeredSegmentBuilder::new();
    let mut programs = ProgramBuilder::default();
    let system = store
        .intern_raw(br#"{"role":"system","content":"shared"}"#)
        .unwrap();
    let base_root = programs
        .node(None, &[PromptItem::Transcript(system)], 0, 0, &store)
        .unwrap();
    store.freeze_with_programs(&mut programs).unwrap();
    let frontier = store.seal_base().unwrap();
    programs.seal_base(frontier).unwrap();
    assert!(store.seal_base().is_err(), "the base seals once");

    // Two trees, each in its own private layer over the shared base.
    let mut tree = |text: &[u8]| {
        let layer = store.write_layer();
        let own = store.intern_raw(text).unwrap();
        let root = programs
            .node(
                Some(base_root),
                &[PromptItem::Transcript(own)],
                0,
                0,
                &store,
            )
            .unwrap();
        // Identical shared content dedups into the base, never a new layer.
        assert_eq!(
            store
                .intern_raw(br#"{"role":"system","content":"shared"}"#)
                .unwrap(),
            system
        );
        let snapshot = store.freeze_with_programs(&mut programs).unwrap();
        (layer, own, root, snapshot)
    };
    let (removed_layer, removed, removed_root, before) = tree(br#"{"role":"user","content":"a"}"#);
    let (kept_layer, kept, kept_root, _) = tree(br#"{"role":"user","content":"b"}"#);
    assert_ne!(removed_layer, kept_layer);
    let removed_view = store.view(removed).unwrap();

    store
        .remove_layer_with_programs(&mut programs, removed_layer)
        .unwrap();

    // The writer cannot reach any removed handle, byte view or program.
    assert!(store.node(removed).is_none());
    assert!(store.bytes(removed_view).is_err());
    assert!(store.shared(removed_view).is_err());
    assert!(programs.arena().node(removed_root).is_err());
    assert!(!store.handles().any(|handle| handle == removed));
    // Neither can a snapshot published after the removal.
    let after = store.freeze_with_programs(&mut programs).unwrap();
    assert!(after.store.node(removed).is_none());
    assert!(after.store.bytes(removed_view).is_err());
    assert!(after.programs.node(removed_root).is_err());
    // The base and the other live tree are untouched.
    assert!(after.store.node(system).is_some());
    assert!(after.store.node(kept).is_some());
    assert!(after.programs.node(base_root).is_ok());
    assert!(after.programs.node(kept_root).is_ok());
    assert_eq!(
        after.store.bytes(after.store.view(kept).unwrap()).unwrap(),
        br#"{"role":"user","content":"b"}"#
    );
    // A snapshot published before the removal keeps its own pin.
    assert!(before.store.node(removed).is_some());

    // Re-interning the removed content lands in a fresh layer: no stale
    // handle comes back and the removed ordinal is not recycled.
    let again = store
        .intern_raw(br#"{"role":"user","content":"a"}"#)
        .unwrap();
    assert_ne!(again, removed);
    assert!(again.layer() > kept_layer);

    // Base and repeat removals are refused; so is an unpublished ordinal.
    assert!(store.remove_layer(system.layer()).is_err());
    assert!(store.remove_layer(removed_layer).is_err());
    assert!(store.remove_layer(store.write_layer()).is_err());
}

/// After the base is sealed a private program may not name another private
/// layer, so removing one tree can never strand another tree's program.
#[test]
fn private_layers_never_share_content_or_programs_across_trees() {
    use crate::segment_store::program::{ProgramBuilder, PromptItem};

    let mut store = LayeredSegmentBuilder::new();
    let mut programs = ProgramBuilder::default();
    let frontier = store.seal_base().unwrap();
    programs.seal_base(frontier).unwrap();

    let first = store.intern_raw(b"same").unwrap();
    let first_root = programs
        .node(None, &[PromptItem::Transcript(first)], 0, 0, &store)
        .unwrap();
    store.freeze_with_programs(&mut programs).unwrap();

    // The same bytes in the next tree get their own handle, not the first's.
    let second = store.intern_raw(b"same").unwrap();
    assert_ne!(second.layer(), first.layer());
    // Naming the first tree's content or program from the second is refused.
    assert!(
        programs
            .node(None, &[PromptItem::Transcript(first)], 0, 0, &store)
            .is_err()
    );
    assert!(
        programs
            .node(
                Some(first_root),
                &[PromptItem::Transcript(second)],
                0,
                0,
                &store
            )
            .is_err()
    );
    // An identical program in the second tree is a fresh node, not a reuse.
    let second_root = programs
        .node(None, &[PromptItem::Transcript(second)], 0, 0, &store)
        .unwrap();
    assert_ne!(second_root, first_root);
}

/// A sealed writer never scans a private layer, so it publishes none of the
/// 16 B-per-node dedup index for one. A writer that adopts the snapshot has no
/// frontier of its own and probes every layer it holds, so adoption repairs
/// exactly the missing indexes — dedup across an adopted private layer still
/// resolves to the node that already holds those bytes.
#[test]
fn a_private_layer_carries_no_dedup_index_and_adoption_repairs_it() {
    let mut builder = LayeredSegmentBuilder::new();
    let base = builder.intern_raw(b"base").unwrap();
    let frontier = builder.seal_base().unwrap();
    let private = builder.intern_raw(b"private").unwrap();
    assert!(private.layer() >= frontier, "the second node is private");
    builder.new_layer().unwrap();

    let store = builder.published_snapshot();
    let slot = |ordinal| {
        store
            .layers
            .iter()
            .find(|slot| slot.ordinal == ordinal)
            .expect("the layer stays accessible")
    };
    assert!(
        !slot(base.layer()).content.index.is_empty(),
        "the pinned base keeps the index its own writer scans"
    );
    assert!(
        slot(private.layer()).content.index.is_empty(),
        "a private layer publishes no dedup index"
    );

    let mut adopter = LayeredSegmentBuilder::over(Arc::new(store)).unwrap();
    assert_eq!(
        adopter.intern_raw(b"private").unwrap(),
        private,
        "adoption repairs the private layer's index, so it still dedups"
    );
    assert_eq!(
        adopter.intern_raw(b"base").unwrap(),
        base,
        "the adopted base still dedups"
    );
}

/// Each layer's footprint is its own share of the store: the per-layer sizes
/// name every accessible layer, count its stored token IDs, and a removed
/// layer drops out of a later snapshot's footprints.
#[test]
fn layer_footprints_measure_each_accessible_layer() {
    let mut builder = LayeredSegmentBuilder::new();
    builder
        .intern_message("system", br#"{"role":"system"}"#, [1_u32, 2])
        .unwrap();
    let frontier = builder.seal_base().unwrap();
    builder
        .intern_message("user", br#"{"role":"user","content":"a"}"#, [3_u32, 4, 5])
        .unwrap();
    let tree = builder.publish_layer().unwrap().unwrap();
    assert!(tree >= frontier);

    let snapshot = builder.published_snapshot();
    let footprints: Vec<LayerFootprint> = snapshot.layer_footprints().collect();
    assert_eq!(
        footprints
            .iter()
            .map(|layer| layer.ordinal)
            .collect::<Vec<_>>(),
        [frontier - 1, tree]
    );
    assert_eq!(footprints[0].stored_tokens, 2);
    assert_eq!(footprints[1].stored_tokens, 3);
    assert!(footprints.iter().all(|layer| layer.nodes == 1));
    assert!(
        footprints
            .iter()
            .all(|layer| layer.retained_bytes.is_some_and(|bytes| bytes > 0))
    );

    builder.remove_layer(tree).unwrap();
    let after: Vec<u32> = builder
        .published_snapshot()
        .layer_footprints()
        .map(|layer| layer.ordinal)
        .collect();
    assert_eq!(after, [frontier - 1]);
    assert_eq!(
        snapshot.layer_footprints().count(),
        2,
        "an earlier snapshot keeps measuring the layer it pins"
    );
}

#[test]
fn canonical_token_array_matching_agrees_with_the_decoder() {
    for ids in [
        &[0_u32][..],
        &[1, 2, 3][..],
        &[0, 7, u32::MAX][..],
        &[10, 100, 1_000, 10_000][..],
    ] {
        let canonical = serde_json::to_vec(ids).unwrap();
        assert!(canonical_token_array_matches(ids, &canonical), "{ids:?}");
        assert!(validate_token_array(ids, &canonical).is_ok(), "{ids:?}");
    }
    // A valid but non-canonical rendering is still accepted, by decoding it.
    assert!(!canonical_token_array_matches(&[1, 2], b"[1, 2]"));
    assert!(validate_token_array(&[1, 2], b"[1, 2]").is_ok());
    // A canonical rendering of different IDs is refused on both paths.
    assert!(!canonical_token_array_matches(&[1, 2], b"[1,3]"));
    assert!(validate_token_array(&[1, 2], b"[1,3]").is_err());
}

#[test]
fn derived_token_array_wire_is_the_canonical_serialization() {
    let ids = [0_u32, 7, 4_294_967_295];
    let canonical = serde_json::to_vec(&ids).unwrap();
    let mut builder = LayeredSegmentBuilder::new();
    let derived = builder.intern_token_ids(ids).unwrap();
    assert_eq!(
        builder.bytes(builder.view(derived).unwrap()).unwrap(),
        canonical.as_slice(),
        "the derived wire must stay byte-identical to the canonical array"
    );
    // Interning the same IDs with that exact wire is the same node, so the
    // fast path cannot diverge from the validated path.
    assert_eq!(
        derived,
        builder.intern_token_ids_with_wire(ids, &canonical).unwrap()
    );
    let error = builder.intern_token_ids([] as [u32; 0]).unwrap_err();
    assert!(
        matches!(
            &error,
            SegmentError::Validation(message)
                if message == "token array must be nonempty and equal its authoritative IDs"
        ),
        "{error}"
    );
}

/// The published-layer pre-filter may only skip a probe it can prove is
/// useless. Content that already exists in a frozen base must still resolve to
/// its original handle when it is interned again over that base.
#[test]
fn frozen_base_filter_never_hides_shared_content() {
    let mut base = LayeredSegmentBuilder::new();
    let first = base.intern_raw(b"shared-content").unwrap();
    let base: std::sync::Arc<dyn SegmentStore> = std::sync::Arc::new(base.freeze().unwrap());

    let mut over = LayeredSegmentBuilder::over(base).unwrap();
    assert_eq!(first, over.intern_raw(b"shared-content").unwrap());
    let fresh = over.intern_raw(b"new-content").unwrap();
    assert_ne!(first, fresh);
}

/// The import path validates the same set of wires it always did.
///
/// The element-by-element comparison replaces a materialised `Vec<u32>`, so this
/// pins the acceptance set: canonical and whitespace-padded arrays that equal
/// the authoritative IDs are accepted, and every unequal length, unequal
/// element, non-`u32`, non-array and trailing-data shape is refused.
#[test]
fn token_array_validation_accepts_exactly_the_arrays_it_compares() {
    let ids = [0_u32, 1, 4_294_967_295];
    for wire in [
        b"[0,1,4294967295]".as_slice(),
        b" [ 0, 1 ,4294967295 ]\n",
        b"[0,1,4294967295] ",
    ] {
        validate_token_array(&ids, wire).unwrap_or_else(|error| panic!("{wire:?}: {error}"));
    }
    for wire in [
        b"[]".as_slice(),
        b"[ ]",
        b"[0,1]",
        b"[0,1,4294967295,0]",
        b"[0,1,4294967294]",
        b"[0,1,0]",
        b"[-1]",
        b"[4294967296]",
        b"[1.5]",
        b"[1e2]",
        b"[true]",
        b"[\"1\"]",
        b"[null]",
        b"[[1]]",
        b"[1,]",
        b"{}",
        b"1",
        b"",
        b"[0,1,4294967295] trailing",
    ] {
        assert!(
            validate_token_array(&ids, wire).is_err(),
            "{wire:?} must be refused"
        );
    }
    // An empty authoritative array is refused even when the wire is a valid
    // empty array, matching the local interning path.
    assert!(validate_token_array(&[], b"[]").is_err());
    assert!(validate_token_array(&[], b"[0]").is_err());
}

/// The published-array policy keeps a small growth tail and copies only when
/// the tail is a meaningful fraction of the array. A full array is never
/// copied, and a large tail is reclaimed exactly.
#[test]
fn published_arrays_shrink_only_when_slack_is_worth_a_copy() {
    // A full array has no slack, so there is nothing to reclaim and no copy.
    let mut full = Vec::with_capacity(4096);
    let full_capacity = full.capacity();
    full.extend(0_u32..u32::try_from(full_capacity).unwrap());
    shrink_if_slack_warrants(&mut full);
    assert_eq!(
        full.capacity(),
        full_capacity,
        "a full array must not be copied"
    );

    // A one-element tail is below one sixteenth of the array: keep it rather
    // than copying the whole array to reclaim one slot.
    let mut tight = Vec::with_capacity(4096);
    let tight_capacity = tight.capacity();
    tight.extend(0_u32..u32::try_from(tight_capacity - 1).unwrap());
    shrink_if_slack_warrants(&mut tight);
    assert_eq!(
        tight.capacity(),
        tight_capacity,
        "a bounded tail must not be copied"
    );

    // A large tail is worth the copy, and the copy lands exactly at the length.
    let mut slack = Vec::with_capacity(4096);
    slack.push(0_u32);
    shrink_if_slack_warrants(&mut slack);
    assert_eq!(slack.capacity(), slack.len());
}

/// Publication reclaims a packed array's growth slack only when the copy is
/// worth it, and never changes the array's content.
#[test]
fn publish_bounds_typed_array_slack_and_preserves_tokens() {
    let mut builder = LayeredSegmentBuilder::new();
    // Many small appends grow the packed token array geometrically, leaving a
    // capacity tail that an unconditional `shrink_to_fit` would copy.
    for index in 0..300_u32 {
        builder
            .intern_message("user", br#"{"role":"user"}"#, [index, index + 1])
            .unwrap();
    }
    let before = builder.current.content.tokens.as_slice().to_vec();
    let before_capacity = builder.current.content.tokens.as_vec().capacity();
    assert!(
        before_capacity > before.len(),
        "the fixture must leave growth slack to exercise the policy"
    );

    let store = builder.freeze().unwrap();
    let layer = &store.layers[0].content;
    assert_eq!(
        layer.tokens.as_slice(),
        before.as_slice(),
        "publication must preserve the packed token content"
    );
    let len = layer.tokens.len();
    let capacity = layer.tokens.as_vec().capacity();
    let slack = capacity.saturating_sub(len);
    assert!(
        slack <= len / SEAL_SLACK_DIVISOR,
        "retained slack {slack} exceeds the bounded tail for {len} tokens"
    );
    if capacity != before_capacity {
        assert_eq!(
            capacity, len,
            "a reallocation must land exactly at the published length"
        );
    }
}

/// A staging writer layered over a shared base adopts only the layers it created.
///
/// Adopting it whole would re-walk the base once per staging writer, which is
/// what made a 128-shard merge quadratic in the base. The owned form must still
/// resolve every base handle and view — to itself, because the adopting writer
/// holds the same base — and must still refuse a reference it neither imported
/// nor can prove is base content.
#[test]
fn owned_adoption_skips_the_shared_base_and_maps_it_to_itself() {
    let mut base = LayeredSegmentBuilder::new();
    let base_raw = base.intern_raw(b"base-raw").unwrap();
    let base_message = base.intern_message("user", b"{\"b\":1}", [1_u32]).unwrap();
    let base: Arc<dyn SegmentStore> = Arc::new(base.freeze().unwrap());

    let mut first = LayeredSegmentBuilder::over(Arc::clone(&base)).unwrap();
    let owned_layer = first.write_layer();
    let first_owned = first.intern_raw(b"shared-owned").unwrap();
    let first = first.freeze().unwrap();

    let mut second = LayeredSegmentBuilder::over(Arc::clone(&base)).unwrap();
    assert_eq!(second.write_layer(), owned_layer);
    let second_duplicate = second.intern_raw(b"shared-owned").unwrap();
    let second_owned = second.intern_raw(b"second-owned").unwrap();
    let second = second.freeze().unwrap();

    let mut merged = LayeredSegmentBuilder::over(Arc::clone(&base)).unwrap();
    let fingerprints = |store: &LayeredSegmentStore| {
        store
            .owned_handles(owned_layer)
            .map(|handle| {
                let node = store.required_node(handle).unwrap();
                let bytes = node
                    .bytes
                    .map(|view| store.bytes(view))
                    .transpose()
                    .unwrap();
                merged.content_fingerprint(node.metadata, bytes)
            })
            .collect::<Vec<_>>()
    };
    let first_fingerprints = fingerprints(&first);
    let second_fingerprints = fingerprints(&second);
    assert_eq!(first_fingerprints.len(), 1);
    assert_eq!(second_fingerprints.len(), 2);

    let relocations = merged
        .adopt_owned_layers(&[
            OwnedAdoptionSource {
                store: &first,
                fingerprints: &first_fingerprints,
                first_owned_layer: owned_layer,
            },
            OwnedAdoptionSource {
                store: &second,
                fingerprints: &second_fingerprints,
                first_owned_layer: owned_layer,
            },
        ])
        .unwrap();

    // Base plus the two distinct owned values; the duplicate is not stored twice.
    assert_eq!(merged.len(), base.len() + 2);

    // Base handles and views map to themselves in every relocation.
    for relocation in &relocations {
        assert_eq!(relocation.handle(base_raw).unwrap(), base_raw);
        assert_eq!(relocation.handle(base_message).unwrap(), base_message);
        for handle in [base_raw, base_message] {
            let view = base.required_node(handle).unwrap().bytes.unwrap();
            assert_eq!(relocation.view(view).unwrap(), view);
        }
    }

    // Equal content across staging writers shares one owner. The handle values
    // can coincide with the staging writer's own numbering (both are the first
    // node of the same layer ordinal), so identity is asserted on the content.
    let first_mapped = relocations[0].handle(first_owned).unwrap();
    assert_eq!(
        relocations[1].handle(second_duplicate).unwrap(),
        first_mapped
    );
    assert_eq!(
        merged.bytes(merged.view(first_mapped).unwrap()).unwrap(),
        b"shared-owned"
    );
    let second_mapped = relocations[1].handle(second_owned).unwrap();
    assert_eq!(
        merged.bytes(merged.view(second_mapped).unwrap()).unwrap(),
        b"second-owned"
    );

    // A reference that is neither imported nor base content is still refused.
    assert!(relocations[0].handle(second_owned).is_err());
    let second_view = second.required_node(second_owned).unwrap().bytes.unwrap();
    assert!(relocations[0].view(second_view).is_err());
}

/// Every owned-adoption guard is an error contract, pinned like the sibling
/// [`LayeredSegmentBuilder::adopt_layers`] guards.
///
/// The frontier guard is the one a release build cannot otherwise catch: a
/// `first_owned_layer` above the base's own yields fewer owned handles, so the
/// fingerprint count matches the shorter walk and the content between the true
/// and the claimed frontier would be dropped without an error.
#[test]
fn owned_adoption_refuses_a_frontier_count_or_seal_that_breaks_its_contract() {
    let mut base_writer = LayeredSegmentBuilder::new();
    base_writer.intern_raw(b"base").unwrap();
    let base: Arc<dyn SegmentStore> = Arc::new(base_writer.freeze().unwrap());
    let owned_layer = base.snapshot_layout().next_layer;

    let mut staging = LayeredSegmentBuilder::over(Arc::clone(&base)).unwrap();
    staging.intern_raw(b"one").unwrap();
    staging.intern_raw(b"two").unwrap();
    let staging = staging.freeze().unwrap();
    let fingerprints = {
        let scratch = LayeredSegmentBuilder::over(Arc::clone(&base)).unwrap();
        staging
            .owned_handles(owned_layer)
            .map(|handle| {
                let node = staging.required_node(handle).unwrap();
                let bytes = node
                    .bytes
                    .map(|view| staging.bytes(view))
                    .transpose()
                    .unwrap();
                scratch.content_fingerprint(node.metadata, bytes)
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(fingerprints.len(), 2);

    // A frontier above the base's own shortens the owned walk to nothing, so
    // the fingerprint count cannot catch it; only the frontier check can.
    let mut merged = LayeredSegmentBuilder::over(Arc::clone(&base)).unwrap();
    let error = merged
        .adopt_owned_layers(&[OwnedAdoptionSource {
            store: &staging,
            fingerprints: &[],
            first_owned_layer: owned_layer + 1,
        }])
        .unwrap_err();
    assert!(
        matches!(
            &error,
            SegmentError::Validation(message)
                if message == "first_owned_layer must be the first layer above the shared base"
        ),
        "a frontier that is not the base's own must be refused, got {error:?}"
    );
    assert_eq!(
        merged.len(),
        base.len(),
        "a refused adoption must not publish source content"
    );

    // A fingerprint count that does not match the owned walk.
    let error = merged
        .adopt_owned_layers(&[OwnedAdoptionSource {
            store: &staging,
            fingerprints: &fingerprints[..1],
            first_owned_layer: owned_layer,
        }])
        .unwrap_err();
    assert!(
        matches!(
            &error,
            SegmentError::Validation(message)
                if message == "one fingerprint is required for every owned source node"
        ),
        "a short fingerprint vector must be refused, got {error:?}"
    );

    // An adopted layer is private and may be removed, so adoption after
    // `seal_base` is refused even when the contract is otherwise satisfied.
    let mut sealed = LayeredSegmentBuilder::over(Arc::clone(&base)).unwrap();
    sealed.seal_base().unwrap();
    let error = sealed
        .adopt_owned_layers(&[OwnedAdoptionSource {
            store: &staging,
            fingerprints: &fingerprints,
            first_owned_layer: owned_layer,
        }])
        .unwrap_err();
    assert!(
        matches!(
            &error,
            SegmentError::Validation(message)
                if message.starts_with("adoption is not supported after seal_base")
        ),
        "adoption after seal_base must be refused, got {error:?}"
    );
}

/// A relocation produced by adopting a source that created no nodes still
/// belongs to that source.
///
/// Its handle map is empty, so the `handles.is_empty()` reuse guard alone let a
/// second import run on it and keep the first source's `identity_below`
/// frontier — which maps base references to themselves in whichever store the
/// second import happened to build.
#[test]
fn owned_adoption_rejects_reusing_a_node_less_relocation() {
    let mut base_writer = LayeredSegmentBuilder::new();
    let base_raw = base_writer.intern_raw(b"base").unwrap();
    let base: Arc<dyn SegmentStore> = Arc::new(base_writer.freeze().unwrap());
    let owned_layer = base.snapshot_layout().next_layer;
    let empty = LayeredSegmentBuilder::over(Arc::clone(&base))
        .unwrap()
        .freeze()
        .unwrap();

    let mut merged = LayeredSegmentBuilder::over(Arc::clone(&base)).unwrap();
    let mut relocation = merged
        .adopt_owned_layers(&[OwnedAdoptionSource {
            store: &empty,
            fingerprints: &[],
            first_owned_layer: owned_layer,
        }])
        .unwrap()
        .pop()
        .unwrap();
    // No handles were imported, but the base frontier is recorded and resolves
    // a base reference to itself.
    assert_eq!(relocation.handle(base_raw).unwrap(), base_raw);

    let mut target = LayeredSegmentBuilder::new();
    assert!(
        relocation.import_all(base.as_ref(), &mut target).is_err(),
        "a relocation that already belongs to a source must not be reused"
    );
    assert!(
        relocation
            .import_all_with_fingerprints(base.as_ref(), &mut target, &[0])
            .is_err(),
        "the fingerprint form must refuse the same reuse"
    );
    assert_eq!(
        target.len(),
        0,
        "a refused re-import must not adopt any content"
    );
}

#[test]
fn view_layer_reports_the_owning_ordinal_and_refuses_a_view_outside_its_chunk() {
    // `view_layer` resolves the owning layer once and validates against it, so
    // the ordinal it returns must be the layer that owns the chunk and a view
    // naming a chunk the store does not hold must be refused as `bad_view`
    // rather than surfacing some other error.
    let mut builder = LayeredSegmentBuilder::new();
    let first = builder.intern_raw(b"first").unwrap();
    builder.new_layer().unwrap();
    let second = builder.intern_raw(b"second").unwrap();
    let store = builder.freeze().unwrap();

    assert_eq!(store.view_layer(store.view(first).unwrap()).unwrap(), 0);
    assert_eq!(store.view_layer(store.view(second).unwrap()).unwrap(), 1);

    let error = store
        .view_layer(ByteView::from_parts(u32::MAX, 0, 1))
        .unwrap_err();
    assert!(
        matches!(
            &error,
            SegmentError::Validation(message)
                if message == "byte view is outside its accessible chunk"
        ),
        "a view naming a chunk the store does not hold must be refused as bad_view, got {error:?}"
    );

    // A view inside a chunk the store *does* hold, whose range runs past that
    // chunk's end, must also be refused. `chunk_layer` succeeds here, so this
    // exercises the range check rather than the not-found path — without it a
    // dropped `slot.bytes(view)?` would leave every assertion above green.
    let good = store.view(first).unwrap();
    let error = store
        .view_layer(ByteView::from_parts(good.chunk, 0, u32::MAX))
        .unwrap_err();
    assert!(
        matches!(
            &error,
            SegmentError::Validation(message)
                if message == "byte view is outside its accessible chunk"
        ),
        "a view whose range runs past its chunk must be refused as bad_view, got {error:?}"
    );
}

#[test]
fn builder_view_layer_dispatches_a_frozen_chunk_to_its_layer_and_the_open_chunk_to_the_write_layer()
{
    // The builder holds a frozen store plus an open write layer, and the two
    // branches must report the frozen chunk's ordinal and `write_layer()`
    // respectively — the dispatch is on `next_chunk`, not on the view.
    let mut builder = LayeredSegmentBuilder::new();
    let frozen = builder.intern_raw(b"frozen").unwrap();
    builder.new_layer().unwrap();
    let open = builder.intern_raw(b"open").unwrap();

    assert_eq!(
        builder.view_layer(builder.view(frozen).unwrap()).unwrap(),
        0
    );
    assert_eq!(
        builder.view_layer(builder.view(open).unwrap()).unwrap(),
        builder.write_layer()
    );

    let error = builder
        .view_layer(ByteView::from_parts(u32::MAX, 0, 1))
        .unwrap_err();
    assert!(
        matches!(
            &error,
            SegmentError::Validation(message)
                if message == "byte view is outside its accessible chunk"
        ),
        "a view naming a chunk the builder does not hold must be refused as bad_view, got {error:?}"
    );
}
