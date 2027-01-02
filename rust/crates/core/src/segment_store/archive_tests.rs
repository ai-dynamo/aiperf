// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! V2 archives retain exact typed content, views and limits while refusing old formats.

use super::*;
use crate::model::exchange::endpoint::Handle;
use crate::segment_store::LayeredSegmentBuilder;

fn complete_layered_store() -> LayeredSegmentStore {
    let mut builder = LayeredSegmentBuilder::new();
    builder
        .intern_message(
            "system",
            b"{ \"role\":\"system\",\"content\":\"system\" }",
            [11_u32, 12],
        )
        .unwrap();
    builder.intern_text("user", b"plain text", 2).unwrap();
    builder.intern_raw(b"{\"raw\":true}").unwrap();
    builder.new_layer().unwrap();
    builder
        .intern_token_ids_with_wire([0_u32, 1, 2, u32::MAX], b"[ 0,1, 2,4294967295 ]")
        .unwrap();
    builder
        .intern_media(MediaKind::Video, b"\x00video\xff")
        .unwrap();
    builder
        .intern_trace_hash_ids([-4_i64, 0, i64::MAX], 128)
        .unwrap();
    builder.freeze().unwrap()
}
fn repair_footer(bytes: &mut [u8]) {
    let end = bytes.len() - FOOTER_BYTES;
    let hash = blake3::hash(&bytes[..end]);
    bytes[end..].copy_from_slice(hash.as_bytes());
}

#[test]
fn round_trip_preserves_every_kind_typed_array_layer_handle_and_exact_view() {
    let original = complete_layered_store();
    let bytes = SegmentStoreArchive::encode(&original).unwrap();
    let decoded = SegmentStoreArchive::decode(&bytes).unwrap();
    assert_eq!(decoded, original);
    assert_eq!(decoded.snapshot_layout(), original.snapshot_layout());
    for handle in original.handles() {
        assert_eq!(
            decoded.required_node(handle).unwrap().metadata,
            original.required_node(handle).unwrap().metadata
        );
        assert_eq!(
            decoded.canonical_id(handle).unwrap(),
            original.canonical_id(handle).unwrap()
        );
        assert_eq!(
            decoded.required_node(handle).unwrap().bytes,
            original.required_node(handle).unwrap().bytes
        );
    }
    let ids = Handle::from_parts(1, 0);
    assert_eq!(
        decoded.required_node(ids).unwrap().token_ids(),
        Some(&[0, 1, 2, u32::MAX][..])
    );
    assert_eq!(
        decoded.bytes(decoded.view(ids).unwrap()).unwrap(),
        b"[ 0,1, 2,4294967295 ]"
    );
    let ContentMetadata::TraceHashIds {
        hash_ids,
        block_size,
    } = decoded
        .required_node(Handle::from_parts(1, 2))
        .unwrap()
        .metadata
    else {
        panic!("trace kind changed");
    };
    assert_eq!(hash_ids, [-4_i64, 0, i64::MAX]);
    assert_eq!(block_size, 128);
    assert_eq!(SegmentStoreArchive::encode(&decoded).unwrap(), bytes);
}

#[test]
fn decode_rejects_corrupt_truncated_v1_and_unknown_versions() {
    let bytes = SegmentStoreArchive::encode(&complete_layered_store()).unwrap();
    assert!(SegmentStoreArchive::decode(&bytes[..bytes.len() - 1]).is_err());
    let mut corrupt = bytes.clone();
    corrupt[24] ^= 0x80;
    assert!(SegmentStoreArchive::decode(&corrupt).is_err());
    for version in [0_u32, 1, 3, u32::MAX] {
        let mut incompatible = bytes.clone();
        incompatible[8..12].copy_from_slice(&version.to_le_bytes());
        repair_footer(&mut incompatible);
        let error = SegmentStoreArchive::decode(&incompatible)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("unsupported archive format version"),
            "{error}"
        );
    }
}

#[test]
fn decode_and_encode_enforce_limits_before_materializing_owned_content() {
    let store = complete_layered_store();
    let bytes = SegmentStoreArchive::encode(&store).unwrap();
    for limits in [
        SegmentStoreArchiveLimits {
            max_archive_bytes: bytes.len() - 1,
            ..Default::default()
        },
        SegmentStoreArchiveLimits {
            max_layers: 1,
            ..Default::default()
        },
        SegmentStoreArchiveLimits {
            max_segments: 5,
            ..Default::default()
        },
        SegmentStoreArchiveLimits {
            max_chunks: 1,
            ..Default::default()
        },
        SegmentStoreArchiveLimits {
            max_segment_payload_bytes: 1,
            ..Default::default()
        },
        SegmentStoreArchiveLimits {
            max_total_payload_bytes: 1,
            ..Default::default()
        },
    ] {
        assert!(SegmentStoreArchive::decode_with_limits(&bytes, limits).is_err());
        assert!(SegmentStoreArchive::encode_with_limits(&store, limits).is_err());
    }
    assert!(
        SegmentStoreArchive::decode_with_limits(
            &bytes,
            SegmentStoreArchiveLimits {
                max_archive_bytes: bytes.len(),
                ..Default::default()
            }
        )
        .is_ok()
    );
}

#[test]
fn structural_corruption_is_refused_even_with_repaired_integrity_hash() {
    let bytes = SegmentStoreArchive::encode(&complete_layered_store()).unwrap();
    // Header high-water marks cannot put actual layers/chunks out of range.
    for range in [12..16, 16..20] {
        let mut bad = bytes.clone();
        bad[range].fill(0);
        repair_footer(&mut bad);
        assert!(SegmentStoreArchive::decode(&bad).is_err());
    }
    let mut bad = bytes.clone();
    bad[24..32].copy_from_slice(&u64::MAX.to_le_bytes());
    repair_footer(&mut bad);
    assert!(SegmentStoreArchive::decode(&bad).is_err());
    // First layer starts at header offset 32: ordinal, chunk-start, chunk-end.
    let mut bad = bytes.clone();
    bad[36..40].copy_from_slice(&u32::MAX.to_le_bytes());
    repair_footer(&mut bad);
    assert!(SegmentStoreArchive::decode(&bad).is_err());
    let mut bad = bytes;
    bad[48..56].copy_from_slice(&u64::MAX.to_le_bytes());
    repair_footer(&mut bad);
    assert!(SegmentStoreArchive::decode(&bad).is_err());
}

#[test]
fn packed_range_and_token_wire_corruption_are_refused_before_index_rebuild() {
    let store = complete_layered_store();
    let mut invalid_range = store.clone();
    Arc::make_mut(&mut invalid_range.layers[0].content).nodes[0].bytes =
        Some(ByteView::from_parts(0, u32::MAX, 1));
    assert!(SegmentStoreArchive::encode(&invalid_range).is_err());
    let mut invalid_ids = store.clone();
    Arc::make_mut(&mut invalid_ids.layers[1].content)
        .tokens
        .open_mut()[0] = 99;
    assert!(SegmentStoreArchive::encode(&invalid_ids).is_err());
    let mut bad_block = store.clone();
    Arc::make_mut(&mut bad_block.layers[1].content).nodes[2].scalar = 0;
    assert!(SegmentStoreArchive::encode(&bad_block).is_err());
    let mut wrong_kind = store;
    Arc::make_mut(&mut wrong_kind.layers[0].content).nodes[0].kind = ContentKind::TraceHashIds;
    assert!(SegmentStoreArchive::encode(&wrong_kind).is_err());
}

#[test]
fn evicted_gaps_round_trip_without_recycling_highwater_or_copying_surviving_chunks() {
    let mut builder = LayeredSegmentBuilder::new();
    builder.intern_raw(b"old").unwrap();
    builder.new_layer().unwrap();
    let retained = builder.intern_raw(b"retained").unwrap();
    builder.new_layer().unwrap();
    builder.evict_below(1).unwrap();
    let store = builder.freeze().unwrap();
    let layout = store.snapshot_layout();
    let restored =
        SegmentStoreArchive::decode(&SegmentStoreArchive::encode(&store).unwrap()).unwrap();
    assert_eq!(restored.snapshot_layout(), layout);
    assert!(restored.node(Handle::new(0)).is_none());
    assert_eq!(
        restored.bytes(restored.view(retained).unwrap()).unwrap(),
        b"retained"
    );
    let mut overlay = LayeredSegmentBuilder::over(Arc::new(restored)).unwrap();
    let fresh = overlay.intern_raw(b"old").unwrap();
    assert!(fresh.layer() >= layout.next_layer);
    assert!(overlay.view(fresh).unwrap().chunk >= layout.next_chunk);
}

#[test]
fn mutable_archive_encode_refuses_implicit_freeze_or_preparation_copy() {
    let mut builder = LayeredSegmentBuilder::new();
    builder.intern_raw(b"mutable").unwrap();
    assert!(SegmentStoreArchive::encode(&builder).is_err());
    let frozen = builder.freeze_and_snapshot().unwrap();
    assert!(SegmentStoreArchive::encode(frozen.as_ref()).is_ok());
}
