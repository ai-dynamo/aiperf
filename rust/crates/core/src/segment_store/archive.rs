// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Checked v2 packed-chunk archives; v1 and implicit content renumbering are refused.

use crate::segment_store::error::{SegmentError, SegmentResult as Result};
use crate::segment_store::layered::{
    ContentLayer, FingerprintKey, LayerSlot, LayeredSegmentStore, MAX_CHUNK_BYTES, NodeRecord,
    validate_token_array,
};
use crate::segment_store::program::ByteView;
use crate::segment_store::segment::{
    ContentKind, ContentMetadata, MediaKind, SegmentStore, SnapshotLayout,
};
use bytes::Bytes;
use std::sync::Arc;

const MAGIC: &[u8; 8] = b"AIPSS\0\0\0";
const FORMAT_VERSION: u32 = 2;
const FOOTER_BYTES: usize = 32;

/// Limits applied before archive-owned allocations and checked again on encode.
#[derive(Debug, Clone, Copy)]
pub struct SegmentStoreArchiveLimits {
    /// Entire archive including integrity footer.
    pub max_archive_bytes: usize,
    /// Accessible layer count, independent of evicted ordinal gaps.
    pub max_layers: u32,
    /// Accessible node count.
    pub max_segments: usize,
    /// Logical bytes/role/typed IDs referenced by one node.
    pub max_segment_payload_bytes: usize,
    /// Packed byte chunks and typed arenas combined.
    pub max_total_payload_bytes: usize,
    /// Retained byte chunk count.
    pub max_chunks: usize,
}
impl Default for SegmentStoreArchiveLimits {
    fn default() -> Self {
        Self {
            max_archive_bytes: usize::MAX,
            max_layers: u32::MAX,
            max_segments: usize::MAX,
            max_segment_payload_bytes: usize::MAX,
            max_total_payload_bytes: usize::MAX,
            max_chunks: usize::MAX,
        }
    }
}
/// Immutable codec preserving handles, chunk views, typed arrays and exact wires.
pub struct SegmentStoreArchive;
impl SegmentStoreArchive {
    /// Current store format.
    pub const FORMAT_VERSION: u32 = FORMAT_VERSION;
    /// Encode through an immutable shallow projection, never a mutable reconstruction.
    pub fn encode(store: &dyn SegmentStore) -> Result<Vec<u8>> {
        Self::encode_with_limits(store, SegmentStoreArchiveLimits::default())
    }
    /// Encode with caller-controlled limits, counting the footer.
    pub fn encode_with_limits(
        store: &dyn SegmentStore,
        limits: SegmentStoreArchiveLimits,
    ) -> Result<Vec<u8>> {
        let store = store.snapshot()?;
        validate(&store, limits)?;
        let mut out = Writer::new(&store, limits.max_archive_bytes);
        out.bytes(MAGIC)?;
        out.u32(FORMAT_VERSION)?;
        out.u32(store.layout.next_layer)?;
        out.u32(store.layout.next_chunk)?;
        out.u32(u32::try_from(store.layers.len()).map_err(|_| bad("layer count exceeds u32"))?)?;
        out.u64(store.len() as u64)?;
        for slot in &store.layers {
            out.u32(slot.ordinal)?;
            out.u32(slot.first_chunk)?;
            out.u32(slot.next_chunk)?;
            out.u32(
                u32::try_from(slot.content.chunks.len())
                    .map_err(|_| bad("chunk count exceeds u32"))?,
            )?;
            for bytes in &slot.content.chunks {
                out.u64(bytes.len() as u64)?;
                out.bytes(bytes)?;
            }
            out.u64(slot.content.tokens.len() as u64)?;
            for id in slot.content.tokens.as_slice() {
                out.u32(*id)?;
            }
            out.u64(slot.content.hashes.len() as u64)?;
            for id in slot.content.hashes.as_slice() {
                out.u64(*id as u64)?;
            }
            out.u64(slot.content.nodes.len() as u64)?;
            for node in &slot.content.nodes {
                out.u8(kind_tag(node.kind))?;
                out.view(node.bytes)?;
                out.view(node.role)?;
                out.u32(node.tokens.start)?;
                out.u32(node.tokens.end)?;
                out.u32(node.hashes.start)?;
                out.u32(node.hashes.end)?;
                out.u64(node.scalar)?;
                out.u8(media_tag(node.media))?;
            }
        }
        let digest = blake3::hash(&out.bytes);
        out.bytes(digest.as_bytes())?;
        Ok(out.bytes)
    }
    /// Decode and validate the complete v2 representation before publication.
    pub fn decode(bytes: &[u8]) -> Result<LayeredSegmentStore> {
        Self::decode_with_limits(bytes, SegmentStoreArchiveLimits::default())
    }
    /// Decode with bounded lengths and checked references before rebuilding indexes.
    pub fn decode_with_limits(
        bytes: &[u8],
        limits: SegmentStoreArchiveLimits,
    ) -> Result<LayeredSegmentStore> {
        if bytes.len() > limits.max_archive_bytes {
            return Err(bad("archive exceeds configured byte limit"));
        }
        let end = bytes
            .len()
            .checked_sub(FOOTER_BYTES)
            .filter(|end| *end >= 32)
            .ok_or_else(|| bad("archive is truncated"))?;
        if blake3::hash(&bytes[..end]).as_bytes() != &bytes[end..] {
            return Err(bad("integrity hash mismatch"));
        }
        let mut input = Reader {
            bytes: &bytes[..end],
            position: 0,
            payload: 0,
            limits,
        };
        if input.take(8)? != MAGIC {
            return Err(bad("unrecognized archive magic"));
        }
        let version = input.u32()?;
        if version != FORMAT_VERSION {
            return Err(bad(format!(
                "unsupported archive format version {version}; store v2 required"
            )));
        }
        let layout = SnapshotLayout {
            next_layer: input.u32()?,
            next_chunk: input.u32()?,
        };
        let count = input.u32()?;
        if count > limits.max_layers || count as usize > input.remaining() / 40 {
            return Err(bad("layer count exceeds configured or encoded bounds"));
        }
        let declared = input.length("node count")?;
        if declared > limits.max_segments || declared > input.remaining() / 28 {
            return Err(bad("node count exceeds configured or encoded bounds"));
        }
        let mut layers = Vec::new();
        layers
            .try_reserve_exact(count as usize)
            .map_err(|_| bad("cannot allocate layer table"))?;
        let mut nodes = 0_usize;
        let mut chunks = 0_usize;
        for _ in 0..count {
            let ordinal = input.u32()?;
            let first_chunk = input.u32()?;
            let next_chunk = input.u32()?;
            let chunk_count = input.u32()? as usize;
            chunks = chunks
                .checked_add(chunk_count)
                .ok_or_else(|| bad("chunk count overflow"))?;
            if chunks > limits.max_chunks || chunk_count > input.remaining() / 8 {
                return Err(bad("chunk count exceeds configured or encoded bounds"));
            }
            let mut layer = ContentLayer::default();
            layer
                .chunks
                .try_reserve_exact(chunk_count)
                .map_err(|_| bad("cannot allocate chunk table"))?;
            for _ in 0..chunk_count {
                let len = input.length("chunk length")?;
                if len > u32::MAX as usize {
                    return Err(bad("chunk length exceeds view capacity"));
                }
                input.charge(len)?;
                let bytes = input.take(len)?;
                layer
                    .chunks
                    .push(Bytes::from(bytes.to_vec().into_boxed_slice()));
            }
            let token_count = input.length("token count")?;
            let token_bytes = token_count
                .checked_mul(4)
                .ok_or_else(|| bad("token arena byte length overflow"))?;
            if token_count > u32::MAX as usize || token_bytes > input.remaining() {
                return Err(bad("token arena is truncated or too large"));
            }
            input.charge(token_bytes)?;
            layer
                .tokens
                .try_reserve_exact(token_count)
                .map_err(|_| bad("cannot allocate token arena"))?;
            for _ in 0..token_count {
                layer.tokens.push(input.u32()?);
            }
            let hash_count = input.length("trace hash count")?;
            let hash_bytes = hash_count
                .checked_mul(8)
                .ok_or_else(|| bad("trace arena byte length overflow"))?;
            if hash_count > u32::MAX as usize || hash_bytes > input.remaining() {
                return Err(bad("trace arena is truncated or too large"));
            }
            input.charge(hash_bytes)?;
            layer
                .hashes
                .try_reserve_exact(hash_count)
                .map_err(|_| bad("cannot allocate trace arena"))?;
            for _ in 0..hash_count {
                layer.hashes.push(input.u64()? as i64);
            }
            let node_count = input.length("layer node count")?;
            nodes = nodes
                .checked_add(node_count)
                .ok_or_else(|| bad("node count overflow"))?;
            if nodes > declared
                || nodes > limits.max_segments
                || node_count > u32::MAX as usize
                || node_count > input.remaining() / 28
            {
                return Err(bad("layer node count exceeds configured or encoded bounds"));
            }
            layer
                .nodes
                .try_reserve_exact(node_count)
                .map_err(|_| bad("cannot allocate node metadata"))?;
            for _ in 0..node_count {
                let kind = decode_kind(input.u8()?)?;
                let bytes = input.view()?;
                let role = input.view()?;
                let tokens = input.u32()?..input.u32()?;
                let hashes = input.u32()?..input.u32()?;
                let scalar = input.u64()?;
                let media = decode_media(input.u8()?)?;
                layer.nodes.push(NodeRecord {
                    kind,
                    bytes,
                    role,
                    tokens,
                    hashes,
                    scalar,
                    media,
                });
            }
            // A loaded layer is immutable, so publish its packed arrays to
            // every future owner now; a later adoption then shares them.
            layer.tokens.share();
            layer.hashes.share();
            layers.push(LayerSlot {
                ordinal,
                first_chunk,
                next_chunk,
                content: Arc::new(layer),
            });
        }
        if input.remaining() != 0 || nodes != declared {
            return Err(bad("trailing bytes or inconsistent node count"));
        }
        let mut store = LayeredSegmentStore {
            layers,
            layout,
            key: FingerprintKey::new(),
            total_len: nodes,
        };
        validate(&store, limits)?;
        store.rebuild_indexes()?;
        Ok(store)
    }
}

fn validate(store: &LayeredSegmentStore, limits: SegmentStoreArchiveLimits) -> Result<()> {
    if store.layers.len() > limits.max_layers as usize
        || store.len() > limits.max_segments
        || store.chunk_count() > limits.max_chunks
    {
        return Err(bad("store exceeds configured structural limits"));
    }
    let mut prior_layer = None;
    let mut prior_end = 0;
    let mut payload = 0_usize;
    let mut node_count = 0_usize;
    for slot in &store.layers {
        if slot.ordinal >= store.layout.next_layer
            || prior_layer.is_some_and(|previous| previous >= slot.ordinal)
            || slot.first_chunk < prior_end
            || slot.next_chunk < slot.first_chunk
            || slot.next_chunk > store.layout.next_chunk
            || (slot.next_chunk - slot.first_chunk) as usize != slot.content.chunks.len()
        {
            return Err(bad(
                "layer/chunk ranges overlap or exceed their high-water marks",
            ));
        }
        prior_layer = Some(slot.ordinal);
        prior_end = slot.next_chunk;
        for bytes in &slot.content.chunks {
            if bytes.len() > u32::MAX as usize {
                return Err(bad("chunk exceeds view capacity"));
            }
            payload = payload
                .checked_add(bytes.len())
                .ok_or_else(|| bad("packed payload length overflow"))?;
        }
        payload = payload
            .checked_add(
                slot.content
                    .tokens
                    .len()
                    .checked_mul(4)
                    .ok_or_else(|| bad("token byte length overflow"))?,
            )
            .and_then(|len| len.checked_add(slot.content.hashes.len().checked_mul(8)?))
            .ok_or_else(|| bad("typed payload length overflow"))?;
        if payload > limits.max_total_payload_bytes {
            return Err(bad("archive payload exceeds configured byte limit"));
        }
        for (local, record) in slot.content.nodes.iter().enumerate() {
            node_count = node_count
                .checked_add(1)
                .ok_or_else(|| bad("node count overflow"))?;
            for view in [record.bytes, record.role].into_iter().flatten() {
                if view.chunk < slot.first_chunk || view.chunk >= slot.next_chunk {
                    return Err(bad("node range belongs to another layer"));
                }
                store
                    .bytes(view)
                    .map_err(|_| bad("node byte range is outside its chunk"))?;
            }
            if record.tokens.start > record.tokens.end
                || record.tokens.end as usize > slot.content.tokens.len()
                || record.hashes.start > record.hashes.end
                || record.hashes.end as usize > slot.content.hashes.len()
            {
                return Err(bad("typed metadata range is out of bounds"));
            }
            let handle = crate::model::exchange::endpoint::Handle::from_parts(
                slot.ordinal,
                u32::try_from(local).map_err(|_| bad("node ordinal exceeds u32"))?,
            );
            let node = store
                .node(handle)
                .ok_or_else(|| bad("invalid packed node metadata"))?;
            let bytes = node.bytes.map(|view| store.bytes(view)).transpose()?;
            let role_len = node.role().map_or(0, str::len);
            let tokens_len = (record.tokens.end - record.tokens.start) as usize;
            let hashes_len = (record.hashes.end - record.hashes.start) as usize;
            let logical = bytes
                .map_or(0, <[u8]>::len)
                .checked_add(role_len)
                .and_then(|len| len.checked_add(tokens_len.checked_mul(4)?))
                .and_then(|len| len.checked_add(hashes_len.checked_mul(8)?))
                .ok_or_else(|| bad("node payload length overflow"))?;
            if logical > limits.max_segment_payload_bytes {
                return Err(bad("segment payload exceeds configured byte limit"));
            }
            let valid = match node.metadata {
                ContentMetadata::Message { .. } => {
                    bytes.is_some()
                        && record.role.is_some()
                        && hashes_len == 0
                        && record.scalar == 0
                        && record.media == MediaKind::Text
                }
                ContentMetadata::Text { .. } => {
                    bytes.is_some_and(|bytes| std::str::from_utf8(bytes).is_ok())
                        && record.role.is_some()
                        && tokens_len == 0
                        && hashes_len == 0
                        && record.media == MediaKind::Text
                }
                ContentMetadata::Raw => {
                    bytes.is_some()
                        && record.role.is_none()
                        && tokens_len == 0
                        && hashes_len == 0
                        && record.scalar == 0
                        && record.media == MediaKind::Text
                }
                ContentMetadata::TokenIds { token_ids } => {
                    if let Some(bytes) = bytes {
                        validate_token_array(token_ids, bytes)
                            .map_err(|error| bad(error.to_string()))?;
                    }
                    bytes.is_some()
                        && record.role.is_none()
                        && hashes_len == 0
                        && record.scalar == 0
                        && record.media == MediaKind::Text
                }
                ContentMetadata::Media { .. } => {
                    bytes.is_some()
                        && record.role.is_none()
                        && tokens_len == 0
                        && hashes_len == 0
                        && record.scalar == 0
                }
                ContentMetadata::TraceHashIds { block_size, .. } => {
                    bytes.is_none()
                        && record.role.is_none()
                        && tokens_len == 0
                        && block_size > 0
                        && record.media == MediaKind::Text
                }
            };
            if !valid {
                return Err(bad(
                    "content kind disagrees with its byte or typed metadata representation",
                ));
            }
        }
        // An over-limit chunk must be one complete standalone wire/role, never a large packing bucket.
        for (local, bytes) in slot
            .content
            .chunks
            .iter()
            .enumerate()
            .filter(|(_, bytes)| bytes.len() > MAX_CHUNK_BYTES)
        {
            let chunk = slot.first_chunk + local as u32;
            let ranges = slot
                .content
                .nodes
                .iter()
                .flat_map(|node| [node.bytes, node.role])
                .flatten()
                .filter(|view| view.chunk == chunk)
                .collect::<Vec<_>>();
            if ranges.len() != 1 || ranges[0].offset != 0 || ranges[0].len() != bytes.len() {
                return Err(bad("oversized chunk is not one standalone allocation"));
            }
        }
    }
    if node_count != store.len() {
        return Err(bad("store length disagrees with packed node count"));
    }
    Ok(())
}

struct Writer {
    bytes: Vec<u8>,
    limit: usize,
}
impl Writer {
    /// Reserve the whole encoded archive once.
    ///
    /// The snapshot fixes every written length before the first byte is
    /// emitted, so an unreserved `Vec` would regrow and recopy its own prefix
    /// for a multi-megabyte archive. The reservation never exceeds the
    /// caller's limit: an over-limit archive is refused by the first write
    /// that crosses it, not by a speculative allocation.
    fn new(store: &LayeredSegmentStore, limit: usize) -> Self {
        let mut bytes = Vec::new();
        if let Some(exact) = encoded_len(store) {
            let _ = bytes.try_reserve_exact(exact.min(limit));
        }
        Self { bytes, limit }
    }
    fn bytes(&mut self, bytes: &[u8]) -> Result<()> {
        if self
            .bytes
            .len()
            .checked_add(bytes.len())
            .is_none_or(|len| len > self.limit)
        {
            return Err(bad("archive exceeds configured byte limit"));
        }
        self.bytes.extend_from_slice(bytes);
        Ok(())
    }
    fn u8(&mut self, value: u8) -> Result<()> {
        self.bytes(&[value])
    }
    fn u32(&mut self, value: u32) -> Result<()> {
        self.bytes(&value.to_le_bytes())
    }
    fn u64(&mut self, value: u64) -> Result<()> {
        self.bytes(&value.to_le_bytes())
    }
    fn view(&mut self, view: Option<ByteView>) -> Result<()> {
        match view {
            None => self.u8(0),
            Some(view) => {
                self.u8(1)?;
                self.u32(view.chunk)?;
                self.u32(view.offset)?;
                self.u32(view.len)
            }
        }
    }
}
/// Exact byte length of the archive [`Writer`] emits for this snapshot.
///
/// Mirrors the encode field by field; `None` on arithmetic overflow, in which
/// case the caller simply encodes without a capacity reservation.
fn encoded_len(store: &LayeredSegmentStore) -> Option<usize> {
    // Magic, format version, layer high-water, chunk high-water, layer count,
    // accessible node count.
    let mut total = MAGIC.len().checked_add(4 * 4)?.checked_add(8)?;
    for slot in &store.layers {
        // Ordinal, first chunk, next chunk, chunk count.
        total = total.checked_add(16)?;
        for chunk in &slot.content.chunks {
            total = total.checked_add(8)?.checked_add(chunk.len())?;
        }
        total = total
            .checked_add(8)?
            .checked_add(slot.content.tokens.len().checked_mul(4)?)?;
        total = total
            .checked_add(8)?
            .checked_add(slot.content.hashes.len().checked_mul(8)?)?;
        total = total.checked_add(8)?;
        for node in &slot.content.nodes {
            total = total
                .checked_add(1)? // kind tag
                .checked_add(view_len(node.bytes))?
                .checked_add(view_len(node.role))?
                .checked_add(4 * 4)? // token and hash ranges
                .checked_add(8)? // scalar
                .checked_add(1)?; // media tag
        }
    }
    total.checked_add(FOOTER_BYTES)
}

/// Encoded size of one optional view: a tag byte alone, or a tag plus three
/// little-endian `u32` fields.
fn view_len(view: Option<ByteView>) -> usize {
    if view.is_some() { 13 } else { 1 }
}

struct Reader<'a> {
    bytes: &'a [u8],
    position: usize,
    payload: usize,
    limits: SegmentStoreArchiveLimits,
}
impl<'a> Reader<'a> {
    fn remaining(&self) -> usize {
        self.bytes.len() - self.position
    }
    fn take(&mut self, len: usize) -> Result<&'a [u8]> {
        let end = self
            .position
            .checked_add(len)
            .filter(|end| *end <= self.bytes.len())
            .ok_or_else(|| bad("archive is truncated"))?;
        let bytes = &self.bytes[self.position..end];
        self.position = end;
        Ok(bytes)
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u32(&mut self) -> Result<u32> {
        let bytes: [u8; 4] = self.take(4)?.try_into().map_err(|_| bad("truncated u32"))?;
        Ok(u32::from_le_bytes(bytes))
    }
    fn u64(&mut self) -> Result<u64> {
        let bytes: [u8; 8] = self.take(8)?.try_into().map_err(|_| bad("truncated u64"))?;
        Ok(u64::from_le_bytes(bytes))
    }
    fn length(&mut self, name: &str) -> Result<usize> {
        usize::try_from(self.u64()?).map_err(|_| bad(format!("{name} exceeds platform capacity")))
    }
    fn charge(&mut self, bytes: usize) -> Result<()> {
        self.payload = self
            .payload
            .checked_add(bytes)
            .ok_or_else(|| bad("payload length overflow"))?;
        if self.payload > self.limits.max_total_payload_bytes {
            return Err(bad("archive payload exceeds configured byte limit"));
        }
        Ok(())
    }
    fn view(&mut self) -> Result<Option<ByteView>> {
        match self.u8()? {
            0 => Ok(None),
            1 => {
                let view = ByteView::from_parts(self.u32()?, self.u32()?, self.u32()?);
                view.range()?;
                Ok(Some(view))
            }
            _ => Err(bad("invalid byte range tag")),
        }
    }
}
fn kind_tag(kind: ContentKind) -> u8 {
    match kind {
        ContentKind::Message => 0,
        ContentKind::Text => 1,
        ContentKind::Raw => 2,
        ContentKind::TokenIds => 3,
        ContentKind::Media => 4,
        ContentKind::TraceHashIds => 5,
    }
}
fn decode_kind(tag: u8) -> Result<ContentKind> {
    match tag {
        0 => Ok(ContentKind::Message),
        1 => Ok(ContentKind::Text),
        2 => Ok(ContentKind::Raw),
        3 => Ok(ContentKind::TokenIds),
        4 => Ok(ContentKind::Media),
        5 => Ok(ContentKind::TraceHashIds),
        _ => Err(bad("invalid content kind")),
    }
}
fn media_tag(kind: MediaKind) -> u8 {
    match kind {
        MediaKind::Text => 0,
        MediaKind::Image => 1,
        MediaKind::Audio => 2,
        MediaKind::Video => 3,
    }
}
fn decode_media(tag: u8) -> Result<MediaKind> {
    match tag {
        0 => Ok(MediaKind::Text),
        1 => Ok(MediaKind::Image),
        2 => Ok(MediaKind::Audio),
        3 => Ok(MediaKind::Video),
        _ => Err(bad("invalid media kind")),
    }
}
fn bad(message: impl Into<String>) -> SegmentError {
    SegmentError::Archive(message.into())
}

#[cfg(test)]
#[path = "archive_tests.rs"]
mod tests;
