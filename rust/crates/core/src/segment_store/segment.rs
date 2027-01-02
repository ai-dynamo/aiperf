// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Parentless content metadata and checked reads under an immutable chunk pin.

use std::fmt::{self, Display};

use crate::host_probe::memory_footprint::MemoryTracker;
use crate::model::exchange::endpoint::Handle;
use bytes::Bytes;
use serde::{Deserialize, Serialize};

use crate::segment_store::error::{SegmentError, SegmentResult as Result};
use crate::segment_store::layered::{LayeredSegmentStore, SegmentCensus};
use crate::segment_store::materialize::{Overrides, build_body_from_handles};
use crate::segment_store::program::ByteView;

/// Supported media categories.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MediaKind {
    /// Plain text.
    Text,
    /// Image data or URL.
    Image,
    /// Audio data or URL.
    Audio,
    /// Video data or URL.
    Video,
}

impl MediaKind {
    /// Stable lowercase name used at endpoint boundaries.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Text => "text",
            Self::Image => "image",
            Self::Audio => "audio",
            Self::Video => "video",
        }
    }
}

/// Semantic category, independent of where bytes were packed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContentKind {
    /// Compiled endpoint message.
    Message,
    /// UTF-8 text, not JSON wire.
    Text,
    /// Exact opaque wire bytes.
    Raw,
    /// Full JSON token array and its authoritative IDs.
    TokenIds,
    /// Binary or encoded media.
    Media,
    /// Signed source-trace identities, without a JSON projection.
    TraceHashIds,
}

impl ContentKind {
    /// Stable category in diagnostics.
    pub const fn kind_name(self) -> &'static str {
        match self {
            Self::Message => "message",
            Self::Text => "text-only",
            Self::Raw => "raw",
            Self::TokenIds => "token-ids",
            Self::Media => "media",
            Self::TraceHashIds => "trace-hash-ids",
        }
    }
}

/// Borrowed metadata; no variant owns a per-node allocation or an ancestor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ContentMetadata<'a> {
    /// Exact role and authoritative message tokens.
    Message {
        /// Open-ended role.
        role: &'a str,
        /// Authoritative IDs, not recovered by parsing the message.
        token_ids: &'a [u32],
    },
    /// Text accounting retained after composition.
    Text {
        /// Open-ended field or message role.
        role: &'a str,
        /// Authoritative count.
        token_count: u32,
    },
    /// Exact opaque bytes.
    Raw,
    /// Authoritative IDs associated with a full exact JSON array.
    TokenIds {
        /// Nonempty unsigned IDs.
        token_ids: &'a [u32],
    },
    /// Encoded or binary media.
    Media {
        /// Media category.
        kind: MediaKind,
    },
    /// One parentless delta; programs specify its order among other deltas.
    TraceHashIds {
        /// Exact signed identities, including duplicates.
        hash_ids: &'a [i64],
        /// Positive number of tokens represented by one identity.
        block_size: usize,
    },
}

impl ContentMetadata<'_> {
    /// Semantic kind of this borrowed metadata.
    pub const fn kind(self) -> ContentKind {
        match self {
            Self::Message { .. } => ContentKind::Message,
            Self::Text { .. } => ContentKind::Text,
            Self::Raw => ContentKind::Raw,
            Self::TokenIds { .. } => ContentKind::TokenIds,
            Self::Media { .. } => ContentKind::Media,
            Self::TraceHashIds { .. } => ContentKind::TraceHashIds,
        }
    }
}

/// One by-value read of packed node metadata under the store borrow.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NodeView<'a> {
    /// Stored byte range; absent for trace identities, which are not JSON.
    pub bytes: Option<ByteView>,
    /// Borrowed packed metadata and typed arrays.
    pub metadata: ContentMetadata<'a>,
}

impl<'a> NodeView<'a> {
    /// Semantic kind of this node.
    pub const fn kind(self) -> ContentKind {
        self.metadata.kind()
    }

    /// Stable category in diagnostics.
    pub const fn kind_name(self) -> &'static str {
        self.kind().kind_name()
    }

    /// Number of authoritative input tokens, when this category carries them.
    pub fn token_count(self) -> Option<usize> {
        match self.metadata {
            ContentMetadata::Message { token_ids, .. }
            | ContentMetadata::TokenIds { token_ids } => Some(token_ids.len()),
            ContentMetadata::Text { token_count, .. } => Some(token_count as usize),
            _ => None,
        }
    }

    /// Open-ended role, without decoding the wire.
    pub const fn role(self) -> Option<&'a str> {
        match self.metadata {
            ContentMetadata::Message { role, .. } | ContentMetadata::Text { role, .. } => {
                Some(role)
            }
            _ => None,
        }
    }

    /// Authoritative retained token IDs, without any dispatch-time allocation.
    pub const fn token_ids(self) -> Option<&'a [u32]> {
        match self.metadata {
            ContentMetadata::Message { token_ids, .. }
            | ContentMetadata::TokenIds { token_ids } => Some(token_ids),
            _ => None,
        }
    }
}

/// On-demand, versioned BLAKE3 content identity; never stored in every node.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ContentId(pub(crate) [u8; 32]);

impl ContentId {
    /// Exact digest bytes.
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    /// Lowercase hexadecimal digest.
    pub fn to_hex(self) -> String {
        self.to_string()
    }
}

impl Display for ContentId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for byte in self.0 {
            write!(f, "{byte:02x}")?;
        }
        Ok(())
    }
}

/// Next unused ordinals, including positions whose content has been evicted.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SnapshotLayout {
    /// Next content layer.
    pub next_layer: u32,
    /// Next byte chunk.
    pub next_chunk: u32,
}

/// Identity of one mutable content store's assignment of bytes to views.
///
/// Two stores reporting the same identity promise that every [`ByteView`]
/// resolves to the same bytes in both, or to no bytes in one of them. A store
/// mints a new identity whenever that promise could break — on construction,
/// on clone, and on any rollback that lets a later intern reuse a view — so a
/// proof recorded against one identity is never taken as evidence about
/// different bytes. Identities are process-unique and never serialized.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ContentIdentity(u64);

impl ContentIdentity {
    /// A process-unique identity no other store has reported.
    pub(crate) fn fresh() -> Self {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        Self(NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
    }
}

/// Read seam over packed content, independent of prompt/transcript structure.
pub trait SegmentStore: Send + Sync {
    /// Identity under which a proof about this store's bytes stays valid.
    ///
    /// `None` makes no promise, so nothing proven against this store is reused
    /// by a later check against any store.
    fn content_identity(&self) -> Option<ContentIdentity> {
        None
    }
    /// Read metadata by value, or return no node for an absent/evicted handle.
    fn node(&self, handle: Handle) -> Option<NodeView<'_>>;
    /// Borrow validated chunk bytes; never allocates or changes a refcount.
    fn bytes(&self, view: ByteView) -> Result<&[u8]>;
    /// Pin exactly one sealed chunk, refusing an unsealed mutable chunk.
    fn shared(&self, view: ByteView) -> Result<Bytes>;
    /// Immutable shallow projection, refusing unsealed mutable content.
    fn snapshot(&self) -> Result<LayeredSegmentStore>;
    /// Preserved ordinal high-water marks.
    fn snapshot_layout(&self) -> SnapshotLayout;
    /// Owning layer of a checked byte range.
    fn view_layer(&self, view: ByteView) -> Result<u32>;
    /// Deterministic layer/local insertion order, excluding evicted nodes.
    fn handles(&self) -> Box<dyn Iterator<Item = Handle> + '_>;
    /// Number of currently accessible nodes.
    fn len(&self) -> usize;

    /// Checked metadata lookup with the original unknown-handle diagnostic.
    fn required_node(&self, handle: Handle) -> Result<NodeView<'_>> {
        self.node(handle).ok_or(SegmentError::UnknownHandle(handle))
    }

    /// The non-empty IDs of a `TokenIds` segment.
    ///
    /// The one resolver every consumer of a token-native handle shares (the
    /// dataset's `Turn::raw_token_ids` and a graph node's token-ID handle), so a
    /// handle that names another payload kind, or an empty array, is refused the
    /// same way everywhere.
    fn required_token_ids(&self, handle: Handle) -> Result<&[u32]> {
        match self.required_node(handle)?.metadata {
            ContentMetadata::TokenIds { token_ids } if !token_ids.is_empty() => Ok(token_ids),
            payload => Err(SegmentError::PayloadKind {
                handle,
                expected: "non-empty token-ids",
                actual: payload.kind().kind_name(),
            }),
        }
    }

    /// A complete stored byte range; trace identities deliberately have none.
    fn view(&self, handle: Handle) -> Result<ByteView> {
        let node = self.required_node(handle)?;
        node.bytes.ok_or(SegmentError::PayloadKind {
            handle,
            expected: "stored bytes",
            actual: node.kind_name(),
        })
    }

    /// Derive canonical content identity from exact metadata and bytes.
    fn canonical_id(&self, handle: Handle) -> Result<ContentId> {
        let node = self.required_node(handle)?;
        let bytes = node.bytes.map(|view| self.bytes(view)).transpose()?;
        Ok(content_identity(node.metadata, bytes))
    }

    /// Whether no content is accessible.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Record allocations; unknown custom implementations stay explicit.
    fn record_store_memory(&self, tracker: &mut MemoryTracker) {
        tracker.unknown("segment_store.custom_owner");
    }

    /// Logical content and packed backing census, when instrumented.
    fn census(&self) -> Option<SegmentCensus> {
        None
    }

    /// Assemble a complete body from explicitly ordered content handles.
    fn build_body(&self, handles: &[Handle], overrides: &Overrides) -> Result<Bytes> {
        build_body_from_handles(self, handles, overrides)
    }
}

/// Endpoint-owned wire reader with an explicit admission-only copy mode.
pub struct SegmentStoreReader<'store, S: SegmentStore + ?Sized> {
    store: &'store S,
    preparation_copy: bool,
}

impl<'store, S: SegmentStore + ?Sized> SegmentStoreReader<'store, S> {
    /// Read only from sealed chunks; invalid or unsealed references are refused.
    pub fn new(store: &'store S) -> Self {
        Self {
            store,
            preparation_copy: false,
        }
    }

    /// Read exact validated node bytes for endpoint lowering before publication.
    /// Sealed chunks are shared under their pin; only bytes in the writer's
    /// still-open (unsealed) chunk take the bounded admission-time copy.
    /// Dispatch must use `new`, not this admission-time path.
    pub fn for_preparation(store: &'store S) -> Self {
        Self {
            store,
            preparation_copy: true,
        }
    }
}

impl<S: SegmentStore + ?Sized> crate::model::exchange::endpoint::SegmentReader
    for SegmentStoreReader<'_, S>
{
    fn wire(&self, handle: Handle) -> Option<Bytes> {
        let node = self.store.node(handle)?;
        match node.kind() {
            ContentKind::Message | ContentKind::Raw | ContentKind::TokenIds => {
                let view = node.bytes?;
                if !self.preparation_copy {
                    return self.store.shared(view).ok();
                }
                match self.store.shared(view) {
                    Ok(bytes) => Some(bytes),
                    Err(SegmentError::UnsealedChunk(_)) => {
                        Some(Bytes::copy_from_slice(self.store.bytes(view).ok()?))
                    }
                    Err(_) => None,
                }
            }
            ContentKind::Text | ContentKind::Media | ContentKind::TraceHashIds => None,
        }
    }
}

pub(crate) fn content_identity(metadata: ContentMetadata<'_>, bytes: Option<&[u8]>) -> ContentId {
    let mut hash = blake3::Hasher::new();
    hash.update(b"aiperf-parentless-content-v2\0");
    framed(&mut hash, metadata.kind().kind_name().as_bytes());
    match metadata {
        ContentMetadata::Message { role, token_ids } => {
            framed(&mut hash, role.as_bytes());
            hash.update(&(token_ids.len() as u64).to_le_bytes());
            hash_u32s(&mut hash, token_ids);
        }
        ContentMetadata::Text { role, token_count } => {
            framed(&mut hash, role.as_bytes());
            hash.update(&token_count.to_le_bytes());
        }
        ContentMetadata::TokenIds { token_ids } => {
            hash.update(&(token_ids.len() as u64).to_le_bytes());
            hash_u32s(&mut hash, token_ids);
        }
        ContentMetadata::Media { kind } => {
            framed(&mut hash, kind.as_str().as_bytes());
        }
        ContentMetadata::TraceHashIds {
            hash_ids,
            block_size,
        } => {
            hash.update(&(block_size as u64).to_le_bytes());
            hash.update(&(hash_ids.len() as u64).to_le_bytes());
            hash_i64s(&mut hash, hash_ids);
        }
        ContentMetadata::Raw => {}
    }
    match bytes {
        Some(bytes) => {
            hash.update(&[1]);
            framed(&mut hash, bytes);
        }
        None => {
            hash.update(&[0]);
        }
    }
    ContentId(*hash.finalize().as_bytes())
}

pub(crate) fn framed(hash: &mut blake3::Hasher, bytes: &[u8]) {
    hash.update(&(bytes.len() as u64).to_le_bytes());
    hash.update(bytes);
}

/// Feed one `u32` arena to the hasher a block at a time.
///
/// A per-element `update` makes blake3 pay its buffering overhead per four
/// bytes; packing a block first feeds the identical little-endian byte stream
/// in far fewer calls, which is what a token-heavy identity derivation needs.
fn hash_u32s(hash: &mut blake3::Hasher, ids: &[u32]) {
    const BLOCK_IDS: usize = 256;
    // Below a handful of IDs the packing buffer costs more than it saves.
    if ids.len() < 8 {
        for id in ids {
            hash.update(&id.to_le_bytes());
        }
        return;
    }
    let mut block = [0_u8; BLOCK_IDS * 4];
    for chunk in ids.chunks(BLOCK_IDS) {
        let mut offset = 0;
        for id in chunk {
            block[offset..offset + 4].copy_from_slice(&id.to_le_bytes());
            offset += 4;
        }
        hash.update(&block[..offset]);
    }
}

/// Feed one signed trace-identity arena to the hasher a block at a time.
fn hash_i64s(hash: &mut blake3::Hasher, ids: &[i64]) {
    const BLOCK_IDS: usize = 128;
    if ids.len() < 8 {
        for id in ids {
            hash.update(&id.to_le_bytes());
        }
        return;
    }
    let mut block = [0_u8; BLOCK_IDS * 8];
    for chunk in ids.chunks(BLOCK_IDS) {
        let mut offset = 0;
        for id in chunk {
            block[offset..offset + 8].copy_from_slice(&id.to_le_bytes());
            offset += 8;
        }
        hash.update(&block[..offset]);
    }
}
