// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Packed parentless content, immutable chunk publication and append-only overlays.

use std::collections::{HashMap, hash_map::RandomState};
use std::hash::{BuildHasher, BuildHasherDefault, Hash, Hasher};
use std::ops::Range;
use std::sync::Arc;

use crate::host_probe::memory_footprint::MemoryFootprintSource;
use crate::host_probe::memory_footprint::MemoryTracker;
use crate::model::exchange::endpoint::Handle;
use bytes::Bytes;
use rustc_hash::FxHasher;
use smallvec::SmallVec;

use crate::segment_store::error::{SegmentError, SegmentResult as Result};
use crate::segment_store::hash_filter::HashFilter;
use crate::segment_store::program::ByteView;
use crate::segment_store::segment::{
    ContentIdentity, ContentKind, ContentMetadata, MediaKind, NodeView, SegmentStore,
    SnapshotLayout,
};

/// Default size of a standard packing chunk.
pub const CHUNK_TARGET_BYTES: usize = 1024 * 1024;
/// Smallest permitted packing chunk.
///
/// The default target is sized for content that outlives the writer. A staging
/// writer — one that is frozen, imported into a longer-lived writer and then
/// dropped — publishes no bytes of its own, so a 1 MiB floor reserves many
/// times what one small trace or session stages. The floor only keeps the
/// chunk count of a pathological writer bounded.
pub const MIN_CHUNK_BYTES: usize = 64 * 1024;
/// Largest permitted standard packing chunk; larger wires are separate allocations.
pub const MAX_CHUNK_BYTES: usize = 4 * 1024 * 1024;
/// Fraction of a chunk's target that may be retained as slack when sealing.
///
/// A sealed chunk keeps its whole allocation, so the unused tail after the last
/// item is retained memory. That tail is bounded by the item that forced the
/// seal; shrinking it away costs a full copy of the chunk. One sixteenth caps
/// the retained slack at 6.25 % of a chunk while leaving every ordinary corpus
/// — whose items are far smaller than that — on the copy-free path. Published
/// arrays use the same fraction through [`shrink_if_slack_warrants`].
pub(crate) const SEAL_SLACK_DIVISOR: usize = 16;

/// Reclaim a published array's growth slack only when that is worth a copy.
///
/// A published array is never appended to again, so whatever capacity it keeps
/// is retained memory for the life of the store. Reclaiming that slack with
/// `shrink_to_fit` copies every element into a fresh allocation, so the copy is
/// only worth paying when the slack is a meaningful fraction of the array. This
/// is the same policy [`SEAL_SLACK_DIVISOR`] applies to a chunk's tail: keep a
/// bounded tail and copy only when it grows past one sixteenth. An empty array
/// that still owns capacity is always reclaimed.
pub(crate) fn shrink_if_slack_warrants<T>(values: &mut Vec<T>) {
    let slack = values.capacity().saturating_sub(values.len());
    if slack > values.len() / SEAL_SLACK_DIVISOR {
        values.shrink_to_fit();
    }
}

#[derive(Debug, Clone)]
pub(crate) struct NodeRecord {
    pub(crate) kind: ContentKind,
    pub(crate) bytes: Option<ByteView>,
    pub(crate) role: Option<ByteView>,
    pub(crate) tokens: Range<u32>,
    pub(crate) hashes: Range<u32>,
    pub(crate) scalar: u64,
    pub(crate) media: MediaKind,
}

/// Packed typed IDs: owned while a layer is open, shared once it is published.
///
/// A published layer is immutable, so its packed arrays are wrapped in an `Arc`
/// at publication and are then free to share. A layer adopted from another
/// store reuses those arrays instead of copying them, which is what makes
/// cross-store layer adoption copy-free for the typed payload.
#[derive(Debug, Clone)]
pub(crate) enum Packed<T> {
    /// The open write layer's array; only this layer ever appends.
    Open(Vec<T>),
    /// A published layer's array, shared with every owner of the layer.
    Shared(Arc<Vec<T>>),
}

impl<T> Default for Packed<T> {
    fn default() -> Self {
        Self::Open(Vec::new())
    }
}

impl<T: Clone> Packed<T> {
    pub(crate) fn as_slice(&self) -> &[T] {
        match self {
            Self::Open(values) => values,
            Self::Shared(values) => values.as_slice(),
        }
    }

    pub(crate) fn as_vec(&self) -> &Vec<T> {
        match self {
            Self::Open(values) => values,
            Self::Shared(values) => values.as_ref(),
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.as_slice().len()
    }

    pub(crate) fn push(&mut self, value: T) {
        self.open_mut().push(value);
    }

    pub(crate) fn extend_from_slice(&mut self, values: &[T]) {
        self.open_mut().extend_from_slice(values);
    }

    pub(crate) fn try_reserve(
        &mut self,
        additional: usize,
    ) -> std::result::Result<(), std::collections::TryReserveError> {
        match self {
            Self::Open(values) => values.try_reserve(additional),
            // A published array is already at its final size.
            Self::Shared(_) => Ok(()),
        }
    }

    pub(crate) fn try_reserve_exact(
        &mut self,
        additional: usize,
    ) -> std::result::Result<(), std::collections::TryReserveError> {
        match self {
            Self::Open(values) => values.try_reserve_exact(additional),
            Self::Shared(_) => Ok(()),
        }
    }

    /// Reclaim a published array's slack only when that is worth a copy.
    ///
    /// Publication calls this immediately before [`Self::share`], which moves
    /// the open buffer into an `Arc` without copying it. An unconditional
    /// `shrink_to_fit` here would copy the whole array and then hand the copy's
    /// source to `share` — paying a full pass to reclaim slack that `share`
    /// never needed to remove. Shrink only when the slack is a meaningful
    /// fraction of the array; otherwise the published layer keeps a bounded
    /// tail instead of copying its payload.
    pub(crate) fn shrink_to_fit_if_warranted(&mut self) {
        if let Self::Open(values) = self {
            shrink_if_slack_warrants(values);
        }
    }

    pub(crate) fn truncate(&mut self, len: usize) {
        if let Self::Open(values) = self {
            values.truncate(len);
        }
    }

    /// Publish the array to every future owner without copying it.
    ///
    /// The open buffer moves into the `Arc`; only the `Arc` header and the
    /// three-word `Vec` are allocated.
    pub(crate) fn share(&mut self) {
        if let Self::Open(values) = self {
            let values = std::mem::take(values);
            *self = Self::Shared(Arc::new(values));
        }
    }

    /// Mutable access for the open write layer.
    ///
    /// Only the live write layer is ever appended to, so this is reached on a
    /// shared array only if a caller appends to a published layer. Converting
    /// back to the open representation keeps that correct instead of panicking.
    #[expect(
        clippy::unreachable,
        reason = "invariant: a shared array is replaced by its open copy just above"
    )]
    pub(crate) fn open_mut(&mut self) -> &mut Vec<T> {
        if let Self::Shared(values) = self {
            let values = values.as_ref().clone();
            *self = Self::Open(values);
        }
        match self {
            Self::Open(values) => values,
            Self::Shared(_) => unreachable!("converted to the open representation above"),
        }
    }
}

/// One immutable layer; typed arrays and bytes have no per-node owners.
#[derive(Debug, Clone, Default)]
pub(crate) struct ContentLayer {
    pub(crate) nodes: Vec<NodeRecord>,
    pub(crate) chunks: Vec<Bytes>,
    pub(crate) tokens: Packed<u32>,
    pub(crate) hashes: Packed<i64>,
    pub(crate) index: Vec<(u64, u32)>,
    /// Exact-miss pre-filter over `index`; see [`HashFilter`].
    pub(crate) filter: HashFilter,
}

#[derive(Debug, Clone)]
pub(crate) struct LayerSlot {
    pub(crate) ordinal: u32,
    pub(crate) first_chunk: u32,
    pub(crate) next_chunk: u32,
    pub(crate) content: Arc<ContentLayer>,
}

impl LayerSlot {
    fn bytes(&self, view: ByteView) -> Result<&[u8]> {
        let local = view
            .chunk
            .checked_sub(self.first_chunk)
            .ok_or_else(bad_view)?;
        let bytes = self
            .content
            .chunks
            .get(local as usize)
            .ok_or_else(bad_view)?;
        checked_slice(bytes, view)
    }

    fn node(&self, local: u32) -> Option<NodeView<'_>> {
        self.content.node(local, |view| self.bytes(view).ok())
    }

    fn shared(&self, view: ByteView) -> Result<Bytes> {
        self.bytes(view)?;
        let local = (view.chunk - self.first_chunk) as usize;
        Ok(self.content.chunks[local].slice(view.range()?))
    }
}

impl ContentLayer {
    fn node<'a>(
        &'a self,
        local: u32,
        bytes: impl Fn(ByteView) -> Option<&'a [u8]>,
    ) -> Option<NodeView<'a>> {
        let record = self.nodes.get(local as usize)?;
        let role = || std::str::from_utf8(bytes(record.role?)?).ok();
        let tokens = || {
            self.tokens
                .as_slice()
                .get(record.tokens.start as usize..record.tokens.end as usize)
        };
        let metadata = match record.kind {
            ContentKind::Message => ContentMetadata::Message {
                role: role()?,
                token_ids: tokens()?,
            },
            ContentKind::Text => ContentMetadata::Text {
                role: role()?,
                token_count: u32::try_from(record.scalar).ok()?,
            },
            ContentKind::Raw => ContentMetadata::Raw,
            ContentKind::TokenIds => ContentMetadata::TokenIds {
                token_ids: tokens()?,
            },
            ContentKind::Media => ContentMetadata::Media { kind: record.media },
            ContentKind::TraceHashIds => ContentMetadata::TraceHashIds {
                hash_ids: self
                    .hashes
                    .as_slice()
                    .get(record.hashes.start as usize..record.hashes.end as usize)?,
                block_size: usize::try_from(record.scalar).ok()?,
            },
        };
        Some(NodeView {
            bytes: record.bytes,
            metadata,
        })
    }
}

/// Immutable accessible layers with non-recycled layer/chunk high-water marks.
#[derive(Debug, Clone)]
pub struct LayeredSegmentStore {
    pub(crate) layers: Vec<LayerSlot>,
    pub(crate) layout: SnapshotLayout,
    pub(crate) key: FingerprintKey,
    pub(crate) total_len: usize,
}

impl Default for LayeredSegmentStore {
    fn default() -> Self {
        Self {
            layers: Vec::new(),
            layout: SnapshotLayout::default(),
            key: FingerprintKey::new(),
            total_len: 0,
        }
    }
}

impl PartialEq for LayeredSegmentStore {
    fn eq(&self, other: &Self) -> bool {
        self.layout == other.layout
            && self.len() == other.len()
            && self.handles().eq(other.handles())
            && self.handles().all(|handle| {
                let (Some(left), Some(right)) = (self.node(handle), other.node(handle)) else {
                    return false;
                };
                left.metadata == right.metadata
                    && match (left.bytes, right.bytes) {
                        (Some(a), Some(b)) => a == b && self.bytes(a).ok() == other.bytes(b).ok(),
                        (None, None) => true,
                        _ => false,
                    }
            })
    }
}
impl Eq for LayeredSegmentStore {}

impl LayeredSegmentStore {
    fn layer(&self, ordinal: u32) -> Option<&LayerSlot> {
        self.layers
            .binary_search_by_key(&ordinal, |slot| slot.ordinal)
            .ok()
            .map(|index| &self.layers[index])
    }

    fn chunk_layer(&self, chunk: u32) -> Option<&LayerSlot> {
        let index = self.layers.partition_point(|slot| slot.next_chunk <= chunk);
        self.layers
            .get(index)
            .filter(|slot| slot.first_chunk <= chunk && chunk < slot.next_chunk)
    }

    pub(crate) fn rebuild_indexes(&mut self) -> Result<()> {
        for slot in &mut self.layers {
            let index = layer_index(&self.key, slot)?;
            // The filter is an authoritative negative answer, so it must be
            // rebuilt with the index it fronts; a stale filter would report a
            // present hash as absent.
            let filter = filter_for(&index);
            let content = Arc::make_mut(&mut slot.content);
            content.index = index;
            content.filter = filter;
        }
        Ok(())
    }

    /// Build the dedup index of every accessible layer that does not carry one.
    ///
    /// A sealed writer never scans a private layer, so it builds no index for
    /// one (see [`LayeredSegmentBuilder::new_layer`]). A writer that adopts
    /// such a store has no frontier of its own and probes every layer it holds,
    /// so adoption materializes exactly the missing indexes, once.
    ///
    /// A layer with nodes always has an index unless it was published private,
    /// so an empty index on a non-empty layer is the only state to repair.
    pub(crate) fn ensure_indexes(&mut self) -> Result<()> {
        for slot in &mut self.layers {
            if slot.content.nodes.is_empty() || !slot.content.index.is_empty() {
                continue;
            }
            let index = layer_index(&self.key, slot)?;
            let filter = filter_for(&index);
            let content = Arc::make_mut(&mut slot.content);
            content.index = index;
            content.filter = filter;
        }
        Ok(())
    }

    /// Handles of the nodes in layers at or above `first_owned_layer`.
    ///
    /// A staging writer layered over a shared base carries that base's layers in
    /// its own snapshot. This is the subset the writer created itself, which is
    /// what [`LayeredSegmentBuilder::adopt_owned_layers`] adopts and what a
    /// caller computes fingerprints for.
    pub fn owned_handles(&self, first_owned_layer: u32) -> impl Iterator<Item = Handle> + '_ {
        self.layers
            .iter()
            .filter(move |slot| slot.ordinal >= first_owned_layer)
            .flat_map(|slot| {
                (0..slot.content.nodes.len())
                    .map(move |local| Handle::from_parts(slot.ordinal, local as u32))
            })
    }

    /// Number of retained byte chunks, excluding evicted ordinal gaps.
    pub fn chunk_count(&self) -> usize {
        self.layers
            .iter()
            .map(|slot| slot.content.chunks.len())
            .sum()
    }

    /// The size of every accessible layer, in ordinal order.
    ///
    /// Each layer is measured on its own, exactly as [`MemoryFootprintSource`]
    /// measures it inside a whole-store traversal, so a caller can bound one
    /// layer's share of a footprint without re-deriving the layout. Test-only:
    /// production accounts memory through the whole-store traversal.
    #[cfg(any(test, feature = "test-util"))]
    pub fn layer_footprints(&self) -> impl Iterator<Item = LayerFootprint> + '_ {
        self.layers.iter().map(|slot| {
            let mut tracker = MemoryTracker::default();
            tracker.inline_value("segments.layer.owner", slot.content.as_ref());
            record_layer(&slot.content, &mut tracker);
            LayerFootprint {
                ordinal: slot.ordinal,
                nodes: slot.content.nodes.len(),
                stored_tokens: slot.content.tokens.len(),
                retained_bytes: tracker.finish().accounted_bytes,
            }
        })
    }
}

/// One accessible layer's size, from [`LayeredSegmentStore::layer_footprints`].
#[cfg(any(test, feature = "test-util"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerFootprint {
    /// The layer's ordinal.
    pub ordinal: u32,
    /// Accessible nodes the layer holds.
    pub nodes: usize,
    /// Token IDs held in the layer's typed token array.
    pub stored_tokens: usize,
    /// Retained bytes: node records, packed chunks, typed arrays and the dedup
    /// index. `None` when the count overflowed.
    pub retained_bytes: Option<u64>,
}

impl SegmentStore for LayeredSegmentStore {
    fn node(&self, handle: Handle) -> Option<NodeView<'_>> {
        self.layer(handle.layer())?.node(handle.local())
    }
    fn bytes(&self, view: ByteView) -> Result<&[u8]> {
        self.chunk_layer(view.chunk)
            .ok_or_else(bad_view)?
            .bytes(view)
    }
    fn shared(&self, view: ByteView) -> Result<Bytes> {
        self.chunk_layer(view.chunk)
            .ok_or_else(bad_view)?
            .shared(view)
    }
    fn snapshot(&self) -> Result<Self> {
        Ok(self.clone())
    }
    fn snapshot_layout(&self) -> SnapshotLayout {
        self.layout
    }
    fn view_layer(&self, view: ByteView) -> Result<u32> {
        // Resolve the owning layer once and validate the view against it;
        // `bytes()` would repeat the lookup.
        let slot = self.chunk_layer(view.chunk).ok_or_else(bad_view)?;
        slot.bytes(view)?;
        Ok(slot.ordinal)
    }
    fn handles(&self) -> Box<dyn Iterator<Item = Handle> + '_> {
        Box::new(self.layers.iter().flat_map(|slot| {
            (0..slot.content.nodes.len())
                .map(move |local| Handle::from_parts(slot.ordinal, local as u32))
        }))
    }
    fn len(&self) -> usize {
        self.total_len
    }
    fn record_store_memory(&self, tracker: &mut MemoryTracker) {
        self.record_memory(tracker);
    }
    fn census(&self) -> Option<SegmentCensus> {
        Some(census(self))
    }
}

#[derive(Debug, Clone, Default)]
struct MutableLayer {
    content: ContentLayer,
    open: Option<Vec<u8>>,
    candidates: CandidateIndex,
}

/// Candidate buckets keyed by a full content fingerprint.
///
/// The key is already a uniformly distributed, collision-resistant hash of the
/// node's exact content, so running it through a general-purpose hasher again
/// is pure work on the interning hot path: every intern probes this map twice
/// (once to look up, once to insert).
type CandidateIndex = HashMap<u64, SmallVec<[u32; 1]>, BuildHasherDefault<FingerprintHasher>>;

/// Fingerprint -> adopted `(layer, local)` owners, for cross-source dedup.
///
/// A bucket is a `SmallVec` for the same reason the candidate index is: a real
/// fingerprint collision is rare, so the common case must not allocate.
type AdoptedIndex = HashMap<u64, SmallVec<[(u32, u32); 1]>, BuildHasherDefault<FingerprintHasher>>;

/// Identity hasher for keys that are already content fingerprints.
#[derive(Debug, Clone, Copy, Default)]
struct FingerprintHasher(u64);

impl Hasher for FingerprintHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        // Only `u64` keys are used, so this is a defensive fallback rather than
        // a path the candidate index takes: fold the bytes instead of leaving
        // every key at the same value.
        let mut hash = 0xcbf2_9ce4_8422_2325_u64;
        for byte in bytes {
            hash ^= u64::from(*byte);
            hash = hash.wrapping_mul(0x100_0000_01b3);
        }
        self.0 = hash;
    }

    fn write_u64(&mut self, value: u64) {
        self.0 = value;
    }
}

/// Bounded rollback checkpoint for one paired content publication attempt.
///
/// `new_layer` only appends one immutable layer and replaces the live tail, so
/// recording the frozen high-water marks plus that tail restores the exact
/// pre-call state without deep-copying every accumulated layer on each call.
/// Eviction is deliberately out of scope: it is a caller-proven watermark
/// operation that drops a *prefix* of published layers, which no bounded
/// high-water mark can restore.
struct ContentCheckpoint {
    layer_count: usize,
    layout: SnapshotLayout,
    total_len: usize,
    current: MutableLayer,
}

/// Rollback checkpoint for one arbitrary [`LayeredSegmentBuilder::try_transaction`].
///
/// Published layer owners are captured by a shallow clone because the body may
/// evict a prefix or remove a single layer, which no high-water mark restores.
/// The live tail is captured by length: interning only appends, and a body that
/// published the tail left a copy of it in [`ContentTransactionUndo`].
struct ContentTransactionCheckpoint {
    layers: Vec<LayerSlot>,
    layout: SnapshotLayout,
    total_len: usize,
    base_frontier: Option<u32>,
    #[cfg(test)]
    force_collision: bool,
    nodes: usize,
    chunks: usize,
    tokens: usize,
    hashes: usize,
    open: Option<usize>,
}

/// Live state a transaction body destroys by publishing.
///
/// `new_layer` moves the live tail into an immutable layer, and the body may
/// then evict that layer, so the copy taken at the first publication is the
/// only one a rollback can restore the tail from. It is taken only when a body
/// actually publishes, so the interning hot path pays nothing.
#[derive(Debug, Clone)]
struct ContentTransactionUndo {
    tail: Option<MutableLayer>,
}
/// Atomically published content and shared program owners for one streaming window.
#[derive(Debug, Clone)]
pub struct StoreProgramSnapshot {
    /// Immutable exact byte and typed-metadata storage.
    pub store: Arc<LayeredSegmentStore>,
    /// Immutable prompt/transcript programs referring into that storage.
    pub programs: Arc<crate::segment_store::program::ProgramArena>,
}

/// One frozen staging store and the dedup fingerprints for its nodes.
///
/// [`LayeredSegmentBuilder::adopt_layers`] takes these as a batch so it can
/// build one dedup index for the whole merge instead of rebuilding it per
/// source.
#[derive(Debug, Clone, Copy)]
pub struct AdoptionSource<'a> {
    /// The frozen store whose layers are adopted.
    pub store: &'a LayeredSegmentStore,
    /// One [`LayeredSegmentBuilder::content_fingerprint`] per accessible source
    /// node, in `store.handles()` order, computed by the adopting writer.
    pub fingerprints: &'a [u64],
}

/// One staging writer's content, restricted to the layers it created itself.
///
/// A staging writer layered over a shared base carries that base's layers in its
/// own snapshot, so adopting it as a whole re-walks the base once per staging
/// writer. This form adopts only the layers the writer created, and maps every
/// base handle and view to itself — exact, because the adopting writer holds the
/// same base.
pub struct OwnedAdoptionSource<'a> {
    /// The frozen staging store whose owned layers are adopted.
    pub store: &'a LayeredSegmentStore,
    /// One [`LayeredSegmentBuilder::content_fingerprint`] per node of
    /// `store.owned_handles(first_owned_layer)`, in that order.
    pub fingerprints: &'a [u64],
    /// First content-layer ordinal the staging writer created.
    pub first_owned_layer: u32,
}

/// Observer for the phases inside a paired content/program publication.
///
/// A freeze validates the whole program arena after publishing it. That
/// validation is the expensive tail of a dataset load, and the dataset timing
/// instrument cannot depend on this crate to time it, so this seam lets a
/// caller observe the interval without the store knowing anything about the
/// instrument. An observer only reads a clock; it cannot change the outcome.
pub trait FreezePhaseObserver {
    /// Called immediately before program validation; returns an opaque mark.
    fn validate_start(&self) -> u64;
    /// Called immediately after program validation with the mark from
    /// [`Self::validate_start`].
    fn validate_end(&self, mark: u64);
}

/// Run `validate`, reporting its interval to `observer` when one is supplied.
///
/// The validation call and its error propagation are unchanged; the observer
/// only brackets the call.
fn observe_validation(
    observer: Option<&dyn FreezePhaseObserver>,
    validate: impl FnOnce() -> Result<()>,
) -> Result<()> {
    let mark = observer.map(|observer| observer.validate_start());
    let outcome = validate();
    if let (Some(observer), Some(mark)) = (observer, mark) {
        observer.validate_end(mark);
    }
    outcome
}

/// Frontier of the base a writer was layered over at construction.
///
/// An owned-adoption source must name this frontier as its first owned layer:
/// every layer below it belongs to the shared base, which the source did not
/// create. Recording it here is what lets [`LayeredSegmentBuilder::adopt_owned_layers`]
/// check the caller's claim instead of documenting it.
#[derive(Debug, Clone, Copy, Default)]
struct BaseOrigin {
    next_layer: u32,
}

/// Content writer with exact collision confirmation and immutable layer overlays.
#[derive(Debug, Clone)]
pub struct LayeredSegmentBuilder {
    frozen: LayeredSegmentStore,
    current: MutableLayer,
    chunk_target: usize,
    /// First removable ordinal once the run-lifetime base is sealed.
    base_frontier: Option<u32>,
    /// Frontier of the base this writer was layered over; `next_layer = 0` for
    /// an empty parentless writer, whose base holds nothing.
    base_origin: BaseOrigin,
    /// Innermost transaction's publication undo; enclosing undo lives on the call stack.
    transaction_undo: Option<ContentTransactionUndo>,
    /// Identity under which this writer's views keep resolving to the same bytes.
    identity: WriterIdentity,
    #[cfg(test)]
    force_collision: bool,
}

/// A writer's [`ContentIdentity`], re-minted for every clone.
///
/// A clone is an independent writer: the two may intern different bytes at
/// the same view from then on, so they must never share an identity.
#[derive(Debug)]
struct WriterIdentity(ContentIdentity);

impl WriterIdentity {
    fn fresh() -> Self {
        Self(ContentIdentity::fresh())
    }
}

impl Clone for WriterIdentity {
    fn clone(&self) -> Self {
        Self::fresh()
    }
}

impl Default for LayeredSegmentBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl LayeredSegmentBuilder {
    /// Start an empty parentless content writer.
    pub fn new() -> Self {
        Self {
            frozen: LayeredSegmentStore::default(),
            current: MutableLayer::default(),
            chunk_target: CHUNK_TARGET_BYTES,
            base_frontier: None,
            base_origin: BaseOrigin::default(),
            transaction_undo: None,
            identity: WriterIdentity::fresh(),
            #[cfg(test)]
            force_collision: false,
        }
    }

    /// Append over shallow immutable layer owners without scanning their nodes.
    pub fn over(base: Arc<dyn SegmentStore>) -> Result<Self> {
        let mut frozen = base.snapshot()?;
        // A sealed store omits the dedup index of the layers it published
        // private, because its own writer can never scan them. This writer has
        // no frontier and probes every layer it holds, so adoption repairs the
        // missing indexes once, here, instead of paying for them on every
        // private layer a sealed writer publishes.
        frozen.ensure_indexes()?;
        let base_origin = BaseOrigin {
            next_layer: frozen.layout.next_layer,
        };
        Ok(Self {
            frozen,
            base_origin,
            ..Self::new()
        })
    }

    /// Select a bounded packing chunk target for this writer.
    ///
    /// Use a small target only for a writer whose content is staging scratch
    /// that is imported into a longer-lived writer; the default is sized for
    /// content that is published as-is.
    pub fn with_chunk_target(target: usize) -> Result<Self> {
        if !(MIN_CHUNK_BYTES..=MAX_CHUNK_BYTES).contains(&target) {
            return Err(invalid("chunk target must be between 64 KiB and 4 MiB"));
        }
        Ok(Self {
            chunk_target: target,
            ..Self::new()
        })
    }

    /// Reserve typed-array capacity for content this writer is about to receive.
    ///
    /// Interning appends into the packed token and trace-hash arrays, which
    /// otherwise regrow geometrically and are then copied once more to their
    /// exact size when the layer is published. A caller that already knows the
    /// totals — for example a writer about to import a set of frozen staging
    /// stores — can reserve them once. A reservation that turns out too small
    /// only costs the regrowth it would have paid anyway.
    ///
    /// The capacity belongs to the current open layer. Publishing that layer
    /// moves it out, so a caller that reserves, publishes, and then interns
    /// gets no benefit from the reservation; call it immediately before the
    /// appends it describes.
    pub fn reserve_content(&mut self, tokens: usize, hashes: usize) {
        let _ = self.current.content.tokens.try_reserve(tokens);
        let _ = self.current.content.hashes.try_reserve(hashes);
    }

    /// Current content-layer ordinal for coordinated program publication.
    pub fn write_layer(&self) -> u32 {
        self.frozen.layout.next_layer
    }

    /// Intern opaque bytes; their consumer supplies the grammar.
    pub fn intern_raw(&mut self, wire: impl AsRef<[u8]>) -> Result<Handle> {
        self.intern(ContentMetadata::Raw, Some(wire.as_ref()))
    }

    /// Intern exact message bytes, role and authoritative IDs.
    pub fn intern_message(
        &mut self,
        role: impl AsRef<str>,
        wire: impl AsRef<[u8]>,
        tokens: impl AsRef<[u32]>,
    ) -> Result<Handle> {
        self.intern(
            ContentMetadata::Message {
                role: role.as_ref(),
                token_ids: tokens.as_ref(),
            },
            Some(wire.as_ref()),
        )
    }

    /// Intern exact UTF-8 text and its retained authoritative count.
    pub fn intern_text(
        &mut self,
        role: impl AsRef<str>,
        text: impl AsRef<[u8]>,
        token_count: u32,
    ) -> Result<Handle> {
        std::str::from_utf8(text.as_ref()).map_err(|_| invalid("text content must be UTF-8"))?;
        self.intern(
            ContentMetadata::Text {
                role: role.as_ref(),
                token_count,
            },
            Some(text.as_ref()),
        )
    }

    /// Intern exact text already held as `&str`.
    ///
    /// [`Self::intern_text`] accepts arbitrary bytes and therefore must prove
    /// they are UTF-8 before storing them. A `&str` is UTF-8 by construction,
    /// so this entry point stores exactly the same node without paying for a
    /// second full pass over the text — and without the [`Bytes`] wrapper the
    /// byte-taking callers build only to hand the bytes straight back.
    pub fn intern_text_str(&mut self, role: &str, text: &str, token_count: u32) -> Result<Handle> {
        self.intern(
            ContentMetadata::Text { role, token_count },
            Some(text.as_bytes()),
        )
    }

    /// Intern exact text already held as `&str` under a caller-computed
    /// [`Self::content_fingerprint`].
    ///
    /// The fingerprint is the only per-byte compute in the interning path, and
    /// a caller that already walks every text on a parallel fan-out can compute
    /// it there instead of paying it again in the serial intern pass. The value
    /// is a candidate-bucket key and nothing else: every candidate is still
    /// confirmed by exact metadata and byte comparison, so a caller-supplied
    /// fingerprint can cost a missed dedup — never admit different content.
    /// The caller must fingerprint the same `role`, `token_count` and bytes it
    /// passes here, or the node lands in a bucket its own lookups never reach.
    pub fn intern_text_str_with_fingerprint(
        &mut self,
        role: &str,
        text: &str,
        token_count: u32,
        fingerprint: u64,
    ) -> Result<Handle> {
        self.intern_with_fingerprint(
            ContentMetadata::Text { role, token_count },
            Some(text.as_bytes()),
            fingerprint,
        )
    }

    /// Produce a canonical token array when no authored wire was supplied.
    pub fn intern_token_ids(&mut self, ids: impl AsRef<[u32]>) -> Result<Handle> {
        let ids = ids.as_ref();
        if ids.is_empty() {
            return Err(invalid(
                "token array must be nonempty and equal its authoritative IDs",
            ));
        }
        // The wire is derived from these exact IDs, so it cannot disagree with
        // them. Routing through `intern_token_ids_with_wire` would re-parse the
        // array just written and allocate a second full copy of it to prove
        // that equality, which is the dominant cost for a token-native row.
        let wire = token_array_wire(ids)?;
        self.intern(ContentMetadata::TokenIds { token_ids: ids }, Some(&wire))
    }

    /// Preserve a supplied full-array JSON representation, validating exact IDs.
    pub fn intern_token_ids_with_wire(
        &mut self,
        ids: impl AsRef<[u32]>,
        wire: impl AsRef<[u8]>,
    ) -> Result<Handle> {
        let ids = ids.as_ref();
        validate_token_array(ids, wire.as_ref())?;
        self.intern(
            ContentMetadata::TokenIds { token_ids: ids },
            Some(wire.as_ref()),
        )
    }

    /// Intern binary or encoded media without an ancestry identity.
    pub fn intern_media(&mut self, kind: MediaKind, bytes: impl AsRef<[u8]>) -> Result<Handle> {
        self.intern(ContentMetadata::Media { kind }, Some(bytes.as_ref()))
    }

    /// Intern one ordered signed trace-hash delta; its sequence lives in programs.
    pub fn intern_trace_hash_ids(
        &mut self,
        ids: impl AsRef<[i64]>,
        block_size: usize,
    ) -> Result<Handle> {
        if block_size == 0 {
            return Err(invalid("trace hash block_size must be positive"));
        }
        self.intern(
            ContentMetadata::TraceHashIds {
                hash_ids: ids.as_ref(),
                block_size,
            },
            None,
        )
    }

    /// Import complete semantic content through exact target-side dedup.
    pub fn import_node(&mut self, source: &dyn SegmentStore, handle: Handle) -> Result<Handle> {
        let (metadata, bytes) = importable(source, handle)?;
        self.intern(metadata, bytes)
    }

    /// The dedup fingerprint [`Self::import_node`] would compute for one node.
    ///
    /// A caller that imports a large frozen store can compute every fingerprint
    /// on a parallel fan-out and then intern serially, which moves the only
    /// per-byte compute out of the serial pass. The value is a candidate-bucket
    /// key and nothing else: every candidate is still confirmed by exact
    /// metadata and byte comparison, so a caller-supplied fingerprint can cost a
    /// missed dedup — never admit different content.
    pub fn content_fingerprint(&self, metadata: ContentMetadata<'_>, bytes: Option<&[u8]>) -> u64 {
        self.hash(metadata, bytes)
    }

    /// Import one complete node under a caller-computed [`Self::content_fingerprint`].
    pub fn import_node_with_fingerprint(
        &mut self,
        source: &dyn SegmentStore,
        handle: Handle,
        fingerprint: u64,
    ) -> Result<Handle> {
        let (metadata, bytes) = importable(source, handle)?;
        self.intern_with_fingerprint(metadata, bytes, fingerprint)
    }

    /// Adopt every layer of each frozen staging store as published layers here.
    ///
    /// The staging chunks and packed typed arrays are shared by `Arc`, so no
    /// payload byte is copied. Each adopted layer gets its own node table with
    /// the source's chunk numbering translated into this writer's, and an exact
    /// dedup index rebuilt under this writer's fingerprint key.
    ///
    /// Dedup is preserved: a node whose exact content is already present is not
    /// adopted, and its handle maps to the existing owner. The merged store
    /// therefore holds the same node set a copy-based [`Self::import_node`]
    /// would produce, including its cross-source dedup.
    ///
    /// The sources are adopted in the order given, and the dedup index is built
    /// once for the whole batch. Adopting one source at a time would rebuild
    /// that index from every layer already adopted, which is quadratic in the
    /// corpus.
    ///
    /// Each source store is left untouched, so a caller can still resolve its
    /// own handles and byte views — which is what a relocation pass needs. Its
    /// chunks and typed arrays stay alive through the shares the adopted layers
    /// hold, and are released when the last of those drops.
    pub fn adopt_layers(&mut self, sources: &[AdoptionSource<'_>]) -> Result<Vec<StoreRelocation>> {
        for source in sources {
            if source.fingerprints.len() != source.store.len() {
                return Err(invalid(
                    "one fingerprint is required for every accessible source node",
                ));
            }
        }
        // Adoption after `seal_base` is refused. Once the base is sealed every
        // later layer is private and `remove_layer` may drop it while another
        // stays live. Adoption is the one operation that both reads candidates
        // from and writes content into layers created during the call, so a
        // later source in the same batch can dedup against an earlier source's
        // adopted layer and take a relocation that dies with it. Excluding that
        // per source would mean re-deriving the candidate set after every
        // adoption; refusing the combination keeps the isolation `seal_base`
        // promises without resting on a subtle ordering invariant. No shipped
        // caller seals before adopting, so nothing is lost by failing closed.
        if self.base_frontier.is_some() {
            return Err(invalid(
                "adoption is not supported after seal_base: an adopted layer is private and \
                 may be removed while another layer still references it",
            ));
        }
        // The open write layer already owns an ordinal and a chunk range, so it
        // is published before the adopted range starts.
        self.new_layer()?;
        // Fingerprint -> owners already present, in adoption order. A bucket is
        // needed only for a real hash collision; every candidate is still
        // confirmed by exact metadata and byte comparison. Content this writer
        // already published is seeded from its own indexes, which share this
        // writer's key, so adoption dedups against it exactly as interning does.
        //
        // Every frozen layer is eligible: `seal_base` is refused above, so
        // `base_frontier` is `None` and no layer here is private. Interning
        // needs a frontier filter because it runs after a seal; adoption does
        // not, because it does not.
        let mut candidates: AdoptedIndex = HashMap::default();
        for slot in &self.frozen.layers {
            for &(fingerprint, local) in &slot.content.index {
                candidates
                    .entry(fingerprint)
                    .or_default()
                    .push((slot.ordinal, local));
            }
        }
        let _ = candidates.try_reserve(sources.iter().map(|source| source.store.len()).sum());
        let mut relocations = Vec::with_capacity(sources.len());
        for source in sources {
            relocations.push(self.adopt_one(
                source.store,
                source.fingerprints,
                &mut candidates,
                None,
            )?);
        }
        Ok(relocations)
    }

    /// Adopt only the layers each staging writer created, not the base it was
    /// layered over.
    ///
    /// Identical to [`Self::adopt_layers`] except that a source's base layers are
    /// skipped and its base handles and views map to themselves in the returned
    /// relocation. A writer layered over a shared base carries that base in its
    /// snapshot, so [`Self::adopt_layers`] would re-walk it once per source; this
    /// form keeps the merge linear in the content actually produced.
    ///
    /// # Caller contract
    ///
    /// Every source must be layered over the **same base this writer holds**, and
    /// `first_owned_layer` must be the ordinal of the first layer that source
    /// created above it. The fingerprint count and the claimed layer frontier
    /// are checked; the base pairing, including its chunk frontier, is checked
    /// under `debug_assertions`.
    ///
    /// A `first_owned_layer` that is not the base frontier recorded by
    /// [`Self::over`] is refused. Both directions are silent otherwise:
    ///
    /// - A `first_owned_layer` that is too high yields fewer owned handles, so
    ///   `fingerprints.len()` matches the shorter iterator and the count check
    ///   passes — while the content between the true and the claimed frontier is
    ///   never adopted and never relocated.
    /// - A `first_owned_layer` that is too low adopts base layers the source did
    ///   not create, so the merged store carries an empty or duplicated layer
    ///   per source. Content is unchanged, but the published layer layout is
    ///   inflated and does not match the documented one.
    ///
    /// A source layered over a different base gets its base handles and views
    /// mapped to themselves ([`StoreRelocation::identity_below`]), which
    /// resolves to this writer's bytes rather than failing. That pairing is not
    /// cheaply observable here, so it is checked only under `debug_assertions`.
    pub fn adopt_owned_layers(
        &mut self,
        sources: &[OwnedAdoptionSource<'_>],
    ) -> Result<Vec<StoreRelocation>> {
        for source in sources {
            // The claimed frontier is the base's recorded frontier or nothing:
            // a too-high claim shortens the owned walk, so the fingerprint count
            // below cannot catch it.
            if source.first_owned_layer != self.base_origin.next_layer {
                return Err(invalid(
                    "first_owned_layer must be the first layer above the shared base",
                ));
            }
            let owned = source.store.owned_handles(source.first_owned_layer).count();
            if source.fingerprints.len() != owned {
                return Err(invalid(
                    "one fingerprint is required for every owned source node",
                ));
            }
        }
        if self.base_frontier.is_some() {
            return Err(invalid(
                "adoption is not supported after seal_base: an adopted layer is private and \
                 may be removed while another layer still references it",
            ));
        }
        #[cfg(debug_assertions)]
        for source in sources {
            // The caller contract is that every source holds this writer's base.
            // Compare the layers below the owned frontier: a different base shows
            // up as a different ordinal, node count, chunk count or chunk
            // frontier there. The chunk frontier (`first_chunk`/`next_chunk`) is
            // what `identity_below` maps base views with, so a base that matches
            // on shape but not on chunk numbering would silently renumber every
            // mapped view. The counts are compared first, because `zip` would
            // silently truncate a source carrying extra base layers instead of
            // flagging it.
            let mine: Vec<_> = self
                .frozen
                .layers
                .iter()
                .filter(|slot| slot.ordinal < source.first_owned_layer)
                .collect();
            let theirs: Vec<_> = source
                .store
                .layers
                .iter()
                .filter(|slot| slot.ordinal < source.first_owned_layer)
                .collect();
            debug_assert_eq!(
                mine.len(),
                theirs.len(),
                "an owned-adoption source is layered over a different base"
            );
            for (mine, theirs) in mine.into_iter().zip(theirs) {
                debug_assert_eq!(
                    (
                        mine.ordinal,
                        mine.content.nodes.len(),
                        mine.content.chunks.len(),
                        mine.first_chunk,
                        mine.next_chunk,
                    ),
                    (
                        theirs.ordinal,
                        theirs.content.nodes.len(),
                        theirs.content.chunks.len(),
                        theirs.first_chunk,
                        theirs.next_chunk,
                    ),
                    "an owned-adoption source is layered over a different base"
                );
            }
        }
        self.new_layer()?;
        // Every staging writer is layered over the same shared base this writer
        // holds, and it dedups every node it interns against that base's
        // complete indexes (`over` repairs them first). An owned node therefore
        // cannot match a base node, so seeding the candidates from the base
        // would walk it once per merge for no possible match. Only layers at or
        // above the lowest owned frontier can contribute one.
        let first_owned = sources.iter().map(|source| source.first_owned_layer).min();
        let mut candidates: AdoptedIndex = HashMap::default();
        for slot in self
            .frozen
            .layers
            .iter()
            .filter(|slot| first_owned.is_none_or(|first| slot.ordinal >= first))
        {
            for &(fingerprint, local) in &slot.content.index {
                candidates
                    .entry(fingerprint)
                    .or_default()
                    .push((slot.ordinal, local));
            }
        }
        let _ = candidates.try_reserve(
            sources
                .iter()
                .map(|source| source.store.owned_handles(source.first_owned_layer).count())
                .sum(),
        );
        let mut relocations = Vec::with_capacity(sources.len());
        for source in sources {
            relocations.push(self.adopt_one(
                source.store,
                source.fingerprints,
                &mut candidates,
                Some(source.first_owned_layer),
            )?);
        }
        Ok(relocations)
    }

    /// Adopt one source's layers, deduping against `candidates` and adding what
    /// it keeps to that index.
    ///
    /// `first_owned_layer` restricts the walk to the layers the staging writer
    /// created; layers below it are the shared base, already present here, and
    /// are mapped to themselves in the returned relocation.
    fn adopt_one(
        &mut self,
        store: &LayeredSegmentStore,
        fingerprints: &[u64],
        candidates: &mut AdoptedIndex,
        first_owned_layer: Option<u32>,
    ) -> Result<StoreRelocation> {
        let mut relocation = StoreRelocation::new();
        // Reserve for the nodes this call actually adopts. `store.len()` counts
        // the whole shared base an owned-only source was layered over, so
        // reserving it made every shard of a merge pay a base-sized allocation
        // for content it never walks — and the reservation is best-effort, so
        // an over-large one degrades into address-space pressure rather than an
        // error. `views` holds at most one pair per adopted node, so the same
        // bound covers both.
        let expected = match first_owned_layer {
            Some(first) => store.owned_handles(first).count(),
            None => store.len(),
        };
        let _ = relocation.handles.try_reserve(expected);
        let _ = relocation.views.try_reserve(expected);
        let mut cursor = 0usize;
        for slot in &store.layers {
            if first_owned_layer.is_some_and(|first| slot.ordinal < first) {
                continue;
            }
            let content = slot.content.as_ref();
            let ordinal = self.write_layer();
            let first_chunk = self.frozen.layout.next_chunk;
            let mut nodes = Vec::with_capacity(content.nodes.len());
            let mut index = Vec::with_capacity(content.nodes.len());
            for (local, record) in content.nodes.iter().enumerate() {
                let fingerprint = fingerprints[cursor + local];
                let source_handle = Handle::from_parts(slot.ordinal, local as u32);
                let node = slot
                    .node(local as u32)
                    .ok_or_else(|| invalid("invalid packed node metadata"))?;
                let bytes = node.bytes.map(|view| slot.bytes(view)).transpose()?;
                let existing = candidates.get(&fingerprint).and_then(|bucket| {
                    bucket.iter().find_map(|&(layer, local)| {
                        let handle = Handle::from_parts(layer, local);
                        self.matches(handle, node.metadata, bytes).then_some(handle)
                    })
                });
                if let Some(existing) = existing {
                    relocation.handles.insert(source_handle, existing);
                    // A program that names this duplicated node must be
                    // readdressed to the owner the import would have chosen, or
                    // equal content across sources would stop sharing one view.
                    if let Some(view) = node.bytes {
                        let mapped = self
                            .frozen
                            .node(existing)
                            .and_then(|owner| owner.bytes)
                            .ok_or_else(|| invalid("deduplicated node has no byte view"))?;
                        relocation.views.push((view, mapped));
                    }
                    continue;
                }
                let local = u32::try_from(nodes.len())
                    .map_err(|_| SegmentError::SegmentCapacityExceeded)?;
                let source_bytes = record.bytes;
                let mut record = record.clone();
                record.bytes = record
                    .bytes
                    .map(|view| shift_view(view, slot.first_chunk, first_chunk))
                    .transpose()?;
                record.role = record
                    .role
                    .map(|view| shift_view(view, slot.first_chunk, first_chunk))
                    .transpose()?;
                if let (Some(view), Some(mapped)) = (source_bytes, record.bytes) {
                    relocation.views.push((view, mapped));
                }
                nodes.push(record);
                index.push((fingerprint, local));
                relocation
                    .handles
                    .insert(source_handle, Handle::from_parts(ordinal, local));
            }
            index.sort_unstable();
            let kept = nodes.len();
            // A chunk whose only records were deduplicated away is now
            // unreferenced. Retaining it would pin the payload for the merged
            // store's lifetime, and archive validation requires an oversized
            // chunk to be exactly one node's standalone allocation, so an
            // unreferenced >4 MiB wire would make the store unarchivable.
            // Chunk numbering is fixed by the layer's range, so the slot is
            // emptied in place rather than dropped.
            let mut referenced = vec![false; content.chunks.len()];
            for record in &nodes {
                for view in [record.bytes, record.role].into_iter().flatten() {
                    if let Some(local) = view.chunk.checked_sub(first_chunk)
                        && let Some(entry) = referenced.get_mut(local as usize)
                    {
                        *entry = true;
                    }
                }
            }
            let chunks = content
                .chunks
                .iter()
                .enumerate()
                .map(|(local, bytes)| {
                    if referenced[local] {
                        bytes.clone()
                    } else {
                        Bytes::new()
                    }
                })
                .collect::<Vec<_>>();
            let chunk_count = u32::try_from(content.chunks.len())
                .map_err(|_| SegmentError::SegmentCapacityExceeded)?;
            let next_chunk = first_chunk
                .checked_add(chunk_count)
                .ok_or(SegmentError::SegmentCapacityExceeded)?;
            self.frozen.total_len += kept;
            // The adopted layer publishes the same sorted index shape as the
            // seal path, so it needs the same exact-miss pre-filter; a layer
            // whose index is populated but whose filter is empty would answer
            // every probe negatively and stop sharing against it.
            let filter = filter_for(&index);
            self.frozen.layers.push(LayerSlot {
                ordinal,
                first_chunk,
                next_chunk,
                content: Arc::new(ContentLayer {
                    nodes,
                    chunks,
                    tokens: content.tokens.clone(),
                    hashes: content.hashes.clone(),
                    index,
                    filter,
                }),
            });
            self.frozen.layout = SnapshotLayout {
                next_layer: ordinal
                    .checked_add(1)
                    .ok_or(SegmentError::SegmentCapacityExceeded)?,
                next_chunk,
            };
            // Only published layers are candidates: the open write layer is
            // empty during adoption, and a staging store already dedups within
            // itself, so no duplicate can exist inside one adopted layer.
            let adopted = self
                .frozen
                .layers
                .last()
                .ok_or_else(|| invalid("adopted layer was not published"))?;
            for &(fingerprint, local) in &adopted.content.index {
                candidates
                    .entry(fingerprint)
                    .or_default()
                    .push((ordinal, local));
            }
            cursor += content.nodes.len();
        }
        if let Some(first) = first_owned_layer {
            // The base the staging writer was layered over keeps its chunk
            // numbering in this writer, so a base view maps to itself. The
            // frontier is the first owned layer's first chunk; everything below
            // it belongs to that shared base.
            let first_chunk = store
                .layers
                .iter()
                .find(|slot| slot.ordinal >= first)
                .map_or(store.layout.next_chunk, |slot| slot.first_chunk);
            relocation.identity_below = Some((first, first_chunk));
        }
        relocation
            .views
            .sort_unstable_by_key(|(view, _)| (view.chunk, view.offset, view.len));
        Ok(relocation)
    }

    fn hash(&self, metadata: ContentMetadata<'_>, bytes: Option<&[u8]>) -> u64 {
        #[cfg(test)]
        if self.force_collision {
            return 0;
        }
        fingerprint(&self.frozen.key, metadata, bytes)
    }

    fn matches(&self, handle: Handle, metadata: ContentMetadata<'_>, bytes: Option<&[u8]>) -> bool {
        let Some(node) = self.node(handle) else {
            return false;
        };
        node.metadata == metadata
            && match (node.bytes, bytes) {
                (Some(view), Some(bytes)) => self.bytes(view).is_ok_and(|stored| stored == bytes),
                (None, None) => true,
                _ => false,
            }
    }

    fn intern(&mut self, metadata: ContentMetadata<'_>, bytes: Option<&[u8]>) -> Result<Handle> {
        let hash = self.hash(metadata, bytes);
        self.intern_with_fingerprint(metadata, bytes, hash)
    }

    fn intern_with_fingerprint(
        &mut self,
        metadata: ContentMetadata<'_>,
        bytes: Option<&[u8]>,
        hash: u64,
    ) -> Result<Handle> {
        if let Some(candidates) = self.current.candidates.get(&hash) {
            for local in candidates {
                let handle = Handle::from_parts(self.write_layer(), *local);
                if self.matches(handle, metadata, bytes) {
                    return Ok(handle);
                }
            }
        }
        // After the base is sealed, later layers are private: dedup reaches
        // only the pinned base and the open write layer, so no handle into a
        // removable layer ever escapes to another layer.
        let frontier = self.base_frontier;
        for slot in self
            .frozen
            .layers
            .iter()
            .take_while(|slot| frontier.is_none_or(|frontier| slot.ordinal < frontier))
        {
            // A published layer's filter answers the common case — this hash is
            // new — from one memory line instead of `log2(len)` cache misses in
            // the sorted slab below. A positive answer still runs that probe.
            if !slot.content.filter.might_contain(hash) {
                continue;
            }
            let start = slot.content.index.partition_point(|entry| entry.0 < hash);
            for &(candidate_hash, local) in &slot.content.index[start..] {
                if candidate_hash != hash {
                    break;
                }
                let handle = Handle::from_parts(slot.ordinal, local);
                if self.matches(handle, metadata, bytes) {
                    return Ok(handle);
                }
            }
        }
        let local = u32::try_from(self.current.content.nodes.len())
            .map_err(|_| SegmentError::SegmentCapacityExceeded)?;
        self.write_layer()
            .checked_add(1)
            .ok_or(SegmentError::SegmentCapacityExceeded)?;
        let (role, tokens, hashes, scalar, media) = match metadata {
            ContentMetadata::Message { role, token_ids } => {
                (Some(role), token_ids, &[][..], 0, MediaKind::Text)
            }
            ContentMetadata::Text { role, token_count } => (
                Some(role),
                &[][..],
                &[][..],
                token_count as u64,
                MediaKind::Text,
            ),
            ContentMetadata::TokenIds { token_ids } => {
                (None, token_ids, &[][..], 0, MediaKind::Text)
            }
            ContentMetadata::TraceHashIds {
                hash_ids,
                block_size,
            } => (None, &[][..], hash_ids, block_size as u64, MediaKind::Text),
            ContentMetadata::Media { kind } => (None, &[][..], &[][..], 0, kind),
            ContentMetadata::Raw => (None, &[][..], &[][..], 0, MediaKind::Text),
        };
        let token_range = append_range(self.current.content.tokens.len(), tokens.len())?;
        let hash_range = append_range(self.current.content.hashes.len(), hashes.len())?;
        // Check all representational limits before extending packed arenas.
        if bytes.is_some_and(|value| value.len() > u32::MAX as usize)
            || role.is_some_and(|value| value.len() > u32::MAX as usize)
        {
            return Err(SegmentError::SegmentCapacityExceeded);
        }
        let role = role.map(|role| self.pack(role.as_bytes())).transpose()?;
        let bytes = bytes.map(|bytes| self.pack(bytes)).transpose()?;
        self.current.content.tokens.extend_from_slice(tokens);
        self.current.content.hashes.extend_from_slice(hashes);
        self.current.content.nodes.push(NodeRecord {
            kind: metadata.kind(),
            bytes,
            role,
            tokens: token_range,
            hashes: hash_range,
            scalar,
            media,
        });
        self.current.candidates.entry(hash).or_default().push(local);
        Ok(Handle::from_parts(self.write_layer(), local))
    }

    fn seal_chunk(&mut self) {
        if let Some(bytes) = self.current.open.take() {
            // `Bytes::from(Vec)` keeps the allocation, so a partial chunk would
            // retain its whole `chunk_target` block. The slack is bounded by
            // the item that forced the seal — small for ordinary text and
            // media — while reclaiming it costs a full pass over the chunk.
            // Keep the block while the slack stays a small fraction of it, and
            // copy only when it does not. A chunk filled exactly to capacity
            // has no slack and always takes the copy-free path.
            let slack = bytes.capacity().saturating_sub(bytes.len());
            let sealed = if slack <= self.chunk_target / SEAL_SLACK_DIVISOR {
                Bytes::from(bytes)
            } else {
                Bytes::copy_from_slice(&bytes)
            };
            self.current.content.chunks.push(sealed);
        }
    }

    fn pack(&mut self, bytes: &[u8]) -> Result<ByteView> {
        if bytes.len() > u32::MAX as usize {
            return Err(SegmentError::SegmentCapacityExceeded);
        }
        if bytes.len() > self.chunk_target {
            self.seal_chunk();
            let chunk = self.next_chunk()?;
            chunk
                .checked_add(1)
                .ok_or(SegmentError::SegmentCapacityExceeded)?;
            self.current
                .content
                .chunks
                .push(Bytes::from(bytes.to_vec().into_boxed_slice()));
            return Ok(ByteView::from_parts(chunk, 0, bytes.len() as u32));
        }
        if self
            .current
            .open
            .as_ref()
            .is_some_and(|open| open.len() + bytes.len() > self.chunk_target)
        {
            self.seal_chunk();
        }
        let chunk = self.next_chunk()?;
        chunk
            .checked_add(1)
            .ok_or(SegmentError::SegmentCapacityExceeded)?;
        let open = self
            .current
            .open
            .get_or_insert_with(|| Vec::with_capacity(self.chunk_target));
        let offset = open.len() as u32;
        open.extend_from_slice(bytes);
        Ok(ByteView::from_parts(chunk, offset, bytes.len() as u32))
    }

    fn next_chunk(&self) -> Result<u32> {
        self.frozen
            .layout
            .next_chunk
            .checked_add(
                u32::try_from(self.current.content.chunks.len())
                    .map_err(|_| SegmentError::SegmentCapacityExceeded)?,
            )
            .ok_or(SegmentError::SegmentCapacityExceeded)
    }

    fn current_bytes(&self, view: ByteView) -> Result<&[u8]> {
        let local = view
            .chunk
            .checked_sub(self.frozen.layout.next_chunk)
            .ok_or_else(bad_view)? as usize;
        if let Some(bytes) = self.current.content.chunks.get(local) {
            return checked_slice(bytes, view);
        }
        if local == self.current.content.chunks.len()
            && let Some(open) = &self.current.open
        {
            return checked_slice(open, view);
        }
        Err(bad_view())
    }

    /// Seal current chunks and typed arrays. Empty content does not consume a layer.
    pub fn new_layer(&mut self) -> Result<()> {
        if self.current.content.nodes.is_empty() {
            return Ok(());
        }
        // Publishing moves the tail into an immutable layer the body may then
        // evict, so keep the only copy a rollback can restore it from.
        if self
            .transaction_undo
            .as_ref()
            .is_some_and(|undo| undo.tail.is_none())
        {
            let tail = self.current.clone();
            if let Some(undo) = self.transaction_undo.as_mut() {
                undo.tail = Some(tail);
            }
        }
        let ordinal = self.write_layer();
        let next_layer = ordinal
            .checked_add(1)
            .ok_or(SegmentError::SegmentCapacityExceeded)?;
        self.seal_chunk();
        let next_chunk = self.next_chunk()?;
        let mut current = std::mem::take(&mut self.current);
        // A published layer is never appended to again, so each array's growth
        // slack becomes retained memory. Reclaim it only when the copy that
        // `shrink_to_fit` performs is worth it. `tokens` and `hashes` are
        // shared immediately below, and `share` moves the buffer into an `Arc`
        // without copying it, so an unconditional shrink there would copy the
        // whole array only for `share` to borrow the copy's source.
        shrink_if_slack_warrants(&mut current.content.nodes);
        current.content.tokens.shrink_to_fit_if_warranted();
        current.content.hashes.shrink_to_fit_if_warranted();
        shrink_if_slack_warrants(&mut current.content.chunks);
        // A published layer never appends again, so its packed arrays move into
        // a shared owner here. That is what lets a later writer adopt the layer
        // without copying its typed payload.
        current.content.tokens.share();
        current.content.hashes.share();
        // Only a layer this writer can still scan needs a dedup index. After
        // the base is sealed, dedup reaches only the pinned base and the open
        // write layer, so a private layer's index would never be read; it is
        // 16 B per node — a quarter of `NodeRecord` — and building it costs a
        // full pass plus a sort. A private layer therefore carries none, and
        // `LayeredSegmentBuilder::over` rebuilds one for any layer an adopting
        // writer can scan.
        //
        // Exactly one candidate entry exists per interned node, so the index
        // size is known before the first entry: an unreserved `collect` would
        // regrow and recopy its own prefix for every layer.
        if self.base_frontier.is_none_or(|frontier| ordinal < frontier) {
            let mut index = Vec::with_capacity(current.content.nodes.len());
            index.extend(
                current
                    .candidates
                    .into_iter()
                    .flat_map(|(hash, locals)| locals.into_iter().map(move |local| (hash, local))),
            );
            index.sort_unstable();
            current.content.filter = filter_for(&index);
            current.content.index = index;
        }
        self.frozen.total_len += current.content.nodes.len();
        self.frozen.layers.push(LayerSlot {
            ordinal,
            first_chunk: self.frozen.layout.next_chunk,
            next_chunk,
            content: Arc::new(current.content),
        });
        self.frozen.layout = SnapshotLayout {
            next_layer,
            next_chunk,
        };
        Ok(())
    }

    /// Publish immutable shallow owners while continuing in a fresh layer.
    pub fn freeze_and_snapshot(&mut self) -> Result<Arc<LayeredSegmentStore>> {
        self.new_layer()?;
        Ok(Arc::new(self.frozen.clone()))
    }

    /// Publish content and program owners together, aligning even empty/program-only layers.
    /// No snapshot escapes if either publication step fails.
    pub fn freeze_with_programs(
        &mut self,
        programs: &mut crate::segment_store::program::ProgramBuilder,
    ) -> Result<StoreProgramSnapshot> {
        self.freeze_with_programs_observed(programs, None)
    }

    /// Publish content and program owners together, observing the validation tail.
    ///
    /// Identical to [`Self::freeze_with_programs`], but reports the
    /// `ProgramArena::validate` interval to `observer` when one is supplied.
    /// The observer only reads a clock; it cannot change what is published.
    pub fn freeze_with_programs_observed(
        &mut self,
        programs: &mut crate::segment_store::program::ProgramBuilder,
        observer: Option<&dyn FreezePhaseObserver>,
    ) -> Result<StoreProgramSnapshot> {
        // Bounded rollback checkpoints: only the live tail of either writer can
        // change before a fallible step, so the accumulated immutable layers are
        // never deep-copied here.
        let saved_content = self.checkpoint();
        let saved_programs = programs.checkpoint();
        let result = (|| {
            self.new_layer()?;
            let _ = programs.freeze_and_snapshot()?;
            let write_layer = self.write_layer().max(programs.write_layer());
            self.frozen.layout.next_layer = write_layer;
            programs.new_layer(write_layer)?;
            let store = Arc::new(self.frozen.clone());
            let snapshot = programs.freeze_and_snapshot()?;
            // Only the layers appended since the previous publication need
            // proving; sealed layers are immutable and shared by `Arc`. The
            // published store is this writer's sealed prefix, so its views
            // resolve to the bytes this writer's identity vouches for.
            let mut proven = None;
            observe_validation(observer, || {
                proven = Some(snapshot.validate_above(
                    store.as_ref(),
                    programs.validated_frontier(),
                    Some(self.identity.0),
                )?);
                Ok(())
            })?;
            if let Some(frontier) = proven {
                programs.set_validated_frontier(frontier);
            }
            Ok(StoreProgramSnapshot {
                store,
                programs: snapshot,
            })
        })();
        if result.is_err() {
            self.restore(saved_content);
            programs.restore(saved_programs);
        }
        result
    }

    /// Capture a bounded rollback checkpoint for one paired publication attempt.
    fn checkpoint(&self) -> ContentCheckpoint {
        ContentCheckpoint {
            layer_count: self.frozen.layers.len(),
            layout: self.frozen.layout,
            total_len: self.frozen.total_len,
            current: self.current.clone(),
        }
    }

    /// Restore the state captured by [`Self::checkpoint`].
    fn restore(&mut self, checkpoint: ContentCheckpoint) {
        self.frozen.layers.truncate(checkpoint.layer_count);
        self.frozen.layout = checkpoint.layout;
        self.frozen.total_len = checkpoint.total_len;
        self.current = checkpoint.current;
        // The rewound cursors let a later intern reuse a view the attempt had
        // assigned, possibly to different bytes.
        self.identity = WriterIdentity::fresh();
    }

    /// Consume both writers and publish their coordinated immutable owners.
    ///
    /// Alignment and validation match paired snapshots, but terminal ownership
    /// needs no rollback checkpoints. On error both writers are discarded and
    /// no snapshot escapes.
    pub fn finish_with_programs(
        self,
        mut programs: crate::segment_store::program::ProgramBuilder,
    ) -> Result<StoreProgramSnapshot> {
        self.finish_with_programs_observed(&mut programs, None)
    }

    /// Consume both writers, observing the validation tail.
    ///
    /// Identical to [`Self::finish_with_programs`], but reports the
    /// `ProgramArena::validate` interval to `observer` when one is supplied.
    pub fn finish_with_programs_observed(
        mut self,
        programs: &mut crate::segment_store::program::ProgramBuilder,
        observer: Option<&dyn FreezePhaseObserver>,
    ) -> Result<StoreProgramSnapshot> {
        self.new_layer()?;
        let _ = programs.freeze_and_snapshot()?;
        let write_layer = self.write_layer().max(programs.write_layer());
        self.frozen.layout.next_layer = write_layer;
        programs.new_layer(write_layer)?;
        let identity = self.identity.0;
        let store = Arc::new(self.frozen);
        let snapshot = programs.freeze_and_snapshot()?;
        observe_validation(observer, || {
            snapshot.validate_above(
                store.as_ref(),
                programs.validated_frontier(),
                Some(identity),
            )?;
            Ok(())
        })?;
        Ok(StoreProgramSnapshot {
            store,
            programs: snapshot,
        })
    }

    /// Evict both owners under the same caller-proven program watermark.
    pub fn evict_with_programs(
        &mut self,
        programs: &mut crate::segment_store::program::ProgramBuilder,
        layer: u32,
    ) -> Result<()> {
        if layer > self.write_layer() || layer > programs.write_layer() {
            return Err(invalid("paired eviction exceeds a publication frontier"));
        }
        programs.evict_below(layer)?;
        self.evict_below(layer)
    }

    /// An immutable snapshot of the published layers only, ignoring the open
    /// write layer.
    ///
    /// Unlike [`SegmentStore::snapshot`], this never fails on unpublished
    /// content: a reader on another thread can take it while a writer is
    /// mid-way through filling the next layer, and it sees exactly the layers
    /// that were published before it. The snapshot shares each layer's
    /// content by `Arc`, so it is cheap and pins those layers until it drops.
    pub fn published_snapshot(&self) -> LayeredSegmentStore {
        self.frozen.clone()
    }

    /// Consume this writer after sealing its last layer.
    pub fn freeze(mut self) -> Result<LayeredSegmentStore> {
        self.new_layer()?;
        Ok(self.frozen)
    }

    /// Roll back unpublished byte/typed cursors, candidate entries and layer owners.
    /// Callers must coordinate their program transaction and publish only on success.
    pub fn try_transaction<T, E>(
        &mut self,
        operation: impl FnOnce(&mut Self) -> std::result::Result<T, E>,
    ) -> std::result::Result<T, E> {
        let mut enclosing_undo = self
            .transaction_undo
            .replace(ContentTransactionUndo { tail: None });
        let checkpoint = self.transaction_checkpoint();
        let result = operation(self);
        if result.is_err() {
            self.restore_transaction(checkpoint);
        } else if let Some(enclosing) = enclosing_undo.as_mut()
            && enclosing.tail.is_none()
        {
            // A successful child may perform its parent's first publication.
            // Preserve that tail for the parent, but never replace an earlier one.
            enclosing.tail = self
                .transaction_undo
                .as_mut()
                .and_then(|undo| undo.tail.take());
        }
        self.transaction_undo = enclosing_undo;
        result
    }

    /// Capture a rollback checkpoint for one arbitrary transaction body.
    ///
    /// The closure may intern (append to the live tail), publish (`new_layer`),
    /// evict a published prefix or remove one published layer. Published layer
    /// owners are cloned because eviction and removal drop owners that no
    /// high-water mark can restore, and each slot holds an `Arc`, so the clone
    /// is shallow. The live tail is recorded by length only; a body that
    /// published it leaves the copy taken by [`Self::new_layer`].
    fn transaction_checkpoint(&self) -> ContentTransactionCheckpoint {
        ContentTransactionCheckpoint {
            layers: self.frozen.layers.clone(),
            layout: self.frozen.layout,
            total_len: self.frozen.total_len,
            base_frontier: self.base_frontier,
            #[cfg(test)]
            force_collision: self.force_collision,
            nodes: self.current.content.nodes.len(),
            chunks: self.current.content.chunks.len(),
            tokens: self.current.content.tokens.len(),
            hashes: self.current.content.hashes.len(),
            open: self.current.open.as_ref().map(Vec::len),
        }
    }

    /// Restore the state captured by [`Self::transaction_checkpoint`].
    fn restore_transaction(&mut self, checkpoint: ContentTransactionCheckpoint) {
        // A body that published the live tail moved it into an immutable layer
        // and left a fresh tail behind; restore the copy taken before the move.
        if let Some(tail) = self
            .transaction_undo
            .as_ref()
            .and_then(|undo| undo.tail.as_ref())
        {
            self.current = tail.clone();
        }
        // An open chunk the transaction sealed now lives in the chunk list it
        // was pushed to, and the live open (if any) is a fresh buffer that
        // belongs to the transaction. Recover the saved bytes from the list
        // before truncating it.
        if let Some(saved) = checkpoint.open {
            // `seal_chunk` is the only path that clears the open chunk, and it
            // publishes that chunk to the list first: a chunk past the
            // checkpoint is the saved open chunk.
            if let Some(published) = self.current.content.chunks.get(checkpoint.chunks) {
                let mut open = published.to_vec();
                open.truncate(saved);
                self.current.open = Some(open);
            } else if let Some(open) = self.current.open.as_mut() {
                open.truncate(saved);
            }
        } else {
            self.current.open = None;
        }
        // The live tail only ever appends, so truncating to the saved bounds
        // restores it exactly.
        self.current.content.chunks.truncate(checkpoint.chunks);
        self.current.content.nodes.truncate(checkpoint.nodes);
        self.current.content.tokens.truncate(checkpoint.tokens);
        self.current.content.hashes.truncate(checkpoint.hashes);
        // Candidate buckets only ever gain the appended node's local, so
        // dropping locals at or above the saved node count is exact.
        self.current.candidates.retain(|_, locals| {
            locals.retain(|local| (*local as usize) < checkpoint.nodes);
            !locals.is_empty()
        });
        self.frozen.layers = checkpoint.layers;
        self.frozen.layout = checkpoint.layout;
        self.frozen.total_len = checkpoint.total_len;
        self.base_frontier = checkpoint.base_frontier;
        // The rewound cursors let a later intern reuse a view the body had
        // assigned, possibly to different bytes.
        self.identity = WriterIdentity::fresh();
        #[cfg(test)]
        {
            self.force_collision = checkpoint.force_collision;
        }
    }

    /// Pin every published layer as the run-lifetime base and make later
    /// layers private.
    ///
    /// Afterwards content dedups only against the base and its own write
    /// layer, so each later layer is self-contained and
    /// [`Self::remove_layer`] can drop it while other layers stay live.
    /// Returns the first removable ordinal.
    pub fn seal_base(&mut self) -> Result<u32> {
        if self.base_frontier.is_some() {
            return Err(invalid("the run-lifetime base layer is already sealed"));
        }
        self.new_layer()?;
        let frontier = self.write_layer();
        self.base_frontier = Some(frontier);
        Ok(frontier)
    }

    /// Publish the open write layer and return its ordinal, or `None` when it
    /// is empty and so consumed no ordinal.
    pub fn publish_layer(&mut self) -> Result<Option<u32>> {
        let ordinal = self.write_layer();
        let published = !self.current.content.nodes.is_empty();
        self.new_layer()?;
        Ok(published.then_some(ordinal))
    }

    /// Remove one published private layer, keeping the pinned base and every
    /// other live layer.
    ///
    /// Its handles and byte views become unreachable through this writer and
    /// every later snapshot, and its ordinal is never recycled. Snapshots
    /// published before the removal keep their own pins; the layer's memory is
    /// released when the last of them drops.
    pub fn remove_layer(&mut self, ordinal: u32) -> Result<()> {
        let frontier = self
            .base_frontier
            .ok_or_else(|| invalid("seal the base layer before removing a single layer"))?;
        if ordinal < frontier {
            return Err(invalid("the pinned base layer is never removed"));
        }
        let index = self
            .frozen
            .layers
            .binary_search_by_key(&ordinal, |slot| slot.ordinal)
            .map_err(|_| invalid("no published content layer has that ordinal"))?;
        let slot = self.frozen.layers.remove(index);
        self.frozen.total_len -= slot.content.nodes.len();
        Ok(())
    }

    /// Remove one tree's content layer and its program views in one step.
    ///
    /// Both writers must have sealed the same base frontier. Programs are
    /// purged first, so no retained program can name removed content.
    pub fn remove_layer_with_programs(
        &mut self,
        programs: &mut crate::segment_store::program::ProgramBuilder,
        ordinal: u32,
    ) -> Result<()> {
        if self.base_frontier.is_none() || programs.base_frontier() != self.base_frontier {
            return Err(invalid(
                "content and programs must share one sealed base frontier",
            ));
        }
        if self
            .frozen
            .layers
            .binary_search_by_key(&ordinal, |slot| slot.ordinal)
            .is_err()
        {
            return Err(invalid("no published content layer has that ordinal"));
        }
        programs.remove_layer(ordinal)?;
        self.remove_layer(ordinal)
    }

    /// Drop accessible frozen layers below a caller-proven program watermark.
    /// Ordinal high-water marks are retained; old snapshots keep their own pins.
    pub fn evict_below(&mut self, layer: u32) -> Result<()> {
        if layer > self.write_layer() {
            return Err(invalid("eviction exceeds published content frontier"));
        }
        self.frozen.layers.retain(|slot| slot.ordinal >= layer);
        self.frozen.total_len = self
            .frozen
            .layers
            .iter()
            .map(|slot| slot.content.nodes.len())
            .sum();
        Ok(())
    }
}

impl SegmentStore for LayeredSegmentBuilder {
    fn content_identity(&self) -> Option<ContentIdentity> {
        Some(self.identity.0)
    }
    fn node(&self, handle: Handle) -> Option<NodeView<'_>> {
        if handle.layer() == self.write_layer() {
            self.current
                .content
                .node(handle.local(), |view| self.current_bytes(view).ok())
        } else {
            self.frozen.node(handle)
        }
    }
    fn bytes(&self, view: ByteView) -> Result<&[u8]> {
        if view.chunk >= self.frozen.layout.next_chunk {
            self.current_bytes(view)
        } else {
            self.frozen.bytes(view)
        }
    }
    fn shared(&self, view: ByteView) -> Result<Bytes> {
        self.bytes(view)?;
        if view.chunk < self.frozen.layout.next_chunk {
            return self.frozen.shared(view);
        }
        let local = (view.chunk - self.frozen.layout.next_chunk) as usize;
        match self.current.content.chunks.get(local) {
            Some(bytes) => Ok(bytes.slice(view.range()?)),
            None => Err(SegmentError::UnsealedChunk(view.chunk)),
        }
    }
    fn snapshot(&self) -> Result<LayeredSegmentStore> {
        if !self.current.content.nodes.is_empty() || self.current.open.is_some() {
            return Err(invalid(
                "publish mutable content before requesting an immutable snapshot",
            ));
        }
        self.frozen.snapshot()
    }
    fn snapshot_layout(&self) -> SnapshotLayout {
        self.frozen.layout
    }
    fn view_layer(&self, view: ByteView) -> Result<u32> {
        // Dispatch on the chunk's owner directly: a chunk at or past
        // `next_chunk` belongs to the write layer (sealed or open), everything
        // older in the frozen store.
        if view.chunk >= self.frozen.layout.next_chunk {
            self.current_bytes(view)?;
            Ok(self.write_layer())
        } else {
            self.frozen.view_layer(view)
        }
    }
    fn handles(&self) -> Box<dyn Iterator<Item = Handle> + '_> {
        Box::new(
            self.frozen.handles().chain(
                (0..self.current.content.nodes.len())
                    .map(|local| Handle::from_parts(self.write_layer(), local as u32)),
            ),
        )
    }
    fn len(&self) -> usize {
        self.frozen.len() + self.current.content.nodes.len()
    }
    fn record_store_memory(&self, tracker: &mut MemoryTracker) {
        self.record_memory(tracker);
    }
    fn census(&self) -> Option<SegmentCensus> {
        Some(census(self))
    }
}

/// Recompute one layer's dedup index from its packed nodes.
///
/// The index is a sorted `(fingerprint, local)` table; every candidate it
/// selects is still confirmed by exact metadata and byte comparison, so a
/// rebuild can only ever restore the same lookup behaviour.
fn layer_index(key: &FingerprintKey, slot: &LayerSlot) -> Result<Vec<(u64, u32)>> {
    let mut index = Vec::with_capacity(slot.content.nodes.len());
    for local in 0..slot.content.nodes.len() {
        let node = slot
            .node(local as u32)
            .ok_or_else(|| invalid("invalid packed node metadata"))?;
        let bytes = node.bytes.map(|view| slot.bytes(view)).transpose()?;
        index.push((fingerprint(key, node.metadata, bytes), local as u32));
    }
    index.sort_unstable();
    Ok(index)
}

fn record_layer(layer: &ContentLayer, tracker: &mut MemoryTracker) {
    tracker.vector("segments.nodes", &layer.nodes);
    tracker.vector("segments.chunks", &layer.chunks);
    tracker.vector("segments.tokens", layer.tokens.as_vec());
    tracker.vector("segments.trace_hashes", layer.hashes.as_vec());
    tracker.vector("segments.layer.index", &layer.index);
    tracker.vector("segments.layer.filter", layer.filter.words());
    for bytes in &layer.chunks {
        tracker.shared_bytes("segments.chunk.bytes", bytes);
    }
}
impl MemoryFootprintSource for LayeredSegmentStore {
    fn record_memory(&self, tracker: &mut MemoryTracker) {
        tracker.vector("segments.layers", &self.layers);
        for slot in &self.layers {
            if tracker.enter_shared(&slot.content) {
                tracker.inline_value("segments.layer.owner", slot.content.as_ref());
                record_layer(&slot.content, tracker);
            }
        }
    }
}
impl MemoryFootprintSource for LayeredSegmentBuilder {
    fn record_memory(&self, tracker: &mut MemoryTracker) {
        self.frozen.record_memory(tracker);
        record_layer(&self.current.content, tracker);
        if let Some(open) = &self.current.open {
            tracker.vector("segments.open_chunk", open);
        }
        tracker.hash_map("segments.builder.candidates", &self.current.candidates);
        for bucket in self.current.candidates.values() {
            tracker.small_vector("segments.builder.collisions", bucket);
        }
    }
}

/// Logical number and byte length of one content kind (not backing capacity).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct SegmentCensusKind {
    /// Accessible nodes.
    pub count: usize,
    /// Logical bytes plus typed IDs; shared chunk capacity is counted separately.
    pub bytes: usize,
}
/// Logical content census. Retained capacities are in `record_store_memory`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct SegmentCensus {
    /// Packed fixed node-record bytes.
    pub struct_bytes: usize,
    /// Message wires, roles and IDs.
    pub message: SegmentCensusKind,
    /// Text bytes and roles.
    pub text: SegmentCensusKind,
    /// Opaque wires.
    pub raw: SegmentCensusKind,
    /// Full arrays and unsigned IDs.
    pub token_ids: SegmentCensusKind,
    /// Encoded media.
    pub media: SegmentCensusKind,
    /// Signed source identities.
    pub trace_hash_ids: SegmentCensusKind,
}
impl std::fmt::Display for SegmentCensus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "struct={}B message={}x{}B text={}x{}B raw={}x{}B token_ids={}x{}B media={}x{}B trace_hash_ids={}x{}B",
            self.struct_bytes,
            self.message.count,
            self.message.bytes,
            self.text.count,
            self.text.bytes,
            self.raw.count,
            self.raw.bytes,
            self.token_ids.count,
            self.token_ids.bytes,
            self.media.count,
            self.media.bytes,
            self.trace_hash_ids.count,
            self.trace_hash_ids.bytes
        )
    }
}
fn census<S: SegmentStore + ?Sized>(store: &S) -> SegmentCensus {
    let mut out = SegmentCensus::default();
    for handle in store.handles() {
        let Some(node) = store.node(handle) else {
            continue;
        };
        let mut bytes = node.bytes.map_or(0, ByteView::len);
        bytes += node.role().map_or(0, str::len) + node.token_ids().map_or(0, |ids| ids.len() * 4);
        if let ContentMetadata::TraceHashIds { hash_ids, .. } = node.metadata {
            bytes += hash_ids.len() * 8;
        }
        let row = match node.kind() {
            ContentKind::Message => &mut out.message,
            ContentKind::Text => &mut out.text,
            ContentKind::Raw => &mut out.raw,
            ContentKind::TokenIds => &mut out.token_ids,
            ContentKind::Media => &mut out.media,
            ContentKind::TraceHashIds => &mut out.trace_hash_ids,
        };
        row.count += 1;
        row.bytes += bytes;
        out.struct_bytes += std::mem::size_of::<NodeRecord>();
    }
    out
}

/// Preparation-only content relocation, including payload-relative subviews.
#[derive(Debug, Default)]
pub struct StoreRelocation {
    handles: HashMap<Handle, Handle>,
    views: Vec<(ByteView, ByteView)>,
    /// Layer and chunk frontiers below which a handle or view maps to itself.
    ///
    /// Set by [`LayeredSegmentBuilder::adopt_owned_layers`]: the adopting writer
    /// holds the same base the staging writer was layered over, so a base handle
    /// or view is already correct and must not be looked up in this relocation's
    /// owned-node map. `None` means every reference must be present here.
    ///
    /// This makes [`Self::handle`] and [`Self::view`] permissive below the
    /// frontier: a relocation applied to a target that does **not** hold the same
    /// base maps those references to themselves and resolves them against the
    /// wrong bytes instead of returning `UnknownHandle`. That is exact for the
    /// one caller — which passes the same merged store it adopted into — and is
    /// not a property of this type.
    identity_below: Option<(u32, u32)>,
}
impl StoreRelocation {
    /// Start one source-to-target relocation.
    pub fn new() -> Self {
        Self::default()
    }
    /// Import every source node, checking complete semantic metadata and exact bytes.
    pub fn import_all(
        &mut self,
        source: &dyn SegmentStore,
        target: &mut LayeredSegmentBuilder,
    ) -> Result<()> {
        // A relocation already bound to a source must not be reused for another
        // one. `handles` alone does not prove that: an owned adoption whose
        // source created no content nodes returns an empty map, and the
        // `identity_below` frontier it carries would then survive into a second
        // import unchanged.
        if !self.handles.is_empty() || self.identity_below.is_some() {
            return Err(invalid("relocation already belongs to a source"));
        }
        // One mapping entry and at most one view pair per accessible node, so
        // the final size is known before the first import. A rejected
        // reservation only costs regrowth, never the import.
        let expected = source.len();
        let _ = self.handles.try_reserve(expected);
        let _ = self.views.try_reserve(expected);
        for old in source.handles() {
            let new = target.import_node(source, old)?;
            if let Some(view) = source.required_node(old)?.bytes {
                self.views.push((view, target.view(new)?));
            }
            self.handles.insert(old, new);
        }
        self.views
            .sort_unstable_by_key(|(view, _)| (view.chunk, view.offset, view.len));
        Ok(())
    }
    /// Import every source node under fingerprints the caller computed on a
    /// parallel fan-out, in `source.handles()` order.
    ///
    /// Identical to [`Self::import_all`] except that the per-byte dedup
    /// fingerprint is supplied instead of computed here, which is the only part
    /// of the import that can leave the serial pass. A fingerprint is a
    /// candidate-bucket key only; exact metadata and byte comparison still
    /// decides every dedup, so a wrong one costs a missed dedup and never
    /// admits different content.
    pub fn import_all_with_fingerprints(
        &mut self,
        source: &dyn SegmentStore,
        target: &mut LayeredSegmentBuilder,
        fingerprints: &[u64],
    ) -> Result<()> {
        // See [`Self::import_all`]: an owned adoption that created no nodes has
        // no handles but still carries an `identity_below` frontier.
        if !self.handles.is_empty() || self.identity_below.is_some() {
            return Err(invalid("relocation already belongs to a source"));
        }
        let expected = source.len();
        if fingerprints.len() != expected {
            return Err(invalid(
                "one fingerprint is required for every accessible source node",
            ));
        }
        let _ = self.handles.try_reserve(expected);
        let _ = self.views.try_reserve(expected);
        for (old, fingerprint) in source.handles().zip(fingerprints.iter().copied()) {
            let new = target.import_node_with_fingerprint(source, old, fingerprint)?;
            if let Some(view) = source.required_node(old)?.bytes {
                self.views.push((view, target.view(new)?));
            }
            self.handles.insert(old, new);
        }
        self.views
            .sort_unstable_by_key(|(view, _)| (view.chunk, view.offset, view.len));
        Ok(())
    }
    /// Map a complete semantic node.
    pub fn handle(&self, handle: Handle) -> Result<Handle> {
        match self.handles.get(&handle).copied() {
            Some(mapped) => Ok(mapped),
            // A base handle is already addressed correctly in the adopting
            // writer; only the staging writer's own layers were relocated.
            None => match self.identity_below {
                Some((layer, _)) if handle.layer() < layer => Ok(handle),
                _ => Err(SegmentError::UnknownHandle(handle)),
            },
        }
    }
    /// Map an exact subview without interpreting message-relative hole offsets.
    pub fn view(&self, view: ByteView) -> Result<ByteView> {
        // `views` is sorted by `(chunk, offset, len)` and the mapped node
        // ranges are disjoint within a chunk, so at most one distinct source
        // range contains `view`: the last entry starting at or before it.
        // Entries sharing that range are contiguous, so step back over them to
        // keep the lowest-indexed match.
        let end = u64::from(view.offset) + u64::from(view.len);
        let mut index = self
            .views
            .partition_point(|(old, _)| (old.chunk, old.offset) <= (view.chunk, view.offset));
        let mut found = None;
        while index > 0 {
            index -= 1;
            let (old, _) = &self.views[index];
            if old.chunk != view.chunk
                || old.offset > view.offset
                || end > u64::from(old.offset) + u64::from(old.len)
            {
                break;
            }
            found = Some(index);
        }
        let Some(index) = found else {
            // A view in the base the staging writer was layered over is already
            // addressed correctly in the adopting writer, which holds that same
            // base. A view in an owned layer must be present here.
            return match self.identity_below {
                Some((_, chunk)) if view.chunk < chunk => Ok(view),
                _ => Err(invalid("byte view has no imported containing node")),
            };
        };
        let (old, new) = &self.views[index];
        let start = view.offset - old.offset;
        new.slice(start..start.checked_add(view.len).ok_or_else(bad_view)?)
    }
}

fn append_range(start: usize, len: usize) -> Result<Range<u32>> {
    let start = u32::try_from(start).map_err(|_| SegmentError::SegmentCapacityExceeded)?;
    let len = u32::try_from(len).map_err(|_| SegmentError::SegmentCapacityExceeded)?;
    Ok(start
        ..start
            .checked_add(len)
            .ok_or(SegmentError::SegmentCapacityExceeded)?)
}
/// Build the exact-miss pre-filter for one published sorted hash index.
fn filter_for(index: &[(u64, u32)]) -> HashFilter {
    let mut filter = HashFilter::with_capacity(index.len());
    for &(hash, _) in index {
        filter.insert(hash);
    }
    filter
}
/// Seed for the content fingerprint.
///
/// The fingerprint is a *candidate bucket key*, never an identity: every
/// candidate it selects is still confirmed by exact metadata and byte
/// comparison in [`LayeredSegmentBuilder::matches`], so a collision costs one
/// extra comparison and can never admit different content. That makes a
/// non-cryptographic hash the right choice — the fingerprint runs once over
/// every interned byte, and it is the largest single cost of interning text.
///
/// The seed stays per-store and random so the bucket distribution is not
/// predictable from the corpus: a corpus that could steer every node into one
/// bucket would turn interning into a quadratic scan even though it still could
/// not corrupt the result.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FingerprintKey {
    seed: u64,
}

impl FingerprintKey {
    pub(crate) fn new() -> Self {
        // `RandomState` is the process entropy source already in use here; take
        // one value from it rather than hashing every node with SipHash.
        let state = RandomState::new();
        Self {
            seed: state.hash_one(0_u64),
        }
    }
}

fn fingerprint(key: &FingerprintKey, metadata: ContentMetadata<'_>, bytes: Option<&[u8]>) -> u64 {
    let mut hasher = FxHasher::default();
    // A per-store seed keeps the mapping unpredictable without paying for a
    // keyed hash over the content.
    hasher.write_u64(key.seed);
    metadata.hash(&mut hasher);
    bytes.hash(&mut hasher);
    hasher.finish()
}
fn checked_slice(bytes: &[u8], view: ByteView) -> Result<&[u8]> {
    bytes.get(view.range()?).ok_or_else(bad_view)
}
/// Translate one node record's view from its layer's chunk numbering to the
/// adopting store's.
fn shift_view(view: ByteView, from: u32, to: u32) -> Result<ByteView> {
    let local = view.chunk.checked_sub(from).ok_or_else(bad_view)?;
    Ok(ByteView::from_parts(
        to.checked_add(local)
            .ok_or(SegmentError::SegmentCapacityExceeded)?,
        view.offset,
        view.len,
    ))
}
fn bad_view() -> SegmentError {
    invalid("byte view is outside its accessible chunk")
}
/// Read one source node's exact metadata and bytes, refusing shapes an import
/// must never carry over.
fn importable<'a>(
    source: &'a dyn SegmentStore,
    handle: Handle,
) -> Result<(ContentMetadata<'a>, Option<&'a [u8]>)> {
    let node = source.required_node(handle)?;
    let bytes = node.bytes.map(|view| source.bytes(view)).transpose()?;
    match node.metadata {
        ContentMetadata::TokenIds { token_ids } => {
            validate_token_array(token_ids, bytes.ok_or_else(bad_view)?)?
        }
        ContentMetadata::TraceHashIds { block_size: 0, .. } => {
            return Err(invalid("trace hash block_size must be positive"));
        }
        _ => {}
    }
    Ok((node.metadata, bytes))
}
fn invalid(message: &str) -> SegmentError {
    SegmentError::Validation(message.into())
}
pub(crate) fn validate_token_array(ids: &[u32], wire: &[u8]) -> Result<()> {
    if ids.is_empty() {
        return Err(invalid(
            "token array must be nonempty and equal its authoritative IDs",
        ));
    }
    // A wire this crate wrote — `intern_token_ids` derives it from these exact
    // IDs, and an archive round-trip preserves it byte for byte — is already
    // the canonical rendering, so comparing it directly proves equality
    // without decoding a second full copy of the array. That decode is the
    // dominant cost of importing a token-native row.
    if canonical_token_array_matches(ids, wire) {
        return Ok(());
    }
    /// Compares every parsed element against the authoritative ID at the same
    /// position, so the wire is proven equal without building a second array.
    struct Compare<'a>(&'a [u32]);

    impl<'de> serde::de::Visitor<'de> for Compare<'_> {
        type Value = bool;

        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("a JSON array of token ids")
        }

        fn visit_seq<A>(self, mut sequence: A) -> std::result::Result<bool, A::Error>
        where
            A: serde::de::SeqAccess<'de>,
        {
            let mut index = 0;
            let mut equal = true;
            while let Some(value) = sequence.next_element::<u32>()? {
                equal &= self.0.get(index).copied() == Some(value);
                index += 1;
            }
            Ok(equal && index == self.0.len())
        }
    }

    // Any other accepted rendering (whitespace between elements, for example)
    // still has to agree with the authoritative IDs exactly. Deserialising into
    // a `Vec<u32>` would allocate a second full copy of the array for that
    // proof — and grow it geometrically, because a JSON array gives the
    // deserializer no length hint. Comparing each element as it is parsed
    // accepts exactly the same wires (same parser, same element type, same
    // trailing-data rejection) and allocates nothing.
    let mut deserializer = serde_json::Deserializer::from_slice(wire);
    let equal = serde::Deserializer::deserialize_seq(&mut deserializer, Compare(ids))
        .map_err(|error| invalid(&format!("invalid token array: {error}")))?;
    deserializer
        .end()
        .map_err(|error| invalid(&format!("invalid token array: {error}")))?;
    if !equal {
        return Err(invalid(
            "token array must be nonempty and equal its authoritative IDs",
        ));
    }
    Ok(())
}

/// Whether `wire` is exactly the canonical JSON rendering of `ids`.
///
/// `serde_json` renders a `&[u32]` as `[` + decimal digits separated by `,` +
/// `]`, with no spaces. Comparing against that rendering walks the wire once
/// and allocates nothing, which is what makes it usable on the import path.
fn canonical_token_array_matches(ids: &[u32], wire: &[u8]) -> bool {
    let Some(mut rest) = wire.strip_prefix(b"[") else {
        return false;
    };
    for (position, id) in ids.iter().enumerate() {
        if position > 0 {
            let Some(tail) = rest.strip_prefix(b",") else {
                return false;
            };
            rest = tail;
        }
        // `u32::MAX` has ten decimal digits, so this never overflows.
        let mut digits = [0_u8; 10];
        let mut value = *id;
        let mut length = 0;
        loop {
            digits[length] = b'0' + (value % 10) as u8;
            value /= 10;
            length += 1;
            if value == 0 {
                break;
            }
        }
        if rest.len() < length {
            return false;
        }
        for index in 0..length {
            if rest[index] != digits[length - 1 - index] {
                return false;
            }
        }
        rest = &rest[length..];
    }
    rest == b"]"
}

/// Canonical JSON wire for one authoritative token array.
///
/// The exact rendered length is known before serialization, so a large array is
/// emitted with one allocation instead of the serializer's geometric regrowth.
fn token_array_wire(ids: &[u32]) -> Result<Vec<u8>> {
    let digits: usize = ids
        .iter()
        .map(|id| id.checked_ilog10().map_or(1, |power| power as usize + 1))
        .sum();
    // One separator per ID but the last, plus the opening and closing bracket.
    let mut wire = Vec::with_capacity(digits.saturating_add(ids.len()).saturating_add(1));
    serde_json::to_writer(&mut wire, ids).map_err(|error| invalid(&error.to_string()))?;
    Ok(wire)
}

#[cfg(test)]
#[path = "layered_tests.rs"]
mod tests;
