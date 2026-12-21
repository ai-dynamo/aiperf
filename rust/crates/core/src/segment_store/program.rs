// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! One layered, prefix-shared program model for prompts and typed transcripts.

use std::collections::{HashMap, HashSet};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::host_probe::memory_footprint::MemoryFootprintSource;
use crate::host_probe::memory_footprint::MemoryTracker;
use crate::model::exchange::endpoint::Handle;
use bytes::Bytes;
use serde::Deserializer as _;
use serde::de::{SeqAccess, Visitor};
use serde::{Deserialize, Serialize};

mod archive;
pub mod body;
pub mod emission;

#[cfg(test)]
std::thread_local! {
    static ARENA_ID_VISITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// Grammar scans actually performed, so a test can prove that a freeze
    /// re-proves only the layers it appended.
    static WIRE_GRAMMAR_CHECKS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn reset_wire_grammar_checks() {
    WIRE_GRAMMAR_CHECKS.with(|checks| checks.set(0));
}

#[cfg(test)]
pub(crate) fn wire_grammar_checks() -> usize {
    WIRE_GRAMMAR_CHECKS.with(std::cell::Cell::get)
}

#[cfg(test)]
#[path = "program/cursor_preparation_tests.rs"]
mod cursor_preparation_tests;

use crate::segment_store::error::{SegmentError, SegmentResult};
use crate::segment_store::hash_filter::HashFilter;
use crate::segment_store::layered::{StoreRelocation, shrink_if_slack_warrants};
use crate::segment_store::segment::{
    ContentIdentity, ContentKind, ContentMetadata, SegmentStore, framed,
};
use crate::segment_store::splice_set::{
    SpliceKeys, SpliceSet, SpliceSetArena, SpliceSetArenaCheckpoint, SpliceSetTransactionCheckpoint,
};

/// A checked chunk range. Copying a view never touches a refcount.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ByteView {
    pub(crate) chunk: u32,
    pub(crate) offset: u32,
    pub(crate) len: u32,
}
impl ByteView {
    /// Resolve one complete content byte range.
    pub fn new(store: &dyn SegmentStore, handle: Handle) -> SegmentResult<Self> {
        store.view(handle)
    }
    pub(crate) const fn from_parts(chunk: u32, offset: u32, len: u32) -> Self {
        Self { chunk, offset, len }
    }
    pub(crate) fn range(self) -> SegmentResult<Range<usize>> {
        let end = self
            .offset
            .checked_add(self.len)
            .ok_or_else(|| invalid("byte view range overflow"))?;
        Ok(self.offset as usize..end as usize)
    }
    /// Exact byte count.
    pub const fn len(self) -> usize {
        self.len as usize
    }
    /// Whether this range is empty.
    pub const fn is_empty(self) -> bool {
        self.len == 0
    }
    /// Borrow a payload-relative range without allocation.
    pub fn slice(self, range: Range<u32>) -> SegmentResult<Self> {
        if range.start > range.end || range.end > self.len {
            return Err(invalid("compiled byte view range is out of bounds"));
        }
        Ok(Self {
            chunk: self.chunk,
            offset: self
                .offset
                .checked_add(range.start)
                .ok_or_else(|| invalid("byte view offset overflow"))?,
            len: range.end - range.start,
        })
    }
    /// Read under the associated snapshot borrow.
    pub fn bytes(self, store: &dyn SegmentStore) -> SegmentResult<&[u8]> {
        store.bytes(self)
    }
}

/// Typed layer/local reference in the shared program arena, never a content Handle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ProgramId(u64);
impl ProgramId {
    /// Empty program, with no owner allocation.
    pub const EMPTY: Self = Self(u64::MAX);
    /// Owning immutable or current program layer.
    pub const fn layer(self) -> u32 {
        (self.0 >> 32) as u32
    }
    /// Local program slot.
    pub const fn local(self) -> u32 {
        self.0 as u32
    }
    pub(crate) const fn from_parts(layer: u32, local: u32) -> Self {
        Self(((layer as u64) << 32) | local as u64)
    }
}
impl Default for ProgramId {
    fn default() -> Self {
        Self::EMPTY
    }
}

/// On-demand identity of typed program structure and exact item content.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ProgramIdentity([u8; 32]);
impl ProgramIdentity {
    /// Canonical digest bytes, independent of placement ordinals.
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }
}

/// Interned endpoint envelope identity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct RequestSpecId(pub u32);
/// Static request representation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum RequestPlan {
    /// Prompt interpreted inside an endpoint envelope.
    Program {
        /// Shared program root.
        program: ProgramId,
        /// Envelope owner index.
        spec: RequestSpecId,
    },
    /// Complete endpoint envelope without a prompt slot.
    Envelope {
        /// Envelope owner index.
        spec: RequestSpecId,
    },
    /// Complete authored body.
    RawBody(Handle),
}
/// Executor-local dynamic source identity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct SpliceKey(pub u32);
/// One relative range replaced by an encoded runtime value.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Hole {
    /// Range relative to its message view, never chunk-absolute.
    pub range: Range<u32>,
    /// Source replacement index.
    pub value: u32,
}
/// Typed items in the single shared program model.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum PromptItem {
    /// One compiled JSON message object.
    Seg(ByteView),
    /// Exact nonempty unsigned-ID array interior, without brackets.
    TokenIds(ByteView),
    /// Runtime-produced encoded messages.
    Splice(SpliceKey),
    /// One message with runtime-filled byte holes.
    Patched {
        /// Compiled message with placeholders.
        wire: ByteView,
        /// Ordered nonempty relative holes.
        holes: Box<[Hole]>,
        /// Runtime source.
        from: SpliceKey,
    },
    /// Typed static transcript wire/text/full-array node; HTTP prompt emission refuses it.
    Transcript(Handle),
    /// Signed trace-hash delta; never interpreted as a JSON message.
    TraceHashIds(Handle),
}
/// Static accounting, with dynamic sources added by the selected interpreter.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PromptCounts {
    /// Authoritative static tokens.
    pub tokens: u64,
    /// Static image parts.
    pub images: u32,
    /// Byte count excluding envelope/separators.
    pub bytes: u64,
    /// Comma-delimited prompt groups.
    pub messages: u64,
}
impl PromptCounts {
    fn checked_add(self, other: Self) -> SegmentResult<Self> {
        Ok(Self {
            tokens: self
                .tokens
                .checked_add(other.tokens)
                .ok_or_else(|| invalid("prompt token count overflow"))?,
            images: self
                .images
                .checked_add(other.images)
                .ok_or_else(|| invalid("prompt image count overflow"))?,
            bytes: self
                .bytes
                .checked_add(other.bytes)
                .ok_or_else(|| invalid("prompt byte count overflow"))?,
            messages: self
                .messages
                .checked_add(other.messages)
                .ok_or_else(|| invalid("prompt message count overflow"))?,
        })
    }
}

/// Prefix extension. Structural reachability is program-owned, not content ancestry.
#[derive(Debug, Clone)]
pub struct ProgramNode {
    /// Earlier compiled prefix.
    pub prefix: Option<ProgramId>,
    items: Range<u32>,
    /// Complete static totals including prefix.
    pub counts: PromptCounts,
    own_counts: PromptCounts,
    splices: SpliceSet,
    dynamic: ProgramId,
    depth: usize,
    /// Earliest layer needed by this prefix and all referenced bytes/typed metadata.
    pub min_reachable_layer: u32,
    transcript_only: bool,
    trace_block_size: Option<usize>,
    has_wire: bool,
    has_token_interior: bool,
}
#[derive(Debug, Default, Clone)]
struct ProgramLayer {
    ordinal: u32,
    nodes: Vec<Option<ProgramNode>>,
    items: Vec<PromptItem>,
    index: Vec<(u64, u32)>,
    /// Exact-miss pre-filter over `index`; see [`HashFilter`].
    filter: HashFilter,
    /// Content store every node here was grammar-proven against at append
    /// time, if there is exactly one.
    ///
    /// Set only when every node was appended by [`ProgramBuilder::node`] or by
    /// [`ProgramBuilder::import`] without caller-derived counts — both scan each
    /// wire's grammar before appending — and every one of those calls read a
    /// store reporting this same [`ContentIdentity`]. A sealed layer is
    /// immutable, so the scans hold for any later check against a store with
    /// that identity and need not repeat; against any other store they are not
    /// evidence and the layer is scanned.
    proven_against: Option<ContentIdentity>,
}

impl ProgramLayer {
    /// Install a sorted hash index together with its exact-miss pre-filter.
    ///
    /// Every path that publishes a layer — the live seal and the archive
    /// rebuild — must go through here: a layer whose index is populated but
    /// whose filter is empty would answer every probe negatively and silently
    /// stop sharing programs against it.
    fn publish_index(&mut self, index: Vec<(u64, u32)>) {
        let mut filter = HashFilter::with_capacity(index.len());
        for &(hash, _) in &index {
            filter.insert(hash);
        }
        self.index = index;
        self.filter = filter;
    }
}

/// What the live composition tail's append-time grammar scans prove.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum TailProof {
    /// Nothing appended, so nothing is left to prove.
    #[default]
    Empty,
    /// Every appended node scanned its wires against a store with this identity.
    Against(ContentIdentity),
    /// Some node was appended without a scan, or against a store without an
    /// identity or with a different one.
    Unproven,
}

impl TailProof {
    /// Account for one appended node whose scan, if any, read `proof`'s store.
    fn append(self, proof: Option<ContentIdentity>) -> Self {
        match (self, proof) {
            (Self::Empty, Some(identity)) => Self::Against(identity),
            (Self::Against(held), Some(identity)) if held == identity => self,
            _ => Self::Unproven,
        }
    }

    fn identity(self) -> Option<ContentIdentity> {
        match self {
            Self::Against(identity) => Some(identity),
            Self::Empty | Self::Unproven => None,
        }
    }
}
/// Immutable layer owners plus the current composition layer; no copied histories.
#[derive(Debug, Clone, Default)]
pub struct ProgramArena {
    layers: Vec<Arc<ProgramLayer>>,
    current: ProgramLayer,
    next_layer: u32,
    floor: u32,
    maximum_depth: usize,
    splice_sets: SpliceSetArena,
}
/// Highest sealed program layer already proven against the paired content
/// store, together with the eviction floor it was proven at.
///
/// Sealed layers are immutable owners shared by `Arc` across every successive
/// snapshot of one builder, so a layer proven once stays proven for the same
/// store. The floor is part of the proof: a lower floor makes
/// unreachable nodes accessible again, and those were never checked.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ValidatedFrontier {
    layer: u32,
    floor: u32,
}
/// Mutable hash-cons owner. Frozen candidate indexes are compact sorted slabs.
#[derive(Debug, Clone)]
pub struct ProgramBuilder {
    arena: ProgramArena,
    index: HashMap<u64, Vec<ProgramId>>,
    /// First removable ordinal once the run-lifetime base is sealed.
    base_frontier: Option<u32>,
    /// Innermost transaction's publication undo; enclosing undo lives on the call stack.
    transaction_undo: Option<ProgramTransactionUndo>,
    /// Published layers this builder has already validated against its paired
    /// content store. Program layers are append-only between evictions, so a
    /// freeze only has to prove the layers it appended.
    validated: Option<ValidatedFrontier>,
    /// Which content store, if any, the live tail's append-time scans proved
    /// every node against.
    ///
    /// `node` and `import` scan each wire's grammar and derive the node's own
    /// counts before appending, so a layer sealed from such a tail carries a
    /// proof the freeze would otherwise repeat — but only for the store they
    /// read. `import_with_own_counts` with caller-derived counts reads no
    /// payload bytes, so a node it appends leaves the tail unproven.
    tail_proof: TailProof,
    /// Successful wire-grammar scans from [`Self::node`], bound to the content
    /// writer they read.
    ///
    /// A graph lowering interns the same wire many times — a recorded history is
    /// a sliding window over a small set of distinct messages — and each
    /// occurrence otherwise re-parses the exact same bytes. The scan is a pure
    /// function of those bytes, so it runs once per distinct wire while the
    /// writer keeps resolving the view to them.
    wire_proofs: WireProofs,
}

impl Default for ProgramBuilder {
    fn default() -> Self {
        Self {
            arena: ProgramArena::default(),
            index: HashMap::new(),
            base_frontier: None,
            transaction_undo: None,
            validated: None,
            tail_proof: TailProof::Empty,
            wire_proofs: WireProofs::default(),
        }
    }
}

/// Bounded rollback checkpoint for one paired program publication attempt.
///
/// Publication only appends immutable layers and moves the live composition
/// tail, so saving the layer high-water mark plus that tail restores the exact
/// pre-call state without deep-copying every accumulated layer on each call.
/// Eviction is deliberately out of scope: it is a caller-proven watermark
/// operation that drops a *prefix* of published layers, which no bounded
/// high-water mark can restore.
#[derive(Debug, Clone)]
pub(crate) struct ProgramCheckpoint {
    layer_count: usize,
    next_layer: u32,
    floor: u32,
    maximum_depth: usize,
    current: ProgramLayer,
    index: HashMap<u64, Vec<ProgramId>>,
    splices: SpliceSetArenaCheckpoint,
    tail_proof: TailProof,
    // No `validated` here: `set_validated_frontier` is the last statement before
    // a publication succeeds, so a failed publication never changed the frontier
    // and this checkpoint has nothing to restore. The transaction checkpoint
    // below does carry it, because a body can publish and then fail.
}

/// Rollback checkpoint for one arbitrary [`ProgramBuilder::try_transaction`].
///
/// Published layer owners and splice slabs are captured by shallow clones
/// because the body may evict a prefix or remove a single layer. The live tail
/// is captured by length; a body that published it leaves a copy of it, and of
/// the hash-cons buckets it drained, in [`ProgramTransactionUndo`].
struct ProgramTransactionCheckpoint {
    layers: Vec<Arc<ProgramLayer>>,
    splices: SpliceSetTransactionCheckpoint,
    next_layer: u32,
    floor: u32,
    maximum_depth: usize,
    base_frontier: Option<u32>,
    ordinal: u32,
    nodes: usize,
    items: usize,
    validated: Option<ValidatedFrontier>,
    tail_proof: TailProof,
}

/// Live state a transaction body destroys by publishing.
///
/// `seal` moves the live composition tail into an immutable layer and drains
/// the hash-cons buckets into it, and the body may then evict that layer, so
/// the copy taken at the first publication is the only one a rollback can
/// restore from. It is taken only when a body actually publishes, so composing
/// on the hot path pays nothing.
#[derive(Debug, Clone)]
struct ProgramTransactionUndo {
    tail: Option<(ProgramLayer, HashMap<u64, Vec<ProgramId>>)>,
}

/// Caller-derived own accounting and the store it was derived against.
///
/// A proof is minted only by [`ProgramArena::own_counts_map`], which is also the
/// call that performs the grammar scan. The recorded [`ContentIdentity`] is
/// therefore always the identity of the store that was actually scanned, and a
/// caller cannot attach a different store's identity to it.
///
/// Passing these counts to [`ProgramBuilder::import_with_own_counts`] with a
/// different store records a proof that cannot match that store, so the freeze
/// re-scans. That is the property the type exists to guarantee: a token that
/// names the validated store always matches, so the only safe token is one
/// minted by scanning that store. [`OwnCounts::unproven`] builds the same
/// accounting with no proof at all, which is the honest state for counts
/// obtained some other way.
pub struct OwnCounts {
    counts: HashMap<ProgramId, PromptCounts>,
    /// Identity of the store [`ProgramArena::own_counts_map`] scanned.
    proof: Option<ContentIdentity>,
}

impl OwnCounts {
    /// Counts that were not derived by scanning a store, so no proof is claimed.
    ///
    /// The freeze re-scans every wire the imported layer names. This is the
    /// honest state for a caller that obtained counts some other way, and it is
    /// what every caller got before the proof was threaded through.
    pub fn unproven(counts: HashMap<ProgramId, PromptCounts>) -> Self {
        Self {
            counts,
            proof: None,
        }
    }

    /// The per-id counts.
    pub fn counts(&self) -> &HashMap<ProgramId, PromptCounts> {
        &self.counts
    }
}

impl ProgramBuilder {
    /// Empty layer-zero program writer.
    pub fn new() -> Self {
        Self::default()
    }
    /// Append program layers without copying immutable nodes/items/splice slabs.
    pub fn over(base: Arc<ProgramArena>, write_layer: u32) -> SegmentResult<Self> {
        if !base.current.nodes.is_empty() {
            return Err(invalid("program base must be published"));
        }
        if write_layer < base.next_layer {
            return Err(invalid("program overlay would recycle a layer ordinal"));
        }
        let mut arena = (*base).clone();
        arena.current.ordinal = write_layer;
        arena.next_layer = write_layer;
        arena.splice_sets.advance_layer(write_layer)?;
        Ok(Self {
            arena,
            index: HashMap::new(),
            base_frontier: None,
            transaction_undo: None,
            // A new pairing with a content store proves nothing yet: the base
            // arena may have been validated against a different one.
            validated: None,
            // Base layers keep the identity they were proven against, so they
            // are skipped only when frozen with that same content store.
            tail_proof: TailProof::Empty,
            // A new pairing proves nothing about this store's bytes either.
            wire_proofs: WireProofs::default(),
        })
    }
    /// Current coordinated program-layer ordinal.
    pub fn write_layer(&self) -> u32 {
        self.arena.current.ordinal
    }
    /// Validate and exactly hash-cons one extension with source-owned accounting.
    ///
    /// The wire grammar scan is memoized per distinct view for as long as this
    /// builder's paired content writer keeps resolving that view to the same
    /// bytes, so re-interning a wire a graph lowering already interned pays no
    /// second parse.
    pub fn node(
        &mut self,
        prefix: Option<ProgramId>,
        items: &[PromptItem],
        tokens: u64,
        images: u32,
        store: &dyn SegmentStore,
    ) -> SegmentResult<ProgramId> {
        let own = {
            let mut wires = WireValidation::persistent(store, &mut self.wire_proofs);
            own_counts_with_validation(items, tokens, images, store, Some(&mut wires))?
        };
        self.node_with_own(prefix, items, own, store.content_identity(), store)
    }

    /// Append one extension under an already-computed own accounting.
    ///
    /// [`Self::node`] derives `own` from `items` by reading and validating every
    /// wire the extension names, which is the only part of interning that
    /// touches payload bytes. [`Self::import_with_own_counts`] derives those
    /// counts on a parallel fan-out and reaches this path, so the serial import
    /// pays no payload read. The accounting is never caller-supplied unchecked:
    /// that import verifies every count against its source node.
    ///
    /// `proof` is the identity of the store whose bytes were grammar-scanned
    /// while deriving `own`, or `None` when nothing was scanned.
    fn node_with_own(
        &mut self,
        prefix: Option<ProgramId>,
        items: &[PromptItem],
        own: PromptCounts,
        proof: Option<ContentIdentity>,
        store: &dyn SegmentStore,
    ) -> SegmentResult<ProgramId> {
        let prefix = prefix.filter(|id| *id != ProgramId::EMPTY);
        if let Some(id) = prefix {
            self.arena.node(id)?;
        }
        if items.is_empty() && own.tokens == 0 && own.images == 0 {
            return Ok(prefix.unwrap_or_default());
        }
        let layer = self.write_layer();
        layer
            .checked_add(1)
            .ok_or_else(|| invalid("program layer capacity exceeded"))?;
        self.refuse_cross_layer(prefix, items, store)?;
        let mut hasher = DefaultHasher::new();
        (prefix, items, own).hash(&mut hasher);
        let hash = hasher.finish();
        if let Some(candidates) = self.index.get(&hash) {
            for &id in candidates {
                if self.is_shareable(id.layer()) && self.arena.matches(id, prefix, items, own)? {
                    return Ok(id);
                }
            }
        }
        let frontier = self.base_frontier;
        for frozen in self
            .arena
            .layers
            .iter()
            .take_while(|layer| frontier.is_none_or(|frontier| layer.ordinal < frontier))
        {
            // A published layer's filter answers the common case — this hash is
            // new — from one memory line instead of `log2(len)` cache misses in
            // the sorted slab below. A positive answer still runs that probe.
            if !frozen.filter.might_contain(hash) {
                continue;
            }
            let start = frozen.index.partition_point(|entry| entry.0 < hash);
            for &(candidate, local) in &frozen.index[start..] {
                if candidate != hash {
                    break;
                }
                let id = ProgramId::from_parts(frozen.ordinal, local);
                if self.arena.node(id).is_ok() && self.arena.matches(id, prefix, items, own)? {
                    return Ok(id);
                }
            }
        }
        let local = u32::try_from(self.arena.current.nodes.len())
            .map_err(|_| invalid("too many programs in a layer"))?;
        let id = ProgramId::from_parts(layer, local);
        let node = self.arena.derive_node(id, prefix, items, own, store)?;
        let start = u32::try_from(self.arena.current.items.len())
            .map_err(|_| invalid("too many prompt items"))?;
        let end = start
            .checked_add(u32::try_from(items.len()).map_err(|_| invalid("too many prompt items"))?)
            .ok_or_else(|| invalid("too many prompt items"))?;
        if node.min_reachable_layer >= self.arena.floor {
            self.arena.maximum_depth = self.arena.maximum_depth.max(node.depth);
        }
        self.arena.current.items.extend_from_slice(items);
        self.arena.current.nodes.push(Some(ProgramNode {
            items: start..end,
            ..node
        }));
        self.tail_proof = self.tail_proof.append(proof);
        self.index.entry(hash).or_default().push(id);
        Ok(id)
    }
    /// Re-intern source programs against content already placed into this store.
    pub fn import(
        &mut self,
        source: &ProgramArena,
        store: &dyn SegmentStore,
    ) -> SegmentResult<HashMap<ProgramId, ProgramId>> {
        self.import_with_own_counts(source, store, None)
    }

    /// Re-intern source programs under caller-derived own accounting.
    ///
    /// Identical to [`Self::import`] except that the per-node own counts — the
    /// only part of interning that reads and validates payload bytes — are
    /// supplied instead of derived here. A caller that imports a large source
    /// arena can derive them on a parallel fan-out with
    /// [`ProgramArena::own_counts`], which leaves only the hash-consing and
    /// append work on the serial path. A supplied count is checked against the
    /// source node's own counts, so a wrong one is refused rather than admitted.
    ///
    /// `own_counts` carries both the counts and the [`ContentIdentity`] of the
    /// store [`ProgramArena::own_counts_map`] scanned to derive them. Supplying
    /// it lets the published layer record that its wires were grammar-proven
    /// against that store, so a later validation against the same store skips
    /// the scan it would otherwise repeat.
    ///
    /// The proof is minted by the scan, never supplied by the caller, so it
    /// names the store that was actually scanned. It is recorded only when it
    /// equals `store`'s own identity; against any other store nothing is
    /// recorded and the freeze scans. The binding is to the scan, not to the
    /// caller's word.
    pub fn import_with_own_counts(
        &mut self,
        source: &ProgramArena,
        store: &dyn SegmentStore,
        own_counts: Option<&OwnCounts>,
    ) -> SegmentResult<HashMap<ProgramId, ProgramId>> {
        let mut ids = HashMap::with_capacity(source.len() + 1);
        ids.insert(ProgramId::EMPTY, ProgramId::EMPTY);
        // Caller-derived counts reach `node_with_own` without reading payload
        // bytes, so a node they append carries no grammar proof of its own; the
        // caller's proof is the only evidence there is. `None` derives the
        // counts here by scanning `store`, which the proof then names.
        let proof = match own_counts {
            // The proof was minted by the scan, so it names the store that was
            // actually scanned. Record it only when that is the store being
            // imported into; otherwise record nothing and let the freeze scan.
            Some(own_counts) => own_counts
                .proof
                .filter(|proof| store.content_identity() == Some(*proof)),
            None => store.content_identity(),
        };
        for id in source.ids() {
            let node = source.node(id)?;
            let prefix = node
                .prefix
                .map(|prefix| {
                    ids.get(&prefix)
                        .copied()
                        .ok_or_else(|| invalid("imported prefix is unavailable"))
                })
                .transpose()?;
            let own = match own_counts {
                Some(own_counts) => {
                    let own =
                        own_counts.counts.get(&id).copied().ok_or_else(|| {
                            invalid("imported program own counts are unavailable")
                        })?;
                    if own != node.own_counts {
                        return Err(invalid(
                            "imported program own counts disagree with the source node",
                        ));
                    }
                    own
                }
                None => own_counts_for(source, id, store)?,
            };
            let mapped = self.node_with_own(prefix, source.own_items(id)?, own, proof, store)?;
            ids.insert(id, mapped);
        }
        Ok(ids)
    }
    /// Read current and published program layers while compiling.
    pub fn arena(&self) -> &ProgramArena {
        &self.arena
    }
    fn seal(&mut self) {
        if self.arena.current.nodes.is_empty() {
            return;
        }
        // Publishing moves the tail into an immutable layer the body may then
        // evict and drains the buckets into it, so keep the only copy a
        // rollback can restore them from.
        if self
            .transaction_undo
            .as_ref()
            .is_some_and(|undo| undo.tail.is_none())
        {
            let tail = (self.arena.current.clone(), self.index.clone());
            if let Some(undo) = self.transaction_undo.as_mut() {
                undo.tail = Some(tail);
            }
        }
        let mut layer = std::mem::take(&mut self.arena.current);
        // Exactly one index entry exists per published node, so the size is
        // known before the first entry: an unreserved `collect` would regrow
        // and recopy its own prefix for every layer.
        let mut index = Vec::with_capacity(layer.nodes.len());
        index.extend(
            self.index
                .drain()
                .flat_map(|(hash, ids)| ids.into_iter().map(move |id| (hash, id.local()))),
        );
        index.sort_unstable();
        layer.publish_index(index);
        // A published layer is never appended to again, so its growth slack is
        // retained memory. Reclaim it only when the copy `shrink_to_fit`
        // performs is worth it; the same policy `seal_chunk` applies to a
        // chunk's tail.
        shrink_if_slack_warrants(&mut layer.nodes);
        shrink_if_slack_warrants(&mut layer.items);
        layer.proven_against = self.tail_proof.identity();
        self.tail_proof = TailProof::Empty;
        self.arena.next_layer = layer.ordinal + 1; // node() checked exhaustion before insertion.
        self.arena.current.ordinal = self.arena.next_layer;
        self.arena.layers.push(Arc::new(layer));
        self.arena.splice_sets.seal();
    }
    /// Publish current nodes and move to an explicitly coordinated layer.
    pub fn new_layer(&mut self, write_layer: u32) -> SegmentResult<()> {
        if write_layer < self.write_layer()
            || (!self.arena.current.nodes.is_empty() && write_layer == self.write_layer())
        {
            return Err(invalid("program publication must advance its layer"));
        }
        self.seal();
        if write_layer < self.arena.next_layer {
            return Err(invalid("program layer ordinal would be recycled"));
        }
        self.arena.current.ordinal = write_layer;
        self.arena.next_layer = write_layer;
        self.arena.splice_sets.advance_layer(write_layer)
    }
    /// Publish a shallow immutable snapshot and keep writing in the next layer.
    pub fn freeze_and_snapshot(&mut self) -> SegmentResult<Arc<ProgramArena>> {
        self.seal();
        self.arena.splice_sets.advance_layer(self.write_layer())?;
        Ok(Arc::new(self.arena.clone()))
    }
    /// Finish preparation, dropping the mutable hash-cons buckets.
    pub fn finish(mut self) -> Arc<ProgramArena> {
        self.seal();
        Arc::new(self.arena)
    }
    /// Roll back unpublished program/slab/index state alongside a content transaction.
    pub fn try_transaction<T, E>(
        &mut self,
        operation: impl FnOnce(&mut Self) -> Result<T, E>,
    ) -> Result<T, E> {
        let mut enclosing_undo = self
            .transaction_undo
            .replace(ProgramTransactionUndo { tail: None });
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
    /// The body may compose (append to the live tail), publish (`new_layer`),
    /// evict a published prefix or remove one published layer. Published layer
    /// owners and splice slabs are cloned because eviction and removal drop
    /// owners that no high-water mark restores, and both hold `Arc`s, so the
    /// clones are shallow. The live tail is recorded by length; a body that
    /// published it leaves the copy taken by [`Self::seal`].
    fn transaction_checkpoint(&self) -> ProgramTransactionCheckpoint {
        ProgramTransactionCheckpoint {
            layers: self.arena.layers.clone(),
            splices: self.arena.splice_sets.transaction_checkpoint(),
            next_layer: self.arena.next_layer,
            floor: self.arena.floor,
            maximum_depth: self.arena.maximum_depth,
            base_frontier: self.base_frontier,
            ordinal: self.arena.current.ordinal,
            nodes: self.arena.current.nodes.len(),
            items: self.arena.current.items.len(),
            validated: self.validated,
            tail_proof: self.tail_proof,
        }
    }

    /// Restore the state captured by [`Self::transaction_checkpoint`].
    fn restore_transaction(&mut self, checkpoint: ProgramTransactionCheckpoint) {
        // A body that published the live tail moved it into an immutable layer
        // and drained the hash-cons buckets into it; restore the copies taken
        // before that move.
        if let Some((tail, index)) = self
            .transaction_undo
            .as_ref()
            .and_then(|undo| undo.tail.as_ref())
        {
            self.arena.current = tail.clone();
            self.index = index.clone();
        }
        // The live tail only ever appends, so truncating to the saved bounds
        // restores it exactly.
        self.arena.current.nodes.truncate(checkpoint.nodes);
        self.arena.current.items.truncate(checkpoint.items);
        self.arena.current.index.clear();
        // `new_layer` moves the live ordinal even when an empty tail publishes
        // nothing, so the saved ordinal is restored explicitly.
        self.arena.current.ordinal = checkpoint.ordinal;
        // Buckets only ever gain the composed node's id, so dropping ids at or
        // above the saved local in the saved layer is exact.
        let ordinal = checkpoint.ordinal;
        let nodes = u32::try_from(checkpoint.nodes).unwrap_or(u32::MAX);
        self.index.retain(|_, ids| {
            ids.retain(|id| id.layer() < ordinal || (id.layer() == ordinal && id.local() < nodes));
            !ids.is_empty()
        });
        self.arena.layers = checkpoint.layers;
        self.arena.next_layer = checkpoint.next_layer;
        self.arena.floor = checkpoint.floor;
        self.arena.maximum_depth = checkpoint.maximum_depth;
        self.base_frontier = checkpoint.base_frontier;
        // A rollback rewinds layer ordinals, so a layer at or below the saved
        // frontier may be rebuilt with different content. Restore the proof
        // bound with the layers it described.
        self.validated = checkpoint.validated;
        self.tail_proof = checkpoint.tail_proof;
        self.arena
            .splice_sets
            .restore_transaction(checkpoint.splices);
    }
    /// Evict under the same proven layer watermark as content; never recycle ordinals.
    pub fn evict_below(&mut self, layer: u32) -> SegmentResult<()> {
        if layer > self.write_layer() {
            return Err(invalid("program eviction exceeds publication frontier"));
        }
        self.arena.layers.retain(|owner| owner.ordinal >= layer);
        self.arena.floor = self.arena.floor.max(layer);
        self.arena.splice_sets.evict_below(layer);
        self.arena.refresh_maximum_depth();
        let arena = &self.arena;
        self.index.retain(|_, ids| {
            ids.retain(|id| arena.node(*id).is_ok());
            !ids.is_empty()
        });
        Ok(())
    }
    /// Pin every program layer below `frontier` as the run-lifetime base and
    /// make later layers private.
    ///
    /// Afterwards a program may name only the base and its own write layer,
    /// both for its prefix and for referenced content, so
    /// [`Self::remove_layer`] can drop one layer while other layers stay live.
    pub fn seal_base(&mut self, frontier: u32) -> SegmentResult<()> {
        if self.base_frontier.is_some() {
            return Err(invalid("the program base layer is already sealed"));
        }
        if !self.arena.current.nodes.is_empty() || frontier < self.write_layer() {
            return Err(invalid("publish the program base before sealing it"));
        }
        self.new_layer(frontier)?;
        self.base_frontier = Some(frontier);
        Ok(())
    }
    /// First removable ordinal, when the base is sealed.
    pub fn base_frontier(&self) -> Option<u32> {
        self.base_frontier
    }
    /// Remove one published private program layer and its splice slab,
    /// purging hash-cons candidates that name it. An ordinal that published
    /// no programs is accepted; the ordinal is never recycled.
    pub fn remove_layer(&mut self, ordinal: u32) -> SegmentResult<()> {
        let frontier = self
            .base_frontier
            .ok_or_else(|| invalid("seal the program base before removing a single layer"))?;
        if ordinal < frontier {
            return Err(invalid("the pinned program base layer is never removed"));
        }
        if ordinal >= self.write_layer() {
            return Err(invalid("only a published program layer can be removed"));
        }
        if let Ok(index) = self
            .arena
            .layers
            .binary_search_by_key(&ordinal, |layer| layer.ordinal)
        {
            self.arena.layers.remove(index);
        }
        self.arena.splice_sets.remove_layer(ordinal);
        self.arena.refresh_maximum_depth();
        self.index.retain(|_, ids| {
            ids.retain(|id| id.layer() != ordinal);
            !ids.is_empty()
        });
        Ok(())
    }
    fn is_shareable(&self, layer: u32) -> bool {
        self.base_frontier
            .is_none_or(|frontier| layer < frontier || layer == self.write_layer())
    }
    /// Refuse a private program that names another private layer.
    fn refuse_cross_layer(
        &self,
        prefix: Option<ProgramId>,
        items: &[PromptItem],
        store: &dyn SegmentStore,
    ) -> SegmentResult<()> {
        if self.base_frontier.is_none() {
            return Ok(());
        }
        if prefix.is_some_and(|id| !self.is_shareable(id.layer())) {
            return Err(invalid(
                "a private program prefix names another private layer",
            ));
        }
        for item in items {
            let layer = match item {
                PromptItem::Seg(view)
                | PromptItem::TokenIds(view)
                | PromptItem::Patched { wire: view, .. } => store.view_layer(*view)?,
                PromptItem::Transcript(handle) | PromptItem::TraceHashIds(handle) => handle.layer(),
                PromptItem::Splice(_) => continue,
            };
            if !self.is_shareable(layer) {
                return Err(invalid(
                    "a private program names another private content layer",
                ));
            }
        }
        Ok(())
    }
    /// Capture a bounded rollback checkpoint for one publication attempt.
    pub(crate) fn checkpoint(&self) -> ProgramCheckpoint {
        ProgramCheckpoint {
            layer_count: self.arena.layers.len(),
            next_layer: self.arena.next_layer,
            floor: self.arena.floor,
            maximum_depth: self.arena.maximum_depth,
            current: self.arena.current.clone(),
            index: self.index.clone(),
            splices: self.arena.splice_sets.checkpoint(),
            tail_proof: self.tail_proof,
        }
    }
    /// Restore the state captured by [`Self::checkpoint`].
    pub(crate) fn restore(&mut self, checkpoint: ProgramCheckpoint) {
        self.arena.layers.truncate(checkpoint.layer_count);
        self.arena.next_layer = checkpoint.next_layer;
        self.arena.floor = checkpoint.floor;
        self.arena.maximum_depth = checkpoint.maximum_depth;
        self.arena.current = checkpoint.current;
        self.index = checkpoint.index;
        self.arena.splice_sets.restore(checkpoint.splices);
        self.tail_proof = checkpoint.tail_proof;
    }
    /// Published layers already proven against this builder's content store.
    pub(crate) const fn validated_frontier(&self) -> Option<ValidatedFrontier> {
        self.validated
    }
    /// Record the frontier proven by a successful
    /// [`ProgramArena::validate_above`] call.
    pub(crate) fn set_validated_frontier(&mut self, frontier: Option<ValidatedFrontier>) {
        self.validated = frontier;
    }
}

impl ProgramArena {
    fn refresh_maximum_depth(&mut self) {
        self.maximum_depth = self
            .ids()
            .filter_map(|id| self.node(id).ok().map(|node| node.depth))
            .max()
            .unwrap_or(0);
    }

    fn layer(&self, ordinal: u32) -> Option<&ProgramLayer> {
        if self.current.ordinal == ordinal && !self.current.nodes.is_empty() {
            return Some(&self.current);
        }
        self.layers
            .binary_search_by_key(&ordinal, |layer| layer.ordinal)
            .ok()
            .map(|index| self.layers[index].as_ref())
    }
    /// Accessible nodes, excluding evicted dependencies.
    pub fn len(&self) -> usize {
        self.ids().count()
    }
    /// Whether no accessible programs are stored.
    pub fn is_empty(&self) -> bool {
        self.ids().next().is_none()
    }
    /// Whether this arena was published from `base` by appending layers only.
    ///
    /// A program id is a `(layer, local)` pair and sealed layers are immutable
    /// owners shared by `Arc`, so when `base`'s published layers are a prefix of
    /// this arena's, every id that resolves in `base` resolves here to the same
    /// program. Callers use this to carry a per-id derivation — a classification
    /// of a program's prefix chain and items — across successive snapshots of one
    /// builder instead of recomputing it for each snapshot.
    ///
    /// `base` must be a published snapshot: an unsealed current layer is not
    /// part of `layers` and so is not shared.
    pub fn extends(&self, base: &Self) -> bool {
        base.current.nodes.is_empty()
            && base.layers.len() <= self.layers.len()
            && base
                .layers
                .iter()
                .zip(&self.layers)
                .all(|(base, next)| Arc::ptr_eq(base, next))
    }
    /// Prefix-before-child identities, preserving layer/local ordinals after eviction.
    pub fn ids(&self) -> impl Iterator<Item = ProgramId> + '_ {
        self.layers
            .iter()
            .map(Arc::as_ref)
            .chain(std::iter::once(&self.current))
            .flat_map(move |layer| {
                layer
                    .nodes
                    .iter()
                    .enumerate()
                    .filter_map(move |(local, node)| {
                        node.as_ref()
                            .filter(|node| node.min_reachable_layer >= self.floor)
                            .map(|_| {
                                #[cfg(test)]
                                ARENA_ID_VISITS.with(|visits| visits.set(visits.get() + 1));
                                ProgramId::from_parts(layer.ordinal, local as u32)
                            })
                    })
            })
    }
    /// Number of own items in retained accessible programs.
    pub fn item_count(&self) -> usize {
        self.ids()
            .map(|id| {
                self.node(id)
                    .map_or(0, |node| (node.items.end - node.items.start) as usize)
            })
            .sum()
    }
    /// Reserved item slots across all retained slabs.
    pub fn item_capacity(&self) -> usize {
        self.layers
            .iter()
            .map(|layer| layer.items.capacity())
            .sum::<usize>()
            + self.current.items.capacity()
    }
    /// Resolve one typed program reference.
    pub fn node(&self, id: ProgramId) -> SegmentResult<&ProgramNode> {
        if id == ProgramId::EMPTY {
            static EMPTY: ProgramNode = ProgramNode {
                prefix: None,
                items: 0..0,
                counts: PromptCounts {
                    tokens: 0,
                    images: 0,
                    bytes: 0,
                    messages: 0,
                },
                own_counts: PromptCounts {
                    tokens: 0,
                    images: 0,
                    bytes: 0,
                    messages: 0,
                },
                splices: SpliceSet::EMPTY,
                dynamic: ProgramId::EMPTY,
                depth: 0,
                min_reachable_layer: u32::MAX,
                transcript_only: false,
                trace_block_size: None,
                has_wire: false,
                has_token_interior: false,
            };
            return Ok(&EMPTY);
        }
        self.layer(id.layer())
            .and_then(|layer| layer.nodes.get(id.local() as usize))
            .and_then(Option::as_ref)
            .filter(|node| node.min_reachable_layer >= self.floor)
            .ok_or_else(|| invalid("unknown or evicted prompt program"))
    }
    /// Borrow only this extension, not an expanded history.
    pub fn own_items(&self, id: ProgramId) -> SegmentResult<&[PromptItem]> {
        if id == ProgramId::EMPTY {
            return Ok(&[]);
        }
        let node = self.node(id)?;
        self.layer(id.layer())
            .and_then(|layer| {
                layer
                    .items
                    .get(node.items.start as usize..node.items.end as usize)
            })
            .ok_or_else(|| invalid("invalid program item range"))
    }
    /// Derive one extension's own accounting against `store`.
    ///
    /// This reads and validates every wire the extension names. It is a pure
    /// function of the node and the store, so a caller importing a large arena
    /// can run it on a parallel fan-out and pass the results to
    /// [`ProgramBuilder::import_with_own_counts`].
    pub fn own_counts(
        &self,
        id: ProgramId,
        store: &dyn SegmentStore,
    ) -> SegmentResult<PromptCounts> {
        own_counts_for(self, id, store)
    }
    /// Derive every accessible node's own accounting against `store`.
    ///
    /// The only way to build an [`OwnCounts`] that carries a proof, and the
    /// call that performs the grammar scan the recorded proof names. A caller
    /// that imports the result into a different store gets a proof that cannot
    /// match it, so the freeze re-scans rather than trusting a scan that never
    /// happened against those bytes. There is deliberately no constructor that
    /// pairs caller-supplied counts with a store's identity: that would let a
    /// caller mint a proof for a store it never scanned.
    pub fn own_counts_map(&self, store: &dyn SegmentStore) -> SegmentResult<OwnCounts> {
        let mut counts = HashMap::with_capacity(self.len());
        for id in self.ids() {
            counts.insert(id, own_counts_for(self, id, store)?);
        }
        Ok(OwnCounts {
            counts,
            proof: store.content_identity(),
        })
    }
    /// Cached structural/content minimum for watermark admission.
    pub fn min_reachable_layer(&self, id: ProgramId) -> SegmentResult<u32> {
        Ok(self.node(id)?.min_reachable_layer)
    }
    /// Allocation-free unique splice iteration over layered immutable trie slabs.
    pub fn splice_keys(&self, id: ProgramId) -> SegmentResult<SpliceKeys<'_>> {
        self.splice_sets.checked_iter(self.node(id)?.splices)
    }
    fn matches(
        &self,
        id: ProgramId,
        prefix: Option<ProgramId>,
        items: &[PromptItem],
        own: PromptCounts,
    ) -> SegmentResult<bool> {
        let node = self.node(id)?;
        Ok(node.prefix == prefix && node.own_counts == own && self.own_items(id)? == items)
    }
    fn derive_node(
        &mut self,
        id: ProgramId,
        prefix: Option<ProgramId>,
        items: &[PromptItem],
        own: PromptCounts,
        store: &dyn SegmentStore,
    ) -> SegmentResult<ProgramNode> {
        let previous = self.node(prefix.unwrap_or_default())?.clone();
        let mut minimum = id.layer().min(previous.min_reachable_layer);
        let mut transcript_only = previous.transcript_only;
        let mut trace_block_size = previous.trace_block_size;
        let mut has_wire = previous.has_wire;
        let mut has_token_interior = previous.has_token_interior;
        let mut splices = previous.splices;
        let mut dynamic = previous.dynamic;
        for item in items {
            match item {
                PromptItem::Seg(view)
                | PromptItem::TokenIds(view)
                | PromptItem::Patched { wire: view, .. } => {
                    minimum = minimum.min(store.view_layer(*view)?);
                    has_wire = true;
                    has_token_interior |= matches!(item, PromptItem::TokenIds(_));
                }
                PromptItem::Transcript(handle) => {
                    store.required_node(*handle)?;
                    minimum = minimum.min(handle.layer());
                    transcript_only = true;
                    has_wire = true;
                }
                PromptItem::TraceHashIds(handle) => {
                    let ContentMetadata::TraceHashIds { block_size, .. } =
                        store.required_node(*handle)?.metadata
                    else {
                        return Err(invalid("trace item references non-trace content"));
                    };
                    if trace_block_size.is_some_and(|previous| previous != block_size) {
                        return Err(invalid("trace program mixes block sizes"));
                    }
                    trace_block_size = Some(block_size);
                    minimum = minimum.min(handle.layer());
                    transcript_only = true;
                }
                PromptItem::Splice(_) => {
                    has_wire = true;
                }
            }
            if let PromptItem::Splice(key) | PromptItem::Patched { from: key, .. } = item {
                splices = self.splice_sets.insert(splices, *key)?;
                dynamic = id;
            }
        }
        if has_wire && trace_block_size.is_some() {
            return Err(invalid("trace identities cannot mix with wire messages"));
        }
        Ok(ProgramNode {
            prefix,
            items: 0..0,
            counts: previous.counts.checked_add(own)?,
            own_counts: own,
            splices,
            dynamic,
            depth: previous
                .depth
                .checked_add(1)
                .ok_or_else(|| invalid("program depth overflow"))?,
            min_reachable_layer: minimum,
            transcript_only,
            trace_block_size,
            has_wire,
            has_token_interior,
        })
    }
    /// Measure prompt-only programs, skipping static history regardless of turn index.
    pub fn measure(
        &self,
        id: ProgramId,
        splices: &dyn SpliceSource,
    ) -> SegmentResult<PromptCounts> {
        let root = self.node(id)?;
        if root.transcript_only {
            return Err(invalid(
                "typed transcript program cannot be emitted as an HTTP prompt",
            ));
        }
        let mut counts = root.counts;
        let mut next = root.dynamic;
        while next != ProgramId::EMPTY {
            let node = self.node(next)?;
            for item in self.own_items(next)? {
                match item {
                    PromptItem::Splice(key) => {
                        counts = counts.checked_add(dynamic_counts(splices, *key)?)?
                    }
                    PromptItem::Patched { holes, from, .. } => {
                        patch_counts(&mut counts, holes, splices.hole_values(*from))?
                    }
                    _ => {}
                }
            }
            next = self.node(node.prefix.unwrap_or_default())?.dynamic;
        }
        Ok(counts)
    }
    /// Validate decoded references, grammar, derived counts and exact reachability.
    /// Restore/placement must call this with the associated store before installation.
    pub fn validate(&self, store: &dyn SegmentStore) -> SegmentResult<()> {
        // The public boundary proves everything, including layers a builder
        // sealed from grammar-proven tails.
        self.validate_above(store, None, None).map(|_| ())
    }
    /// Validate every program layer above `frontier`, re-proving only what the
    /// paired store has not already proven.
    ///
    /// Sealed layers are immutable owners shared by `Arc` across successive
    /// snapshots of one builder, and a program id is a `(layer, local)` pair, so
    /// a layer that passed this check against a store stays proven for every
    /// later snapshot of that same store. The live composition tail is never
    /// sealed and can still grow, so it is always re-proven and never covered by
    /// the returned frontier.
    ///
    /// A sealed layer whose every node was appended by [`ProgramBuilder::node`]
    /// or [`ProgramBuilder::import`] carries a grammar proof from append time:
    /// those calls scanned each wire before the node existed. When the layer
    /// was proven against `identity` — the content store `store` is a sealed
    /// view of — it is still structurally re-derived but its wires are not
    /// scanned again. A layer proven against any other store, including a base
    /// layer from another builder's pairing, is scanned; so is every layer when
    /// `identity` is `None`.
    ///
    /// `frontier` is ignored when the arena's eviction floor dropped below the
    /// floor it was proven at: a lower floor makes unreachable nodes
    /// accessible again, and those were skipped, not checked.
    pub(crate) fn validate_above(
        &self,
        store: &dyn SegmentStore,
        frontier: Option<ValidatedFrontier>,
        identity: Option<ContentIdentity>,
    ) -> SegmentResult<Option<ValidatedFrontier>> {
        // One immutable store binding for this invocation only. Repeated views
        // share grammar proof, never structural/count/hole/reachability proof.
        let mut wires = WireValidation::invocation(store);
        let mut validated = frontier.filter(|proven| self.floor >= proven.floor);
        for layer in &self.layers {
            if validated.is_some_and(|proven| layer.ordinal <= proven.layer) {
                continue;
            }
            wires.proven = identity.is_some() && layer.proven_against == identity;
            let outcome = self.validate_layer(layer, store, &mut wires);
            wires.proven = false;
            outcome?;
            validated = Some(ValidatedFrontier {
                layer: layer.ordinal,
                floor: self.floor,
            });
        }
        self.validate_layer(&self.current, store, &mut wires)?;
        Ok(validated)
    }
    /// Prove one layer's accessible nodes against `store`.
    fn validate_layer(
        &self,
        layer: &ProgramLayer,
        store: &dyn SegmentStore,
        wires: &mut WireValidation<'_>,
    ) -> SegmentResult<()> {
        for (local, node) in layer.nodes.iter().enumerate() {
            let Some(node) = node.as_ref() else {
                continue;
            };
            if node.min_reachable_layer < self.floor {
                continue;
            }
            self.validate_node(
                ProgramId::from_parts(layer.ordinal, local as u32),
                node,
                store,
                wires,
            )?;
        }
        Ok(())
    }
    /// Prove one node's items, derived counts and exact reachability.
    fn validate_node(
        &self,
        id: ProgramId,
        node: &ProgramNode,
        store: &dyn SegmentStore,
        wires: &mut WireValidation<'_>,
    ) -> SegmentResult<()> {
        let own = own_counts_with_validation(
            self.own_items(id)?,
            node.own_counts.tokens,
            node.own_counts.images,
            store,
            Some(wires),
        )?;
        if own != node.own_counts {
            return Err(invalid(
                "archived program own counts disagree with its items",
            ));
        }
        let prefix = self.node(node.prefix.unwrap_or_default())?;
        if prefix.counts.checked_add(own)? != node.counts {
            return Err(invalid("archived program prefix counts disagree"));
        }
        let mut minimum = id.layer().min(prefix.min_reachable_layer);
        for item in self.own_items(id)? {
            minimum = minimum.min(match item {
                PromptItem::Seg(view)
                | PromptItem::TokenIds(view)
                | PromptItem::Patched { wire: view, .. } => store.view_layer(*view)?,
                PromptItem::Transcript(handle) | PromptItem::TraceHashIds(handle) => {
                    store.required_node(*handle)?;
                    handle.layer()
                }
                PromptItem::Splice(_) => id.layer(),
            });
        }
        if minimum != node.min_reachable_layer {
            return Err(invalid(
                "archived program reachability disagrees with referenced layers",
            ));
        }
        Ok(())
    }
    /// Placement closure of one or more roots, with explicit identity remapping.
    pub fn closure(
        &self,
        roots: &[ProgramId],
    ) -> SegmentResult<(Self, HashMap<ProgramId, ProgramId>)> {
        archive::closure(self, roots)
    }
    /// Readdress dynamic source keys, preserving content references.
    pub fn remap_splices(
        &self,
        map: impl FnMut(SpliceKey) -> SegmentResult<SpliceKey>,
    ) -> SegmentResult<Self> {
        archive::remap_splices(self, map)
    }
    /// Readdress exact byte subranges and typed nodes after content import.
    pub fn relocate(
        &self,
        source: &dyn SegmentStore,
        target: &dyn SegmentStore,
        relocation: &StoreRelocation,
    ) -> SegmentResult<Self> {
        archive::relocate(self, source, target, relocation)
    }
    /// Compute a canonical structural identity on demand, without storing hashes per node.
    pub fn canonical_id(
        &self,
        id: ProgramId,
        store: &dyn SegmentStore,
    ) -> SegmentResult<ProgramIdentity> {
        let mut chain = Vec::new();
        let mut next = Some(id);
        while let Some(id) = next.filter(|id| *id != ProgramId::EMPTY) {
            chain.push(id);
            next = self.node(id)?.prefix;
        }
        let mut identity = ProgramIdentity(*blake3::hash(b"aiperf-program-v2-empty").as_bytes());
        for id in chain.into_iter().rev() {
            let mut hash = blake3::Hasher::new();
            hash.update(b"aiperf-program-v2\0");
            hash.update(identity.as_bytes());
            for item in self.own_items(id)? {
                hash_item(&mut hash, item, store)?;
            }
            identity = ProgramIdentity(*hash.finalize().as_bytes());
        }
        Ok(identity)
    }
    /// Validate just one trace root without allocating or parsing unrelated prompt JSON.
    /// Empty deltas may extend a nonempty root; the cumulative trace must contain IDs.
    pub fn validate_trace_hash_ids(
        &self,
        root: ProgramId,
        store: &dyn SegmentStore,
    ) -> SegmentResult<()> {
        self.trace_hash_shape(root, store).map(|_| ())
    }

    fn trace_hash_shape(
        &self,
        root: ProgramId,
        store: &dyn SegmentStore,
    ) -> SegmentResult<(usize, usize)> {
        if root == ProgramId::EMPTY {
            return Err(invalid("trace program root is empty"));
        }
        let block_size = self
            .node(root)?
            .trace_block_size
            .filter(|size| *size > 0)
            .ok_or_else(|| invalid("program does not contain trace identities"))?;
        let mut count = 0_usize;
        let mut next = Some(root);
        while let Some(id) = next {
            let node = self.node(id)?;
            for item in self.own_items(id)? {
                let PromptItem::TraceHashIds(handle) = item else {
                    return Err(invalid("trace program contains a non-trace item"));
                };
                let ContentMetadata::TraceHashIds {
                    hash_ids,
                    block_size: actual,
                } = store.required_node(*handle)?.metadata
                else {
                    return Err(invalid("trace item references non-trace content"));
                };
                if actual != block_size || actual == 0 {
                    return Err(invalid("trace program mixes block sizes"));
                }
                count = count
                    .checked_add(hash_ids.len())
                    .ok_or_else(|| invalid("trace identity count overflow"))?;
            }
            next = node.prefix;
        }
        if count == 0 {
            return Err(invalid("cumulative trace identities are empty"));
        }
        Ok((count, block_size))
    }

    /// Resolve one root with one exact-size ID allocation, preserving delta order/signs.
    pub fn resolve_trace_hash_ids(
        &self,
        root: ProgramId,
        store: &dyn SegmentStore,
    ) -> SegmentResult<(Vec<i64>, usize)> {
        let (count, block_size) = self.trace_hash_shape(root, store)?;
        let mut ids = vec![0_i64; count];
        let mut end = count;
        let mut next = Some(root);
        while let Some(id) = next {
            for item in self.own_items(id)?.iter().rev() {
                let PromptItem::TraceHashIds(handle) = item else {
                    return Err(invalid("trace program contains a non-trace item"));
                };
                let ContentMetadata::TraceHashIds { hash_ids, .. } =
                    store.required_node(*handle)?.metadata
                else {
                    return Err(invalid("trace item references non-trace content"));
                };
                let start = end
                    .checked_sub(hash_ids.len())
                    .ok_or_else(|| invalid("trace identity length changed"))?;
                ids[start..end].copy_from_slice(hash_ids);
                end = start;
            }
            next = self.node(id)?.prefix;
        }
        Ok((ids, block_size))
    }

    /// Reserve a worker-local traversal stack before timed evaluation.
    pub fn cursor(&self) -> ProgramCursor {
        let mut cursor = ProgramCursor::default();
        cursor.prepare(self);
        cursor
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum WireGrammar {
    Message,
    TokenIds,
}

/// Successful wire-grammar scans, bound to the content writer they read.
///
/// A grammar scan is a pure function of the exact view bytes, so a successful
/// scan is reusable — but only while the same writer keeps those views
/// resolving to the same bytes. `identity` names that writer. A store that
/// reports no identity makes no such promise, so nothing is ever reused
/// against it; a different identity clears the cache and every reference is
/// scanned again.
#[derive(Debug, Default, Clone)]
struct WireProofs {
    identity: Option<ContentIdentity>,
    checked: HashSet<(ByteView, WireGrammar)>,
}

impl WireProofs {
    /// Admit one reference, scanning only until proven for the store's identity.
    fn admit(
        &mut self,
        store: &dyn SegmentStore,
        view: ByteView,
        bytes: &[u8],
        grammar: WireGrammar,
        validate: impl FnOnce(&[u8]) -> SegmentResult<()>,
    ) -> SegmentResult<()> {
        // A store that makes no identity promise can never have a proof reused.
        let Some(identity) = store.content_identity() else {
            return scan(bytes, validate);
        };
        if self.identity != Some(identity) {
            self.checked.clear();
            self.identity = Some(identity);
        }
        if !self.checked.contains(&(view, grammar)) {
            scan(bytes, validate)?;
            self.checked.insert((view, grammar));
        }
        Ok(())
    }
}

/// Run one grammar scan, counted for the tests that pin scan reuse.
fn scan(bytes: &[u8], validate: impl FnOnce(&[u8]) -> SegmentResult<()>) -> SegmentResult<()> {
    #[cfg(test)]
    WIRE_GRAMMAR_CHECKS.with(|checks| checks.set(checks.get() + 1));
    validate(bytes)
}

/// Where a [`WireValidation`] keeps the proofs it has established.
enum WireCache<'a> {
    /// One immutable store binding for this invocation. Every view resolves to
    /// the same bytes for the whole invocation, so a scan is reusable here
    /// without any identity promise.
    Invocation(HashSet<(ByteView, WireGrammar)>),
    /// Proofs that outlive the invocation, reusable only under the identity of
    /// the writer they were proven against.
    Persistent(&'a mut WireProofs),
}

struct WireValidation<'a> {
    store: &'a dyn SegmentStore,
    cache: WireCache<'a>,
    /// The layer being proven was appended through [`ProgramBuilder::node`] or
    /// [`ProgramBuilder::import`], which already scanned every wire it names
    /// against this same content store. Only bounds and availability are
    /// re-checked here; the grammar scan is not repeated.
    proven: bool,
}

impl<'a> WireValidation<'a> {
    /// A validation scoped to one invocation against one store binding.
    fn invocation(store: &'a dyn SegmentStore) -> Self {
        Self {
            store,
            cache: WireCache::Invocation(HashSet::new()),
            proven: false,
        }
    }

    /// A validation that reuses proofs already recorded on the builder.
    fn persistent(store: &'a dyn SegmentStore, proofs: &'a mut WireProofs) -> Self {
        Self {
            store,
            cache: WireCache::Persistent(proofs),
            proven: false,
        }
    }

    fn check(
        &mut self,
        view: ByteView,
        grammar: WireGrammar,
        validate: impl FnOnce(&[u8]) -> SegmentResult<()>,
    ) -> SegmentResult<&'a [u8]> {
        // Bounds/availability remain checked on every reference. Only a complete
        // successful grammar scan of this exact view and grammar is reusable.
        let bytes = view.bytes(self.store)?;
        if self.proven {
            return Ok(bytes);
        }
        match &mut self.cache {
            WireCache::Invocation(checked) => {
                if !checked.contains(&(view, grammar)) {
                    scan(bytes, validate)?;
                    checked.insert((view, grammar));
                }
            }
            WireCache::Persistent(proofs) => {
                proofs.admit(self.store, view, bytes, grammar, validate)?;
            }
        }
        Ok(bytes)
    }
}

fn own_counts(
    items: &[PromptItem],
    tokens: u64,
    images: u32,
    store: &dyn SegmentStore,
) -> SegmentResult<PromptCounts> {
    own_counts_with_validation(items, tokens, images, store, None)
}
/// One source program node's own accounting, derived from its own items.
fn own_counts_for(
    arena: &ProgramArena,
    id: ProgramId,
    store: &dyn SegmentStore,
) -> SegmentResult<PromptCounts> {
    if id == ProgramId::EMPTY {
        return Ok(PromptCounts::default());
    }
    let node = arena.node(id)?;
    own_counts(
        arena.own_items(id)?,
        node.own_counts.tokens,
        node.own_counts.images,
        store,
    )
}

fn own_counts_with_validation(
    items: &[PromptItem],
    tokens: u64,
    images: u32,
    store: &dyn SegmentStore,
    mut wires: Option<&mut WireValidation<'_>>,
) -> SegmentResult<PromptCounts> {
    let mut counts = PromptCounts {
        tokens,
        images,
        ..PromptCounts::default()
    };
    for item in items {
        let bytes = match item {
            PromptItem::Seg(view) | PromptItem::Patched { wire: view, .. } => {
                let bytes = if let Some(wires) = wires.as_deref_mut() {
                    wires.check(*view, WireGrammar::Message, validate_message)?
                } else {
                    let bytes = view.bytes(store)?;
                    validate_message(bytes)?;
                    bytes
                };
                Some(bytes.len())
            }
            PromptItem::TokenIds(view) => {
                let bytes = if let Some(wires) = wires.as_deref_mut() {
                    wires.check(*view, WireGrammar::TokenIds, validate_token_span)?
                } else {
                    let bytes = view.bytes(store)?;
                    validate_token_span(bytes)?;
                    bytes
                };
                Some(bytes.len())
            }
            PromptItem::Transcript(handle) => {
                let node = store.required_node(*handle)?;
                if !matches!(
                    node.kind(),
                    ContentKind::Message
                        | ContentKind::Text
                        | ContentKind::Raw
                        | ContentKind::TokenIds
                ) {
                    return Err(invalid(
                        "transcript item requires explicit wire/text/full-array content",
                    ));
                }
                Some(
                    store
                        .bytes(
                            node.bytes
                                .ok_or_else(|| invalid("transcript node has no bytes"))?,
                        )?
                        .len(),
                )
            }
            PromptItem::TraceHashIds(handle) => {
                if !matches!(store.required_node(*handle)?.metadata, ContentMetadata::TraceHashIds { block_size, .. } if block_size > 0)
                {
                    return Err(invalid("invalid trace identity item"));
                }
                None
            }
            PromptItem::Splice(_) => None,
        };
        if let Some(bytes) = bytes {
            counts.bytes = counts
                .bytes
                .checked_add(bytes as u64)
                .ok_or_else(|| invalid("prompt byte count overflow"))?;
            counts.messages = counts
                .messages
                .checked_add(1)
                .ok_or_else(|| invalid("prompt message count overflow"))?;
        }
        if let PromptItem::Patched { wire, holes, .. } = item {
            validate_holes(wire.len(), holes)?;
        }
    }
    Ok(counts)
}
fn validate_holes(len: usize, holes: &[Hole]) -> SegmentResult<()> {
    let mut end = 0;
    for hole in holes {
        if hole.range.start < end
            || hole.range.start >= hole.range.end
            || hole.range.end as usize > len
        {
            return Err(invalid(
                "compiled message holes must be ordered, nonempty and in bounds",
            ));
        }
        end = hole.range.end;
    }
    Ok(())
}
fn validate_message(bytes: &[u8]) -> SegmentResult<()> {
    let raw: &serde_json::value::RawValue = serde_json::from_slice(bytes)
        .map_err(|error| invalid(&format!("invalid compiled message: {error}")))?;
    if !raw.get().starts_with('{') {
        return Err(invalid("compiled message must be a JSON object"));
    }
    Ok(())
}
/// Token-span grammars validated by the counting arm.
static TOKEN_SPAN_PROBE_FAST: AtomicU64 = AtomicU64::new(0);

/// Take the token-span validation counts per arm since the last call.
///
/// Performance reports publish these so the measured leg is proven by a counter
/// rather than inferred from a timing difference.
pub fn take_token_span_probe_count() -> u64 {
    TOKEN_SPAN_PROBE_FAST.swap(0, Ordering::Relaxed)
}

/// Validate one token-array interior as a nonempty JSON array of unsigned IDs.
///
/// The view stores the array interior without its enclosing brackets.
/// A decode into a `Vec<u32>` would rebuild the bracketed wire and grow
/// geometrically (roughly `log2(len)` allocations) only to answer
/// `is_empty()`. The counting arm proves the same grammar through serde's own
/// sequence parser but materializes no elements, and it keeps the bracketed
/// wire on the stack for the common span size.
fn validate_token_span(bytes: &[u8]) -> SegmentResult<()> {
    TOKEN_SPAN_PROBE_FAST.fetch_add(1, Ordering::Relaxed);
    validate_token_span_counting(bytes)
}

/// Spans whose bracketed wire fits here are validated without a heap buffer.
const INLINE_TOKEN_SPAN: usize = 1024;

/// Prove the bracketed token-array grammar without storing any element.
fn validate_token_span_counting(bytes: &[u8]) -> SegmentResult<()> {
    let nonempty = if bytes.len() <= INLINE_TOKEN_SPAN {
        let mut array = [0_u8; INLINE_TOKEN_SPAN + 2];
        array[0] = b'[';
        array[1..=bytes.len()].copy_from_slice(bytes);
        array[bytes.len() + 1] = b']';
        parse_token_span(&array[..bytes.len() + 2])?
    } else {
        let mut array = Vec::with_capacity(bytes.len().saturating_add(2));
        array.push(b'[');
        array.extend_from_slice(bytes);
        array.push(b']');
        parse_token_span(&array)?
    };
    if !nonempty {
        return Err(invalid("compiled token span must be nonempty"));
    }
    Ok(())
}

/// Prove one bracketed wire is a JSON array of `u32`, returning whether it has
/// at least one element.
///
/// This consumes elements exactly as `Vec<u32>` would — same parser, same
/// element type, same trailing-data check — but stores none of them.
fn parse_token_span(wire: &[u8]) -> SegmentResult<bool> {
    struct Counting;
    impl<'de> Visitor<'de> for Counting {
        type Value = bool;
        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("a JSON array of unsigned token ids")
        }
        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<bool, A::Error> {
            let mut any = false;
            while seq.next_element::<u32>()?.is_some() {
                any = true;
            }
            Ok(any)
        }
    }
    let mut deserializer = serde_json::Deserializer::from_slice(wire);
    let nonempty = deserializer
        .deserialize_seq(Counting)
        .map_err(|error| invalid(&format!("invalid compiled token span: {error}")))?;
    deserializer
        .end()
        .map_err(|error| invalid(&format!("invalid compiled token span: {error}")))?;
    Ok(nonempty)
}
fn dynamic_counts(splices: &dyn SpliceSource, key: SpliceKey) -> SegmentResult<PromptCounts> {
    let wires = splices.wires(key);
    let mut counts = splices.counts(key);
    counts.bytes = 0;
    counts.messages = wires.len() as u64;
    for wire in wires {
        counts.bytes = counts
            .bytes
            .checked_add(wire.len() as u64)
            .ok_or_else(|| invalid("prompt byte count overflow"))?;
    }
    Ok(counts)
}
fn patch_counts(counts: &mut PromptCounts, holes: &[Hole], values: &[Bytes]) -> SegmentResult<()> {
    for hole in holes {
        let value = values
            .get(hole.value as usize)
            .ok_or_else(|| invalid("missing live tool-call replacement"))?;
        counts.bytes = counts
            .bytes
            .checked_sub((hole.range.end - hole.range.start) as u64)
            .and_then(|len| len.checked_add(value.len() as u64))
            .ok_or_else(|| invalid("patched prompt byte count overflow"))?;
    }
    Ok(())
}
fn hash_item(
    hash: &mut blake3::Hasher,
    item: &PromptItem,
    store: &dyn SegmentStore,
) -> SegmentResult<()> {
    match item {
        PromptItem::Seg(view) | PromptItem::TokenIds(view) => {
            hash.update(&[if matches!(item, PromptItem::Seg(_)) {
                0
            } else {
                1
            }]);
            framed(hash, view.bytes(store)?);
        }
        PromptItem::Splice(key) => {
            hash.update(&[2]);
            hash.update(&key.0.to_le_bytes());
        }
        PromptItem::Patched { wire, holes, from } => {
            hash.update(&[3]);
            framed(hash, wire.bytes(store)?);
            hash.update(&from.0.to_le_bytes());
            hash.update(&(holes.len() as u64).to_le_bytes());
            for hole in holes {
                hash.update(&hole.range.start.to_le_bytes());
                hash.update(&hole.range.end.to_le_bytes());
                hash.update(&hole.value.to_le_bytes());
            }
        }
        PromptItem::Transcript(handle) | PromptItem::TraceHashIds(handle) => {
            hash.update(&[if matches!(item, PromptItem::Transcript(_)) {
                4
            } else {
                5
            }]);
            hash.update(store.canonical_id(*handle)?.as_bytes());
        }
    }
    Ok(())
}

/// Runtime-owned encoded message sources.
pub trait SpliceSource {
    /// Encoded wires in source order.
    fn wires(&self, key: SpliceKey) -> &[Bytes];
    /// Source token/image accounting.
    fn counts(&self, key: SpliceKey) -> PromptCounts;
    /// Pre-encoded replacement values.
    fn hole_values(&self, key: SpliceKey) -> &[Bytes];
}
/// Ordered fragment destination; envelope punctuation belongs to the sink.
pub trait BodySink {
    /// Complete enclosing body length.
    fn body_len(&mut self, _len: usize) {}
    /// Start a comma-delimited group.
    fn message(&mut self);
    /// Borrow static bytes under the store pin.
    fn view(&mut self, view: ByteView);
    /// Read runtime-owned encoded bytes.
    fn owned(&mut self, bytes: &Bytes);
    /// Small dispatch-local bytes.
    fn inline(&mut self, bytes: &[u8]);
}
/// Explicit transcript interpreter, separate from HTTP prompt emission.
pub trait TranscriptVisitor {
    /// One exact typed static wire/text/full-array fragment.
    fn wire(&mut self, kind: ContentKind, view: ByteView) -> SegmentResult<()>;
    /// One ordered signed trace delta and its block size.
    fn trace_hash_ids(&mut self, ids: &[i64], block_size: usize) -> SegmentResult<()>;
}
/// Visit a typed transcript prefix-first, refusing unresolved dynamic or interior-token items.
pub fn visit_transcript(
    arena: &ProgramArena,
    root: ProgramId,
    store: &dyn SegmentStore,
    visitor: &mut dyn TranscriptVisitor,
) -> SegmentResult<()> {
    let node = arena.node(root)?;
    if node.dynamic != ProgramId::EMPTY || node.has_token_interior {
        return Err(invalid(
            "transcript visitation requires complete static content",
        ));
    }
    let mut chain = Vec::new();
    let mut next = (root != ProgramId::EMPTY).then_some(root);
    while let Some(id) = next {
        chain.push(id);
        next = arena.node(id)?.prefix;
    }
    for id in chain.into_iter().rev() {
        for item in arena.own_items(id)? {
            match item {
                PromptItem::Seg(view) => visitor.wire(ContentKind::Message, *view)?,
                PromptItem::Transcript(handle) => {
                    let node = store.required_node(*handle)?;
                    visitor.wire(node.kind(), store.view(*handle)?)?;
                }
                PromptItem::TraceHashIds(handle) => {
                    let ContentMetadata::TraceHashIds {
                        hash_ids,
                        block_size,
                    } = store.required_node(*handle)?.metadata
                    else {
                        return Err(invalid("trace item references non-trace content"));
                    };
                    visitor.trace_hash_ids(hash_ids, block_size)?;
                }
                _ => return Err(invalid("unsupported dynamic transcript item")),
            }
        }
    }
    Ok(())
}

/// Worker-local traversal storage; no per-fragment retained handles.
#[derive(Debug, Default)]
pub struct ProgramCursor {
    ancestors: Vec<ProgramId>,
}
impl Clone for ProgramCursor {
    fn clone(&self) -> Self {
        Self {
            ancestors: Vec::with_capacity(self.ancestors.capacity()),
        }
    }
}
impl MemoryFootprintSource for ProgramCursor {
    fn record_memory(&self, tracker: &mut MemoryTracker) {
        tracker.vector("program.cursor.ancestors", &self.ancestors);
    }
}
impl ProgramCursor {
    /// Reserve once before timed evaluation, retaining capacity across catalogs.
    pub fn prepare(&mut self, arena: &ProgramArena) {
        self.ancestors.clear();
        self.ancestors.reserve_exact(arena.maximum_depth);
    }
    /// Emit prompt-only programs; typed transcript items fail before any byte is emitted.
    pub fn evaluate(
        &mut self,
        arena: &ProgramArena,
        program: ProgramId,
        splices: &dyn SpliceSource,
        sink: &mut dyn BodySink,
    ) -> SegmentResult<PromptCounts> {
        self.ancestors.clear();
        let root = arena.node(program)?;
        if root.transcript_only {
            return Err(invalid(
                "typed transcript program cannot be emitted as an HTTP prompt",
            ));
        }
        if program == ProgramId::EMPTY {
            return Ok(PromptCounts::default());
        }
        let mut next = Some(program);
        while let Some(id) = next {
            let node = arena.node(id)?;
            self.ancestors.push(id);
            next = node.prefix;
        }
        let mut counts = root.counts;
        for &id in self.ancestors.iter().rev() {
            for item in arena.own_items(id)? {
                match item {
                    PromptItem::Seg(wire) | PromptItem::TokenIds(wire) => {
                        sink.message();
                        sink.view(*wire);
                    }
                    PromptItem::Splice(key) => {
                        counts = counts.checked_add(dynamic_counts(splices, *key)?)?;
                        for wire in splices.wires(*key) {
                            sink.message();
                            sink.owned(wire);
                        }
                    }
                    PromptItem::Patched { wire, holes, from } => {
                        let values = splices.hole_values(*from);
                        patch_counts(&mut counts, holes, values)?;
                        sink.message();
                        let mut offset = 0;
                        for hole in holes {
                            sink.view(wire.slice(offset..hole.range.start)?);
                            sink.inline(&values[hole.value as usize]);
                            offset = hole.range.end;
                        }
                        sink.view(wire.slice(offset..wire.len)?);
                    }
                    PromptItem::Transcript(_) | PromptItem::TraceHashIds(_) => {
                        return Err(invalid("typed transcript item is not an HTTP message"));
                    }
                }
            }
        }
        Ok(counts)
    }
}
fn record_layer(layer: &ProgramLayer, tracker: &mut MemoryTracker) {
    tracker.vector("program.nodes", &layer.nodes);
    tracker.vector("program.items", &layer.items);
    tracker.vector("program.layer.index", &layer.index);
    tracker.vector("program.layer.filter", layer.filter.words());
    for item in &layer.items {
        if let PromptItem::Patched { holes, .. } = item {
            tracker.boxed("program.patched.holes", holes);
        }
    }
}
impl MemoryFootprintSource for ProgramArena {
    fn record_memory(&self, tracker: &mut MemoryTracker) {
        tracker.vector("program.layers", &self.layers);
        for layer in &self.layers {
            if tracker.enter_shared(layer) {
                tracker.inline_value("program.layer.owner", layer.as_ref());
                record_layer(layer, tracker);
            }
        }
        record_layer(&self.current, tracker);
        self.splice_sets.record_memory(tracker);
    }
}
impl MemoryFootprintSource for ProgramBuilder {
    fn record_memory(&self, tracker: &mut MemoryTracker) {
        self.arena.record_memory(tracker);
        tracker.hash_map("program.hash_cons", &self.index);
        for bucket in self.index.values() {
            tracker.vector("program.hash_cons.collisions", bucket);
        }
    }
}
fn invalid(message: &str) -> SegmentError {
    SegmentError::Validation(message.into())
}

#[cfg(test)]
mod validation_reuse_tests {
    use super::*;
    use crate::segment_store::{LayeredSegmentBuilder, LayeredSegmentStore};
    use std::cell::Cell;

    /// The published-layer pre-filter may only skip a probe it can prove is
    /// useless. A program that already exists in a published layer must still
    /// resolve to its original id when it is interned again over that layer.
    #[test]
    fn published_layer_filter_never_hides_a_shared_program() {
        let mut builder = LayeredSegmentBuilder::new();
        let handle = builder.intern_raw(br#"{"m":1}"#).unwrap();
        let store = builder.freeze().unwrap();
        let view = store.view(handle).unwrap();

        let mut programs = ProgramBuilder::new();
        let first = programs
            .node(None, &[PromptItem::Seg(view)], 0, 0, &store)
            .unwrap();
        let arena = programs.freeze_and_snapshot().unwrap();

        let mut over = ProgramBuilder::over(arena, 1).unwrap();
        let again = over
            .node(None, &[PromptItem::Seg(view)], 0, 0, &store)
            .unwrap();
        assert_eq!(first, again);
    }

    #[test]
    fn nested_transaction_empty_failure_preserves_retained_program_view() {
        let mut builder = LayeredSegmentBuilder::new();
        // Seg views must each contain a JSON object, including the root that
        // is compiled before entering the transaction under test.
        let handle = builder
            .intern_raw(b"{ }    {\"retained-new-layer\":true}")
            .unwrap();
        let store = builder.freeze().unwrap();
        let view = store.view(handle).unwrap();
        let old = view.slice(0..3).unwrap();
        let retained = view.slice(7..34).unwrap();
        assert_eq!(retained.offset, 7);
        let mut programs = ProgramBuilder::new();
        let root = programs
            .node(None, &[PromptItem::Seg(old)], 0, 0, &store)
            .unwrap();
        let result: Result<(), &str> = programs.try_transaction(|programs| {
            programs.freeze_and_snapshot().unwrap();
            let tail = programs
                .node(None, &[PromptItem::Seg(retained)], 0, 0, &store)
                .unwrap();
            let inner: Result<(), &str> = programs.try_transaction(|_| Err("inner"));
            assert_eq!(inner, Err("inner"));
            assert_eq!(
                programs.arena().own_items(root).unwrap(),
                &[PromptItem::Seg(old)]
            );
            assert_eq!(
                programs.arena().own_items(tail).unwrap(),
                &[PromptItem::Seg(retained)]
            );
            let PromptItem::Seg(actual) = programs.arena().own_items(tail).unwrap()[0] else {
                panic!("retained item must be a byte view");
            };
            assert_eq!(actual.offset, 7);
            assert_eq!(
                store.bytes(actual).unwrap(),
                b"{\"retained-new-layer\":true}"
            );
            assert_eq!(
                programs
                    .node(None, &[PromptItem::Seg(retained)], 0, 0, &store)
                    .unwrap(),
                tail
            );
            Ok(())
        });
        assert_eq!(result, Ok(()));
    }

    #[test]
    fn nested_transaction_publication_preserves_each_rollback_boundary() {
        let mut builder = LayeredSegmentBuilder::new();
        // Seg views must each contain a JSON object, including the root that
        // is compiled before entering the transaction under test.
        let handle = builder
            .intern_raw(b"{ }    {\"retained-new-layer\":true}")
            .unwrap();
        let store = builder.freeze().unwrap();
        let view = store.view(handle).unwrap();
        let old = view.slice(0..3).unwrap();
        let retained = view.slice(7..34).unwrap();
        for publish_outer in [false, true] {
            for commit_inner in [false, true] {
                let mut programs = ProgramBuilder::new();
                let root = programs
                    .node(None, &[PromptItem::Seg(old)], 0, 0, &store)
                    .unwrap();
                let before = programs.write_layer();
                let result: Result<(), &str> = programs.try_transaction(|programs| {
                    if publish_outer {
                        programs.freeze_and_snapshot().unwrap();
                    }
                    let tail = programs
                        .node(
                            None,
                            &[PromptItem::Seg(retained), PromptItem::Splice(SpliceKey(7))],
                            0,
                            0,
                            &store,
                        )
                        .unwrap();
                    let inner_layer = programs.write_layer();
                    let inner: Result<(), &str> = programs.try_transaction(|programs| {
                        programs
                            .node(None, &[PromptItem::Splice(SpliceKey(9))], 0, 0, &store)
                            .unwrap();
                        programs.freeze_and_snapshot().unwrap();
                        programs.evict_below(programs.write_layer()).unwrap();
                        programs
                            .node(None, &[PromptItem::Splice(SpliceKey(11))], 0, 0, &store)
                            .unwrap();
                        if commit_inner { Ok(()) } else { Err("inner") }
                    });
                    if !commit_inner {
                        assert_eq!(inner, Err("inner"));
                        assert_eq!(programs.write_layer(), inner_layer);
                        assert_eq!(programs.arena().len(), 2);
                        assert_eq!(
                            programs.arena().own_items(tail).unwrap(),
                            &[PromptItem::Seg(retained), PromptItem::Splice(SpliceKey(7))]
                        );
                        assert_eq!(
                            programs
                                .arena()
                                .splice_keys(tail)
                                .unwrap()
                                .collect::<Vec<_>>(),
                            [SpliceKey(7)]
                        );
                        assert_eq!(
                            programs
                                .node(
                                    None,
                                    &[PromptItem::Seg(retained), PromptItem::Splice(SpliceKey(7))],
                                    0,
                                    0,
                                    &store
                                )
                                .unwrap(),
                            tail
                        );
                    }
                    Err("outer")
                });
                assert_eq!(result, Err("outer"));
                assert_eq!(programs.write_layer(), before);
                assert_eq!(programs.arena().len(), 1);
                assert_eq!(
                    programs.arena().own_items(root).unwrap(),
                    &[PromptItem::Seg(old)]
                );
                assert_eq!(
                    programs
                        .node(None, &[PromptItem::Seg(old)], 0, 0, &store)
                        .unwrap(),
                    root
                );
                programs.finish().validate(&store).unwrap();
            }
        }
    }

    #[test]
    fn transaction_restores_the_splice_tail_a_body_sealed() {
        let mut builder = LayeredSegmentBuilder::new();
        let handle = builder.intern_raw(b"{\"x\":1}").unwrap();
        let store = builder.freeze().unwrap();
        let mut programs = ProgramBuilder::new();
        let base = programs
            .node(
                None,
                &[PromptItem::Seg(store.view(handle).unwrap())],
                1,
                0,
                &store,
            )
            .unwrap();
        // An unpublished splice tail: its nodes live in the arena's live tail.
        let tail = programs
            .node(
                Some(base),
                &[PromptItem::Splice(SpliceKey(7))],
                1,
                0,
                &store,
            )
            .unwrap();
        let before: Vec<SpliceKey> = programs.arena().splice_keys(tail).unwrap().collect();
        assert_eq!(before, [SpliceKey(7)]);

        let next = programs.write_layer() + 1;
        let result: std::result::Result<(), &str> = programs.try_transaction(|programs| {
            // Sealing moves the live splice tail into a published slab.
            programs.new_layer(next).unwrap();
            programs
                .node(None, &[PromptItem::Splice(SpliceKey(9))], 1, 0, &store)
                .unwrap();
            Err("stop")
        });
        assert_eq!(result, Err("stop"));
        assert!(programs.arena().node(tail).is_ok(), "the tail is restored");
        let after: Vec<SpliceKey> = programs.arena().splice_keys(tail).unwrap().collect();
        assert_eq!(after, before, "the splice tail survived the rollback");
        assert_eq!(programs.write_layer(), next - 1, "the ordinal is restored");
    }

    #[test]
    fn a_successor_snapshot_extends_its_predecessor_but_not_the_reverse() {
        let mut builder = LayeredSegmentBuilder::new();
        let handle = builder.intern_raw(b"{\"x\":1}").unwrap();
        let store = builder.freeze().unwrap();
        let mut programs = ProgramBuilder::new();
        let base = programs
            .node(
                None,
                &[PromptItem::Seg(store.view(handle).unwrap())],
                1,
                0,
                &store,
            )
            .unwrap();
        let first = programs.freeze_and_snapshot().unwrap();
        let next = programs.write_layer() + 1;
        programs.new_layer(next).unwrap();
        programs
            .node(
                Some(base),
                &[PromptItem::Splice(SpliceKey(0))],
                1,
                0,
                &store,
            )
            .unwrap();
        let second = programs.freeze_and_snapshot().unwrap();

        assert!(
            !Arc::ptr_eq(&first, &second),
            "each snapshot is a fresh owner"
        );
        assert!(second.extends(&first));
        assert!(!first.extends(&second));
    }

    #[test]
    fn unrelated_builders_do_not_extend_each_other() {
        let mut left = LayeredSegmentBuilder::new();
        let left_handle = left.intern_raw(b"{\"x\":1}").unwrap();
        let left_store = left.freeze().unwrap();
        let mut left_programs = ProgramBuilder::new();
        left_programs
            .node(
                None,
                &[PromptItem::Seg(left_store.view(left_handle).unwrap())],
                1,
                0,
                &left_store,
            )
            .unwrap();
        let left = left_programs.freeze_and_snapshot().unwrap();

        let mut right = LayeredSegmentBuilder::new();
        let right_handle = right.intern_raw(b"{\"x\":1}").unwrap();
        let right_store = right.freeze().unwrap();
        let mut right_programs = ProgramBuilder::new();
        right_programs
            .node(
                None,
                &[PromptItem::Seg(right_store.view(right_handle).unwrap())],
                1,
                0,
                &right_store,
            )
            .unwrap();
        let right = right_programs.freeze_and_snapshot().unwrap();

        assert!(!right.extends(&left));
        assert!(!left.extends(&right));
    }

    #[test]
    fn grammar_proofs_are_success_only_typed_and_bound_to_one_store() {
        let mut builder = LayeredSegmentBuilder::new();
        let handle = builder.intern_raw(b"{\"x\":1}").unwrap();
        let malformed = builder.intern_raw(b"{\"x\":]}").unwrap();
        let store = builder.freeze().unwrap();
        let view = store.view(handle).unwrap();
        let malformed = store.view(malformed).unwrap();
        let mut validation = WireValidation::invocation(&store);
        let messages = Cell::new(0);
        for _ in 0..2 {
            validation
                .check(view, WireGrammar::Message, |bytes| {
                    messages.set(messages.get() + 1);
                    validate_message(bytes)
                })
                .unwrap();
        }
        assert_eq!(messages.get(), 1);
        let tokens = Cell::new(0);
        for _ in 0..2 {
            let error = validation
                .check(view, WireGrammar::TokenIds, |bytes| {
                    tokens.set(tokens.get() + 1);
                    validate_token_span(bytes)
                })
                .unwrap_err();
            assert!(error.to_string().contains("invalid compiled token span"));
        }
        assert_eq!(
            tokens.get(),
            2,
            "failed grammar checks never establish proof"
        );
        let malformed_checks = Cell::new(0);
        for _ in 0..2 {
            assert!(
                validation
                    .check(malformed, WireGrammar::Message, |bytes| {
                        malformed_checks.set(malformed_checks.get() + 1);
                        validate_message(bytes)
                    })
                    .is_err()
            );
        }
        assert_eq!(
            malformed_checks.get(),
            2,
            "a distinct malformed wire never inherits proof"
        );
        let outside = ByteView::from_parts(view.chunk, u32::MAX, view.len);
        assert!(
            validation
                .check(outside, WireGrammar::Message, validate_message)
                .is_err()
        );
    }

    /// A graph lowering interns the same wire once per occurrence. The builder
    /// scans its grammar once per distinct wire while the writer is unchanged.
    #[test]
    fn a_repeated_wire_is_scanned_once_per_content_writer() {
        let mut content = LayeredSegmentBuilder::new();
        let handle = content
            .intern_raw(br#"{"role":"user","content":"hello"}"#)
            .unwrap();
        let view = content.view(handle).unwrap();
        let mut builder = ProgramBuilder::new();
        reset_wire_grammar_checks();
        let mut prefix = None;
        for _ in 0..8 {
            prefix = Some(
                builder
                    .node(prefix, &[PromptItem::Seg(view)], 1, 0, &content)
                    .unwrap(),
            );
        }
        assert_eq!(
            wire_grammar_checks(),
            1,
            "the same wire under the same writer is scanned once"
        );
    }

    /// A proof is evidence about one writer's bytes. Another writer may assign
    /// the same view to different bytes, so the scan must run there and refuse
    /// the malformed one instead of inheriting the first writer's proof.
    #[test]
    fn a_wire_proof_is_not_reused_against_another_content_writer() {
        let mut good = LayeredSegmentBuilder::new();
        let good_handle = good.intern_raw(br#"{"x":1}"#).unwrap();
        let good_view = good.view(good_handle).unwrap();

        let mut bad = LayeredSegmentBuilder::new();
        let bad_handle = bad.intern_raw(br#"{"x":]}"#).unwrap();
        let bad_view = bad.view(bad_handle).unwrap();
        assert_eq!(
            good_view, bad_view,
            "both writers assign the same view to different bytes"
        );

        let mut builder = ProgramBuilder::new();
        builder
            .node(None, &[PromptItem::Seg(good_view)], 1, 0, &good)
            .unwrap();
        let error = builder
            .node(None, &[PromptItem::Seg(bad_view)], 1, 0, &bad)
            .unwrap_err();
        assert!(
            error.to_string().contains("invalid compiled message"),
            "the second writer's bytes are scanned, not inherited: {error}"
        );
    }

    /// A store that reports no identity promise can never have a proof reused.
    #[test]
    fn a_wire_proof_is_never_reused_against_an_anonymous_store() {
        let mut content = LayeredSegmentBuilder::new();
        let handle = content.intern_raw(br#"{"x":1}"#).unwrap();
        let view = content.view(handle).unwrap();
        let mut builder = ProgramBuilder::new();
        reset_wire_grammar_checks();
        for _ in 0..2 {
            builder
                .node(
                    None,
                    &[PromptItem::Seg(view)],
                    1,
                    0,
                    &AnonymousStore(&content),
                )
                .unwrap();
        }
        assert_eq!(
            wire_grammar_checks(),
            2,
            "an anonymous store never establishes a reusable proof"
        );
    }

    /// A store that makes no identity promise.
    struct AnonymousStore<'a>(&'a LayeredSegmentBuilder);

    impl SegmentStore for AnonymousStore<'_> {
        fn node(&self, handle: Handle) -> Option<crate::segment_store::segment::NodeView<'_>> {
            self.0.node(handle)
        }
        fn bytes(&self, view: ByteView) -> SegmentResult<&[u8]> {
            self.0.bytes(view)
        }
        fn shared(&self, view: ByteView) -> SegmentResult<Bytes> {
            self.0.shared(view)
        }
        fn snapshot(&self) -> SegmentResult<LayeredSegmentStore> {
            self.0.snapshot()
        }
        fn snapshot_layout(&self) -> crate::segment_store::segment::SnapshotLayout {
            self.0.snapshot_layout()
        }
        fn view_layer(&self, view: ByteView) -> SegmentResult<u32> {
            self.0.view_layer(view)
        }
        fn handles(&self) -> Box<dyn Iterator<Item = Handle> + '_> {
            self.0.handles()
        }
        fn len(&self) -> usize {
            self.0.len()
        }
    }

    #[test]
    fn every_arena_validation_rechecks_its_store_and_all_structural_evidence() {
        let mut content = LayeredSegmentBuilder::new();
        let handle = content.intern_raw(b"{\"x\":1}").unwrap();
        let view = content.view(handle).unwrap();
        let mut builder = ProgramBuilder::new();
        let first = builder
            .node(None, &[PromptItem::Seg(view)], 1, 0, &content)
            .unwrap();
        let second = builder
            .node(Some(first), &[PromptItem::Seg(view)], 1, 0, &content)
            .unwrap();
        let patched = builder
            .node(
                Some(second),
                &[PromptItem::Patched {
                    wire: view,
                    holes: vec![Hole {
                        range: 5..6,
                        value: 0,
                    }]
                    .into_boxed_slice(),
                    from: SpliceKey(7),
                }],
                1,
                0,
                &content,
            )
            .unwrap();
        let arena = builder.arena;
        let store = content.freeze().unwrap();
        arena.validate(&store).unwrap();
        arena.validate(&store).unwrap();

        let mut counts = arena.clone();
        counts.current.nodes[second.local() as usize]
            .as_mut()
            .unwrap()
            .counts
            .tokens += 1;
        assert!(
            counts
                .validate(&store)
                .unwrap_err()
                .to_string()
                .contains("prefix counts disagree")
        );
        let mut reachability = arena.clone();
        reachability.current.nodes[second.local() as usize]
            .as_mut()
            .unwrap()
            .min_reachable_layer += 1;
        assert!(
            reachability
                .validate(&store)
                .unwrap_err()
                .to_string()
                .contains("reachability disagrees")
        );
        let mut holes = arena.clone();
        let item = holes.node(patched).unwrap().items.start as usize;
        let PromptItem::Patched { holes: ranges, .. } = &mut holes.current.items[item] else {
            panic!("patched item")
        };
        ranges[0].range = view.len..view.len + 1;
        assert!(
            holes
                .validate(&store)
                .unwrap_err()
                .to_string()
                .contains("compiled message holes")
        );

        let mut other = LayeredSegmentBuilder::new();
        let wrong = other.intern_raw(b"{\"x\":]}").unwrap();
        let other = other.freeze().unwrap();
        assert_eq!(view, other.view(wrong).unwrap());
        assert!(
            arena
                .validate(&other)
                .unwrap_err()
                .to_string()
                .contains("invalid compiled message")
        );
        // No state from the rejected store can poison a later valid invocation.
        arena.validate(&store).unwrap();
    }

    /// The counting arm must accept exactly what the allocating arm accepts.
    ///
    /// Both arms run serde's own sequence parser over the same bracketed wire;
    /// this pins that the counting visitor did not change the grammar, including
    /// the empty/whitespace-only refusal and the trailing-data check.
    #[test]
    fn counting_token_span_validation_matches_the_allocating_arm() {
        let mut cases: Vec<Vec<u8>> = [
            // Accepted.
            "1",
            "0",
            "4294967295",
            " 1, 2 ,4294967295 ",
            "1,2,3",
            "0,0",
            "1\t,\n2",
            " 0 ",
            "1 ,2",
            // Refused: empty or whitespace-only interiors.
            "",
            " ",
            "\t\n",
            "  \r\n ",
            // Refused: not an array interior of unsigned ids.
            "{}",
            "[]",
            "[1]",
            "1]",
            "1]x",
            "-1",
            "-0",
            "01",
            "1,",
            ",1",
            "1,,2",
            "1 2",
            "1,true",
            "4294967296",
            "1.5",
            "\"1\"",
            "1e2",
            "+1",
            "0x1",
            "1, ",
            " 1 , 2 , ",
            "1,2,",
            "1,,",
            "true",
            "null",
        ]
        .into_iter()
        .map(|case| case.as_bytes().to_vec())
        .collect();
        // A valid span past the inline buffer takes the heap path and must agree.
        cases.push(
            (0..1500)
                .map(|value| (value % 1000).to_string())
                .collect::<Vec<_>>()
                .join(",")
                .into_bytes(),
        );
        // A single overlong integer past the inline buffer must be refused.
        cases.push(vec![b'9'; 1500]);
        // The reference arm is serde_json's own decoder on the bracketed wire,
        // inlined here so the comparison does not depend on production code. The
        // production arm also refuses an empty array, so the reference must
        // carry that refusal — without it the reference accepts `[]` and the
        // comparison disagrees on that case.
        let reference = |case: &[u8]| -> bool {
            let mut array = Vec::with_capacity(case.len().saturating_add(2));
            array.push(b'[');
            array.extend_from_slice(case);
            array.push(b']');
            serde_json::from_slice::<Vec<u32>>(&array).is_ok_and(|ids| !ids.is_empty())
        };
        for case in cases {
            assert_eq!(
                validate_token_span_counting(&case).is_ok(),
                reference(&case),
                "{:?}",
                String::from_utf8_lossy(&case)
            );
        }
    }

    /// Publishing a program layer bounds the retained slack of its node and
    /// item arrays instead of unconditionally copying them to exact size.
    #[test]
    fn published_program_layer_bounds_array_slack() {
        let mut builder = LayeredSegmentBuilder::new();
        let mut handles = Vec::new();
        for index in 0..300_u32 {
            let wire = format!(r#"{{"m":{index}}}"#);
            handles.push(builder.intern_raw(wire.as_bytes()).unwrap());
        }
        let store = builder.freeze().unwrap();
        let views: Vec<_> = handles
            .iter()
            .map(|handle| store.view(*handle).unwrap())
            .collect();

        let mut programs = ProgramBuilder::new();
        for view in &views {
            programs
                .node(None, &[PromptItem::Seg(*view)], 0, 0, &store)
                .unwrap();
        }
        let arena = programs.finish();
        let layer = &arena.layers[0];
        assert_eq!(layer.nodes.len(), views.len());
        assert_eq!(layer.items.len(), views.len());
        for (name, len, capacity) in [
            ("nodes", layer.nodes.len(), layer.nodes.capacity()),
            ("items", layer.items.len(), layer.items.capacity()),
        ] {
            let slack = capacity.saturating_sub(len);
            assert!(
                slack <= len / crate::segment_store::layered::SEAL_SLACK_DIVISOR,
                "{name} retained {slack} slots of slack for {len} entries"
            );
        }
    }
}
