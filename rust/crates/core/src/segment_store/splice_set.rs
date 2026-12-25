// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Persistent splice sets in immutable layer-owned slabs with compact u32 links.

use crate::host_probe::memory_footprint::MemoryFootprintSource;
use crate::host_probe::memory_footprint::MemoryTracker;
use crate::segment_store::error::{SegmentError, SegmentResult};
use crate::segment_store::program::SpliceKey;
use std::sync::Arc;

const EMPTY: u32 = u32::MAX;
const LEAF: u32 = u32::MAX - 1;
/// Root in its associated layered splice arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpliceSet(u32);
impl SpliceSet {
    /// No keys and no allocation.
    pub const EMPTY: Self = Self(EMPTY);
}
impl Default for SpliceSet {
    fn default() -> Self {
        Self::EMPTY
    }
}
#[derive(Debug, Clone)]
struct Slab {
    layer: u32,
    start: u32,
    nodes: Arc<Vec<[u32; 2]>>,
}
/// Persistent bit trie. Each insertion adds at most 32 eight-byte nodes.
/// Monotonic ordinals never recycle when old slabs are evicted.
#[derive(Debug, Clone, Default)]
pub struct SpliceSetArena {
    slabs: Vec<Slab>,
    current: Vec<[u32; 2]>,
    start: u32,
    layer: u32,
}
impl SpliceSetArena {
    fn node(&self, id: u32) -> Option<[u32; 2]> {
        if id >= self.start {
            return self.current.get((id - self.start) as usize).copied();
        }
        let index = self
            .slabs
            .partition_point(|slab| slab.start <= id)
            .checked_sub(1)?;
        let slab = &self.slabs[index];
        slab.nodes.get((id - slab.start) as usize).copied()
    }
    /// Insert a key with exact persistent-set semantics, refusing dangling roots.
    pub fn insert(&mut self, set: SpliceSet, key: SpliceKey) -> SegmentResult<SpliceSet> {
        if set.0 != EMPTY && self.node(set.0).is_none() {
            return Err(invalid("dangling splice-set root"));
        }
        if self.contains(set, key) {
            return Ok(set);
        }
        self.start
            .checked_add(
                u32::try_from(self.current.len())
                    .map_err(|_| invalid("splice capacity exceeded"))?,
            )
            .and_then(|end| end.checked_add(32))
            .filter(|end| *end < LEAF)
            .ok_or_else(|| invalid("splice capacity exceeded"))?;
        self.insert_at(set.0, key.0, 0).map(SpliceSet)
    }
    fn insert_at(&mut self, id: u32, key: u32, depth: u32) -> SegmentResult<u32> {
        if depth == 32 {
            return Ok(LEAF);
        }
        let mut children = if id == EMPTY {
            [EMPTY; 2]
        } else {
            self.node(id)
                .ok_or_else(|| invalid("dangling splice-set link"))?
        };
        let side = ((key >> (31 - depth)) & 1) as usize;
        children[side] = self.insert_at(children[side], key, depth + 1)?;
        let id = self.start + self.current.len() as u32; // insert reserved 32 representable ordinals.
        self.current.push(children);
        Ok(id)
    }
    /// Membership without allocation or reference-count operations.
    pub fn contains(&self, set: SpliceSet, key: SpliceKey) -> bool {
        let mut id = set.0;
        for depth in 0..32 {
            if id == EMPTY {
                return false;
            }
            let Some(children) = self.node(id) else {
                return false;
            };
            id = children[((key.0 >> (31 - depth)) & 1) as usize];
        }
        id == LEAF
    }
    /// Iterate in ascending order with a fixed-size stack.
    pub fn iter(&self, set: SpliceSet) -> SpliceKeys<'_> {
        let mut stack = [(EMPTY, 0, 0); 33];
        stack[0] = (set.0, 0, 0);
        SpliceKeys {
            arena: self,
            stack,
            len: 1,
        }
    }
    /// Check a retained root before returning its allocation-free iterator.
    pub fn checked_iter(&self, set: SpliceSet) -> SegmentResult<SpliceKeys<'_>> {
        if set.0 != EMPTY && self.node(set.0).is_none() {
            return Err(invalid("evicted splice-set root"));
        }
        Ok(self.iter(set))
    }

    /// Number of retained nodes, without counting evicted ordinal gaps.
    pub fn node_count(&self) -> usize {
        self.current.len()
            + self
                .slabs
                .iter()
                .map(|slab| slab.nodes.len())
                .sum::<usize>()
    }
    pub(crate) fn seal(&mut self) {
        if self.current.is_empty() {
            return;
        }
        let mut nodes = std::mem::take(&mut self.current);
        nodes.shrink_to_fit();
        let len = nodes.len() as u32;
        self.slabs.push(Slab {
            layer: self.layer,
            start: self.start,
            nodes: Arc::new(nodes),
        });
        self.start += len; // every insertion checked the high-water limit.
    }
    pub(crate) fn advance_layer(&mut self, layer: u32) -> SegmentResult<()> {
        if layer < self.layer {
            return Err(invalid("splice layer ordinal would be recycled"));
        }
        if layer != self.layer {
            self.seal();
            self.layer = layer;
        }
        Ok(())
    }
    pub(crate) fn evict_below(&mut self, layer: u32) {
        self.slabs.retain(|slab| slab.layer >= layer);
    }
    /// Drop one layer's sealed slab. Ordinals are contiguous across slabs, so
    /// a gap resolves to no node rather than to a neighbour's entry.
    pub(crate) fn remove_layer(&mut self, layer: u32) {
        self.slabs.retain(|slab| slab.layer != layer);
    }
    /// Rollback checkpoint that saves only the mutable tail.
    ///
    /// `seal`/`advance_layer` only ever append one slab, move the live tail
    /// into it and move the layer watermark, so recording the slab high-water
    /// mark plus the live tail restores the exact pre-call state without
    /// copying the accumulated immutable slabs.
    pub(crate) fn checkpoint(&self) -> SpliceSetArenaCheckpoint {
        SpliceSetArenaCheckpoint {
            slab_count: self.slabs.len(),
            current: self.current.clone(),
            start: self.start,
            layer: self.layer,
        }
    }
    /// Restore the state captured by [`Self::checkpoint`].
    pub(crate) fn restore(&mut self, checkpoint: SpliceSetArenaCheckpoint) {
        self.slabs.truncate(checkpoint.slab_count);
        self.current = checkpoint.current;
        self.start = checkpoint.start;
        self.layer = checkpoint.layer;
    }
    /// Capture a rollback checkpoint for an arbitrary transaction body.
    ///
    /// The live tail is saved by value because `seal` moves it into a published
    /// slab that the body may then evict. The published slabs are cloned because
    /// eviction and single-layer removal drop owners that no high-water mark can
    /// restore; every slab holds an `Arc`, so the clone is shallow.
    pub(crate) fn transaction_checkpoint(&self) -> SpliceSetTransactionCheckpoint {
        SpliceSetTransactionCheckpoint {
            slabs: self.slabs.clone(),
            current: self.current.clone(),
            start: self.start,
            layer: self.layer,
        }
    }
    /// Restore the state captured by [`Self::transaction_checkpoint`].
    pub(crate) fn restore_transaction(&mut self, checkpoint: SpliceSetTransactionCheckpoint) {
        self.slabs = checkpoint.slabs;
        self.current = checkpoint.current;
        self.start = checkpoint.start;
        self.layer = checkpoint.layer;
    }
}

/// Rollback checkpoint for one arbitrary transaction over a [`SpliceSetArena`].
pub(crate) struct SpliceSetTransactionCheckpoint {
    slabs: Vec<Slab>,
    current: Vec<[u32; 2]>,
    start: u32,
    layer: u32,
}

/// Bounded rollback checkpoint for one [`SpliceSetArena`] publication attempt.
#[derive(Debug, Clone)]
pub(crate) struct SpliceSetArenaCheckpoint {
    slab_count: usize,
    current: Vec<[u32; 2]>,
    start: u32,
    layer: u32,
}
/// Allocation-free ordered traversal of one persistent splice set.
pub struct SpliceKeys<'a> {
    arena: &'a SpliceSetArena,
    stack: [(u32, u32, u32); 33],
    len: usize,
}
impl Iterator for SpliceKeys<'_> {
    type Item = SpliceKey;
    fn next(&mut self) -> Option<Self::Item> {
        while self.len > 0 {
            self.len -= 1;
            let (id, key, depth) = self.stack[self.len];
            if id == EMPTY {
                continue;
            }
            if id == LEAF {
                return (depth == 32).then_some(SpliceKey(key));
            }
            let [left, right] = self.arena.node(id)?;
            if depth >= 32 {
                return None;
            }
            if right != EMPTY {
                self.stack[self.len] = (right, key | (1 << (31 - depth)), depth + 1);
                self.len += 1;
            }
            if left != EMPTY {
                self.stack[self.len] = (left, key, depth + 1);
                self.len += 1;
            }
        }
        None
    }
}
impl MemoryFootprintSource for SpliceSetArena {
    fn record_memory(&self, tracker: &mut MemoryTracker) {
        tracker.vector("program.splice_trie.slabs", &self.slabs);
        tracker.vector("program.splice_trie.nodes", &self.current);
        for slab in &self.slabs {
            if tracker.enter_shared(&slab.nodes) {
                tracker.inline_value("program.splice_trie.owner", slab.nodes.as_ref());
                tracker.vector("program.splice_trie.nodes", slab.nodes.as_ref());
            }
        }
    }
}
fn invalid(message: &str) -> SegmentError {
    SegmentError::Validation(message.into())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn insertion_preserves_old_roots_and_deduplicates_keys() {
        let mut arena = SpliceSetArena::default();
        let empty = SpliceSet::default();
        let root = arena.insert(empty, SpliceKey(u32::MAX)).unwrap();
        let child = arena.insert(root, SpliceKey(0)).unwrap();
        let fork = arena.insert(root, SpliceKey(1 << 31)).unwrap();
        assert_eq!(arena.iter(empty).count(), 0);
        assert_eq!(arena.iter(root).collect::<Vec<_>>(), [SpliceKey(u32::MAX)]);
        assert_eq!(
            arena.iter(child).collect::<Vec<_>>(),
            [SpliceKey(0), SpliceKey(u32::MAX)]
        );
        assert_eq!(
            arena.iter(fork).collect::<Vec<_>>(),
            [SpliceKey(1 << 31), SpliceKey(u32::MAX)]
        );
        let nodes = arena.node_count();
        assert_eq!(arena.insert(child, SpliceKey(0)).unwrap(), child);
        assert_eq!(arena.node_count(), nodes);
        assert!(!arena.contains(root, SpliceKey(0)));
    }
    #[test]
    fn retained_metadata_is_linear_in_distinct_insertions() {
        let mut arena = SpliceSetArena::default();
        let mut root = SpliceSet::default();
        for key in (0..4096).rev() {
            root = arena.insert(root, SpliceKey(key)).unwrap();
        }
        assert_eq!(arena.node_count(), 4096 * 32);
        assert_eq!(
            arena.iter(root).map(|key| key.0).collect::<Vec<_>>(),
            (0..4096).collect::<Vec<_>>()
        );
        assert_eq!(std::mem::size_of::<[u32; 2]>(), 8);
    }
    #[test]
    fn slabs_share_without_copy_and_ordinals_survive_eviction() {
        let mut arena = SpliceSetArena::default();
        let first = arena.insert(SpliceSet::EMPTY, SpliceKey(1)).unwrap();
        arena.advance_layer(1).unwrap();
        let snapshot = arena.clone();
        let second = arena.insert(first, SpliceKey(2)).unwrap();
        assert!(Arc::ptr_eq(&arena.slabs[0].nodes, &snapshot.slabs[0].nodes));
        assert_eq!(
            arena.iter(second).collect::<Vec<_>>(),
            [SpliceKey(1), SpliceKey(2)]
        );
        assert_eq!(snapshot.iter(first).collect::<Vec<_>>(), [SpliceKey(1)]);
        arena.advance_layer(2).unwrap();
        let highwater = arena.start;
        arena.evict_below(2);
        assert!(arena.checked_iter(first).is_err());
        let next = arena.insert(SpliceSet::EMPTY, SpliceKey(3)).unwrap();
        assert!(next.0 >= highwater);
        assert!(arena.advance_layer(1).is_err());
    }
}
