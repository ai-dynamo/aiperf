// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Run-wide segment-store eviction watermark.
//!
//! Actions pin their program's true minimum reachable content/program layer
//! from queue admission through terminal disposition. Canonical coordinator
//! roots and not-yet-drained sink actions contribute additional pins in the
//! host pipeline. Both writers evict under the resulting shared frontier.
//!
//! Implemented as a min-multiset (`BTreeMap<u32, usize>` reference count per
//! layer value) rather than a heap-with-removal: actions settle in
//! essentially arbitrary order relative to their open order, and a
//! `BTreeMap`'s `keys().next()` gives the minimum in O(log n) without needing
//! a decrease-key or lazy-deletion scheme.

use std::collections::{BTreeMap, HashMap};

use aiperf_core::host_probe::memory_footprint::MemoryFootprintSource;
use aiperf_core::host_probe::memory_footprint::MemoryTracker;
use aiperf_core::segment_store::{
    SegmentError,
    program::{ProgramArena, ProgramId},
};

use super::identity::StableActionId;

/// Tracks not-yet-terminal actions' minimum-reachable-layer and exposes the
/// run-wide evictable watermark they collectively pin.
#[derive(Debug, Default)]
pub struct OpenLayerWatermark {
    /// Reference count of open actions per minimum-reachable-layer value.
    counts: BTreeMap<u32, usize>,
    /// Each open action's recorded layer, so `close` can find the right
    /// bucket to decrement without recomputing it.
    by_action: HashMap<StableActionId, u32>,
}

impl OpenLayerWatermark {
    /// Record one action opening with the given minimum-reachable-layer.
    ///
    /// A repeated `open` for an already-open `action_id` overwrites its prior
    /// entry (decrementing the old bucket first) rather than double-counting
    /// — defensive against a caller mistakenly re-opening the same action.
    pub fn open(&mut self, action_id: StableActionId, min_reachable_layer: u32) {
        self.close(action_id);
        *self.counts.entry(min_reachable_layer).or_insert(0) += 1;
        self.by_action.insert(action_id, min_reachable_layer);
    }

    /// Record one action reaching terminal. A no-op when `action_id` was
    /// never opened (e.g. `SessionTerminal` actions, which carry no segment
    /// content and are never opened here).
    pub fn close(&mut self, action_id: StableActionId) {
        let Some(layer) = self.by_action.remove(&action_id) else {
            return;
        };
        if let Some(count) = self.counts.get_mut(&layer) {
            *count = count.saturating_sub(1);
            if *count == 0 {
                self.counts.remove(&layer);
            }
        }
    }

    /// The lowest layer any open action might still transitively reference,
    /// or `None` when no action is open — nothing pins any layer, so the
    /// caller may evict everything already frozen.
    #[must_use]
    pub fn watermark(&self) -> Option<u32> {
        self.counts.keys().next().copied()
    }

    /// Count of distinct open actions currently tracked.
    #[cfg(test)]
    fn open_count(&self) -> usize {
        self.by_action.len()
    }
}

/// Pricing or release failure for the retained-root frontier.
#[derive(Debug)]
pub enum RetainedFrontierError {
    /// A retained root is unknown to the publishing arena — never a safe
    /// layer. The source store error is preserved.
    UnknownRoot(SegmentError),
    /// A pin multiplicity counter overflowed; refused rather than wrapped
    /// into a silently wrong frontier.
    MultiplicityOverflow,
}

impl std::error::Error for RetainedFrontierError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::UnknownRoot(error) => Some(error),
            Self::MultiplicityOverflow => None,
        }
    }
}

impl std::fmt::Display for RetainedFrontierError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnknownRoot(error) => {
                write!(f, "retained program root unknown to the arena: {error}")
            }
            Self::MultiplicityOverflow => write!(f, "retained program pin count overflow"),
        }
    }
}

impl From<SegmentError> for RetainedFrontierError {
    fn from(error: SegmentError) -> Self {
        Self::UnknownRoot(error)
    }
}

/// Incremental minimum-reachable-layer frontier over one coordinator's
/// retained program roots.
///
/// Roots are priced once: `ProgramArena::min_reachable_layer` is fixed
/// derived node metadata (reachability is the minimum of the own program
/// layer, the prefix minimum, and every referenced content layer), and the
/// run's eviction only ever removes below the proven frontier — which never
/// exceeds a retained root's cached minimum — so a retained root's node and
/// metadata survive and its cached price stays exact. Pricing is also the
/// fail-closed boundary: a root unknown to the arena at pricing time aborts
/// the query with the cache unmutated.
///
/// # Lineage precondition
///
/// All pricing must target ONE append-only program-builder lineage (the run's
/// single shared builder). `ProgramId` values are dense and can alias across
/// unrelated arenas, so a cache must never be priced against a different
/// lineage.
///
/// # Multiplicity
///
/// A `ProgramId` is hash-consed: several owners can retain the same root
/// (two sessions folding identical turns share one program node). `track`
/// adds exactly one pin and `release` removes exactly one; the root
/// contributes to the frontier until its pin count reaches zero, so the
/// frontier advances when the last pin of the current minimum is released —
/// it is never stuck at a dropped root's layer.
#[derive(Debug, Default)]
pub struct RetainedProgramFrontier {
    /// Total pin multiplicity per priced minimum-reachable layer.
    by_layer: BTreeMap<u32, usize>,
    /// Each priced root's recorded layer and live pin count.
    by_root: HashMap<ProgramId, (u32, usize)>,
    /// One entry per tracked-but-unpriced pin, so duplicate tracks of a
    /// shared root each contribute.
    unpriced: Vec<ProgramId>,
    /// Total `min_reachable_layer` queries issued (distinct-root witness).
    #[cfg(test)]
    priced_queries: usize,
}

impl MemoryFootprintSource for RetainedProgramFrontier {
    fn record_memory(&self, tracker: &mut MemoryTracker) {
        // Census only: the caller counts the inline owner. Standard map
        // bucket/node slack is opaque, so these rows remain labelled lower
        // bounds; no pricing, root traversal or hot-path bookkeeping is needed.
        tracker.hash_map("streaming.retained_program_frontier.by_root", &self.by_root);
        tracker.btree(
            "streaming.retained_program_frontier.by_layer",
            &self.by_layer,
        );
        tracker.vector(
            "streaming.retained_program_frontier.unpriced",
            &self.unpriced,
        );
    }
}

impl RetainedProgramFrontier {
    /// Track one more retained pin on `root`; priced lazily at the next
    /// [`Self::frontier`] call. Duplicate tracks of a shared root are
    /// distinct pins.
    pub fn track(&mut self, root: ProgramId) {
        self.unpriced.push(root);
    }

    /// Release one pin on `root`, priced or not. Returns `false` when the
    /// root held no pin — a bookkeeping mismatch the caller must not ignore,
    /// since a double release would otherwise drop a live pin silently.
    #[must_use]
    pub fn release(&mut self, root: ProgramId) -> bool {
        if let Some((layer, count)) = self.by_root.get_mut(&root) {
            let layer = *layer;
            // Private bookkeeping keeps both counters positive. Every pin,
            // not merely the last pin of a root, contributes to its bucket.
            *count -= 1;
            if *count == 0 {
                self.by_root.remove(&root);
            }
            if let Some(bucket) = self.by_layer.get_mut(&layer) {
                *bucket -= 1;
                if *bucket == 0 {
                    self.by_layer.remove(&layer);
                }
            } else {
                tracing::warn!(
                    ?root,
                    layer,
                    "retained program release found no layer bucket"
                );
                debug_assert!(
                    self.by_layer.contains_key(&layer),
                    "priced retained roots must have a layer bucket"
                );
            }
            return true;
        }
        if let Some(position) = self.unpriced.iter().rposition(|&pinned| pinned == root) {
            self.unpriced.swap_remove(position);
            return true;
        }
        false
    }

    /// Price every unpriced pin against `arena` and return the smallest
    /// minimum-reachable layer any retained root still needs, or `None` when
    /// nothing is retained. A root already priced contributes its cached
    /// layer without a new query. Any pricing failure aborts with the cache
    /// unmutated, so the run-fatal caller never proceeds on a partial merge.
    pub fn frontier(&mut self, arena: &ProgramArena) -> Result<Option<u32>, RetainedFrontierError> {
        if self.unpriced.is_empty() {
            return Ok(self.by_layer.keys().next().copied());
        }
        // Group into one query per distinct root; a root already priced
        // reuses its cached layer.
        let mut fresh: HashMap<ProgramId, usize> = HashMap::new();
        for &root in &self.unpriced {
            let pins = fresh.entry(root).or_insert(0);
            *pins = pins
                .checked_add(1)
                .ok_or(RetainedFrontierError::MultiplicityOverflow)?;
        }
        let mut staged: Vec<(ProgramId, u32, usize)> = Vec::with_capacity(fresh.len());
        for (root, pins) in fresh {
            let layer = match self.by_root.get(&root) {
                Some(&(layer, _)) => layer,
                None => {
                    let layer = arena.min_reachable_layer(root)?;
                    #[cfg(test)]
                    {
                        self.priced_queries += 1;
                    }
                    layer
                }
            };
            staged.push((root, layer, pins));
        }
        // Validate every count before mutating so an overflow fails closed
        // with the cache untouched.
        let mut bucket_adds: HashMap<u32, usize> = HashMap::new();
        for &(_, layer, pins) in &staged {
            let pending = bucket_adds.entry(layer).or_insert(0);
            *pending = pending
                .checked_add(pins)
                .ok_or(RetainedFrontierError::MultiplicityOverflow)?;
            let current = self.by_layer.get(&layer).copied().unwrap_or(0);
            current
                .checked_add(*pending)
                .ok_or(RetainedFrontierError::MultiplicityOverflow)?;
        }
        for &(root, _, pins) in &staged {
            let current = self.by_root.get(&root).map_or(0, |&(_, count)| count);
            current
                .checked_add(pins)
                .ok_or(RetainedFrontierError::MultiplicityOverflow)?;
        }
        for (root, layer, pins) in staged {
            match self.by_root.get_mut(&root) {
                Some(entry) => entry.1 += pins,
                None => {
                    self.by_root.insert(root, (layer, pins));
                }
            }
            *self.by_layer.entry(layer).or_insert(0) += pins;
        }
        self.unpriced.clear();
        Ok(self.by_layer.keys().next().copied())
    }

    /// Total `min_reachable_layer` queries issued so far.
    #[cfg(test)]
    pub(crate) fn priced_query_count(&self) -> usize {
        self.priced_queries
    }

    /// Live pins on one root, priced and unpriced.
    #[cfg(test)]
    pub(crate) fn pin_count(&self, root: ProgramId) -> usize {
        self.by_root.get(&root).map_or(0, |&(_, count)| count)
            + self
                .unpriced
                .iter()
                .filter(|&&pinned| pinned == root)
                .count()
    }

    /// Total live pins across priced and unpriced roots.
    #[cfg(test)]
    pub(crate) fn total_pins(&self) -> usize {
        self.by_root
            .values()
            .map(|&(_, count)| count)
            .sum::<usize>()
            + self.unpriced.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn action(byte: u8) -> StableActionId {
        StableActionId::from_bytes([byte; 32])
    }

    #[test]
    fn empty_watermark_is_none() {
        let w = OpenLayerWatermark::default();
        assert_eq!(w.watermark(), None);
    }

    /// The doc's motivating cross-layer scenario: one action's minimum
    /// reachable layer is 0 (its request handle's ancestry reaches back to
    /// layer 0), so the watermark cannot advance past 0 while it is open —
    /// even if a later action only touches layer 2.
    #[test]
    fn watermark_pinned_by_the_earliest_open_action_until_it_settles() {
        let mut w = OpenLayerWatermark::default();
        w.open(action(1), 0);
        w.open(action(2), 2);
        assert_eq!(
            w.watermark(),
            Some(0),
            "layer-0-rooted action still open: nothing below layer 0 is safe, \
             and nothing below layer 2 either while both are open"
        );
        w.close(action(1));
        assert_eq!(
            w.watermark(),
            Some(2),
            "once the layer-0-rooted action settles, the watermark advances to \
             the next earliest open action"
        );
        w.close(action(2));
        assert_eq!(
            w.watermark(),
            None,
            "no action open: caller may evict every frozen layer"
        );
    }

    #[test]
    fn multiple_actions_sharing_a_layer_only_advance_once_all_settle() {
        let mut w = OpenLayerWatermark::default();
        w.open(action(1), 3);
        w.open(action(2), 3);
        assert_eq!(w.watermark(), Some(3));
        w.close(action(1));
        assert_eq!(
            w.watermark(),
            Some(3),
            "one of two actions pinning layer 3 settled -- the other still pins it"
        );
        w.close(action(2));
        assert_eq!(w.watermark(), None);
    }

    #[test]
    fn closing_an_unopened_action_is_a_noop() {
        let mut w = OpenLayerWatermark::default();
        w.close(action(9));
        assert_eq!(w.watermark(), None);
        assert_eq!(w.open_count(), 0);
    }

    mod retained_frontier {
        use super::*;

        use aiperf_core::segment_store::{
            LayeredSegmentBuilder,
            program::{ProgramBuilder, PromptItem},
        };

        /// Build one independent root per entry, each in its own sealed layer,
        /// so root `i` has minimum reachable layer `i`.
        fn arena_with_roots(
            count: usize,
        ) -> (LayeredSegmentBuilder, ProgramBuilder, Vec<ProgramId>) {
            let mut content = LayeredSegmentBuilder::new();
            let mut programs = ProgramBuilder::default();
            let mut roots = Vec::new();
            for index in 0..count {
                let node = content
                    .intern_raw(format!("layer-{index}").as_bytes())
                    .expect("intern");
                let root = programs
                    .node(None, &[PromptItem::Transcript(node)], 0, 0, &content)
                    .expect("program node");
                content
                    .freeze_with_programs(&mut programs)
                    .expect("seal the layer");
                roots.push(root);
            }
            (content, programs, roots)
        }

        #[test]
        fn memory_census_counts_capacity_without_pricing_or_mutating_pins() {
            use aiperf_core::host_probe::memory_footprint::MemoryBasis;

            let (_content, programs, roots) = arena_with_roots(2);
            let mut frontier = RetainedProgramFrontier::default();
            frontier.unpriced.reserve(32);
            frontier.track(roots[0]);
            frontier.track(roots[0]);
            frontier.track(roots[1]);
            let pending = frontier.unpriced.clone();
            let footprint = frontier.memory_footprint();
            let owner = footprint
                .components
                .iter()
                .find(|row| row.name == "root")
                .expect("inline owner");
            assert_eq!(
                owner.accounted_bytes,
                size_of::<RetainedProgramFrontier>() as u64
            );
            assert_eq!(owner.basis, MemoryBasis::InlineLayout);
            let row = footprint
                .components
                .iter()
                .find(|row| row.name == "streaming.retained_program_frontier.unpriced")
                .expect("unpriced allocation is visible");
            assert_eq!(row.elements, 3);
            assert_eq!(row.capacity, frontier.unpriced.capacity() as u64);
            assert_eq!(row.basis, MemoryBasis::RequestedCapacity);
            assert_eq!(frontier.unpriced, pending);
            assert_eq!(
                frontier.priced_query_count(),
                0,
                "a census never prices roots"
            );
            assert!(frontier.by_root.is_empty());
            assert!(frontier.by_layer.is_empty());

            assert_eq!(frontier.frontier(programs.arena()).expect("price"), Some(0));
            let footprint = frontier.memory_footprint();
            for (name, elements, capacity, element_bytes) in [
                (
                    "streaming.retained_program_frontier.by_root",
                    frontier.by_root.len(),
                    frontier.by_root.capacity(),
                    size_of::<(ProgramId, (u32, usize))>(),
                ),
                (
                    "streaming.retained_program_frontier.by_layer",
                    frontier.by_layer.len(),
                    frontier.by_layer.len(),
                    size_of::<(u32, usize)>(),
                ),
            ] {
                let row = footprint
                    .components
                    .iter()
                    .find(|row| row.name == name)
                    .expect("cache map row");
                assert_eq!(row.elements, elements as u64);
                assert_eq!(row.capacity, capacity as u64);
                assert_eq!(row.accounted_bytes, (capacity * element_bytes) as u64);
                assert_eq!(row.basis, MemoryBasis::TableCapacityLowerBound);
            }
            assert_eq!(frontier.priced_query_count(), 2);
            assert_eq!(frontier.total_pins(), 3);
            assert!(!footprint.allocator_overhead_included);
            assert!(!footprint.diagnostic_allocations_included);

            assert!(frontier.release(roots[0]));
            assert!(frontier.release(roots[0]));
            assert!(frontier.release(roots[1]));
            let footprint = frontier.memory_footprint();
            for name in [
                "streaming.retained_program_frontier.by_root",
                "streaming.retained_program_frontier.unpriced",
            ] {
                let row = footprint
                    .components
                    .iter()
                    .find(|row| row.name == name)
                    .expect("retained capacity row");
                assert_eq!(row.elements, 0);
                assert!(
                    row.accounted_bytes > 0,
                    "empty live state keeps its reserved capacity visible"
                );
            }
            assert_eq!(frontier.total_pins(), 0);
            assert_eq!(
                frontier.priced_query_count(),
                2,
                "censuses never reprice roots"
            );
        }

        #[test]
        fn empty_frontier_is_none_and_queries_nothing() {
            let (_content, programs, _roots) = arena_with_roots(0);
            let mut frontier = RetainedProgramFrontier::default();
            assert_eq!(frontier.frontier(programs.arena()).expect("pricing"), None);
            assert_eq!(frontier.priced_query_count(), 0);
        }

        #[test]
        fn each_distinct_root_is_priced_exactly_once() {
            let (_content, programs, roots) = arena_with_roots(2);
            let mut frontier = RetainedProgramFrontier::default();
            frontier.track(roots[0]);
            frontier.track(roots[1]);
            frontier.track(roots[1]);
            assert_eq!(
                frontier.frontier(programs.arena()).expect("pricing"),
                Some(0)
            );
            assert_eq!(
                frontier.priced_query_count(),
                2,
                "one query per distinct root, not per pin"
            );
            assert_eq!(
                frontier.frontier(programs.arena()).expect("pricing"),
                Some(0)
            );
            assert_eq!(
                frontier.priced_query_count(),
                2,
                "a quiet tick issues no queries"
            );
        }

        #[test]
        fn releasing_the_minimum_root_advances_the_frontier() {
            let (_content, programs, roots) = arena_with_roots(2);
            let mut frontier = RetainedProgramFrontier::default();
            frontier.track(roots[0]);
            frontier.track(roots[1]);
            assert_eq!(
                frontier.frontier(programs.arena()).expect("pricing"),
                Some(0)
            );
            assert!(frontier.release(roots[0]));
            assert_eq!(
                frontier.frontier(programs.arena()).expect("pricing"),
                Some(1),
                "the frontier advances past a dropped root"
            );
            assert!(frontier.release(roots[1]));
            assert_eq!(frontier.frontier(programs.arena()).expect("pricing"), None);
        }

        #[test]
        fn duplicate_pins_on_a_shared_root_release_one_at_a_time() {
            let (_content, programs, roots) = arena_with_roots(1);
            let mut frontier = RetainedProgramFrontier::default();
            // Both pins land before any pricing pass.
            frontier.track(roots[0]);
            frontier.track(roots[0]);
            assert_eq!(frontier.pin_count(roots[0]), 2);
            assert!(frontier.release(roots[0]));
            assert_eq!(frontier.pin_count(roots[0]), 1);
            assert_eq!(
                frontier.frontier(programs.arena()).expect("pricing"),
                Some(0)
            );
            assert_eq!(frontier.priced_query_count(), 1);
            // A second pin after pricing reuses the cached layer.
            frontier.track(roots[0]);
            assert_eq!(
                frontier.frontier(programs.arena()).expect("pricing"),
                Some(0)
            );
            assert_eq!(frontier.priced_query_count(), 1);
            assert!(frontier.release(roots[0]));
            assert_eq!(
                frontier.frontier(programs.arena()).expect("pricing"),
                Some(0)
            );
            assert!(frontier.release(roots[0]));
            assert_eq!(frontier.frontier(programs.arena()).expect("pricing"), None);
        }

        #[test]
        fn shared_layer_counts_every_pin_and_every_distinct_root() {
            let mut content = LayeredSegmentBuilder::new();
            let mut programs = ProgramBuilder::default();
            let first = content.intern_raw(b"first").expect("first content");
            let second = content.intern_raw(b"second").expect("second content");
            let first = programs
                .node(None, &[PromptItem::Transcript(first)], 0, 0, &content)
                .expect("first root");
            let second = programs
                .node(None, &[PromptItem::Transcript(second)], 0, 0, &content)
                .expect("second root");
            let mut frontier = RetainedProgramFrontier::default();
            frontier.track(first);
            frontier.track(first);
            frontier.track(second);
            assert_eq!(frontier.frontier(programs.arena()).expect("price"), Some(0));
            assert_eq!(frontier.by_layer.get(&0), Some(&3));
            assert!(frontier.release(first));
            assert_eq!(frontier.by_layer.get(&0), Some(&2));
            assert!(frontier.release(first));
            assert_eq!(frontier.by_layer.get(&0), Some(&1));
            assert_eq!(frontier.frontier(programs.arena()).expect("price"), Some(0));
            assert!(frontier.release(second));
            assert_eq!(frontier.frontier(programs.arena()).expect("price"), None);
        }

        #[test]
        fn multiplicity_overflow_preserves_priced_and_unpriced_pins() {
            let (_content, programs, roots) = arena_with_roots(1);
            let mut frontier = RetainedProgramFrontier::default();
            // Reach the overflow boundary without allocating usize::MAX pins.
            frontier.by_root.insert(roots[0], (0, usize::MAX));
            frontier.by_layer.insert(0, usize::MAX);
            frontier.track(roots[0]);
            assert!(matches!(
                frontier.frontier(programs.arena()),
                Err(RetainedFrontierError::MultiplicityOverflow)
            ));
            assert_eq!(frontier.by_root.get(&roots[0]), Some(&(0, usize::MAX)));
            assert_eq!(frontier.by_layer.get(&0), Some(&usize::MAX));
            assert_eq!(frontier.unpriced, [roots[0]]);
            assert_eq!(frontier.priced_query_count(), 0);
        }

        #[test]
        fn releasing_an_untracked_root_reports_false() {
            let (_content, _programs, roots) = arena_with_roots(1);
            let mut frontier = RetainedProgramFrontier::default();
            assert!(!frontier.release(roots[0]));
            frontier.track(roots[0]);
            assert!(frontier.release(roots[0]), "unpriced pins release");
            assert_eq!(frontier.pin_count(roots[0]), 0);
            assert!(!frontier.release(roots[0]));
        }

        #[test]
        fn an_unknown_root_fails_pricing_closed_and_leaves_the_cache_unmutated() {
            let (mut content, mut programs, roots) = arena_with_roots(1);
            let mut frontier = RetainedProgramFrontier::default();
            frontier.track(roots[0]);
            // Evict below the full published frontier: the root is now
            // unknown to the arena, which a safe watermark must never permit.
            let frontier_layer = content.write_layer().min(programs.write_layer());
            content
                .evict_with_programs(&mut programs, frontier_layer)
                .expect("evict");
            assert!(
                matches!(
                    frontier.frontier(programs.arena()),
                    Err(RetainedFrontierError::UnknownRoot(_))
                ),
                "a missing retained root is never a safe layer"
            );
            assert_eq!(
                frontier.pin_count(roots[0]),
                1,
                "the pin survives for retry"
            );
            assert!(
                frontier.frontier(programs.arena()).is_err(),
                "the failure is deterministic, not a partial-merge artifact"
            );
        }

        #[test]
        fn failed_batch_pricing_never_commits_the_valid_subset() {
            let (mut content, mut programs, roots) = arena_with_roots(2);
            content
                .evict_with_programs(&mut programs, 1)
                .expect("only layer zero is evicted");
            let mut frontier = RetainedProgramFrontier::default();
            frontier.track(roots[1]);
            frontier.track(roots[0]);
            assert!(matches!(
                frontier.frontier(programs.arena()),
                Err(RetainedFrontierError::UnknownRoot(_))
            ));
            assert!(frontier.by_root.is_empty());
            assert!(frontier.by_layer.is_empty());
            assert_eq!(frontier.unpriced, [roots[1], roots[0]]);
            assert!(frontier.release(roots[0]));
            assert_eq!(
                frontier
                    .frontier(programs.arena())
                    .expect("valid remainder"),
                Some(1)
            );
        }

        /// Scripted interleave of track/release/price with real evictions
        /// below each computed frontier; the cache must equal a fresh naive
        /// walk of the live pins at every step.
        #[test]
        fn incremental_frontier_matches_a_naive_walk_across_evictions() {
            let (mut content, mut programs, roots) = arena_with_roots(4);
            let mut frontier = RetainedProgramFrontier::default();
            // Shadow multiset of live pins mirrors the cache's multiplicity.
            let mut shadow: Vec<ProgramId> = Vec::new();
            let naive = |shadow: &[ProgramId], programs: &ProgramBuilder| {
                shadow
                    .iter()
                    .map(|root| {
                        programs
                            .arena()
                            .min_reachable_layer(*root)
                            .expect("pinned root")
                    })
                    .min()
            };
            // Root 2 carries a duplicate pin: one extra track, and the
            // script releases it twice.
            frontier.track(roots[2]);
            shadow.push(roots[2]);
            let script = [
                (0usize, true),
                (1, true),
                (2, true),
                (0, false),
                (3, true),
                (1, false),
                (2, false),
                (3, false),
                (2, false),
            ];
            for &(index, track) in &script {
                if track {
                    frontier.track(roots[index]);
                    shadow.push(roots[index]);
                } else {
                    assert!(frontier.release(roots[index]));
                    let position = shadow
                        .iter()
                        .rposition(|root| *root == roots[index])
                        .expect("shadow pin");
                    shadow.swap_remove(position);
                }
                assert_eq!(
                    frontier.frontier(programs.arena()).expect("price"),
                    naive(&shadow, &programs),
                    "cache matches the naive walk after track/release"
                );
                // Evict below the proven frontier; retained roots must survive
                // with their cached prices intact.
                if let Some(layer) = frontier.frontier(programs.arena()).expect("frontier") {
                    content
                        .evict_with_programs(&mut programs, layer)
                        .expect("evict below the proven frontier");
                    assert_eq!(
                        frontier
                            .frontier(programs.arena())
                            .expect("price after evict"),
                        naive(&shadow, &programs),
                        "eviction below the frontier never invalidates a retained root"
                    );
                }
            }
            assert_eq!(frontier.frontier(programs.arena()).expect("pricing"), None);
        }
    }
}
