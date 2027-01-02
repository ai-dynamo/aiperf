// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Fixed local-index <-> [`WorkerId`] translation for adapters whose own
//! worker set is a dense `0..count` range.
//!
//! [`crate::routing::state::RouterState`] speaks only in [`WorkerId`]s. Every in-repo
//! consumer that drives it from a thread-per-core worker pool
//! (`aiperf_engine::runtime`'s `CentralizedRouterAdapter`, `crate::graph`'s
//! `TraceRouter`) speaks in a plain `usize` index everywhere else: its
//! channels, queues, and load tables are all keyed by that index. Both were
//! hand-rolling the same two containers -- a `Vec<WorkerId>` for
//! index -> identity and a `HashMap<WorkerId, usize>` for the reverse lookup a
//! [`crate::routing::transitions::RouteOutcome::Dispatched`] needs -- so the
//! translation lives here, in the crate that owns the identity type.
//!
//! This registry owns *only* that translation. It does not hold a
//! [`crate::routing::state::RouterState`], does not call
//! [`crate::routing::state::RouterState::register_worker`], and has no opinion about
//! error wrapping: each adapter keeps registration in its own constructor
//! where its own error type is in scope.
//!
//! # Why the generated names are zero-padded
//!
//! [`WorkerId`]'s `Ord` is lexicographic over its string content, and that
//! ordering is load-bearing: `select_least_loaded`'s final tie-break is
//! "lowest `WorkerId` wins" (see
//! [`crate::routing::transitions`]). Unpadded decimal suffixes break it as soon as
//! index 10 exists -- an eleven-worker registry -- since `"local-10" <
//! "local-2"` because `'1'` is less than `'2'`, so a true tie at eleven
//! workers would silently resolve to index 10 rather than index 1.
//!
//! [`WorkerRegistry::with_prefix`] therefore pads every index to the width of
//! the largest index it will generate, which makes lexicographic order and
//! numeric order identical *by construction* for any count, with no arbitrary
//! ceiling to outgrow. The registry is fixed at construction (both consumers
//! register a worker set that is constant for a run's lifetime), so the width
//! it chooses is correct for every id it will ever hand out.

use std::collections::HashMap;

use crate::routing::ids::WorkerId;

/// A fixed, dense mapping between a caller's local worker indices
/// (`0..len()`) and the stable [`WorkerId`]s the router knows them by.
#[derive(Clone, Debug, Default)]
pub struct WorkerRegistry {
    /// Local index -> router identity. Index `i` is `workers[i]`.
    workers: Vec<WorkerId>,
    /// Router identity -> local index. One hash lookup (no allocation, no
    /// linear scan) to translate a routing decision back into the `usize`
    /// the caller's own channels are keyed by.
    index_of: HashMap<WorkerId, usize>,
}

impl WorkerRegistry {
    /// Build a registry of `count` workers named `"{prefix}-{index}"`, with
    /// the index zero-padded so lexicographic [`WorkerId`] order matches
    /// numeric index order for every generated id.
    ///
    /// The padding width is derived from `count`, not fixed, so the ordering
    /// guarantee holds at any size (see this module's documentation for why
    /// it matters).
    pub fn with_prefix(prefix: &str, count: usize) -> Self {
        let width = index_width(count);
        Self::from_ids((0..count).map(|index| WorkerId::from(format!("{prefix}-{index:0width$}"))))
    }

    /// Build a registry from caller-supplied identities, in index order.
    ///
    /// The caller owns the ordering guarantee here: unlike
    /// [`Self::with_prefix`], nothing checks that ascending index implies
    /// ascending [`WorkerId`]. A duplicate identity keeps its *lowest* index
    /// in the reverse map, which would make that identity's higher index
    /// unreachable from a routing decision; callers that generate their own
    /// names must keep them distinct.
    pub fn from_ids(ids: impl IntoIterator<Item = WorkerId>) -> Self {
        let workers: Vec<WorkerId> = ids.into_iter().collect();
        let mut index_of = HashMap::with_capacity(workers.len());
        for (index, worker) in workers.iter().enumerate() {
            index_of.entry(worker.clone()).or_insert(index);
        }
        Self { workers, index_of }
    }

    /// The identity for a local index, or `None` if the index is outside
    /// `0..len()`.
    pub fn worker_id(&self, index: usize) -> Option<&WorkerId> {
        self.workers.get(index)
    }

    /// The local index for an identity, or `None` if this registry never
    /// issued it.
    pub fn index_of(&self, worker: &WorkerId) -> Option<usize> {
        self.index_of.get(worker).copied()
    }

    /// Every identity, in ascending local-index order.
    pub fn ids(&self) -> impl Iterator<Item = &WorkerId> {
        self.workers.iter()
    }

    /// Number of registered indices.
    pub fn len(&self) -> usize {
        self.workers.len()
    }

    /// Whether this registry holds no workers at all.
    pub fn is_empty(&self) -> bool {
        self.workers.is_empty()
    }
}

/// Decimal width of the largest index in `0..count`, minimum 1.
fn index_width(count: usize) -> usize {
    let largest = count.saturating_sub(1);
    let mut width = 1;
    let mut bound = 10usize;
    while largest >= bound {
        width += 1;
        let Some(next) = bound.checked_mul(10) else {
            break;
        };
        bound = next;
    }
    width
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indices_round_trip_through_identities() {
        let registry = WorkerRegistry::with_prefix("local", 3);
        assert_eq!(registry.len(), 3);
        assert!(!registry.is_empty());
        for index in 0..3 {
            let id = registry.worker_id(index).expect("index is in range");
            assert_eq!(registry.index_of(id), Some(index));
        }
        assert!(registry.worker_id(3).is_none());
        assert_eq!(registry.index_of(&WorkerId::from("stranger")), None);
        assert_eq!(registry.ids().count(), 3);
    }

    #[test]
    fn an_empty_registry_is_usable_and_reports_itself_empty() {
        let registry = WorkerRegistry::with_prefix("local", 0);
        assert!(registry.is_empty());
        assert_eq!(registry.len(), 0);
        assert!(registry.worker_id(0).is_none());
    }

    /// The property the whole padding scheme exists for: lexicographic
    /// `WorkerId` order -- which `select_least_loaded`'s final tie-break
    /// consumes -- must agree with numeric index order at every size,
    /// including past the single-digit boundary where an unpadded
    /// `"local-10" < "local-2"` would invert it.
    #[test]
    fn lexicographic_identity_order_matches_numeric_index_order_past_nine() {
        for count in [1usize, 9, 10, 11, 100, 101, 1000] {
            let registry = WorkerRegistry::with_prefix("w", count);
            let ids: Vec<&WorkerId> = registry.ids().collect();
            let mut sorted = ids.clone();
            sorted.sort();
            assert_eq!(
                ids, sorted,
                "generated ids for count {count} are not in lexicographic order"
            );
        }
    }

    #[test]
    fn padding_width_tracks_the_largest_index() {
        assert_eq!(
            WorkerRegistry::with_prefix("w", 1)
                .worker_id(0)
                .unwrap()
                .as_str(),
            "w-0"
        );
        assert_eq!(
            WorkerRegistry::with_prefix("w", 10)
                .worker_id(9)
                .unwrap()
                .as_str(),
            "w-9"
        );
        assert_eq!(
            WorkerRegistry::with_prefix("w", 11)
                .worker_id(9)
                .unwrap()
                .as_str(),
            "w-09"
        );
        assert_eq!(
            WorkerRegistry::with_prefix("w", 101)
                .worker_id(9)
                .unwrap()
                .as_str(),
            "w-009"
        );
        assert_eq!(index_width(0), 1);
        assert_eq!(index_width(usize::MAX), usize::MAX.to_string().len());
    }

    #[test]
    fn caller_supplied_identities_keep_their_index_order() {
        let registry =
            WorkerRegistry::from_ids([WorkerId::from("zebra"), WorkerId::from("aardvark")]);
        assert_eq!(registry.worker_id(0).unwrap().as_str(), "zebra");
        assert_eq!(registry.index_of(&WorkerId::from("aardvark")), Some(1));
    }
}
