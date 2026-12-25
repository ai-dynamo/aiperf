// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Worker-local custody and placement-independent graph request coordinates.

use std::{cell::RefCell, collections::HashMap};

use aiperf_core::dispatch::identity::{IdentityKind, IdentityScope, absolute_lane};
use aiperf_core::host_probe::memory_footprint::MemoryTracker;
use aiperf_core::model::distributed::{ModuloWorkerGroupPartition, WorkerGroupPartition};
use anyhow::{Context, Result};
use uuid::Uuid;

/// Construct only after entering the worker thread. Physical worker assignment
/// is load-dependent, so only the stable worker-group partition enters the lane.
/// The source-assigned trace instance distinguishes members within that group.
pub fn worker_scope(seed: u64, phase_index: usize, worker_group: u32) -> IdentityScope {
    IdentityScope {
        seed,
        phase: format!("graph:{phase_index}"),
        lane: absolute_lane(worker_group, 0),
        mint: Default::default(),
    }
}

/// Streaming admits every node id once and rejects re-scheduling in the graph
/// executor. Its firing ordinal is therefore always zero, not a run-long map of
/// one counter/string per completed node. Live UUID custody belongs to reports.
#[cfg(feature = "streaming")]
pub fn streaming_node_id(seed: u64, trace: &str, node: &str) -> Result<Uuid> {
    let template = serde_json::to_string(&(trace, node))?;
    Ok(aiperf_core::dispatch::identity::derive_uuid(
        IdentityKind::GraphEndpointRequest,
        aiperf_core::dispatch::identity::IdentityCoordinates {
            seed,
            phase: "graph:0",
            template: &template,
            lane: 0,
            lane_generation: 0,
            occurrence: 0,
            session_position: 0,
            attempt: 0,
        },
    ))
}

/// Complete the fixed source namespace at the same seam used by the worker
/// factory and the phase producer-boundary proof. Controller phases pass None.
pub fn source_scope(
    seed: u64,
    phase_index: usize,
    partition: Option<ModuloWorkerGroupPartition>,
) -> IdentityScope {
    worker_scope(
        seed,
        phase_index,
        partition.map_or(0, |partition| partition.worker_group_id()),
    )
}

/// Walk a worker/phase mint once, including after all trace sinks have retired.
/// Hash-table capacity is a lower bound, not allocator or control-byte accounting.
pub fn record_scope_memory(scope: &IdentityScope, tracker: &mut MemoryTracker) {
    tracker.string("graph.identity.phase", &scope.phase);
    if tracker.enter_local(&scope.mint) {
        tracker.inline_value("graph.identity.mint_owner", scope.mint.as_ref());
        match scope.mint.try_borrow() {
            Ok(mint) => tracker.table(
                "graph.identity.issued",
                mint.len(),
                mint.capacity(),
                std::mem::size_of::<Uuid>(),
            ),
            Err(_) => tracker.unknown("graph.identity.mint_busy"),
        }
    }
}

/// One collected trace sink's firing ordinals and worker/phase duplicate detector.
/// Streaming uses the stateless single-fire derivation instead of this history.
/// Preparation probes do not call `mint` or consume an ordinal.
pub struct NodeRequestIdentities {
    scope: IdentityScope,
    occurrences: RefCell<HashMap<String, u64>>,
}

impl NodeRequestIdentities {
    pub fn new(scope: IdentityScope) -> Self {
        Self {
            scope,
            occurrences: RefCell::new(HashMap::new()),
        }
    }

    pub fn mint(&self, trace_instance: &str, node_id: &str) -> Result<Uuid> {
        // A JSON tuple is an injective encoding of two borrowed string fields,
        // not a second digest scheme. Only this template string is allocated;
        // the shared mint owns framing, versioning, UUID bits and diagnostics.
        let template = serde_json::to_string(&(trace_instance, node_id))?;
        let mut occurrences = self.occurrences.borrow_mut();
        let occurrence = occurrences.get(&template).copied().unwrap_or(0);
        let next = occurrence
            .checked_add(1)
            .context("graph node firing ordinal overflow")?;
        let id = self.scope.mint.borrow_mut().mint(
            IdentityKind::GraphEndpointRequest,
            self.scope.coordinate(&template, 0, occurrence, 0, 0),
        )?;
        occurrences.insert(template, next);
        Ok(id)
    }

    pub fn record_memory(&self, tracker: &mut MemoryTracker) {
        record_scope_memory(&self.scope, tracker);
        match self.occurrences.try_borrow() {
            Ok(occurrences) => {
                tracker.hash_map("graph.identity.occurrences", &occurrences);
                for template in occurrences.keys() {
                    tracker.string("graph.identity.template", template);
                }
            }
            Err(_) => tracker.unknown("graph.identity.occurrences_busy"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn first(seed: u64, phase: usize, group: u32, trace: &str, node: &str) -> Uuid {
        NodeRequestIdentities::new(worker_scope(seed, phase, group))
            .mint(trace, node)
            .unwrap()
    }

    #[test]
    fn equal_graph_coordinates_repeat_and_each_changed_coordinate_is_distinct() {
        let id = first(7, 2, 3, "trace::instance-4", "node");
        // Pin the dedicated domain AND the exact JSON tuple coordinate encoding.
        assert_eq!(id.to_string(), "375d48bc-14aa-8fbd-8aff-433af9e0c83d");
        assert_eq!(id, first(7, 2, 3, "trace::instance-4", "node"));
        for changed in [
            first(8, 2, 3, "trace::instance-4", "node"),
            first(7, 1, 3, "trace::instance-4", "node"),
            first(7, 2, 4, "trace::instance-4", "node"),
            first(7, 2, 3, "trace::instance-5", "node"),
            first(7, 2, 3, "trace::instance-4", "other"),
        ] {
            assert_ne!(id, changed);
        }
        assert_eq!(id.as_bytes()[6] >> 4, 8);
    }

    #[test]
    fn per_node_firing_ordinals_repeat_without_cross_node_interleaving_sensitivity() {
        let a = NodeRequestIdentities::new(worker_scope(7, 0, 0));
        let b = NodeRequestIdentities::new(worker_scope(7, 0, 0));
        let first = a.mint("trace", "a").unwrap();
        let other = a.mint("trace", "b").unwrap();
        let next = a.mint("trace", "a").unwrap();
        assert_ne!(first, next);
        assert_eq!(other, b.mint("trace", "b").unwrap());
        assert_eq!(first, b.mint("trace", "a").unwrap());
        assert_eq!(next, b.mint("trace", "a").unwrap());
        assert_ne!(first, b.mint("other-trace", "a").unwrap());
    }

    #[test]
    fn worker_mint_rejects_a_second_sink_claiming_the_same_coordinate() {
        let scope = worker_scope(7, 0, 0);
        let a = NodeRequestIdentities::new(scope.clone());
        let b = NodeRequestIdentities::new(scope);
        a.mint("trace", "node").unwrap();
        let error = b.mint("trace", "node").unwrap_err().to_string();
        assert!(error.contains("duplicate identity"), "{error}");
        assert!(error.contains("trace") && error.contains("node"), "{error}");
    }

    #[test]
    fn identity_census_counts_shared_mint_once_and_retains_node_counters() {
        let scope = worker_scope(7, 0, 0);
        let a = NodeRequestIdentities::new(scope.clone());
        let b = NodeRequestIdentities::new(scope.clone());
        a.mint("trace", "a").unwrap();
        b.mint("trace", "b").unwrap();
        let mut tracker = MemoryTracker::default();
        record_scope_memory(&scope, &mut tracker);
        a.record_memory(&mut tracker);
        b.record_memory(&mut tracker);
        let census = tracker.finish();
        let issued = census
            .components
            .iter()
            .filter(|row| row.name == "graph.identity.issued")
            .collect::<Vec<_>>();
        assert_eq!(issued.len(), 1);
        assert_eq!(issued[0].elements, 2);
        assert_eq!(
            census
                .components
                .iter()
                .filter(|row| row.name == "graph.identity.occurrences")
                .map(|row| row.elements)
                .sum::<u64>(),
            2
        );
    }

    #[test]
    fn string_coordinate_boundaries_are_unambiguous() {
        assert_ne!(first(7, 0, 0, "ab", "c"), first(7, 0, 0, "a", "bc"));
        assert_ne!(
            first(7, 0, 0, "a\",\"b", "c"),
            first(7, 0, 0, "a", "b\",\"c")
        );
    }

    #[cfg(feature = "streaming")]
    #[test]
    fn single_fire_streaming_coordinates_match_the_first_native_firing() {
        assert_eq!(
            streaming_node_id(17, "conversation", "node").unwrap(),
            first(17, 0, 0, "conversation", "node")
        );
        assert_ne!(
            streaming_node_id(17, "conversation", "node").unwrap(),
            streaming_node_id(17, "conversation", "other").unwrap()
        );
    }
}
