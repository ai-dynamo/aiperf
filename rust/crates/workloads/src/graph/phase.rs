// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Graph phase decision state shared by preparation and the live binding.
//!
//! This module owns what a graph phase decides: per-lane instance identity, the
//! executed-node frontier carried across a warmup handoff, the shared corpus
//! cursor, the warmup directive shape, the injected unbound-warmup deadline, the
//! program selection and `t*` snapshot split ([`plan`]), warmup pressure and
//! per-lane plan rewrites ([`pressure`]), the trace sources that pick the next
//! whole trace ([`resume`]), and the AgentPerf v2 loop lane driver
//! ([`loop_replay`]).
//!
//! The live binding — placement, worker threads, queueing, acknowledgements,
//! execution and report drain — stays in the engine.

pub mod loop_replay;
pub mod plan;
pub mod pressure;
pub mod resume;

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// Maximum injected deadline for an otherwise unbound warmup phase, in seconds.
pub const UNBOUND_WARMUP_DEADLINE_CAP_SEC: f64 = 300.0;

/// Fraction of the profiling budget an unbound warmup may consume before its
/// injected deadline fires, so priming cannot dominate a short run.
pub const UNBOUND_WARMUP_BUDGET_FRACTION: f64 = 0.25;

/// Floor for the injected unbound-warmup deadline, in seconds.
///
/// A very short profiling budget would otherwise scale the warmup to a fraction
/// of a second and cancel every lane before its first turn completes.
pub const UNBOUND_WARMUP_DEADLINE_FLOOR_SEC: f64 = 30.0;

/// Injected deadline for an unbound warmup, derived from the profiling budget.
///
/// A fraction of the budget, floored so short runs still prime, and capped so
/// long runs do not spend minutes-to-hours priming.
pub fn unbound_warmup_deadline_sec(budget: f64) -> f64 {
    (budget * UNBOUND_WARMUP_BUDGET_FRACTION)
        .clamp(
            UNBOUND_WARMUP_DEADLINE_FLOOR_SEC,
            UNBOUND_WARMUP_DEADLINE_CAP_SEC,
        )
        // Never exceed the profiling budget the warmup precedes.
        .min(budget)
}

/// Identity required to reconstruct one lane at the warmup drain frontier.
#[derive(Clone, Debug, PartialEq)]
pub struct GraphLaneIdentity {
    /// Authored root template id (the `instance_id` prefix before `"::"`).
    pub template_trace_id: String,
    /// Zero-based occurrence of this id in the full pre-split corpus.
    pub template_occurrence: u64,
    /// Unique execution-instance id: the trace's admission and return key, and
    /// its wire identity unless `request_identity` names a continued session.
    pub instance_id: String,
    /// Wire identity (`x_correlation_id`, cache-bust marker, routing ordinal)
    /// of the session this instance continues, when it is not `instance_id`.
    pub request_identity: Option<String>,
    /// This lane's trajectory-start `t*` in microseconds.
    pub t_star_us: f64,
}

/// Per-lane live-instance identity and executed-node frontier.
#[derive(Default)]
pub struct GraphLaneLedger {
    identities: RefCell<BTreeMap<u64, GraphLaneIdentity>>,
    instance_to_lane: RefCell<HashMap<String, u64>>,
    executed_node_ids: RefCell<BTreeMap<u64, BTreeSet<String>>>,
    /// Next undrawn corpus position shared with profiling handoff.
    corpus_cursor: Cell<u64>,
}

impl GraphLaneLedger {
    /// Associate a lane index with the instance it is executing.
    ///
    /// Re-registering the same instance preserves its priming frontier. A new
    /// recycled instance starts with no executed nodes and rejects stale returns.
    pub fn register_lane(&self, lane: u64, identity: GraphLaneIdentity) {
        if let Some(previous) = self.identities.borrow().get(&lane)
            && previous.instance_id != identity.instance_id
        {
            self.instance_to_lane
                .borrow_mut()
                .remove(&previous.instance_id);
            self.executed_node_ids.borrow_mut().remove(&lane);
        }
        self.instance_to_lane
            .borrow_mut()
            .insert(identity.instance_id.clone(), lane);
        self.identities.borrow_mut().insert(lane, identity);
    }

    /// Record a returned node for the lane's currently registered instance.
    /// Unregistered instances are ignored and node insertion is idempotent.
    pub fn observe_return(&self, instance_id: &str, node_id: &str) {
        let Some(lane) = self.instance_to_lane.borrow().get(instance_id).copied() else {
            return;
        };
        self.executed_node_ids
            .borrow_mut()
            .entry(lane)
            .or_default()
            .insert(node_id.to_owned());
    }

    /// This lane's registered resume identity, if any.
    pub fn lane_identity(&self, lane: u64) -> Option<GraphLaneIdentity> {
        self.identities.borrow().get(&lane).cloned()
    }

    /// The set of node ids this lane executed (returned a non-cancelled record).
    pub fn executed_node_ids(&self, lane: u64) -> BTreeSet<String> {
        self.executed_node_ids
            .borrow()
            .get(&lane)
            .cloned()
            .unwrap_or_default()
    }

    /// How many node ids this lane executed, without materializing its set.
    pub fn executed_node_count(&self, lane: u64) -> usize {
        self.executed_node_ids
            .borrow()
            .get(&lane)
            .map_or(0, BTreeSet::len)
    }

    /// Every lane index that has a registered identity, ascending.
    pub fn registered_lanes(&self) -> Vec<u64> {
        self.identities.borrow().keys().copied().collect()
    }

    /// Record the next shared-sampler corpus position after a lane draw.
    pub fn set_corpus_cursor(&self, cursor: u64) {
        self.corpus_cursor.set(cursor);
    }

    /// The next undrawn corpus position.
    pub fn corpus_cursor(&self) -> u64 {
        self.corpus_cursor.get()
    }
}

/// The graph runtime's common directive-shape contract, shared by authored and
/// resolved phase producers. Semantic role remains owned by their existing helpers.
pub trait GraphWarmupShape {
    /// Whether the phase has the warmup semantic role.
    fn warmup_role(&self) -> bool;
    /// Whether it authors a request, session, or duration budget.
    fn has_graph_budget(&self) -> bool;
    /// Whether it requests cache-pressure or per-lane priming.
    fn has_graph_prime_directive(&self) -> bool;
}

impl GraphWarmupShape for aiperf_core::protocol::protocol_dto::PhaseCommonSpec {
    fn warmup_role(&self) -> bool {
        self.is_warmup()
    }
    fn has_graph_budget(&self) -> bool {
        self.requests.is_some() || self.sessions.is_some() || self.duration.is_some()
    }
    fn has_graph_prime_directive(&self) -> bool {
        self.agentic_cache_warmup_duration.is_some() || self.warmup_requests_per_lane.is_some()
    }
}

impl GraphWarmupShape for aiperf_core::config::model::phase::PhaseCommon {
    fn warmup_role(&self) -> bool {
        aiperf_core::config::model::phase::semantic_phase_role(
            &self.name,
            self.kind,
            self.exclude_from_results,
        ) == aiperf_core::config::model::phase::PhaseRole::Warmup
    }
    fn has_graph_budget(&self) -> bool {
        self.requests.is_some() || self.sessions.is_some() || self.duration.is_some()
    }
    fn has_graph_prime_directive(&self) -> bool {
        self.agentic_cache_warmup_duration.is_some() || self.warmup_requests_per_lane.is_some()
    }
}

/// Warmup loops whose source is worker-owned rather than credit-driven. A fully
/// unbound warmup is a directive even when its resolved t* selects a single pass.
pub fn is_graph_warmup_directive(common: &impl GraphWarmupShape) -> bool {
    common.warmup_role() && (common.has_graph_prime_directive() || !common.has_graph_budget())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unbound_warmup_deadline_is_floored_capped_and_bounded() {
        assert_eq!(unbound_warmup_deadline_sec(10.0), 10.0);
        assert_eq!(unbound_warmup_deadline_sec(100.0), 30.0);
        assert_eq!(unbound_warmup_deadline_sec(1_000.0), 250.0);
        assert_eq!(unbound_warmup_deadline_sec(10_000.0), 300.0);
    }

    #[test]
    fn ledger_tracks_the_executed_frontier_per_lane_instance() {
        let ledger = GraphLaneLedger::default();
        ledger.register_lane(
            0,
            GraphLaneIdentity {
                template_trace_id: "root".to_owned(),
                template_occurrence: 0,
                instance_id: "root::0".to_owned(),
                request_identity: None,
                t_star_us: 1.5,
            },
        );
        ledger.observe_return("root::0", "n_0");
        ledger.observe_return("unknown", "n_1");
        assert_eq!(ledger.executed_node_count(0), 1);
        assert!(ledger.executed_node_ids(0).contains("n_0"));
        assert_eq!(ledger.registered_lanes(), vec![0]);

        ledger.register_lane(
            0,
            GraphLaneIdentity {
                template_trace_id: "root".to_owned(),
                template_occurrence: 0,
                instance_id: "root::1".to_owned(),
                request_identity: None,
                t_star_us: 2.5,
            },
        );
        assert!(ledger.executed_node_ids(0).is_empty());
        assert_eq!(ledger.lane_identity(0).unwrap().instance_id, "root::1");

        ledger.set_corpus_cursor(9);
        assert_eq!(ledger.corpus_cursor(), 9);
    }
}
