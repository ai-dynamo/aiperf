// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! One canonical routing script, and this crate's own answer to it, shared by
//! every consumer that drives [`crate::routing::transitions`] from a dense
//! `0..count` worker-index range.
//!
//! # Why this lives here and not in a consumer
//!
//! Two independent adapters wrap this crate's selection policy for the local
//! (non-distributed) execution paths: `aiperf_engine::runtime`'s
//! `CentralizedRouterAdapter` (per-turn credits over the thread-per-core
//! executor) and `crate::graph`'s `TraceRouter` (whole-trace placement). Each
//! builds its own [`crate::routing::state::RouterState`], its own
//! [`crate::routing::registry::WorkerRegistry`] under its own name prefix, and its own
//! monotonic [`crate::routing::ids::Tick`] counter. Nothing forced them to agree, and
//! neither crate can depend on the other (both are consumers of this one), so
//! a shared test had no place to live: a policy change here, or a drifting
//! construction in one adapter, could silently make the same workload place
//! differently on the two paths.
//!
//! [`reference_placements`](crate::routing::parity::reference_placements) is the fixed point both adapters are pinned to.
//! It drives [`crate::routing::transitions`] directly, exactly the way both adapters
//! do -- register at `Tick(0)`, one tick consumed per route and per worker
//! loss, none per settle -- so it tracks a policy change automatically, and
//! each adapter's own test asserts its placements equal it step for step. A
//! divergence in either adapter's construction fails that adapter's test and
//! names which side moved.
//!
//! # What the script deliberately does not cover
//!
//! Every routed step is a single-turn credit: `is_final_turn = true`,
//! `has_forks = false`, `parent_correlation_id = None`. That is not a
//! simplification, it is the largest shape both adapters can actually express.
//! Whole-trace placement projects an entire trace as exactly one final,
//! fork-free credit *on purpose* (`crate::graph`'s `trace_router` module
//! documentation records why: a trace's DAG descendants are co-located
//! structurally, and a per-trace sticky root would leak for the life of the
//! run), so it has no multi-turn or DAG-child input to offer. Sticky
//! binding, rebinding, and refcounting are therefore not a shared surface and
//! are covered by [`crate::routing::transitions`]'s own tests plus
//! `CentralizedRouterAdapter`'s.
//!
//! What remains is exactly the surface both consumers really do share:
//! least-loaded selection, the full `(active_sessions,
//! virtual_sent_credits, last_sent_at)` tie-break chain, stable
//! [`crate::routing::ids::WorkerId`] order as the tie-break of last resort,
//! worker loss with an in-flight credit, and settlement after that loss.

use crate::routing::ids::{CorrelationId, CreditId, Tick};
use crate::routing::registry::WorkerRegistry;
use crate::routing::state::RouterState;
use crate::routing::transitions::{self, RouteCredit, RouteOutcome};

/// Worker count every consumer must register to replay [`canonical_script`].
///
/// Eleven, not a smaller number, because the tie-break of last resort is
/// lowest [`crate::routing::ids::WorkerId`] wins and [`WorkerId`] orders
/// lexicographically: below ten workers an unpadded decimal suffix still
/// happens to sort in index order, so a consumer that built its registry
/// without [`WorkerRegistry::with_prefix`]'s zero padding would agree with
/// this reference anyway and the parity check would pass while the two paths
/// were genuinely capable of diverging. At eleven, `"w-10" < "w-2"` and that
/// construction difference shows up as a different placement sequence — which
/// is the divergence this crate's consumers actually shipped once.
///
/// [`WorkerId`]: crate::routing::ids::WorkerId
pub const CANONICAL_WORKER_COUNT: usize = 11;

/// Distinct correlation identities the script draws from, in order.
///
/// One per `Route` step. They are distinct so no step can accidentally reuse
/// another's routing key; beyond that they do not influence selection, because
/// every routed step is a final, fork-free turn and therefore binds no sticky
/// root (see this module's documentation).
const CORRELATIONS: [&str; 15] = [
    "parity-00",
    "parity-01",
    "parity-02",
    "parity-03",
    "parity-04",
    "parity-05",
    "parity-06",
    "parity-07",
    "parity-08",
    "parity-09",
    "parity-10",
    "parity-11",
    "parity-12",
    "parity-13",
    "parity-14",
];

/// One operation in [`canonical_script`].
///
/// Deliberately expressed in terms the *caller* can execute: a consumer mints
/// its own credit identity (a `Uuid` fold in one adapter, a monotonic counter
/// in the other), so a settle names the route that produced it rather than a
/// [`CreditId`] this module chose.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ParityStep {
    /// Route one single-turn, fork-free credit under `correlation`.
    Route {
        /// The credit's `x_correlation_id`.
        correlation: &'static str,
    },
    /// Settle the credit dispatched by the `route_ordinal`-th [`Self::Route`]
    /// step, counting only `Route` steps from zero.
    ///
    /// The script settles one credit *after* its worker was removed, so a
    /// consumer must treat "already settled or worker gone" as a graceful
    /// no-op here, not an error.
    Settle {
        /// Zero-based index into the sequence of `Route` steps.
        route_ordinal: usize,
    },
    /// Remove `worker_index` from the router, reclaiming whatever it held.
    WorkerLoss {
        /// Local worker index, always inside `0..CANONICAL_WORKER_COUNT`.
        worker_index: usize,
    },
}

/// The shared script, in execution order.
///
/// A fixed sequence, so a consumer's replay is a plain loop with no policy
/// knowledge of its own.
pub fn canonical_script() -> Vec<ParityStep> {
    let mut steps = Vec::new();

    // Identity tier: one fresh credit per worker with nothing settled. Every
    // tie-break key starts equal, so selection is decided by `WorkerId` order
    // alone and this walks the whole grid -- including past the ninth worker,
    // where an unpadded naming scheme inverts that order.
    for correlation in CORRELATIONS.iter().take(CANONICAL_WORKER_COUNT) {
        steps.push(ParityStep::Route { correlation });
    }

    // Load tier: drain one worker so the next route has a strictly
    // least-loaded winner rather than a tie.
    steps.push(ParityStep::Settle { route_ordinal: 4 });
    steps.push(ParityStep::Route {
        correlation: CORRELATIONS[CANONICAL_WORKER_COUNT],
    });

    // Membership: worker 0 is removed while it still holds its credit -- an
    // anomalous loss whose reclamation must be visible to every later
    // selection -- and that credit is settled afterwards, the way each
    // consumer's own recovery path settles it.
    steps.push(ParityStep::Settle { route_ordinal: 9 });
    steps.push(ParityStep::WorkerLoss { worker_index: 0 });
    steps.push(ParityStep::Settle { route_ordinal: 0 });

    // Fairness tier: the survivors are tied on load, so `active_sessions` /
    // `virtual_sent_credits` / `last_sent_at` alone decide.
    steps.push(ParityStep::Route {
        correlation: CORRELATIONS[CANONICAL_WORKER_COUNT + 1],
    });
    steps.push(ParityStep::Route {
        correlation: CORRELATIONS[CANONICAL_WORKER_COUNT + 2],
    });

    // Back to zero load everywhere, so the final placement is decided purely
    // by accumulated fairness history.
    for route_ordinal in [1, 2, 3, 5, 6, 7, 8, 10, 11, 12, 13] {
        steps.push(ParityStep::Settle { route_ordinal });
    }
    steps.push(ParityStep::Route {
        correlation: CORRELATIONS[CANONICAL_WORKER_COUNT + 3],
    });

    steps
}

/// This crate's own placement answer to [`canonical_script`], one worker index
/// per `Route` step, for a worker set named with `worker_prefix`.
///
/// `worker_prefix` exists because the two adapters name their workers
/// differently (`"local-N"` and `"graph-N"`). The result is prefix-independent
/// -- [`WorkerRegistry::with_prefix`] zero-pads so lexicographic identity order
/// always matches numeric index order -- and this module's own tests pin that,
/// so each consumer can pass its real prefix and still be comparing like with
/// like.
#[expect(
    clippy::expect_used,
    clippy::panic,
    reason = "invariant: the canonical parity script registers distinct workers, never defers, and settles only earlier routes"
)]
pub fn reference_placements(worker_prefix: &str) -> Vec<usize> {
    let registry = WorkerRegistry::with_prefix(worker_prefix, CANONICAL_WORKER_COUNT);
    let mut state = RouterState::new();
    for worker in registry.ids() {
        // `with_prefix` generates `CANONICAL_WORKER_COUNT` distinct ids, and
        // `register_worker` fails only on a duplicate, so this cannot fire.
        state
            .register_worker(worker.clone(), Tick(0))
            .expect("with_prefix generates distinct worker identities");
    }

    let mut placements = Vec::new();
    let mut dispatched: Vec<(usize, CreditId)> = Vec::new();
    let mut tick = 0u64;

    for step in canonical_script() {
        match step {
            ParityStep::Route { correlation } => {
                let credit = CreditId(dispatched.len() as u64 + 1);
                let request = RouteCredit {
                    is_spawn: false,
                    credit,
                    x_correlation_id: CorrelationId::from(correlation),
                    parent_correlation_id: None,
                    is_final_turn: true,
                    has_forks: false,
                    no_request: false,
                };
                tick += 1;
                let outcome = transitions::route_credit(&mut state, &request, Tick(tick))
                    .expect("the script always leaves at least one dispatchable worker");
                let index = match outcome {
                    RouteOutcome::Dispatched { worker } => registry
                        .index_of(&worker)
                        .expect("route_credit returns only workers registered above"),
                    // `no_request` is false on every step, and it is the only
                    // input that defers.
                    RouteOutcome::Deferred(_) => {
                        panic!("the canonical script never authors a no_request credit")
                    }
                };
                placements.push(index);
                dispatched.push((index, credit));
            }
            ParityStep::Settle { route_ordinal } => {
                let (worker_index, credit) = dispatched
                    .get(route_ordinal)
                    .copied()
                    .expect("every Settle step names an earlier Route step");
                if let Some(worker) = registry.worker_id(worker_index) {
                    // Settling a credit whose worker is gone is a no-op here,
                    // exactly as it is in both adapters.
                    let _ = transitions::settle_credit(&mut state, worker, credit);
                }
            }
            ParityStep::WorkerLoss { worker_index } => {
                if let Some(worker) = registry.worker_id(worker_index) {
                    tick += 1;
                    transitions::worker_loss(&mut state, worker, Tick(tick));
                }
            }
        }
    }

    placements
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The script has to actually route, or every consumer's parity assertion
    /// is vacuously true.
    #[test]
    fn the_script_routes_every_step_it_claims_to() {
        let routes = canonical_script()
            .iter()
            .filter(|step| matches!(step, ParityStep::Route { .. }))
            .count();
        assert_eq!(reference_placements("local").len(), routes);
        assert!(routes >= CANONICAL_WORKER_COUNT);
    }

    /// The property that lets the two adapters compare answers at all despite
    /// naming their workers differently: selection depends on index order, and
    /// `with_prefix`'s zero padding makes identity order match it for any
    /// prefix.
    #[test]
    fn the_reference_sequence_is_independent_of_the_worker_name_prefix() {
        let local = reference_placements("local");
        let graph = reference_placements("graph");
        assert_eq!(
            local, graph,
            "a consumer's worker-name prefix must not change where its work lands"
        );
        // A prefix that sorts between the two above, to catch a padding
        // regression that happened to leave "graph" and "local" agreeing.
        assert_eq!(local, reference_placements("j"));
    }

    /// The script must exercise the whole worker grid and must not keep using
    /// a worker it removed, or it proves nothing about either tier.
    #[test]
    fn the_reference_sequence_spreads_then_abandons_the_lost_worker() {
        let placements = reference_placements("local");
        let used: std::collections::BTreeSet<usize> = placements.iter().copied().collect();
        assert_eq!(
            used,
            (0..CANONICAL_WORKER_COUNT).collect(),
            "the opening fan-out must reach every registered worker"
        );
        assert_eq!(
            placements[..CANONICAL_WORKER_COUNT],
            (0..CANONICAL_WORKER_COUNT).collect::<Vec<_>>(),
            "with every tie-break key equal, selection walks workers in index order -- \
             past nine, which is where an unpadded identity scheme inverts it"
        );

        // The script's `WorkerLoss` comes after the identity-tier fan-out
        // (ordinals `0..CANONICAL_WORKER_COUNT`) plus the one load-tier route.
        let routes_before_loss = CANONICAL_WORKER_COUNT + 1;
        assert!(
            placements[routes_before_loss..]
                .iter()
                .all(|worker| *worker != 0),
            "no placement after the worker loss may name the removed worker: {placements:?}"
        );
    }

    /// Replaying the script on a fresh state must give the same answer every
    /// time -- the reference is only a fixed point if it is deterministic.
    #[test]
    fn the_reference_sequence_is_reproducible() {
        assert_eq!(reference_placements("local"), reference_placements("local"));
    }
}
