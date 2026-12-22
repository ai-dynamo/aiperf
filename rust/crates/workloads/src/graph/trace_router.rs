// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Router-core-backed worker selection for whole-trace placement.
//!
//! [`TraceRouter`] is the graph module's thin translation layer onto
//! `crate::routing`'s Python-parity `StickyCreditRouter` transition
//! policy, mirroring what `aiperf_engine::runtime`'s `CentralizedRouterAdapter`
//! does for per-turn credits. It decides *nothing* itself: every ordering rule
//! (least-loaded bucket, then `active_sessions` / `virtual_sent_credits` /
//! `last_sent_at` tie-breaks, then stable `WorkerId` order) lives in
//! [`crate::routing::transitions`].
//!
//! # Why a whole trace is one final, fork-free credit
//!
//! The engine's thread-per-core worker pool, which reaches this router only
//! through [`crate::graph::placement::feedback::PlacementFeedback`], assigns an entire trace
//! — root node through every fork/spawn/join descendant — to one worker once,
//! at trace start, and that worker's `LocalSet` owns it for its whole
//! lifetime. Forks and spawns authored in `dag_jsonl` are lowered into nodes
//! and edges of the same [`aiperf_core::model::graph::model::GraphRecord`] (`crate::graph::lowering`),
//! not into separately-placed traces, so DAG
//! child/grandchild co-location with their root is structural here, not
//! something refcounts have to protect.
//!
//! Projected onto `aiperf-routing`'s `RouteCredit`, that makes a trace
//! exactly what Python's router calls a single-turn conversation:
//! `is_final_turn = true`, `has_forks = false`, `parent_correlation_id =
//! None`, `no_request = false`. Fed that true shape, the parity policy itself
//! concludes that no sticky entry is needed — the router is not being
//! bypassed, it is being told the truth about the work. Concretely this also
//! avoids an unbounded leak: trace identities are unique per execution
//! instance (`CyclingGraphTraceSource` appends `::instance-N`), so a sticky
//! root minted per trace would accumulate for the life of the run with
//! nothing to evict it.
//!
//! The credit's reservation still lives for the trace's whole execution, so a
//! worker's router-side load is exactly its count of in-flight traces, which
//! is what makes least-loaded selection meaningful here.

use std::cell::{Cell, RefCell};

use crate::routing::error::RouterError;
use crate::routing::ids::{CorrelationId, CreditId, Tick, WorkerId};
use crate::routing::registry::WorkerRegistry;
use crate::routing::state::RouterState;
use crate::routing::transitions::{
    self, RouteCredit, RouteOutcome, SettleOutcome, WorkerLossReport,
};

use crate::graph::errors::TraceError;
use crate::graph::placement::GraphPlacementError;
use crate::graph::placement::feedback::{
    PlacementFeedback, PlacementReservation, WorkerLossSummary,
};

/// A placed trace's router-side reservation.
///
/// Held by the placement call for the trace's whole execution and handed back
/// to [`TraceRouter::settle`] exactly once on every terminal path, so the
/// worker's load returns to its true in-flight count.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct TracePlacementTicket {
    /// Local placement worker index the trace was routed to.
    pub(crate) worker_index: usize,
    /// Router identity of the reservation this placement made.
    credit: CreditId,
}

/// Placement-owned, single-threaded router state.
///
/// Every method takes `&self` and borrows the inner [`RouterState`] for the
/// duration of one synchronous call only: the placement's `execute_trace`
/// awaits between routing and settling, and a `RefCell` borrow must never
/// span that await.
pub(crate) struct TraceRouter {
    state: RefCell<RouterState>,
    /// Placement worker index <-> stable router identity, built once: one
    /// hash lookup (no allocation, no linear scan) to translate a routing
    /// decision back into the `usize` the placement's channels are keyed by.
    workers: WorkerRegistry,
    /// Monotonic credit identity. Placement-owned rather than derived from
    /// the trace id, so two traces that share an id (an authored corpus may
    /// repeat one) can never collide into the same reservation.
    next_credit: Cell<u64>,
    /// Monotonic tick source: `aiperf-routing` never reads a clock, it
    /// takes an injected `Tick`, so placement supplies a sequence.
    tick: Cell<u64>,
}

impl TraceRouter {
    /// Register `worker_count` placement worker indices (`0..worker_count`)
    /// as dispatchable, deterministically-named router workers.
    ///
    /// The ids come from [`WorkerRegistry::with_prefix`], whose zero-padded
    /// suffix keeps lexicographic `WorkerId` order (the router's final
    /// least-loaded tie-break) in step with numeric index order at ten or
    /// more workers -- an unpadded `"graph-10"` sorts before `"graph-2"`.
    pub(crate) fn new(worker_count: usize) -> Result<Self, GraphPlacementError> {
        let mut state = RouterState::new();
        let workers = WorkerRegistry::with_prefix("graph", worker_count);
        for (index, worker) in workers.ids().enumerate() {
            state
                .register_worker(worker.clone(), Tick(0))
                .map_err(|error| {
                    GraphPlacementError(format!(
                        "failed to register graph placement worker {index} with the router: {error}"
                    ))
                })?;
        }
        Ok(Self {
            state: RefCell::new(state),
            workers,
            next_credit: Cell::new(0),
            tick: Cell::new(0),
        })
    }

    /// A pure monotonic ordinal, not elapsed time. Router-core uses ticks for
    /// ordering only (`last_sent_at` is tie-break priority 3, compared between
    /// workers and never subtracted), which is all whole-trace placement needs
    /// and is why this router reads no `Clock`. The one exception in
    /// routing is the staleness pair,
    /// [`crate::routing::state::RouterState::stale_workers`] /
    /// [`crate::routing::transitions::sweep_stale_workers`], which compares
    /// tick *differences* against a threshold: these counter ticks must never
    /// be passed to either.
    fn next_tick(&self) -> Tick {
        let value = self.tick.get() + 1;
        self.tick.set(value);
        Tick(value)
    }

    fn next_credit(&self) -> CreditId {
        let value = self.next_credit.get() + 1;
        self.next_credit.set(value);
        CreditId(value)
    }

    fn worker_id(&self, index: usize) -> Option<&WorkerId> {
        self.workers.worker_id(index)
    }

    /// Select a worker for one whole trace and reserve it as that worker's
    /// load until [`Self::settle`].
    ///
    /// `trace_id` is the trace's root correlation identity
    /// ([`aiperf_core::model::graph::model::TraceRecord::id`]). The graph model does not require
    /// it to be non-empty while `aiperf-routing` rejects an empty
    /// correlation id, so an unnamed trace routes under a synthetic,
    /// credit-derived identity rather than failing the placement. No sticky
    /// entry is created for either case (see the module
    /// docs), so the correlation is reservation bookkeeping only.
    pub(crate) fn place(&self, trace_id: &str) -> Result<TracePlacementTicket, TraceError> {
        let credit = self.next_credit();
        let correlation = if trace_id.is_empty() {
            CorrelationId::from(format!("graph-trace-{}", credit.0))
        } else {
            CorrelationId::from(trace_id)
        };
        let request = RouteCredit {
            is_spawn: false,
            credit,
            x_correlation_id: correlation,
            parent_correlation_id: None,
            is_final_turn: true,
            has_forks: false,
            no_request: false,
        };
        let at = self.next_tick();
        let outcome = transitions::route_credit(&mut self.state.borrow_mut(), &request, at)
            .map_err(route_error)?;
        match outcome {
            RouteOutcome::Dispatched { worker } => {
                let worker_index = self.workers.index_of(&worker).ok_or_else(|| {
                    TraceError::Other(format!(
                        "graph placement router selected unregistered worker {worker}"
                    ))
                })?;
                Ok(TracePlacementTicket {
                    worker_index,
                    credit,
                })
            }
            // Unreachable by construction: `no_request` is always false
            // above, and it is the only input that produces a deferred
            // outcome. Reported rather than panicked so a future change to
            // the projection above fails closed at this boundary.
            RouteOutcome::Deferred(_) => Err(TraceError::Other(
                "graph placement router deferred a trace that requested a worker".into(),
            )),
        }
    }

    /// Release a placed trace's reservation.
    ///
    /// Idempotent and safe after [`Self::worker_loss`] removed the worker
    /// (which reclaims every credit it owned in one step), so every terminal
    /// path can settle unconditionally.
    pub(crate) fn settle(&self, ticket: TracePlacementTicket) {
        let Some(worker) = self.worker_id(ticket.worker_index).cloned() else {
            return;
        };
        match transitions::settle_credit(&mut self.state.borrow_mut(), &worker, ticket.credit) {
            Ok(SettleOutcome::Settled(_) | SettleOutcome::AlreadySettled)
            | Err(RouterError::UnknownWorker(_)) => {}
            Err(error) => {
                tracing::debug!(
                    worker = %worker,
                    "graph placement router settle failure: {error}"
                );
            }
        }
    }

    /// Remove a worker that cannot accept traces, reclaiming its
    /// reservations so later placements never select it again.
    pub(crate) fn worker_loss(&self, worker_index: usize) -> Option<WorkerLossReport> {
        let worker = self.worker_id(worker_index)?.clone();
        let at = self.next_tick();
        Some(transitions::worker_loss(
            &mut self.state.borrow_mut(),
            &worker,
            at,
        ))
    }

    /// Include or exclude a worker from selection without disturbing its
    /// reservations — how an exhausted prefill-concurrency shard is kept out
    /// of least-loaded selection. A worker already removed by
    /// [`Self::worker_loss`] stays removed.
    pub(crate) fn set_dispatchable(&self, worker_index: usize, dispatchable: bool) {
        let Some(worker) = self.worker_id(worker_index).cloned() else {
            return;
        };
        match self
            .state
            .borrow_mut()
            .set_dispatchable(&worker, dispatchable)
        {
            Ok(()) | Err(RouterError::UnknownWorker(_)) => {}
            Err(error) => {
                tracing::debug!(
                    worker = %worker,
                    "graph placement router dispatchability update failed: {error}"
                );
            }
        }
    }

    /// Active trace reservations currently counted as load on a worker.
    pub(crate) fn active_trace_count(&self, worker_index: usize) -> usize {
        self.worker_id(worker_index)
            .and_then(|worker| self.state.borrow().active_credit_count(worker).ok())
            .unwrap_or(0)
    }

    /// Whether a worker is still registered with the router.
    pub(crate) fn is_registered(&self, worker_index: usize) -> bool {
        self.worker_id(worker_index)
            .is_some_and(|worker| self.state.borrow().is_registered(worker))
    }
}

/// Router-backed placement feedback. A reservation is a `place` whose
/// [`PlacementReservation`] settles on drop, so a placement future that is
/// dropped mid-flight (task abort, cancellation, an early `?`) cannot leave the
/// reservation counted forever and skew every later least-loaded decision.
impl PlacementFeedback for TraceRouter {
    fn reserve(&self, trace_id: &str) -> Result<PlacementReservation<'_>, TraceError> {
        Ok(PlacementReservation {
            router: self,
            ticket: self.place(trace_id)?,
        })
    }

    fn worker_lost(&self, worker_index: usize) -> Option<WorkerLossSummary> {
        self.worker_loss(worker_index)
            .map(|report| WorkerLossSummary {
                anomalous: report.anomalous,
                orphaned_traces: report.terminal_returns.len(),
            })
    }

    fn set_dispatchable(&self, worker_index: usize, dispatchable: bool) {
        TraceRouter::set_dispatchable(self, worker_index, dispatchable);
    }

    fn active_reservations(&self, worker_index: usize) -> usize {
        self.active_trace_count(worker_index)
    }

    fn is_registered(&self, worker_index: usize) -> bool {
        TraceRouter::is_registered(self, worker_index)
    }
}

/// Translate a routing failure, preserving the placement boundary's
/// user-visible exhausted-capacity message.
fn route_error(error: RouterError) -> TraceError {
    match error {
        RouterError::NoDispatchableWorkers => {
            TraceError::Other("graph placement has no worker with positive prefill capacity".into())
        }
        other => TraceError::Other(format!("graph placement routing failure: {other}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn placement_registers_every_worker_index() {
        let router = TraceRouter::new(3).unwrap();
        for index in 0..3 {
            assert!(router.is_registered(index));
        }
        assert!(!router.is_registered(3));
    }

    /// A trace's placement must be deterministic and reproducible: two
    /// independently-constructed routers driven through the identical
    /// interleaving of placements and settlements produce the identical
    /// worker sequence.
    ///
    /// **On `SimClock`.** This router takes no clock — its `Tick`s come from
    /// a monotonic counter, so there is no wall-clock input to virtualize
    /// away, and nothing above it varies either. Graph placement's two
    /// backends split cleanly on this axis:
    /// [`crate::graph::placement::LocalTracePlacement`] is the one that runs under a
    /// virtual [`aiperf_core::clock::SimClock`], and it builds a single
    /// backend on the coordinator's one reactor with no router and no worker
    /// choice at all; the engine's thread-per-core worker pool is the
    /// multi-worker backend that owns this router, and the local placement's
    /// documentation records why it is "fundamentally incompatible with a
    /// virtual `SimClock`" (each worker thread owns a reactor the
    /// coordinator's idle pump cannot advance). So the determinism claim
    /// worth pinning for DAG affinity is this one, not a virtual-time one.
    #[test]
    fn the_same_trace_sequence_places_identically_on_two_independent_routers() {
        fn run() -> Vec<usize> {
            let router = TraceRouter::new(4).unwrap();
            let mut in_flight: Vec<TracePlacementTicket> = Vec::new();
            let mut placements = Vec::new();
            for index in 0..24usize {
                let ticket = router.place(&format!("trace-{index}")).unwrap();
                placements.push(ticket.worker_index);
                in_flight.push(ticket);
                // Retire the oldest once three traces are open, so selection
                // sees a genuinely varying load profile instead of a
                // monotonically filling one.
                if in_flight.len() > 3 {
                    router.settle(in_flight.remove(0));
                }
            }
            for ticket in in_flight {
                router.settle(ticket);
            }
            for worker in 0..4 {
                assert_eq!(
                    router.active_trace_count(worker),
                    0,
                    "every reservation must be released"
                );
            }
            placements
        }

        let first = run();
        let second = run();
        assert_eq!(first, second, "trace placement must be reproducible");
        assert!(
            first.iter().any(|worker| *worker != 0),
            "the sequence must actually spread across workers, or it proves nothing"
        );
    }

    #[test]
    fn selection_prefers_the_worker_with_fewer_in_flight_traces() {
        let router = TraceRouter::new(2).unwrap();
        // Hold two traces open on whichever worker the first two placements
        // pick, then prove the third lands on the idle one rather than
        // continuing a blind rotation.
        let first = router.place("trace-a").unwrap();
        let second = router.place("trace-b").unwrap();
        assert_ne!(first.worker_index, second.worker_index);
        router.settle(second);

        let third = router.place("trace-c").unwrap();
        assert_eq!(
            third.worker_index, second.worker_index,
            "the drained worker is strictly less loaded and must win"
        );
        assert_eq!(router.active_trace_count(first.worker_index), 1);
        assert_eq!(router.active_trace_count(second.worker_index), 1);
    }

    #[test]
    fn tied_workers_break_on_fewest_sent_then_oldest_then_identity() {
        let router = TraceRouter::new(3).unwrap();
        // Every worker starts identical, so the first pick is the stable
        // lowest-identity winner, and each subsequent pick prefers the
        // worker that has been sent the fewest traces.
        let mut picks = Vec::new();
        for index in 0..6 {
            let ticket = router.place(&format!("trace-{index}")).unwrap();
            picks.push(ticket.worker_index);
            // Settle immediately so load stays tied at zero and the
            // tie-break keys alone decide.
            router.settle(ticket);
        }
        assert_eq!(picks, vec![0, 1, 2, 0, 1, 2]);
    }

    /// The tie-break of last resort is "lowest `WorkerId` wins", and
    /// `WorkerId` orders lexicographically, so unpadded decimal suffixes
    /// (`"graph-10" < "graph-2"`) invert it past nine workers. Every other
    /// signal is tied here -- each trace settles immediately, so load stays
    /// zero and only the fairness counters plus identity order decide.
    #[test]
    fn a_true_tie_across_eleven_workers_resolves_in_numeric_index_order() {
        const WORKERS: usize = 11;
        let router = TraceRouter::new(WORKERS).unwrap();
        let mut picks = Vec::new();
        for index in 0..WORKERS {
            let ticket = router.place(&format!("trace-{index}")).unwrap();
            picks.push(ticket.worker_index);
            router.settle(ticket);
        }
        assert_eq!(
            picks,
            (0..WORKERS).collect::<Vec<_>>(),
            "tie-break must walk workers in numeric index order, not lexicographic id order"
        );
    }

    #[test]
    fn an_unnamed_trace_routes_under_a_synthetic_correlation() {
        let router = TraceRouter::new(1).unwrap();
        let ticket = router
            .place("")
            .expect("an empty trace id must not fail placement");
        assert_eq!(ticket.worker_index, 0);
        assert_eq!(router.active_trace_count(0), 1);
    }

    #[test]
    fn repeated_trace_ids_reserve_independently() {
        let router = TraceRouter::new(1).unwrap();
        let first = router.place("duplicate").unwrap();
        let second = router
            .place("duplicate")
            .expect("a repeated trace id must not collide with a live reservation");
        assert_eq!(router.active_trace_count(0), 2);
        router.settle(first);
        assert_eq!(router.active_trace_count(0), 1);
        router.settle(second);
        assert_eq!(router.active_trace_count(0), 0);
    }

    #[test]
    fn non_dispatchable_workers_are_excluded_from_selection() {
        let router = TraceRouter::new(2).unwrap();
        router.set_dispatchable(1, false);
        for index in 0..4 {
            let ticket = router.place(&format!("trace-{index}")).unwrap();
            assert_eq!(ticket.worker_index, 0, "worker 1 is not dispatchable");
        }
        assert_eq!(router.active_trace_count(1), 0);

        router.set_dispatchable(0, false);
        let error = router.place("blocked").unwrap_err();
        assert_eq!(
            error,
            TraceError::Other(
                "graph placement has no worker with positive prefill capacity".into()
            )
        );
    }

    #[test]
    fn a_lost_worker_is_never_selected_again_and_its_traces_settle_gracefully() {
        let router = TraceRouter::new(2).unwrap();
        let lost = router.place("trace-a").unwrap();
        let report = router
            .worker_loss(lost.worker_index)
            .expect("a registered worker index reports a loss");
        assert!(report.anomalous, "losing an in-flight trace is anomalous");
        assert_eq!(report.terminal_returns.len(), 1);
        assert!(!router.is_registered(lost.worker_index));

        // The placement still settles its own ticket on the error path; the
        // router already reclaimed it, so this must be a graceful no-op.
        router.settle(lost);

        for index in 0..3 {
            let ticket = router.place(&format!("survivor-{index}")).unwrap();
            assert_ne!(ticket.worker_index, lost.worker_index);
        }
    }

    /// This router and `aiperf_engine::runtime`'s `CentralizedRouterAdapter` are two
    /// independent wrappers around the same `aiperf-routing` policy, and
    /// neither crate can depend on the other, so the shared script and its
    /// expected answer live in the crate that owns the policy
    /// ([`crate::routing::parity`]). This half pins that whole-trace
    /// placement, under its own `"graph"` worker-name prefix and its own
    /// counter-minted credit identities, reaches routing's answer step for
    /// step; the runtime crate pins the other half against the same reference.
    ///
    /// The script routes only single-turn, fork-free credits because that is
    /// the largest shape this router can express at all (see this module's
    /// documentation for why a trace IS one final, fork-free credit) — so what
    /// it proves is the surface both consumers genuinely share: least-loaded
    /// selection, the full tie-break chain, worker loss with an in-flight
    /// reservation, and settlement after that loss.
    #[test]
    fn the_shared_parity_script_places_exactly_where_routing_says_it_should() {
        use crate::routing::parity::{
            CANONICAL_WORKER_COUNT, ParityStep, canonical_script, reference_placements,
        };

        let router = TraceRouter::new(CANONICAL_WORKER_COUNT).unwrap();
        let mut placements = Vec::new();
        let mut dispatched: Vec<TracePlacementTicket> = Vec::new();

        for step in canonical_script() {
            match step {
                ParityStep::Route { correlation } => {
                    let ticket = router
                        .place(correlation)
                        .expect("the shared script always leaves a dispatchable worker");
                    placements.push(ticket.worker_index);
                    dispatched.push(ticket);
                }
                ParityStep::Settle { route_ordinal } => {
                    // Settling a ticket whose worker has been lost is a
                    // graceful no-op here, which is why settle takes the
                    // ticket by copy and returns nothing.
                    router.settle(dispatched[route_ordinal]);
                }
                ParityStep::WorkerLoss { worker_index } => {
                    router
                        .worker_loss(worker_index)
                        .expect("the script only names registered worker indices");
                }
            }
        }

        assert_eq!(
            placements,
            reference_placements("graph"),
            "whole-trace placement must place the shared script exactly as routing does"
        );
    }

    #[test]
    fn placement_fails_closed_once_every_worker_is_lost() {
        let router = TraceRouter::new(1).unwrap();
        router.worker_loss(0).unwrap();
        let error = router.place("orphan").unwrap_err();
        assert_eq!(
            error,
            TraceError::Other(
                "graph placement has no worker with positive prefill capacity".into()
            )
        );
    }
}
