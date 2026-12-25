// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The controller's single, run-scoped credit router.
//!
//! [`ControllerCreditRouter`] owns **one**
//! [`aiperf_workloads::routing::state::RouterState`] for the whole distributed run
//! and drives it with `aiperf-routing`'s Python-parity
//! `StickyCreditRouter` transition policy, with one *worker group process* as
//! one router worker. It is the process-boundary twin of
//! `aiperf_workloads::scheduling::centralized_router`, which drives the same policy across
//! one worker group's own threads; the two compose, so a conversation is
//! pinned to a worker group by this router and then to a thread inside that
//! group by the in-process adapter.
//!
//! It converts between [`super::protocol`]'s wire frames and
//! routing transitions, and it performs no I/O: every method takes or
//! returns an addressed semantic command, so placement is testable without a
//! transport. That mirrors the streaming plane's `streaming_placement`, which is
//! "distributed-shaped but transport-free" for the same reason.
//!
//! # Single-threaded by contract
//!
//! `RouterState` is synchronous `&mut self` throughout, with no interior
//! mutability of its own. This type keeps that contract: it takes `&mut self`
//! for every mutating operation, holds no lock, and is driven from the
//! controller's one loop. Placement and credit-id allocation are totally
//! ordered without synchronization. Wire sequence allocation belongs to the
//! transport submission boundary, after semantic eager splitting.
//!
//! # Session state follows placement, never precedes it
//!
//! Nothing here can tell a worker group about a conversation before the router
//! has placed it: the only command that names a conversation is
//! [`ControllerCreditCommand::Credit`], and the only way to produce one is
//! [`ControllerCreditRouter::route`], which emits exactly one frame addressed
//! to the group the router just selected. A worker group therefore has no
//! controller-supplied reason to materialize per-session state speculatively.
//!
//! # What this module deliberately does not do
//!
//! It does not carry credits over a network, and it does not decide *which*
//! conversation to issue next — it places a credit the caller has already
//! decided to issue. The Velo handlers for
//! [`HANDLER_CREDIT_COMMAND`](super::protocol::HANDLER_CREDIT_COMMAND)
//! and [`HANDLER_CREDIT_EVENT`](super::protocol::HANDLER_CREDIT_EVENT)
//! exist in [`super::velo`], and the controller-side issuer loop
//! (conversation cursor, phase pacing, concurrency admission) that drives this
//! router and takes that lane is [`super::issuer`].
//!
//! The other end — a worker-group execution mode that *executes*
//! controller-issued credits instead of running its own autonomous phase
//! loop — is built for both run shapes: scheduled ([`super::consumer`]
//! driving `aiperf_workloads::scheduling::credit_work`) and graph/DAG
//! (`aiperf_workloads::graph::credit_work`). Both take the credit lane in
//! production. A worker group's static residue partitioning in
//! [`build_worker_group_run`](crate::distributed::controller::build_worker_group_run) is
//! skipped whenever its plan is controller-owned — it applies only to the
//! autonomous dispatch modes.

#[cfg(test)]
use std::collections::BTreeMap;
use std::num::NonZeroU32;
use std::rc::Rc;

use aiperf_core::clock::Clock;
use aiperf_core::clock::UtcMonotonicAnchor;
use aiperf_workloads::routing::error::RouterError;
use aiperf_workloads::routing::events::CreditReturnKind;
use aiperf_workloads::routing::ids::{CorrelationId, CreditId, Tick, WorkerId};
use aiperf_workloads::routing::state::RouterState;
use aiperf_workloads::routing::transitions::{
    self, DeferredCreditReturn, RouteCredit, RouteOutcome, SettleOutcome, StaleSweepOutcome,
    StaleSweepPolicy, WorkerLossReport, WorkerReadyOutcome, WorkerSelection,
};

/// How long after a cancellation sweep a worker-group loss is still treated
/// as an expected consequence of that cancellation rather than an anomaly.
///
/// Matches `aiperf_workloads::timing::phase::DEFAULT_CANCEL_DRAIN_TIMEOUT_NS`, which is the
/// bounded wait a phase actually gives cancelled requests to return. Kept as
/// a local constant rather than reading the other one directly: the
/// controller's credit lane is below the phase runner, not above it, and this
/// window is a routing-facing policy value, not a `PhaseConfig` field.
/// The `const` assertion below is what actually keeps the two from drifting
/// silently -- without it, a change to the timing crate's default would
/// compile clean here and only show up as a widened window for anomaly
/// suppression at runtime.
const CANCEL_DRAIN_WINDOW_NS: u64 = 10_000_000_000;

const _: () = assert!(
    CANCEL_DRAIN_WINDOW_NS
        == aiperf_workloads::timing::phase::DEFAULT_CANCEL_DRAIN_TIMEOUT_NS as u64,
    "CANCEL_DRAIN_WINDOW_NS must track aiperf_workloads::timing::phase::DEFAULT_CANCEL_DRAIN_TIMEOUT_NS"
);

/// Sweeps this late are treated as evidence that the controller's own event
/// loop stalled, not that every worker group died at once.
///
/// Applied to the issuer's configured sweep interval.
const STALE_SWEEP_DELAY_FACTOR: u64 = 4;

use super::protocol::{
    ControllerCreditCommand, CreditDispatch, RoutedCreditCommand, ShutdownReason,
    WorkerGroupCreditEvent, WorkerGroupCreditFrame, worker_group_worker_id,
};

/// Error driving the controller's credit router.
#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
pub enum CreditRouterError {
    /// Lease attestations require the issuer's live fence and admission state.
    #[error("lease attestation requires issuer-owned validation")]
    InvalidLeaseControl,
    /// A routing transition refused the operation.
    #[error("credit router transition failed: {0}")]
    Transition(#[from] RouterError),
    /// A frame arrived from a worker group outside the controller topology.
    #[error(
        "worker group {worker_group_id} is outside the controller topology of {worker_group_count} worker groups"
    )]
    UnknownWorkerGroup {
        /// The out-of-range worker group id.
        worker_group_id: u32,
        /// Configured topology size.
        worker_group_count: u32,
    },
    /// A credit event named a router identity the controller never placed
    /// anything on.
    #[error("credit router received an event for unregistered worker group {0}")]
    Unregistered(String),
    /// A worker group's first `Connected` declared no usable local execution
    /// slots; zero is never a valid declared width.
    #[error("worker group {worker_group_id} declared a zero local width")]
    InvalidWorkerWidth {
        /// The worker group that declared zero slots.
        worker_group_id: u32,
    },
    /// A worker group redeclared a different local width after its first
    /// authenticated `Connected` froze it. The declared width is
    /// admission-grade provenance that sparse per-slot state is charged
    /// against; accepting a change would silently rewrite the admitted plan.
    #[error(
        "worker group {worker_group_id} redeclared local width {declared} after freezing {frozen}"
    )]
    ConflictingWorkerWidth {
        /// The worker group whose declaration changed.
        worker_group_id: u32,
        /// The width frozen by the first `Connected`.
        frozen: u32,
        /// The conflicting later declaration.
        declared: u32,
    },
    /// No worker group is currently eligible for this credit: either every
    /// group is undispatchable or its explicit/sticky placement owner is
    /// draining. The issuer can retry when the topology changes.
    #[error("no dispatchable worker group is available to place a credit")]
    NoDispatchableWorkerGroup,
    /// The run's [`CreditPlacementPolicy`] pinned a credit to a worker group
    /// that is no longer registered (it was retired or evicted). The pin is
    /// a placement contract, so the credit is not moved to another group.
    #[error(
        "credit with dispatch ordinal {dispatch_ordinal} is pinned to worker group \
         {worker_group_id}, which is no longer registered"
    )]
    PinnedWorkerGroupLost {
        /// The pinned worker group.
        worker_group_id: u32,
        /// The issuer ordinal of the credit that could not be placed.
        dispatch_ordinal: u64,
    },
    /// The public `AIPERF_TIMING_CANCEL_DRAIN_TIMEOUT` override was rejected;
    /// the error names the variable.
    #[error(transparent)]
    InvalidDrainTimeoutEnv(#[from] aiperf_workloads::timing::TimingEnvError),
}

/// Decides whether a credit's worker group is fixed by an authority outside
/// the router, before the router's own least-loaded sticky policy runs.
///
/// The router stays the single owner of reservation, sequencing, and sticky
/// bookkeeping; a policy only names the destination. A pinned credit is
/// never relaxed onto another worker group: a draining pin backs off like an
/// empty topology ([`CreditRouterError::NoDispatchableWorkerGroup`]) and a
/// lost pin fails closed ([`CreditRouterError::PinnedWorkerGroupLost`]).
pub trait CreditPlacementPolicy {
    /// The worker group `issue` must land on, or `None` to let the router
    /// choose. `worker_group_count` is the router's topology size.
    fn pinned_worker_group(&self, issue: &IssueCredit, worker_group_count: u32) -> Option<u32>;
}

/// The default policy: every credit is placed by the router's least-loaded
/// sticky selection.
#[derive(Clone, Copy, Debug, Default)]
pub struct RouterChoosesPlacement;

impl CreditPlacementPolicy for RouterChoosesPlacement {
    fn pinned_worker_group(&self, _issue: &IssueCredit, _worker_group_count: u32) -> Option<u32> {
        None
    }
}

/// What the caller must do with one credit the router placed.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CreditPlacement {
    /// Send this frame to the worker group it is addressed to.
    Dispatch(Box<RoutedCreditCommand>),
    /// A `no_request` credit that never reaches a worker group. Its terminal
    /// return is already synthesized; the caller must deliver it on a *later*
    /// loop iteration, never synchronously from the call that produced it —
    /// the same contract
    /// [`route_credit`](aiperf_workloads::routing::transitions::route_credit)
    /// imposes on every caller.
    Deferred(DeferredCreditReturn),
}

/// The routing-relevant identity of a credit the controller has decided to
/// issue, before it has a credit id or a placement.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct IssueCredit {
    /// Source-resolved marker; routing never derives or normalizes it.
    pub cache_bust: Option<aiperf_core::model::exchange::cache_bust::CacheBustMarker>,
    /// Routing key: session root or DAG child correlation.
    pub x_correlation_id: CorrelationId,
    /// Parent routing key for a DAG child, absent for a root turn.
    pub parent_correlation_id: Option<CorrelationId>,
    /// The controller sampler's draw index for this conversation.
    pub conversation_index: u64,
    /// Zero-based turn within that conversation.
    pub turn_index: u32,
    /// Whether this is the conversation's final turn.
    pub is_final_turn: bool,
    /// Whether this session fans out to DAG children.
    pub has_forks: bool,
    /// Dense global dispatch ordinal stamped by the controller's issuer.
    pub dispatch_ordinal: u64,
    /// Actual zero-based credit index within the configured phase, independent
    /// of prior phases and their authored budgets.
    pub phase_credit_index: u64,
    /// Whether this is a `no_request` virtual credit.
    pub no_request: bool,
    /// The agentic replay node this credit names; see
    /// [`CreditDispatch::agentic`](super::protocol::CreditDispatch::agentic).
    pub agentic:
        Option<Box<aiperf_workloads::scheduling::credit_work::agentic::AgenticTurnIdentity>>,
    /// The graph loop lane instance this credit names; see
    /// [`CreditDispatch::graph_loop`](super::protocol::CreditDispatch::graph_loop).
    pub graph_loop:
        Option<aiperf_workloads::scheduling::credit_work::graph_loop::GraphLoopInstance>,
}

/// What one inbound worker-group event meant to the router.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CreditEventOutcome {
    /// The worker group's credit lane came up and it is now registered and
    /// eligible for placement.
    Registered,
    /// A `Connected` frame arrived from a worker group whose loss has already
    /// been reported as terminal, so it was **refused** rather than restored
    /// to placement.
    ///
    /// Benign and expected on any real transport: evicting a group and then
    /// receiving a `Connected` that was already in flight is an ordinary
    /// race. Terminal credit loss or an explicit graph-setup fence makes that
    /// identity unavailable for the run. Recoverable ordinary idle removal does
    /// not take this path and may still register again.
    RegistrationRefused,
    /// The worker group entered or left the dispatchable set.
    DispatchabilityChanged {
        /// Whether it may now receive new credits.
        dispatchable: bool,
    },
    /// A liveness signal (pong, heartbeat, or first token) refreshed the
    /// worker group's last-seen tick. No credit was settled.
    Liveness,
    /// A credit reached a terminal state and its reservation was released.
    Settled {
        /// How it terminated, as reported by the worker group.
        kind: CreditReturnKind,
    },
    /// A terminal event arrived, from a still-registered worker group, for a
    /// credit with no live reservation — i.e. a duplicate return.
    ///
    /// A return for a credit reclaimed by
    /// [`ControllerCreditRouter::retire_worker_group`] does **not** land here:
    /// retirement deregisters the group, so that event is rejected with
    /// [`CreditRouterError::Unregistered`] before any settlement is attempted.
    AlreadySettled,
    /// The worker group asked for work and had none; it is now at the head of
    /// the deferral queue and should receive the next unit of work without a
    /// full re-scan.
    Deferred {
        /// Whether this deferral was newly recorded (`false` if the group was
        /// already deferred).
        recorded: bool,
    },
    /// The worker group reported the loss of one of its local execution slots.
    /// Placement is per worker *group* on this wire, so the group keeps its
    /// registration and its sticky bindings; the controller decides whether
    /// the report warrants retiring the whole group.
    LocalWorkerLost,
    /// The worker group shipped one bounded slice of its adaptive assessment
    /// window.
    ///
    /// The router deliberately does not fold it: routing state has no notion of
    /// measured latency, and an adaptive phase's controller is owned by the
    /// issuer, not by the placement policy. The router's only stake is the
    /// liveness refresh it performs alongside every other inbound event, which
    /// is why this arrives as an outcome rather than being handled here.
    AdaptiveWindow,
    /// The worker group asked for a credit-lane round-trip measurement, and this
    /// is the echo to send back.
    ///
    /// The router owns no send lane — [`ControllerCreditRouter::apply_event`] is
    /// synchronous and takes no sink — so the frame is returned as an outcome for
    /// the caller that does own one to submit. Nothing is settled and no routing
    /// state changes beyond the ordinary liveness refresh.
    TimePong {
        /// Probe sequence number, echoed verbatim.
        sequence: u64,
        /// The worker's send instant, echoed verbatim.
        sent_at_ns: i64,
    },
}

/// The controller's one router for a distributed run.
pub struct ControllerCreditRouter {
    state: RouterState,
    worker_group_count: u32,
    clock: Rc<dyn Clock>,
    /// Next credit identity. The controller owns allocation so ids stay stable
    /// across dispatch, return, and duplicate-return replays, exactly as
    /// [`CreditId`]'s own contract requires. Monotonic and never reused: every
    /// [`Self::route`] call consumes one id whether it dispatched or deferred,
    /// so a deferred `no_request` return can never share an id with a live
    /// dispatched credit.
    next_credit: u64,
    /// Which credits an outside authority has already placed.
    placement: Box<dyn CreditPlacementPolicy>,
    /// Each worker group's declared local width, frozen immutably by its first
    /// authenticated `Connected` and never cleared: eviction is not death, and
    /// a reconnecting group must keep the width it was admitted with. Indexed
    /// by worker group id; sized once by the frozen topology.
    declared_slots: Vec<Option<NonZeroU32>>,
    /// This controller's UTC pairing for its own monotonic timeline, when it has
    /// one. Present only on a real clock that calibrated an anchor; a virtual
    /// clock has no wall clock, so it stays absent and every dispatch carries
    /// `dispatched_utc_ns: None`.
    ///
    /// Read for one purpose only: projecting `dispatched_at` onto the wall clock
    /// so the receiving worker group can estimate cross-host clock skew. It
    /// never influences routing, placement, or liveness.
    utc_anchor: Option<UtcMonotonicAnchor>,
    execution_phase: u32,
    profiling: bool,
}

impl ControllerCreditRouter {
    /// A router for a topology of `worker_group_count` worker groups.
    ///
    /// No worker group is registered yet: a group becomes routable only when
    /// its [`WorkerGroupCreditEvent::Connected`] arrives, so the controller
    /// cannot place work on a process that has not reported its credit lane
    /// up.
    #[must_use]
    pub fn new(worker_group_count: u32, clock: Rc<dyn Clock>) -> Self {
        Self {
            state: RouterState::new(),
            worker_group_count,
            clock,
            next_credit: 0,
            placement: Box::new(RouterChoosesPlacement),
            declared_slots: vec![None; worker_group_count as usize],
            utc_anchor: None,
            execution_phase: 0,
            profiling: true,
        }
    }

    /// Install this controller's UTC pairing, enabling the cross-host
    /// clock-offset signal on every dispatch.
    ///
    /// Without it each dispatch carries `dispatched_utc_ns: None` and worker
    /// groups apply no correction, which is the honest state for a run whose
    /// controller cannot name a wall-clock instant.
    #[must_use]
    pub fn with_utc_anchor(mut self, anchor: Option<UtcMonotonicAnchor>) -> Self {
        self.utc_anchor = anchor;
        self
    }

    /// Bind credit attribution to the active execution program, independently
    /// of authored origin indices. Ancillary policy objects stay runtime-owned.
    pub fn set_execution_phase(&mut self, execution_phase: u32, profiling: bool) {
        self.execution_phase = execution_phase;
        self.profiling = profiling;
    }

    /// The wall-clock instant of a controller tick, when this router has an
    /// anchor for it.
    fn utc_ns_at(&self, at: Tick) -> Option<i64> {
        let anchor = self.utc_anchor?;
        i64::try_from(at.0)
            .ok()
            .and_then(|monotonic_ns| anchor.utc_ns_at(monotonic_ns).ok())
    }

    /// Install the run's placement policy (default [`RouterChoosesPlacement`]).
    #[must_use]
    pub fn with_placement(mut self, placement: Box<dyn CreditPlacementPolicy>) -> Self {
        self.placement = placement;
        self
    }

    /// The current controller tick, taken from the injected [`Clock`] so a
    /// simulated clock produces the same routing decisions as a real one.
    fn now(&self) -> Tick {
        Tick(self.clock.now_ns().max(0) as u64)
    }

    pub(crate) fn clock(&self) -> Rc<dyn Clock> {
        self.clock.clone()
    }

    fn check_topology(&self, worker_group_id: u32) -> Result<(), CreditRouterError> {
        if worker_group_id >= self.worker_group_count {
            return Err(CreditRouterError::UnknownWorkerGroup {
                worker_group_id,
                worker_group_count: self.worker_group_count,
            });
        }
        Ok(())
    }

    /// Parse a router identity this module minted back into its group id.
    ///
    /// `pub(crate)` rather than private: this is the one place the
    /// `worker-group-{id}` identity format is owned, and
    /// [`super::issuer`]'s liveness sweep needs the same parse to
    /// report which group id it evicted -- duplicating the format there
    /// would silently drift if this one ever changed.
    pub(crate) fn worker_group_of(worker: &WorkerId) -> Option<u32> {
        worker
            .as_str()
            .strip_prefix("worker-group-")
            .and_then(|rest| rest.parse().ok())
    }

    /// The controller topology this router was built for.
    #[must_use]
    pub fn worker_group_count(&self) -> u32 {
        self.worker_group_count
    }

    /// The local width this worker group declared on its first authenticated
    /// `Connected`, if it has registered. Immutable for the run's lifetime.
    #[must_use]
    pub fn declared_slots(&self, worker_group_id: u32) -> Option<NonZeroU32> {
        self.declared_slots
            .get(worker_group_id as usize)
            .copied()
            .flatten()
    }

    /// Ids of the expected worker groups that are not registered (never
    /// reported their credit lane up, or were retired or evicted since), in
    /// ascending order.
    #[must_use]
    pub fn unregistered_worker_group_ids(&self) -> Vec<u32> {
        (0..self.worker_group_count)
            .filter(|group| !self.is_registered(*group))
            .collect()
    }

    /// How many worker groups have reported their credit lanes up and have not
    /// been retired or evicted since.
    ///
    /// An issuer uses this to fail closed rather than spin: with no registered
    /// group left, every later [`Self::route`] returns
    /// [`CreditRouterError::NoDispatchableWorkerGroup`] forever, and nothing
    /// inbound can change that because there is no group left to send anything.
    #[must_use]
    pub fn registered_worker_groups(&self) -> u32 {
        (0..self.worker_group_count)
            .filter(|group| self.is_registered(*group))
            .count() as u32
    }

    /// Refresh every currently-registered worker group's liveness tick to
    /// now, without requiring an actual liveness event from any of them.
    ///
    /// Exists for exactly one caller:
    /// [`ControllerCreditIssuer::await_worker_groups`](super::issuer::ControllerCreditIssuer::await_worker_groups)
    /// calls this the moment every expected group has registered, so the
    /// liveness clock a later [`Self::sweep_stale_worker_groups`] sweep reads
    /// starts from "the moment issuance became possible" rather than from
    /// each group's own `Connected` time. Without this, a group that
    /// registers early and then legitimately waits for its siblings to
    /// finish registering accrues staleness before it has ever been given
    /// work -- in a topology with real registration skew (staggered image
    /// pulls, tokenizer downloads, node scale-up), the earliest-registered
    /// group could already be most of the way to eviction before the first
    /// credit is even issued.
    pub fn refresh_all_liveness(&mut self) {
        let at = self.now();
        for worker_group_id in 0..self.worker_group_count {
            if self.is_registered(worker_group_id) {
                let worker = worker_group_worker_id(worker_group_id);
                // Registered implies present in the state; a failure here
                // would be a construction bug, not a runtime condition worth
                // propagating to this method's infallible callers.
                let _ = self.state.record_heartbeat(&worker, at);
            }
        }
    }

    /// Whether a worker group is registered with the router.
    #[must_use]
    pub fn is_registered(&self, worker_group_id: u32) -> bool {
        self.state
            .is_registered(&worker_group_worker_id(worker_group_id))
    }

    /// Whether a worker group is currently eligible for placement.
    #[must_use]
    pub fn is_dispatchable(&self, worker_group_id: u32) -> bool {
        self.state
            .is_dispatchable(&worker_group_worker_id(worker_group_id))
    }

    /// Active credits currently placed on a worker group.
    pub fn active_credits(&self, worker_group_id: u32) -> Result<usize, CreditRouterError> {
        Ok(self
            .state
            .active_credit_count(&worker_group_worker_id(worker_group_id))?)
    }

    /// Sticky sessions currently holding placement affinity on a worker group.
    pub fn active_sessions(&self, worker_group_id: u32) -> Result<u32, CreditRouterError> {
        Ok(self
            .state
            .active_sessions(&worker_group_worker_id(worker_group_id))?)
    }

    /// The worker group a session is currently pinned to, if any.
    #[must_use]
    pub fn placement_of(&self, correlation_id: &CorrelationId) -> Option<u32> {
        self.state
            .sticky_root_worker(correlation_id)
            .and_then(Self::worker_group_of)
    }

    /// Place one credit through the Python-parity transition policy and frame
    /// the resulting command.
    pub fn route(&mut self, issue: &IssueCredit) -> Result<CreditPlacement, CreditRouterError> {
        let at = self.now();
        let credit = CreditId(self.next_credit);
        let routed = RouteCredit {
            is_spawn: false,
            credit,
            x_correlation_id: issue.x_correlation_id.clone(),
            parent_correlation_id: issue.parent_correlation_id.clone(),
            is_final_turn: issue.is_final_turn,
            has_forks: issue.has_forks,
            no_request: issue.no_request,
        };
        let pinned = self
            .placement
            .pinned_worker_group(issue, self.worker_group_count);
        if let Some(worker_group_id) = pinned {
            self.check_topology(worker_group_id)?;
        }
        let pinned_worker = pinned.map(worker_group_worker_id);
        let selection = pinned_worker
            .as_ref()
            .map_or(WorkerSelection::LeastLoaded, WorkerSelection::Pinned);
        let outcome = match transitions::route_credit_with(&mut self.state, &routed, selection, at)
        {
            Ok(outcome) => outcome,
            // Distinguish "this credit has no eligible candidate right now"
            // from a caller error, so the issuer can back off instead of
            // failing the run. A draining explicit or sticky pin is the same
            // condition for its one credit.
            Err(
                RouterError::NoDispatchableWorkers | RouterError::PinnedWorkerUndispatchable(_),
            ) => {
                return Err(CreditRouterError::NoDispatchableWorkerGroup);
            }
            #[expect(
                clippy::expect_used,
                reason = "invariant: a pinned worker is derived from a pinned group"
            )]
            Err(RouterError::UnknownWorker(worker)) if pinned_worker.as_ref() == Some(&worker) => {
                return Err(CreditRouterError::PinnedWorkerGroupLost {
                    worker_group_id: pinned.expect("a pinned worker implies a pinned group"),
                    dispatch_ordinal: issue.dispatch_ordinal,
                });
            }
            Err(error) => return Err(error.into()),
        };
        // Every routed credit consumes its id, dispatched or deferred. A
        // `no_request` credit reserves no load, but its synthesized terminal
        // return still travels — [`ControllerCreditDispatcher::issue`] queues
        // it for delivery on a later loop iteration — so an id handed to a
        // deferred return is live for as long as that return is undelivered.
        // Reusing it for the next real credit would alias two distinct
        // in-flight credits under one [`CreditId`], breaking the stability
        // that id's own contract promises across dispatch, return, and
        // duplicate-return replays. Density is not worth that.
        self.next_credit += 1;
        match outcome {
            RouteOutcome::Dispatched { worker } => {
                let worker_group_id = Self::worker_group_of(&worker)
                    .ok_or_else(|| CreditRouterError::Unregistered(worker.to_string()))?;
                let command = ControllerCreditCommand::Credit(Box::new(CreditDispatch {
                    execution_phase: issue
                        .agentic
                        .as_ref()
                        .map_or(self.execution_phase, |node| node.phase_index),
                    profiling: self.profiling,
                    cache_bust: issue.cache_bust.clone(),
                    credit,
                    // `routed` is not read again on this path, so its own copies
                    // of the correlation ids are consumed here rather than
                    // cloned a second time.
                    x_correlation_id: routed.x_correlation_id,
                    parent_correlation_id: routed.parent_correlation_id,
                    conversation_index: issue.conversation_index,
                    turn_index: issue.turn_index,
                    is_final_turn: issue.is_final_turn,
                    has_forks: issue.has_forks,
                    dispatch_ordinal: issue.dispatch_ordinal,
                    phase_credit_index: issue.phase_credit_index,
                    dispatched_at: at,
                    dispatched_utc_ns: self.utc_ns_at(at),
                    agentic: issue.agentic.clone(),
                    graph_loop: issue.graph_loop,
                }));
                Ok(CreditPlacement::Dispatch(Box::new(
                    RoutedCreditCommand::new(worker_group_id, command),
                )))
            }
            RouteOutcome::Deferred(deferred) => Ok(CreditPlacement::Deferred(deferred)),
        }
    }

    /// Apply one inbound, already-validated worker-group frame.
    ///
    /// The caller is expected to have decoded the frame with
    /// [`decode_worker_group_frame`](super::protocol::decode_worker_group_frame),
    /// which proves the embedded router identity belongs to the sending group;
    /// this method re-checks the topology bound but trusts that binding.
    pub fn apply_event(
        &mut self,
        frame: &WorkerGroupCreditFrame,
    ) -> Result<CreditEventOutcome, CreditRouterError> {
        self.check_topology(frame.worker_group_id)?;
        let at = self.now();
        match &frame.event {
            WorkerGroupCreditEvent::RevokeAttestation { .. } => {
                Err(CreditRouterError::InvalidLeaseControl)
            }
            WorkerGroupCreditEvent::Connected {
                worker,
                worker_slots,
                ..
            } => {
                // The declared width is admission-grade provenance: the first
                // authenticated `Connected` freezes it for the whole run, and a
                // later conflicting declaration is refused as an integrity
                // fault rather than silently rewriting sparse per-slot state.
                let declared = NonZeroU32::new(*worker_slots).ok_or(
                    CreditRouterError::InvalidWorkerWidth {
                        worker_group_id: frame.worker_group_id,
                    },
                )?;
                if let Some(frozen) = &self.declared_slots[frame.worker_group_id as usize]
                    && *frozen != declared
                {
                    return Err(CreditRouterError::ConflictingWorkerWidth {
                        worker_group_id: frame.worker_group_id,
                        frozen: frozen.get(),
                        declared: declared.get(),
                    });
                }
                match transitions::worker_ready(&mut self.state, worker.clone(), at)? {
                    WorkerReadyOutcome::Registered | WorkerReadyOutcome::AlreadyRegistered => {
                        self.declared_slots[frame.worker_group_id as usize] = Some(declared);
                        Ok(CreditEventOutcome::Registered)
                    }
                    WorkerReadyOutcome::RefusedTerminallyLost => {
                        tracing::warn!(
                            component = "distributed_credit",
                            worker_group_id = frame.worker_group_id,
                            %worker,
                            "refusing a credit-lane announcement from a worker group whose \
                             loss was already reported as terminal; its credit obligations \
                             cannot be resumed under its terminal reconnection fence"
                        );
                        Ok(CreditEventOutcome::RegistrationRefused)
                    }
                }
            }
            WorkerGroupCreditEvent::Dispatchable {
                worker,
                dispatchable,
                ..
            } => {
                self.require_registered(worker)?;
                self.state.set_dispatchable(worker, *dispatchable)?;
                // Idle groups repeat readiness on their free-running heartbeat
                // timer; liveness must not require a credit identity.
                self.state.record_heartbeat(worker, at)?;
                Ok(CreditEventOutcome::DispatchabilityChanged {
                    dispatchable: *dispatchable,
                })
            }
            WorkerGroupCreditEvent::Pong { worker, .. }
            | WorkerGroupCreditEvent::GraphWarmupCompleted { worker, .. }
            | WorkerGroupCreditEvent::GraphPhaseReady { worker, .. }
            | WorkerGroupCreditEvent::GraphPrefillApplied { worker, .. }
            | WorkerGroupCreditEvent::GraphLoopSlicePassed { worker, .. }
            | WorkerGroupCreditEvent::GraphWindowFlushed { worker, .. } => {
                self.require_registered(worker)?;
                self.state.record_heartbeat(worker, at)?;
                Ok(CreditEventOutcome::Liveness)
            }
            // A round-trip probe is a liveness signal too, and the only event
            // whose answer is a frame rather than a state change. Echoing it
            // verbatim is what makes the measurement immune to cross-host skew:
            // the controller contributes no clock of its own.
            WorkerGroupCreditEvent::TimePing {
                worker,
                sequence,
                sent_at_ns,
            } => {
                self.require_registered(worker)?;
                self.state.record_heartbeat(worker, at)?;
                Ok(CreditEventOutcome::TimePong {
                    sequence: *sequence,
                    sent_at_ns: *sent_at_ns,
                })
            }
            // The issuer turns a refusal into the run's failure before the
            // router sees it; here it is only liveness from a registered group.
            WorkerGroupCreditEvent::NodeRefused { worker, .. } => {
                self.require_registered(worker)?;
                self.state.record_heartbeat(worker, at)?;
                Ok(CreditEventOutcome::Liveness)
            }
            WorkerGroupCreditEvent::Heartbeat(event)
            | WorkerGroupCreditEvent::FirstToken(event) => {
                self.require_registered(&event.worker)?;
                self.state.record_heartbeat(&event.worker, at)?;
                Ok(CreditEventOutcome::Liveness)
            }
            WorkerGroupCreditEvent::Return(event) => {
                self.require_registered(&event.worker)?;
                // A liveness signal too: a group that returns a credit is
                // demonstrably alive, so a busy group serving one long request
                // is not evicted for silence.
                self.state.record_heartbeat(&event.worker, at)?;
                match transitions::settle_credit(&mut self.state, &event.worker, event.credit)? {
                    SettleOutcome::Settled(reservation) => {
                        if (event.kind == CreditReturnKind::Normal
                            && event.end_conversation_on_truncation)
                            || aiperf_workloads::routing::events::is_refusal_before_issue(
                                event.kind,
                                event.completion_error,
                            )
                        {
                            // The final turn will never route, so release the
                            // sticky root and its active-session placement charge
                            // just as any other early session retirement does.
                            // The issuer still records a truncated turn Normal and
                            // a refused credit Failed. A refused final credit has
                            // nothing bound left, so this releases nothing.
                            self.release_session(&reservation.correlation_id)?;
                        }
                        Ok(CreditEventOutcome::Settled { kind: event.kind })
                    }
                    SettleOutcome::AlreadySettled => Ok(CreditEventOutcome::AlreadySettled),
                }
            }
            WorkerGroupCreditEvent::NoRequest(hint) => {
                let worker = &hint.event.worker;
                self.require_registered(worker)?;
                let recorded = self.state.defer_no_request(worker.clone())?;
                Ok(CreditEventOutcome::Deferred { recorded })
            }
            WorkerGroupCreditEvent::WorkerLost(event) => {
                self.require_registered(&event.worker)?;
                Ok(CreditEventOutcome::LocalWorkerLost)
            }
            WorkerGroupCreditEvent::AdaptiveWindow(report) => {
                self.require_registered(&report.worker)?;
                // A group that reports a window is demonstrably alive, exactly
                // as one that returns a credit is. Without this, a phase whose
                // whole traffic is one very long request would prove liveness
                // through its adaptive reports and still be evicted.
                self.state.record_heartbeat(&report.worker, at)?;
                Ok(CreditEventOutcome::AdaptiveWindow)
            }
        }
    }

    fn require_registered(&self, worker: &WorkerId) -> Result<(), CreditRouterError> {
        if self.state.is_registered(worker) {
            Ok(())
        } else {
            Err(CreditRouterError::Unregistered(worker.to_string()))
        }
    }

    /// Refuse every later credit-lane announcement from one evicted group.
    /// Graph directives have no mid-phase replay, so a graph issuer cannot
    /// restore a member whose prerequisite setup it may never receive.
    pub(crate) fn fence_worker_group_reconnection(
        &mut self,
        worker_group_id: u32,
    ) -> Result<(), CreditRouterError> {
        self.check_topology(worker_group_id)?;
        let worker = worker_group_worker_id(worker_group_id);
        debug_assert!(
            !self.state.is_registered(&worker),
            "reconnection fencing follows eviction, not an active registration"
        );
        self.state.mark_terminally_lost(worker);
        Ok(())
    }

    /// Retire one worker group, reclaiming every credit and sticky binding it
    /// owned, and frame the shutdown command to send it.
    ///
    /// The returned [`WorkerLossReport`] lists a terminal
    /// [`CreditReturnKind::WorkerLoss`] for every credit the group still held.
    /// It is the **authoritative** record of those terminals: retirement
    /// deregisters the group, so a later [`Self::apply_event`] carrying one of
    /// those returns is rejected with
    /// [`CreditRouterError::Unregistered`] — it does **not** report
    /// [`CreditEventOutcome::AlreadySettled`], and it does not reach
    /// `settle_credit` at all. That rejection is the mechanism that makes the
    /// report authoritative: it is structurally impossible for a late,
    /// in-flight return to produce a second terminal for a credit this report
    /// already terminated.
    ///
    /// **A caller draining the inbound event lane must therefore expect
    /// [`CreditRouterError::Unregistered`] as a normal, benign outcome of an
    /// ordinary race** (retire, then a return that was already in flight
    /// arrives) — not as a run-failing error. It should be logged and
    /// discarded, since the credit's terminal was already reported here.
    pub fn retire_worker_group(
        &mut self,
        worker_group_id: u32,
        reason: ShutdownReason,
    ) -> Result<(WorkerLossReport, RoutedCreditCommand), CreditRouterError> {
        self.check_topology(worker_group_id)?;
        let at = self.now();
        let worker = worker_group_worker_id(worker_group_id);
        let report = transitions::worker_loss(&mut self.state, &worker, at);
        Ok((
            report,
            RoutedCreditCommand::new(
                worker_group_id,
                ControllerCreditCommand::Shutdown { reason },
            ),
        ))
    }

    /// Reclaim every credit and sticky binding the fenced-out incarnation of a
    /// worker group held, WITHOUT retiring the group's routing identity: its
    /// admitted successor re-registers that identity when its own credit lane
    /// announces.
    ///
    /// This is the credit-routing half of the re-admission recovery contract: admission fences the
    /// displaced
    /// incarnation's transport instance permanently at `prepare_replacement`,
    /// so every credit the predecessor still holds is uncompletable from that
    /// instant — its frames no longer pass instance attribution. The
    /// controller learns of the replacement only because admission publishes
    /// it; the successor's own `Connected` cannot carry that fact, because
    /// the routing identity is deliberately unchanged across incarnations and
    /// a duplicate announcement is an ordinary idempotent event.
    ///
    /// The returned [`WorkerLossReport`] is authoritative exactly as
    /// [`Self::retire_worker_group`]'s is: the group is deregistered until the
    /// successor announces, so a late return from the fenced incarnation is
    /// rejected with [`CreditRouterError::Unregistered`] and discarded by the
    /// issuer's benign-race arm rather than double-settling. No shutdown
    /// command is framed — the fenced process is already dead to the run, and
    /// the successor announces itself. A group with no live registration
    /// reclaims nothing (an empty, non-anomalous report).
    pub fn replace_worker_group_incarnation(
        &mut self,
        worker_group_id: u32,
    ) -> Result<WorkerLossReport, CreditRouterError> {
        self.check_topology(worker_group_id)?;
        let at = self.now();
        let worker = worker_group_worker_id(worker_group_id);
        let report = transitions::worker_incarnation_replaced(&mut self.state, &worker, at);
        Ok(report)
    }

    /// Run one periodic liveness sweep, evicting worker groups confirmed
    /// silent for longer than `threshold_ns` through the same path as an
    /// explicit retirement.
    ///
    /// `sweep_interval_ns` is the caller's own sweep cadence, used only by
    /// the delayed-sweep guard: a sweep arriving more than
    /// `STALE_SWEEP_DELAY_FACTOR` intervals late is evidence that the
    /// *controller's* loop stalled, not that the whole topology died, and is
    /// forgiven. A group must also be observed stale on two consecutive
    /// sweeps before it is evicted, and no sweep evicts anything once the run
    /// is tearing down. See
    /// [`sweep_stale_workers`](aiperf_workloads::routing::transitions::sweep_stale_workers)
    /// for what each guard is protecting against.
    pub fn sweep_stale_worker_groups(
        &mut self,
        threshold_ns: u64,
        sweep_interval_ns: u64,
    ) -> StaleSweepOutcome {
        let now = self.now();
        let policy =
            StaleSweepPolicy::periodic(threshold_ns, sweep_interval_ns, STALE_SWEEP_DELAY_FACTOR);
        transitions::sweep_stale_workers(&mut self.state, now, &policy)
    }

    /// Close the cancellation drain window at the start of a phase, so a
    /// previous phase's cancellation escalation cannot suppress this phase's
    /// anomaly reporting.
    ///
    /// Python's `begin_phase`. This carries no
    /// other per-phase state — like Python's, the router holds none — and is
    /// safe to call while a previous phase is still draining, because
    /// suppression is time-bounded rather than per-phase.
    pub fn begin_phase(&mut self) {
        self.state.begin_phase();
    }

    /// Release a session's sticky root and active-session charge when its
    /// remaining turns will never route, as a phase that stops mid-conversation
    /// leaves behind. Releases nothing for a session that is not bound.
    pub fn release_session(&mut self, root: &CorrelationId) -> Result<(), CreditRouterError> {
        transitions::close_session(&mut self.state, root)?;
        Ok(())
    }

    /// Mark that the run has issued and retired every credit it intends to.
    ///
    /// Python's `mark_credits_complete`, called
    /// by the orchestrator at normal completion. After this, retiring a
    /// worker group that still holds sticky bindings — which a
    /// request-bounded phase legitimately leaves behind when it stops
    /// mid-conversation — is reported as the clean shutdown it is rather than
    /// as a loss, and the liveness sweep stops evicting groups that are
    /// simply on their way out.
    pub fn mark_credits_complete(&mut self) {
        self.state.mark_credits_complete();
    }

    /// Frame a cancel for exactly one active credit, or `None` when it has
    /// already settled. Unlike [`Self::cancel_all`] this does not mark the run
    /// cancelled.
    pub fn cancel_credit(
        &mut self,
        credit: CreditId,
    ) -> Result<Option<RoutedCreditCommand>, CreditRouterError> {
        let at = self.now();
        let Some(worker) = transitions::cancel_credit(&mut self.state, credit) else {
            return Ok(None);
        };
        let worker_group_id = Self::worker_group_of(&worker)
            .ok_or_else(|| CreditRouterError::Unregistered(worker.to_string()))?;
        Ok(Some(RoutedCreditCommand::new(
            worker_group_id,
            ControllerCreditCommand::Cancel {
                credits: vec![credit],
                at,
            },
        )))
    }

    /// Mark the run cancelled and frame one cancel command per worker group
    /// that still holds credits.
    ///
    /// Opens a bounded `CANCEL_DRAIN_WINDOW_NS` drain window rather than
    /// latching cancellation for the run: see
    /// [`request_cancellation`](aiperf_workloads::routing::state::RouterState::request_cancellation)
    /// for the failure mode a latch produces under seamless phase overlap.
    /// The window is `CANCEL_DRAIN_WINDOW_NS` unless the oracle's public
    /// `AIPERF_TIMING_CANCEL_DRAIN_TIMEOUT` override resolves to a different
    /// one (an override may widen or shorten the window).
    ///
    /// Groups and credit ids are both in deterministic order, so the same run
    /// produces the same cancellation sweep every time.
    pub fn cancel_all(&mut self) -> Result<Vec<RoutedCreditCommand>, CreditRouterError> {
        let at = self.now();
        let window = aiperf_workloads::timing::phase::cancel_drain_timeout_override_ns()?
            .map_or(CANCEL_DRAIN_WINDOW_NS, |ns| ns as u64);
        let snapshot = transitions::cancel_all_credits(&mut self.state, at, window);
        let mut frames = Vec::with_capacity(snapshot.len());
        for (worker, credits) in snapshot {
            let worker_group_id = Self::worker_group_of(&worker)
                .ok_or_else(|| CreditRouterError::Unregistered(worker.to_string()))?;
            frames.push(RoutedCreditCommand::new(
                worker_group_id,
                ControllerCreditCommand::Cancel { credits, at },
            ));
        }
        Ok(frames)
    }

    /// Read-only silence candidates. This observes neither death nor settlement;
    /// a lease owner must apply sweep-delay forgiveness and repeated observation
    /// before failing with unresolved authority. Ordinary eviction is separate.
    pub fn stale_worker_group_candidates(&self, timeout_ns: u64) -> Vec<u32> {
        self.state
            .stale_workers(self.now(), timeout_ns)
            .iter()
            .filter_map(Self::worker_group_of)
            .collect()
    }

    /// Frame a reserved liveness probe with its actual observed clock tick.
    pub fn ping(
        &self,
        worker_group_id: u32,
        at: Tick,
    ) -> Result<RoutedCreditCommand, CreditRouterError> {
        self.check_topology(worker_group_id)?;
        Ok(RoutedCreditCommand::new(
            worker_group_id,
            ControllerCreditCommand::Ping { at },
        ))
    }

    /// Frame the echo of one worker group's round-trip probe.
    ///
    /// Carries no router state and settles nothing; both fields are echoed
    /// verbatim from the [`WorkerGroupCreditEvent::TimePing`] that produced this
    /// outcome, so the worker measures the round trip entirely against its own
    /// clock.
    pub fn time_pong(
        &self,
        worker_group_id: u32,
        sequence: u64,
        sent_at_ns: i64,
    ) -> Result<RoutedCreditCommand, CreditRouterError> {
        self.check_topology(worker_group_id)?;
        Ok(RoutedCreditCommand::new(
            worker_group_id,
            ControllerCreditCommand::TimePong {
                sequence,
                sent_at_ns,
            },
        ))
    }

    /// Frame a phase boundary for one worker group.
    ///
    /// Carries no router state change: a phase boundary ends a worker group's
    /// *workload*, not its registration, its sticky bindings, or its
    /// dispatchability. The group reports itself dispatchable again when the
    /// next phase's workload starts, and the issuer simply waits for that
    /// (an unplaceable credit is returned to the cursor, not burned).
    pub fn phase_complete(
        &mut self,
        worker_group_id: u32,
        phase: u32,
    ) -> Result<RoutedCreditCommand, CreditRouterError> {
        self.check_topology(worker_group_id)?;
        Ok(RoutedCreditCommand::new(
            worker_group_id,
            ControllerCreditCommand::PhaseComplete { phase },
        ))
    }

    /// Frame the adaptive sustain cutoff for one worker group.
    ///
    /// Carries no router state and settles nothing. The submission transport
    /// splits and sequences it on the same per-destination stream as credits.
    pub fn adaptive_sustain(
        &mut self,
        worker_group_id: u32,
        phase: u32,
    ) -> Result<RoutedCreditCommand, CreditRouterError> {
        self.check_topology(worker_group_id)?;
        Ok(RoutedCreditCommand::new(
            worker_group_id,
            ControllerCreditCommand::AdaptiveSustain { phase },
        ))
    }

    /// Frame a graph warmup start without changing any credit accounting.
    pub fn graph_phase_start(
        &mut self,
        worker_group_id: u32,
        phase: u32,
    ) -> Result<RoutedCreditCommand, CreditRouterError> {
        self.check_topology(worker_group_id)?;
        Ok(RoutedCreditCommand::new(
            worker_group_id,
            ControllerCreditCommand::BeginGraphPhase { phase },
        ))
    }

    /// Frame a final graph-window flush on the phase's existing control lane.
    pub fn graph_window_flush(
        &mut self,
        worker_group_id: u32,
        phase: u32,
    ) -> Result<RoutedCreditCommand, CreditRouterError> {
        self.check_topology(worker_group_id)?;
        Ok(RoutedCreditCommand::new(
            worker_group_id,
            ControllerCreditCommand::FlushGraphWindow { phase },
        ))
    }

    /// Frame the graph loop finish of `phase` for one worker group.
    pub fn graph_loop_finish(
        &mut self,
        worker_group_id: u32,
        phase: u32,
    ) -> Result<RoutedCreditCommand, CreditRouterError> {
        self.check_topology(worker_group_id)?;
        Ok(RoutedCreditCommand::new(
            worker_group_id,
            ControllerCreditCommand::FinishGraphLoop { phase },
        ))
    }

    /// Frame a worker-local graph-node slot target, never a trace-credit cap.
    pub fn graph_prefill_target(
        &mut self,
        worker_group_id: u32,
        phase: u32,
        generation: u64,
        limit: u32,
    ) -> Result<RoutedCreditCommand, CreditRouterError> {
        self.check_topology(worker_group_id)?;
        Ok(RoutedCreditCommand::new(
            worker_group_id,
            ControllerCreditCommand::GraphPrefillTarget {
                phase,
                generation,
                limit,
            },
        ))
    }

    /// Take the worker group at the head of the `no_request` deferral queue,
    /// if any, so the next unit of work can go to it without a re-scan.
    pub fn take_deferred_worker_group(&mut self) -> Option<u32> {
        self.state
            .take_deferred()
            .and_then(|worker| Self::worker_group_of(&worker))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_workloads::routing::events::{CreditHeartbeatEvent, CreditReturnEvent};

    /// A controllable clock so tick-sensitive behavior (staleness eviction)
    /// is deterministic instead of racing a real monotonic source.
    struct StepClock {
        now_ns: std::cell::Cell<i64>,
    }

    impl StepClock {
        fn new() -> Rc<Self> {
            Rc::new(Self {
                now_ns: std::cell::Cell::new(1),
            })
        }
    }

    impl Clock for StepClock {
        fn now_ns(&self) -> i64 {
            self.now_ns.get()
        }

        fn sleep(
            self: Rc<Self>,
            _duration_ns: i64,
        ) -> std::pin::Pin<Box<dyn std::future::Future<Output = ()>>> {
            Box::pin(async {})
        }

        fn drive(
            self: std::rc::Rc<Self>,
            body: std::pin::Pin<Box<dyn std::future::Future<Output = ()> + '_>>,
        ) -> aiperf_core::clock::RunOutcome {
            aiperf_core::clock::drive_local(body)
        }
    }

    fn router(groups: u32) -> (ControllerCreditRouter, Rc<StepClock>) {
        let clock = StepClock::new();
        let router = ControllerCreditRouter::new(groups, clock.clone());
        (router, clock)
    }

    fn connect(router: &mut ControllerCreditRouter, worker_group_id: u32) {
        let frame = WorkerGroupCreditFrame::new(
            worker_group_id,
            0,
            WorkerGroupCreditEvent::Connected {
                worker: worker_group_worker_id(worker_group_id),
                worker_slots: 4,
                at: Tick(0),
            },
        );
        frame.validate().expect("frame is self-consistent");
        assert_eq!(
            router.apply_event(&frame).expect("registers"),
            CreditEventOutcome::Registered
        );
    }

    #[test]
    fn reconnection_fence_refuses_an_evicted_groups_next_announcement() {
        let (mut router, _) = router(1);
        connect(&mut router, 0);
        router
            .retire_worker_group(0, ShutdownReason::ControllerFailure)
            .unwrap();
        router.fence_worker_group_reconnection(0).unwrap();
        let frame = WorkerGroupCreditFrame::new(
            0,
            1,
            WorkerGroupCreditEvent::Connected {
                worker: worker_group_worker_id(0),
                worker_slots: 4,
                at: Tick(1),
            },
        );
        frame.validate().expect("frame is self-consistent");
        assert_eq!(
            router.apply_event(&frame).expect("refusal is an outcome"),
            CreditEventOutcome::RegistrationRefused
        );
        assert!(!router.is_registered(0));
    }

    fn set_dispatchability(
        router: &mut ControllerCreditRouter,
        worker_group_id: u32,
        sequence: u64,
        dispatchable: bool,
    ) {
        let frame = WorkerGroupCreditFrame::new(
            worker_group_id,
            sequence,
            WorkerGroupCreditEvent::Dispatchable {
                worker: worker_group_worker_id(worker_group_id),
                dispatchable,
                at: Tick(0),
            },
        );
        frame.validate().expect("frame is self-consistent");
        assert_eq!(
            router.apply_event(&frame).expect("changes dispatchability"),
            CreditEventOutcome::DispatchabilityChanged { dispatchable }
        );
    }

    fn issue(correlation: &str, turn_index: u32, is_final_turn: bool) -> IssueCredit {
        IssueCredit {
            cache_bust: None,
            x_correlation_id: CorrelationId::from(correlation),
            parent_correlation_id: None,
            conversation_index: 0,
            turn_index,
            is_final_turn,
            has_forks: false,
            dispatch_ordinal: u64::from(turn_index),
            phase_credit_index: u64::from(turn_index),
            no_request: false,
            agentic: None,
            graph_loop: None,
        }
    }

    /// A worker-initiated round-trip probe is answered by echoing both of its
    /// fields verbatim, and the router contributes no clock of its own — that is
    /// what makes the measurement immune to the cross-host skew it feeds.
    #[test]
    fn a_time_ping_is_echoed_verbatim_as_a_time_pong() {
        let (mut router, _) = router(2);
        connect(&mut router, 1);
        let ping = WorkerGroupCreditFrame::new(
            1,
            7,
            WorkerGroupCreditEvent::TimePing {
                worker: worker_group_worker_id(1),
                sequence: 42,
                sent_at_ns: 1_234_567,
            },
        );
        ping.validate().expect("frame is self-consistent");
        assert_eq!(
            router.apply_event(&ping).expect("echoes"),
            CreditEventOutcome::TimePong {
                sequence: 42,
                sent_at_ns: 1_234_567,
            }
        );
        let echo = router.time_pong(1, 42, 1_234_567).expect("frames");
        assert_eq!(echo.worker_group_id, 1);
        assert_eq!(
            echo.command,
            ControllerCreditCommand::TimePong {
                sequence: 42,
                sent_at_ns: 1_234_567,
            }
        );
    }

    /// A probe from a group the router never registered is refused like every
    /// other event from an unknown sender, rather than echoed to an address the
    /// router cannot vouch for.
    #[test]
    fn a_time_ping_from_an_unregistered_group_is_refused() {
        let (mut router, _) = router(2);
        let ping = WorkerGroupCreditFrame::new(
            0,
            0,
            WorkerGroupCreditEvent::TimePing {
                worker: worker_group_worker_id(0),
                sequence: 1,
                sent_at_ns: 2,
            },
        );
        assert!(matches!(
            router.apply_event(&ping),
            Err(CreditRouterError::Unregistered(_))
        ));
    }

    #[test]
    fn routing_preserves_the_resolved_source_marker() {
        let (mut router, _) = router(1);
        connect(&mut router, 0);
        let mut request = issue("marked-session", 0, true);
        request.cache_bust = Some(aiperf_core::model::exchange::cache_bust::CacheBustMarker {
            target: aiperf_core::model::exchange::cache_bust::CacheBustTarget::FirstTurnSuffix,
            text: "\n\n[rid:012345abcdef]".into(),
        });
        let frame = dispatched(router.route(&request).unwrap());
        let ControllerCreditCommand::Credit(dispatch) = frame.command else {
            panic!("not a credit")
        };
        assert_eq!(dispatch.cache_bust, request.cache_bust);
    }

    fn dispatched(placement: CreditPlacement) -> RoutedCreditCommand {
        match placement {
            CreditPlacement::Dispatch(frame) => *frame,
            CreditPlacement::Deferred(_) => panic!("expected a dispatch, got a deferred return"),
        }
    }

    fn credit_of(frame: &RoutedCreditCommand) -> CreditId {
        match &frame.command {
            ControllerCreditCommand::Credit(dispatch) => dispatch.credit,
            other => panic!("expected a credit command, got {other:?}"),
        }
    }

    fn settle(
        router: &mut ControllerCreditRouter,
        worker_group_id: u32,
        credit: CreditId,
        kind: CreditReturnKind,
    ) -> CreditEventOutcome {
        let frame = WorkerGroupCreditFrame::new(
            worker_group_id,
            0,
            WorkerGroupCreditEvent::Return(CreditReturnEvent {
                worker: worker_group_worker_id(worker_group_id),
                credit,
                kind,
                at: Tick(0),
                context_overflow: false,
                completion_error: aiperf_workloads::routing::events::CompletionEvidence::Unreported,
                end_conversation_on_truncation: false,
            }),
        );
        frame.validate().expect("frame is self-consistent");
        router.apply_event(&frame).expect("settles")
    }

    /// Phase readiness is not a per-group quota: a fast group can execute the
    /// entire next phase while another group is still non-dispatchable.
    #[test]
    fn phase_dispatchability_can_place_all_profiling_credits_on_one_group() {
        let (mut router, _) = router(2);
        connect(&mut router, 0);
        connect(&mut router, 1);
        let mut observed = Vec::new();
        for (phase, groups) in [(0, vec![1, 0]), (1, vec![1, 1, 1, 1])] {
            router.begin_phase();
            router.set_execution_phase(phase, phase == 1);
            for (phase_index, group) in groups.into_iter().enumerate() {
                for candidate in 0..2 {
                    set_dispatchability(&mut router, candidate, 0, candidate == group);
                }
                let ordinal = observed.len() as u64;
                let mut request = issue(&format!("phase-credit-{ordinal}"), 0, true);
                request.dispatch_ordinal = ordinal;
                request.phase_credit_index = phase_index as u64;
                let frame = dispatched(router.route(&request).expect("ready group accepts credit"));
                assert_eq!(frame.worker_group_id, group);
                let ControllerCreditCommand::Credit(dispatch) = &frame.command else {
                    panic!("expected a credit");
                };
                assert_eq!(dispatch.execution_phase, phase);
                assert_eq!(dispatch.profiling, phase == 1);
                assert_eq!(dispatch.phase_credit_index, phase_index as u64);
                assert_eq!(dispatch.credit, CreditId(ordinal));
                observed.push((dispatch.dispatch_ordinal, frame.worker_group_id));
                assert_eq!(
                    settle(
                        &mut router,
                        group,
                        dispatch.credit,
                        CreditReturnKind::Normal
                    ),
                    CreditEventOutcome::Settled {
                        kind: CreditReturnKind::Normal
                    }
                );
            }
        }
        assert_eq!(observed, [(0, 1), (1, 0), (2, 1), (3, 1), (4, 1), (5, 1)]);
        assert_eq!(router.registered_worker_groups(), 2);
        for group in 0..2 {
            assert_eq!(router.active_credits(group).unwrap(), 0);
            assert_eq!(router.active_sessions(group).unwrap(), 0);
        }
    }

    #[test]
    fn credit_execution_phase_and_profiling_follow_the_active_program() {
        let (mut router, _) = router(2);
        connect(&mut router, 0);
        connect(&mut router, 1);
        router.set_execution_phase(7, false);
        let first = dispatched(router.route(&issue("first", 0, false)).unwrap());
        let second = dispatched(router.route(&issue("second", 0, true)).unwrap());
        assert_ne!(first.worker_group_id, second.worker_group_id);
        let ControllerCreditCommand::Credit(first_credit) = &first.command else {
            panic!("unexpected test case")
        };
        let ControllerCreditCommand::Credit(second_credit) = &second.command else {
            panic!("unexpected test case")
        };
        for credit in [first_credit, second_credit] {
            assert_eq!(credit.execution_phase, 7);
            assert!(!credit.profiling);
        }
        settle(
            &mut router,
            first.worker_group_id,
            first_credit.credit,
            CreditReturnKind::Normal,
        );
        router.set_execution_phase(8, true);
        let continuation = dispatched(router.route(&issue("first", 1, true)).unwrap());
        assert_eq!(continuation.worker_group_id, first.worker_group_id);
        let ControllerCreditCommand::Credit(continued) = continuation.command else {
            panic!("unexpected test case")
        };
        assert_eq!(continued.execution_phase, 8);
        assert!(continued.profiling);
    }

    #[test]
    fn truncation_releases_the_sticky_session_and_its_active_count() {
        let (mut router, _) = router(2);
        connect(&mut router, 0);
        let frame = dispatched(router.route(&issue("truncated-session", 0, false)).unwrap());
        let credit = credit_of(&frame);
        let worker = worker_group_worker_id(0);
        assert_eq!(router.state.active_sessions(&worker).unwrap(), 1);

        let returned = WorkerGroupCreditFrame::new(
            0,
            0,
            WorkerGroupCreditEvent::Return(CreditReturnEvent {
                worker: worker.clone(),
                credit,
                kind: CreditReturnKind::Normal,
                at: Tick(0),
                context_overflow: false,
                end_conversation_on_truncation: true,
                completion_error: aiperf_workloads::routing::events::CompletionEvidence::Absent,
            }),
        );
        returned.validate().expect("frame is self-consistent");
        assert_eq!(
            router.apply_event(&returned).expect("settles"),
            CreditEventOutcome::Settled {
                kind: CreditReturnKind::Normal
            }
        );
        assert_eq!(router.state.active_sessions(&worker).unwrap(), 0);
        assert!(
            router
                .state
                .sticky_root_worker(&CorrelationId::from("truncated-session"))
                .is_none()
        );
    }

    #[test]
    fn a_refusal_before_issue_releases_the_sticky_session_and_its_active_count() {
        let (mut router, _) = router(2);
        connect(&mut router, 0);
        let frame = dispatched(router.route(&issue("refused-session", 0, false)).unwrap());
        let credit = credit_of(&frame);
        let worker = worker_group_worker_id(0);
        assert_eq!(router.state.active_sessions(&worker).unwrap(), 1);

        assert_eq!(
            settle(&mut router, 0, credit, CreditReturnKind::Failed),
            CreditEventOutcome::Settled {
                kind: CreditReturnKind::Failed
            }
        );
        assert_eq!(router.state.active_sessions(&worker).unwrap(), 0);
        assert!(
            router
                .state
                .sticky_root_worker(&CorrelationId::from("refused-session"))
                .is_none()
        );
    }

    #[test]
    fn releasing_a_session_frees_its_sticky_root_and_active_count() {
        let (mut router, _) = router(2);
        connect(&mut router, 0);
        let frame = dispatched(router.route(&issue("abandoned-session", 0, false)).unwrap());
        let credit = credit_of(&frame);
        let worker = worker_group_worker_id(0);
        assert_eq!(
            settle(&mut router, 0, credit, CreditReturnKind::Normal),
            CreditEventOutcome::Settled {
                kind: CreditReturnKind::Normal
            }
        );
        assert_eq!(router.state.active_sessions(&worker).unwrap(), 1);

        router
            .release_session(&CorrelationId::from("abandoned-session"))
            .unwrap();
        assert_eq!(router.state.active_sessions(&worker).unwrap(), 0);
        assert!(
            router
                .placement_of(&CorrelationId::from("abandoned-session"))
                .is_none()
        );
        router
            .release_session(&CorrelationId::from("never-bound"))
            .unwrap();
    }

    /// The parity pin every consumer of `aiperf-routing`'s selection
    /// policy owes it (see [`aiperf_workloads::routing::parity`]'s module
    /// documentation): the same shared script must place exactly where
    /// routing's own reference answer says, over THIS router's real
    /// worker-group identity construction
    /// ([`worker_group_worker_id`]'s fixed-width zero-padding), not just over
    /// `WorkerRegistry::with_prefix`'s dynamically-sized one. This is one of
    /// `aiperf-routing`'s three consumers; `CentralizedRouterAdapter` and
    /// `TraceRouter` each carry their own equivalent pin.
    #[test]
    fn the_shared_parity_script_places_exactly_where_routing_says_it_should() {
        use aiperf_workloads::routing::parity::{
            CANONICAL_WORKER_COUNT, ParityStep, canonical_script, reference_placements,
        };

        let (mut router, _clock) = router(u32::try_from(CANONICAL_WORKER_COUNT).expect("fits u32"));
        for worker_group_id in 0..CANONICAL_WORKER_COUNT as u32 {
            connect(&mut router, worker_group_id);
        }

        let mut placements = Vec::new();
        let mut placed_credits: Vec<(u32, CreditId)> = Vec::new();

        for step in canonical_script() {
            match step {
                ParityStep::Route { correlation } => {
                    let frame = dispatched(
                        router
                            .route(&issue(correlation, 0, true))
                            .expect("the shared script always leaves a dispatchable worker"),
                    );
                    let worker_group_id = frame.worker_group_id;
                    let credit = credit_of(&frame);
                    placements.push(worker_group_id as usize);
                    placed_credits.push((worker_group_id, credit));
                }
                ParityStep::Settle { route_ordinal } => {
                    let (worker_group_id, credit) = placed_credits[route_ordinal];
                    // One of these settles a credit whose worker group was
                    // already removed by an earlier WorkerLoss step: the
                    // router correctly rejects that as Unregistered (its
                    // retirement already minted the terminal), which this
                    // script's own comment says is a benign, expected
                    // outcome — the placement sequence must not change,
                    // whichever outcome this settle produces.
                    let frame = WorkerGroupCreditFrame::new(
                        worker_group_id,
                        0,
                        WorkerGroupCreditEvent::Return(CreditReturnEvent {
                            worker: worker_group_worker_id(worker_group_id),
                            credit,
                            kind: CreditReturnKind::Normal,
                            at: Tick(0),
                            context_overflow: false,
                            end_conversation_on_truncation: false,
                            completion_error:
                                aiperf_workloads::routing::events::CompletionEvidence::Unreported,
                        }),
                    );
                    match router.apply_event(&frame) {
                        Ok(_) | Err(CreditRouterError::Unregistered(_)) => {}
                        Err(error) => panic!("unexpected settle error: {error}"),
                    }
                }
                ParityStep::WorkerLoss { worker_index } => {
                    router
                        .retire_worker_group(worker_index as u32, ShutdownReason::ControllerFailure)
                        .expect("registered worker group can be retired");
                }
            }
        }

        assert_eq!(
            placements,
            reference_placements("worker-group-"),
            "this router must place the shared script exactly as routing does, even under \
             its own fixed-width identity padding rather than WorkerRegistry's dynamic one"
        );
    }

    #[test]
    fn a_worker_group_is_not_routable_until_it_reports_its_lane_up() {
        let (mut router, _clock) = router(2);
        assert!(!router.is_registered(0));
        assert!(matches!(
            router.route(&issue("session-a", 0, false)),
            Err(CreditRouterError::NoDispatchableWorkerGroup)
        ));
        connect(&mut router, 0);
        assert!(router.is_registered(0));
        assert!(router.is_dispatchable(0));
        assert_eq!(
            dispatched(router.route(&issue("session-a", 0, false)).unwrap()).worker_group_id,
            0
        );
    }

    #[test]
    fn a_multiturn_session_stays_on_one_worker_group_across_turns() {
        let (mut router, _clock) = router(4);
        for group in 0..4 {
            connect(&mut router, group);
        }

        let first = dispatched(router.route(&issue("session-a", 0, false)).unwrap());
        let placed = first.worker_group_id;
        assert_eq!(
            router.placement_of(&CorrelationId::from("session-a")),
            Some(placed)
        );

        // Load up every other group so a load-only policy would move the
        // session; the sticky binding must win outright.
        for other in 0..12 {
            let frame = dispatched(
                router
                    .route(&issue(&format!("filler-{other}"), 0, false))
                    .unwrap(),
            );
            assert_ne!(
                credit_of(&frame),
                credit_of(&first),
                "each placement consumes a fresh credit id"
            );
        }

        for turn in 1..4 {
            let next = dispatched(router.route(&issue("session-a", turn, false)).unwrap());
            assert_eq!(
                next.worker_group_id, placed,
                "turn {turn} left the session's worker group"
            );
        }

        // The final turn evicts the binding, so a later session with the same
        // key is free to be placed by load again.
        let last = dispatched(router.route(&issue("session-a", 4, true)).unwrap());
        assert_eq!(last.worker_group_id, placed);
        assert_eq!(router.placement_of(&CorrelationId::from("session-a")), None);
    }

    /// Cache-reuse evidence for controller-owned agentic routing, not a failure
    /// reproduction. The nested FORK-of-FORK sticky-alias state machine in
    /// `aiperf_workloads::routing::transitions` has no production caller: every
    /// distributed agentic node is planned by `AgenticRelayCursor::plan` as a
    /// final-turn credit under a fresh routing key, so lineage (parent/root
    /// session ids) travels in the node identity and never becomes a sticky
    /// routing binding. A root -> fork -> fork-of-fork chain therefore leaves no
    /// session binding behind, and the controller's placement of a child is
    /// independent of where its parent ran (the worker group rebuilds each body
    /// from the node identity and holds no conversation state to keep local).
    #[test]
    fn a_fork_of_fork_lineage_of_node_credits_leaves_no_sticky_binding() {
        let (mut router, _clock) = router(2);
        for group in 0..2 {
            connect(&mut router, group);
        }
        let chain = [
            ("root-node", None),
            ("fork-node", Some("root-session")),
            ("fork-of-fork-node", Some("fork-session")),
        ];
        let mut placed = Vec::new();
        for (index, (key, parent)) in chain.into_iter().enumerate() {
            let mut request = issue(key, 0, true);
            request.parent_correlation_id = parent.map(CorrelationId::from);
            request.dispatch_ordinal = index as u64;
            request.phase_credit_index = index as u64;
            let frame = dispatched(router.route(&request).unwrap());
            assert_eq!(
                router.placement_of(&CorrelationId::from(key)),
                None,
                "{key}: a final-turn node credit leaves no sticky binding"
            );
            placed.push((frame.worker_group_id, credit_of(&frame)));
        }
        for lineage_id in ["root-session", "fork-session"] {
            assert_eq!(
                router.placement_of(&CorrelationId::from(lineage_id)),
                None,
                "{lineage_id}: lineage ids are never routing keys"
            );
        }
        for group in 0..2 {
            assert_eq!(
                router.active_sessions(group).unwrap(),
                0,
                "group {group} holds no sticky session for the lineage"
            );
        }
        for (group, credit) in placed {
            settle(&mut router, group, credit, CreditReturnKind::Normal);
        }
        for group in 0..2 {
            assert_eq!(router.active_credits(group).unwrap(), 0);
        }
    }

    #[test]
    fn placement_addresses_exactly_one_worker_group() {
        let (mut router, _clock) = router(3);
        for group in 0..3 {
            connect(&mut router, group);
        }
        let frame = dispatched(router.route(&issue("session-a", 0, false)).unwrap());
        assert!(frame.worker_group_id < 3);
        for group in 0..3 {
            let active = router.active_credits(group).unwrap();
            if group == frame.worker_group_id {
                assert_eq!(active, 1, "the placed group holds the credit");
            } else {
                assert_eq!(active, 0, "no other group learned about this session");
            }
        }
    }

    #[test]
    fn least_loaded_spreads_unrelated_sessions_across_worker_groups() {
        let (mut router, _clock) = router(3);
        for group in 0..3 {
            connect(&mut router, group);
        }
        let mut placements = std::collections::BTreeSet::new();
        for index in 0..3 {
            let frame = dispatched(
                router
                    .route(&issue(&format!("session-{index}"), 0, false))
                    .unwrap(),
            );
            placements.insert(frame.worker_group_id);
        }
        assert_eq!(
            placements.len(),
            3,
            "three unrelated sessions on an idle topology must occupy all three groups"
        );
    }

    #[test]
    fn an_undispatchable_worker_group_keeps_its_credits_but_takes_no_new_work() {
        let (mut router, _clock) = router(2);
        connect(&mut router, 0);
        connect(&mut router, 1);
        let frame = dispatched(router.route(&issue("session-a", 0, false)).unwrap());
        let placed = frame.worker_group_id;

        let drain = WorkerGroupCreditFrame::new(
            placed,
            1,
            WorkerGroupCreditEvent::Dispatchable {
                worker: worker_group_worker_id(placed),
                dispatchable: false,
                at: Tick(0),
            },
        );
        assert_eq!(
            router.apply_event(&drain).unwrap(),
            CreditEventOutcome::DispatchabilityChanged {
                dispatchable: false
            }
        );
        assert_eq!(
            router.active_credits(placed).unwrap(),
            1,
            "draining must not reclaim in-flight credits"
        );
        for index in 0..4 {
            let next = dispatched(
                router
                    .route(&issue(&format!("other-{index}"), 0, false))
                    .unwrap(),
            );
            assert_ne!(next.worker_group_id, placed);
        }
    }

    fn assert_draining_sticky_continuation_backs_off(is_final_turn: bool) {
        let (mut router, _clock) = router(2);
        connect(&mut router, 0);
        connect(&mut router, 1);
        let first = dispatched(router.route(&issue("session-a", 0, false)).unwrap());
        let placed = first.worker_group_id;
        settle(
            &mut router,
            placed,
            credit_of(&first),
            CreditReturnKind::Normal,
        );
        set_dispatchability(&mut router, placed, 1, false);
        let continuation = issue("session-a", 1, is_final_turn);

        assert_eq!(
            router.route(&continuation),
            Err(CreditRouterError::NoDispatchableWorkerGroup),
            "the continuation must wait for the worker holding its parked reply state"
        );
        assert_eq!(router.active_credits(0).unwrap(), 0);
        assert_eq!(router.active_credits(1).unwrap(), 0);
        assert_eq!(
            router.placement_of(&CorrelationId::from("session-a")),
            Some(placed),
            "backoff must preserve the original sticky owner"
        );

        set_dispatchability(&mut router, placed, 2, true);
        let retried = dispatched(router.route(&continuation).unwrap());
        assert_eq!(retried.worker_group_id, placed);
        assert_eq!(router.active_credits(placed).unwrap(), 1);
        assert_eq!(router.active_credits(1 - placed).unwrap(), 0);
        assert_eq!(
            router
                .placement_of(&CorrelationId::from("session-a"))
                .is_none(),
            is_final_turn
        );
    }

    #[test]
    fn a_nonfinal_continuation_backs_off_until_its_draining_owner_returns() {
        assert_draining_sticky_continuation_backs_off(false);
    }

    #[test]
    fn a_final_continuation_backs_off_until_its_draining_owner_returns() {
        assert_draining_sticky_continuation_backs_off(true);
    }

    #[test]
    fn a_return_settles_exactly_once_and_a_duplicate_is_reported_not_fatal() {
        let (mut router, _clock) = router(1);
        connect(&mut router, 0);
        let frame = dispatched(router.route(&issue("session-a", 0, false)).unwrap());
        let credit = credit_of(&frame);
        assert_eq!(router.active_credits(0).unwrap(), 1);
        assert_eq!(
            settle(&mut router, 0, credit, CreditReturnKind::Normal),
            CreditEventOutcome::Settled {
                kind: CreditReturnKind::Normal
            }
        );
        assert_eq!(router.active_credits(0).unwrap(), 0);
        assert_eq!(
            settle(&mut router, 0, credit, CreditReturnKind::Normal),
            CreditEventOutcome::AlreadySettled
        );
    }

    #[test]
    fn retiring_a_worker_group_fails_every_credit_it_held_and_frees_its_sessions() {
        let (mut router, _clock) = router(2);
        connect(&mut router, 0);
        connect(&mut router, 1);
        let first = dispatched(router.route(&issue("session-a", 0, false)).unwrap());
        let placed = first.worker_group_id;
        let credit = credit_of(&first);

        let (report, shutdown) = router
            .retire_worker_group(placed, ShutdownReason::ControllerFailure)
            .expect("retires");
        assert_eq!(shutdown.worker_group_id, placed);
        assert!(matches!(
            shutdown.command,
            ControllerCreditCommand::Shutdown {
                reason: ShutdownReason::ControllerFailure
            }
        ));
        assert_eq!(report.terminal_returns.len(), 1);
        assert_eq!(report.terminal_returns[0].credit, credit);
        assert_eq!(
            report.terminal_returns[0].kind,
            CreditReturnKind::WorkerLoss
        );
        assert_eq!(
            report.evicted_sticky_roots,
            vec![CorrelationId::from("session-a")]
        );
        assert!(report.anomalous);
        assert!(!router.is_registered(placed));

        // A late return for a reclaimed credit is REJECTED as Unregistered,
        // not folded into AlreadySettled: retirement deregisters the group, so
        // `require_registered` refuses the event before it can reach
        // `settle_credit`. That is what keeps the WorkerLossReport above the
        // single authoritative terminal for this credit. A caller draining the
        // event lane must treat this error as a benign race outcome.
        assert_eq!(
            router
                .apply_event(&WorkerGroupCreditFrame::new(
                    placed,
                    9,
                    WorkerGroupCreditEvent::Return(CreditReturnEvent {
                        worker: worker_group_worker_id(placed),
                        credit,
                        kind: CreditReturnKind::Failed,
                        at: Tick(0),
                        context_overflow: false,
                        completion_error:
                            aiperf_workloads::routing::events::CompletionEvidence::Unreported,
                        end_conversation_on_truncation: false,
                    }),
                ))
                .unwrap_err(),
            CreditRouterError::Unregistered(worker_group_worker_id(placed).to_string()),
        );

        // The session is unbound, so its next turn is placed on the survivor.
        let next = dispatched(router.route(&issue("session-a", 1, false)).unwrap());
        assert_ne!(next.worker_group_id, placed);
    }

    /// The recovery-contract twin of the retirement test above: an admitted
    /// incarnation replacement fails every credit the predecessor held, but
    /// the group's routing identity is NOT terminally lost — the successor's
    /// own `Connected` re-registers it and it takes work again, while a late
    /// return from the fenced predecessor is still rejected, never
    /// double-settled.
    #[test]
    fn a_replaced_incarnation_is_reclaimed_and_its_successor_rejoins() {
        let (mut router, _clock) = router(2);
        connect(&mut router, 0);
        connect(&mut router, 1);
        // Non-final root: a sticky binding plus a held credit on group 0.
        let placed = dispatched(router.route(&issue("session-a", 0, false)).unwrap());
        let placed_group = placed.worker_group_id;
        let held = credit_of(&placed);
        assert_eq!(router.active_credits(placed_group).unwrap(), 1);

        let report = router
            .replace_worker_group_incarnation(placed_group)
            .expect("reclaims");
        assert_eq!(report.terminal_returns.len(), 1);
        assert_eq!(report.terminal_returns[0].credit, held);
        assert_eq!(
            report.terminal_returns[0].kind,
            CreditReturnKind::WorkerLoss
        );
        assert_eq!(
            report.evicted_sticky_roots,
            vec![CorrelationId::from("session-a")]
        );
        assert!(report.anomalous);
        assert!(
            !router.is_registered(placed_group),
            "the identity is unregistered until the successor announces"
        );

        // A late return from the fenced incarnation is rejected, not settled.
        assert_eq!(
            router
                .apply_event(&WorkerGroupCreditFrame::new(
                    placed_group,
                    9,
                    WorkerGroupCreditEvent::Return(CreditReturnEvent {
                        worker: worker_group_worker_id(placed_group),
                        credit: held,
                        kind: CreditReturnKind::Normal,
                        at: Tick(0),
                        context_overflow: false,
                        completion_error:
                            aiperf_workloads::routing::events::CompletionEvidence::Unreported,
                        end_conversation_on_truncation: false,
                    }),
                ))
                .unwrap_err(),
            CreditRouterError::Unregistered(worker_group_worker_id(placed_group).to_string()),
        );

        // The successor announces the same identity and the same width: it is
        // re-registered, NOT refused as terminally lost, and takes the
        // session's rebound next turn.
        connect(&mut router, placed_group);
        assert!(router.is_registered(placed_group));
        assert_eq!(router.active_credits(placed_group).unwrap(), 0);
        let next = dispatched(router.route(&issue("session-a", 1, false)).unwrap());
        assert_eq!(
            next.worker_group_id, placed_group,
            "the successor rejoins its own slot, including rebound sessions"
        );

        // A repeated replacement report on the now-live successor that holds
        // the rebound credit reclaims THAT credit: publishing is scoped to
        // exactly one fencing.
        let rebound = credit_of(&next);
        let second = router
            .replace_worker_group_incarnation(placed_group)
            .expect("reclaims again");
        assert_eq!(second.terminal_returns.len(), 1);
        assert_eq!(second.terminal_returns[0].credit, rebound);

        assert_eq!(
            router.replace_worker_group_incarnation(2).unwrap_err(),
            CreditRouterError::UnknownWorkerGroup {
                worker_group_id: 2,
                worker_group_count: 2,
            },
            "the topology guard still fails closed"
        );
    }

    #[test]
    fn an_idle_group_heartbeats_across_the_full_liveness_window() {
        let (mut router, clock) = router(1);
        connect(&mut router, 0);
        // A 0.01 rps run across eight groups can leave a group idle for 800 s.
        // No credit exists to name, but repeated readiness proves group liveness.
        for second in (5..=800_u64).step_by(5) {
            clock.now_ns.set((second * 1_000_000_000) as i64);
            router
                .apply_event(&WorkerGroupCreditFrame::new(
                    0,
                    second,
                    WorkerGroupCreditEvent::Dispatchable {
                        worker: worker_group_worker_id(0),
                        dispatchable: true,
                        at: Tick(0),
                    },
                ))
                .unwrap();
            let sweep = router.sweep_stale_worker_groups(600_000_000_000, 5_000_000_000);
            assert!(sweep.evicted.is_empty());
            assert!(sweep.suspected.is_empty());
            assert!(router.is_registered(0));
            assert_eq!(router.active_credits(0).unwrap(), 0);
        }
    }

    #[test]
    fn a_silent_worker_group_is_evicted_and_a_busy_one_is_not() {
        let (mut router, clock) = router(2);
        connect(&mut router, 0);
        connect(&mut router, 1);
        // Both registered at tick 1. Advance, then let group 1 prove liveness.
        clock.now_ns.set(1_000);
        let heartbeat = WorkerGroupCreditFrame::new(
            1,
            1,
            WorkerGroupCreditEvent::Heartbeat(CreditHeartbeatEvent {
                worker: worker_group_worker_id(1),
                credit: CreditId(0),
                at: Tick(0),
            }),
        );
        assert_eq!(
            router.apply_event(&heartbeat).unwrap(),
            CreditEventOutcome::Liveness
        );

        // A single sweep only suspects: two consecutive observations past the
        // cutoff are required before anything is evicted, so a group whose
        // loop stalls briefly and recovers keeps its credits.
        clock.now_ns.set(1_500);
        let first = router.sweep_stale_worker_groups(600, 600);
        assert!(first.evicted.is_empty(), "one sweep only suspects");
        assert_eq!(first.suspected, vec![worker_group_worker_id(0)]);
        assert!(router.is_registered(0));

        clock.now_ns.set(1_600);
        let second = router.sweep_stale_worker_groups(600, 600);
        assert_eq!(
            second.evicted.len(),
            1,
            "only the silent group is evicted, and only once confirmed"
        );
        assert_eq!(second.evicted[0].worker, worker_group_worker_id(0));
        assert!(!router.is_registered(0));
        assert!(router.is_registered(1));
    }

    /// A worker group that proves liveness between two sweeps must survive,
    /// even though it was past the cutoff on the first. Under this port's
    /// fail-fast divergence a first-sweep eviction would have terminated
    /// every credit it held.
    #[test]
    fn a_worker_group_that_recovers_between_sweeps_is_not_evicted() {
        let (mut router, clock) = router(1);
        connect(&mut router, 0);
        let frame = dispatched(router.route(&issue("session-a", 0, false)).unwrap());
        assert_eq!(router.active_credits(0).unwrap(), 1);

        clock.now_ns.set(1_500);
        assert_eq!(
            router.sweep_stale_worker_groups(600, 600).suspected,
            vec![worker_group_worker_id(0)]
        );

        // Its heartbeat resumes before the confirming sweep.
        clock.now_ns.set(1_550);
        let heartbeat = WorkerGroupCreditFrame::new(
            0,
            2,
            WorkerGroupCreditEvent::Heartbeat(CreditHeartbeatEvent {
                worker: worker_group_worker_id(0),
                credit: credit_of(&frame),
                at: Tick(0),
            }),
        );
        assert_eq!(
            router.apply_event(&heartbeat).unwrap(),
            CreditEventOutcome::Liveness
        );

        clock.now_ns.set(1_600);
        let second = router.sweep_stale_worker_groups(600, 600);
        assert!(second.evicted.is_empty());
        assert!(second.suspected.is_empty());
        assert!(router.is_registered(0));
        assert_eq!(router.active_credits(0).unwrap(), 1);
    }

    /// A sweep that arrives far later than its own cadence is evidence that
    /// the *controller's* loop stalled, not that the whole topology died.
    #[test]
    fn a_sweep_delayed_by_the_controllers_own_loop_evicts_no_worker_group() {
        let (mut router, clock) = router(3);
        for group in 0..3 {
            connect(&mut router, group);
        }

        // Establish the cadence, and put every group one strike from
        // eviction.
        clock.now_ns.set(1_500);
        assert_eq!(
            router.sweep_stale_worker_groups(600, 600).suspected.len(),
            3
        );

        // The controller loop stalls for far longer than four sweep
        // intervals. Every group looks stale, but only because nothing
        // consumed their heartbeats.
        clock.now_ns.set(100_000);
        let stalled = router.sweep_stale_worker_groups(600, 600);
        assert!(matches!(
            stalled.skipped,
            Some(
                aiperf_workloads::routing::transitions::StaleSweepSkipped::DelayedByOwnLoop { .. }
            )
        ));
        assert!(stalled.evicted.is_empty());
        for group in 0..3 {
            assert!(router.is_registered(group));
        }

        // Confirmation restarts from scratch, so the first sweep after the
        // stall still evicts nobody.
        clock.now_ns.set(100_600);
        assert!(
            router
                .sweep_stale_worker_groups(600, 600)
                .evicted
                .is_empty()
        );
    }

    /// Once the run's credits are complete, an ordinary teardown retirement
    /// of a group still holding sticky bindings is a clean shutdown, and the
    /// liveness sweep stops evicting groups on their way out.
    #[test]
    fn a_completed_run_reports_neither_an_anomalous_retirement_nor_a_stale_sweep() {
        let (mut router, clock) = router(1);
        connect(&mut router, 0);
        // A multi-turn session whose final turn is never issued (a
        // request-bounded phase stopping mid-conversation) strands a sticky
        // binding on the group.
        let frame = dispatched(router.route(&issue("session-a", 0, false)).unwrap());
        settle(&mut router, 0, credit_of(&frame), CreditReturnKind::Normal);
        assert_eq!(
            router.placement_of(&CorrelationId::from("session-a")),
            Some(0)
        );

        router.mark_credits_complete();

        clock.now_ns.set(100_000);
        let sweep = router.sweep_stale_worker_groups(600, 600);
        assert!(sweep.evicted.is_empty(), "teardown suppresses the sweep");
        assert!(router.is_registered(0));

        let (report, _frame) = router
            .retire_worker_group(0, ShutdownReason::RunComplete)
            .expect("retires");
        assert_eq!(
            report.evicted_sticky_roots,
            vec![CorrelationId::from("session-a")]
        );
        assert!(
            !report.anomalous,
            "a clean end-of-run retirement is not a worker loss"
        );
    }

    /// A group whose loss was reported as terminal must not rejoin routing on
    /// a late `Connected` frame: its credits have already been failed.
    #[test]
    fn a_terminally_lost_worker_group_is_refused_re_registration() {
        let (mut router, _clock) = router(2);
        connect(&mut router, 0);
        connect(&mut router, 1);
        let frame = dispatched(router.route(&issue("session-a", 0, false)).unwrap());
        let placed = frame.worker_group_id;

        let (report, _shutdown) = router
            .retire_worker_group(placed, ShutdownReason::ControllerFailure)
            .expect("retires");
        assert!(report.anomalous);
        assert_eq!(report.terminal_returns.len(), 1);

        let late = WorkerGroupCreditFrame::new(
            placed,
            7,
            WorkerGroupCreditEvent::Connected {
                worker: worker_group_worker_id(placed),
                worker_slots: 4,
                at: Tick(0),
            },
        );
        assert_eq!(
            router.apply_event(&late).unwrap(),
            CreditEventOutcome::RegistrationRefused
        );
        assert!(!router.is_registered(placed));
    }

    /// A group's first `Connected` freezes its declared local width for the
    /// whole run: the same declaration is an idempotent retry, a changed one
    /// is refused as an integrity fault, and zero is never a width.
    #[test]
    fn a_connected_worker_groups_declared_width_is_frozen_immutably() {
        let (mut router, _clock) = router(2);
        connect(&mut router, 0);
        assert_eq!(router.declared_slots(0), Some(NonZeroU32::new(4).unwrap()));
        // An identical redeclaration is the ordinary lost-frame retry.
        connect(&mut router, 0);
        let conflicting = WorkerGroupCreditFrame::new(
            0,
            9,
            WorkerGroupCreditEvent::Connected {
                worker: worker_group_worker_id(0),
                worker_slots: 2,
                at: Tick(1),
            },
        );
        assert_eq!(
            router.apply_event(&conflicting),
            Err(CreditRouterError::ConflictingWorkerWidth {
                worker_group_id: 0,
                frozen: 4,
                declared: 2,
            })
        );
        // The refusal changed nothing: the group keeps its frozen width.
        assert!(router.is_registered(0));
        assert_eq!(router.declared_slots(0), Some(NonZeroU32::new(4).unwrap()));
        let zero = WorkerGroupCreditFrame::new(
            1,
            0,
            WorkerGroupCreditEvent::Connected {
                worker: worker_group_worker_id(1),
                worker_slots: 0,
                at: Tick(2),
            },
        );
        assert!(matches!(
            router.apply_event(&zero),
            Err(CreditRouterError::InvalidWorkerWidth { worker_group_id: 1 })
        ));
        assert!(!router.is_registered(1));
        assert_eq!(router.declared_slots(1), None);
    }

    /// The cancellation drain window is bounded, not latched: a cancellation
    /// in one phase must not suppress a genuine loss in a later one.
    #[test]
    fn a_phase_cancellation_does_not_suppress_a_later_worker_group_loss() {
        let (mut router, clock) = router(2);
        connect(&mut router, 0);
        connect(&mut router, 1);
        let first = dispatched(router.route(&issue("warmup", 0, false)).unwrap());
        router.cancel_all().expect("cancels");

        // Inside the drain window, a loss is expected.
        let during = router
            .retire_worker_group(first.worker_group_id, ShutdownReason::Cancelled)
            .expect("retires")
            .0;
        assert!(!during.anomalous);
        assert_eq!(during.terminal_returns.len(), 1, "still fails fast");

        // Long past it, a loss is a real anomaly again.
        let survivor = 1 - first.worker_group_id;
        clock.now_ns.set(60_000_000_000);
        let _ = dispatched(router.route(&issue("profiling", 0, false)).unwrap());
        let later = router
            .retire_worker_group(survivor, ShutdownReason::ControllerFailure)
            .expect("retires")
            .0;
        assert!(
            later.anomalous,
            "a crash long after a warmup cancellation is a real anomaly"
        );
    }

    /// The window's other closer: a phase boundary shuts it immediately.
    #[test]
    fn begin_phase_closes_the_cancellation_window_at_once() {
        let (mut router, _clock) = router(1);
        connect(&mut router, 0);
        let _ = dispatched(router.route(&issue("session-a", 0, false)).unwrap());
        router.cancel_all().expect("cancels");

        router.begin_phase();

        let report = router
            .retire_worker_group(0, ShutdownReason::ControllerFailure)
            .expect("retires")
            .0;
        assert!(
            report.anomalous,
            "the next phase's losses are its own, not the previous drain's"
        );
    }

    #[test]
    fn cancel_all_frames_one_deterministic_command_per_holding_worker_group() {
        let (mut router, _clock) = router(3);
        for group in 0..3 {
            connect(&mut router, group);
        }
        // Two sessions, so exactly two of the three groups hold credits.
        let a = dispatched(router.route(&issue("session-a", 0, false)).unwrap());
        let b = dispatched(router.route(&issue("session-b", 0, false)).unwrap());
        let mut holders = vec![a.worker_group_id, b.worker_group_id];
        holders.sort_unstable();

        let frames = router.cancel_all().expect("cancels");
        assert_eq!(
            frames
                .iter()
                .map(|frame| frame.worker_group_id)
                .collect::<Vec<_>>(),
            holders,
            "cancel commands are emitted in deterministic worker group order"
        );
        for frame in &frames {
            match &frame.command {
                ControllerCreditCommand::Cancel { credits, .. } => {
                    assert_eq!(credits.len(), 1);
                }
                other => panic!("expected a cancel command, got {other:?}"),
            }
        }
    }

    #[test]
    fn a_no_request_credit_is_deferred_and_never_reserves_load() {
        let (mut router, _clock) = router(1);
        connect(&mut router, 0);
        let mut virtual_credit = issue("session-a", 0, false);
        virtual_credit.no_request = true;
        let placement = router.route(&virtual_credit).expect("routes");
        let CreditPlacement::Deferred(deferred) = placement else {
            panic!("a no_request credit must defer");
        };
        assert_eq!(router.active_credits(0).unwrap(), 0);
        assert_eq!(router.placement_of(&CorrelationId::from("session-a")), None);

        // A deferred return's id is consumed like any other: the dispatcher
        // queues that return for a later loop iteration, so reusing its id
        // would alias it with the next live credit.
        let real = dispatched(router.route(&issue("session-a", 0, false)).unwrap());
        assert_ne!(
            credit_of(&real),
            deferred.credit,
            "a deferred no_request credit's id must never be reused by a \
             later dispatched credit"
        );
    }

    /// The precise aliasing hazard: a `no_request` credit's synthesized return
    /// is delivered on a *later* iteration, so its id is live until then. If
    /// the allocator only advanced on dispatch, the very next real credit
    /// would carry the same [`CreditId`] while the deferred return was still
    /// queued, and a consumer keyed on credit id could not tell them apart.
    #[test]
    fn credit_ids_are_never_reused_across_deferred_and_dispatched_credits() {
        let (mut router, _clock) = router(1);
        connect(&mut router, 0);

        let mut seen = std::collections::BTreeSet::new();
        for index in 0..8u32 {
            let mut request = issue(&format!("session-{index}"), 0, true);
            // Alternate deferred and dispatched so every adjacency is covered.
            request.no_request = index % 2 == 0;
            let credit = match router.route(&request).expect("routes") {
                CreditPlacement::Deferred(deferred) => deferred.credit,
                CreditPlacement::Dispatch(frame) => credit_of(&frame),
            };
            assert!(
                seen.insert(credit),
                "credit id {credit:?} was handed out twice"
            );
        }
        assert_eq!(seen.len(), 8);
        assert_eq!(
            seen.into_iter().collect::<Vec<_>>(),
            (0..8).map(CreditId).collect::<Vec<_>>(),
            "ids stay dense and monotonic, just never reused"
        );
    }

    #[test]
    fn a_no_request_worker_group_is_queued_for_the_next_unit_of_work() {
        let (mut router, _clock) = router(2);
        connect(&mut router, 0);
        connect(&mut router, 1);
        let frame = WorkerGroupCreditFrame::new(
            1,
            0,
            WorkerGroupCreditEvent::NoRequest(super::super::protocol::SlotNoRequestEvent {
                phase: 0,
                slot: 0,
                event: aiperf_workloads::routing::events::NoRequestEvent {
                    worker: worker_group_worker_id(1),
                    at: Tick(0),
                },
            }),
        );
        assert_eq!(
            router.apply_event(&frame).unwrap(),
            CreditEventOutcome::Deferred { recorded: true }
        );
        assert_eq!(
            router.apply_event(&frame).unwrap(),
            CreditEventOutcome::Deferred { recorded: false }
        );
        assert_eq!(router.take_deferred_worker_group(), Some(1));
        assert_eq!(router.take_deferred_worker_group(), None);
    }

    #[test]
    fn routing_keeps_credit_identity_without_allocating_wire_sequences() {
        let (mut router, _clock) = router(2);
        connect(&mut router, 0);
        connect(&mut router, 1);
        for index in 0..6 {
            let command = dispatched(
                router
                    .route(&issue(&format!("session-{index}"), 0, false))
                    .unwrap(),
            );
            assert_eq!(credit_of(&command), CreditId(index));
            assert!(command.worker_group_id < 2);
        }
        let ping = router.ping(0, router.now()).expect("pings");
        assert_eq!(ping.worker_group_id, 0);
        assert!(matches!(ping.command, ControllerCreditCommand::Ping { .. }));
        // Per-peer wire density is tested at transport submission, after split.
    }

    #[test]
    fn a_frame_from_outside_the_topology_is_refused() {
        let (mut router, _clock) = router(2);
        let frame = WorkerGroupCreditFrame::new(
            7,
            0,
            WorkerGroupCreditEvent::Connected {
                worker: worker_group_worker_id(7),
                worker_slots: 1,
                at: Tick(0),
            },
        );
        // The frame is internally consistent -- the topology bound is what
        // rejects it.
        frame.validate().expect("frame is self-consistent");
        assert_eq!(
            router.apply_event(&frame).unwrap_err(),
            CreditRouterError::UnknownWorkerGroup {
                worker_group_id: 7,
                worker_group_count: 2,
            }
        );
    }

    #[test]
    fn an_event_from_an_unregistered_worker_group_is_refused() {
        let (mut router, _clock) = router(2);
        let frame = WorkerGroupCreditFrame::new(
            1,
            0,
            WorkerGroupCreditEvent::Heartbeat(CreditHeartbeatEvent {
                worker: worker_group_worker_id(1),
                credit: CreditId(0),
                at: Tick(0),
            }),
        );
        assert_eq!(
            router.apply_event(&frame).unwrap_err(),
            CreditRouterError::Unregistered(worker_group_worker_id(1).to_string())
        );
    }

    /// Drive one complete controller-side routing lifecycle under this
    /// repository's real virtual clock ([`aiperf_core::clock::SimClock`]),
    /// not the module's own `StepClock` fixture.
    ///
    /// The `StepClock` above is adequate for the single-axis staleness test
    /// (it is a settable `now_ns` and nothing else), but the router's own
    /// contract is "any injected [`Clock`]", so the stronger claim worth
    /// pinning is that the production virtual clock — the one a `--clock sim`
    /// run actually installs — drives the identical decisions. It can be
    /// substituted directly: `ControllerCreditRouter::new` takes
    /// `Rc<dyn Clock>` and `SimClock` implements it, with `advance_to`
    /// standing in for the driver pump (no reactor is needed because this
    /// router never sleeps; it only reads `now_ns`).
    ///
    /// One trace, in virtual-time order, covering every lifecycle axis this
    /// layer actually owns: membership, session connection reuse,
    /// cancellation, lost-worker failure, and exact terminal settlement.
    #[test]
    fn a_full_lifecycle_is_deterministic_under_the_production_sim_clock() {
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        assert!(clock.is_virtual(), "this is the virtual-run clock");
        let mut router = ControllerCreditRouter::new(3, clock.clone());

        // --- membership: three groups report their lanes up at t=0 ---
        for group in 0..3 {
            connect(&mut router, group);
        }

        // --- session connection reuse: a multi-turn session pins to one
        // group and stays there while other sessions load the topology ---
        clock.advance_to(1_000);
        let first = dispatched(router.route(&issue("session-a", 0, false)).unwrap());
        let pinned = first.worker_group_id;
        let mut outstanding: BTreeMap<u32, Vec<CreditId>> = BTreeMap::new();
        outstanding
            .entry(pinned)
            .or_default()
            .push(credit_of(&first));

        for index in 0..6 {
            clock.advance_to(1_000 + i64::from(index) + 1);
            let filler = dispatched(
                router
                    .route(&issue(&format!("filler-{index}"), 0, true))
                    .unwrap(),
            );
            outstanding
                .entry(filler.worker_group_id)
                .or_default()
                .push(credit_of(&filler));
        }

        clock.advance_to(2_000);
        let second = dispatched(router.route(&issue("session-a", 1, false)).unwrap());
        assert_eq!(
            second.worker_group_id, pinned,
            "a session's continuation must reuse its pinned worker group"
        );
        assert_eq!(
            router.placement_of(&CorrelationId::from("session-a")),
            Some(pinned),
            "the sticky binding, not luck, is what kept the turn together"
        );
        outstanding
            .entry(pinned)
            .or_default()
            .push(credit_of(&second));

        let dispatched_total: usize = outstanding.values().map(Vec::len).sum();
        assert_eq!(dispatched_total, 8);

        // --- exact terminal settlement, part 1: every credit group 0 holds
        // returns normally, exactly once; a replay of one of them is refused
        // as already settled rather than double-counted ---
        let mut terminated = 0usize;
        if let Some(credits) = outstanding.remove(&0) {
            for credit in &credits {
                assert_eq!(
                    settle(&mut router, 0, *credit, CreditReturnKind::Normal),
                    CreditEventOutcome::Settled {
                        kind: CreditReturnKind::Normal
                    }
                );
                terminated += 1;
            }
            if let Some(replayed) = credits.first() {
                assert_eq!(
                    settle(&mut router, 0, *replayed, CreditReturnKind::Normal),
                    CreditEventOutcome::AlreadySettled,
                    "a duplicate return must not terminate a credit twice"
                );
            }
            assert_eq!(router.active_credits(0).unwrap(), 0);
        }

        // --- cancellation: one deterministic sweep, one command per group
        // that still holds credits, then each cancelled credit returns ---
        clock.advance_to(3_000);
        let cancel_frames = router.cancel_all().expect("cancel sweep");
        let cancelled_groups: Vec<u32> = cancel_frames
            .iter()
            .map(|frame| frame.worker_group_id)
            .collect();
        assert_eq!(
            cancelled_groups,
            outstanding.keys().copied().collect::<Vec<_>>(),
            "exactly the still-holding groups are swept, in deterministic order"
        );
        for frame in &cancel_frames {
            let ControllerCreditCommand::Cancel { credits, at } = &frame.command else {
                panic!("expected a cancel command, got {:?}", frame.command);
            };
            assert_eq!(*at, Tick(3_000), "the sweep is stamped in virtual time");
            assert_eq!(
                credits,
                outstanding
                    .get(&frame.worker_group_id)
                    .expect("a swept group holds credits"),
                "the sweep names exactly the credits that group holds"
            );
        }

        // Group 1's cancelled credits come back; group 2's group dies first.
        if let Some(credits) = outstanding.remove(&1) {
            for credit in credits {
                assert_eq!(
                    settle(&mut router, 1, credit, CreditReturnKind::Cancelled),
                    CreditEventOutcome::Settled {
                        kind: CreditReturnKind::Cancelled
                    }
                );
                terminated += 1;
            }
            assert_eq!(router.active_credits(1).unwrap(), 0);
        }

        // --- lost-worker failure: the survivors go silent past the staleness
        // threshold and are evicted, failing everything they still held.
        //
        // The next phase begins first, which closes the cancellation drain
        // window the sweep above opened -- without that, every sweep from
        // here to the end of the drain is suppressed as teardown, which is
        // exactly the behavior the teardown guard is there to provide.
        // Eviction then takes two consecutive sweeps.
        router.begin_phase();
        clock.advance_to(9_000);
        let suspecting = router.sweep_stale_worker_groups(1_000, 1_000);
        assert!(
            suspecting.evicted.is_empty(),
            "the first sweep only suspects"
        );
        assert_eq!(suspecting.suspected.len(), 3);

        clock.advance_to(10_000);
        let sweep = router.sweep_stale_worker_groups(1_000, 1_000);
        let reports = sweep.evicted;
        assert_eq!(
            reports.len(),
            3,
            "no group has heartbeat since t=0, so all three are past the threshold"
        );
        let still_held: usize = outstanding.values().map(Vec::len).sum();
        let loss_terminals: usize = reports
            .iter()
            .map(|report| report.terminal_returns.len())
            .sum();
        assert_eq!(
            loss_terminals, still_held,
            "worker loss must fail exactly the credits still outstanding"
        );
        for report in &reports {
            for terminal in &report.terminal_returns {
                assert_eq!(terminal.kind, CreditReturnKind::WorkerLoss);
                assert_eq!(terminal.at, Tick(10_000));
            }
        }
        terminated += loss_terminals;
        for group in 0..3 {
            assert!(!router.is_registered(group));
        }

        // --- exact terminal settlement, part 2: the ledger balances ---
        assert_eq!(
            terminated, dispatched_total,
            "every dispatched credit terminated exactly once, across all three \
             terminal paths"
        );
    }

    /// The same script, run twice against two independently-constructed
    /// routers and `SimClock`s, must produce the identical placement
    /// sequence. Virtual time removes the only nondeterminism this layer
    /// could have had (`last_sent_at`, tie-break priority 3, is a real
    /// elapsed-time key under a wall clock).
    #[test]
    fn placement_is_bit_for_bit_reproducible_across_two_sim_clock_runs() {
        fn run() -> Vec<(u32, CreditId, Tick)> {
            let clock = Rc::new(aiperf_core::clock::SimClock::new());
            let mut router = ControllerCreditRouter::new(4, clock.clone());
            for group in 0..4 {
                connect(&mut router, group);
            }
            let mut placements = Vec::new();
            for index in 0..24u32 {
                clock.advance_to(1_000 * i64::from(index + 1));
                let session = format!("session-{}", index % 7);
                let frame = dispatched(
                    router
                        .route(&issue(&session, index / 7, index % 7 == 6))
                        .unwrap(),
                );
                let ControllerCreditCommand::Credit(dispatch) = &frame.command else {
                    panic!("expected a credit command");
                };
                placements.push((
                    frame.worker_group_id,
                    dispatch.credit,
                    dispatch.dispatched_at,
                ));
            }
            placements
        }

        let first = run();
        let second = run();
        assert_eq!(first, second, "virtual-time routing must be reproducible");
        assert!(
            first.iter().map(|(group, _, _)| *group).any(|g| g != 0),
            "the script must actually spread across groups, or it proves nothing"
        );
    }

    /// Pins a credit to `dispatch_ordinal % worker_group_count`.
    struct ModuloPin;

    impl CreditPlacementPolicy for ModuloPin {
        fn pinned_worker_group(&self, issue: &IssueCredit, worker_group_count: u32) -> Option<u32> {
            Some((issue.dispatch_ordinal % u64::from(worker_group_count)) as u32)
        }
    }

    fn ordinal_credit(ordinal: u64) -> IssueCredit {
        IssueCredit {
            dispatch_ordinal: ordinal,
            phase_credit_index: ordinal,
            ..issue(&format!("trace-{ordinal}"), 0, true)
        }
    }

    /// Connect groups in `order`, advancing the clock between announcements
    /// so each registers at a distinct tick, as real lanes do.
    fn connect_in_order(router: &mut ControllerCreditRouter, clock: &StepClock, order: &[u32]) {
        for &worker_group_id in order {
            clock.now_ns.set(clock.now_ns.get() + 1);
            connect(router, worker_group_id);
        }
    }

    /// The root cause of the distributed recorded-agent assignment mismatch:
    /// least-loaded placement seeds each group's `last_sent_at` with its
    /// registration tick, so with every group idle the FIRST credit goes to
    /// whichever group's credit lane came up first — a transport race, not
    /// `dispatch_ordinal % worker_group_count`.
    #[test]
    fn least_loaded_placement_follows_registration_order_not_the_ordinal() {
        let (mut router, clock) = router(3);
        connect_in_order(&mut router, &clock, &[2, 0, 1]);
        let placed: Vec<u32> = (0..3)
            .map(|ordinal| {
                dispatched(router.route(&ordinal_credit(ordinal)).expect("routes")).worker_group_id
            })
            .collect();
        assert_eq!(placed, vec![2, 0, 1]);
    }

    #[test]
    fn a_pinning_policy_places_every_credit_on_its_pin_whatever_the_registration_order() {
        let clock = StepClock::new();
        let mut router =
            ControllerCreditRouter::new(3, clock.clone()).with_placement(Box::new(ModuloPin));
        connect_in_order(&mut router, &clock, &[2, 0, 1]);
        let placed: Vec<u32> = (0..6)
            .map(|ordinal| {
                dispatched(router.route(&ordinal_credit(ordinal)).expect("routes")).worker_group_id
            })
            .collect();
        assert_eq!(placed, vec![0, 1, 2, 0, 1, 2]);
        assert_eq!(router.active_credits(0).unwrap(), 2);
    }

    #[test]
    fn a_draining_pin_backs_off_and_a_lost_pin_fails_closed() {
        let clock = StepClock::new();
        let mut router =
            ControllerCreditRouter::new(2, clock.clone()).with_placement(Box::new(ModuloPin));
        connect_in_order(&mut router, &clock, &[0, 1]);
        let draining = WorkerGroupCreditFrame::new(
            1,
            1,
            WorkerGroupCreditEvent::Dispatchable {
                worker: worker_group_worker_id(1),
                dispatchable: false,
                at: Tick(0),
            },
        );
        draining.validate().expect("frame is self-consistent");
        router.apply_event(&draining).expect("drains");
        // Group 0 is idle and dispatchable, but ordinal 1 is pinned to group 1.
        assert_eq!(
            router.route(&ordinal_credit(1)),
            Err(CreditRouterError::NoDispatchableWorkerGroup)
        );
        assert_eq!(router.active_credits(0).unwrap(), 0);

        router
            .retire_worker_group(1, ShutdownReason::ControllerFailure)
            .expect("retires");
        assert_eq!(
            router.route(&ordinal_credit(3)),
            Err(CreditRouterError::PinnedWorkerGroupLost {
                worker_group_id: 1,
                dispatch_ordinal: 3,
            })
        );
        assert_eq!(router.active_credits(0).unwrap(), 0);
    }
}
