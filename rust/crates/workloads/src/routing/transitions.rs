// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Python `StickyCreditRouter` transition policy, built on [`RouterState`]'s
//! mechanical containers.
//!
//! This module is the parity layer: it decides *when* to create/rebind/evict
//! sticky entries, which worker a credit routes to, and how settlement and
//! worker-loss terminal events are produced -- the rules Python's
//! `StickyCreditRouter` encodes in `send_credit`, `register_child_routing`,
//! `release_child_routing`, `evict_unclaimed_sticky`, `_register_worker`,
//! and `_unregister_worker`. `RouterState` itself only knows how to insert,
//! look up, move between buckets, and remove; it does not know these rules.
//!
//! One deliberate divergence from Python: worker loss (via
//! [`worker_loss`] or [`sweep_stale_workers`]) always produces terminal
//! failure events for everything the worker owned. Python instead warns and
//! silently drops in-flight credits, letting sticky sessions "reassign on
//! next access." This crate never reassigns a lost worker's in-flight work;
//! it fails it fast.
//!
//! # Which Python revision this mirrors
//!
//! The port mirrors the **canonical** 1320-line revision of Python's
//! `StickyCreditRouter`. That revision's later hardening is ported here: the
//! time-bounded cancellation window, the `credits_complete` teardown gate,
//! the terminally-lost refusal, and the stale sweep's two-strike and
//! delayed-sweep guards. The sticky-entry alias mechanism is not.

use crate::routing::error::RouterError;
use crate::routing::events::{CreditReservation, CreditReturnEvent, CreditReturnKind};
use crate::routing::ids::{CorrelationId, CreditId, Tick, WorkerId};
use crate::routing::state::{RouterState, StaleSweepAdmission};

// =====================================================================
// Routing
// =====================================================================

/// The routing-relevant fields of a credit about to be dispatched.
///
/// Mirrors the subset of Python's `Credit` that `send_credit` inspects
/// (`x_correlation_id`, `parent_correlation_id`, `is_final_turn`,
/// `has_forks`, `no_request`, `id`). This crate does not model the rest of
/// `Credit` (payload, timing, dataset fields) -- those stay in whichever
/// higher-level crate owns the wire `Credit` type; callers project onto
/// this shape before calling [`route_credit`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RouteCredit {
    /// Caller-assigned credit identity.
    pub credit: CreditId,
    /// This credit's own session/turn correlation id (Python
    /// `x_correlation_id`). Must be non-empty.
    pub x_correlation_id: CorrelationId,
    /// The DAG parent's correlation id, if this credit is a DAG child
    /// (FORK or SPAWN). `None` for a session root's own turns.
    pub parent_correlation_id: Option<CorrelationId>,
    /// Whether this child's incoming authored branch is SPAWN. Such children
    /// own independent sticky entries; FORK children route through the parent.
    pub is_spawn: bool,
    /// Whether this is the last turn of its own session.
    pub is_final_turn: bool,
    /// Whether this (final) turn declares FORK children that need the parent's
    /// reservation. Pending SPAWN children do not extend that lifetime.
    pub has_forks: bool,
    /// A virtual orchestrator credit that never reaches a worker (Python
    /// `credit.no_request`).
    pub no_request: bool,
}

/// A `no_request` credit's synthesized terminal return.
///
/// Python builds this `CreditReturn` inline in `send_credit` but schedules
/// its delivery to the return callback on a *later* event-loop turn
/// (`execute_async`, not awaited inline) specifically to avoid re-entering
/// the caller's own in-progress dispatch while it may be holding a
/// per-correlation lock. This crate has no
/// scheduler of its own (its design is synchronous, caller-driven), so
/// [`route_credit`] returns this value instead of delivering it: the
/// *caller* is responsible for not delivering it synchronously from within
/// the same call stack that invoked `route_credit` -- e.g. push it onto a
/// queue drained on the coordinator's next loop iteration. This crate does
/// not reuse `RouterState`'s `deferred_no_request` worker-FIFO for this:
/// that container is keyed by `WorkerId` and models a different concept (a
/// worker that asked for work and found none), which has no equivalent in
/// Python at all; a `no_request` credit never touches a worker,
/// so there is no `WorkerId` to key it by.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DeferredCreditReturn {
    /// The `no_request` credit being virtually returned.
    pub credit: CreditId,
    /// The credit's own correlation id (Python delivers this return with an
    /// empty worker id string; there is no real worker to report).
    pub correlation_id: CorrelationId,
    /// Always [`CreditReturnKind::Normal`]: Python's synthesized
    /// `CreditReturn` always reports `cancelled=False, error=None`.
    pub kind: CreditReturnKind,
}

/// The result of [`route_credit`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RouteOutcome {
    /// The credit was reserved as active load on `worker` and is ready for
    /// transport dispatch.
    Dispatched {
        /// The worker the credit was routed to.
        worker: WorkerId,
    },
    /// A `no_request` credit: no worker, load-bucket, or sticky state was
    /// touched. The caller must deliver the wrapped [`DeferredCreditReturn`]
    /// through its return pipeline on a later turn, never synchronously
    /// from within the call that produced this value.
    Deferred(DeferredCreditReturn),
}

/// Route a credit to a worker and reserve it as active load, applying every
/// Python `StickyCreditRouter.send_credit` rule:
///
/// 1. Reject an absent/empty correlation identity before any state mutation,
///    plus a stricter parent-identity check this
///    crate adds — see "A stricter parent check than Python's" below.
/// 2. `no_request` credits never touch worker/sticky state.
/// 3. SPAWN children consult their own entry first, otherwise the direct
///    parent; roots consult their own entry (AgentX e4bb).
///    A dispatchable live binding wins without load selection. A registered
///    draining binding backs off rather than migrating worker-local session
///    state to another worker.
/// 4. Otherwise least-loaded selection with `(active_sessions,
///    virtual_sent_credits, last_sent_at)` tie-breaking, then stable
///    `WorkerId` order (the final identity
///    tie-break being this crate's own addition beyond Python).
/// 5. Root entry creation/rebind; nonfinal SPAWN children mint their own
///    entry, never a missing parent entry (AgentX e4bb).
/// 6. Root and SPAWN-own final-send eviction.
///
/// # A stricter parent check than Python's
///
/// Python validates only that `x_correlation_id` is present and non-empty.
/// It has **no** check on
/// `parent_correlation_id`, and a credit whose parent id equals its own id
/// routes harmlessly there: the routing key collapses to the credit's own id
/// and auto-create is skipped because `is_dag_child` is true. The
/// [`RouterError::InconsistentCorrelation`] rejection below is therefore a
/// deliberate Rust-side addition, not a port. It is kept
/// because it fails closed on a caller bug (a credit claiming to be its own
/// DAG parent, or carrying a present-but-empty parent) that no consumer can
/// legitimately produce: all three pass either `None` or a distinct parent
/// id, so relaxing it to match Python would change no reachable behavior and
/// would only widen what a caller can get wrong silently.
///
/// Reservation ([`RouterState::dispatch_credit`]) happens immediately after
/// worker selection, before any sticky bookkeeping, so a
/// [`RouterError::DuplicateCredit`] (the one realistic failure past
/// selection -- a caller bug reusing a credit id) leaves no partial sticky
/// mutation behind. Python has no equivalent failure mode (an unconditional
/// `set.add`), so this ordering has no Python precedent to preserve; it is
/// chosen here to keep this crate's stricter, fail-closed `dispatch_credit`
/// contract atomic end-to-end.
pub fn route_credit(
    state: &mut RouterState,
    credit: &RouteCredit,
    at: Tick,
) -> Result<RouteOutcome, RouterError> {
    route_credit_with(state, credit, WorkerSelection::LeastLoaded, at)
}

/// How [`route_credit_with`] chooses a worker for a credit that has no live
/// sticky binding.
///
/// Every other rule of [`route_credit`] — validation, `no_request` deferral,
/// reservation, sticky create/rebind, and root-final eviction — is shared by
/// both selections; only step 4 differs.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WorkerSelection<'a> {
    /// Python's least-loaded selection with its tie-break order (step 4).
    LeastLoaded,
    /// A placement authority outside the router has already decided the
    /// worker. The pin is never relaxed: an unregistered worker is
    /// [`RouterError::UnknownWorker`], a draining one is
    /// [`RouterError::PinnedWorkerUndispatchable`], and a live sticky binding
    /// to a different worker is [`RouterError::PinnedPlacementConflict`] —
    /// each rejected before any state mutation.
    Pinned(&'a WorkerId),
}

impl WorkerSelection<'_> {
    fn select(self, state: &RouterState) -> Result<WorkerId, RouterError> {
        match self {
            Self::LeastLoaded => select_least_loaded(state),
            Self::Pinned(worker) => {
                if !state.is_registered(worker) {
                    return Err(RouterError::UnknownWorker(worker.clone()));
                }
                if !state.is_dispatchable(worker) {
                    return Err(RouterError::PinnedWorkerUndispatchable(Box::new(
                        worker.clone(),
                    )));
                }
                Ok(worker.clone())
            }
        }
    }
}

/// [`route_credit`] with an explicit [`WorkerSelection`] for credits that
/// have no live sticky binding.
pub fn route_credit_with(
    state: &mut RouterState,
    credit: &RouteCredit,
    selection: WorkerSelection<'_>,
    at: Tick,
) -> Result<RouteOutcome, RouterError> {
    if credit.x_correlation_id.as_str().is_empty() {
        return Err(RouterError::EmptyCorrelationId);
    }
    if let Some(parent) = &credit.parent_correlation_id
        && (parent.as_str().is_empty() || *parent == credit.x_correlation_id)
    {
        return Err(RouterError::InconsistentCorrelation(
            credit.x_correlation_id.clone(),
        ));
    }

    if credit.no_request {
        return Ok(RouteOutcome::Deferred(DeferredCreditReturn {
            credit: credit.credit,
            correlation_id: credit.x_correlation_id.clone(),
            kind: CreditReturnKind::Normal,
        }));
    }

    let is_dag_child = credit.parent_correlation_id.is_some();
    let is_spawn_child = is_dag_child && credit.is_spawn;
    let has_own_entry =
        is_spawn_child && state.sticky_root_worker(&credit.x_correlation_id).is_some();
    let routing_key = if has_own_entry {
        credit.x_correlation_id.clone()
    } else {
        credit
            .parent_correlation_id
            .clone()
            .unwrap_or_else(|| credit.x_correlation_id.clone())
    };

    let existing_worker = state.sticky_root_worker(&routing_key).cloned();
    let sticky_hit = existing_worker
        .as_ref()
        .is_some_and(|w| state.is_dispatchable(w));
    if !sticky_hit
        && let Some(bound) = existing_worker.as_ref()
        && state.is_registered(bound)
    {
        // The owner is draining, but it still holds the session's worker-local
        // continuation state. Back off without touching the binding or load;
        // selecting another worker would make the continuation impossible to
        // materialize there.
        return Err(RouterError::PinnedWorkerUndispatchable(Box::new(
            bound.clone(),
        )));
    }

    let worker = if let Some(bound) = existing_worker.clone().filter(|_| sticky_hit) {
        if let WorkerSelection::Pinned(pinned) = selection
            && *pinned != bound
        {
            return Err(RouterError::PinnedPlacementConflict(Box::new(
                crate::routing::error::PinnedPlacementConflict {
                    correlation_id: routing_key,
                    pinned: pinned.clone(),
                    bound,
                },
            )));
        }
        bound
    } else {
        selection.select(state)?
    };

    let reservation = CreditReservation {
        worker: worker.clone(),
        credit: credit.credit,
        correlation_id: credit.x_correlation_id.clone(),
        dispatched_at: at,
    };
    state.dispatch_credit(reservation)?;

    if !sticky_hit && (!credit.is_final_turn || credit.has_forks) {
        if existing_worker.is_none() && !is_dag_child {
            // New session root: pin it to the worker just selected.
            state.bind_sticky_root(routing_key.clone(), worker.clone())?;
            state.increment_active_sessions(&worker)?;
        } else if existing_worker.is_some() {
            // A stale entry existed (its worker is no longer registered):
            // repair it onto the worker just selected. Cannot be a DAG
            // child auto-create case (the `else` covers "entry exists").
            state.rebind_sticky_root(&routing_key, worker.clone())?;
            state.increment_active_sessions(&worker)?;
        }
        // else: DAG child with no existing parent entry -- do not
        // auto-create; falls through to plain
        // least-loaded with no sticky side effect.
    }

    if is_spawn_child && !has_own_entry && (!credit.is_final_turn || credit.has_forks) {
        state.bind_sticky_root(credit.x_correlation_id.clone(), worker.clone())?;
        state.increment_active_sessions(&worker)?;
    }

    if credit.is_final_turn && (!is_dag_child || is_spawn_child) {
        // Roots and SPAWN children own separate entries. A final single-turn
        // SPAWN child that inherited a parent never releases that parent.
        let own_key = &credit.x_correlation_id;
        if let Some(entry_worker) = state.sticky_root_worker(own_key).cloned() {
            state.set_parent_final_seen(own_key)?;
            let refcount = state.decrement_sticky_refcount(own_key)?;
            if refcount == 0 && !credit.has_forks {
                state.remove_sticky_root(own_key);
                // The session is given back to the worker it was COUNTED
                // against (the entry's owner), never to whoever this turn
                // happened to route to: when the pinned worker is gone the
                // two differ, and decrementing the live one drives it to -1
                // -- and `active_sessions` leads the tie-break key, so that
                // worker would then win every tie for the rest of the run.
                //
                // Tolerant of an owner that is no longer registered, exactly
                // as Python's `if load is not None` is. That state cannot arise through
                // this crate's public API today — `RouterState::worker_loss`
                // evicts every root a worker owned in the same step — but the
                // `?` this replaced propagated AFTER the credit had already
                // been reserved on a live worker and the root already removed,
                // so the one shape that could reach it (a final, fork-free
                // turn whose entry points at a departed worker, which skips
                // the rebind branch above) failed `route_credit` in a
                // half-applied state. Degrading to "skip the decrement" is
                // both Python's behavior and the only outcome that leaves the
                // accounting self-consistent.
                match state.decrement_active_sessions(&entry_worker) {
                    Ok(()) | Err(RouterError::UnknownWorker(_)) => {}
                    Err(other) => return Err(other),
                }
            }
            // else: has_forks kept the entry alive so register_child_routing
            // can still find it, or refcount > 0 means other forks/DAG
            // children still hold a reservation on it.
        }
        // else: this root's final turn never had a sticky entry (e.g. a
        // single-turn conversation, which never runs the creation branch
        // above since `is_final_turn && !has_forks` is false there) --
        // nothing to evict.
    }

    Ok(RouteOutcome::Dispatched { worker })
}

/// Release a root session's own sticky reservation when its owner retires it
/// before routing a final turn: an agent session that ends early, or a
/// session cancelled or aborted mid-flight.
///
/// This is exactly the root-final-turn release [`route_credit`] performs,
/// for a session whose final turn will never be routed; without it the
/// binding — and the `active_sessions` it holds against its worker, which
/// leads the least-loaded tie-break — would outlive the session for the rest
/// of the run. Returns the worker the session was pinned to when this call
/// evicted the binding, so the caller can release that worker's own
/// session-scoped transport state. `None` means nothing was bound (a
/// single-turn session, or one whose final turn already released it) or that
/// FORK children still hold the entry, which they release themselves.
pub fn close_session(
    state: &mut RouterState,
    root: &CorrelationId,
) -> Result<Option<WorkerId>, RouterError> {
    let Some(worker) = state.sticky_root_worker(root).cloned() else {
        return Ok(None);
    };
    if state.parent_final_seen(root)? {
        return Ok(None);
    }
    state.set_parent_final_seen(root)?;
    if state.decrement_sticky_refcount(root)? > 0 {
        return Ok(None);
    }
    state.remove_sticky_root(root);
    match state.decrement_active_sessions(&worker) {
        Ok(()) | Err(RouterError::UnknownWorker(_)) => {}
        Err(other) => return Err(other),
    }
    Ok(Some(worker))
}

/// Least-loaded selection with Python's exact tie-break priority order,
/// reached only when [`route_credit`] found no live sticky hit.
///
/// Cost is `O(log D + k)`: an ordered-index lookup for the minimum load
/// (`D` = occupied load levels), then one pass over the `k` candidates in
/// that bucket alone, each reading its tie-break key straight off the
/// bucket entry -- no per-candidate lookup. Looking a candidate's key back
/// up by slot instead would be `O(k log W)`; measured, that is *slower* than
/// the O(W) full-population scan once `k` approaches `W` (`Arc<str>`
/// binary-search comparisons dominate). Carrying the key in the
/// bucket entry is what makes this genuinely `O(log D + k)` with nothing
/// proportional to the total worker count `W`. Python's equivalent is
/// `O(1) + O(k)`.
fn select_least_loaded(state: &RouterState) -> Result<WorkerId, RouterError> {
    let Some(min_load) = state.min_load() else {
        return Err(RouterError::NoDispatchableWorkers);
    };
    // `tiebreak_candidates_at_load` yields borrowed ids straight out of the
    // minimum-load bucket, which is kept in ascending `WorkerId` order, so
    // this scans candidates lowest-id-first. Using strict `<` keeps the
    // first (lowest-`WorkerId`) candidate on an exact tie across all three
    // Python tie-break keys -- this crate's own deterministic addition
    // beyond Python's implementation-defined set iteration order for a true
    // tie.
    let mut best: Option<(&WorkerId, (u32, u64, Tick))> = None;
    for (candidate, key) in state.tiebreak_candidates_at_load(min_load) {
        let is_better = match &best {
            None => true,
            Some((_, best_key)) => key < *best_key,
        };
        if is_better {
            best = Some((candidate, key));
        }
    }
    // `min_load` is `Some`, so at least one worker is at that load.
    let (worker, _) = best.ok_or(RouterError::NoDispatchableWorkers)?;
    Ok(worker.clone())
}

// =====================================================================
// FORK refcount registration / release / orphan cleanup
//
// NO PRODUCTION CONSUMER TODAY -- retained deliberately.
//
// None of the three functions below is called outside this crate's own
// tests. The local executor adapter passes `parent_correlation_id: None` /
// `has_forks: false`; graph placement never needs them (whole-trace
// placement co-locates a trace's children structurally, so there is nothing
// to refcount); and the distributed controller's issuer hardcodes
// `parent_correlation_id: None` / `has_forks: false` too, because it only
// ever produces flat root/continuation turns off a sequential conversation
// cursor. Worker-group execution of controller-issued credits IS built for
// both run shapes now — scheduled (`credit_work` in the engine runtime) and
// graph/DAG (`graph_credit_work` in the engine runtime) — and a graph run IS
// admitted to controller-owned routing. It still produces nothing to
// refcount: a graph credit places one WHOLE authored trace, its entire lowered
// DAG, on one worker group atomically, exactly as `CyclingGraphTraceSource`
// and `PartitionedGraphTraceSource` already do, so every credit is a flat
// single-turn root with `has_forks: false`. Driving this refcount for real
// needs per-DAG-node placement — a DAG-shaped controller issuer built from
// scratch, not wiring into an existing one.
//
// They are kept because they are a direct, tested port of named Python
// policy that the already-landed distributed
// wire contract is shaped to use. The alternative is re-porting and
// re-reviewing the identical parity semantics later.
// =====================================================================

/// Outcome of [`register_child_routing`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RegisterChildOutcome {
    /// The parent had a live sticky entry; its refcount is now `refcount`.
    Registered {
        /// The parent's refcount after this increment.
        refcount: u32,
    },
    /// The parent had no sticky entry. Not an error
    /// (log a warning and continue): the caller
    /// should log a warning and dispatch the child via ordinary
    /// least-loaded selection; it will not co-locate with the parent.
    NoParentEntry,
}

/// Increment a parent's sticky-routing refcount before dispatching a DAG
/// child, so the parent's entry survives past its own final turn until
/// every child has terminated.
pub fn register_child_routing(
    state: &mut RouterState,
    parent_correlation_id: &CorrelationId,
) -> RegisterChildOutcome {
    match state.increment_sticky_refcount(parent_correlation_id) {
        Ok(refcount) => RegisterChildOutcome::Registered { refcount },
        Err(_) => RegisterChildOutcome::NoParentEntry,
    }
}

/// Decrement a parent's sticky-routing refcount when a DAG child session
/// terminates. Evicts the entry if the refcount reaches zero and the
/// parent's own final turn has already been observed.
/// A no-op if the parent has no sticky entry.
pub fn release_child_routing(
    state: &mut RouterState,
    parent_correlation_id: &CorrelationId,
) -> Result<(), RouterError> {
    if state.sticky_root_worker(parent_correlation_id).is_none() {
        return Ok(());
    }
    let refcount = state.decrement_sticky_refcount(parent_correlation_id)?;
    if refcount == 0
        && state.parent_final_seen(parent_correlation_id)?
        && let Some(worker) = state.remove_sticky_root(parent_correlation_id)
    {
        state.decrement_active_sessions(&worker)?;
    }
    Ok(())
}

/// Force-pop a sticky entry retained for FORK children that never
/// registered, e.g. because every expected child failed before it could
/// call [`register_child_routing`]. Safe no-op unless the parent's final
/// turn has been observed AND the refcount is already `<= 0` -- i.e. it
/// only fires when nothing else is going to evict the entry through the
/// normal paths. Returns whether it evicted
/// anything.
pub fn evict_unclaimed_sticky(
    state: &mut RouterState,
    parent_correlation_id: &CorrelationId,
) -> Result<bool, RouterError> {
    let Some(worker) = state.sticky_root_worker(parent_correlation_id).cloned() else {
        return Ok(false);
    };
    if !state.parent_final_seen(parent_correlation_id)?
        || state.sticky_refcount(parent_correlation_id)? > 0
    {
        return Ok(false);
    }
    state.remove_sticky_root(parent_correlation_id);
    state.decrement_active_sessions(&worker)?;
    Ok(true)
}

// =====================================================================
// Settlement
// =====================================================================

/// Outcome of [`settle_credit`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SettleOutcome {
    /// The credit had an active reservation, now removed from load
    /// accounting.
    Settled(CreditReservation),
    /// No active reservation existed for this credit on this worker --
    /// either it was already settled, or a return arrived for an id this
    /// crate never dispatched to this worker. Python logs this as an error
    /// ("already 0") and does not go negative;
    /// this crate reports it as a typed outcome instead of underflowing or
    /// panicking. The caller should surface it as
    /// [`CreditReturnKind::Duplicate`].
    AlreadySettled,
}

/// Settle (remove) an active credit reservation exactly once, regardless of
/// which terminal kind (normal/failed/cancelled) the caller is reporting --
/// the accounting removal is identical for all three; only the
/// [`CreditReturnKind`] the caller attaches to its own event differs.
/// [`CreditReturnKind::WorkerLoss`] never reaches this function; it is
/// produced exclusively by [`worker_loss`]/[`sweep_stale_workers`], which
/// remove the worker (and therefore every credit it owned) in one step.
/// Clears any pending cancellation flag for the credit id, matching
/// [`crate::routing::state::RouterState::clear_cancelled`]'s "once its return has
/// been observed" contract.
pub fn settle_credit(
    state: &mut RouterState,
    worker: &WorkerId,
    credit: CreditId,
) -> Result<SettleOutcome, RouterError> {
    let outcome = match state.settle_credit(worker, credit)? {
        Some(reservation) => SettleOutcome::Settled(reservation),
        None => SettleOutcome::AlreadySettled,
    };
    state.clear_cancelled(credit);
    Ok(outcome)
}

// =====================================================================
// Worker lifecycle
// =====================================================================

/// What [`worker_ready`] did with a worker's readiness announcement.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WorkerReadyOutcome {
    /// The worker was newly admitted to the routing pool.
    Registered,
    /// The worker was already registered; the announcement was a no-op.
    AlreadyRegistered,
    /// The announcement was **refused**: this worker's loss has already been
    /// reported as terminal, so it must not rejoin routing. The caller should
    /// log this and carry on — it is a refusal, not a run-failing error.
    RefusedTerminallyLost,
}

/// Register a worker as ready for dispatch, idempotently.
///
/// Python's `_register_worker` silently no-ops a
/// duplicate `WorkerReady`. [`RouterState::register_worker`] is
/// deliberately fail-closed instead (an explicit container contract: a
/// duplicate registration is a typed error, not a silent
/// no-op). This function reconciles the two: it is the policy-level
/// idempotent entry point Python's contract describes, built by treating
/// [`RouterError::DuplicateWorker`] from the container as success rather
/// than propagating it. Any other error still propagates.
///
/// # A terminally-lost worker is refused, not re-admitted
///
/// Python refuses a dispatchable announcement from a worker already in
/// `_terminally_lost_workers`, for the reason Python states: that worker's
/// sticky bindings have been discarded and its loss has already been
/// reported, so a late announcement cannot safely restore it to routing. The
/// consequence is
/// heavier here than in Python. This crate's fail-fast divergence has, by
/// the time such an announcement could arrive, already emitted a terminal
/// [`CreditReturnKind::WorkerLoss`] for every credit that worker held — so a
/// silent rejoin would resume dispatching to a worker whose work the run has
/// already accounted as failed.
///
/// Reported as an outcome rather than a [`RouterError`] deliberately: a
/// stale announcement is an ordinary race on any real transport (evict, then
/// a `Connected` frame that was already in flight arrives), and a caller
/// draining an event lane must not treat it as a fatal condition. The
/// closest existing precedent, [`RouterError::DuplicateWorker`], is a
/// *container* contract this very function already converts into success.
pub fn worker_ready(
    state: &mut RouterState,
    worker: WorkerId,
    at: Tick,
) -> Result<WorkerReadyOutcome, RouterError> {
    if state.is_terminally_lost(&worker) {
        return Ok(WorkerReadyOutcome::RefusedTerminallyLost);
    }
    match state.register_worker(worker, at) {
        Ok(()) => Ok(WorkerReadyOutcome::Registered),
        Err(RouterError::DuplicateWorker(_)) => Ok(WorkerReadyOutcome::AlreadyRegistered),
        Err(other) => Err(other),
    }
}

/// What was reclaimed and reported when a worker was removed.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WorkerLossReport {
    /// The removed worker.
    pub worker: WorkerId,
    /// Terminal [`CreditReturnKind::WorkerLoss`] returns for every credit
    /// that was active on the worker -- the fail-fast divergence
    /// from Python's warn-and-drop.
    pub terminal_returns: Vec<CreditReturnEvent>,
    /// Sticky roots the worker owned, now evicted.
    pub evicted_sticky_roots: Vec<CorrelationId>,
    /// Whether the caller should log this loss as an anomalous condition.
    ///
    /// True when the worker owned active credits or sticky state AND the run
    /// is not in teardown — i.e. neither a cancellation drain window is open
    /// nor the run's credits are already complete. Python gates its loss
    /// determination on exactly that pair
    /// (`not self._cancellation_pending and not self._credits_complete`) and
    /// its orphaned-session warning on the same pair: losing a worker that
    /// still holds work is expected during a cancellation sweep *and* during an
    /// ordinary end-of-run teardown, and is a bug in neither.
    ///
    /// This flag never changes that the credits still fail fast.
    pub anomalous: bool,
}

/// Remove a worker and reclaim everything it owned, producing a terminal
/// failure event for every credit that was active on it and evicting every
/// sticky root it owned. This is the worker-removal path used by both
/// an explicit shutdown/unregister and [`sweep_stale_workers`]; an admitted
/// incarnation *replacement* reclaims through the same core via
/// [`worker_incarnation_replaced`], which deliberately skips the
/// terminally-lost marking so the successor may rejoin.
///
/// A no-op (empty report, `anomalous: false`) if the worker was never
/// registered or was already removed -- safe to report loss more than
/// once.
///
/// # Graceful shutdown is not given a second, non-lossy arm
///
/// Python's `_unregister_worker` takes `in_flight_credits_are_lost`, passed
/// `False` for a `WorkerShutdown`, which narrows "active work" to sticky
/// sessions only. That parameter changes **nothing but the `lost_active_work`
/// boolean** — Python drops the worker's in-flight credits identically either
/// way — so its Rust equivalent is exactly the
/// [`WorkerLossReport::anomalous`] gate, which the teardown pair already
/// suppresses for both graceful shapes a consumer can actually reach: an
/// end-of-run retirement (`credits_complete`) and a cancellation drain (the
/// cancellation window). A dedicated graceful arm would add a parameter that
/// no reachable call site could set differently from what those two gates
/// already decide. The terminal kind stays
/// [`CreditReturnKind::WorkerLoss`] in every case, which is this crate's
/// documented fail-fast divergence, not an artifact of the missing arm.
pub fn worker_loss(state: &mut RouterState, worker: &WorkerId, at: Tick) -> WorkerLossReport {
    let report = reclaim_worker(state, worker, at);
    if report.anomalous {
        // Python marks terminally lost on exactly this condition, so a later
        // announcement from this worker is refused by `worker_ready` rather
        // than silently restoring it to routing after its credits have been
        // failed.
        state.mark_terminally_lost(worker.clone());
    }
    report
}

/// The reclamation core shared by [`worker_loss`] and
/// [`worker_incarnation_replaced`]: remove the worker, mint a terminal
/// [`CreditReturnKind::WorkerLoss`] return for every credit it held, and
/// evict every sticky root it owned, classifying the loss as anomalous on
/// exactly Python's gate (owned work outside a teardown window). What the
/// two callers do with that classification differs, so the marking decision
/// stays with them.
fn reclaim_worker(state: &mut RouterState, worker: &WorkerId, at: Tick) -> WorkerLossReport {
    let teardown_expected = state.is_teardown_expected(at);
    let outcome = state.worker_loss(worker);
    let had_owned_state =
        !outcome.active_credits.is_empty() || !outcome.evicted_sticky_roots.is_empty();
    let terminal_returns = outcome
        .active_credits
        .iter()
        .map(|reservation| CreditReturnEvent {
            worker: worker.clone(),
            credit: reservation.credit,
            kind: CreditReturnKind::WorkerLoss,
            at,
            context_overflow: false,
            completion_error: crate::routing::events::CompletionEvidence::Unreported,
            end_conversation_on_truncation: false,
        })
        .collect();
    let anomalous = had_owned_state && !teardown_expected;
    WorkerLossReport {
        worker: worker.clone(),
        terminal_returns,
        evicted_sticky_roots: outcome.evicted_sticky_roots,
        anomalous,
    }
}

/// Reclaim everything a **replaced incarnation** of a worker held, without
/// retiring the worker's routing identity.
///
/// This is the credit-routing half of the distributed re-admission recovery
/// contract: when a restarted
/// incarnation of the same planned member re-admits (a Kubernetes JobSet pod
/// replacement, a SLURM rank re-exec), admission fences the predecessor's
/// transport instance out of the admitted registry *permanently* at
/// preparation time. Every credit the predecessor still holds is
/// uncompletable from that instant — the fenced process's frames no longer
/// pass instance attribution — so this transition fails them fast with a
/// terminal [`CreditReturnKind::WorkerLoss`] each and evicts the sticky roots
/// the predecessor owned, exactly as [`worker_loss`] does and exactly as this
/// crate's documented fail-fast divergence requires.
///
/// The one deliberate difference from [`worker_loss`] is that the worker is
/// NOT marked terminally lost: the successor is a legitimate new incarnation
/// of the same member reclaiming its own slot, and its readiness
/// announcement must re-register the routing identity through
/// [`worker_ready`] rather than be refused. Until that announcement arrives
/// the worker is simply unregistered — unroutable, unsweepable, and
/// answering any late frame of the fenced incarnation with the caller's
/// ordinary unregistered-sender handling. An unknown or already-removed
/// worker reclaims nothing (an empty, non-anomalous report), so publishing a
/// replacement more than once is safe.
pub fn worker_incarnation_replaced(
    state: &mut RouterState,
    worker: &WorkerId,
    at: Tick,
) -> WorkerLossReport {
    reclaim_worker(state, worker, at)
}

/// How a periodic stale sweep should behave, beyond the bare staleness
/// cutoff.
///
/// All three fields are in the **caller's own tick unit** and only make sense
/// for a clock-backed caller; see [`sweep_stale_workers`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StaleSweepPolicy {
    /// Silence past which a worker becomes a stale candidate.
    pub stale_after_ticks: u64,
    /// Gap since the previous sweep beyond which this sweep forgives the
    /// round entirely, because the delay is evidence that the router's own
    /// loop stalled rather than that every worker died at once. `None` disables the guard, which is only
    /// appropriate for a caller with no periodic schedule to be late against.
    pub max_sweep_gap_ticks: Option<u64>,
    /// Consecutive sweeps a worker must be observed stale on before it is
    /// evicted.
    /// `1` evicts on the first sweep.
    pub confirmations: u32,
}

impl StaleSweepPolicy {
    /// Two-strike confirmation and a delayed-sweep guard at
    /// `sweep_interval_ticks * delay_factor`, applied to the caller's own
    /// sweep interval rather than to the
    /// staleness cutoff, because what the guard detects is a late *tick*, not
    /// a long silence.
    #[must_use]
    pub fn periodic(stale_after_ticks: u64, sweep_interval_ticks: u64, delay_factor: u64) -> Self {
        Self {
            stale_after_ticks,
            max_sweep_gap_ticks: Some(sweep_interval_ticks.saturating_mul(delay_factor)),
            confirmations: 2,
        }
    }
}

/// Why a stale sweep evicted nobody without even looking.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StaleSweepSkipped {
    /// The run is tearing down (cancellation drain in flight, or credits
    /// already complete). Workers legitimately stop talking then, and
    /// evicting during teardown would report a normal shutdown as a loss.
    Teardown,
    /// This sweep's own tick was late, so staleness measured by this loop is
    /// not trustworthy.
    DelayedByOwnLoop {
        /// Observed gap since the previous sweep.
        gap_ticks: u64,
    },
}

/// What one call to [`sweep_stale_workers`] did.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct StaleSweepOutcome {
    /// Workers evicted this sweep, each through the same [`worker_loss`] path
    /// as an explicit unregister, in deterministic `WorkerId` order.
    pub evicted: Vec<WorkerLossReport>,
    /// Workers past the cutoff that were *not* evicted because they have not
    /// yet been observed stale on enough consecutive sweeps. Reported so a
    /// caller can log a suspicion before it becomes a removal.
    pub suspected: Vec<WorkerId>,
    /// Set when the sweep declined to evaluate staleness at all.
    pub skipped: Option<StaleSweepSkipped>,
}

/// Run one periodic liveness sweep: evict every worker confirmed silent for
/// longer than `policy.stale_after_ticks`, through the exact same
/// [`worker_loss`] path as an explicit unregister.
///
/// Three guards run before any eviction, each matching the canonical
/// Python sweep task, and each preventing a failure
/// mode a first-sweep, unguarded eviction actually produces:
///
/// 1. **Teardown suppression**. A sweep that
///    fires while a cancellation is draining or after the run's credits are
///    complete evicts nothing: workers legitimately stop proving liveness
///    then, and the sweep would report an orderly shutdown as a worker loss.
///    The previous-sweep marker is cleared at the same time so a resumed
///    sweep does not read the suppressed span as a stalled loop.
/// 2. **Delayed-sweep guard**. Staleness here is
///    silence measured by *this* loop, so a stall in the router's own loop
///    makes the entire pool look stale simultaneously even though every
///    worker is alive and heartbeating. A sweep whose gap exceeds
///    `policy.max_sweep_gap_ticks` forgives the round and drops accumulated
///    strikes.
/// 3. **N-strike confirmation**. A worker must
///    be past the cutoff on `policy.confirmations` consecutive sweeps. This
///    router has no process ground truth (it runs in a different process than
///    any service watchdog), so persistence across independent sweeps is the
///    closest in-process approximation — and it matters more here than in
///    Python, because this port terminates every credit an evicted worker
///    held rather than reassigning them.
///
/// # The caller must supply time-like ticks
///
/// [`Tick`] is an opaque monotonic ordinal everywhere else in this crate —
/// ordering only — and callers may mint it from a plain sequence counter, as
/// the local executor and graph trace-placement adapters both do. This
/// function, the [`RouterState::stale_workers`] it wraps, and
/// [`RouterState::begin_stale_sweep`] are the exception: they compare
/// *differences between* ticks against thresholds, so the caller's ordinal
/// differences must be meaningful as elapsed time. Only a clock-backed tick
/// qualifies. Handing this an ordinal counter produces nonsense evictions
/// with no error. See [`Tick`]'s own documentation.
pub fn sweep_stale_workers(
    state: &mut RouterState,
    now: Tick,
    policy: &StaleSweepPolicy,
) -> StaleSweepOutcome {
    if state.is_teardown_expected(now) {
        state.suppress_stale_sweep();
        return StaleSweepOutcome {
            skipped: Some(StaleSweepSkipped::Teardown),
            ..StaleSweepOutcome::default()
        };
    }
    if let Some(max_gap_ticks) = policy.max_sweep_gap_ticks
        && let StaleSweepAdmission::DelayedByOwnLoop { gap_ticks } =
            state.begin_stale_sweep(now, max_gap_ticks)
    {
        return StaleSweepOutcome {
            skipped: Some(StaleSweepSkipped::DelayedByOwnLoop { gap_ticks }),
            ..StaleSweepOutcome::default()
        };
    }

    let candidates = state.stale_workers(now, policy.stale_after_ticks);
    let confirmed = state.confirm_stale_candidates(&candidates, policy.confirmations);
    let suspected = candidates
        .into_iter()
        .filter(|worker| state.has_stale_strike(worker))
        .collect();
    let evicted = confirmed
        .into_iter()
        .map(|worker| worker_loss(state, &worker, now))
        .collect();
    StaleSweepOutcome {
        evicted,
        suspected,
        skipped: None,
    }
}

/// Request cancellation of exactly one active credit, leaving the run and
/// every other credit untouched. Returns the worker holding it, or `None` when
/// no worker holds it any more (it already settled). One hash lookup per
/// worker, never a scan of every active credit.
pub fn cancel_credit(state: &mut RouterState, credit: CreditId) -> Option<WorkerId> {
    let owner = state
        .worker_ids()
        .find(|worker| state.holds_credit(worker, credit))
        .cloned()?;
    state.mark_cancelled(credit);
    Some(owner)
}

/// Mark the run's cancellation drain window open and return a deterministic
/// `(worker, credit_ids)` snapshot of every credit currently active,
/// grouped by worker, for the caller to turn into `CancelCredits` transport
/// messages (`cancel_all_credits`). Also marks
/// every snapshotted credit id as cancellation-requested
/// ([`RouterState::mark_cancelled`]) so a subsequent [`settle_credit`] call
/// for one of them can be reported as a cancelled return.
///
/// `drain_ticks` bounds how long the resulting suppression lasts; see
/// [`RouterState::request_cancellation`] for why the window is bounded
/// rather than latched, and for the tick-unit contract it imposes. Python
/// opens the same window first thing in `cancel_all_credits` and for the same
/// reason: so a worker that
/// unregisters mid-drain is not reported as a loss.
///
/// Workers and their credit ids are both sorted so the same run produces
/// the same snapshot order every time, even though `RouterState` stores
/// both in hash containers internally.
pub fn cancel_all_credits(
    state: &mut RouterState,
    at: Tick,
    drain_ticks: u64,
) -> Vec<(WorkerId, Vec<CreditId>)> {
    state.request_cancellation(at, drain_ticks);
    let mut workers: Vec<WorkerId> = state.worker_ids().cloned().collect();
    workers.sort();

    let mut snapshot = Vec::new();
    for worker in workers {
        let credit_ids = state.active_credit_ids(&worker).unwrap_or_default();
        if credit_ids.is_empty() {
            continue;
        }
        for &credit_id in &credit_ids {
            state.mark_cancelled(credit_id);
        }
        snapshot.push((worker, credit_ids));
    }
    snapshot
}

#[cfg(test)]
mod tests {
    use super::*;

    fn credit(
        id: u64,
        x_correlation_id: &str,
        parent_correlation_id: Option<&str>,
        is_final_turn: bool,
        has_forks: bool,
    ) -> RouteCredit {
        RouteCredit {
            is_spawn: false,
            credit: CreditId(id),
            x_correlation_id: CorrelationId::from(x_correlation_id),
            parent_correlation_id: parent_correlation_id.map(CorrelationId::from),
            is_final_turn,
            has_forks,
            no_request: false,
        }
    }

    fn root_turn(id: u64, x_correlation_id: &str, is_final_turn: bool) -> RouteCredit {
        credit(id, x_correlation_id, None, is_final_turn, false)
    }

    fn two_workers(state: &mut RouterState) -> (WorkerId, WorkerId) {
        let a = WorkerId::from("worker-a");
        let b = WorkerId::from("worker-b");
        state.register_worker(a.clone(), Tick(0)).unwrap();
        state.register_worker(b.clone(), Tick(0)).unwrap();
        (a, b)
    }

    fn spawn_turn(id: u64, own: &str, parent: &str, is_final: bool) -> RouteCredit {
        let mut turn = credit(id, own, Some(parent), is_final, false);
        turn.is_spawn = true;
        turn
    }

    #[test]
    fn spawn_own_binding_wins_and_final_send_releases_only_its_own_reservation() {
        let mut state = RouterState::new();
        let (a, b) = two_workers(&mut state);
        route_credit(&mut state, &root_turn(1, "parent", false), Tick(1)).unwrap();
        settle_credit(&mut state, &a, CreditId(1)).unwrap();
        route_credit(
            &mut state,
            &spawn_turn(2, "child", "parent", false),
            Tick(2),
        )
        .unwrap();
        settle_credit(&mut state, &a, CreditId(2)).unwrap();
        assert_eq!(state.active_sessions(&a).unwrap(), 2);
        assert_eq!(
            state.sticky_root_worker(&CorrelationId::from("child")),
            Some(&a)
        );

        route_credit(&mut state, &root_turn(3, "parent", true), Tick(3)).unwrap();
        settle_credit(&mut state, &a, CreditId(3)).unwrap();
        assert_eq!(state.active_sessions(&a).unwrap(), 1);
        route_credit(&mut state, &root_turn(4, "parent", false), Tick(4)).unwrap();
        settle_credit(&mut state, &b, CreditId(4)).unwrap();
        assert_eq!(
            state.sticky_root_worker(&CorrelationId::from("parent")),
            Some(&b)
        );

        let continuation = route_credit(
            &mut state,
            &spawn_turn(5, "child", "parent", false),
            Tick(5),
        )
        .unwrap();
        assert_eq!(continuation, RouteOutcome::Dispatched { worker: a.clone() });
        settle_credit(&mut state, &a, CreditId(5)).unwrap();
        assert_eq!(state.active_sessions(&a).unwrap(), 1);
        route_credit(&mut state, &spawn_turn(6, "child", "parent", true), Tick(6)).unwrap();
        settle_credit(&mut state, &a, CreditId(6)).unwrap();
        assert_eq!(state.active_sessions(&a).unwrap(), 0);
        assert!(
            state
                .sticky_root_worker(&CorrelationId::from("child"))
                .is_none()
        );
        assert_eq!(
            state.sticky_root_worker(&CorrelationId::from("parent")),
            Some(&b)
        );
        route_credit(&mut state, &root_turn(7, "parent", true), Tick(7)).unwrap();
        settle_credit(&mut state, &b, CreditId(7)).unwrap();
        assert_eq!(state.active_sessions(&b).unwrap(), 0);
    }

    #[test]
    fn rootless_spawn_children_pin_own_sessions_without_minting_a_parent_entry() {
        let mut state = RouterState::new();
        let (a, b) = two_workers(&mut state);
        let first = route_credit(
            &mut state,
            &spawn_turn(1, "first", "absent", false),
            Tick(1),
        )
        .unwrap();
        let second = route_credit(
            &mut state,
            &spawn_turn(2, "second", "absent", false),
            Tick(2),
        )
        .unwrap();
        assert_eq!(first, RouteOutcome::Dispatched { worker: a.clone() });
        assert_eq!(second, RouteOutcome::Dispatched { worker: b.clone() });
        assert!(
            state
                .sticky_root_worker(&CorrelationId::from("absent"))
                .is_none()
        );
        assert_eq!(state.active_sessions(&a).unwrap(), 1);
        assert_eq!(state.active_sessions(&b).unwrap(), 1);
        assert_eq!(
            close_session(&mut state, &CorrelationId::from("first")).unwrap(),
            Some(a.clone())
        );
        assert_eq!(
            close_session(&mut state, &CorrelationId::from("second")).unwrap(),
            Some(b.clone())
        );
        assert_eq!(state.active_sessions(&a).unwrap(), 0);
        assert_eq!(state.active_sessions(&b).unwrap(), 0);
    }

    #[test]
    fn final_single_turn_spawn_never_releases_its_live_parent() {
        let mut state = RouterState::new();
        let (a, _) = two_workers(&mut state);
        route_credit(&mut state, &root_turn(1, "parent", false), Tick(1)).unwrap();
        let child = route_credit(
            &mut state,
            &spawn_turn(2, "single", "parent", true),
            Tick(2),
        )
        .unwrap();
        assert_eq!(child, RouteOutcome::Dispatched { worker: a.clone() });
        assert_eq!(state.active_sessions(&a).unwrap(), 1);
        assert_eq!(
            state.sticky_root_worker(&CorrelationId::from("parent")),
            Some(&a)
        );
        assert!(
            state
                .sticky_root_worker(&CorrelationId::from("single"))
                .is_none()
        );
    }

    #[test]
    fn nested_spawn_child_pins_through_its_own_entry_and_outlives_both_ancestors() {
        // A SPAWN child of a SPAWN child binds its own entry on the intermediate
        // child's worker, then keeps it after the parent and the intermediate
        // child both release theirs. Confirms the upstream d1f80b6f nested-SPAWN
        // case through the native transition path.
        let mut state = RouterState::new();
        let (a, _b) = two_workers(&mut state);
        route_credit(&mut state, &root_turn(1, "parent", false), Tick(1)).unwrap();
        settle_credit(&mut state, &a, CreditId(1)).unwrap();
        route_credit(
            &mut state,
            &spawn_turn(2, "child", "parent", false),
            Tick(2),
        )
        .unwrap();
        settle_credit(&mut state, &a, CreditId(2)).unwrap();
        route_credit(
            &mut state,
            &spawn_turn(3, "grandchild", "child", false),
            Tick(3),
        )
        .unwrap();
        settle_credit(&mut state, &a, CreditId(3)).unwrap();
        assert_eq!(state.active_sessions(&a).unwrap(), 3);

        // Parent final releases only the parent entry.
        route_credit(&mut state, &root_turn(4, "parent", true), Tick(4)).unwrap();
        settle_credit(&mut state, &a, CreditId(4)).unwrap();
        assert_eq!(state.active_sessions(&a).unwrap(), 2);
        assert!(
            state
                .sticky_root_worker(&CorrelationId::from("parent"))
                .is_none()
        );

        // Intermediate child final releases only its own entry; the grandchild
        // stays pinned to its own entry on the same worker.
        route_credit(&mut state, &spawn_turn(5, "child", "parent", true), Tick(5)).unwrap();
        settle_credit(&mut state, &a, CreditId(5)).unwrap();
        assert_eq!(state.active_sessions(&a).unwrap(), 1);
        assert_eq!(
            state.sticky_root_worker(&CorrelationId::from("grandchild")),
            Some(&a)
        );

        route_credit(
            &mut state,
            &spawn_turn(6, "grandchild", "child", true),
            Tick(6),
        )
        .unwrap();
        settle_credit(&mut state, &a, CreditId(6)).unwrap();
        assert_eq!(state.active_sessions(&a).unwrap(), 0);
        assert!(
            state
                .sticky_root_worker(&CorrelationId::from("grandchild"))
                .is_none()
        );
    }

    #[test]
    fn worker_loss_repins_a_spawn_child_once_and_releases_on_its_final_send() {
        // After the pinned worker is lost, the child's next nonfinal turn must
        // create exactly one new own entry, and its final send must return the
        // session count to zero. The loss report names the evicted child.
        let mut state = RouterState::new();
        let (a, b) = two_workers(&mut state);
        route_credit(&mut state, &root_turn(1, "parent", false), Tick(1)).unwrap();
        settle_credit(&mut state, &a, CreditId(1)).unwrap();
        let pinned = match route_credit(
            &mut state,
            &spawn_turn(2, "child", "parent", false),
            Tick(2),
        )
        .unwrap()
        {
            RouteOutcome::Dispatched { worker } => worker,
            other => panic!("expected a dispatched credit, got {other:?}"),
        };
        settle_credit(&mut state, &pinned, CreditId(2)).unwrap();
        assert_eq!(state.active_sessions(&pinned).unwrap(), 2);

        let report = worker_loss(&mut state, &pinned, Tick(3));
        assert!(
            report
                .evicted_sticky_roots
                .contains(&CorrelationId::from("child")),
            "loss report must name the evicted SPAWN child: {:?}",
            report.evicted_sticky_roots
        );
        // `worker_loss` unregisters the worker, so query the surviving worker:
        // no session is counted against it after the eviction.
        assert_eq!(state.active_sessions(&b).unwrap(), 0);
        assert!(
            state
                .sticky_root_worker(&CorrelationId::from("child"))
                .is_none()
        );

        // Both the parent and child entries are gone, so the next nonfinal turn
        // selects a live worker and pins exactly one new own entry.
        let repinned = match route_credit(
            &mut state,
            &spawn_turn(3, "child", "parent", false),
            Tick(4),
        )
        .unwrap()
        {
            RouteOutcome::Dispatched { worker } => worker,
            other => panic!("expected a dispatched credit, got {other:?}"),
        };
        settle_credit(&mut state, &repinned, CreditId(3)).unwrap();
        assert_eq!(
            state.sticky_root_worker(&CorrelationId::from("child")),
            Some(&repinned)
        );
        assert_eq!(state.active_sessions(&repinned).unwrap(), 1);

        route_credit(&mut state, &spawn_turn(4, "child", "parent", true), Tick(5)).unwrap();
        settle_credit(&mut state, &repinned, CreditId(4)).unwrap();
        assert_eq!(state.active_sessions(&repinned).unwrap(), 0);
        assert!(
            state
                .sticky_root_worker(&CorrelationId::from("child"))
                .is_none()
        );
    }

    #[test]
    fn pre_session_spawn_child_counts_exactly_one_session() {
        // A pre-session SPAWN child carries `parent_correlation_id: None`, so it
        // is a root for routing purposes: one own entry, one counted session,
        // released on its final send. Upstream's
        // `test_send_credit_pre_session_spawn_child_counts_one_session`.
        let mut state = RouterState::new();
        let (a, _b) = two_workers(&mut state);
        let mut first = credit(1, "pre", None, false, false);
        first.is_spawn = true;
        route_credit(&mut state, &first, Tick(1)).unwrap();
        settle_credit(&mut state, &a, CreditId(1)).unwrap();
        assert_eq!(state.active_sessions(&a).unwrap(), 1);
        assert_eq!(
            state.sticky_root_worker(&CorrelationId::from("pre")),
            Some(&a)
        );

        let mut last = credit(2, "pre", None, true, false);
        last.is_spawn = true;
        route_credit(&mut state, &last, Tick(2)).unwrap();
        settle_credit(&mut state, &a, CreditId(2)).unwrap();
        assert_eq!(state.active_sessions(&a).unwrap(), 0);
        assert!(
            state
                .sticky_root_worker(&CorrelationId::from("pre"))
                .is_none()
        );
    }

    // -----------------------------------------------------------------
    // Early session close
    // -----------------------------------------------------------------

    #[test]
    fn closing_a_session_before_its_final_turn_releases_its_binding() {
        let mut state = RouterState::new();
        let (a, _b) = two_workers(&mut state);
        route_credit(&mut state, &root_turn(1, "agent", false), Tick(1)).unwrap();
        assert_eq!(state.active_sessions(&a).unwrap(), 1);

        let closed = close_session(&mut state, &CorrelationId::from("agent")).unwrap();
        assert_eq!(closed, Some(a.clone()));
        assert!(
            state
                .sticky_root_worker(&CorrelationId::from("agent"))
                .is_none()
        );
        assert_eq!(state.active_sessions(&a).unwrap(), 0);
        // Idempotent: a second close finds nothing bound.
        assert_eq!(
            close_session(&mut state, &CorrelationId::from("agent")).unwrap(),
            None
        );
    }

    #[test]
    fn closing_a_session_its_final_turn_already_released_is_a_no_op() {
        let mut state = RouterState::new();
        let (a, _b) = two_workers(&mut state);
        route_credit(&mut state, &root_turn(1, "s", false), Tick(1)).unwrap();
        route_credit(&mut state, &root_turn(2, "s", true), Tick(2)).unwrap();
        assert_eq!(state.active_sessions(&a).unwrap(), 0);
        assert_eq!(
            close_session(&mut state, &CorrelationId::from("s")).unwrap(),
            None
        );
        assert_eq!(state.active_sessions(&a).unwrap(), 0);
    }

    #[test]
    fn closing_a_session_with_live_fork_children_leaves_them_the_binding() {
        let mut state = RouterState::new();
        let (a, _b) = two_workers(&mut state);
        route_credit(&mut state, &root_turn(1, "root", false), Tick(1)).unwrap();
        register_child_routing(&mut state, &CorrelationId::from("root"));
        assert_eq!(
            close_session(&mut state, &CorrelationId::from("root")).unwrap(),
            None
        );
        assert_eq!(
            state.sticky_root_worker(&CorrelationId::from("root")),
            Some(&a)
        );
        assert!(
            state
                .parent_final_seen(&CorrelationId::from("root"))
                .unwrap()
        );
    }

    // -----------------------------------------------------------------
    // 1. Correlation validation
    // -----------------------------------------------------------------

    #[test]
    fn empty_correlation_id_is_rejected_before_any_mutation() {
        let mut state = RouterState::new();
        let worker = WorkerId::from("worker-a");
        state.register_worker(worker.clone(), Tick(0)).unwrap();

        let bad = root_turn(1, "", false);
        let err = route_credit(&mut state, &bad, Tick(1)).unwrap_err();
        assert_eq!(err, RouterError::EmptyCorrelationId);

        // No mutation: the worker is still at load 0 and untouched.
        assert_eq!(state.load(&worker).unwrap(), 0);
        assert_eq!(state.active_sessions(&worker).unwrap(), 0);
    }

    #[test]
    fn inconsistent_correlation_self_parent_is_rejected() {
        let mut state = RouterState::new();
        let worker = WorkerId::from("worker-a");
        state.register_worker(worker.clone(), Tick(0)).unwrap();

        // A credit that claims its own id as its parent id is
        // self-contradictory: a DAG child cannot be its own parent.
        let bad = credit(1, "same", Some("same"), false, false);
        let err = route_credit(&mut state, &bad, Tick(1)).unwrap_err();
        assert_eq!(
            err,
            RouterError::InconsistentCorrelation(CorrelationId::from("same"))
        );
        assert_eq!(state.load(&worker).unwrap(), 0);
    }

    #[test]
    fn inconsistent_correlation_present_but_empty_parent_is_rejected() {
        let mut state = RouterState::new();
        let worker = WorkerId::from("worker-a");
        state.register_worker(worker.clone(), Tick(0)).unwrap();

        let bad = credit(1, "child", Some(""), false, false);
        let err = route_credit(&mut state, &bad, Tick(1)).unwrap_err();
        assert_eq!(
            err,
            RouterError::InconsistentCorrelation(CorrelationId::from("child"))
        );
    }

    // -----------------------------------------------------------------
    // 3. Sticky-first fast path
    // -----------------------------------------------------------------

    #[test]
    fn sticky_hit_reuses_the_pinned_worker_without_rescanning_load() {
        let mut state = RouterState::new();
        let (a, b) = two_workers(&mut state);

        // First turn: not final, creates a sticky entry pinned to whichever
        // worker least-loaded selection picks (both tied at load 0 ->
        // lowest WorkerId, "worker-a").
        let turn1 = root_turn(1, "root", false);
        let outcome1 = route_credit(&mut state, &turn1, Tick(1)).unwrap();
        assert_eq!(outcome1, RouteOutcome::Dispatched { worker: a.clone() });

        // Load `b` heavily so, if the sticky fast path were *not* taken,
        // least-loaded selection would clearly prefer `b` instead.
        for i in 100..110 {
            let filler = root_turn(i, &format!("filler-{i}"), true);
            route_credit(&mut state, &filler, Tick(2)).unwrap();
        }
        assert!(state.load(&b).unwrap() > state.load(&a).unwrap());

        // Second turn on the same session must still land on `a`: the
        // sticky entry wins outright, bypassing load comparison entirely.
        let turn2 = root_turn(2, "root", true);
        let outcome2 = route_credit(&mut state, &turn2, Tick(3)).unwrap();
        assert_eq!(outcome2, RouteOutcome::Dispatched { worker: a });
    }

    fn assert_draining_sticky_turn_backs_off(is_final_turn: bool) {
        let mut state = RouterState::new();
        let (a, b) = two_workers(&mut state);
        route_credit(&mut state, &root_turn(1, "root", false), Tick(1)).unwrap();
        settle_credit(&mut state, &a, CreditId(1)).unwrap();
        state.set_dispatchable(&a, false).unwrap();
        let continuation = root_turn(2, "root", is_final_turn);

        assert_eq!(
            route_credit(&mut state, &continuation, Tick(2)),
            Err(RouterError::PinnedWorkerUndispatchable(Box::new(a.clone())))
        );
        assert_eq!(state.active_credit_count(&a).unwrap(), 0);
        assert_eq!(state.active_credit_count(&b).unwrap(), 0);
        assert_eq!(
            state.sticky_root_worker(&CorrelationId::from("root")),
            Some(&a)
        );
        assert_eq!(state.active_sessions(&a).unwrap(), 1);
        assert_eq!(state.active_sessions(&b).unwrap(), 0);

        state.set_dispatchable(&a, true).unwrap();
        assert_eq!(
            route_credit(&mut state, &continuation, Tick(3)).unwrap(),
            RouteOutcome::Dispatched { worker: a.clone() }
        );
        assert_eq!(state.active_credit_count(&a).unwrap(), 1);
        assert_eq!(state.active_credit_count(&b).unwrap(), 0);
        assert_eq!(
            state.active_sessions(&a).unwrap(),
            if is_final_turn { 0 } else { 1 }
        );
        assert_eq!(
            state
                .sticky_root_worker(&CorrelationId::from("root"))
                .is_none(),
            is_final_turn
        );
    }

    #[test]
    fn sticky_nonfinal_turn_backs_off_until_its_draining_owner_returns() {
        assert_draining_sticky_turn_backs_off(false);
    }

    #[test]
    fn sticky_final_turn_backs_off_until_its_draining_owner_returns() {
        assert_draining_sticky_turn_backs_off(true);
    }

    // -----------------------------------------------------------------
    // 4. Least-loaded selection: singleton bucket and each tie-break key
    // -----------------------------------------------------------------

    #[test]
    fn singleton_min_load_bucket_wins_with_no_comparison() {
        let mut state = RouterState::new();
        let (a, b) = two_workers(&mut state);

        // Load `a` up so only `b` remains in the load-0 bucket.
        route_credit(&mut state, &root_turn(1, "warm", true), Tick(0)).unwrap();
        // The warm credit landed on the tied bucket's lowest WorkerId, `a`.
        assert_eq!(state.load(&a).unwrap(), 1);
        assert_eq!(state.load(&b).unwrap(), 0);

        let outcome = route_credit(&mut state, &root_turn(2, "next", true), Tick(1)).unwrap();
        assert_eq!(outcome, RouteOutcome::Dispatched { worker: b });
    }

    #[test]
    fn tie_break_prefers_fewer_active_sessions() {
        let mut state = RouterState::new();
        let (a, b) = two_workers(&mut state);

        // Give `a` one active sticky session (non-final turn) so it is no
        // longer tied with `b` on active_sessions, even though both remain
        // at in-flight load 0 after this credit settles... actually the
        // dispatch itself moves `a` to load 1, so drive the imbalance via
        // increment_active_sessions directly while keeping load tied.
        state.increment_active_sessions(&a).unwrap();

        let outcome = route_credit(&mut state, &root_turn(1, "root", true), Tick(1)).unwrap();
        // `a` has active_sessions=1, `b` has 0: `b` wins despite equal load
        // and equal virtual_sent_credits/last_sent_at.
        assert_eq!(outcome, RouteOutcome::Dispatched { worker: b });
    }

    #[test]
    fn tie_break_prefers_fewer_virtual_sent_credits_when_sessions_tie() {
        let mut state = RouterState::new();
        let a = WorkerId::from("worker-a");
        let b = WorkerId::from("worker-b");
        state.register_worker(a.clone(), Tick(0)).unwrap();
        state.register_worker(b.clone(), Tick(0)).unwrap();

        // Inflate `a`'s virtual_sent_credits via the raw dispatch/settle
        // container API (bypassing routing selection, which would
        // otherwise steer *away* from the worker being inflated once it
        // stops being the minimum). Settling never decrements
        // virtual_sent_credits (it is a monotonic fairness counter, only
        // `in_flight`/load goes back down), so `a` ends up back at load 0
        // with a higher virtual_sent_credits than `b`.
        for i in 0..3 {
            state
                .dispatch_credit(CreditReservation {
                    worker: a.clone(),
                    credit: CreditId(1000 + i),
                    correlation_id: CorrelationId::from("warm"),
                    dispatched_at: Tick(1),
                })
                .unwrap();
            state.settle_credit(&a, CreditId(1000 + i)).unwrap();
        }

        assert_eq!(state.load(&a).unwrap(), 0);
        assert_eq!(state.load(&b).unwrap(), 0);
        let (a_sessions, a_virtual, _) = state.tiebreak_key(&a).unwrap();
        let (b_sessions, b_virtual, _) = state.tiebreak_key(&b).unwrap();
        assert_eq!(a_sessions, b_sessions);
        assert!(
            a_virtual > b_virtual,
            "expected `a` to have accrued more virtual_sent_credits than `b`"
        );

        let outcome = route_credit(&mut state, &root_turn(99, "decider", true), Tick(2)).unwrap();
        assert_eq!(outcome, RouteOutcome::Dispatched { worker: b });
    }

    #[test]
    fn tie_break_prefers_oldest_last_sent_at_when_sessions_and_credits_tie() {
        let mut state = RouterState::new();
        let a = WorkerId::from("worker-a");
        let b = WorkerId::from("worker-b");
        state.register_worker(a.clone(), Tick(0)).unwrap();
        state.register_worker(b.clone(), Tick(0)).unwrap();

        // Both start tied, so the first dispatch (tick 5) lands on the
        // singleton-bucket winner `a` (lowest WorkerId), pushing it to
        // load 1; the second dispatch (tick 9) then has `b` as the sole
        // occupant of the now-singleton load-0 bucket. Both end up at load
        // 1 with virtual_sent_credits 1 and active_sessions 0 -- tied on
        // the first two keys, differing only on last_sent_at (`a`: 5,
        // `b`: 9).
        route_credit(&mut state, &root_turn(1, "warm-a", true), Tick(5)).unwrap();
        route_credit(&mut state, &root_turn(2, "warm-b", true), Tick(9)).unwrap();

        let (_, a_virtual, a_last) = state.tiebreak_key(&a).unwrap();
        let (_, b_virtual, b_last) = state.tiebreak_key(&b).unwrap();
        assert_eq!(a_virtual, b_virtual);
        assert!(a_last < b_last);

        let outcome = route_credit(&mut state, &root_turn(99, "decider", true), Tick(10)).unwrap();
        assert_eq!(outcome, RouteOutcome::Dispatched { worker: a });
    }

    #[test]
    fn true_tie_resolves_to_lowest_worker_id() {
        let mut state = RouterState::new();
        let (a, _b) = two_workers(&mut state);
        // Both workers tied on every key (freshly registered, never sent
        // to): `a` ("worker-a") is lexicographically lowest.
        let outcome = route_credit(&mut state, &root_turn(1, "root", true), Tick(1)).unwrap();
        assert_eq!(outcome, RouteOutcome::Dispatched { worker: a });
    }

    // -----------------------------------------------------------------
    // 5. Sticky creation / rebind
    // -----------------------------------------------------------------

    #[test]
    fn sticky_entry_created_only_for_non_final_or_forked_turns() {
        let mut state = RouterState::new();
        let (a, b) = two_workers(&mut state);

        // A final turn with no forks (a single-turn conversation) never
        // creates a sticky entry.
        route_credit(&mut state, &root_turn(1, "single-turn", true), Tick(1)).unwrap();
        assert_eq!(state.active_sessions(&a).unwrap(), 0);
        assert_eq!(state.active_sessions(&b).unwrap(), 0);

        // A non-final turn does, on whichever worker least-loaded
        // selection picks for it (the first credit above already moved `a`
        // to load 1, so this one lands on `b`).
        let outcome =
            route_credit(&mut state, &root_turn(2, "multi-turn", false), Tick(2)).unwrap();
        let RouteOutcome::Dispatched { worker } = outcome else {
            panic!("expected Dispatched");
        };
        assert_eq!(worker, b);
        assert_eq!(state.active_sessions(&b).unwrap(), 1);
        assert!(
            state
                .sticky_root_worker(&CorrelationId::from("multi-turn"))
                .is_some()
        );
    }

    #[test]
    fn final_turn_with_forks_still_creates_sticky_entry() {
        let mut state = RouterState::new();
        let (a, _b) = two_workers(&mut state);

        let forking_final = credit(1, "forks-on-final", None, true, true);
        route_credit(&mut state, &forking_final, Tick(1)).unwrap();
        // Created, then immediately hit root-final eviction: refcount
        // drops from 1 to 0, but has_forks keeps it alive.
        assert!(
            state
                .sticky_root_worker(&CorrelationId::from("forks-on-final"))
                .is_some()
        );
        assert_eq!(state.active_sessions(&a).unwrap(), 1);
        assert_eq!(
            state
                .sticky_refcount(&CorrelationId::from("forks-on-final"))
                .unwrap(),
            0
        );
        assert!(
            state
                .parent_final_seen(&CorrelationId::from("forks-on-final"))
                .unwrap()
        );
    }

    #[test]
    fn dag_child_does_not_auto_create_sticky_entry_when_parent_absent() {
        let mut state = RouterState::new();
        let (a, b) = two_workers(&mut state);

        // No sticky entry exists for "parent" at all. A DAG child
        // referencing it must not mint one.
        let child = credit(1, "child-1", Some("parent"), false, false);
        route_credit(&mut state, &child, Tick(1)).unwrap();

        assert!(
            state
                .sticky_root_worker(&CorrelationId::from("parent"))
                .is_none()
        );
        assert_eq!(state.active_sessions(&a).unwrap(), 0);
        assert_eq!(state.active_sessions(&b).unwrap(), 0);
    }

    #[test]
    fn stale_sticky_worker_is_rebound_on_next_select() {
        let mut state = RouterState::new();
        let a = WorkerId::from("worker-a");
        let b = WorkerId::from("worker-b");
        state.register_worker(a.clone(), Tick(0)).unwrap();

        route_credit(&mut state, &root_turn(1, "root", false), Tick(1)).unwrap();
        assert_eq!(
            state.sticky_root_worker(&CorrelationId::from("root")),
            Some(&a)
        );

        // `RouterState::worker_loss` always evicts sticky roots it owns in
        // the same step, so a sticky entry pointing at a since-removed
        // worker cannot arise through the public API at all -- this
        // matches Python too (`_unregister_worker` also pops owned
        // sessions). Python's `send_credit` still guards against it
        // defensively (`sticky_worker_id in self._workers`); this test
        // exercises that same defensive branch via a test-only backdoor
        // that detaches the entry without going through worker removal.
        state.register_worker(b.clone(), Tick(0)).unwrap();
        state.test_only_detach_sticky_root_worker(&CorrelationId::from("root"));

        let outcome = route_credit(&mut state, &root_turn(1, "root", false), Tick(2)).unwrap();
        // Selection falls through to least-loaded (`b`, the only
        // dispatchable registered worker with load 0) and rebinds.
        match outcome {
            RouteOutcome::Dispatched { worker } => assert_eq!(worker, b.clone()),
            other => panic!("expected Dispatched, got {other:?}"),
        }
        assert_eq!(
            state.sticky_root_worker(&CorrelationId::from("root")),
            Some(&b)
        );
    }

    // -----------------------------------------------------------------
    // 6. Root-final eviction
    // -----------------------------------------------------------------

    #[test]
    fn root_final_eviction_without_forks_pops_entry_and_frees_session() {
        let mut state = RouterState::new();
        let (a, _b) = two_workers(&mut state);

        route_credit(&mut state, &root_turn(1, "root", false), Tick(1)).unwrap();
        assert_eq!(state.active_sessions(&a).unwrap(), 1);

        route_credit(&mut state, &root_turn(2, "root", true), Tick(2)).unwrap();
        assert!(
            state
                .sticky_root_worker(&CorrelationId::from("root"))
                .is_none()
        );
        assert_eq!(state.active_sessions(&a).unwrap(), 0);
    }

    #[test]
    fn root_final_eviction_with_forks_keeps_entry_alive_for_children() {
        let mut state = RouterState::new();
        let (a, _b) = two_workers(&mut state);

        route_credit(&mut state, &root_turn(1, "root", false), Tick(1)).unwrap();
        let final_with_forks = credit(2, "root", None, true, true);
        route_credit(&mut state, &final_with_forks, Tick(2)).unwrap();

        // Entry survives (children need it), but the root's own final-turn
        // bookkeeping already ran: parent_final_seen is set and the root's
        // own refcount reservation is released.
        assert!(
            state
                .sticky_root_worker(&CorrelationId::from("root"))
                .is_some()
        );
        assert!(
            state
                .parent_final_seen(&CorrelationId::from("root"))
                .unwrap()
        );
        assert_eq!(
            state.sticky_refcount(&CorrelationId::from("root")).unwrap(),
            0
        );
        assert_eq!(state.active_sessions(&a).unwrap(), 1);
    }

    // -----------------------------------------------------------------
    // 7. FORK register / release / evict-unclaimed
    // -----------------------------------------------------------------

    #[test]
    fn fork_child_that_never_registers_is_cleaned_up_by_evict_unclaimed() {
        let mut state = RouterState::new();
        let (a, _b) = two_workers(&mut state);
        let root = CorrelationId::from("root");

        route_credit(&mut state, &root_turn(1, "root", false), Tick(1)).unwrap();
        let final_with_forks = credit(2, "root", None, true, true);
        route_credit(&mut state, &final_with_forks, Tick(2)).unwrap();
        assert_eq!(state.sticky_refcount(&root).unwrap(), 0);

        // Every expected child failed to dispatch before calling
        // register_child_routing (e.g. start_branch_child raised). Nothing
        // else will evict the entry, so the orchestrator force-cleans it.
        let evicted = evict_unclaimed_sticky(&mut state, &root).unwrap();
        assert!(evicted);
        assert!(state.sticky_root_worker(&root).is_none());
        assert_eq!(state.active_sessions(&a).unwrap(), 0);
    }

    #[test]
    fn fork_child_register_then_release_evicts_correctly() {
        let mut state = RouterState::new();
        let (a, _b) = two_workers(&mut state);
        let root = CorrelationId::from("root");

        route_credit(&mut state, &root_turn(1, "root", false), Tick(1)).unwrap();
        let final_with_forks = credit(2, "root", None, true, true);
        route_credit(&mut state, &final_with_forks, Tick(2)).unwrap();

        let reg = register_child_routing(&mut state, &root);
        assert_eq!(reg, RegisterChildOutcome::Registered { refcount: 1 });

        release_child_routing(&mut state, &root).unwrap();
        assert!(state.sticky_root_worker(&root).is_none());
        assert_eq!(state.active_sessions(&a).unwrap(), 0);
    }

    #[test]
    fn only_one_of_two_children_releasing_keeps_entry_alive() {
        let mut state = RouterState::new();
        let (a, _b) = two_workers(&mut state);
        let root = CorrelationId::from("root");

        route_credit(&mut state, &root_turn(1, "root", false), Tick(1)).unwrap();
        let final_with_forks = credit(2, "root", None, true, true);
        route_credit(&mut state, &final_with_forks, Tick(2)).unwrap();

        assert_eq!(
            register_child_routing(&mut state, &root),
            RegisterChildOutcome::Registered { refcount: 1 }
        );
        assert_eq!(
            register_child_routing(&mut state, &root),
            RegisterChildOutcome::Registered { refcount: 2 }
        );

        // Only one of the two children releases.
        release_child_routing(&mut state, &root).unwrap();
        assert!(state.sticky_root_worker(&root).is_some());
        assert_eq!(state.active_sessions(&a).unwrap(), 1);

        // The second release evicts.
        release_child_routing(&mut state, &root).unwrap();
        assert!(state.sticky_root_worker(&root).is_none());
        assert_eq!(state.active_sessions(&a).unwrap(), 0);
    }

    #[test]
    fn register_child_routing_on_absent_parent_is_not_an_error() {
        let mut state = RouterState::new();
        two_workers(&mut state);
        let outcome = register_child_routing(&mut state, &CorrelationId::from("no-such-parent"));
        assert_eq!(outcome, RegisterChildOutcome::NoParentEntry);

        // release/evict on an absent parent are safe no-ops too.
        release_child_routing(&mut state, &CorrelationId::from("no-such-parent")).unwrap();
        assert!(
            !evict_unclaimed_sticky(&mut state, &CorrelationId::from("no-such-parent")).unwrap()
        );
    }

    /// The interleaving the other FORK tests do not reach: a child
    /// registers while the root's own turns are still in flight, so the
    /// root's final turn decrements a refcount that is `2`, not `1`. The
    /// entry must survive that decrement (the child still holds a
    /// reservation) and only evict when the child releases -- and it must
    /// do so even though the root's final turn carried `has_forks: false`,
    /// because the surviving refcount, not the flag, is what keeps it
    /// alive.
    #[test]
    fn child_registered_before_the_root_final_turn_keeps_the_entry_until_release() {
        let mut state = RouterState::new();
        let (a, _b) = two_workers(&mut state);
        let root = CorrelationId::from("root");

        route_credit(&mut state, &root_turn(1, "root", false), Tick(1)).unwrap();
        assert_eq!(state.sticky_refcount(&root).unwrap(), 1);

        // The fork branch starts before the root session finishes.
        assert_eq!(
            register_child_routing(&mut state, &root),
            RegisterChildOutcome::Registered { refcount: 2 }
        );

        // The root's own final turn releases only the root's reservation.
        route_credit(&mut state, &root_turn(2, "root", true), Tick(2)).unwrap();
        assert_eq!(state.sticky_refcount(&root).unwrap(), 1);
        assert!(state.parent_final_seen(&root).unwrap());
        assert_eq!(
            state.sticky_root_worker(&root),
            Some(&a),
            "the child's outstanding refcount must keep the entry pinned"
        );
        assert_eq!(state.active_sessions(&a).unwrap(), 1);

        release_child_routing(&mut state, &root).unwrap();
        assert!(state.sticky_root_worker(&root).is_none());
        assert_eq!(state.active_sessions(&a).unwrap(), 0);
    }

    /// The mirror interleaving: the child both registers and releases
    /// before the root's final turn is ever seen. The release drops the
    /// refcount to zero, but `parent_final_seen` is still false, so the
    /// entry must NOT be evicted early -- the root still has turns to
    /// route, and they must stay on the same worker. The root's own final
    /// turn is then what evicts it.
    #[test]
    fn child_released_before_the_root_final_turn_does_not_evict_early() {
        let mut state = RouterState::new();
        let (a, _b) = two_workers(&mut state);
        let root = CorrelationId::from("root");

        route_credit(&mut state, &root_turn(1, "root", false), Tick(1)).unwrap();
        assert_eq!(
            register_child_routing(&mut state, &root),
            RegisterChildOutcome::Registered { refcount: 2 }
        );

        release_child_routing(&mut state, &root).unwrap();
        assert_eq!(state.sticky_refcount(&root).unwrap(), 1);
        assert_eq!(
            state.sticky_root_worker(&root),
            Some(&a),
            "the root's own reservation still holds the entry"
        );

        // A later non-final root turn still hits the sticky binding.
        assert_eq!(
            route_credit(&mut state, &root_turn(2, "root", false), Tick(2)).unwrap(),
            RouteOutcome::Dispatched { worker: a.clone() }
        );

        route_credit(&mut state, &root_turn(3, "root", true), Tick(3)).unwrap();
        assert!(state.sticky_root_worker(&root).is_none());
        assert_eq!(state.active_sessions(&a).unwrap(), 0);
    }

    /// `evict_unclaimed_sticky` is the orphan-cleanup escape hatch, not a
    /// force-pop: while any child still holds a refcount it must decline,
    /// even after the root's final turn has been observed, because
    /// `release_child_routing` is still going to do the eviction.
    #[test]
    fn evict_unclaimed_declines_while_a_child_still_holds_a_refcount() {
        let mut state = RouterState::new();
        let (a, _b) = two_workers(&mut state);
        let root = CorrelationId::from("root");

        route_credit(&mut state, &root_turn(1, "root", false), Tick(1)).unwrap();
        let final_with_forks = credit(2, "root", None, true, true);
        route_credit(&mut state, &final_with_forks, Tick(2)).unwrap();
        assert_eq!(
            register_child_routing(&mut state, &root),
            RegisterChildOutcome::Registered { refcount: 1 }
        );

        assert!(
            !evict_unclaimed_sticky(&mut state, &root).unwrap(),
            "a live child reservation must block orphan cleanup"
        );
        assert_eq!(state.sticky_root_worker(&root), Some(&a));

        // And a second, redundant orphan sweep after the normal release
        // path already evicted the entry is still a safe no-op.
        release_child_routing(&mut state, &root).unwrap();
        assert!(state.sticky_root_worker(&root).is_none());
        assert!(!evict_unclaimed_sticky(&mut state, &root).unwrap());
    }

    // -----------------------------------------------------------------
    // 7b. Late-join seeding
    // -----------------------------------------------------------------

    /// Python's thundering-herd guard: a worker that joins after the run
    /// has been dispatching must not start at `virtual_sent_credits == 0`
    /// and thereby win every tie-break until it catches up. `worker_ready`
    /// seeds the joiner with the average across live workers, so once loads
    /// tie the joiner is an equal candidate, not a magnet.
    #[test]
    fn a_late_joining_worker_is_seeded_with_the_live_average_not_zero() {
        let mut state = RouterState::new();
        let (a, b) = two_workers(&mut state);

        // Four single-turn credits spread across the two established
        // workers, then settle them all so every load returns to zero and
        // only the fairness counters distinguish the workers.
        for id in 1..=4u64 {
            let correlation = format!("session-{id}");
            let outcome =
                route_credit(&mut state, &root_turn(id, &correlation, true), Tick(id)).unwrap();
            let RouteOutcome::Dispatched { worker } = outcome else {
                panic!("expected a dispatch");
            };
            settle_credit(&mut state, &worker, CreditId(id)).unwrap();
        }
        assert_eq!(state.tiebreak_key(&a).unwrap().1, 2);
        assert_eq!(state.tiebreak_key(&b).unwrap().1, 2);

        let late = WorkerId::from("worker-z");
        worker_ready(&mut state, late.clone(), Tick(99)).unwrap();

        let (sessions, virtual_sent, last_sent) = state.tiebreak_key(&late).unwrap();
        assert_eq!(sessions, 0);
        assert_eq!(
            virtual_sent, 2,
            "the joiner must inherit the live average, not start at zero"
        );
        assert_eq!(
            last_sent,
            Tick(99),
            "`last_sent_at` is seeded to the join tick, not the epoch"
        );

        // With every worker at load 0 and an identical tie-break key, the
        // deterministic lowest-`WorkerId` rule decides -- the joiner does
        // NOT sweep the next batch.
        let outcome = route_credit(&mut state, &root_turn(9, "next", true), Tick(100)).unwrap();
        assert_eq!(outcome, RouteOutcome::Dispatched { worker: a });
    }

    // -----------------------------------------------------------------
    // 8. Settlement
    // -----------------------------------------------------------------

    #[test]
    fn duplicate_settlement_is_rejected_without_underflow_or_panic() {
        let mut state = RouterState::new();
        let (a, _b) = two_workers(&mut state);

        route_credit(&mut state, &root_turn(1, "root", true), Tick(1)).unwrap();
        let first = settle_credit(&mut state, &a, CreditId(1)).unwrap();
        assert!(matches!(first, SettleOutcome::Settled(_)));
        assert_eq!(state.load(&a).unwrap(), 0);

        // Settling the same credit again does not go negative or panic.
        let second = settle_credit(&mut state, &a, CreditId(1)).unwrap();
        assert_eq!(second, SettleOutcome::AlreadySettled);
        assert_eq!(state.load(&a).unwrap(), 0);
    }

    // -----------------------------------------------------------------
    // 9. no_request deferred return
    // -----------------------------------------------------------------

    #[test]
    fn no_request_credit_produces_deferred_event_with_no_state_mutation() {
        let mut state = RouterState::new();
        let (a, b) = two_workers(&mut state);

        let mut virtual_credit = root_turn(1, "virtual-root", true);
        virtual_credit.no_request = true;

        let outcome = route_credit(&mut state, &virtual_credit, Tick(1)).unwrap();
        assert_eq!(
            outcome,
            RouteOutcome::Deferred(DeferredCreditReturn {
                credit: CreditId(1),
                correlation_id: CorrelationId::from("virtual-root"),
                kind: CreditReturnKind::Normal,
            })
        );

        // No worker load, sticky state, or active-credit set was touched.
        assert_eq!(state.load(&a).unwrap(), 0);
        assert_eq!(state.load(&b).unwrap(), 0);
        assert_eq!(state.active_sessions(&a).unwrap(), 0);
        assert!(
            state
                .sticky_root_worker(&CorrelationId::from("virtual-root"))
                .is_none()
        );
    }

    #[test]
    fn no_request_credit_bypasses_the_no_dispatchable_workers_check() {
        // Python's no_request short-circuit runs before the "no workers
        // available" guard; a no_request credit must succeed even with
        // zero registered workers.
        let mut state = RouterState::new();
        let mut virtual_credit = root_turn(1, "virtual-root", true);
        virtual_credit.no_request = true;

        let outcome = route_credit(&mut state, &virtual_credit, Tick(1)).unwrap();
        assert!(matches!(outcome, RouteOutcome::Deferred(_)));
    }

    // -----------------------------------------------------------------
    // 10. Worker lifecycle
    // -----------------------------------------------------------------

    #[test]
    fn worker_ready_is_idempotent() {
        let mut state = RouterState::new();
        let worker = WorkerId::from("worker-a");
        worker_ready(&mut state, worker.clone(), Tick(0)).unwrap();
        assert!(state.is_registered(&worker));
        // A second WorkerReady for the same id is a no-op, not an error.
        worker_ready(&mut state, worker.clone(), Tick(5)).unwrap();
        assert!(state.is_registered(&worker));
        assert_eq!(state.registered_at(&worker).unwrap(), Tick(0));
    }

    #[test]
    fn explicit_worker_loss_fails_active_credits_fast_and_removes_sticky_state() {
        let mut state = RouterState::new();
        let (a, b) = two_workers(&mut state);

        // A still-open (non-final) turn on `a`: one active credit and one
        // owned sticky root for worker loss to fail/evict.
        route_credit(&mut state, &root_turn(1, "root-1", false), Tick(1)).unwrap();
        assert_eq!(state.load(&a).unwrap(), 1);
        assert!(
            state
                .sticky_root_worker(&CorrelationId::from("root-1"))
                .is_some()
        );

        assert!(!state.is_cancellation_pending(Tick(10)));
        let report = worker_loss(&mut state, &a, Tick(10));

        assert_eq!(report.worker, a);
        assert!(
            report.anomalous,
            "loss with owned credits outside cancellation is anomalous"
        );
        assert!(!report.terminal_returns.is_empty());
        for event in &report.terminal_returns {
            assert_eq!(event.kind, CreditReturnKind::WorkerLoss);
            assert_eq!(event.worker, a);
        }
        assert!(!state.is_registered(&a));
        assert!(state.is_registered(&b));

        // Unrelated new routing decisions still work against the survivor.
        let outcome = route_credit(&mut state, &root_turn(99, "root-3", true), Tick(11)).unwrap();
        assert_eq!(outcome, RouteOutcome::Dispatched { worker: b });
    }

    /// A single sweep must not evict: the two-strike gate requires the same
    /// worker to be past the cutoff on two consecutive sweeps.
    #[test]
    fn stale_heartbeat_timeout_uses_the_same_worker_loss_path_after_confirmation() {
        let mut state = RouterState::new();
        let a = WorkerId::from("worker-a");
        let b = WorkerId::from("worker-b");
        state.register_worker(a.clone(), Tick(0)).unwrap();
        state.register_worker(b.clone(), Tick(0)).unwrap();
        state.record_heartbeat(&a, Tick(0)).unwrap();
        state.record_heartbeat(&b, Tick(100)).unwrap();

        route_credit(&mut state, &root_turn(1, "root", false), Tick(0)).unwrap();
        let policy = StaleSweepPolicy::periodic(150, 50, 4);

        let first = sweep_stale_workers(&mut state, Tick(200), &policy);
        assert!(first.evicted.is_empty(), "one sweep only suspects");
        assert_eq!(first.suspected, vec![a.clone()]);
        assert!(state.is_registered(&a));

        let second = sweep_stale_workers(&mut state, Tick(250), &policy);
        assert_eq!(second.evicted.len(), 1);
        assert_eq!(second.evicted[0].worker, a);
        assert!(second.suspected.is_empty());
        assert!(!second.evicted[0].terminal_returns.is_empty());
        assert_eq!(
            second.evicted[0].terminal_returns[0].kind,
            CreditReturnKind::WorkerLoss
        );
        assert!(!state.is_registered(&a));
        assert!(state.is_registered(&b));
    }

    /// The exact incident Python's two-strike comment names: a worker whose
    /// event loop stalls past the
    /// cutoff and then recovers before the next sweep must stay in the pool.
    /// Under this port's fail-fast divergence, evicting it on the first sweep
    /// would have terminated every credit it held.
    #[test]
    fn a_worker_that_recovers_before_the_second_sweep_is_never_evicted() {
        let mut state = RouterState::new();
        let worker = WorkerId::from("worker-a");
        state.register_worker(worker.clone(), Tick(0)).unwrap();
        state.record_heartbeat(&worker, Tick(0)).unwrap();
        route_credit(&mut state, &root_turn(1, "root", false), Tick(0)).unwrap();
        let policy = StaleSweepPolicy::periodic(150, 50, 4);

        let first = sweep_stale_workers(&mut state, Tick(200), &policy);
        assert_eq!(first.suspected, vec![worker.clone()]);
        assert!(first.evicted.is_empty());

        // The stall clears and a heartbeat lands between the two sweeps.
        state.record_heartbeat(&worker, Tick(240)).unwrap();

        let second = sweep_stale_workers(&mut state, Tick(250), &policy);
        assert!(second.evicted.is_empty());
        assert!(second.suspected.is_empty());
        assert!(
            state.is_registered(&worker),
            "a recovered worker must keep its registration and its credits"
        );
        assert_eq!(state.active_credit_count(&worker).unwrap(), 1);

        // And its strike is gone, so a later single stall does not evict it
        // on that sweep either.
        let third = sweep_stale_workers(&mut state, Tick(450), &policy);
        assert!(third.evicted.is_empty());
        assert_eq!(third.suspected, vec![worker]);
    }

    /// The router's own loop stalling makes every worker look stale at once.
    /// Deterministic to construct here precisely because the sweep takes its
    /// `now` from the caller rather than reading a clock: a late tick IS the
    /// stall, so the scenario is expressible exactly.
    #[test]
    fn a_sweep_delayed_by_the_routers_own_loop_evicts_nobody() {
        let mut state = RouterState::new();
        let workers: Vec<WorkerId> = (0..4)
            .map(|index| WorkerId::from(format!("worker-{index}")))
            .collect();
        for worker in &workers {
            state.register_worker(worker.clone(), Tick(0)).unwrap();
            state.record_heartbeat(worker, Tick(0)).unwrap();
        }
        // Sweeps every 50 ticks, staleness at 150, forgiveness past 4
        // intervals (200).
        let policy = StaleSweepPolicy::periodic(150, 50, 4);

        // Two on-schedule sweeps would have confirmed and evicted the whole
        // pool; the first establishes the sweep cadence, the second stalls.
        let first = sweep_stale_workers(&mut state, Tick(200), &policy);
        assert_eq!(first.suspected.len(), 4);
        assert!(first.evicted.is_empty());

        // The loop stalls for 5000 ticks. Every worker is far past the
        // cutoff -- but only because nothing consumed their heartbeats.
        let stalled = sweep_stale_workers(&mut state, Tick(5_200), &policy);
        assert_eq!(
            stalled.skipped,
            Some(StaleSweepSkipped::DelayedByOwnLoop { gap_ticks: 5_000 })
        );
        assert!(
            stalled.evicted.is_empty(),
            "a stalled router loop must not evict the entire worker pool"
        );
        for worker in &workers {
            assert!(state.is_registered(worker));
            assert!(
                !state.has_stale_strike(worker),
                "the forgiven round drops accumulated strikes"
            );
        }

        // Confirmation restarts from zero, so the very next sweep still
        // evicts nobody even though everyone is genuinely silent.
        let resumed = sweep_stale_workers(&mut state, Tick(5_250), &policy);
        assert!(resumed.evicted.is_empty());
        assert_eq!(resumed.suspected.len(), 4);
    }

    /// Teardown suppression: a sweep that fires while the run is cancelling
    /// or after its credits are complete must evict nothing, and must not
    /// leave its own suppressed span looking like a stalled loop.
    #[test]
    fn a_sweep_during_teardown_evicts_nobody_and_does_not_poison_the_next_gap() {
        let mut state = RouterState::new();
        let worker = WorkerId::from("worker-a");
        state.register_worker(worker.clone(), Tick(0)).unwrap();
        state.record_heartbeat(&worker, Tick(0)).unwrap();
        let policy = StaleSweepPolicy::periodic(150, 50, 4);

        let _ = cancel_all_credits(&mut state, Tick(100), 500);
        assert_eq!(
            sweep_stale_workers(&mut state, Tick(400), &policy).skipped,
            Some(StaleSweepSkipped::Teardown)
        );
        assert!(state.is_registered(&worker));

        // Credits complete keeps it suppressed after the window expires.
        state.mark_credits_complete();
        assert_eq!(
            sweep_stale_workers(&mut state, Tick(9_000), &policy).skipped,
            Some(StaleSweepSkipped::Teardown)
        );
        assert!(state.is_registered(&worker));
    }

    /// A cancellation escalation in one phase
    /// must not disable anomaly reporting for the rest of the run.
    #[test]
    fn a_phase_cancellation_does_not_suppress_a_later_genuine_worker_loss() {
        let mut state = RouterState::new();
        let (a, b) = two_workers(&mut state);
        route_credit(&mut state, &root_turn(1, "warmup", false), Tick(1)).unwrap();

        // The warmup phase times out and escalates to cancellation at tick
        // 10, with a drain window of 50 ticks.
        let _ = cancel_all_credits(&mut state, Tick(10), 50);
        assert!(state.is_cancellation_pending(Tick(20)));

        // A worker lost inside that window is an expected teardown loss.
        let during = worker_loss(&mut state, &a, Tick(20));
        assert!(!during.anomalous);
        // ... and still fails fast.
        assert_eq!(during.terminal_returns.len(), 1);
        assert_eq!(
            during.terminal_returns[0].kind,
            CreditReturnKind::WorkerLoss
        );

        // Profiling begins and runs long past the drain window. A genuine
        // crash here is anomalous -- the latched flag reported it as an
        // expected teardown loss for the entire remaining run.
        route_credit(&mut state, &root_turn(2, "profiling", false), Tick(500)).unwrap();
        let later = worker_loss(&mut state, &b, Tick(600));
        assert!(
            later.anomalous,
            "a mid-profiling crash long after a warmup cancellation is a real anomaly"
        );
    }

    /// The window's other closer: a phase boundary shuts it immediately, so
    /// a loss in the next phase is reported even before the drain would have
    /// expired on its own.
    #[test]
    fn a_phase_boundary_closes_the_cancellation_window_early() {
        let mut state = RouterState::new();
        let (a, _b) = two_workers(&mut state);
        route_credit(&mut state, &root_turn(1, "root", false), Tick(1)).unwrap();
        let _ = cancel_all_credits(&mut state, Tick(10), 10_000);

        state.begin_phase();

        let report = worker_loss(&mut state, &a, Tick(20));
        assert!(
            report.anomalous,
            "the next phase's losses are its own, not the previous drain's"
        );
    }

    /// At normal completion a worker retiring while it still owns
    /// sticky roots (a budget-bounded phase stopping mid-conversation) is a
    /// clean shutdown, not an anomaly.
    #[test]
    fn credits_complete_suppresses_the_anomaly_on_a_clean_end_of_run_retirement() {
        let mut state = RouterState::new();
        let (a, _b) = two_workers(&mut state);
        // A multi-turn session whose final turn was never issued: the sticky
        // root outlives the credit.
        route_credit(&mut state, &root_turn(1, "session", false), Tick(1)).unwrap();
        settle_credit(&mut state, &a, CreditId(1)).unwrap();
        assert!(
            state
                .sticky_root_worker(&CorrelationId::from("session"))
                .is_some()
        );

        state.mark_credits_complete();
        let report = worker_loss(&mut state, &a, Tick(10));
        assert!(
            !report.anomalous,
            "retiring a worker holding only stranded sticky roots at run end is clean"
        );
        assert_eq!(report.evicted_sticky_roots.len(), 1);
        assert!(report.terminal_returns.is_empty());
    }

    /// A worker whose loss was reported as terminal must not rejoin.
    #[test]
    fn a_terminally_lost_worker_is_refused_re_registration() {
        let mut state = RouterState::new();
        let (a, _b) = two_workers(&mut state);
        route_credit(&mut state, &root_turn(1, "root", false), Tick(1)).unwrap();

        let report = worker_loss(&mut state, &a, Tick(10));
        assert!(report.anomalous);
        assert_eq!(report.terminal_returns.len(), 1);

        // A late announcement from that worker is refused, not admitted.
        assert_eq!(
            worker_ready(&mut state, a.clone(), Tick(20)).unwrap(),
            WorkerReadyOutcome::RefusedTerminallyLost
        );
        assert!(
            !state.is_registered(&a),
            "a worker whose credits were already failed must not be routable again"
        );
    }

    /// The contrast case: a loss with nothing owned is not terminal, so that
    /// worker may legitimately come back.
    #[test]
    fn an_idle_worker_lost_and_rejoining_is_not_treated_as_terminally_lost() {
        let mut state = RouterState::new();
        let (a, _b) = two_workers(&mut state);

        let report = worker_loss(&mut state, &a, Tick(10));
        assert!(!report.anomalous, "an idle worker's loss costs nothing");

        assert_eq!(
            worker_ready(&mut state, a.clone(), Tick(20)).unwrap(),
            WorkerReadyOutcome::Registered
        );
        assert!(state.is_registered(&a));
        assert_eq!(
            worker_ready(&mut state, a.clone(), Tick(21)).unwrap(),
            WorkerReadyOutcome::AlreadyRegistered
        );
    }

    /// A replaced incarnation loses every credit it held to a terminal
    /// `WorkerLoss` and every sticky root it owned, exactly like a death --
    /// but the routing identity is NOT terminally lost, because the successor
    /// is the same planned member reclaiming its own slot.
    #[test]
    fn a_replaced_incarnation_fails_held_credits_without_terminal_refusal() {
        let mut state = RouterState::new();
        let (a, b) = two_workers(&mut state);
        route_credit(&mut state, &root_turn(1, "root", false), Tick(1)).unwrap();
        route_credit(&mut state, &root_turn(2, "other", false), Tick(2)).unwrap();
        // A second turn of "root" sticks to `a`, so `a` holds two credits and
        // one sticky root while `b` holds one of each.
        route_credit(&mut state, &root_turn(3, "root", false), Tick(3)).unwrap();
        assert_eq!(state.active_credit_count(&a).unwrap(), 2);
        assert_eq!(state.active_credit_count(&b).unwrap(), 1);

        let report = worker_incarnation_replaced(&mut state, &a, Tick(10));
        assert!(
            report.anomalous,
            "a replacement that stranded live work is anomalous outside teardown"
        );
        assert_eq!(
            report
                .terminal_returns
                .iter()
                .map(|event| (event.credit, event.kind))
                .collect::<Vec<_>>(),
            vec![
                (CreditId(1), CreditReturnKind::WorkerLoss),
                (CreditId(3), CreditReturnKind::WorkerLoss)
            ],
            "every credit the fenced incarnation held fails fast"
        );
        assert_eq!(
            report.evicted_sticky_roots,
            vec![CorrelationId::from("root")],
            "the predecessor's sticky root is evicted; the successor holds no session state"
        );
        assert!(
            !state.is_registered(&a) && !state.is_terminally_lost(&a),
            "the routing identity is unregistered but NOT terminally lost"
        );
        assert_eq!(
            state.active_credit_count(&b).unwrap(),
            1,
            "the surviving worker's credits are untouched"
        );
        assert_eq!(
            state.sticky_root_worker(&CorrelationId::from("other")),
            Some(&b),
            "the surviving worker's sticky root is untouched"
        );

        // The successor's announcement re-registers the identity rather than
        // being refused, and a duplicate announcement stays idempotent.
        assert_eq!(
            worker_ready(&mut state, a.clone(), Tick(20)).unwrap(),
            WorkerReadyOutcome::Registered
        );
        assert_eq!(
            worker_ready(&mut state, a.clone(), Tick(21)).unwrap(),
            WorkerReadyOutcome::AlreadyRegistered
        );
        assert_eq!(
            state.active_credit_count(&a).unwrap(),
            0,
            "the successor starts at zero load"
        );
    }

    /// Replacing an incarnation that held nothing reclaims nothing and is not
    /// anomalous; reporting the same replacement twice is safe.
    #[test]
    fn a_replaced_incarnation_holding_nothing_is_a_clean_idempotent_noop() {
        let mut state = RouterState::new();
        let (a, _b) = two_workers(&mut state);

        let first = worker_incarnation_replaced(&mut state, &a, Tick(10));
        assert!(!first.anomalous && first.terminal_returns.is_empty());
        assert!(first.evicted_sticky_roots.is_empty());
        // A repeated report (e.g. the drain racing a concurrent eviction) is a
        // no-op on the unregistered identity.
        let second = worker_incarnation_replaced(&mut state, &a, Tick(11));
        assert_eq!(second, first);

        assert_eq!(
            worker_ready(&mut state, a.clone(), Tick(20)).unwrap(),
            WorkerReadyOutcome::Registered
        );
    }

    /// Teardown suppression carries over from `worker_loss`: replacing an
    /// incarnation whose credits are already complete is a clean reclaim.
    #[test]
    fn a_replacement_after_credits_complete_is_not_anomalous() {
        let mut state = RouterState::new();
        let (a, _b) = two_workers(&mut state);
        route_credit(&mut state, &root_turn(1, "session", false), Tick(1)).unwrap();
        settle_credit(&mut state, &a, CreditId(1)).unwrap();

        state.mark_credits_complete();
        let report = worker_incarnation_replaced(&mut state, &a, Tick(10));
        assert!(
            !report.anomalous,
            "stranded sticky roots at run end are a clean shutdown, not a loss"
        );
        assert_eq!(report.evicted_sticky_roots.len(), 1);
        assert!(report.terminal_returns.is_empty());
    }

    /// A root's final turn whose sticky entry points at a departed
    /// worker must degrade gracefully, exactly as Python's `if load is not
    /// None` does, rather than failing `route_credit` after the credit has
    /// already been reserved on a live worker.
    #[test]
    fn a_root_final_turn_pinned_to_a_departed_worker_evicts_without_failing() {
        let mut state = RouterState::new();
        let a = WorkerId::from("worker-a");
        let b = WorkerId::from("worker-b");
        state.register_worker(a.clone(), Tick(0)).unwrap();
        state.register_worker(b.clone(), Tick(0)).unwrap();

        route_credit(&mut state, &root_turn(1, "root", false), Tick(1)).unwrap();
        state.test_only_detach_sticky_root_worker(&CorrelationId::from("root"));

        // A FINAL, fork-free turn skips the rebind branch entirely, so the
        // root-final block reads the detached (unregistered) owner.
        let outcome = route_credit(&mut state, &root_turn(2, "root", true), Tick(2))
            .expect("a dead pinned worker must not fail the route");
        let RouteOutcome::Dispatched { worker } = outcome else {
            panic!("expected a dispatch");
        };
        assert!(state.is_registered(&worker));
        assert!(
            state
                .sticky_root_worker(&CorrelationId::from("root"))
                .is_none(),
            "the root is still evicted"
        );
        // The live worker's session count is untouched: decrementing it would
        // drive it below the count it actually holds and let it win every
        // future tie-break.
        assert_eq!(state.active_sessions(&b).unwrap(), 0);
    }

    #[test]
    fn cancel_all_credits_snapshots_active_credits_per_worker_deterministically() {
        let mut state = RouterState::new();
        let (a, b) = two_workers(&mut state);
        route_credit(&mut state, &root_turn(1, "root-1", true), Tick(1)).unwrap();
        route_credit(&mut state, &root_turn(2, "root-2", true), Tick(2)).unwrap();

        let snapshot = cancel_all_credits(&mut state, Tick(3), 100);
        assert_eq!(
            snapshot,
            vec![
                (a.clone(), vec![CreditId(1)]),
                (b.clone(), vec![CreditId(2)])
            ]
        );
        assert!(state.is_cancelled(CreditId(1)));
        assert!(state.is_cancelled(CreditId(2)));
        assert!(state.is_cancellation_pending(Tick(3)));
    }

    #[test]
    fn a_pinned_credit_lands_on_its_pin_even_when_another_worker_wins_least_loaded() {
        let mut state = RouterState::new();
        let (a, b) = two_workers(&mut state);
        // Least-loaded would pick `a` (lowest id on a full tie); the pin wins.
        let outcome = route_credit_with(
            &mut state,
            &root_turn(1, "trace-1", true),
            WorkerSelection::Pinned(&b),
            Tick(1),
        )
        .unwrap();
        assert_eq!(outcome, RouteOutcome::Dispatched { worker: b.clone() });
        assert_eq!(state.active_credit_count(&b).unwrap(), 1);
        assert_eq!(state.active_credit_count(&a).unwrap(), 0);
        // A second pin to the now-busier worker is still honored.
        let outcome = route_credit_with(
            &mut state,
            &root_turn(2, "trace-2", true),
            WorkerSelection::Pinned(&b),
            Tick(2),
        )
        .unwrap();
        assert_eq!(outcome, RouteOutcome::Dispatched { worker: b.clone() });
        assert_eq!(state.active_credit_count(&b).unwrap(), 2);
    }

    #[test]
    fn a_pin_is_never_relaxed_and_a_rejected_pin_mutates_nothing() {
        let mut state = RouterState::new();
        let (a, b) = two_workers(&mut state);
        let gone = WorkerId::from("worker-gone");
        assert_eq!(
            route_credit_with(
                &mut state,
                &root_turn(1, "trace-1", true),
                WorkerSelection::Pinned(&gone),
                Tick(1),
            ),
            Err(RouterError::UnknownWorker(gone))
        );
        state.set_dispatchable(&b, false).unwrap();
        assert_eq!(
            route_credit_with(
                &mut state,
                &root_turn(2, "trace-2", true),
                WorkerSelection::Pinned(&b),
                Tick(2),
            ),
            Err(RouterError::PinnedWorkerUndispatchable(Box::new(b.clone())))
        );
        assert_eq!(state.active_credit_count(&a).unwrap(), 0);
        assert_eq!(state.active_credit_count(&b).unwrap(), 0);
    }

    #[test]
    fn a_pin_that_contradicts_a_live_sticky_binding_is_refused() {
        let mut state = RouterState::new();
        let (a, b) = two_workers(&mut state);
        // A multi-turn session binds to `a` on its first turn.
        route_credit(&mut state, &root_turn(1, "session", false), Tick(1)).unwrap();
        assert_eq!(
            state.sticky_root_worker(&CorrelationId::from("session")),
            Some(&a)
        );
        let conflict = route_credit_with(
            &mut state,
            &root_turn(2, "session", true),
            WorkerSelection::Pinned(&b),
            Tick(2),
        )
        .expect_err("a pin that contradicts a live binding is refused");
        assert_eq!(
            conflict,
            RouterError::PinnedPlacementConflict(Box::new(
                crate::routing::error::PinnedPlacementConflict {
                    correlation_id: CorrelationId::from("session"),
                    pinned: b.clone(),
                    bound: a.clone(),
                },
            ))
        );
        // Pinning to the bound worker is consistent and routes normally.
        assert_eq!(
            route_credit_with(
                &mut state,
                &root_turn(3, "session", true),
                WorkerSelection::Pinned(&a),
                Tick(3),
            )
            .unwrap(),
            RouteOutcome::Dispatched { worker: a }
        );
    }
}
