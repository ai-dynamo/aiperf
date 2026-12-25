// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Deterministic sticky session placement and the no-early-issue fence.
//!
//! This transport-free placement model decides *where* a session's
//! actions execute and *when* a staged action is allowed to issue. Three
//! properties are load-bearing:
//!
//! - **Sticky, reproducible assignment.** [`assign_worker_group`] hashes
//!   `(plan_digest, StableSessionKey)` with a domain-separated,
//!   length-prefixed BLAKE3 and takes the remainder over the worker group count. The
//!   same plan digest and session always select the same destination, so a
//!   controller restart reproduces its placement without replaying history and
//!   a session never splits across worker groups mid-run.
//! - **Route capacity is owned, not counted.** An installed route holds the
//!   `BudgetLease` it was admitted under
//!   ([`BudgetOwnedSessionRoute`]). Retiring a route drops the lease, which is
//!   what wakes a pending reservation. Because
//!   [`DistributedRouteAdmission`] holds only a cheap clone of the accounting
//!   handle and *no* reference to the route map, a terminal event can retire a
//!   route while a reservation is pending — the two are separately borrowable.
//! - **Prepare cannot issue.** [`ActiveExecutionSet::accept_prepare`] records
//!   staged state and has no argument, field, or captured handle through which
//!   an endpoint submitter is reachable. Only
//!   `ActiveExecutionSet::issue_if_fenced`, reached solely from
//!   [`ActiveExecutionSet::accept_release`], moves an entry to issued, and only
//!   on an exact `(plan_digest, route_id, action_id, global_sequence,
//!   ownership_epoch)` match. The moment that release is sent is decided by the
//!   controller's [`Clock`](aiperf_core::clock::Clock) alone ([`release_at_controller_target`]); a skewed
//!   worker group clock cannot move issue earlier because the worker group never reads a
//!   timestamp at all.
//!
//! The module is distributed-shaped but transport-free: it imports no Velo type
//! and performs no I/O, so its determinism is testable against the boundary.

use std::collections::BTreeMap;
use std::rc::Rc;

use serde::{Deserialize, Serialize};

use aiperf_core::clock::Clock;
use aiperf_core::digest::field_digest::update_field;
use aiperf_workloads::streaming::budget::{BudgetError, BudgetLease, StreamingResourceBudget};
use aiperf_workloads::streaming::failure::{
    PlacementFailureCode, StableStreamingFailure, StreamingFailureStage,
};
use aiperf_workloads::streaming::identity::{
    GlobalSequence, SessionCausalFrontier, SessionOwnershipEpoch, StableActionId, StableSessionKey,
};

/// Domain separator for sticky placement assignment.
///
/// Changing these bytes reassigns every session, so the value is versioned and
/// a bump is a deliberate, reviewable wire change.
const STICKY_PLACEMENT_DOMAIN: &[u8] = b"aiperf-streaming-sticky-placement-v1\0";

/// Exact byte charge retained by one installed route entry.
///
/// A single named constant rather than an ad-hoc `size_of` at each call site:
/// admission charges the same amount for every installed route.
pub const ROUTE_ENTRY_BYTES: usize =
    size_of::<StableSessionKey>() + size_of::<SessionRoute>() + size_of::<GlobalSequence>();

/// Select the destination worker group for one session under one plan.
///
/// Keyed by the plan digest so two runs with different plans do not share a
/// placement, and length-prefixed so no pair of distinct inputs can collide by
/// concatenation. `worker_group_count` is validated non-zero by
/// [`StickySessionPlacement::new`], so the remainder is total.
#[must_use]
pub fn assign_worker_group(
    plan_digest: &[u8; 32],
    session: StableSessionKey,
    worker_group_count: u32,
) -> u32 {
    let mut hasher = blake3::Hasher::new();
    update_field(&mut hasher, STICKY_PLACEMENT_DOMAIN);
    update_field(&mut hasher, plan_digest);
    update_field(&mut hasher, session.as_bytes());
    let digest = *hasher.finalize().as_bytes();
    let mut head = [0u8; 8];
    head.copy_from_slice(&digest[..8]);
    let raw = u64::from_le_bytes(head);
    // The remainder of a `u64` by a nonzero `u32` always fits a `u32`.
    (raw % u64::from(worker_group_count)) as u32
}

/// A placement failure with a stable stage and machine-readable code.
#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
#[error("placement failed: {}", self.code.code())]
pub struct PlacementError {
    code: PlacementFailureCode,
}

impl PlacementError {
    /// Construct a placement-stage failure.
    #[must_use]
    pub const fn placement(code: PlacementFailureCode) -> Self {
        Self { code }
    }

    /// Return the stable failure classification.
    #[must_use]
    pub const fn failure_code(self) -> PlacementFailureCode {
        self.code
    }
}

impl StableStreamingFailure for PlacementError {
    fn stage(&self) -> StreamingFailureStage {
        StreamingFailureStage::Placement
    }

    fn code(&self) -> &'static str {
        self.code.code()
    }
}

/// Map a budget outcome onto the placement failure vocabulary.
///
/// A closed budget is a cancellation, not a capacity problem: the run is
/// shutting down and retrying would never succeed.
const fn map_budget_error(error: BudgetError) -> PlacementError {
    match error {
        BudgetError::Closed => PlacementError::placement(PlacementFailureCode::Cancelled),
        _ => PlacementError::placement(PlacementFailureCode::RouteUnavailable),
    }
}

/// A session's pinned destination and its current ownership epoch.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SessionRoute {
    /// Stable route identifier stamped into every wire frame.
    pub route_id: u32,
    /// Destination worker group ordinal.
    pub destination_worker_group: u32,
    /// Monotonic fencing epoch for this owner.
    pub ownership_epoch: SessionOwnershipEpoch,
}

/// Ownership state of one session's pinned route.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum SessionRouteState {
    /// One committed owner.
    Owned(SessionRoute),
}

impl SessionRouteState {
    /// The owner that may currently issue.
    #[must_use]
    pub const fn authoritative(&self) -> &SessionRoute {
        match self {
            Self::Owned(route) => route,
        }
    }
}

/// One installed route holding the capacity it was admitted under.
///
/// The lease is the only owner of the route's charge, so removing the entry is
/// what returns capacity — there is no separate release path to forget.
#[derive(Debug)]
pub struct BudgetOwnedSessionRoute {
    /// Committed ownership.
    pub state: SessionRouteState,
    /// Non-cloneable lease released when the route retires.
    pub lease: BudgetLease,
    /// Greatest global sequence this policy has placed on the route.
    ///
    /// Retirement waits until the session's causal frontier covers this, so a
    /// route is never reused while an earlier action is still in flight.
    pub highest_sequence: GlobalSequence,
}

impl BudgetOwnedSessionRoute {
    /// The committed owner of this route.
    #[must_use]
    pub const fn route(&self) -> &SessionRoute {
        self.state.authoritative()
    }
}

/// Exact item-and-byte charge required to install one route.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PlacementRouteCharge {
    /// Session the route will be installed for.
    pub session: StableSessionKey,
    /// Objects retained by the route entry.
    pub items: usize,
    /// Bytes retained by the route entry.
    pub bytes: usize,
}

/// Admitted route capacity, not yet installed.
#[derive(Debug)]
pub struct PlacementRouteReservation {
    /// Session the capacity was admitted for.
    pub session: StableSessionKey,
    /// The admitted, non-cloneable capacity.
    pub lease: BudgetLease,
}

/// The route one action was placed on.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SessionPlacementDecision {
    /// Stable route identifier.
    pub route_id: u32,
    /// Destination worker group ordinal.
    pub destination_worker_group: u32,
    /// Fencing epoch of the owning session route.
    pub ownership_epoch: SessionOwnershipEpoch,
}

/// Separately borrowable async route-capacity owner.
///
/// Holds a cheap clone of the same accounting handle as the policy and **no**
/// reference to the route map. That split is what lets a terminal event retire
/// a route — dropping its lease — and thereby wake a `reserve_route` that is
/// already pending, without either side borrowing the other.
#[derive(Clone, Debug)]
pub struct DistributedRouteAdmission {
    route_budget: StreamingResourceBudget,
}

impl DistributedRouteAdmission {
    /// Construct an admission owner over the shared route budget.
    #[must_use]
    pub fn new(route_budget: StreamingResourceBudget) -> Self {
        Self { route_budget }
    }

    /// Await the exact charge for one route entry.
    pub async fn reserve_route(
        &mut self,
        charge: PlacementRouteCharge,
    ) -> Result<PlacementRouteReservation, PlacementError> {
        let lease = self
            .route_budget
            .acquire(charge.items, charge.bytes)
            .await
            .map_err(map_budget_error)?;
        Ok(PlacementRouteReservation {
            session: charge.session,
            lease,
        })
    }
}

/// Deterministic per-session distributed placement with owned route capacity.
///
/// `BTreeMap` keeps the route set in stable session-key order.
#[derive(Debug)]
pub struct StickySessionPlacement {
    plan_digest: [u8; 32],
    worker_group_count: u32,
    routes: BTreeMap<StableSessionKey, BudgetOwnedSessionRoute>,
    pending_reservation: Option<PlacementRouteReservation>,
    route_budget: StreamingResourceBudget,
}

impl StickySessionPlacement {
    /// Construct a placement policy for one plan over `worker_group_count` worker groups.
    ///
    /// A zero worker group count is refused here so the assignment remainder is total
    /// at every later call site.
    pub fn new(
        plan_digest: [u8; 32],
        worker_group_count: u32,
        route_budget: StreamingResourceBudget,
    ) -> Result<Self, PlacementError> {
        if worker_group_count == 0 {
            return Err(PlacementError::placement(
                PlacementFailureCode::RouteUnavailable,
            ));
        }
        Ok(Self {
            plan_digest,
            worker_group_count,
            routes: BTreeMap::new(),
            pending_reservation: None,
            route_budget,
        })
    }

    /// A separately owned admission handle over the same route budget.
    #[must_use]
    pub fn admission(&self) -> DistributedRouteAdmission {
        DistributedRouteAdmission::new(self.route_budget.clone())
    }

    /// Number of currently installed routes.
    #[must_use]
    pub fn installed_route_count(&self) -> usize {
        self.routes.len()
    }

    /// The charge a session needs, or `None` when it already owns a route.
    pub fn required_route_charge(
        &self,
        session: StableSessionKey,
    ) -> Result<Option<PlacementRouteCharge>, PlacementError> {
        if self.routes.contains_key(&session) {
            return Ok(None);
        }
        Ok(Some(PlacementRouteCharge {
            session,
            items: 1,
            bytes: ROUTE_ENTRY_BYTES,
        }))
    }

    /// Stage admitted capacity for the immediately following placement.
    ///
    /// Only one reservation may be pending: the fused pipeline performs install
    /// and place as adjacent serial operations with no intervening `.await`, so
    /// a second pending reservation is an invariant violation rather than a
    /// recoverable condition.
    pub fn install_pending_reservation(
        &mut self,
        reservation: PlacementRouteReservation,
    ) -> Result<(), PlacementError> {
        if self.pending_reservation.is_some() {
            return Err(PlacementError::placement(
                PlacementFailureCode::RouteUnavailable,
            ));
        }
        self.pending_reservation = Some(reservation);
        Ok(())
    }

    /// Resolve a destination for one session at one global sequence.
    ///
    /// An already-routed session returns its pinned destination and never
    /// consumes capacity. A new session consumes the pending reservation, which
    /// must name that exact session.
    pub fn place_session(
        &mut self,
        session: StableSessionKey,
        sequence: GlobalSequence,
    ) -> Result<SessionPlacementDecision, PlacementError> {
        if let Some(owned) = self.routes.get_mut(&session) {
            if self.pending_reservation.is_some() {
                return Err(PlacementError::placement(
                    PlacementFailureCode::RouteUnavailable,
                ));
            }
            if sequence > owned.highest_sequence {
                owned.highest_sequence = sequence;
            }
            return Ok(Self::decision(*owned.route()));
        }
        let Some(reservation) = self.pending_reservation.take() else {
            return Err(PlacementError::placement(
                PlacementFailureCode::RouteUnavailable,
            ));
        };
        if reservation.session != session {
            return Err(PlacementError::placement(
                PlacementFailureCode::RouteUnavailable,
            ));
        }
        let destination = assign_worker_group(&self.plan_digest, session, self.worker_group_count);
        let route = SessionRoute {
            route_id: destination,
            destination_worker_group: destination,
            ownership_epoch: SessionOwnershipEpoch::new(0),
        };
        self.routes.insert(
            session,
            BudgetOwnedSessionRoute {
                state: SessionRouteState::Owned(route),
                lease: reservation.lease,
                highest_sequence: sequence,
            },
        );
        Ok(Self::decision(route))
    }

    /// Retire a route once its frontier covers everything placed on it.
    ///
    /// Dropping the entry drops its lease, which returns capacity to the shared
    /// budget and wakes a pending `reserve_route` on the separately owned
    /// admission object. An unknown session is a no-op: terminal events are
    /// delivered at least once.
    pub fn retire_route_if_fenced(
        &mut self,
        session: StableSessionKey,
        ownership_epoch: SessionOwnershipEpoch,
        causal_frontier: &SessionCausalFrontier,
    ) -> Result<(), PlacementError> {
        let Some(owned) = self.routes.get(&session) else {
            return Ok(());
        };
        if owned.route().ownership_epoch != ownership_epoch {
            return Err(PlacementError::placement(
                PlacementFailureCode::StaleOwnershipEpoch,
            ));
        }
        if causal_frontier.through_sequence < owned.highest_sequence {
            return Ok(());
        }
        drop(self.routes.remove(&session));
        Ok(())
    }

    const fn decision(route: SessionRoute) -> SessionPlacementDecision {
        SessionPlacementDecision {
            route_id: route.route_id,
            destination_worker_group: route.destination_worker_group,
            ownership_epoch: route.ownership_epoch,
        }
    }
}

/// The exact tuple a release must carry to grant issue authority.
///
/// All five fields are compared. A release that matches four of them is not a
/// near miss to be tolerated: it names a different action, a different plan, or
/// a fenced owner, and issuing it would duplicate or misattribute load.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ReleaseFence {
    /// Plan the release was authored under.
    pub plan_digest: [u8; 32],
    /// Route the action was staged on.
    pub route_id: u32,
    /// Stable logical action identity.
    pub action_id: StableActionId,
    /// Stable global order of the staged action.
    pub global_sequence: GlobalSequence,
    /// Fencing epoch of the owning session route.
    pub ownership_epoch: SessionOwnershipEpoch,
}

/// Lifecycle of one entry in the active execution set.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StagedState {
    /// Prepared on the worker group; not yet granted issue authority.
    Staged,
    /// A matching release was accepted; the worker group may issue.
    Issued,
    /// A terminal event was accepted; the entry is being reclaimed.
    Terminal,
}

/// Outcome of a fenced release.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum IssueGrant {
    /// The action moved from staged to issued on this call.
    Issued,
    /// A byte-identical release already granted authority; nothing changed.
    AlreadyIssued,
}

/// One staged action and the fence it must be released against.
///
/// Deliberately holds no submitter, no endpoint handle, and no [`Clock`]: the
/// type is the fence. Adding any of those fields would make the prepare path
/// able to issue, which is exactly the invariant this module exists to hold.
#[derive(Clone, Copy, Debug)]
struct ActiveExecutionEntry {
    plan_digest: [u8; 32],
    global_sequence: GlobalSequence,
    ownership_epoch: SessionOwnershipEpoch,
    state: StagedState,
}

/// Controller-side set of actions staged on worker groups and awaiting release.
///
/// [`ActiveExecutionSet::accept_prepare`] can only ever stage. Issue authority
/// is granted exclusively by `ActiveExecutionSet::issue_if_fenced`, which is
/// private and reachable only through
/// [`ActiveExecutionSet::accept_release`]. There is no field on this type, nor
/// any argument to the prepare path, through which an endpoint action submitter
/// is reachable.
#[derive(Debug, Default)]
pub struct ActiveExecutionSet {
    entries: BTreeMap<(u32, StableActionId), ActiveExecutionEntry>,
    issued: u64,
}

impl ActiveExecutionSet {
    /// Construct an empty active set.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Record one action as staged. This path never issues.
    ///
    /// A byte-identical re-prepare is idempotent, because prepare frames are
    /// retransmitted on reconnect. A conflicting re-prepare for the same
    /// `(route_id, action_id)` is refused and leaves the existing entry intact.
    pub fn accept_prepare(&mut self, fence: ReleaseFence) -> Result<(), PlacementError> {
        let key = (fence.route_id, fence.action_id);
        if let Some(existing) = self.entries.get(&key) {
            if existing.plan_digest == fence.plan_digest
                && existing.global_sequence == fence.global_sequence
                && existing.ownership_epoch == fence.ownership_epoch
            {
                return Ok(());
            }
            return Err(PlacementError::placement(
                PlacementFailureCode::RouteUnavailable,
            ));
        }
        self.entries.insert(
            key,
            ActiveExecutionEntry {
                plan_digest: fence.plan_digest,
                global_sequence: fence.global_sequence,
                ownership_epoch: fence.ownership_epoch,
                state: StagedState::Staged,
            },
        );
        Ok(())
    }

    /// Validate the exact release tuple, then grant issue authority once.
    pub fn accept_release(&mut self, fence: &ReleaseFence) -> Result<IssueGrant, PlacementError> {
        self.issue_if_fenced(fence)
    }

    /// The single path from staged to issued.
    ///
    /// Every rejection leaves the entry staged — fenced, but neither issued nor
    /// dropped — so a late or corrected release can still arrive.
    fn issue_if_fenced(&mut self, fence: &ReleaseFence) -> Result<IssueGrant, PlacementError> {
        let Some(entry) = self.entries.get_mut(&(fence.route_id, fence.action_id)) else {
            return Err(PlacementError::placement(
                PlacementFailureCode::RouteUnavailable,
            ));
        };
        if entry.plan_digest != fence.plan_digest {
            return Err(PlacementError::placement(
                PlacementFailureCode::DigestMismatch,
            ));
        }
        if fence.ownership_epoch != entry.ownership_epoch {
            // A worker group holds no epoch counter of its own and never infers one, so
            // both directions of inequality are the same refusal: the release
            // names an owner this staged action was not prepared under. The
            // entry stays staged so a corrected release can still arrive.
            return Err(PlacementError::placement(
                PlacementFailureCode::StaleOwnershipEpoch,
            ));
        }
        if entry.global_sequence != fence.global_sequence {
            return Err(PlacementError::placement(
                PlacementFailureCode::RouteUnavailable,
            ));
        }
        match entry.state {
            StagedState::Staged => {
                entry.state = StagedState::Issued;
                self.issued = self.issued.saturating_add(1);
                Ok(IssueGrant::Issued)
            }
            StagedState::Issued => Ok(IssueGrant::AlreadyIssued),
            StagedState::Terminal => Err(PlacementError::placement(
                PlacementFailureCode::RouteUnavailable,
            )),
        }
    }

    /// Number of actions currently staged and not yet issued.
    #[must_use]
    pub fn staged_count(&self) -> usize {
        self.entries
            .values()
            .filter(|entry| entry.state == StagedState::Staged)
            .count()
    }

    /// Total actions this set has ever granted issue authority to.
    #[must_use]
    pub const fn issued_count(&self) -> u64 {
        self.issued
    }
}

/// Sink for a controller-authored release.
///
/// Kept abstract so [`release_at_controller_target`] can be exercised under a
/// virtual clock without a transport, and so the transfer plane remains the
/// only thing that knows how a release reaches the wire.
pub trait ReleaseSubmitter {
    /// Send one authenticated release for the fenced action.
    fn submit_release(&mut self, fence: &ReleaseFence) -> Result<(), PlacementError>;
}

/// Sleep on the controller's clock until the authored release coordinate, then
/// send the release.
///
/// The worker group never reads, compares, or interprets this timestamp; it only
/// observes that a valid release arrived. That is what makes a skewed worker group
/// clock unable to move issue earlier. [`Clock::sleep_until`] resolves a target
/// already in the past after a single yield, so an overdue release fires
/// immediately; the subtraction below is only a representability check, because
/// an `i64` overflow between the two coordinates is the one target that cannot be
/// expressed.
pub async fn release_at_controller_target<S: ReleaseSubmitter>(
    clock: Rc<dyn Clock>,
    target_ns: i64,
    submitter: &mut S,
    fence: ReleaseFence,
) -> Result<(), PlacementError> {
    target_ns
        .checked_sub(clock.now_ns())
        .ok_or_else(|| PlacementError::placement(PlacementFailureCode::TargetOverflow))?;
    clock.sleep_until(target_ns).await;
    submitter.submit_release(&fence)
}
