// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Leased credit accounting for the distributed credit plane.
//!
//! A lease declares one worker group's exact credit set for one reconcile epoch
//! under the issuer-push flow: the issuer routes credits to members, and the
//! ledger conserves the global budget exactly. Every granted credit is at all
//! times in exactly one of {available (granted, not yet dispatched), dispatched
//! (started, not yet terminally reported), settled}, and the run totals satisfy
//! `granted == live + settled + reclaimed + lost` at every operation boundary.
//!
//! Ownership transitions at [`LeaseLedger::start`](crate::distributed::credit::lease::LeaseLedger::start), never at a wire boundary
//! the ledger cannot see: an available credit has never been transferred, so
//! the member cannot own it. The caller must call `start` BEFORE submitting
//! any wire artifact that lets the member run the credit — including a grant
//! message that itself authorizes autonomous draws, which transfers every
//! credit it names. A transferred credit the member's fenced ack attests
//! unstarted keeps its ownership until that exact ack lands.
//!
//! Reclaim fencing: the issuer never reclaims on its own time. A controller-clock
//! expiry stops NEW dispatches against the lease but reclaims nothing —
//! possibly-delivered work is never taken back by a timer. The unstarted
//! remainder returns only through a fenced revoke the worker acknowledges with
//! its exact unstarted proof or a fenced named cancel the worker answers. A
//! started credit keeps its ownership until it settles — cancel never
//! tombstones it, and retired leases leave no state behind.
//!
//! Leasing is not enabled in production: `ControllerCreditIssuer::admit_lease_phase`
//! has test callers only, and the issuer grants with controller-clock `expires_at`
//! set to `None`. The expiry and fenced lease-reclaim machinery here is not a
//! production recovery guarantee. `ControllerCreditDispatcher::cancel_all` DOES have a
//! production caller in the agentic issuer; that ordinary-credit cancellation
//! path does not independently admit or activate a lease.
//!
//! For test-admitted leases, worker-group shutdown retains lease and router
//! accounting so late real terminals still land. An authenticated terminal
//! settles the issuer's in-flight cursor even if supplemental lease accounting
//! fails; the error fails the issue loop and retains unresolved lease authority
//! and its retention charges, rather than silently hanging or reclaiming it.
//!
//! [`LeaseLedger::reconcile_member_loss`](crate::distributed::credit::lease::LeaseLedger::reconcile_member_loss) models settlement after proven process
//! death, but has no production caller. The issuer has no such proof channel:
//! liveness timeout returns `UnresolvedLeaseAuthority` and retains all charges,
//! rather than interpreting silence as death. Consequently `Conservation::lost`
//! remains zero in production; its nonzero accounting is exercised by ledger
//! tests only. Process-death reconciliation is not an integrated capability.
//!
//! This ledger introduces no concurrency cap: the uncapped authored flow is
//! untouched, and a lease only bounds which credits a member owns. Phase
//! eligibility for leasing is UNPROVEN until production integration and
//! rate-fidelity evidence exist; nothing here makes a phase lease-safe by
//! construction.

use std::collections::{BTreeMap, BTreeSet};

use aiperf_workloads::routing::ids::{CreditId, Tick};

/// One lease's identity: the reconcile epoch, the planned member, and a
/// per-member monotonic ordinal. Identity is explicit, never positional.
#[derive(
    Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, serde::Serialize, serde::Deserialize,
)]
#[serde(deny_unknown_fields)]
pub struct LeaseId {
    /// The ledger's reconcile epoch at grant time.
    pub epoch: u64,
    /// The planned worker group holding the lease.
    pub member: u32,
    /// Per-member monotonic lease ordinal.
    pub ordinal: u64,
}

/// Independently admitted resources for one member's active authored phase.
/// This is local prepared state, not a Grant-selected wire configuration.
/// Admission must bind the same values on both peers before enabling leasing.
#[derive(Clone, Copy, Debug)]
pub struct LeasePhaseAdmission {
    /// Authored phase whose gate has opened locally.
    pub phase: u32,
    /// Reconcile epoch authorized for new leases.
    pub epoch: u64,
    /// Independently authorized receipt-relative TTL; expiry stops draws only.
    /// Test-admitted count-only phases use None; production does not admit
    /// leases. This is not a duration anchor.
    pub expires_in_ns: Option<u64>,
    /// Local draw ceiling, independent of worker-thread width. The issuer's
    /// canonical global cap still includes every undrawn and unreported credit.
    pub concurrency_cap: u32,
    /// Local prefill ceiling; FirstToken releases a slot, not ownership.
    pub prefill_budget: Option<u32>,
    /// Maximum live inventory entries, including drawn unreported work.
    pub max_retained_items: usize,
    /// Maximum retained entry charge, including variable correlation bytes.
    pub max_retained_bytes: usize,
    /// Actual transport payload budget after admitted wrapper overhead.
    pub eager_budget: super::protocol::eager::EagerBudget,
    /// Maximum authority items in one Grant, from the admitted command budget.
    pub max_grant_items: usize,
}

impl LeasePhaseAdmission {
    /// Reject unusable admissions rather than silently clamping concurrency.
    pub fn validate(self) -> Result<(), LeaseError> {
        if self.concurrency_cap == 0
            || self.prefill_budget == Some(0)
            || self.max_retained_items == 0
            || self.max_retained_bytes == 0
            || self.max_grant_items == 0
        {
            return Err(LeaseError::InvalidAdmission);
        }
        self.deferred_ordinary_limits()?;
        Ok(())
    }

    /// Bound mixed-path deferral, including one transient read-before-emit
    /// frame. A member switches permanently to ordinary traffic on fallback,
    /// so deferred work cannot accumulate across later Grant/refill cycles.
    pub fn deferred_ordinary_limits(self) -> Result<(usize, usize), LeaseError> {
        let items = self
            .max_retained_items
            .checked_add(1)
            .ok_or(LeaseError::InvalidAdmission)?;
        let per_item = self
            .eager_budget
            .payload_limit()
            .checked_add(retained_entry_overhead())
            .ok_or(LeaseError::InvalidAdmission)?;
        let bytes = items
            .checked_mul(per_item)
            .ok_or(LeaseError::InvalidAdmission)?;
        Ok((items, bytes))
    }
}

/// Fixed per-entry retention charge, apart from the variable identity bytes.
pub fn retained_entry_overhead() -> usize {
    std::mem::size_of::<super::protocol::CreditDispatch>()
        + 2 * std::mem::size_of::<(super::protocol::CreditDispatch, u64)>()
}

/// Per-entry inventory retention charge, shared by producer and consumer.
/// Both variable strings and the two per-credit indexes remain charged until
/// the credit is removed; a slow sibling cannot pin a settled entry's charge.
pub fn retained_entry_bytes(record: &super::protocol::CreditDispatch) -> usize {
    retained_entry_overhead()
        + record.x_correlation_id.as_str().len()
        + record
            .parent_correlation_id
            .as_ref()
            .map_or(0, |id| id.as_str().len())
        + record
            .cache_bust
            .as_ref()
            .map_or(0, |marker| marker.text.len())
}

/// Why a lease operation was refused. Every variant is a distinct accounting
/// fact; none is retried silently by the ledger.
#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum LeaseError {
    /// The independently admitted phase resources cannot hold work.
    #[error("invalid admitted lease resources")]
    InvalidAdmission,
    /// A grant must cover at least one credit.
    #[error("a lease grant must cover at least one credit")]
    EmptyGrant,
    /// The lease was never granted or has already retired.
    #[error("unknown or retired lease")]
    UnknownLease,
    /// A granted credit is already live in another lease.
    #[error("a granted credit is already live in another lease")]
    CreditOverlap,
    /// A fence is already open on the lease or credit.
    #[error("a fence is already open on the lease or credit")]
    FenceOpen,
    /// An ack arrived with no fence open.
    #[error("no fence is open on the lease")]
    NoFenceOpen,
    /// The dispatch came at or after the lease's controller-clock expiry. The
    /// credit stays leased; nothing is reclaimed by the deadline.
    #[error("the lease expired for new dispatches")]
    LeaseExpired,
    /// Dispatches stop once a revoke fence is open.
    #[error("the lease is fenced")]
    LeaseFenced,
    /// The credit is not covered by the lease.
    #[error("the credit is not covered by the lease")]
    UnknownCredit,
    /// Only an available credit can be dispatched.
    #[error("only an available credit can be dispatched")]
    NotAvailable,
    /// Only a dispatched credit can settle.
    #[error("only a dispatched credit can settle")]
    NotStarted,
    /// The credit already settled; a second terminal report is refused.
    #[error("the credit already settled")]
    DuplicateSettlement,
    /// The credit's cancel is already fenced.
    #[error("the credit's cancel is already fenced")]
    DuplicateCancel,
    /// The ack's proven-unstarted set is not exact: it repeats an id, names
    /// settled work, or omits never-dispatched work — so it proves nothing and
    /// nothing is reclaimed.
    #[error("the ack's unstarted proof conflicts with the ledger")]
    ConflictingProof,
    /// A cancel answered "started" for a credit never dispatched is impossible.
    #[error("a cancel answered started for an undispatched credit")]
    StartedUndispatched,
}

/// Per-credit state inside one lease. Reclaimed credits leave the lease's live
/// set; nothing tombstones.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum CreditState {
    /// In the lease and never transferred to the member: the member cannot
    /// own it, so a named cancel reclaims it immediately and a revoke proof
    /// must name it.
    Available,
    /// Dispatched to the member (started), not yet terminally reported.
    Dispatched,
    /// A cancel fence is open on a dispatched credit.
    CancelPending,
    /// Terminally reported.
    Settled,
}

/// One live lease's accounting state.
struct LeaseState {
    /// The granted credits in grant order.
    credits: Vec<CreditId>,
    /// Per-credit state, parallel to `credits`.
    states: Vec<CreditState>,
    /// The controller-clock deadline for new dispatches (never a reclaim).
    expires_at: Option<Tick>,
    /// Live counts by state; the exact conservation inputs.
    available: u64,
    dispatched: u64,
    cancel_pending: u64,
    settled: u64,
    /// A whole-lease revoke fence is open.
    revoke_open: bool,
    /// The fence is closed to new dispatches (ack applied); settlements of
    /// already-dispatched credits still land until retirement.
    closed: bool,
}

impl LeaseState {
    fn index(&self, credit: CreditId) -> Option<usize> {
        // The granted set is small (one lease's budget); the parallel-vector
        // lookup keeps identity exact with no second map.
        self.credits.iter().position(|id| *id == credit)
    }

    fn is_live(&self) -> bool {
        self.available + self.dispatched + self.cancel_pending > 0
    }
}

/// The ledger's exact global accounting at one point in time.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Conservation {
    /// Credits granted across all leases, live and retired.
    pub granted: u64,
    /// Live in leases: available plus dispatched-unreported plus
    /// cancel-fenced.
    pub live: u64,
    /// Terminally reported.
    pub settled: u64,
    /// Returned to the issuer through a fence or proven process loss.
    pub reclaimed: u64,
    /// Settled as lost on proven process loss.
    pub lost: u64,
}

impl Conservation {
    /// The conservation invariant: every granted credit is accounted.
    pub fn holds(&self) -> bool {
        self.granted == self.live + self.settled + self.reclaimed + self.lost
    }
}

/// The dispatcher-owned lease ledger: the authority over grant, dispatch,
/// settlement, fenced revoke/cancel, and reconcile-on-loss.
///
/// Time enters only through the lease descriptor: a controller-clock expiry
/// stops new dispatches, and the ledger never time-reclaims. The credit lane's
/// order is the worker's own order, so a fenced ack proves the worker's
/// unstarted set at the fence: work dispatched but not yet reported keeps its
/// ownership until its terminal report lands.
#[derive(Default)]
pub struct LeaseLedger {
    /// Current reconcile epoch; bumped on each proven process loss.
    epoch: u64,
    /// Per-member monotonic lease ordinal.
    next_ordinal: BTreeMap<u32, u64>,
    /// Live leases only; retired leases leave no state.
    leases: BTreeMap<LeaseId, LeaseState>,
    /// Defensive non-overlap index: a credit is live in at most one lease.
    live_credits: BTreeMap<CreditId, LeaseId>,
    granted: u64,
    settled: u64,
    reclaimed: u64,
    lost: u64,
}

impl LeaseLedger {
    /// A fresh ledger at reconcile epoch zero.
    pub fn new() -> Self {
        Self::default()
    }

    /// Current reconciliation epoch; admission must bind it before minting.
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Grant `member` a lease over exactly `credits`, with an optional
    /// controller-clock `expires_at` gating new dispatches. Credits must be
    /// non-empty and not live in any other lease.
    ///
    /// The granted credits are available — never transferred. The caller
    /// defines the ownership transition before any grant is submitted on the
    /// wire: if the grant message itself authorizes the member's autonomous
    /// draws, every granted credit must be transitioned with [`Self::start`]
    /// first, because the member may start any of them on receipt.
    pub fn grant(
        &mut self,
        member: u32,
        expires_at: Option<Tick>,
        credits: Vec<CreditId>,
    ) -> Result<LeaseId, LeaseError> {
        if credits.is_empty() {
            return Err(LeaseError::EmptyGrant);
        }
        let mut seen = BTreeSet::new();
        for credit in &credits {
            if !seen.insert(*credit) || self.live_credits.contains_key(credit) {
                return Err(LeaseError::CreditOverlap);
            }
        }
        let ordinal = self.next_ordinal.entry(member).or_insert(0);
        let id = LeaseId {
            epoch: self.epoch,
            member,
            ordinal: *ordinal,
        };
        *ordinal += 1;
        let granted = credits.len() as u64;
        for credit in &credits {
            self.live_credits.insert(*credit, id);
        }
        self.leases.insert(
            id,
            LeaseState {
                states: vec![CreditState::Available; credits.len()],
                credits,
                expires_at,
                available: granted,
                dispatched: 0,
                cancel_pending: 0,
                settled: 0,
                revoke_open: false,
                closed: false,
            },
        );
        self.granted += granted;
        Ok(id)
    }

    /// Dispatch one available credit to the member. This call IS the ownership
    /// transition: from here the member may own the credit, so it must precede
    /// any wire artifact that lets the member run it. A controller-clock expiry
    /// refuses new dispatches without reclaiming anything; a fenced lease
    /// refuses them too.
    pub fn start(&mut self, lease: LeaseId, credit: CreditId, now: Tick) -> Result<(), LeaseError> {
        let state = self
            .leases
            .get_mut(&lease)
            .ok_or(LeaseError::UnknownLease)?;
        if state.closed || state.revoke_open {
            return Err(LeaseError::LeaseFenced);
        }
        if let Some(expiry) = state.expires_at
            && now >= expiry
        {
            return Err(LeaseError::LeaseExpired);
        }
        let index = state.index(credit).ok_or(LeaseError::UnknownCredit)?;
        if state.states[index] != CreditState::Available {
            return Err(LeaseError::NotAvailable);
        }
        state.states[index] = CreditState::Dispatched;
        state.available -= 1;
        state.dispatched += 1;
        Ok(())
    }

    /// Settle one dispatched credit's terminal report. Duplicates and
    /// settlements for retired leases are rejected; a fully-accounted lease
    /// retires (its state is dropped, not tombstoned).
    pub fn settle(&mut self, lease: LeaseId, credit: CreditId) -> Result<(), LeaseError> {
        let state = self
            .leases
            .get_mut(&lease)
            .ok_or(LeaseError::UnknownLease)?;
        let index = state.index(credit).ok_or(LeaseError::UnknownCredit)?;
        match state.states[index] {
            CreditState::Settled => return Err(LeaseError::DuplicateSettlement),
            CreditState::Dispatched | CreditState::CancelPending => {}
            _ => return Err(LeaseError::NotStarted),
        }
        if state.states[index] == CreditState::CancelPending {
            state.cancel_pending -= 1;
        } else {
            state.dispatched -= 1;
        }
        state.states[index] = CreditState::Settled;
        state.settled += 1;
        self.settled += 1;
        self.live_credits.remove(&credit);
        if !state.is_live() {
            self.leases.remove(&lease);
        }
        Ok(())
    }

    /// The live lease owning a credit, if it has not terminally reconciled.
    pub fn lease_of(&self, credit: CreditId) -> Option<LeaseId> {
        self.live_credits.get(&credit).copied()
    }

    /// Settle a credit's terminal report by its identity alone, routing to the
    /// owning lease. Returns `UnknownCredit` for a credit no live lease holds
    /// (the ordinary path's credits are not leased).
    pub fn settle_credit(&mut self, credit: CreditId) -> Result<(), LeaseError> {
        let lease = self
            .live_credits
            .get(&credit)
            .copied()
            .ok_or(LeaseError::UnknownCredit)?;
        self.settle(lease, credit)
    }

    /// Open the whole-lease revoke fence: new dispatches stop. Nothing is
    /// reclaimed until the worker acknowledges with its exact unstarted proof.
    pub fn revoke(&mut self, lease: LeaseId) -> Result<(), LeaseError> {
        let state = self
            .leases
            .get_mut(&lease)
            .ok_or(LeaseError::UnknownLease)?;
        if state.revoke_open || state.closed {
            return Err(LeaseError::FenceOpen);
        }
        state.revoke_open = true;
        Ok(())
    }

    /// Apply the worker's fenced ack: reclaim exactly the proven-unstarted set
    /// (granted credits the worker never started). A proof naming settled work
    /// is a conflict — nothing is reclaimed. A proof omitting a never-dispatched
    /// credit is a conflict too: the worker cannot have started it, so the proof
    /// is not exact. Dispatched credits the proof does not name keep their
    /// ownership and settle later; transferred credits the proof attests
    /// unstarted are retained until this exact ack, never reclaimed earlier.
    ///
    /// The proof is validated as a whole before anything mutates: it is a set,
    /// so a repeated id — or any other conflict — rejects the ack with the
    /// ledger unchanged and the fence still open for an exact retry.
    #[expect(
        clippy::expect_used,
        clippy::unreachable,
        reason = "invariant: every entry of the revoke proof was validated as covered by this lease and unsettled before this loop"
    )]
    pub fn revoke_ack(
        &mut self,
        lease: LeaseId,
        unstarted: Vec<CreditId>,
    ) -> Result<(), LeaseError> {
        let state = self
            .leases
            .get_mut(&lease)
            .ok_or(LeaseError::UnknownLease)?;
        if !state.revoke_open || state.closed {
            return Err(LeaseError::NoFenceOpen);
        }
        // A proof is a set: a repeated id would be reclaimed twice by the loop
        // below, so the whole ack is a conflict. Checking here, before any
        // mutation, keeps a rejected ack from changing the ledger at all.
        let mut seen = BTreeSet::new();
        for credit in &unstarted {
            if !seen.insert(*credit) {
                return Err(LeaseError::ConflictingProof);
            }
        }
        for credit in &unstarted {
            let index = state.index(*credit).ok_or(LeaseError::UnknownCredit)?;
            match state.states[index] {
                CreditState::Available | CreditState::Dispatched | CreditState::CancelPending => {}
                // The proof must not name settled work.
                CreditState::Settled => return Err(LeaseError::ConflictingProof),
            }
        }
        // The proof must account for every never-dispatched credit: the worker
        // cannot have started one, so omitting it is not an exact proof.
        for index in 0..state.states.len() {
            if state.states[index] == CreditState::Available
                && !unstarted.contains(&state.credits[index])
            {
                return Err(LeaseError::ConflictingProof);
            }
        }
        // Fully validated: every entry is covered by the lease, unsettled, and
        // unique, so this loop has no failure path.
        for credit in &unstarted {
            let index = state.index(*credit).expect("the proof was validated");
            match state.states[index] {
                CreditState::Available => state.available -= 1,
                CreditState::CancelPending => state.cancel_pending -= 1,
                // The worker attests it never started these dispatched credits;
                // the lane's order makes the fence exact.
                CreditState::Dispatched => state.dispatched -= 1,
                CreditState::Settled => unreachable!("the proof was validated"),
            }
            state.states[index] = CreditState::Settled;
            state.settled += 1;
            self.reclaimed += 1;
            self.live_credits.remove(credit);
        }
        state.revoke_open = false;
        state.closed = true;
        if !state.is_live() {
            self.leases.remove(&lease);
        }
        Ok(())
    }

    /// Open a named-cancel fence on one credit. A credit never dispatched is
    /// reclaimed immediately — safe ONLY because available means never
    /// transferred: the worker cannot hold it, and a delayed "started" report
    /// never retroactively transfers ownership. What the worker might hold
    /// must come through the fence: under an autonomous-draw grant the caller
    /// transferred every granted credit with [`Self::start`] before the grant
    /// was submitted, so those credits are dispatched and their cancel waits
    /// for the worker's answer — never inferred not-started from a missing or
    /// delayed report. Started work keeps its ownership until completion.
    pub fn cancel(&mut self, lease: LeaseId, credit: CreditId) -> Result<(), LeaseError> {
        let state = self
            .leases
            .get_mut(&lease)
            .ok_or(LeaseError::UnknownLease)?;
        if state.closed {
            return Err(LeaseError::LeaseFenced);
        }
        let index = state.index(credit).ok_or(LeaseError::UnknownCredit)?;
        match state.states[index] {
            CreditState::Available => {
                state.states[index] = CreditState::Settled;
                state.available -= 1;
                state.settled += 1;
                self.reclaimed += 1;
                self.live_credits.remove(&credit);
                if !state.is_live() {
                    self.leases.remove(&lease);
                }
                Ok(())
            }
            CreditState::Dispatched => {
                state.states[index] = CreditState::CancelPending;
                state.dispatched -= 1;
                state.cancel_pending += 1;
                Ok(())
            }
            CreditState::CancelPending => Err(LeaseError::DuplicateCancel),
            CreditState::Settled => Err(LeaseError::DuplicateSettlement),
        }
    }

    /// Answer a named-cancel fence: `was_started = false` reclaims the credit
    /// (the worker never started it); `was_started = true` returns it to
    /// dispatched ownership (its terminal report settles it later).
    #[cfg(any(test, feature = "test-util"))]
    pub fn cancel_ack(
        &mut self,
        lease: LeaseId,
        credit: CreditId,
        was_started: bool,
    ) -> Result<(), LeaseError> {
        let state = self
            .leases
            .get_mut(&lease)
            .ok_or(LeaseError::UnknownLease)?;
        let index = state.index(credit).ok_or(LeaseError::UnknownCredit)?;
        if state.states[index] != CreditState::CancelPending {
            return Err(LeaseError::NoFenceOpen);
        }
        if was_started {
            state.states[index] = CreditState::Dispatched;
            state.cancel_pending -= 1;
            state.dispatched += 1;
        } else {
            state.states[index] = CreditState::Settled;
            state.cancel_pending -= 1;
            state.settled += 1;
            self.reclaimed += 1;
            self.live_credits.remove(&credit);
        }
        if !state.is_live() {
            self.leases.remove(&lease);
        }
        Ok(())
    }

    /// Proven process loss: retire every live lease of `member` atomically —
    /// available credits are reclaimed, dispatched-unreported and cancel-fenced
    /// credits settle as lost, and the epoch advances so stale reports against
    /// the member's old leases are rejected by identity.
    ///
    /// Ledger primitive only, currently exercised by tests: production does not
    /// establish process-death proof and must not call this on liveness timeout.
    pub fn reconcile_member_loss(&mut self, member: u32) -> MemberLossReport {
        self.epoch += 1;
        let mut reclaimed = 0;
        let mut lost = 0;
        let stale: Vec<LeaseId> = self
            .leases
            .keys()
            .filter(|lease| lease.member == member)
            .copied()
            .collect();
        for id in stale {
            let Some(state) = self.leases.remove(&id) else {
                continue;
            };
            for credit in &state.credits {
                self.live_credits.remove(credit);
            }
            reclaimed += state.available;
            // CancelPending is transferred authority, not proof of an
            // unstarted request. Proven death settles it as lost too.
            lost += state.dispatched + state.cancel_pending;
        }
        self.reclaimed += reclaimed;
        self.lost += lost;
        MemberLossReport { reclaimed, lost }
    }

    /// The exact global accounting at this point: `granted == live + settled +
    /// reclaimed + lost` at every operation boundary.
    pub fn conservation(&self) -> Conservation {
        let live = self
            .leases
            .values()
            .map(|state| state.available + state.dispatched + state.cancel_pending)
            .sum();
        Conservation {
            granted: self.granted,
            live,
            settled: self.settled,
            reclaimed: self.reclaimed,
            lost: self.lost,
        }
    }
}

/// The outcome of a proven process loss: credits reclaimed as unstarted and
/// credits settled as lost (dispatched but never reported).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MemberLossReport {
    /// Credits returned unstarted.
    pub reclaimed: u64,
    /// Dispatched-unreported credits settled as lost.
    pub lost: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn credits(range: std::ops::Range<u64>) -> Vec<CreditId> {
        range.map(CreditId).collect()
    }

    fn assert_conserves(ledger: &LeaseLedger) {
        let report = ledger.conservation();
        assert!(
            report.holds(),
            "conservation violated: {report:?} — granted {} != live {} + settled {} + reclaimed {} + lost {}",
            report.granted,
            report.live,
            report.settled,
            report.reclaimed,
            report.lost,
        );
    }

    #[test]
    fn grant_dispatch_settle_conserves_exactly() {
        let mut ledger = LeaseLedger::new();
        let lease = ledger.grant(0, None, credits(0..4)).expect("grant");
        assert_conserves(&ledger);
        ledger.start(lease, CreditId(0), Tick(0)).expect("dispatch");
        ledger.settle(lease, CreditId(0)).expect("settle");
        assert_conserves(&ledger);
        for id in 1..4u64 {
            ledger
                .start(lease, CreditId(id), Tick(0))
                .expect("dispatch");
            ledger.settle(lease, CreditId(id)).expect("settle");
        }
        assert_conserves(&ledger);
        // Fully settled: the lease retired, and reports against it are stale.
        assert_eq!(
            ledger.start(lease, CreditId(0), Tick(0)),
            Err(LeaseError::UnknownLease)
        );
        assert_eq!(
            ledger.settle(lease, CreditId(0)),
            Err(LeaseError::UnknownLease)
        );
    }

    #[test]
    fn duplicate_and_stale_settlements_are_rejected() {
        let mut ledger = LeaseLedger::new();
        let lease = ledger.grant(0, None, credits(0..2)).expect("grant");
        ledger.start(lease, CreditId(0), Tick(0)).expect("dispatch");
        ledger.settle(lease, CreditId(0)).expect("first settle");
        // The other credit keeps the lease live, so a second report for the
        // settled credit is a duplicate, not a stale-lease error.
        assert_eq!(
            ledger.settle(lease, CreditId(0)),
            Err(LeaseError::DuplicateSettlement),
            "the live lease refuses a second settlement of the same credit"
        );
        assert_eq!(
            ledger.settle(lease, CreditId(1)),
            Err(LeaseError::NotStarted),
            "an undispatched credit cannot settle"
        );
        assert_conserves(&ledger);
    }

    #[test]
    fn rejected_identity_settlement_retains_authority_until_valid_transition() {
        let mut ledger = LeaseLedger::new();
        let lease = ledger.grant(0, None, credits(0..2)).unwrap();
        let before = ledger.conservation();
        assert_eq!(
            ledger.settle_credit(CreditId(0)),
            Err(LeaseError::NotStarted)
        );
        assert_eq!(ledger.conservation(), before);
        assert_eq!(ledger.lease_of(CreditId(0)), Some(lease));
        assert_eq!(ledger.lease_of(CreditId(1)), Some(lease));
        ledger.start(lease, CreditId(0), Tick(0)).unwrap();
        ledger.settle_credit(CreditId(0)).unwrap();
        assert_eq!(ledger.conservation().live, 1);
        assert_eq!(ledger.conservation().settled, 1);
        assert_eq!(ledger.lease_of(CreditId(1)), Some(lease));
        assert_conserves(&ledger);
    }

    #[test]
    fn expiry_stops_new_dispatches_without_reclaiming() {
        let mut ledger = LeaseLedger::new();
        let lease = ledger
            .grant(0, Some(Tick(10)), credits(0..2))
            .expect("grant");
        ledger
            .start(lease, CreditId(0), Tick(9))
            .expect("dispatch before");
        assert_eq!(
            ledger.start(lease, CreditId(1), Tick(10)),
            Err(LeaseError::LeaseExpired),
            "at the deadline no new dispatch starts"
        );
        // The issuer never reclaims on its own time: the unstarted remainder
        // stays leased and the budget stays conserved.
        let report = ledger.conservation();
        assert_eq!(report.live, 2);
        assert_eq!(report.reclaimed, 0);
        assert_conserves(&ledger);
    }

    #[test]
    fn fenced_revoke_reclaims_only_proven_unstarted() {
        let mut ledger = LeaseLedger::new();
        let lease = ledger.grant(0, None, credits(0..4)).expect("grant");
        ledger.start(lease, CreditId(0), Tick(0)).expect("dispatch");
        ledger.start(lease, CreditId(1), Tick(0)).expect("dispatch");
        ledger.revoke(lease).expect("fence");
        // Dispatches stop at the fence; dispatched credits keep ownership.
        assert_eq!(
            ledger.start(lease, CreditId(2), Tick(0)),
            Err(LeaseError::LeaseFenced)
        );
        // The worker's proof: credit 1 was dispatched but never started;
        // credits 2 and 3 were never dispatched.
        ledger
            .revoke_ack(lease, vec![CreditId(1), CreditId(2), CreditId(3)])
            .expect("ack");
        let report = ledger.conservation();
        assert_eq!(report.reclaimed, 3);
        assert_eq!(report.live, 1, "the started credit still owns its slot");
        assert_conserves(&ledger);
        // The dispatched-and-started credit settles normally; the lease retires.
        ledger.settle(lease, CreditId(0)).expect("settle started");
        assert_conserves(&ledger);
        assert_eq!(ledger.conservation().live, 0);
    }

    #[test]
    fn revoke_ack_naming_settled_work_reclaims_nothing() {
        let mut ledger = LeaseLedger::new();
        let lease = ledger.grant(0, None, credits(0..2)).expect("grant");
        ledger.start(lease, CreditId(0), Tick(0)).expect("dispatch");
        ledger.settle(lease, CreditId(0)).expect("settle");
        ledger.revoke(lease).expect("fence");
        assert_eq!(
            ledger.revoke_ack(lease, vec![CreditId(0), CreditId(1)]),
            Err(LeaseError::ConflictingProof),
            "a proof naming settled work reclaims nothing"
        );
        assert_conserves(&ledger);
        // The conflicting ack left the fence open; the honest proof applies.
        ledger
            .revoke_ack(lease, vec![CreditId(1)])
            .expect("honest ack");
        assert_eq!(ledger.conservation().reclaimed, 1);
        assert_conserves(&ledger);
    }

    #[test]
    fn a_proof_with_a_repeated_id_is_rejected_without_mutating() {
        // A proof is a set: the whole proof is validated before anything
        // mutates, so a repeated id rejects the ack with the ledger unchanged
        // rather than reclaiming the first occurrence and erroring on the
        // second.
        let mut ledger = LeaseLedger::new();
        let lease = ledger.grant(0, None, credits(0..3)).expect("grant");
        ledger.start(lease, CreditId(0), Tick(0)).expect("dispatch");
        ledger.revoke(lease).expect("fence");
        let before = ledger.conservation();
        assert_eq!(
            ledger.revoke_ack(lease, vec![CreditId(1), CreditId(2), CreditId(1)]),
            Err(LeaseError::ConflictingProof),
            "a proof is a set; a repeated id rejects the whole ack"
        );
        assert_eq!(
            ledger.conservation(),
            before,
            "a rejected ack changes nothing — no partial reclaim"
        );
        // The fence stays open and the exact proof applies on retry.
        ledger
            .revoke_ack(lease, vec![CreditId(1), CreditId(2)])
            .expect("exact ack");
        assert_eq!(ledger.conservation().reclaimed, 2);
        assert_conserves(&ledger);
    }

    #[test]
    fn a_proof_repeating_a_dispatched_id_is_rejected_without_mutating() {
        // Same transactional guarantee for a transferred credit the worker
        // attests unstarted: the dispatched count must not be decremented by a
        // rejected ack.
        let mut ledger = LeaseLedger::new();
        let lease = ledger.grant(0, None, credits(0..2)).expect("grant");
        ledger.start(lease, CreditId(0), Tick(0)).expect("dispatch");
        ledger.start(lease, CreditId(1), Tick(0)).expect("dispatch");
        ledger.revoke(lease).expect("fence");
        let before = ledger.conservation();
        assert_eq!(
            ledger.revoke_ack(lease, vec![CreditId(0), CreditId(0)]),
            Err(LeaseError::ConflictingProof),
            "a repeated dispatched id rejects the whole ack"
        );
        assert_eq!(
            ledger.conservation(),
            before,
            "a rejected ack changes nothing — both credits stay dispatched"
        );
        ledger
            .revoke_ack(lease, vec![CreditId(0), CreditId(1)])
            .expect("exact ack reclaims both attested-unstarted credits");
        assert_eq!(ledger.conservation().reclaimed, 2);
        assert_conserves(&ledger);
    }

    #[test]
    fn a_malformed_proof_is_rejected_without_mutating() {
        // The whole-proof contract beyond duplicates: a proof naming a credit
        // the lease does not cover, and a proof omitting a never-dispatched
        // credit, are both rejected with the ledger unchanged.
        let mut ledger = LeaseLedger::new();
        let lease = ledger.grant(0, None, credits(0..3)).expect("grant");
        ledger.start(lease, CreditId(0), Tick(0)).expect("dispatch");
        ledger.revoke(lease).expect("fence");
        let before = ledger.conservation();
        assert_eq!(
            ledger.revoke_ack(lease, vec![CreditId(1), CreditId(99)]),
            Err(LeaseError::UnknownCredit),
            "a proof naming an uncovered credit is malformed"
        );
        assert_eq!(ledger.conservation(), before, "nothing was reclaimed");
        assert_eq!(
            ledger.revoke_ack(lease, vec![CreditId(1)]),
            Err(LeaseError::ConflictingProof),
            "a proof omitting a never-dispatched credit is not exact"
        );
        assert_eq!(ledger.conservation(), before, "nothing was reclaimed");
        // The fence survives both rejections; the exact proof applies.
        ledger
            .revoke_ack(lease, vec![CreditId(1), CreditId(2)])
            .expect("exact ack");
        assert_eq!(ledger.conservation().reclaimed, 2);
        assert_conserves(&ledger);
    }

    #[test]
    fn start_in_flight_at_the_fence_keeps_ownership() {
        let mut ledger = LeaseLedger::new();
        let lease = ledger.grant(0, None, credits(0..2)).expect("grant");
        // The dispatch is recorded; the worker's terminal report has not landed.
        ledger.start(lease, CreditId(0), Tick(0)).expect("dispatch");
        ledger.revoke(lease).expect("fence");
        // The worker's proof names only the never-dispatched credit: the
        // in-flight dispatch keeps its ownership and settles later.
        ledger
            .revoke_ack(lease, vec![CreditId(1)])
            .expect("ack reclaims only the unstarted credit");
        assert_conserves(&ledger);
        ledger
            .settle(lease, CreditId(0))
            .expect("settle dispatched");
        assert_conserves(&ledger);
        assert_eq!(ledger.conservation().settled, 1);
    }

    #[test]
    fn named_cancel_reclaims_undispatched_and_retains_started_until_completion() {
        let mut ledger = LeaseLedger::new();
        let lease = ledger.grant(0, None, credits(0..3)).expect("grant");
        ledger.start(lease, CreditId(0), Tick(0)).expect("dispatch");

        // A never-dispatched credit is reclaimed immediately — no worker owns it.
        ledger
            .cancel(lease, CreditId(1))
            .expect("cancel undispatched");
        assert_eq!(ledger.conservation().reclaimed, 1);
        assert_conserves(&ledger);

        // A dispatched credit's cancel is fenced until the worker answers.
        ledger
            .cancel(lease, CreditId(0))
            .expect("cancel dispatched");
        assert_eq!(
            ledger.cancel(lease, CreditId(0)),
            Err(LeaseError::DuplicateCancel)
        );
        // The worker had started it: ownership is retained until completion.
        ledger
            .cancel_ack(lease, CreditId(0), true)
            .expect("started answer");
        ledger
            .settle(lease, CreditId(0))
            .expect("settles after answer");
        assert_conserves(&ledger);
        assert_eq!(ledger.conservation().settled, 1);
    }

    #[test]
    fn cancel_ack_unstarted_reclaims_the_credit() {
        let mut ledger = LeaseLedger::new();
        let lease = ledger.grant(0, None, credits(0..2)).expect("grant");
        ledger.start(lease, CreditId(0), Tick(0)).expect("dispatch");
        ledger.cancel(lease, CreditId(0)).expect("cancel");
        ledger
            .cancel_ack(lease, CreditId(0), false)
            .expect("the worker never started it");
        assert_eq!(ledger.conservation().reclaimed, 1);
        // The remaining credit keeps the lease live; the reclaimed one is stale.
        assert_eq!(
            ledger.settle(lease, CreditId(0)),
            Err(LeaseError::DuplicateSettlement),
            "a settled-reclaimed credit cannot also be reported"
        );
        assert_conserves(&ledger);
    }

    #[test]
    fn process_loss_reclaims_unstarted_and_settles_dispatched_as_lost() {
        let mut ledger = LeaseLedger::new();
        let lease = ledger.grant(0, None, credits(0..4)).expect("grant");
        ledger.start(lease, CreditId(0), Tick(0)).expect("dispatch");
        ledger.start(lease, CreditId(1), Tick(0)).expect("dispatch");
        let report = ledger.reconcile_member_loss(0);
        assert_eq!(report.reclaimed, 2, "undispatched credits return");
        assert_eq!(
            report.lost, 2,
            "dispatched-unreported credits settle as lost"
        );
        assert_conserves(&ledger);
        // Stale reports against the dead member's lease are rejected by identity.
        assert_eq!(
            ledger.settle(lease, CreditId(0)),
            Err(LeaseError::UnknownLease),
            "a report against the dead member's lease is stale"
        );
        // A re-admitted member's new lease lives in the next epoch.
        let next = ledger.grant(0, None, credits(4..6)).expect("re-grant");
        assert!(next.epoch > lease.epoch);
        assert_eq!(next.ordinal, lease.ordinal + 1);
        assert_conserves(&ledger);
    }

    #[test]
    fn grant_rejects_overlapping_credits() {
        let mut ledger = LeaseLedger::new();
        ledger.grant(0, None, credits(0..2)).expect("grant");
        assert_eq!(
            ledger.grant(1, None, credits(1..3)),
            Err(LeaseError::CreditOverlap),
            "a credit live in one lease cannot be granted again"
        );
        assert_eq!(
            ledger.grant(1, None, Vec::new()),
            Err(LeaseError::EmptyGrant)
        );
        assert_conserves(&ledger);
    }

    #[test]
    fn mixed_deterministic_sequence_conserves_at_every_step() {
        let mut ledger = LeaseLedger::new();
        // The test plays both sides: per-lease granted and dispatched sets are
        // tracked so fenced acks name the exact unstarted proof.
        let mut leases: Vec<(LeaseId, Vec<CreditId>, Vec<CreditId>)> = Vec::new();
        let mut next_credit = 0u64;
        // A deterministic LCG drives a mixed operation sequence across members.
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            state
        };
        for round in 0..200 {
            let member = (next() % 4) as u32;
            match next() % 6 {
                0 => {
                    let batch: Vec<CreditId> = (0..2)
                        .map(|_| {
                            next_credit += 1;
                            CreditId(next_credit)
                        })
                        .collect();
                    if let Ok(lease) = ledger.grant(member, None, batch.clone()) {
                        leases.push((lease, batch, Vec::new()));
                    }
                }
                1 => {
                    if let Some((lease, granted, dispatched)) = leases.first_mut() {
                        let lease = *lease;
                        if let Some(credit) = granted
                            .iter()
                            .copied()
                            .find(|credit| !dispatched.contains(credit))
                            && ledger.start(lease, credit, Tick(round)).is_ok()
                        {
                            // `dispatched` is the ever-dispatched set: settled and
                            // reclaim-answered credits stay excluded from proofs.
                            dispatched.push(credit);
                        }
                    }
                }
                2 => {
                    if let Some((lease, _, dispatched)) = leases.first_mut() {
                        let lease = *lease;
                        if let Some(credit) = dispatched.first().copied() {
                            let _ = ledger.settle(lease, credit);
                        }
                    }
                }
                3 => {
                    if let Some((lease, granted, dispatched)) = leases.last_mut() {
                        let lease = *lease;
                        if ledger.revoke(lease).is_ok() {
                            // The honest proof: every granted credit whose work
                            // never started (never dispatched).
                            let unstarted: Vec<CreditId> = granted
                                .iter()
                                .copied()
                                .filter(|credit| !dispatched.contains(credit))
                                .collect();
                            let _ = ledger.revoke_ack(lease, unstarted);
                        }
                    }
                }
                4 => {
                    if let Some((lease, _, dispatched)) = leases.first_mut() {
                        let lease = *lease;
                        if let Some(credit) = dispatched.first().copied()
                            && ledger.cancel(lease, credit).is_ok()
                        {
                            // Started or not, the credit keeps its ownership and
                            // stays excluded from future unstarted proofs.
                            let _ = ledger.cancel_ack(lease, credit, next() % 2 == 0);
                        }
                    }
                }
                _ => {
                    if !leases.is_empty() && next() % 8 == 0 {
                        let member = leases[0].0.member;
                        ledger.reconcile_member_loss(member);
                        leases.retain(|(lease, _, _)| lease.member != member);
                    }
                }
            }
            assert_conserves(&ledger);
        }
    }
}
