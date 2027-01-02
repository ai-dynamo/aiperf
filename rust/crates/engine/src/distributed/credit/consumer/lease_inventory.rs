// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The worker group's leased-credit inventory: a bounded stock of undrawn,
//! fully-specified credits plus an outstanding cap, drawn locally.
//!
//! This is the worker half of the leased-credit contract. The issuer's
//! [`LeaseLedger`](crate::distributed::credit::lease::LeaseLedger) stays the
//! ownership authority: what lands here has already been transferred — the
//! issuer calls `start` on every granted credit before the wire message
//! moves — so this inventory never decides ownership. It enforces the local
//! draw discipline and produces exact fenced attestations.
//!
//! - Draws are local and continuous: while `outstanding < concurrency_cap`
//!   (and the prefill budget has room), the next undrawn credit executes.
//!   There is no window barrier; a slow credit never idles a free slot.
//! - Expiry stops new draws only, and the deadline is stamped on the LOCAL
//!   clock at grant receipt — a receipt-anchored TTL, which is exactly why
//!   duration-bounded phases are not eligible for leasing until a
//!   phase-anchor design proves the skew. Nothing here is reclaimed on a
//!   clock: an expired lease's undrawn stock stays attested-unstarted until
//!   the issuer's fenced revoke proves it.
//! - A revoke fences new draws from that lease and answers with exactly its
//!   undrawn set; drawn credits keep ownership until their terminal reports.
//! - Retention is bounded by a FIXED negotiated byte budget enforced
//!   transactionally at grant across every retained entry — undrawn, drawn,
//!   fenced, expired alike. Storage is per-entry (one map node per credit),
//!   so a settled or attested entry's charge is reclaimed at its removal,
//!   never held behind a slow sibling: the accounting equation is simply
//!   `retained == Σ live entries × per-entry charge`. The Grant frame's wire
//!   ceiling bounds one grant's size; the budget bounds their accumulation.
//! - The inventory serves exactly ONE worker group, bound at construction:
//!   grants naming another member are refused before any allocation, and a
//!   scalar ordinal high-water (the ledger's per-member monotonic
//!   invariant) refuses replays and stale lease ids even after the original
//!   has fully retired.

use std::collections::{BTreeMap, BTreeSet};

use aiperf_workloads::routing::ids::{CreditId, Tick};
use thiserror::Error;

use crate::distributed::credit::lease::{LeaseId, LeasePhaseAdmission, retained_entry_bytes};
use crate::distributed::credit::protocol::CreditDispatch;

/// Why a lease-inventory operation was refused. Every variant is a distinct
/// accounting fact; none is retried silently.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Error)]
pub enum LeaseInventoryError {
    /// No independent phase admission authorizes this grant or fence.
    #[error("lease operation is outside the independently admitted active phase")]
    OutsideAdmission,
    /// A grant must cover at least one credit.
    #[error("a lease grant must cover at least one credit")]
    EmptyGrant,
    /// The lease id was already granted, or is not newer than this group's
    /// granted high-water — a replay, possibly after the original retired.
    #[error("the lease id was already granted or is stale")]
    DuplicateLease,
    /// A grant named a different member than this inventory's group.
    #[error("the grant names a different member than this group")]
    ForeignMember,
    /// A granted credit is already live in some lease.
    #[error("a granted credit is already live in some lease")]
    CreditOverlap,
    /// The lease is unknown or has fully retired.
    #[error("unknown or retired lease")]
    UnknownLease,
    /// The credit is not live in the inventory.
    #[error("the credit is not live in the inventory")]
    UnknownCredit,
    /// Only a drawn credit can settle, report a first token, or fence.
    #[error("only a drawn credit can settle or report progress")]
    NotDrawn,
    /// The credit's cancel is already fenced.
    #[error("the credit's cancel is already fenced")]
    DuplicateCancel,
    /// The lease's revoke fence was already answered.
    #[error("the lease's revoke fence was already answered")]
    DuplicateRevoke,
    /// The grant would push retained entries past the negotiated byte budget,
    /// or the accounting itself overflowed.
    #[error("the grant exceeds the negotiated inventory budget")]
    Limit,
    /// A grant tried to restate the phase's caps while leases are live, or
    /// stated a zero concurrency cap. Caps change only when no lease is live.
    #[error("the grant's caps are not the live phase's caps")]
    InvalidCaps,
}

/// What a named cancel did to the credit.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CancelDisposition {
    /// The credit was never drawn; it is dropped and the issuer reclaims it
    /// immediately.
    DroppedUndrawn,
    /// The credit is executing; it is fenced, and its terminal report settles
    /// it. Started work is never interrupted by bookkeeping, and its
    /// outstanding/prefill authority is released only by that report (or its
    /// first token, for the prefill slot).
    FencedDrawn,
}

/// One leased credit's local state.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum CreditState {
    /// Granted and held, not yet drawn.
    Undrawn,
    /// Drawn and executing. `awaiting_first_token` tracks the prefill slot.
    Drawn {
        /// Still waiting on the first-token report that frees the prefill
        /// budget slot.
        awaiting_first_token: bool,
    },
    /// A named cancel fenced this drawn credit; its terminal report settles
    /// it. Its prefill slot is still held if no first token arrived.
    CancelFenced {
        /// Still waiting on the first-token report that frees the prefill
        /// budget slot.
        awaiting_first_token: bool,
    },
}

impl CreditState {
    /// Whether the credit is still held undrawn.
    fn is_undrawn(self) -> bool {
        self == CreditState::Undrawn
    }
}

/// One live lease's local stock. Entries are keyed by their grant-local
/// position so draws follow the grant's ORIGINAL record order (never the
/// credit id's), and each entry is its own reclaimable allocation.
struct LeaseStock {
    /// The local-clock deadline for new draws, stamped at grant receipt;
    /// never a reclaim.
    expires_at: Option<Tick>,
    /// The granted entries by grant-local position: full dispatch record
    /// plus state, one node each.
    entries: BTreeMap<u64, (CreditDispatch, CreditState)>,
    /// No new draws once fenced; the undrawn set was attested at the fence.
    fenced: bool,
}

/// The retained-bytes charge for one entry: the fixed record, its variable
/// correlation-id bytes, and the per-node map overhead for the stock entry
/// and the non-overlap index — reclaimed in full when the entry is removed.
fn entry_charge(record: &CreditDispatch) -> usize {
    retained_entry_bytes(record)
}

/// The bounded leased-credit inventory of one worker group.
///
/// Not `Sync`: the consumer drives it from its single driver loop, exactly
/// like the command/event translation it sits behind.
pub struct LeaseInventory {
    /// The one worker group this inventory serves.
    member: u32,
    /// Set only by the independently admitted phase gate, never a Grant.
    admission: Option<LeasePhaseAdmission>,
    /// Live leases only; a fully settled or fully attested lease retires.
    leases: BTreeMap<LeaseId, LeaseStock>,
    /// Defensive non-overlap index: a credit is live in at most one lease.
    /// Maps to the lease and the entry's grant-local position.
    live: BTreeMap<CreditId, (LeaseId, u64)>,
    /// The highest granted ordinal this group has accepted; survives
    /// retirement so a retired id cannot replay. Scalar: one group.
    highest_ordinal: Option<u64>,
    /// Retained bytes across every live entry, whatever its state.
    retained_bytes: usize,
    /// Independently admitted retention budget, restated by grants.
    max_retained_bytes: usize,
    /// Drawn-and-unsettled credits across every live lease (the cap input).
    outstanding: usize,
    /// Drawn credits still holding a prefill budget slot.
    prefill_pending: usize,
    /// Authored phase opened by the independent local phase gate.
    phase: Option<u32>,
    /// The phase's caps, restated identically by each of its grants.
    concurrency_cap: usize,
    /// The phase's prefill budget, restated identically by each of its grants.
    prefill_budget: Option<usize>,
}

/// The inventory's current counts, for conservation witnesses in tests and
/// for the consumer's own bookkeeping.
#[cfg(test)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct InventoryCounts {
    /// Undrawn credits in live, unfenced, unexpired leases at that instant.
    pub undrawn: usize,
    /// Drawn-and-unsettled credits.
    pub outstanding: usize,
    /// Drawn credits still holding a prefill slot.
    pub prefill_pending: usize,
}

/// Decoded grant facts, checked against independent phase admission before use.
pub(super) struct ReceivedGrant {
    pub lease: LeaseId,
    pub phase: u32,
    pub expires_in_ns: Option<u64>,
    pub concurrency_cap: usize,
    pub prefill_budget: Option<usize>,
    pub max_retained_bytes: usize,
    pub records: Vec<CreditDispatch>,
}

impl LeaseInventory {
    /// A fresh, disabled inventory. Only an independent phase admission can
    /// authorize subsequent grants; payloads cannot establish their own caps.
    pub fn new(member: u32) -> Self {
        Self {
            member,
            admission: None,
            leases: BTreeMap::new(),
            live: BTreeMap::new(),
            highest_ordinal: None,
            retained_bytes: 0,
            max_retained_bytes: 0,
            outstanding: 0,
            prefill_pending: 0,
            concurrency_cap: 0,
            prefill_budget: None,
            phase: None,
        }
    }

    /// Independently opened active-phase resources, if leasing is authorized.
    pub fn active_admission(&self) -> Option<LeasePhaseAdmission> {
        self.admission
    }

    /// Whether no phase gate or grant has ever activated this inventory.
    #[cfg(any(test, feature = "test-util"))]
    pub fn is_pristine(&self) -> bool {
        self.phase.is_none() && self.leases.is_empty() && self.highest_ordinal.is_none()
    }

    /// Enter an ordinary phase, closing prior lease eligibility independently
    /// of any delayed old-phase payload. No live authority may cross this gate.
    pub fn disable_phase(&mut self, phase: u32) -> Result<(), LeaseInventoryError> {
        if !self.leases.is_empty() || self.phase.is_some_and(|previous| phase <= previous) {
            return Err(LeaseInventoryError::OutsideAdmission);
        }
        self.phase = Some(phase);
        self.admission = None;
        self.concurrency_cap = 0;
        self.prefill_budget = None;
        self.max_retained_bytes = 0;
        Ok(())
    }

    /// Open the independently admitted phase after prior authority has drained.
    /// A retired inventory cannot accept another phase or epoch by payload.
    pub fn begin_phase(
        &mut self,
        admission: LeasePhaseAdmission,
    ) -> Result<(), LeaseInventoryError> {
        admission
            .validate()
            .map_err(|_| LeaseInventoryError::InvalidCaps)?;
        if !self.leases.is_empty()
            || self.phase.is_some_and(|phase| admission.phase <= phase)
            || self
                .admission
                .is_some_and(|previous| admission.epoch < previous.epoch)
        {
            return Err(LeaseInventoryError::OutsideAdmission);
        }
        self.phase = Some(admission.phase);
        self.concurrency_cap = admission.concurrency_cap as usize;
        self.prefill_budget = admission.prefill_budget.map(|cap| cap as usize);
        self.max_retained_bytes = admission.max_retained_bytes;
        self.admission = Some(admission);
        Ok(())
    }

    /// Check a management fence against the independent phase and epoch.
    pub fn validate_fence(&self, lease: LeaseId, phase: u32) -> Result<(), LeaseInventoryError> {
        let admitted = self
            .admission
            .ok_or(LeaseInventoryError::OutsideAdmission)?;
        if lease.member != self.member || lease.epoch != admitted.epoch || phase != admitted.phase {
            return Err(LeaseInventoryError::OutsideAdmission);
        }
        Ok(())
    }

    /// Find the lease for a live credit without inferring it from wire input.
    pub fn lease_of(&self, credit: CreditId) -> Option<LeaseId> {
        self.live.get(&credit).map(|(lease, _)| *lease)
    }

    /// Snapshot live identities for cancel-all, including undrawn stock.
    pub fn credits(&self) -> Vec<CreditId> {
        self.live.keys().copied().collect()
    }

    /// Record a grant: restate the phase's caps and take stock of the full
    /// dispatch records. `expires_in_ns` is stamped on the LOCAL clock at
    /// receipt (`now`), never on the issuer's. Every validation — the bound
    /// member, the authored phase, replay and staleness, credit overlap, cap
    /// consistency, the negotiated byte budget — completes before anything
    /// mutates.
    pub(super) fn grant(
        &mut self,
        grant: ReceivedGrant,
        now: Tick,
    ) -> Result<(), LeaseInventoryError> {
        let ReceivedGrant {
            lease,
            phase,
            expires_in_ns,
            concurrency_cap,
            prefill_budget,
            max_retained_bytes,
            records,
        } = grant;
        if lease.member != self.member {
            return Err(LeaseInventoryError::ForeignMember);
        }
        if records.is_empty() {
            return Err(LeaseInventoryError::EmptyGrant);
        }
        if self
            .highest_ordinal
            .is_some_and(|watermark| lease.ordinal <= watermark)
        {
            return Err(LeaseInventoryError::DuplicateLease);
        }
        let mut seen = BTreeSet::new();
        let mut grant_bytes = 0usize;
        for record in &records {
            if !seen.insert(record.credit) || self.live.contains_key(&record.credit) {
                return Err(LeaseInventoryError::CreditOverlap);
            }
            grant_bytes = grant_bytes
                .checked_add(entry_charge(record))
                .ok_or(LeaseInventoryError::Limit)?;
        }
        let admitted = self
            .admission
            .ok_or(LeaseInventoryError::OutsideAdmission)?;
        self.validate_fence(lease, phase)?;
        if expires_in_ns != admitted.expires_in_ns
            || concurrency_cap != self.concurrency_cap
            || prefill_budget != self.prefill_budget
            || max_retained_bytes != self.max_retained_bytes
        {
            return Err(LeaseInventoryError::InvalidCaps);
        }
        if records.len() > admitted.max_grant_items
            || self
                .live
                .len()
                .checked_add(records.len())
                .ok_or(LeaseInventoryError::Limit)?
                > admitted.max_retained_items
        {
            return Err(LeaseInventoryError::Limit);
        }
        let command = crate::distributed::credit::protocol::ControllerCreditCommand::Grant {
            lease,
            phase,
            expires_in_ns,
            concurrency_cap: admitted.concurrency_cap,
            prefill_budget: admitted.prefill_budget,
            max_retained_bytes: max_retained_bytes as u64,
            records: records.clone(),
        };
        crate::distributed::credit::protocol::eager::split_controller_command(
            &command,
            admitted.eager_budget,
        )
        .map_err(|_| LeaseInventoryError::Limit)?;
        if self
            .retained_bytes
            .checked_add(grant_bytes)
            .ok_or(LeaseInventoryError::Limit)?
            > max_retained_bytes
        {
            return Err(LeaseInventoryError::Limit);
        }
        let expires_at = expires_in_ns.map(|duration| Tick(now.0.saturating_add(duration)));
        let entries = records
            .into_iter()
            .enumerate()
            .map(|(position, record)| {
                self.live.insert(record.credit, (lease, position as u64));
                (position as u64, (record, CreditState::Undrawn))
            })
            .collect();
        self.leases.insert(
            lease,
            LeaseStock {
                expires_at,
                entries,
                fenced: false,
            },
        );
        self.highest_ordinal = Some(lease.ordinal);
        self.retained_bytes += grant_bytes;
        Ok(())
    }

    /// First live stock record in original grant order, for mixed ordinary
    /// dispatch ordering. Expired/fenced stock cannot become runnable work.
    pub fn next_dispatch_ordinal(&self, now: Tick) -> Option<u64> {
        self.leases
            .values()
            .filter(|stock| !stock.fenced && stock.expires_at.is_none_or(|expiry| now < expiry))
            .find_map(|stock| {
                stock.entries.values().find_map(|(record, state)| {
                    state.is_undrawn().then_some(record.dispatch_ordinal)
                })
            })
    }

    /// Read-only readiness lets the consumer poll queued fences before drawing.
    pub fn can_draw(&self, now: Tick) -> bool {
        self.outstanding < self.concurrency_cap
            && self
                .prefill_budget
                .is_none_or(|budget| self.prefill_pending < budget)
            && self.undrawn(now) > 0
    }

    /// The next credit to execute, if a slot is free and some live lease has
    /// unexpired, unfenced stock. Leases are drained oldest first; a credit
    /// whose lease expired or fenced is simply not drawn — it stays
    /// attested-unstarted until the issuer's fenced revoke.
    pub fn draw(&mut self, now: Tick) -> Option<CreditDispatch> {
        if !self.can_draw(now) {
            return None;
        }
        for stock in self.leases.values_mut() {
            if stock.fenced || stock.expires_at.is_some_and(|expiry| now >= expiry) {
                continue;
            }
            if let Some((_, (record, state))) = stock
                .entries
                .iter_mut()
                .find(|(_, (_, state))| state.is_undrawn())
            {
                *state = CreditState::Drawn {
                    awaiting_first_token: true,
                };
                self.outstanding += 1;
                self.prefill_pending += 1;
                return Some(record.clone());
            }
        }
        None
    }

    /// A drawn credit's terminal report: frees its outstanding slot and any
    /// prefill slot it still held, and reclaims the entry's charge. Unknown,
    /// retired, or never-drawn credits are errors, never silently absorbed —
    /// the issuer's ledger is the duplicate authority.
    pub fn settle(&mut self, credit: CreditId) -> Result<(), LeaseInventoryError> {
        let (lease, position) = self
            .live
            .get(&credit)
            .copied()
            .ok_or(LeaseInventoryError::UnknownCredit)?;
        let stock = self
            .leases
            .get_mut(&lease)
            .ok_or(LeaseInventoryError::UnknownLease)?;
        let state = stock
            .entries
            .get(&position)
            .ok_or(LeaseInventoryError::UnknownCredit)?
            .1;
        match state {
            CreditState::Drawn {
                awaiting_first_token,
            }
            | CreditState::CancelFenced {
                awaiting_first_token,
            } => {
                self.outstanding -= 1;
                if awaiting_first_token {
                    self.prefill_pending -= 1;
                }
            }
            CreditState::Undrawn => return Err(LeaseInventoryError::NotDrawn),
        }
        let (record, _) = stock
            .entries
            .remove(&position)
            .ok_or(LeaseInventoryError::UnknownCredit)?;
        self.retained_bytes -= entry_charge(&record);
        self.live.remove(&credit);
        if stock.entries.is_empty() {
            self.leases.remove(&lease);
        }
        Ok(())
    }

    /// A drawn credit's first-token report frees its prefill budget slot —
    /// including a cancel-fenced credit whose work is still finishing. A
    /// repeat report is benign; a report for an undrawn or unknown credit is
    /// an error.
    pub fn note_first_token(&mut self, credit: CreditId) -> Result<(), LeaseInventoryError> {
        let (lease, position) = self
            .live
            .get(&credit)
            .copied()
            .ok_or(LeaseInventoryError::UnknownCredit)?;
        let stock = self
            .leases
            .get_mut(&lease)
            .ok_or(LeaseInventoryError::UnknownLease)?;
        let (_, state) = stock
            .entries
            .get_mut(&position)
            .ok_or(LeaseInventoryError::UnknownCredit)?;
        let released = match *state {
            CreditState::Drawn {
                awaiting_first_token: true,
            } => Some(CreditState::Drawn {
                awaiting_first_token: false,
            }),
            CreditState::CancelFenced {
                awaiting_first_token: true,
            } => Some(CreditState::CancelFenced {
                awaiting_first_token: false,
            }),
            _ => None,
        };
        if let Some(released) = released {
            *state = released;
            self.prefill_pending -= 1;
            Ok(())
        } else if *state == CreditState::Undrawn {
            Err(LeaseInventoryError::NotDrawn)
        } else {
            // A repeat first-token report is benign.
            Ok(())
        }
    }

    /// Fence a lease: stop new draws from it and answer with exactly its
    /// undrawn set. The attested credits are removed and their charges
    /// reclaimed, because the issuer reclaims them on this proof; drawn
    /// credits keep ownership until their terminal reports. A lease with
    /// nothing drawn retires at the fence; a second fence answers nothing.
    pub fn revoke(&mut self, lease: LeaseId) -> Result<Vec<CreditId>, LeaseInventoryError> {
        let stock = self
            .leases
            .get_mut(&lease)
            .ok_or(LeaseInventoryError::UnknownLease)?;
        if stock.fenced {
            return Err(LeaseInventoryError::DuplicateRevoke);
        }
        stock.fenced = true;
        // One pass removes exactly the undrawn entries in position order, so
        // there is no separate position lookup that could miss and skip an
        // attestation.
        let retained_bytes = &mut self.retained_bytes;
        let live = &mut self.live;
        let mut attested = Vec::new();
        stock.entries.retain(|_, (record, state)| {
            if !state.is_undrawn() {
                return true;
            }
            *retained_bytes -= entry_charge(record);
            live.remove(&record.credit);
            attested.push(record.credit);
            false
        });
        if stock.entries.is_empty() {
            self.leases.remove(&lease);
        }
        Ok(attested)
    }

    /// A named cancel: an undrawn credit is dropped at once (the issuer
    /// reclaims it immediately); a drawn credit is fenced and its terminal
    /// report settles it. Fencing alone releases nothing: the outstanding
    /// slot — and the prefill slot while no first token has arrived — stay
    /// held until the report proves the work stopped.
    pub fn cancel(
        &mut self,
        lease: LeaseId,
        credit: CreditId,
    ) -> Result<CancelDisposition, LeaseInventoryError> {
        // The index answers which lease actually holds the credit: a cancel
        // naming a different lease than the holder is refused BEFORE any
        // mutation — applying the indexed position to the wrong lease would
        // evict that lease's same-position entry while freeing the index.
        let (indexed_lease, position) = self
            .live
            .get(&credit)
            .copied()
            .ok_or(LeaseInventoryError::UnknownCredit)?;
        if indexed_lease != lease {
            return Err(LeaseInventoryError::UnknownCredit);
        }
        let stock = self
            .leases
            .get_mut(&lease)
            .ok_or(LeaseInventoryError::UnknownLease)?;
        let current = stock
            .entries
            .get(&position)
            .ok_or(LeaseInventoryError::UnknownCredit)?
            .1;
        match current {
            CreditState::Undrawn => {
                let (record, _) = stock
                    .entries
                    .remove(&position)
                    .ok_or(LeaseInventoryError::UnknownCredit)?;
                self.retained_bytes -= entry_charge(&record);
                self.live.remove(&credit);
                // A lease with nothing left retires here: empty shells must
                // not accumulate (and must not block a new phase's caps).
                if stock.entries.is_empty() {
                    self.leases.remove(&lease);
                }
                Ok(CancelDisposition::DroppedUndrawn)
            }
            CreditState::Drawn {
                awaiting_first_token,
            } => {
                stock
                    .entries
                    .get_mut(&position)
                    .ok_or(LeaseInventoryError::UnknownCredit)?
                    .1 = CreditState::CancelFenced {
                    awaiting_first_token,
                };
                Ok(CancelDisposition::FencedDrawn)
            }
            CreditState::CancelFenced { .. } => Err(LeaseInventoryError::DuplicateCancel),
        }
    }

    /// Undrawn credits across live, unfenced, unexpired leases at `now`.
    pub fn undrawn(&self, now: Tick) -> usize {
        self.leases
            .values()
            .filter(|stock| !stock.fenced && !stock.expires_at.is_some_and(|expiry| now >= expiry))
            .map(|stock| {
                stock
                    .entries
                    .values()
                    .filter(|(_, state)| state.is_undrawn())
                    .count()
            })
            .sum()
    }

    /// The inventory's current counts at `now`.
    #[cfg(test)]
    pub fn counts(&self, now: Tick) -> InventoryCounts {
        InventoryCounts {
            undrawn: self.undrawn(now),
            outstanding: self.outstanding,
            prefill_pending: self.prefill_pending,
        }
    }

    /// Whether the group should signal dispatchable: the live undrawn stock
    /// is below the low-water mark. The issuer decides whether budget
    /// remains; this is only the group's local level.
    #[cfg(test)]
    pub fn wants_refill(&self, now: Tick) -> bool {
        self.undrawn(now) < 1
    }
}

#[cfg(test)]
mod tests {
    use aiperf_workloads::routing::ids::CorrelationId;

    use super::*;

    const BUDGET: usize = 1 << 20;

    fn lease(ordinal: u64) -> LeaseId {
        LeaseId {
            epoch: 0,
            member: 0,
            ordinal,
        }
    }

    fn record(credit: u64) -> CreditDispatch {
        CreditDispatch {
            execution_phase: 0,
            profiling: true,
            cache_bust: None,
            credit: CreditId(credit),
            x_correlation_id: CorrelationId::from("session-root"),
            parent_correlation_id: None,
            conversation_index: credit,
            turn_index: 0,
            is_final_turn: true,
            has_forks: false,
            dispatch_ordinal: credit,
            phase_credit_index: credit,
            dispatched_at: Tick(0),
            dispatched_utc_ns: None,
            agentic: None,
            graph_loop: None,
        }
    }

    fn records(range: std::ops::Range<u64>) -> Vec<CreditDispatch> {
        range.map(record).collect()
    }

    fn admission(phase: u32, cap: u32, prefill: Option<u32>, bytes: usize) -> LeasePhaseAdmission {
        LeasePhaseAdmission {
            phase,
            epoch: 0,
            expires_in_ns: None,
            concurrency_cap: cap,
            prefill_budget: prefill,
            max_retained_items: 1024,
            max_retained_bytes: bytes,
            eager_budget: crate::distributed::credit::protocol::eager::EagerBudget::new(0, 0, 1)
                .unwrap(),
            max_grant_items: 1024,
        }
    }

    fn admitted_inventory(cap: u32, prefill: Option<u32>, bytes: usize) -> LeaseInventory {
        let mut inventory = LeaseInventory::new(0);
        inventory
            .begin_phase(admission(0, cap, prefill, bytes))
            .unwrap();
        inventory
    }

    fn inventory() -> LeaseInventory {
        admitted_inventory(2, None, BUDGET)
    }

    impl LeaseInventory {
        fn test_grant(
            &mut self,
            lease: LeaseId,
            expires_in_ns: Option<u64>,
            cap: usize,
            prefill: Option<usize>,
            records: Vec<CreditDispatch>,
            now: Tick,
        ) -> Result<(), LeaseInventoryError> {
            self.grant(
                ReceivedGrant {
                    lease,
                    phase: self.phase.unwrap_or(0),
                    expires_in_ns,
                    concurrency_cap: cap,
                    prefill_budget: prefill,
                    max_retained_bytes: self.max_retained_bytes,
                    records,
                },
                now,
            )
        }
    }

    #[test]
    fn large_marker_grant_draw_and_settlement_share_one_charged_backing() {
        use aiperf_core::model::exchange::cache_bust::CacheBustMarker;
        use aiperf_core::model::exchange::cache_bust::CacheBustTarget;
        let marker = CacheBustMarker {
            target: CacheBustTarget::SystemPrefix,
            text: "m".repeat(64 * 1024).into(),
        };
        let backing = std::sync::Arc::downgrade(&marker.text);
        let mut entry = record(7);
        entry.cache_bust = Some(marker);
        let charge = retained_entry_bytes(&entry);
        let mut too_small = admitted_inventory(1, None, charge - 1);
        assert_eq!(
            too_small.test_grant(lease(0), None, 1, None, vec![entry.clone()], Tick(0)),
            Err(LeaseInventoryError::Limit)
        );
        assert_eq!(too_small.retained_bytes, 0);
        let mut inventory = admitted_inventory(1, None, charge);
        inventory
            .test_grant(lease(0), None, 1, None, vec![entry], Tick(0))
            .unwrap();
        assert_eq!(inventory.retained_bytes, charge);
        assert_eq!(backing.strong_count(), 1);
        let drawn = inventory.draw(Tick(1)).unwrap();
        let held = &inventory.leases[&lease(0)].entries[&0].0;
        assert!(std::sync::Arc::ptr_eq(
            &held.cache_bust.as_ref().unwrap().text,
            &drawn.cache_bust.as_ref().unwrap().text
        ));
        let executing_marker = drawn.cache_bust.clone();
        assert!(std::sync::Arc::ptr_eq(
            &drawn.cache_bust.as_ref().unwrap().text,
            &executing_marker.as_ref().unwrap().text
        ));
        assert_eq!(backing.strong_count(), 3);
        assert_eq!(inventory.retained_bytes, charge);
        inventory.settle(drawn.credit).unwrap();
        assert_eq!(inventory.retained_bytes, 0);
        assert_eq!(backing.strong_count(), 2);
        drop(drawn);
        drop(executing_marker);
        assert!(backing.upgrade().is_none());
    }

    #[test]
    fn grants_never_choose_phase_epoch_retention_or_ttl() {
        let mut inventory = inventory();
        assert_eq!(
            inventory.grant(
                ReceivedGrant {
                    lease: lease(0),
                    phase: 1,
                    expires_in_ns: None,
                    concurrency_cap: 2,
                    prefill_budget: None,
                    max_retained_bytes: BUDGET,
                    records: records(0..1)
                },
                Tick(0)
            ),
            Err(LeaseInventoryError::OutsideAdmission)
        );
        let mut future = lease(0);
        future.epoch = 1;
        assert_eq!(
            inventory.grant(
                ReceivedGrant {
                    lease: future,
                    phase: 0,
                    expires_in_ns: None,
                    concurrency_cap: 2,
                    prefill_budget: None,
                    max_retained_bytes: BUDGET,
                    records: records(0..1)
                },
                Tick(0)
            ),
            Err(LeaseInventoryError::OutsideAdmission)
        );
        assert_eq!(
            inventory.grant(
                ReceivedGrant {
                    lease: lease(0),
                    phase: 0,
                    expires_in_ns: None,
                    concurrency_cap: 2,
                    prefill_budget: None,
                    max_retained_bytes: BUDGET * 2,
                    records: records(0..1)
                },
                Tick(0)
            ),
            Err(LeaseInventoryError::InvalidCaps)
        );
        assert_eq!(
            inventory.grant(
                ReceivedGrant {
                    lease: lease(0),
                    phase: 0,
                    expires_in_ns: Some(1),
                    concurrency_cap: 2,
                    prefill_budget: None,
                    max_retained_bytes: BUDGET,
                    records: records(0..1)
                },
                Tick(0)
            ),
            Err(LeaseInventoryError::InvalidCaps)
        );
        assert_eq!(inventory.retained_bytes, 0);
        assert_eq!(inventory.highest_ordinal, None);
    }

    #[test]
    fn item_and_actual_eager_bounds_are_independent_of_grant_payload() {
        let mut inventory = LeaseInventory::new(0);
        let mut admitted = admission(0, 8, None, BUDGET);
        admitted.max_grant_items = 2;
        admitted.max_retained_items = 3;
        admitted.eager_budget =
            crate::distributed::credit::protocol::eager::EagerBudget::with_ceiling(512, 0, 0, 1)
                .unwrap();
        inventory.begin_phase(admitted).unwrap();
        assert_eq!(
            inventory.test_grant(lease(0), None, 8, None, records(0..3), Tick(0)),
            Err(LeaseInventoryError::Limit)
        );
        inventory
            .test_grant(lease(0), None, 8, None, records(0..2), Tick(0))
            .unwrap();
        inventory
            .test_grant(lease(1), None, 8, None, records(2..3), Tick(0))
            .unwrap();
        assert_eq!(
            inventory.test_grant(lease(2), None, 8, None, records(3..4), Tick(0)),
            Err(LeaseInventoryError::Limit)
        );
        inventory.draw(Tick(0)).unwrap();
        inventory.settle(CreditId(0)).unwrap();
        let mut fat = record(9);
        fat.x_correlation_id = CorrelationId::from("x".repeat(500));
        assert_eq!(
            inventory.test_grant(lease(2), None, 8, None, vec![fat], Tick(0)),
            Err(LeaseInventoryError::Limit)
        );
        assert_eq!(inventory.live.len(), 2);
    }

    #[test]
    fn next_phase_requires_an_independent_drained_gate_and_fences_old_epochs() {
        let mut inventory = inventory();
        inventory
            .test_grant(lease(0), None, 2, None, records(0..1), Tick(0))
            .unwrap();
        let mut next = admission(1, 3, None, BUDGET);
        next.epoch = 1;
        assert_eq!(
            inventory.begin_phase(next),
            Err(LeaseInventoryError::OutsideAdmission)
        );
        assert_eq!(inventory.revoke(lease(0)).unwrap(), vec![CreditId(0)]);
        assert!(inventory.live.is_empty());
        assert_eq!(inventory.retained_bytes, 0);
        inventory.begin_phase(next).unwrap();
        let mut next_record = record(1);
        next_record.execution_phase = next.phase;
        assert_eq!(
            inventory.grant(
                ReceivedGrant {
                    lease: lease(1),
                    phase: 1,
                    expires_in_ns: None,
                    concurrency_cap: 3,
                    prefill_budget: None,
                    max_retained_bytes: BUDGET,
                    records: vec![next_record.clone()]
                },
                Tick(0)
            ),
            Err(LeaseInventoryError::OutsideAdmission)
        );
        let fresh = LeaseId {
            epoch: 1,
            member: 0,
            ordinal: 1,
        };
        inventory
            .grant(
                ReceivedGrant {
                    lease: fresh,
                    phase: 1,
                    expires_in_ns: None,
                    concurrency_cap: 3,
                    prefill_budget: None,
                    max_retained_bytes: BUDGET,
                    records: vec![next_record],
                },
                Tick(0),
            )
            .unwrap();
        assert_eq!(inventory.validate_fence(fresh, 1), Ok(()));
        assert_eq!(
            inventory.validate_fence(lease(1), 1),
            Err(LeaseInventoryError::OutsideAdmission)
        );
        assert_eq!(
            inventory.validate_fence(fresh, 0),
            Err(LeaseInventoryError::OutsideAdmission)
        );
    }

    #[test]
    fn a_grant_rejects_replays_and_overlaps_before_mutating() {
        let mut inventory = inventory();
        inventory
            .test_grant(lease(0), None, 2, None, records(0..3), Tick(0))
            .expect("grant");
        assert_eq!(
            inventory.test_grant(lease(0), None, 2, None, records(3..5), Tick(0)),
            Err(LeaseInventoryError::DuplicateLease),
            "a replayed lease id is refused"
        );
        assert_eq!(
            inventory.test_grant(lease(1), None, 2, None, records(2..5), Tick(0)),
            Err(LeaseInventoryError::CreditOverlap),
            "a credit already live elsewhere is refused"
        );
        assert_eq!(
            inventory.test_grant(lease(1), None, 2, None, vec![record(9), record(9)], Tick(0)),
            Err(LeaseInventoryError::CreditOverlap),
            "a credit repeated within one grant is refused"
        );
        assert_eq!(
            inventory.test_grant(lease(1), None, 2, None, Vec::new(), Tick(0)),
            Err(LeaseInventoryError::EmptyGrant)
        );
        // The refused grants changed nothing: the original stock draws.
        assert_eq!(inventory.undrawn(Tick(0)), 3);
    }

    #[test]
    fn grants_for_a_foreign_member_are_refused_before_any_allocation() {
        let mut inventory = inventory();
        let foreign = LeaseId {
            epoch: 0,
            member: 7,
            ordinal: 0,
        };
        assert_eq!(
            inventory.test_grant(foreign, None, 2, None, records(0..3), Tick(0)),
            Err(LeaseInventoryError::ForeignMember),
            "another member's lease never allocates here"
        );
        // The refusal left no trace: the bound member's own grant works.
        inventory
            .test_grant(lease(0), None, 2, None, records(0..3), Tick(0))
            .expect("the bound member's grant");
        assert_eq!(inventory.undrawn(Tick(0)), 3);
    }

    #[test]
    fn a_retired_lease_id_cannot_replay() {
        let mut inventory = inventory();
        inventory
            .test_grant(lease(0), None, 2, None, records(0..1), Tick(0))
            .expect("grant");
        assert!(inventory.draw(Tick(0)).is_some());
        inventory.settle(CreditId(0)).expect("settle");
        assert!(
            inventory.undrawn(Tick(0)) == 0,
            "the lease retired with its last entry"
        );
        assert_eq!(
            inventory.test_grant(lease(0), None, 2, None, records(1..2), Tick(0)),
            Err(LeaseInventoryError::DuplicateLease),
            "the retired id stays rejected by the ordinal high-water"
        );
        // A newer ordinal for the same member is a fresh lease, not a replay.
        inventory
            .test_grant(lease(1), None, 2, None, records(1..2), Tick(0))
            .expect("a newer ordinal is a fresh lease");
    }

    #[test]
    fn grants_cannot_restate_caps_while_leases_are_live() {
        let mut inventory = inventory();
        inventory
            .test_grant(lease(0), None, 2, None, records(0..2), Tick(0))
            .expect("grant");
        assert_eq!(
            inventory.test_grant(lease(1), None, 3, None, records(2..4), Tick(0)),
            Err(LeaseInventoryError::InvalidCaps),
            "a cap change under live leases is refused before mutation"
        );
        assert_eq!(
            inventory.test_grant(lease(1), None, 0, None, records(2..4), Tick(0)),
            Err(LeaseInventoryError::InvalidCaps),
            "a zero cap is refused"
        );
        // The refused grants moved nothing: the first lease still draws to
        // its own cap.
        assert!(inventory.draw(Tick(0)).is_some());
        assert!(inventory.draw(Tick(0)).is_some());
        assert_eq!(inventory.draw(Tick(0)), None);
        inventory.settle(CreditId(0)).expect("settle");
        inventory.settle(CreditId(1)).expect("settle");
        assert_eq!(
            inventory.test_grant(lease(1), None, 3, None, records(2..4), Tick(0)),
            Err(LeaseInventoryError::InvalidCaps),
            "retirement cannot renegotiate caps"
        );
        inventory
            .begin_phase(admission(1, 3, None, BUDGET))
            .unwrap();
        let mut next_records = records(2..4);
        for record in &mut next_records {
            record.execution_phase = 1;
        }
        inventory
            .test_grant(lease(1), None, 3, None, next_records, Tick(0))
            .expect("independent next-phase admission authorizes new caps");
    }

    #[test]
    fn grants_cannot_accumulate_past_the_negotiated_budget() {
        let mut inventory = admitted_inventory(2, None, 3 * entry_charge(&record(0)));
        inventory
            .test_grant(lease(0), None, 2, None, records(0..3), Tick(0))
            .expect("the first grant fits exactly");
        assert_eq!(
            inventory.test_grant(lease(1), None, 2, None, records(3..4), Tick(0)),
            Err(LeaseInventoryError::Limit),
            "the second grant would exceed the budget"
        );
        // The variable correlation bytes are part of the accounting: one fat
        // record alone can exceed the budget.
        let mut fat = record(9);
        let long_key = "x".repeat(BUDGET);
        fat.x_correlation_id = CorrelationId::from(long_key.as_str());
        assert_eq!(
            inventory.test_grant(lease(1), None, 2, None, vec![fat], Tick(0)),
            Err(LeaseInventoryError::Limit)
        );
        // The refusals retained nothing: the first lease still holds its
        // three entries and draws.
        assert_eq!(inventory.undrawn(Tick(0)), 3);
    }

    #[test]
    fn settled_entries_reclaim_their_charge_immediately() {
        // The storage equation is per-entry: a settled entry's charge leaves
        // the budget at once, so a slow sibling cannot pin dead capacity.
        let charge = entry_charge(&record(0));
        let mut inventory = admitted_inventory(2, None, 2 * charge);
        inventory
            .test_grant(lease(0), None, 2, None, records(0..2), Tick(0))
            .expect("grant");
        inventory.draw(Tick(0)).expect("draw");
        inventory.settle(CreditId(0)).expect("settle");
        // One entry was reclaimed: a one-entry grant fits again even though
        // the first lease is still partly live.
        inventory
            .test_grant(lease(1), None, 2, None, records(2..3), Tick(0))
            .expect("the reclaimed charge admits a new grant");
    }

    #[test]
    fn draws_respect_the_cap_and_refill_without_a_barrier() {
        let mut inventory = inventory();
        inventory
            .test_grant(lease(0), None, 2, None, records(0..4), Tick(0))
            .expect("grant");
        assert!(inventory.draw(Tick(0)).is_some());
        assert!(inventory.draw(Tick(0)).is_some());
        assert_eq!(
            inventory.draw(Tick(0)),
            None,
            "the outstanding cap blocks the third draw"
        );
        // A settle frees the slot and the next credit draws immediately — the
        // continuous refill; no window barrier waits for the whole batch.
        inventory.settle(CreditId(0)).expect("settle");
        let drawn = inventory.draw(Tick(0)).expect("the freed slot refills");
        assert_eq!(drawn.credit, CreditId(2));
        assert_eq!(inventory.counts(Tick(0)).outstanding, 2);
    }

    #[test]
    fn a_second_lease_refills_while_the_first_is_partly_drawn() {
        let mut inventory = inventory();
        inventory
            .test_grant(lease(0), None, 2, None, records(0..2), Tick(0))
            .expect("first grant");
        assert!(inventory.draw(Tick(0)).is_some());
        assert!(inventory.draw(Tick(0)).is_some());
        // The refill lease lands while the first is fully drawn; a settle on
        // the first frees a slot that the second's stock fills.
        inventory
            .test_grant(lease(1), None, 2, None, records(2..4), Tick(0))
            .expect("rolling refill grant");
        inventory.settle(CreditId(0)).expect("settle");
        let drawn = inventory.draw(Tick(0)).expect("the refill draws");
        assert_eq!(drawn.credit, CreditId(2));
    }

    #[test]
    fn expiry_stops_draws_without_reclaiming_stock() {
        let mut inventory = LeaseInventory::new(0);
        let mut admitted = admission(0, 2, None, BUDGET);
        admitted.expires_in_ns = Some(100);
        inventory.begin_phase(admitted).unwrap();
        inventory
            .test_grant(lease(0), Some(100), 2, None, records(0..2), Tick(0))
            .expect("grant");
        assert!(inventory.draw(Tick(50)).is_some());
        assert_eq!(
            inventory.draw(Tick(150)),
            None,
            "an expired lease stops new draws"
        );
        assert_eq!(
            inventory.undrawn(Tick(150)),
            0,
            "expired stock is not counted as drawable"
        );
        // Nothing is reclaimed on the clock: the fenced revoke still attests
        // the expired lease's undrawn credit exactly.
        let attested = inventory.revoke(lease(0)).expect("revoke");
        assert_eq!(attested, vec![CreditId(1)]);
        inventory
            .settle(CreditId(0))
            .expect("the drawn credit settles");
    }

    #[test]
    fn revoke_fences_and_attests_exactly_the_undrawn_set() {
        let mut inventory = inventory();
        inventory
            .test_grant(lease(0), None, 2, None, records(0..2), Tick(0))
            .expect("grant");
        assert!(inventory.draw(Tick(0)).is_some());
        let attested = inventory.revoke(lease(0)).expect("revoke");
        assert_eq!(attested, vec![CreditId(1)]);
        assert_eq!(
            inventory.draw(Tick(0)),
            None,
            "a fenced lease stops new draws"
        );
        assert_eq!(
            inventory.revoke(lease(0)),
            Err(LeaseInventoryError::DuplicateRevoke),
            "a second fence answers nothing"
        );
        // The drawn credit keeps ownership until its terminal report.
        inventory.settle(CreditId(0)).expect("settle drawn");
        assert_eq!(
            inventory.revoke(lease(0)),
            Err(LeaseInventoryError::UnknownLease),
            "a fully accounted lease retires"
        );
    }

    #[test]
    fn settle_rejects_unknown_undrawn_and_duplicate_reports() {
        let mut inventory = inventory();
        inventory
            .test_grant(lease(0), None, 2, None, records(0..2), Tick(0))
            .expect("grant");
        assert!(inventory.draw(Tick(0)).is_some());
        assert_eq!(
            inventory.settle(CreditId(99)),
            Err(LeaseInventoryError::UnknownCredit),
            "an unknown credit is not silently absorbed"
        );
        assert_eq!(
            inventory.settle(CreditId(1)),
            Err(LeaseInventoryError::NotDrawn),
            "an undrawn credit cannot settle"
        );
        inventory.settle(CreditId(0)).expect("settle");
        assert_eq!(
            inventory.settle(CreditId(0)),
            Err(LeaseInventoryError::UnknownCredit),
            "a retired credit cannot settle twice"
        );
    }

    #[test]
    fn cancel_drops_undrawn_and_fences_drawn_until_the_report() {
        let mut inventory = admitted_inventory(2, Some(1), BUDGET);
        inventory
            .test_grant(lease(0), None, 2, Some(1), records(0..2), Tick(0))
            .expect("grant");
        assert!(inventory.draw(Tick(0)).is_some());
        assert_eq!(
            inventory.cancel(lease(0), CreditId(1)),
            Ok(CancelDisposition::DroppedUndrawn),
            "an undrawn credit drops immediately"
        );
        assert_eq!(
            inventory.cancel(lease(0), CreditId(0)),
            Ok(CancelDisposition::FencedDrawn),
            "a drawn credit fences until its report"
        );
        // Fencing alone releases nothing: the outstanding slot and — while no
        // first token arrived — the prefill slot stay held.
        let counts = inventory.counts(Tick(0));
        assert_eq!(counts.outstanding, 1);
        assert_eq!(counts.prefill_pending, 1);
        assert_eq!(
            inventory.draw(Tick(0)),
            None,
            "the held prefill slot blocks another draw"
        );
        assert_eq!(
            inventory.cancel(lease(0), CreditId(0)),
            Err(LeaseInventoryError::DuplicateCancel)
        );
        inventory
            .settle(CreditId(0))
            .expect("the fenced credit's report settles it");
        let counts = inventory.counts(Tick(0));
        assert_eq!(counts.outstanding, 0);
        assert_eq!(counts.prefill_pending, 0);
    }

    #[test]
    fn first_token_releases_the_prefill_slot() {
        let mut inventory = admitted_inventory(2, Some(1), BUDGET);
        inventory
            .test_grant(lease(0), None, 2, Some(1), records(0..3), Tick(0))
            .expect("grant");
        assert!(inventory.draw(Tick(0)).is_some());
        assert_eq!(
            inventory.draw(Tick(0)),
            None,
            "the prefill budget blocks the second draw"
        );
        inventory
            .note_first_token(CreditId(0))
            .expect("first token");
        // A repeat first-token report is benign.
        inventory.note_first_token(CreditId(0)).expect("repeat");
        assert!(
            inventory.draw(Tick(0)).is_some(),
            "the freed prefill slot admits the draw"
        );
        assert_eq!(
            inventory.note_first_token(CreditId(2)),
            Err(LeaseInventoryError::NotDrawn),
            "an undrawn credit cannot report a first token"
        );
        assert_eq!(
            inventory.note_first_token(CreditId(99)),
            Err(LeaseInventoryError::UnknownCredit)
        );
    }

    #[test]
    fn draws_follow_the_grant_record_order_not_the_credit_id_order() {
        let mut inventory = admitted_inventory(3, None, BUDGET);
        // An unsorted grant: full-field records in order [2, 0, 1].
        inventory
            .test_grant(
                lease(0),
                None,
                3,
                None,
                vec![record(2), record(0), record(1)],
                Tick(0),
            )
            .expect("grant");
        let order: Vec<u64> = (0..3)
            .map(|_| inventory.draw(Tick(0)).expect("draw").credit.0)
            .collect();
        assert_eq!(order, vec![2, 0, 1], "draws follow the grant's order");
    }

    #[test]
    fn cancelling_the_last_entry_retires_the_lease_and_holds_the_census() {
        let mut inventory = inventory();
        for cycle in 0..100u64 {
            inventory
                .test_grant(
                    lease(cycle),
                    None,
                    2,
                    None,
                    records(cycle..cycle + 1),
                    Tick(0),
                )
                .expect("grant");
            assert_eq!(
                inventory.cancel(lease(cycle), CreditId(cycle)),
                Ok(CancelDisposition::DroppedUndrawn)
            );
            assert!(inventory.live.is_empty());
            assert_eq!(inventory.retained_bytes, 0);
            assert_eq!(
                inventory.counts(Tick(0)),
                InventoryCounts {
                    undrawn: 0,
                    outstanding: 0,
                    prefill_pending: 0,
                }
            );
        }
        // A hundred grant+cancel cycles leave no lease shells behind — and no
        // empty live lease blocks a new phase's caps.
        assert!(inventory.leases.is_empty());
        assert_eq!(inventory.undrawn(Tick(0)), 0);
        inventory
            .begin_phase(admission(1, 7, None, BUDGET))
            .unwrap();
        let mut next_record = record(100);
        next_record.execution_phase = 1;
        inventory
            .test_grant(lease(100), None, 7, None, vec![next_record], Tick(0))
            .expect("new independent phase admits caps after retirement");
    }

    #[test]
    fn a_cross_lease_cancel_is_rejected_without_corruption() {
        let mut inventory = inventory();
        // Two live leases whose credits share the grant-local position 0.
        inventory
            .test_grant(lease(0), None, 2, None, records(10..11), Tick(0))
            .expect("grant A");
        inventory
            .test_grant(lease(1), None, 2, None, records(20..21), Tick(0))
            .expect("grant B");
        // Undrawn cross-lease cancel: refused, and nothing moves.
        assert_eq!(
            inventory.cancel(lease(0), CreditId(20)),
            Err(LeaseInventoryError::UnknownCredit),
            "a cancel naming another lease's credit is refused"
        );
        assert_eq!(inventory.undrawn(Tick(0)), 2);
        assert_eq!(inventory.leases.len(), 2);
        // Drawn cross-lease cancel: same refusal, the drawn entry untouched.
        assert!(inventory.draw(Tick(0)).is_some());
        assert_eq!(
            inventory.cancel(lease(0), CreditId(20)),
            Err(LeaseInventoryError::UnknownCredit)
        );
        assert_eq!(inventory.counts(Tick(0)).outstanding, 1);
        // Both credits still settle through their true leases afterwards.
        inventory
            .settle(CreditId(10))
            .expect("the drawn credit settles");
        let drawn = inventory
            .draw(Tick(0))
            .expect("the other lease still draws");
        assert_eq!(drawn.credit, CreditId(20));
        inventory.settle(CreditId(20)).expect("and settles");
        assert!(inventory.leases.is_empty());
    }

    #[test]
    fn wants_refill_tracks_the_low_water_mark() {
        let mut inventory = admitted_inventory(3, None, BUDGET);
        assert!(
            inventory.wants_refill(Tick(0)),
            "no stock is below any positive low-water mark"
        );
        inventory
            .test_grant(lease(0), None, 3, None, records(0..3), Tick(0))
            .expect("grant");
        assert!(!inventory.wants_refill(Tick(0)), "full stock is not low");
        assert!(inventory.draw(Tick(0)).is_some());
        assert!(
            !inventory.wants_refill(Tick(0)),
            "two undrawn is not below low-water 1"
        );
        assert!(inventory.draw(Tick(0)).is_some());
        assert!(inventory.draw(Tick(0)).is_some());
        assert!(
            inventory.wants_refill(Tick(0)),
            "empty stock is below the low-water mark"
        );
    }
}
