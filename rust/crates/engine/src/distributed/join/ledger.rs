// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Frozen planned-membership transactions with exact lost-reply retry caching.
//!
//! A committed slot is reclaimable only by the same derived member session
//! identity presenting a later controller-assigned incarnation. Any other
//! session identity, or an already-superseded incarnation, is refused as a
//! conflicting claimant.

use std::collections::BTreeMap;

use parking_lot::Mutex;
use serde::{Deserialize, Serialize};

use super::{
    JoinAuthority, JoinRejection, JoinRequest, MAX_PLANNED_MEMBERS, MemberId, TrustMode,
    VerifiedJoin, constant_time_eq, decode_bounded, encode_bounded,
};

/// Committed admission reply, identical on every exact retry.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JoinReply {
    /// Run bound to the admission.
    pub run_id: [u8; 16],
    /// Frozen member identity.
    pub member: MemberId,
    /// Process/session that owns this member.
    pub session_id: [u8; 16],
    /// Exact admitted request binding, including global compatibility.
    pub request_digest: [u8; 32],
    /// Controller-assigned monotonic incarnation echoed by the worker.
    #[serde(default)]
    pub incarnation: u64,
    /// Negotiated mode, never implicitly downgraded.
    pub trust: TrustMode,
}
impl JoinReply {
    /// Check an authenticated receipt against the exact retained request. This
    /// checks binding only, not the transport's authority to issue the receipt.
    pub fn check(&self, request: &JoinRequest) -> Result<(), JoinRejection> {
        let digest = request.digest()?;
        if self.run_id != request.run_id
            || self.member != request.member
            || self.session_id != request.session_id
            || self.incarnation != request.incarnation
            || self.trust != request.trust
            || !constant_time_eq(&self.request_digest, &digest)
        {
            return Err(JoinRejection::Authentication);
        }
        Ok(())
    }

    /// Bounded wire encoding.
    pub fn encode(&self) -> Result<Vec<u8>, JoinRejection> {
        encode_bounded(self)
    }
    /// Strict byte-bounded decoding.
    pub fn decode(bytes: &[u8]) -> Result<Self, JoinRejection> {
        decode_bounded(bytes)
    }
}

enum Slot {
    Vacant,
    Preparing {
        session_id: [u8; 16],
        digest: [u8; 32],
    },
    Committed(JoinReply),
}

/// Non-mutating classification used while the admitted-session registry owns
/// the seal/replacement linearization lock. This never reserves membership.
pub(crate) enum AdmissionInspection {
    Negotiate,
    Cached(JoinReply),
    Vacant,
    Replacement,
}

/// Controller-owned fixed roster. Membership cannot grow after construction.
/// Locks protect admission only and are never held across an await or callback.
pub struct AdmissionLedger {
    authority: JoinAuthority,
    slots: Mutex<BTreeMap<MemberId, Slot>>,
    /// Last sequence issued for each member, including sequences whose
    /// admission has not committed. Ownership can therefore never move back.
    issued_incarnations: Mutex<BTreeMap<MemberId, u64>>,
}
impl AdmissionLedger {
    /// Freeze dense worker-group ids in `0..workers`.
    pub fn new(authority: JoinAuthority, workers: u32) -> Result<Self, JoinRejection> {
        if workers == 0 || u64::from(workers) > MAX_PLANNED_MEMBERS as u64 {
            return Err(JoinRejection::Limit);
        }
        let slots = (0..workers)
            .map(MemberId::WorkerGroup)
            .map(|member| (member, Slot::Vacant))
            .collect();
        Ok(Self {
            authority,
            slots: Mutex::new(slots),
            issued_incarnations: Mutex::new(BTreeMap::new()),
        })
    }

    /// Authenticate startup metadata against the ready controller and this exact
    /// frozen roster, without reserving or committing any slot. Invalid proofs
    /// receive no trusted denial. The caller supplies this member's digest from
    /// the immutable controller plan, never from worker input. Authenticate that
    /// digest before token disclosure; offers contain no envelope or secret.
    pub fn bootstrap_offer(
        &self,
        hello: &super::metadata::BootstrapHello,
        planned_partition_digest: [u8; 32],
    ) -> Result<super::metadata::BootstrapOffer, JoinRejection> {
        let is_planned_member = self.slots.lock().contains_key(&hello.member);
        super::metadata::offer(
            &self.authority,
            hello,
            is_planned_member,
            planned_partition_digest,
        )
    }

    pub(crate) fn inspect(
        &self,
        verified: &VerifiedJoin,
    ) -> Result<AdmissionInspection, JoinRejection> {
        self.authority.check_verified(verified)?;
        let request = &verified.request;
        let issued = self.issued_incarnations.lock();
        let slots = self.slots.lock();
        let slot = slots
            .get(&request.member)
            .ok_or(JoinRejection::UnplannedMember)?;
        if request.incarnation == 0 {
            return Ok(AdmissionInspection::Negotiate);
        }
        let latest = issued.get(&request.member).copied().unwrap_or(0);
        #[cfg(test)]
        let latest = if latest == 0 && matches!(slot, Slot::Vacant) {
            request.incarnation
        } else {
            latest
        };
        if request.incarnation > latest {
            return Err(JoinRejection::ConflictingClaim);
        }
        match slot {
            Slot::Committed(reply)
                if reply.session_id == request.session_id
                    && reply.incarnation == request.incarnation
                    && reply.request_digest == verified.digest =>
            {
                Ok(AdmissionInspection::Cached(reply.clone()))
            }
            Slot::Committed(reply)
                if reply.session_id == request.session_id
                    && request.incarnation > reply.incarnation =>
            {
                Ok(AdmissionInspection::Replacement)
            }
            Slot::Committed(_) => Err(JoinRejection::ConflictingClaim),
            Slot::Preparing { session_id, digest }
                if *session_id == request.session_id && *digest == verified.digest =>
            {
                Err(JoinRejection::InProgress)
            }
            Slot::Preparing { .. } => Err(JoinRejection::ConflictingClaim),
            Slot::Vacant => Ok(AdmissionInspection::Vacant),
        }
    }

    /// Claim a slot after authentication. A zero incarnation only negotiates
    /// the controller's next monotonic sequence and reserves nothing. Exact
    /// committed retries return cached replies; exact in-progress retries ask
    /// the caller to retry. A later incarnation of the SAME derived session
    /// replaces the committed reply; an older or equal incarnation with fresh
    /// bytes is a delayed or conflicting request and is refused permanently.
    pub fn begin(&self, verified: VerifiedJoin) -> Result<AdmissionAttempt<'_>, JoinRejection> {
        self.authority.check_verified(&verified)?;
        let member = verified.request.member;
        let session_id = verified.request.session_id;
        let incarnation = verified.request.incarnation;
        let digest = verified.digest;
        if !self.slots.lock().contains_key(&member) {
            return Err(JoinRejection::UnplannedMember);
        }
        let mut issued = self.issued_incarnations.lock();
        if incarnation == 0 {
            let next = issued.entry(member).or_insert(0);
            *next = next
                .checked_add(1)
                .ok_or(JoinRejection::SequenceExhausted)?;
            return Ok(AdmissionAttempt::IncarnationRequired(*next));
        }
        let latest = issued.entry(member).or_insert(0);
        // Direct ledger fixtures may make their first non-negotiated claim;
        // production workers always arrive here with the controller's sequence.
        // Once a slot has an owner, an unissued sequence can never replace it.
        #[cfg(test)]
        if *latest == 0 && matches!(self.slots.lock().get(&member), Some(Slot::Vacant)) {
            *latest = incarnation;
        }
        if incarnation > *latest {
            return Err(JoinRejection::ConflictingClaim);
        }
        drop(issued);
        let mut slots = self.slots.lock();
        let slot = slots
            .get_mut(&member)
            .ok_or(JoinRejection::UnplannedMember)?;
        match slot {
            Slot::Committed(reply)
                if reply.session_id == session_id
                    && reply.incarnation == incarnation
                    && reply.request_digest == digest =>
            {
                Ok(AdmissionAttempt::Cached(reply.clone()))
            }
            Slot::Committed(reply)
                if reply.session_id == session_id && incarnation > reply.incarnation =>
            {
                *slot = Slot::Preparing { session_id, digest };
                let reply = JoinReply {
                    run_id: verified.request.run_id,
                    member,
                    session_id,
                    request_digest: digest,
                    incarnation,
                    trust: verified.request.trust,
                };
                Ok(AdmissionAttempt::Preparing(AdmissionTransaction {
                    ledger: self,
                    reply,
                    replaces_committed: true,
                    is_committed: false,
                }))
            }
            Slot::Committed(_) => Err(JoinRejection::ConflictingClaim),
            Slot::Preparing {
                session_id: owner,
                digest: request,
            } if *owner == session_id && *request == digest => Err(JoinRejection::InProgress),
            Slot::Preparing { .. } => Err(JoinRejection::ConflictingClaim),
            Slot::Vacant => {
                *slot = Slot::Preparing { session_id, digest };
                let reply = JoinReply {
                    run_id: verified.request.run_id,
                    member,
                    session_id,
                    request_digest: digest,
                    incarnation,
                    trust: verified.request.trust,
                };
                Ok(AdmissionAttempt::Preparing(AdmissionTransaction {
                    ledger: self,
                    reply,
                    replaces_committed: false,
                    is_committed: false,
                }))
            }
        }
    }

    /// Committed unique members, not request or retry count.
    pub fn admitted_count(&self) -> usize {
        self.slots
            .lock()
            .values()
            .filter(|slot| matches!(slot, Slot::Committed(_)))
            .count()
    }
    /// Exact frozen membership size used for quorum planning.
    pub fn planned_count(&self) -> usize {
        self.slots.lock().len()
    }
}

/// New reservation or cached committed reply. Cached retries need no side effects.
pub enum AdmissionAttempt<'a> {
    /// Retry with this authenticated controller-assigned nonzero incarnation.
    /// No slot or external resource has been reserved.
    IncarnationRequired(u64),
    /// Prepare reversible route/artifact resources, then commit this guard.
    Preparing(AdmissionTransaction<'a>),
    /// Lost-reply retry of the same committed admission.
    Cached(JoinReply),
}

/// RAII rollback of the membership slot on every uncommitted path.
///
/// The caller must keep its external route/artifact reservations in RAII guards
/// too: this ledger cannot clean up resources it does not own. Prepare resources
/// only after `begin`, commit only once all preparation succeeds, and never
/// increment an external quorum counter independently of this ledger.
#[must_use = "dropping an admission transaction rolls its membership slot back"]
pub struct AdmissionTransaction<'a> {
    ledger: &'a AdmissionLedger,
    reply: JoinReply,
    /// Whether `begin` replaced a committed reply of the same session identity
    /// (a restarted incarnation reclaiming its slot). The caller must replace
    /// the admitted session and any other per-member reservations of the prior
    /// incarnation rather than preparing a vacant slot.
    replaces_committed: bool,
    is_committed: bool,
}
impl AdmissionTransaction<'_> {
    /// Pending receipt for fallible private response encoding/MAC/cache work.
    /// This is NOT committed admission authority: do not publish the receipt or
    /// prepared resources until `commit` succeeds. Drop still rolls back the slot.
    pub fn proposed_reply(&self) -> &JoinReply {
        &self.reply
    }

    /// Whether this transaction replaced a committed reply of the same session
    /// identity (a re-admitted incarnation) rather than claiming a vacant slot.
    pub fn replaces_committed(&self) -> bool {
        self.replaces_committed
    }

    /// Commit after external reversible preparation has succeeded. The stored
    /// reply is the source of truth for every future exact retry.
    pub fn commit(mut self) -> Result<JoinReply, JoinRejection> {
        let mut slots = self.ledger.slots.lock();
        let slot = slots
            .get_mut(&self.reply.member)
            .ok_or(JoinRejection::UnplannedMember)?;
        if !matches!(slot, Slot::Preparing { session_id, digest }
            if *session_id == self.reply.session_id && *digest == self.reply.request_digest)
        {
            return Err(JoinRejection::ConflictingClaim);
        }
        *slot = Slot::Committed(self.reply.clone());
        self.is_committed = true;
        Ok(self.reply.clone())
    }
}
impl Drop for AdmissionTransaction<'_> {
    fn drop(&mut self) {
        if self.is_committed {
            return;
        }
        let mut slots = self.ledger.slots.lock();
        if let Some(slot) = slots.get_mut(&self.reply.member)
            && matches!(slot, Slot::Preparing { session_id, digest }
                if *session_id == self.reply.session_id && *digest == self.reply.request_digest)
        {
            *slot = Slot::Vacant;
        }
    }
}
