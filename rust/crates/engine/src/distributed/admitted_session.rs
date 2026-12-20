// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Application admission over connection-attributed Velo peers.
//!
//! Token mode carries raw application bytes after one committed admission. MAC
//! mode retains one nonclone sender/receiver per closed purpose and direction.
//! Neither mode attests or encrypts a transport connection. The launcher trust
//! policy and authenticated registration binding establish the run boundary.

use std::collections::{BTreeMap, HashMap};
use std::future::Future;
use std::sync::{Arc, OnceLock};

use bytes::Bytes;
use parking_lot::{Mutex, RwLock};
use velo::{Context, InstanceId, PeerInfo};

use crate::distributed::join::binding::RegistrationBinding;
use crate::distributed::join::mac::{
    MAC_FRAME_HEADER_BYTES, MacFrame, MacPurpose, MacPurposeReceiver, MacPurposeSender,
    SessionKeys, SessionSide,
};
use crate::distributed::join::{MAX_PLANNED_MEMBERS, MemberId};
use aiperf_core::protocol::controller::join::{JoinRejection, TrustMode};

const MAX_APPLICATION_PAYLOAD_BYTES: usize = 16 * 1024 * 1024;

struct PeerSession {
    member: MemberId,
    session_id: [u8; 16],
    peer: PeerInfo,
    mac: Option<Box<MacSession>>,
    join_reply: OnceLock<([u8; 32], Bytes)>,
    /// The exact credit resource grant bound to this session at admission.
    /// `None` asserts no negotiated flow; transport windows stay unclaimed.
    flow: OnceLock<crate::distributed::credit::protocol::flow::NegotiatedFlow>,
    /// First controller-command sequence this process incarnation accepts.
    /// Zero for an initial incarnation; a successor receives its base in the
    /// authenticated re-admission reply before this session commits.
    credit_ingress_base: OnceLock<u64>,
    retired: tokio::sync::watch::Sender<bool>,
}

struct MacSession {
    senders: [Option<SenderSlot>; MacPurpose::ALL.len()],
    receivers: [Option<Mutex<MacPurposeReceiver>>; MacPurpose::ALL.len()],
}

struct SenderSlot {
    sender: Mutex<Option<MacPurposeSender>>,
    available: tokio::sync::Notify,
}

impl SenderSlot {
    fn new(sender: MacPurposeSender) -> Self {
        Self {
            sender: Mutex::new(Some(sender)),
            available: tokio::sync::Notify::new(),
        }
    }

    async fn acquire(&self) -> SenderCustody<'_> {
        loop {
            let notified = self.available.notified();
            let sender = self.sender.lock().take();
            if let Some(sender) = sender {
                return SenderCustody {
                    slot: self,
                    sender: Some(sender),
                };
            }
            notified.await;
        }
    }
}

// Own the nonclone sequence allocator through the submit future, without holding
// a mutex across await. Cancellation returns the same advanced allocator; it
// never reconstructs keys or rewinds a sequence that may already be on the wire.
struct SenderCustody<'a> {
    slot: &'a SenderSlot,
    sender: Option<MacPurposeSender>,
}

impl Drop for SenderCustody<'_> {
    fn drop(&mut self) {
        *self.slot.sender.lock() = self.sender.take();
        self.slot.available.notify_one();
    }
}

impl PeerSession {
    fn new(
        member: MemberId,
        session_id: [u8; 16],
        peer: PeerInfo,
        side: SessionSide,
        trust: TrustMode,
        keys: Option<SessionKeys>,
    ) -> Result<Self, JoinRejection> {
        if session_id == [0; 16] {
            return Err(JoinRejection::InvalidData);
        }
        let mac = match (trust, keys) {
            (TrustMode::Token, None) => None,
            (TrustMode::Mac, Some(keys)) => {
                let mut streams = Box::new(MacSession {
                    senders: std::array::from_fn(|_| None),
                    receivers: std::array::from_fn(|_| None),
                });
                let mut channels = keys.into_channels(side);
                let opposite = match side {
                    SessionSide::Worker => SessionSide::Controller,
                    SessionSide::Controller => SessionSide::Worker,
                };
                for purpose in MacPurpose::ALL {
                    let index = purpose.index();
                    if purpose.allows_sender(side) {
                        streams.senders[index] =
                            Some(SenderSlot::new(channels.take_sender(purpose)?));
                    }
                    if purpose.allows_sender(opposite) {
                        streams.receivers[index] =
                            Some(Mutex::new(channels.take_receiver(purpose)?));
                    }
                }
                Some(streams)
            }
            _ => return Err(JoinRejection::TrustMismatch),
        };
        Ok(Self {
            member,
            session_id,
            peer,
            mac,
            join_reply: OnceLock::new(),
            flow: OnceLock::new(),
            credit_ingress_base: OnceLock::new(),
            retired: tokio::sync::watch::Sender::new(false),
        })
    }
}

enum Slot {
    Vacant,
    Preparing {
        session_id: [u8; 16],
        instance: InstanceId,
    },
    Committed(Arc<PeerSession>),
}

/// Ledger and route reservation chosen under the same registry writer that
/// will linearize accepted terminal ownership. No network effect has occurred.
pub(crate) enum GuardedAdmission<'a> {
    IncarnationRequired(u64),
    Cached(Bytes),
    FinalizationOnly(Bytes),
    Preparing {
        transaction: crate::distributed::join::ledger::AdmissionTransaction<'a>,
        route: PreparedPeerAdmission,
        fenced: Option<FencedPeer>,
    },
}

/// Immutable population ownership; a native process exit is deliberately not part of this seal.
pub(crate) struct AcceptedTerminalSeal {
    pub(crate) id: [u8; 32],
    pub(crate) _artifact: Option<Arc<crate::distributed::artifact_custody::ArtifactGeneration>>,
}

struct RecoveryPermit {
    request: crate::distributed::join::JoinRequest,
    peer: InstanceId,
    seal: [u8; 32],
    wire: Bytes,
    receipt: Option<Bytes>,
}

struct ProcessVerdict {
    origin: AdmittedIncarnation,
    exit_code: i32,
    interrupted: bool,
}

struct Registry {
    slots: BTreeMap<MemberId, Slot>,
    by_instance: HashMap<InstanceId, Arc<PeerSession>>,
    /// Only the consumed issuer owner can supply this proof. It is not inferred
    /// from a phase finishing, an empty counter, or a shutdown future returning.
    no_more_work: Option<crate::distributed::credit::issuer::IssuerNoMoreWorkCertificate>,
    /// A cancelled collection has selected its partial population. Fresh
    /// executable replacement is closed without manufacturing an accepted seal.
    cancelled_collection_closed: bool,
    accepted: BTreeMap<MemberId, (AdmittedIncarnation, AcceptedTerminalSeal)>,
    recovery_permits: BTreeMap<MemberId, RecoveryPermit>,
    replaced: BTreeMap<MemberId, AdmittedIncarnation>,
    process_verdicts: BTreeMap<MemberId, Vec<ProcessVerdict>>,
}

impl Registry {
    /// The cross-member instance-uniqueness rule shared by [`AdmittedSessionGuard::prepare`]
    /// and route replacement: `true` when another member
    /// already claims `instance`, in a preparing or committed slot.
    fn claims_instance(&self, member: MemberId, instance: InstanceId) -> bool {
        self.slots.iter().any(|(other, slot)| {
            *other != member
                && match slot {
                    Slot::Preparing {
                        instance: claimed, ..
                    } => *claimed == instance,
                    Slot::Committed(session) => session.peer.instance_id() == instance,
                    Slot::Vacant => false,
                }
        })
    }
}

/// One process-lifetime admitted roster. It contains no run PSK or role keys.
/// Only committed peers are visible to handlers and discovery.
pub struct AdmittedSessionGuard {
    side: SessionSide,
    trust: TrustMode,
    registry: RwLock<Registry>,
    /// Run-lifetime controller command high-waters, published by each sender
    /// before its network effect and read only after successor fencing.
    credit_command_sequences: BTreeMap<MemberId, Arc<std::sync::atomic::AtomicU64>>,
}

impl AdmittedSessionGuard {
    /// Freeze the exact dense worker roster before installing controller handlers.
    pub fn controller(trust: TrustMode, worker_count: u32) -> Result<Arc<Self>, JoinRejection> {
        if worker_count == 0 || worker_count as usize > MAX_PLANNED_MEMBERS {
            return Err(JoinRejection::Limit);
        }
        Ok(Self::new(
            SessionSide::Controller,
            trust,
            (0..worker_count).map(MemberId::WorkerGroup),
        ))
    }

    /// A worker retains only its controller session, not a copy of the global roster.
    pub fn worker(trust: TrustMode, worker_group_id: u32) -> Result<Arc<Self>, JoinRejection> {
        if worker_group_id as usize >= MAX_PLANNED_MEMBERS {
            return Err(JoinRejection::UnplannedMember);
        }
        Ok(Self::new(
            SessionSide::Worker,
            trust,
            [MemberId::WorkerGroup(worker_group_id)],
        ))
    }

    fn new(
        side: SessionSide,
        trust: TrustMode,
        members: impl IntoIterator<Item = MemberId>,
    ) -> Arc<Self> {
        let slots: BTreeMap<_, _> = members
            .into_iter()
            .map(|member| (member, Slot::Vacant))
            .collect();
        let capacity = slots.len();
        let credit_command_sequences = slots
            .keys()
            .map(|member| (*member, Arc::new(std::sync::atomic::AtomicU64::new(0))))
            .collect();
        Arc::new(Self {
            side,
            trust,
            registry: RwLock::new(Registry {
                slots,
                by_instance: HashMap::with_capacity(capacity),
                no_more_work: None,
                cancelled_collection_closed: false,
                accepted: BTreeMap::new(),
                recovery_permits: BTreeMap::new(),
                replaced: BTreeMap::new(),
                process_verdicts: BTreeMap::new(),
            }),
            credit_command_sequences,
        })
    }

    /// Publish the issuer-owned proof at the same registry that linearizes
    /// terminal ownership and admission. No future can issue work after this
    /// capability has been minted; an ordinary shutdown result is insufficient.
    pub(crate) fn certify_no_more_work(
        &self,
        certificate: crate::distributed::credit::issuer::IssuerNoMoreWorkCertificate,
    ) -> Result<(), JoinRejection> {
        if self.side != SessionSide::Controller {
            return Err(JoinRejection::InvalidData);
        }
        self.registry.write().no_more_work = Some(certificate);
        Ok(())
    }

    pub(crate) fn no_more_work_is_certified(&self) -> bool {
        self.registry.read().no_more_work.is_some()
    }

    /// Linearize candidate mutation and complete acceptance against admission.
    pub(crate) fn with_terminal_candidate<T>(
        &self,
        origin: &AdmittedIncarnation,
        action: impl FnOnce(bool) -> anyhow::Result<(T, Option<AcceptedTerminalSeal>)>,
    ) -> anyhow::Result<Option<T>> {
        let mut registry = self.registry.write();
        if !matches!(registry.slots.get(&origin.member()), Some(Slot::Committed(current)) if Arc::ptr_eq(current, &origin.0) && !*current.retired.borrow())
        {
            return Ok(None);
        }
        let interrupted = registry
            .process_verdicts
            .get(&origin.member())
            .is_some_and(|records| {
                records
                    .iter()
                    .any(|record| record.origin.same(origin) && record.interrupted)
            });
        let certified = registry.no_more_work.is_some() && !interrupted;
        let (value, seal) = action(certified)?;
        if let Some(seal) = seal {
            anyhow::ensure!(
                certified,
                "terminal acceptance requires issuer certification and a non-interrupted candidate"
            );
            registry
                .accepted
                .entry(origin.member())
                .or_insert_with(|| (origin.clone(), seal));
        }
        Ok(Some(value))
    }

    /// Native writer evidence stays attached to the process that emitted it.
    /// Interruptions are provisional during collection, never silently successful.
    pub(crate) fn record_process_verdict<T>(
        &self,
        origin: &AdmittedIncarnation,
        exit_code: i32,
        interrupted: bool,
        action: impl FnOnce() -> T,
    ) -> Result<T, JoinRejection> {
        let mut registry = self.registry.write();
        if !matches!(registry.slots.get(&origin.member()), Some(Slot::Committed(current)) if Arc::ptr_eq(current, &origin.0) && !*current.retired.borrow())
        {
            return Err(JoinRejection::ConflictingClaim);
        }
        let records = registry
            .process_verdicts
            .entry(origin.member())
            .or_default();
        if let Some(previous) = records.iter().find(|record| record.origin.same(origin)) {
            if previous.exit_code != exit_code || previous.interrupted != interrupted {
                return Err(JoinRejection::ConflictingClaim);
            }
        } else {
            if interrupted && exit_code != 143 {
                return Err(JoinRejection::InvalidData);
            }
            records.push(ProcessVerdict {
                origin: origin.clone(),
                exit_code,
                interrupted,
            });
        }
        Ok(action())
    }

    pub(crate) fn unresolved_interruptions(&self) -> BTreeMap<u32, i32> {
        let registry = self.registry.read();
        registry
            .process_verdicts
            .iter()
            .filter_map(|(member, records)| {
                let MemberId::WorkerGroup(id) = *member;
                records
                    .iter()
                    .find(|record| {
                        record.interrupted
                            && !registry
                                .accepted
                                .get(member)
                                .is_some_and(|(accepted, _)| !accepted.same(&record.origin))
                    })
                    .map(|record| (id, record.exit_code))
            })
            .collect()
    }

    pub(crate) fn redeem_finalization(
        &self,
        authority: &crate::distributed::join::JoinAuthority,
        request: &crate::distributed::join::JoinRequest,
        peer: &PeerInfo,
        permit_wire: &[u8],
        arrive: impl FnOnce() -> Result<(), JoinRejection>,
    ) -> Result<Bytes, JoinRejection> {
        use crate::distributed::join::recovery::{FinalizationOnlyPermit, FinalizationOnlyReceipt};
        let permit =
            FinalizationOnlyPermit::decode(permit_wire)?.ok_or(JoinRejection::Authentication)?;
        let seal = permit.verify_for_authority(authority, request)?;
        let mut registry = self.registry.write();
        let pending = registry
            .recovery_permits
            .get(&request.member)
            .ok_or(JoinRejection::Authentication)?;
        if pending.request != *request || pending.peer != peer.instance_id() || pending.seal != seal
        {
            return Err(JoinRejection::Authentication);
        }
        if let Some(receipt) = &pending.receipt {
            return Ok(receipt.clone());
        }
        let receipt = Bytes::from(
            FinalizationOnlyReceipt::issue_after_redemption(authority, request, seal)?.encode()?,
        );
        // Encoding and authentication precede the only quorum mutation. This is NOT native exit0 evidence.
        arrive()?;
        let pending = registry
            .recovery_permits
            .get_mut(&request.member)
            .ok_or(JoinRejection::InvalidData)?;
        pending.receipt = Some(receipt.clone());
        tracing::info!(member = ?request.member, "finalization-only recovery redemption committed");
        Ok(receipt)
    }

    pub(crate) fn owns_accepted_terminal(&self, origin: &AdmittedIncarnation) -> bool {
        self.registry
            .read()
            .accepted
            .get(&origin.member())
            .is_some_and(|(owner, _)| owner.same(origin))
    }

    /// Linearize displaced-candidate reset, the completion decision, and
    /// cancellation closure with admission and terminal sealing. The callback
    /// runs synchronously under the registry writer, never across an await.
    pub(crate) fn with_terminal_collection_completion(
        &self,
        candidates: impl IntoIterator<Item = AdmittedIncarnation>,
        cancelled: bool,
        action: impl FnOnce(Vec<AdmittedIncarnation>) -> anyhow::Result<bool>,
    ) -> anyhow::Result<bool> {
        let mut registry = self.registry.write();
        let displaced = candidates
            .into_iter()
            .filter(|origin| {
                !registry
                    .accepted
                    .get(&origin.member())
                    .is_some_and(|(accepted, _)| accepted.same(origin))
                    && !matches!(registry.slots.get(&origin.member()), Some(Slot::Committed(current)) if Arc::ptr_eq(current, &origin.0) && !*current.retired.borrow())
            })
            .collect();
        let complete = action(displaced)?;
        if complete && cancelled {
            registry.cancelled_collection_closed = true;
        }
        Ok(complete)
    }

    #[cfg(test)]
    pub(crate) fn cancelled_collection_is_closed(&self) -> bool {
        self.registry.read().cancelled_collection_closed
    }

    pub(crate) fn has_recovery(&self) -> bool {
        let registry = self.registry.read();
        !registry.replaced.is_empty()
            || registry
                .recovery_permits
                .values()
                .any(|permit| permit.receipt.is_some())
    }

    pub(crate) fn has_unaccepted_replacement(&self) -> bool {
        !self.registry.read().replaced.is_empty()
    }

    pub(crate) fn finalization_only_redeemed(&self, worker_group_id: u32) -> bool {
        self.registry
            .read()
            .recovery_permits
            .get(&MemberId::WorkerGroup(worker_group_id))
            .is_some_and(|permit| permit.receipt.is_some())
    }

    pub(crate) fn recovery_metadata(&self) -> serde_json::Value {
        let registry = self.registry.read();
        let mut groups = BTreeMap::new();
        for member in registry.replaced.keys().chain(
            registry
                .recovery_permits
                .iter()
                .filter(|(_, permit)| permit.receipt.is_some())
                .map(|(member, _)| member),
        ) {
            let MemberId::WorkerGroup(id) = *member;
            let final_only = registry
                .recovery_permits
                .get(member)
                .is_some_and(|permit| permit.receipt.is_some());
            let predecessor = if final_only {
                registry.accepted.get(member).map(|(origin, _)| origin)
            } else {
                registry
                    .replaced
                    .get(member)
                    .or_else(|| registry.accepted.get(member).map(|(origin, _)| origin))
            };
            let exit_code = predecessor.and_then(|origin| {
                registry
                    .process_verdicts
                    .get(member)?
                    .iter()
                    .find(|record| record.origin.same(origin))
                    .map(|record| record.exit_code)
            });
            groups.insert(id, serde_json::json!({
                "worker_group_id": id, "mode": if final_only { "finalization_only" } else { "candidate_replaced" },
                "predecessor_native_exit_code": exit_code, "predecessor_writer_closed": exit_code.is_some(),
                "predecessor_private_export_completion": "unknown", "source_scratch_retained": true,
            }));
        }
        serde_json::json!({"outcome": "recovered_degraded", "lossless_restart": false,
            "population": "single_accepted_terminal", "worker_groups": groups.into_values().collect::<Vec<_>>(),
            "run_metadata": {"distributed_predecessor_private_export_completion": "unknown"}})
    }

    /// Inspect membership and reserve its route under one writer. In particular,
    /// rejecting an ambiguous same-peer raw-token readmission must not overwrite
    /// the previous ledger slot or revoke any of its authority first.
    pub(crate) fn begin_admission<'a>(
        self: &Arc<Self>,
        ledger: &'a crate::distributed::join::ledger::AdmissionLedger,
        authority: &crate::distributed::join::JoinAuthority,
        verified: crate::distributed::join::VerifiedJoin,
        peer: PeerInfo,
        keys: Option<SessionKeys>,
    ) -> Result<GuardedAdmission<'a>, JoinRejection> {
        use crate::distributed::join::ledger::{AdmissionAttempt, AdmissionInspection};
        if self.side != SessionSide::Controller {
            return Err(JoinRejection::InvalidData);
        }
        let mut registry = self.registry.write();
        let inspection = ledger.inspect(&verified)?;
        match inspection {
            AdmissionInspection::Negotiate => match ledger.begin(verified)? {
                AdmissionAttempt::IncarnationRequired(next) => {
                    Ok(GuardedAdmission::IncarnationRequired(next))
                }
                _ => Err(JoinRejection::InvalidData),
            },
            AdmissionInspection::Cached(reply) => match registry.slots.get(&reply.member) {
                Some(Slot::Committed(session)) if session.session_id == reply.session_id => session
                    .join_reply
                    .get()
                    .map(|(_, bytes)| GuardedAdmission::Cached(bytes.clone()))
                    .ok_or(JoinRejection::InProgress),
                _ => Err(JoinRejection::InProgress),
            },
            AdmissionInspection::Vacant | AdmissionInspection::Replacement => {
                let replacing = matches!(inspection, AdmissionInspection::Replacement);
                let request = verified.request();
                let session = Arc::new(PeerSession::new(
                    request.member,
                    request.session_id,
                    peer,
                    self.side,
                    self.trust,
                    keys,
                )?);
                let previous = self.validate_route_locked(&registry, &session, replacing)?;
                if let Some((_, seal)) = registry.accepted.get(&request.member) {
                    // A sealed population can only grant lifecycle relief, never executable admission.
                    let seal_id = seal.id;
                    if let Some(permit) = registry.recovery_permits.get(&request.member) {
                        if permit.request == *request && permit.peer == session.peer.instance_id() {
                            return Ok(GuardedAdmission::FinalizationOnly(permit.wire.clone()));
                        }
                        if permit.receipt.is_some()
                            || !replacing
                            || request.incarnation <= permit.request.incarnation
                            || (self.trust == TrustMode::Token
                                && permit.peer == session.peer.instance_id())
                        {
                            return Err(JoinRejection::ConflictingClaim);
                        }
                        // Only a strictly newer authenticated incarnation with
                        // unambiguous transport identity may inherit this pending
                        // lifecycle obligation. The older permit cannot redeem.
                    }
                    let wire = Bytes::from(crate::distributed::join::recovery::FinalizationOnlyPermit::issue_for_authority(
                        authority, request, seal_id,
                    )?.encode()?);
                    registry.recovery_permits.insert(
                        request.member,
                        RecoveryPermit {
                            request: request.clone(),
                            peer: session.peer.instance_id(),
                            seal: seal_id,
                            wire: wire.clone(),
                            receipt: None,
                        },
                    );
                    if let Some(previous) = previous {
                        previous.retired.send_replace(true);
                        registry.by_instance.remove(&previous.peer.instance_id());
                    }
                    return Ok(GuardedAdmission::FinalizationOnly(wire));
                }
                if registry.cancelled_collection_closed {
                    // Cancellation has selected its partial population and artifact
                    // custody. A fresh executable claimant cannot revoke or replace it.
                    return Err(JoinRejection::ConflictingClaim);
                }
                if registry.no_more_work.is_some() {
                    // Certification has closed issuance. Let collection finish sealing the exact
                    // current candidate, rather than granting work with no remaining issuer.
                    return Err(JoinRejection::InProgress);
                }
                let transaction = match ledger.begin(verified)? {
                    AdmissionAttempt::Preparing(transaction) => transaction,
                    _ => return Err(JoinRejection::InProgress),
                };
                let route = self.reserve_route_locked(&mut registry, session, previous.as_ref());
                Ok(GuardedAdmission::Preparing {
                    transaction,
                    route,
                    fenced: previous.map(|session| FencedPeer { session }),
                })
            }
        }
    }

    fn validate_route_locked(
        &self,
        registry: &Registry,
        session: &PeerSession,
        replacing: bool,
    ) -> Result<Option<Arc<PeerSession>>, JoinRejection> {
        if registry.claims_instance(session.member, session.peer.instance_id()) {
            return Err(JoinRejection::ConflictingClaim);
        }
        match registry.slots.get(&session.member) {
            Some(Slot::Vacant) if !replacing => Ok(None),
            Some(Slot::Committed(previous))
                if replacing && previous.session_id == session.session_id =>
            {
                // Raw token application bytes contain no epoch. Reusing the
                // same transport identity would make unopened old bytes
                // indistinguishable from the fresh admitted process.
                if self.trust == TrustMode::Token
                    && previous.peer.instance_id() == session.peer.instance_id()
                {
                    return Err(JoinRejection::ConflictingClaim);
                }
                Ok(Some(previous.clone()))
            }
            Some(_) => Err(JoinRejection::ConflictingClaim),
            None => Err(JoinRejection::UnplannedMember),
        }
    }

    fn reserve_route_locked(
        self: &Arc<Self>,
        registry: &mut Registry,
        session: Arc<PeerSession>,
        previous: Option<&Arc<PeerSession>>,
    ) -> PreparedPeerAdmission {
        if let Some(previous) = previous {
            registry
                .replaced
                .entry(session.member)
                .or_insert_with(|| AdmittedIncarnation(previous.clone()));
            previous.retired.send_replace(true);
            registry.by_instance.remove(&previous.peer.instance_id());
        }
        registry.slots.insert(
            session.member,
            Slot::Preparing {
                session_id: session.session_id,
                instance: session.peer.instance_id(),
            },
        );
        PreparedPeerAdmission {
            guard: self.clone(),
            session,
            is_committed: false,
        }
    }

    /// Reserve a route after verified ledger.begin, before any irreversible effect.
    /// Construct MAC channels only here; exact cached joins must never call this.
    pub fn prepare(
        self: &Arc<Self>,
        member: MemberId,
        session_id: [u8; 16],
        peer: PeerInfo,
        keys: Option<SessionKeys>,
    ) -> Result<PreparedPeerAdmission, JoinRejection> {
        let session = Arc::new(PeerSession::new(
            member, session_id, peer, self.side, self.trust, keys,
        )?);
        let mut registry = self.registry.write();
        self.validate_route_locked(&registry, &session, false)?;
        Ok(self.reserve_route_locked(&mut registry, session, None))
    }

    /// Seed a replacement route in transport/custody fixtures. Production
    /// admission uses the atomic ledger/route decision in `begin_admission`.
    /// The fixture must already authenticate the same derived
    /// session identity. The prior incarnation's instance attribution is removed
    /// at once — a late frame from the process being replaced fails attribution
    /// even if that process is still alive — while the new route publishes only
    /// at commit, exactly like [`Self::prepare`]. The same cross-member instance
    /// uniqueness rule applies. Refused unless the member's committed session
    /// carries the same session identity, so a claimant of a different identity
    /// can never displace an admitted member.
    ///
    /// The returned [`FencedPeer`] retains the evicted incarnation's route and
    /// channels. The eviction is permanent from this point — even dropping the
    /// prepared replacement leaves the predecessor fenced — so the caller must
    /// treat the displaced process as dead to the run and should release its
    /// parked waits (see `Self::submit_fenced`).
    #[cfg(any(test, feature = "test-util"))]
    pub fn prepare_replacement_for_test(
        self: &Arc<Self>,
        member: MemberId,
        session_id: [u8; 16],
        peer: PeerInfo,
        keys: Option<SessionKeys>,
    ) -> Result<(PreparedPeerAdmission, FencedPeer), JoinRejection> {
        let session = Arc::new(PeerSession::new(
            member, session_id, peer, self.side, self.trust, keys,
        )?);
        let mut registry = self.registry.write();
        let previous = self
            .validate_route_locked(&registry, &session, true)?
            .ok_or(JoinRejection::ConflictingClaim)?;
        let prepared = self.reserve_route_locked(&mut registry, session, Some(&previous));
        Ok((prepared, FencedPeer { session: previous }))
    }

    /// Best-effort terminal submission on a fenced predecessor's session, on a
    /// lane the displaced incarnation still trusts. The eviction is already
    /// published (the instance is out of the admitted registry and never
    /// returns), so this carries no admission authority and cannot re-admit the
    /// predecessor; it exists so the displaced process's parked waits are
    /// released at the moment of displacement instead of holding the process
    /// until its own recovery budget expires.
    pub(crate) async fn submit_fenced<T, F, Fut>(
        &self,
        fenced: &FencedPeer,
        purpose: MacPurpose,
        payload: Bytes,
        send: F,
    ) -> Result<T, JoinRejection>
    where
        F: FnOnce(PeerInfo, Bytes) -> Fut,
        Fut: Future<Output = T>,
    {
        self.submit(Arc::clone(&fenced.session), purpose, payload, send)
            .await
    }

    /// Exact framing reserve used by the credit eager-budget calculation.
    pub fn framing_overhead(&self) -> usize {
        match self.trust {
            TrustMode::Token => 0,
            TrustMode::Mac => MAC_FRAME_HEADER_BYTES,
        }
    }

    /// The selected run policy; absence or peer disagreement never downgrades it.
    pub fn trust(&self) -> TrustMode {
        self.trust
    }

    /// Fixed roster size used to preallocate bounded controller lane state.
    pub fn planned_member_count(&self) -> usize {
        self.registry.read().slots.len()
    }

    /// Clone the per-member command high-water probes in member order.
    pub(crate) fn credit_command_sequence_probes(&self) -> Vec<Arc<std::sync::atomic::AtomicU64>> {
        self.credit_command_sequences
            .values()
            .map(Arc::clone)
            .collect()
    }

    /// Read one member's published command high-water after successor fencing.
    pub(crate) fn credit_command_sequence(&self, member: MemberId) -> Option<u64> {
        self.credit_command_sequences
            .get(&member)
            .map(|sequence| sequence.load(std::sync::atomic::Ordering::Acquire))
    }

    /// Read the actual successor handoff through the integration admission fixture.
    #[cfg(feature = "test-util")]
    #[doc(hidden)]
    pub fn credit_command_sequence_for_probe(&self, member: MemberId) -> Option<u64> {
        self.credit_command_sequence(member)
    }

    /// This worker's launcher-assigned member, available before its join commits.
    /// Controller guards deliberately return None rather than inventing a member.
    pub fn worker_group_id(&self) -> Option<u32> {
        if self.side != SessionSide::Worker {
            return None;
        }
        match self.registry.read().slots.keys().next() {
            Some(MemberId::WorkerGroup(id)) => Some(*id),
            _ => None,
        }
    }

    /// Return a committed route, never a payload-asserted peer.
    pub fn peer(&self, member: MemberId) -> Option<PeerInfo> {
        self.session(member)
            .ok()
            .map(|session| session.peer.clone())
    }

    /// The exact credit resource grant bound to this member's committed
    /// session, if admission carried one. `None` asserts no negotiated flow.
    pub fn admitted_flow(
        &self,
        member: MemberId,
    ) -> Option<crate::distributed::credit::protocol::flow::NegotiatedFlow> {
        self.session(member)
            .ok()
            .and_then(|session| session.flow.get().cloned())
    }

    /// The admitted session incarnation of a committed member, for binding a
    /// transport receipt to exactly this process/session pair.
    pub fn session_id(&self, member: MemberId) -> Option<[u8; 16]> {
        self.session(member).ok().map(|session| session.session_id)
    }

    /// Run a synchronous artifact custody action only while this exact admission
    /// remains committed. Holding the registry read lock linearizes its final
    /// rename/DONE publication against replacement preparation.
    pub(crate) fn with_current_incarnation<T>(
        &self,
        member: MemberId,
        incarnation: &AdmittedIncarnation,
        action: impl FnOnce() -> T,
    ) -> Result<T, JoinRejection> {
        let registry = self.registry.read();
        match registry.slots.get(&member) {
            Some(Slot::Committed(session))
                if Arc::ptr_eq(session, &incarnation.0) && !*session.retired.borrow() =>
            {
                Ok(action())
            }
            _ => Err(JoinRejection::Authentication),
        }
    }

    /// First controller-command sequence this committed process accepts.
    pub(crate) fn credit_ingress_base(&self, member: MemberId) -> Option<u64> {
        self.session(member)
            .ok()
            .map(|session| session.credit_ingress_base.get().copied().unwrap_or(0))
    }

    /// Exact admission retries reuse the complete committed wire response,
    /// including its original MAC sequence, without rebuilding any resources.
    pub fn cached_join_reply(
        &self,
        member: MemberId,
        session_id: [u8; 16],
    ) -> Result<Bytes, JoinRejection> {
        let session = self.session(member)?;
        if session.session_id != session_id {
            return Err(JoinRejection::ConflictingClaim);
        }
        session
            .join_reply
            .get()
            .map(|(_, bytes)| bytes.clone())
            .ok_or(JoinRejection::InvalidData)
    }

    /// Discovery and diagnostics see only the same committed admitted roster.
    pub fn admitted_peers(&self) -> Vec<PeerInfo> {
        self.registry
            .read()
            .slots
            .values()
            .filter_map(|slot| match slot {
                Slot::Committed(session) => Some(session.peer.clone()),
                _ => None,
            })
            .collect()
    }

    /// Worker-to-controller raw submission; purpose custody spans the real send.
    pub async fn submit_worker<T, F, Fut>(
        &self,
        purpose: MacPurpose,
        payload: Bytes,
        send: F,
    ) -> Result<T, JoinRejection>
    where
        F: FnOnce(PeerInfo, Bytes) -> Fut,
        Fut: Future<Output = T>,
    {
        if self.side != SessionSide::Worker || !purpose.allows_sender(self.side) {
            return Err(JoinRejection::Authentication);
        }
        let session = self.only_worker_session()?;
        self.submit(session, purpose, payload, send).await
    }

    /// Controller-to-worker submission bound to the peer incarnation the caller
    /// prepared. A replacement between preparation and submission rejects the
    /// send instead of delivering old-sequence bytes to the successor.
    pub(crate) async fn submit_controller_incarnation<T, F, Fut>(
        &self,
        member: MemberId,
        expected_peer: &PeerInfo,
        purpose: MacPurpose,
        payload: Bytes,
        send: F,
    ) -> Result<T, JoinRejection>
    where
        F: FnOnce(PeerInfo, Bytes) -> Fut,
        Fut: Future<Output = T>,
    {
        if self.side != SessionSide::Controller || !purpose.allows_sender(self.side) {
            return Err(JoinRejection::Authentication);
        }
        let session = self.session(member)?;
        if session.peer != *expected_peer {
            return Err(JoinRejection::ConflictingClaim);
        }
        self.submit(session, purpose, payload, send).await
    }

    /// Reply through the admission that authenticated a request, never through
    /// a successor that happens to reuse its route. Revalidate after async MAC
    /// sender custody; a fenced attempt cannot consume the successor's nonce.
    pub(crate) async fn submit_controller_admission<T, F, Fut>(
        &self,
        member: MemberId,
        incarnation: &AdmittedIncarnation,
        purpose: MacPurpose,
        payload: Bytes,
        send: F,
    ) -> Result<T, JoinRejection>
    where
        F: FnOnce(PeerInfo, Bytes) -> Fut,
        Fut: Future<Output = T>,
    {
        if self.side != SessionSide::Controller || !purpose.allows_sender(self.side) {
            return Err(JoinRejection::Authentication);
        }
        let session =
            self.with_current_incarnation(member, incarnation, || incarnation.0.clone())?;
        let result = self.submit(session, purpose, payload, send).await?;
        self.with_current_incarnation(member, incarnation, || result)
    }

    /// Controller-to-worker submission; each peer/purpose progresses independently.
    pub async fn submit_controller<T, F, Fut>(
        &self,
        member: MemberId,
        purpose: MacPurpose,
        payload: Bytes,
        send: F,
    ) -> Result<T, JoinRejection>
    where
        F: FnOnce(PeerInfo, Bytes) -> Fut,
        Fut: Future<Output = T>,
    {
        if self.side != SessionSide::Controller || !purpose.allows_sender(self.side) {
            return Err(JoinRejection::Authentication);
        }
        self.submit(self.session(member)?, purpose, payload, send)
            .await
    }

    async fn submit<T, F, Fut>(
        &self,
        session: Arc<PeerSession>,
        purpose: MacPurpose,
        payload: Bytes,
        send: F,
    ) -> Result<T, JoinRejection>
    where
        F: FnOnce(PeerInfo, Bytes) -> Fut,
        Fut: Future<Output = T>,
    {
        let peer = session.peer.clone();
        match self.trust {
            TrustMode::Token => {
                if payload.len() > MAX_APPLICATION_PAYLOAD_BYTES {
                    return Err(JoinRejection::Limit);
                }
                Ok(send(peer, payload).await)
            }
            TrustMode::Mac => {
                let streams = session.mac.as_ref().ok_or(JoinRejection::Authentication)?;
                let sender = streams.senders[purpose.index()]
                    .as_ref()
                    .ok_or(JoinRejection::Authentication)?;
                let mut custody = sender.acquire().await;
                custody
                    .sender
                    .as_mut()
                    .ok_or(JoinRejection::Authentication)?
                    .submit(&payload, |frame| send(peer, Bytes::from(frame.encode())))
                    .await
            }
        }
    }

    /// Authenticate the actual Velo source before looking at a worker payload.
    pub fn open_worker(
        &self,
        purpose: MacPurpose,
        ctx: &Context,
    ) -> Result<AdmittedPayload, JoinRejection> {
        if self.side != SessionSide::Controller {
            return Err(JoinRejection::Authentication);
        }
        self.open(purpose, ctx, SessionSide::Worker)
    }

    /// A controller message must come from the worker's committed controller peer.
    pub fn open_controller(
        &self,
        purpose: MacPurpose,
        ctx: &Context,
    ) -> Result<AdmittedPayload, JoinRejection> {
        if self.side != SessionSide::Worker {
            return Err(JoinRejection::Authentication);
        }
        self.open(purpose, ctx, SessionSide::Controller)
    }

    /// Open the result of a unary targeted at this worker's committed controller.
    /// Only the TCP/UDS host factory is supported: Velo must correlate the reply's
    /// connection identity with the expected target before returning these bytes.
    pub fn open_controller_response(
        &self,
        purpose: MacPurpose,
        peer: &PeerInfo,
        payload: Bytes,
    ) -> Result<Bytes, JoinRejection> {
        if self.side != SessionSide::Worker {
            return Err(JoinRejection::Authentication);
        }
        let session = self.only_worker_session()?;
        self.open_response(session, purpose, peer, payload, SessionSide::Controller)
    }

    /// Open a unary result whose expected target is this exact admitted worker.
    /// As above, the Velo completion path must enforce connection provenance.
    pub fn open_worker_response(
        &self,
        member: MemberId,
        purpose: MacPurpose,
        peer: &PeerInfo,
        payload: Bytes,
    ) -> Result<Bytes, JoinRejection> {
        if self.side != SessionSide::Controller {
            return Err(JoinRejection::Authentication);
        }
        self.open_response(
            self.session(member)?,
            purpose,
            peer,
            payload,
            SessionSide::Worker,
        )
    }

    fn open_response(
        &self,
        session: Arc<PeerSession>,
        purpose: MacPurpose,
        peer: &PeerInfo,
        payload: Bytes,
        sender: SessionSide,
    ) -> Result<Bytes, JoinRejection> {
        if !purpose.allows_sender(sender) || session.peer != *peer {
            return Err(JoinRejection::Authentication);
        }
        self.open_bytes(&session, purpose, payload)
    }

    fn open_bytes(
        &self,
        session: &PeerSession,
        purpose: MacPurpose,
        payload: Bytes,
    ) -> Result<Bytes, JoinRejection> {
        match self.trust {
            TrustMode::Token => {
                if payload.len() > MAX_APPLICATION_PAYLOAD_BYTES {
                    return Err(JoinRejection::Limit);
                }
                Ok(payload)
            }
            TrustMode::Mac => {
                let streams = session.mac.as_ref().ok_or(JoinRejection::Authentication)?;
                let receiver = streams.receivers[purpose.index()]
                    .as_ref()
                    .ok_or(JoinRejection::Authentication)?;
                Ok(Bytes::from(
                    receiver.lock().open(MacFrame::decode(&payload)?)?,
                ))
            }
        }
    }

    fn open(
        &self,
        purpose: MacPurpose,
        ctx: &Context,
        sender: SessionSide,
    ) -> Result<AdmittedPayload, JoinRejection> {
        if !purpose.allows_sender(sender) {
            return Err(JoinRejection::Authentication);
        }
        let peer = attributed_peer(ctx)?;
        let session = self
            .registry
            .read()
            .by_instance
            .get(&peer.instance_id())
            .cloned()
            .ok_or(JoinRejection::Authentication)?;
        if session.peer.worker_address() != peer.worker_address() {
            return Err(JoinRejection::Authentication);
        }
        let payload = self.open_bytes(&session, purpose, ctx.payload.clone())?;
        Ok(AdmittedPayload {
            member: session.member,
            peer: session.peer.clone(),
            session_id: session.session_id,
            incarnation: AdmittedIncarnation(session),
            payload,
        })
    }

    fn session(&self, member: MemberId) -> Result<Arc<PeerSession>, JoinRejection> {
        match self.registry.read().slots.get(&member) {
            Some(Slot::Committed(session)) => Ok(Arc::clone(session)),
            _ => Err(JoinRejection::Authentication),
        }
    }

    fn only_worker_session(&self) -> Result<Arc<PeerSession>, JoinRejection> {
        let registry = self.registry.read();
        match registry.slots.values().next() {
            Some(Slot::Committed(session)) => Ok(Arc::clone(session)),
            _ => Err(JoinRejection::Authentication),
        }
    }
}

/// Verified sender and undecoded raw bytes; body identity never supplies authority.
pub struct AdmittedPayload {
    /// The planned worker owning this peer's committed session.
    pub member: MemberId,
    /// Controller-owned committed route for reverse messages.
    pub peer: PeerInfo,
    /// Stable admitted session identity; not the process admission generation.
    pub session_id: [u8; 16],
    /// Exact controller-owned admission, including fresh admissions on the same route.
    pub(crate) incarnation: AdmittedIncarnation,
    /// Raw bytes in token mode, authenticated raw bytes in MAC mode.
    pub payload: Bytes,
}

/// Opaque admission-lifetime identity. The stable session id and even the
/// transport peer can be reused by a fresh admission; neither is its generation.
#[derive(Clone)]
pub(crate) struct AdmittedIncarnation(Arc<PeerSession>);

impl AdmittedIncarnation {
    pub(crate) fn member(&self) -> MemberId {
        self.0.member
    }

    pub(crate) fn same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    pub(crate) fn peer(&self) -> &PeerInfo {
        &self.0.peer
    }

    /// Reuse the immutable admitted-reply digest, whose production payload binds
    /// the exact request digest and issued incarnation. Route/session identity
    /// alone cannot distinguish fresh admissions on an unchanged transport peer.
    pub(crate) fn artifact_generation_identity(&self) -> Result<[u8; 32], JoinRejection> {
        self.0
            .join_reply
            .get()
            .map(|(digest, _)| *digest)
            .ok_or(JoinRejection::Authentication)
    }

    pub(crate) async fn cancelled(&self) {
        let mut retired = self.0.retired.subscribe();
        while !*retired.borrow_and_update() {
            if retired.changed().await.is_err() {
                return;
            }
        }
    }
}

/// A predecessor session fenced by an authenticated replacement.
///
/// The eviction is already published when this handle exists: the predecessor's
/// instance is out of the admitted registry and never returns to it. The handle
/// retains only the evicted incarnation's route and channels so the controller
/// can deliver a terminal signal on the lanes the displaced process still
/// trusts; it confers no admission authority.
pub struct FencedPeer {
    session: Arc<PeerSession>,
}

impl FencedPeer {
    /// The evicted incarnation's committed route.
    pub fn peer(&self) -> &PeerInfo {
        &self.session.peer
    }
}

/// Route/MAC reservation rolled back if the caller's admission transaction fails.
pub struct PreparedPeerAdmission {
    guard: Arc<AdmittedSessionGuard>,
    session: Arc<PeerSession>,
    is_committed: bool,
}

impl PreparedPeerAdmission {
    /// Encode the one immutable admission reply for caching before membership
    /// commit. JoinReply owns exactly this one payload; exact retries resend the
    /// cached bytes rather than allocating another sequence or channel set.
    pub async fn encode_join_reply(&mut self, payload: Bytes) -> Result<Bytes, JoinRejection> {
        if self.guard.side != SessionSide::Controller
            || payload.len() > MacPurpose::JoinReply.max_payload_bytes()
        {
            return Err(JoinRejection::Limit);
        }
        let digest = *blake3::hash(&payload).as_bytes();
        if let Some((expected, bytes)) = self.session.join_reply.get() {
            if expected != &digest {
                return Err(JoinRejection::ConflictingClaim);
            }
            return Ok(bytes.clone());
        }
        let bytes = self
            .guard
            .submit(
                Arc::clone(&self.session),
                MacPurpose::JoinReply,
                payload,
                |_, bytes| async move { bytes },
            )
            .await?;
        self.session
            .join_reply
            .set((digest, bytes.clone()))
            .map_err(|_| JoinRejection::ConflictingClaim)?;
        Ok(bytes)
    }

    /// Decode the initial reply before publishing the worker's session. Token
    /// mode is raw: the caller MUST check the independently frozen metadata
    /// baseline and partition digest, and use only its privately delivered TLS pin.
    pub fn open_join_reply(&self, payload: Bytes) -> Result<Bytes, JoinRejection> {
        if self.guard.side != SessionSide::Worker
            || payload.len()
                > MacPurpose::JoinReply.max_payload_bytes() + self.guard.framing_overhead()
        {
            return Err(JoinRejection::Limit);
        }
        match &self.session.mac {
            None => Ok(payload),
            Some(streams) => {
                let receiver = streams.receivers[MacPurpose::JoinReply.index()]
                    .as_ref()
                    .ok_or(JoinRejection::Authentication)?;
                Ok(Bytes::from(
                    receiver.lock().open(MacFrame::decode(&payload)?)?,
                ))
            }
        }
    }

    /// Bind the exact credit resource grant before commit. The caller must have
    /// validated it against the member's admitted peer plan; a committed grant
    /// is immutable, exactly like the session it rides on. A second bind is a
    /// contract violation and is rejected rather than silently dropped.
    pub fn with_grant(
        self,
        flow: crate::distributed::credit::protocol::flow::NegotiatedFlow,
    ) -> Result<Self, JoinRejection> {
        // The session is exclusively owned until commit, so this set cannot
        // race — but it must not silently accept a double bind.
        self.session
            .flow
            .set(flow)
            .map_err(|_| JoinRejection::ConflictingClaim)?;
        Ok(self)
    }

    /// Bind the authenticated controller-command resume base before commit.
    /// Initial admissions bind zero; only a successor can carry a nonzero base.
    pub(crate) fn with_credit_ingress_base(self, base: u64) -> Result<Self, JoinRejection> {
        self.session
            .credit_ingress_base
            .set(base)
            .map_err(|_| JoinRejection::ConflictingClaim)?;
        Ok(self)
    }

    /// Bind the actual resume base through the integration admission fixture.
    #[cfg(feature = "test-util")]
    #[doc(hidden)]
    pub fn with_credit_ingress_base_for_probe(self, base: u64) -> Result<Self, JoinRejection> {
        self.with_credit_ingress_base(base)
    }

    /// Publish only after all fallible reservations and ledger commit succeeded.
    pub fn commit(mut self) {
        let mut registry = self.guard.registry.write();
        registry
            .by_instance
            .insert(self.session.peer.instance_id(), Arc::clone(&self.session));
        // prepare owns this exact slot until commit/drop; no public replacement API exists.
        registry.slots.insert(
            self.session.member,
            Slot::Committed(Arc::clone(&self.session)),
        );
        self.is_committed = true;
    }
}

impl Drop for PreparedPeerAdmission {
    fn drop(&mut self) {
        if self.is_committed {
            return;
        }
        let mut registry = self.guard.registry.write();
        if let Some(slot) = registry.slots.get_mut(&self.session.member)
            && matches!(slot, Slot::Preparing { session_id, instance }
                if *session_id == self.session.session_id && *instance == self.session.peer.instance_id())
        {
            *slot = Slot::Vacant;
        }
    }
}

/// Registration handlers use connection provenance, never headers/body claims.
pub fn attributed_peer(ctx: &Context) -> Result<PeerInfo, JoinRejection> {
    let instance = ctx
        .sender_identity()
        .instance_id()
        .ok_or(JoinRejection::Authentication)?;
    let peer = ctx
        .sender_peer_info()
        .ok_or(JoinRejection::Authentication)?;
    if peer.instance_id() != instance {
        return Err(JoinRejection::Authentication);
    }
    Ok(peer)
}

/// Bind the role-ordered verbatim hello records and optional artifact capability.
pub fn registration_binding(
    worker: &PeerInfo,
    controller: &PeerInfo,
    artifact_digest: Option<[u8; 32]>,
) -> Result<RegistrationBinding, JoinRejection> {
    RegistrationBinding::new(
        worker.instance_id().as_bytes(),
        worker.worker_address().as_bytes(),
        controller.instance_id().as_bytes(),
        controller.worker_address().as_bytes(),
        artifact_digest,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn peer() -> PeerInfo {
        PeerInfo::new(
            InstanceId::new_v4(),
            velo::WorkerAddress::from_encoded(vec![0x80]),
        )
    }

    #[test]
    fn interruption_evidence_is_incarnation_bound_and_cannot_mint_acceptance() {
        let member = MemberId::WorkerGroup(0);
        let guard = AdmittedSessionGuard::controller(TrustMode::Token, 1).unwrap();
        guard
            .prepare(member, [1; 16], peer(), None)
            .unwrap()
            .commit();
        let original = AdmittedIncarnation(guard.session(member).unwrap());
        assert!(
            guard
                .record_process_verdict(&original, 1, true, || ())
                .is_err()
        );
        assert!(guard.unresolved_interruptions().is_empty());
        guard
            .record_process_verdict(&original, 143, true, || ())
            .unwrap();
        assert_eq!(guard.unresolved_interruptions(), BTreeMap::from([(0, 143)]));
        assert!(
            guard
                .record_process_verdict(&original, 0, false, || ())
                .is_err()
        );
        assert!(
            guard
                .with_terminal_candidate(&original, |certified| {
                    assert!(!certified);
                    Ok((
                        (),
                        Some(AcceptedTerminalSeal {
                            id: [3; 32],
                            _artifact: None,
                        }),
                    ))
                })
                .is_err()
        );
        guard
            .prepare_replacement_for_test(member, [1; 16], peer(), None)
            .unwrap()
            .0
            .commit();
        assert!(
            guard
                .record_process_verdict(&original, 143, true, || panic!("stale verdict mutation"))
                .is_err()
        );
        assert_eq!(
            guard.unresolved_interruptions(),
            BTreeMap::from([(0, 143)]),
            "admission alone cannot erase interrupted predecessor evidence"
        );
    }

    #[test]
    fn final_only_metadata_uses_the_seal_owner_not_the_first_replacement() {
        use crate::distributed::join::{
            BuildIdentity, CompatibilityDescriptor, JOIN_VERSION, JoinRequest,
            RUN_PROTOCOL_VERSION, binding::RegistrationBinding,
        };

        let member = MemberId::WorkerGroup(0);
        let guard = AdmittedSessionGuard::controller(TrustMode::Token, 1).unwrap();
        guard
            .prepare(member, [1; 16], peer(), None)
            .unwrap()
            .commit();
        let interrupted = AdmittedIncarnation(guard.session(member).unwrap());
        guard
            .record_process_verdict(&interrupted, 143, true, || ())
            .unwrap();
        guard
            .prepare_replacement_for_test(member, [1; 16], peer(), None)
            .unwrap()
            .0
            .commit();
        let sealed = AdmittedIncarnation(guard.session(member).unwrap());
        // Seal authorization is covered separately; this metadata control pins
        // the already-accepted B state whose provenance C must inherit.
        guard.registry.write().accepted.insert(
            member,
            (
                sealed,
                AcceptedTerminalSeal {
                    id: [5; 32],
                    _artifact: None,
                },
            ),
        );

        let successor = peer();
        let request = JoinRequest {
            run_id: [7; 16],
            member,
            session_id: [1; 16],
            client_nonce: [9; 32],
            incarnation: 3,
            trust: TrustMode::Token,
            registration_binding: RegistrationBinding::new(
                &[1; 16],
                b"worker",
                &[2; 16],
                b"controller",
                None,
            )
            .unwrap(),
            compatibility: CompatibilityDescriptor {
                join_version: JOIN_VERSION,
                run_protocol_version: RUN_PROTOCOL_VERSION,
                build: BuildIdentity {
                    source_tree: [1; 32],
                    lockfile: [2; 32],
                    features: [3; 32],
                },
                capabilities: 1,
                config_digest: [4; 32],
                credit_flow: false,
            },
        };
        guard.registry.write().recovery_permits.insert(
            member,
            RecoveryPermit {
                request,
                peer: successor.instance_id(),
                seal: [5; 32],
                wire: Bytes::new(),
                receipt: Some(Bytes::from_static(b"committed-redemption")),
            },
        );

        assert!(guard.finalization_only_redeemed(0));
        let metadata = guard.recovery_metadata();
        let recovered = &metadata["worker_groups"][0];
        assert_eq!(recovered["mode"], "finalization_only");
        assert!(recovered["predecessor_native_exit_code"].is_null());
        assert_eq!(recovered["predecessor_writer_closed"], false);
        assert_eq!(
            recovered["predecessor_private_export_completion"],
            "unknown"
        );
        assert_eq!(recovered["source_scratch_retained"], true);
    }

    #[test]
    fn fresh_claimant_replaces_only_an_unredeemed_finalization_permit() {
        use crate::distributed::join::{
            BuildIdentity, CompatibilityDescriptor, JOIN_VERSION, JoinAuthority, JoinRequest,
            RUN_PROTOCOL_VERSION,
            binding::RegistrationBinding,
            ledger::{AdmissionAttempt, AdmissionLedger},
        };
        use aiperf_core::protocol::controller::join::RunToken;

        fn request(incarnation: u64) -> JoinRequest {
            JoinRequest {
                run_id: [7; 16],
                member: MemberId::WorkerGroup(0),
                session_id: [8; 16],
                client_nonce: [incarnation as u8; 32],
                incarnation,
                trust: TrustMode::Token,
                registration_binding: RegistrationBinding::new(
                    &[1; 16],
                    b"worker",
                    &[2; 16],
                    b"controller",
                    None,
                )
                .unwrap(),
                compatibility: CompatibilityDescriptor {
                    join_version: JOIN_VERSION,
                    run_protocol_version: RUN_PROTOCOL_VERSION,
                    build: BuildIdentity {
                        source_tree: [1; 32],
                        lockfile: [2; 32],
                        features: [3; 32],
                    },
                    capabilities: 1,
                    config_digest: [4; 32],
                    credit_flow: false,
                },
            }
        }

        let member = MemberId::WorkerGroup(0);
        let token = RunToken::parse("00112233445566778899aabbccddeeff").unwrap();
        let authority = JoinAuthority::new(
            [7; 16],
            TrustMode::Token,
            token.clone(),
            request(1).compatibility,
        )
        .unwrap();
        let ledger = AdmissionLedger::new(authority.clone(), 1).unwrap();
        let AdmissionAttempt::Preparing(initial) = ledger
            .begin(authority.authenticate_token(request(1), &token).unwrap())
            .unwrap()
        else {
            panic!("initial admission prepares");
        };
        initial.commit().unwrap();
        let negotiate = |incarnation| {
            let mut negotiation = request(incarnation);
            negotiation.incarnation = 0;
            let AdmissionAttempt::IncarnationRequired(next) = ledger
                .begin(authority.authenticate_token(negotiation, &token).unwrap())
                .unwrap()
            else {
                panic!("incarnation negotiation requires a new sequence");
            };
            assert_eq!(next, incarnation);
        };

        let guard = AdmittedSessionGuard::controller(TrustMode::Token, 1).unwrap();
        let original_peer = peer();
        guard
            .prepare(member, [8; 16], original_peer, None)
            .unwrap()
            .commit();
        let accepted = AdmittedIncarnation(guard.session(member).unwrap());
        guard.registry.write().accepted.insert(
            member,
            (
                accepted,
                AcceptedTerminalSeal {
                    id: [5; 32],
                    _artifact: None,
                },
            ),
        );

        let departed_peer = peer();
        negotiate(2);
        let GuardedAdmission::FinalizationOnly(departed_permit) = guard
            .begin_admission(
                &ledger,
                &authority,
                authority.authenticate_token(request(2), &token).unwrap(),
                departed_peer.clone(),
                None,
            )
            .unwrap()
        else {
            panic!("accepted population grants only finalization");
        };
        let successor_peer = peer();
        negotiate(3);
        let GuardedAdmission::FinalizationOnly(successor_permit) = guard
            .begin_admission(
                &ledger,
                &authority,
                authority.authenticate_token(request(3), &token).unwrap(),
                successor_peer.clone(),
                None,
            )
            .unwrap()
        else {
            panic!("fresh claimant inherits the pending lifecycle obligation");
        };
        assert_ne!(departed_permit, successor_permit);
        assert!(
            guard
                .begin_admission(
                    &ledger,
                    &authority,
                    authority.authenticate_token(request(2), &token).unwrap(),
                    departed_peer.clone(),
                    None,
                )
                .is_err(),
            "a delayed older claimant cannot displace the newer pending permit"
        );
        negotiate(4);
        assert!(
            guard
                .begin_admission(
                    &ledger,
                    &authority,
                    authority.authenticate_token(request(4), &token).unwrap(),
                    successor_peer.clone(),
                    None,
                )
                .is_err(),
            "raw token replacement cannot reuse the pending claimant's peer"
        );
        assert!(
            guard
                .redeem_finalization(
                    &authority,
                    &request(2),
                    &departed_peer,
                    &departed_permit,
                    || panic!("superseded permit must not reach quorum"),
                )
                .is_err()
        );
        let receipt = guard
            .redeem_finalization(
                &authority,
                &request(3),
                &successor_peer,
                &successor_permit,
                || Ok(()),
            )
            .unwrap();
        assert_eq!(
            receipt,
            guard
                .redeem_finalization(
                    &authority,
                    &request(3),
                    &successor_peer,
                    &successor_permit,
                    || panic!("exact redemption retry must not re-arrive"),
                )
                .unwrap()
        );
        negotiate(5);
        assert!(
            guard
                .begin_admission(
                    &ledger,
                    &authority,
                    authority.authenticate_token(request(5), &token).unwrap(),
                    peer(),
                    None,
                )
                .is_err(),
            "a redeemed obligation cannot be replaced by another claimant"
        );
    }

    #[test]
    fn prepare_replacement_fences_the_prior_incarnation_atomically() {
        let guard = AdmittedSessionGuard::controller(TrustMode::Token, 2).unwrap();
        let original = peer();
        guard
            .prepare(MemberId::WorkerGroup(0), [1; 16], original.clone(), None)
            .unwrap()
            .commit();
        assert_eq!(
            guard.peer(MemberId::WorkerGroup(0)).unwrap().instance_id(),
            original.instance_id()
        );

        // A claimant of a DIFFERENT session identity can never displace the
        // committed member.
        assert!(
            guard
                .prepare_replacement_for_test(MemberId::WorkerGroup(0), [2; 16], peer(), None)
                .is_err()
        );
        // Nor can a vacant or out-of-plan slot be "replaced".
        assert!(
            guard
                .prepare_replacement_for_test(MemberId::WorkerGroup(1), [1; 16], peer(), None)
                .is_err()
        );

        // The member's restarted incarnation (same session identity, new
        // instance) replaces the committed session: the old peer disappears
        // from attribution immediately, before the new route publishes, and
        // the caller receives the fenced predecessor's route for a terminal
        // signal.
        let restarted = peer();
        let (prepared, fenced) = guard
            .prepare_replacement_for_test(
                MemberId::WorkerGroup(0),
                [1; 16],
                restarted.clone(),
                None,
            )
            .unwrap();
        assert_eq!(fenced.peer().instance_id(), original.instance_id());
        assert!(guard.peer(MemberId::WorkerGroup(0)).is_none());
        assert!(guard.admitted_peers().is_empty());
        prepared.commit();
        assert_eq!(
            guard.peer(MemberId::WorkerGroup(0)).unwrap().instance_id(),
            restarted.instance_id()
        );
        assert_eq!(guard.admitted_peers().len(), 1);
        // A stale replacement attempt against the already-replaced session
        // identity no longer matches a committed predecessor of that identity:
        // it re-admits through the ledger first, never through this guard alone.
        assert_eq!(guard.session_id(MemberId::WorkerGroup(0)), Some([1; 16]));
    }

    #[tokio::test]
    async fn raw_token_same_peer_replacement_refuses_without_fencing_or_cache_loss() {
        let guard = AdmittedSessionGuard::controller(TrustMode::Token, 1).unwrap();
        let member = MemberId::WorkerGroup(0);
        let peer = peer();
        let mut initial = guard.prepare(member, [1; 16], peer.clone(), None).unwrap();
        let original = AdmittedIncarnation(initial.session.clone());
        let encoded = initial
            .encode_join_reply(Bytes::from_static(b"original exact admission"))
            .await
            .unwrap();
        initial.commit();
        assert!(
            guard
                .prepare_replacement_for_test(member, [1; 16], peer.clone(), None)
                .is_err()
        );
        assert_eq!(guard.peer(member), Some(peer));
        assert!(
            guard
                .with_current_incarnation(member, &original, || ())
                .is_ok()
        );
        assert!(!*original.0.retired.borrow());
        assert_eq!(guard.cached_join_reply(member, [1; 16]).unwrap(), encoded);
    }

    #[tokio::test]
    async fn artifact_generation_binding_is_cached_and_fresh_on_peer_replacement() {
        let guard = AdmittedSessionGuard::controller(TrustMode::Token, 1).unwrap();
        let member = MemberId::WorkerGroup(0);
        let peer = peer();
        let mut initial = guard.prepare(member, [1; 16], peer.clone(), None).unwrap();
        let first = AdmittedIncarnation(initial.session.clone());
        assert!(
            first.artifact_generation_identity().is_err(),
            "unbound preparation cannot supply artifact identity"
        );
        let payload = Bytes::from_static(b"admitted-request-one");
        let reply = initial.encode_join_reply(payload.clone()).await.unwrap();
        let binding = first.artifact_generation_identity().unwrap();
        assert_eq!(binding, *blake3::hash(&payload).as_bytes());
        assert_eq!(initial.encode_join_reply(payload).await.unwrap(), reply);
        assert_eq!(first.artifact_generation_identity().unwrap(), binding);
        initial.commit();
        let (mut replacement, _) = guard
            .prepare_replacement_for_test(member, [1; 16], self::peer(), None)
            .unwrap();
        replacement
            .encode_join_reply(Bytes::from_static(b"admitted-request-two"))
            .await
            .unwrap();
        let successor = AdmittedIncarnation(replacement.session.clone());
        assert_ne!(successor.artifact_generation_identity().unwrap(), binding);
        replacement.commit();
        assert!(
            guard
                .with_current_incarnation(member, &first, || ())
                .is_err()
        );
        assert_eq!(
            first.artifact_generation_identity().unwrap(),
            binding,
            "retained identity never mutates into successor identity"
        );
    }

    #[tokio::test]
    async fn artifact_incarnation_fences_preopened_work_across_peer_replacement() {
        let guard = AdmittedSessionGuard::controller(TrustMode::Token, 1).unwrap();
        let member = MemberId::WorkerGroup(0);
        let peer = peer();
        guard
            .prepare(member, [1; 16], peer.clone(), None)
            .unwrap()
            .commit();
        let original = AdmittedIncarnation(guard.session(member).unwrap());
        assert!(
            guard
                .with_current_incarnation(member, &original, || ())
                .is_ok()
        );
        let (release, released) = tokio::sync::oneshot::channel();
        let response = guard.submit_controller_admission(
            member,
            &original,
            MacPurpose::ArtifactDone,
            Bytes::from_static(b"old reply"),
            |_, bytes| async {
                released.await.unwrap();
                bytes
            },
        );
        tokio::pin!(response);
        assert!(
            futures::poll!(&mut response).is_pending(),
            "response is held across re-admission"
        );
        let (replacement, _) = guard
            .prepare_replacement_for_test(member, [1; 16], self::peer(), None)
            .unwrap();
        original.cancelled().await;
        replacement.commit();
        release.send(()).unwrap();
        assert!(
            response.await.is_err(),
            "queued predecessor response must be fenced"
        );
        let successor = AdmittedIncarnation(guard.session(member).unwrap());
        assert!(!successor.same(&original));
        assert!(
            guard
                .with_current_incarnation(member, &original, || panic!("stale action"))
                .is_err()
        );
        assert!(
            guard
                .with_current_incarnation(member, &successor, || ())
                .is_ok()
        );
    }

    #[test]
    fn dropped_replacement_vacates_the_slot_and_keeps_the_old_peer_fenced() {
        let guard = AdmittedSessionGuard::controller(TrustMode::Token, 1).unwrap();
        let original = peer();
        guard
            .prepare(MemberId::WorkerGroup(0), [1; 16], original.clone(), None)
            .unwrap()
            .commit();
        let (prepared, fenced) = guard
            .prepare_replacement_for_test(MemberId::WorkerGroup(0), [1; 16], peer(), None)
            .unwrap();
        assert_eq!(fenced.peer().instance_id(), original.instance_id());
        drop(prepared);
        // The rolled-back replacement leaves no committed route; the fenced
        // predecessor is not silently restored (its incarnation was replaced at
        // the ledger first, and the successor's retry re-prepares from vacant).
        assert!(guard.peer(MemberId::WorkerGroup(0)).is_none());
        assert!(guard.admitted_peers().is_empty());
        let prepared = guard
            .prepare(MemberId::WorkerGroup(0), [1; 16], peer(), None)
            .unwrap();
        prepared.commit();
        assert_eq!(guard.admitted_peers().len(), 1);
    }

    #[test]
    fn only_committed_planned_routes_are_visible_and_drop_rolls_back() {
        let guard = AdmittedSessionGuard::controller(TrustMode::Token, 2).unwrap();
        let worker = peer();
        let prepared = guard
            .prepare(MemberId::WorkerGroup(0), [1; 16], worker.clone(), None)
            .unwrap();
        assert!(guard.peer(MemberId::WorkerGroup(0)).is_none());
        assert!(guard.admitted_peers().is_empty());
        assert!(
            guard
                .prepare(MemberId::WorkerGroup(1), [2; 16], worker.clone(), None)
                .is_err()
        );
        drop(prepared);
        let prepared = guard
            .prepare(MemberId::WorkerGroup(0), [1; 16], worker.clone(), None)
            .unwrap();
        assert!(
            prepared.session.mac.is_none(),
            "default token sessions allocate no MAC stream table"
        );
        prepared.commit();
        assert_eq!(guard.planned_member_count(), 2);
        assert_eq!(guard.admitted_peers().len(), 1);
        assert_eq!(
            guard.peer(MemberId::WorkerGroup(0)).unwrap().instance_id(),
            worker.instance_id()
        );
        assert!(
            guard
                .prepare(MemberId::WorkerGroup(0), [3; 16], peer(), None)
                .is_err()
        );
        assert!(
            guard
                .prepare(MemberId::WorkerGroup(2), [3; 16], peer(), None)
                .is_err()
        );
    }

    /// The fence signal rides the displaced incarnation's own committed session:
    /// a terminal push framed through the evicted controller-side session opens
    /// on the displaced worker's admitted receiver, so a displaced-but-alive
    /// process provably receives it (MAC mode; token mode sends raw bytes).
    #[tokio::test]
    async fn a_fenced_push_opens_on_the_displaced_incarnations_own_session() {
        use crate::distributed::join::{
            BuildIdentity, CompatibilityDescriptor, JOIN_VERSION, JoinAuthority, JoinRequest,
            RUN_PROTOCOL_VERSION,
        };
        use aiperf_core::protocol::controller::join::RunToken;
        let token = RunToken::generate().unwrap();
        let descriptor = || CompatibilityDescriptor {
            join_version: JOIN_VERSION,
            run_protocol_version: RUN_PROTOCOL_VERSION,
            credit_flow: false,
            build: BuildIdentity {
                source_tree: [1; 32],
                lockfile: [2; 32],
                features: [3; 32],
            },
            capabilities: 1,
            config_digest: [4; 32],
        };
        let controller_peer = peer();
        let authority =
            JoinAuthority::new([1; 16], TrustMode::Mac, token.clone(), descriptor()).unwrap();
        // Both incarnations present the SAME derived session identity; the
        // successor's fresh client nonce freshens its MAC keys.
        let exchange = |worker: &PeerInfo| {
            let mut request = JoinRequest::new(
                [1; 16],
                MemberId::WorkerGroup(0),
                TrustMode::Mac,
                descriptor(),
                registration_binding(worker, &controller_peer, None).unwrap(),
            )
            .unwrap();
            request.session_id = [7; 16];
            let challenge = authority.mac_challenge(&request).unwrap();
            let (proof, worker_keys) = challenge.respond(&token, &request).unwrap();
            let (_, controller_keys) = authority
                .authenticate_mac(request, &challenge, &proof)
                .unwrap();
            (worker_keys, controller_keys)
        };
        let first_worker = peer();
        let (worker_keys, controller_keys) = exchange(&first_worker);
        let controller = AdmittedSessionGuard::controller(TrustMode::Mac, 1).unwrap();
        controller
            .prepare(
                MemberId::WorkerGroup(0),
                [7; 16],
                first_worker.clone(),
                Some(controller_keys),
            )
            .unwrap()
            .commit();
        let worker = AdmittedSessionGuard::worker(TrustMode::Mac, 0).unwrap();
        worker
            .prepare(
                MemberId::WorkerGroup(0),
                [7; 16],
                controller_peer.clone(),
                Some(worker_keys),
            )
            .unwrap()
            .commit();
        // The successor's re-admission fences the first incarnation.
        let second_worker = peer();
        let (_, successor_keys) = exchange(&second_worker);
        let (prepared, fenced) = controller
            .prepare_replacement_for_test(
                MemberId::WorkerGroup(0),
                [7; 16],
                second_worker.clone(),
                Some(successor_keys),
            )
            .unwrap();
        assert_eq!(fenced.peer().instance_id(), first_worker.instance_id());
        // The terminal fence frame is addressed to the evicted instance and
        // opens on the displaced worker's original admitted session.
        let framed = controller
            .submit_fenced(
                &fenced,
                MacPurpose::PhaserPush,
                Bytes::from_static(b"terminal"),
                |route, wire| {
                    assert_eq!(route.instance_id(), first_worker.instance_id());
                    async move { wire }
                },
            )
            .await
            .unwrap();
        let opened = worker
            .open_controller_response(MacPurpose::PhaserPush, &controller_peer, framed)
            .unwrap();
        assert_eq!(&opened[..], b"terminal");
        // The successor's committed session is unaffected.
        prepared.commit();
        assert_eq!(
            controller
                .peer(MemberId::WorkerGroup(0))
                .unwrap()
                .instance_id(),
            second_worker.instance_id()
        );
    }

    #[tokio::test]
    async fn cancelled_submission_returns_advanced_sender_and_other_purposes_progress() {
        use crate::distributed::join::{
            BuildIdentity, CompatibilityDescriptor, JOIN_VERSION, JoinAuthority, JoinRequest,
            RUN_PROTOCOL_VERSION,
        };
        use aiperf_core::protocol::controller::join::RunToken;
        let token = RunToken::generate().unwrap();
        let descriptor = CompatibilityDescriptor {
            join_version: JOIN_VERSION,
            run_protocol_version: RUN_PROTOCOL_VERSION,
            credit_flow: false,
            build: BuildIdentity {
                source_tree: [1; 32],
                lockfile: [2; 32],
                features: [3; 32],
            },
            capabilities: 1,
            config_digest: [4; 32],
        };
        let controller = peer();
        let local = peer();
        let request = JoinRequest::new(
            [1; 16],
            MemberId::WorkerGroup(0),
            TrustMode::Mac,
            descriptor.clone(),
            registration_binding(&local, &controller, None).unwrap(),
        )
        .unwrap();
        let authority =
            JoinAuthority::new([1; 16], TrustMode::Mac, token.clone(), descriptor).unwrap();
        let challenge = authority.mac_challenge(&request).unwrap();
        let (_, keys) = challenge.respond(&token, &request).unwrap();
        let guard = AdmittedSessionGuard::worker(TrustMode::Mac, 0).unwrap();
        guard
            .prepare(request.member, request.session_id, controller, Some(keys))
            .unwrap()
            .commit();
        let (started, received) = tokio::sync::oneshot::channel();
        let mut first = Box::pin(guard.submit_worker(
            MacPurpose::CreditEvent,
            Bytes::from_static(b"first"),
            |_, wire| async move {
                started
                    .send(MacFrame::decode(&wire).unwrap().sequence())
                    .unwrap();
                std::future::pending::<()>().await;
            },
        ));
        tokio::select! {
            result = &mut first => panic!("send unexpectedly finished: {result:?}"),
            sequence = received => assert_eq!(sequence.unwrap(), 1),
        }
        let other = guard
            .submit_worker(
                MacPurpose::Heartbeat,
                Bytes::from_static(b"independent"),
                |_, wire| async move { wire },
            )
            .await
            .unwrap();
        assert_eq!(MacFrame::decode(&other).unwrap().sequence(), 1);
        let session = guard.only_worker_session().unwrap();
        assert!(
            session.mac.as_ref().unwrap().senders[MacPurpose::CreditEvent.index()]
                .as_ref()
                .unwrap()
                .sender
                .try_lock()
                .unwrap()
                .is_none(),
            "custody must not hold a mutex while the send is pending"
        );
        drop(first);
        let next = guard
            .submit_worker(
                MacPurpose::CreditEvent,
                Bytes::from_static(b"second"),
                |_, wire| async move { wire },
            )
            .await
            .unwrap();
        assert_eq!(
            MacFrame::decode(&next).unwrap().sequence(),
            2,
            "cancellation cannot rewind a possibly submitted sequence"
        );
    }

    #[tokio::test]
    async fn token_submission_is_raw_and_join_retries_reuse_committed_bytes() {
        let worker = AdmittedSessionGuard::worker(TrustMode::Token, 7).unwrap();
        assert_eq!(worker.worker_group_id(), Some(7));
        worker
            .prepare(MemberId::WorkerGroup(7), [1; 16], peer(), None)
            .unwrap()
            .commit();
        let raw = Bytes::from_static(b"binary-credit-payload");
        let sent = worker
            .submit_worker(
                MacPurpose::CreditEvent,
                raw.clone(),
                |_, bytes| async move { bytes },
            )
            .await
            .unwrap();
        assert_eq!(sent, raw);
        assert_eq!(worker.framing_overhead(), 0);
        assert!(
            worker
                .submit_worker(
                    MacPurpose::CreditCommand,
                    raw,
                    |_, bytes| async move { bytes }
                )
                .await
                .is_err()
        );

        let controller = AdmittedSessionGuard::controller(TrustMode::Token, 1).unwrap();
        let mut prepared = controller
            .prepare(MemberId::WorkerGroup(0), [9; 16], peer(), None)
            .unwrap();
        let body = Bytes::from_static(b"bounded-secret-free-join-reply");
        let first = prepared.encode_join_reply(body.clone()).await.unwrap();
        assert_eq!(prepared.encode_join_reply(body).await.unwrap(), first);
        assert!(
            prepared
                .encode_join_reply(Bytes::from_static(b"changed"))
                .await
                .is_err()
        );
        prepared.commit();
        assert_eq!(
            controller
                .cached_join_reply(MemberId::WorkerGroup(0), [9; 16])
                .unwrap(),
            first
        );
        assert!(
            controller
                .cached_join_reply(MemberId::WorkerGroup(0), [8; 16])
                .is_err()
        );
    }

    #[test]
    fn a_grant_binds_exactly_once_before_commit() {
        let controller = AdmittedSessionGuard::controller(TrustMode::Token, 1).unwrap();
        let prepared = controller
            .prepare(MemberId::WorkerGroup(0), [9; 16], peer(), None)
            .unwrap();
        let plan = crate::distributed::credit::protocol::flow::CreditPeerPlan {
            slot_policy: crate::distributed::credit::protocol::flow::SlotPolicy::FixedResolved(
                std::num::NonZeroU32::new(1).unwrap(),
            ),
            phase_count: 1,
            retention: vec![
                crate::distributed::credit::protocol::flow::AuthoredRetention::Unbounded,
            ],
        };
        let grant =
            crate::distributed::credit::protocol::flow::NegotiatedFlow::base_grant(&plan, 4096)
                .unwrap();
        let bound = prepared.with_grant(grant.clone()).expect("first bind");
        // A second bind is a contract violation, rejected rather than dropped.
        assert!(bound.with_grant(grant).is_err());
    }
}
