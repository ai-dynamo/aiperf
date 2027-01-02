// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded production admission replies with raw secret-free partition bytes.

use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use serde::{Deserialize, Serialize};
use velo::{Context, Handler, PeerInfo, Velo};

use crate::distributed::admitted_session::{
    AdmittedSessionGuard, GuardedAdmission, PreparedPeerAdmission, attributed_peer,
    registration_binding,
};
use crate::distributed::artifact_shipping::ArtifactChannelRegistrar;
use crate::distributed::join::ledger::{AdmissionLedger, JoinReply};
use crate::distributed::join::mac::{MAX_JOIN_REPLY_PAYLOAD_BYTES, MacChallenge, MacProof};
use crate::distributed::join::metadata::{BootstrapClient, BootstrapError, BootstrapHello};
use crate::distributed::join::refusal::AdmissionRefusal;
use crate::distributed::join::{
    BuildIdentity, CompatibilityDescriptor, JoinAuthority, JoinRequest, MAX_JOIN_BYTES, MemberId,
};
use crate::distributed::transport::ArtifactChannelServerConfig;
use crate::distributed::transport::connect::{
    ConnectedController, RegistrationDeadline, await_handler_until,
};
use aiperf_core::protocol::controller::PrivateBootstrapMaterial;
use aiperf_core::protocol::controller::join::projection::{
    MAX_PLAN_BYTES, MAX_RUN_BYTES, SecretFreeRun,
};
use aiperf_core::protocol::controller::join::{JoinRejection, RunToken, TrustMode};

/// Closed join capability bit eight: binary credit v12 includes an
/// execution phase and profiling discriminator on each credit.
/// This does not advertise enforced flow windows, inline dispatch or leasing.
/// Equality at admission refuses every prior codec before execution begins.
pub(crate) const JOIN_CAPABILITY_CREDIT_V12: u64 = 1 << 8;

/// Both executable roles derive their own mask from their actual compiled codec.
/// An older build must not advertise v12 based on a controller-offered mask.
pub(crate) fn local_join_capabilities() -> Result<u64, JoinRejection> {
    if crate::distributed::credit::protocol::CREDIT_PROTOCOL_VERSION != 12 {
        return Err(JoinRejection::CapabilityMismatch);
    }
    Ok(JOIN_CAPABILITY_CREDIT_V12)
}

const MAGIC: &[u8; 8] = b"AIPRFJR2";
/// Magic + the header/partition/plan section length prefixes.
const PREFIX_BYTES: usize = 8 + 4 + 4 + 4;
const MAX_HEADER_BYTES: usize = MAX_JOIN_BYTES - PREFIX_BYTES;

/// Controller-selected dataset acquisition for this admitted worker. This is
/// secret-free control metadata: a direct-read path is always a controller-local
/// materialized path, never an authored URL or credential.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case", deny_unknown_fields)]
pub(crate) enum ControllerDatasetDelivery {
    /// No controller-materialized remote source exists; use checked projection
    /// restoration and the ordinary authored-source preparation path.
    Authored,
    /// The controller materialized the remote source. Landed restoration is
    /// mandatory regardless of channel or local slot presence. `direct_read`
    /// selects an existing local override only when no corpus/channel route
    /// applies; `None` requires prepared corpus or an authenticated channel.
    ControllerMaterialized {
        direct_read: Option<std::path::PathBuf>,
        /// Verified file content or directory inventory digest for direct reads.
        direct_read_sha256: Option<String>,
    },
}

/// The reply's non-executable bounded control metadata. The partition's expected
/// digest comes from the frozen metadata offer, never this response's assertions.
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct RunJoinHeader {
    pub(crate) admission: JoinReply,
    pub(crate) compatibility: CompatibilityDescriptor,
    pub(crate) artifact_channel: Option<ArtifactChannelServerConfig>,
    pub(crate) dataset_delivery: ControllerDatasetDelivery,
    pub(crate) streaming_capability: Option<Vec<u8>>,
    /// The request-only recorded-corpus digest the controller planned
    /// against; the worker recomputes it and refuses any difference. `None`
    /// when the run has no request-only recorded corpus.
    pub(crate) recorded_corpus_digest:
        Option<aiperf_workloads::graph::recorded_agent::RecordedCorpusDigest>,
    /// The member's admitted resource grant, when the run is controller-owned.
    /// The full plan travels in the reply's separately-bounded plan section; the
    /// grant's `plan_digest` binds it. `None` for an autonomous run.
    pub(crate) credit_flow: Option<crate::distributed::credit::protocol::flow::NegotiatedFlow>,
    /// Next controller-command sequence at this incarnation's admission. Zero
    /// initially; a fresh successor resumes the persistent sender's exact base.
    pub(crate) credit_command_sequence: u64,
    /// The run-global per-phase ordinal bases (`phase name -> turns dispatched by
    /// prior phases`), identical for every member.
    ///
    /// The same map a same-host launcher writes into
    /// `AIPERF_WORKER_GROUP_PHASE_ORDINAL_BASES` on the child it spawns. The
    /// Kubernetes and SLURM launchers spawn nothing — the operator creates the
    /// pods and `srun` creates the ranks — so there is no child `Command` to
    /// attach that variable to, and this authenticated reply is the only carrier
    /// left. Without it a cross-host worker group reconstructs the bases from its
    /// OWN sliced phase budgets and stamps the second phase from a per-group
    /// residue share instead of the run-global total, colliding with the first
    /// phase's ordinals. Empty for a graph run, which partitions by trace and
    /// never reads a base.
    #[serde(default)]
    pub(crate) phase_ordinal_bases: std::collections::BTreeMap<String, u64>,
    /// Run-global sampler draw bases, independent of record ordinals.
    #[serde(default)]
    pub(crate) phase_draw_bases: std::collections::BTreeMap<String, u64>,
}

/// One member's admitted credit plan and its resource grant. The grant's
/// `plan_digest` binds the plan; the grant validates against it.
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct CreditFlowBinding {
    pub(crate) plan: crate::distributed::credit::protocol::flow::CreditPeerPlan,
    pub(crate) grant: crate::distributed::credit::protocol::flow::NegotiatedFlow,
}

impl CreditFlowBinding {
    /// The grant must bind and validate against the member's plan.
    pub(crate) fn validate(&self) -> Result<(), JoinRejection> {
        self.grant
            .validate(&self.plan)
            .map_err(|_| JoinRejection::Authentication)
    }
}

/// No execution secret or private launcher material can be carried by this DTO.
/// Caller validation must precede local secret restoration and static execution.
pub(crate) struct RunJoinReply {
    pub(crate) header: RunJoinHeader,
    pub(crate) partition: SecretFreeRun,
    /// The member's full admitted credit plan, present exactly when the header
    /// carries a grant. It travels in its own length-bounded section, not the
    /// bounded header, so a large phase inventory cannot exhaust the header.
    pub(crate) plan: Option<crate::distributed::credit::protocol::flow::CreditPeerPlan>,
}

/// Frame the three length-delimited reply sections (header, partition, plan),
/// checking each declared size and the total before assembly.
fn encode_frame(header: &[u8], partition: &[u8], plan: &[u8]) -> Result<Bytes, JoinRejection> {
    if header.len() > MAX_HEADER_BYTES
        || partition.len() > MAX_RUN_BYTES
        || plan.len() > MAX_PLAN_BYTES
    {
        return Err(JoinRejection::Limit);
    }
    let total = PREFIX_BYTES + header.len() + partition.len() + plan.len();
    if total > MAX_JOIN_REPLY_PAYLOAD_BYTES {
        return Err(JoinRejection::Limit);
    }
    let mut bytes = Vec::with_capacity(total);
    bytes.extend_from_slice(MAGIC);
    bytes.extend_from_slice(&(header.len() as u32).to_le_bytes());
    bytes.extend_from_slice(&(partition.len() as u32).to_le_bytes());
    bytes.extend_from_slice(&(plan.len() as u32).to_le_bytes());
    bytes.extend_from_slice(header);
    bytes.extend_from_slice(partition);
    bytes.extend_from_slice(plan);
    Ok(Bytes::from(bytes))
}

impl RunJoinReply {
    /// Prefix + named MessagePack header + raw projection JSON + the named
    /// MessagePack plan section. The partition JSON bytes are neither a numeric
    /// Vec array nor an escaped JSON string.
    #[cfg(test)]
    fn encode(&self) -> Result<Bytes, JoinRejection> {
        // The plan section is present exactly when the header carries a grant.
        if self.plan.is_some() != self.header.credit_flow.is_some() {
            return Err(JoinRejection::InvalidData);
        }
        let header =
            rmp_serde::to_vec_named(&self.header).map_err(|_| JoinRejection::InvalidData)?;
        let partition = self.partition.encode()?;
        let plan = self
            .plan
            .as_ref()
            .map(rmp_serde::to_vec_named)
            .transpose()
            .map_err(|_| JoinRejection::InvalidData)?
            .unwrap_or_default();
        encode_frame(&header, &partition, &plan)
    }

    /// Check actual and declared lengths before decoding any typed payload.
    /// Reject trailing data, unknown framing, malformed fields and secret markers.
    pub(crate) fn decode(bytes: &[u8]) -> Result<Self, JoinRejection> {
        if bytes.len() > MAX_JOIN_REPLY_PAYLOAD_BYTES {
            return Err(JoinRejection::Limit);
        }
        if bytes.len() < PREFIX_BYTES || &bytes[..8] != MAGIC {
            return Err(JoinRejection::InvalidData);
        }
        let header_len = u32::from_le_bytes(
            bytes[8..12]
                .try_into()
                .map_err(|_| JoinRejection::InvalidData)?,
        ) as usize;
        let partition_len = u32::from_le_bytes(
            bytes[12..16]
                .try_into()
                .map_err(|_| JoinRejection::InvalidData)?,
        ) as usize;
        let plan_len = u32::from_le_bytes(
            bytes[16..20]
                .try_into()
                .map_err(|_| JoinRejection::InvalidData)?,
        ) as usize;
        if header_len > MAX_HEADER_BYTES
            || partition_len > MAX_RUN_BYTES
            || plan_len > MAX_PLAN_BYTES
        {
            return Err(JoinRejection::Limit);
        }
        if PREFIX_BYTES + header_len + partition_len + plan_len != bytes.len() {
            return Err(JoinRejection::InvalidData);
        }
        let header_split = PREFIX_BYTES + header_len;
        let plan_split = header_split + partition_len;
        let mut decoder =
            rmp_serde::Deserializer::new(std::io::Cursor::new(&bytes[PREFIX_BYTES..header_split]));
        let header =
            RunJoinHeader::deserialize(&mut decoder).map_err(|_| JoinRejection::InvalidData)?;
        if decoder.position() != header_len as u64 {
            return Err(JoinRejection::InvalidData);
        }
        let partition = SecretFreeRun::decode(&bytes[header_split..plan_split])?;
        let plan = if plan_len == 0 {
            None
        } else {
            let mut decoder =
                rmp_serde::Deserializer::new(std::io::Cursor::new(&bytes[plan_split..]));
            let plan = crate::distributed::credit::protocol::flow::CreditPeerPlan::deserialize(
                &mut decoder,
            )
            .map_err(|_| JoinRejection::InvalidData)?;
            if decoder.position() != plan_len as u64 {
                return Err(JoinRejection::InvalidData);
            }
            Some(plan)
        };
        // The plan section is present exactly when the header carries a grant.
        if plan.is_some() != header.credit_flow.is_some() {
            return Err(JoinRejection::InvalidData);
        }
        Ok(Self {
            header,
            partition,
            plan,
        })
    }
}

/// Fixed startup gate; later phase gates use controller-planned ordinals above zero.
pub(crate) const START_GATE_ID: crate::distributed::phaser::GateId =
    crate::distributed::phaser::GateId(0);

const METADATA_HANDLER: &str = "aiperf.join.metadata";
const CHALLENGE_HANDLER: &str = "aiperf.join.challenge";
const ADMISSION_HANDLER: &str = "aiperf.join.admit";
const REDEMPTION_HANDLER: &str = "aiperf.join.finalization_redeem";

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct FinalizationRedemption {
    request: JoinRequest,
    artifact_digest: Option<[u8; 32]>,
    permit: Vec<u8>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct MetadataRequest {
    hello: BootstrapHello,
    artifact_digest: Option<[u8; 32]>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ChallengeRequest {
    request: JoinRequest,
    artifact_digest: Option<[u8; 32]>,
}

#[derive(Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case", deny_unknown_fields)]
enum AdmissionCredential {
    Token { token: RunToken },
    Mac { proof: MacProof },
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct AdmissionRequest {
    request: JoinRequest,
    artifact_digest: Option<[u8; 32]>,
    credential: AdmissionCredential,
}

fn encode_control<T: Serialize>(value: &T) -> Result<Bytes, JoinRejection> {
    let bytes = serde_json::to_vec(value).map_err(|_| JoinRejection::InvalidData)?;
    if bytes.len() > MAX_JOIN_BYTES {
        return Err(JoinRejection::Limit);
    }
    Ok(Bytes::from(bytes))
}

fn decode_control<T: serde::de::DeserializeOwned>(bytes: &[u8]) -> Result<T, JoinRejection> {
    if bytes.len() > MAX_JOIN_BYTES {
        return Err(JoinRejection::Limit);
    }
    serde_json::from_slice(bytes).map_err(|_| JoinRejection::InvalidData)
}

/// Worker groups whose committed incarnation admission has fenced out and
/// replaced, waiting for the credit issuer to fail the displaced
/// incarnation's held credits.
///
/// Detection lives only here: admission is the one layer that can tell a
/// restarted incarnation (same derived session identity, fresh request
/// bytes) apart from a duplicate announcement, because the credit lane's
/// routing identity is deliberately stable across incarnations. Settlement
/// lives only at the credit issuer, the owner of the in-flight ledger. This
/// set is the handoff between them: [`Self::publish`] is infallible and
/// idempotent (set semantics collapse repeat kills of one group while
/// undrained), and the issuer drains it on its own event lane, so no lock is
/// held across an await and the drain order is deterministic (ascending
/// worker group id). See
/// `distributed::credit::issuer::ControllerCreditIssuer::settle_replaced_incarnations`.
#[derive(Clone, Debug, Default)]
pub(crate) struct ReplacedIncarnations {
    pending: Arc<std::sync::Mutex<std::collections::BTreeSet<u32>>>,
}

impl ReplacedIncarnations {
    /// Record that `worker_group_id`'s committed incarnation was fenced out by
    /// a re-admitted successor. Published at fencing time, not at commit: the
    /// fence is permanent even when the replacing admission rolls back, so the
    /// displaced incarnation's held credits are uncompletable from this
    /// instant either way.
    pub(crate) fn publish(&self, worker_group_id: u32) {
        // Poison recovery: the set stays coherent under a panicking writer,
        // and admission must not fail over a notification.
        self.pending
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(worker_group_id);
    }

    /// Take every published replacement, clearing the set, in ascending
    /// worker group id order (BTreeSet iteration order).
    pub(crate) fn drain(&self) -> Vec<u32> {
        std::mem::take(
            &mut *self
                .pending
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner()),
        )
        .into_iter()
        .collect()
    }
}

/// Prepared non-executable reply inputs. No admission-time planning or source I/O.
pub(crate) struct AdmissionResources {
    pub(crate) phaser: crate::distributed::phaser::Phaser,
    pub(crate) registrar: Option<ArtifactChannelRegistrar>,
    pub(crate) dataset_delivery: ControllerDatasetDelivery,
    pub(crate) streaming_capability: Option<Vec<u8>>,
    pub(crate) recorded_corpus_digest:
        Option<aiperf_workloads::graph::recorded_agent::RecordedCorpusDigest>,
    /// Per-member credit flow bindings (indexed by worker group), when the run
    /// is controller-owned. Each member's reply carries its own.
    pub(crate) credit_flows: Option<Box<[CreditFlowBinding]>>,
    pub(crate) registered: Arc<tokio::sync::Notify>,
    /// Replacement notifications for the credit issuer; see
    /// [`ReplacedIncarnations`]. Autonomous runs share the default (never
    /// published, never drained) instance.
    pub(crate) replaced_incarnations: ReplacedIncarnations,
    /// The run-global per-phase ordinal bases every member's reply carries; see
    /// [`RunJoinHeader::phase_ordinal_bases`]. Computed once from the authored
    /// run, before any phase budget is sliced for a worker group.
    pub(crate) phase_ordinal_bases: std::collections::BTreeMap<String, u64>,
    /// Run-global sampler draw bases, shared by every admitted member.
    pub(crate) phase_draw_bases: std::collections::BTreeMap<String, u64>,
}

/// Frozen production admission over the same host as every application handler.
/// Metadata retains no client state; only final admission can reserve resources.
pub(crate) struct ControllerAdmission {
    authority: JoinAuthority,
    ledger: AdmissionLedger,
    descriptor: CompatibilityDescriptor,
    partitions: Box<[(SecretFreeRun, [u8; 32])]>,
    /// Each member's exact encoded partition, preflighted at prepare and spliced
    /// into its reply — never a second, potentially different serialization.
    partition_bytes: Box<[Bytes]>,
    /// Each member's exact encoded plan section (empty when the run carries no
    /// grant), preflighted at prepare and spliced into its reply.
    plan_bytes: Box<[Bytes]>,
    guard: Arc<AdmittedSessionGuard>,
    resources: AdmissionResources,
}

impl ControllerAdmission {
    /// The caller freezes the global run after normalization/seed resolution and
    /// before slicing. Both the descriptor and every partition are ready before
    /// any metadata handler becomes visible.
    pub(crate) fn prepare(
        material: &PrivateBootstrapMaterial,
        global: &SecretFreeRun,
        partitions: Vec<SecretFreeRun>,
        guard: Arc<AdmittedSessionGuard>,
        resources: AdmissionResources,
    ) -> Result<Arc<Self>, JoinRejection> {
        if guard.trust() != material.trust()
            || partitions.len() != guard.planned_member_count()
            || guard.worker_group_id().is_some()
        {
            return Err(JoinRejection::InvalidData);
        }
        let worker_count = u32::try_from(partitions.len()).map_err(|_| JoinRejection::Limit)?;
        if resources.phaser.planned_membership() != Some(worker_count) {
            return Err(JoinRejection::InvalidData);
        }
        // Every member's binding must be present and valid up front: a short or
        // overlong map, or a grant that does not bind its plan, would otherwise
        // partially admit the plan's members. The reply carries each member's
        // own binding, so a missing or invalid one must fail the whole prepare.
        if let Some(flows) = &resources.credit_flows {
            if flows.len() != partitions.len() {
                return Err(JoinRejection::InvalidData);
            }
            for binding in flows.iter() {
                binding.validate()?;
            }
        }
        // Pre-encode and preflight EVERY member's partition and plan up front so
        // admit splices the exact checked bytes, never a second serialization —
        // and so an overlarge later partition or plan fails the whole prepare
        // before any member commits (the partition limit applies even when no run
        // carries credit grants).
        let mut partition_bytes = Vec::with_capacity(partitions.len());
        let mut plan_bytes = Vec::with_capacity(partitions.len());
        for (index, partition) in partitions.iter().enumerate() {
            let encoded = partition.encode()?;
            if encoded.len() > MAX_RUN_BYTES {
                return Err(JoinRejection::Limit);
            }
            partition_bytes.push(Bytes::from(encoded));
            let plan = match &resources.credit_flows {
                Some(flows) => rmp_serde::to_vec_named(&flows[index].plan)
                    .map_err(|_| JoinRejection::InvalidData)?,
                None => Vec::new(),
            };
            if plan.len() > MAX_PLAN_BYTES {
                return Err(JoinRejection::Limit);
            }
            plan_bytes.push(Bytes::from(plan));
        }
        // The descriptor declares the credit-flow contract only when the
        // admission actually carries the bindings — a per-run policy bound into
        // the offer's proof, not a compile capability. The worker requires the
        // grant only when this and the run's controller-owned mode both hold.
        let mut descriptor = CompatibilityDescriptor::for_run(
            BuildIdentity::current()?,
            local_join_capabilities()?,
            global,
        )?;
        descriptor.credit_flow = resources.credit_flows.is_some();
        // Preflight the maximal reply header so a join never partially admits an
        // oversized one: descriptor + artifact channel + streaming/replay
        // identity + the admission reply + the largest grant must fit the bounded
        // header. MessagePack encodes u8 >= 128 as two bytes, so the probe uses
        // the largest encodings: a maximal member id and all-0xff fixed fields.
        let mut largest_grant = None;
        let mut largest_grant_bytes = 0;
        if let Some(flows) = &resources.credit_flows {
            for binding in flows.iter() {
                let bytes = rmp_serde::to_vec_named(&binding.grant)
                    .map_err(|_| JoinRejection::InvalidData)?;
                if largest_grant.is_none() || bytes.len() > largest_grant_bytes {
                    largest_grant_bytes = bytes.len();
                    largest_grant = Some(binding.grant.clone());
                }
            }
        }
        let probe = RunJoinHeader {
            admission: JoinReply {
                run_id: material.run_id(),
                member: MemberId::WorkerGroup(u32::MAX),
                session_id: [0xff; 16],
                request_digest: [0xff; 32],
                incarnation: u64::MAX,
                trust: material.trust(),
            },
            compatibility: descriptor.clone(),
            artifact_channel: resources
                .registrar
                .as_ref()
                .map(|registrar| registrar.server_config()),
            dataset_delivery: resources.dataset_delivery.clone(),
            streaming_capability: resources.streaming_capability.clone(),
            recorded_corpus_digest: resources.recorded_corpus_digest,
            credit_flow: largest_grant,
            credit_command_sequence: u64::MAX,
            // The real bases, not a worst case: a phase inventory is authored
            // data, so the probe must measure the header this run will actually
            // send or an oversized one would pass preflight and fail at admit.
            phase_ordinal_bases: resources.phase_ordinal_bases.clone(),
            phase_draw_bases: resources.phase_draw_bases.clone(),
        };
        let header_budget = rmp_serde::to_vec_named(&probe)
            .map_err(|_| JoinRejection::InvalidData)?
            .len();
        if header_budget > MAX_HEADER_BYTES {
            return Err(JoinRejection::Limit);
        }
        // The largest member's total framed reply must fit the bounded payload.
        for index in 0..partitions.len() {
            if PREFIX_BYTES + header_budget + partition_bytes[index].len() + plan_bytes[index].len()
                > MAX_JOIN_REPLY_PAYLOAD_BYTES
            {
                return Err(JoinRejection::Limit);
            }
        }
        let authority = JoinAuthority::new(
            material.run_id(),
            material.trust(),
            material.token().clone(),
            descriptor.clone(),
        )?;
        let partitions = partitions
            .into_iter()
            .map(|partition| Ok((partition.clone(), partition.global_digest()?)))
            .collect::<Result<Vec<_>, JoinRejection>>()?
            .into_boxed_slice();
        let ledger = AdmissionLedger::new(authority.clone(), worker_count)?;
        resources
            .phaser
            .open_gate_deferred(
                START_GATE_ID,
                crate::distributed::phaser::PhaseTransition::Started,
            )
            .map_err(|_| JoinRejection::InvalidData)?;
        Ok(Arc::new(Self {
            ledger,
            authority,
            descriptor,
            partitions,
            partition_bytes: partition_bytes.into_boxed_slice(),
            plan_bytes: plan_bytes.into_boxed_slice(),
            guard,
            resources,
        }))
    }

    pub(crate) fn guard(&self) -> &Arc<AdmittedSessionGuard> {
        &self.guard
    }

    pub(crate) fn phaser(&self) -> &crate::distributed::phaser::Phaser {
        &self.resources.phaser
    }

    pub(crate) fn planned_count(&self) -> u32 {
        self.partitions.len() as u32
    }

    pub(crate) async fn await_registered(&self) {
        let mut traced_checks = 0;
        loop {
            let notified = self.resources.registered.notified();
            if traced_checks < 2 {
                tracing::debug!(
                    check = traced_checks,
                    "distributed registration count read entered"
                );
            }
            let admitted = self.ledger.admitted_count();
            let planned = self.ledger.planned_count();
            if traced_checks < 2 {
                tracing::debug!(
                    check = traced_checks,
                    admitted,
                    planned,
                    "distributed registration count read completed"
                );
            }
            if admitted == planned {
                return;
            }
            if traced_checks < 2 {
                tracing::debug!(
                    check = traced_checks,
                    "distributed registration notification wait entered"
                );
                traced_checks += 1;
            }
            notified.await;
        }
    }

    fn partition(&self, member: MemberId) -> Result<&(SecretFreeRun, [u8; 32]), JoinRejection> {
        let MemberId::WorkerGroup(id) = member;
        self.partitions
            .get(id as usize)
            .ok_or(JoinRejection::UnplannedMember)
    }

    fn check_binding(
        &self,
        ctx: &Context,
        binding: &crate::distributed::join::binding::RegistrationBinding,
        digest: Option<[u8; 32]>,
    ) -> Result<PeerInfo, JoinRejection> {
        let peer = attributed_peer(ctx)?;
        let observed = registration_binding(&peer, &ctx.msg.peer_info(), digest)?;
        binding.check(observed)?;
        Ok(peer)
    }

    fn metadata(&self, ctx: &Context) -> Result<Bytes, JoinRejection> {
        let request: MetadataRequest = decode_control(&ctx.payload)?;
        self.check_binding(
            ctx,
            &request.hello.registration_binding,
            request.artifact_digest,
        )?;
        // An unplanned member still receives the foundation's authenticated
        // bounded denial, not a guessed ready digest or a reserved roster slot.
        let digest = self
            .partition(request.hello.member)
            .map(|(_, digest)| *digest)
            .unwrap_or([0; 32]);
        self.ledger
            .bootstrap_offer(&request.hello, digest)?
            .encode()
            .map(Bytes::from)
    }

    fn challenge(&self, ctx: &Context) -> Result<Bytes, JoinRejection> {
        let request: ChallengeRequest = decode_control(&ctx.payload)?;
        self.check_binding(
            ctx,
            &request.request.registration_binding,
            request.artifact_digest,
        )?;
        self.partition(request.request.member)?;
        self.authority
            .mac_challenge(&request.request)?
            .encode()
            .map(Bytes::from)
    }

    async fn admit(&self, ctx: &Context, velo: &Arc<Velo>) -> Result<Bytes, JoinRejection> {
        let submission: AdmissionRequest = decode_control(&ctx.payload)?;
        let request = submission.request;
        let peer = self.check_binding(
            ctx,
            &request.registration_binding,
            submission.artifact_digest,
        )?;
        let (verified, keys) = match submission.credential {
            AdmissionCredential::Token { token } => (
                self.authority.authenticate_token(request.clone(), &token)?,
                None,
            ),
            AdmissionCredential::Mac { proof } => {
                let challenge = self.authority.mac_challenge(&request)?;
                let (verified, keys) =
                    self.authority
                        .authenticate_mac(request.clone(), &challenge, &proof)?;
                (verified, Some(keys))
            }
        };
        let admitted = async {
            // A mandatory channel capability is an admission precondition, not
            // a fallible operation after permanent predecessor fencing. Refuse
            // omission before reserving membership or publishing replacement.
            if self.resources.registrar.is_some() && submission.artifact_digest.is_none() {
                return Err(JoinRejection::Authentication);
            }
            let (transaction, mut route, fenced) = match self.guard.begin_admission(
                &self.ledger,
                &self.authority,
                verified,
                peer,
                keys,
            )? {
                GuardedAdmission::IncarnationRequired(incarnation) => {
                    return AdmissionRefusal::issue_with_incarnation(
                        &self.authority,
                        &request,
                        JoinRejection::IncarnationRequired,
                        Some(incarnation),
                    )
                    .map(Bytes::from);
                }
                GuardedAdmission::Cached(bytes) | GuardedAdmission::FinalizationOnly(bytes) => {
                    return Ok(bytes);
                }
                GuardedAdmission::Preparing {
                    transaction,
                    route,
                    fenced,
                } => (transaction, route, fenced),
            };
            let MemberId::WorkerGroup(member_index) = request.member;
            let member_index = member_index as usize;
            if fenced.is_some() {
                // This event publishes an actual permanent fence, not a guessed
                // successor identity or a second measurement contribution.
                self.resources
                    .replaced_incarnations
                    .publish(member_index as u32);
            }
            // Splice the exact partition and plan bytes preflighted at prepare, never
            // a second serialization.
            let partition_bytes = self
                .partition_bytes
                .get(member_index)
                .ok_or(JoinRejection::UnplannedMember)?;
            let plan_bytes = self
                .plan_bytes
                .get(member_index)
                .ok_or(JoinRejection::UnplannedMember)?;
            let artifact = match (
                &self.resources.registrar,
                submission.artifact_digest,
                request.member,
            ) {
                (Some(registrar), Some(digest), MemberId::WorkerGroup(id)) => {
                    Some(if transaction.replaces_committed() {
                        registrar
                            .replace(id, digest)
                            .map_err(|_| JoinRejection::Authentication)?
                    } else {
                        registrar
                            .prepare(id, digest)
                            .map_err(|_| JoinRejection::Authentication)?
                    })
                }
                (None, None, _) => None,
                // A loopback worker may offer a bearer before it knows whether
                // this run has an artifact server. With no registrar the digest
                // is unused, so an ordinary no-channel run remains admissible.
                (None, Some(_), _) => None,
                _ => return Err(JoinRejection::Authentication),
            };
            let header = RunJoinHeader {
                admission: transaction.proposed_reply().clone(),
                compatibility: self.descriptor.clone(),
                artifact_channel: artifact.as_ref().map(|artifact| artifact.server_config()),
                dataset_delivery: self.resources.dataset_delivery.clone(),
                streaming_capability: self.resources.streaming_capability.clone(),
                recorded_corpus_digest: self.resources.recorded_corpus_digest,
                // The bounded header carries only the grant; the full plan travels in
                // the separately-bounded plan section.
                credit_flow: self
                    .resources
                    .credit_flows
                    .as_ref()
                    .and_then(|flows| flows.get(member_index))
                    .map(|binding| binding.grant.clone()),
                // Replacement fenced the predecessor above before this read. An
                // older in-flight send that advances afterward fails its old-route
                // submission and poisons reuse instead of crossing this base.
                credit_command_sequence: self
                    .guard
                    .credit_command_sequence(request.member)
                    .ok_or(JoinRejection::UnplannedMember)?,
                // Every member carries the same run-global bases: the map is
                // computed from the authored run before any per-group slicing,
                // and a worker group that cannot receive it from a launcher
                // env var (k8s pods, `srun` ranks) reads it from here.
                phase_ordinal_bases: self.resources.phase_ordinal_bases.clone(),
                phase_draw_bases: self.resources.phase_draw_bases.clone(),
            };
            // The controller commits the member's session with the SAME grant it
            // puts on the wire: bind it (set-once, fallible) before encoding the
            // reply so the admitted session and the reply never disagree.
            if let Some(grant) = &header.credit_flow {
                route = route.with_grant(grant.clone())?;
            }
            let header_bytes =
                rmp_serde::to_vec_named(&header).map_err(|_| JoinRejection::InvalidData)?;
            let bytes = route
                .encode_join_reply(encode_frame(&header_bytes, partition_bytes, plan_bytes)?)
                .await?;
            // Every fallible operation precedes membership commit. From here on,
            // publish the caller-owned reservations without await or user callbacks.
            transaction.commit()?;
            if let Some(artifact) = artifact {
                artifact.commit();
            }
            route.commit();
            if let Some(fenced) = fenced {
                // The reclaim fenced the predecessor's instance out of the
                // admitted registry, permanently — a rolled-back replacement
                // never restores it either. Release the displaced incarnation's
                // parked start-wait now: the terminal phaser event rides its own
                // evicted session, so the displaced process fails at its lane
                // instead of silently holding its pod/rank until its recovery
                // budget expires. Best
                // effort: a predecessor that already died fails the send, and a
                // predecessor whose subscription attached late fails its own
                // subscribe against the fenced registry.
                crate::distributed::transport::phaser_velo::signal_fenced_subscription(
                    &self.guard,
                    velo,
                    &fenced,
                )
                .await;
            }
            if self.ledger.admitted_count() == self.ledger.planned_count() {
                self.resources.registered.notify_one();
            }
            Ok(bytes)
        }
        .await;
        match admitted {
            Ok(bytes) => Ok(bytes),
            Err(reason) => {
                AdmissionRefusal::issue(&self.authority, &request, reason).map(Bytes::from)
            }
        }
    }

    /// Install only after prepare has frozen all plans. No HTTP path admits.
    pub(crate) fn install(self: &Arc<Self>, velo: &Arc<Velo>) -> anyhow::Result<()> {
        let state = Arc::clone(self);
        velo.register_handler(
            Handler::unary_handler_async(METADATA_HANDLER, move |ctx: Context| {
                let state = Arc::clone(&state);
                async move {
                    state
                        .metadata(&ctx)
                        .map(Some)
                        .map_err(|_| anyhow::anyhow!("AdmissionRejected"))
                }
            })
            .build(),
        )?;
        let state = Arc::clone(self);
        velo.register_handler(
            Handler::unary_handler_async(CHALLENGE_HANDLER, move |ctx: Context| {
                let state = Arc::clone(&state);
                async move {
                    state
                        .challenge(&ctx)
                        .map(Some)
                        .map_err(|_| anyhow::anyhow!("AdmissionRejected"))
                }
            })
            .build(),
        )?;
        let state = Arc::clone(self);
        velo.register_handler(
            Handler::unary_handler_async(REDEMPTION_HANDLER, move |ctx: Context| {
                let state = Arc::clone(&state);
                async move {
                    let redeem: FinalizationRedemption = decode_control(&ctx.payload)
                        .map_err(|_| anyhow::anyhow!("AdmissionRejected"))?;
                    let peer = state
                        .check_binding(
                            &ctx,
                            &redeem.request.registration_binding,
                            redeem.artifact_digest,
                        )
                        .map_err(|_| anyhow::anyhow!("AdmissionRejected"))?;
                    state
                        .guard
                        .redeem_finalization(
                            &state.authority,
                            &redeem.request,
                            &peer,
                            &redeem.permit,
                            || {
                                state
                                    .resources
                                    .phaser
                                    .arrive(
                                        crate::distributed::phaser::PROCESS_FINALIZED_GATE_ID,
                                        match redeem.request.member {
                                            MemberId::WorkerGroup(id) => id,
                                        },
                                    )
                                    .map_err(|_| JoinRejection::InvalidData)?;
                                state.resources.phaser.complete_gate(
                                    crate::distributed::phaser::PROCESS_FINALIZED_GATE_ID,
                                );
                                Ok(())
                            },
                        )
                        .map(Some)
                        .map_err(|_| anyhow::anyhow!("AdmissionRejected"))
                }
            })
            .build(),
        )?;
        let state = Arc::clone(self);
        let admit_velo = Arc::clone(velo);
        velo.register_handler(
            Handler::unary_handler_async(ADMISSION_HANDLER, move |ctx: Context| {
                let state = Arc::clone(&state);
                let velo = Arc::clone(&admit_velo);
                async move {
                    state
                        .admit(&ctx, &velo)
                        .await
                        .map(Some)
                        .map_err(|_| anyhow::anyhow!("AdmissionRejected"))
                }
            })
            .build(),
        )?;
        Ok(())
    }
}

/// Authenticated and locally restored startup output. Runtime provenance is not
/// serialized back into the partition; the worker seeds its existing overrides.
pub(crate) struct RestoredAdmission {
    pub(crate) header: RunJoinHeader,
    pub(crate) run: aiperf_core::config::model::BenchmarkRun,
    pub(crate) secret_values: aiperf_core::model::exchange::redact::SecretValues,
    /// The member's full verified credit binding (plan + grant), reassembled from
    /// the grant-only wire header and the separately-bounded plan section. The
    /// plan is retained, not dropped, so the credit lane can freeze the admitted
    /// width and phase inventory from the verified plan.
    pub(crate) credit_flow: Option<Box<CreditFlowBinding>>,
}

enum AdmissionStage {
    Metadata,
    Challenge,
    Admission,
    Redemption,
}

async fn unary_until(
    velo: &Velo,
    controller: &ConnectedController,
    stage: AdmissionStage,
    bytes: Bytes,
    deadline: RegistrationDeadline,
    startup: &mut crate::distributed::startup::AdmissionStartup,
) -> anyhow::Result<Bytes> {
    let (handler, handler_wait_ns, refresh_attempts, refresh_ns) = match stage {
        AdmissionStage::Metadata => (
            METADATA_HANDLER,
            &mut startup.metadata_handler_wait_ns,
            &mut startup.metadata_refresh_attempts,
            &mut startup.metadata_refresh_ns,
        ),
        AdmissionStage::Challenge => (
            CHALLENGE_HANDLER,
            &mut startup.challenge_handler_wait_ns,
            &mut startup.challenge_refresh_attempts,
            &mut startup.challenge_refresh_ns,
        ),
        AdmissionStage::Redemption => (
            REDEMPTION_HANDLER,
            &mut startup.admission_handler_wait_ns,
            &mut startup.admission_refresh_attempts,
            &mut startup.admission_refresh_ns,
        ),
        AdmissionStage::Admission => (
            ADMISSION_HANDLER,
            &mut startup.admission_handler_wait_ns,
            &mut startup.admission_refresh_attempts,
            &mut startup.admission_refresh_ns,
        ),
    };
    let started = std::time::Instant::now();
    let ready = await_handler_until(
        velo,
        controller,
        handler,
        deadline,
        refresh_attempts,
        refresh_ns,
    )
    .await;
    let elapsed = crate::distributed::startup::elapsed_ns(started);
    *handler_wait_ns = Some(handler_wait_ns.unwrap_or(0).saturating_add(elapsed));
    startup.handler_wait_ns = Some(startup.handler_wait_ns.unwrap_or(0).saturating_add(elapsed));
    ready?;
    tokio::time::timeout_at(
        deadline.instant(),
        velo.unary(handler)?
            .raw_payload(bytes)
            .instance(controller.peer().instance_id())
            .send(),
    )
    .await
    .map_err(|_| anyhow::anyhow!("distributed admission deadline elapsed"))?
    .map_err(|_| anyhow::anyhow!("distributed admission exchange failed"))
}

/// What one admission attempt asks for. Grouped because the three always travel
/// together and describe the attempt, while the other arguments are the
/// long-lived handles it runs against.
struct AdmissionAttemptInput<'a> {
    request: &'a JoinRequest,
    artifact_digest: Option<[u8; 32]>,
    deadline: RegistrationDeadline,
}

/// Prepare one exact admission attempt. Incarnation negotiation changes the
/// authenticated request digest, so MAC mode obtains a fresh challenge and the
/// worker drops the old pending route before preparing the replacement attempt.
async fn prepare_worker_admission(
    velo: &Arc<Velo>,
    controller: &ConnectedController,
    material: &PrivateBootstrapMaterial,
    guard: &Arc<AdmittedSessionGuard>,
    attempt: AdmissionAttemptInput<'_>,
    startup: &mut crate::distributed::startup::AdmissionStartup,
) -> anyhow::Result<(PreparedPeerAdmission, Bytes)> {
    let AdmissionAttemptInput {
        request,
        artifact_digest,
        deadline,
    } = attempt;
    let (credential, keys) = match material.trust() {
        TrustMode::Token => (
            AdmissionCredential::Token {
                token: material.token().clone(),
            },
            None,
        ),
        TrustMode::Mac => {
            let challenge_request = encode_control(&ChallengeRequest {
                request: request.clone(),
                artifact_digest,
            })?;
            let started = std::time::Instant::now();
            let (proof, keys) = loop {
                startup.challenge_attempts = startup.challenge_attempts.saturating_add(1);
                if let Ok(bytes) = unary_until(
                    velo,
                    controller,
                    AdmissionStage::Challenge,
                    challenge_request.clone(),
                    deadline,
                    startup,
                )
                .await
                    && let Ok(challenge) = MacChallenge::decode(&bytes)
                    && let Ok(result) = challenge.respond(material.token(), request)
                {
                    break result;
                }
                retry_delay(deadline).await?;
            };
            startup.challenge_ns = Some(crate::distributed::startup::elapsed_ns(started));
            (AdmissionCredential::Mac { proof }, Some(keys))
        }
    };
    let pending = guard.prepare(
        request.member,
        request.session_id,
        controller.peer().clone(),
        keys,
    )?;
    let wire = encode_control(&AdmissionRequest {
        request: request.clone(),
        artifact_digest,
        credential,
    })?;
    Ok((pending, wire))
}

/// One worker's metadata, optional MAC proof and final admission on its existing
/// process host. Retain one hello/request and one channel set through all retries.
pub(crate) async fn join_worker(
    velo: &Arc<Velo>,
    controller: &ConnectedController,
    material: &PrivateBootstrapMaterial,
    guard: &Arc<AdmittedSessionGuard>,
    artifact_digest: Option<[u8; 32]>,
    deadline: RegistrationDeadline,
    startup: &mut crate::distributed::startup::AdmissionStartup,
) -> anyhow::Result<RestoredAdmission> {
    material.validate_worker()?;
    anyhow::ensure!(
        guard.trust() == material.trust(),
        "worker admission trust differs from private bootstrap"
    );
    let id = guard
        .worker_group_id()
        .ok_or(JoinRejection::UnplannedMember)?;
    let member = MemberId::WorkerGroup(id);
    let binding = registration_binding(
        &velo.messenger().peer_info(),
        controller.peer(),
        artifact_digest,
    )?;
    let mut bootstrap = BootstrapClient::current(
        material.run_id(),
        member,
        material.trust(),
        local_join_capabilities()?,
        material.token().clone(),
        binding,
    )?;
    let hello = encode_control(&MetadataRequest {
        hello: bootstrap.hello().clone(),
        artifact_digest,
    })?;
    let started = std::time::Instant::now();
    let mut request = loop {
        startup.metadata_attempts = startup.metadata_attempts.saturating_add(1);
        match unary_until(
            velo,
            controller,
            AdmissionStage::Metadata,
            hello.clone(),
            deadline,
            startup,
        )
        .await
        {
            Ok(bytes) => match bootstrap.accept_bytes(&bytes) {
                Ok(request) => break request,
                Err(BootstrapError::Rejected(reason)) => return Err(reason.into()),
                Err(BootstrapError::Unverified) => {}
            },
            Err(_) if !deadline.is_elapsed() => {}
            Err(error) => {
                // A transport failure can become ready on the same poll as the
                // absolute deadline. Report expiry consistently regardless of
                // which future won, retaining only unary_until's local cause.
                anyhow::bail!("distributed admission deadline elapsed; last cause: {error}");
            }
        }
        retry_delay(deadline).await?;
    };
    startup.metadata_ns = Some(crate::distributed::startup::elapsed_ns(started));
    let (pending, mut wire) = prepare_worker_admission(
        velo,
        controller,
        material,
        guard,
        AdmissionAttemptInput {
            request: &request,
            artifact_digest,
            deadline,
        },
        startup,
    )
    .await?;
    let mut pending = Some(pending);
    let started = std::time::Instant::now();
    let reply = loop {
        startup.admission_attempts = startup.admission_attempts.saturating_add(1);
        let cause = match unary_until(
            velo,
            controller,
            AdmissionStage::Admission,
            wire.clone(),
            deadline,
            startup,
        )
        .await
        {
            Ok(bytes) => {
                if let Some(permit) =
                    crate::distributed::join::recovery::FinalizationOnlyPermit::decode(&bytes)?
                {
                    let seal = permit.verify(material.token(), &request)?;
                    let redemption = encode_control(&FinalizationRedemption {
                        request: request.clone(),
                        artifact_digest,
                        permit: bytes.to_vec(),
                    })?;
                    // Retain the exact request and permit across lost receipts. No executable
                    // session, artifact registration, source landing or report writer is installed.
                    loop {
                        if let Ok(reply) = unary_until(
                            velo,
                            controller,
                            AdmissionStage::Redemption,
                            redemption.clone(),
                            deadline,
                            startup,
                        )
                        .await
                        {
                            let receipt = crate::distributed::join::recovery::FinalizationOnlyReceipt::decode(&reply)?
                                .ok_or(JoinRejection::Authentication)?;
                            receipt.verify(material.token(), &request, seal)?;
                            return Err(
                                crate::distributed::worker_group::FinalizationOnlyRecoveryComplete
                                    .into(),
                            );
                        }
                        retry_delay(deadline).await?;
                    }
                }
                match AdmissionRefusal::verify_detailed(&bytes, material.token(), &request) {
                    Ok(refusal)
                        if refusal.reason == JoinRejection::IncarnationRequired
                            && request.incarnation == 0 =>
                    {
                        let Some(incarnation) = refusal.incarnation.filter(|value| *value > 0)
                        else {
                            anyhow::bail!("admission incarnation assignment is missing or zero");
                        };
                        request.incarnation = incarnation;
                        // The zero-incarnation reservation was only a local pending
                        // preparation. Drop it before rebuilding the exact request,
                        // MAC challenge, keys and reservation around the assignment.
                        drop(pending.take());
                        let (prepared, next_wire) = prepare_worker_admission(
                            velo,
                            controller,
                            material,
                            guard,
                            AdmissionAttemptInput {
                                request: &request,
                                artifact_digest,
                                deadline,
                            },
                            startup,
                        )
                        .await?;
                        pending = Some(prepared);
                        wire = next_wire;
                        continue;
                    }
                    Ok(refusal) if refusal.reason == JoinRejection::InProgress => {
                        anyhow::anyhow!("authenticated admission is in progress")
                    }
                    Ok(refusal) => anyhow::bail!("AdmissionRejected: {}", refusal.reason),
                    Err(_) => match pending
                        .as_ref()
                        .ok_or(JoinRejection::InvalidData)?
                        .open_join_reply(bytes)
                        .and_then(|body| RunJoinReply::decode(&body))
                    {
                        Ok(reply) => break reply,
                        Err(_) => {
                            anyhow::anyhow!("admission response is invalid or unauthenticated")
                        }
                    },
                }
            }
            Err(error) => error,
        };
        if deadline.is_elapsed() {
            anyhow::bail!("distributed admission deadline elapsed; last cause: {cause}");
        }
        retry_delay(deadline).await.map_err(|_| {
            anyhow::anyhow!("distributed admission deadline elapsed; last cause: {cause}")
        })?;
    };
    let mut pending = pending.ok_or(JoinRejection::InvalidData)?;
    startup.admission_ns = Some(crate::distributed::startup::elapsed_ns(started));
    let started = std::time::Instant::now();
    reply.header.admission.check(&request)?;
    let expected = bootstrap
        .expected_descriptor()
        .ok_or(JoinRejection::Authentication)?;
    let digest = bootstrap
        .expected_partition_digest()
        .ok_or(JoinRejection::Authentication)?;
    if let Some(channel) = &reply.header.artifact_channel {
        anyhow::ensure!(
            !material.artifact_certificate().is_empty()
                && channel.server_certificate_der() == material.artifact_certificate(),
            "artifact TLS identity differs from independently provisioned pin"
        );
    }
    anyhow::ensure!(
        !reply.header.artifact_channel.is_some() || artifact_digest.is_some(),
        "artifact capability negotiation differs from worker request"
    );
    let (slots, run) = match &reply.header.dataset_delivery {
        ControllerDatasetDelivery::Authored => {
            let slots = crate::distributed::endpoint_credentials::capture_projection_credentials(
                &reply.partition,
                material.execution_slots(),
            )?
            .slots;
            let run = crate::distributed::join::restore_checked(
                &reply.partition,
                &reply.header.compatibility,
                expected,
                digest,
                &slots,
            )?;
            (slots, run)
        }
        ControllerDatasetDelivery::ControllerMaterialized { .. } => {
            let slots =
                crate::distributed::endpoint_credentials::capture_landed_projection_credentials(
                    &reply.partition,
                    material.execution_slots(),
                )?;
            let run = crate::distributed::join::restore_landed_checked(
                &reply.partition,
                &reply.header.compatibility,
                expected,
                digest,
                &slots,
            )?;
            (slots, run)
        }
    };
    anyhow::ensure!(
        !deadline.is_elapsed(),
        "distributed admission deadline elapsed"
    );
    // A grant is required only when BOTH hold: the run is controller-owned (the
    // restored run's pinned dispatch, authenticated by the partition digest —
    // never the reply's claim) AND the authenticated descriptor declares the
    // credit-flow contract (the controller prepared bindings). An ordinary
    // unadvertised controller-owned run admits without one; an autonomous run
    // forbids one. A present grant must bind and validate against the reply's
    // plan section, whose phase inventory and width policy must structurally
    // match the worker's own typed run (the width itself is frozen at the
    // worker's Connected against the admitted range, not re-derived here).
    let controller_owned = matches!(
        aiperf_core::config::model::resolve_dispatch(&run.cfg),
        aiperf_core::config::model::DispatchMode::Centralized
    );
    let grant_required = controller_owned && reply.header.compatibility.credit_flow;
    // Reassemble the full verified binding from the header's grant and the reply's
    // plan section. Their presence must match exactly (the decoder guarantees plan
    // present iff grant present) and the grant must bind the plan.
    let credit_flow = match (&reply.header.credit_flow, reply.plan, grant_required) {
        (Some(grant), Some(plan), true) => {
            let binding = CreditFlowBinding {
                plan,
                grant: grant.clone(),
            };
            binding.validate()?;
            let phase_count = u32::try_from(run.cfg.phases.as_ref().map_or(0, Vec::len))
                .map_err(|_| JoinRejection::InvalidData)?;
            let authored_width = run
                .cfg
                .runtime
                .as_ref()
                .and_then(|runtime| runtime.workers)
                .is_some();
            anyhow::ensure!(
                binding.plan.phase_count == phase_count
                    && binding.plan.retention.len() == phase_count as usize
                    && matches!(
                        binding.plan.slot_policy,
                        crate::distributed::credit::protocol::flow::SlotPolicy::FixedResolved(_)
                    ) == authored_width,
                "credit plan structure differs from the worker's admitted run"
            );
            Some(Box::new(binding))
        }
        (None, None, false) => None,
        _ => return Err(JoinRejection::Authentication.into()),
    };
    // Bind the same grant and authenticated incarnation sequence base to the
    // worker's session before commit; retain the full verified binding
    // (plan + grant) for the credit source.
    if let Some(binding) = &credit_flow {
        pending = pending.with_credit_ingress_base(reply.header.credit_command_sequence)?;
        pending = pending.with_grant(binding.grant.clone())?;
    }
    // Keep the same channels/replay windows from initial response through every
    // application send and reconnect. No credential restoration follows commit.
    pending.commit();
    startup.restore_ns = Some(crate::distributed::startup::elapsed_ns(started));
    Ok(RestoredAdmission {
        header: reply.header,
        run,
        secret_values: slots.secret_values(),
        credit_flow,
    })
}

async fn retry_delay(deadline: RegistrationDeadline) -> anyhow::Result<()> {
    tokio::time::timeout_at(
        deadline.instant(),
        tokio::time::sleep(Duration::from_millis(100)),
    )
    .await
    .map_err(|_| anyhow::anyhow!("distributed admission deadline elapsed"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compiled_credit_capability_identifies_the_v12_phase_wire() {
        assert_eq!(
            crate::distributed::credit::protocol::CREDIT_PROTOCOL_VERSION,
            12
        );
        assert_eq!(local_join_capabilities().unwrap(), 1 << 8);
        assert_eq!(
            local_join_capabilities().unwrap(),
            JOIN_CAPABILITY_CREDIT_V12
        );
        // Neither the v11 bit nor any earlier one is advertised.
        assert_eq!(local_join_capabilities().unwrap() & ((1 << 8) - 1), 0);
    }

    #[test]
    fn v12_join_requires_exact_bit_eight_without_old_or_extra_bits() {
        let inventory = aiperf_core::model::exchange::redact::SecretValues::new([
            "admission-benign-header-canary".into(),
        ]);
        let (run, _) =
            SecretFreeRun::extract_with_inventory(&credentialed_run(), &inventory).unwrap();
        let expected = CompatibilityDescriptor::for_run(
            BuildIdentity::current().unwrap(),
            local_join_capabilities().unwrap(),
            &run,
        )
        .unwrap();
        assert!(expected.check(&expected).is_ok());
        for capabilities in [0, 1 << 7, (1 << 7) | (1 << 8), (1 << 8) | (1 << 9)] {
            let mut peer = expected.clone();
            peer.capabilities = capabilities;
            assert_eq!(
                expected.check(&peer),
                Err(JoinRejection::CapabilityMismatch)
            );
            assert_eq!(
                peer.check(&expected),
                Err(JoinRejection::CapabilityMismatch)
            );
        }
    }

    fn credentialed_run() -> aiperf_core::config::model::BenchmarkRun {
        use aiperf_core::config::model::{BenchmarkConfig, endpoint::Endpoint};
        let mut endpoint = Endpoint::materialized("chat", vec!["https://one.test/v1".into()]);
        endpoint.api_key = Some("admission-api-key-canary".into());
        endpoint
            .headers
            .insert("X-Tenant".into(), "admission-benign-header-canary".into());
        aiperf_core::config::model::BenchmarkRun {
            benchmark_id: "admission-fixture".into(),
            artifact_dir: "/tmp/admission-fixture".into(),
            cfg: BenchmarkConfig {
                endpoint: Some(endpoint),
                ..Default::default()
            },
            cli_command: None,
            label: String::new(),
            random_seed: Some(42),
            planned_replay_traces: Default::default(),
            authored_corpus_bounds: None,
            sweep_id: None,
            trial: 0,
            variation: None,
            variables: Default::default(),
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_controller_owned_run_requires_the_advertised_grant() {
        use crate::distributed::credit::protocol::flow::{
            AuthoredRetention, CreditPeerPlan, NegotiatedFlow, SlotPolicy,
        };
        use crate::distributed::transport::connect::{
            BindSpec, build_velo, connect_controller_until,
        };
        for trust in [TrustMode::Token, TrustMode::Mac] {
            // A controller-owned (centralized) run with one phase and an
            // authored width of two.
            let run = {
                let mut run = credentialed_run();
                run.cfg.runtime = Some(aiperf_core::config::model::runtime::Runtime {
                    api_host: None,
                    api_port: None,
                    prepared_corpus_base_url: None,
                    workers: Some(2),
                    workers_min: None,
                    workers_max: None,
                    worker_groups: 2,
                    dispatch: Some(aiperf_core::config::model::DispatchMode::Centralized),
                    stats_interval: None,
                    ui: aiperf_core::config::model::runtime::UiType::None,
                });
                run.cfg.phases = Some(
                    serde_json::from_value(serde_json::json!([{
                        "type": "concurrency", "name": "profiling",
                        "exclude_from_results": false, "seamless": false,
                        "requests": 4, "concurrency": 2,
                    }]))
                    .unwrap(),
                );
                run
            };
            let inventory = aiperf_core::model::exchange::redact::SecretValues::new([
                "admission-benign-header-canary".into(),
            ]);
            let (projection, slots) =
                SecretFreeRun::extract_with_inventory(&run, &inventory).unwrap();
            let material = PrivateBootstrapMaterial::generate(trust, slots.clone()).unwrap();
            let worker_material = material.for_worker(slots).unwrap();
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let coordinate = format!("tcp://{}", listener.local_addr().unwrap());
            let server = build_velo(BindSpec::TcpListener(listener)).await.unwrap();
            let plan = CreditPeerPlan {
                slot_policy: SlotPolicy::FixedResolved(std::num::NonZeroU32::new(2).unwrap()),
                phase_count: 1,
                retention: vec![AuthoredRetention::Unbounded],
            };
            let grant = NegotiatedFlow::base_grant(&plan, 4096).unwrap();
            let guard = AdmittedSessionGuard::controller(trust, 1).unwrap();
            let state = ControllerAdmission::prepare(
                &material,
                &projection,
                vec![projection.clone()],
                Arc::clone(&guard),
                AdmissionResources {
                    phaser: crate::distributed::phaser::Phaser::with_planned_membership(1),
                    registrar: None,
                    dataset_delivery: ControllerDatasetDelivery::Authored,
                    streaming_capability: None,
                    recorded_corpus_digest: None,
                    credit_flows: Some(
                        vec![CreditFlowBinding {
                            plan: plan.clone(),
                            grant: grant.clone(),
                        }]
                        .into_boxed_slice(),
                    ),
                    registered: Arc::new(tokio::sync::Notify::new()),
                    replaced_incarnations: ReplacedIncarnations::default(),
                    phase_ordinal_bases: Default::default(),
                    phase_draw_bases: Default::default(),
                },
            )
            .unwrap();
            assert!(
                state.descriptor.credit_flow,
                "prepared bindings must advertise the credit-flow contract"
            );
            state.install(&server).unwrap();
            let worker = build_velo(BindSpec::TcpLoopback).await.unwrap();
            let connected = connect_controller_until(
                &worker,
                &coordinate,
                RegistrationDeadline::after(Duration::from_secs(3)),
            )
            .await
            .unwrap();
            let worker_guard = AdmittedSessionGuard::worker(trust, 0).unwrap();
            // The advertised grant binds and validates against the member's plan.
            let restored = join_worker(
                &worker,
                &connected,
                &worker_material,
                &worker_guard,
                None,
                RegistrationDeadline::after(Duration::from_secs(3)),
                &mut crate::distributed::startup::AdmissionStartup::default(),
            )
            .await
            .expect("advertised controller-owned run admits with the grant");
            // The full verified binding (plan + grant) is retained past commit.
            let retained = restored
                .credit_flow
                .as_ref()
                .expect("the verified plan+grant binding is retained past commit");
            retained.validate().unwrap();
            assert_eq!(
                retained.plan, plan,
                "the retained plan matches the member's"
            );
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn an_unadvertised_centralized_run_admits_without_a_grant() {
        use crate::distributed::transport::connect::{
            BindSpec, build_velo, connect_controller_until,
        };
        for artifact_digest in [None, Some([7; 32])] {
            for trust in [TrustMode::Token, TrustMode::Mac] {
                let run = {
                    let mut run = credentialed_run();
                    run.cfg.runtime = Some(aiperf_core::config::model::runtime::Runtime {
                        api_host: None,
                        api_port: None,
                        prepared_corpus_base_url: None,
                        workers: Some(2),
                        workers_min: None,
                        workers_max: None,
                        worker_groups: 2,
                        dispatch: Some(aiperf_core::config::model::DispatchMode::Centralized),
                        stats_interval: None,
                        ui: aiperf_core::config::model::runtime::UiType::None,
                    });
                    run.cfg.phases = Some(
                        serde_json::from_value(serde_json::json!([{
                            "type": "concurrency", "name": "profiling",
                            "exclude_from_results": false, "seamless": false,
                            "requests": 4, "concurrency": 2,
                        }]))
                        .unwrap(),
                    );
                    run
                };
                let inventory = aiperf_core::model::exchange::redact::SecretValues::new([
                    "admission-benign-header-canary".into(),
                ]);
                let (projection, slots) =
                    SecretFreeRun::extract_with_inventory(&run, &inventory).unwrap();
                let material = PrivateBootstrapMaterial::generate(trust, slots.clone()).unwrap();
                let worker_material = material.for_worker(slots).unwrap();
                let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
                let coordinate = format!("tcp://{}", listener.local_addr().unwrap());
                let server = build_velo(BindSpec::TcpListener(listener)).await.unwrap();
                let guard = AdmittedSessionGuard::controller(trust, 1).unwrap();
                let state = ControllerAdmission::prepare(
                    &material,
                    &projection,
                    vec![projection.clone()],
                    Arc::clone(&guard),
                    AdmissionResources {
                        phaser: crate::distributed::phaser::Phaser::with_planned_membership(1),
                        registrar: None,
                        dataset_delivery: ControllerDatasetDelivery::Authored,
                        streaming_capability: None,
                        recorded_corpus_digest: None,
                        credit_flows: None,
                        registered: Arc::new(tokio::sync::Notify::new()),
                        replaced_incarnations: ReplacedIncarnations::default(),
                        phase_ordinal_bases: Default::default(),
                        phase_draw_bases: Default::default(),
                    },
                )
                .unwrap();
                assert!(
                    !state.descriptor.credit_flow,
                    "an unadvertised run must not declare the credit-flow contract"
                );
                state.install(&server).unwrap();
                let worker = build_velo(BindSpec::TcpLoopback).await.unwrap();
                let connected = connect_controller_until(
                    &worker,
                    &coordinate,
                    RegistrationDeadline::after(Duration::from_secs(3)),
                )
                .await
                .unwrap();
                let worker_guard = AdmittedSessionGuard::worker(trust, 0).unwrap();
                // A centralized run without the advertised contract admits with no
                // grant (current production shape) and retains no binding.
                let restored = join_worker(
                    &worker,
                    &connected,
                    &worker_material,
                    &worker_guard,
                    artifact_digest,
                    RegistrationDeadline::after(Duration::from_secs(3)),
                    &mut crate::distributed::startup::AdmissionStartup::default(),
                )
                .await
                .expect("unadvertised centralized run admits without a grant");
                assert!(restored.credit_flow.is_none());
            }
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn metadata_has_no_membership_effect_and_final_exact_retry_reuses_wire_bytes() {
        use crate::distributed::transport::connect::{
            BindSpec, build_velo, connect_controller_until,
        };
        for trust in [TrustMode::Token, TrustMode::Mac] {
            let (projection, slots) = SecretFreeRun::extract_with_inventory(
                &credentialed_run(),
                &aiperf_core::model::exchange::redact::SecretValues::new([
                    "admission-benign-header-canary".into(),
                ]),
            )
            .unwrap();
            let material = PrivateBootstrapMaterial::generate(trust, slots).unwrap();
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let coordinate = format!("tcp://{}", listener.local_addr().unwrap());
            let server = build_velo(BindSpec::TcpListener(listener)).await.unwrap();
            let guard = AdmittedSessionGuard::controller(trust, 1).unwrap();
            let state = ControllerAdmission::prepare(
                &material,
                &projection,
                vec![projection.clone()],
                Arc::clone(&guard),
                AdmissionResources {
                    phaser: crate::distributed::phaser::Phaser::with_planned_membership(1),
                    registrar: None,
                    dataset_delivery: ControllerDatasetDelivery::Authored,
                    streaming_capability: None,
                    recorded_corpus_digest: None,
                    credit_flows: None,
                    registered: Arc::new(tokio::sync::Notify::new()),
                    replaced_incarnations: ReplacedIncarnations::default(),
                    phase_ordinal_bases: Default::default(),
                    phase_draw_bases: Default::default(),
                },
            )
            .unwrap();
            state.install(&server).unwrap();
            let worker = build_velo(BindSpec::TcpLoopback).await.unwrap();
            let deadline = RegistrationDeadline::after(Duration::from_secs(3));
            let connected = connect_controller_until(&worker, &coordinate, deadline)
                .await
                .unwrap();
            let binding =
                registration_binding(&worker.messenger().peer_info(), connected.peer(), None)
                    .unwrap();
            let mut client = BootstrapClient::current(
                material.run_id(),
                MemberId::WorkerGroup(0),
                trust,
                local_join_capabilities().unwrap(),
                material.token().clone(),
                binding,
            )
            .unwrap();
            let metadata = encode_control(&MetadataRequest {
                hello: client.hello().clone(),
                artifact_digest: None,
            })
            .unwrap();
            let mut startup = crate::distributed::startup::AdmissionStartup::default();
            let first = unary_until(
                &worker,
                &connected,
                AdmissionStage::Metadata,
                metadata.clone(),
                deadline,
                &mut startup,
            )
            .await
            .unwrap();
            let again = unary_until(
                &worker,
                &connected,
                AdmissionStage::Metadata,
                metadata,
                deadline,
                &mut startup,
            )
            .await
            .unwrap();
            assert_eq!(first, again);
            let request = JoinRequest {
                incarnation: 1,
                ..client.accept_bytes(&first).unwrap()
            };
            assert_eq!(state.ledger.admitted_count(), 0);
            assert!(guard.admitted_peers().is_empty());
            let credential = match trust {
                TrustMode::Token => AdmissionCredential::Token {
                    token: material.token().clone(),
                },
                TrustMode::Mac => {
                    let challenge = unary_until(
                        &worker,
                        &connected,
                        AdmissionStage::Challenge,
                        encode_control(&ChallengeRequest {
                            request: request.clone(),
                            artifact_digest: None,
                        })
                        .unwrap(),
                        deadline,
                        &mut startup,
                    )
                    .await
                    .unwrap();
                    let (proof, _) = MacChallenge::decode(&challenge)
                        .unwrap()
                        .respond(material.token(), &request)
                        .unwrap();
                    AdmissionCredential::Mac { proof }
                }
            };
            let wire = encode_control(&AdmissionRequest {
                request,
                artifact_digest: None,
                credential,
            })
            .unwrap();
            let first = unary_until(
                &worker,
                &connected,
                AdmissionStage::Admission,
                wire.clone(),
                deadline,
                &mut startup,
            )
            .await
            .unwrap();
            let retry = unary_until(
                &worker,
                &connected,
                AdmissionStage::Admission,
                wire,
                deadline,
                &mut startup,
            )
            .await
            .unwrap();
            assert_eq!(
                first, retry,
                "lost-reply retries must not reset channels or allocate another MAC sequence"
            );
            assert_eq!(state.ledger.admitted_count(), 1);
            assert_eq!(guard.admitted_peers().len(), 1);
        }
    }

    /// Drive one process incarnation's full join (metadata, challenge when
    /// MAC, final admission) and return its exact admission-stage wire bytes,
    /// which a lost reply retries verbatim. A fresh `BootstrapClient` mints a
    /// fresh client nonce, so two clients built from the same material are
    /// two incarnations of one member: same derived session identity, fresh
    /// request bytes.
    async fn admit_incarnation(
        worker: &Velo,
        connected: &ConnectedController,
        client: &mut BootstrapClient,
        material: &PrivateBootstrapMaterial,
        artifact_digest: Option<[u8; 32]>,
        deadline: RegistrationDeadline,
        startup: &mut crate::distributed::startup::AdmissionStartup,
    ) -> Result<Bytes, JoinRejection> {
        let metadata = unary_until(
            worker,
            connected,
            AdmissionStage::Metadata,
            encode_control(&MetadataRequest {
                hello: client.hello().clone(),
                artifact_digest,
            })
            .unwrap(),
            deadline,
            startup,
        )
        .await
        .unwrap();
        let mut request = client.accept_bytes(&metadata).unwrap();
        loop {
            let credential = match material.trust() {
                TrustMode::Token => AdmissionCredential::Token {
                    token: material.token().clone(),
                },
                TrustMode::Mac => {
                    let challenge = unary_until(
                        worker,
                        connected,
                        AdmissionStage::Challenge,
                        encode_control(&ChallengeRequest {
                            request: request.clone(),
                            artifact_digest,
                        })
                        .unwrap(),
                        deadline,
                        startup,
                    )
                    .await
                    .unwrap();
                    let (proof, _) = MacChallenge::decode(&challenge)
                        .unwrap()
                        .respond(material.token(), &request)
                        .unwrap();
                    AdmissionCredential::Mac { proof }
                }
            };
            let wire = encode_control(&AdmissionRequest {
                request: request.clone(),
                artifact_digest,
                credential,
            })
            .unwrap();
            let response = unary_until(
                worker,
                connected,
                AdmissionStage::Admission,
                wire.clone(),
                deadline,
                startup,
            )
            .await
            .unwrap();
            if let Ok(refusal) =
                AdmissionRefusal::verify_detailed(&response, material.token(), &request)
            {
                if refusal.reason != JoinRejection::IncarnationRequired {
                    return Err(refusal.reason);
                }
                assert_eq!(request.incarnation, 0);
                request.incarnation = refusal.incarnation.unwrap();
                continue;
            }
            return Ok(wire);
        }
    }

    /// The recovery contract's admission half: a restarted incarnation (same
    /// derived session identity, fresh client nonce) re-admits over the
    /// committed slot, and the fencing publishes the member to the shared
    /// replacement queue the credit issuer drains — while an exact retry of
    /// the replacement's own bytes stays a cached reply and publishes
    /// nothing more.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_restarted_incarnation_re_admits_and_publishes_the_replacement() {
        use crate::distributed::transport::connect::{
            BindSpec, build_velo, connect_controller_until,
        };
        for trust in [TrustMode::Token, TrustMode::Mac] {
            let (projection, slots) = SecretFreeRun::extract_with_inventory(
                &credentialed_run(),
                &aiperf_core::model::exchange::redact::SecretValues::new([
                    "admission-benign-header-canary".into(),
                ]),
            )
            .unwrap();
            let material = PrivateBootstrapMaterial::generate(trust, slots).unwrap();
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let coordinate = format!("tcp://{}", listener.local_addr().unwrap());
            let server = build_velo(BindSpec::TcpListener(listener)).await.unwrap();
            let guard = AdmittedSessionGuard::controller(trust, 1).unwrap();
            let replaced = ReplacedIncarnations::default();
            let state = ControllerAdmission::prepare(
                &material,
                &projection,
                vec![projection.clone()],
                Arc::clone(&guard),
                AdmissionResources {
                    phaser: crate::distributed::phaser::Phaser::with_planned_membership(1),
                    registrar: None,
                    dataset_delivery: ControllerDatasetDelivery::Authored,
                    streaming_capability: None,
                    recorded_corpus_digest: None,
                    credit_flows: None,
                    registered: Arc::new(tokio::sync::Notify::new()),
                    replaced_incarnations: replaced.clone(),
                    phase_ordinal_bases: Default::default(),
                    phase_draw_bases: Default::default(),
                },
            )
            .unwrap();
            state.install(&server).unwrap();
            let worker = build_velo(BindSpec::TcpLoopback).await.unwrap();
            let deadline = RegistrationDeadline::after(Duration::from_secs(3));
            let connected = connect_controller_until(&worker, &coordinate, deadline)
                .await
                .unwrap();
            let mut startup = crate::distributed::startup::AdmissionStartup::default();

            let mut first_incarnation = BootstrapClient::current(
                material.run_id(),
                MemberId::WorkerGroup(0),
                trust,
                local_join_capabilities().unwrap(),
                material.token().clone(),
                registration_binding(&worker.messenger().peer_info(), connected.peer(), None)
                    .unwrap(),
            )
            .unwrap();
            let first_wire = admit_incarnation(
                &worker,
                &connected,
                &mut first_incarnation,
                &material,
                None,
                deadline,
                &mut startup,
            )
            .await
            .unwrap();
            assert_eq!(state.ledger.admitted_count(), 1);
            assert!(
                replaced.drain().is_empty(),
                "a first admission fences no predecessor"
            );
            if trust == TrustMode::Token {
                let cached = guard
                    .cached_join_reply(
                        MemberId::WorkerGroup(0),
                        first_incarnation.hello().session_id,
                    )
                    .unwrap();
                let mut ambiguous = BootstrapClient::current(
                    material.run_id(),
                    MemberId::WorkerGroup(0),
                    trust,
                    local_join_capabilities().unwrap(),
                    material.token().clone(),
                    registration_binding(&worker.messenger().peer_info(), connected.peer(), None)
                        .unwrap(),
                )
                .unwrap();
                assert!(
                    matches!(
                        admit_incarnation(
                            &worker,
                            &connected,
                            &mut ambiguous,
                            &material,
                            None,
                            deadline,
                            &mut startup
                        )
                        .await,
                        Err(JoinRejection::ConflictingClaim)
                    ),
                    "raw-token same-peer readmission has no epoch evidence"
                );
                assert_eq!(state.ledger.admitted_count(), 1);
                assert!(replaced.drain().is_empty());
                assert_eq!(
                    guard.peer(MemberId::WorkerGroup(0)),
                    Some(worker.messenger().peer_info())
                );
                let retried = unary_until(
                    &worker,
                    &connected,
                    AdmissionStage::Admission,
                    first_wire,
                    deadline,
                    &mut startup,
                )
                .await
                .unwrap();
                assert_eq!(
                    retried, cached,
                    "refusal preserves the original exact retry and authority"
                );
            }
            // A real Token restart has a fresh peer. MAC mode also supports a
            // reused peer because each admitted process has distinct MAC keys.
            let successor_worker = if trust == TrustMode::Token {
                build_velo(BindSpec::TcpLoopback).await.unwrap()
            } else {
                worker.clone()
            };
            let successor_connection =
                connect_controller_until(&successor_worker, &coordinate, deadline)
                    .await
                    .unwrap();

            // The successor's fresh nonce reclaims the same derived session identity.
            let mut successor = BootstrapClient::current(
                material.run_id(),
                MemberId::WorkerGroup(0),
                trust,
                local_join_capabilities().unwrap(),
                material.token().clone(),
                registration_binding(
                    &successor_worker.messenger().peer_info(),
                    successor_connection.peer(),
                    None,
                )
                .unwrap(),
            )
            .unwrap();
            assert_eq!(
                successor.hello().session_id,
                first_incarnation.hello().session_id,
                "the session identity is derived, stable across incarnations"
            );
            assert_ne!(
                successor.hello().client_nonce,
                first_incarnation.hello().client_nonce,
                "the client nonce is minted per process"
            );
            let successor_wire = admit_incarnation(
                &successor_worker,
                &successor_connection,
                &mut successor,
                &material,
                None,
                deadline,
                &mut startup,
            )
            .await
            .unwrap();
            assert_eq!(
                state.ledger.admitted_count(),
                1,
                "the successor replaces the slot; membership stays at one"
            );
            assert_eq!(
                replaced.drain(),
                vec![0],
                "fencing the predecessor publishes exactly one replacement for the issuer"
            );

            // A lost-reply retry of the successor's own exact bytes is the
            // cached reply, not a second replacement.
            unary_until(
                &successor_worker,
                &successor_connection,
                AdmissionStage::Admission,
                successor_wire,
                deadline,
                &mut startup,
            )
            .await
            .unwrap();
            assert!(
                replaced.drain().is_empty(),
                "an exact retry of the committed replacement publishes nothing"
            );
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn replacement_missing_artifact_capability_is_refused_before_control_or_http_fencing() {
        use crate::distributed::artifact_shipping::{
            ArtifactBearer, ArtifactChannelClient, ArtifactUploadServer,
            ship_worker_group_artifacts,
        };
        use crate::distributed::transport::connect::{
            BindSpec, build_velo, connect_controller_until,
        };
        use aiperf_core::protocol::controller::ArtifactTlsIdentity;
        use std::collections::HashSet;

        for trust in [TrustMode::Token, TrustMode::Mac] {
            let root = tempfile::tempdir().unwrap();
            let landing = root.path().join("landing");
            let uploads = ArtifactUploadServer::start(
                ArtifactTlsIdentity::generate().unwrap(),
                "127.0.0.1:0".parse().unwrap(),
                landing.clone(),
                HashSet::from(["records.jsonl".to_owned()]),
                1,
            )
            .await
            .unwrap();
            let registrar = uploads.registrar();
            let (projection, slots) = SecretFreeRun::extract_with_inventory(
                &credentialed_run(),
                &aiperf_core::model::exchange::redact::SecretValues::new([
                    "admission-benign-header-canary".into(),
                ]),
            )
            .unwrap();
            let material = PrivateBootstrapMaterial::generate(trust, slots).unwrap();
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let coordinate = format!("tcp://{}", listener.local_addr().unwrap());
            let server = build_velo(BindSpec::TcpListener(listener)).await.unwrap();
            let guard = AdmittedSessionGuard::controller(trust, 1).unwrap();
            let replaced = ReplacedIncarnations::default();
            let state = ControllerAdmission::prepare(
                &material,
                &projection,
                vec![projection.clone()],
                guard.clone(),
                AdmissionResources {
                    phaser: crate::distributed::phaser::Phaser::with_planned_membership(1),
                    registrar: Some(registrar.clone()),
                    dataset_delivery: ControllerDatasetDelivery::Authored,
                    streaming_capability: None,
                    recorded_corpus_digest: None,
                    credit_flows: None,
                    registered: Arc::new(tokio::sync::Notify::new()),
                    replaced_incarnations: replaced.clone(),
                    phase_ordinal_bases: Default::default(),
                    phase_draw_bases: Default::default(),
                },
            )
            .unwrap();
            state.install(&server).unwrap();
            let deadline = RegistrationDeadline::after(Duration::from_secs(3));
            let mut startup = crate::distributed::startup::AdmissionStartup::default();
            let first_worker = build_velo(BindSpec::TcpLoopback).await.unwrap();
            let first_connection = connect_controller_until(&first_worker, &coordinate, deadline)
                .await
                .unwrap();
            let first_bearer = ArtifactBearer::from_test_bytes([81; 32]);
            let first_digest = first_bearer.digest_bytes();
            let mut first = BootstrapClient::current(
                material.run_id(),
                MemberId::WorkerGroup(0),
                trust,
                local_join_capabilities().unwrap(),
                material.token().clone(),
                registration_binding(
                    &first_worker.messenger().peer_info(),
                    first_connection.peer(),
                    Some(first_digest),
                )
                .unwrap(),
            )
            .unwrap();
            let first_wire = admit_incarnation(
                &first_worker,
                &first_connection,
                &mut first,
                &material,
                Some(first_digest),
                deadline,
                &mut startup,
            )
            .await
            .unwrap();
            let original_peer = guard.peer(MemberId::WorkerGroup(0)).unwrap();
            assert!(replaced.drain().is_empty());
            let old_http = ArtifactChannelClient::new(
                uploads.local_addr().to_string(),
                registrar.server_config(),
                first_bearer,
            )
            .unwrap();
            let source = root.path().join("source");
            std::fs::create_dir(&source).unwrap();
            std::fs::write(source.join("records.jsonl"), b"predecessor exact bytes").unwrap();
            ship_worker_group_artifacts(&old_http, 0, &source, &["records.jsonl".to_owned()])
                .await
                .unwrap();
            uploads
                .wait_for_worker_groups([0], Duration::ZERO)
                .await
                .unwrap();

            let successor_worker = build_velo(BindSpec::TcpLoopback).await.unwrap();
            let connection = connect_controller_until(&successor_worker, &coordinate, deadline)
                .await
                .unwrap();
            let mut omitted = BootstrapClient::current(
                material.run_id(),
                MemberId::WorkerGroup(0),
                trust,
                local_join_capabilities().unwrap(),
                material.token().clone(),
                registration_binding(
                    &successor_worker.messenger().peer_info(),
                    connection.peer(),
                    None,
                )
                .unwrap(),
            )
            .unwrap();
            let metadata = unary_until(
                &successor_worker,
                &connection,
                AdmissionStage::Metadata,
                encode_control(&MetadataRequest {
                    hello: omitted.hello().clone(),
                    artifact_digest: None,
                })
                .unwrap(),
                deadline,
                &mut startup,
            )
            .await
            .unwrap();
            let mut request = omitted.accept_bytes(&metadata).unwrap();
            loop {
                let credential = match trust {
                    TrustMode::Token => AdmissionCredential::Token {
                        token: material.token().clone(),
                    },
                    TrustMode::Mac => {
                        let challenge = unary_until(
                            &successor_worker,
                            &connection,
                            AdmissionStage::Challenge,
                            encode_control(&ChallengeRequest {
                                request: request.clone(),
                                artifact_digest: None,
                            })
                            .unwrap(),
                            deadline,
                            &mut startup,
                        )
                        .await
                        .unwrap();
                        let (proof, _) = MacChallenge::decode(&challenge)
                            .unwrap()
                            .respond(material.token(), &request)
                            .unwrap();
                        AdmissionCredential::Mac { proof }
                    }
                };
                let response = unary_until(
                    &successor_worker,
                    &connection,
                    AdmissionStage::Admission,
                    encode_control(&AdmissionRequest {
                        request: request.clone(),
                        artifact_digest: None,
                        credential,
                    })
                    .unwrap(),
                    deadline,
                    &mut startup,
                )
                .await
                .unwrap();
                let refusal =
                    AdmissionRefusal::verify_detailed(&response, material.token(), &request)
                        .unwrap();
                if refusal.reason == JoinRejection::IncarnationRequired {
                    request.incarnation = refusal.incarnation.unwrap();
                    continue;
                }
                assert_eq!(refusal.reason, JoinRejection::Authentication);
                break;
            }
            let old_http_still_authorized = ship_worker_group_artifacts(&old_http, 0, &source, &[])
                .await
                .is_ok();
            assert_eq!(
                (
                    guard.peer(MemberId::WorkerGroup(0)),
                    old_http_still_authorized
                ),
                (Some(original_peer), true),
                "missing capability must not split control fencing from HTTP authority"
            );
            assert!(
                replaced.drain().is_empty(),
                "refused capability omission must not publish a replacement"
            );
            assert_eq!(state.ledger.admitted_count(), 1);
            // The predecessor still owns BOTH surfaces: its route was never fenced,
            // so its idempotent HTTP DONE and cached admission remain valid.
            ship_worker_group_artifacts(&old_http, 0, &source, &[])
                .await
                .unwrap();
            uploads
                .wait_for_worker_groups([0], Duration::ZERO)
                .await
                .unwrap();
            let retry = unary_until(
                &first_worker,
                &first_connection,
                AdmissionStage::Admission,
                first_wire.clone(),
                deadline,
                &mut startup,
            )
            .await
            .unwrap();
            let retried = unary_until(
                &first_worker,
                &first_connection,
                AdmissionStage::Admission,
                first_wire,
                deadline,
                &mut startup,
            )
            .await
            .unwrap();
            assert_eq!(retry, retried);
            assert!(replaced.drain().is_empty());
            assert_eq!(
                std::fs::read(landing.join("worker-group-0/records.jsonl")).unwrap(),
                b"predecessor exact bytes"
            );

            let bearer = ArtifactBearer::from_test_bytes([82; 32]);
            let digest = bearer.digest_bytes();
            let mut valid = BootstrapClient::current(
                material.run_id(),
                MemberId::WorkerGroup(0),
                trust,
                local_join_capabilities().unwrap(),
                material.token().clone(),
                registration_binding(
                    &successor_worker.messenger().peer_info(),
                    connection.peer(),
                    Some(digest),
                )
                .unwrap(),
            )
            .unwrap();
            admit_incarnation(
                &successor_worker,
                &connection,
                &mut valid,
                &material,
                Some(digest),
                deadline,
                &mut startup,
            )
            .await
            .unwrap();
            assert_eq!(
                guard.peer(MemberId::WorkerGroup(0)),
                Some(successor_worker.messenger().peer_info())
            );
            assert_eq!(replaced.drain(), vec![0]);
            assert!(
                ship_worker_group_artifacts(&old_http, 0, &source, &[])
                    .await
                    .is_err()
            );
            let new_http = ArtifactChannelClient::new(
                uploads.local_addr().to_string(),
                registrar.server_config(),
                bearer,
            )
            .unwrap();
            std::fs::write(source.join("records.jsonl"), b"successor exact bytes").unwrap();
            ship_worker_group_artifacts(&new_http, 0, &source, &["records.jsonl".to_owned()])
                .await
                .unwrap();
            uploads
                .wait_for_worker_groups([0], Duration::ZERO)
                .await
                .unwrap();
            assert_eq!(
                std::fs::read(landing.join("worker-group-0/records.jsonl")).unwrap(),
                b"successor exact bytes"
            );
            uploads.shutdown().await.unwrap();
        }
    }

    #[test]
    fn bad_declared_lengths_fail_before_any_dto_decode_or_projection_allocation() {
        let mut bytes = MAGIC.to_vec();
        bytes.extend_from_slice(&u32::MAX.to_le_bytes()); // header_len
        bytes.extend_from_slice(&0_u32.to_le_bytes()); // partition_len
        bytes.extend_from_slice(&0_u32.to_le_bytes()); // plan_len
        assert!(matches!(
            RunJoinReply::decode(&bytes),
            Err(JoinRejection::Limit)
        ));
        bytes[8..12].copy_from_slice(&0_u32.to_le_bytes());
        bytes[12..16].copy_from_slice(&u32::MAX.to_le_bytes()); // partition_len
        assert!(matches!(
            RunJoinReply::decode(&bytes),
            Err(JoinRejection::Limit)
        ));
        bytes[12..16].copy_from_slice(&0_u32.to_le_bytes());
        bytes[16..20].copy_from_slice(&u32::MAX.to_le_bytes()); // plan_len
        assert!(matches!(
            RunJoinReply::decode(&bytes),
            Err(JoinRejection::Limit)
        ));
        bytes[16..20].copy_from_slice(&0_u32.to_le_bytes());
        bytes.push(0);
        assert!(matches!(
            RunJoinReply::decode(&bytes),
            Err(JoinRejection::InvalidData)
        ));
        for length in 0..PREFIX_BYTES {
            assert!(RunJoinReply::decode(&bytes[..length]).is_err());
        }
    }

    /// The framed reply round-trips: the grant in the bounded header, the plan in
    /// the separately-bounded section, exact consumption of both, and the plan
    /// present exactly when the grant is.
    #[test]
    fn the_join_reply_round_trips_the_grant_header_and_plan_section() {
        use crate::distributed::credit::protocol::flow::{
            AuthoredRetention, CreditPeerPlan, NegotiatedFlow, SlotPolicy,
        };
        let run = credentialed_run();
        let inventory = aiperf_core::model::exchange::redact::SecretValues::new([
            "admission-benign-header-canary".into(),
        ]);
        let (partition, slots) = SecretFreeRun::extract_with_inventory(&run, &inventory).unwrap();
        let material = PrivateBootstrapMaterial::generate(TrustMode::Token, slots).unwrap();
        let plan = CreditPeerPlan {
            slot_policy: SlotPolicy::FixedResolved(std::num::NonZeroU32::new(1).unwrap()),
            phase_count: 1,
            retention: vec![AuthoredRetention::Unbounded],
        };
        let grant = NegotiatedFlow::base_grant(&plan, 4096).unwrap();
        let descriptor = CompatibilityDescriptor::for_run(
            BuildIdentity::current().unwrap(),
            local_join_capabilities().unwrap(),
            &partition,
        )
        .unwrap();
        let header = |grant| RunJoinHeader {
            admission: JoinReply {
                run_id: material.run_id(),
                member: MemberId::WorkerGroup(0),
                session_id: [0xff; 16],
                request_digest: [0xff; 32],
                incarnation: u64::MAX,
                trust: material.trust(),
            },
            compatibility: descriptor.clone(),
            artifact_channel: None,
            dataset_delivery: ControllerDatasetDelivery::Authored,
            streaming_capability: None,
            recorded_corpus_digest: None,
            credit_flow: grant,
            credit_command_sequence: 37,
            // A real run-global base map, so the round-trip proves the carrier a
            // cross-host worker group depends on, not just an empty default.
            phase_ordinal_bases: std::collections::BTreeMap::from([
                ("warmup".to_owned(), 0_u64),
                ("profiling".to_owned(), 100_u64),
            ]),
            phase_draw_bases: std::collections::BTreeMap::from([
                ("warmup".to_owned(), 0_u64),
                ("profiling".to_owned(), 100_u64),
            ]),
        };
        let reply = RunJoinReply {
            header: header(Some(grant.clone())),
            partition: partition.clone(),
            plan: Some(plan.clone()),
        };
        let decoded = RunJoinReply::decode(&reply.encode().unwrap()).unwrap();
        assert_eq!(decoded.header.credit_flow, Some(grant.clone()));
        assert_eq!(decoded.header.credit_command_sequence, 37);
        assert_eq!(decoded.plan, Some(plan.clone()));
        assert_eq!(
            decoded.header.phase_ordinal_bases,
            std::collections::BTreeMap::from([
                ("warmup".to_owned(), 0_u64),
                ("profiling".to_owned(), 100_u64),
            ]),
            "the run-global phase ordinal bases must survive the framed reply"
        );
        assert_eq!(
            decoded.header.phase_draw_bases,
            std::collections::BTreeMap::from([
                ("warmup".to_owned(), 0_u64),
                ("profiling".to_owned(), 100_u64),
            ]),
            "the independent sampler draw bases must survive the framed reply"
        );

        // A grant without a plan section (or vice versa) is not a valid frame.
        let grant_without_plan = RunJoinReply {
            header: header(Some(grant.clone())),
            partition: partition.clone(),
            plan: None,
        };
        assert!(grant_without_plan.encode().is_err());
        let plan_without_grant = RunJoinReply {
            header: header(None),
            partition: partition.clone(),
            plan: Some(plan.clone()),
        };
        assert!(plan_without_grant.encode().is_err());
    }

    #[test]
    fn a_credit_flow_binding_must_bind_and_validate_against_its_plan() {
        use crate::distributed::credit::protocol::flow::{
            AuthoredRetention, CreditPeerPlan, NegotiatedFlow, SlotPolicy,
        };
        let plan = CreditPeerPlan {
            slot_policy: SlotPolicy::FixedResolved(std::num::NonZeroU32::new(1).unwrap()),
            phase_count: 1,
            retention: vec![AuthoredRetention::Unbounded],
        };
        let grant = NegotiatedFlow::base_grant(&plan, 4096).unwrap();
        let binding = CreditFlowBinding {
            plan: plan.clone(),
            grant: grant.clone(),
        };
        assert!(binding.validate().is_ok());
        // A grant whose digest does not bind this plan is rejected.
        let other = CreditPeerPlan {
            slot_policy: SlotPolicy::FixedResolved(std::num::NonZeroU32::new(2).unwrap()),
            phase_count: 1,
            retention: vec![AuthoredRetention::Unbounded],
        };
        let mismatched = CreditFlowBinding {
            plan: other,
            grant: grant.clone(),
        };
        assert!(mismatched.validate().is_err());
        // A grant built for a different plan digest is rejected.
        let other_grant = NegotiatedFlow::base_grant(&mismatched.plan, 4096).unwrap();
        let rebound = CreditFlowBinding {
            plan: plan.clone(),
            grant: other_grant,
        };
        assert!(rebound.validate().is_err());
    }

    /// The plan section's 4MiB budget is independent of, and sufficient for, the
    /// largest phase inventory the 8MiB partition budget admits: each phase costs
    /// the partition far more JSON bytes than its one retention entry costs the
    /// plan. Derived from the actual serializers, not estimates.
    #[test]
    fn the_plan_budget_covers_a_partition_sized_phase_inventory() {
        use crate::distributed::credit::protocol::flow::{
            AuthoredRetention, CreditPeerPlan, SlotPolicy,
        };
        use crate::distributed::join::mac::MAX_JOIN_REPLY_PAYLOAD_BYTES;
        use aiperf_core::config::model::phase::{Phase, PhaseCommon, PhaseKind};
        // Empty names, absent optional fields, zero scalars and true booleans
        // are the shortest encodings. Measure every actual typed phase kind;
        // the exhaustive match makes a new variant require a proof update.
        let common: PhaseCommon = serde_json::from_value(serde_json::json!({
            "name": "", "exclude_from_results": true, "seamless": true
        }))
        .unwrap();
        let kinds = [
            PhaseKind::Concurrency { concurrency: 0 },
            PhaseKind::Poisson {
                rate: 0.0,
                concurrency: None,
            },
            PhaseKind::Gamma {
                rate: 0.0,
                concurrency: None,
                smoothness: None,
            },
            PhaseKind::Constant {
                rate: 0.0,
                concurrency: None,
            },
            PhaseKind::UserCentric {
                rate: 0.0,
                users: 0,
                concurrency: None,
            },
            PhaseKind::FixedSchedule {
                auto_offset: true,
                start_offset: None,
                end_offset: None,
                concurrency: None,
            },
            PhaseKind::SourcePaced { concurrency: None },
            PhaseKind::NeymanScott {
                rate: 0.0,
                concurrency: None,
                cluster_size: 0.0,
                cluster_span: 0.0,
            },
            PhaseKind::BartlettLewis {
                rate: 0.0,
                concurrency: None,
                cluster_size: 0.0,
                cluster_span: 0.0,
            },
            PhaseKind::Cox {
                rate: 0.0,
                concurrency: None,
                intensity_shape: 0.0,
                intensity_interval: 0.0,
            },
        ];
        let min_phase_json = kinds
            .into_iter()
            .map(|kind| {
                let expected = match &kind {
                    PhaseKind::Concurrency { .. } => 92,
                    PhaseKind::Poisson { .. } => 83,
                    PhaseKind::NeymanScott { .. } => 126,
                    PhaseKind::BartlettLewis { .. } => 128,
                    PhaseKind::Cox { .. } => 126,
                    PhaseKind::Gamma { .. } => 81,
                    PhaseKind::Constant { .. } => 84,
                    PhaseKind::UserCentric { .. } => 98,
                    PhaseKind::FixedSchedule { .. } => 98,
                    PhaseKind::SourcePaced { .. } => 77,
                };
                let phase = Phase {
                    common: common.clone(),
                    kind,
                };
                let bytes = serde_json::to_vec(&phase).unwrap();
                assert_eq!(bytes.len(), expected, "phase minimum changed: {phase:?}");
                bytes.len()
            })
            .min()
            .unwrap();
        // `source_paced` is the shortest kind: it carries the common block and
        // its `type` tag only, no rate, no concurrency and no offsets.
        assert_eq!(min_phase_json, 77);
        // The real per-entry retention cost at its maximum (Finite(u64::MAX)).
        let max_retention_entry = rmp_serde::to_vec_named(&AuthoredRetention::Finite(u64::MAX))
            .unwrap()
            .len();
        // The partition must carry `max_phases` phases (each >= min_phase_json);
        // the plan carries one retention entry per phase. The worst-case plan
        // (the larger AUTO slot policy + every entry maximal) must fit its budget.
        let max_phases = MAX_RUN_BYTES / min_phase_json;
        let worst = CreditPeerPlan {
            slot_policy: SlotPolicy::AutoPeerDeclared {
                min: std::num::NonZeroU32::new(u32::MAX).unwrap(),
                max: std::num::NonZeroU32::new(u32::MAX).unwrap(),
            },
            phase_count: max_phases as u32,
            retention: vec![AuthoredRetention::Finite(u64::MAX); max_phases],
        };
        let encoded = rmp_serde::to_vec_named(&worst).unwrap().len();
        assert!(
            encoded <= MAX_PLAN_BYTES,
            "worst-case plan ({encoded} bytes: {max_phases} phases x {max_retention_entry}B entry, partition floor {min_phase_json}B) exceeds the {MAX_PLAN_BYTES}-byte plan budget"
        );
        // This is a unary RESPONSE, not an AM request with a handler name.
        // Velo common/responses::encode_response_header uses 16-byte response id,
        // one outcome byte, u16 headers length and at most u16::MAX header bytes.
        // Reserve even that full optional-header allowance plus actual MAC bytes.
        // tcp/framing::validate_lengths_limit checks header+payload <=16MiB;
        // its 11-byte framing preamble is outside that limit (UDS uses the same codec).
        let response_header_bound =
            size_of::<u128>() + 1 + size_of::<u16>() + usize::from(u16::MAX);
        let sealed_reply_bound =
            MAX_JOIN_REPLY_PAYLOAD_BYTES + crate::distributed::join::mac::MAC_FRAME_HEADER_BYTES;
        assert!(
            response_header_bound + sealed_reply_bound
                <= crate::distributed::join::mac::TERMINAL_TRANSPORT_FRAME_BYTES,
            "full join reply and maximum response headers exceed the TCP/UDS frame ceiling"
        );
    }

    #[test]
    fn prepare_rejects_an_incomplete_or_invalid_credit_flow_map() {
        use crate::distributed::credit::protocol::flow::{
            AuthoredRetention, CreditPeerPlan, NegotiatedFlow, SlotPolicy,
        };
        let run = credentialed_run();
        let inventory = aiperf_core::model::exchange::redact::SecretValues::new([
            "admission-benign-header-canary".into(),
        ]);
        let (projection, slots) = SecretFreeRun::extract_with_inventory(&run, &inventory).unwrap();
        let material = PrivateBootstrapMaterial::generate(TrustMode::Token, slots).unwrap();
        let guard = AdmittedSessionGuard::controller(TrustMode::Token, 2).unwrap();
        let plan = CreditPeerPlan {
            slot_policy: SlotPolicy::FixedResolved(std::num::NonZeroU32::new(1).unwrap()),
            phase_count: 1,
            retention: vec![AuthoredRetention::Unbounded],
        };
        let binding = |plan: &CreditPeerPlan| CreditFlowBinding {
            plan: plan.clone(),
            grant: NegotiatedFlow::base_grant(plan, 4096).unwrap(),
        };
        let resources = |credit_flows| AdmissionResources {
            phaser: crate::distributed::phaser::Phaser::with_planned_membership(2),
            registrar: None,
            dataset_delivery: ControllerDatasetDelivery::Authored,
            streaming_capability: None,
            recorded_corpus_digest: None,
            credit_flows,
            registered: Arc::new(tokio::sync::Notify::new()),
            replaced_incarnations: ReplacedIncarnations::default(),
            phase_ordinal_bases: Default::default(),
            phase_draw_bases: Default::default(),
        };
        // A short map leaves a member unbound: prepare rejects it.
        assert!(
            ControllerAdmission::prepare(
                &material,
                &projection,
                vec![projection.clone(), projection.clone()],
                Arc::clone(&guard),
                resources(Some(vec![binding(&plan)].into_boxed_slice())),
            )
            .is_err(),
            "a short credit-flow map must fail the whole prepare"
        );
        // A grant that does not bind its plan is rejected at prepare.
        let wrong_plan = CreditPeerPlan {
            slot_policy: SlotPolicy::FixedResolved(std::num::NonZeroU32::new(2).unwrap()),
            phase_count: 1,
            retention: vec![AuthoredRetention::Unbounded],
        };
        let mismatched = CreditFlowBinding {
            plan: wrong_plan,
            grant: NegotiatedFlow::base_grant(&plan, 4096).unwrap(),
        };
        assert!(
            ControllerAdmission::prepare(
                &material,
                &projection,
                vec![projection.clone(), projection.clone()],
                Arc::clone(&guard),
                resources(Some(vec![binding(&plan), mismatched].into_boxed_slice())),
            )
            .is_err(),
            "a binding whose grant does not bind its plan must fail prepare"
        );
        // A complete, valid map prepares — and advertises the credit-flow
        // contract in the descriptor (so the worker requires the grant).
        let advertised = ControllerAdmission::prepare(
            &material,
            &projection,
            vec![projection.clone(), projection.clone()],
            guard,
            resources(Some(
                vec![binding(&plan), binding(&plan)].into_boxed_slice(),
            )),
        )
        .expect("a complete valid credit-flow map prepares");
        assert!(
            advertised.descriptor.credit_flow,
            "a prepared binding map must advertise the credit-flow contract"
        );

        // An unadvertised run (no bindings) must NOT declare the capability —
        // current production centralized runs admit without a grant.
        let unadvertised = ControllerAdmission::prepare(
            &PrivateBootstrapMaterial::generate(TrustMode::Token, {
                SecretFreeRun::extract_with_inventory(
                    &credentialed_run(),
                    &aiperf_core::model::exchange::redact::SecretValues::new([
                        "admission-benign-header-canary".into(),
                    ]),
                )
                .unwrap()
                .1
            })
            .unwrap(),
            &projection,
            vec![projection.clone()],
            AdmittedSessionGuard::controller(TrustMode::Token, 1).unwrap(),
            // One member: the shared resources closure plans two.
            AdmissionResources {
                phaser: crate::distributed::phaser::Phaser::with_planned_membership(1),
                registrar: None,
                dataset_delivery: ControllerDatasetDelivery::Authored,
                streaming_capability: None,
                recorded_corpus_digest: None,
                credit_flows: None,
                registered: Arc::new(tokio::sync::Notify::new()),
                replaced_incarnations: ReplacedIncarnations::default(),
                phase_ordinal_bases: Default::default(),
                phase_draw_bases: Default::default(),
            },
        )
        .expect("unadvertised run prepares");
        assert!(
            !unadvertised.descriptor.credit_flow,
            "an unadvertised run must not declare the credit-flow contract"
        );

        // A header whose largest encoding exceeds the bounded budget is
        // rejected at prepare, not at a partial join admit.
        let oversized = ControllerAdmission::prepare(
            &material,
            &projection,
            vec![projection.clone()],
            AdmittedSessionGuard::controller(TrustMode::Token, 1).unwrap(),
            AdmissionResources {
                phaser: crate::distributed::phaser::Phaser::with_planned_membership(1),
                registrar: None,
                dataset_delivery: ControllerDatasetDelivery::Authored,
                // A capability payload larger than the bounded header must be
                // caught at prepare.
                streaming_capability: Some(vec![0xAB; MAX_HEADER_BYTES]),
                recorded_corpus_digest: None,
                credit_flows: Some(
                    vec![CreditFlowBinding {
                        plan: plan.clone(),
                        grant: NegotiatedFlow::base_grant(&plan, 4096).unwrap(),
                    }]
                    .into_boxed_slice(),
                ),
                registered: Arc::new(tokio::sync::Notify::new()),
                replaced_incarnations: ReplacedIncarnations::default(),
                phase_ordinal_bases: Default::default(),
                phase_draw_bases: Default::default(),
            },
        );
        assert!(
            matches!(oversized, Err(JoinRejection::Limit)),
            "an oversized full header must fail prepare, not a partial join"
        );

        // The probe must size the WORST-case encoding (MessagePack encodes
        // u8 >= 128 as two bytes), not zero placeholders: build the same
        // header with zero vs all-0xff fixed fields and choose a capability
        // length that fits only under zero placeholders.
        let probe_len = |member: MemberId,
                         session_id: [u8; 16],
                         request_digest: [u8; 32],
                         capability_len: usize| {
            rmp_serde::to_vec_named(&RunJoinHeader {
                admission: JoinReply {
                    run_id: material.run_id(),
                    member,
                    session_id,
                    request_digest,
                    incarnation: u64::MAX,
                    trust: material.trust(),
                },
                compatibility: advertised.descriptor.clone(),
                artifact_channel: None,
                dataset_delivery: ControllerDatasetDelivery::Authored,
                streaming_capability: Some(vec![0xAB; capability_len]),
                recorded_corpus_digest: None,
                // The bounded header carries only the grant; the plan section is
                // preflighted separately.
                credit_flow: Some(NegotiatedFlow::base_grant(&plan, 4096).unwrap()),
                credit_command_sequence: u64::MAX,
                phase_ordinal_bases: Default::default(),
                phase_draw_bases: Default::default(),
            })
            .unwrap()
            .len()
        };
        // Find the largest capability length whose zero-placeholder header
        // still fits the budget; the worst-case (all-0xff) header at that
        // length must overflow it.
        let base_zero = probe_len(MemberId::WorkerGroup(0), [0; 16], [0; 32], 0);
        let base_ff = probe_len(MemberId::WorkerGroup(u32::MAX), [0xff; 16], [0xff; 32], 0);
        assert!(
            base_ff > base_zero,
            "the worst-case encoding must be larger"
        );
        // 0xAB encodes as two bytes; search the last-fitting capability length.
        let mut capability_len = (MAX_HEADER_BYTES - base_zero) / 2;
        while probe_len(MemberId::WorkerGroup(0), [0; 16], [0; 32], capability_len)
            > MAX_HEADER_BYTES
        {
            capability_len -= 1;
        }
        assert!(
            probe_len(MemberId::WorkerGroup(0), [0; 16], [0; 32], capability_len)
                <= MAX_HEADER_BYTES
        );
        assert!(
            probe_len(
                MemberId::WorkerGroup(0),
                [0; 16],
                [0; 32],
                capability_len + 1
            ) > MAX_HEADER_BYTES
        );
        assert!(
            probe_len(
                MemberId::WorkerGroup(u32::MAX),
                [0xff; 16],
                [0xff; 32],
                capability_len
            ) > MAX_HEADER_BYTES,
            "the worst-case header must exceed the budget at the last-fitting length"
        );
        // One member (planned_membership(1)) with its single binding, so the
        // ONLY reason prepare can reject is the header size.
        let oversized_resources = AdmissionResources {
            phaser: crate::distributed::phaser::Phaser::with_planned_membership(1),
            registrar: None,
            dataset_delivery: ControllerDatasetDelivery::Authored,
            streaming_capability: Some(vec![0xAB; capability_len]),
            recorded_corpus_digest: None,
            credit_flows: Some(
                vec![CreditFlowBinding {
                    plan: plan.clone(),
                    grant: NegotiatedFlow::base_grant(&plan, 4096).unwrap(),
                }]
                .into_boxed_slice(),
            ),
            registered: Arc::new(tokio::sync::Notify::new()),
            replaced_incarnations: ReplacedIncarnations::default(),
            phase_ordinal_bases: Default::default(),
            phase_draw_bases: Default::default(),
        };
        let rejected = ControllerAdmission::prepare(
            &material,
            &projection,
            vec![projection.clone()],
            AdmittedSessionGuard::controller(TrustMode::Token, 1).unwrap(),
            oversized_resources,
        );
        assert!(
            matches!(rejected, Err(JoinRejection::Limit)),
            "a header that only fits under zero placeholders must fail prepare"
        );
    }

    /// Closure evidence: the ACTUAL local
    /// admission retains a NEWLY injected credential — absent from the original
    /// bootstrap slots — in the restored run and in the returned admission
    /// inventory. Token mode only; the existing both-modes test covers the
    /// bootstrap-inventory case. Process-global env is set only in the
    /// re-executed child's environment (shared isolation helper).
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn actual_host_admission_retains_independently_injected_credential() {
        use crate::distributed::transport::connect::{
            BindSpec, build_velo, connect_controller_until,
        };

        // Process-global injection happens only in the re-executed child's
        // environment via the shared isolation helper (path-included from
        // `aiperf_test_support::isolation`); the parent process never sets it,
        // so no lock/restore is needed here.
        if crate::distributed::test_isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(actual_host_admission_retains_independently_injected_credential)
            ),
            &[
                (
                    crate::distributed::endpoint_credentials::INJECTED_API_KEY,
                    Some("injected-fresh-canary"),
                ),
                // Clear every competing ambient credential input so the child
                // is hermetic: an inherited slot bundle would take precedence
                // over the injected key, and malformed inherited headers/URLs
                // would fail parsing before the intended fixture is reached.
                (
                    crate::distributed::endpoint_credentials::INJECTED_SECRET_SLOTS,
                    None,
                ),
                (
                    crate::distributed::endpoint_credentials::INJECTED_HEADERS,
                    None,
                ),
                (
                    crate::distributed::endpoint_credentials::INJECTED_ENDPOINT_URLS,
                    None,
                ),
                (
                    crate::distributed::endpoint_credentials::API_KEY_ALIAS,
                    None,
                ),
            ],
        ) {
            return;
        }

        let mut run = credentialed_run();
        let endpoint = run.cfg.endpoint.as_mut().unwrap();
        endpoint.api_key = Some(aiperf_core::model::exchange::redact::REDACTED_VALUE.into());
        endpoint.headers.remove("X-Tenant");
        // The platform projection declares the slot with NO value in the
        // bootstrap slots; only the environment injection can fill it.
        let (projection, slots) = SecretFreeRun::extract_platform(&run).unwrap();
        assert!(slots.secret_values().is_empty());
        let material = PrivateBootstrapMaterial::generate(TrustMode::Token, slots.clone()).unwrap();
        let worker_material = material.for_worker(slots).unwrap();
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let coordinate = format!("tcp://{}", listener.local_addr().unwrap());
        let server = build_velo(BindSpec::TcpListener(listener)).await.unwrap();
        let guard = AdmittedSessionGuard::controller(TrustMode::Token, 1).unwrap();
        let state = ControllerAdmission::prepare(
            &material,
            &projection,
            vec![projection.clone()],
            Arc::clone(&guard),
            AdmissionResources {
                phaser: crate::distributed::phaser::Phaser::with_planned_membership(1),
                registrar: None,
                dataset_delivery: ControllerDatasetDelivery::Authored,
                streaming_capability: None,
                recorded_corpus_digest: None,
                credit_flows: None,
                registered: Arc::new(tokio::sync::Notify::new()),
                replaced_incarnations: ReplacedIncarnations::default(),
                phase_ordinal_bases: Default::default(),
                phase_draw_bases: Default::default(),
            },
        )
        .unwrap();
        state.install(&server).unwrap();
        let worker = build_velo(BindSpec::TcpLoopback).await.unwrap();
        let connected = connect_controller_until(
            &worker,
            &coordinate,
            RegistrationDeadline::after(Duration::from_secs(3)),
        )
        .await
        .unwrap();
        let worker_guard = AdmittedSessionGuard::worker(TrustMode::Token, 0).unwrap();
        let mut startup = crate::distributed::startup::AdmissionStartup::default();
        let restored = join_worker(
            &worker,
            &connected,
            &worker_material,
            &worker_guard,
            None,
            RegistrationDeadline::after(Duration::from_secs(3)),
            &mut startup,
        )
        .await
        .unwrap();
        let endpoint = restored.run.cfg.endpoint.as_ref().unwrap();
        assert_eq!(endpoint.api_key.as_deref(), Some("injected-fresh-canary"));
        assert!(
            restored
                .secret_values
                .contains_text("injected-fresh-canary"),
            "admission must retain the newly injected credential in the returned inventory"
        );
        assert!(!format!("{:?}", restored.secret_values).contains("injected-fresh-canary"));
        assert_eq!(state.ledger.admitted_count(), 1);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn no_channel_admission_uses_the_controller_local_source_without_fetching() {
        use crate::distributed::transport::connect::{
            BindSpec, build_velo, connect_controller_until,
        };

        if crate::distributed::test_isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(no_channel_admission_uses_the_controller_local_source_without_fetching)
            ),
            &[
                (
                    crate::distributed::endpoint_credentials::INJECTED_API_KEY,
                    None,
                ),
                (
                    crate::distributed::endpoint_credentials::INJECTED_SECRET_SLOTS,
                    None,
                ),
                (
                    crate::distributed::endpoint_credentials::INJECTED_HEADERS,
                    None,
                ),
                (
                    crate::distributed::endpoint_credentials::INJECTED_ENDPOINT_URLS,
                    None,
                ),
                (
                    crate::distributed::endpoint_credentials::INJECTED_DATASET_URLS,
                    None,
                ),
                (
                    crate::distributed::endpoint_credentials::API_KEY_ALIAS,
                    None,
                ),
            ],
        ) {
            return;
        }

        let directory = tempfile::tempdir().expect("controller source fixture");
        let local_path = directory
            .path()
            .canonicalize()
            .unwrap()
            .join("materialized.jsonl");
        std::fs::write(
            &local_path,
            b"{\"timestamp\":1,\"input\":\"controller-bytes\"}\n",
        )
        .expect("materialized source");
        let origin = std::net::TcpListener::bind("127.0.0.1:0").expect("origin listener");
        origin.set_nonblocking(true).expect("nonblocking origin");
        let remote = format!(
            "http://{}/data.jsonl?X-Amz-Signature=origin-canary",
            origin.local_addr().unwrap()
        );
        let mut run = credentialed_run();
        run.cfg.datasets = Some(vec![
            serde_json::from_value(serde_json::json!({
                "type": "file", "format": "mooncake_trace", "sampling": "sequential",
                "path": remote, "options": {}
            }))
            .expect("remote dataset"),
        ]);
        run.cfg.input_config_datasets.insert(
            0,
            aiperf_core::config::model::config::InputConfigDataset {
                name: Some("main".into()),
                path: Some(std::path::PathBuf::from(remote)),
            },
        );
        for filter_dataset_slots in [false, true] {
            let (projection, slots) = SecretFreeRun::extract_platform(&run).unwrap();
            let material =
                PrivateBootstrapMaterial::generate(TrustMode::Token, slots.clone()).unwrap();
            let worker_material = if filter_dataset_slots {
                material
                    .for_worker(slots.without_dataset_credentials())
                    .unwrap()
            } else {
                material.for_worker(slots).unwrap()
            };
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let coordinate = format!("tcp://{}", listener.local_addr().unwrap());
            let server = build_velo(BindSpec::TcpListener(listener)).await.unwrap();
            let guard = AdmittedSessionGuard::controller(TrustMode::Token, 1).unwrap();
            let state = ControllerAdmission::prepare(
                &material,
                &projection,
                vec![projection.clone()],
                Arc::clone(&guard),
                AdmissionResources {
                    phaser: crate::distributed::phaser::Phaser::with_planned_membership(1),
                    registrar: None,
                    dataset_delivery: ControllerDatasetDelivery::ControllerMaterialized {
                        direct_read: Some(local_path.clone()),
                        direct_read_sha256: Some(
                            "b8f2aa461a6280d7e0a5dda5a9c64acbacb682799204c918d478186ef207f874"
                                .to_owned(),
                        ),
                    },
                    streaming_capability: None,
                    recorded_corpus_digest: None,
                    credit_flows: None,
                    registered: Arc::new(tokio::sync::Notify::new()),
                    replaced_incarnations: ReplacedIncarnations::default(),
                    phase_ordinal_bases: Default::default(),
                    phase_draw_bases: Default::default(),
                },
            )
            .unwrap();
            state.install(&server).unwrap();
            let worker = build_velo(BindSpec::TcpLoopback).await.unwrap();
            let connected = connect_controller_until(
                &worker,
                &coordinate,
                RegistrationDeadline::after(Duration::from_secs(3)),
            )
            .await
            .unwrap();
            let worker_guard = AdmittedSessionGuard::worker(TrustMode::Token, 0).unwrap();
            let mut startup = crate::distributed::startup::AdmissionStartup::default();
            let restored = join_worker(
                &worker,
                &connected,
                &worker_material,
                &worker_guard,
                None,
                RegistrationDeadline::after(Duration::from_secs(3)),
                &mut startup,
            )
            .await
            .unwrap();
            assert_eq!(
                restored.header.dataset_delivery,
                ControllerDatasetDelivery::ControllerMaterialized {
                    direct_read: Some(local_path.clone()),
                    direct_read_sha256: Some(
                        "b8f2aa461a6280d7e0a5dda5a9c64acbacb682799204c918d478186ef207f874"
                            .to_owned()
                    ),
                }
            );
            let aiperf_core::config::model::dataset::Dataset::File(file) =
                &restored.run.cfg.datasets.as_ref().unwrap()[0]
            else {
                panic!("file dataset")
            };
            let path = file.path.as_deref().expect("public dataset identity");
            assert!(
                path.contains("/data.jsonl?X-Amz-Signature=<redacted>"),
                "{path}"
            );
            assert!(!path.contains("origin-canary"));
            let (prepared_run, prepared_overrides) =
                crate::distributed::worker_group::prepare_worker_group_dataset(
                    restored.run.clone(),
                    &restored.header.dataset_delivery,
                    None,
                )
                .expect("actual direct-read consumer")
                .into_execution_parts();
            let prepared = prepared_overrides
                .dataset_for_preparation(
                    &prepared_run,
                    &prepared_run.cfg.datasets.as_ref().unwrap()[0].clone(),
                )
                .expect("prepared direct-read dataset");
            let aiperf_core::config::model::dataset::Dataset::File(prepared) = prepared else {
                panic!("prepared file dataset")
            };
            let private_path = std::path::PathBuf::from(prepared.path.as_deref().unwrap());
            assert_ne!(private_path, local_path);
            let retained = prepared_overrides.clone();
            drop(prepared_overrides);
            std::fs::write(&local_path, b"changed-after-verification").unwrap();
            assert_eq!(
                std::fs::read(&private_path).unwrap(),
                b"{\"timestamp\":1,\"input\":\"controller-bytes\"}\n"
            );
            drop(retained);
            assert!(
                !private_path.exists(),
                "last execution guard cleans the snapshot"
            );
            std::fs::write(
                &local_path,
                b"{\"timestamp\":1,\"input\":\"controller-bytes\"}\n",
            )
            .unwrap();
            assert!(
                origin.accept().is_err(),
                "the worker must not fetch the origin"
            );
            assert_eq!(state.ledger.admitted_count(), 1);
        }

        let stale = crate::distributed::worker_group::prepare_worker_group_dataset(
            run.clone(),
            &ControllerDatasetDelivery::ControllerMaterialized {
                direct_read: Some(local_path.clone()),
                direct_read_sha256: Some("0".repeat(64)),
            },
            None,
        )
        .err()
        .expect("a stale direct-read source must fail digest verification");
        assert!(
            format!("{stale:#}").contains("digest mismatch"),
            "{stale:#}"
        );

        let missing = directory.path().join("missing.jsonl");
        let unreadable = crate::distributed::worker_group::prepare_worker_group_dataset(
            run.clone(),
            &ControllerDatasetDelivery::ControllerMaterialized {
                direct_read: Some(missing),
                direct_read_sha256: Some("0".repeat(64)),
            },
            None,
        )
        .err()
        .expect("an unreadable direct-read source must refuse");
        assert!(
            unreadable
                .to_string()
                .contains("capturing controller direct-read source")
        );
        let no_route = crate::distributed::worker_group::prepare_worker_group_dataset(
            run,
            &ControllerDatasetDelivery::ControllerMaterialized {
                direct_read: None,
                direct_read_sha256: None,
            },
            None,
        )
        .err()
        .expect("materialized input without corpus or channel must refuse");
        assert!(no_route.to_string().contains("artifact channel"));
    }
}

#[cfg(feature = "test-util")]
#[doc(hidden)]
pub mod probe;
