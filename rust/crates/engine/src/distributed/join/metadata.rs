// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Stateless authenticated startup metadata, before any committed admission.
//!
//! The launcher delivers only run identity, trust and PSK privately. The ready
//! controller offers its own immutable descriptor over the existing session;
//! workers never need a user-prepared descriptor or access to the run envelope.
//! Both directions authenticate the complete transcript, including rejections.
//! Exact retries are idempotent. No membership, route, artifact, quorum or MAC
//! frame counter is changed here, and no per-client controller state is retained.
//!
//! This does not encrypt metadata or protect against another holder of the PSK.
//! In token mode the later join still discloses the token on a trusted network;
//! authenticating startup metadata does not upgrade that mode's threat model.

use std::fmt;

use rand::TryRngCore;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use super::{
    BuildIdentity, CompatibilityDescriptor, JOIN_VERSION, JoinAuthority, JoinRejection,
    JoinRequest, MemberId, RUN_PROTOCOL_VERSION, RunToken, TrustMode, constant_time_eq,
    decode_bounded, encode_bounded,
};

/// Strict pre-admission worker identity. Contains neither a config digest nor PSK.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BootstrapHello {
    /// Launcher-delivered public identity of this run.
    pub run_id: [u8; 16],
    /// Planned role, checked without reserving its membership slot.
    pub member: MemberId,
    /// Derived run-bound identity of this member, stable over retries and
    /// process restarts (see `session_identity`); never minted at random.
    pub session_id: [u8; 16],
    /// Random worker nonce, retained through final join and retries. Minted per
    /// process: it, not the session id, freshens MAC keys and discriminates the
    /// retry bytes of a restarted incarnation.
    pub client_nonce: [u8; 32],
    /// Exact launcher-selected mode; never inferred from a reply.
    pub trust: TrustMode,
    /// Worker's supported join version.
    pub join_version: u16,
    /// Worker's supported native run protocol version.
    pub run_protocol_version: u16,
    /// Worker's own embedded executable identity, not a copied controller stamp.
    pub build: BuildIdentity,
    /// Worker's own declared capabilities.
    pub capabilities: u64,
    /// Connection peers and optional artifact capability, fixed before startup.
    pub registration_binding: super::binding::RegistrationBinding,
    /// Domain-separated PSK proof over every preceding field.
    pub worker_proof: [u8; 32],
}
impl BootstrapHello {
    /// Create once at process startup using its own executable identity.
    pub fn current(
        run_id: [u8; 16],
        member: MemberId,
        trust: TrustMode,
        capabilities: u64,
        token: &RunToken,
        registration_binding: super::binding::RegistrationBinding,
    ) -> Result<Self, JoinRejection> {
        Self::new(
            run_id,
            member,
            trust,
            BuildIdentity::current()?,
            capabilities,
            token,
            registration_binding,
        )
    }

    /// Create with an explicit executable stamp; deterministic tests can supply
    /// fixture stamps. Production callers must report their own embedded stamp.
    pub fn new(
        run_id: [u8; 16],
        member: MemberId,
        trust: TrustMode,
        build: BuildIdentity,
        capabilities: u64,
        token: &RunToken,
        registration_binding: super::binding::RegistrationBinding,
    ) -> Result<Self, JoinRejection> {
        let session_id = session_identity(token, &run_id, &member);
        let mut client_nonce = [0; 32];
        rand::rngs::OsRng
            .try_fill_bytes(&mut client_nonce)
            .map_err(|_| JoinRejection::Authentication)?;
        let mut hello = Self {
            run_id,
            member,
            session_id,
            client_nonce,
            trust,
            join_version: JOIN_VERSION,
            run_protocol_version: RUN_PROTOCOL_VERSION,
            build,
            capabilities,
            registration_binding,
            worker_proof: [0; 32],
        };
        hello.validate_local()?;
        hello.worker_proof = hello.proof(token)?;
        Ok(hello)
    }

    /// Bounded strict wire encoding; it never carries endpoint or bootstrap secrets.
    pub fn encode(&self) -> Result<Vec<u8>, JoinRejection> {
        encode_bounded(self)
    }
    /// Enforce the byte bound before strict decoding. Decoding is not authentication.
    pub fn decode(bytes: &[u8]) -> Result<Self, JoinRejection> {
        decode_bounded(bytes)
    }

    fn proof(&self, token: &RunToken) -> Result<[u8; 32], JoinRejection> {
        // A zero proof field defines the fixed signed transcript, not optional data.
        let mut transcript = self.clone();
        transcript.worker_proof = [0; 32];
        Ok(proof(
            token,
            "aiperf.join.bootstrap.hello.v1",
            &encode_bounded(&transcript)?,
            &[],
        ))
    }
    fn validate_local(&self) -> Result<(), JoinRejection> {
        if self.run_id == [0; 16] || self.session_id == [0; 16] || self.client_nonce == [0; 32] {
            return Err(JoinRejection::InvalidData);
        }
        self.registration_binding.validate()?;
        self.build.validate()?;
        if self.join_version != JOIN_VERSION || self.run_protocol_version != RUN_PROTOCOL_VERSION {
            return Err(JoinRejection::ProtocolMismatch);
        }
        Ok(())
    }
}

/// Authenticated terminal startup denial. Values contain no peer-supplied strings.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Error, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BootstrapRejection {
    /// Run identity differs from the ready controller.
    #[error("bootstrap belongs to a different run; check launcher/deployment ownership")]
    RunMismatch,
    /// Launcher-selected trust policy differs from the controller.
    #[error(
        "distributed trust mode differs; controller and workers must use the same launcher-selected mode"
    )]
    TrustMismatch,
    /// Native or join protocol versions differ.
    #[error("distributed protocol differs; use the same AIPerf build for controller and workers")]
    ProtocolMismatch,
    /// A source, lockfile or feature identity is unknown or different.
    #[error(
        "distributed build identity differs or is unknown; use the same AIPerf build and features for controller and workers"
    )]
    BuildMismatch,
    /// Declared capabilities differ.
    #[error(
        "distributed capabilities differ; use the same AIPerf build and execution capabilities"
    )]
    CapabilityMismatch,
    /// Role id is outside the immutable planned roster.
    #[error("worker is outside the planned membership; check launcher topology")]
    UnplannedMember,
    /// Same authenticated process was offered a different immutable baseline.
    #[error("controller metadata changed during startup; restart the distributed run")]
    ConfigMismatch,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(
    tag = "status",
    content = "reason",
    rename_all = "snake_case",
    deny_unknown_fields
)]
enum OfferStatus {
    Ready,
    Rejected(BootstrapRejection),
}
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct OfferBody {
    hello: BootstrapHello,
    controller_run_id: [u8; 16],
    trust: TrustMode,
    compatibility: CompatibilityDescriptor,
    partition_digest: [u8; 32],
    status: OfferStatus,
}

/// Unverified, bounded controller offer or typed denial. Authenticate with
/// [`BootstrapClient::accept`] before acting on any field or remote rejection.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BootstrapOffer {
    body: OfferBody,
    controller_nonce: [u8; 32],
    controller_proof: [u8; 32],
}
impl BootstrapOffer {
    /// Bounded wire encoding.
    pub fn encode(&self) -> Result<Vec<u8>, JoinRejection> {
        encode_bounded(self)
    }
    /// Bounded strict wire decoding; malformed/unknown status is NOT a trusted denial.
    pub fn decode(bytes: &[u8]) -> Result<Self, JoinRejection> {
        decode_bounded(bytes)
    }
}

/// Distinguishes untrusted network input from an authenticated controller denial.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Error)]
pub enum BootstrapError {
    /// Ignore unauthenticated fatal/downgrade steering and retry within the one
    /// existing startup deadline; never reset that deadline on a bad response.
    #[error("bootstrap metadata is invalid or unauthenticated; retry within the startup deadline")]
    Unverified,
    /// A PSK-authenticated terminal denial with an actionable bounded diagnostic.
    #[error("{0}")]
    Rejected(BootstrapRejection),
}

/// One process's bounded startup state. Retain this through every metadata retry;
/// the first authenticated ready descriptor is frozen and never replaced.
pub struct BootstrapClient {
    hello: BootstrapHello,
    token: RunToken,
    frozen: Option<(JoinRequest, [u8; 32])>,
}
impl fmt::Debug for BootstrapClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BootstrapClient")
            .field("member", &self.hello.member)
            .field("is_frozen", &self.frozen.is_some())
            .finish_non_exhaustive()
    }
}
impl BootstrapClient {
    /// Automatic startup using this process's own embedded executable identity.
    pub fn current(
        run_id: [u8; 16],
        member: MemberId,
        trust: TrustMode,
        capabilities: u64,
        token: RunToken,
        registration_binding: super::binding::RegistrationBinding,
    ) -> Result<Self, JoinRejection> {
        let hello = BootstrapHello::current(
            run_id,
            member,
            trust,
            capabilities,
            &token,
            registration_binding,
        )?;
        Self::new(hello, token)
    }

    /// Retain the complete self-authored hello and privately delivered run PSK.
    pub fn new(hello: BootstrapHello, token: RunToken) -> Result<Self, JoinRejection> {
        hello.validate_local()?;
        if !constant_time_eq(&hello.worker_proof, &hello.proof(&token)?) {
            return Err(JoinRejection::Authentication);
        }
        Ok(Self {
            hello,
            token,
            frozen: None,
        })
    }
    /// Send these identical bytes on retry over the existing process session.
    pub fn hello(&self) -> &BootstrapHello {
        &self.hello
    }

    /// The frozen authenticated baseline, absent until the first ready offer.
    pub fn expected_descriptor(&self) -> Option<&CompatibilityDescriptor> {
        self.frozen
            .as_ref()
            .map(|(request, _)| &request.compatibility)
    }

    /// Per-member projection digest authenticated before any token disclosure.
    /// Check the final envelope against this frozen value, not a reply's claim.
    pub fn expected_partition_digest(&self) -> Option<[u8; 32]> {
        self.frozen.as_ref().map(|(_, digest)| *digest)
    }

    /// Recommended network boundary: malformed, oversized or unauthenticated
    /// replies cannot become a trusted terminal denial. Retry only until the
    /// existing startup deadline; a missing response is not successful startup.
    pub fn accept_bytes(&mut self, bytes: &[u8]) -> Result<JoinRequest, BootstrapError> {
        let offer = BootstrapOffer::decode(bytes).map_err(|_| BootstrapError::Unverified)?;
        self.accept(&offer)
    }

    /// Authenticate before interpreting a denial, checking compatibility or
    /// freezing the baseline. A replay for this exact hello is idempotent; one
    /// from another run/session/nonce is unverified and cannot steer startup.
    /// The returned request preserves this process's OWN build and identities.
    pub fn accept(&mut self, offer: &BootstrapOffer) -> Result<JoinRequest, BootstrapError> {
        let bytes = encode_bounded(&offer.body).map_err(|_| BootstrapError::Unverified)?;
        let expected = proof(
            &self.token,
            "aiperf.join.bootstrap.offer.v1",
            &bytes,
            &offer.controller_nonce,
        );
        if !constant_time_eq(&expected, &offer.controller_proof) || offer.body.hello != self.hello {
            return Err(BootstrapError::Unverified);
        }
        if let OfferStatus::Rejected(reason) = offer.body.status {
            return Err(BootstrapError::Rejected(reason));
        }
        if offer.body.controller_run_id != self.hello.run_id {
            return Err(BootstrapError::Rejected(BootstrapRejection::RunMismatch));
        }
        if offer.body.trust != self.hello.trust {
            return Err(BootstrapError::Rejected(BootstrapRejection::TrustMismatch));
        }
        if let Some(reason) = compatibility_rejection(&self.hello, &offer.body.compatibility) {
            return Err(BootstrapError::Rejected(reason));
        }
        if offer.body.partition_digest == [0; 32] {
            return Err(BootstrapError::Unverified);
        }
        if let Some((frozen, digest)) = &self.frozen {
            if frozen.compatibility != offer.body.compatibility
                || *digest != offer.body.partition_digest
            {
                return Err(BootstrapError::Rejected(BootstrapRejection::ConfigMismatch));
            }
            return Ok(frozen.clone());
        }
        let mut compatibility = offer.body.compatibility.clone();
        compatibility.build = self.hello.build.clone();
        compatibility.capabilities = self.hello.capabilities;
        let request = JoinRequest {
            run_id: self.hello.run_id,
            member: self.hello.member,
            session_id: self.hello.session_id,
            client_nonce: self.hello.client_nonce,
            incarnation: 0,
            trust: self.hello.trust,
            registration_binding: self.hello.registration_binding,
            compatibility,
        };
        self.frozen = Some((request.clone(), offer.body.partition_digest));
        Ok(request)
    }
}

pub(super) fn offer(
    authority: &JoinAuthority,
    hello: &BootstrapHello,
    is_planned_member: bool,
    partition_digest: [u8; 32],
) -> Result<BootstrapOffer, JoinRejection> {
    if !constant_time_eq(&hello.worker_proof, &hello.proof(&authority.token)?) {
        return Err(JoinRejection::Authentication);
    }
    if hello.run_id == [0; 16] || hello.session_id == [0; 16] || hello.client_nonce == [0; 32] {
        return Err(JoinRejection::InvalidData);
    }
    hello.registration_binding.validate()?;
    let rejection = if hello.run_id != authority.run_id {
        Some(BootstrapRejection::RunMismatch)
    } else if hello.trust != authority.trust {
        Some(BootstrapRejection::TrustMismatch)
    } else if let Some(reason) = compatibility_rejection(hello, &authority.compatibility) {
        Some(reason)
    } else if !is_planned_member {
        Some(BootstrapRejection::UnplannedMember)
    } else {
        None
    };
    if rejection.is_none() && partition_digest == [0; 32] {
        return Err(JoinRejection::InvalidData);
    }
    let body = OfferBody {
        hello: hello.clone(),
        controller_run_id: authority.run_id,
        trust: authority.trust,
        compatibility: authority.compatibility.clone(),
        partition_digest,
        status: rejection.map_or(OfferStatus::Ready, OfferStatus::Rejected),
    };
    let bytes = encode_bounded(&body)?;
    let controller_nonce = proof(
        &authority.token,
        "aiperf.join.bootstrap.nonce.v1",
        &bytes,
        &[],
    );
    let controller_proof = proof(
        &authority.token,
        "aiperf.join.bootstrap.offer.v1",
        &bytes,
        &controller_nonce,
    );
    Ok(BootstrapOffer {
        body,
        controller_nonce,
        controller_proof,
    })
}

fn compatibility_rejection(
    hello: &BootstrapHello,
    expected: &CompatibilityDescriptor,
) -> Option<BootstrapRejection> {
    if hello.join_version != expected.join_version
        || hello.join_version != JOIN_VERSION
        || hello.run_protocol_version != expected.run_protocol_version
        || hello.run_protocol_version != RUN_PROTOCOL_VERSION
    {
        Some(BootstrapRejection::ProtocolMismatch)
    } else if hello.build.validate().is_err()
        || expected.build.validate().is_err()
        || hello.build != expected.build
    {
        Some(BootstrapRejection::BuildMismatch)
    } else if hello.capabilities != expected.capabilities {
        Some(BootstrapRejection::CapabilityMismatch)
    } else {
        None
    }
}
pub(super) fn proof(token: &RunToken, domain: &str, bytes: &[u8], nonce: &[u8]) -> [u8; 32] {
    let key = token.derive_key(domain);
    let mut hasher = blake3::Hasher::new_keyed(&key);
    hasher.update(&(bytes.len() as u64).to_le_bytes());
    hasher.update(bytes);
    hasher.update(nonce);
    *hasher.finalize().as_bytes()
}

/// Derive the run-bound session identity of one planned member from the run
/// token, run id and member. Every process incarnation of the same member
/// re-derives the same identity, so a restarted worker group reclaims its own
/// committed admission slot instead of conflicting with its dead predecessor. The derivation
/// is keyed by the run token, so only a holder of the run secret can present a
/// member's identity; a claimant presenting a DIFFERENT identity for a
/// committed slot is still refused as a conflicting claimant. The zero value
/// is cryptographically negligible and stays fail-closed in `validate_local`.
pub(super) fn session_identity(token: &RunToken, run_id: &[u8; 16], member: &MemberId) -> [u8; 16] {
    // Role byte 0 is the worker group; it stays in the preimage so every
    // derived session identity is unchanged.
    let MemberId::WorkerGroup(id) = member;
    let role = 0_u8;
    let mut preimage = Vec::with_capacity(16 + 1 + 4);
    preimage.extend_from_slice(run_id);
    preimage.push(role);
    preimage.extend_from_slice(&id.to_le_bytes());
    let digest = proof(token, "aiperf.join.session.v1", &preimage, &[]);
    let mut session_id = [0; 16];
    session_id.copy_from_slice(&digest[..16]);
    session_id
}

#[cfg(test)]
mod tests;
