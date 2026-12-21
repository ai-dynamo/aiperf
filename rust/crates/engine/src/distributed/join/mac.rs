// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Nonce-bound BLAKE3 PSK proofs and directional authenticated replay windows.
//!
//! The run PSK never appears in a MAC join DTO. This does not encrypt frames or
//! isolate mutually distrusting holders of the same PSK. Each process derives
//! its session identity from the run token, run id, and member — stable over
//! retries and process restarts — and mints a random client nonce, retaining
//! both for exact retries. The controller's keyed nonce is deterministic per
//! complete request, permitting stateless challenges and the same session keys
//! after a lost admission reply.

use std::fmt;

use serde::{Deserialize, Serialize};

use super::{
    JoinAuthority, JoinRejection, JoinRequest, RunToken, TrustMode, VerifiedJoin, constant_time_eq,
    decode_bounded, encode_bounded,
};

mod streams;

pub use streams::{
    MAC_FRAME_HEADER_BYTES, MAX_JOIN_REPLY_PAYLOAD_BYTES, MAX_MAC_PAYLOAD_BYTES,
    MAX_TERMINAL_PARTITION_PAYLOAD_BYTES, MacChannels, MacFrame, MacPurpose, MacPurposeReceiver,
    MacPurposeSender, REPLAY_WINDOW, SessionSide, TERMINAL_TRANSPORT_FRAME_BYTES,
};

/// Authenticated controller challenge; contains no token or derived key.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MacChallenge {
    /// Keyed controller nonce bound to the complete join request.
    pub controller_nonce: [u8; 32],
    /// Domain-separated proof that the controller holds the PSK.
    pub controller_proof: [u8; 32],
}
impl MacChallenge {
    /// Strict bounded wire decoding.
    pub fn decode(bytes: &[u8]) -> Result<Self, JoinRejection> {
        decode_bounded(bytes)
    }
    /// Bounded wire encoding.
    pub fn encode(&self) -> Result<Vec<u8>, JoinRejection> {
        encode_bounded(self)
    }

    /// Verify the controller proof before producing a client proof and keys.
    /// The request baseline must already be privately delivered and checked by
    /// the caller; the challenge never establishes a compatibility baseline.
    pub fn respond(
        &self,
        token: &RunToken,
        request: &JoinRequest,
    ) -> Result<(MacProof, SessionKeys), JoinRejection> {
        if request.trust != TrustMode::Mac {
            return Err(JoinRejection::TrustMismatch);
        }
        request.compatibility.check(&request.compatibility)?;
        request.registration_binding.validate()?;
        if request.client_nonce == [0; 32] || request.session_id == [0; 16] {
            return Err(JoinRejection::InvalidData);
        }
        let digest = request.digest()?;
        let expected = tag(
            token,
            "aiperf.join.mac.controller-proof.v1",
            &digest,
            &self.controller_nonce,
        );
        if !constant_time_eq(&expected, &self.controller_proof) {
            return Err(JoinRejection::Authentication);
        }
        let proof = MacProof {
            client_proof: tag(
                token,
                "aiperf.join.mac.client-proof.v1",
                &digest,
                &self.controller_nonce,
            ),
        };
        Ok((
            proof,
            SessionKeys::derive(token, &digest, &self.controller_nonce),
        ))
    }
}

/// Client proof over both nonces and the exact request; never a plaintext PSK.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MacProof {
    /// Domain-separated keyed transcript digest.
    pub client_proof: [u8; 32],
}
impl MacProof {
    /// Strict bounded wire decoding.
    pub fn decode(bytes: &[u8]) -> Result<Self, JoinRejection> {
        decode_bounded(bytes)
    }

    /// Bounded wire encoding.
    pub fn encode(&self) -> Result<Vec<u8>, JoinRejection> {
        encode_bounded(self)
    }
}

impl JoinAuthority {
    /// Construct an authenticated request-bound challenge without reserving any
    /// roster or route state. Retrying the same request gives identical material.
    pub fn mac_challenge(&self, request: &JoinRequest) -> Result<MacChallenge, JoinRejection> {
        self.validate(request)?;
        if self.trust != TrustMode::Mac {
            return Err(JoinRejection::TrustMismatch);
        }
        let digest = request.digest()?;
        let nonce = tag(
            &self.token,
            "aiperf.join.mac.controller-nonce.v1",
            &digest,
            &request.client_nonce,
        );
        Ok(MacChallenge {
            controller_nonce: nonce,
            controller_proof: tag(
                &self.token,
                "aiperf.join.mac.controller-proof.v1",
                &digest,
                &nonce,
            ),
        })
    }

    /// Check the challenge and client proof against this controller's PSK and
    /// baseline before producing any membership authority or directional keys.
    pub fn authenticate_mac(
        &self,
        request: JoinRequest,
        challenge: &MacChallenge,
        proof: &MacProof,
    ) -> Result<(VerifiedJoin, SessionKeys), JoinRejection> {
        let expected = self.mac_challenge(&request)?;
        if !constant_time_eq(&expected.controller_nonce, &challenge.controller_nonce)
            || !constant_time_eq(&expected.controller_proof, &challenge.controller_proof)
        {
            return Err(JoinRejection::Authentication);
        }
        let digest = request.digest()?;
        let expected_proof = tag(
            &self.token,
            "aiperf.join.mac.client-proof.v1",
            &digest,
            &challenge.controller_nonce,
        );
        if !constant_time_eq(&expected_proof, &proof.client_proof) {
            return Err(JoinRejection::Authentication);
        }
        let keys = SessionKeys::derive(&self.token, &digest, &challenge.controller_nonce);
        Ok((self.verified(request)?, keys))
    }
}
fn tag(token: &RunToken, domain: &str, request_digest: &[u8; 32], nonce: &[u8; 32]) -> [u8; 32] {
    let key = token.derive_key(domain);
    let mut hasher = blake3::Hasher::new_keyed(&key);
    hasher.update(request_digest);
    hasher.update(nonce);
    *hasher.finalize().as_bytes()
}

/// Redacted directional session keys. Not serializable.
pub struct SessionKeys {
    worker_to_controller: [u8; 32],
    controller_to_worker: [u8; 32],
}
impl fmt::Debug for SessionKeys {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("SessionKeys(<redacted>)")
    }
}
impl SessionKeys {
    fn derive(token: &RunToken, digest: &[u8; 32], nonce: &[u8; 32]) -> Self {
        Self {
            worker_to_controller: tag(
                token,
                "aiperf.session.mac.worker-to-controller.v1",
                digest,
                nonce,
            ),
            controller_to_worker: tag(
                token,
                "aiperf.session.mac.controller-to-worker.v1",
                digest,
                nonce,
            ),
        }
    }
    /// Consume once per admitted session. Keep the resulting purpose handles
    /// across exact retries and reconnects so counters and replay state survive.
    pub fn into_channels(self, side: SessionSide) -> MacChannels {
        MacChannels::new(self, side)
    }
}
