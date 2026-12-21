// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Admission vocabulary shared by the controller, its workers and the
//! Kubernetes control plane: the trust policy, the bounded rejection reasons
//! and the run PSK, plus the secret-free run projection ([`projection`]).
//!
//! Token mode trusts the network; MAC mode authenticates messages, not their
//! confidentiality. The join handshake, MAC streams and metadata that use this
//! vocabulary stay with the distributed engine.

use std::fmt;

use rand::TryRngCore;
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub mod projection;

/// Bounded, redacted rejection reason. Never includes supplied values.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Error, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JoinRejection {
    /// Encoded data or a declared collection exceeds its limit.
    #[error("distributed join size limit exceeded")]
    Limit,
    /// A strict DTO failed to decode or contains an invalid field.
    #[error("invalid distributed join data")]
    InvalidData,
    /// The trust environment contains an unsupported or non-Unicode value.
    #[error("AIPERF_DISTRIBUTED_TRUST must be exactly token or mac")]
    InvalidTrust,
    /// The token is absent, non-Unicode, or not 128-bit hexadecimal.
    #[error("AIPERF_RUN_TOKEN must contain exactly 32 hexadecimal digits")]
    InvalidToken,
    /// Cryptographic admission proof failed.
    #[error("distributed join authentication failed")]
    Authentication,
    /// Trust modes differ; fallback is prohibited.
    #[error("distributed join trust mode mismatch; downgrade refused")]
    TrustMismatch,
    /// The run identity differs from the controller's plan.
    #[error("distributed join run identity mismatch")]
    RunMismatch,
    /// Join or engine protocol versions differ.
    #[error("distributed join protocol mismatch")]
    ProtocolMismatch,
    /// A full executable identity is missing or different. A process whose
    /// composition root installed no stamp, or an `aiperf` built without a valid
    /// `AIPERF_BUILD_SOURCE_ROOT` (unavailable provenance), is always refused.
    #[error(
        "distributed join build identity missing or mismatched (an aiperf built without a valid AIPERF_BUILD_SOURCE_ROOT has unavailable provenance and cannot join)"
    )]
    BuildMismatch,
    /// The declared capability set differs.
    #[error("distributed join capability mismatch")]
    CapabilityMismatch,
    /// The secret-free global run digest differs.
    #[error("distributed join global config mismatch")]
    ConfigMismatch,
    /// The role is outside the frozen plan.
    #[error("distributed join member is not planned")]
    UnplannedMember,
    /// A different session identity already claims the member, or a different
    /// attempt raced the in-progress one. A committed slot re-admits only the
    /// same derived session identity (a restarted incarnation of that member).
    #[error("distributed join member has a conflicting claimant")]
    ConflictingClaim,
    /// An identical trial is still preparing reservations.
    #[error("distributed join admission is in progress; retry later")]
    InProgress,
    /// The worker must retry with the controller-assigned incarnation carried
    /// by the authenticated refusal. No membership or route was reserved.
    #[error("distributed join requires a controller-assigned incarnation")]
    IncarnationRequired,
    /// A frame was repeated or falls outside the replay window.
    #[error("distributed MAC frame replay or sequence outside window")]
    Replay,
    /// Sequence space has been exhausted.
    #[error("distributed MAC sequence exhausted")]
    SequenceExhausted,
    /// A credential has no safe, supported transport representation.
    #[error("unsupported secret-bearing run shape")]
    UnsupportedSecret,
    /// A local credential slot is missing, extra, or unresolved.
    #[error("distributed execution credential slots unresolved or mismatched")]
    SecretSlots,
}

/// Documentation for the strict distributed admission trust selection.
///
/// @env type: token|mac
/// @env default: token
/// @env description: Distributed admission trust policy, exactly `token` or `mac`. The default `token` sends the shared run token in plaintext and requires a trusted network, with no application-frame MAC overhead. Opt-in `mac` authenticates purpose/direction-bound messages and rejects replay; it provides neither confidentiality nor isolation from other run-token holders. Controller and workers must select the same policy; no automatic downgrade occurs.
pub const DISTRIBUTED_TRUST_ENV: &str = "AIPERF_DISTRIBUTED_TRUST";

/// Shared-network trust policy. Neither mode provides encryption.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrustMode {
    /// Admission token on a trusted network; ordinary frames are not MACed.
    #[default]
    Token,
    /// Nonce-bound PSK admission and directional message authentication.
    Mac,
}

impl TrustMode {
    /// Parse an environment value without whitespace, case, or empty fallback.
    pub fn parse(value: Option<&str>) -> Result<Self, JoinRejection> {
        match value {
            None | Some("token") => Ok(Self::Token),
            Some("mac") => Ok(Self::Mac),
            _ => Err(JoinRejection::InvalidTrust),
        }
    }
}

/// A 128-bit run PSK. Debug never exposes its value.
#[derive(Clone, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct RunToken([u8; 16]);

impl RunToken {
    /// Parse exactly 32 hexadecimal digits. Errors never echo input.
    pub fn parse(value: &str) -> Result<Self, JoinRejection> {
        if value.len() != 32 || !value.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(JoinRejection::InvalidToken);
        }
        let mut bytes = [0; 16];
        for (output, pair) in bytes.iter_mut().zip(value.as_bytes().as_chunks::<2>().0) {
            let digit = |b: u8| {
                if b <= b'9' {
                    b - b'0'
                } else {
                    b.to_ascii_lowercase() - b'a' + 10
                }
            };
            *output = digit(pair[0]) * 16 + digit(pair[1]);
        }
        Ok(Self(bytes))
    }

    /// Mint using OS entropy; entropy failures never produce a weaker token.
    pub fn generate() -> Result<Self, JoinRejection> {
        let mut bytes = [0; 16];
        rand::rngs::OsRng
            .try_fill_bytes(&mut bytes)
            .map_err(|_| JoinRejection::Authentication)?;
        Ok(Self(bytes))
    }

    /// Explicit secret exposure for private launcher environment/descriptor handoff.
    /// Never put this value in arguments, locators, diagnostics, or MAC join DTOs.
    pub fn expose_private(&self) -> String {
        self.0.iter().map(|byte| format!("{byte:02x}")).collect()
    }

    /// Compare two tokens in constant time.
    pub fn matches(&self, other: &Self) -> bool {
        constant_time_eq(&self.0, &other.0)
    }

    /// Derive a purpose-bound 256-bit key from the PSK. `domain` is the
    /// globally unique, hardcoded context string of one key use.
    pub fn derive_key(&self, domain: &str) -> [u8; 32] {
        blake3::derive_key(domain, &self.0)
    }
}

impl fmt::Debug for RunToken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("RunToken(<redacted>)")
    }
}
impl TryFrom<String> for RunToken {
    type Error = JoinRejection;
    fn try_from(value: String) -> Result<Self, Self::Error> {
        Self::parse(&value)
    }
}
impl From<RunToken> for String {
    fn from(value: RunToken) -> Self {
        value.expose_private()
    }
}

/// Compare two secrets without an early exit on the first differing byte.
pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    // Hash implements the cryptographic library's constant-time comparison;
    // ordinary byte-array equality and hand-written loops have no such guarantee.
    a.len() == b.len() && blake3::hash(a) == blake3::hash(b)
}
