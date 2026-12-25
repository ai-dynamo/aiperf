// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Foundation contracts for controller-authoritative admission.
//!
//! These APIs do not install transport handlers or replace the current bootstrap.
//! Token mode trusts the network; MAC mode authenticates messages, not their
//! confidentiality. Launchers privately deliver the run token; authenticated
//! startup metadata supplies the controller descriptor before join. Execution
//! credentials are independently delivered and never enter metadata DTOs.

use std::fmt;

use aiperf_core::config::model::run::BenchmarkRun;
use aiperf_core::protocol::controller::join::projection::{LocalSecretSlots, SecretFreeRun};
use aiperf_core::protocol::controller::join::{
    JoinRejection, RunToken, TrustMode, constant_time_eq,
};
use rand::TryRngCore;
use serde::{Deserialize, Serialize};

pub mod binding;
pub mod ledger;
pub mod mac;
pub mod metadata;
pub(crate) mod recovery;
pub(crate) mod refusal;

/// Maximum encoded join DTO size, checked before decoding.
pub const MAX_JOIN_BYTES: usize = 16 * 1024;
/// Maximum number of members in a frozen admission plan.
pub const MAX_PLANNED_MEMBERS: usize = 65_536;
/// Join contract version (independent of the engine request version).
pub const JOIN_VERSION: u16 = 1;
/// Strict native engine request version.
pub const RUN_PROTOCOL_VERSION: u16 = 2;

/// Full controller-supplied executable stamp, not a package-version surrogate.
/// Producers must compute these from their own executable's embedded build data.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BuildIdentity {
    /// Source tree/revision identity including dirty-source identity when allowed.
    pub source_tree: [u8; 32],
    /// Exact lockfile content digest.
    pub lockfile: [u8; 32],
    /// Canonical compatibility-relevant feature/build-option digest.
    pub features: [u8; 32],
}
/// The executable stamp the composition root installed, with its provenance.
///
/// The stamp is an executable fact, so the executable (the `aiperf` package's
/// build script) computes it and installs it at process start. Embedding it in
/// this library instead would make every workspace source edit recompile the
/// engine and everything above it.
#[derive(Debug)]
struct InstalledIdentity {
    identity: BuildIdentity,
    provenance: &'static str,
}

static INSTALLED_IDENTITY: std::sync::OnceLock<InstalledIdentity> = std::sync::OnceLock::new();

/// Provenance reported when no executable stamp has been installed.
const UNINSTALLED_PROVENANCE: &str = "uninstalled";

/// Deterministic stand-in for test-only builds that never run the composition
/// root. It is complete (so admission paths are exercisable in-process) but is
/// not derived from any source tree; shipped builds never enable `test-util`.
#[cfg(any(test, feature = "test-util"))]
const TEST_FIXTURE_IDENTITY: InstalledIdentity = InstalledIdentity {
    identity: BuildIdentity {
        source_tree: [0x5a; 32],
        lockfile: [0xa5; 32],
        features: [0x3c; 32],
    },
    provenance: "test_fixture",
};

/// What `current` reads when the composition root installed nothing.
#[cfg(any(test, feature = "test-util"))]
const UNINSTALLED_FALLBACK: Option<&InstalledIdentity> = Some(&TEST_FIXTURE_IDENTITY);
#[cfg(not(any(test, feature = "test-util")))]
const UNINSTALLED_FALLBACK: Option<&InstalledIdentity> = None;

fn installed_identity() -> Option<&'static InstalledIdentity> {
    INSTALLED_IDENTITY.get().or(UNINSTALLED_FALLBACK)
}

/// Fail closed on a missing or incomplete stamp.
fn resolve_identity(installed: Option<&InstalledIdentity>) -> Result<BuildIdentity, JoinRejection> {
    let identity = installed
        .ok_or(JoinRejection::BuildMismatch)?
        .identity
        .clone();
    identity.validate()?;
    Ok(identity)
}

impl BuildIdentity {
    /// Install this executable's stamp once, before any distributed role runs.
    ///
    /// Only the composition root calls this, with the identity its own build
    /// script computed. Re-installing the identical stamp is a no-op; a
    /// different stamp is refused so one process can never report two identities.
    /// An incomplete (unavailable) stamp installs, and `current` then refuses it.
    pub fn install(identity: Self, provenance: &'static str) -> Result<(), JoinRejection> {
        let installed = INSTALLED_IDENTITY.get_or_init(|| InstalledIdentity {
            identity: identity.clone(),
            provenance,
        });
        if installed.identity == identity && installed.provenance == provenance {
            Ok(())
        } else {
            Err(JoinRejection::BuildMismatch)
        }
    }

    /// Read this executable's installed source, lockfile and feature identities.
    /// A process with no installed stamp, or an incomplete one, fails closed; no
    /// version-string fallback exists. Builds with the `test-util` feature fall
    /// back to a fixed fixture stamp when nothing was installed.
    pub fn current() -> Result<Self, JoinRejection> {
        resolve_identity(installed_identity())
    }

    /// Non-secret description of how this executable's source stamp was derived.
    pub fn source_provenance() -> &'static str {
        installed_identity().map_or(UNINSTALLED_PROVENANCE, |installed| installed.provenance)
    }

    /// Unknown identities fail closed; this does not attest a caller's build.
    pub fn validate(&self) -> Result<(), JoinRejection> {
        if [self.source_tree, self.lockfile, self.features].contains(&[0; 32]) {
            return Err(JoinRejection::BuildMismatch);
        }
        Ok(())
    }
}

/// Controller-authored, pre-envelope global compatibility baseline.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CompatibilityDescriptor {
    /// Join contract version.
    pub join_version: u16,
    /// Engine run request version.
    pub run_protocol_version: u16,
    /// Full executable stamp.
    pub build: BuildIdentity,
    /// Controller-declared capability bits; workers must match exactly.
    pub capabilities: u64,
    /// Domain-separated digest of the secret-free unpartitioned run projection.
    pub config_digest: [u8; 32],
    /// Whether this run's admission carries a per-member credit-flow grant
    /// (controller-owned routing with prepared bindings). A per-run policy, not
    /// a compile capability: it is set at plan freeze, bound into the offer's
    /// proof, and the worker requires the grant only when this and the run's
    /// controller-owned mode both hold.
    pub credit_flow: bool,
}
impl CompatibilityDescriptor {
    /// Construct from the controller's own identity and unpartitioned baseline.
    /// No runtime fields are implicitly excluded: partition bindings are separate.
    pub fn for_run(
        build: BuildIdentity,
        capabilities: u64,
        run: &SecretFreeRun,
    ) -> Result<Self, JoinRejection> {
        build.validate()?;
        Ok(Self {
            join_version: JOIN_VERSION,
            run_protocol_version: RUN_PROTOCOL_VERSION,
            build,
            capabilities,
            config_digest: run.global_digest()?,
            credit_flow: false,
        })
    }

    /// Compare against an independently delivered controller baseline.
    pub fn check(&self, actual: &Self) -> Result<(), JoinRejection> {
        self.build.validate()?;
        actual.build.validate()?;
        if self.join_version != JOIN_VERSION
            || self.run_protocol_version != RUN_PROTOCOL_VERSION
            || self.join_version != actual.join_version
            || self.run_protocol_version != actual.run_protocol_version
        {
            return Err(JoinRejection::ProtocolMismatch);
        }
        if self.build != actual.build {
            return Err(JoinRejection::BuildMismatch);
        }
        if self.capabilities != actual.capabilities {
            return Err(JoinRejection::CapabilityMismatch);
        }
        if self.credit_flow != actual.credit_flow {
            return Err(JoinRejection::CapabilityMismatch);
        }
        if self.config_digest != actual.config_digest {
            return Err(JoinRejection::ConfigMismatch);
        }
        Ok(())
    }
}

/// Dense role identity in a frozen membership plan.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(
    tag = "role",
    content = "id",
    rename_all = "snake_case",
    deny_unknown_fields
)]
pub enum MemberId {
    /// Worker group in `0..worker_group_count`.
    WorkerGroup(u32),
}

/// Strict, fixed-size join request; it never contains a PSK.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JoinRequest {
    /// Public, launcher-generated run identity.
    pub run_id: [u8; 16],
    /// Planned role id.
    pub member: MemberId,
    /// Derived run-bound member identity (production mints it in
    /// [`metadata::BootstrapHello`]), stable over retries and over process
    /// restarts of the same member; the admission ledger re-admits a committed
    /// slot only to this same identity.
    pub session_id: [u8; 16],
    /// Fresh worker nonce, stable over retries of this exact join. Minted per
    /// process: it freshens MAC keys and discriminates the retry bytes of a
    /// restarted incarnation.
    pub client_nonce: [u8; 32],
    /// Controller-assigned monotonic process incarnation. Zero requests an
    /// authenticated sequence assignment and cannot commit; every actual
    /// admission and exact retry echoes the assigned nonzero value.
    #[serde(default)]
    pub incarnation: u64,
    /// Explicit mode; it must equal the controller's mode.
    pub trust: TrustMode,
    /// PSK-bound transport peers and optional artifact capability digest.
    pub registration_binding: binding::RegistrationBinding,
    /// Worker's own identity and authenticated global controller baseline.
    pub compatibility: CompatibilityDescriptor,
}
impl JoinRequest {
    /// Mint a process identity and nonce using OS entropy. Retain this complete
    /// request across retries; never reconstruct it from each received envelope.
    ///
    /// Direct construction is a test/fixture convenience: production workers
    /// build their request from [`metadata::BootstrapHello`], whose session
    /// identity is DERIVED from the run token, run id and member so a restarted
    /// process incarnation presents the same identity and reclaims its slot.
    /// A randomly minted identity models a claimant that cannot reproduce the
    /// member's identity, and a committed slot refuses it.
    pub fn new(
        run_id: [u8; 16],
        member: MemberId,
        trust: TrustMode,
        compatibility: CompatibilityDescriptor,
        registration_binding: binding::RegistrationBinding,
    ) -> Result<Self, JoinRejection> {
        compatibility.check(&compatibility)?;
        registration_binding.validate()?;
        let mut session_id = [0; 16];
        let mut client_nonce = [0; 32];
        rand::rngs::OsRng
            .try_fill_bytes(&mut session_id)
            .map_err(|_| JoinRejection::Authentication)?;
        rand::rngs::OsRng
            .try_fill_bytes(&mut client_nonce)
            .map_err(|_| JoinRejection::Authentication)?;
        if run_id == [0; 16] || session_id == [0; 16] || client_nonce == [0; 32] {
            return Err(JoinRejection::InvalidData);
        }
        Ok(Self {
            run_id,
            member,
            session_id,
            client_nonce,
            incarnation: 0,
            trust,
            registration_binding,
            compatibility,
        })
    }

    /// Decode only after enforcing the encoded byte bound.
    pub fn decode(bytes: &[u8]) -> Result<Self, JoinRejection> {
        decode_bounded(bytes)
    }

    /// Bounded wire encoding.
    pub fn encode(&self) -> Result<Vec<u8>, JoinRejection> {
        encode_bounded(self)
    }

    fn digest(&self) -> Result<[u8; 32], JoinRejection> {
        Ok(*blake3::hash(&encode_bounded(self)?).as_bytes())
    }
}

/// Proof checked against the controller baseline. Only this module constructs it.
#[derive(Clone, Debug)]
pub struct VerifiedJoin {
    request: JoinRequest,
    digest: [u8; 32],
    authority_binding: [u8; 32],
}

impl VerifiedJoin {
    /// Authenticated routing and member identity, never unverified handler input.
    pub fn request(&self) -> &JoinRequest {
        &self.request
    }
}

/// Controller-owned authentication baseline, established before any worker joins.
#[derive(Clone)]
pub struct JoinAuthority {
    run_id: [u8; 16],
    trust: TrustMode,
    token: RunToken,
    compatibility: CompatibilityDescriptor,
}
impl JoinAuthority {
    /// Refuse unknown executable identity or unsupported baseline protocol.
    pub fn new(
        run_id: [u8; 16],
        trust: TrustMode,
        token: RunToken,
        compatibility: CompatibilityDescriptor,
    ) -> Result<Self, JoinRejection> {
        compatibility.check(&compatibility)?;
        if run_id == [0; 16] {
            return Err(JoinRejection::InvalidData);
        }
        Ok(Self {
            run_id,
            trust,
            token,
            compatibility,
        })
    }
    fn validate(&self, request: &JoinRequest) -> Result<(), JoinRejection> {
        if request.run_id != self.run_id {
            return Err(JoinRejection::RunMismatch);
        }
        if request.trust != self.trust {
            return Err(JoinRejection::TrustMismatch);
        }
        if request.session_id == [0; 16] || request.client_nonce == [0; 32] {
            return Err(JoinRejection::InvalidData);
        }
        request.registration_binding.validate()?;
        self.compatibility.check(&request.compatibility)
    }
    /// Token admission is available only when both parties selected token mode.
    /// The transport must carry this credential only over the trusted join path.
    pub fn authenticate_token(
        &self,
        request: JoinRequest,
        token: &RunToken,
    ) -> Result<VerifiedJoin, JoinRejection> {
        self.validate(&request)?;
        if self.trust != TrustMode::Token {
            return Err(JoinRejection::TrustMismatch);
        }
        if !self.token.matches(token) {
            return Err(JoinRejection::Authentication);
        }
        self.verified(request)
    }

    fn verified(&self, request: JoinRequest) -> Result<VerifiedJoin, JoinRejection> {
        let digest = request.digest()?;
        let key = self.token.derive_key("aiperf.join.authority.v1");
        let authority_binding = *blake3::keyed_hash(&key, &digest).as_bytes();
        Ok(VerifiedJoin {
            request,
            digest,
            authority_binding,
        })
    }

    fn check_verified(&self, verified: &VerifiedJoin) -> Result<(), JoinRejection> {
        self.validate(&verified.request)?;
        let expected = self.verified(verified.request.clone())?;
        if !constant_time_eq(&expected.authority_binding, &verified.authority_binding) {
            return Err(JoinRejection::Authentication);
        }
        Ok(())
    }
}
impl fmt::Debug for JoinAuthority {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("JoinAuthority")
            .field("trust", &self.trust)
            .finish_non_exhaustive()
    }
}

/// Restore a projection only after independently checking the global baseline
/// and this envelope's controller-authored partition digest. Local secrets
/// never establish either digest. No unresolved placeholder can reach execution.
pub fn restore_checked(
    projection: &SecretFreeRun,
    baseline: &CompatibilityDescriptor,
    expected_baseline: &CompatibilityDescriptor,
    expected_partition_digest: [u8; 32],
    local: &LocalSecretSlots,
) -> Result<BenchmarkRun, JoinRejection> {
    expected_baseline.check(baseline)?;
    if projection.global_digest()? != expected_partition_digest {
        return Err(JoinRejection::ConfigMismatch);
    }
    projection.restore(local)
}

/// Restore only non-dataset credentials for a landed worker after checking its
/// baseline and partition digest. Dataset placeholders stay out of its bundle.
pub fn restore_landed_checked(
    projection: &SecretFreeRun,
    baseline: &CompatibilityDescriptor,
    expected_baseline: &CompatibilityDescriptor,
    expected_partition_digest: [u8; 32],
    local: &LocalSecretSlots,
) -> Result<BenchmarkRun, JoinRejection> {
    expected_baseline.check(baseline)?;
    if projection.global_digest()? != expected_partition_digest {
        return Err(JoinRejection::ConfigMismatch);
    }
    projection.restore_landed(local)
}

pub(super) fn encode_bounded<T: Serialize>(value: &T) -> Result<Vec<u8>, JoinRejection> {
    let bytes = serde_json::to_vec(value).map_err(|_| JoinRejection::InvalidData)?;
    if bytes.len() > MAX_JOIN_BYTES {
        return Err(JoinRejection::Limit);
    }
    Ok(bytes)
}
pub(super) fn decode_bounded<T: serde::de::DeserializeOwned>(
    bytes: &[u8],
) -> Result<T, JoinRejection> {
    if bytes.len() > MAX_JOIN_BYTES {
        return Err(JoinRejection::Limit);
    }
    serde_json::from_slice(bytes).map_err(|_| JoinRejection::InvalidData)
}

#[cfg(test)]
mod tests;
