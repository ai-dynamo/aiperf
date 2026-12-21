// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Stateless authenticated admission refusals, independent of the winner's route.

use serde::{Deserialize, Serialize};

use super::{
    JoinAuthority, JoinRejection, JoinRequest, RunToken, constant_time_eq, decode_bounded,
    encode_bounded,
};

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct RefusalBody {
    request: JoinRequest,
    reason: JoinRejection,
    /// Controller-assigned sequence for an incarnation-negotiation refusal.
    #[serde(default)]
    incarnation: Option<u64>,
}

/// Authenticated refusal and its optional incarnation assignment.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct VerifiedAdmissionRefusal {
    pub(crate) reason: JoinRejection,
    pub(crate) incarnation: Option<u64>,
}

/// A bounded denial whose reason is trusted only after checking the exact request.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct AdmissionRefusal {
    body: RefusalBody,
    proof: [u8; 32],
}

impl AdmissionRefusal {
    /// Issue only after authenticating the request, without reserving its member.
    pub(crate) fn issue(
        authority: &JoinAuthority,
        request: &JoinRequest,
        reason: JoinRejection,
    ) -> Result<Vec<u8>, JoinRejection> {
        Self::issue_with_incarnation(authority, request, reason, None)
    }

    /// Issue a refusal whose complete assignment is authenticated with the exact request.
    pub(crate) fn issue_with_incarnation(
        authority: &JoinAuthority,
        request: &JoinRequest,
        reason: JoinRejection,
        incarnation: Option<u64>,
    ) -> Result<Vec<u8>, JoinRejection> {
        let body = RefusalBody {
            request: request.clone(),
            reason,
            incarnation,
        };
        let proof = refusal_proof(&authority.token, &body)?;
        encode_bounded(&Self { body, proof })
    }

    /// Ignore malformed, forged or differently bound denials; they cannot steer startup.
    #[cfg(test)]
    pub(crate) fn verify(
        bytes: &[u8],
        token: &RunToken,
        request: &JoinRequest,
    ) -> Result<JoinRejection, JoinRejection> {
        Self::verify_detailed(bytes, token, request).map(|refusal| refusal.reason)
    }

    /// Authenticate the refusal and the optional monotonic sequence together.
    pub(crate) fn verify_detailed(
        bytes: &[u8],
        token: &RunToken,
        request: &JoinRequest,
    ) -> Result<VerifiedAdmissionRefusal, JoinRejection> {
        let refusal: Self = decode_bounded(bytes)?;
        if refusal.body.request != *request
            || !constant_time_eq(&refusal.proof, &refusal_proof(token, &refusal.body)?)
        {
            return Err(JoinRejection::Authentication);
        }
        Ok(VerifiedAdmissionRefusal {
            reason: refusal.body.reason,
            incarnation: refusal.body.incarnation,
        })
    }
}

fn refusal_proof(token: &RunToken, body: &RefusalBody) -> Result<[u8; 32], JoinRejection> {
    Ok(super::metadata::proof(
        token,
        "aiperf.join.admission.refusal.v1",
        &encode_bounded(body)?,
        &[],
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distributed::join::{
        BuildIdentity, CompatibilityDescriptor, JOIN_VERSION, MemberId, RUN_PROTOCOL_VERSION,
    };
    use aiperf_core::protocol::controller::join::TrustMode;

    #[test]
    fn refusal_authenticates_reason_and_exact_attempt_in_both_modes() {
        for trust in [TrustMode::Token, TrustMode::Mac] {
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
            let binding = crate::distributed::join::binding::RegistrationBinding::new(
                &[1; 16],
                b"worker",
                &[2; 16],
                b"controller",
                None,
            )
            .unwrap();
            let request = JoinRequest::new(
                [7; 16],
                MemberId::WorkerGroup(0),
                trust,
                descriptor.clone(),
                binding,
            )
            .unwrap();
            let authority = JoinAuthority::new([7; 16], trust, token.clone(), descriptor).unwrap();
            for reason in [JoinRejection::ConflictingClaim, JoinRejection::InProgress] {
                let bytes = AdmissionRefusal::issue(&authority, &request, reason).unwrap();
                assert_eq!(
                    AdmissionRefusal::verify(&bytes, &token, &request),
                    Ok(reason)
                );
                assert!(
                    AdmissionRefusal::verify(&bytes, &RunToken::generate().unwrap(), &request)
                        .is_err()
                );
                let mut other = request.clone();
                other.session_id[0] ^= 1;
                assert!(AdmissionRefusal::verify(&bytes, &token, &other).is_err());
                other = request.clone();
                other.client_nonce[0] ^= 1;
                assert!(AdmissionRefusal::verify(&bytes, &token, &other).is_err());
                let mut forged: AdmissionRefusal = decode_bounded(&bytes).unwrap();
                forged.body.reason = JoinRejection::UnplannedMember;
                assert!(
                    AdmissionRefusal::verify(&encode_bounded(&forged).unwrap(), &token, &request)
                        .is_err()
                );
                assert!(
                    AdmissionRefusal::verify(&bytes[..bytes.len() - 1], &token, &request).is_err()
                );
            }
        }
    }
}
