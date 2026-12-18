// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Request-bound finalization-only permits and distinct redemption receipts.
//!
//! This stateless codec authenticates an exact request and accepted-seal identity
//! in both trust modes. The registry owns issuer authorization, one-use redemption
//! and the decision to issue a receipt after committed planned-quorum redemption.
//! Neither message carries a run, credits, artifact bearer or replacement
//! data-incarnation grant, or asserts writer closure, predecessor exit status or
//! private-export success. The proofs authenticate, but do not encrypt.

use serde::{Deserialize, Serialize};

use super::{
    JoinAuthority, JoinRejection, JoinRequest, MAX_JOIN_BYTES, RunToken, constant_time_eq,
    decode_bounded, encode_bounded,
};

// Reserve a binary framing family that cannot decode as a JSON RunJoinReply or
// AdmissionRefusal. Keep the version outside the marker so unknown versions fail
// closed rather than falling through to an executable admission decoder.
const FRAME_MARKER: &[u8] = b"\0AIPERF-FINALIZATION-ONLY\0";
const RECEIPT_FRAME_MARKER: &[u8] = b"\0AIPERF-FINALIZATION-RECEIPT\0";
const FRAME_VERSION: u8 = 1;
const PROOF_DOMAIN: &str = "aiperf.join.finalization-only.permit.v1";
const RECEIPT_PROOF_DOMAIN: &str = "aiperf.join.finalization-only.redemption-receipt.v1";

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct PermitBody {
    request: JoinRequest,
    seal_id: [u8; 32],
}

/// Independently authenticated authority to finalize only the named accepted seal.
/// No Debug implementation exposes the proof or request transcript.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct FinalizationOnlyPermit {
    body: PermitBody,
    proof: [u8; 32],
}

impl FinalizationOnlyPermit {
    /// Issue without exposing the authority's PSK to admission handlers. The
    /// registry must first authorize the request and accepted seal.
    pub(crate) fn issue_for_authority(
        authority: &JoinAuthority,
        request: &JoinRequest,
        seal_id: [u8; 32],
    ) -> Result<Self, JoinRejection> {
        authority.validate(request)?;
        Self::issue(&authority.token, request, seal_id)
    }

    /// Validate the server baseline and authenticate without exposing its PSK.
    /// This does not perform registry authorization or one-use redemption.
    pub(crate) fn verify_for_authority(
        &self,
        authority: &JoinAuthority,
        exact_request: &JoinRequest,
    ) -> Result<[u8; 32], JoinRejection> {
        authority.validate(exact_request)?;
        self.verify(&authority.token, exact_request)
    }

    /// Issue only after registry authorization of the request and accepted seal.
    /// Exact retries are deterministic; this codec does not redeem the permit.
    pub(crate) fn issue(
        token: &RunToken,
        request: &JoinRequest,
        seal_id: [u8; 32],
    ) -> Result<Self, JoinRejection> {
        let body = PermitBody {
            request: request.clone(),
            seal_id,
        };
        let proof = body_proof(token, PROOF_DOMAIN, &body)?;
        let permit = Self { body, proof };
        // Enforce the complete wire bound at issuance, not just at encoding.
        permit.encode()?;
        Ok(permit)
    }

    /// Authenticate against the complete retained request, including connection
    /// binding, incarnation, compatibility and client nonce, before using the seal.
    pub(crate) fn verify(
        &self,
        token: &RunToken,
        exact_request: &JoinRequest,
    ) -> Result<[u8; 32], JoinRejection> {
        let expected = body_proof(token, PROOF_DOMAIN, &self.body)?;
        let has_valid_proof = constant_time_eq(&self.proof, &expected);
        if !has_valid_proof || self.body.request != *exact_request {
            return Err(JoinRejection::Authentication);
        }
        Ok(self.body.seal_id)
    }

    /// Encode only this permit family, within the complete join-frame bound.
    pub(crate) fn encode(&self) -> Result<Vec<u8>, JoinRejection> {
        encode_frame(FRAME_MARKER, self)
    }

    /// Classify and decode without authenticating. Call `verify` before use.
    /// `Ok(None)` alone permits another reply decoder, which enforces its own
    /// size bound. Every `Err`, including a truncated marker, unknown version or
    /// malformed matching payload, is terminal and MUST NOT fall back to ordinary
    /// executable admission.
    pub(crate) fn decode(bytes: &[u8]) -> Result<Option<Self>, JoinRejection> {
        decode_frame(FRAME_MARKER, bytes)
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ReceiptBody {
    request: JoinRequest,
    // A distinct strict payload shape also rejects a merely reframed permit.
    redeemed_seal_id: [u8; 32],
}

/// Authenticated acknowledgement of registry-committed planned-quorum redemption.
/// It is not a permit, executable grant or evidence of any other terminal outcome.
/// No Debug implementation exposes the proof or request transcript.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct FinalizationOnlyReceipt {
    body: ReceiptBody,
    proof: [u8; 32],
}

impl FinalizationOnlyReceipt {
    /// The registry MUST commit planned-quorum redemption of this request and seal
    /// before calling this. Validation and signing here do not establish that state.
    /// Retrying the same committed redemption produces the same receipt bytes.
    pub(crate) fn issue_after_redemption(
        authority: &JoinAuthority,
        request: &JoinRequest,
        seal_id: [u8; 32],
    ) -> Result<Self, JoinRejection> {
        authority.validate(request)?;
        let body = ReceiptBody {
            request: request.clone(),
            redeemed_seal_id: seal_id,
        };
        let proof = body_proof(&authority.token, RECEIPT_PROOF_DOMAIN, &body)?;
        let receipt = Self { body, proof };
        receipt.encode()?;
        Ok(receipt)
    }

    /// Authenticate only this redemption acknowledgement, against the retained
    /// request and the independently retained accepted-seal identity.
    pub(crate) fn verify(
        &self,
        token: &RunToken,
        exact_request: &JoinRequest,
        expected_seal_id: [u8; 32],
    ) -> Result<(), JoinRejection> {
        let expected = body_proof(token, RECEIPT_PROOF_DOMAIN, &self.body)?;
        let has_valid_proof = constant_time_eq(&self.proof, &expected);
        if !has_valid_proof
            || self.body.request != *exact_request
            || !constant_time_eq(&self.body.redeemed_seal_id, &expected_seal_id)
        {
            return Err(JoinRejection::Authentication);
        }
        Ok(())
    }

    /// Encode only the bounded redemption-receipt family, never a permit frame.
    pub(crate) fn encode(&self) -> Result<Vec<u8>, JoinRejection> {
        encode_frame(RECEIPT_FRAME_MARKER, self)
    }

    /// Classify and decode without authenticating; call `verify` before use.
    /// Only `Ok(None)` allows another family's decoder and its own size bound.
    /// Matching/truncated malformed frames and failed verification are terminal;
    /// they MUST NOT fall back to a permit or ordinary executable admission.
    pub(crate) fn decode(bytes: &[u8]) -> Result<Option<Self>, JoinRejection> {
        decode_frame(RECEIPT_FRAME_MARKER, bytes)
    }
}

fn encode_frame<T: Serialize>(marker: &[u8], value: &T) -> Result<Vec<u8>, JoinRejection> {
    let header_len = marker.len() + 1 + 4;
    let payload = encode_bounded(value)?;
    if payload.len() > MAX_JOIN_BYTES - header_len {
        return Err(JoinRejection::Limit);
    }
    let payload_len = u32::try_from(payload.len()).map_err(|_| JoinRejection::Limit)?;
    let mut bytes = Vec::with_capacity(header_len + payload.len());
    bytes.extend_from_slice(marker);
    bytes.push(FRAME_VERSION);
    bytes.extend_from_slice(&payload_len.to_le_bytes());
    bytes.extend_from_slice(&payload);
    Ok(bytes)
}

fn decode_frame<T: serde::de::DeserializeOwned + Serialize>(
    marker: &[u8],
    bytes: &[u8],
) -> Result<Option<T>, JoinRejection> {
    if !bytes.starts_with(marker) {
        return if marker.starts_with(bytes) {
            Err(JoinRejection::InvalidData)
        } else {
            Ok(None)
        };
    }
    // Recovery bounds must not constrain unrelated, potentially larger ordinary
    // replies. Family classification above examines only the fixed marker.
    if bytes.len() > MAX_JOIN_BYTES {
        return Err(JoinRejection::Limit);
    }
    let header_len = marker.len() + 1 + 4;
    if bytes.len() < header_len || bytes[marker.len()] != FRAME_VERSION {
        return Err(JoinRejection::InvalidData);
    }
    let length_bytes = bytes[marker.len() + 1..header_len]
        .try_into()
        .map_err(|_| JoinRejection::InvalidData)?;
    let payload_len = u32::from_le_bytes(length_bytes) as usize;
    if payload_len != bytes.len() - header_len {
        return Err(JoinRejection::InvalidData);
    }
    let payload = &bytes[header_len..];
    let value: T = decode_bounded(payload)?;
    // Reject trailing JSON whitespace and omitted/defaulted request fields,
    // even with an adjusted length header.
    if encode_bounded(&value)?.as_slice() != payload {
        return Err(JoinRejection::InvalidData);
    }
    Ok(Some(value))
}

fn body_proof<T: Serialize>(
    token: &RunToken,
    domain: &str,
    body: &T,
) -> Result<[u8; 32], JoinRejection> {
    // Use the same keyed BLAKE3 MAC primitive as authenticated refusals, with a
    // distinct purpose-derived key. Neither the token nor derived key is encoded.
    Ok(super::metadata::proof(
        token,
        domain,
        &encode_bounded(body)?,
        &[],
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distributed::join::{
        BuildIdentity, CompatibilityDescriptor, JOIN_VERSION, JoinAuthority, MemberId,
        RUN_PROTOCOL_VERSION, TrustMode, binding::RegistrationBinding, refusal::AdmissionRefusal,
    };

    const HEADER_LEN: usize = FRAME_MARKER.len() + 1 + 4;

    fn fixture(trust: TrustMode) -> (RunToken, JoinRequest) {
        let token = RunToken::parse("00112233445566778899aabbccddeeff").unwrap();
        let request = JoinRequest {
            run_id: [7; 16],
            member: MemberId::WorkerGroup(0),
            session_id: [8; 16],
            client_nonce: [9; 32],
            incarnation: 2,
            trust,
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
        (token, request)
    }

    #[test]
    fn valid_roundtrip_is_deterministic_in_both_trust_modes() {
        for trust in [TrustMode::Token, TrustMode::Mac] {
            let (token, request) = fixture(trust);
            let permit = FinalizationOnlyPermit::issue(&token, &request, [5; 32]).unwrap();
            let bytes = permit.encode().unwrap();
            assert!(bytes.len() <= MAX_JOIN_BYTES);
            assert_eq!(
                bytes,
                FinalizationOnlyPermit::issue(&token, &request, [5; 32])
                    .unwrap()
                    .encode()
                    .unwrap()
            );
            let decoded = FinalizationOnlyPermit::decode(&bytes).unwrap().unwrap();
            assert_eq!(decoded.verify(&token, &request), Ok([5; 32]));
            assert_eq!(decoded.encode().unwrap(), bytes);
            assert!(decode_bounded::<serde_json::Value>(&bytes).is_err());
            assert!(!String::from_utf8_lossy(&bytes).contains(&token.expose_private()));
        }
    }

    #[test]
    fn proof_binds_token_and_every_request_field() {
        let changes: &[fn(&mut JoinRequest)] = &[
            |r| r.run_id[0] ^= 1,
            |r| r.member = MemberId::WorkerGroup(1),
            |r| r.session_id[0] ^= 1,
            |r| r.client_nonce[0] ^= 1,
            |r| r.incarnation += 1,
            |r| {
                r.trust = if r.trust == TrustMode::Token {
                    TrustMode::Mac
                } else {
                    TrustMode::Token
                }
            },
            |r| r.compatibility.join_version += 1,
            |r| r.compatibility.run_protocol_version += 1,
            |r| r.compatibility.build.source_tree[0] ^= 1,
            |r| r.compatibility.build.lockfile[0] ^= 1,
            |r| r.compatibility.build.features[0] ^= 1,
            |r| r.compatibility.capabilities ^= 1,
            |r| r.compatibility.config_digest[0] ^= 1,
            |r| r.compatibility.credit_flow = true,
        ];
        for trust in [TrustMode::Token, TrustMode::Mac] {
            let (token, request) = fixture(trust);
            let permit = FinalizationOnlyPermit::issue(&token, &request, [5; 32]).unwrap();
            let wrong_token = RunToken::parse("ffeeddccbbaa99887766554433221100").unwrap();
            assert_eq!(
                permit.verify(&wrong_token, &request),
                Err(JoinRejection::Authentication)
            );
            for change in changes {
                let mut other = request.clone();
                change(&mut other);
                assert_eq!(
                    permit.verify(&token, &other),
                    Err(JoinRejection::Authentication)
                );
                // Altering the transmitted request as well cannot bypass the MAC.
                let mut forged = FinalizationOnlyPermit::decode(&permit.encode().unwrap())
                    .unwrap()
                    .unwrap();
                forged.body.request = other.clone();
                assert_eq!(
                    forged.verify(&token, &other),
                    Err(JoinRejection::Authentication)
                );
            }
            for binding in [
                RegistrationBinding::new(&[3; 16], b"worker", &[2; 16], b"controller", None),
                RegistrationBinding::new(&[1; 16], b"other", &[2; 16], b"controller", None),
                RegistrationBinding::new(&[1; 16], b"worker", &[3; 16], b"controller", None),
                RegistrationBinding::new(&[1; 16], b"worker", &[2; 16], b"other", None),
                RegistrationBinding::new(
                    &[1; 16],
                    b"worker",
                    &[2; 16],
                    b"controller",
                    Some([6; 32]),
                ),
            ] {
                let mut other = request.clone();
                other.registration_binding = binding.unwrap();
                assert_eq!(
                    permit.verify(&token, &other),
                    Err(JoinRejection::Authentication)
                );
                let mut forged = FinalizationOnlyPermit::decode(&permit.encode().unwrap())
                    .unwrap()
                    .unwrap();
                forged.body.request = other.clone();
                assert_eq!(
                    forged.verify(&token, &other),
                    Err(JoinRejection::Authentication)
                );
            }
        }
    }

    #[test]
    fn altered_seal_proof_and_refusal_domain_are_rejected() {
        let (token, request) = fixture(TrustMode::Token);
        let mut permit = FinalizationOnlyPermit::issue(&token, &request, [5; 32]).unwrap();
        permit.body.seal_id[0] ^= 1;
        assert_eq!(
            permit.verify(&token, &request),
            Err(JoinRejection::Authentication)
        );
        permit.body.seal_id[0] ^= 1;
        permit.proof[0] ^= 1;
        assert_eq!(
            permit.verify(&token, &request),
            Err(JoinRejection::Authentication)
        );
        // Even a MAC over the identical body under the refusal key is invalid.
        permit.proof = super::super::metadata::proof(
            &token,
            "aiperf.join.admission.refusal.v1",
            &encode_bounded(&permit.body).unwrap(),
            &[],
        );
        assert_eq!(
            permit.verify(&token, &request),
            Err(JoinRejection::Authentication)
        );

        let authority = JoinAuthority::new(
            request.run_id,
            request.trust,
            token.clone(),
            request.compatibility.clone(),
        )
        .unwrap();
        let refusal =
            AdmissionRefusal::issue(&authority, &request, JoinRejection::InProgress).unwrap();
        assert!(FinalizationOnlyPermit::decode(&refusal).unwrap().is_none());
        // Reframing a valid signed refusal cannot turn it into a permit.
        let mut framed = Vec::from(FRAME_MARKER);
        framed.push(FRAME_VERSION);
        framed.extend_from_slice(&(refusal.len() as u32).to_le_bytes());
        framed.extend_from_slice(&refusal);
        assert!(FinalizationOnlyPermit::decode(&framed).is_err());
        let value: serde_json::Value = decode_bounded(&refusal).unwrap();
        permit.proof = serde_json::from_value(value["proof"].clone()).unwrap();
        assert_eq!(
            permit.verify(&token, &request),
            Err(JoinRejection::Authentication)
        );
    }

    fn authority(token: &RunToken, request: &JoinRequest) -> JoinAuthority {
        JoinAuthority::new(
            request.run_id,
            request.trust,
            token.clone(),
            request.compatibility.clone(),
        )
        .unwrap()
    }

    #[test]
    fn authority_helpers_validate_baseline_and_authenticate_without_exposing_token() {
        for trust in [TrustMode::Token, TrustMode::Mac] {
            let (token, request) = fixture(trust);
            let authority = authority(&token, &request);
            let permit =
                FinalizationOnlyPermit::issue_for_authority(&authority, &request, [5; 32]).unwrap();
            assert_eq!(
                permit.verify_for_authority(&authority, &request),
                Ok([5; 32])
            );
            assert_eq!(
                permit.encode().unwrap(),
                FinalizationOnlyPermit::issue(&token, &request, [5; 32])
                    .unwrap()
                    .encode()
                    .unwrap()
            );
            let wrong_token = RunToken::parse("ffeeddccbbaa99887766554433221100").unwrap();
            let wrong_authority = JoinAuthority::new(
                request.run_id,
                trust,
                wrong_token,
                request.compatibility.clone(),
            )
            .unwrap();
            assert_eq!(
                permit.verify_for_authority(&wrong_authority, &request),
                Err(JoinRejection::Authentication)
            );
            let changes: &[fn(&mut JoinRequest)] = &[
                |r| r.run_id[0] ^= 1,
                |r| {
                    r.trust = if r.trust == TrustMode::Token {
                        TrustMode::Mac
                    } else {
                        TrustMode::Token
                    }
                },
                |r| r.compatibility.config_digest[0] ^= 1,
                |r| r.session_id = [0; 16],
            ];
            for change in changes {
                let mut invalid = request.clone();
                change(&mut invalid);
                assert!(
                    FinalizationOnlyPermit::issue_for_authority(&authority, &invalid, [5; 32],)
                        .is_err()
                );
                assert!(permit.verify_for_authority(&authority, &invalid).is_err());
                assert!(
                    FinalizationOnlyReceipt::issue_after_redemption(&authority, &invalid, [5; 32],)
                        .is_err()
                );
            }
        }
    }

    #[test]
    fn redemption_receipt_roundtrip_is_deterministic_in_both_trust_modes() {
        for trust in [TrustMode::Token, TrustMode::Mac] {
            let (token, request) = fixture(trust);
            let authority = authority(&token, &request);
            let receipt =
                FinalizationOnlyReceipt::issue_after_redemption(&authority, &request, [5; 32])
                    .unwrap();
            let bytes = receipt.encode().unwrap();
            assert!(bytes.len() <= MAX_JOIN_BYTES);
            assert_eq!(
                bytes,
                FinalizationOnlyReceipt::issue_after_redemption(&authority, &request, [5; 32])
                    .unwrap()
                    .encode()
                    .unwrap()
            );
            let decoded = FinalizationOnlyReceipt::decode(&bytes).unwrap().unwrap();
            assert_eq!(decoded.verify(&token, &request, [5; 32]), Ok(()));
            assert_eq!(decoded.encode().unwrap(), bytes);
            assert!(decode_bounded::<serde_json::Value>(&bytes).is_err());
            assert!(!String::from_utf8_lossy(&bytes).contains(&token.expose_private()));
        }
    }

    #[test]
    fn redemption_receipt_binds_token_request_seal_and_proof() {
        let changes: &[fn(&mut JoinRequest)] = &[
            |r| r.run_id[0] ^= 1,
            |r| r.member = MemberId::WorkerGroup(1),
            |r| r.session_id[0] ^= 1,
            |r| r.client_nonce[0] ^= 1,
            |r| r.incarnation += 1,
            |r| r.compatibility.config_digest[0] ^= 1,
            |r| {
                r.registration_binding =
                    RegistrationBinding::new(&[3; 16], b"worker", &[2; 16], b"controller", None)
                        .unwrap()
            },
        ];
        for trust in [TrustMode::Token, TrustMode::Mac] {
            let (token, request) = fixture(trust);
            let receipt = FinalizationOnlyReceipt::issue_after_redemption(
                &authority(&token, &request),
                &request,
                [5; 32],
            )
            .unwrap();
            let bytes = receipt.encode().unwrap();
            let wrong_token = RunToken::parse("ffeeddccbbaa99887766554433221100").unwrap();
            assert_eq!(
                receipt.verify(&wrong_token, &request, [5; 32]),
                Err(JoinRejection::Authentication)
            );
            assert_eq!(
                receipt.verify(&token, &request, [6; 32]),
                Err(JoinRejection::Authentication)
            );
            for change in changes {
                let mut other = request.clone();
                change(&mut other);
                assert_eq!(
                    receipt.verify(&token, &other, [5; 32]),
                    Err(JoinRejection::Authentication)
                );
                let mut forged = FinalizationOnlyReceipt::decode(&bytes).unwrap().unwrap();
                forged.body.request = other.clone();
                assert_eq!(
                    forged.verify(&token, &other, [5; 32]),
                    Err(JoinRejection::Authentication)
                );
            }
            let mut forged = FinalizationOnlyReceipt::decode(&bytes).unwrap().unwrap();
            forged.body.redeemed_seal_id[0] ^= 1;
            assert_eq!(
                forged.verify(&token, &request, [5; 32]),
                Err(JoinRejection::Authentication)
            );
            assert_eq!(
                forged.verify(&token, &request, forged.body.redeemed_seal_id),
                Err(JoinRejection::Authentication)
            );
            let mut forged = FinalizationOnlyReceipt::decode(&bytes).unwrap().unwrap();
            forged.proof[0] ^= 1;
            let decoded = FinalizationOnlyReceipt::decode(&forged.encode().unwrap())
                .unwrap()
                .unwrap();
            assert_eq!(
                decoded.verify(&token, &request, [5; 32]),
                Err(JoinRejection::Authentication)
            );
        }
    }

    #[test]
    fn permit_and_redemption_receipt_cannot_reflect_into_each_other() {
        for trust in [TrustMode::Token, TrustMode::Mac] {
            let (token, request) = fixture(trust);
            let mut permit = FinalizationOnlyPermit::issue(&token, &request, [5; 32]).unwrap();
            let mut receipt = FinalizationOnlyReceipt::issue_after_redemption(
                &authority(&token, &request),
                &request,
                [5; 32],
            )
            .unwrap();
            assert!(
                FinalizationOnlyPermit::decode(&receipt.encode().unwrap())
                    .unwrap()
                    .is_none()
            );
            assert!(
                FinalizationOnlyReceipt::decode(&permit.encode().unwrap())
                    .unwrap()
                    .is_none()
            );
            // Even changing the marker cannot reinterpret the strict body shape.
            assert!(
                FinalizationOnlyPermit::decode(&encode_frame(FRAME_MARKER, &receipt).unwrap())
                    .is_err()
            );
            assert!(
                FinalizationOnlyReceipt::decode(
                    &encode_frame(RECEIPT_FRAME_MARKER, &permit).unwrap()
                )
                .is_err()
            );
            std::mem::swap(&mut receipt.proof, &mut permit.proof);
            assert_eq!(
                receipt.verify(&token, &request, [5; 32]),
                Err(JoinRejection::Authentication)
            );
            assert_eq!(
                permit.verify(&token, &request),
                Err(JoinRejection::Authentication)
            );
            // Independent payload shapes are not the only barrier: identical
            // receipt bytes authenticated under the permit domain also fail.
            receipt.proof = body_proof(&token, PROOF_DOMAIN, &receipt.body).unwrap();
            assert_eq!(
                receipt.verify(&token, &request, [5; 32]),
                Err(JoinRejection::Authentication)
            );
            permit.proof = body_proof(&token, RECEIPT_PROOF_DOMAIN, &permit.body).unwrap();
            assert_eq!(
                permit.verify(&token, &request),
                Err(JoinRejection::Authentication)
            );
        }
    }

    #[test]
    fn malformed_redemption_receipt_frames_fail_closed() {
        let (token, request) = fixture(TrustMode::Token);
        let bytes = FinalizationOnlyReceipt::issue_after_redemption(
            &authority(&token, &request),
            &request,
            [5; 32],
        )
        .unwrap()
        .encode()
        .unwrap();
        let header_len = RECEIPT_FRAME_MARKER.len() + 1 + 4;
        for end in 0..bytes.len() {
            assert!(FinalizationOnlyReceipt::decode(&bytes[..end]).is_err());
        }
        let mut trailing = bytes.clone();
        trailing.push(0);
        assert!(FinalizationOnlyReceipt::decode(&trailing).is_err());
        let mut trailing_json = bytes.clone();
        trailing_json.push(b' ');
        trailing_json[RECEIPT_FRAME_MARKER.len() + 1..header_len].copy_from_slice(
            &u32::try_from(bytes.len() + 1 - header_len)
                .unwrap()
                .to_le_bytes(),
        );
        assert!(FinalizationOnlyReceipt::decode(&trailing_json).is_err());
        let mut unknown_field: serde_json::Value = decode_bounded(&bytes[header_len..]).unwrap();
        unknown_field["body"]["executable_run"] = serde_json::json!({});
        assert!(
            FinalizationOnlyReceipt::decode(
                &encode_frame(RECEIPT_FRAME_MARKER, &unknown_field).unwrap()
            )
            .is_err()
        );
        let mut version = bytes.clone();
        version[RECEIPT_FRAME_MARKER.len()] ^= 1;
        assert!(FinalizationOnlyReceipt::decode(&version).is_err());
        let mut length = bytes.clone();
        length[RECEIPT_FRAME_MARKER.len() + 1..header_len].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(FinalizationOnlyReceipt::decode(&length).is_err());
        let mut malformed = bytes.clone();
        malformed[header_len] = b'!';
        assert!(FinalizationOnlyReceipt::decode(&malformed).is_err());
        let mut oversized = bytes.clone();
        oversized.resize(MAX_JOIN_BYTES + 1, b' ');
        assert!(matches!(
            FinalizationOnlyReceipt::decode(&oversized),
            Err(JoinRejection::Limit)
        ));
    }

    #[test]
    fn oversized_nonpermit_family_defers_to_its_own_decoder() {
        let bytes = serde_json::to_vec(&serde_json::json!({
            "ordinary": "x".repeat(MAX_JOIN_BYTES),
        }))
        .unwrap();
        assert!(bytes.len() > MAX_JOIN_BYTES);
        assert!(FinalizationOnlyPermit::decode(&bytes).unwrap().is_none());
        assert!(FinalizationOnlyReceipt::decode(&bytes).unwrap().is_none());
    }

    #[test]
    fn matching_malformed_trailing_and_oversized_frames_fail_closed() {
        let (token, request) = fixture(TrustMode::Token);
        let bytes = FinalizationOnlyPermit::issue(&token, &request, [5; 32])
            .unwrap()
            .encode()
            .unwrap();
        for end in 0..bytes.len() {
            assert!(FinalizationOnlyPermit::decode(&bytes[..end]).is_err());
        }
        let mut trailing = bytes.clone();
        trailing.push(0);
        assert!(FinalizationOnlyPermit::decode(&trailing).is_err());
        let mut trailing_json = bytes.clone();
        trailing_json.push(b' ');
        let payload_len = u32::try_from(trailing_json.len() - HEADER_LEN).unwrap();
        trailing_json[FRAME_MARKER.len() + 1..HEADER_LEN]
            .copy_from_slice(&payload_len.to_le_bytes());
        assert!(FinalizationOnlyPermit::decode(&trailing_json).is_err());
        let mut payload: serde_json::Value = decode_bounded(&bytes[HEADER_LEN..]).unwrap();
        payload["body"]["executable_run"] = serde_json::json!({});
        let payload = encode_bounded(&payload).unwrap();
        let mut unknown_field = Vec::from(&bytes[..HEADER_LEN]);
        unknown_field[FRAME_MARKER.len() + 1..HEADER_LEN]
            .copy_from_slice(&u32::try_from(payload.len()).unwrap().to_le_bytes());
        unknown_field.extend_from_slice(&payload);
        assert!(FinalizationOnlyPermit::decode(&unknown_field).is_err());
        let mut version = bytes.clone();
        version[FRAME_MARKER.len()] ^= 1;
        assert!(FinalizationOnlyPermit::decode(&version).is_err());
        let mut length = bytes.clone();
        length[FRAME_MARKER.len() + 1..HEADER_LEN].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(FinalizationOnlyPermit::decode(&length).is_err());
        let mut malformed = bytes.clone();
        malformed[HEADER_LEN] = b'!';
        assert!(FinalizationOnlyPermit::decode(&malformed).is_err());
        let mut oversized = bytes.clone();
        oversized.resize(MAX_JOIN_BYTES + 1, b' ');
        assert!(matches!(
            FinalizationOnlyPermit::decode(&oversized),
            Err(JoinRejection::Limit)
        ));
        // Matching framing never grants fallback, even if its proof is bad.
        let mut bad = FinalizationOnlyPermit::decode(&bytes).unwrap().unwrap();
        bad.proof[0] ^= 1;
        let decoded = FinalizationOnlyPermit::decode(&bad.encode().unwrap())
            .unwrap()
            .unwrap();
        assert_eq!(
            decoded.verify(&token, &request),
            Err(JoinRejection::Authentication)
        );
        assert!(
            FinalizationOnlyPermit::decode(b"{\"ordinary\":true}")
                .unwrap()
                .is_none()
        );
    }
}
