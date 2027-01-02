// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use serde_json::{Value, json};

use super::*;
use crate::distributed::join::{
    MAX_JOIN_BYTES,
    ledger::{AdmissionAttempt, AdmissionLedger},
    mac::SessionSide,
};

fn token() -> RunToken {
    RunToken::parse("0123456789abcdef0123456789abcdef").unwrap()
}
fn descriptor() -> CompatibilityDescriptor {
    CompatibilityDescriptor {
        join_version: JOIN_VERSION,
        run_protocol_version: RUN_PROTOCOL_VERSION,
        credit_flow: false,
        build: BuildIdentity {
            source_tree: [1; 32],
            lockfile: [2; 32],
            features: [3; 32],
        },
        capabilities: 7,
        config_digest: [4; 32],
    }
}
fn hello(trust: TrustMode) -> BootstrapHello {
    let mut hello = BootstrapHello {
        run_id: [1; 16],
        member: MemberId::WorkerGroup(0),
        session_id: [2; 16],
        client_nonce: [3; 32],
        trust,
        join_version: JOIN_VERSION,
        run_protocol_version: RUN_PROTOCOL_VERSION,
        build: descriptor().build,
        capabilities: 7,
        registration_binding: super::super::binding::RegistrationBinding::new(
            &[1; 16],
            b"worker",
            &[2; 16],
            b"controller",
            None,
        )
        .unwrap(),
        worker_proof: [0; 32],
    };
    sign_hello(&mut hello);
    hello
}
fn sign_hello(hello: &mut BootstrapHello) {
    hello.worker_proof = hello.proof(&token()).unwrap();
}
fn authority(trust: TrustMode) -> JoinAuthority {
    JoinAuthority::new([1; 16], trust, token(), descriptor()).unwrap()
}
fn ledger(trust: TrustMode) -> AdmissionLedger {
    AdmissionLedger::new(authority(trust), 2).unwrap()
}
fn mutate(value: &mut Value, path: &str) {
    let field = value.pointer_mut(path).unwrap();
    *field = json!(field.as_u64().unwrap() ^ 1);
}

#[test]
fn one_startup_metadata_exchange_then_strict_join_in_both_modes() {
    for trust in [TrustMode::Token, TrustMode::Mac] {
        let ledger = ledger(trust);
        let mut client = BootstrapClient::new(hello(trust), token()).unwrap();
        assert!(client.expected_descriptor().is_none());
        let hello = BootstrapHello::decode(&client.hello().encode().unwrap()).unwrap();
        let offer = ledger.bootstrap_offer(&hello, [5; 32]).unwrap();
        assert_eq!(offer, ledger.bootstrap_offer(&hello, [5; 32]).unwrap());
        assert_eq!(ledger.admitted_count(), 0);
        let request = client.accept_bytes(&offer.encode().unwrap()).unwrap();
        assert_eq!(client.expected_descriptor(), Some(&descriptor()));
        assert_eq!(client.accept(&offer).unwrap(), request);
        assert_eq!(request.run_id, hello.run_id);
        assert_eq!(request.member, hello.member);
        assert_eq!(request.session_id, hello.session_id);
        assert_eq!(request.client_nonce, hello.client_nonce);
        assert_eq!(request.compatibility.build, hello.build);
        assert_eq!(request.compatibility.capabilities, hello.capabilities);
        assert_eq!(request.trust, trust);
        let auth = authority(trust);
        let assigned_request = JoinRequest {
            incarnation: 1,
            ..request.clone()
        };
        let verified = match trust {
            TrustMode::Token => auth
                .authenticate_token(assigned_request.clone(), &token())
                .unwrap(),
            TrustMode::Mac => {
                let challenge = auth.mac_challenge(&assigned_request).unwrap();
                let (proof, _) = challenge.respond(&token(), &assigned_request).unwrap();
                auth.authenticate_mac(assigned_request.clone(), &challenge, &proof)
                    .unwrap()
                    .0
            }
        };
        let AdmissionAttempt::Preparing(transaction) = ledger.begin(verified.clone()).unwrap()
        else {
            panic!("new join")
        };
        let reply = transaction.commit().unwrap();
        let AdmissionAttempt::Cached(cached) = ledger.begin(verified).unwrap() else {
            panic!("cached retry")
        };
        assert_eq!(reply, cached);
        assert_eq!(ledger.admitted_count(), 1);
        assert_eq!(ledger.bootstrap_offer(&hello, [5; 32]).unwrap(), offer);
        assert_eq!(client.accept(&offer).unwrap(), request);
        assert_eq!(ledger.admitted_count(), 1);
    }
}

#[test]
fn hello_has_no_unknown_config_digest_envelope_or_secret_and_is_small() {
    let ledger = ledger(TrustMode::Mac);
    let hello = hello(TrustMode::Mac);
    let offer = ledger.bootstrap_offer(&hello, [5; 32]).unwrap();
    let hello_wire = hello.encode().unwrap();
    let value: Value = serde_json::from_slice(&hello_wire).unwrap();
    for field in [
        "config_digest",
        "compatibility",
        "envelope",
        "token",
        "api_key",
        "endpoint",
    ] {
        assert!(value.get(field).is_none());
    }
    for bytes in [&hello_wire, &offer.encode().unwrap()] {
        assert!(bytes.len() < MAX_JOIN_BYTES / 2);
        assert!(!String::from_utf8_lossy(bytes).contains(&token().expose_private()));
    }
    let client = BootstrapClient::new(hello, token()).unwrap();
    assert!(!format!("{client:?} {offer:?}").contains(&token().expose_private()));
}

#[test]
fn every_hello_identity_field_is_authenticated_before_metadata_response() {
    let ledger = ledger(TrustMode::Mac);
    let original = hello(TrustMode::Mac);
    for path in [
        "/run_id/0",
        "/member/id",
        "/session_id/0",
        "/client_nonce/0",
        "/join_version",
        "/run_protocol_version",
        "/build/source_tree/0",
        "/build/lockfile/0",
        "/build/features/0",
        "/capabilities",
        "/worker_proof/0",
    ] {
        let mut value = serde_json::to_value(&original).unwrap();
        mutate(&mut value, path);
        let tampered = BootstrapHello::decode(&serde_json::to_vec(&value).unwrap()).unwrap();
        assert_eq!(
            ledger.bootstrap_offer(&tampered, [5; 32]).unwrap_err(),
            JoinRejection::Authentication,
            "{path}"
        );
    }
    let mut tampered = original;
    tampered.trust = TrustMode::Token;
    assert_eq!(
        ledger.bootstrap_offer(&tampered, [5; 32]).unwrap_err(),
        JoinRejection::Authentication
    );
    assert_eq!(ledger.admitted_count(), 0);
}

#[test]
fn controller_denials_are_authenticated_actionable_and_never_reserve_membership() {
    let ledger = ledger(TrustMode::Mac);
    let changes: Vec<(BootstrapHello, BootstrapRejection)> = vec![
        (
            {
                let mut h = hello(TrustMode::Mac);
                h.run_id[0] ^= 1;
                h
            },
            BootstrapRejection::RunMismatch,
        ),
        (hello(TrustMode::Token), BootstrapRejection::TrustMismatch),
        (
            {
                let mut h = hello(TrustMode::Mac);
                h.join_version += 1;
                h
            },
            BootstrapRejection::ProtocolMismatch,
        ),
        (
            {
                let mut h = hello(TrustMode::Mac);
                h.run_protocol_version += 1;
                h
            },
            BootstrapRejection::ProtocolMismatch,
        ),
        (
            {
                let mut h = hello(TrustMode::Mac);
                h.build.source_tree[0] ^= 1;
                h
            },
            BootstrapRejection::BuildMismatch,
        ),
        (
            {
                let mut h = hello(TrustMode::Mac);
                h.build.lockfile[0] ^= 1;
                h
            },
            BootstrapRejection::BuildMismatch,
        ),
        (
            {
                let mut h = hello(TrustMode::Mac);
                h.build.features[0] ^= 1;
                h
            },
            BootstrapRejection::BuildMismatch,
        ),
        (
            {
                let mut h = hello(TrustMode::Mac);
                h.build.source_tree = [0; 32];
                h
            },
            BootstrapRejection::BuildMismatch,
        ),
        (
            {
                let mut h = hello(TrustMode::Mac);
                h.capabilities ^= 1;
                h
            },
            BootstrapRejection::CapabilityMismatch,
        ),
        (
            {
                let mut h = hello(TrustMode::Mac);
                h.member = MemberId::WorkerGroup(2);
                h
            },
            BootstrapRejection::UnplannedMember,
        ),
    ];
    for (mut hello, reason) in changes {
        sign_hello(&mut hello);
        let offer = ledger.bootstrap_offer(&hello, [5; 32]).unwrap();
        // Simulate an older/unknown executable's own supported constants/stamp:
        // a current binary's public constructor rejects those locally already.
        let mut client = BootstrapClient {
            hello,
            token: token(),
            frozen: None,
        };
        assert_eq!(client.accept(&offer), Err(BootstrapError::Rejected(reason)));
        assert!(client.expected_descriptor().is_none());
        let diagnostic = reason.to_string();
        assert!(!diagnostic.is_empty());
        assert!(!diagnostic.contains(&token().expose_private()));
        let mut forged = offer;
        forged.body.status = OfferStatus::Ready;
        assert_eq!(client.accept(&forged), Err(BootstrapError::Unverified));
    }
    assert_eq!(ledger.admitted_count(), 0);
}

#[test]
fn offer_tampering_cannot_freeze_metadata_or_steer_a_fatal_error_or_downgrade() {
    let ledger = ledger(TrustMode::Mac);
    let mut client = BootstrapClient::new(hello(TrustMode::Mac), token()).unwrap();
    let offer = ledger.bootstrap_offer(client.hello(), [5; 32]).unwrap();
    for path in [
        "/body/hello/run_id/0",
        "/body/hello/member/id",
        "/body/hello/session_id/0",
        "/body/hello/client_nonce/0",
        "/body/hello/worker_proof/0",
        "/body/controller_run_id/0",
        "/body/compatibility/join_version",
        "/body/compatibility/run_protocol_version",
        "/body/compatibility/build/source_tree/0",
        "/body/compatibility/build/lockfile/0",
        "/body/compatibility/build/features/0",
        "/body/compatibility/capabilities",
        "/body/compatibility/config_digest/0",
        "/controller_nonce/0",
        "/controller_proof/0",
    ] {
        let mut value = serde_json::to_value(&offer).unwrap();
        mutate(&mut value, path);
        assert_eq!(
            client.accept_bytes(&serde_json::to_vec(&value).unwrap()),
            Err(BootstrapError::Unverified),
            "{path}"
        );
        assert!(client.expected_descriptor().is_none());
    }
    for path in ["/body/trust", "/body/hello/trust"] {
        let mut value = serde_json::to_value(&offer).unwrap();
        *value.pointer_mut(path).unwrap() = json!("token");
        assert_eq!(
            client.accept_bytes(&serde_json::to_vec(&value).unwrap()),
            Err(BootstrapError::Unverified)
        );
    }
    let mut value = serde_json::to_value(&offer).unwrap();
    value["body"]["status"] = json!({"status":"rejected", "reason":"build_mismatch"});
    assert_eq!(
        client.accept_bytes(&serde_json::to_vec(&value).unwrap()),
        Err(BootstrapError::Unverified)
    );
    assert!(client.accept(&offer).is_ok());
}

#[test]
fn worker_compares_its_own_build_even_if_authenticated_controller_marks_offer_ready() {
    let ledger = ledger(TrustMode::Mac);
    let original = ledger
        .bootstrap_offer(&hello(TrustMode::Mac), [5; 32])
        .unwrap();
    for (field, reason) in [
        (0, BootstrapRejection::BuildMismatch),
        (1, BootstrapRejection::CapabilityMismatch),
        (2, BootstrapRejection::ProtocolMismatch),
        (3, BootstrapRejection::TrustMismatch),
        (4, BootstrapRejection::RunMismatch),
    ] {
        let mut offer = original.clone();
        match field {
            0 => offer.body.compatibility.build.source_tree[0] ^= 1,
            1 => offer.body.compatibility.capabilities ^= 1,
            2 => offer.body.compatibility.join_version += 1,
            3 => offer.body.trust = TrustMode::Token,
            _ => offer.body.controller_run_id[0] ^= 1,
        }
        let body = encode_bounded(&offer.body).unwrap();
        offer.controller_proof = proof(
            &token(),
            "aiperf.join.bootstrap.offer.v1",
            &body,
            &offer.controller_nonce,
        );
        let mut client = BootstrapClient::new(hello(TrustMode::Mac), token()).unwrap();
        assert_eq!(client.accept(&offer), Err(BootstrapError::Rejected(reason)));
        assert!(client.expected_descriptor().is_none());
    }
}

#[test]
fn stale_authenticated_offers_from_other_sessions_nonces_runs_and_roles_are_unverified() {
    let ledger = ledger(TrustMode::Mac);
    let mut client = BootstrapClient::new(hello(TrustMode::Mac), token()).unwrap();
    for change in 0..6 {
        let mut other = hello(TrustMode::Mac);
        match change {
            0 => other.session_id[0] ^= 1,
            1 => other.client_nonce[0] ^= 1,
            2 => other.run_id[0] ^= 1,
            3 => other.member = MemberId::WorkerGroup(1),
            4 => other.trust = TrustMode::Token,
            _ => other.capabilities ^= 1,
        }
        sign_hello(&mut other);
        let offer = ledger.bootstrap_offer(&other, [5; 32]).unwrap();
        assert_eq!(client.accept(&offer), Err(BootstrapError::Unverified));
        assert!(client.expected_descriptor().is_none());
    }
    assert_eq!(ledger.admitted_count(), 0);
}

#[test]
fn first_authenticated_descriptor_is_frozen_not_replaced_by_later_metadata() {
    let ledger = ledger(TrustMode::Mac);
    let mut client = BootstrapClient::new(hello(TrustMode::Mac), token()).unwrap();
    let original = ledger.bootstrap_offer(client.hello(), [5; 32]).unwrap();
    let request = client.accept(&original).unwrap();
    let mut changed = descriptor();
    changed.config_digest[0] ^= 1;
    let other = AdmissionLedger::new(
        JoinAuthority::new([1; 16], TrustMode::Mac, token(), changed).unwrap(),
        2,
    )
    .unwrap();
    let changed = other.bootstrap_offer(client.hello(), [5; 32]).unwrap();
    assert_eq!(
        client.accept(&changed),
        Err(BootstrapError::Rejected(BootstrapRejection::ConfigMismatch))
    );
    assert_eq!(client.expected_descriptor(), Some(&request.compatibility));
    assert_eq!(client.accept(&original).unwrap(), request);
    let mut wrong_final_request = request;
    wrong_final_request.compatibility.config_digest[0] ^= 1;
    assert_eq!(
        authority(TrustMode::Mac)
            .mac_challenge(&wrong_final_request)
            .unwrap_err(),
        JoinRejection::ConfigMismatch
    );
}

#[test]
fn wrong_psk_reflection_and_malformed_replies_cannot_become_trusted_denials() {
    let ledger = ledger(TrustMode::Mac);
    let hello = hello(TrustMode::Mac);
    let offer = ledger.bootstrap_offer(&hello, [5; 32]).unwrap();
    let wrong = RunToken::parse("ffffffffffffffffffffffffffffffff").unwrap();
    let mut wrong_hello = hello.clone();
    wrong_hello.worker_proof = wrong_hello.proof(&wrong).unwrap();
    assert_eq!(
        ledger.bootstrap_offer(&wrong_hello, [5; 32]).unwrap_err(),
        JoinRejection::Authentication
    );
    assert!(matches!(
        BootstrapClient::new(hello.clone(), wrong),
        Err(JoinRejection::Authentication)
    ));
    let mut client = BootstrapClient::new(hello.clone(), token()).unwrap();
    let mut reflected = offer.clone();
    reflected.controller_proof = hello.worker_proof;
    assert_eq!(client.accept(&reflected), Err(BootstrapError::Unverified));
    let mut reflected = hello;
    reflected.worker_proof = offer.controller_proof;
    assert_eq!(
        ledger.bootstrap_offer(&reflected, [5; 32]).unwrap_err(),
        JoinRejection::Authentication
    );
    for bytes in [
        b"".as_slice(),
        b"{}".as_slice(),
        b"{\"error\":\"trust_mismatch\"}".as_slice(),
        &vec![b' '; MAX_JOIN_BYTES + 1],
    ] {
        assert_eq!(client.accept_bytes(bytes), Err(BootstrapError::Unverified));
    }
    assert!(client.accept(&offer).is_ok());
}

#[test]
fn strict_dtos_reject_unknown_missing_duplicate_fields_and_oversize_before_admission() {
    let ledger = ledger(TrustMode::Mac);
    let hello = hello(TrustMode::Mac);
    let offer = ledger.bootstrap_offer(&hello, [5; 32]).unwrap();
    let mut value = serde_json::to_value(&hello).unwrap();
    value["config_digest"] = json!([0]);
    assert!(BootstrapHello::decode(&serde_json::to_vec(&value).unwrap()).is_err());
    let mut value = serde_json::to_value(&offer).unwrap();
    value["body"]["compatibility"]["extra"] = json!(true);
    assert!(BootstrapOffer::decode(&serde_json::to_vec(&value).unwrap()).is_err());
    let mut value = serde_json::to_value(&offer).unwrap();
    value["body"]["status"] = json!({"status":"rejected", "reason":"unknown"});
    assert!(BootstrapOffer::decode(&serde_json::to_vec(&value).unwrap()).is_err());
    let mut value = serde_json::to_value(&hello).unwrap();
    value.as_object_mut().unwrap().remove("worker_proof");
    assert!(BootstrapHello::decode(&serde_json::to_vec(&value).unwrap()).is_err());
    let wire = String::from_utf8(hello.encode().unwrap()).unwrap();
    let duplicate = wire.replacen(
        "\"capabilities\":7",
        "\"capabilities\":7,\"capabilities\":7",
        1,
    );
    assert_ne!(wire, duplicate);
    assert!(BootstrapHello::decode(duplicate.as_bytes()).is_err());
    assert_eq!(
        BootstrapHello::decode(&vec![b' '; MAX_JOIN_BYTES + 1]).unwrap_err(),
        JoinRejection::Limit
    );
    assert_eq!(
        BootstrapOffer::decode(&vec![b' '; MAX_JOIN_BYTES + 1]).unwrap_err(),
        JoinRejection::Limit
    );
    assert_eq!(ledger.admitted_count(), 0);
}

#[test]
fn invalid_local_identity_fails_before_network_and_entropy_constructor_preserves_own_build() {
    for field in 0..3 {
        let mut hello = hello(TrustMode::Mac);
        match field {
            0 => hello.run_id = [0; 16],
            1 => hello.session_id = [0; 16],
            _ => hello.client_nonce = [0; 32],
        }
        sign_hello(&mut hello);
        assert!(matches!(
            BootstrapClient::new(hello.clone(), token()),
            Err(JoinRejection::InvalidData)
        ));
        assert_eq!(
            ledger(TrustMode::Mac)
                .bootstrap_offer(&hello, [5; 32])
                .unwrap_err(),
            JoinRejection::InvalidData
        );
    }
    let generated = BootstrapHello::new(
        [1; 16],
        MemberId::WorkerGroup(0),
        TrustMode::Mac,
        descriptor().build,
        7,
        &token(),
        hello(TrustMode::Mac).registration_binding,
    )
    .unwrap();
    assert_ne!(generated.session_id, [0; 16]);
    assert_ne!(generated.client_nonce, [0; 32]);
    assert_eq!(generated.build, descriptor().build);
    assert!(BootstrapClient::new(generated, token()).is_ok());
}

#[test]
fn session_identity_is_derived_per_member_and_nonce_stays_random() {
    let binding = hello(TrustMode::Token).registration_binding;
    let mint = |member: MemberId, run_id: [u8; 16], token: &RunToken| {
        BootstrapHello::new(
            run_id,
            member,
            TrustMode::Token,
            descriptor().build,
            7,
            token,
            binding,
        )
        .unwrap()
    };
    let first = mint(MemberId::WorkerGroup(0), [1; 16], &token());
    let restarted = mint(MemberId::WorkerGroup(0), [1; 16], &token());
    // A restarted process incarnation of the same member re-derives the same
    // session identity (so it reclaims its committed slot) while its per-process
    // client nonce is fresh (so retry bytes and MAC keys never repeat).
    assert_eq!(first.session_id, restarted.session_id);
    assert_ne!(first.client_nonce, restarted.client_nonce);
    // Another member, another run, or another run token each yields a different
    // identity, so no claimant can reproduce a slot identity outside its own.
    let other_member = mint(MemberId::WorkerGroup(1), [1; 16], &token());
    assert_ne!(first.session_id, other_member.session_id);
    let other_run = mint(MemberId::WorkerGroup(0), [2; 16], &token());
    assert_ne!(first.session_id, other_run.session_id);
    let other_token = mint(
        MemberId::WorkerGroup(0),
        [1; 16],
        &RunToken::parse("fedcba9876543210fedcba9876543210").unwrap(),
    );
    assert_ne!(first.session_id, other_token.session_id);
}

#[test]
fn partition_digest_is_authenticated_and_frozen_before_token_join() {
    for trust in [TrustMode::Token, TrustMode::Mac] {
        let ledger = ledger(trust);
        let mut client = BootstrapClient::new(hello(trust), token()).unwrap();
        assert_eq!(client.expected_partition_digest(), None);
        let offer = ledger.bootstrap_offer(client.hello(), [5; 32]).unwrap();
        let mut tampered = offer.clone();
        tampered.body.partition_digest = [6; 32];
        assert_eq!(client.accept(&tampered), Err(BootstrapError::Unverified));
        assert_eq!(client.expected_partition_digest(), None);
        let request = client.accept(&offer).unwrap();
        assert_eq!(client.expected_partition_digest(), Some([5; 32]));
        assert_eq!(client.accept(&offer).unwrap(), request);
        let changed = ledger.bootstrap_offer(client.hello(), [6; 32]).unwrap();
        assert_eq!(
            client.accept(&changed),
            Err(BootstrapError::Rejected(BootstrapRejection::ConfigMismatch))
        );
        assert_eq!(client.expected_partition_digest(), Some([5; 32]));
        assert_eq!(client.accept(&offer).unwrap(), request);
        assert_eq!(ledger.admitted_count(), 0);
        assert!(matches!(
            ledger.bootstrap_offer(client.hello(), [0; 32]),
            Err(JoinRejection::InvalidData)
        ));
    }
}

#[test]
fn metadata_proofs_bind_registration_peers_and_optional_artifact_digest() {
    let ledger = ledger(TrustMode::Mac);
    let mut client = BootstrapClient::new(hello(TrustMode::Mac), token()).unwrap();
    let offer = ledger.bootstrap_offer(client.hello(), [5; 32]).unwrap();
    let request = client.accept(&offer).unwrap();
    assert_eq!(
        request.registration_binding,
        client.hello().registration_binding
    );
    let mut tampered = client.hello().clone();
    tampered.registration_binding = super::super::binding::RegistrationBinding::new(
        &[1; 16],
        b"worker",
        &[2; 16],
        b"controller",
        Some([9; 32]),
    )
    .unwrap();
    assert!(matches!(
        ledger.bootstrap_offer(&tampered, [5; 32]),
        Err(JoinRejection::Authentication)
    ));
    sign_hello(&mut tampered);
    let mut other_client = BootstrapClient::new(tampered, token()).unwrap();
    assert_eq!(other_client.accept(&offer), Err(BootstrapError::Unverified));
    assert_eq!(ledger.admitted_count(), 0);
}

#[test]
fn repeated_metadata_does_not_reset_admitted_mac_replay_state() {
    let ledger = ledger(TrustMode::Mac);
    let mut client = BootstrapClient::new(hello(TrustMode::Mac), token()).unwrap();
    let offer = ledger.bootstrap_offer(client.hello(), [5; 32]).unwrap();
    let request = JoinRequest {
        incarnation: 1,
        ..client.accept(&offer).unwrap()
    };
    let auth = authority(TrustMode::Mac);
    let challenge = auth.mac_challenge(&request).unwrap();
    let (proof, worker_keys) = challenge.respond(&token(), &request).unwrap();
    let (verified, controller_keys) = auth.authenticate_mac(request, &challenge, &proof).unwrap();
    let AdmissionAttempt::Preparing(transaction) = ledger.begin(verified).unwrap() else {
        panic!("new join")
    };
    transaction.commit().unwrap();
    let mut sender = worker_keys
        .into_channels(SessionSide::Worker)
        .take_sender(super::super::mac::MacPurpose::Register)
        .unwrap();
    let mut receiver = controller_keys
        .into_channels(SessionSide::Controller)
        .take_receiver(super::super::mac::MacPurpose::Register)
        .unwrap();
    let frame = sender.seal_for_test(b"retained").unwrap().encode();
    receiver
        .open(super::super::mac::MacFrame::decode(&frame).unwrap())
        .unwrap();
    for _ in 0..3 {
        let retry = ledger.bootstrap_offer(client.hello(), [5; 32]).unwrap();
        assert_eq!(retry, offer);
        client.accept(&retry).unwrap();
    }
    assert_eq!(
        receiver.open(super::super::mac::MacFrame::decode(&frame).unwrap()),
        Err(JoinRejection::Replay)
    );
    assert_eq!(ledger.admitted_count(), 1);
}
