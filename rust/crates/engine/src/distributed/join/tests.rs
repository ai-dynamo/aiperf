// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};

use aiperf_core::config::model::{BenchmarkConfig, endpoint::Endpoint, run::BenchmarkRun};
use serde_json::json;

use super::ledger::{AdmissionAttempt, AdmissionInspection, AdmissionLedger};
use super::mac::{MacFrame, MacPurpose, SessionSide};
use super::*;
use aiperf_core::protocol::controller::join::projection::{LocalSecretSlots, SecretFreeRun};

fn token() -> RunToken {
    RunToken::parse("0123456789abcdef0123456789abcdef").unwrap()
}
fn run() -> BenchmarkRun {
    BenchmarkRun {
        benchmark_id: "run".into(),
        artifact_dir: "/tmp/artifacts".into(),
        cfg: BenchmarkConfig {
            endpoint: Some(Endpoint::materialized(
                "chat",
                vec!["https://llm.test/v1".into()],
            )),
            ..Default::default()
        },
        cli_command: None,
        label: String::new(),
        random_seed: Some(42),
        planned_replay_traces: BTreeSet::new(),
        authored_corpus_bounds: None,
        sweep_id: None,
        trial: 0,
        variation: None,
        variables: Default::default(),
    }
}
fn descriptor() -> CompatibilityDescriptor {
    CompatibilityDescriptor::for_run(
        BuildIdentity {
            source_tree: [1; 32],
            lockfile: [2; 32],
            features: [3; 32],
        },
        7,
        &SecretFreeRun::extract(&run()).unwrap().0,
    )
    .unwrap()
}
fn request(trust: TrustMode) -> JoinRequest {
    JoinRequest {
        run_id: [1; 16],
        member: MemberId::WorkerGroup(0),
        session_id: [2; 16],
        client_nonce: [3; 32],
        incarnation: 1,
        trust,
        registration_binding: binding::RegistrationBinding::new(
            &[1; 16],
            b"worker",
            &[2; 16],
            b"controller",
            None,
        )
        .unwrap(),
        compatibility: descriptor(),
    }
}
fn authority(trust: TrustMode) -> JoinAuthority {
    JoinAuthority::new([1; 16], trust, token(), descriptor()).unwrap()
}

#[test]
fn strict_environment_and_redacted_token() {
    assert_eq!(TrustMode::parse(None), Ok(TrustMode::Token));
    assert_eq!(TrustMode::parse(Some("mac")), Ok(TrustMode::Mac));
    for value in ["", "Mac", "token ", " mac", "signed", "false"] {
        assert_eq!(
            TrustMode::parse(Some(value)),
            Err(JoinRejection::InvalidTrust)
        );
    }
    for value in [
        "",
        "secret",
        "0123456789abcdef0123456789abcdef ",
        "zz23456789abcdef0123456789abcdef",
    ] {
        assert!(matches!(
            RunToken::parse(value),
            Err(JoinRejection::InvalidToken)
        ));
    }
    assert_eq!(format!("{:?}", token()), "RunToken(<redacted>)");
    assert!(
        RunToken::parse(&token().expose_private())
            .unwrap()
            .matches(&token())
    );
}

/// `MemberId` is name-tagged on the wire, so a join naming an unknown role is
/// undecodable rather than renumbered onto another role.
#[test]
fn member_id_wire_is_name_tagged_and_rejects_unknown_roles() {
    assert_eq!(
        serde_json::to_value(MemberId::WorkerGroup(3)).unwrap(),
        json!({"role": "worker_group", "id": 3})
    );
    assert!(serde_json::from_value::<MemberId>(json!({"role": "unknown_role", "id": 0})).is_err());
    let mut value = serde_json::to_value(request(TrustMode::Token)).unwrap();
    value["member"] = json!({"role": "unknown_role", "id": 0});
    assert_eq!(
        JoinRequest::decode(&serde_json::to_vec(&value).unwrap()),
        Err(JoinRejection::InvalidData)
    );
}

#[test]
fn strict_join_wire_rejects_unknown_and_oversized_fields() {
    let req = request(TrustMode::Token);
    assert_eq!(JoinRequest::decode(&req.encode().unwrap()).unwrap(), req);
    let mut value = serde_json::to_value(req).unwrap();
    value["extra"] = json!(true);
    assert_eq!(
        JoinRequest::decode(&serde_json::to_vec(&value).unwrap()),
        Err(JoinRejection::InvalidData)
    );
    assert_eq!(
        JoinRequest::decode(&vec![b' '; MAX_JOIN_BYTES + 1]),
        Err(JoinRejection::Limit)
    );
    value.as_object_mut().unwrap().remove("extra");
    value["compatibility"]["build"]["version"] = json!("1.0");
    assert_eq!(
        JoinRequest::decode(&serde_json::to_vec(&value).unwrap()),
        Err(JoinRejection::InvalidData)
    );
}

#[test]
fn controller_baseline_rejects_wrong_token_build_config_protocol_capabilities() {
    let authority = authority(TrustMode::Token);
    let good = request(TrustMode::Token);
    let wrong = RunToken::parse("ffffffffffffffffffffffffffffffff").unwrap();
    assert_eq!(
        authority
            .authenticate_token(good.clone(), &wrong)
            .unwrap_err(),
        JoinRejection::Authentication
    );
    for (mutated, expected) in [
        (
            {
                let mut r = good.clone();
                r.compatibility.build.source_tree[0] ^= 1;
                r
            },
            JoinRejection::BuildMismatch,
        ),
        (
            {
                let mut r = good.clone();
                r.compatibility.build.lockfile = [0; 32];
                r
            },
            JoinRejection::BuildMismatch,
        ),
        (
            {
                let mut r = good.clone();
                r.compatibility.build.features[0] ^= 1;
                r
            },
            JoinRejection::BuildMismatch,
        ),
        (
            {
                let mut r = good.clone();
                r.compatibility.config_digest[0] ^= 1;
                r
            },
            JoinRejection::ConfigMismatch,
        ),
        (
            {
                let mut r = good.clone();
                r.compatibility.join_version += 1;
                r
            },
            JoinRejection::ProtocolMismatch,
        ),
        (
            {
                let mut r = good.clone();
                r.compatibility.run_protocol_version += 1;
                r
            },
            JoinRejection::ProtocolMismatch,
        ),
        (
            {
                let mut r = good.clone();
                r.compatibility.capabilities ^= 1;
                r
            },
            JoinRejection::CapabilityMismatch,
        ),
        (
            {
                let mut r = good.clone();
                r.run_id[0] ^= 1;
                r
            },
            JoinRejection::RunMismatch,
        ),
        (
            {
                let mut r = good.clone();
                r.trust = TrustMode::Mac;
                r
            },
            JoinRejection::TrustMismatch,
        ),
    ] {
        assert_eq!(
            authority.authenticate_token(mutated, &token()).unwrap_err(),
            expected
        );
    }
}

#[test]
fn ledger_exact_retries_do_not_increment_and_conflicting_claims_refuse() {
    let auth = authority(TrustMode::Token);
    let ledger = AdmissionLedger::new(auth.clone(), 2).unwrap();
    let req = request(TrustMode::Token);
    let verified = auth.authenticate_token(req.clone(), &token()).unwrap();
    let AdmissionAttempt::Preparing(transaction) = ledger.begin(verified.clone()).unwrap() else {
        panic!("new claim")
    };
    assert!(matches!(
        ledger.begin(verified.clone()),
        Err(JoinRejection::InProgress)
    ));
    let mut conflict = req.clone();
    conflict.session_id[0] ^= 1;
    assert!(matches!(
        ledger.begin(auth.authenticate_token(conflict, &token()).unwrap()),
        Err(JoinRejection::ConflictingClaim)
    ));
    let reply = transaction.commit().unwrap();
    let AdmissionAttempt::Cached(cached) = ledger.begin(verified).unwrap() else {
        panic!("cached reply")
    };
    assert_eq!(reply, cached);
    assert_eq!(reply.encode().unwrap(), cached.encode().unwrap());
    assert_eq!(ledger.admitted_count(), 1);
    assert_eq!(ledger.planned_count(), 2);
    // A different session identity is refused on a committed slot too.
    let mut conflict = req.clone();
    conflict.session_id[0] ^= 1;
    assert!(matches!(
        ledger.begin(auth.authenticate_token(conflict, &token()).unwrap()),
        Err(JoinRejection::ConflictingClaim)
    ));
    let mut unplanned = req.clone();
    unplanned.member = MemberId::WorkerGroup(2);
    assert!(matches!(
        ledger.begin(auth.authenticate_token(unplanned, &token()).unwrap()),
        Err(JoinRejection::UnplannedMember)
    ));
}

#[test]
fn ledger_inspection_never_reserves_or_replaces_committed_authority() {
    let auth = authority(TrustMode::Token);
    let ledger = AdmissionLedger::new(auth.clone(), 1).unwrap();
    let original = request(TrustMode::Token);
    let verified = auth.authenticate_token(original.clone(), &token()).unwrap();
    assert!(matches!(
        ledger.inspect(&verified),
        Ok(AdmissionInspection::Vacant)
    ));
    assert_eq!(ledger.admitted_count(), 0);
    let AdmissionAttempt::Preparing(transaction) = ledger.begin(verified.clone()).unwrap() else {
        panic!("first claim")
    };
    let reply = transaction.commit().unwrap();
    assert!(
        matches!(ledger.inspect(&verified), Ok(AdmissionInspection::Cached(cached)) if cached == reply)
    );
    let mut next = original.clone();
    next.client_nonce[0] ^= 1;
    next.incarnation = 0;
    let negotiation = auth.authenticate_token(next.clone(), &token()).unwrap();
    for _ in 0..2 {
        assert!(matches!(
            ledger.inspect(&negotiation),
            Ok(AdmissionInspection::Negotiate)
        ));
    }
    let AdmissionAttempt::IncarnationRequired(assigned) = ledger.begin(negotiation).unwrap() else {
        panic!("negotiate")
    };
    assert_eq!(assigned, 2, "inspection cannot burn incarnation sequences");
    next.incarnation = assigned;
    let successor = auth.authenticate_token(next, &token()).unwrap();
    for _ in 0..2 {
        assert!(matches!(
            ledger.inspect(&successor),
            Ok(AdmissionInspection::Replacement)
        ));
        assert!(
            matches!(ledger.inspect(&verified), Ok(AdmissionInspection::Cached(cached)) if cached == reply)
        );
        assert_eq!(ledger.admitted_count(), 1);
    }
}

#[test]
fn ledger_readmits_a_restarted_incarnation_of_the_same_session_identity() {
    let auth = authority(TrustMode::Token);
    let ledger = AdmissionLedger::new(auth.clone(), 1).unwrap();
    let req = request(TrustMode::Token);
    let verified = auth.authenticate_token(req.clone(), &token()).unwrap();
    let AdmissionAttempt::Preparing(transaction) = ledger.begin(verified).unwrap() else {
        panic!("new claim")
    };
    let first_reply = transaction.commit().unwrap();
    assert_eq!(ledger.admitted_count(), 1);

    // The member's restarted process presents the SAME derived session identity
    // with fresh retry bytes (new client nonce, new registration binding): the
    // committed slot is reclaimed, not deadlocked against the dead predecessor.
    let mut restarted = req.clone();
    restarted.client_nonce[0] ^= 1;
    restarted.registration_binding = binding::RegistrationBinding::new(
        &[9; 16],
        b"worker-restarted",
        &[2; 16],
        b"controller",
        None,
    )
    .unwrap();
    restarted.incarnation = 0;
    let AdmissionAttempt::IncarnationRequired(assigned) = ledger
        .begin(
            auth.authenticate_token(restarted.clone(), &token())
                .unwrap(),
        )
        .unwrap()
    else {
        panic!("a fresh process negotiates its controller-assigned incarnation")
    };
    assert_eq!(assigned, 2);
    restarted.incarnation = assigned;
    let AdmissionAttempt::Preparing(transaction) = ledger
        .begin(
            auth.authenticate_token(restarted.clone(), &token())
                .unwrap(),
        )
        .unwrap()
    else {
        panic!("same session identity with fresh retry bytes re-admits")
    };
    assert!(transaction.replaces_committed());
    // The stale reply is already displaced: while the successor prepares, the
    // old exact retry conflicts with the in-progress replacement.
    let old_verified = auth.authenticate_token(req.clone(), &token()).unwrap();
    assert!(matches!(
        ledger.begin(old_verified),
        Err(JoinRejection::ConflictingClaim)
    ));
    let second_reply = transaction.commit().unwrap();
    assert_ne!(first_reply, second_reply);
    assert_eq!(second_reply.session_id, first_reply.session_id);
    assert_eq!(ledger.admitted_count(), 1);
    // The successor's own exact retry is cached.
    let AdmissionAttempt::Cached(cached) = ledger
        .begin(auth.authenticate_token(restarted, &token()).unwrap())
        .unwrap()
    else {
        panic!("successor's exact retry returns the cached reply")
    };
    assert_eq!(cached, second_reply);
}

#[test]
fn a_delayed_predecessor_retry_cannot_evict_the_committed_successor() {
    let auth = authority(TrustMode::Token);
    let ledger = AdmissionLedger::new(auth.clone(), 1).unwrap();
    let predecessor = request(TrustMode::Token);
    let AdmissionAttempt::Preparing(transaction) = ledger
        .begin(
            auth.authenticate_token(predecessor.clone(), &token())
                .unwrap(),
        )
        .unwrap()
    else {
        panic!("first incarnation prepares")
    };
    transaction.commit().unwrap();

    let mut successor = predecessor.clone();
    successor.client_nonce[0] ^= 1;
    successor.incarnation = 0;
    let AdmissionAttempt::IncarnationRequired(assigned) = ledger
        .begin(
            auth.authenticate_token(successor.clone(), &token())
                .unwrap(),
        )
        .unwrap()
    else {
        panic!("successor negotiates a new sequence")
    };
    successor.incarnation = assigned;
    let AdmissionAttempt::Preparing(transaction) = ledger
        .begin(
            auth.authenticate_token(successor.clone(), &token())
                .unwrap(),
        )
        .unwrap()
    else {
        panic!("successor prepares its replacement")
    };
    let successor_reply = transaction.commit().unwrap();
    assert_eq!(successor_reply.incarnation, 2);

    // A's original response may have been lost, but its delayed exact retry is
    // older than B's committed sequence and must not reclaim the member.
    assert!(matches!(
        ledger.begin(auth.authenticate_token(predecessor, &token()).unwrap()),
        Err(JoinRejection::ConflictingClaim)
    ));
    let AdmissionAttempt::Cached(cached) = ledger
        .begin(auth.authenticate_token(successor, &token()).unwrap())
        .unwrap()
    else {
        panic!("the current successor retains its cached admission")
    };
    assert_eq!(cached, successor_reply);
    assert_eq!(ledger.admitted_count(), 1);
}

#[test]
fn failed_preparation_rolls_back_the_slot() {
    let auth = authority(TrustMode::Token);
    let ledger = AdmissionLedger::new(auth.clone(), 1).unwrap();
    let first = auth
        .authenticate_token(request(TrustMode::Token), &token())
        .unwrap();
    {
        let _guard = ledger.begin(first).unwrap();
    }
    assert_eq!(ledger.admitted_count(), 0);
    let mut other = request(TrustMode::Token);
    other.session_id[0] ^= 1;
    let AdmissionAttempt::Preparing(transaction) = ledger
        .begin(auth.authenticate_token(other, &token()).unwrap())
        .unwrap()
    else {
        panic!("rolled back")
    };
    transaction.commit().unwrap();
    assert_eq!(ledger.admitted_count(), 1);
}

#[test]
fn simultaneous_claims_have_one_transaction_and_one_commit() {
    let auth = authority(TrustMode::Token);
    let ledger = Arc::new(AdmissionLedger::new(auth.clone(), 1).unwrap());
    let verified = auth
        .authenticate_token(request(TrustMode::Token), &token())
        .unwrap();
    let start = Arc::new(Barrier::new(8));
    let reserved = Arc::new(Barrier::new(8));
    let commits = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..8 {
            let (ledger, verified, start, reserved, commits) = (
                ledger.clone(),
                verified.clone(),
                start.clone(),
                reserved.clone(),
                &commits,
            );
            scope.spawn(move || {
                start.wait();
                let attempt = ledger.begin(verified);
                reserved.wait();
                match attempt {
                    Ok(AdmissionAttempt::Preparing(tx)) => {
                        tx.commit().unwrap();
                        commits.fetch_add(1, Ordering::SeqCst);
                    }
                    Err(JoinRejection::InProgress) => {}
                    _ => panic!("concurrent admission unexpectedly reused or conflicted"),
                }
            });
        }
    });
    assert_eq!(commits.load(Ordering::SeqCst), 1);
    assert_eq!(ledger.admitted_count(), 1);
}

#[test]
fn pending_receipt_preparation_rolls_back_and_exact_commit_cache_verifies() {
    let auth = authority(TrustMode::Token);
    let req = request(TrustMode::Token);
    let verified = auth.authenticate_token(req.clone(), &token()).unwrap();
    let ledger = AdmissionLedger::new(auth, 1).unwrap();
    let AdmissionAttempt::Preparing(tx) = ledger.begin(verified.clone()).unwrap() else {
        panic!("new join")
    };
    tx.proposed_reply().check(&req).unwrap();
    let prepared = tx.proposed_reply().encode().unwrap();
    assert_eq!(ledger.admitted_count(), 0);
    drop(tx);
    assert_eq!(ledger.admitted_count(), 0);
    let AdmissionAttempt::Preparing(tx) = ledger.begin(verified.clone()).unwrap() else {
        panic!("rolled back")
    };
    assert_eq!(tx.proposed_reply().encode().unwrap(), prepared);
    let committed = tx.commit().unwrap();
    committed.check(&req).unwrap();
    let AdmissionAttempt::Cached(cached) = ledger.begin(verified).unwrap() else {
        panic!("cached join")
    };
    cached.check(&req).unwrap();
    assert_eq!(cached.encode().unwrap(), prepared);
    assert_eq!(ledger.admitted_count(), 1);
}

#[test]
fn receipt_check_rejects_swapped_fields_and_changed_request_transcript() {
    for trust in [TrustMode::Token, TrustMode::Mac] {
        let auth = authority(trust);
        let req = request(trust);
        let verified = match trust {
            TrustMode::Token => auth.authenticate_token(req.clone(), &token()).unwrap(),
            TrustMode::Mac => {
                let challenge = auth.mac_challenge(&req).unwrap();
                let (proof, _) = challenge.respond(&token(), &req).unwrap();
                auth.authenticate_mac(req.clone(), &challenge, &proof)
                    .unwrap()
                    .0
            }
        };
        let ledger = AdmissionLedger::new(auth, 1).unwrap();
        let AdmissionAttempt::Preparing(tx) = ledger.begin(verified).unwrap() else {
            panic!("new join")
        };
        let reply = tx.proposed_reply().clone();
        reply.check(&req).unwrap();
        for field in 0..6 {
            let mut swapped = reply.clone();
            match field {
                0 => swapped.run_id[0] ^= 1,
                1 => swapped.member = MemberId::WorkerGroup(1),
                2 => swapped.session_id[0] ^= 1,
                3 => swapped.request_digest[0] ^= 1,
                4 => swapped.incarnation += 1,
                _ => {
                    swapped.trust = if trust == TrustMode::Token {
                        TrustMode::Mac
                    } else {
                        TrustMode::Token
                    }
                }
            }
            assert_eq!(swapped.check(&req), Err(JoinRejection::Authentication));
        }
        let mut changed = req.clone();
        changed.client_nonce[0] ^= 1;
        assert_eq!(reply.check(&changed), Err(JoinRejection::Authentication));
        changed = req;
        changed.compatibility.config_digest[0] ^= 1;
        assert_eq!(reply.check(&changed), Err(JoinRejection::Authentication));
        assert_eq!(ledger.admitted_count(), 0);
    }
}

#[test]
fn verified_admission_cannot_cross_an_authority_with_a_different_psk() {
    let a = authority(TrustMode::Token);
    let b = JoinAuthority::new(
        [1; 16],
        TrustMode::Token,
        RunToken::parse("ffffffffffffffffffffffffffffffff").unwrap(),
        descriptor(),
    )
    .unwrap();
    let ledger = AdmissionLedger::new(b, 1).unwrap();
    assert!(matches!(
        ledger.begin(
            a.authenticate_token(request(TrustMode::Token), &token())
                .unwrap()
        ),
        Err(JoinRejection::Authentication)
    ));
    assert_eq!(ledger.admitted_count(), 0);
}

#[test]
fn invalid_identity_and_roster_bounds_never_reserve_a_member() {
    let auth = authority(TrustMode::Token);
    assert!(matches!(
        AdmissionLedger::new(auth.clone(), 0),
        Err(JoinRejection::Limit)
    ));
    assert!(matches!(
        AdmissionLedger::new(auth.clone(), u32::MAX),
        Err(JoinRejection::Limit)
    ));
    let ledger = AdmissionLedger::new(auth.clone(), 1).unwrap();
    for is_session in [false, true] {
        let mut req = request(TrustMode::Token);
        if is_session {
            req.session_id = [0; 16];
        } else {
            req.client_nonce = [0; 32];
        }
        assert!(matches!(
            auth.authenticate_token(req, &token()),
            Err(JoinRejection::InvalidData)
        ));
    }
    assert_eq!(ledger.admitted_count(), 0);
}

#[test]
fn caller_raii_and_membership_both_rollback_on_preparation_failure() {
    struct Reservation<'a>(&'a AtomicUsize);
    impl Drop for Reservation<'_> {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::SeqCst);
        }
    }
    let resources = AtomicUsize::new(0);
    let auth = authority(TrustMode::Token);
    let ledger = AdmissionLedger::new(auth.clone(), 1).unwrap();
    let verified = auth
        .authenticate_token(request(TrustMode::Token), &token())
        .unwrap();
    let prepare = || -> Result<(), JoinRejection> {
        let AdmissionAttempt::Preparing(_transaction) = ledger.begin(verified.clone())? else {
            panic!("new reservation")
        };
        resources.fetch_add(1, Ordering::SeqCst);
        let _route = Reservation(&resources);
        Err(JoinRejection::InvalidData)
    };
    assert_eq!(prepare(), Err(JoinRejection::InvalidData));
    assert_eq!(resources.load(Ordering::SeqCst), 0);
    assert_eq!(ledger.admitted_count(), 0);
    let AdmissionAttempt::Preparing(transaction) = ledger.begin(verified).unwrap() else {
        panic!("rolled back")
    };
    transaction.commit().unwrap();
    assert_eq!(ledger.admitted_count(), 1);
}

#[test]
fn every_endpoint_and_nested_secret_roundtrips_without_raw_wire_secrets() {
    let mut run = run();
    let endpoint = run.cfg.endpoint.as_mut().unwrap();
    endpoint.api_key = Some("seeded-default-key".into());
    endpoint
        .headers
        .insert("X-Acme-Token".into(), "seeded-header-key".into());
    endpoint.urls =
        vec!["https://seeded-user:seeded-password@llm.test/v1?api_key=seeded-query-key".into()];
    endpoint.proxy = Some("https://proxy-user:seeded-proxy-password@proxy.test".into());
    endpoint.extra.insert(
        "nested".into(),
        json!({"client_secret": "seeded-extra-secret"}),
    );
    run.cfg.endpoint_profiles.insert("second".into(), json!({"api_key":"seeded-second-key", "headers":{"Authorization":"Bearer seeded-second-header"}, "urls":["https://two.test?token=seeded-second-url"]}));
    run.variables
        .insert("nested".into(), json!({"api_key":"seeded-variable-key"}));
    run.variables
        .insert("echo".into(), json!("copy seeded-default-key elsewhere"));
    let (projection, local) = SecretFreeRun::extract(&run).unwrap();
    let bytes = projection.encode().unwrap();
    let wire = std::str::from_utf8(&bytes).unwrap();
    for secret in [
        "seeded-default-key",
        "seeded-header-key",
        "seeded-user",
        "seeded-password",
        "seeded-query-key",
        "seeded-proxy-password",
        "seeded-extra-secret",
        "seeded-second-key",
        "seeded-second-header",
        "seeded-second-url",
        "seeded-variable-key",
    ] {
        assert!(!wire.contains(secret), "wire contains planted credential");
        assert!(!format!("{projection:?} {local:?}").contains(secret));
    }
    let decoded = SecretFreeRun::decode(&bytes).unwrap();
    let restored = decoded.restore(&local).unwrap();
    assert_eq!(
        serde_json::to_value(&restored).unwrap(),
        serde_json::to_value(&run).unwrap()
    );
    assert!(matches!(
        decoded.restore(&LocalSecretSlots::default()),
        Err(JoinRejection::SecretSlots)
    ));
    assert_eq!(
        decoded.global_digest().unwrap(),
        projection.global_digest().unwrap()
    );
    let private = LocalSecretSlots::decode_private(&local.encode_private().unwrap()).unwrap();
    assert!(decoded.restore(&private).is_ok());
}

#[test]
fn absence_is_not_replaced_by_ambient_or_extra_credentials() {
    let run = run();
    let (projection, _) = SecretFreeRun::extract(&run).unwrap();
    assert!(projection.secret_slots().is_empty());
    let restored = projection.restore(&LocalSecretSlots::default()).unwrap();
    assert!(restored.cfg.endpoint.unwrap().api_key.is_none());
    let local =
        LocalSecretSlots::decode_private(br#"{"/cfg/endpoint/api_key":"ambient"}"#).unwrap();
    assert!(matches!(
        projection.restore(&local),
        Err(JoinRejection::SecretSlots)
    ));
}

#[test]
fn numeric_generation_extras_survive_but_nonstring_credentials_refuse() {
    let mut run = run();
    for key in [
        "min_tokens",
        "max_tokens",
        "max_new_tokens",
        "max_completion_tokens",
        "max_output_tokens",
    ] {
        run.cfg
            .endpoint
            .as_mut()
            .unwrap()
            .extra
            .insert(key.into(), json!(128));
    }
    let (projection, local) = SecretFreeRun::extract(&run).unwrap();
    assert!(projection.secret_slots().is_empty());
    assert_eq!(
        serde_json::to_value(projection.restore(&local).unwrap()).unwrap(),
        serde_json::to_value(&run).unwrap()
    );
    for unsupported in [
        json!(12345),
        json!(true),
        json!(["secret-canary"]),
        json!({"inner":"secret-canary"}),
    ] {
        run.cfg
            .endpoint
            .as_mut()
            .unwrap()
            .extra
            .insert("api_key".into(), unsupported);
        assert!(matches!(
            SecretFreeRun::extract(&run),
            Err(JoinRejection::UnsupportedSecret)
        ));
    }
}

#[test]
fn secret_shape_and_tampered_slots_fail_closed() {
    let mut run = run();
    run.cfg
        .endpoint
        .as_mut()
        .unwrap()
        .extra
        .insert("client_secret".into(), json!({"unsupported":"object"}));
    assert!(matches!(
        SecretFreeRun::extract(&run),
        Err(JoinRejection::UnsupportedSecret)
    ));
    run.cfg.endpoint.as_mut().unwrap().extra.clear();
    run.cfg.endpoint.as_mut().unwrap().api_key = Some("seeded-api-key".into());
    let (projection, _) = SecretFreeRun::extract(&run).unwrap();
    let mut wire: serde_json::Value =
        serde_json::from_slice(&projection.encode().unwrap()).unwrap();
    wire["slots"] = json!([]);
    assert!(SecretFreeRun::decode(&serde_json::to_vec(&wire).unwrap()).is_err());
    wire["run"]["cfg"]["endpoint"]["api_key"] = json!("raw-key");
    assert!(SecretFreeRun::decode(&serde_json::to_vec(&wire).unwrap()).is_err());
}

#[test]
fn duplicate_header_maps_refuse_instead_of_silently_changing_behavior() {
    let (projection, _) = SecretFreeRun::extract(&run()).unwrap();
    let wire = String::from_utf8(projection.encode().unwrap()).unwrap();
    let duplicate = wire.replace(
        "\"headers\":{}",
        "\"headers\":{\"X-Repeat\":\"first\",\"X-Repeat\":\"second\"}",
    );
    assert_ne!(duplicate, wire);
    assert!(matches!(
        SecretFreeRun::decode(duplicate.as_bytes()),
        Err(JoinRejection::UnsupportedSecret)
    ));
}

#[test]
fn digest_sorts_objects_preserves_arrays_and_ignores_only_secret_values() {
    let mut a = run();
    a.cfg.endpoint.as_mut().unwrap().api_key = Some("secret-a".into());
    a.variables.insert("nested".into(), json!({"b":2,"a":1}));
    let mut b = a.clone();
    b.cfg.endpoint.as_mut().unwrap().api_key = Some("secret-b".into());
    b.variables.insert("nested".into(), json!({"a":1,"b":2}));
    let digest = |run: &BenchmarkRun| {
        SecretFreeRun::extract(run)
            .unwrap()
            .0
            .global_digest()
            .unwrap()
    };
    assert_eq!(digest(&a), digest(&b));
    b.cfg.endpoint.as_mut().unwrap().api_key = None;
    assert_ne!(digest(&a), digest(&b));
    b = a.clone();
    a.cfg
        .endpoint
        .as_mut()
        .unwrap()
        .urls
        .push("https://second.test".into());
    b.cfg
        .endpoint
        .as_mut()
        .unwrap()
        .urls
        .insert(0, "https://second.test".into());
    assert_ne!(digest(&a), digest(&b));
}

#[test]
fn restored_credential_url_cannot_change_public_topology() {
    let mut run = run();
    run.cfg.endpoint.as_mut().unwrap().urls = vec!["https://llm.test?token=seeded-token".into()];
    let (projection, _) = SecretFreeRun::extract(&run).unwrap();
    let mut local = LocalSecretSlots::default();
    local
        .insert(
            &projection.secret_slots()[0],
            "https://evil.test?token=new-token".into(),
        )
        .unwrap();
    assert!(matches!(
        projection.restore(&local),
        Err(JoinRejection::SecretSlots)
    ));
}

#[test]
fn baseline_and_partition_binding_are_checked_before_secret_restoration() {
    let (projection, slots) = SecretFreeRun::extract(&run()).unwrap();
    let baseline = descriptor();
    let mut wrong = baseline.clone();
    wrong.config_digest[0] ^= 1;
    assert!(matches!(
        restore_checked(
            &projection,
            &wrong,
            &baseline,
            projection.global_digest().unwrap(),
            &slots
        ),
        Err(JoinRejection::ConfigMismatch)
    ));
    assert!(matches!(
        restore_checked(&projection, &baseline, &baseline, [0; 32], &slots),
        Err(JoinRejection::ConfigMismatch)
    ));
    assert!(
        restore_checked(
            &projection,
            &baseline,
            &baseline,
            projection.global_digest().unwrap(),
            &slots
        )
        .is_ok()
    );
}

#[test]
fn missing_or_incomplete_installed_identity_fails_closed() {
    assert_eq!(resolve_identity(None), Err(JoinRejection::BuildMismatch));
    let complete = InstalledIdentity {
        identity: BuildIdentity {
            source_tree: [1; 32],
            lockfile: [2; 32],
            features: [3; 32],
        },
        provenance: "workspace_source_inventory_v1",
    };
    assert_eq!(
        resolve_identity(Some(&complete)),
        Ok(complete.identity.clone())
    );
    for field in 0..3 {
        let mut identity = complete.identity.clone();
        match field {
            0 => identity.source_tree = [0; 32],
            1 => identity.lockfile = [0; 32],
            _ => identity.features = [0; 32],
        }
        let unavailable = InstalledIdentity {
            identity,
            provenance: "unavailable",
        };
        assert_eq!(
            resolve_identity(Some(&unavailable)),
            Err(JoinRejection::BuildMismatch)
        );
    }
}

// The two tests below read or write the process-global installed identity, so
// each runs alone in a fresh child process: an install in a shared test process
// would otherwise mask the uninstalled fallback for every later reader.

#[test]
fn test_builds_fall_back_to_a_complete_fixture_identity() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::test_builds_fall_back_to_a_complete_fixture_identity"
        ),
        &[],
    ) {
        return;
    }
    // A fresh process has installed nothing, so this exercises the fallback,
    // not a stamp some earlier test left behind.
    assert!(INSTALLED_IDENTITY.get().is_none());
    let identity = BuildIdentity::current().unwrap();
    identity.validate().unwrap();
    assert_eq!(identity, TEST_FIXTURE_IDENTITY.identity);
    assert_eq!(BuildIdentity::source_provenance(), "test_fixture");
    assert_eq!(identity, BuildIdentity::current().unwrap());
    assert!(INSTALLED_IDENTITY.get().is_none(), "reading never installs");
}

#[test]
fn installed_identity_is_set_once_and_replaces_the_fallback() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::installed_identity_is_set_once_and_replaces_the_fallback"
        ),
        &[],
    ) {
        return;
    }
    assert!(INSTALLED_IDENTITY.get().is_none());
    let stamped = BuildIdentity {
        source_tree: [1; 32],
        lockfile: [2; 32],
        features: [3; 32],
    };
    let provenance = "workspace_source_inventory_v1";
    BuildIdentity::install(stamped.clone(), provenance).unwrap();
    // Identical reinstall is a no-op.
    BuildIdentity::install(stamped.clone(), provenance).unwrap();
    assert_eq!(BuildIdentity::current().unwrap(), stamped);
    assert_eq!(BuildIdentity::source_provenance(), provenance);
    // A different stamp or provenance is refused and changes nothing.
    let mut other = stamped.clone();
    other.source_tree = [7; 32];
    assert_eq!(
        BuildIdentity::install(other, provenance),
        Err(JoinRejection::BuildMismatch)
    );
    assert_eq!(
        BuildIdentity::install(stamped.clone(), "test_fixture"),
        Err(JoinRejection::BuildMismatch)
    );
    assert_eq!(
        BuildIdentity::install(TEST_FIXTURE_IDENTITY.identity, "test_fixture"),
        Err(JoinRejection::BuildMismatch)
    );
    assert_eq!(BuildIdentity::current().unwrap(), stamped);
    assert_eq!(BuildIdentity::source_provenance(), provenance);
}

#[test]
fn installed_unavailable_stamp_still_fails_closed() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::installed_unavailable_stamp_still_fails_closed"
        ),
        &[],
    ) {
        return;
    }
    // An installed incomplete stamp overrides the test fallback and is refused.
    let unavailable = BuildIdentity {
        source_tree: [0; 32],
        lockfile: [0; 32],
        features: [3; 32],
    };
    BuildIdentity::install(unavailable, "unavailable").unwrap();
    assert_eq!(BuildIdentity::current(), Err(JoinRejection::BuildMismatch));
    assert_eq!(BuildIdentity::source_provenance(), "unavailable");
}

#[test]
fn url_components_bearers_and_provenance_copies_cannot_leak() {
    let mut run = run();
    let endpoint = run.cfg.endpoint.as_mut().unwrap();
    endpoint.urls =
        vec!["https://user-canary:password-canary@llm.test?api%5Fkey=query%2Dcanary".into()];
    endpoint
        .headers
        .insert("Authorization".into(), "Bearer bearer-canary".into());
    endpoint
        .headers
        .insert("X-Tenant".into(), "provenance-canary".into());
    run.variables.insert(
        "echo".into(),
        json!([
            "user-canary",
            "password-canary",
            "query-canary",
            "bearer-canary",
            "provenance-canary"
        ]),
    );
    let inventory =
        aiperf_core::model::exchange::redact::SecretValues::new(["provenance-canary".into()]);
    let (projection, local) = SecretFreeRun::extract_with_inventory(&run, &inventory).unwrap();
    let wire = String::from_utf8(projection.encode().unwrap()).unwrap();
    for secret in [
        "user-canary",
        "password-canary",
        "query-canary",
        "query%2Dcanary",
        "bearer-canary",
        "provenance-canary",
    ] {
        assert!(!wire.contains(secret));
    }
    let restored = projection.restore(&local).unwrap();
    assert_eq!(
        serde_json::to_value(restored).unwrap(),
        serde_json::to_value(run).unwrap()
    );
}

#[test]
fn credential_aliases_and_escaped_paths_restore_exactly() {
    let mut run = run();
    run.variables.insert("nested/~".into(), json!({"apiKey":"camel-canary", "accessToken":"access-canary", "aws-secret-access-key":"aws-canary"}));
    let (projection, local) = SecretFreeRun::extract(&run).unwrap();
    assert!(
        projection
            .secret_slots()
            .iter()
            .all(|slot| slot.path().contains("nested~1~0"))
    );
    let wire = String::from_utf8(projection.encode().unwrap()).unwrap();
    assert!(!wire.contains("canary"));
    assert_eq!(
        serde_json::to_value(projection.restore(&local).unwrap()).unwrap(),
        serde_json::to_value(run).unwrap()
    );
}

#[test]
fn public_metadata_and_secret_object_keys_fail_closed() {
    let mut run = run();
    run.cfg.endpoint.as_mut().unwrap().api_key = Some("public-canary".into());
    run.variables.insert("public-canary".into(), json!("value"));
    assert!(matches!(
        SecretFreeRun::extract(&run),
        Err(JoinRejection::UnsupportedSecret)
    ));
    run.variables.clear();
    run.cfg.endpoint.as_mut().unwrap().urls =
        vec!["https://llm.test/public-canary?token=other-canary".into()];
    assert!(matches!(
        SecretFreeRun::extract(&run),
        Err(JoinRejection::UnsupportedSecret)
    ));
    run.cfg.endpoint.as_mut().unwrap().api_key = None;
    run.cfg.endpoint.as_mut().unwrap().urls = vec!["https://llm.test".into()];
    run.variables
        .insert("https://user:key-canary@host.test".into(), json!(true));
    assert!(matches!(
        SecretFreeRun::extract(&run),
        Err(JoinRejection::UnsupportedSecret)
    ));
}

#[test]
fn unresolved_execution_markers_refuse_but_redacted_cli_metadata_survives() {
    for marker in [
        "<redacted>",
        "[REDACTED:env-sourced]",
        "<aiperf-local-secret-v1>",
    ] {
        let mut run = run();
        run.cfg.endpoint.as_mut().unwrap().urls = vec![format!("https://llm.test/{marker}")];
        assert!(SecretFreeRun::extract(&run).is_err());
    }
    let mut run = run();
    run.cli_command = Some("aiperf profile --api-key <redacted>".into());
    let (projection, local) = SecretFreeRun::extract(&run).unwrap();
    assert_eq!(
        projection.restore(&local).unwrap().cli_command,
        run.cli_command
    );
    run.cli_command = Some("aiperf profile --api-key command-canary".into());
    let (projection, local) = SecretFreeRun::extract(&run).unwrap();
    assert!(
        !String::from_utf8(projection.encode().unwrap())
            .unwrap()
            .contains("command-canary")
    );
    assert_eq!(
        projection.restore(&local).unwrap().cli_command,
        run.cli_command
    );
}

#[test]
fn private_bundle_rejects_duplicates_unexpected_slots_and_redacted_values() {
    assert!(matches!(
        LocalSecretSlots::decode_private(br#"{"/slot":"first","/slot":"second"}"#),
        Err(JoinRejection::SecretSlots)
    ));
    let mut run = run();
    run.cfg.endpoint.as_mut().unwrap().api_key = Some("private-canary".into());
    let (projection, _) = SecretFreeRun::extract(&run).unwrap();
    for value in [
        "<redacted>",
        "[REDACTED:env-sourced]",
        "<aiperf-local-secret-v1>",
    ] {
        let mut local = LocalSecretSlots::default();
        local
            .insert(&projection.secret_slots()[0], value.into())
            .unwrap();
        assert!(matches!(
            projection.restore(&local),
            Err(JoinRejection::SecretSlots)
        ));
    }
    let local =
        LocalSecretSlots::decode_private(br#"{"/cfg/endpoint/other":"wrong-slot"}"#).unwrap();
    assert!(matches!(
        projection.restore(&local),
        Err(JoinRejection::SecretSlots)
    ));
}

#[test]
fn endpoint_header_insertion_order_is_preserved_by_projection() {
    let mut run = run();
    let endpoint = run.cfg.endpoint.as_mut().unwrap();
    endpoint.headers.insert("Z-Trace".into(), "z".into());
    endpoint
        .headers
        .insert("Authorization".into(), "Bearer order-canary".into());
    endpoint.headers.insert("A-Trace".into(), "a".into());
    let (projection, local) = SecretFreeRun::extract(&run).unwrap();
    let restored = SecretFreeRun::decode(&projection.encode().unwrap())
        .unwrap()
        .restore(&local)
        .unwrap();
    assert_eq!(
        restored.cfg.endpoint.unwrap().headers,
        run.cfg.endpoint.unwrap().headers
    );
}

#[test]
fn mac_handshake_is_mutual_nonce_bound_secret_free_and_no_downgrade() {
    let auth = authority(TrustMode::Mac);
    let req = request(TrustMode::Mac);
    assert!(matches!(
        auth.authenticate_token(req.clone(), &token()),
        Err(JoinRejection::TrustMismatch)
    ));
    let challenge = auth.mac_challenge(&req).unwrap();
    assert_eq!(challenge, auth.mac_challenge(&req).unwrap());
    let (proof, _) = challenge.respond(&token(), &req).unwrap();
    auth.authenticate_mac(req.clone(), &challenge, &proof)
        .unwrap();
    let mut forged = proof.clone();
    forged.client_proof[0] ^= 1;
    assert!(matches!(
        auth.authenticate_mac(req.clone(), &challenge, &forged),
        Err(JoinRejection::Authentication)
    ));
    let mut forged_challenge = challenge.clone();
    forged_challenge.controller_nonce[0] ^= 1;
    assert!(matches!(
        forged_challenge.respond(&token(), &req),
        Err(JoinRejection::Authentication)
    ));
    let mut other = req.clone();
    other.client_nonce[0] ^= 1;
    assert!(matches!(
        auth.authenticate_mac(other, &challenge, &proof),
        Err(JoinRejection::Authentication)
    ));
    let wire = [
        req.encode().unwrap(),
        challenge.encode().unwrap(),
        proof.encode().unwrap(),
    ]
    .concat();
    assert!(
        !String::from_utf8(wire)
            .unwrap()
            .contains(&token().expose_private())
    );
}

#[test]
fn mac_sessions_are_distinct_and_exact_retry_retains_membership() {
    let auth = authority(TrustMode::Mac);
    let ledger = AdmissionLedger::new(auth.clone(), 1).unwrap();
    let req = request(TrustMode::Mac);
    let challenge = auth.mac_challenge(&req).unwrap();
    let (proof, client) = challenge.respond(&token(), &req).unwrap();
    let (verified, server) = auth
        .authenticate_mac(req.clone(), &challenge, &proof)
        .unwrap();
    assert_eq!(verified.request(), &req);
    let AdmissionAttempt::Preparing(transaction) = ledger.begin(verified).unwrap() else {
        panic!("new admission")
    };
    let reply = transaction.commit().unwrap();
    let (retry, _discard_retry_keys) = auth
        .authenticate_mac(req.clone(), &challenge, &proof)
        .unwrap();
    let AdmissionAttempt::Cached(cached) = ledger.begin(retry).unwrap() else {
        panic!("cached retry")
    };
    assert_eq!(reply, cached);
    let mut send = client
        .into_channels(SessionSide::Worker)
        .take_sender(MacPurpose::Register)
        .unwrap();
    let mut receive = server
        .into_channels(SessionSide::Controller)
        .take_receiver(MacPurpose::Register)
        .unwrap();
    let bytes = send.seal_for_test(b"one").unwrap().encode();
    receive.open(MacFrame::decode(&bytes).unwrap()).unwrap();
    assert_eq!(
        receive.open(MacFrame::decode(&bytes).unwrap()),
        Err(JoinRejection::Replay)
    );
    let mut other = req;
    other.session_id[0] ^= 1;
    other.client_nonce[0] ^= 1;
    let other_challenge = auth.mac_challenge(&other).unwrap();
    let (other_proof, other_client) = other_challenge.respond(&token(), &other).unwrap();
    let (other_verified, _) = auth
        .authenticate_mac(other, &other_challenge, &other_proof)
        .unwrap();
    assert!(matches!(
        ledger.begin(other_verified),
        Err(JoinRejection::ConflictingClaim)
    ));
    let mut other_send = other_client
        .into_channels(SessionSide::Worker)
        .take_sender(MacPurpose::Register)
        .unwrap();
    assert_eq!(
        receive.open(other_send.seal_for_test(b"cross-session").unwrap()),
        Err(JoinRejection::Authentication)
    );
    assert_eq!(ledger.admitted_count(), 1);
}

#[test]
fn mac_rejects_forgery_reflection_replay_and_wrong_purpose_without_consuming_sequence() {
    let auth = authority(TrustMode::Mac);
    let req = request(TrustMode::Mac);
    let challenge = auth.mac_challenge(&req).unwrap();
    let (proof, client_keys) = challenge.respond(&token(), &req).unwrap();
    let (_, server_keys) = auth.authenticate_mac(req, &challenge, &proof).unwrap();
    let mut client = client_keys.into_channels(SessionSide::Worker);
    let mut client_send = client.take_sender(MacPurpose::Heartbeat).unwrap();
    let mut client_receive = client.take_receiver(MacPurpose::ControlPush).unwrap();
    let mut server = server_keys.into_channels(SessionSide::Controller);
    let mut server_send = server.take_sender(MacPurpose::ControlPush).unwrap();
    let mut server_receive = server.take_receiver(MacPurpose::Heartbeat).unwrap();
    let mut wrong_purpose = server.take_receiver(MacPurpose::PhaseSignal).unwrap();
    let bytes = client_send.seal_for_test(b"payload").unwrap().encode();
    let mut forged = bytes.clone();
    *forged.last_mut().unwrap() ^= 1;
    assert_eq!(
        server_receive.open(MacFrame::decode(&forged).unwrap()),
        Err(JoinRejection::Authentication)
    );
    assert_eq!(
        wrong_purpose.open(MacFrame::decode(&bytes).unwrap()),
        Err(JoinRejection::Authentication)
    );
    assert_eq!(
        client_receive.open(MacFrame::decode(&bytes).unwrap()),
        Err(JoinRejection::Authentication)
    );
    assert_eq!(
        server_receive
            .open(MacFrame::decode(&bytes).unwrap())
            .unwrap(),
        b"payload"
    );
    assert_eq!(
        server_receive.open(MacFrame::decode(&bytes).unwrap()),
        Err(JoinRejection::Replay)
    );
    assert_eq!(
        client_receive
            .open(server_send.seal_for_test(b"reply").unwrap())
            .unwrap(),
        b"reply"
    );
}

#[test]
fn mac_proofs_and_cached_admission_bind_transport_and_artifact_capability() {
    let auth = authority(TrustMode::Mac);
    let req = request(TrustMode::Mac);
    let challenge = auth.mac_challenge(&req).unwrap();
    let (proof, _) = challenge.respond(&token(), &req).unwrap();
    let ledger = AdmissionLedger::new(auth.clone(), 1).unwrap();
    let (verified, _) = auth
        .authenticate_mac(req.clone(), &challenge, &proof)
        .unwrap();
    let AdmissionAttempt::Preparing(transaction) = ledger.begin(verified).unwrap() else {
        panic!("new join")
    };
    transaction.commit().unwrap();
    for changed in [
        binding::RegistrationBinding::new(
            &[1; 16],
            b"retargeted-worker",
            &[2; 16],
            b"controller",
            None,
        )
        .unwrap(),
        binding::RegistrationBinding::new(
            &[1; 16],
            b"worker",
            &[2; 16],
            b"controller",
            Some([9; 32]),
        )
        .unwrap(),
    ] {
        let mut other = req.clone();
        other.registration_binding = changed;
        assert!(matches!(
            auth.authenticate_mac(other.clone(), &challenge, &proof),
            Err(JoinRejection::Authentication)
        ));
        other.incarnation = 0;
        let negotiation_challenge = auth.mac_challenge(&other).unwrap();
        let (negotiation_proof, _) = negotiation_challenge.respond(&token(), &other).unwrap();
        let (negotiation, _) = auth
            .authenticate_mac(other.clone(), &negotiation_challenge, &negotiation_proof)
            .unwrap();
        let AdmissionAttempt::IncarnationRequired(assigned) = ledger.begin(negotiation).unwrap()
        else {
            panic!("fresh MAC incarnation negotiates a sequence")
        };
        other.incarnation = assigned;
        let changed_challenge = auth.mac_challenge(&other).unwrap();
        let (changed_proof, _) = changed_challenge.respond(&token(), &other).unwrap();
        let (changed_verified, _) = auth
            .authenticate_mac(other, &changed_challenge, &changed_proof)
            .unwrap();
        // The binding change rewrites the retry bytes but not the derived
        // session identity: the member's new incarnation re-admits over the
        // committed slot instead of conflicting with it.
        let AdmissionAttempt::Preparing(transaction) = ledger.begin(changed_verified).unwrap()
        else {
            panic!("same session identity with a fresh binding re-admits")
        };
        transaction.commit().unwrap();
    }
    assert_eq!(ledger.admitted_count(), 1);
}

#[test]
fn mac_window_is_bounded_and_accepts_reordered_once() {
    let auth = authority(TrustMode::Mac);
    let req = request(TrustMode::Mac);
    let challenge = auth.mac_challenge(&req).unwrap();
    let (proof, client) = challenge.respond(&token(), &req).unwrap();
    let (_, server) = auth.authenticate_mac(req, &challenge, &proof).unwrap();
    let mut sender = client
        .into_channels(SessionSide::Worker)
        .take_sender(MacPurpose::Register)
        .unwrap();
    let mut receiver = server
        .into_channels(SessionSide::Controller)
        .take_receiver(MacPurpose::Register)
        .unwrap();
    let frames: Vec<_> = (0..130)
        .map(|_| sender.seal_for_test(b"x").unwrap().encode())
        .collect();
    receiver
        .open(MacFrame::decode(&frames[1]).unwrap())
        .unwrap();
    receiver
        .open(MacFrame::decode(&frames[0]).unwrap())
        .unwrap();
    receiver
        .open(MacFrame::decode(&frames[129]).unwrap())
        .unwrap();
    assert_eq!(
        receiver.open(MacFrame::decode(&frames[0]).unwrap()),
        Err(JoinRejection::Replay)
    );
    receiver
        .open(MacFrame::decode(&frames[128]).unwrap())
        .unwrap();
}

/// A peer advertising any capability mask other than this build's is refused
/// at admission rather than joining and failing at its first graph loop or
/// agentic frame.
#[test]
fn a_peer_with_a_different_capability_mask_is_refused_at_admission() {
    let build = BuildIdentity {
        source_tree: [1; 32],
        lockfile: [2; 32],
        features: [3; 32],
    };
    let run = SecretFreeRun::extract(&run()).unwrap().0;
    let current = crate::distributed::run_admission::local_join_capabilities().unwrap();
    let controller = CompatibilityDescriptor::for_run(build.clone(), current, &run).unwrap();
    for previous in [1 << 6, 1 << 5] {
        let peer = CompatibilityDescriptor::for_run(build.clone(), previous, &run).unwrap();
        assert_eq!(
            controller.check(&peer),
            Err(JoinRejection::CapabilityMismatch)
        );
    }
    let peer = CompatibilityDescriptor::for_run(build, current, &run).unwrap();
    assert_eq!(controller.check(&peer), Ok(()));
}
