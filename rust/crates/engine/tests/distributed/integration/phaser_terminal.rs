// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Real token/MAC transport preserves terminal history before closing.

use aiperf_core::protocol::controller::join::{RunToken, TrustMode};
use aiperf_engine::distributed::admitted_session::AdmittedSessionGuard;
use aiperf_engine::distributed::admitted_session::registration_binding;
use aiperf_engine::distributed::join::MemberId;
use aiperf_engine::distributed::join::{
    BuildIdentity, CompatibilityDescriptor, JOIN_VERSION, JoinAuthority, JoinRequest,
    RUN_PROTOCOL_VERSION,
};
use aiperf_engine::distributed::phaser::PhaseTransition;
use aiperf_engine::distributed::phaser::{Phaser, PhaserSubscription};
use aiperf_engine::distributed::transport::connect::{BindSpec, build_velo};
use aiperf_engine::distributed::transport::phaser_velo::PhaserClient;
use std::time::Duration;

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn prestart_abort_drains_before_hub_drop_without_scratch_hold() {
    for trust in [TrustMode::Token, TrustMode::Mac] {
        let (phaser, server, mut subscription) = admitted_fixture(trust).await;
        tokio::time::timeout(Duration::from_secs(3), async {
            let shutdown = async {
                aiperf_engine::distributed::controller::receipt_probe::finalize_controller_phaser(
                    &phaser,
                    Some(&server),
                    true,
                )
                .await;
                drop(server);
            };
            let waiting = async {
                let error = subscription
                    .await_started()
                    .await
                    .expect_err("START was never published");
                assert_eq!(
                    error.to_string(),
                    "phaser finalized before the awaited generation was reached"
                );
                assert!(!subscription.is_broken());
            };
            tokio::join!(shutdown, waiting);
        })
        .await
        .expect("pre-START abort must release the worker promptly");
    }
}

async fn admitted_fixture(
    trust: TrustMode,
) -> (
    Phaser,
    aiperf_engine::distributed::hub::HubServer,
    PhaserSubscription,
) {
    let controller = build_velo(BindSpec::TcpLoopback).await.unwrap();
    let worker = build_velo(BindSpec::TcpLoopback).await.unwrap();
    let controller_peer = controller.messenger().peer_info();
    let worker_peer = worker.messenger().peer_info();
    controller.register_peer(worker_peer.clone()).unwrap();
    worker.register_peer(controller_peer.clone()).unwrap();
    let controller_guard = AdmittedSessionGuard::controller(trust, 1).unwrap();
    let worker_guard = AdmittedSessionGuard::worker(trust, 0).unwrap();
    let member = MemberId::WorkerGroup(0);
    let (session, controller_keys, worker_keys) = if trust == TrustMode::Mac {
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
        let request = JoinRequest::new(
            [7; 16],
            member,
            trust,
            descriptor.clone(),
            registration_binding(&worker_peer, &controller_peer, None).unwrap(),
        )
        .unwrap();
        let session = request.session_id;
        let authority = JoinAuthority::new([7; 16], trust, token.clone(), descriptor).unwrap();
        let challenge = authority.mac_challenge(&request).unwrap();
        let (proof, worker_keys) = challenge.respond(&token, &request).unwrap();
        let (_, controller_keys) = authority
            .authenticate_mac(request, &challenge, &proof)
            .unwrap();
        (session, Some(controller_keys), Some(worker_keys))
    } else {
        ([7; 16], None, None)
    };
    controller_guard
        .prepare(member, session, worker_peer, controller_keys)
        .unwrap()
        .commit();
    worker_guard
        .prepare(member, session, controller_peer.clone(), worker_keys)
        .unwrap()
        .commit();
    let phaser = Phaser::new();
    let mut hub = aiperf_engine::distributed::hub::Hub::new(controller);
    hub.register(Box::new(
        aiperf_engine::distributed::hub::PhaserHubPlugin::new_for_probe(
            phaser.clone(),
            controller_guard,
        ),
    ))
    .unwrap();
    let server = hub.serve("127.0.0.1:0".parse().unwrap()).await.unwrap();
    let subscription =
        PhaserClient::subscribe_for_probe(worker, &controller_peer, 0, &worker_guard)
            .await
            .unwrap();
    (phaser, server, subscription)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn token_and_mac_subscribers_drain_burst_then_done_before_close() {
    for trust in [TrustMode::Token, TrustMode::Mac] {
        let (phaser, _server, mut subscription) = admitted_fixture(trust).await;
        phaser.advance(PhaseTransition::Started);
        for ordinal in 0..64 {
            phaser.advance(PhaseTransition::PhaseAdvance(format!("phase-{ordinal}")));
        }
        phaser.finalize();
        tokio::time::timeout(Duration::from_secs(3), async {
            for generation in 1..=66 {
                let event = subscription.next().await.unwrap();
                assert_eq!(event.generation, generation);
                if generation == 66 {
                    assert_eq!(event.transition, PhaseTransition::Done);
                }
            }
            assert!(subscription.next().await.is_none());
            assert!(!subscription.is_broken());
        })
        .await
        .unwrap();
    }
}
