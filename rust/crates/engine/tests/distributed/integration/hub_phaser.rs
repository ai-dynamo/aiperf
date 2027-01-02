// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Real hub-mounted phaser replay, arrival and HTTP proofs.

use aiperf_core::protocol::controller::join::TrustMode;
use aiperf_engine::distributed::admitted_session::AdmittedSessionGuard;
use aiperf_engine::distributed::hub::Hub;
use aiperf_engine::distributed::hub::PhaserHubPlugin;
use aiperf_engine::distributed::join::MemberId;
use aiperf_engine::distributed::phaser::PhaseTransition;
use aiperf_engine::distributed::phaser::Phaser;
use aiperf_engine::distributed::transport::connect::{BindSpec, build_velo};
use aiperf_engine::distributed::transport::phaser_velo::PhaserClient;
use aiperf_engine::distributed::transport::phaser_velo::{
    HANDLER_PHASER_ARRIVE, HANDLER_PHASER_SNAPSHOT, HANDLER_PHASER_SUBSCRIBE,
};

/// The plugin mounts on a hub, registers the phaser velo handlers, and a real worker group
/// subscribing over the hub anchor observes replay-then-live generations — proving the
/// control plane rides the one hub instance.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn plugin_mounts_and_serves_phaser_over_the_hub() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let velo = build_velo(BindSpec::TcpListener(listener))
        .await
        .expect("hub velo");
    let controller_peer = velo.messenger().peer_info();
    let hub_velo = velo.clone();

    let phaser = Phaser::with_planned_membership(1);
    // Advance twice BEFORE the worker group subscribes — these must arrive as replay.
    phaser.advance(PhaseTransition::Started);
    phaser.advance(PhaseTransition::ShardsAvailable(4));

    let controller_guard =
        AdmittedSessionGuard::controller(TrustMode::Token, 1).expect("controller guard");
    let plugin = PhaserHubPlugin::new_for_probe(phaser.clone(), controller_guard.clone());
    let mut hub = Hub::new(velo);
    hub.register(Box::new(plugin))
        .expect("register phaser plugin");
    assert_eq!(hub.prefixes().collect::<Vec<_>>(), vec!["/phaser"]);

    let server = hub
        .serve(std::net::SocketAddr::from(([127, 0, 0, 1], 0)))
        .await
        .expect("serve hub");

    // A real worker group subscribes over the hub's velo anchor and observes replay + live.
    let worker_group_velo = build_velo(BindSpec::TcpLoopback)
        .await
        .expect("worker group velo");
    // The admitted-session guard reads the peer through the messenger's
    // registry, so the fixture registers the worker on the hub's velo the
    // way the join handshake would.
    hub_velo
        .register_peer(worker_group_velo.messenger().peer_info())
        .expect("register worker on the hub messenger");
    controller_guard
        .prepare(
            MemberId::WorkerGroup(0),
            [7; 16],
            worker_group_velo.messenger().peer_info(),
            None,
        )
        .expect("prepare worker session")
        .commit();
    let guard = AdmittedSessionGuard::worker(TrustMode::Token, 0).expect("worker guard");
    guard
        .prepare(
            MemberId::WorkerGroup(0),
            [7; 16],
            controller_peer.clone(),
            None,
        )
        .expect("prepare controller session")
        .commit();
    let mut sub =
        PhaserClient::subscribe_for_probe(worker_group_velo.clone(), &controller_peer, 0, &guard)
            .await
            .expect("subscribe");
    sub.await_generation(2).await.expect("replayed to gen 2");
    assert!(sub.seen_generation() >= 2);

    phaser.advance(PhaseTransition::PhaseAdvance("profiling".into())); // gen 3
    sub.await_generation(3).await.expect("live to gen 3");
    assert!(sub.seen_generation() >= 3);

    // The gate arrive unary rides the same hub mount: the planned member's
    // arrival completes the gate and publishes its transition live.
    phaser
        .open_gate(
            aiperf_engine::distributed::phaser::GateId(0),
            PhaseTransition::PhaseAdvance("hub-ready".into()),
        )
        .expect("open gate");
    let arrival = crate::distributed_integration::phaser_wire_arrival::arrive(
        &worker_group_velo,
        &controller_peer,
        &guard,
        aiperf_engine::distributed::phaser::GateId(0),
        aiperf_engine::distributed::transport::connect::probe::RegistrationDeadline::after(
            std::time::Duration::from_secs(5),
        ),
    )
    .await
    .expect("arrive over the hub");
    assert!(arrival.ready);
    assert!(arrival.completed_generation.is_some());
    sub.await_phase_advance("hub-ready")
        .await
        .expect("gate completion observed live");

    // The dual-surface diagnostic reports the phaser's live generation. Raw hyper GET
    // (direct `TcpStream::connect`, so ambient proxy settings are never consulted).
    let body = http_get_json(server.http_addr(), "/phaser/status").await;
    assert_eq!(
        body["generation"], 4,
        "diagnostic reports the live generation"
    );
    assert_eq!(body["subscribe_handler"], HANDLER_PHASER_SUBSCRIBE);
    assert_eq!(body["arrive_handler"], HANDLER_PHASER_ARRIVE);
    assert_eq!(body["snapshot_handler"], HANDLER_PHASER_SNAPSHOT);
    assert_eq!(body["planned_members"], 1);
    assert_eq!(body["gates"], 1);
    assert_eq!(body["excused_members"], 0);

    server.shutdown().await;
}

/// GET `path` over a raw hyper client (no ambient proxy) and decode the JSON body.
async fn http_get_json(addr: std::net::SocketAddr, path: &str) -> serde_json::Value {
    use http_body_util::{BodyExt, Empty};
    use hyper_util::rt::TokioIo;

    let stream = tokio::net::TcpStream::connect(addr).await.expect("connect");
    let io = TokioIo::new(stream);
    let (mut sender, conn) = hyper::client::conn::http1::handshake(io)
        .await
        .expect("handshake");
    tokio::spawn(async move {
        let _ = conn.await;
    });
    let request = hyper::Request::builder()
        .method("GET")
        .uri(path)
        .header(hyper::header::HOST, "localhost")
        .body(Empty::<bytes::Bytes>::new())
        .expect("build request");
    let response = sender.send_request(request).await.expect("send request");
    assert!(
        response.status().is_success(),
        "http status {}",
        response.status()
    );
    let bytes = response
        .into_body()
        .collect()
        .await
        .expect("collect body")
        .to_bytes();
    serde_json::from_slice(&bytes).expect("decode json")
}
