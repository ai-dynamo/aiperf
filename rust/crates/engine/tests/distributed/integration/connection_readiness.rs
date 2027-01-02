// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Real socket connection and handler-publication proofs.

use aiperf_engine::distributed::transport::WorkerGroupTransportError;
use aiperf_engine::distributed::transport::connect::probe::{
    RegistrationDeadline, await_handler_until, connect_controller_until,
};
use aiperf_engine::distributed::transport::connect::{BindSpec, build_velo, connect_controller};
use std::{sync::Arc, time::Duration};

// A worker group `connect`s the controller by TCP address alone (no PeerInfo), and the
// returned peer is the exact identity presented by the endpoint handshake.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn connect_controller_bootstraps_by_endpoint() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let controller = build_velo(BindSpec::TcpListener(listener))
        .await
        .expect("controller velo");

    let worker_group = build_velo(BindSpec::TcpLoopback)
        .await
        .expect("worker group velo");
    let peer = connect_controller(&worker_group, &format!("tcp://{addr}"))
        .await
        .expect("connect");
    assert_eq!(peer.instance_id(), controller.instance_id());
    assert_eq!(
        peer.worker_address().as_bytes(),
        controller
            .messenger()
            .peer_info()
            .worker_address()
            .as_bytes()
    );
    // Velo::peer_info rebuilds the address map; its iteration order is not
    // the cached wire encoding asserted above. Compare endpoint values, not
    // independently serialized HashMap bytes.
    for _ in 0..32 {
        let advertised = controller.peer_info();
        assert_eq!(
            advertised
                .worker_address()
                .available_transports()
                .unwrap()
                .len(),
            2
        );
        for transport in ["tcp", "tcp-stream"] {
            let endpoint = peer
                .worker_address()
                .get_entry(transport)
                .unwrap()
                .expect("published endpoint");
            assert_eq!(
                Some(endpoint),
                advertised.worker_address().get_entry(transport).unwrap()
            );
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn host_factory_keeps_large_frames_eager_and_refuses_bare_rendezvous() {
    use bytes::Bytes;
    let transports = if cfg!(unix) {
        vec![false, true]
    } else {
        vec![false]
    };
    for use_uds in transports {
        #[cfg(unix)]
        let directory = tempfile::tempdir().unwrap();
        let (server_bind, client_bind) = if use_uds {
            #[cfg(unix)]
            {
                (
                    BindSpec::UdsPath(directory.path().join("server.sock")),
                    BindSpec::UdsPath(directory.path().join("client.sock")),
                )
            }
            #[cfg(not(unix))]
            {
                unreachable!("UDS is only selected on Unix");
            }
        } else {
            (BindSpec::TcpLoopback, BindSpec::TcpLoopback)
        };
        let server = build_velo(server_bind).await.unwrap();
        let client = build_velo(client_bind).await.unwrap();
        const ECHO: &str = "aiperf.test.eager_echo";
        server
            .register_handler(
                velo::Handler::unary_handler(ECHO, |ctx| Ok(Some(ctx.payload))).build(),
            )
            .unwrap();
        client.register_peer(server.peer_info()).unwrap();
        server.register_peer(client.peer_info()).unwrap();
        tokio::time::timeout(Duration::from_secs(3), async {
            client.refresh_handlers(server.instance_id()).await.unwrap();
            let handlers = client
                .available_handlers(server.instance_id())
                .await
                .unwrap();
            assert!(handlers.iter().any(|handler| handler == ECHO));
            assert!(
                handlers.iter().all(|handler| !handler.starts_with("_rv_")),
                "the host factory must not expose unauthenticated rendezvous routes"
            );
        })
        .await
        .unwrap();
        let payload = Bytes::from(vec![0x5a; 1536 * 1024]);
        assert!(
            client
                .messenger()
                .effective_eager_payload(server.instance_id(), ECHO, None)
                >= payload.len()
        );
        let reply = tokio::time::timeout(
            Duration::from_secs(5),
            client
                .unary(ECHO)
                .unwrap()
                .raw_payload(payload.clone())
                .instance(server.instance_id())
                .send(),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(
            reply, payload,
            "a supported >1MiB frame stays eager on TCP and UDS"
        );

        let handle = server.register_data(Bytes::from_static(b"private-local-data"));
        let (local, lease) = server.get(handle).await.unwrap();
        assert_eq!(local, Bytes::from_static(b"private-local-data"));
        server.release(handle, lease).await.unwrap();
        let error = tokio::time::timeout(Duration::from_secs(5), client.get(handle))
            .await
            .unwrap()
            .expect_err("bare rendezvous must be disabled");
        assert_eq!(error.to_string(), "Rendezvous messenger is unavailable");
        let error = tokio::time::timeout(
            Duration::from_secs(5),
            client
                .unary(ECHO)
                .unwrap()
                .raw_payload(Bytes::from(vec![0x5a; 16 * 1024 * 1024 + 1]))
                .instance(server.instance_id())
                .send(),
        )
        .await
        .unwrap()
        .expect_err("oversized frames cannot fall back to hidden staging");
        assert!(error.to_string().contains("exceeds maximum"), "{error:#}");
        client
            .shutdown(velo::ShutdownPolicy::Timeout(Duration::from_secs(1)))
            .await;
        server
            .shutdown(velo::ShutdownPolicy::Timeout(Duration::from_secs(1)))
            .await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn registration_reuses_peer_scoped_cached_handlers_without_bypassing_deadline() {
    const CACHED: &str = "aiperf.test.cached_admission";
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let controller = build_velo(BindSpec::TcpListener(listener)).await.unwrap();
    controller
        .register_handler(
            velo::Handler::unary_handler_async(CACHED, |_ctx| async {
                Ok(Some(bytes::Bytes::new()))
            })
            .build(),
        )
        .unwrap();
    let worker_group = build_velo(BindSpec::TcpLoopback).await.unwrap();
    let connected = connect_controller_until(
        &worker_group,
        &format!("tcp://{addr}"),
        RegistrationDeadline::after(Duration::from_secs(3)),
    )
    .await
    .unwrap();
    let mut refresh_attempts = 0;
    let mut refresh_ns = None;
    assert_eq!(
        await_handler_until(
            &worker_group,
            &connected,
            CACHED,
            RegistrationDeadline::after(Duration::ZERO),
            &mut refresh_attempts,
            &mut refresh_ns,
        )
        .await
        .unwrap_err(),
        WorkerGroupTransportError::ReadinessTimeout { handler: CACHED }
    );
    controller
        .shutdown(velo::ShutdownPolicy::Timeout(Duration::from_secs(1)))
        .await;
    // The stopped peer cannot answer a refresh; readiness is not liveness.
    await_handler_until(
        &worker_group,
        &connected,
        CACHED,
        RegistrationDeadline::after(Duration::from_secs(3)),
        &mut refresh_attempts,
        &mut refresh_ns,
    )
    .await
    .expect("cached readiness must not make another hello exchange");
    assert_eq!(refresh_attempts, 0);
    assert_eq!(refresh_ns, None);

    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let next_addr = listener.local_addr().unwrap();
    let restarted = build_velo(BindSpec::TcpListener(listener)).await.unwrap();
    let next = connect_controller_until(
        &worker_group,
        &format!("tcp://{next_addr}"),
        RegistrationDeadline::after(Duration::from_secs(3)),
    )
    .await
    .unwrap();
    assert_ne!(connected.peer().instance_id(), next.peer().instance_id());
    assert_eq!(
        await_handler_until(
            &worker_group,
            &next,
            CACHED,
            RegistrationDeadline::after(Duration::from_millis(20)),
            &mut refresh_attempts,
            &mut refresh_ns,
        )
        .await
        .unwrap_err(),
        WorkerGroupTransportError::ReadinessTimeout { handler: CACHED }
    );
    assert!(refresh_attempts > 0);
    assert!(refresh_ns.is_some());
    worker_group
        .shutdown(velo::ShutdownPolicy::Timeout(Duration::from_secs(1)))
        .await;
    restarted
        .shutdown(velo::ShutdownPolicy::Timeout(Duration::from_secs(1)))
        .await;
}

// Catches readiness retries that infer state by parsing English send errors.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn registration_waits_for_typed_handler_publication_under_one_deadline() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let controller = build_velo(BindSpec::TcpListener(listener))
        .await
        .expect("controller velo");
    let worker_group = build_velo(BindSpec::TcpLoopback)
        .await
        .expect("worker group velo");
    let connected = connect_controller_until(
        &worker_group,
        &format!("tcp://{addr}"),
        RegistrationDeadline::after(Duration::from_millis(200)),
    )
    .await
    .expect("connect");

    let mut refresh_attempts = 0;
    let mut refresh_ns = None;
    let delayed_controller = Arc::clone(&controller);
    // Must outlive this call to run concurrently with the foreground
    // `await_handler_until` below, delaying registration on purpose.
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(40)).await;
        delayed_controller
            .register_handler(
                velo::Handler::unary_handler_async("aiperf.test.delayed_admission", |_ctx| async {
                    Ok(Some(bytes::Bytes::new()))
                })
                .build(),
            )
            .expect("publish register handler");
    });
    await_handler_until(
        &worker_group,
        &connected,
        "aiperf.test.delayed_admission",
        RegistrationDeadline::after(Duration::from_millis(200)),
        &mut refresh_attempts,
        &mut refresh_ns,
    )
    .await
    .expect("published handler");
    assert!(refresh_attempts > 0);
    assert!(refresh_ns.is_some());

    let timeout = await_handler_until(
        &worker_group,
        &connected,
        "aiperf.distributed.worker_group.absent",
        RegistrationDeadline::after(Duration::from_millis(20)),
        &mut 0,
        &mut None,
    )
    .await
    .unwrap_err();
    assert_eq!(
        timeout,
        WorkerGroupTransportError::ReadinessTimeout {
            handler: "aiperf.distributed.worker_group.absent"
        }
    );
}
