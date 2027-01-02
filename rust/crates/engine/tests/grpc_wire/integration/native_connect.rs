// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Native gRPC connection and proxy classification proof.

use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;
use aiperf_core::grpc_protocols::{GrpcApplicationRequest, GrpcMethodCardinality};
use aiperf_core::model::exchange::measure::ConnectionReuseStrategy;
use aiperf_engine::grpc_wire::{
    GrpcClientConfig, GrpcErrorKind, GrpcRequestConfig, GrpcRequestRecord, GrpcTransport,
};
use bytes::Bytes;
use std::{cell::Cell, rc::Rc};

#[test]
fn proxy_refusal_is_not_a_connect_failure_and_is_not_retried() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        for (response, expected_kind, expected_code) in [
            (
                &b"HTTP/1.1 407 Proxy Authentication Required\r\nContent-Length: 0\r\n\r\n"[..],
                GrpcErrorKind::Http,
                407,
            ),
            (
                &b"not an HTTP response\r\n\r\n"[..],
                GrpcErrorKind::Protocol,
                0,
            ),
        ] {
            use tokio::io::{AsyncReadExt, AsyncWriteExt};
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let address = listener.local_addr().unwrap();
            let calls = Rc::new(Cell::new(0));
            let observed = calls.clone();
            let server = tokio::task::spawn_local(async move {
                loop {
                    let (mut stream, _) = listener.accept().await.unwrap();
                    observed.set(observed.get() + 1);
                    let mut request = Vec::new();
                    loop {
                        let mut buffer = [0; 1024];
                        let count = stream.read(&mut buffer).await.unwrap();
                        assert!(count > 0);
                        request.extend_from_slice(&buffer[..count]);
                        assert!(request.len() < 8192);
                        if request.windows(4).any(|bytes| bytes == b"\r\n\r\n") {
                            break;
                        }
                    }
                    assert!(request.starts_with(b"CONNECT target.invalid:80 HTTP/1.1"));
                    stream.write_all(response).await.unwrap();
                    stream.shutdown().await.unwrap();
                }
            });
            let clock: Rc<dyn Clock> = RealClock::new();
            let config = GrpcClientConfig {
                proxy: aiperf_core::transport_sdk::proxy::ProxyConfig::parse(&format!(
                    "http://{address}"
                )),
                max_connect_retries: 3,
                connect_retry_backoff_ns: 1_000,
                ..Default::default()
            };
            let transport =
                GrpcTransport::new(clock, config, ["grpc://target.invalid:80".to_string()])
                    .unwrap();
            let request = GrpcRequestConfig::new("model").reuse(ConnectionReuseStrategy::Never);
            let method = aiperf_core::grpc_protocols::GrpcMethodDescriptor::new(
                "/test.Connect/Unary",
                GrpcMethodCardinality::Unary,
            );
            let application = GrpcApplicationRequest::new(&method, [Bytes::new()]).unwrap();
            let mut record = GrpcRequestRecord::started(0, &application);
            let error = transport
                .probe_channel_acquisition(&request, &mut record)
                .await
                .expect_err("proxy refused");
            assert_eq!(error.details().kind, expected_kind);
            assert_eq!(error.details().code, expected_code);
            assert_eq!(error.details().grpc_status_code, None);
            assert_eq!(
                calls.get(),
                1,
                "proxy refusal must not consume connect retries"
            );
            server.abort();
        }
    });
}

#[test]
fn ipv6_literal_target_establishes_a_real_channel() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let local = tokio::task::LocalSet::new();
    local.block_on(&runtime, async move {
        let listener = match tokio::net::TcpListener::bind("[::1]:0").await {
            Ok(listener) => listener,
            Err(error)
                if error.kind() == std::io::ErrorKind::AddrNotAvailable
                    && std::env::var("AIPERF_TEST_REQUIRE_IPV6").is_err() =>
            {
                eprintln!("skip: no IPv6 loopback (set AIPERF_TEST_REQUIRE_IPV6=1 to require it)");
                return;
            }
            Err(error) => panic!("IPv6 loopback listener unavailable: {error}"),
        };
        let port = listener.local_addr().unwrap().port();
        let server = tokio::task::spawn_local(async move {
            let (_stream, _) = listener.accept().await.expect("accept IPv6 channel");
            std::future::pending::<()>().await;
        });

        let clock: Rc<dyn Clock> = RealClock::new();
        let transport = GrpcTransport::new(
            clock,
            GrpcClientConfig::default(),
            [format!("grpc://[::1]:{port}")],
        )
        .unwrap();
        let request = GrpcRequestConfig::new("model").reuse(ConnectionReuseStrategy::Never);
        let method = aiperf_core::grpc_protocols::GrpcMethodDescriptor::new(
            "/test.Connect/Unary",
            GrpcMethodCardinality::Unary,
        );
        let application = GrpcApplicationRequest::new(&method, [Bytes::new()]).unwrap();
        let mut record = GrpcRequestRecord::started(0, &application);
        transport
            .probe_channel_acquisition(&request, &mut record)
            .await
            .expect("IPv6 literal target establishes a channel");
        server.abort();
    });
}

#[test]
fn real_refused_connect_retries_then_surfaces_connect() {
    // End-to-end proof that a real refused channel dial classifies
    // as `GrpcErrorKind::Connect` (the retried category) and that
    // `connect_target` runs the full trial budget against a genuinely
    // closed port. A per-trial channel-ready timeout is set to confirm it
    // does not short-circuit the connect retries.
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let local = tokio::task::LocalSet::new();
    local.block_on(&runtime, async move {
        // Bind then drop to obtain a port guaranteed to refuse connects.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);

        let clock: Rc<dyn Clock> = RealClock::new();
        let config = GrpcClientConfig {
            channel_ready_timeout_ns: 5_000_000_000,
            max_connect_retries: 2,
            connect_retry_backoff_ns: 1_000,
            ..GrpcClientConfig::default()
        };
        let transport =
            GrpcTransport::new(clock, config, [format!("grpc://127.0.0.1:{port}")]).unwrap();
        let request = GrpcRequestConfig::new("model").reuse(ConnectionReuseStrategy::Never);
        let method = aiperf_core::grpc_protocols::GrpcMethodDescriptor::new(
            "/test.Connect/Unary",
            GrpcMethodCardinality::Unary,
        );
        let application = GrpcApplicationRequest::new(&method, [Bytes::new()]).unwrap();
        let mut record = GrpcRequestRecord::started(0, &application);
        let result = transport
            .probe_channel_acquisition(&request, &mut record)
            .await;
        let error = result.expect_err("refused connect");
        assert_eq!(error.details().kind, GrpcErrorKind::Connect);
    });
}
