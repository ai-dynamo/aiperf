// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Native readiness transport over real HTTP sockets.

use aiperf_core::endpoints::ReadinessMethod;
use aiperf_core::model::exchange::headers::HeaderList;
use aiperf_core::model::exchange::measure::ConnectionReuseStrategy;
use aiperf_core::transport_http_wire::config::ClientConfig;
use aiperf_engine::readiness::{
    NativeReadinessTransportFactory, ReadinessAttemptKind, ReadinessAttemptRequest,
    ReadinessTransportFactory,
};

#[test]
fn native_transport_rejects_binary_model_listing_with_diagnostic() {
    use std::io::{Read, Write};

    for content_type in [
        None,
        Some("application/octet-stream"),
        Some("application/json"),
    ] {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            socket
                .set_read_timeout(Some(std::time::Duration::from_secs(5)))
                .unwrap();
            let mut request = Vec::new();
            let mut chunk = [0; 1024];
            while !request.windows(4).any(|bytes| bytes == b"\r\n\r\n") {
                let count = socket.read(&mut chunk).unwrap();
                assert_ne!(count, 0);
                request.extend_from_slice(&chunk[..count]);
            }
            let body = r#"{"data":[{"id":"model-a"}]}"#;
            let header = content_type
                .map(|value| format!("Content-Type: {value}\r\n"))
                .unwrap_or_default();
            write!(
                socket,
                "HTTP/1.1 200 OK\r\n{header}Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            )
            .unwrap();
        });
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let response = runtime.block_on(tokio::task::LocalSet::new().run_until(async {
            NativeReadinessTransportFactory
                .build(aiperf_core::clock::RealClock::new())
                .execute(ReadinessAttemptRequest::unsigned_fixture(
                    ReadinessAttemptKind::Http {
                        method: ReadinessMethod::Get,
                        url: format!("http://{address}/v1/models"),
                        headers: HeaderList::default(),
                        body: None,
                    },
                    5_000_000_000,
                    ConnectionReuseStrategy::Never,
                    ClientConfig::default(),
                ))
                .await
        }));
        server.join().unwrap();
        assert_eq!(response.status, Some(200));
        if content_type == Some("application/json") {
            assert!(response.body.as_deref().unwrap().contains("model-a"));
            assert!(response.error.is_none());
        } else {
            assert!(response.body.is_none());
            assert_eq!(
                response.error.as_deref(),
                Some("readiness response is binary, not text")
            );
        }
    }
}
