// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native no-redirect request policy proof.

use aiperf_core::model::exchange::measure::SseMessage;
use aiperf_core::transport_http_wire::client::http_client::SynchronousSseMessageFilter;
use aiperf_core::transport_http_wire::config::ClientConfig;
use aiperf_core::transport_http_wire::models::RequestConfig;
use aiperf_core::transport_http_wire::transport::http_transport::HttpTransport;
use bytes::Bytes;

#[test]
fn no_redirect_methods_never_replay_get_or_post() {
    use std::io::{Read, Write};
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    listener.set_nonblocking(true).unwrap();
    let (stop, stopped) = std::sync::mpsc::channel();
    let peer = std::thread::spawn(move || {
        let mut requests = 0;
        loop {
            match listener.accept() {
                Ok((mut socket, _)) => {
                    socket
                        .set_read_timeout(Some(std::time::Duration::from_secs(5)))
                        .unwrap();
                    let mut bytes = [0; 4096];
                    let _ = socket.read(&mut bytes).unwrap();
                    requests += 1;
                    socket.write_all(b"HTTP/1.1 307 Test\r\nLocation: /replayed\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").unwrap();
                }
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                    if stopped
                        .recv_timeout(std::time::Duration::from_millis(2))
                        .is_ok()
                    {
                        break;
                    }
                }
                Err(error) => panic!("{error}"),
            }
        }
        requests
    });
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(tokio::task::LocalSet::new().run_until(async {
        let transport = HttpTransport::new(
            aiperf_core::clock::RealClock::new(),
            ClientConfig {
                total_timeout_ns: Some(5_000_000_000),
                max_response_body_bytes: Some(4096),
                ..ClientConfig::default()
            },
        );
        let request = RequestConfig::new(format!("http://{address}/initial"));
        let get = transport.get_without_redirects(&request).await;
        assert_eq!(get.status, Some(307));
        let mut filter = SynchronousSseMessageFilter::new(|_: i64, _: &SseMessage| false);
        let post = transport
            .send_request_bytes_with_sse_filter_without_redirects(
                &request,
                Bytes::from_static(b"{}"),
                true,
                &mut filter,
            )
            .await;
        assert_eq!(post.status, Some(307));
    }));
    stop.send(()).unwrap();
    assert_eq!(peer.join().unwrap(), 2);
}
