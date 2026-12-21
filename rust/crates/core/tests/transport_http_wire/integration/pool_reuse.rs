// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Keep-alive reuse at the pooled HTTP/1 transport boundary.

use std::rc::Rc;

use aiperf_core::clock::SimClock;
use aiperf_core::transport_http_wire::config::ClientConfig;
use aiperf_core::transport_http_wire::models::RequestConfig;
use aiperf_core::transport_http_wire::transport::http_transport::HttpTransport;
use bytes::Bytes;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

/// Read one request (head plus `Content-Length` body) from a keep-alive stream.
async fn read_request(stream: &mut tokio::net::TcpStream, buffered: &mut Vec<u8>) -> String {
    loop {
        if let Some(end) = buffered.windows(4).position(|window| window == b"\r\n\r\n") {
            let head = String::from_utf8_lossy(&buffered[..end]).into_owned();
            let length = head
                .lines()
                .find_map(|line| {
                    let (name, value) = line.split_once(':')?;
                    name.eq_ignore_ascii_case("content-length")
                        .then(|| value.trim().parse::<usize>().ok())
                        .flatten()
                })
                .unwrap_or(0);
            let total = end + 4 + length;
            if buffered.len() >= total {
                buffered.drain(..total);
                return head;
            }
        }
        let mut chunk = [0; 4096];
        let size = stream.read(&mut chunk).await.expect("read request");
        assert!(size > 0, "client closed the keep-alive connection");
        buffered.extend_from_slice(&chunk[..size]);
    }
}

/// A completed non-streaming response returns its connection to the pool, so
/// sequential requests share one keep-alive connection like aiohttp's pool.
#[test]
fn sequential_non_streaming_requests_reuse_one_connection() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        const REQUESTS: usize = 5;
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut buffered = Vec::new();
            for _ in 0..REQUESTS {
                read_request(&mut stream, &mut buffered).await;
                stream
                    .write_all(
                        b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{}",
                    )
                    .await
                    .unwrap();
            }
            // A second connection attempt would land here instead.
            tokio::time::timeout(std::time::Duration::from_millis(200), listener.accept())
                .await
                .is_err()
        });

        let transport = HttpTransport::new(Rc::new(SimClock::new()), ClientConfig::default());
        for _ in 0..REQUESTS {
            let record = transport
                .send_request_bytes(
                    &RequestConfig::new(format!("http://{address}/v1/chat/completions")),
                    Bytes::from_static(b"{}"),
                    false,
                    |_| {},
                )
                .await;
            assert!(record.error.is_none(), "{:?}", record.error);
            assert_eq!(record.status, Some(200));
        }
        assert!(server.await.unwrap(), "a request opened a second connection");
    });
}
