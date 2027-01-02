// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Original wire evidence survives semantic rejection and truncated response bodies.

use std::task::{Context, Poll};

use aiperf_core::clock::RealClock;
use aiperf_core::model::exchange::measure::ErrorDetails;
use aiperf_core::model::exchange::measure::RequestRecord;
use aiperf_core::model::exchange::measure::Response;
use aiperf_core::model::exchange::measure::SseMessage;
use aiperf_core::transport_http_wire::client::http_client::{SseMessageFilter, SseResponsePolicy};
use aiperf_core::transport_http_wire::client::wire_headers::HeaderDict;
use aiperf_core::transport_http_wire::config::ClientConfig;
use aiperf_core::transport_http_wire::models::RequestConfig;
use aiperf_core::transport_http_wire::transport::http_transport::HttpTransport;
use bytes::Bytes;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

async fn response_server(
    body: &'static [u8],
    declared: usize,
    content_type: &'static str,
) -> (url::Url, tokio::task::JoinHandle<()>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = url::Url::parse(&format!("http://{}/", listener.local_addr().unwrap())).unwrap();
    let server = tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let mut request = Vec::new();
        let (head_end, length) = loop {
            if let Some(end) = request.windows(4).position(|bytes| bytes == b"\r\n\r\n") {
                let head_end = end + 4;
                let length = String::from_utf8_lossy(&request[..head_end])
                    .lines()
                    .find_map(|line| {
                        let (name, value) = line.split_once(':')?;
                        name.eq_ignore_ascii_case("content-length")
                            .then(|| value.trim().parse::<usize>().unwrap())
                    })
                    .unwrap_or(0);
                break (head_end, length);
            }
            let mut bytes = [0_u8; 4096];
            let count = socket.read(&mut bytes).await.unwrap();
            assert!(count > 0);
            request.extend_from_slice(&bytes[..count]);
            assert!(request.len() <= 8192);
        };
        while request.len() < head_end + length {
            let mut bytes = [0_u8; 4096];
            let count = socket.read(&mut bytes).await.unwrap();
            assert!(count > 0);
            request.extend_from_slice(&bytes[..count]);
            assert!(request.len() <= 8192);
        }
        socket.write_all(format!("HTTP/1.1 200 OK\r\ncontent-type: {content_type}\r\ncontent-length: {declared}\r\nconnection: close\r\n\r\n").as_bytes()).await.unwrap();
        socket.write_all(body).await.unwrap();
        socket.shutdown().await.unwrap();
    });
    (url, server)
}

struct RejectSse {
    backpressured: bool,
    capacity: Option<usize>,
}

impl SseMessageFilter for RejectSse {
    fn is_backpressured(&self) -> bool {
        self.backpressured
    }

    fn remaining_record_bytes(&self) -> Option<usize> {
        self.capacity
    }

    fn poll_ready(&mut self, _: &mut Context<'_>) -> Poll<Result<(), ErrorDetails>> {
        Poll::Ready(Ok(()))
    }

    fn start_send(&mut self, _: i64, _: &SseMessage) -> Result<bool, ErrorDetails> {
        Err(ErrorDetails::decode("injected SSE consumer rejection"))
    }
}

#[tokio::test(flavor = "current_thread")]
async fn rejected_sse_consumer_preserves_bounded_independent_wire_frame() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for (backpressured, capacity) in [
                (true, Some(4096)),
                (false, Some(4096)),
                (false, None),
                (true, Some(0)),
                (false, Some(0)),
            ] {
                let body = b"event: rejected\ndata: arrived\n\n";
                let (url, server) = response_server(body, body.len(), "text/event-stream").await;
                let transport = HttpTransport::new(
                    RealClock::new(),
                    ClientConfig {
                        total_timeout_ns: Some(5_000_000_000),
                        ..ClientConfig::default()
                    },
                );
                let mut record = RequestRecord::started(0);
                transport
                    .send_prepared_request_bytes_with_sse_filter(
                        &RequestConfig::new(url.as_str()),
                        (&url, &HeaderDict::default()),
                        Bytes::from_static(b"{}"),
                        true,
                        &mut RejectSse {
                            backpressured,
                            capacity,
                        },
                        &mut record,
                    )
                    .await;
                server.await.unwrap();
                let error = record.error.as_ref().unwrap();
                if capacity == Some(0) {
                    assert!(
                        record.responses.is_empty(),
                        "record envelope must remain enforced"
                    );
                    assert!(error.message.contains("allocation envelope"));
                } else {
                    assert!(error.message.contains("consumer rejection"));
                    let [Response::Sse(message)] = record.responses.as_slice() else {
                        panic!("arrived rejected SSE evidence missing");
                    };
                    assert_eq!(message.data().as_deref(), Some("arrived"));
                }
            }
        })
        .await;
}

struct ShrinkingSseAllowance {
    backpressured: bool,
    frames: usize,
}

impl SseMessageFilter for ShrinkingSseAllowance {
    fn is_backpressured(&self) -> bool {
        self.backpressured
    }

    fn remaining_record_bytes(&self) -> Option<usize> {
        let slots = if self.frames == 1 { 4 } else { 2 };
        Some(slots * std::mem::size_of::<Response>())
    }

    fn poll_ready(&mut self, _: &mut Context<'_>) -> Poll<Result<(), ErrorDetails>> {
        Poll::Ready(Ok(()))
    }

    fn start_send(&mut self, _: i64, _: &SseMessage) -> Result<bool, ErrorDetails> {
        self.frames += 1;
        Ok(false)
    }
}

#[tokio::test(flavor = "current_thread")]
async fn shrinking_sse_allowance_checks_allocated_capacity_in_both_modes() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for backpressured in [false, true] {
                let body = b"data: first\n\ndata: second\n\n";
                let (url, server) = response_server(body, body.len(), "text/event-stream").await;
                let transport = HttpTransport::new(
                    RealClock::new(),
                    ClientConfig {
                        total_timeout_ns: Some(5_000_000_000),
                        ..ClientConfig::default()
                    },
                );
                let mut record = RequestRecord::started(0);
                transport
                    .send_prepared_request_bytes_with_sse_filter(
                        &RequestConfig::new(url.as_str()),
                        (&url, &HeaderDict::default()),
                        Bytes::from_static(b"{}"),
                        true,
                        &mut ShrinkingSseAllowance {
                            backpressured,
                            frames: 0,
                        },
                        &mut record,
                    )
                    .await;
                server.await.unwrap();
                assert!(
                    record
                        .error
                        .as_ref()
                        .unwrap()
                        .message
                        .contains("allocation envelope")
                );
                let [Response::Sse(message)] = record.responses.as_slice() else {
                    panic!("second frame escaped shrinking record envelope");
                };
                assert_eq!(message.data().as_deref(), Some("first"));
            }
        })
        .await;
}

struct RejectJson;

impl SseMessageFilter for RejectJson {
    fn response_policy(&self) -> SseResponsePolicy {
        SseResponsePolicy::ProjectedJson {
            max_error_body_bytes: 64,
            max_retained_body_bytes: Some(64),
        }
    }
    fn on_json_chunk(&mut self, _: &[u8]) -> Result<(), ErrorDetails> {
        Err(ErrorDetails::decode("injected semantic rejection"))
    }
    fn poll_ready(&mut self, _: &mut Context<'_>) -> Poll<Result<(), ErrorDetails>> {
        Poll::Ready(Ok(()))
    }
    fn start_send(&mut self, _: i64, _: &SseMessage) -> Result<bool, ErrorDetails> {
        unreachable!("this response is nonstream JSON")
    }
}

#[tokio::test(flavor = "current_thread")]
async fn semantic_rejection_preserves_independently_requested_wire_chunk() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let body = b"not-json";
            let (url, server) = response_server(body, body.len(), "application/json").await;
            let clock = RealClock::new();
            let transport = HttpTransport::new(
                clock,
                ClientConfig {
                    total_timeout_ns: Some(5_000_000_000),
                    collect_trace_chunks: true,
                    ..ClientConfig::default()
                },
            );
            let mut record = RequestRecord::started(0);
            transport
                .send_prepared_request_bytes_with_sse_filter(
                    &RequestConfig::new(url.as_str()),
                    (&url, &HeaderDict::default()),
                    Bytes::from_static(b"{}"),
                    false,
                    &mut RejectJson,
                    &mut record,
                )
                .await;
            server.await.unwrap();
            assert!(
                record
                    .error
                    .as_ref()
                    .unwrap()
                    .message
                    .contains("semantic rejection")
            );
            let [Response::Text(response)] = record.responses.as_slice() else {
                panic!("independent raw evidence was discarded");
            };
            assert_eq!(response.body.as_ref(), body);
            assert_eq!(response.text.as_bytes(), body);
            let trace = record.trace.as_ref().unwrap();
            assert_eq!(trace.response_bytes_total, body.len() as u64);
            assert_eq!(
                trace.response_chunks.len(),
                trace.response_chunks_count as usize
            );
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn truncated_ordinary_body_retains_partial_bytes_and_original_trace_samples() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let body = b"partial";
            let (url, server) = response_server(body, body.len() + 20, "application/json").await;
            let transport = HttpTransport::new(
                RealClock::new(),
                ClientConfig {
                    total_timeout_ns: Some(5_000_000_000),
                    collect_trace_chunks: true,
                    ..ClientConfig::default()
                },
            );
            let mut record = RequestRecord::started(0);
            transport
                .send_request_bytes_into(
                    &RequestConfig::new(url.as_str()),
                    Bytes::from_static(b"{}"),
                    false,
                    &mut record,
                )
                .await;
            server.await.unwrap();
            assert!(
                record.error.is_some(),
                "truncated wire body cannot become success"
            );
            let [Response::Text(response)] = record.responses.as_slice() else {
                panic!("partial ordinary body was discarded");
            };
            assert_eq!(response.body.as_ref(), body);
            assert_eq!(response.text.as_bytes(), body);
            let trace = record.trace.as_ref().unwrap();
            assert_eq!(trace.response_bytes_total, body.len() as u64);
            assert!(!trace.response_chunks.is_empty());
            assert_eq!(
                trace.response_chunks.len(),
                trace.response_chunks_count as usize
            );
            assert_eq!(
                trace
                    .response_chunks
                    .iter()
                    .map(|(_, bytes)| bytes)
                    .sum::<u64>(),
                body.len() as u64
            );
        })
        .await;
}
