// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native projected response cancellation proof.

use aiperf_core::clock::Clock;
use aiperf_core::model::exchange::measure::ErrorDetails;
use aiperf_core::model::exchange::measure::RequestRecord;
use aiperf_core::model::exchange::measure::Response;
use aiperf_core::model::exchange::measure::SseMessage;
use aiperf_core::transport_http_wire::client::http_client::{SseMessageFilter, SseResponsePolicy};
use aiperf_core::transport_http_wire::config::ClientConfig;
use bytes::Bytes;
use std::{
    rc::Rc,
    task::{Context, Poll},
};

#[tokio::test(flavor = "current_thread")]
async fn dropped_projected_body_future_keeps_original_bytes_and_trace_before_eof() {
    use aiperf_core::transport_http_wire::client::wire_headers::HeaderDict;
    use aiperf_core::transport_http_wire::models::RequestConfig;
    use aiperf_core::transport_http_wire::transport::http_transport::HttpTransport;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    struct Projection {
        bytes: Vec<u8>,
        received: Rc<tokio::sync::Notify>,
        retains_raw: bool,
    }
    impl SseMessageFilter for Projection {
        fn response_policy(&self) -> SseResponsePolicy {
            SseResponsePolicy::ProjectedJson {
                max_error_body_bytes: 64,
                max_retained_body_bytes: self.retains_raw.then_some(64),
            }
        }
        fn on_json_chunk(&mut self, bytes: &[u8]) -> Result<(), ErrorDetails> {
            assert!(self.bytes.len() + bytes.len() <= 64);
            self.bytes.extend_from_slice(bytes);
            self.received.notify_one();
            Ok(())
        }
        fn finish_json(&mut self, _: i64) -> Result<(), ErrorDetails> {
            panic!("EOF was never sent")
        }
        fn poll_ready(&mut self, _: &mut Context<'_>) -> Poll<Result<(), ErrorDetails>> {
            Poll::Ready(Ok(()))
        }
        fn start_send(&mut self, _: i64, _: &SseMessage) -> Result<bool, ErrorDetails> {
            unreachable!()
        }
    }
    tokio::task::LocalSet::new().run_until(async {
        for retains_raw in [false, true] {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let url = url::Url::parse(&format!("http://{}/", listener.local_addr().unwrap())).unwrap();
            let server = tokio::task::spawn_local(async move {
                let (mut socket, _) = listener.accept().await.unwrap();
                let mut request = [0_u8; 4096];
                assert!(socket.read(&mut request).await.unwrap() > 0);
                socket.write_all(b"HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ntransfer-encoding: chunked\r\n\r\n2\r\n{}\r\n").await.unwrap();
                let mut closed = [0_u8; 1];
                assert_eq!(socket.read(&mut closed).await.unwrap(), 0);
            });
            let clock = aiperf_core::clock::RealClock::new();
            let transport = HttpTransport::new(clock.clone(), ClientConfig::default());
            let cfg = RequestConfig::new(url.as_str());
            let headers = HeaderDict::default();
            let mut record = RequestRecord::started(clock.now_ns());
            let received = Rc::new(tokio::sync::Notify::new());
            let mut filter = Projection { bytes: Vec::new(), received: received.clone(), retains_raw };
            // Wait for actual consumer receipt, not merely the peer's write.
            {
                let dispatch = transport.send_prepared_request_bytes_with_sse_filter(
                    &cfg, (&url, &headers), Bytes::new(), false, &mut filter, &mut record,
                );
                tokio::pin!(dispatch);
                tokio::select! {
                    () = &mut dispatch => panic!("body completed without EOF"),
                    () = received.notified() => {}
                }
            }
            assert_eq!(filter.bytes, b"{}");
            assert_eq!(record.status, Some(200));
            assert_eq!(record.trace.as_ref().unwrap().response_bytes_total, 2);
            if retains_raw {
                let Response::Text(response) = &record.responses[0] else { panic!("original wire body was lost"); };
                assert_eq!(response.body, Bytes::from_static(b"{}"));
            } else {
                assert!(record.responses.is_empty(), "projection must not add an unbounded wire copy");
            }
            server.await.unwrap();
        }
    }).await;
}

/// A non-streaming `ProjectedJson` capture
/// keeps its whole-body JSON projection even when the server answers with
/// `text/event-stream`, so the body reaches the projection consumer and the
/// raw retention, never the SSE reader.
#[tokio::test(flavor = "current_thread")]
async fn projected_json_policy_projects_an_sse_body_without_streaming() {
    use aiperf_core::transport_http_wire::client::wire_headers::HeaderDict;
    use aiperf_core::transport_http_wire::models::RequestConfig;
    use aiperf_core::transport_http_wire::transport::http_transport::HttpTransport;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    struct Projection {
        bytes: Vec<u8>,
    }
    impl SseMessageFilter for Projection {
        fn response_policy(&self) -> SseResponsePolicy {
            SseResponsePolicy::ProjectedJson {
                max_error_body_bytes: 64,
                max_retained_body_bytes: Some(64),
            }
        }
        fn on_json_chunk(&mut self, bytes: &[u8]) -> Result<(), ErrorDetails> {
            self.bytes.extend_from_slice(bytes);
            Ok(())
        }
        fn finish_json(&mut self, _: i64) -> Result<(), ErrorDetails> {
            Ok(())
        }
        fn poll_ready(&mut self, _: &mut Context<'_>) -> Poll<Result<(), ErrorDetails>> {
            Poll::Ready(Ok(()))
        }
        fn start_send(&mut self, _: i64, _: &SseMessage) -> Result<bool, ErrorDetails> {
            panic!("a non-streaming projected capture must not select SSE framing")
        }
    }

    tokio::task::LocalSet::new().run_until(async {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = url::Url::parse(&format!("http://{}/", listener.local_addr().unwrap())).unwrap();
        let body = "data: {\"answer\":1}\n\n";
        let server = tokio::task::spawn_local(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut request = [0_u8; 4096];
            assert!(socket.read(&mut request).await.unwrap() > 0);
            socket.write_all(format!(
                "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len(),
            ).as_bytes()).await.unwrap();
        });
        let clock = aiperf_core::clock::RealClock::new();
        let transport = HttpTransport::new(clock.clone(), ClientConfig::default());
        let cfg = RequestConfig::new(url.as_str());
        let headers = HeaderDict::default();
        let mut record = RequestRecord::started(clock.now_ns());
        let mut filter = Projection { bytes: Vec::new() };
        transport
            .send_prepared_request_bytes_with_sse_filter(
                &cfg,
                (&url, &headers),
                Bytes::new(),
                false,
                &mut filter,
                &mut record,
            )
            .await;
        server.await.unwrap();
        assert!(record.error.is_none(), "{:?}", record.error);
        assert_eq!(filter.bytes, body.as_bytes());
        assert_eq!(record.status, Some(200));
        let [Response::Text(response)] = record.responses.as_slice() else {
            panic!("the SSE body must be retained as projected text, not SSE frames");
        };
        assert_eq!(response.body, Bytes::from_static(body.as_bytes()));
    }).await;
}
