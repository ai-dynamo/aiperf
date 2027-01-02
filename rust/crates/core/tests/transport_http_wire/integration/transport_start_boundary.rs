// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Captured client HTTP-start boundary observation.
//!
//! A finite-replay dependency edge anchored to its predecessor's DISPATCH uses
//! the client's captured HTTP start, not the credit-issuance instant. This test
//! drives a real loopback exchange and proves the filter hook fires exactly
//! once, with the same clock value the record exports as `start_perf_ns`, and
//! strictly before the first response frame is delivered.

use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::task::{Context, Poll};

use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;
use aiperf_core::model::exchange::measure::{ErrorDetails, RequestRecord, SseMessage};
use aiperf_core::transport_http_wire::client::http_client::SseMessageFilter;
use aiperf_core::transport_http_wire::client::wire_headers::HeaderDict;
use aiperf_core::transport_http_wire::config::ClientConfig;
use aiperf_core::transport_http_wire::models::RequestConfig;
use aiperf_core::transport_http_wire::transport::http_transport::HttpTransport;
use bytes::Bytes;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

/// Records the order in which the start boundary and the first SSE frame are
/// observed, so a start that fires after the body cannot pass.
#[derive(Default)]
struct Order {
    events: Vec<&'static str>,
}

struct StartProbe {
    /// Owned callback: the trait returns a borrow that must outlive the call.
    on_start: Box<dyn Fn(i64)>,
    order: Rc<RefCell<Order>>,
}

impl SseMessageFilter for StartProbe {
    fn on_transport_start(&self) -> Option<&dyn Fn(i64)> {
        Some(self.on_start.as_ref())
    }

    fn poll_ready(&mut self, _: &mut Context<'_>) -> Poll<Result<(), ErrorDetails>> {
        Poll::Ready(Ok(()))
    }

    fn start_send(&mut self, _: i64, _: &SseMessage) -> Result<bool, ErrorDetails> {
        self.order.borrow_mut().events.push("frame");
        Ok(true)
    }
}

#[test]
fn transport_start_boundary_fires_once_at_the_recorded_start_before_the_body() {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(tokio::task::LocalSet::new().run_until(async {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let url = url::Url::parse(&format!(
                "http://{}/v1/chat/completions",
                listener.local_addr().unwrap()
            ))
            .unwrap();
            let server = tokio::task::spawn_local(async move {
                let (mut socket, _) = listener.accept().await.unwrap();
                let mut request = Vec::new();
                while !request.windows(4).any(|part| part == b"\r\n\r\n") {
                    let mut chunk = [0; 4096];
                    let read = socket.read(&mut chunk).await.unwrap();
                    assert!(read > 0);
                    request.extend_from_slice(&chunk[..read]);
                }
                socket
                    .write_all(
                        b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n\
                          transfer-encoding: chunked\r\n\r\n\
                          13\r\ndata: hello-start\n\n\r\n0\r\n\r\n",
                    )
                    .await
                    .unwrap();
                socket.flush().await.unwrap();
            });

            let clock = RealClock::new();
            let transport = HttpTransport::new(clock.clone(), ClientConfig::default());
            let cfg = RequestConfig::new(url.as_str());
            let headers = HeaderDict::default();
            let mut record = RequestRecord::started(clock.now_ns());
            let recorded_start_ns = record.start_ns;
            let observed_start_ns = Rc::new(Cell::new(None));
            let order = Rc::new(RefCell::new(Order::default()));
            let observed_for_cb = observed_start_ns.clone();
            let order_for_cb = order.clone();
            let mut filter = StartProbe {
                on_start: Box::new(move |start_ns| {
                    observed_for_cb.set(Some(start_ns));
                    order_for_cb.borrow_mut().events.push("start");
                }),
                order: order.clone(),
            };

            transport
                .send_prepared_request_bytes_with_sse_filter(
                    &cfg,
                    (&url, &headers),
                    Bytes::from_static(br#"{"stream":true}"#),
                    true,
                    &mut filter,
                    &mut record,
                )
                .await;
            server.await.unwrap();

            assert!(!record.has_error(), "unexpected error: {:?}", record.error);
            assert_eq!(
                observed_start_ns.get(),
                Some(recorded_start_ns),
                "the boundary must carry the exact clock value the record exports \
                 as start_perf_ns"
            );
            assert_eq!(
                order.borrow().events,
                vec!["start", "frame"],
                "the start boundary must be observed before the first body frame"
            );
        }));
}
