// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Send-phase timeout taxonomy under request cancellation.
//!
//! The Python oracle waits `timeout.total or REQUEST_CANCELLATION_SEND_TIMEOUT`
//! for the request body to be sent and reports a stall as
//! `ErrorDetails(type="RequestSendTimeout", code=0)`, distinct from both a
//! response timeout and a post-send cancellation.

use std::rc::Rc;

use aiperf_core::clock::SimClock;
use aiperf_core::model::exchange::measure::ErrorKind;
use aiperf_core::transport_http_wire::config::ClientConfig;
use aiperf_core::transport_http_wire::models::RequestConfig;
use aiperf_core::transport_http_wire::transport::http_transport::HttpTransport;
use bytes::Bytes;

const TOTAL_TIMEOUT_NS: i64 = 300_000_000;

#[test]
fn unsent_body_under_cancellation_reports_request_send_timeout() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        // Accept and hold the connection silently: the TLS handshake never
        // completes, so the request body is never handed to the connection.
        let (accepted_tx, accepted_rx) = tokio::sync::oneshot::channel();
        let server = tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            accepted_tx.send(()).unwrap();
            std::future::pending::<()>().await;
            drop(stream);
        });

        let clock = Rc::new(SimClock::new());
        let transport = HttpTransport::new(
            clock.clone(),
            ClientConfig {
                total_timeout_ns: Some(TOTAL_TIMEOUT_NS),
                ..ClientConfig::default()
            },
        );
        let cfg = RequestConfig::new(format!("https://{address}/v1/chat/completions"))
            .cancel_after_ns(1_000_000_000);
        let dispatch = tokio::task::spawn_local(async move {
            transport
                .send_request_bytes(&cfg, Bytes::from_static(b"{}"), false, |_| {})
                .await
        });
        // The socket is live, but the TLS peer deliberately never responds.
        // Only the injected send deadline is advanced; the host timeout is a
        // watchdog for a broken fixture, not the correctness clock.
        let guard = std::time::Duration::from_secs(10);
        tokio::time::timeout(guard, accepted_rx)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(clock.next_event_time(), Some(TOTAL_TIMEOUT_NS));
        clock.advance_to(TOTAL_TIMEOUT_NS - 1);
        tokio::task::yield_now().await;
        assert!(
            !dispatch.is_finished(),
            "send timed out one nanosecond early"
        );
        clock.advance_to(TOTAL_TIMEOUT_NS);
        let record = tokio::time::timeout(guard, dispatch)
            .await
            .expect("send deadline must fire at the exact virtual instant")
            .unwrap();
        assert_eq!(record.end_ns, Some(TOTAL_TIMEOUT_NS));
        server.abort();

        let error = record.error.as_ref().expect("send stall must error");
        assert_eq!(error.kind, ErrorKind::SendTimeout, "{error:?}");
        assert_eq!(error.kind.report_type_name(), "RequestSendTimeout");
        assert_eq!(error.code, Some(0));
        assert_eq!(error.message, "Timed out waiting for request to be sent");
        assert_eq!(
            record.cancellation_ns, None,
            "a send-phase timeout is not a post-send cancellation"
        );
    });
}
