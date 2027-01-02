// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The read-idle deadline against real sockets.
//!
//! A connection that accepts the request and then sends nothing must fail at
//! the read-idle bound instead of waiting out the total deadline, and the
//! failure must keep its own diagnostic rather than becoming the outer
//! total-timeout message.

use std::cell::Cell;
use std::rc::Rc;
use std::time::Duration;

use aiperf_core::clock::SimClock;
use aiperf_core::model::exchange::measure::ErrorKind;
use aiperf_core::transport_http_wire::config::ClientConfig;
use aiperf_core::transport_http_wire::models::RequestConfig;
use aiperf_core::transport_http_wire::transport::http_transport::HttpTransport;
use bytes::Bytes;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

const IDLE_NS: i64 = 1_000_000_000;

/// Serve one request and then send no response byte at all.
///
/// `request_read` is set by the server once it has the request's HEADERS (the
/// helper stops at the header terminator, so a body is not consumed), and the
/// caller waits for the client's virtual head timer to be registered before
/// advancing virtual time: advancing before the timer exists would leave it
/// armed at a later virtual deadline that nothing ever fires. The real-time
/// watchdog is only a backstop for a client that never parks.
async fn silent_connection(
    url: String,
    total_timeout_ns: Option<i64>,
    request_read: Rc<Cell<bool>>,
) -> String {
    let clock = Rc::new(SimClock::new());
    let first_deadline = total_timeout_ns
        .filter(|ns| *ns > 0)
        .map_or(IDLE_NS, |ns| ns.min(IDLE_NS));
    let transport = HttpTransport::new(
        clock.clone(),
        ClientConfig {
            read_idle_timeout_ns: Some(IDLE_NS),
            head_idle_timeout_ns: Some(IDLE_NS),
            total_timeout_ns,
            ..ClientConfig::default()
        },
    );
    let dispatch = tokio::task::spawn_local(async move {
        transport
            .send_request_bytes(
                &RequestConfig::new(url),
                Bytes::from_static(b"{}"),
                true,
                |_| {},
            )
            .await
    });
    // The head wait arms its read-idle timer on the injected clock once the
    // request is written and the client parks on the response read. Wait for
    // both that state and the registration itself, never for a fixed delay.
    tokio::time::timeout(Duration::from_secs(5), async {
        while !request_read.get() || clock.next_event_time() != Some(first_deadline) {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("the head wait must arm its read-idle timer on the injected clock");
    clock.advance_to(first_deadline - 1);
    tokio::task::yield_now().await;
    assert!(
        !dispatch.is_finished(),
        "deadline fired one nanosecond early"
    );
    clock.advance_to(first_deadline);
    let record = tokio::time::timeout(Duration::from_secs(5), dispatch)
        .await
        .expect("a silent connection must not wait out the total deadline")
        .expect("dispatch joins");
    assert_eq!(record.end_ns, Some(first_deadline));
    let error = record.error.expect("a silent connection must fail");
    assert_eq!(error.kind, ErrorKind::Timeout, "{error:?}");
    error.message
}

/// Accept one connection, read the request's headers, flag it, and stay silent.
async fn accept_and_read_request(listener: tokio::net::TcpListener, request_read: Rc<Cell<bool>>) {
    let (mut stream, _) = listener.accept().await.unwrap();
    let mut request = Vec::new();
    while !request.windows(4).any(|window| window == b"\r\n\r\n") {
        let mut chunk = [0_u8; 4096];
        let read = stream.read(&mut chunk).await.unwrap();
        assert!(read > 0);
        request.extend_from_slice(&chunk[..read]);
    }
    request_read.set(true);
    // Accepted, request read, and then completely silent.
    futures::future::pending::<()>().await;
}

#[test]
fn silent_connection_fails_at_the_read_idle_bound() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!(
            "http://{}/v1/chat/completions",
            listener.local_addr().unwrap()
        );
        let request_read = Rc::new(Cell::new(false));
        let server =
            tokio::task::spawn_local(accept_and_read_request(listener, request_read.clone()));
        let message = silent_connection(url, None, request_read).await;
        server.abort();
        assert_eq!(
            message,
            "response read idle timeout after 1 s (no bytes moved on the connection); increase \
             benchmark.endpoint.readIdleTimeout (--read-idle-timeout-seconds) to allow a longer \
             silence, or set it to 0 to disable this bound"
        );
    });
}

#[test]
fn non_streaming_total_only_head_wait_survives_the_body_idle_interval() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/generate", listener.local_addr().unwrap());
        let (ready_tx, ready_rx) = tokio::sync::oneshot::channel();
        let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();
        let server = tokio::task::spawn_local(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut request = [0_u8; 4096];
            assert!(stream.read(&mut request).await.unwrap() > 0);
            ready_tx.send(()).unwrap();
            reply_rx.await.unwrap();
            stream
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}")
                .await
                .unwrap();
        });
        let clock = Rc::new(SimClock::new());
        let transport = HttpTransport::new(
            clock.clone(),
            ClientConfig {
                head_idle_timeout_ns: None,
                read_idle_timeout_ns: Some(IDLE_NS),
                total_timeout_ns: Some(100 * IDLE_NS),
                ..ClientConfig::default()
            },
        );
        let dispatch = tokio::task::spawn_local(async move {
            transport
                .send_request_bytes(&RequestConfig::new(url), Bytes::new(), false, |_| {})
                .await
        });
        tokio::time::timeout(Duration::from_secs(5), ready_rx)
            .await
            .expect("request must reach the server")
            .unwrap();
        clock.advance_to(2 * IDLE_NS);
        reply_tx.send(()).unwrap();
        let record = tokio::time::timeout(Duration::from_secs(5), dispatch)
            .await
            .expect("response must complete")
            .unwrap();
        assert!(record.error.is_none(), "{:?}", record.error);
        assert_eq!(record.status, Some(200));
        server.await.unwrap();
    });
}

// Upload re-arm is pinned with SimClock and a one-byte in-memory IO buffer by
// `response_read_idle_deadline_resets_on_backpressured_upload_io` in the client
// unit suite. A large TCP body cannot prove backpressure: kernel socket buffer
// capacity and scheduler cadence vary by host.

#[test]
fn h2_read_idle_head_limit_reports_elapsed_time_even_during_upload() {
    use aiperf_core::transport_http_wire::client::connection::LocalExec;
    use aiperf_core::transport_http_wire::models::HttpVersion;
    use http_body_util::{BodyExt, Full};
    use hyper::body::Incoming;
    use hyper::service::service_fn;
    use hyper::{Request, Response};
    use hyper_util::rt::TokioIo;

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/upload", listener.local_addr().unwrap());
        let clock = Rc::new(SimClock::new());
        let server_clock = clock.clone();
        let received = Rc::new(Cell::new(0));
        let server_received = received.clone();
        let server = tokio::task::spawn_local(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let service = service_fn(move |request: Request<Incoming>| {
                let clock = server_clock.clone();
                let received = server_received.clone();
                async move {
                    let mut body = request.into_body();
                    // Server-observed DATA is the sole driver of virtual time.
                    // The fixed head ceiling expires despite recent upload data.
                    for at in [IDLE_NS - 1, IDLE_NS] {
                        let frame = body.frame().await.unwrap().unwrap();
                        let data = frame.into_data().expect("upload DATA frame");
                        assert!(!data.is_empty());
                        received.set(received.get() + data.len());
                        clock.advance_to(at);
                        tokio::task::yield_now().await;
                    }
                    std::future::pending::<Result<Response<Full<Bytes>>, hyper::Error>>().await
                }
            });
            let _ = hyper::server::conn::http2::Builder::new(LocalExec)
                .serve_connection(TokioIo::new(stream), service)
                .await;
        });
        let transport = HttpTransport::new(
            clock.clone(),
            ClientConfig {
                http_version: HttpVersion::Http2PriorKnowledge,
                head_idle_timeout_ns: Some(IDLE_NS),
                read_idle_timeout_ns: Some(IDLE_NS),
                ..ClientConfig::default()
            },
        );
        let record = tokio::time::timeout(
            Duration::from_secs(10),
            transport.send_request_bytes(
                &RequestConfig::new(url),
                Bytes::from(vec![b'x'; 1024 * 1024]),
                true,
                |_| {},
            ),
        )
        .await
        .expect("server-driven head timeout must complete");
        let error = record.error.expect("HTTP/2 head ceiling must fire");
        assert_eq!(error.kind, ErrorKind::Timeout);
        assert!(received.get() > 0, "the upload must actually progress");
        assert!(
            error.message.contains("HTTP/2 response-head wait"),
            "{error:?}"
        );
        assert!(error.message.contains("includes upload"), "{error:?}");
        assert!(!error.message.contains("no bytes moved"), "{error:?}");
        assert_eq!(clock.now_ns(), IDLE_NS);
        server.abort();
        let _ = server.await;
    });
}

#[test]
fn total_timeout_precedes_a_longer_read_idle_bound() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/generate", listener.local_addr().unwrap());
        let request_read = Rc::new(Cell::new(false));
        let server =
            tokio::task::spawn_local(accept_and_read_request(listener, request_read.clone()));
        let message = silent_connection(url, Some(IDLE_NS / 2), request_read).await;
        assert_eq!(message, "TimeoutError()");
        assert!(!message.contains("read idle"));
        server.abort();
        let _ = server.await;
    });
}

#[test]
fn read_idle_failure_keeps_its_diagnostic_under_a_total_deadline() {
    // The transport renames only the outer total-deadline error. With the
    // default six-hour total deadline still configured, a read-idle failure
    // must not be reported as a six-hour timeout.
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!(
            "http://{}/v1/chat/completions",
            listener.local_addr().unwrap()
        );
        let request_read = Rc::new(Cell::new(false));
        let server =
            tokio::task::spawn_local(accept_and_read_request(listener, request_read.clone()));
        let total = Some(21_600_000_000_000);
        let message = silent_connection(url, total, request_read).await;
        server.abort();
        assert!(
            message.starts_with("response read idle timeout after 1 s "),
            "the read-idle diagnostic must name its own bound in seconds: {message}"
        );
        assert!(
            message.contains("--read-idle-timeout-seconds"),
            "the read-idle diagnostic must name its escape hatch: {message}"
        );
        assert!(
            !message.contains("request timeout after"),
            "the read-idle diagnostic must survive the total-deadline rename: {message}"
        );
    });
}
