// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The response head is the one read the other two deadlines miss.
//!
//! `connect_timeout_ns` wraps DNS/TCP/TLS/handshake and returns as soon as the
//! HTTP handshake completes; `read_idle_timeout_ns` wraps the *body* stream,
//! which is not reached until a head has arrived. A server that accepts the
//! connection and never answers therefore sits between them, bounded only by
//! `total_timeout_ns`. `response_head_timeout_ns` closes that gap, and it is the
//! native counterpart of aiohttp's `sock_read`, which is armed on the connection
//! protocol and so covers the head as well as every body chunk.

use std::cell::Cell;
use std::rc::Rc;
use std::time::Duration;

use aiperf_core::clock::SimClock;
use aiperf_core::model::exchange::measure::ErrorKind;
use aiperf_core::transport_http_wire::client::pool::{ConnectionManager, ConnectionPool};
use aiperf_core::transport_http_wire::config::ClientConfig;
use aiperf_core::transport_http_wire::models::RequestConfig;
use aiperf_core::transport_http_wire::transport::http_transport::HttpTransport;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

const HEAD_TIMEOUT_NS: i64 = 300_000_000;

/// Outer guard. Without the head deadline the read never returns, so the failure
/// has to be made observable from outside the transport: a hang is not an
/// assertion failure. It runs on the host clock because it must fire even when
/// virtual time is deliberately not advanced; it never bounds the head budget.
const GUARD: Duration = Duration::from_secs(10);

#[test]
fn a_server_that_never_sends_a_head_fails_at_the_response_head_deadline() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        // Accept, consume the request, then hold the socket open without ever
        // writing a response byte — the shape a hung forward proxy or a
        // half-open load balancer produces.
        let (read_tx, read_rx) = tokio::sync::oneshot::channel();
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut request = [0_u8; 4096];
            let _ = tokio::io::AsyncReadExt::read(&mut stream, &mut request).await;
            read_tx.send(()).unwrap();
            std::future::pending::<()>().await;
            drop(stream);
        });

        let clock = Rc::new(SimClock::new());
        let transport = HttpTransport::new(
            clock.clone(),
            ClientConfig {
                // The only deadline in play. `total_timeout_ns` is explicitly
                // open, so a pass here cannot come from the total wrap, and
                // `connect_timeout_ns` is unset because the TCP connect
                // succeeds immediately — which is exactly the point.
                response_head_timeout_ns: Some(HEAD_TIMEOUT_NS),
                total_timeout_ns: None,
                ..ClientConfig::default()
            },
        );
        let cfg = RequestConfig::new(format!("http://{address}/dataset.jsonl"));
        let dispatch = tokio::task::spawn_local(async move { transport.get(&cfg).await });
        tokio::time::timeout(GUARD, read_rx).await.unwrap().unwrap();
        tokio::time::timeout(GUARD, async {
            while clock.next_event_time() != Some(HEAD_TIMEOUT_NS) {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("the request must arm its deadline before virtual time advances");
        clock.advance_to(HEAD_TIMEOUT_NS - 1);
        tokio::task::yield_now().await;
        assert!(
            !dispatch.is_finished(),
            "deadline fired one nanosecond early"
        );
        clock.advance_to(HEAD_TIMEOUT_NS);
        let record = tokio::time::timeout(GUARD, dispatch)
            .await
            .expect("the response-head deadline must fire; without it this read never returns")
            .unwrap();
        assert_eq!(record.end_ns, Some(HEAD_TIMEOUT_NS));
        server.abort();

        let error = record.error.as_ref().expect("a stalled head must error");
        assert_eq!(error.kind, ErrorKind::Timeout, "{error:?}");
        assert_eq!(
            error.message,
            format!("response head timeout after {HEAD_TIMEOUT_NS}ns")
        );
    });
}

#[test]
fn the_request_budget_is_not_reported_as_the_six_hour_total() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let (read_tx, read_rx) = tokio::sync::oneshot::channel();
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut request = [0_u8; 4096];
            let _ = stream.read(&mut request).await.unwrap();
            read_tx.send(()).unwrap();
            std::future::pending::<()>().await;
            drop(stream);
        });
        let clock = Rc::new(SimClock::new());
        let transport = HttpTransport::new(
            clock.clone(),
            ClientConfig {
                request_timeout_ns: Some(HEAD_TIMEOUT_NS),
                ..ClientConfig::default()
            },
        );
        let cfg = RequestConfig::new(format!("http://{address}/dataset.jsonl"));
        let dispatch = tokio::task::spawn_local(async move { transport.get(&cfg).await });
        tokio::time::timeout(GUARD, read_rx).await.unwrap().unwrap();
        tokio::time::timeout(GUARD, async {
            while clock.next_event_time() != Some(HEAD_TIMEOUT_NS) {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("the request must arm its deadline before virtual time advances");
        clock.advance_to(HEAD_TIMEOUT_NS - 1);
        tokio::task::yield_now().await;
        assert!(
            !dispatch.is_finished(),
            "deadline fired one nanosecond early"
        );
        clock.advance_to(HEAD_TIMEOUT_NS);
        let record = tokio::time::timeout(GUARD, dispatch)
            .await
            .expect("the short request budget must end the stalled head")
            .unwrap();
        assert_eq!(record.end_ns, Some(HEAD_TIMEOUT_NS));
        server.abort();
        let error = record.error.expect("the stalled request must error");
        assert_eq!(error.kind, ErrorKind::Timeout);
        assert_eq!(
            error.message,
            format!("request timeout after {HEAD_TIMEOUT_NS}ns")
        );
    });
}

/// The head deadline must be armed once a lease is acquired, and must not be
/// spent waiting for one.
///
/// `response_head_timeout_ns` is armed inside `dispatch_inner`, which runs only
/// after `ConnectionPool::acquire` has returned a lease
/// (`http_transport.rs`). Arming it earlier — around the acquisition —
/// would charge connection-pool queueing to the head budget and abort requests
/// that never got a socket: a saturated pool would look like a dead server.
///
/// The fixture drives the injected [`SimClock`] explicitly, so the head budget
/// is spent only on virtual time the test advances — never on host scheduling.
/// The first request's head is written immediately but its body is withheld
/// until the test releases it, so it holds the pool's single lease while the
/// second request queues. The test advances virtual time past
/// `QUEUED_HEAD_TIMEOUT_NS` before releasing the lease, so a pre-acquisition
/// arming would fire; the second request must still succeed because its deadline
/// starts after the lease is handed over. The third request acquires the lease
/// and its head is never written, so it must fail at the head deadline: without
/// the arming that read never returns and the guard fails the test.
#[test]
fn the_response_head_deadline_is_armed_after_connection_acquisition() {
    /// The queued request's head budget. Deliberately larger than the loopback
    /// head round trip so a pass cannot come from a slow socket, and smaller
    /// than `QUEUE_WAIT_NS` so a pre-acquisition arming would fire.
    const QUEUED_HEAD_TIMEOUT_NS: i64 = 500_000_000;
    /// Virtual time the fixture advances while the second request is queued.
    const QUEUE_WAIT_NS: i64 = 1_500_000_000;
    /// Bounds each acquisition trial; larger than `QUEUE_WAIT_NS` so the queued
    /// request's own acquisition budget cannot fire first.
    const CONNECT_BUDGET_NS: i64 = 5_000_000_000;

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let clock: Rc<SimClock> = Rc::new(SimClock::new());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let connections = Rc::new(Cell::new(0_usize));
        let served = Rc::new(Cell::new(0_usize));
        let first_head_written = Rc::new(tokio::sync::Notify::new());
        let release_holder = Rc::new(tokio::sync::Notify::new());
        let stalled_head_read = Rc::new(tokio::sync::Notify::new());
        let server = tokio::task::spawn_local({
            let connections = connections.clone();
            let served = served.clone();
            let first_head_written = first_head_written.clone();
            let release_holder = release_holder.clone();
            let stalled_head_read = stalled_head_read.clone();
            async move {
                while let Ok((mut stream, _)) = listener.accept().await {
                    connections.set(connections.get() + 1);
                    let served = served.clone();
                    let first_head_written = first_head_written.clone();
                    let release_holder = release_holder.clone();
                    let stalled_head_read = stalled_head_read.clone();
                    tokio::task::spawn_local(async move {
                        let mut buffer = [0_u8; 2048];
                        loop {
                            // Consume one request head. A closed or failed
                            // socket ends this connection's task.
                            let mut head = Vec::new();
                            loop {
                                match stream.read(&mut buffer).await {
                                    Ok(0) | Err(_) => return,
                                    Ok(read) => {
                                        head.extend_from_slice(&buffer[..read]);
                                        if head.windows(4).any(|window| window == b"\r\n\r\n") {
                                            break;
                                        }
                                    }
                                }
                            }
                            let ordinal = served.get();
                            served.set(ordinal + 1);
                            // The third request's head is never written: only
                            // the response-head deadline can end that read.
                            if ordinal >= 2 {
                                stalled_head_read.notify_one();
                                std::future::pending::<()>().await;
                            }
                            // Every other head is written immediately. The
                            // first response's body is withheld until the test
                            // releases it, which is what keeps the lease out of
                            // the pool.
                            if stream
                                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n")
                                .await
                                .is_err()
                            {
                                return;
                            }
                            if ordinal == 0 {
                                first_head_written.notify_one();
                                release_holder.notified().await;
                            }
                            if stream.write_all(b"ok").await.is_err() {
                                return;
                            }
                        }
                    });
                }
            }
        });

        // The holder never arms a head deadline: it exists only to keep the
        // pool's single lease out of circulation.
        let pool: Rc<dyn ConnectionManager> = Rc::new(ConnectionPool::new());
        let holder_transport = Rc::new(HttpTransport::with_connection_manager(
            clock.clone(),
            ClientConfig {
                max_connections_per_origin: 1,
                response_head_timeout_ns: None,
                connect_timeout_ns: Some(CONNECT_BUDGET_NS),
                total_timeout_ns: None,
                ..ClientConfig::default()
            },
            pool.clone(),
        ));
        // The requests under test arm the head deadline.
        let transport = Rc::new(HttpTransport::with_connection_manager(
            clock.clone(),
            ClientConfig {
                // One lease, so the second request has to queue for it.
                max_connections_per_origin: 1,
                response_head_timeout_ns: Some(QUEUED_HEAD_TIMEOUT_NS),
                connect_timeout_ns: Some(CONNECT_BUDGET_NS),
                // A distinct, longer total proves the head label survives
                // transport error handling rather than becoming the total.
                total_timeout_ns: Some(20_000_000_000),
                ..ClientConfig::default()
            },
            pool,
        ));
        let cfg = RequestConfig::new(format!("http://{address}/dataset.jsonl"));

        let holder = {
            let transport = holder_transport.clone();
            let cfg = cfg.clone();
            tokio::task::spawn_local(async move { transport.get(&cfg).await })
        };
        // Only start the queued request once the lease is provably taken. Guard
        // the wait: a holder that fails before writing its head would otherwise
        // park here forever instead of failing the test.
        tokio::time::timeout(GUARD, first_head_written.notified())
            .await
            .expect("the fixture must write the first head; a failed holder would otherwise hang here");
        let queued = {
            let transport = transport.clone();
            let cfg = cfg.clone();
            tokio::task::spawn_local(async move { transport.get(&cfg).await })
        };
        // Let the queued request park on the pool wait. Its acquisition budget
        // is a `SimClock` sleeper, so a parked sleeper means the acquire future
        // has already reached the wait.
        tokio::time::timeout(GUARD, async {
            while !clock.has_sleepers() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("the queued request must reach the pool wait");

        // Advance virtual time past the queued request's head budget while it is
        // still queued. Arming the deadline around the acquisition would fire
        // here; arming it after the lease must not.
        clock.advance_to(QUEUE_WAIT_NS);

        // Release the lease; the queued request acquires and its head arrives
        // immediately, so its head deadline never fires.
        release_holder.notify_one();
        let holder = tokio::time::timeout(GUARD, holder)
            .await
            .expect("the lease holder must finish")
            .unwrap();
        let queued = tokio::time::timeout(GUARD, queued)
            .await
            .expect("the queued request must finish")
            .unwrap();

        assert!(!holder.has_error(), "lease holder failed: {:?}", holder.error);
        assert_eq!(holder.status, Some(200));
        assert!(
            !queued.has_error(),
            "a request that queued longer than the head budget must not fail on it: {:?}",
            queued.error
        );
        assert_eq!(queued.status, Some(200));
        assert_eq!(
            connections.get(),
            1,
            "the queued request must reuse the holder's socket, not open a second"
        );

        // Non-vacuity: the queued request really did wait for the lease for
        // longer than its own head budget, so a pass cannot come from it having
        // acquired a connection immediately.
        let trace = queued.trace.as_ref().expect("the queued request has a trace");
        let wait_start_ns = trace
            .connection_pool_wait_start_ns
            .expect("the queued request must record a pool wait");
        let wait_end_ns = trace
            .connection_pool_wait_end_ns
            .expect("the queued request must record the end of its pool wait");
        assert!(
            wait_end_ns - wait_start_ns >= QUEUED_HEAD_TIMEOUT_NS,
            "the queued request must outwait the head budget; it waited {}ns of {QUEUED_HEAD_TIMEOUT_NS}ns",
            wait_end_ns - wait_start_ns
        );

        // The deadline is armed: a request that acquires the lease and then
        // stalls its head must fail at `QUEUED_HEAD_TIMEOUT_NS`. Without the
        // arming this read never returns and the guard fails the test.
        let stalled = {
            let transport = transport.clone();
            let cfg = cfg.clone();
            tokio::task::spawn_local(async move { transport.get(&cfg).await })
        };
        // The server reads this head only after the request was dispatched, so
        // the head deadline is armed by the time the read is observed.
        tokio::time::timeout(GUARD, stalled_head_read.notified())
            .await
            .expect("the stalled request must reach the server");
        clock.advance_to(QUEUE_WAIT_NS + QUEUED_HEAD_TIMEOUT_NS + 1);
        let stalled = tokio::time::timeout(GUARD, stalled)
            .await
            .expect("the response-head deadline must be armed after acquisition; without it this read never returns")
            .unwrap();
        server.abort();

        let error = stalled
            .error
            .as_ref()
            .expect("a stalled head after acquisition must error");
        assert_eq!(error.kind, ErrorKind::Timeout, "{error:?}");
        assert_eq!(
            error.message,
            format!("response head timeout after {QUEUED_HEAD_TIMEOUT_NS}ns")
        );
        assert_eq!(
            connections.get(),
            1,
            "the stalled request must reuse the pooled socket, not open a second"
        );
    });
}
