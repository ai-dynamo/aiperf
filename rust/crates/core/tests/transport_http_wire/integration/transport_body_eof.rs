// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Exact client HTTP response-body EOF capture.
//!
//! Finite replay anchors dependency delays to captured transport events, not to
//! credit bookkeeping. The discriminating case is a successful SSE body whose
//! last raw event (`[DONE]`) precedes the actual end of the response body: a
//! last-event timestamp must not be able to masquerade as body EOF. These
//! tests drive a real loopback HTTP/1.1 exchange and assert the boundary the
//! transport records.

use std::rc::Rc;
use std::time::Duration;

use aiperf_core::clock::SimClock;
use aiperf_core::model::exchange::measure::{RequestRecord, Response};
use aiperf_core::transport_http_wire::config::ClientConfig;
use aiperf_core::transport_http_wire::models::RequestConfig;
use aiperf_core::transport_http_wire::transport::http_transport::HttpTransport;
use bytes::Bytes;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

const HEAD_OK: &[u8] = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\
                         Transfer-Encoding: chunked\r\n\r\n";
const HEAD_500: &[u8] = b"HTTP/1.1 500 Internal Server Error\r\n\
                          Content-Type: text/event-stream\r\n\
                          Transfer-Encoding: chunked\r\n\r\n";

/// The idle tail the `[DONE]` frame precedes body EOF by, so the wire has a
/// virtual gap between the acknowledged last raw event and the terminating
/// chunk. No host scheduling latency consumes this exact interval.
const EOF_TAIL: Duration = Duration::from_millis(100);

/// One scripted server write, or an idle gap before the next one.
enum Step {
    Write(Vec<u8>),
    AdvanceAfterFrame(Duration),
}

fn chunk(body: &[u8]) -> Vec<u8> {
    let mut out = format!("{:x}\r\n", body.len()).into_bytes();
    out.extend_from_slice(body);
    out.extend_from_slice(b"\r\n");
    out
}

/// Serve one chunked response as the given sequence, pausing between steps.
fn exchange(steps: Vec<Step>) -> RequestRecord {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async move {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!(
            "http://{}/v1/chat/completions",
            listener.local_addr().unwrap()
        );
        let clock = Rc::new(SimClock::new());
        let server_clock = clock.clone();
        let (frame_tx, mut frame_rx) = tokio::sync::mpsc::unbounded_channel();
        let server = tokio::task::spawn_local(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut request = Vec::new();
            while !request.windows(4).any(|part| part == b"\r\n\r\n") {
                let mut bytes = [0; 4096];
                let count = stream.read(&mut bytes).await.unwrap();
                assert!(count > 0, "client closed before sending headers");
                request.extend_from_slice(&bytes[..count]);
            }
            for step in steps {
                match step {
                    Step::Write(bytes) => stream.write_all(&bytes).await.unwrap(),
                    Step::AdvanceAfterFrame(duration) => {
                        frame_rx
                            .recv()
                            .await
                            .expect("the preceding SSE frame must reach the client");
                        server_clock.advance_to(server_clock.now_ns() + duration.as_nanos() as i64);
                    }
                }
            }
            stream.flush().await.unwrap();
        });
        let transport = HttpTransport::new(clock, ClientConfig::default());
        let record = tokio::time::timeout(
            Duration::from_secs(10),
            transport.send_request_bytes_with_first_token_filter(
                &RequestConfig::new(url),
                Bytes::from_static(br#"{"stream":true}"#),
                true,
                |_, _| {
                    frame_tx.send(()).unwrap();
                    false
                },
            ),
        )
        .await
        .expect("the acknowledged socket script must complete");
        server.abort();
        record
    })
}

/// A successful SSE response: content, `[DONE]`, a deliberate idle tail, then
/// body EOF. The exact EOF is captured strictly after the last raw event.
#[test]
fn successful_sse_body_eof_is_captured_after_the_last_raw_event() {
    let record = exchange(vec![
        Step::Write(HEAD_OK.to_vec()),
        Step::Write(chunk(
            b"data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n",
        )),
        Step::AdvanceAfterFrame(Duration::from_millis(30)),
        Step::Write(chunk(b"data: [DONE]\n\n")),
        Step::AdvanceAfterFrame(EOF_TAIL),
        // Terminating chunk: body EOF follows here, not at `[DONE]`.
        Step::Write(b"0\r\n\r\n".to_vec()),
    ]);

    assert!(!record.has_error(), "unexpected error: {:?}", record.error);
    let trace = record.trace.as_ref().expect("trace retained");
    let eof_ns = trace
        .response_body_eof_ns
        .expect("successful drained response captures exact body EOF");
    let last_raw_ns = record
        .responses
        .iter()
        .filter_map(|response| match response {
            Response::Sse(message) => Some(message.perf_ns),
            _ => None,
        })
        .max()
        .expect("SSE frames retained");
    assert_eq!(last_raw_ns, 30_000_000);
    assert_eq!(eof_ns, 130_000_000);
    // A last-event alias would copy the final SSE frame's timestamp and make
    // these equal. The strict inequality is the alias discriminator; the
    // acknowledged post-`[DONE]` tail makes the exact separation deterministic.
    assert!(
        eof_ns > last_raw_ns,
        "EOF must be captured after the body end, not aliased to the last \
         raw event: last={last_raw_ns} eof={eof_ns}"
    );
    // The transport terminal is stamped after dispatch returns, so it bounds
    // the exact EOF without replacing it.
    let end_ns = record.end_ns.expect("terminal stamped");
    assert_eq!(end_ns, eof_ns);
}

/// A failed exchange never claims body EOF: the field stays absent so a
/// consumer cannot mistake a truncated error body for a drained success.
#[test]
fn failed_exchange_does_not_claim_body_eof() {
    let record = exchange(vec![
        Step::Write(HEAD_500.to_vec()),
        Step::Write(chunk(b"data: {\"error\":\"boom\"}\n\n")),
        Step::Write(b"0\r\n\r\n".to_vec()),
    ]);

    assert!(record.has_error(), "500 must surface as an error");
    assert_eq!(
        record
            .trace
            .as_ref()
            .and_then(|trace| trace.response_body_eof_ns),
        None,
        "a non-2xx body is not a successful EOF"
    );
}
