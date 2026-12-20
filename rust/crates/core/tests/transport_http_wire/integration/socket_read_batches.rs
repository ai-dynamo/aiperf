// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Response chunk accounting against a raw chunked-encoding server.
//!
//! The oracle records one trace entry per `iter_any()` chunk — everything
//! aiohttp had buffered when the consumer drained — not one per HTTP chunk.
//! Pinned oracle probe: two 15-byte SSE events in two HTTP chunks written in
//! one server write export one trace chunk `(timestamp, 30)`.

use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::io;
use std::pin::Pin;
use std::rc::Rc;
use std::task::{Context, Poll, Waker};
use std::time::Duration;

use aiperf_core::clock::SimClock;
use aiperf_core::model::exchange::measure::RequestRecord;
use aiperf_core::model::exchange::measure::Response;
use aiperf_core::model::exchange::measure::TraceData;
use aiperf_core::transport_http_wire::client::connection::handshake_over_stream;
use aiperf_core::transport_http_wire::client::http_client::HttpClient;
use aiperf_core::transport_http_wire::client::socket_reads::MAX_BATCH_BYTES;
use aiperf_core::transport_http_wire::client::wire_headers::WireHeaders;
use aiperf_core::transport_http_wire::config::ClientConfig;
use aiperf_core::transport_http_wire::models::RequestConfig;
use aiperf_core::transport_http_wire::transport::http_transport::HttpTransport;
use bytes::Bytes;
use hyper_util::rt::TokioIo;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, ReadBuf};

const HEAD: &[u8] = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\
                      Transfer-Encoding: chunked\r\n\r\n";
const FIRST: &[u8] = b"f\r\ndata: hello-1\n\n\r\n";
const SECOND: &[u8] = b"f\r\ndata: hello-2\n\n\r\n";
const END: &[u8] = b"0\r\n\r\n";

/// Serve each scripted write only after every SSE frame from the previous
/// write reached the client. Acknowledgement, not a guessed socket delay,
/// establishes distinct reads.
fn exchange(writes: Vec<Vec<u8>>) -> aiperf_core::model::exchange::measure::RequestRecord {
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
        let (frame_tx, mut frame_rx) = tokio::sync::mpsc::unbounded_channel();
        let server = tokio::task::spawn_local(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut request = Vec::new();
            while !request.windows(4).any(|window| window == b"\r\n\r\n") {
                let mut chunk = [0_u8; 4096];
                let read = stream.read(&mut chunk).await.unwrap();
                assert!(read > 0);
                request.extend_from_slice(&chunk[..read]);
            }
            for write in writes {
                let frames = write.windows(5).filter(|part| *part == b"data:").count();
                stream.write_all(&write).await.unwrap();
                stream.flush().await.unwrap();
                for _ in 0..frames {
                    frame_rx
                        .recv()
                        .await
                        .expect("every written frame must reach the client");
                }
            }
        });
        let transport = HttpTransport::new(
            Rc::new(SimClock::new()),
            ClientConfig {
                collect_trace_chunks: true,
                ..ClientConfig::default()
            },
        );
        let record = tokio::time::timeout(
            Duration::from_secs(10),
            transport.send_request_bytes_with_first_token_filter(
                &RequestConfig::new(url),
                Bytes::from_static(b"{}"),
                true,
                |_, _| {
                    frame_tx.send(()).unwrap();
                    false
                },
            ),
        )
        .await
        .expect("the acknowledged socket script must complete");
        server.await.unwrap();
        assert_eq!(record.status, Some(200), "{:?}", record.error);
        record
    })
}

fn malformed_exchange(delayed: bool) -> aiperf_core::model::exchange::measure::RequestRecord {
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
        let server = tokio::task::spawn_local(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut request = Vec::new();
            while !request.windows(4).any(|part| part == b"\r\n\r\n") {
                let mut bytes = [0; 4096];
                let count = stream.read(&mut bytes).await.unwrap();
                assert!(count > 0);
                request.extend_from_slice(&bytes[..count]);
            }
            if delayed {
                stream.write_all(HEAD).await.unwrap();
                tokio::time::sleep(Duration::from_millis(50)).await;
                stream.write_all(b"XXX\r\n").await.unwrap();
            } else {
                stream
                    .write_all(&[HEAD, b"XXX\r\n"].concat())
                    .await
                    .unwrap();
            }
            // Keep the producer alive beyond the consumer's deadline.
            tokio::time::sleep(Duration::from_secs(5)).await;
        });
        let transport = HttpTransport::new(
            aiperf_core::clock::RealClock::new(),
            ClientConfig {
                total_timeout_ns: Some(500_000_000),
                ..ClientConfig::default()
            },
        );
        let record = transport
            .send_request_bytes(
                &RequestConfig::new(url),
                Bytes::from_static(b"{}"),
                true,
                |_| {},
            )
            .await;
        server.abort();
        record
    })
}

#[test]
fn malformed_chunk_in_head_read_is_response_error() {
    let record = malformed_exchange(false);
    let error = record.error.unwrap();
    assert_eq!(
        error
            .report_type_override
            .as_ref()
            .map(|value| value.as_str()),
        Some("ClientResponseError"),
        "{error:?}"
    );
    // Oracle (`malformed_same_read`): the exported message names llhttp's reason,
    // the offending line, and a caret; the request-info/history/status Python
    // objects are not reproduced. The chain head is the exported type and the
    // tail stays the native hyper inner error.
    assert_eq!(
        error.message,
        "ClientResponseError(message=\"Invalid character in chunk size:\\n\\n  b'XXX'\\n    ^\")",
        "{error:?}"
    );
    assert_eq!(
        error.cause_chain.as_deref(),
        Some(&["ClientResponseError".to_owned(), "hyper::Error".to_owned()][..]),
        "{error:?}"
    );
    assert!(error.cause.is_some(), "{error:?}");
}

#[test]
fn malformed_chunk_in_later_read_waits_for_total_deadline() {
    let record = malformed_exchange(true);
    let error = record.error.unwrap();
    assert_eq!(
        error.kind,
        aiperf_core::model::exchange::measure::ErrorKind::Timeout,
        "{error:?}"
    );
    // The deadline interrupts an active wait and retains the cancellation
    // projection, matching ErrorDetails::timeout's accepted contract.
    assert_eq!(error.message, "TimeoutError()", "{error:?}");
    assert_eq!(
        error.cause_chain.as_deref(),
        Some(&["TimeoutError".to_owned(), "CancelledError".to_owned()][..])
    );
    assert_eq!(error.cause.as_deref(), Some("CancelledError()"));
}

#[test]
fn invalid_tls_record_without_deadline_returns_payload_error() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let rcgen::CertifiedKey { cert, key_pair } =
            rcgen::generate_simple_self_signed(vec!["localhost".to_owned()]).unwrap();
        let server_config = rustls::ServerConfig::builder_with_provider(std::sync::Arc::new(
            rustls::crypto::aws_lc_rs::default_provider(),
        ))
        .with_safe_default_protocol_versions()
        .unwrap()
        .with_no_client_auth()
        .with_single_cert(
            vec![cert.der().clone()],
            rustls::pki_types::PrivatePkcs8KeyDer::from(key_pair.serialize_der()).into(),
        )
        .unwrap();
        let acceptor = tokio_rustls::TlsAcceptor::from(std::sync::Arc::new(server_config));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("https://{}/", listener.local_addr().unwrap());
        let frame_seen = Rc::new(tokio::sync::Notify::new());
        let server_frame_seen = frame_seen.clone();
        let server = tokio::task::spawn_local(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let mut stream = acceptor.accept(stream).await.unwrap();
            let mut request = Vec::new();
            while !request.windows(4).any(|part| part == b"\r\n\r\n") {
                let mut bytes = [0; 4096];
                let count = stream.read(&mut bytes).await.unwrap();
                assert!(count > 0);
                request.extend_from_slice(&bytes[..count]);
            }
            stream.write_all(&[HEAD, FIRST].concat()).await.unwrap();
            stream.flush().await.unwrap();
            // Let the response head reach Hyper before injecting an invalid TLS
            // content type on the underlying TCP stream. Rustls surfaces this as
            // InvalidData, not an HTTP chunk error; arrival remains Unknown.
            server_frame_seen.notified().await;
            stream
                .get_mut()
                .0
                .write_all(b"\xff\x03\x03\x00\x01\x00")
                .await
                .unwrap();
            stream.get_mut().0.flush().await.unwrap();
            futures::future::pending::<()>().await;
        });
        let transport = HttpTransport::new(
            Rc::new(SimClock::new()),
            ClientConfig {
                ssl_verify: false,
                total_timeout_ns: None,
                request_timeout_ns: None,
                read_idle_timeout_ns: None,
                ..ClientConfig::default()
            },
        );
        // This wall-clock timeout is only a test watchdog. No transport clock
        // advances or deadlines can rescue an incorrectly pending body.
        let result = tokio::time::timeout(
            Duration::from_secs(5),
            transport.send_request_bytes(
                &RequestConfig::new(url),
                Bytes::from_static(b"{}"),
                true,
                |_| frame_seen.notify_one(),
            ),
        )
        .await;
        server.abort();
        let record = result.expect("TLS record failure must not stay pending");
        assert_eq!(record.status, Some(200), "{:?}", record.error);
        let error = record.error.expect("invalid TLS record must fail");
        assert_eq!(
            error.kind,
            aiperf_core::model::exchange::measure::ErrorKind::Other,
            "{error:?}"
        );
        assert_eq!(
            error
                .report_type_override
                .as_ref()
                .map(|value| value.as_str()),
            Some("ClientPayloadError"),
            "{error:?}"
        );
    });
}

fn sse_payloads(record: &aiperf_core::model::exchange::measure::RequestRecord) -> Vec<String> {
    record
        .responses
        .iter()
        .filter_map(|response| match response {
            Response::Sse(message) => Some(format!("{message:?}")),
            _ => None,
        })
        .collect()
}

#[test]
fn two_http_chunks_in_one_write_are_one_trace_chunk() {
    let record = exchange(vec![[HEAD, FIRST, SECOND].concat(), END.to_vec()]);
    let trace = record.trace.as_ref().unwrap();
    assert_eq!(trace.response_chunks_count, 1, "{trace:?}");
    assert_eq!(trace.response_bytes_total, 30);
    assert_eq!(trace.response_chunks.len(), 1);
    assert_eq!(trace.response_chunks[0].1, 30);
    assert_eq!(sse_payloads(&record).len(), 2, "{:?}", record.responses);
}

#[test]
fn http_chunks_in_separate_reads_are_separate_trace_chunks() {
    let record = exchange(vec![[HEAD, FIRST].concat(), SECOND.to_vec(), END.to_vec()]);
    let trace = record.trace.as_ref().unwrap();
    assert_eq!(trace.response_chunks_count, 2, "{trace:?}");
    assert_eq!(
        trace
            .response_chunks
            .iter()
            .map(|(_, bytes)| *bytes)
            .collect::<Vec<_>>(),
        [15, 15]
    );
    assert_eq!(sse_payloads(&record).len(), 2, "{:?}", record.responses);
}

struct ReadyRead {
    bytes: Vec<u8>,
    at_ns: i64,
    ends_body: bool,
}

#[derive(Default)]
struct ReadProgress {
    request_written: Cell<bool>,
    request_waiter: RefCell<Option<Waker>>,
    completed_reads: Cell<usize>,
    body_ended: Cell<bool>,
}

/// Each script entry is a distinct successful IO read. No socket Pending
/// occurs between response entries, although Hyper's body channel can park.
struct ReadyReadIo {
    reads: VecDeque<ReadyRead>,
    progress: Rc<ReadProgress>,
    clock: Rc<SimClock>,
}

impl AsyncRead for ReadyReadIo {
    fn poll_read(
        self: Pin<&mut Self>,
        context: &mut Context<'_>,
        output: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        let this = self.get_mut();
        if !this.progress.request_written.get() {
            *this.progress.request_waiter.borrow_mut() = Some(context.waker().clone());
            return Poll::Pending;
        }
        let Some(read) = this.reads.pop_front() else {
            // The HTTP message ends at its zero chunk, not at socket EOF.
            return Poll::Pending;
        };
        assert!(
            output.remaining() >= read.bytes.len(),
            "each small scripted buffer must be one physical read"
        );
        this.clock.advance_to(read.at_ns);
        output.put_slice(&read.bytes);
        this.progress
            .completed_reads
            .set(this.progress.completed_reads.get() + 1);
        if read.ends_body {
            this.progress.body_ended.set(true);
        }
        Poll::Ready(Ok(()))
    }
}

impl AsyncWrite for ReadyReadIo {
    fn poll_write(
        self: Pin<&mut Self>,
        _context: &mut Context<'_>,
        bytes: &[u8],
    ) -> Poll<io::Result<usize>> {
        self.progress.request_written.set(true);
        if let Some(waiter) = self.progress.request_waiter.borrow_mut().take() {
            waiter.wake();
        }
        Poll::Ready(Ok(bytes.len()))
    }

    fn poll_flush(self: Pin<&mut Self>, _context: &mut Context<'_>) -> Poll<io::Result<()>> {
        Poll::Ready(Ok(()))
    }

    fn poll_shutdown(self: Pin<&mut Self>, _context: &mut Context<'_>) -> Poll<io::Result<()>> {
        Poll::Ready(Ok(()))
    }
}

struct FirstDelivery {
    ttft_ns: i64,
    completed_reads: usize,
    body_ended: bool,
}

fn ready_read_exchange(reads: Vec<ReadyRead>) -> (RequestRecord, FirstDelivery) {
    let clock = Rc::new(SimClock::new());
    let body_clock = clock.clone();
    aiperf_core::clock::drive_sim_body(clock, async move {
        let progress = Rc::new(ReadProgress::default());
        let io = ReadyReadIo {
            reads: reads.into(),
            progress: progress.clone(),
            clock: body_clock.clone(),
        };
        let mut sender = handshake_over_stream(TokioIo::new(io), false)
            .await
            .unwrap();
        let client = HttpClient::new(
            body_clock.clone(),
            ClientConfig {
                collect_trace_chunks: true,
                request_timeout_ns: None,
                read_idle_timeout_ns: None,
                ..ClientConfig::default()
            },
        );
        let mut trace = TraceData {
            request_send_start_ns: Some(body_clock.now_ns()),
            ..TraceData::default()
        };
        let mut record = RequestRecord::started(body_clock.now_ns());
        let mut first = None;
        client
            .dispatch(
                &mut sender,
                &url::Url::parse("http://scripted.invalid/v1/chat/completions").unwrap(),
                &WireHeaders::default(),
                Bytes::from_static(b"{}"),
                true,
                &mut trace,
                &mut record,
                &mut |ttft_ns| {
                    assert!(first.is_none(), "first-token callback fires once");
                    first = Some(FirstDelivery {
                        ttft_ns,
                        completed_reads: progress.completed_reads.get(),
                        body_ended: progress.body_ended.get(),
                    });
                },
                2,
            )
            .await
            .unwrap();
        record.end_ns = Some(body_clock.now_ns());
        record.trace = Some(trace);
        (record, first.expect("the real SSE reader delivers content"))
    })
}

#[test]
fn continuously_ready_reads_deliver_small_sse_before_body_end() {
    let payloads = (0..8)
        .map(|index| format!("data: item-{index}\n\n").into_bytes())
        .collect::<Vec<_>>();
    let payload_bytes = payloads.iter().map(Vec::len).sum::<usize>();
    assert!(payload_bytes < MAX_BATCH_BYTES);
    let mut reads = vec![ReadyRead {
        bytes: HEAD.to_vec(),
        at_ns: 10,
        ends_body: false,
    }];
    for (index, payload) in payloads.iter().enumerate() {
        let mut wire = format!("{:x}\r\n", payload.len()).into_bytes();
        wire.extend_from_slice(payload);
        wire.extend_from_slice(b"\r\n");
        reads.push(ReadyRead {
            bytes: wire,
            at_ns: 20 + index as i64 * 10,
            ends_body: false,
        });
    }
    reads.push(ReadyRead {
        bytes: END.to_vec(),
        at_ns: 100,
        ends_body: true,
    });
    let (record, first) = ready_read_exchange(reads);
    assert_eq!(record.status, Some(200));
    assert!(
        !first.body_ended,
        "available SSE content must be delivered before the HTTP zero chunk"
    );
    assert!(
        first.completed_reads < 10,
        "first delivery must not consume every later ready read"
    );
    assert!(
        first.ttft_ns < 100,
        "TTFT must not be postponed to body completion"
    );
    let trace = record.trace.as_ref().unwrap();
    assert_eq!(trace.response_bytes_total, payload_bytes as u64);
    assert_eq!(record.responses.len(), payloads.len());
    for (response, expected) in record.responses.iter().zip(&payloads) {
        let Response::Sse(message) = response else {
            panic!("expected SSE response")
        };
        let expected = std::str::from_utf8(expected).unwrap().trim_end();
        assert_eq!(
            message.data().unwrap(),
            expected.strip_prefix("data: ").unwrap()
        );
    }
}

#[test]
fn one_physical_read_keeps_multiple_http_frames_in_one_timing_group() {
    let (record, first) = ready_read_exchange(vec![
        ReadyRead {
            bytes: [HEAD, FIRST, SECOND].concat(),
            at_ns: 10,
            ends_body: false,
        },
        ReadyRead {
            bytes: END.to_vec(),
            at_ns: 20,
            ends_body: true,
        },
    ]);
    let trace = record.trace.as_ref().unwrap();
    assert_eq!(
        trace.response_chunks_count, 1,
        "a Hyper channel Pending must not split one read"
    );
    assert_eq!(trace.response_bytes_total, 30);
    assert_eq!(trace.receiving(), Some(0));
    assert_eq!(record.responses.len(), 2);
    assert_eq!(record.responses[0].perf_ns(), record.responses[1].perf_ns());
    assert_eq!(
        first.ttft_ns,
        record.responses[0].perf_ns() - record.start_ns
    );
}
