// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Exact HTTP/1 request framing and write-call baseline over a recording IO.

use std::cell::{Cell, RefCell};
use std::io::{self, IoSlice};
use std::pin::Pin;
use std::rc::Rc;
use std::task::{Context, Poll, Waker};

use aiperf_core::clock::sim_clock::SimClock;
use aiperf_core::model::exchange::transport::body_views::BodyChunks;
use aiperf_core::model::exchange::transport::body_views::PinnedBody;
use aiperf_core::model::exchange::transport::body_views::WireBody;
use aiperf_core::transport_http_wire::client::connection::{Sender, TimedBody};
use aiperf_core::transport_http_wire::client::socket_reads::SocketReads;
use bytes::Bytes;
use http_body_util::BodyExt;
use hyper_util::rt::TokioIo;
use std::sync::Arc;
use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WriteOperation {
    Scalar,
    Vectored,
}

#[derive(Clone, Copy, Debug)]
enum WriteStep {
    Accept(usize),
    Pending,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WriteOutcome {
    Written(usize),
    Pending,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct WriteAttempt {
    operation: WriteOperation,
    outcome: WriteOutcome,
}

#[derive(Default)]
struct Capture {
    bytes: Vec<u8>,
    writes: Vec<(usize, usize)>,
    trials: Vec<WriteAttempt>,
    reader: Option<Waker>,
}

struct RecordingIo {
    capture: Rc<RefCell<Capture>>,
    expected_len: usize,
    write_budget: usize,
    write_script: Option<Vec<WriteStep>>,
    response_offset: usize,
}

impl AsyncWrite for RecordingIo {
    fn poll_write(
        self: Pin<&mut Self>,
        context: &mut Context<'_>,
        bytes: &[u8],
    ) -> Poll<io::Result<usize>> {
        self.record(context, WriteOperation::Scalar, &[IoSlice::new(bytes)])
    }

    fn is_write_vectored(&self) -> bool {
        true
    }

    fn poll_write_vectored(
        self: Pin<&mut Self>,
        context: &mut Context<'_>,
        slices: &[IoSlice<'_>],
    ) -> Poll<io::Result<usize>> {
        self.record(context, WriteOperation::Vectored, slices)
    }

    fn poll_flush(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<io::Result<()>> {
        Poll::Ready(Ok(()))
    }

    fn poll_shutdown(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<io::Result<()>> {
        Poll::Ready(Ok(()))
    }
}

impl RecordingIo {
    fn record(
        &self,
        context: &mut Context<'_>,
        operation: WriteOperation,
        slices: &[IoSlice<'_>],
    ) -> Poll<io::Result<usize>> {
        let mut capture = self.capture.borrow_mut();
        // Advance on every trial, including Pending. Both bodies see the same
        // cyclic capacity/wakeup schedule, independent of kernel scheduling.
        let step = self
            .write_script
            .as_ref()
            .map_or(WriteStep::Accept(self.write_budget), |script| {
                script[capture.trials.len() % script.len()]
            });
        let mut remaining = match step {
            WriteStep::Accept(budget) => {
                assert!(budget > 0, "scripted writes must make positive progress");
                budget
            }
            WriteStep::Pending => {
                capture.trials.push(WriteAttempt {
                    operation,
                    outcome: WriteOutcome::Pending,
                });
                context.waker().wake_by_ref();
                return Poll::Pending;
            }
        };
        let mut count = 0;
        for slice in slices {
            let take = remaining.min(slice.len());
            capture.bytes.extend_from_slice(&slice[..take]);
            count += take;
            remaining -= take;
            if remaining == 0 {
                break;
            }
        }
        capture.writes.push((slices.len(), count));
        capture.trials.push(WriteAttempt {
            operation,
            outcome: WriteOutcome::Written(count),
        });
        if let Some(reader) = capture.reader.take() {
            reader.wake();
        }
        Poll::Ready(Ok(count))
    }
}

impl AsyncRead for RecordingIo {
    fn poll_read(
        self: Pin<&mut Self>,
        context: &mut Context<'_>,
        output: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        let this = self.get_mut();
        let mut capture = this.capture.borrow_mut();
        if capture.bytes.len() < this.expected_len {
            capture.reader = Some(context.waker().clone());
            return Poll::Pending;
        }
        let response = b"HTTP/1.1 204 No Content\r\n\r\n";
        let remaining = &response[this.response_offset..];
        let len = output.remaining().min(remaining.len());
        output.put_slice(&remaining[..len]);
        this.response_offset += len;
        Poll::Ready(Ok(()))
    }
}

struct CapturedRequest {
    wire: Vec<u8>,
    writes: Vec<(usize, usize)>,
    trials: Vec<WriteAttempt>,
}

fn capture_request(bytes: WireBody, write_budget: usize) -> (Vec<u8>, Vec<(usize, usize)>) {
    let captured = capture_request_with_script(bytes, write_budget, None);
    (captured.wire, captured.writes)
}

fn capture_request_with_script(
    bytes: WireBody,
    write_budget: usize,
    write_script: Option<Vec<WriteStep>>,
) -> CapturedRequest {
    if let Some(script) = &write_script {
        assert!(!script.is_empty(), "write script cannot be empty");
        assert!(
            script
                .iter()
                .any(|step| matches!(step, WriteStep::Accept(budget) if *budget > 0)),
            "write script needs progress"
        );
    }
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async move {
        let expected_head = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nhost: benchmark.invalid\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n", bytes.len()
        );
        let capture = Rc::new(RefCell::new(Capture::default()));
        let io = RecordingIo { capture: capture.clone(), expected_len: expected_head.len() + bytes.len(), write_budget, write_script, response_offset: 0 };
        let (sender, connection) = hyper::client::conn::http1::handshake(TokioIo::new(io)).await.unwrap();
        let mut sender = Sender::H1(sender, SocketReads::default());
        let connection = tokio::task::spawn_local(connection);
        let body = TimedBody::new(bytes.clone(), Rc::new(SimClock::new()), Rc::new(Cell::new(None)));
        let request = http::Request::post("/v1/chat/completions")
            .header("host", "benchmark.invalid")
            .header("content-type", "application/json")
            .body(body).unwrap();
        sender.send(request).await.unwrap().into_body().collect().await.unwrap();
        drop(sender);
        connection.await.unwrap().unwrap();
        let capture = capture.borrow();
        let mut expected = expected_head.into_bytes();
        expected.extend_from_slice(&bytes.into_contiguous());
        assert_eq!(capture.bytes, expected, "raw request, including framing and header order");
        CapturedRequest {
            wire: capture.bytes.clone(),
            writes: capture.writes.clone(),
            trials: capture.trials.clone(),
        }
    })
}

struct Chunks(Vec<Bytes>);

impl BodyChunks for Chunks {
    fn chunk_count(&self) -> usize {
        self.0.len()
    }
    fn chunk(&self, index: usize) -> &[u8] {
        &self.0[index]
    }
}

#[test]
fn production_sender_preserves_vectored_request_bytes_and_write_counts() {
    for size in [128, 4096, 65536, 1048576] {
        let bytes = Bytes::from(format!(r#"{{"prompt":"{}"}}"#, "x".repeat(size)));
        for budget in [usize::MAX, 4096] {
            let (baseline, baseline_writes) = capture_request(bytes.clone().into(), budget);
            for count in [1, 2, 8, 32, 63] {
                let chunks = (0..count)
                    .map(|index| {
                        bytes.slice(index * bytes.len() / count..(index + 1) * bytes.len() / count)
                    })
                    .collect();
                let body = PinnedBody::new(Arc::new(Chunks(chunks))).unwrap();
                let (wire, writes) = capture_request(body.into(), budget);
                assert_eq!(wire, baseline, "size={size} count={count} budget={budget}");
                assert_eq!(
                    writes.len(),
                    baseline_writes.len(),
                    "size={size} count={count} budget={budget}: {writes:?}"
                );
            }
        }
    }
}

#[test]
fn scripted_backpressure_preserves_write_operations_results_and_pending_positions() {
    // This isolates the sender algorithm, not TCP syscall scheduling. The live
    // kernel write-sequence gate remains a separate requirement.
    let scripts = [
        vec![
            WriteStep::Pending,
            WriteStep::Accept(1),
            WriteStep::Pending,
            WriteStep::Accept(4096),
            WriteStep::Accept(65536),
        ],
        vec![
            WriteStep::Accept(128),
            WriteStep::Pending,
            WriteStep::Pending,
            WriteStep::Accept(16384),
        ],
    ];
    for size in [128, 36704, 1048576, 8 * 1024 * 1024] {
        let bytes = Bytes::from(format!(r#"{{"prompt":"{}"}}"#, "x".repeat(size)));
        for (script_index, script) in scripts.iter().enumerate() {
            let baseline =
                capture_request_with_script(bytes.clone().into(), usize::MAX, Some(script.clone()));
            assert!(
                baseline
                    .trials
                    .iter()
                    .any(|attempt| attempt.outcome == WriteOutcome::Pending)
            );
            assert_eq!(
                baseline
                    .writes
                    .iter()
                    .map(|(_, count)| count)
                    .sum::<usize>(),
                baseline.wire.len()
            );
            for count in [1, 2, 8, 32, 63] {
                let chunks = (0..count)
                    .map(|index| {
                        bytes.slice(index * bytes.len() / count..(index + 1) * bytes.len() / count)
                    })
                    .collect();
                let body = PinnedBody::new(Arc::new(Chunks(chunks))).unwrap();
                let candidate =
                    capture_request_with_script(body.into(), usize::MAX, Some(script.clone()));
                assert_eq!(
                    candidate.wire, baseline.wire,
                    "size={size} fragments={count} script={script_index}"
                );
                assert_eq!(
                    candidate.trials.len(),
                    baseline.trials.len(),
                    "total trials: size={size} fragments={count} script={script_index}"
                );
                assert_eq!(
                    candidate.writes.len(),
                    baseline.writes.len(),
                    "successful calls: size={size} fragments={count} script={script_index}"
                );
                // Exact trial equality pins scalar/vectored operation kind,
                // every successful returned byte count, and Pending positions.
                // Slice counts may differ: that is the representation change.
                assert_eq!(
                    candidate.trials, baseline.trials,
                    "size={size} fragments={count} script={script_index}"
                );
                println!(
                    "HTTP_SCRIPTED_EQ size={size} fragments={count} script={script_index} wire_bytes={} trials={} successful={} pending={}",
                    candidate.wire.len(),
                    candidate.trials.len(),
                    candidate.writes.len(),
                    candidate
                        .trials
                        .iter()
                        .filter(|attempt| attempt.outcome == WriteOutcome::Pending)
                        .count()
                );
            }
        }
    }
}

#[test]
fn contiguous_body_uses_content_length_and_one_write_when_the_io_accepts_it() {
    for size in [0, 32, 4096, 65536, 1048576] {
        let body = Bytes::from(format!(
            r#"{{"messages":[{{"role":"user","content":"{}"}}]}}"#,
            "x".repeat(size)
        ));
        for budget in [usize::MAX, 4096] {
            let (wire, writes) = capture_request(body.clone().into(), budget);
            assert_eq!(writes.iter().map(|(_, len)| len).sum::<usize>(), wire.len());
            if budget == usize::MAX {
                assert_eq!(writes.len(), 1, "body size {size}: {writes:?}");
            }
            println!(
                "HTTP_BODY_BASELINE size={size} budget={budget} wire_bytes={} writes={} slices={:?}",
                wire.len(),
                writes.len(),
                writes.iter().map(|(slices, _)| slices).collect::<Vec<_>>()
            );
        }
    }
}
