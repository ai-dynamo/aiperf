// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Production graph body fallback and deterministic HTTP/1 write-trial equality.
//!
//! This component witness does not replace the separate live TCP syscall gate.

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::io::{self, IoSlice};
use std::pin::Pin;
use std::rc::Rc;
use std::sync::Arc;
use std::task::{Context, Poll, Waker};

use aiperf_core::clock::sim_clock::SimClock;
use aiperf_core::model::exchange::transport::body_views::WireBody;
use aiperf_core::model::graph::model::{GraphRecord, LlmNode};
use aiperf_core::segment_store::LayeredSegmentBuilder;
use aiperf_core::segment_store::body_plan::{BodyPlan, RequestBindings, RequestBody};
use aiperf_core::segment_store::program::{ProgramBuilder, PromptItem};
use aiperf_core::segment_store::segment::SegmentStore;
use aiperf_core::transport_http_wire::client::connection::{Sender, TimedBody};
use aiperf_core::transport_http_wire::client::socket_reads::SocketReads;
use aiperf_workloads::graph::materialize::{PromptMaterializer, SegmentItemsMaterializer};
use bytes::Bytes;
use http_body_util::BodyExt;
use hyper_util::rt::TokioIo;
use serde_json::{Value, json};
use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Operation {
    Scalar,
    Vectored,
}

#[derive(Clone, Copy, Debug)]
enum Step {
    Accept(usize),
    Pending,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Outcome {
    Written(usize),
    Pending,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Attempt {
    operation: Operation,
    outcome: Outcome,
}

#[derive(Default)]
struct Capture {
    wire: Vec<u8>,
    trials: Vec<Attempt>,
    reader: Option<Waker>,
}

struct RecordingIo {
    capture: Rc<RefCell<Capture>>,
    expected_len: usize,
    script: Vec<Step>,
    response_offset: usize,
}

impl RecordingIo {
    fn record(
        &self,
        context: &mut Context<'_>,
        operation: Operation,
        slices: &[IoSlice<'_>],
    ) -> Poll<io::Result<usize>> {
        let mut capture = self.capture.borrow_mut();
        let step = self.script[capture.trials.len() % self.script.len()];
        let mut remaining = match step {
            Step::Accept(budget) => {
                assert!(budget > 0);
                budget
            }
            Step::Pending => {
                capture.trials.push(Attempt {
                    operation,
                    outcome: Outcome::Pending,
                });
                context.waker().wake_by_ref();
                return Poll::Pending;
            }
        };
        let mut count = 0;
        for slice in slices {
            let take = remaining.min(slice.len());
            capture.wire.extend_from_slice(&slice[..take]);
            count += take;
            remaining -= take;
            if remaining == 0 {
                break;
            }
        }
        capture.trials.push(Attempt {
            operation,
            outcome: Outcome::Written(count),
        });
        if let Some(reader) = capture.reader.take() {
            reader.wake();
        }
        Poll::Ready(Ok(count))
    }
}

impl AsyncWrite for RecordingIo {
    fn poll_write(
        self: Pin<&mut Self>,
        context: &mut Context<'_>,
        bytes: &[u8],
    ) -> Poll<io::Result<usize>> {
        self.record(context, Operation::Scalar, &[IoSlice::new(bytes)])
    }

    fn is_write_vectored(&self) -> bool {
        true
    }

    fn poll_write_vectored(
        self: Pin<&mut Self>,
        context: &mut Context<'_>,
        slices: &[IoSlice<'_>],
    ) -> Poll<io::Result<usize>> {
        self.record(context, Operation::Vectored, slices)
    }

    fn poll_flush(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<io::Result<()>> {
        Poll::Ready(Ok(()))
    }

    fn poll_shutdown(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<io::Result<()>> {
        Poll::Ready(Ok(()))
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
        if capture.wire.len() < this.expected_len {
            capture.reader = Some(context.waker().clone());
            return Poll::Pending;
        }
        let response = b"HTTP/1.1 204 No Content\r\n\r\n";
        let remaining = &response[this.response_offset..];
        let count = output.remaining().min(remaining.len());
        output.put_slice(&remaining[..count]);
        this.response_offset += count;
        Poll::Ready(Ok(()))
    }
}

fn capture_request(
    body: WireBody,
    expected_body: &[u8],
    script: &[Step],
) -> (Vec<u8>, Vec<Attempt>) {
    assert!(!script.is_empty());
    assert!(
        script
            .iter()
            .any(|step| matches!(step, Step::Accept(budget) if *budget > 0))
    );
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async move {
        assert_eq!(body.len(), expected_body.len());
        let head = format!("POST /v1/chat/completions HTTP/1.1\r\nhost: benchmark.invalid\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n", expected_body.len());
        let capture = Rc::new(RefCell::new(Capture::default()));
        let io = RecordingIo {
            capture: capture.clone(), expected_len: head.len() + expected_body.len(),
            script: script.to_vec(), response_offset: 0,
        };
        let (sender, connection) = hyper::client::conn::http1::handshake(TokioIo::new(io)).await.unwrap();
        let mut sender = Sender::H1(sender, SocketReads::default());
        let connection = tokio::task::spawn_local(connection);
        let body = TimedBody::new(body, Rc::new(SimClock::new()), Rc::new(Cell::new(None)));
        let request = http::Request::post("/v1/chat/completions")
            .header("host", "benchmark.invalid")
            .header("content-type", "application/json")
            .body(body).unwrap();
        sender.send(request).await.unwrap().into_body().collect().await.unwrap();
        drop(sender);
        connection.await.unwrap().unwrap();
        let capture = capture.borrow();
        let mut expected = head.into_bytes();
        expected.extend_from_slice(expected_body);
        assert_eq!(capture.wire, expected, "complete raw HTTP request including Content-Length");
        (capture.wire.clone(), capture.trials.clone())
    })
}

#[test]
fn graph_producer_fallback_preserves_wire_and_scripted_write_attempts() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::graph_producer_fallback_preserves_wire_and_scripted_write_attempts"
        ),
        // This test asserts the contiguous fallback, so it pins a finite budget:
        // the unset default is unbounded and would keep this body's views.
        &[("AIPERF_BODY_MAX_SLICES", Some("63"))],
    ) {
        return;
    }
    // Repeating the SAME nonempty stored view cannot merge adjacent ranges:
    // every next range starts at the same offset, never the previous range's end.
    // The large message also prevents small-inline coalescing from hiding the cap.
    let message = json!({"role":"user", "content":"x".repeat(65536)});
    let message_wire = serde_json::to_vec(&message).unwrap();
    let mut store = LayeredSegmentBuilder::new();
    let handle = store.intern_raw(&message_wire).unwrap();
    let store = Arc::new(store.freeze().unwrap());
    let view = store.view(handle).unwrap();
    let envelope_value = json!({"model":"benchmark", "messages":[], "stream":false});
    let envelope =
        BodyPlan::from_object_reserving(envelope_value.as_object().unwrap(), &["messages"])
            .unwrap();
    let scripts = [
        vec![Step::Accept(usize::MAX)],
        vec![
            Step::Pending,
            Step::Accept(1),
            Step::Pending,
            Step::Accept(4096),
            Step::Accept(65536),
        ],
        vec![
            Step::Accept(128),
            Step::Pending,
            Step::Pending,
            Step::Accept(16384),
        ],
    ];
    for fragments in [8, 64, 65, 128] {
        let mut programs = ProgramBuilder::default();
        let mut prefix = None;
        for _ in 0..fragments {
            prefix = Some(
                programs
                    .node(prefix, &[PromptItem::Seg(view)], 0, 0, store.as_ref())
                    .unwrap(),
            );
        }
        let mut node: LlmNode = serde_json::from_str(r#"{"output":"reply"}"#).unwrap();
        node.program = prefix.unwrap();
        let graph = GraphRecord {
            programs: programs.finish(),
            ..GraphRecord::default()
        };
        let materializer = SegmentItemsMaterializer::new(store.clone());
        materializer.prepare_graph(&graph);
        let prompt = materializer.build(&graph, &node, BTreeMap::new()).unwrap();
        assert_eq!(prompt.counts().unwrap().messages, fragments as u64);
        let body = prompt
            .render(&envelope, &RequestBindings::default())
            .unwrap();
        // Assert the actual producer's decision BEFORE any conversion or copying.
        if fragments == 8 {
            assert!(
                matches!(&body, RequestBody::Views(_)),
                "control should remain vectored"
            );
        } else {
            assert!(
                matches!(&body, RequestBody::Wire(_)),
                "{fragments} nonadjacent large views must use producer fallback"
            );
        }
        // Independent expected body: no program renderer, sink, or candidate
        // flattening is used to construct this contiguous oracle.
        let mut expected_value = envelope_value.clone();
        expected_value["messages"] = Value::Array(vec![message.clone(); fragments]);
        let expected = Bytes::from(serde_json::to_vec(&expected_value).unwrap());
        if let RequestBody::Wire(wire) = &body {
            assert_eq!(
                wire.as_ref(),
                expected.as_ref(),
                "fallback bytes before transport"
            );
        }
        let wire_body = body.into_wire_body().unwrap();
        for (script_index, script) in scripts.iter().enumerate() {
            let baseline = capture_request(expected.clone().into(), &expected, script);
            let candidate = capture_request(wire_body.clone(), &expected, script);
            assert_eq!(
                candidate.0, baseline.0,
                "raw wire: fragments={fragments} script={script_index}"
            );
            assert_eq!(
                candidate.1.len(),
                baseline.1.len(),
                "total calls: fragments={fragments} script={script_index}"
            );
            assert_eq!(
                candidate.1, baseline.1,
                "operation/results/Pending positions: fragments={fragments} script={script_index}"
            );
            if script_index == 0 {
                assert_eq!(candidate.1.len(), 1, "unlimited IO must accept one write");
            } else {
                assert!(
                    candidate
                        .1
                        .iter()
                        .any(|attempt| attempt.outcome == Outcome::Pending)
                );
            }
            println!(
                "HTTP_PRODUCER_FALLBACK_EQ fragments={fragments} script={script_index} body_bytes={} trials={}",
                expected.len(),
                candidate.1.len()
            );
        }
    }
}
