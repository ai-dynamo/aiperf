// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! HTTP/2 request bodies keep their pinned-view layout through the production
//! [`Sender`].
//!
//! The client half of an in-memory duplex is wrapped in a vectored writer that
//! records how many slices each write carries. h2 writes a DATA frame as its
//! head chained to the frame payload, so a body flattened to one contiguous
//! buffer can reach the writer as at most two slices (head, payload); a body
//! still held as pinned views reaches it as several. A real hyper HTTP/2
//! server on the other half collects the request, so the same run proves the
//! received bytes and declared `content-length` are unchanged.

use std::cell::{Cell, RefCell};
use std::io::{self, IoSlice};
use std::pin::Pin;
use std::rc::Rc;
use std::sync::Arc;
use std::task::{Context, Poll};

use aiperf_core::clock::sim_clock::SimClock;
use aiperf_core::model::exchange::transport::body_views::{BodyChunks, PinnedBody, WireBody};
use aiperf_core::transport_http_wire::client::connection::{
    LocalExec, TimedBody, handshake_over_stream,
};
use bytes::Bytes;
use http_body_util::{BodyExt, Full};
use hyper::body::Incoming;
use hyper::service::service_fn;
use hyper::{Request, Response};
use hyper_util::rt::TokioIo;
use tokio::io::{AsyncRead, AsyncWrite, DuplexStream, ReadBuf};

use crate::transport_http_wire_integration::transport_http::run_local;

/// Duplex half that advertises vectored writes and records each call's slice
/// count.
struct VectoredRecorder {
    inner: DuplexStream,
    slice_counts: Rc<RefCell<Vec<usize>>>,
}

impl AsyncRead for VectoredRecorder {
    fn poll_read(
        mut self: Pin<&mut Self>,
        context: &mut Context<'_>,
        output: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_read(context, output)
    }
}

impl AsyncWrite for VectoredRecorder {
    fn poll_write(
        mut self: Pin<&mut Self>,
        context: &mut Context<'_>,
        bytes: &[u8],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.inner).poll_write(context, bytes)
    }

    fn is_write_vectored(&self) -> bool {
        true
    }

    fn poll_write_vectored(
        mut self: Pin<&mut Self>,
        context: &mut Context<'_>,
        slices: &[IoSlice<'_>],
    ) -> Poll<io::Result<usize>> {
        self.slice_counts.borrow_mut().push(slices.len());
        Pin::new(&mut self.inner).poll_write_vectored(context, slices)
    }

    fn poll_flush(mut self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_flush(context)
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_shutdown(context)
    }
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

/// What one HTTP/2 request put on the wire and what the server received.
struct H2Exchange {
    received: Bytes,
    content_length: Option<String>,
    max_write_slices: usize,
    sent_ns: Option<i64>,
}

fn send_over_h2(body: WireBody) -> H2Exchange {
    run_local(async move {
        let (client, server) = tokio::io::duplex(1 << 20);
        let received = Rc::new(RefCell::new(None::<(Option<String>, Bytes)>));
        let sink = received.clone();
        let service = service_fn(move |request: Request<Incoming>| {
            let sink = sink.clone();
            async move {
                let content_length = request
                    .headers()
                    .get(http::header::CONTENT_LENGTH)
                    .map(|value| value.to_str().expect("ascii length").to_owned());
                let bytes = request.into_body().collect().await?.to_bytes();
                *sink.borrow_mut() = Some((content_length, bytes));
                Ok::<_, hyper::Error>(Response::new(Full::new(Bytes::new())))
            }
        });
        tokio::task::spawn_local(async move {
            let _ = hyper::server::conn::http2::Builder::new(LocalExec)
                .serve_connection(TokioIo::new(server), service)
                .await;
        });

        let slice_counts = Rc::new(RefCell::new(Vec::new()));
        let io = VectoredRecorder {
            inner: client,
            slice_counts: slice_counts.clone(),
        };
        let mut sender = handshake_over_stream(TokioIo::new(io), true)
            .await
            .expect("h2 handshake over an in-memory stream");
        assert!(
            sender.is_multiplexed(),
            "prior-knowledge handshake is HTTP/2"
        );

        let sent_ns = Rc::new(Cell::new(None));
        let timed = TimedBody::new(body, Rc::new(SimClock::new()), sent_ns.clone());
        let request = Request::post("http://benchmark.invalid/v1/chat/completions")
            .header("content-type", "application/json")
            .body(timed)
            .expect("valid request");
        let response = sender.send(request).await.expect("h2 send");
        assert_eq!(response.status(), 200);
        response
            .into_body()
            .collect()
            .await
            .expect("h2 response body");

        let (content_length, received) = received
            .borrow_mut()
            .take()
            .expect("server collected the request body");
        let max_write_slices = slice_counts.borrow().iter().copied().max().unwrap_or(0);
        H2Exchange {
            received,
            content_length,
            max_write_slices,
            sent_ns: sent_ns.get(),
        }
    })
}

#[test]
fn h2_request_body_keeps_pinned_views_and_sends_identical_bytes() {
    let payload = Bytes::from(format!(r#"{{"prompt":"{}"}}"#, "abcdefghij".repeat(20_000)));
    // Uneven fragment sizes so slice boundaries never line up with h2's
    // 16 KiB DATA frames.
    let mut fragments = Vec::new();
    let mut start = 0;
    let mut step = 1;
    while start < payload.len() {
        let end = (start + 97 * step).min(payload.len());
        fragments.push(payload.slice(start..end));
        start = end;
        step = step % 13 + 1;
    }
    assert!(fragments.len() > 100, "{} fragments", fragments.len());

    let views = WireBody::Views(PinnedBody::new(Arc::new(Chunks(fragments))).unwrap());
    let candidate = send_over_h2(views);
    let control = send_over_h2(WireBody::Contiguous(payload.clone()));

    for (label, exchange) in [("views", &candidate), ("contiguous", &control)] {
        assert_eq!(exchange.received, payload, "{label}: received body bytes");
        assert_eq!(
            exchange.content_length.as_deref(),
            Some(payload.len().to_string().as_str()),
            "{label}: declared content-length"
        );
        assert!(
            exchange.sent_ns.is_some(),
            "{label}: send completion stamped at end of stream"
        );
    }
    // Discriminator: one contiguous payload chained after a frame head yields
    // at most two slices per write, so it bounds the control and only an
    // unflattened view body can exceed it.
    assert!(
        control.max_write_slices <= 2,
        "contiguous control wrote {} slices",
        control.max_write_slices
    );
    assert!(
        candidate.max_write_slices > 2,
        "views reached the h2 writer flattened: max {} slices per write",
        candidate.max_write_slices
    );
    println!(
        "H2_BODY_VIEWS body_bytes={} views_max_slices={} contiguous_max_slices={}",
        payload.len(),
        candidate.max_write_slices,
        control.max_write_slices
    );
}
