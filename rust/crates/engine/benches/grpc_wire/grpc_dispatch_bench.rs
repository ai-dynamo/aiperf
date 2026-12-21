// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Whole-operation cost of one native gRPC dispatch.
//!
//! Each sample is exactly one complete public call: `GrpcTransport::dispatch_application`
//! followed by `GrpcWireDispatch::next_event` until the terminal event, then
//! `into_record`. Nothing is measured per stage, so a saving that only moves
//! work between transport stages cannot show up as a win here.
//!
//! The peer is a loopback HTTP/2 gRPC server on a separate thread: it accepts
//! the connection, answers with `FRAMES` length-prefixed response messages and
//! a `grpc-status: 0` trailers frame. No network egress, no committed data, and
//! no fixture files.
//!
//! Three numbers are reported per case: heap allocation events, heap bytes
//! requested, and wall time. Allocation counting is gated to the measuring
//! thread so the peer's own allocations do not enter the sample.
//!
//! Run with:
//!
//! ```text
//! cargo bench -p aiperf-engine --bench grpc_wire_grpc_dispatch_bench
//! ```

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test/bench/example code"
)]

use std::convert::Infallible;
use std::future::Future;
use std::hint::black_box;
use std::rc::Rc;
use std::time::Instant;

use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;
use aiperf_core::grpc_protocols::{
    GrpcApplicationRequest, GrpcMethodCardinality, GrpcMethodDescriptor,
};
use aiperf_core::host_probe::allocation_probe::AllocationProbe;
use aiperf_core::host_probe::test_util::ThreadLocalCountingAllocator;
use aiperf_core::model::exchange::measure::ConnectionReuseStrategy;
use aiperf_engine::grpc_wire::{GrpcClientConfig, GrpcRequestConfig, GrpcTransport};
use bytes::Bytes;
use http_body_util::StreamBody;
use hyper::body::Frame;
use hyper::service::service_fn;

/// Response messages per streamed dispatch.
const FRAMES: usize = 16;
/// Unframed bytes per response message.
const FRAME_BYTES: usize = 128;
/// Measured dispatches per case.
const ITERATIONS: usize = 200;
/// Discarded dispatches before measuring, so channel setup and warm allocator
/// paths are not part of any sample.
const WARMUP: usize = 8;

// ---------------------------------------------------------------------------
// Allocation accounting, scoped to the measuring thread.
// ---------------------------------------------------------------------------

// The instrument lives in `aiperf_core::host_probe::test_util`: that
// module owns the audited `GlobalAlloc` implementation and the thread-local
// interval, so the peer thread's allocations stay out of every sample. There is
// no local `unsafe` impl here to justify.
#[global_allocator]
static TEST_ALLOCATOR: ThreadLocalCountingAllocator = ThreadLocalCountingAllocator::new();

struct Sample {
    allocs: u64,
    bytes: u64,
    ns: u64,
}

/// Run one complete operation as a single sample.
///
/// The future is built by the caller (an async fn's state machine, so building
/// it allocates nothing); everything it does while awaited is inside the
/// measured interval.
async fn measure_one(samples: &mut Vec<Sample>, future: impl Future<Output = ()>) {
    let probe = AllocationProbe::start();
    let started = Instant::now();
    future.await;
    let ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
    let sample = probe.finish();
    samples.push(Sample {
        allocs: sample.allocation_count,
        bytes: sample.allocated_bytes,
        ns,
    });
}

fn median(values: &mut [u64]) -> u64 {
    values.sort_unstable();
    values[values.len() / 2]
}

fn mean(values: &[u64]) -> u64 {
    values.iter().sum::<u64>() / u64::try_from(values.len()).unwrap_or(1)
}

fn report(name: &str, samples: &[Sample]) {
    let mut allocs: Vec<u64> = samples.iter().map(|sample| sample.allocs).collect();
    let mut bytes: Vec<u64> = samples.iter().map(|sample| sample.bytes).collect();
    let mut ns: Vec<u64> = samples.iter().map(|sample| sample.ns).collect();
    println!(
        "{name:<28} allocs/op {:>7.1}  bytes/op {:>9.1}  median {:>9} ns  mean {:>9} ns",
        mean(&allocs) as f64,
        mean(&bytes) as f64,
        median(&mut ns),
        mean(&ns),
    );
    // Keep the medians live so the compiler cannot fold the sample set away.
    black_box(median(&mut allocs));
    black_box(median(&mut bytes));
}

// ---------------------------------------------------------------------------
// Loopback gRPC peer.
// ---------------------------------------------------------------------------

/// One length-prefixed, uncompressed gRPC message.
fn frame(payload_len: usize, seed: u8) -> Bytes {
    let mut framed = Vec::with_capacity(5 + payload_len);
    framed.push(0);
    framed.extend_from_slice(&u32::try_from(payload_len).unwrap_or(0).to_be_bytes());
    framed.extend(std::iter::repeat_n(seed, payload_len));
    Bytes::from(framed)
}

fn trailers() -> http::HeaderMap {
    let mut trailers = http::HeaderMap::new();
    trailers.insert("grpc-status", http::HeaderValue::from_static("0"));
    trailers
}

/// Start the peer on its own thread and return its address.
///
/// The peer answers every request with `frames` response messages followed by a
/// successful trailers frame, which is the shape a real server-streaming gRPC
/// server produces.
fn spawn_peer(frames: usize) -> std::net::SocketAddr {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("peer binds loopback");
    let address = listener.local_addr().expect("peer address");
    listener
        .set_nonblocking(true)
        .expect("peer listener is non-blocking");

    std::thread::spawn(move || {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("peer runtime");
        runtime.block_on(async move {
            let listener = tokio::net::TcpListener::from_std(listener).expect("peer listener");
            loop {
                let (socket, _) = listener.accept().await.expect("peer accepts");
                tokio::task::spawn(async move {
                    let service = service_fn(
                        move |request: hyper::Request<hyper::body::Incoming>| async move {
                            // A unary RPC carries exactly one response message; the
                            // streaming method carries the full sequence. Serving
                            // both from one peer keeps the two cases comparable.
                            let messages = if request.uri().path().ends_with("Stream") {
                                frames
                            } else {
                                1
                            };
                            let mut body: Vec<Result<Frame<Bytes>, Infallible>> =
                                Vec::with_capacity(messages + 1);
                            for index in 0..messages {
                                body.push(Ok(Frame::data(frame(
                                    FRAME_BYTES,
                                    u8::try_from(index).unwrap_or(0),
                                ))));
                            }
                            body.push(Ok(Frame::trailers(trailers())));
                            Ok::<_, Infallible>(
                                hyper::Response::builder()
                                    .header("content-type", "application/grpc")
                                    .body(StreamBody::new(futures::stream::iter(body)))
                                    .expect("peer response"),
                            )
                        },
                    );
                    let connection = hyper::server::conn::http2::Builder::new(
                        hyper_util::rt::TokioExecutor::new(),
                    )
                    .serve_connection(hyper_util::rt::TokioIo::new(socket), service);
                    let _ = connection.await;
                });
            }
        });
    });

    address
}

// ---------------------------------------------------------------------------
// Client operation.
// ---------------------------------------------------------------------------

async fn dispatch_once(
    transport: &GrpcTransport,
    request: &GrpcRequestConfig,
    application: &GrpcApplicationRequest,
) {
    let mut dispatch = transport
        .dispatch_application(request, application)
        .await
        .expect("dispatch opens");
    while dispatch.next_event().await.expect("wire event").is_some() {}
    black_box(dispatch.into_record());
}

fn transport(address: std::net::SocketAddr) -> GrpcTransport {
    let clock: Rc<dyn Clock> = RealClock::new();
    GrpcTransport::new(
        clock,
        // The native gRPC turn path runs with per-frame chunk tracing off
        // (`grpc_turn_execution.rs`), so the bench measures the same policy a
        // benchmark run uses.
        GrpcClientConfig {
            trace_chunks: false,
            ..GrpcClientConfig::default()
        },
        [format!("grpc://{address}")],
    )
    .expect("transport")
}

async fn run_case(
    label: &str,
    address: std::net::SocketAddr,
    reuse: ConnectionReuseStrategy,
    method_path: &'static str,
    cardinality: GrpcMethodCardinality,
) {
    let transport = transport(address);
    let request = GrpcRequestConfig::new("bench-model")
        .reuse(reuse)
        .request_id("bench-request")
        .metadata("x-bench", "1");
    let method = GrpcMethodDescriptor::new(method_path, cardinality);
    let application =
        GrpcApplicationRequest::new(&method, [Bytes::from_static(b"bench-request-payload")])
            .expect("one request message");

    for _ in 0..WARMUP {
        dispatch_once(&transport, &request, &application).await;
    }
    let mut samples = Vec::with_capacity(ITERATIONS);
    for _ in 0..ITERATIONS {
        measure_one(
            &mut samples,
            dispatch_once(&transport, &request, &application),
        )
        .await;
    }
    report(label, &samples);
}

fn main() {
    let address = spawn_peer(FRAMES);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("client runtime");
    let local = tokio::task::LocalSet::new();
    local.block_on(&runtime, async move {
        run_case(
            "unary/pooled",
            address,
            ConnectionReuseStrategy::Pooled,
            "/bench.Service/Call",
            GrpcMethodCardinality::Unary,
        )
        .await;
        run_case(
            "server_streaming/pooled",
            address,
            ConnectionReuseStrategy::Pooled,
            "/bench.Service/CallStream",
            GrpcMethodCardinality::ServerStreaming,
        )
        .await;
        run_case(
            "unary/never",
            address,
            ConnectionReuseStrategy::Never,
            "/bench.Service/Call",
            GrpcMethodCardinality::Unary,
        )
        .await;
    });
}
