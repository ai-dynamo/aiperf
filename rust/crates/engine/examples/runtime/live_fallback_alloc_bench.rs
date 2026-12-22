// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Per-send allocation and thread-CPU counters for the production body factory.
//!
//! One invocation performs ONE sample: it builds the body through the same
//! production path as `program_body_wire_equivalence.rs`
//! (`LayeredSegmentBuilder` + repeated `ProgramBuilder` nodes over one stored
//! view + `SegmentItemsMaterializer::prepare_graph`/`build` + `render`), records
//! the producer representation, converts it with `RequestBody::into_wire_body`,
//! and sends it over loopback TCP to a deliberately slow receiver.
//!
//! The counted scope is exactly two calls, and its exact call list is:
//! `production_body`, which serializes the message value, interns it as one
//! stored segment, builds the repeated `ProgramBuilder` nodes,
//! `SegmentItemsMaterializer::prepare_graph`/`build`, and `prompt.render`; then
//! `RequestBody::into_wire_body`. Every allocation and CPU sample inside
//! `production_body` -- including its internal message serialization and any
//! clone the factory performs -- is factory work and IS counted. Outside the
//! guard: the message `Value` construction, the independent oracle (which clones
//! every message and serializes the whole expected body as verification work),
//! argument parsing, the runtime, the connection and the send.
//!
//! `CLOCK_THREAD_CPUTIME_ID` measures the calling thread only. The thread-CPU
//! medians and paired deltas this harness reports are OBSERVED values, shown for
//! transparency; they are NOT a reliable comparative performance measurement
//! (shared pod, loadavg recorded in provenance). No performance, latency or
//! throughput claim is made.
//!
//! The slice budget is process-wide (`AIPERF_BODY_MAX_SLICES`, read once), so a
//! side is one process: `--side a` expects the default budget and the contiguous
//! producer fallback, `--side b` expects the raised budget and retained views.
//! A side whose observed representation is not the declared one exits non-zero.
//!
//! This is correlation evidence for identical wire bytes, not a benchmark.
//!
//! Scope: this harness measures only allocation and thread-CPU counters for the
//! factory region on the current thread. It does not measure TTFT/ITL (which
//! needs a quiet venue and a workload that exercises the CLI end to end), live
//! HTTP/2, or pinned/`Views` behavior over TLS/UDS/proxy.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test/bench/example code"
)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Duration;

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
use hyper_util::rt::TokioIo;
use serde_json::json;

struct CountingAlloc;

thread_local! {
    static ENABLED: Cell<bool> = const { Cell::new(false) };
    static EVENTS: Cell<u64> = const { Cell::new(0) };
    static BYTES: Cell<u64> = const { Cell::new(0) };
}

fn record(size: usize) {
    let _ = ENABLED.try_with(|enabled| {
        if enabled.get() {
            let _ = EVENTS.try_with(|events| events.set(events.get() + 1));
            let _ = BYTES.try_with(|bytes| bytes.set(bytes.get() + size as u64));
        }
    });
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let pointer = unsafe { System.alloc(layout) };
        if !pointer.is_null() {
            record(layout.size());
        }
        pointer
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let pointer = unsafe { System.alloc_zeroed(layout) };
        if !pointer.is_null() {
            record(layout.size());
        }
        pointer
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let pointer = unsafe { System.realloc(pointer, layout, new_size) };
        if !pointer.is_null() {
            record(new_size);
        }
        pointer
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        unsafe { System.dealloc(pointer, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

#[derive(Default, Clone, Copy)]
struct Phase {
    events: u64,
    bytes: u64,
    cpu_ns: u64,
}

fn prepare_counters() {
    // Touch the thread-locals before enabling so their first-use allocation is
    // not attributed to a measured phase.
    let _ = EVENTS.try_with(|_| ());
    let _ = BYTES.try_with(|_| ());
    let _ = ENABLED.try_with(|enabled| enabled.set(false));
    EVENTS.with(|events| events.set(0));
    BYTES.with(|bytes| bytes.set(0));
}

fn finish_counters(cpu_before: u64) -> Phase {
    ENABLED.with(|enabled| enabled.set(false));
    Phase {
        events: EVENTS.with(Cell::get),
        bytes: BYTES.with(Cell::get),
        cpu_ns: thread_cpu_ns().saturating_sub(cpu_before),
    }
}

#[cfg(unix)]
fn thread_cpu_ns() -> u64 {
    let mut time = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    let rc = unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut time) };
    assert_eq!(rc, 0, "CLOCK_THREAD_CPUTIME_ID must be supported");
    (time.tv_sec as u64)
        .saturating_mul(1_000_000_000)
        .saturating_add(time.tv_nsec as u64)
}

/// Thread CPU time needs `clock_gettime(CLOCK_THREAD_CPUTIME_ID)`, which this
/// platform lacks. Refuse rather than report a zero `factory_cpu_ns` the
/// sample did not measure.
#[cfg(not(unix))]
fn thread_cpu_ns() -> u64 {
    panic!(
        "live_fallback_alloc_bench measures thread CPU time with \
         clock_gettime(CLOCK_THREAD_CPUTIME_ID), which this platform lacks; \
         run it on Linux or macOS"
    )
}

/// Run `body` while counting this thread's allocations and CPU time.
fn measure<T>(body: impl FnOnce() -> T) -> (T, Phase) {
    prepare_counters();
    let cpu_before = thread_cpu_ns();
    ENABLED.with(|enabled| enabled.set(true));
    let value = body();
    let phase = finish_counters(cpu_before);
    (value, phase)
}

struct Args {
    side: String,
    fragments: usize,
    message_bytes: usize,
    pair: u64,
    out: PathBuf,
    read_chunk: usize,
    read_delay: Duration,
    expect_budget: usize,
    expect_oracle_sha: String,
}

fn parse_args() -> Args {
    let mut args = Args {
        side: String::new(),
        fragments: 64,
        message_bytes: 65_536,
        pair: 0,
        out: PathBuf::from("."),
        read_chunk: 16_384,
        read_delay: Duration::from_micros(2_000),
        expect_budget: 0,
        expect_oracle_sha: String::new(),
    };
    let mut iter = std::env::args().skip(1);
    while let Some(flag) = iter.next() {
        let value = iter
            .next()
            .unwrap_or_else(|| panic!("{flag} requires a value"));
        match flag.as_str() {
            "--side" => args.side = value,
            "--fragments" => args.fragments = value.parse().expect("fragments"),
            "--message-bytes" => args.message_bytes = value.parse().expect("message-bytes"),
            "--pair" => args.pair = value.parse().expect("pair"),
            "--out" => args.out = PathBuf::from(value),
            "--read-chunk" => args.read_chunk = value.parse().expect("read-chunk"),
            "--read-delay-us" => {
                args.read_delay = Duration::from_micros(value.parse().expect("read-delay-us"))
            }
            "--expect-budget" => args.expect_budget = value.parse().expect("expect-budget"),
            "--expect-oracle-sha" => args.expect_oracle_sha = value,
            other => panic!("unknown argument {other}"),
        }
    }
    assert!(
        matches!(args.side.as_str(), "a" | "b"),
        "side must be a or b"
    );
    assert!(args.fragments > 0, "fragments must be positive");
    assert!(args.message_bytes > 0, "message-bytes must be positive");
    assert!(args.read_chunk > 0, "read-chunk must be positive");
    assert!(
        args.expect_budget > 0,
        "--expect-budget is required: the process-wide budget must be asserted, not assumed"
    );
    assert_eq!(
        args.expect_oracle_sha.len(),
        64,
        "--expect-oracle-sha is required: the oracle must be identical to the reference run"
    );
    args
}

/// The producer's configured slice budget, read by the production parser.
///
/// The independent oracle here is the assembled body bytes, not the budget; a
/// second copy of the parser would only let the two arms disagree about what
/// the environment said.
fn configured_max_slices() -> usize {
    aiperf_core::segment_store::program::body::configured_body_max_slices()
        .expect("AIPERF_BODY_MAX_SLICES must be a positive decimal integer")
}

/// The production producer body for `fragments` repeated stored views.
///
/// Measured call: this is the factory work and nothing else.
fn production_body(fragments: usize, message: &serde_json::Value) -> RequestBody {
    let message_wire = serde_json::to_vec(message).unwrap();
    let mut store = LayeredSegmentBuilder::new();
    let handle = store.intern_raw(&message_wire).unwrap();
    let store = Arc::new(store.freeze().unwrap());
    let view = store.view(handle).unwrap();

    let envelope_value = json!({"model":"benchmark", "messages":[], "stream":false});
    let envelope =
        BodyPlan::from_object_reserving(envelope_value.as_object().unwrap(), &["messages"])
            .unwrap();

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
    assert_eq!(
        prompt.counts().unwrap().messages,
        fragments as u64,
        "producer message count"
    );
    prompt
        .render(&envelope, &RequestBindings::default())
        .unwrap()
}

/// The independent oracle: the declared envelope with `fragments` copies of the
/// message, assembled from the value tree and never from the renderer.
///
/// Built OUTSIDE the counted region: cloning the messages and serializing this
/// body is verification work, not production factory work.
fn oracle_body(fragments: usize, message: &serde_json::Value) -> Bytes {
    let mut expected_value = json!({"model":"benchmark", "messages":[], "stream":false});
    expected_value["messages"] = serde_json::Value::Array(vec![message.clone(); fragments]);
    Bytes::from(serde_json::to_vec(&expected_value).unwrap())
}

struct Received {
    bytes: Vec<u8>,
    head_len: usize,
}

fn serve(listener: TcpListener, read_chunk: usize, read_delay: Duration) -> Received {
    let (mut stream, _) = listener.accept().expect("accept");
    stream
        .set_read_timeout(Some(Duration::from_secs(120)))
        .expect("read timeout");
    let mut received: Vec<u8> = Vec::new();
    let mut buf = vec![0u8; read_chunk];
    let mut wanted: Option<usize> = None;
    loop {
        if wanted.is_some_and(|total| received.len() >= total) {
            break;
        }
        let count = stream.read(&mut buf).expect("receiver read");
        if count == 0 {
            break;
        }
        received.extend_from_slice(&buf[..count]);
        if wanted.is_none()
            && let Some(end) = received.windows(4).position(|window| window == b"\r\n\r\n")
        {
            let head_len = end + 4;
            let declared = header_value(&received[..end], "content-length");
            wanted = Some(head_len + declared.unwrap_or(0));
        }
        // The same slow drain as the frozen witness keeps the send path in
        // backpressure; the schedule is identical for both sides.
        std::thread::sleep(read_delay);
    }
    stream
        .write_all(b"HTTP/1.1 204 No Content\r\ncontent-length: 0\r\n\r\n")
        .expect("receiver response");
    stream.flush().expect("receiver flush");
    let head_len = received
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .map_or(0, |end| end + 4);
    Received {
        bytes: received,
        head_len,
    }
}

fn header_value(head: &[u8], wanted: &str) -> Option<usize> {
    for line in head.split(|byte| *byte == b'\n') {
        let line = line.strip_suffix(b"\r").unwrap_or(line);
        let mut parts = line.splitn(2, |byte| *byte == b':');
        let (Some(name), Some(value)) = (parts.next(), parts.next()) else {
            continue;
        };
        if String::from_utf8_lossy(name)
            .trim()
            .eq_ignore_ascii_case(wanted)
        {
            return String::from_utf8_lossy(value).trim().parse().ok();
        }
    }
    None
}

fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for byte in digest {
        out.push_str(&format!("{byte:02x}"));
    }
    out
}

fn main() {
    let args = parse_args();
    std::fs::create_dir_all(&args.out).expect("out dir");
    // The budget is process-wide and read once; a process that observes a
    // different value than its side declares is not a comparable sample.
    let max_slices = configured_max_slices();
    assert_eq!(
        max_slices, args.expect_budget,
        "effective AIPERF_BODY_MAX_SLICES {max_slices} != declared {}",
        args.expect_budget
    );
    let expected_side_representation = match args.side.as_str() {
        "a" => {
            // Side a is the contiguous fallback arm, so it pins a finite budget;
            // the unset default is unbounded and would keep views.
            assert_eq!(max_slices, 63, "side a is the contiguous fallback budget");
            "wire"
        }
        "b" => "views",
        _ => unreachable!(),
    };

    let message = json!({"role":"user", "content":"x".repeat(args.message_bytes)});
    // Verification work, built before the counters are enabled.
    let expected = oracle_body(args.fragments, &message);
    // No runtime and no receiver thread exist yet: this region is one thread
    // with no concurrent background work, and it contains only the production
    // factory call.
    let (body, build) = measure(|| production_body(args.fragments, &message));

    let representation_before = match &body {
        RequestBody::Views(_) => "views",
        RequestBody::Wire(bytes) => {
            assert_eq!(
                bytes.as_ref(),
                expected.as_ref(),
                "producer fallback bytes differ from the independent oracle"
            );
            "wire"
        }
        other => panic!("unexpected producer representation: {other:?}"),
    };
    assert_eq!(
        representation_before, expected_side_representation,
        "side {} must observe {expected_side_representation}, observed {representation_before}",
        args.side
    );

    let (wire_body, convert) = measure(|| body.into_wire_body().expect("transport conversion"));
    let transport_variant = match &wire_body {
        WireBody::Contiguous(_) => "contiguous",
        WireBody::Views(_) => "views",
    };
    let body_len = wire_body.len();
    assert_eq!(body_len, expected.len(), "wire body length");
    let oracle_sha = sha256_hex(expected.as_ref());
    assert_eq!(
        oracle_sha, args.expect_oracle_sha,
        "oracle digest differs from the reference run for the same declared inputs"
    );

    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let address = format!("127.0.0.1:{}", listener.local_addr().unwrap().port());
    let read_chunk = args.read_chunk;
    let read_delay = args.read_delay;
    let receiver = std::thread::spawn(move || serve(listener, read_chunk, read_delay));

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let expected_len = expected.len();
    // The send exists to prove the wire bytes and the representation. Nothing
    // here is counted or timed: an await on the runtime includes the I/O
    // driver's own work, which would not be attributable to the factory.
    let status = tokio::task::LocalSet::new().block_on(&runtime, async move {
        let stream = tokio::net::TcpStream::connect(&address)
            .await
            .expect("connect");
        stream.set_nodelay(true).expect("nodelay");
        let (sender, connection) = hyper::client::conn::http1::handshake(TokioIo::new(stream))
            .await
            .expect("http1 handshake");
        let mut sender = Sender::H1(sender, SocketReads::default());
        let connection = tokio::task::spawn_local(connection);
        let timed = TimedBody::new(
            wire_body,
            Rc::new(SimClock::new()),
            Rc::new(Cell::new(None)),
        );
        let request = http::Request::post("/v1/chat/completions")
            .header("host", "benchmark.invalid")
            .header("content-type", "application/json")
            .header("content-length", expected_len.to_string())
            .body(timed)
            .unwrap();
        let response = sender.send(request).await.expect("send");
        let status = response.status();
        drop(response);
        drop(sender);
        connection
            .await
            .expect("connection join")
            .expect("connection");
        status
    });

    let received = receiver.join().expect("receiver join");
    let received_body = &received.bytes[received.head_len.min(received.bytes.len())..];
    let recv_sha = sha256_hex(received.bytes.as_slice());
    assert_eq!(
        sha256_hex(received_body),
        oracle_sha,
        "received body differs from the independent oracle"
    );
    assert_eq!(status.as_u16(), 204, "unexpected response status");

    let line = format!(
        "{pair},{side},{fragments},{body_bytes},{repr},{variant},{factory_events},{factory_bytes},{factory_cpu_ns},{recv_sha},{recv_len},{status},{max_slices},{oracle_sha}",
        pair = args.pair,
        side = args.side,
        fragments = args.fragments,
        body_bytes = body_len,
        repr = representation_before,
        variant = transport_variant,
        factory_events = build.events + convert.events,
        factory_bytes = build.bytes + convert.bytes,
        factory_cpu_ns = build.cpu_ns + convert.cpu_ns,
        recv_sha = recv_sha,
        recv_len = received.bytes.len(),
        status = status.as_u16(),
        max_slices = max_slices,
        oracle_sha = oracle_sha,
    );
    std::fs::write(
        args.out.join(format!(
            "pair-{:04}-{}-f{}.csv",
            args.pair, args.side, args.fragments
        )),
        format!("{line}\n"),
    )
    .expect("sample file");
    println!("{line}");
}
