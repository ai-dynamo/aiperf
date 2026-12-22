// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Live TCP witness for the production body-slice fallback above a finite budget.
//!
//! This binary drives the *production* producer factory used by
//! the engine's `program_body_wire_equivalence.rs` test
//! -- `LayeredSegmentBuilder` + repeated `ProgramBuilder` nodes over one stored
//! nonadjacent view + `SegmentItemsMaterializer::prepare_graph`/`build` +
//! `render` -- and then sends the resulting body through the production HTTP/1
//! `Sender` over a real loopback TCP socket to a deliberately slow receiver.
//!
//! Nothing here fabricates the fallback: `representation_before` records what
//! the producer actually returned, and `transport_wire_variant` records what
//! `RequestBody::into_wire_body` produced from it. The budget counts retained
//! body slices, not messages, so this binary records the observation and
//! enforces only what it can prove locally: a contiguous producer result must
//! stay contiguous through the transport.
//!
//! The receiver runs as a SEPARATE process (`--serve`), so the sending process'
//! write trace contains only request bytes and the response write cannot be
//! mistaken for them.
//!
//! Client evidence (`--connect`): `client.log` (representation, lengths,
//! digests), `expected_body.bin` (independent oracle assembled from the value
//! tree, never from the renderer). Server evidence (`--serve`): `server.log`
//! (listen address, head length, framing) and `received.bin` (exact request
//! bytes that arrived).
//!
//! Run:
//! `live_fallback_body_write --serve --out DIR --read-chunk 16384 \
//!     --read-delay-us 2000`
//! `AIPERF_BODY_MAX_SLICES=63 live_fallback_body_write --connect 127.0.0.1:PORT \
//!     --fragments 64 --out DIR`
//!
//! The client invocation sets the budget explicitly: the unset default is
//! unbounded, so without it a 64-fragment body keeps its views and the fallback
//! this witness exists to observe never happens.
//!
//! Limits: this witness observes only the live production-built above-budget
//! fallback. It does not measure CPU/allocation/TTFT/ITL correlation, live
//! HTTP/2, pinned/`Views` behavior over TLS/UDS/proxy, or kernel acceptance,
//! and it claims no live-kernel syscall-sequence identity.
//!
//! The client composes `hyper::client::conn::http1::handshake` itself instead of
//! production's `handshake_over_stream` wrapper: this witness drives the
//! `Sender` seam over a raw loopback stream, and the wrapper's pooling/racing
//! layer is not what it measures.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test/bench/example code"
)]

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
use serde_json::{Value, json};

struct Args {
    fragments: usize,
    message_bytes: usize,
    out: PathBuf,
    read_chunk: usize,
    read_delay: Duration,
    serve: Option<String>,
    connect: Option<String>,
}

fn parse_args() -> Args {
    let mut args = Args {
        fragments: 64,
        message_bytes: 65_536,
        out: PathBuf::from("."),
        read_chunk: 16_384,
        read_delay: Duration::from_micros(2_000),
        serve: None,
        connect: None,
    };
    let mut iter = std::env::args().skip(1);
    while let Some(flag) = iter.next() {
        let value = iter
            .next()
            .unwrap_or_else(|| panic!("{flag} requires a value"));
        match flag.as_str() {
            "--serve" => args.serve = Some(value),
            "--connect" => args.connect = Some(value),
            "--fragments" => args.fragments = value.parse().expect("fragments"),
            "--message-bytes" => args.message_bytes = value.parse().expect("message-bytes"),
            "--out" => args.out = PathBuf::from(value),
            "--read-chunk" => args.read_chunk = value.parse().expect("read-chunk"),
            "--read-delay-us" => {
                args.read_delay = Duration::from_micros(value.parse().expect("read-delay-us"))
            }
            unknown => panic!("unknown argument {unknown}"),
        }
    }
    assert!(args.fragments > 0, "fragments must be positive");
    assert!(args.message_bytes > 0, "message-bytes must be positive");
    assert!(args.read_chunk > 0, "read-chunk must be positive");
    assert!(
        args.serve.is_some() != args.connect.is_some(),
        "exactly one of --serve or --connect is required"
    );
    args
}

/// The producer's configured slice budget, read by the production parser.
///
/// This witness must observe the same budget the producer applies, so it calls
/// `configured_body_max_slices()` rather than re-deriving the variable: an
/// invalid value is rejected exactly as production rejects it, and the unset
/// default cannot drift from the production one.
fn configured_max_slices() -> usize {
    aiperf_core::segment_store::program::body::configured_body_max_slices()
        .expect("AIPERF_BODY_MAX_SLICES must be a positive decimal integer")
}

/// Build the production producer body for `fragments` repeated stored views.
fn production_body(fragments: usize, message: &Value) -> (RequestBody, Bytes) {
    let message_wire = serde_json::to_vec(message).unwrap();
    let mut store = LayeredSegmentBuilder::new();
    let handle = store.intern_raw(&message_wire).unwrap();
    let store = Arc::new(store.freeze().unwrap());
    let view = store.view(handle).unwrap();

    let envelope_value = json!({"model":"benchmark", "messages":[], "stream":false});
    let envelope =
        BodyPlan::from_object_reserving(envelope_value.as_object().unwrap(), &["messages"])
            .unwrap();

    // Repeating the SAME nonempty stored view cannot merge adjacent ranges:
    // every next range starts at the same offset, never the previous range's end.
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

    let body = prompt
        .render(&envelope, &RequestBindings::default())
        .unwrap();

    // Independent oracle: assembled from the value tree, never from the
    // renderer or any candidate flattening.
    let mut expected_value = envelope_value.clone();
    expected_value["messages"] = Value::Array(vec![message.clone(); fragments]);
    let expected = Bytes::from(serde_json::to_vec(&expected_value).unwrap());
    (body, expected)
}

fn find_head_end(bytes: &[u8]) -> Option<usize> {
    bytes.windows(4).position(|window| window == b"\r\n\r\n")
}

fn header_values(head: &[u8], wanted: &str) -> Vec<String> {
    let mut values = Vec::new();
    for line in head.split(|byte| *byte == b'\n') {
        let line = line.strip_suffix(b"\r").unwrap_or(line);
        // `[T]::split_once` is still unstable; `splitn(2, ..)` is the stable form.
        let mut parts = line.splitn(2, |byte| *byte == b':');
        let (Some(name), Some(value)) = (parts.next(), parts.next()) else {
            continue;
        };
        if String::from_utf8_lossy(name)
            .trim()
            .eq_ignore_ascii_case(wanted)
        {
            values.push(String::from_utf8_lossy(value).trim().to_string());
        }
    }
    values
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

/// Accept one request, drain it slowly, and record every byte that arrived.
fn run_server(args: &Args) -> i32 {
    let requested = args.serve.as_deref().unwrap_or("0");
    let bind = if requested == "0" {
        "127.0.0.1:0".to_string()
    } else {
        requested.to_string()
    };
    let listener = TcpListener::bind(&bind).expect("bind loopback");
    let listen_addr = format!("127.0.0.1:{}", listener.local_addr().unwrap().port());
    let server_log = args.out.join("server.log");
    std::fs::write(&server_log, format!("LISTEN {listen_addr}\n")).expect("server.log");
    println!("LISTEN {listen_addr}");
    let _ = std::io::stdout().flush();

    let (mut stream, _) = listener.accept().expect("accept");
    stream
        .set_read_timeout(Some(Duration::from_secs(180)))
        .expect("read timeout");
    let mut received: Vec<u8> = Vec::new();
    let mut buf = vec![0u8; args.read_chunk];
    let mut wanted_total: Option<usize> = None;
    loop {
        if wanted_total.is_some_and(|total| received.len() >= total) {
            break;
        }
        let count = stream.read(&mut buf).expect("receiver read");
        if count == 0 {
            break;
        }
        received.extend_from_slice(&buf[..count]);
        if wanted_total.is_none()
            && let Some(end) = find_head_end(&received)
        {
            let head_len = end + 4;
            let declared = header_values(&received[..end], "content-length")
                .first()
                .and_then(|value| value.parse::<usize>().ok());
            wanted_total = Some(head_len + declared.unwrap_or(0));
        }
        // Deliberately slow drain: keeps the sender in backpressure and makes
        // EAGAIN part of the observed evidence, not an accident.
        std::thread::sleep(args.read_delay);
    }
    stream
        .write_all(b"HTTP/1.1 204 No Content\r\ncontent-length: 0\r\n\r\n")
        .expect("receiver response");
    stream.flush().expect("receiver flush");

    let head_len = find_head_end(&received).map_or(0, |end| end + 4);
    let head = &received[..head_len.min(received.len())];
    let declared = header_values(head, "content-length");
    std::fs::write(args.out.join("received.bin"), &received).expect("received.bin");
    std::fs::write(
        &server_log,
        format!("LISTEN {listen_addr}\nhead={head_len}\ncontent_length={declared:?}\n"),
    )
    .expect("server.log rewrite");
    println!("head={head_len} content_length={declared:?}");
    0
}

fn run_client(args: &Args) -> i32 {
    let connect_addr = args.connect.clone().expect("connect address");
    let message = json!({"role":"user", "content":"x".repeat(args.message_bytes)});
    let (body, expected) = production_body(args.fragments, &message);

    // The producer's decision, recorded BEFORE any conversion or copying.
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
    let max_slices = configured_max_slices();

    let wire_body = body.into_wire_body().expect("transport conversion");
    let transport_wire_variant = match &wire_body {
        WireBody::Contiguous(_) => "contiguous",
        WireBody::Views(_) => "views",
    };
    let body_len = wire_body.len();
    assert_eq!(body_len, expected.len(), "wire body length");
    assert_eq!(
        representation_before == "wire",
        transport_wire_variant == "contiguous",
        "transport conversion changed the producer's representation"
    );
    // Hash and compare the bytes actually handed to the sender, independently of
    // the oracle. `body_sha256` and `oracle_sha256` are measured from separate
    // sources, so a reader never sees the oracle's digest twice.
    let wire_bytes = wire_body.clone().into_contiguous();
    assert_eq!(
        wire_bytes.as_ref(),
        expected.as_ref(),
        "transport wire body differs from the independent oracle before send"
    );
    let body_sha256 = sha256_hex(wire_bytes.as_ref());
    let oracle_sha256 = sha256_hex(expected.as_ref());
    assert_eq!(
        body_sha256, oracle_sha256,
        "wire-body digest and oracle digest disagree"
    );

    let expected_len = expected.len();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let response_status = tokio::task::LocalSet::new().block_on(&runtime, async move {
        let stream = tokio::net::TcpStream::connect(&connect_addr)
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

    std::fs::write(args.out.join("expected_body.bin"), expected.as_ref())
        .expect("expected_body.bin");
    let client_log = format!(
        "fragments={} max_slices={} representation_before={} transport_wire_variant={} \
         body_bytes={} declared_content_length={} body_sha256={} oracle_sha256={} status={}\n",
        args.fragments,
        max_slices,
        representation_before,
        transport_wire_variant,
        body_len,
        expected_len,
        body_sha256,
        oracle_sha256,
        response_status.as_u16(),
    );
    std::fs::write(args.out.join("client.log"), &client_log).expect("client.log");
    print!("{client_log}");
    assert_eq!(response_status.as_u16(), 204, "unexpected response status");
    0
}

fn main() {
    let args = parse_args();
    std::fs::create_dir_all(&args.out).expect("out dir");
    let code = if args.serve.is_some() {
        run_server(&args)
    } else {
        run_client(&args)
    };
    std::process::exit(code);
}
