// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Agent-turn dispatch cost through the request-plane session lifecycle.
//!
//! Each measured agent iteration issues one streamed chat turn through
//! [`ScheduledRuntime::issue_turn_and_wait`] — the guard-stamped,
//! oneshot-settled, natively-cancelled path the session lifecycle adds — with
//! `ChatMessage` typed capture, against a loopback SSE server answering the
//! shared 153-payload fixture (`aiperf_core::endpoints`' `chat_capture_153.ndjson`:
//! 150 data-bearing payloads — 142 content frames plus 8 tool deltas
//! assembling 4 tool calls — plus role, finish and usage control frames). The
//! paired dataset case issues a turn of the same body through
//! [`ScheduledRuntime::issue_turn`] with the `Auto` capture policy, so the
//! measured delta is exactly the session lifecycle plus the typed capture.
//!
//! This bench is absolute-only. The gate bounds the session-lifecycle
//! RESIDUAL: the median agent-vs-dataset delta
//! minus the co-measured `chat_sse_dispatch_bench` ChatMessage-vs-Auto capture
//! share under the same protocol run, at most 50 µs. The full-path delta is
//! still measured and recorded, not gated: on the request plane the
//! typed-capture share alone measures 131-162 µs, so a full-path bound would
//! measure the capture rather than the session lifecycle.
//!
//! Run with:
//!
//! ```text
//! cargo bench -p aiperf-engine --bench runtime_agent_turn_dispatch_bench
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

use std::cell::{Cell, RefCell};
use std::num::NonZeroU32;
use std::rc::Rc;
use std::time::Duration;

use criterion::{Criterion, criterion_group, criterion_main};
use tokio_util::sync::CancellationToken;

use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;
use aiperf_core::model::exchange::credit::PreparedEndpointReference;
use aiperf_core::model::exchange::credit::TurnEndpoint;
use aiperf_core::model::exchange::endpoint_models::EndpointKey;
use aiperf_core::model::exchange::transport::ResponseCapture;
use aiperf_core::model::exchange::wire::ChatDialect;
use aiperf_core::model::exchange::wire::ChatMessage;
use aiperf_core::model::exchange::wire::ChatRole;
use aiperf_core::registry::registry_id::RegistryId as EndpointId;
use aiperf_workloads::multiturn::AuthoredTurn;
use aiperf_workloads::scheduling::scheduled::ScheduledRuntime;
use aiperf_workloads::scheduling::session::SessionGuard;
use aiperf_workloads::timing::StopConfig;
use aiperf_workloads::timing::phase::SessionEnd;

#[path = "agent_turn_dispatch_bench/harness.rs"]
mod harness;
#[path = "support/scheduled_http.rs"]
mod scheduled_http;

use scheduled_http::ScheduledHttp;

use harness::{WARMUP_TURNS, issue_dataset_turn_and_settle, spawn_sse_tool_call_server};

/// Turns one bench measurement issues through its runtime.
struct BenchPlane {
    runtime: Rc<ScheduledRuntime>,
    clock: Rc<dyn Clock>,
    dispatcher: Rc<ScheduledHttp>,
    server: std::thread::JoinHandle<()>,
}

/// A prepared `chat` endpoint table with the streaming binding at key 0, the
/// identity every bench turn's prepared reference resolves to.
fn prepared_chat_table() -> aiperf_core::endpoints::PreparedEndpointTable {
    let endpoint = aiperf_core::endpoints::EndpointRegistry::builtin()
        .expect("builtin endpoint registry")
        .prepare(
            &EndpointId::new("chat").expect("chat endpoint id"),
            aiperf_core::endpoints::RawEndpointConfig {
                streaming: true,
                ..aiperf_core::endpoints::RawEndpointConfig::default()
            },
        )
        .expect("prepare chat endpoint");
    let mut table = aiperf_core::endpoints::PreparedEndpointTable::new();
    table.push(endpoint).expect("one binding fits");
    table
}

/// The bench turn's prepared chat endpoint reference.
fn chat_endpoint() -> TurnEndpoint {
    TurnEndpoint::Prepared(PreparedEndpointReference {
        key: EndpointKey::from_index(0),
        endpoint_id: EndpointId::new("chat").expect("chat endpoint id"),
    })
}

/// Explicit allocation envelopes for the benchmark fixture.
fn bench_chat_capture() -> ResponseCapture {
    ResponseCapture::chat_message(
        NonZeroU32::new(1 << 20).expect("nonzero raw envelope"),
        NonZeroU32::new(1 << 20).expect("nonzero retained envelope"),
        None,
    )
}

/// Build the measured plane: the loopback tool-call stream, a real-clock
/// runtime over the record-collecting HTTP sink.
fn build_plane(turns: usize) -> BenchPlane {
    let (base_url, server) = spawn_sse_tool_call_server(WARMUP_TURNS + turns);
    let clock: Rc<dyn Clock> = RealClock::new();
    let dispatcher = ScheduledHttp::new(clock.clone(), &base_url, prepared_chat_table);
    let runtime = aiperf_engine::kernel::native_measurement::native_scheduled_runtime(
        clock.clone(),
        clock.now_ns(),
        dispatcher.clone(),
        StopConfig::default(),
        false,
        aiperf_workloads::timing::cancellation::Phase::Profiling,
    );
    BenchPlane {
        runtime,
        clock,
        dispatcher,
        server,
    }
}

/// The authored turn content every agent iteration carries. `input_length` is
/// the previous call's server-reported usage in production; the bench's fixed
/// value only needs to sit on the measured path.
fn agent_turn(capture: ResponseCapture) -> AuthoredTurn {
    AuthoredTurn {
        endpoint: chat_endpoint(),
        request_body: None,
        request_headers: aiperf_core::model::exchange::headers::HeaderList::new(),
        effective_model: None,
        input_length: 4,
        max_output_tokens: 1024,
        is_streaming: true,
        response_capture: capture,
    }
}

/// Issue one agent turn through `issue_turn_and_wait` and await settlement.
///
/// Asserts the turn completed and its capture carries the fixture's four tool
/// calls: a failed dispatch or a fast-failed capture settles through the same
/// path and would otherwise be timed as a success.
async fn issue_agent_turn_and_settle(
    runtime: &Rc<ScheduledRuntime>,
    guard: &SessionGuard,
    cancel: &CancellationToken,
    capture: ResponseCapture,
) {
    let (_credit, outcome) = runtime
        .issue_turn_and_wait(guard, agent_turn(capture), cancel, Box::new(|_| {}))
        .await
        .expect("the unbounded bench runtime never refuses a turn");
    assert_eq!(
        outcome.terminal,
        aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed,
        "a measured agent turn must complete"
    );
    let chat_capture = outcome
        .chat_capture
        .expect("ChatMessage turns settle with a capture");
    assert!(
        chat_capture.failure.is_none(),
        "capture failed: {:?}",
        chat_capture.failure
    );
    let message = chat_capture
        .message
        .expect("a completed capture carries a validated message");
    assert_eq!(
        message.tool_calls.len(),
        4,
        "the stream carries four tool calls"
    );
}

/// Issue and settle `turns` agent turns through one long-lived session —
/// production's shape, where a session's cost is its per-turn path — and
/// return the wall time the timed loop took.
fn measure_agent_turns(turns: usize) -> Duration {
    let tokio_runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("bench runtime");
    let local = tokio::task::LocalSet::new();
    local.block_on(&tokio_runtime, async {
        let plane = build_plane(turns);
        let planned = NonZeroU32::new((WARMUP_TURNS + turns) as u32)
            .expect("the bench always plans at least the warmup turns");
        let guard = plane.runtime.open_session(planned).unwrap();
        let cancel = CancellationToken::new();
        let capture = bench_chat_capture();
        for _ in 0..WARMUP_TURNS {
            issue_agent_turn_and_settle(&plane.runtime, &guard, &cancel, capture).await;
        }
        let start = std::time::Instant::now();
        for _ in 0..turns {
            issue_agent_turn_and_settle(&plane.runtime, &guard, &cancel, capture).await;
        }
        let elapsed = start.elapsed();
        guard
            .close(SessionEnd::Finished)
            .await
            .expect("a full-length session retires cleanly");
        plane.dispatcher.shutdown(WARMUP_TURNS + turns).await;
        plane
            .server
            .join()
            .expect("bench SSE server served every request");
        elapsed
    })
}

/// Issue and settle `turns` dataset turns of the same body through
/// `issue_turn`, returning the wall time the timed loop took.
fn measure_dataset_turns(turns: usize) -> Duration {
    let tokio_runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("bench runtime");
    let local = tokio::task::LocalSet::new();
    local.block_on(&tokio_runtime, async {
        let plane = build_plane(turns);
        for _ in 0..WARMUP_TURNS {
            issue_dataset_turn_and_settle(&plane.runtime, &plane.clock).await;
        }
        let start = std::time::Instant::now();
        for _ in 0..turns {
            issue_dataset_turn_and_settle(&plane.runtime, &plane.clock).await;
        }
        let elapsed = start.elapsed();
        plane.dispatcher.shutdown(WARMUP_TURNS + turns).await;
        plane
            .server
            .join()
            .expect("bench SSE server served every request");
        elapsed
    })
}

fn bench_agent_turn_dispatch(criterion: &mut Criterion) {
    let mut group = criterion.benchmark_group("agent_turn_dispatch");
    group.bench_function("dataset_turn_150_frames", |bencher| {
        bencher.iter_custom(|iters| measure_dataset_turns(iters as usize));
    });
    group.bench_function(
        "agent_turn_chat_capture_150_frames_4_tool_calls",
        |bencher| {
            bencher.iter_custom(|iters| measure_agent_turns(iters as usize));
        },
    );
    group.finish();
}

// --------------------------------------------------------------------------
// Body assembly at the default
// history_bytes cap through `build_message_body_from_wire_parts`, p99 <= 3 ms
// on the worker thread. Absolute-only.
// --------------------------------------------------------------------------

/// The default history-content cap (`min(8 MiB, 8 B x context_tokens)`, and
/// no context window is set here).
const HISTORY_CAP_BYTES: usize = 8 * 1024 * 1024;
/// The fixed p99 acceptance bound for one body assembly at the cap.
const BODY_ASSEMBLY_P99_NS: u64 = 3_000_000;
/// One message's content size in the bench history (64 messages x 128 KiB).
const MESSAGE_CONTENT_BYTES: usize = 128 * 1024;

/// Build the request-wire messages of a history charged at the default cap.
/// The bench measures assembly, so the wires are built once, outside the
/// timed loop.
fn body_history_wires() -> Vec<bytes::Bytes> {
    let content = "x".repeat(MESSAGE_CONTENT_BYTES);
    let count = HISTORY_CAP_BYTES / MESSAGE_CONTENT_BYTES;
    (0..count)
        .map(|_| {
            let message = ChatMessage {
                role: ChatRole::Assistant,
                content: Some(content.clone()),
                tool_calls: vec![],
                tool_call_id: None,
                reasoning: None,
            };
            let mut wire = bytes::BytesMut::new();
            message.write_request_wire(ChatDialect::OpenAi, false, &mut wire);
            wire.freeze()
        })
        .collect()
}

/// The body-assembly case: one assembly per measured call at the default
/// history cap, with the per-call times collected for the p99 gate.
fn bench_body_assembly(criterion: &mut Criterion) {
    let messages = body_history_wires();
    let override_inner = bytes::Bytes::from_static(
        br#""model":"bench-model","stream":true,"max_completion_tokens":4096"#,
    );
    let times = RefCell::new(Vec::new());
    let selected = Cell::new(false);
    let mut group = criterion.benchmark_group("agent_body_assembly");
    group.bench_function("at_default_history_cap_8mib", |bencher| {
        selected.set(true);
        bencher.iter_custom(|iters| {
            let mut total = Duration::ZERO;
            for _ in 0..iters {
                let start = std::time::Instant::now();
                let body =
                    aiperf_core::segment_store::materialize::build_message_body_from_wire_parts(
                        &messages,
                        &override_inner,
                    );
                std::hint::black_box(&body);
                let elapsed = start.elapsed();
                total += elapsed;
                times.borrow_mut().push(elapsed.as_nanos() as u64);
            }
            total
        });
    });
    group.finish();
    // Criterion does not invoke filtered cases (including --list). Keep the
    // nonempty-sample assertion and timing gate intact whenever this case ran.
    if !selected.get() {
        return;
    }
    let mut samples = times.borrow().clone();
    samples.sort_unstable();
    assert!(!samples.is_empty(), "the bench measured at least one call");
    let p99 = samples[(samples.len() * 99).div_ceil(100) - 1];
    let median = samples[samples.len() / 2];
    // This line is the acceptance record: the case name and its inputs exist
    // only in this bench's source.
    println!(
        "body_assembly case=at_default_history_cap_8mib history_content_bytes={HISTORY_CAP_BYTES} calls={} median_ns={median} p99_ns={p99} threshold_ns={BODY_ASSEMBLY_P99_NS}",
        samples.len()
    );
    assert!(
        p99 <= BODY_ASSEMBLY_P99_NS,
        "fixed body-assembly p99 bound exceeded: {p99} ns > {BODY_ASSEMBLY_P99_NS} ns"
    );
}

criterion_group! {
    name = benches;
    config = Criterion::default()
        .sample_size(100)
        .warm_up_time(Duration::from_secs(3))
        .measurement_time(Duration::from_secs(10));
    targets = bench_agent_turn_dispatch, bench_body_assembly
}
criterion_main!(benches);
