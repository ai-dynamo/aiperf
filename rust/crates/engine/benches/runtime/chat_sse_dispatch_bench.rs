// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Scheduled turn-issue cost over the record-collecting HTTP SSE path.
//!
//! Each measured iteration issues one streamed chat turn through
//! [`ScheduledRuntime::issue_turn`] against a loopback server that answers with
//! a fixed number of SSE content frames, so the issuance, dispatch, record and
//! settlement path sits inside the measurement. The identical timed body runs
//! on both the baseline and the head.
//!
//! The same group carries a `ChatMessage` capture case: the 150-frame
//! stream shape with four tool calls (142 content frames plus 4 header and 4
//! argument deltas, plus role, finish and usage), whose raw payloads are the
//! shared `aiperf_core::endpoints` fixture `tests/fixtures/chat_capture_153.ndjson`,
//! issued with typed capture. It has no merge-base
//! baseline, so it is an absolute record only; the gated capture overhead is
//! measured in memory by `aiperf_core::endpoints`' `chat_capture_bench`.
//!
//! Run with:
//!
//! ```text
//! cargo bench -p aiperf-engine --bench runtime_chat_sse_dispatch_bench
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

use std::io::{Read, Write};
use std::net::TcpListener;
use std::num::NonZeroU32;
use std::rc::Rc;
use std::thread;
use std::time::Duration;

use criterion::{Criterion, criterion_group, criterion_main};
use uuid::Uuid;

use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;
use aiperf_core::dispatch::turn::{SampledSession, TurnToSend};
use aiperf_core::endpoints::{EndpointRegistry, PreparedEndpointTable, RawEndpointConfig};
use aiperf_core::model::exchange::credit::PreparedEndpointReference;
use aiperf_core::model::exchange::credit::TurnAccounting;
use aiperf_core::model::exchange::credit::TurnDataPolicy;
use aiperf_core::model::exchange::credit::TurnEndpoint;
use aiperf_core::model::exchange::endpoint_models::EndpointKey;
use aiperf_core::model::exchange::transport::ResponseCapture;
use aiperf_core::registry::registry_id::RegistryId as EndpointId;
use aiperf_workloads::multiturn::AuthoredTurnBackend;
use aiperf_workloads::scheduling::scheduled::ScheduledRuntime;
use aiperf_workloads::timing::StopConfig;

#[path = "support/scheduled_http.rs"]
mod scheduled_http;

use scheduled_http::ScheduledHttp;

/// Turns issued and settled inside each sample before timing starts, so lazy
/// initialization stays out of the measured loop.
const WARMUP_TURNS: usize = 8;

/// One loopback SSE response stream: a role frame, `frames` content frames, a
/// finish frame, a usage frame, then `[DONE]` — the exact shape the chat
/// endpoint's record path reduces.
fn sse_body(frames: usize) -> Vec<u8> {
    let mut body = String::from(
        "data: {\"id\":\"bench\",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":\"bench-model\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n",
    );
    for _ in 0..frames {
        body.push_str(
            "data: {\"id\":\"bench\",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":\"bench-model\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"x\"},\"finish_reason\":null}]}\n\n",
        );
    }
    body.push_str(
        "data: {\"id\":\"bench\",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":\"bench-model\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
    );
    body.push_str(&format!(
        "data: {{\"id\":\"bench\",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":\"bench-model\",\"choices\":[],\"usage\":{{\"prompt_tokens\":4,\"completion_tokens\":{frames},\"total_tokens\":{}}}}}\n\n",
        4 + frames
    ));
    body.push_str("data: [DONE]\n\n");
    body.into_bytes()
}

/// The loopback SSE stream for the capture case: the shared fixture's 153 raw
/// `data` payloads (role, 142 content, 8 tool deltas assembling four calls,
/// finish, usage; the same length and envelope as the 150-frame baseline stream)
/// framed as SSE, then `[DONE]`. The payload bytes are those the endpoints
/// `chat_capture_bench` decodes.
fn sse_tool_call_body() -> Vec<u8> {
    let fixture = include_str!("../../../core/tests/endpoints/fixtures/chat_capture_153.ndjson");
    let mut body = String::new();
    for payload in fixture.lines() {
        body.push_str("data: ");
        body.push_str(payload);
        body.push_str("\n\n");
    }
    body.push_str("data: [DONE]\n\n");
    body.into_bytes()
}

/// Read one complete HTTP request (headers plus the Content-Length body) and
/// discard it; the bench server answers every request identically. The body
/// must be drained: closing with unread request bytes can reset the connection
/// and turn a healthy measurement into a spurious failed dispatch.
fn read_request(stream: &mut std::net::TcpStream) {
    let mut request = Vec::new();
    let mut chunk = [0_u8; 8192];
    let mut header_end = None;
    let mut content_length = 0_usize;
    loop {
        let read = stream.read(&mut chunk).expect("read bench request");
        if read == 0 {
            break;
        }
        request.extend_from_slice(&chunk[..read]);
        if header_end.is_none()
            && let Some(end) = request.windows(4).position(|window| window == b"\r\n\r\n")
        {
            header_end = Some(end + 4);
            // The bench's own requests are small and header-ascii; a missing or
            // malformed Content-Length would stall the drain, so fail loudly.
            content_length = parse_content_length(&request[..end])
                .expect("bench request carries a Content-Length header");
        }
        if let Some(end) = header_end
            && request.len() >= end + content_length
        {
            break;
        }
    }
}

/// Extract the Content-Length value from a request's header block.
fn parse_content_length(headers: &[u8]) -> Option<usize> {
    let headers = std::str::from_utf8(headers).ok()?;
    for line in headers.split("\r\n") {
        if let Some((name, value)) = line.split_once(':')
            && name.trim().eq_ignore_ascii_case("content-length")
        {
            return value.trim().parse().ok();
        }
    }
    None
}

/// Serve exactly `requests` SSE responses on an ephemeral loopback port, one
/// connection per response, then exit. Returns the base URL and the thread.
fn spawn_sse_server(frames: usize, requests: usize) -> (String, thread::JoinHandle<()>) {
    spawn_sse_server_with_body(sse_body(frames), requests)
}

/// Serve exactly `requests` copies of `body` as SSE responses; see
/// [`spawn_sse_server`].
fn spawn_sse_server_with_body(body: Vec<u8>, requests: usize) -> (String, thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind bench SSE server");
    let address = listener.local_addr().expect("bench SSE server address");
    let server = thread::spawn(move || {
        for _ in 0..requests {
            let (mut stream, _) = listener.accept().expect("accept bench request");
            read_request(&mut stream);
            let headers = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            stream
                .write_all(headers.as_bytes())
                .expect("write bench response headers");
            stream.write_all(&body).expect("write bench response body");
        }
    });
    (format!("http://{address}"), server)
}

/// A prepared `chat` endpoint table with the streaming binding at key 0, the
/// identity every bench turn's prepared reference resolves to.
fn prepared_chat_table() -> PreparedEndpointTable {
    let endpoint = EndpointRegistry::builtin()
        .expect("builtin endpoint registry")
        .prepare(
            &EndpointId::new("chat").expect("chat endpoint id"),
            RawEndpointConfig {
                streaming: true,
                ..RawEndpointConfig::default()
            },
        )
        .expect("prepare chat endpoint");
    let mut table = PreparedEndpointTable::new();
    table.push(endpoint).expect("one binding fits");
    table
}

/// The single-turn streamed-chat fixture. `bench_turn()` runs on the measured
/// path — production constructs the turn per issue, so the bench does too;
/// this construction is part of what the gate measures. A change to
/// `TurnToSend`'s fields therefore touches only this function, so the
/// baseline and the head differ here and nowhere else in the bench.
fn bench_turn(response_capture: ResponseCapture) -> TurnToSend {
    TurnToSend {
        cache_bust: None,
        is_spawn: false,
        credit_phase: aiperf_core::model::exchange::credit::CreditPhase::Profiling,
        uuid: Uuid::new_v4(),
        effective_model: None,
        conversation_id: "bench-conversation".to_string(),
        x_correlation_id: "bench-session".to_string(),
        request_correlation_id: "bench-session".to_string(),
        turn_index: 0,
        num_turns: 1,
        input_length: 4,
        input_tokens: Some(4),
        max_output_tokens: 1024,
        max_output_tokens_authored: true,
        messages: Vec::new(),
        request_body: None,
        request_headers: aiperf_core::model::exchange::headers::HeaderList::new(),
        request_parameters: aiperf_core::model::exchange::query::QueryParams::new(),
        endpoint_path: None,
        endpoint: TurnEndpoint::Prepared(PreparedEndpointReference {
            key: EndpointKey::from_index(0),
            endpoint_id: EndpointId::new("chat").expect("chat endpoint id"),
        }),
        streaming: true,
        audio_duration_seconds: None,
        image_count: None,
        num_choices: None,
        timestamp_ms: None,
        delay_ms: None,
        trace_hash_ids: None,
        raw_token_ids: None,
        data_policy: TurnDataPolicy::ordinary(),
        response_capture,
        cancel_after_ns: None,
        url_index: None,
        deferred_body: false,
        session: SampledSession {
            conversation_id: "bench-conversation".to_string(),
            x_correlation_id: "bench-session".to_string(),
            backend: Rc::new(AuthoredTurnBackend {
                planned_turns: 1,
                is_owner_managed: false,
            }),
        },
        generate: None,
        source_kind: None,
        replay_source: None,
        agent_depth: 0,
        parent_correlation_id: None,
        root_correlation_id: None,
        accounting: TurnAccounting::Session,
        cache_bust_marker: None,
        cache_bust_target: None,
        outside_slice: false,
        slice_lane: None,
        output_token_limit_override: None,
        current_turn_boundary: None,
    }
}

/// Issue one turn through the scheduled runtime and await its settlement.
///
/// Asserts the turn completed: a failed dispatch settles through the same
/// callback and would otherwise be timed as a success.
async fn issue_and_settle(runtime: &Rc<ScheduledRuntime>, clock: &Rc<dyn Clock>) {
    let (settled, wait) = tokio::sync::oneshot::channel();
    let issued = runtime.issue_turn(
        bench_turn(ResponseCapture::Auto),
        clock.now_ns(),
        None,
        Box::new(move |_credit, outcome| {
            let _ = settled.send(outcome.terminal);
            Box::pin(async {})
        }),
    );
    assert!(issued, "the unbounded bench runtime never refuses a turn");
    let terminal = wait.await.expect("the settlement callback always runs");
    assert_eq!(
        terminal,
        aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed,
        "a measured turn must complete; a failure settles through the same callback"
    );
}

/// Issue one `ChatMessage`-capture turn and await its settlement.
///
/// Asserts the turn completed and that the settled outcome carries a validated
/// message with four tool calls: a failed or fast-failed capture settles
/// through the same callback and would otherwise be timed as a success.
async fn issue_and_settle_capture(
    runtime: &Rc<ScheduledRuntime>,
    clock: &Rc<dyn Clock>,
    capture: ResponseCapture,
) {
    let (settled, wait) = tokio::sync::oneshot::channel();
    let issued = runtime.issue_turn(
        bench_turn(capture),
        clock.now_ns(),
        None,
        Box::new(move |_credit, outcome| {
            let _ = settled.send((outcome.terminal, outcome.chat_capture.clone()));
            Box::pin(async {})
        }),
    );
    assert!(issued, "the unbounded bench runtime never refuses a turn");
    let (terminal, chat_capture) = wait.await.expect("the settlement callback always runs");
    assert_eq!(
        terminal,
        aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed,
        "a measured capture turn must complete"
    );
    let chat_capture = chat_capture.expect("ChatMessage turns settle with a capture");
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

/// Explicit allocation envelopes for the benchmark fixture.
fn bench_chat_capture() -> ResponseCapture {
    ResponseCapture::chat_message(
        NonZeroU32::new(1 << 20).expect("nonzero raw envelope"),
        NonZeroU32::new(1 << 20).expect("nonzero retained envelope"),
        None,
    )
}

/// Issue and settle `turns` streamed-chat turns back to back, returning the
/// wall time the loop took.
fn measure_turns(frames: usize, turns: usize) -> Duration {
    let tokio_runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("bench runtime");
    let local = tokio::task::LocalSet::new();
    local.block_on(&tokio_runtime, async {
        let (base_url, server) = spawn_sse_server(frames, WARMUP_TURNS + turns);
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
        for _ in 0..WARMUP_TURNS {
            issue_and_settle(&runtime, &clock).await;
        }
        let start = std::time::Instant::now();
        for _ in 0..turns {
            issue_and_settle(&runtime, &clock).await;
        }
        let elapsed = start.elapsed();
        dispatcher.shutdown(WARMUP_TURNS + turns).await;
        server
            .join()
            .expect("bench SSE server served every request");
        elapsed
    })
}

/// `measure_turns` for the four-tool-call stream issued with `ChatMessage`
/// capture; the loop body differs only by the capture assertions.
fn measure_capture_turns(turns: usize) -> Duration {
    let tokio_runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("bench runtime");
    let local = tokio::task::LocalSet::new();
    local.block_on(&tokio_runtime, async {
        let (base_url, server) =
            spawn_sse_server_with_body(sse_tool_call_body(), WARMUP_TURNS + turns);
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
        let capture = bench_chat_capture();
        for _ in 0..WARMUP_TURNS {
            issue_and_settle_capture(&runtime, &clock, capture).await;
        }
        let start = std::time::Instant::now();
        for _ in 0..turns {
            issue_and_settle_capture(&runtime, &clock, capture).await;
        }
        let elapsed = start.elapsed();
        dispatcher.shutdown(WARMUP_TURNS + turns).await;
        server
            .join()
            .expect("bench SSE server served every request");
        elapsed
    })
}

fn bench_chat_sse_dispatch(criterion: &mut Criterion) {
    let mut group = criterion.benchmark_group("chat_sse_dispatch");
    for frames in [150_usize, 1000] {
        group.bench_function(format!("streamed_chat_{frames}_frames"), |bencher| {
            bencher.iter_custom(|iters| measure_turns(frames, iters as usize));
        });
    }
    // Absolute-record case; the gated capture overhead
    // lives in aiperf_core::endpoints' `chat_capture_bench`.
    group.bench_function("chat_message_capture_150_frames_4_tool_calls", |bencher| {
        bencher.iter_custom(|iters| measure_capture_turns(iters as usize));
    });
    group.finish();
}

criterion_group! {
    name = benches;
    config = Criterion::default()
        .sample_size(100)
        .warm_up_time(Duration::from_secs(3))
        .measurement_time(Duration::from_secs(10));
    targets = bench_chat_sse_dispatch
}
criterion_main!(benches);
