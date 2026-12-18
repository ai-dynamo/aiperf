// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Loopback SSE harness shared by the agent-turn dispatch bench's two cases.
//!
//! The stream body is the shared `aiperf_core::endpoints` fixture
//! `tests/fixtures/chat_capture_153.ndjson` — 150 data-bearing payloads (142
//! content frames plus 8 tool deltas assembling 4 tool calls) plus role,
//! finish and usage control frames — framed as SSE, identical in length and
//! envelope to `chat_sse_dispatch_bench`'s 150-frame baseline stream, so the
//! dataset case's body is the agent case's body byte-for-byte.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::rc::Rc;
use std::thread;

use uuid::Uuid;

use aiperf_core::clock::Clock;
use aiperf_core::dispatch::turn::{SampledSession, TurnToSend};
use aiperf_core::model::exchange::credit::PreparedEndpointReference;
use aiperf_core::model::exchange::credit::TurnAccounting;
use aiperf_core::model::exchange::credit::TurnDataPolicy;
use aiperf_core::model::exchange::credit::TurnEndpoint;
use aiperf_core::model::exchange::endpoint_models::EndpointKey;
use aiperf_core::model::exchange::transport::ResponseCapture;
use aiperf_core::registry::registry_id::RegistryId as EndpointId;
use aiperf_workloads::multiturn::AuthoredTurnBackend;
use aiperf_workloads::scheduling::scheduled::ScheduledRuntime;

/// Turns issued and settled inside each sample before timing starts, so lazy
/// initialization stays out of the measured loop.
pub const WARMUP_TURNS: usize = 8;

/// Serve exactly `requests` copies of the tool-call fixture stream on an
/// ephemeral loopback port, one connection per response, then exit. Returns
/// the base URL and the server thread.
pub fn spawn_sse_tool_call_server(requests: usize) -> (String, thread::JoinHandle<()>) {
    let fixture = include_str!("../../../../core/tests/endpoints/fixtures/chat_capture_153.ndjson");
    let mut body = String::new();
    for payload in fixture.lines() {
        body.push_str("data: ");
        body.push_str(payload);
        body.push_str("\n\n");
    }
    body.push_str("data: [DONE]\n\n");
    let body = body.into_bytes();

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

/// The dataset case's turn: the same endpoint and output budget as the agent
/// case, with the `Auto` capture policy and the endpoint-default retention.
/// `dataset_turn()` runs on the measured path — production constructs the turn
/// per issue, so the bench does too.
fn dataset_turn() -> TurnToSend {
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
        response_capture: ResponseCapture::Auto,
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

/// Issue one dataset turn through the scheduled runtime and await its
/// settlement. Asserts the turn completed: a failed dispatch settles through
/// the same callback and would otherwise be timed as a success.
pub async fn issue_dataset_turn_and_settle(runtime: &Rc<ScheduledRuntime>, clock: &Rc<dyn Clock>) {
    let (settled, wait) = tokio::sync::oneshot::channel();
    let issued = runtime.issue_turn(
        dataset_turn(),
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
