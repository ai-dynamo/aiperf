// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native mock WebSocket routes, accounting, and capture proofs.

use aiperf_mock_server::config::{WebSocketControl, WebSocketScenario};
use aiperf_mock_server::{AppState, MockServerConfig, build_router};
use axum::body::{Body, to_bytes};
use axum::http::{Request, StatusCode};
use futures::{SinkExt, StreamExt};
use serde_json::Value;
use std::sync::Arc;
use tokio_tungstenite::tungstenite::Message as ClientMessage;
use tokio_tungstenite::{WebSocketStream, connect_async};
use tower::ServiceExt;

async fn capture_snapshot(state: &Arc<AppState>) -> Vec<Value> {
    let response = build_router(state.clone())
        .oneshot(
            Request::builder()
                .uri("/mock/websocket/captures")
                .body(Body::empty())
                .expect("capture request is valid"),
        )
        .await
        .expect("capture response");
    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), 32 * 1024 * 1024)
        .await
        .expect("capture metadata stays within the bounded fixture budget");
    serde_json::from_slice(&body).expect("capture response is a metadata array")
}

type ClientSocket = WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>;

struct TestServer {
    address: std::net::SocketAddr,
    state: Arc<AppState>,
    task: tokio::task::JoinHandle<()>,
}

impl TestServer {
    async fn start(config: MockServerConfig) -> Self {
        let state = AppState::build(config).expect("mock-server state builds");
        let router = build_router(state.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind test listener");
        let address = listener.local_addr().expect("test listener address");
        let task = tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });
        Self {
            address,
            state,
            task,
        }
    }

    async fn connect(&self, path: &str) -> ClientSocket {
        let url = format!("ws://{}{path}", self.address);
        connect_async(url).await.expect("upgrade mock route").0
    }

    async fn wait_for_captures(&self, count: usize) -> Vec<Value> {
        for _ in 0..100 {
            let captures = capture_snapshot(&self.state).await;
            if captures.len() >= count {
                return captures;
            }
            tokio::time::sleep(std::time::Duration::from_millis(1)).await;
        }
        capture_snapshot(&self.state).await
    }

    async fn wait_for_request_total(&self, endpoint: &str, status: &str, expected: u64) {
        for _ in 0..100 {
            let actual = self
                .state
                .recorder
                .metrics
                .aiperf
                .REQUESTS_TOTAL
                .with_label_values(&[endpoint, "POST", status])
                .get();
            if actual == expected {
                return;
            }
            tokio::time::sleep(std::time::Duration::from_millis(1)).await;
        }
    }
}

impl Drop for TestServer {
    fn drop(&mut self) {
        self.task.abort();
    }
}

async fn send_json(socket: &mut ClientSocket, payload: &str) {
    socket
        .send(ClientMessage::Text(payload.into()))
        .await
        .expect("send mock request event");
}

async fn read_json_event(socket: &mut ClientSocket, expected_type: &str) -> Value {
    while let Some(message) = socket.next().await {
        let message = message.expect("read mock response");
        let ClientMessage::Text(payload) = message else {
            continue;
        };
        let event: Value = serde_json::from_str(&payload).expect("mock output is JSON");
        if event["type"] == expected_type {
            return event;
        }
    }
    panic!("socket ended before {expected_type}");
}

async fn answer_server_close(socket: &mut ClientSocket) {
    while let Some(message) = socket.next().await {
        match message.expect("read server close") {
            ClientMessage::Close(_) => {
                socket.flush().await.expect("flush reciprocal close");
                return;
            }
            _ => continue,
        }
    }
    panic!("socket ended before server close");
}

#[tokio::test]
async fn realtime_wire_requires_commit_and_done_only_carries_terminal_content() {
    let server = TestServer::start(MockServerConfig {
        websocket_mode: aiperf_mock_server::config::WebSocketMode::Realtime,
        websocket_scenario: WebSocketScenario::DoneOnly,
        websocket_content_events: 0,
        websocket_first_content_delay_ms: 0.0,
        websocket_content_interval_ms: 0.0,
        no_tokenizer: true,
        ..MockServerConfig::default()
    })
    .await;

    let mut rejected = server.connect("/mock/websocket/realtime").await;
    send_json(&mut rejected, r#"{"type":"session.update"}"#).await;
    send_json(&mut rejected, r#"{"type":"response.create"}"#).await;
    let error = read_json_event(&mut rejected, "error").await;
    assert!(
        error["error"]["message"]
            .as_str()
            .is_some_and(|message| message.contains("committed input"))
    );
    answer_server_close(&mut rejected).await;

    let mut socket = server.connect("/mock/websocket/realtime").await;
    send_json(
        &mut socket,
        r#"{"type":"input_audio_buffer.append","audio":"AAE="}"#,
    )
    .await;
    send_json(&mut socket, r#"{"type":"input_audio_buffer.commit"}"#).await;
    send_json(&mut socket, r#"{"type":"response.create"}"#).await;
    let done = read_json_event(&mut socket, "response.done").await;
    assert_eq!(done["response"]["status"], "completed");
    assert_eq!(done["response"]["output"][0]["content"][0]["text"], "mock");
    assert_eq!(done["response"]["usage"]["output_tokens"], 1);

    let endpoint = "mock_websocket_realtime";
    server.wait_for_request_total(endpoint, "500", 1).await;
    server.wait_for_request_total(endpoint, "200", 1).await;
    assert_eq!(
        server
            .state
            .recorder
            .metrics
            .aiperf
            .REQUESTS_TOTAL
            .with_label_values(&[endpoint, "POST", "500"])
            .get(),
        1
    );
    assert_eq!(
        server
            .state
            .recorder
            .metrics
            .aiperf
            .REQUESTS_TOTAL
            .with_label_values(&[endpoint, "POST", "200"])
            .get(),
        1
    );
}

#[tokio::test]
async fn reused_turns_wire_attributes_rejection_and_full_history_recovery() {
    let server = TestServer::start(MockServerConfig {
        websocket_mode: aiperf_mock_server::config::WebSocketMode::TurnSerialized,
        websocket_scenario: WebSocketScenario::RejectContinuation,
        websocket_first_content_delay_ms: 0.0,
        websocket_content_interval_ms: 0.0,
        no_tokenizer: true,
        ..MockServerConfig::default()
    })
    .await;
    let mut socket = server.connect("/mock/websocket/turns").await;

    send_json(
        &mut socket,
        r#"{"type":"response.create","model":"mock-model","input":[]}"#,
    )
    .await;
    let first = read_json_event(&mut socket, "response.completed").await;
    let response_id = first["response"]["id"]
        .as_str()
        .expect("completed response has an id");
    send_json(
            &mut socket,
            &format!(
                r#"{{"type":"response.create","model":"mock-model","input":[],"previous_response_id":"{response_id}"}}"#
            ),
        )
        .await;
    read_json_event(&mut socket, "response.continuation_rejected").await;
    send_json(
        &mut socket,
        r#"{"type":"response.create","model":"mock-model","input":[]}"#,
    )
    .await;
    read_json_event(&mut socket, "response.completed").await;
    socket
        .send(ClientMessage::Close(None))
        .await
        .expect("close reused connection");

    let captures = server.wait_for_captures(1).await;
    let value = serde_json::to_value(&captures[0]).expect("capture serializes");
    let requests = value["events"]
        .as_array()
        .expect("capture events are an array")
        .iter()
        .filter(|event| event["direction"] == "in" && event["event_type"] == "response.create")
        .collect::<Vec<_>>();
    assert_eq!(
        requests
            .iter()
            .map(|event| event["turn"].as_u64())
            .collect::<Vec<_>>(),
        vec![Some(1), Some(2), Some(3)]
    );
    let operation_ids = requests
        .iter()
        .filter_map(|event| event["operation_id"].as_str())
        .collect::<std::collections::BTreeSet<_>>();
    assert_eq!(operation_ids.len(), 3);
}

/// The agentic gateway (`GET /v1/responses`) must mirror the real
/// `vllm-project/agentic-api` gateway's wire shape for an unresolvable
/// `previous_response_id`: a generic `{"type":"error",...}` envelope, not
/// the mock-invented `response.continuation_rejected` used only by the
/// bespoke turn-serialized `/mock/websocket/turns` route.
#[tokio::test]
async fn agentic_unknown_continuation_emits_standard_error_envelope() {
    let server = TestServer::start(MockServerConfig {
        websocket_agentic: true,
        no_tokenizer: true,
        ..MockServerConfig::default()
    })
    .await;
    let mut socket = server.connect("/v1/responses").await;

    send_json(
            &mut socket,
            r#"{"type":"response.create","model":"mock-model","input":[],"previous_response_id":"resp_missing"}"#,
        )
        .await;
    let error = read_json_event(&mut socket, "error").await;
    assert_eq!(error["status"], 404);
    assert_eq!(error["error"]["code"], "not_found");
    assert!(
        error["error"]["message"]
            .as_str()
            .is_some_and(|message| message.contains("resp_missing"))
    );

    socket
        .send(ClientMessage::Close(None))
        .await
        .expect("close agentic connection");
}

#[tokio::test]
async fn realtime_close_before_terminal_preserves_content_and_fails_accounting() {
    let server = TestServer::start(MockServerConfig {
        websocket_mode: aiperf_mock_server::config::WebSocketMode::Realtime,
        websocket_scenario: WebSocketScenario::CloseBeforeTerminal,
        websocket_first_content_delay_ms: 0.0,
        websocket_content_interval_ms: 0.0,
        no_tokenizer: true,
        ..MockServerConfig::default()
    })
    .await;
    let mut socket = server.connect("/mock/websocket/realtime").await;
    send_json(
        &mut socket,
        r#"{"type":"input_audio_buffer.append","audio":"AAE="}"#,
    )
    .await;
    send_json(&mut socket, r#"{"type":"input_audio_buffer.commit"}"#).await;
    send_json(&mut socket, r#"{"type":"response.create"}"#).await;
    let text = read_json_event(&mut socket, "response.output_text.delta").await;
    assert_eq!(text["delta"], "mock");
    let audio = read_json_event(&mut socket, "response.output_audio.delta").await;
    assert_eq!(audio["delta"], "AAE=");
    let close = tokio::time::timeout(std::time::Duration::from_secs(5), socket.next())
        .await
        .expect("server closes after content")
        .expect("server close frame exists")
        .expect("server close frame is valid");
    assert!(matches!(close, ClientMessage::Close(_)));
    socket.flush().await.expect("flush reciprocal close");

    let endpoint = "mock_websocket_realtime";
    server.wait_for_request_total(endpoint, "500", 1).await;
    assert_eq!(
        server
            .state
            .recorder
            .metrics
            .aiperf
            .REQUESTS_TOTAL
            .with_label_values(&[endpoint, "POST", "500"])
            .get(),
        1
    );
    let captures = server.wait_for_captures(1).await;
    let capture = serde_json::to_value(&captures[0]).expect("capture serializes");
    assert_eq!(capture["close"], "clean_server_close");
    assert_eq!(
        server
            .state
            .recorder
            .metrics
            .aiperf
            .REQUESTS_IN_PROGRESS
            .with_label_values(&[endpoint])
            .get(),
        0
    );
}

#[tokio::test]
async fn wire_close_boundaries_finalize_request_accounting() {
    for (scenario, status, terminal, close) in [
        (
            WebSocketScenario::CloseBeforeTerminal,
            "500",
            None,
            "clean_server_close",
        ),
        (
            WebSocketScenario::DirtyCloseAfterTerminal,
            "200",
            Some("response.completed"),
            "dirty_transport_drop",
        ),
    ] {
        let server = TestServer::start(MockServerConfig {
            websocket_mode: aiperf_mock_server::config::WebSocketMode::TurnSerialized,
            websocket_scenario: scenario,
            websocket_first_content_delay_ms: 0.0,
            websocket_content_interval_ms: 0.0,
            no_tokenizer: true,
            ..MockServerConfig::default()
        })
        .await;
        let mut socket = server.connect("/mock/websocket/turns").await;
        send_json(
            &mut socket,
            r#"{"type":"response.create","model":"mock-model","input":[]}"#,
        )
        .await;
        if let Some(terminal) = terminal {
            read_json_event(&mut socket, terminal).await;
        } else {
            answer_server_close(&mut socket).await;
        }
        let endpoint = "mock_websocket_turns";
        let captures = server.wait_for_captures(1).await;
        server.wait_for_request_total(endpoint, status, 1).await;
        assert_eq!(
            server
                .state
                .recorder
                .metrics
                .aiperf
                .REQUESTS_TOTAL
                .with_label_values(&[endpoint, "POST", status])
                .get(),
            1
        );
        assert_eq!(
            server
                .state
                .recorder
                .metrics
                .aiperf
                .REQUESTS_IN_PROGRESS
                .with_label_values(&[endpoint])
                .get(),
            0
        );
        let value = serde_json::to_value(&captures[0]).expect("capture serializes");
        assert_eq!(value["close"], close);
    }
}

#[tokio::test]
async fn wire_enforces_message_limit_and_delivers_configured_control() {
    let limited = TestServer::start(MockServerConfig {
        websocket_mode: aiperf_mock_server::config::WebSocketMode::TurnSerialized,
        websocket_max_message_bytes: 64,
        no_tokenizer: true,
        ..MockServerConfig::default()
    })
    .await;
    let mut oversized = limited.connect("/mock/websocket/turns").await;
    oversized
        .send(ClientMessage::Text("x".repeat(65).into()))
        .await
        .expect("send oversized message");
    while let Some(message) = oversized.next().await {
        match message {
            Ok(ClientMessage::Close(_)) | Err(_) => break,
            _ => {}
        }
    }
    let captures = limited.wait_for_captures(1).await;
    let value = serde_json::to_value(&captures[0]).expect("capture serializes");
    assert_eq!(value["close"], "receive_error");

    let controlled = TestServer::start(MockServerConfig {
        websocket_mode: aiperf_mock_server::config::WebSocketMode::TurnSerialized,
        websocket_control_before_content: WebSocketControl::Ping,
        websocket_first_content_delay_ms: 0.0,
        websocket_content_interval_ms: 0.0,
        no_tokenizer: true,
        ..MockServerConfig::default()
    })
    .await;
    let mut socket = controlled.connect("/mock/websocket/turns").await;
    send_json(
        &mut socket,
        r#"{"type":"response.create","model":"mock-model","input":[]}"#,
    )
    .await;
    let mut has_ping = false;
    while let Some(message) = socket.next().await {
        match message.expect("read controlled response") {
            ClientMessage::Ping(_) => has_ping = true,
            ClientMessage::Text(payload) => {
                let event: Value = serde_json::from_str(&payload).expect("mock output is JSON");
                if event["type"] == "response.completed" {
                    break;
                }
            }
            _ => {}
        }
    }
    assert!(has_ping);
}

#[tokio::test]
async fn turns_route_upgrades_and_emits_a_completed_response() {
    use futures::SinkExt;
    use tokio_tungstenite::connect_async;
    use tokio_tungstenite::tungstenite::Message as ClientMessage;

    let config = MockServerConfig {
        websocket_mode: aiperf_mock_server::config::WebSocketMode::TurnSerialized,
        no_tokenizer: true,
        ..MockServerConfig::default()
    };
    let state = AppState::build(config).expect("mock-server state builds");
    let router = build_router(state.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind test listener");
    let address = listener.local_addr().expect("test listener address");
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });

    let url = format!("ws://{address}/mock/websocket/turns");
    let (mut socket, _) = connect_async(url).await.expect("upgrade turns route");
    socket
        .send(ClientMessage::Text(
            r#"{"type":"response.create","model":"mock-model","input":[]}"#.into(),
        ))
        .await
        .expect("send turn request");

    let mut event_types = Vec::new();
    while let Some(message) = socket.next().await {
        let message = message.expect("read mock response");
        let ClientMessage::Text(payload) = message else {
            continue;
        };
        let event: Value = serde_json::from_str(&payload).expect("mock output is JSON");
        let event_type = event["type"]
            .as_str()
            .expect("mock output has an event type")
            .to_owned();
        event_types.push(event_type.clone());
        if event_type == "response.completed" {
            break;
        }
    }
    assert_eq!(
        event_types,
        vec![
            "response.created".to_owned(),
            "response.output_text.delta".to_owned(),
            "response.completed".to_owned(),
        ]
    );
    let endpoint = "mock_websocket_turns";
    assert_eq!(
        state
            .recorder
            .metrics
            .aiperf
            .REQUESTS_TOTAL
            .with_label_values(&[endpoint, "POST", "200"])
            .get(),
        1
    );
    assert_eq!(
        state
            .recorder
            .metrics
            .aiperf
            .REQUESTS_IN_PROGRESS
            .with_label_values(&[endpoint])
            .get(),
        0
    );
    socket
        .send(ClientMessage::Close(None))
        .await
        .expect("close turns connection");
    for _ in 0..100 {
        if !capture_snapshot(&state).await.is_empty() {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(1)).await;
    }
    assert_eq!(capture_snapshot(&state).await.len(), 1);
    server.abort();
}
