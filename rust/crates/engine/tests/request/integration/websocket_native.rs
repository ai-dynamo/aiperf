// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native socket behavior through the actual WebSocket execution sink.

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;

use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;
use aiperf_core::config::model::transport::WebSocketTransportConfig;

use aiperf_core::endpoints::{EndpointRegistry, RawEndpointConfig};
use aiperf_core::model::exchange::credit::PreparedEndpointReference;
use aiperf_core::model::exchange::credit::TurnDataPolicy;
use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
use aiperf_core::model::exchange::dispatch::RequestObserver;
use aiperf_core::model::exchange::endpoint::PreparedWsMessage;
use aiperf_core::model::exchange::endpoint::PreparedWsMessageRole;
use aiperf_core::model::exchange::endpoint::PreparedWsOperation;
use aiperf_core::model::exchange::measure::ErrorKind;
use aiperf_core::model::exchange::measure::Response;
use aiperf_core::model::exchange::measure::TurnResponseObserver;
use aiperf_core::model::exchange::query::QueryParams;
use aiperf_core::registry::EndpointId;
use aiperf_core::request_execution::dispatch::{
    DispatchResult, IngestDemand, OperationControlPolicy, PendingRequestReport,
    PreparedEndpointBinding, PreparedTurn, RawRequestExchange, ReportDemand, ReportPayload,
    RequestTokenCounts,
};
use aiperf_core::request_execution::token_accounting::RecordTokenAccounting;
use aiperf_core::segment_store::body_plan::RequestBody;
use aiperf_core::transport_http_wire::config::ClientConfig;
use aiperf_engine::request::ws_execution::integration_support::NativeWebSocketProbe;
use aiperf_engine::transport::websocket_wire::connector::connect;
use aiperf_engine::transports::http::sink::TransportSinkConfig;
use anyhow::Result;
use bytes::Bytes;
use futures::{SinkExt, StreamExt};
use serde_json::Value;
use tokio::net::TcpListener;
use tokio_tungstenite::{
    accept_async, accept_hdr_async,
    tungstenite::{Message, protocol::WebSocketConfig},
};
use url::Url;
use uuid::Uuid;

const SOCKET_ROTATION_NS: i64 = NativeWebSocketProbe::SOCKET_ROTATION_NS;

#[async_trait::async_trait(?Send)]
trait DispatchReported {
    async fn dispatch_reported(
        &self,
        turn: PreparedTurn,
        observer: &dyn RequestObserver,
        first: &dyn Fn(i64),
        responses: Option<&dyn TurnResponseObserver>,
    ) -> Result<TestDispatch>;
}

#[async_trait::async_trait(?Send)]
impl DispatchReported for NativeWebSocketProbe {
    async fn dispatch_reported(
        &self,
        turn: PreparedTurn,
        observer: &dyn RequestObserver,
        first: &dyn Fn(i64),
        responses: Option<&dyn TurnResponseObserver>,
    ) -> Result<TestDispatch> {
        let mut report = pending_report(turn.request.uuid, self.captures_raw());
        let result = self
            .dispatch(turn, observer, first, responses, &mut report)
            .await;
        if result.is_ok() {
            finish_test_report(observer, &mut report).await;
        } else {
            finish_test_counts(observer, &mut report).await;
        }
        Ok(TestDispatch {
            execution: result?,
            report,
        })
    }
}

#[test]
// The handshake callback's Err type is tungstenite's own ErrorResponse.
#[allow(clippy::result_large_err)]
fn query_merge_preserves_the_raw_upgrade_uri_and_drops_the_fragment() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("test runtime builds");
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("test listener binds");
        let address = listener.local_addr().expect("listener has an address");
        let server = tokio::task::spawn_local(async move {
            let (stream, _) = listener.accept().await.expect("server accepts client");
            let mut socket = accept_hdr_async(
                stream,
                |request: &tokio_tungstenite::tungstenite::handshake::server::Request,
                 response: tokio_tungstenite::tungstenite::handshake::server::Response| {
                    assert_eq!(
                        request.uri().path_and_query().map(|value| value.as_str()),
                        Some(
                            "/v1/responses?dup=first&mode=strict&dup=&dup=last&z=new&a=1&prefix=2+%2A~"
                        )
                    );
                    Ok(response)
                },
            )
            .await
            .expect("server upgrades client");
            let request = match socket.next().await {
                Some(Ok(Message::Text(payload))) => {
                    serde_json::from_str::<Value>(&payload).expect("request is JSON")
                }
                message => panic!("expected correlated text request, got {message:?}"),
            };
            let operation_id = request["metadata"]["_aiperf_ws_operation"]
                .as_str()
                .expect("request has an operation marker");
            for event in [
                serde_json::json!({
                    "type": "response.created",
                    "response": {
                        "id": "query-response",
                        "metadata": {"_aiperf_ws_operation": operation_id},
                    },
                }),
                serde_json::json!({
                    "type": "response.completed",
                    "response": {
                        "id": "query-response",
                        "status": "completed",
                        "output": [],
                    },
                }),
            ] {
                socket
                    .send(Message::Text(event.to_string().into()))
                    .await
                    .expect("server sends event");
            }
            while let Some(message) = socket.next().await {
                if matches!(message, Ok(Message::Close(_))) {
                    socket.flush().await.expect("server flushes Close");
                    break;
                }
            }
        });

        let url = format!(
            "ws://{address}/v1/responses?z=old&dup=first&mode=strict&dup=&dup=last&prefix=%2Fraw/#fragment"
        );
        let (sink, reference) = responses_sink(RealClock::new(), url);
        let mut turn = responses_turn(reference);
        turn.request.parameters = QueryParams::from([
            ("z", "new"),
            ("a", "1"),
            ("prefix", "2 *~"),
        ]);
        let observer = TerminalObserver::default();
        let result = sink
            .dispatch_reported(turn, &observer, &|_| {}, None)
            .await
            .expect("query-merged response completes");
        assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Completed);
        sink.shutdown_idle_sockets().await;
        server.await.expect("server observes the exact upgrade URI");
    });
}

#[test]
fn reused_responses_socket_quarantines_stale_response_before_raw_attribution() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("test runtime builds");
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("test listener binds");
        let address = listener.local_addr().expect("listener has an address");
        let server = tokio::task::spawn_local(async move {
            let (stream, _) = listener.accept().await.expect("server accepts client");
            let mut socket = accept_async(stream).await.expect("server upgrades client");
            let request = match socket.next().await {
                Some(Ok(Message::Text(payload))) => {
                    serde_json::from_str::<Value>(&payload).expect("request is JSON")
                }
                message => panic!("expected correlated text request, got {message:?}"),
            };
            let operation_id = request["metadata"]["_aiperf_ws_operation"]
                .as_str()
                .expect("request has an operation marker");
            for event in [
                serde_json::json!({
                    "type":"response.created",
                    "response":{"id":"stale","metadata":{"_aiperf_ws_operation":"previous"}},
                }),
                serde_json::json!({
                    "type":"response.output_text.delta",
                    "item_id":"stale-item",
                    "output_index":0,
                    "content_index":0,
                    "delta":"wrong",
                    "sequence_number":2,
                }),
                serde_json::json!({
                    "type":"response.completed",
                    "response":{"id":"stale","status":"completed"},
                }),
                serde_json::json!({
                    "type":"response.created",
                    "response":{"id":"current","metadata":{"_aiperf_ws_operation":operation_id}},
                }),
                serde_json::json!({
                    "type":"response.output_text.delta",
                    "item_id":"current-item",
                    "output_index":0,
                    "content_index":0,
                    "delta":"right",
                    "sequence_number":5,
                }),
                serde_json::json!({
                    "type":"response.completed",
                    "response":{
                        "id":"current",
                        "status":"completed",
                        "output":[{"content":[{"text":"right"}]}],
                    },
                }),
            ] {
                socket
                    .send(Message::Text(event.to_string().into()))
                    .await
                    .expect("server sends event");
            }
            while let Some(message) = socket.next().await {
                if matches!(message, Ok(Message::Close(_))) {
                    socket.flush().await.expect("server flushes Close");
                    break;
                }
            }
        });

        let clock: Rc<dyn Clock> = RealClock::new();
        let url = format!("ws://{address}/v1/responses");
        let cached = connect(
            &Url::parse(&url).expect("test URL is valid"),
            &aiperf_core::model::exchange::headers::HeaderList::new(),
            &ClientConfig::default(),
            WebSocketConfig::default(),
            clock.clone(),
            None,
            &aiperf_core::transport_sdk::resolver::CachingDnsResolver::default(),
        )
        .await
        .expect("cached socket upgrades");
        let (sink, reference) = responses_sink(clock, url.clone());
        let now_ns = sink.clock().now_ns();
        sink.cache_socket(
            cached,
            None,
            url,
            aiperf_core::model::exchange::headers::HeaderList::new(),
            now_ns,
            now_ns,
        );
        let observer = TerminalObserver::default();
        let result = sink
            .dispatch_reported(responses_turn(reference), &observer, &|_| {}, None)
            .await
            .expect("correlated response completes");

        assert_eq!(result.outcome.response_text, "right");
        assert_eq!(result.exchange().record.responses.len(), 3);
        assert!(
            result
                .exchange()
                .record
                .responses
                .iter()
                .all(|response| match response {
                    Response::Text(response) => !response.text.contains("stale"),
                    _ => true,
                })
        );
        assert_eq!(
            observer.0.borrow().as_slice(),
            [ReplayTerminalStatus::Completed]
        );
        server.abort();
    });
}

#[test]
fn full_metadata_capacity_bypasses_a_generic_reused_socket() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("test runtime builds");
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("test listener binds");
        let address = listener.local_addr().expect("listener has an address");
        let server = tokio::task::spawn_local(async move {
            let (stream, _) = listener
                .accept()
                .await
                .expect("server accepts cached client");
            let mut cached = accept_async(stream)
                .await
                .expect("server upgrades cached client");
            let (stream, cached_received_application) = tokio::select! {
                message = cached.next() => {
                    let received_application = match message {
                        Some(Ok(Message::Close(_))) => {
                            cached.flush().await.expect("server flushes cached Close");
                            false
                        }
                        Some(Ok(Message::Text(_))) | Some(Ok(Message::Binary(_))) => {
                            cached
                                .close(None)
                                .await
                                .expect("server closes unsafe cached exchange");
                            true
                        }
                        message => panic!("expected cached socket activity, got {message:?}"),
                    };
                    let (stream, _) = listener
                        .accept()
                        .await
                        .expect("server accepts retry client");
                    (stream, received_application)
                }
                accepted = listener.accept() => {
                    let (stream, _) = accepted.expect("server accepts fresh client");
                    (stream, false)
                }
            };
            let mut fresh = accept_async(stream)
                .await
                .expect("server upgrades fresh client");
            let request = match fresh.next().await {
                Some(Ok(Message::Text(payload))) => {
                    serde_json::from_str::<Value>(&payload).expect("request is JSON")
                }
                message => panic!("expected fresh text request, got {message:?}"),
            };
            let metadata = request["metadata"]
                .as_object()
                .expect("request metadata remains an object");
            assert_eq!(metadata.len(), 16);
            assert!(!metadata.contains_key("_aiperf_ws_operation"));
            for event in [
                serde_json::json!({
                    "type":"response.created",
                    "response":{"id":"current"},
                }),
                serde_json::json!({
                    "type":"response.output_text.delta",
                    "item_id":"current-item",
                    "output_index":0,
                    "content_index":0,
                    "delta":"right",
                    "sequence_number":2,
                }),
                serde_json::json!({
                    "type":"response.completed",
                    "response":{
                        "id":"current",
                        "status":"completed",
                        "output":[{"content":[{"text":"right"}]}],
                    },
                }),
            ] {
                fresh
                    .send(Message::Text(event.to_string().into()))
                    .await
                    .expect("server sends event");
            }
            cached_received_application
        });

        let clock: Rc<dyn Clock> = RealClock::new();
        let url = format!("ws://{address}/v1/responses");
        let cached = connect(
            &Url::parse(&url).expect("test URL is valid"),
            &aiperf_core::model::exchange::headers::HeaderList::new(),
            &ClientConfig::default(),
            WebSocketConfig::default(),
            clock.clone(),
            None,
            &aiperf_core::transport_sdk::resolver::CachingDnsResolver::default(),
        )
        .await
        .expect("cached socket upgrades");
        let (sink, reference) = responses_sink(clock, url.clone());
        let now_ns = sink.clock().now_ns();
        sink.cache_socket(
            cached,
            None,
            url,
            aiperf_core::model::exchange::headers::HeaderList::new(),
            now_ns,
            now_ns,
        );
        let observer = TerminalObserver::default();
        let result = sink
            .dispatch_reported(
                responses_turn_with_full_metadata(reference),
                &observer,
                &|_| {},
                None,
            )
            .await
            .expect("valid full-capacity metadata request completes");

        assert_eq!(result.outcome.response_text, "right");
        assert!(
            !server.await.expect("server task completes"),
            "full-capacity metadata must bypass generic pooled sockets before sending"
        );
        assert_eq!(
            observer.0.borrow().as_slice(),
            [ReplayTerminalStatus::Completed]
        );
    });
}

#[derive(Clone, Copy)]
enum RealtimeAffinityLoss {
    Rotation,
    KeepaliveExpiry,
    Eviction,
    RouteChange,
}

async fn assert_realtime_affinity_loss_is_a_failed_dispatch(loss: RealtimeAffinityLoss) {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("test listener binds");
    let address = listener.local_addr().expect("listener has an address");
    let expected_connections = match loss {
        RealtimeAffinityLoss::Rotation
        | RealtimeAffinityLoss::KeepaliveExpiry
        | RealtimeAffinityLoss::RouteChange => 2,
        RealtimeAffinityLoss::Eviction => 1,
    };
    let server = tokio::task::spawn_local(async move {
        for _ in 0..expected_connections {
            let (stream, _) = listener.accept().await.expect("server accepts client");
            tokio::task::spawn_local(async move {
                let mut socket = accept_async(stream).await.expect("server upgrades client");
                while let Some(message) = socket.next().await {
                    if matches!(message, Ok(Message::Close(_))) {
                        socket
                            .flush()
                            .await
                            .expect("server flushes reciprocal Close");
                        break;
                    }
                }
            });
        }
    });

    let clock: Rc<dyn Clock> = RealClock::new();
    let url = format!("ws://{address}/v1/realtime");
    let mut transport = TransportSinkConfig::default();
    if matches!(loss, RealtimeAffinityLoss::KeepaliveExpiry) {
        transport.client.keepalive_ns = Some(1);
    }
    let (sink, reference) = realtime_sink(clock.clone(), url.clone(), transport);
    if !matches!(loss, RealtimeAffinityLoss::Eviction) {
        let cached = connect(
            &Url::parse(&url).expect("test URL is valid"),
            &aiperf_core::model::exchange::headers::HeaderList::new(),
            &ClientConfig::default(),
            WebSocketConfig::default(),
            clock.clone(),
            None,
            &aiperf_core::transport_sdk::resolver::CachingDnsResolver::default(),
        )
        .await
        .expect("cached socket upgrades");
        let now_ns = clock.now_ns();
        let connected_ns = if matches!(loss, RealtimeAffinityLoss::Rotation) {
            now_ns.saturating_sub(SOCKET_ROTATION_NS)
        } else {
            now_ns
        };
        let retained_ns = if matches!(loss, RealtimeAffinityLoss::KeepaliveExpiry) {
            now_ns.saturating_sub(2)
        } else {
            now_ns
        };
        let cached_url = if matches!(loss, RealtimeAffinityLoss::RouteChange) {
            "ws://previous-route.invalid/v1/realtime".to_owned()
        } else {
            url.clone()
        };
        sink.cache_socket(
            cached,
            Some("session".to_owned()),
            cached_url,
            aiperf_core::model::exchange::headers::HeaderList::new(),
            connected_ns,
            retained_ns,
        );
    }
    let observer = TerminalObserver::default();
    let result = sink
        .dispatch_reported(realtime_continuation(reference), &observer, &|_| {}, None)
        .await
        .expect("lost affinity is a per-request failed dispatch");

    assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Failed);
    assert_eq!(
        result
            .exchange()
            .record
            .error
            .as_ref()
            .map(|error| error.kind),
        Some(ErrorKind::Protocol)
    );
    assert!(
        result.exchange().record.end_ns.is_some(),
        "failed record is terminal"
    );
    assert!(
        !result.exchange().request_payload.is_empty(),
        "raw failed request is retained"
    );
    assert_eq!(
        observer.0.borrow().as_slice(),
        [ReplayTerminalStatus::Failed]
    );
    sink.shutdown_idle_sockets().await;
    server
        .await
        .expect("server accepts every expected connection");
}

#[test]
fn rotated_realtime_affinity_is_a_typed_failed_dispatch() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("test runtime builds");
    tokio::task::LocalSet::new().block_on(&runtime, async {
        assert_realtime_affinity_loss_is_a_failed_dispatch(RealtimeAffinityLoss::Rotation).await;
    });
}

#[test]
fn expired_realtime_affinity_is_a_typed_failed_dispatch() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("test runtime builds");
    tokio::task::LocalSet::new().block_on(&runtime, async {
        assert_realtime_affinity_loss_is_a_failed_dispatch(RealtimeAffinityLoss::KeepaliveExpiry)
            .await;
    });
}

#[test]
fn evicted_realtime_affinity_is_a_typed_failed_dispatch() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("test runtime builds");
    tokio::task::LocalSet::new().block_on(&runtime, async {
        assert_realtime_affinity_loss_is_a_failed_dispatch(RealtimeAffinityLoss::Eviction).await;
    });
}

#[test]
fn route_changed_realtime_affinity_is_a_typed_failed_dispatch() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("test runtime builds");
    tokio::task::LocalSet::new().block_on(&runtime, async {
        assert_realtime_affinity_loss_is_a_failed_dispatch(RealtimeAffinityLoss::RouteChange).await;
    });
}

#[test]
fn content_bearing_response_populates_last_content_ns() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("test runtime builds");
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("test listener binds");
        let address = listener.local_addr().expect("listener has an address");
        let server = tokio::task::spawn_local(async move {
            let (stream, _) = listener.accept().await.expect("server accepts client");
            let mut socket = accept_async(stream).await.expect("server upgrades client");
            let request = match socket.next().await {
                Some(Ok(Message::Text(payload))) => {
                    serde_json::from_str::<Value>(&payload).expect("request is JSON")
                }
                message => panic!("expected text request, got {message:?}"),
            };
            let operation_id = request["metadata"]["_aiperf_ws_operation"]
                .as_str()
                .expect("request has an operation marker");
            for event in [
                serde_json::json!({
                    "type": "response.created",
                    "response": {"id": "r1", "metadata": {"_aiperf_ws_operation": operation_id}},
                }),
                serde_json::json!({
                    "type": "response.output_text.delta",
                    "item_id": "item-1",
                    "output_index": 0,
                    "content_index": 0,
                    "delta": "hello",
                    "sequence_number": 2,
                }),
                serde_json::json!({
                    "type": "response.completed",
                    "response": {
                        "id": "r1",
                        "status": "completed",
                        "output": [{"content": [{"text": "hello"}]}],
                    },
                }),
            ] {
                socket
                    .send(Message::Text(event.to_string().into()))
                    .await
                    .expect("server sends event");
            }
            while let Some(message) = socket.next().await {
                if matches!(message, Ok(Message::Close(_))) {
                    socket.flush().await.expect("server flushes Close");
                    break;
                }
            }
        });

        let clock: Rc<dyn Clock> = RealClock::new();
        let start_before_ns = clock.now_ns();
        let url = format!("ws://{address}/v1/responses");
        let (mut sink, reference) = responses_sink(clock, url);
        sink.set_token_accounting(Some(RecordTokenAccounting::endpoint(
            Arc::new(CharacterTokenizer),
            false,
        )));
        let observer = VisibleTokenObserver::default();
        let result = sink
            .dispatch_reported(responses_turn(reference), &observer, &|_| {}, None)
            .await
            .expect("content-bearing response completes");
        let end_after_ns = sink.clock().now_ns();

        let last_content_ns = result
            .outcome
            .last_content_ns
            .expect("content-bearing exchange must populate last_content_ns");
        assert!(
            last_content_ns >= start_before_ns,
            "last_content_ns {last_content_ns} must be >= dispatch start {start_before_ns}"
        );
        assert!(
            last_content_ns <= end_after_ns,
            "last_content_ns {last_content_ns} must be <= dispatch end {end_after_ns}"
        );
        assert_eq!(result.outcome.response_text, "hello");
        assert_eq!(observer.0.borrow().as_slice(), &[(5, 0)]);
        server.abort();
        let _ = server.await;
    });
}

#[test]
fn no_content_response_leaves_last_content_ns_none() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("test runtime builds");
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("test listener binds");
        let address = listener.local_addr().expect("listener has an address");
        let server = tokio::task::spawn_local(async move {
            let (stream, _) = listener.accept().await.expect("server accepts client");
            let mut socket = accept_async(stream).await.expect("server upgrades client");
            let request = match socket.next().await {
                Some(Ok(Message::Text(payload))) => {
                    serde_json::from_str::<Value>(&payload).expect("request is JSON")
                }
                message => panic!("expected text request, got {message:?}"),
            };
            let operation_id = request["metadata"]["_aiperf_ws_operation"]
                .as_str()
                .expect("request has an operation marker");
            // Send created + completed with no content delta — last_content_ns must stay None.
            for event in [
                serde_json::json!({
                    "type": "response.created",
                    "response": {"id": "r1", "metadata": {"_aiperf_ws_operation": operation_id}},
                }),
                serde_json::json!({
                    "type": "response.completed",
                    "response": {
                        "id": "r1",
                        "status": "completed",
                        "output": [],
                    },
                }),
            ] {
                socket
                    .send(Message::Text(event.to_string().into()))
                    .await
                    .expect("server sends event");
            }
            while let Some(message) = socket.next().await {
                if matches!(message, Ok(Message::Close(_))) {
                    socket.flush().await.expect("server flushes Close");
                    break;
                }
            }
        });

        let clock: Rc<dyn Clock> = RealClock::new();
        let url = format!("ws://{address}/v1/responses");
        let (sink, reference) = responses_sink(clock, url);
        let observer = TerminalObserver::default();
        let result = sink
            .dispatch_reported(responses_turn(reference), &observer, &|_| {}, None)
            .await
            .expect("empty response completes");

        assert_eq!(result.outcome.last_content_ns, None);
        assert_eq!(result.outcome.response_text, "");
        server.abort();
        let _ = server.await;
    });
}

#[test]
fn completed_terminal_with_non_text_output_stamps_last_content_ns() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("test runtime builds");
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("test listener binds");
        let address = listener.local_addr().expect("listener has an address");
        let server = tokio::task::spawn_local(async move {
            let (stream, _) = listener.accept().await.expect("server accepts client");
            let mut socket = accept_async(stream).await.expect("server upgrades client");
            let request = match socket.next().await {
                Some(Ok(Message::Text(payload))) => {
                    serde_json::from_str::<Value>(&payload).expect("request is JSON")
                }
                message => panic!("expected text request, got {message:?}"),
            };
            let operation_id = request["metadata"]["_aiperf_ws_operation"]
                .as_str()
                .expect("request has an operation marker");
            // A compaction turn: the completed terminal carries a compaction
            // item whose `encrypted_content` is not user-visible text, so no
            // content observation fires — but output was delivered, and the
            // content boundary must stamp at the terminal frame.
            for event in [
                serde_json::json!({
                    "type": "response.created",
                    "response": {"id": "r1", "metadata": {"_aiperf_ws_operation": operation_id}},
                }),
                serde_json::json!({
                    "type": "response.completed",
                    "response": {
                        "id": "r1",
                        "status": "completed",
                        "output": [{
                            "type": "compaction",
                            "status": "completed",
                            "encrypted_content": "compacted",
                        }],
                        "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
                    },
                }),
            ] {
                socket
                    .send(Message::Text(event.to_string().into()))
                    .await
                    .expect("server sends event");
            }
            while let Some(message) = socket.next().await {
                if matches!(message, Ok(Message::Close(_))) {
                    socket.flush().await.expect("server flushes Close");
                    break;
                }
            }
        });

        let clock: Rc<dyn Clock> = RealClock::new();
        let url = format!("ws://{address}/v1/responses");
        let (sink, reference) = responses_sink(clock, url);
        let observer = TerminalObserver::default();
        let result = sink
            .dispatch_reported(responses_turn(reference), &observer, &|_| {}, None)
            .await
            .expect("compaction response completes");

        assert!(
            result.outcome.last_content_ns.is_some(),
            "a completed terminal with output items must stamp the content boundary"
        );
        assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Completed);
        // No user-visible text was rendered from the compaction payload.
        assert_eq!(result.outcome.response_text, "");
        assert!(result.exchange().record.error.is_none());
        assert_eq!(
            observer.0.borrow().as_slice(),
            &[ReplayTerminalStatus::Completed]
        );
        server.abort();
        let _ = server.await;
    });
}

#[test]
fn failed_terminal_stamps_content_boundary_and_keeps_error_on_record() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("test runtime builds");
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("test listener binds");
        let address = listener.local_addr().expect("listener has an address");
        let server = tokio::task::spawn_local(async move {
            let (stream, _) = listener.accept().await.expect("server accepts client");
            let mut socket = accept_async(stream).await.expect("server upgrades client");
            let request = match socket.next().await {
                Some(Ok(Message::Text(payload))) => {
                    serde_json::from_str::<Value>(&payload).expect("request is JSON")
                }
                message => panic!("expected text request, got {message:?}"),
            };
            let operation_id = request["metadata"]["_aiperf_ws_operation"]
                .as_str()
                .expect("request has an operation marker");
            // Server-reported failure with empty output: the terminal frame
            // is the answer, so the content boundary stamps at the terminal
            // and the record keeps the error while the observer is told
            // Completed.
            for event in [
                serde_json::json!({
                    "type": "response.created",
                    "response": {"id": "r1", "metadata": {"_aiperf_ws_operation": operation_id}},
                }),
                serde_json::json!({
                    "type": "response.failed",
                    "response": {
                        "id": "r1",
                        "status": "error",
                        "output": [],
                        "usage": null,
                    },
                }),
            ] {
                socket
                    .send(Message::Text(event.to_string().into()))
                    .await
                    .expect("server sends event");
            }
            while let Some(message) = socket.next().await {
                if matches!(message, Ok(Message::Close(_))) {
                    socket.flush().await.expect("server flushes Close");
                    break;
                }
            }
        });

        let clock: Rc<dyn Clock> = RealClock::new();
        let url = format!("ws://{address}/v1/responses");
        let (sink, reference) = responses_sink(clock, url);
        let observer = TerminalObserver::default();
        let result = sink
            .dispatch_reported(responses_turn(reference), &observer, &|_| {}, None)
            .await
            .expect("server-reported failure still completes the exchange");

        assert!(
            result.outcome.last_content_ns.is_some(),
            "a failed terminal must stamp the content boundary so the record is not Empty"
        );
        assert_eq!(result.outcome.terminal, ReplayTerminalStatus::Completed);
        let error = result
            .exchange()
            .record
            .error
            .as_ref()
            .expect("the record carries the server-reported failure");
        assert!(
            error.message.contains("Failed"),
            "error message names the terminal status: {}",
            error.message
        );
        assert_eq!(
            observer.0.borrow().as_slice(),
            &[ReplayTerminalStatus::Completed]
        );
        server.abort();
        let _ = server.await;
    });
}

struct TestDispatch {
    execution: DispatchResult,
    report: PendingRequestReport,
}
impl std::fmt::Debug for TestDispatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.execution.fmt(f)
    }
}
impl TestDispatch {
    fn exchange(&self) -> &RawRequestExchange {
        match self.report.exchange() {
            ReportPayload::Captured(exchange) => exchange,
            state => panic!("expected captured test exchange, got {state:?}"),
        }
    }
}
impl std::ops::Deref for TestDispatch {
    type Target = DispatchResult;
    fn deref(&self) -> &Self::Target {
        &self.execution
    }
}

fn pending_report(uuid: uuid::Uuid, capture_raw: bool) -> PendingRequestReport {
    let mut report = PendingRequestReport::new(
        uuid,
        ReportDemand {
            ingest: IngestDemand::None,
            raw_exchange: capture_raw,
            response_capture: true,
        },
        OperationControlPolicy {
            context_overflow_substrings: Arc::from([]),
            classify_context_overflow:
                aiperf_workloads::agentx::scenario::is_context_overflow_response,
        },
    );
    report.data_policy = Some(aiperf_core::model::exchange::credit::TurnDataPolicy::ordinary());
    report.begin_response_capture().unwrap();
    report
}

async fn finish_test_counts(observer: &dyn RequestObserver, report: &mut PendingRequestReport) {
    let counts = match std::mem::replace(&mut report.counts, RequestTokenCounts::NotRequested) {
        RequestTokenCounts::Pending(counts) => Some(counts.resolve().await.unwrap()),
        RequestTokenCounts::Ready(counts) => Some(counts),
        RequestTokenCounts::NotRequested => None,
    };
    if let Some(counts) = counts {
        if let Some(visible) = counts.visible {
            observer.on_visible_output_tokens(report.uuid, visible.output, visible.reasoning);
        }
        if let Some(input) = counts.input {
            observer.on_input_tokens(report.uuid, input);
        }
        report.counts = RequestTokenCounts::Ready(counts);
    }
}

async fn finish_test_report(observer: &dyn RequestObserver, report: &mut PendingRequestReport) {
    finish_test_counts(observer, report).await;
    if let Some(settlement) = report.settlement {
        observer.on_terminal_at(report.uuid, settlement.terminal, settlement.at_ns);
    }
}

#[derive(Default)]
struct TerminalObserver(RefCell<Vec<ReplayTerminalStatus>>);

impl RequestObserver for TerminalObserver {
    fn on_arrival(&self, _uuid: Uuid, _at_ns: i64, _input: usize, _output: usize) {}

    fn on_admit(&self, _uuid: Uuid, _at_ns: i64, _reused: usize) {}

    fn on_token(&self, _uuid: Uuid, _at_ns: i64) {}

    fn on_terminal(&self, _uuid: Uuid, status: ReplayTerminalStatus) {
        self.0.borrow_mut().push(status);
    }
}

#[derive(Default)]
struct VisibleTokenObserver(RefCell<Vec<(usize, usize)>>);

impl RequestObserver for VisibleTokenObserver {
    fn on_arrival(&self, _uuid: Uuid, _at_ns: i64, _input: usize, _output: usize) {}

    fn on_admit(&self, _uuid: Uuid, _at_ns: i64, _reused: usize) {}

    fn on_token(&self, _uuid: Uuid, _at_ns: i64) {}

    fn on_visible_output_tokens(
        &self,
        _uuid: Uuid,
        output: Option<usize>,
        reasoning: Option<usize>,
    ) {
        self.0
            .borrow_mut()
            .push((output.unwrap_or(0), reasoning.unwrap_or(0)));
    }

    fn on_terminal(&self, _uuid: Uuid, _status: ReplayTerminalStatus) {}
}

struct CharacterTokenizer;

impl aiperf_core::model::exchange::TextTokenizer for CharacterTokenizer {
    fn encode(&self, text: &str) -> aiperf_core::model::exchange::TokenizerResult<Vec<u32>> {
        Ok(text.chars().map(u32::from).collect())
    }

    fn decode(&self, token_ids: &[u32]) -> aiperf_core::model::exchange::TokenizerResult<String> {
        Ok(token_ids
            .iter()
            .filter_map(|id| char::from_u32(*id))
            .collect())
    }

    fn bos_token_id(&self) -> Option<u32> {
        None
    }

    fn eos_token_id(&self) -> Option<u32> {
        None
    }

    fn name(&self) -> &str {
        "character-test"
    }
}

fn realtime_sink(
    clock: Rc<dyn Clock>,
    url: String,
    transport: TransportSinkConfig,
) -> (NativeWebSocketProbe, PreparedEndpointReference) {
    let endpoint_id = EndpointId::new("realtime").expect("Realtime endpoint id is valid");
    let endpoint = EndpointRegistry::builtin()
        .expect("builtin endpoints register")
        .prepare(&endpoint_id, RawEndpointConfig::default())
        .expect("Realtime endpoint prepares");
    let mut endpoints = aiperf_core::endpoints::PreparedEndpointTable::new();
    let key = endpoints
        .push(endpoint)
        .expect("Realtime endpoint is stored");
    let sink = NativeWebSocketProbe::new(
        clock,
        vec![url],
        "model".to_owned(),
        transport,
        WebSocketTransportConfig::default(),
        endpoints,
        true,
        None,
    )
    .expect("Realtime sink builds");
    (sink, PreparedEndpointReference { key, endpoint_id })
}

fn responses_sink(
    clock: Rc<dyn Clock>,
    url: String,
) -> (NativeWebSocketProbe, PreparedEndpointReference) {
    let endpoint_id = EndpointId::new("responses").expect("Responses endpoint id is valid");
    let endpoint = EndpointRegistry::builtin()
        .expect("builtin endpoints register")
        .prepare(&endpoint_id, RawEndpointConfig::default())
        .expect("Responses endpoint prepares");
    let mut endpoints = aiperf_core::endpoints::PreparedEndpointTable::new();
    let key = endpoints
        .push(endpoint)
        .expect("Responses endpoint is stored");
    let sink = NativeWebSocketProbe::new(
        clock,
        vec![url],
        "model".to_owned(),
        TransportSinkConfig::default(),
        WebSocketTransportConfig::default(),
        endpoints,
        true,
        None,
    )
    .expect("Responses sink builds");
    (sink, PreparedEndpointReference { key, endpoint_id })
}

fn responses_turn(reference: PreparedEndpointReference) -> PreparedTurn {
    let operation = PreparedWsOperation::new(
            [PreparedWsMessage::text(
                Bytes::from_static(
                    br#"{"type":"response.create","model":"model","input":[{"role":"user","content":"hi"}]}"#,
                ),
                PreparedWsMessageRole::MeasuredInput,
            )],
            None,
        );
    PreparedTurn {
        parent_correlation_id: None,
        is_spawn: false,
        runtime_session_id: "request".to_owned(),
        responses_continuation_keys: None,
        request: aiperf_core::request_execution::dispatch::Request {
            uuid: Uuid::from_u128(43),
            input_length: 1,
            max_output_tokens: 1,
            prompt_text: None,
            body: Some(RequestBody::WebSocket(Arc::new(operation))),
            headers: aiperf_core::model::exchange::headers::HeaderList::new(),
            parameters: aiperf_core::model::exchange::query::QueryParams::new(),
            endpoint_path: None,
            streaming: true,
            x_correlation_id: None,
            is_final_turn: true,
            response_capture: aiperf_core::model::exchange::transport::ResponseCapture::Auto,
            cancel_after_ns: None,
            url_index: None,
            image_count: None,
            num_choices: None,
            recorded_api_time_ns: None,
            recorded_ttft_ns: None,
            current_turn_boundary: None,
            asks_for_one_token: false,
        },
        model: "model".to_owned(),
        endpoint: PreparedEndpointBinding::Prepared(reference),
        endpoint_aware: true,
        allows_response_chaining: true,
        data_policy: TurnDataPolicy::ordinary(),
        deferred: None,
    }
}

fn responses_turn_with_full_metadata(reference: PreparedEndpointReference) -> PreparedTurn {
    let metadata = (0..16)
        .map(|index| {
            (
                format!("key-{index}"),
                Value::String(format!("value-{index}")),
            )
        })
        .collect::<serde_json::Map<_, _>>();
    let payload = serde_json::to_vec(&serde_json::json!({
        "type": "response.create",
        "model": "model",
        "input": [{"role": "user", "content": "hi"}],
        "metadata": metadata,
    }))
    .expect("full-capacity Responses request serializes");
    let operation = PreparedWsOperation::new(
        [PreparedWsMessage::text(
            Bytes::from(payload),
            PreparedWsMessageRole::MeasuredInput,
        )],
        None,
    );
    let mut turn = responses_turn(reference);
    turn.request.body = Some(RequestBody::WebSocket(Arc::new(operation)));
    turn
}

fn realtime_continuation(reference: PreparedEndpointReference) -> PreparedTurn {
    let operation = PreparedWsOperation::new(
            [
                PreparedWsMessage::text(
                    Bytes::from_static(
                        br#"{"type":"conversation.item.create","item":{"type":"message","role":"user","content":[{"type":"input_text","text":"next"}]}}"#,
                    ),
                    PreparedWsMessageRole::MeasuredInput,
                ),
                PreparedWsMessage::text(
                    Bytes::from_static(
                        br#"{"type":"response.create","response":{"modalities":["text"]}}"#,
                    ),
                    PreparedWsMessageRole::Control,
                ),
            ],
            None,
        )
        .requiring_affinity_state();
    PreparedTurn {
        parent_correlation_id: None,
        is_spawn: false,
        runtime_session_id: "session".to_owned(),
        responses_continuation_keys: None,
        request: aiperf_core::request_execution::dispatch::Request {
            uuid: Uuid::from_u128(42),
            input_length: 1,
            max_output_tokens: 1,
            prompt_text: None,
            body: Some(RequestBody::WebSocket(Arc::new(operation))),
            headers: aiperf_core::model::exchange::headers::HeaderList::new(),
            parameters: aiperf_core::model::exchange::query::QueryParams::new(),
            endpoint_path: None,
            streaming: true,
            x_correlation_id: Some("session".to_owned()),
            is_final_turn: true,
            response_capture: aiperf_core::model::exchange::transport::ResponseCapture::Auto,
            cancel_after_ns: None,
            url_index: None,
            image_count: None,
            num_choices: None,
            recorded_api_time_ns: None,
            recorded_ttft_ns: None,
            current_turn_boundary: None,
            asks_for_one_token: false,
        },
        model: "model".to_owned(),
        endpoint: PreparedEndpointBinding::Prepared(reference),
        endpoint_aware: true,
        allows_response_chaining: true,
        data_policy: TurnDataPolicy::ordinary(),
        deferred: None,
    }
}
