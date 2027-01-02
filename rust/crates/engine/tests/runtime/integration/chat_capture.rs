// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Typed capture through the public record-collecting transport, with raw record inspection.

use std::num::NonZeroU32;
use std::rc::Rc;

use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;
use aiperf_core::endpoints::{EndpointRegistry, PreparedEndpointTable, RawEndpointConfig};
use aiperf_core::model::exchange::credit::PreparedEndpointReference;
use aiperf_core::model::exchange::credit::TurnDataPolicy;
use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
use aiperf_core::model::exchange::dispatch::RequestObserver;
use aiperf_core::model::exchange::measure::FinishReason;
use aiperf_core::model::exchange::measure::Response;
use aiperf_core::model::exchange::transport::ResponseCapture;
use aiperf_core::model::metrics::{MetricsConfig, Phase};
use aiperf_core::request_execution::dispatch::{
    DispatchResult, Dispatcher, IngestDemand, OperationControlPolicy, PendingRequestReport,
    PreparedEndpointBinding, PreparedTurn, ReadyRequestReport, ReportDemand, Request,
};
use aiperf_core::request_execution::measure::{complete_request_report, freeze_request_report};
use aiperf_core::segment_store::body_plan::RequestBody;
use aiperf_engine::transports::http::sink::TransportSink;
use bytes::Bytes;
use serde_json::{Value, json};
use {
    aiperf_core::model::metrics::observer_metadata::RequestMetricMetadata,
    aiperf_results::metrics::observer::NativeMetricsObserver,
};

fn prepared(
    base: &str,
    endpoint_id: &str,
    config: RawEndpointConfig,
) -> (TransportSink, PreparedEndpointReference, Rc<dyn Clock>) {
    let clock: Rc<dyn Clock> = RealClock::new();
    let endpoint_id = aiperf_core::registry::EndpointId::new(endpoint_id).unwrap();
    let endpoint = EndpointRegistry::builtin()
        .unwrap()
        .prepare(&endpoint_id, config)
        .unwrap();
    let mut table = PreparedEndpointTable::new();
    let key = table.push(endpoint).unwrap();
    let sink = TransportSink::new_multi_configured(
        clock.clone(),
        clock.now_ns(),
        &[base.to_string()],
        "m",
        Default::default(),
    )
    .unwrap()
    .with_prepared_endpoints(Rc::new(table));
    sink.set_retain_raw_responses(true);
    (sink, PreparedEndpointReference { key, endpoint_id }, clock)
}

fn turn(
    endpoint: PreparedEndpointReference,
    capture: ResponseCapture,
    is_final_turn: bool,
) -> PreparedTurn {
    PreparedTurn {
        parent_correlation_id: None,
        is_spawn: false,
        runtime_session_id: "capture-proof".to_owned(),
        responses_continuation_keys: None,
        request: Request {
            uuid: uuid::Uuid::new_v4(),
            input_length: 2,
            max_output_tokens: 64,
            prompt_text: None,
            body: Some(RequestBody::Wire(Bytes::from(
                serde_json::to_vec(&json!({
                    "model": "m",
                    "stream": true,
                    "stream_options": { "include_usage": true },
                    "messages": [{ "role": "user", "content": "call bash" }],
                    "max_tokens": 64,
                    "tools": [{
                        "type": "function",
                        "function": {
                            "name": "bash",
                            "parameters": {
                                "type": "object",
                                "properties": { "command": { "type": "string" } }
                            }
                        }
                    }]
                }))
                .unwrap(),
            ))),
            headers: Default::default(),
            parameters: Default::default(),
            endpoint_path: None,
            streaming: true,
            x_correlation_id: Some("capture-proof".to_owned()),
            is_final_turn,
            response_capture: capture,
            cancel_after_ns: None,
            url_index: None,
            image_count: Some(0),
            num_choices: None,
            recorded_api_time_ns: None,
            recorded_ttft_ns: None,
            current_turn_boundary: None,
            asks_for_one_token: false,
        },
        model: "m".to_owned(),
        endpoint: PreparedEndpointBinding::Prepared(endpoint),
        endpoint_aware: true,
        allows_response_chaining: true,
        data_policy: TurnDataPolicy::ordinary(),
        deferred: None,
    }
}

async fn collect_report(
    sink: &TransportSink,
    request: PreparedTurn,
    observer: &NativeMetricsObserver,
) -> (DispatchResult, ReadyRequestReport) {
    let mut pending = PendingRequestReport::new(
        request.request.uuid,
        ReportDemand {
            ingest: IngestDemand::Snapshot,
            raw_exchange: true,
            response_capture: false,
        },
        OperationControlPolicy {
            context_overflow_substrings: std::sync::Arc::from([]),
            classify_context_overflow:
                aiperf_workloads::agentx::scenario::is_context_overflow_response,
        },
    );
    pending.data_policy = Some(request.data_policy);
    let PreparedEndpointBinding::Prepared(endpoint) = &request.endpoint;
    pending.prepared_endpoint = Some(endpoint.clone());
    let result = sink
        .dispatch_collect_streaming(request, observer, &|_| {}, None, &mut pending)
        .await
        .unwrap();
    let settlement = pending.settlement.expect("original HTTP terminal");
    sink.finalize_dispatch_report(&mut pending, settlement)
        .unwrap();
    freeze_request_report(observer, &mut pending, settlement).unwrap();
    let ready = complete_request_report(observer, &mut pending)
        .await
        .unwrap();
    (result, ready)
}

#[tokio::test]
#[ignore = "requires an explicitly started native mock with tool-call-rate=1, bash and command=true"]
async fn mock_server_streamed_tool_call_turn_inspects_standard_raw_record() {
    let base = std::env::var("AIPERF_RAW_CAPTURE_MOCK_URL")
        .expect("proof requires AIPERF_RAW_CAPTURE_MOCK_URL; absence is not a pass");
    tokio::task::LocalSet::new()
        .run_until(async {
            let (sink, endpoint, clock) = prepared(
                &base,
                "chat",
                RawEndpointConfig {
                    streaming: true,
                    ..Default::default()
                },
            );
            let observer = NativeMetricsObserver::new(clock.clone(), 0, MetricsConfig::default());
            let request = turn(
                endpoint,
                ResponseCapture::chat_message(
                    NonZeroU32::new(1 << 20).unwrap(),
                    NonZeroU32::new(4096).unwrap(),
                    None,
                ),
                true,
            );
            let uuid = request.request.uuid;
            observer.register_metadata(
                uuid,
                RequestMetricMetadata {
                    phase: Phase::Profiling,
                    ..Default::default()
                },
            );
            observer.on_arrival(uuid, clock.now_ns(), 2, 64);
            let (collected, ready) = collect_report(&sink, request, &observer).await;
            let exchange = ready
                .exchange
                .expect("requested original raw HTTP exchange");
            assert_eq!(collected.outcome.terminal, ReplayTerminalStatus::Completed);
            assert_eq!(exchange.record.status, Some(200));
            assert!(exchange.record.error.is_none());
            let capture = collected.outcome.chat_capture.as_ref().unwrap();
            assert_eq!(capture.failure, None);
            assert_eq!(capture.finish, Some(FinishReason::ToolCalls));
            let message = capture.message.as_ref().unwrap();
            assert_eq!(message.tool_calls.len(), 1);
            let call = &message.tool_calls[0];
            assert_eq!(call.function.name, "bash");
            assert_eq!(
                serde_json::from_str::<Value>(&call.function.arguments).unwrap(),
                json!({"command":"true"})
            );
            assert_eq!(
                capture.history_content_bytes,
                (message.content.as_deref().map_or(0, str::len) + call.function.arguments.len())
                    as u64
            );
            let mut raw_id = None;
            let mut content = String::new();
            let mut arguments = String::new();
            let mut tool_frames = 0;
            for response in &exchange.record.responses {
                let Response::Sse(frame) = response else {
                    panic!("streaming mock must emit SSE")
                };
                if frame.is_done() {
                    continue;
                }
                let Some(data) = frame.data() else { continue };
                let value: Value = serde_json::from_str(&data).unwrap();
                if let Some(part) = value["choices"][0]["delta"]["content"].as_str() {
                    content.push_str(part);
                }
                if let Some(calls) = value["choices"][0]["delta"]["tool_calls"].as_array() {
                    tool_frames += 1;
                    for delta in calls {
                        assert_eq!(delta["index"], json!(0));
                        if let Some(id) = delta["id"].as_str() {
                            raw_id = Some(id.to_owned());
                        }
                        if let Some(part) = delta["function"]["arguments"].as_str() {
                            arguments.push_str(part);
                        }
                    }
                }
            }
            assert!(
                tool_frames >= 2,
                "must exercise streamed argument assembly, not a full-message shortcut"
            );
            assert_eq!(raw_id.as_deref(), Some(call.id.as_str()));
            assert_eq!(arguments, call.function.arguments);
            assert_eq!(content, message.content.as_deref().unwrap_or_default());
            assert_eq!(
                capture.history_content_bytes,
                (content.len() + arguments.len()) as u64
            );
            let record = ready
                .ingest
                .expect("requested completed native record snapshot");
            assert!(!record.errored);
            assert!(
                record
                    .usage
                    .completion_tokens
                    .is_some_and(|tokens| tokens > 0)
            );
            println!(
                "S3B_MOCK_RAW_RECORD {}",
                serde_json::to_string(&record).unwrap()
            );
            println!(
                "S3B_MOCK_CAPTURE {}",
                serde_json::to_string(message).unwrap()
            );
        })
        .await;
}

#[tokio::test]
async fn auto_preserves_chat_anthropic_sglang_and_template_assistant_values() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for (id, frames, expected) in [
                (
                    "chat",
                    vec![json!({
                        "object": "chat.completion.chunk",
                        "choices": [{
                            "index": 0,
                            "delta": {"content": "x"},
                            "finish_reason": "stop"
                        }]
                    })],
                    Some(json!({"role": "assistant", "content": "x"})),
                ),
                (
                    "messages",
                    vec![json!({
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {"type": "text_delta", "text": "x"}
                    })],
                    Some(json!({"role": "assistant", "content": "x"})),
                ),
                (
                    "sglang_generate",
                    vec![
                        json!({
                            "output_ids": [11],
                            "meta_info": {"prompt_tokens": 2, "completion_tokens": 1}
                        }),
                        json!({
                            "output_ids": [11, 12],
                            "meta_info": {"prompt_tokens": 2, "completion_tokens": 2}
                        }),
                    ],
                    Some(json!({"role": "assistant", "raw_token_ids": [11, 12]})),
                ),
                ("template", vec![json!({"text": "x"})], None),
            ] {
                let body = frames
                    .iter()
                    .map(|value| format!("data: {value}\n\n"))
                    .collect::<String>()
                    + "data: [DONE]\n\n";
                let app = axum::Router::new().fallback(move || {
                    let body = body.clone();
                    async move {
                        (
                            [(axum::http::header::CONTENT_TYPE, "text/event-stream")],
                            body,
                        )
                    }
                });
                let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
                let base = format!("http://{}", listener.local_addr().unwrap());
                let server = tokio::task::spawn_local(async move {
                    axum::serve(listener, app).await.unwrap();
                });
                let (sink, endpoint, clock) = prepared(
                    &base,
                    id,
                    RawEndpointConfig {
                        streaming: true,
                        template: (id == "template").then(|| "{}".to_owned()),
                        ..Default::default()
                    },
                );
                for final_turn in [false, true] {
                    let observer =
                        NativeMetricsObserver::new(clock.clone(), 0, MetricsConfig::default());
                    let request = turn(endpoint.clone(), ResponseCapture::Auto, final_turn);
                    observer.register_metadata(
                        request.request.uuid,
                        RequestMetricMetadata {
                            phase: Phase::Profiling,
                            ..Default::default()
                        },
                    );
                    observer.on_arrival(request.request.uuid, clock.now_ns(), 2, 64);
                    let (result, ready) = Box::pin(collect_report(&sink, request, &observer)).await;
                    assert!(
                        ready.exchange.is_some(),
                        "raw capture obligation is acknowledged"
                    );
                    assert!(
                        ready.ingest.is_some(),
                        "native snapshot obligation is acknowledged"
                    );
                    assert_eq!(
                        result.outcome.terminal,
                        ReplayTerminalStatus::Completed,
                        "{id}"
                    );
                    let expected = if final_turn { None } else { expected.clone() };
                    assert_eq!(
                        serde_json::to_vec(&result.outcome.model_response.assistant_message)
                            .unwrap(),
                        serde_json::to_vec(&expected).unwrap(),
                        "{id}"
                    );
                    assert!(result.outcome.chat_capture.is_none());
                }
                server.abort();
                let _ = server.await;
            }
        })
        .await;
}
