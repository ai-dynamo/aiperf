// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Contentless HTTP and WebSocket responses are errors in native profile metrics.

use crate::common::{AIPerfHarness, RunResult};
use axum::{
    Router,
    body::Bytes,
    extract::State,
    http::{StatusCode, header},
    routing::post,
};
use futures::{SinkExt, StreamExt};
use opentelemetry_proto::tonic::{
    collector::metrics::v1::ExportMetricsServiceRequest,
    common::v1::any_value::Value as AttributeValue, metrics::v1::metric::Data,
};
use prost::Message as _;
use serde_json::Value;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicUsize, Ordering},
};
use tokio_tungstenite::{accept_async, tungstenite::Message};

fn counter_total(report: &Value, name: &str) -> f64 {
    report
        .pointer(&format!("/{name}/avg"))
        .or_else(|| report.get(name))
        .and_then(Value::as_f64)
        .unwrap_or(0.0)
}

/// All-failed runs keep native diagnostics and streaming records, not final
/// summary/readiness exports. Read the authoritative error total without a
/// missing-field-as-zero fallback.
fn failed_native_report(result: &RunResult, errors: u64) -> Value {
    assert_eq!(result.exit_code, 1, "{}", result.output());
    for name in [
        "profile_export_aiperf.json",
        "profile_export_aiperf.csv",
        "profile_export_console.txt",
        ".aiperf_results_ready.json",
    ] {
        assert!(
            !result.artifacts.dir.join(name).exists(),
            "an all-failed run must not publish {name}"
        );
    }
    let report = result.artifacts.native_json();
    assert!(report["metrics"].get("request_count").is_none(), "{report}");
    assert_eq!(
        report
            .pointer("/metrics/error_request_count/series/0/stats/total")
            .and_then(Value::as_f64),
        Some(errors as f64),
        "{report}"
    );
    report
}

#[tokio::test(flavor = "multi_thread")]
async fn usage_only_chat_stream_is_an_error_not_a_success() {
    let app = Router::new().route(
        "/v1/chat/completions",
        post(|| async {
            (
                [(header::CONTENT_TYPE, "text/event-stream")],
                concat!(
                    "data: {\"object\":\"chat.completion.chunk\",",
                    "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],",
                    "\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":0,",
                    "\"total_tokens\":10}}\n\ndata: [DONE]\n\n"
                ),
            )
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind empty-response server");
    let url = format!("http://{}", listener.local_addr().expect("server address"));
    let server =
        tokio::spawn(async move { axum::serve(listener, app).await.expect("serve response") });

    let h = AIPerfHarness::new().await;
    let result = h.run(&format!(
        "--model gpt-4 --url {url} --endpoint-type chat --streaming \
         --request-count 2 --concurrency 1 --workers-max 1 \
         --export-level raw --ui simple"
    ));
    assert_ne!(
        result.exit_code, 0,
        "empty-only run must fail: {}",
        result.stderr
    );

    failed_native_report(&result, 2);
    let records = result.artifacts.raw_records();
    assert_eq!(records.len(), 2, "{records:?}");
    for record in records {
        assert_eq!(record["status"], 200, "{record}");
        // A contentless 200 carries the oracle's record-level
        // invalid-result classification, not the generic native fallback.
        assert_eq!(
            record["error"]["type"], "InvalidInferenceResultError",
            "{record}"
        );
        assert!(
            record["error"]["message"]
                .as_str()
                .expect("error message")
                .contains("No parsed content responses"),
            "{record}"
        );
        assert!(record["metrics"].get("request_count").is_none(), "{record}");
        assert!(
            record["metrics"].get("request_latency").is_none(),
            "{record}"
        );
        assert!(
            record["metrics"].get("effective_latency").is_none(),
            "{record}"
        );
    }
    server.abort();
}

/// Selecting the first empty choice must fail at content validation,
/// even when a later choice contains text. The retained 200 is transport proof.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn first_empty_completion_choice_retains_response_and_content_failure() {
    const BODY: &str = r#"{"choices":[{"text":""},{"text":"fixture answer"}]}"#;
    let requests = Arc::new(AtomicUsize::new(0));
    let observed = requests.clone();
    let app = Router::new().route(
        "/v1/completions",
        post(move || {
            let observed = observed.clone();
            async move {
                observed.fetch_add(1, Ordering::SeqCst);
                ([(header::CONTENT_TYPE, "application/json")], BODY)
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind first-choice fixture");
    let url = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let harness = AIPerfHarness::new().await;
    let result = harness.run(&format!(
        "--model gpt-4 --tokenizer builtin --url {url} --endpoint-type completions \
         --request-count 1 --concurrency 1 --workers-max 1 --isl 8 --osl 1 \
         --wait-for-model-timeout 0 --no-server-metrics --no-gpu-telemetry \
         --export-level raw --ui none"
    ));
    server.abort();
    assert_eq!(requests.load(Ordering::SeqCst), 1, "{}", result.stderr);
    assert_eq!(result.exit_code, 1, "{}", result.stderr);
    let report = failed_native_report(&result, 1);
    let records = result.artifacts.raw_records();
    assert_eq!(records.len(), 1, "{records:?}");
    let record = &records[0];
    assert_eq!(record["status"], 200, "{record}");
    assert_eq!(record["responses"][0]["text"], BODY, "{record}");
    let message = record["error"]["message"]
        .as_str()
        .expect("failure message");
    assert!(message.contains("No parsed content responses"), "{record}");
    assert!(
        !message.contains("before the native transport produced a record"),
        "{record}"
    );
    assert_eq!(
        record["error"]["type"], "InvalidInferenceResultError",
        "{record}"
    );
    assert!(record["metrics"].get("request_count").is_none(), "{record}");
    let processed = result.artifacts.jsonl();
    assert_eq!(processed[0]["error"]["message"], message);
    assert_eq!(report["errors"][0]["message"], message);
}

type CapturedOtel = Arc<Mutex<Vec<ExportMetricsServiceRequest>>>;

async fn capture_otel(State(captured): State<CapturedOtel>, body: Bytes) -> StatusCode {
    let request = ExportMetricsServiceRequest::decode(body.as_ref()).expect("decode OTLP metrics");
    captured.lock().expect("collector lock").push(request);
    StatusCode::OK
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn completed_websocket_without_content_reaches_empty_outcome_and_otel_error() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind WebSocket fixture");
    let websocket_url = format!("ws://{}", listener.local_addr().expect("WebSocket address"));
    let requests = Arc::new(AtomicUsize::new(0));
    let websocket_server = tokio::spawn(async move {
        loop {
            let (stream, _) = listener.accept().await.expect("accept WebSocket client");
            let requests = requests.clone();
            tokio::spawn(async move {
                let mut socket = accept_async(stream)
                    .await
                    .expect("upgrade WebSocket client");
                while let Some(Ok(Message::Text(payload))) = socket.next().await {
                    let request: Value = serde_json::from_str(&payload).expect("request JSON");
                    let operation_id = request["metadata"]["_aiperf_ws_operation"]
                        .as_str()
                        .expect("request operation marker");
                    let index = requests.fetch_add(1, Ordering::SeqCst);
                    let response_id = format!("response-{index}");
                    let output = if index == 0 {
                        serde_json::json!([])
                    } else {
                        serde_json::json!([{
                            "type": "message", "role": "assistant",
                            "content": [{"type": "output_text", "text": "ok"}]
                        }])
                    };
                    for event in [
                        serde_json::json!({
                            "type": "response.created",
                            "response": {
                                "id": response_id,
                                "metadata": {"_aiperf_ws_operation": operation_id}
                            }
                        }),
                        serde_json::json!({
                            "type": "response.completed",
                            "response": {
                                "id": response_id,
                                "status": "completed",
                                "output": output,
                                "usage": {
                                    "input_tokens": 8,
                                    "output_tokens": if index == 0 { 5 } else { 1 }
                                }
                            }
                        }),
                    ] {
                        socket
                            .send(Message::Text(event.to_string().into()))
                            .await
                            .expect("send WebSocket response");
                    }
                }
            });
        }
    });

    let captured: CapturedOtel = Arc::new(Mutex::new(Vec::new()));
    let collector = Router::new()
        .route("/v1/metrics", post(capture_otel))
        .with_state(captured.clone());
    let collector_listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind OTLP collector");
    let collector_url = format!(
        "http://{}",
        collector_listener.local_addr().expect("collector address")
    );
    let collector_server = tokio::spawn(async move {
        axum::serve(collector_listener, collector)
            .await
            .expect("serve OTLP collector");
    });

    let harness = AIPerfHarness::new().await;
    let config_path = harness.artifact_path().join("empty-websocket.yaml");
    let config = format!(
        r#"schemaVersion: "2.0"
benchmark:
  model: gpt-4
  endpoint:
    urls: ["{websocket_url}"]
    path: /v1/responses
    type: responses
    streaming: true
    useServerTokenCount: true
    waitForModelTimeout: 0.0
  dataset:
    type: synthetic
    entries: 2
    prompts:
      isl: 8
      osl: 1
  phases:
    - name: profiling
      type: concurrency
      requests: 2
      concurrency: 1
  artifacts:
    raw: true
    records: [jsonl]
  gpuTelemetry: {{enabled: false}}
  serverMetrics: {{enabled: false}}
  otel:
    metricsUrl: "{collector_url}/v1/metrics"
    maxBatchRecords: 1
  transport:
    type: websocket
  runtime:
    ui: none
"#
    );
    std::fs::write(&config_path, config).expect("write WebSocket profile config");
    let result = harness.run(&format!("--config {}", config_path.display()));
    assert!(
        result.success(),
        "profile failed:\nstdout: {}\nstderr: {}",
        result.stdout,
        result.stderr
    );

    let report = result.artifacts.json();
    assert_eq!(counter_total(&report, "request_count"), 1.0, "{report}");
    assert_eq!(
        counter_total(&report, "error_request_count"),
        1.0,
        "{report}"
    );
    let records = result.artifacts.raw_records();
    assert_eq!(records.len(), 2, "{records:?}");
    let empty = records
        .iter()
        .find(|record| {
            record["responses"].as_array().is_some_and(|responses| {
                responses.iter().any(|response| {
                    response["text"]
                        .as_str()
                        .and_then(|text| serde_json::from_str::<Value>(text).ok())
                        .is_some_and(|event| {
                            event
                                .pointer("/response/output")
                                .and_then(Value::as_array)
                                .is_some_and(Vec::is_empty)
                                && event.pointer("/response/usage/output_tokens")
                                    == Some(&Value::from(5))
                        })
                })
            })
        })
        .expect("one completed response has no content");
    assert_eq!(empty["status"], 101, "{empty}");
    assert_eq!(
        empty["metadata"]["actual_transport_route"], "websocket",
        "{empty}"
    );
    assert!(
        empty["error"].is_null(),
        "transport completed without error: {empty}"
    );
    assert!(empty["metrics"].get("request_count").is_none(), "{empty}");
    assert!(empty["metrics"].get("request_latency").is_none(), "{empty}");

    let requests = captured.lock().expect("collector lock");
    let mut saw_empty_error = false;
    let mut saw_success = false;
    for metric in requests
        .iter()
        .flat_map(|request| &request.resource_metrics)
        .flat_map(|resource| &resource.scope_metrics)
        .flat_map(|scope| &scope.metrics)
        .filter(|metric| metric.name == "gen_ai.client.operation.duration")
    {
        let Some(Data::Histogram(histogram)) = &metric.data else {
            panic!("duration must be an OTLP histogram: {metric:?}");
        };
        for point in &histogram.data_points {
            let error_type = point
                .attributes
                .iter()
                .find(|attribute| attribute.key == "error.type")
                .and_then(|attribute| attribute.value.as_ref())
                .and_then(|value| value.value.as_ref())
                .and_then(|value| match value {
                    AttributeValue::StringValue(value) => Some(value.as_str()),
                    _ => None,
                });
            let has_error = point
                .attributes
                .iter()
                .find(|attribute| attribute.key == "aiperf.has_error")
                .and_then(|attribute| attribute.value.as_ref())
                .and_then(|value| value.value.as_ref())
                .and_then(|value| match value {
                    AttributeValue::BoolValue(value) => Some(*value),
                    _ => None,
                });
            saw_empty_error |= error_type == Some("_OTHER") && has_error == Some(true);
            saw_success |= error_type.is_none() && has_error == Some(false);
        }
    }
    assert!(
        saw_empty_error,
        "missing Empty OTLP error labels: {requests:?}"
    );
    assert!(
        saw_success,
        "missing successful OTLP duration: {requests:?}"
    );
    websocket_server.abort();
    collector_server.abort();
}
