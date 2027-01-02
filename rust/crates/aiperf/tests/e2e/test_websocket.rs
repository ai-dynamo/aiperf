// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native WebSocket transport product coverage.

use crate::common;

use aiperf_mock_server::config::WebSocketMode;
use common::{AIPerfHarness, DEFAULT_MODEL, MockServerConfig};
use serde_json::Value;
use std::time::Duration;

const REQUESTS: u32 = 2;

fn response_event_types(record: &Value) -> Vec<String> {
    record["responses"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|response| response["text"].as_str())
        .filter_map(|text| serde_json::from_str::<Value>(text).ok())
        .filter_map(|event| event["type"].as_str().map(str::to_owned))
        .collect()
}

fn request_event_types(record: &Value) -> Vec<String> {
    record["payload"]["messages"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|message| message["payload"].as_str())
        .filter_map(|payload| serde_json::from_str::<Value>(payload).ok())
        .filter_map(|event| event["type"].as_str().map(str::to_owned))
        .collect()
}

fn response_texts(result: &common::RunResult) -> Vec<String> {
    result.artifacts.read_json_file("**/outputs.json")["data"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|row| row["response_text"].as_str().map(str::to_owned))
        .collect()
}

fn websocket_config(url: &str, endpoint_type: &str, path: &str) -> String {
    format!(
        "schemaVersion: \"2.0\"\n\
         benchmark:\n\
        \x20 model: {DEFAULT_MODEL}\n\
        \x20 endpoint:\n\
        \x20   urls: [\"{url}\"]\n\
        \x20   path: {path}\n\
        \x20   type: {endpoint_type}\n\
        \x20   streaming: true\n\
        \x20   waitForModelTimeout: 0.0\n\
        \x20 dataset:\n\
        \x20   type: synthetic\n\
        \x20   entries: {REQUESTS}\n\
        \x20   prompts:\n\
        \x20     isl: 8\n\
        \x20     osl: 1\n\
        \x20 phases:\n\
        \x20   - name: profiling\n\
        \x20     type: concurrency\n\
        \x20     requests: {REQUESTS}\n\
        \x20     concurrency: 1\n\
        \x20 artifacts:\n\
        \x20   raw: true\n\
        \x20   export_outputs_json: true\n\
        \x20   records: [jsonl]\n\
        \x20 gpuTelemetry: {{enabled: false}}\n\
        \x20 serverMetrics: {{enabled: false}}\n\
        \x20 transport:\n\
        \x20   type: websocket\n\
        \x20 runtime:\n\
        \x20   ui: none\n"
    )
}

fn websocket_authored_marker_config(url: &str) -> String {
    websocket_config(url, "responses", "/mock/websocket/turns").replacen(
        "    streaming: true\n",
        "    streaming: true\n    timeout: 0.5\n    extra:\n      metadata:\n        _aiperf_ws_operation: authored-value\n",
        1,
    )
}

async fn completed_websocket_captures(mock_url: &str, expected: usize) -> Vec<Value> {
    let url = format!("{mock_url}/mock/websocket/captures");
    let mut captures = Vec::new();
    for _ in 0..50 {
        captures = reqwest::get(&url)
            .await
            .expect("mock capture request succeeds")
            .json::<Vec<Value>>()
            .await
            .expect("mock captures are JSON");
        if captures.len() >= expected {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    captures
}

#[tokio::test]
async fn websocket_responses_profile_records_application_events() {
    let config = MockServerConfig {
        websocket_mode: WebSocketMode::TurnSerialized,
        websocket_content_events: 1,
        websocket_first_content_delay_ms: 20.0,
        websocket_content_interval_ms: 5.0,
        no_tokenizer: true,
        ..MockServerConfig::default()
    };
    let harness = AIPerfHarness::new_with(config).await;
    let url = harness.mock.url.replacen("http://", "ws://", 1);
    let config_path = harness.artifact_path().join("websocket-responses.yaml");
    std::fs::write(
        &config_path,
        websocket_config(&url, "responses", "/mock/websocket/turns"),
    )
    .expect("write WebSocket profile config");

    let result = harness.run(&format!("--config {}", config_path.display()));
    assert!(
        result.success(),
        "WebSocket Responses profile failed:\nstdout:\n{}\nstderr:\n{}",
        result.stdout,
        result.stderr
    );
    assert_eq!(result.artifacts.request_count(), f64::from(REQUESTS));
    assert_eq!(
        response_texts(&result),
        vec!["mock".to_owned(); REQUESTS as usize]
    );
    let records = result.artifacts.raw_records();
    assert_eq!(records.len(), REQUESTS as usize);
    for record in &records {
        assert_eq!(record["metadata"]["actual_transport_route"], "websocket");
        assert_eq!(record["status"], 101);
        assert!(record["error"].is_null());
        assert_eq!(request_event_types(record), ["response.create"]);
        let events = response_event_types(record);
        assert!(
            events
                .iter()
                .any(|event| event == "response.output_text.delta")
        );
        assert!(events.iter().any(|event| event == "response.completed"));
    }
    for record in result.artifacts.jsonl() {
        assert!(
            record["metrics"]["time_to_last_round_trip"]["value"]
                .as_f64()
                .is_some_and(|value| value > 0.0)
        );
        assert!(
            record["metrics"]["avg_round_trip_time"]["value"]
                .as_f64()
                .is_some_and(|value| value > 0.0)
        );
    }
}

#[tokio::test]
async fn websocket_session_grouped_single_turn_preserves_isolated_context() {
    let harness = AIPerfHarness::new_with(MockServerConfig {
        websocket_mode: WebSocketMode::TurnSerialized,
        websocket_content_events: 1,
        websocket_first_content_delay_ms: 1.0,
        websocket_content_interval_ms: 1.0,
        no_tokenizer: true,
        ..MockServerConfig::default()
    })
    .await;
    let dataset_path = harness.artifact_path().join("isolated.jsonl");
    std::fs::write(
        &dataset_path,
        concat!(
            "{\"session_id\":\"isolated\",\"text\":\"first question\"}\n",
            "{\"session_id\":\"isolated\",\"text\":\"second question\"}\n",
            "{\"session_id\":\"isolated\",\"text\":\"third question\"}\n",
        ),
    )
    .expect("write grouped single-turn dataset");
    let url = harness.mock.url.replacen("http://", "ws://", 1);
    let config = websocket_config(&url, "responses", "/mock/websocket/turns")
        .replace("  dataset:\n    type: synthetic\n    entries: 2\n    prompts:\n      isl: 8\n      osl: 1\n", &format!(
            "  dataset:\n    type: file\n    path: {}\n    format: single_turn\n", dataset_path.display(),
        ))
        .replace("    requests: 2\n", "    requests: 3\n");
    assert!(
        config.contains("    type: file\n"),
        "file dataset substitution must match"
    );
    assert!(config.contains("    format: single_turn\n"));
    let config_path = harness.artifact_path().join("isolated.yaml");
    std::fs::write(&config_path, config).expect("write profile config");
    let result = harness.run_timeout(&format!("--config {}", config_path.display()), 30);
    assert!(
        result.success(),
        "isolated WS profile failed: {}\n{}",
        result.stdout,
        result.stderr
    );
    let records = result.artifacts.raw_records();
    assert_eq!(records.len(), 3);
    let questions = ["first question", "second question", "third question"];
    for (index, record) in records.iter().enumerate() {
        assert!(record["error"].is_null(), "isolated turn failed: {record}");
        assert_eq!(record["metadata"]["conversation_id"], "isolated");
        assert_eq!(record["metadata"]["turn_index"], index);
        let messages = record["payload"]["messages"]
            .as_array()
            .expect("raw WS messages");
        assert_eq!(messages.len(), 1);
        let payload: Value =
            serde_json::from_str(messages[0]["payload"].as_str().expect("wire text"))
                .expect("wire JSON");
        assert!(
            payload.get("previous_response_id").is_none(),
            "unexpected continuation: {payload}"
        );
        let input = payload["input"].as_array().expect("input array");
        assert_eq!(input.len(), 1, "verbatim snapshot: {payload}");
        assert_eq!(input[0]["role"], "user");
        assert_eq!(input[0]["content"], questions[index]);
    }
    let captures = completed_websocket_captures(&harness.mock.url, 1).await;
    assert_eq!(captures.len(), 1, "isolated turns retain socket affinity");
    let creates = captures[0]["events"]
        .as_array()
        .expect("connection events")
        .iter()
        .filter(|event| event["direction"] == "in" && event["event_type"] == "response.create")
        .count();
    assert_eq!(creates, 3, "all three operations reach the same socket");
}

#[tokio::test]
async fn authored_marker_like_metadata_completes_without_socket_retention() {
    let config = MockServerConfig {
        websocket_mode: WebSocketMode::TurnSerialized,
        websocket_content_events: 1,
        websocket_first_content_delay_ms: 20.0,
        websocket_content_interval_ms: 5.0,
        no_tokenizer: true,
        ..MockServerConfig::default()
    };
    let harness = AIPerfHarness::new_with(config).await;
    let url = harness.mock.url.replacen("http://", "ws://", 1);
    let config_path = harness
        .artifact_path()
        .join("websocket-authored-marker.yaml");
    std::fs::write(&config_path, websocket_authored_marker_config(&url))
        .expect("write authored-marker WebSocket profile config");

    let result = harness.run(&format!("--config {}", config_path.display()));
    assert!(
        result.success(),
        "authored-marker WebSocket profile failed:\nstdout:\n{}\nstderr:\n{}",
        result.stdout,
        result.stderr
    );
    assert_eq!(
        response_texts(&result),
        vec!["mock".to_owned(); REQUESTS as usize]
    );
    let records = result.artifacts.raw_records();
    assert_eq!(records.len(), REQUESTS as usize);
    for record in &records {
        assert!(record["error"].is_null());
        let payload = record["payload"]["messages"][0]["payload"]
            .as_str()
            .expect("raw request retains the exact WebSocket message bytes");
        assert!(payload.contains(r#""metadata":{"_aiperf_ws_operation":"authored-value"}"#));
        assert_eq!(
            response_event_types(record),
            [
                "response.created",
                "response.output_text.delta",
                "response.completed",
            ]
        );
    }

    let captures = completed_websocket_captures(&harness.mock.url, REQUESTS as usize).await;
    assert_eq!(
        captures.len(),
        REQUESTS as usize,
        "a markerless fresh response must not retain its socket"
    );
}

#[tokio::test]
async fn websocket_realtime_profile_records_text_and_audio_events() {
    let config = MockServerConfig {
        websocket_mode: WebSocketMode::Realtime,
        websocket_content_events: 1,
        no_tokenizer: true,
        ..MockServerConfig::default()
    };
    let harness = AIPerfHarness::new_with(config).await;
    let url = harness.mock.url.replacen("http://", "ws://", 1);
    let config_path = harness.artifact_path().join("websocket-realtime.yaml");
    std::fs::write(
        &config_path,
        websocket_config(&url, "realtime", "/mock/websocket/realtime"),
    )
    .expect("write Realtime WebSocket profile config");

    let result = harness.run(&format!("--config {}", config_path.display()));
    assert!(
        result.success(),
        "WebSocket Realtime profile failed:\nstdout:\n{}\nstderr:\n{}",
        result.stdout,
        result.stderr
    );
    assert_eq!(result.artifacts.request_count(), f64::from(REQUESTS));
    assert_eq!(
        response_texts(&result),
        vec!["mock".to_owned(); REQUESTS as usize]
    );
    let records = result.artifacts.raw_records();
    assert_eq!(records.len(), REQUESTS as usize);
    for record in &records {
        assert_eq!(record["metadata"]["actual_transport_route"], "websocket");
        assert_eq!(record["status"], 101);
        assert!(record["error"].is_null());
        assert_eq!(
            request_event_types(record),
            ["conversation.item.create", "response.create"]
        );
        let events = response_event_types(record);
        assert!(
            events
                .iter()
                .any(|event| event == "response.output_text.delta")
        );
        assert!(
            events
                .iter()
                .any(|event| event == "response.output_audio.delta")
        );
        assert!(events.iter().any(|event| event == "response.done"));
    }
    for record in result.artifacts.jsonl() {
        assert!(
            record["metrics"]["time_to_last_round_trip"]["value"]
                .as_f64()
                .is_some_and(|value| value >= 0.0)
        );
        assert!(
            record["metrics"]["avg_round_trip_time"]["value"]
                .as_f64()
                .is_some_and(|value| value >= 0.0)
        );
    }
}
