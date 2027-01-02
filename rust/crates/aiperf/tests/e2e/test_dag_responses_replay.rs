// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A Responses stream-end incomplete event selects the oracle's whole-reply
//! plain-text fallback instead of replaying reasoning glued to the answer.

use crate::common;
use common::*;

use aiperf_mock_server::config::MockServerConfig;
use axum::{Router, http::header, routing::post};
use serde_json::{Value, json};

fn assistant_texts(root: &Value) -> Vec<String> {
    fn visit(value: &Value, out: &mut Vec<String>) {
        match value {
            Value::Array(items) => {
                for item in items {
                    visit(item, out);
                }
            }
            Value::Object(fields) => {
                if fields.get("role").and_then(Value::as_str) == Some("assistant") {
                    match fields.get("content") {
                        Some(Value::String(text)) => out.push(text.clone()),
                        Some(Value::Array(parts)) => {
                            for part in parts {
                                if let Some(text) = part.get("text").and_then(Value::as_str) {
                                    out.push(text.to_owned());
                                }
                            }
                        }
                        _ => {}
                    }
                }
                for nested in fields.values() {
                    visit(nested, out);
                }
            }
            _ => {}
        }
    }

    let mut out = Vec::new();
    visit(root, &mut out);
    out
}

#[tokio::test(flavor = "multi_thread")]
async fn responses_incomplete_dag_successor_replays_only_the_answer() {
    let app = Router::new().route(
        "/v1/responses",
        post(move || async move {
            let events = [
                json!({"type":"response.created","response":{
                    "id":"resp-replay", "object":"response", "status":"in_progress"
                }}),
                json!({"type":"response.reasoning_text.delta","delta":"a"}),
                json!({"type":"response.reasoning_text.delta","delta":"b"}),
                json!({"type":"response.output_text.delta","delta":"X"}),
                json!({"type":"response.output_text.delta","delta":"Y"}),
                json!({"type":"response.incomplete","response":{
                    "id":"resp-replay", "object":"response", "status":"incomplete",
                    "incomplete_details":{"reason":"max_output_tokens"}, "output":[]
                }}),
            ];
            let mut wire = String::new();
            for event in events {
                let event_type = event["type"].as_str().unwrap();
                wire.push_str(&format!("event: {event_type}\ndata: {event}\n\n"));
            }
            ([(header::CONTENT_TYPE, "text/event-stream")], wire)
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind Responses fixture");
    let address = listener.local_addr().expect("fixture address");
    let server = tokio::spawn(async move {
        axum::serve(listener, app).await.expect("serve fixture");
    });

    let h = AIPerfHarness::new().await;
    let input = write_jsonl(
        h.artifact_path(),
        "responses-replay.dag.jsonl",
        &[json!({
            "session_id":"responses-replay",
            "turns":[
                {"messages":[{"role":"user","content":"parent question"}]},
                {"messages":[{"role":"user","content":"successor question"}]}
            ]
        })],
    );
    let result = h.run_timeout(
        &format!(
            "--model mock-model --tokenizer builtin --url http://{address} \
             --endpoint-type responses --streaming --input-file {} \
             --custom-dataset-type dag_jsonl --num-conversations 1 --concurrency 1 \
             --workers-max 1 --random-seed 42 --export-level raw --ui none \
             --wait-for-model-timeout 0 --no-server-metrics --no-gpu-telemetry",
            input.display()
        ),
        300,
    );
    server.abort();
    assert!(result.success(), "DAG run failed: {}", result.stderr);

    let mut records: Vec<Value> = result.artifacts.raw_records();
    records.sort_by_key(|record| record["metadata"]["turn_index"].as_u64());
    assert_eq!(
        records.len(),
        2,
        "parent and successor records: {records:#?}"
    );
    assert!(
        records[0]["responses"]
            .to_string()
            .contains("response.incomplete"),
        "raw export must retain the terminal fallback event"
    );
    assert_eq!(
        assistant_texts(&records[1]["payload"]),
        ["XY"],
        "Responses incomplete fallback replays XY, not abXY"
    );
}

/// Recorded-response DAG modes send complete authored input independently of
/// the live Responses chain. In particular, a stored id from turn zero must not
/// become `previous_response_id` on the later turn or reduce that turn's input.
#[tokio::test]
async fn responses_recorded_dag_modes_send_complete_input_without_chaining() {
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        request_capture_capacity: 8,
        ..MockServerConfig::default()
    })
    .await;
    let user = |text: &str| json!({"role":"user","content":text});
    let assistant = |text: &str| json!({"role":"assistant","content":text});
    for mode in ["deltas_with_responses", "message_array_with_responses"] {
        let input = write_jsonl(
            h.artifact_path(),
            "recorded-responses.dag.jsonl",
            &[json!({
                "session_id":"recorded-responses",
                "context_mode":mode,
                "turns":[
                    {"messages":[user("first question")]},
                    {"messages":[assistant("recorded answer"),user("second question")]}
                ]
            })],
        );
        h.mock.state.clear_request_captures();
        let result = h.run_timeout_in_artifact_dir(
            &format!(
                "--model mock-model --tokenizer builtin --url {} \
                 --endpoint-type responses --streaming false --input-file {} \
                 --custom-dataset-type dag_jsonl \
                 --num-conversations 1 --concurrency 1 --workers-max 1 \
                 --extra-inputs store:true --use-server-token-count \
                 --export-level raw --ui none --no-server-metrics --no-gpu-telemetry",
                h.mock.url,
                input.display()
            ),
            300,
            &h.artifact_path().join(mode),
        );
        assert!(result.success(), "{mode}: {}", result.output());
        let captures: Vec<_> = h
            .mock
            .state
            .request_captures()
            .into_iter()
            .filter(|capture| capture.route == "/v1/responses")
            .collect();
        assert_eq!(captures.len(), 2, "{mode}: {captures:?}");
        let bodies: Vec<Value> = captures
            .iter()
            .map(|capture| serde_json::from_slice(&capture.body).unwrap())
            .collect();
        let expected: &[&str] = if mode == "deltas_with_responses" {
            &["user", "assistant", "user"]
        } else {
            &["assistant", "user"]
        };
        for (index, body) in bodies.iter().enumerate() {
            assert!(
                body.get("previous_response_id").is_none(),
                "{mode} request {index} continued from a live reply: {body}"
            );
        }
        let second_input = bodies[1]["input"].as_array().unwrap();
        let roles: Vec<&str> = second_input
            .iter()
            .map(|item| item["role"].as_str().unwrap())
            .collect();
        assert_eq!(roles, expected, "{mode}: {}", bodies[1]);
        assert_eq!(
            second_input.last().unwrap()["content"],
            json!("second question"),
            "{mode}: {}",
            bodies[1]
        );
        assert!(
            second_input
                .iter()
                .any(|item| item["content"] == "recorded answer"),
            "{mode} dropped its recorded input: {}",
            bodies[1]
        );
    }
}
