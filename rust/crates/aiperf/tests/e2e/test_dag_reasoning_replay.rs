// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! DAG successors replay the answer from a whole reasoning reply, never the
//! arrival-order reasoning+answer projection. Raw exports retain both channels.

use crate::common;
use common::*;

use axum::{Json, Router, http::header, response::IntoResponse, routing::post};
use serde_json::{Value, json};

fn response_field_values(root: &Value, field: &str) -> Vec<String> {
    fn visit(value: &Value, field: &str, out: &mut Vec<String>) {
        match value {
            Value::String(text) => {
                if let Ok(decoded @ (Value::Array(_) | Value::Object(_))) =
                    serde_json::from_str::<Value>(text)
                {
                    visit(&decoded, field, out);
                } else {
                    for candidate in text.lines().filter_map(|line| line.strip_prefix("data: ")) {
                        if let Ok(decoded) = serde_json::from_str::<Value>(candidate) {
                            visit(&decoded, field, out);
                        }
                    }
                }
            }
            Value::Array(items) => {
                for item in items {
                    visit(item, field, out);
                }
            }
            Value::Object(fields) => {
                if let Some(text) = fields.get(field).and_then(Value::as_str) {
                    out.push(text.to_owned());
                }
                for nested in fields.values() {
                    visit(nested, field, out);
                }
            }
            _ => {}
        }
    }

    let mut out = Vec::new();
    visit(root, field, &mut out);
    out
}

async fn run_two_turn_dag(streaming: bool, reasoning_only: bool) -> Vec<Value> {
    let app = Router::new().route(
        "/v1/chat/completions",
        post(move |Json(body): Json<Value>| async move {
            let content = if reasoning_only { "" } else { "XY" };
            if body["stream"].as_bool() == Some(true) {
                let deltas = if reasoning_only {
                    vec![
                        json!({"reasoning_content":"a"}),
                        json!({"reasoning_content":"b"}),
                    ]
                } else {
                    // Whole-reply control: reasoning a,b followed by answers
                    // X,Y must replay XY, not the flat arrival-order abXY.
                    // The empty-reasoning X transition decodes as native Text.
                    vec![
                        json!({"reasoning_content":"a"}),
                        json!({"reasoning_content":"b"}),
                        json!({"reasoning_content":"","content":"X"}),
                        json!({"content":"Y"}),
                    ]
                };
                let mut wire = String::new();
                for delta in deltas {
                    let chunk = json!({
                        "id":"dag-reasoning", "object":"chat.completion.chunk",
                        "model":"mock-model", "choices":[{"index":0,"delta":delta}]
                    });
                    wire.push_str(&format!("data: {chunk}\n\n"));
                }
                let terminal = json!({
                    "id":"dag-reasoning", "object":"chat.completion.chunk",
                    "model":"mock-model", "choices":[{
                        "index":0, "delta":{},
                        "finish_reason":if reasoning_only { "length" } else { "stop" }
                    }]
                });
                wire.push_str(&format!("data: {terminal}\n\ndata: [DONE]\n\n"));
                ([(header::CONTENT_TYPE, "text/event-stream")], wire).into_response()
            } else {
                Json(json!({
                    "id":"dag-reasoning", "object":"chat.completion", "model":"mock-model",
                    "choices":[{
                        "index":0,
                        "message":{
                            "role":"assistant", "content":content, "reasoning_content":"ab"
                        },
                        "finish_reason":if reasoning_only { "length" } else { "stop" }
                    }]
                }))
                .into_response()
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind reasoning fixture");
    let address = listener.local_addr().expect("fixture address");
    let server = tokio::spawn(async move {
        axum::serve(listener, app).await.expect("serve fixture");
    });

    let h = AIPerfHarness::new().await;
    let input = write_jsonl(
        h.artifact_path(),
        "reasoning-replay.dag.jsonl",
        &[json!({
            "session_id":"reasoning-replay",
            "turns":[
                {"messages":[{"role":"user","content":"parent question"}]},
                {"messages":[{"role":"user","content":"successor question"}]}
            ]
        })],
    );
    let streaming_flag = if streaming { "--streaming" } else { "" };
    let result = h.run_timeout(
        &format!(
            "--model mock-model --tokenizer builtin --url http://{address} \
             --endpoint-type chat {streaming_flag} --input-file {} \
             --custom-dataset-type dag_jsonl --num-conversations 1 --concurrency 1 \
             --workers-max 1 --random-seed 42 --export-level raw --ui none \
             --wait-for-model-timeout 0 --no-server-metrics --no-gpu-telemetry",
            input.display()
        ),
        300,
    );
    server.abort();
    assert!(result.success(), "DAG run failed: {}", result.stderr);

    let mut records = result.artifacts.raw_records();
    records.sort_by_key(|record| record["metadata"]["turn_index"].as_u64());
    assert_eq!(
        records.len(),
        2,
        "parent and successor records: {records:#?}"
    );
    let reasoning = response_field_values(&records[0]["responses"], "reasoning_content").concat();
    assert_eq!(
        reasoning, "ab",
        "raw export must retain the exact whole reasoning value"
    );
    let answer = response_field_values(&records[0]["responses"], "content").concat();
    assert_eq!(
        answer,
        if reasoning_only { "" } else { "XY" },
        "raw export must retain the exact whole answer value"
    );
    records
}

#[tokio::test(flavor = "multi_thread")]
async fn dag_successor_replays_only_answer_in_streaming_and_non_streaming_modes() {
    let mut successor_messages = Vec::new();
    for streaming in [false, true] {
        let records = run_two_turn_dag(streaming, false).await;
        assert_eq!(
            records[1]["payload"]["messages"],
            json!([
                {"role":"user","content":"parent question"},
                {"role":"assistant","content":"XY"},
                {"role":"user","content":"successor question"}
            ]),
            "streaming={streaming}: mixed chunks a,b,X,Y must replay only XY"
        );
        successor_messages.push(records[1]["payload"]["messages"].clone());
    }
    assert_eq!(
        successor_messages[0], successor_messages[1],
        "streaming and non-streaming forms replay identical assistant turns"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn dag_successor_falls_back_to_reasoning_only_when_the_whole_reply_has_no_answer() {
    for streaming in [false, true] {
        let records = run_two_turn_dag(streaming, true).await;
        assert_eq!(
            records[1]["payload"]["messages"],
            json!([
                {"role":"user","content":"parent question"},
                {"role":"assistant","content":"ab"},
                {"role":"user","content":"successor question"}
            ]),
            "streaming={streaming}: reasoning-only replies keep the whole-reasoning fallback"
        );
    }
}
