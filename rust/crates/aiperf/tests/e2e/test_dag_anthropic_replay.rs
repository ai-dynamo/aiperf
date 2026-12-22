// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! OpenAI reasoning suppression never rewrites Anthropic's existing flat DAG
//! projection: thinking, text, and tool-call text all reach the successor.

use crate::common;
use common::*;

use axum::{Router, http::header, routing::post};
use serde_json::{Value, json};

#[tokio::test(flavor = "multi_thread")]
async fn anthropic_dag_successor_preserves_flat_thinking_text_and_tool_call_text() {
    let app = Router::new().route(
        "/v1/messages",
        post(move || async move {
            let events = [
                json!({"type":"message_start","message":{
                    "id":"msg-replay", "type":"message", "role":"assistant",
                    "model":"mock-model", "content":[],
                    "usage":{"input_tokens":1,"output_tokens":1}
                }}),
                json!({"type":"content_block_start","index":0,"content_block":{
                    "type":"thinking","thinking":"","signature":""
                }}),
                json!({"type":"content_block_delta","index":0,"delta":{
                    "type":"thinking_delta","thinking":"think"
                }}),
                json!({"type":"content_block_delta","index":0,"delta":{
                    "type":"signature_delta","signature":"sig"
                }}),
                json!({"type":"content_block_stop","index":0}),
                json!({"type":"content_block_start","index":1,"content_block":{
                    "type":"text","text":""
                }}),
                json!({"type":"content_block_delta","index":1,"delta":{
                    "type":"text_delta","text":"answer"
                }}),
                json!({"type":"content_block_stop","index":1}),
                json!({"type":"content_block_start","index":2,"content_block":{
                    "type":"tool_use","id":"call-1","name":"lookup","input":{}
                }}),
                json!({"type":"content_block_delta","index":2,"delta":{
                    "type":"input_json_delta","partial_json":"{\"q\":\"x\"}"
                }}),
                json!({"type":"content_block_stop","index":2}),
                json!({"type":"message_delta","delta":{
                    "stop_reason":"tool_use"
                },"usage":{"output_tokens":4}}),
                json!({"type":"message_stop"}),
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
        .expect("bind Anthropic fixture");
    let address = listener.local_addr().expect("fixture address");
    let server = tokio::spawn(async move {
        axum::serve(listener, app).await.expect("serve fixture");
    });

    let h = AIPerfHarness::new().await;
    let input = write_jsonl(
        h.artifact_path(),
        "anthropic-replay.dag.jsonl",
        &[json!({
            "session_id":"anthropic-replay",
            "turns":[
                {"messages":[{"role":"user","content":"parent question"}]},
                {"messages":[{"role":"user","content":"successor question"}]}
            ]
        })],
    );
    let result = h.run_timeout(
        &format!(
            "--model mock-model --tokenizer builtin --url http://{address} \
             --endpoint-type messages --streaming --input-file {} \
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
    let parent_responses = records[0]["responses"].to_string();
    for retained in ["thinking", "sig", "tool_use", "lookup"] {
        assert!(
            parent_responses.contains(retained),
            "raw export must retain {retained}: {parent_responses}"
        );
    }
    assert_eq!(
        records[1]["payload"]["messages"],
        json!([
            {"role":"user","content":"parent question"},
            {"role":"assistant","content":"thinkanswer{\"q\":\"x\"}"},
            {"role":"user","content":"successor question"}
        ]),
        "non-chat replay preserves the pre-existing flat thinking/text/tool projection"
    );
}
