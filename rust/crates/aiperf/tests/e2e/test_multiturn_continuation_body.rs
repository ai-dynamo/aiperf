// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The wire `messages` array of an ordinary multi-turn chat continuation turn.
//!
//! Under the default context mode (`DeltasWithoutResponses`) turn *k* sends
//! `t0 r0 t1 r1 … tk` — every earlier authored turn and every reply captured
//! from the server so far, the replies in **interior** positions. That body is
//! assembled from a plan the dataset precomputed over the authored turns alone,
//! with the captured replies spliced in at dispatch.
//!
//! Nothing else in the suite reads back a dispatched multi-turn message array.
//! The metrics do not cover it: `num_images` is established up front from the
//! dataset and the reply count, and the token counts come from the authored
//! turns and the recorded completions — so a body that dropped every reply, or
//! placed them in the wrong order, produces a run that completes successfully
//! with unchanged metrics and silently benchmarks the wrong prompt. This is
//! therefore pinned from the raw per-record request payload, which is the
//! bytes the transport actually sent.

use crate::common;
use common::*;

use serde_json::{Value, json};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Authored turns per conversation.
const TURNS: usize = 4;

/// Distinct per-turn text, so a message's position in the array identifies which
/// authored turn produced it and a reordering cannot pass.
fn user_text(turn: usize) -> String {
    format!("authored question number {turn}")
}

fn multiturn_conversation() -> Value {
    let turns: Vec<Value> = (0..TURNS)
        .map(|turn| json!({"text": user_text(turn)}))
        .collect();
    json!({"session_id": "continuation", "turns": turns})
}

/// The dispatched `messages` array of one raw record.
fn payload_messages(record: &Value) -> &Vec<Value> {
    record["payload"]["messages"]
        .as_array()
        .unwrap_or_else(|| panic!("raw record carries no dispatched messages array: {record}"))
}

#[tokio::test(flavor = "multi_thread")]
async fn messages_continuation_replays_tool_delta_with_fractional_index() {
    use axum::{Router, http::header, routing::post};

    let calls = Arc::new(AtomicUsize::new(0));
    let server_calls = Arc::clone(&calls);
    let app = Router::new().route(
        "/v1/messages",
        post(move || {
            let calls = Arc::clone(&server_calls);
            async move {
                let frames = if calls.fetch_add(1, Ordering::SeqCst) == 0 {
                    vec![
                        json!({"type":"content_block_start","index":2.5,"content_block":{"type":"tool_use","id":"tool-1","name":"lookup"}}),
                        json!({"type":"content_block_delta","index":2.5,"delta":{"type":"input_json_delta","partial_json":"{\"query\":\"ok\"}"}}),
                    ]
                } else {
                    vec![json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"done"}})]
                };
                let mut body = String::new();
                for frame in frames {
                    body.push_str(&format!("event: {}\ndata: {frame}\n\n", frame["type"].as_str().unwrap()));
                }
                body.push_str("event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n");
                ([(header::CONTENT_TYPE, "text/event-stream")], body)
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    let h = AIPerfHarness::new().await;
    let input = write_jsonl(
        h.artifact_path(),
        "anthropic_scalar_index.jsonl",
        &[json!({"session_id":"anthropic-index","turns":[{"text":"first"},{"text":"second"}]})],
    );
    let result = h.run_timeout(
        &format!(
            "--model {DEFAULT_MODEL} --url http://{addr} --endpoint-type messages --streaming \
             --input-file {} --custom-dataset-type multi_turn --num-conversations 1 \
             --concurrency 1 --workers-max 1 --random-seed 42 --output-tokens-mean 4 \
             --export-level raw --ui simple --tokenizer builtin",
            input.display()
        ),
        300,
    );
    server.abort();
    assert!(
        result.success(),
        "native messages run failed: {}",
        result.stderr
    );
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    let records = result.artifacts.raw_records();
    let second = records
        .iter()
        .find(|record| record["metadata"]["turn_index"] == 1)
        .expect("second request in raw records");
    let messages = payload_messages(second);
    assert_eq!(messages[1]["role"], "assistant");
    assert_eq!(
        messages[1]["content"][0],
        json!({"type":"tool_use","id":"tool-1","name":"lookup","input":{"query":"ok"}})
    );
}

#[tokio::test]
async fn continuation_turn_body_interleaves_every_captured_reply() {
    let h = AIPerfHarness::new().await;
    let input = write_jsonl(
        h.artifact_path(),
        "multiturn_continuation.jsonl",
        &[multiturn_conversation()],
    )
    .display()
    .to_string();
    let r = h.run_timeout(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
             --input-file {input} --custom-dataset-type multi_turn \
             --num-conversations 1 --concurrency 1 --workers-max 1 --random-seed 42 \
             --output-tokens-mean 4 --export-level raw --ui simple --tokenizer builtin",
            h.mock.url
        ),
        300,
    );
    assert!(
        r.success(),
        "multi-turn continuation run failed: {}",
        r.stderr
    );

    let mut records = r.artifacts.raw_records();
    assert_eq!(
        records.len(),
        TURNS,
        "expected one raw record per authored turn, got {records:?}"
    );
    records.sort_by_key(|record| {
        record["metadata"]["turn_index"]
            .as_u64()
            .unwrap_or_else(|| panic!("raw record carries no turn index: {record}"))
    });

    // Python's payload formatting constructs RequestInfo(turns=[turn]) for
    // each authored turn, not a copy of the reply-spliced dispatched request.
    let inputs_path = r
        .artifacts
        .find_file("**/inputs.json")
        .expect("inputs.json");
    let inputs: Value = serde_json::from_slice(&std::fs::read(inputs_path).unwrap()).unwrap();
    assert_eq!(inputs.as_object().unwrap().len(), 1);
    let sessions = inputs["data"].as_array().expect("input sessions");
    assert_eq!(sessions.len(), 1);
    assert_eq!(sessions[0]["session_id"], "continuation");
    let payloads = sessions[0]["payloads"]
        .as_array()
        .expect("authored payloads");
    assert_eq!(payloads.len(), TURNS);
    for (turn, payload) in payloads.iter().enumerate() {
        assert_eq!(
            payload["messages"],
            json!([{"role":"user","content":user_text(turn)}])
        );
        if turn > 0 {
            assert_ne!(
                payload, &records[turn]["payload"],
                "wire must carry history"
            );
        }
    }

    for (turn, record) in records.iter().enumerate() {
        let messages = payload_messages(record);
        // `t0 r0 … t(k-1) r(k-1) tk` — one authored turn per index plus one
        // captured reply between each pair. A body that dropped the replies
        // would carry `turn + 1`.
        assert_eq!(
            messages.len(),
            2 * turn + 1,
            "turn {turn} did not resend every authored turn and captured reply: {messages:?}"
        );
        for (index, message) in messages.iter().enumerate() {
            if index % 2 == 0 {
                assert_eq!(
                    message["role"],
                    "user",
                    "turn {turn} message {index} should be the authored turn {}: {messages:?}",
                    index / 2
                );
                assert_eq!(
                    message["content"],
                    Value::String(user_text(index / 2)),
                    "turn {turn} message {index} carries the wrong authored turn: {messages:?}"
                );
            } else {
                // The reply's text is server-generated, so only its shape and
                // its position are contractual here.
                assert_eq!(
                    message["role"],
                    "assistant",
                    "turn {turn} message {index} should be the reply captured after \
                     authored turn {}: {messages:?}",
                    index / 2
                );
                assert!(
                    message["content"].is_string() || message["content"].is_array(),
                    "turn {turn} message {index} carries no reply content: {messages:?}"
                );
            }
        }
    }
}

#[tokio::test]
async fn inputs_include_loaded_conversations_not_dispatched_by_request_budget() {
    let h = AIPerfHarness::new().await;
    let input = write_jsonl(
        h.artifact_path(),
        "loaded-not-dispatched.jsonl",
        &[
            json!({"session_id":"first","turns":[{"text":"first authored"}]}),
            json!({"session_id":"second","turns":[{"text":"second authored"}]}),
        ],
    );
    // Override the CLI's request-count-derived dataset entry cap so both
    // conversations load even though only one request is issued.
    let result = h.run_timeout(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
             --input-file {} --custom-dataset-type multi_turn \
             --num-dataset-entries 2 --request-count 1 --concurrency 1 \
             --workers-max 1 --random-seed 42 --output-tokens-mean 1 \
             --export-level raw --ui none --tokenizer builtin",
            h.mock.url,
            input.display()
        ),
        300,
    );
    assert!(result.success(), "run failed: {}", result.stderr);
    assert_eq!(result.artifacts.raw_records().len(), 1);
    let path = result
        .artifacts
        .find_file("**/inputs.json")
        .expect("inputs.json");
    let inputs: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let sessions = inputs["data"].as_array().expect("loaded conversations");
    assert_eq!(sessions.len(), 2);
    assert_eq!(sessions[0]["session_id"], "first");
    assert_eq!(sessions[1]["session_id"], "second");
    assert_eq!(
        sessions[0]["payloads"][0]["messages"][0]["content"],
        "first authored"
    );
    assert_eq!(
        sessions[1]["payloads"][0]["messages"][0]["content"],
        "second authored"
    );
}
