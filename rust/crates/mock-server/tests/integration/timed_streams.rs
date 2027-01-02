// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native timed SSE stream coverage.

use std::sync::Arc;

use aiperf_mock_server::{AppState, MockServerConfig, build_router};
use axum::{
    body::{Body, to_bytes},
    http::{Request, StatusCode},
};
use serde_json::{Value, json};
use tower::ServiceExt;

fn sse_values(body: &[u8]) -> Vec<Value> {
    String::from_utf8_lossy(body)
        .split("\n\n")
        .filter_map(|frame| frame.strip_prefix("data: "))
        .filter(|data| *data != "[DONE]")
        .map(|data| serde_json::from_str(data).unwrap())
        .collect()
}

async fn request_frames(state: Arc<AppState>, path: &str, request: Value) -> Vec<Value> {
    let response = build_router(state)
        .oneshot(
            Request::post(path)
                .header("content-type", "application/json")
                .body(Body::from(serde_json::to_vec(&request).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert!(
        response.headers()["content-type"]
            .to_str()
            .unwrap()
            .starts_with("text/event-stream")
    );
    let body = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
    sse_values(&body)
}

fn timed_state(fixed_output_tokens: Option<usize>) -> Arc<AppState> {
    AppState::build(MockServerConfig {
        no_tokenizer: true,
        fixed_output_tokens,
        ttft: 0.01,
        itl: 0.01,
        ..Default::default()
    })
    .expect("mock-server state builds")
}

#[tokio::test]
async fn timed_chat_and_text_streams_bundle_first_content_with_cumulative_usage() {
    let state = timed_state(Some(6));
    let chat_request = json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": "hello"}],
        "stream": true,
        "stream_options": {
            "include_usage": true,
            "continuous_usage_stats": true
        },
        "mock_first_chunk_tokens": 3,
        "max_tokens": 6
    });
    let chat_frames = request_frames(state.clone(), "/v1/chat/completions", chat_request).await;
    let chat_usage = chat_frames
        .iter()
        .filter(|frame| {
            frame["choices"][0]["delta"]["content"]
                .as_str()
                .is_some_and(|content| !content.is_empty())
        })
        .map(|frame| frame["usage"]["completion_tokens"].as_u64())
        .collect::<Vec<_>>();
    assert_eq!(chat_usage, vec![Some(3), Some(4), Some(5), Some(6)]);

    let text_request = json!({
        "model": "test-model",
        "prompt": "hello",
        "stream": true,
        "stream_options": {
            "include_usage": true,
            "continuous_usage_stats": true
        },
        "mock_first_chunk_tokens": 3,
        "max_tokens": 6
    });
    let text_frames = request_frames(state, "/v1/completions", text_request).await;
    let text_usage = text_frames
        .iter()
        .filter(|frame| {
            frame["choices"][0]["text"]
                .as_str()
                .is_some_and(|content| !content.is_empty())
        })
        .map(|frame| frame["usage"]["completion_tokens"].as_u64())
        .collect::<Vec<_>>();
    assert_eq!(text_usage, vec![Some(3), Some(4), Some(5), Some(6)]);
}

#[tokio::test]
async fn timed_streams_keep_absent_or_false_continuous_usage_terminal_only() {
    for continuous_usage_stats in [None, Some(false)] {
        let stream_options = continuous_usage_stats.map_or_else(
            || json!({"include_usage": true}),
            |value| {
                json!({
                    "include_usage": true,
                    "continuous_usage_stats": value
                })
            },
        );
        let state = timed_state(Some(3));
        let chat_request = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": true,
            "stream_options": stream_options,
            "max_tokens": 3
        });
        let chat_frames = request_frames(state.clone(), "/v1/chat/completions", chat_request).await;
        assert!(chat_frames.iter().all(|frame| {
            frame["choices"][0]["delta"]["content"]
                .as_str()
                .is_none_or(|content| content.is_empty() || frame.get("usage").is_none())
        }));
        assert_eq!(
            chat_frames
                .iter()
                .filter(|frame| frame["choices"] == json!([]) && frame.get("usage").is_some())
                .count(),
            1
        );

        let text_request = json!({
            "model": "test-model",
            "prompt": "hello",
            "stream": true,
            "stream_options": stream_options,
            "max_tokens": 3
        });
        let text_frames = request_frames(state, "/v1/completions", text_request).await;
        assert!(text_frames.iter().all(|frame| {
            frame["choices"][0]["text"]
                .as_str()
                .is_none_or(|content| content.is_empty() || frame.get("usage").is_none())
        }));
        assert_eq!(
            text_frames
                .iter()
                .filter(|frame| frame["choices"] == json!([]) && frame.get("usage").is_some())
                .count(),
            1
        );
    }
}

#[tokio::test]
async fn timed_reasoning_stream_emits_cumulative_usage_on_every_chunk() {
    let state = timed_state(None);
    let request = json!({
        "model": "qwen-test",
        "messages": [{"role": "user", "content": "hello world"}],
        "stream": true,
        "stream_options": {"continuous_usage_stats": true},
        "reasoning_effort": "low",
        "max_tokens": 4
    });
    let frames = request_frames(state, "/v1/chat/completions", request).await;
    let reasoning_usage = frames
        .iter()
        .filter(|frame| {
            frame["choices"][0]["delta"]["reasoning_content"]
                .as_str()
                .is_some_and(|content| !content.is_empty())
        })
        .map(|frame| frame["usage"]["completion_tokens"].as_u64())
        .collect::<Vec<_>>();
    assert_eq!(reasoning_usage, vec![Some(1), Some(2), Some(3), Some(4)]);
    assert!(
        frames
            .iter()
            .all(|frame| frame["choices"] != json!([]) || frame.get("usage").is_none())
    );
}
