// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native HTTP first-token filter classification.

use std::cell::Cell;

use aiperf_core::clock::RealClock;
use aiperf_core::endpoints::{chat_chunk::ChatChunk, chat_request_body};
use aiperf_core::transport_http_wire::{
    config::ClientConfig, models::RequestConfig, transport::http_transport::HttpTransport,
};
use axum::{Router, http::header, response::IntoResponse, routing::post};

#[tokio::test]
async fn transport_retries_first_token_filter_past_role_only_chunk() {
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let base = spawn_mock().await;
            let clock = RealClock::new();
            let transport = HttpTransport::new(clock, ClientConfig::default());
            let cfg = RequestConfig::new(format!(
                "{}/v1/chat/completions",
                base.trim_end_matches('/')
            ));
            let trials = Cell::new(0);
            let record = transport
                .send_request_with_first_token_filter(
                    &cfg,
                    chat_request_body("m", &[("user", "hello")], 1),
                    true,
                    |_ttft_ns, message| {
                        trials.set(trials.get() + 1);
                        // The filter counts a frame only if it carries
                        // delta text; a role-only or finish-only chunk must
                        // not release prefill.
                        message.data().is_some_and(|data| {
                            serde_json::from_str::<ChatChunk>(&data)
                                .is_ok_and(|chunk| !chunk.delta_text().is_empty())
                        })
                    },
                )
                .await;
            assert!(!record.has_error(), "unexpected error: {:?}", record.error);
            assert_eq!(trials.get(), 2, "role-only chunk must not release prefill");
        })
        .await;
}

/// Streams a realistic chat-completions response: a role-only opening chunk,
/// two content chunks (`a`, `b`), a finish-only chunk, authoritative usage,
/// then `[DONE]`. Only the two content chunks should be timed as output tokens.
async fn chat_handler() -> impl IntoResponse {
    let body = concat!(
        "data: {\"id\":\"x\",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n",
        "data: {\"id\":\"x\",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"a\"},\"finish_reason\":null}]}\n\n",
        "data: {\"id\":\"x\",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"b\"},\"finish_reason\":null}]}\n\n",
        "data: {\"id\":\"x\",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
        "data: {\"id\":\"x\",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":\"m\",\"choices\":[],\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":2}}\n\n",
        "data: [DONE]\n\n",
    );
    ([(header::CONTENT_TYPE, "text/event-stream")], body)
}

/// Spawn the mock server on an ephemeral port and return its base URL.
async fn spawn_mock() -> String {
    let app = Router::new().route("/v1/chat/completions", post(chat_handler));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    format!("http://{addr}")
}
