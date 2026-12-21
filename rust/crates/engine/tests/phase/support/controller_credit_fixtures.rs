// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Actual HTTP and position-addressed corpus fixtures for native credit proofs.

use aiperf_workloads::multiturn::{ConversationSource, prepare_resident_dataset};
use axum::{Router, http::header, response::IntoResponse, routing::post};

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
pub async fn spawn_mock() -> String {
    let app = Router::new().route("/v1/chat/completions", post(chat_handler));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    format!("http://{addr}")
}

/// Spawn the mock server with every response ending at its output-token cap.
pub async fn spawn_truncating_mock() -> String {
    async fn truncating_chat_handler() -> impl IntoResponse {
        let body = concat!(
            "data: {\"id\":\"x\",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n",
            "data: {\"id\":\"x\",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"a\"},\"finish_reason\":null}]}\n\n",
            "data: {\"id\":\"x\",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"b\"},\"finish_reason\":null}]}\n\n",
            "data: {\"id\":\"x\",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"length\"}]}\n\n",
            "data: {\"id\":\"x\",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":\"m\",\"choices\":[],\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":2}}\n\n",
            "data: [DONE]\n\n",
        );
        ([(header::CONTENT_TYPE, "text/event-stream")], body)
    }

    let app = Router::new().route("/v1/chat/completions", post(truncating_chat_handler));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    format!("http://{addr}")
}

/// Spawn the mock server with every response delayed by `delay`.
///
/// Lets a test hold a request genuinely in flight for a known span — long
/// enough to cancel it, or to watch periodic liveness fire while it runs — so
/// "the request stopped early" is observable as elapsed wall time rather than
/// inferred.
pub async fn spawn_delayed_mock(delay: std::time::Duration) -> String {
    let app = Router::new().route(
        "/v1/chat/completions",
        post(move || async move {
            tokio::time::sleep(delay).await;
            chat_handler().await
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    format!("http://{addr}")
}

/// Multi-turn corpus of `entries` conversations (`session_0000`..), each with
/// `turns` turns, wired the way a **controller-owned-routing** worker group is:
/// the whole corpus is sampleable and every draw addresses an absolute position,
/// because the controller — not this process — decides which conversation runs.
///
/// That is
/// `NativeDatasetConversationSource::whole_corpus_position_addressed_with_prepared_resolver`:
/// no ownership stride at all (not even one inherited from
/// `AIPERF_WORKER_GROUP_*`), and stride 1 from offset 0.
pub async fn position_addressed_multi_turn_source(
    entries: usize,
    turns: usize,
    model: &str,
) -> Box<dyn ConversationSource> {
    position_addressed_multi_turn_source_with_policy(entries, turns, model, false).await
}

/// The same corpus with explicit truncation-retirement policy.
pub async fn position_addressed_multi_turn_source_with_policy(
    entries: usize,
    turns: usize,
    model: &str,
    end_conversation_on_truncation: bool,
) -> Box<dyn ConversationSource> {
    use aiperf_core::registry::EndpointId;
    use aiperf_core::rng::RngRoot;
    use aiperf_core::tokenizers::TiktokenTokenizer;
    use aiperf_workloads::dataset::loaders::LoaderRegistry;
    use aiperf_workloads::dataset::loaders::compose::ComposeConfig;
    use aiperf_workloads::dataset::{DatasetSource, LoadConfig};
    use aiperf_workloads::multiturn::NativeDatasetConversationSource;
    let conversations = (0..entries)
        .map(|index| {
            serde_json::json!({
                "session_id": format!("session_{index:04}"),
                "turns": (0..turns.max(1))
                    .map(|turn| serde_json::json!({
                        "text": format!("conversation {index} turn {turn}"),
                        "output_length": 2,
                    }))
                    .collect::<Vec<_>>(),
            })
        })
        .collect::<Vec<_>>();
    let dataset = LoaderRegistry::with_core_formats()
        .unwrap()
        .build_dataset(
            Some("multi_turn"),
            &LoadConfig::new(DatasetSource::Inline(serde_json::json!(conversations))),
            &ComposeConfig::new(model, RngRoot::new(Some(1))),
            &TiktokenTokenizer::builtin(),
        )
        .await
        .unwrap();
    let endpoint_id = EndpointId::new("chat").unwrap();
    let prepared = aiperf_core::endpoints::EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &endpoint_id,
            aiperf_core::endpoints::RawEndpointConfig {
                streaming: true,
                use_server_token_count: true,
                ..aiperf_core::endpoints::RawEndpointConfig::default()
            },
        )
        .unwrap();
    let mut table = aiperf_core::endpoints::PreparedEndpointTable::new();
    let key = table.push(prepared).unwrap();
    let resolver: std::rc::Rc<dyn aiperf_workloads::multiturn::PreparedTurnEndpointResolver> =
        std::rc::Rc::new(
            aiperf_workloads::multiturn::PreparedEndpointTableResolver::single(
                std::rc::Rc::new(table),
                aiperf_core::model::exchange::credit::PreparedEndpointReference {
                    key,
                    endpoint_id,
                },
            )
            .unwrap(),
        );
    let resident = prepare_resident_dataset(
        dataset,
        resolver.as_ref(),
        model,
        &aiperf_workloads::multiturn::DEFAULT_RESIDENT_DATASET_LOWERER,
    )
    .unwrap();
    Box::new(
        NativeDatasetConversationSource::whole_corpus_position_addressed_with_prepared_resolver(
            aiperf_workloads::dataset::ResidentDatasetView::full(resident),
            model,
            2,
            resolver,
            None,
        )
        .unwrap()
        .with_end_conversation_on_truncation(end_conversation_on_truncation),
    )
}
