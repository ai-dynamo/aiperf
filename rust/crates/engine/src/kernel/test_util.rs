// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Test-only helpers: an in-process mock OpenAI SSE server and exact client
//! token accounting that asserts counts leave the worker reactor. Prepared
//! conversation sources are `aiperf_workloads::scheduling::test_util`.

#![cfg(any(test, feature = "test-util"))]

use axum::{Router, http::header, response::IntoResponse, routing::post};

/// Exact input accounting that asserts even short failed inputs leave the reactor.
/// Models a blocking-I/O input counter paired with a local response tokenizer.
/// Construct and drive it on the same current-thread runtime. The assertion runs
/// on the tokenize pool; the pool catches the panic and resumes it on the
/// requesting worker when the count is taken (`Offloaded::take`, covered by
/// `pool_panics_resume_where_the_result_is_taken`), so a reactor-thread count
/// fails the test rather than being swallowed.
pub fn off_reactor_input_accounting()
-> aiperf_core::request_execution::token_accounting::RecordTokenAccounting {
    use aiperf_core::request_execution::token_accounting::{
        EndpointInputTokenCounter, InputTokenCounter, RecordTokenAccounting, SentRequestInputs,
    };
    use std::sync::Arc;

    struct OffReactorInput {
        reactor: std::thread::ThreadId,
        inner: EndpointInputTokenCounter,
    }

    impl InputTokenCounter for OffReactorInput {
        fn count_sent_input_tokens(
            &self,
            uuid: uuid::Uuid,
            sent: &dyn SentRequestInputs,
            authored: usize,
        ) -> Option<usize> {
            assert_ne!(std::thread::current().id(), self.reactor);
            self.inner.count_sent_input_tokens(uuid, sent, authored)
        }

        fn needs_sent_inputs(&self) -> bool {
            self.inner.needs_sent_inputs()
        }

        fn needs_chat_messages(&self) -> bool {
            self.inner.needs_chat_messages()
        }

        fn has_blocking_io(&self) -> bool {
            true
        }
    }

    let tokenizer = Arc::new(aiperf_core::tokenizers::ScalarOnlyTokenizer);
    RecordTokenAccounting::new(
        tokenizer.clone(),
        Arc::new(OffReactorInput {
            reactor: std::thread::current().id(),
            inner: EndpointInputTokenCounter::new(tokenizer, false),
        }),
    )
}

/// Exact input accounting whose pooled count blocks until the returned sender
/// releases it, one release per count. Lets a test observe everything a caller
/// does while its count is still running on the tokenize pool. The receiver
/// signals once per count when the pool thread is inside the gated count, so a
/// test can wait for that handshake without sleeping. Every wait is bounded so a
/// count that never reaches the pool, or never gets released, fails instead of
/// hanging. Like [`off_reactor_input_accounting`], it asserts the count runs off
/// the thread that built it: construct and drive it on the same current-thread
/// runtime. An assertion failing on the pool surfaces on the requesting worker
/// when the count is taken (see `Offloaded::take`), so it fails the test.
pub fn gated_input_accounting() -> (
    aiperf_core::request_execution::token_accounting::RecordTokenAccounting,
    std::sync::mpsc::Receiver<()>,
    std::sync::mpsc::Sender<()>,
) {
    use aiperf_core::request_execution::token_accounting::{
        EndpointInputTokenCounter, InputTokenCounter, RecordTokenAccounting, SentRequestInputs,
    };
    use std::sync::{Arc, Mutex};

    struct GatedInput {
        reactor: std::thread::ThreadId,
        started: std::sync::mpsc::Sender<()>,
        gate: Mutex<std::sync::mpsc::Receiver<()>>,
        inner: EndpointInputTokenCounter,
    }

    impl InputTokenCounter for GatedInput {
        fn count_sent_input_tokens(
            &self,
            uuid: uuid::Uuid,
            sent: &dyn SentRequestInputs,
            authored: usize,
        ) -> Option<usize> {
            assert_ne!(std::thread::current().id(), self.reactor);
            // The receiver may be dropped by tests that do not wait for it.
            let _ = self.started.send(());
            let released = self
                .gate
                .lock()
                .unwrap()
                .recv_timeout(std::time::Duration::from_secs(30));
            assert!(released.is_ok(), "the gated count was never released");
            self.inner.count_sent_input_tokens(uuid, sent, authored)
        }

        fn needs_sent_inputs(&self) -> bool {
            self.inner.needs_sent_inputs()
        }

        fn needs_chat_messages(&self) -> bool {
            self.inner.needs_chat_messages()
        }

        fn has_blocking_io(&self) -> bool {
            true
        }
    }

    let (started, started_receiver) = std::sync::mpsc::channel();
    let (release, gate) = std::sync::mpsc::channel();
    let tokenizer = Arc::new(aiperf_core::tokenizers::ScalarOnlyTokenizer);
    let accounting = RecordTokenAccounting::new(
        tokenizer.clone(),
        Arc::new(GatedInput {
            reactor: std::thread::current().id(),
            started,
            gate: Mutex::new(gate),
            inner: EndpointInputTokenCounter::new(tokenizer, false),
        }),
    );
    (accounting, started_receiver, release)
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
pub async fn spawn_mock() -> String {
    let app = Router::new().route("/v1/chat/completions", post(chat_handler));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    format!("http://{addr}")
}
