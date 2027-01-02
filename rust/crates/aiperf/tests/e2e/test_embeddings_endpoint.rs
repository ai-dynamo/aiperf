// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use crate::common;
use common::*;

use serde_json::{Value, json};

#[tokio::test]
async fn test_basic_embeddings() {
    let h = AIPerfHarness::new().await;
    let r = h.run(&format!(
        "--model nomic-ai/nomic-embed-text-v1.5 \
         --url {} \
         --endpoint-type embeddings \
         --request-count {DEFAULT_REQUEST_COUNT} \
         --concurrency {DEFAULT_CONCURRENCY} \
         --workers-max {DEFAULT_CONCURRENCY} \
         --ui simple",
        h.mock.url
    ));
    assert_eq!(r.artifacts.request_count() as u32, DEFAULT_REQUEST_COUNT);
    assert!(
        r.artifacts
            .json()
            .get("time_to_first_token")
            .is_none_or(|v| v.is_null())
    );
}

async fn assert_fixed_embeddings_response(endpoint_type: &str, path: &'static str, body: Value) {
    let server = FixedJsonServer::start(path, body.clone());
    let h = AIPerfHarness::new().await;
    let r = h.run(&format!(
        "--model mock-model --url {} --endpoint-type {endpoint_type} --endpoint {path} \
         --tokenizer builtin --synthetic-input-tokens-mean 8 \
         --synthetic-input-tokens-stddev 0 --request-count 3 --concurrency 1 \
         --workers-max 1 --export-level raw --ui simple",
        server.url
    ));
    // A successful native run requires a parsed content frame; raw artifacts keep only wire bytes.
    assert!(
        r.success(),
        "{endpoint_type} run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        r.exit_code,
        r.stdout,
        r.stderr
    );
    assert_eq!(r.artifacts.request_count() as u32, 3);
    let raw = r.artifacts.raw_records();
    assert_eq!(raw.len(), 3, "{endpoint_type} lost raw records");
    for record in &raw {
        assert_eq!(record["status"], 200, "response failed: {record}");
        assert!(record["error"].is_null(), "response errored: {record}");
        let text = record["responses"][0]["text"]
            .as_str()
            .expect("raw record retains non-streaming response");
        let wire: Value = serde_json::from_str(text).expect("valid response JSON");
        assert_eq!(wire, body, "raw record changed fixture response");
    }
    let records = r.artifacts.jsonl();
    assert_eq!(records.len(), 3, "{endpoint_type} lost profiled records");
    for record in &records {
        assert!(record["error"].is_null(), "profile error: {record}");
        if endpoint_type == "chat_embeddings" {
            // The flexible chat endpoint preserves provider usage; the strict
            // embeddings endpoint deliberately does not report it.
            assert_eq!(
                record["metrics"]["usage_prompt_tokens"]["value"], 2,
                "{record}"
            );
        } else {
            assert!(
                record["metrics"]
                    .as_object()
                    .is_some_and(|metrics| metrics.keys().all(|key| !key.starts_with("usage_"))),
                "strict embeddings usage should remain unreported: {record}"
            );
        }
    }
}

/// The pinned oracle's `EmbeddingsEndpoint._validate_and_get_turn` logs
/// `Max_tokens is provided but is not supported for embeddings.` at ERROR level
/// and drops the field. A run whose turns carry an output-length budget must
/// surface that line in its own run log and still complete successfully.
#[tokio::test]
async fn embeddings_report_unsupported_max_tokens_in_the_run_log() {
    // Fewer unique conversations than requests: a per-request diagnostic then
    // repeats for every reused conversation, while a preparation-time one is
    // bounded by the formatted plans. With one conversation per request the
    // two are indistinguishable by count.
    const DIAGNOSTIC_CONVERSATIONS: u32 = 2;
    const DIAGNOSTIC: &str = "Max_tokens is provided but is not supported for embeddings.";
    let h = AIPerfHarness::new().await;
    let r = h.run(&format!(
        "--model nomic-ai/nomic-embed-text-v1.5 \
         --url {} \
         --endpoint-type embeddings \
         --tokenizer builtin \
         --output-tokens-mean 4 \
         --output-tokens-stddev 0 \
         --num-conversations {DIAGNOSTIC_CONVERSATIONS} \
         --request-count {DEFAULT_REQUEST_COUNT} \
         --concurrency {DEFAULT_CONCURRENCY} \
         --workers-max {DEFAULT_CONCURRENCY} \
         --ui simple",
        h.mock.url
    ));
    assert!(
        r.success(),
        "embeddings run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        r.exit_code,
        r.stdout,
        r.stderr
    );
    let log = std::fs::read_to_string(
        r.artifacts
            .find_file("**/aiperf.log")
            .expect("logs/aiperf.log should exist"),
    )
    .unwrap_or_default();
    let diagnostic_lines: Vec<&str> = log
        .lines()
        .filter(|line| line.contains(DIAGNOSTIC))
        .collect();
    assert!(
        !diagnostic_lines.is_empty(),
        "run log lost the unsupported max_tokens diagnostic:\n{log}"
    );
    for line in &diagnostic_lines {
        assert!(
            line.contains(" ERROR "),
            "the diagnostic must be logged at ERROR level: {line}"
        );
    }
    // Native formats each turn's plan at preparation, so the line fires once
    // per formatted plan rather than once per request (a turn may also be
    // formatted more than once). Pin it two ways: every line precedes the
    // profiling phase start, and the count is bounded by the unique
    // conversations rather than growing with the dispatched requests.
    let phase_start = log
        .lines()
        .position(|line| line.contains("Phase profiling (profiling) started"))
        .unwrap_or_else(|| panic!("run log has no profiling phase start:\n{log}"));
    let last_diagnostic = log
        .lines()
        .enumerate()
        .filter(|(_, line)| line.contains(DIAGNOSTIC))
        .map(|(index, _)| index)
        .last()
        .expect("diagnostic lines were found above");
    assert!(
        last_diagnostic < phase_start,
        "the diagnostic must be preparation-time, not emitted during dispatch:\n{log}"
    );
    assert!(
        diagnostic_lines.len() < DEFAULT_REQUEST_COUNT as usize,
        "the diagnostic must be preparation-time, not once per request: saw {} line(s) \
         for {DEFAULT_REQUEST_COUNT} requests over {DIAGNOSTIC_CONVERSATIONS} conversations:\n{log}",
        diagnostic_lines.len()
    );
}

#[tokio::test]
async fn zero_dimension_embedding_response_completes_natively() {
    assert_fixed_embeddings_response(
        "embeddings",
        "/v1/embeddings",
        json!({
            "data": [{"object": "embedding", "embedding": []}],
            "usage": {"prompt_tokens": 2, "total_tokens": 2},
        }),
    )
    .await;
}

#[tokio::test]
async fn mixed_tag_chat_embedding_response_completes_natively() {
    assert_fixed_embeddings_response(
        "chat_embeddings",
        "/v1/chat/embeddings",
        json!({
            "data": [
                {"object": "embedding", "embedding": []},
                {"object": "other", "embedding": [2.0]},
            ],
            "usage": {"prompt_tokens": 2, "total_tokens": 2},
        }),
    )
    .await;
}

#[tokio::test]
async fn malformed_embedding_batch_fails_in_native_raw_records() {
    let server = FixedJsonServer::start(
        "/v1/embeddings",
        json!({"data": [
            {"object": "embedding", "embedding": [1.0]},
            {"object": "embedding", "embedding": ["not a vector"]},
        ]}),
    );
    let h = AIPerfHarness::new().await;
    let r = h.run(&format!(
        "--model mock-model --url {} --endpoint-type embeddings \
         --tokenizer builtin --synthetic-input-tokens-mean 8 \
         --synthetic-input-tokens-stddev 0 --request-count 2 --concurrency 1 \
         --workers-max 1 --export-level raw --ui simple",
        server.url
    ));
    assert!(!r.success(), "malformed batch should fail the run");
    let raw = r.artifacts.raw_records();
    assert_eq!(raw.len(), 2, "failed requests still retain raw records");
    for record in &raw {
        assert_eq!(
            record["status"], 200,
            "server returned HTTP error: {record}"
        );
        assert_eq!(
            record["error"]["type"], "NativeRequestError",
            "HTTP 200 with malformed embeddings must fail during response handling: {record}"
        );
        assert!(
            record["responses"][0]["text"]
                .as_str()
                .is_some_and(|text| text.contains("not a vector")),
            "raw record must retain the malformed response: {record}"
        );
    }
}

#[tokio::test]
async fn inner_empty_bare_embedding_vectors_fail_natively() {
    // Class (c), escalated — interim keep native: bare
    // `embeddings`/`embedding` shapes carrying an empty inner vector are
    // admitted by the pinned oracle (`try_extract_embeddings`
    // applies no inner-nonempty check), while the native flexible extractor's
    // `number_array` rejects empty inners. The run fails; raw records retain
    // the HTTP 200 wire body with a typed request error.
    for body in [json!({"embeddings": [[]]}), json!({"embedding": [[]]})] {
        let server = FixedJsonServer::start("/v1/embeddings", body.clone());
        let h = AIPerfHarness::new().await;
        let r = h.run(&format!(
            "--model mock-model --url {} --endpoint-type embeddings \
             --tokenizer builtin --synthetic-input-tokens-mean 8 \
             --synthetic-input-tokens-stddev 0 --request-count 2 --concurrency 1 \
             --workers-max 1 --export-level raw --ui simple",
            server.url
        ));
        assert!(!r.success(), "inner-empty bare vector should fail the run");
        let raw = r.artifacts.raw_records();
        assert_eq!(raw.len(), 2, "failed requests still retain raw records");
        for record in &raw {
            assert_eq!(
                record["status"], 200,
                "server returned HTTP error: {record}"
            );
            assert_eq!(
                record["error"]["type"], "NativeRequestError",
                "HTTP 200 with an inner-empty bare vector must fail during response handling: {record}"
            );
            assert!(
                record["responses"][0]["text"]
                    .as_str()
                    .is_some_and(|text| text.contains("[[]]")),
                "raw record must retain the inner-empty response: {record}"
            );
        }
    }
}

#[tokio::test]
async fn malformed_bare_root_embedding_batch_fails_natively() {
    // A non-strict root `embeddings`/`embedding` batch is usable only when
    // every member is a non-empty numeric vector. Dropping malformed members
    // would report a batch the server never sent (`{"embeddings":[[0.1],"oops"]}`
    // as `[[0.1]]`, `{"embeddings":[[],[1]]}` as `[[1.0]]`), so the run must
    // fail, retaining the HTTP 200 wire body.
    for body in [
        json!({"embeddings": [[0.1], "oops"]}),
        json!({"embeddings": [[], [1]]}),
        json!({"embedding": [[0.1], null]}),
    ] {
        let server = FixedJsonServer::start("/v1/embeddings", body.clone());
        let h = AIPerfHarness::new().await;
        let r = h.run(&format!(
            "--model mock-model --url {} --endpoint-type chat_embeddings \
             --tokenizer builtin --synthetic-input-tokens-mean 8 \
             --synthetic-input-tokens-stddev 0 --request-count 2 --concurrency 1 \
             --workers-max 1 --export-level raw --ui simple",
            server.url
        ));
        assert!(
            !r.success(),
            "malformed bare batch {body} should fail the run:\nstdout:\n{}\nstderr:\n{}",
            r.stdout,
            r.stderr
        );
        let raw = r.artifacts.raw_records();
        assert_eq!(raw.len(), 2, "failed requests still retain raw records");
        for record in &raw {
            assert_eq!(
                record["status"], 200,
                "server returned HTTP error: {record}"
            );
            assert_eq!(
                record["error"]["type"], "NativeRequestError",
                "HTTP 200 with a malformed bare batch must fail during response handling: {record}"
            );
            let text = record["responses"][0]["text"]
                .as_str()
                .expect("raw record retains the non-streaming response");
            let wire: Value = serde_json::from_str(text).expect("valid response JSON");
            assert_eq!(
                wire, body,
                "raw record must retain the malformed bare batch unchanged"
            );
        }
    }
}

#[tokio::test]
async fn nim_embeddings_fixed_response_completes_natively() {
    // The NIM embeddings wire path (strict parse) through the native
    // binary; the multimodal payload shaping is covered end-to-end by
    // test_graph_current_media's nim_embeddings cases.
    assert_fixed_embeddings_response(
        "nim_embeddings",
        "/v1/embeddings",
        json!({
            "data": [{"object": "embedding", "embedding": [0.25, -0.5]}],
            "usage": {"prompt_tokens": 2, "total_tokens": 2},
        }),
    )
    .await;
}

#[tokio::test]
async fn nim_embeddings_malformed_batch_fails_in_native_raw_records() {
    // A 200 with an invalid vector entry must fail during response
    // handling, matching the shared strict-parse error path.
    let server = FixedJsonServer::start(
        "/v1/embeddings",
        json!({"data": [
            {"object": "embedding", "embedding": [1.0]},
            {"object": "embedding", "embedding": ["not a vector"]},
        ]}),
    );
    let h = AIPerfHarness::new().await;
    let r = h.run(&format!(
        "--model mock-model --url {} --endpoint-type nim_embeddings \
         --tokenizer builtin --synthetic-input-tokens-mean 8 \
         --synthetic-input-tokens-stddev 0 --request-count 2 --concurrency 1 \
         --workers-max 1 --export-level raw --ui simple",
        server.url
    ));
    assert!(!r.success(), "malformed batch should fail the run");
    let raw = r.artifacts.raw_records();
    assert_eq!(raw.len(), 2, "failed requests still retain raw records");
    for record in &raw {
        assert_eq!(
            record["status"], 200,
            "server returned HTTP error: {record}"
        );
        assert_eq!(
            record["error"]["type"], "NativeRequestError",
            "HTTP 200 with malformed embeddings must fail during response handling: {record}"
        );
    }
}
