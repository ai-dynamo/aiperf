// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use crate::common;
use common::*;

/// The `chat_embeddings` dialect POSTs a messages-array body to
/// `/v1/chat/embeddings`. It is a non-streaming embedding endpoint that
/// accepts Chat-shaped input. TTFT/ITL/TST metrics stay absent because
/// there are no token frames.
///
/// This test drives the mock server's dedicated `/v1/chat/embeddings`
/// route; the `--endpoint` flag overrides the descriptor's default
/// `/v1/embeddings` path.
#[tokio::test]
async fn test_chat_embeddings_produces_no_streaming_metrics() {
    let h = AIPerfHarness::new().await;
    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} \
         --url {} \
         --endpoint-type chat_embeddings \
         --endpoint /v1/chat/embeddings \
         --synthetic-input-tokens-mean 32 \
         --synthetic-input-tokens-stddev 4 \
         --request-count {DEFAULT_REQUEST_COUNT} \
         --concurrency {DEFAULT_CONCURRENCY} \
         --workers-max {DEFAULT_CONCURRENCY} \
         --tokenizer builtin \
         --ui simple",
        h.mock.url
    ));
    assert!(r.success(), "chat_embeddings run failed: {}", r.stderr);
    assert_eq!(r.artifacts.request_count() as u32, DEFAULT_REQUEST_COUNT);

    let json = r.artifacts.json();

    assert!(json["time_to_first_token"].is_null());
    assert!(json["inter_token_latency"].is_null());
    assert!(json["time_to_second_token"].is_null());

    assert!(!json["request_latency"].is_null());
    assert!(!json["request_throughput"].is_null());
}

/// Requesting streaming on a non-streaming endpoint follows the oracle: warn,
/// disable it, and complete an ordinary non-streaming request.
#[tokio::test]
async fn test_unsupported_streaming_warns_and_disables() {
    let mut config = tuned_mock_config(1.0, 0.0);
    config.request_capture_capacity = 8;
    let h = AIPerfHarness::new_with(config).await;
    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} \
         --url {} \
         --endpoint-type chat_embeddings \
         --endpoint /v1/chat/embeddings \
         --streaming \
         --synthetic-input-tokens-mean 32 \
         --synthetic-input-tokens-stddev 4 \
         --request-count 1 \
         --concurrency 1 \
         --workers-max 1 \
         --tokenizer builtin \
         --ui none",
        h.mock.url
    ));
    assert!(
        r.success(),
        "unsupported streaming must not reject the run: {}",
        r.stderr
    );
    const WARNING: &str = "Streaming is not supported for endpoint type 'chat_embeddings'. Streaming will be disabled.";
    // Planning logs reach the console on stdout and the execution child's on
    // stderr; count both so the single warning is pinned wherever it lands.
    assert_eq!(
        r.stdout.matches(WARNING).count() + r.stderr.matches(WARNING).count(),
        1,
        "the fallback must warn exactly once:\nstdout:\n{}\nstderr:\n{}",
        r.stdout,
        r.stderr
    );
    assert_eq!(r.artifacts.request_count(), 1.0);
    assert!(r.artifacts.json()["time_to_first_token"].is_null());
    assert_eq!(
        r.artifacts.json()["input_config"]["endpoint"]["streaming"],
        serde_json::Value::Bool(false),
        "the exported input config records the effective non-streaming policy"
    );
    let captures = h.mock.state.request_captures();
    let requests = captures
        .iter()
        .filter(|capture| capture.route == "/v1/chat/embeddings")
        .collect::<Vec<_>>();
    assert_eq!(requests.len(), 1, "expected one embeddings POST");
    let body: serde_json::Value = serde_json::from_slice(&requests[0].body).unwrap();
    assert_eq!(body.get("stream"), Some(&serde_json::Value::Bool(false)));
    assert!(body.get("stream_options").is_none());
}

/// Chat embeddings retain the mock's usage in both count modes. Server-count
/// mode additionally promotes `usage.prompt_tokens` to ISL per record and in
/// the exported summary.
#[tokio::test]
async fn test_chat_embeddings_usage_reaches_metrics_and_server_token_counts() {
    const OUTPUT_USAGE_METRICS: [&str; 12] = [
        "usage_completion_tokens",
        "usage_total_tokens",
        "usage_reasoning_tokens",
        "usage_completion_audio_tokens",
        "usage_accepted_prediction_tokens",
        "usage_rejected_prediction_tokens",
        "total_usage_completion_tokens",
        "total_usage_total_tokens",
        "total_usage_reasoning_tokens",
        "total_usage_completion_audio_tokens",
        "total_usage_accepted_prediction_tokens",
        "total_usage_rejected_prediction_tokens",
    ];

    let h = AIPerfHarness::new().await;
    for use_server_token_count in [false, true] {
        let server_count_flag = if use_server_token_count {
            "--use-server-token-count"
        } else {
            ""
        };
        let artifact_subdir = if use_server_token_count {
            "server-counts"
        } else {
            "client-counts"
        };
        let r = h.run_in(
            &format!(
                "--model {DEFAULT_MODEL} \
                 --url {} \
                 --endpoint-type chat_embeddings \
                 --endpoint /v1/chat/embeddings \
                 --synthetic-input-tokens-mean 32 \
                 --synthetic-input-tokens-stddev 4 \
                 --request-count {DEFAULT_REQUEST_COUNT} \
                 --concurrency {DEFAULT_CONCURRENCY} \
                 --workers-max {DEFAULT_CONCURRENCY} \
                 --tokenizer builtin \
                 --ui none \
                 {server_count_flag}",
                h.mock.url
            ),
            artifact_subdir,
        );
        assert!(r.success(), "chat_embeddings run failed: {}", r.stderr);

        let json = r.artifacts.json();
        assert!(
            json["usage_prompt_tokens"]["avg"]
                .as_f64()
                .is_some_and(|value| value > 0.0),
            "server prompt usage must reach the summary: {json}"
        );
        for metric in OUTPUT_USAGE_METRICS {
            assert!(
                json.get(metric).is_none(),
                "non-token chat_embeddings must omit {metric} from the summary: {json}"
            );
        }
        assert!(
            json.get("output_sequence_length").is_none(),
            "chat_embeddings must omit summary OSL: {json}"
        );
        if use_server_token_count {
            assert_eq!(
                json["input_sequence_length"]["avg"], json["usage_prompt_tokens"]["avg"],
                "server-count ISL must come from usage: {json}"
            );
        }

        let records = r.artifacts.jsonl();
        assert_eq!(records.len(), DEFAULT_REQUEST_COUNT as usize);
        for record in records {
            for metric in OUTPUT_USAGE_METRICS {
                assert!(
                    record["metrics"].get(metric).is_none(),
                    "non-token chat_embeddings must omit {metric} from the record: {record}"
                );
            }
            assert!(
                record["metrics"].get("output_sequence_length").is_none(),
                "chat_embeddings must omit per-record OSL: {record}"
            );
            let usage = record["metrics"]["usage_prompt_tokens"]["value"]
                .as_f64()
                .unwrap_or_else(|| panic!("missing per-record prompt usage: {record}"));
            assert!(usage > 0.0, "prompt usage must be measured: {record}");
            if use_server_token_count {
                assert_eq!(
                    record["metrics"]["input_sequence_length"]["value"].as_f64(),
                    Some(usage),
                    "server-count per-record ISL must come from usage: {record}"
                );
            }
        }
    }
}

/// Successful embeddings omit output_sequence_length natively.
/// The pinned oracle (62510dc2b) emits OSL = 0 per record and a zeroed
/// summary (its parser tokenizes the empty-string text channel to zero);
/// native suppresses the metric at the capability gate.
#[tokio::test]
async fn test_embeddings_omit_output_sequence_length() {
    let h = AIPerfHarness::new().await;
    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} \
         --url {} \
         --endpoint-type embeddings \
         --synthetic-input-tokens-mean 32 \
         --synthetic-input-tokens-stddev 4 \
         --request-count {DEFAULT_REQUEST_COUNT} \
         --concurrency {DEFAULT_CONCURRENCY} \
         --workers-max {DEFAULT_CONCURRENCY} \
         --tokenizer builtin \
         --ui none",
        h.mock.url
    ));
    assert!(r.success(), "embeddings run failed: {}", r.stderr);

    let json = r.artifacts.json();
    assert!(
        json.get("output_sequence_length").is_none(),
        "native omits the summary OSL key for embeddings (absent, not null): {json}"
    );
    let records = r.artifacts.jsonl();
    assert_eq!(
        records.len(),
        DEFAULT_REQUEST_COUNT as usize,
        "every request produced a record (the witness is not vacuous)"
    );
    for record in &records {
        assert!(
            record
                .get("metrics")
                .and_then(|m| m.get("output_sequence_length"))
                .is_none(),
            "native omits the per-record OSL key (absent, not null): {record}"
        );
    }
}
