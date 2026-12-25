// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Visible `output_sequence_length` is tokenizer output over the
//! reconstructed response text, not one count per SSE chunk/response event.
//!
//! The TGI (`huggingface_generate`) dialect is the sharpest reproduction: the
//! mock streams one SSE frame per its own ~4-char-snapped-to-whitespace
//! "token", which never lines up with a real BPE tokenizer's token boundaries
//! over the same reconstructed text.

use crate::common;
use common::*;

use aiperf_core::model::exchange::TextTokenizer;
use aiperf_core::tokenizers::TiktokenEncoding;
use aiperf_core::tokenizers::TiktokenTokenizer;
use serde_json::Value;

const OSL: usize = 24;

/// Zero-jitter, no-scheduler mock so response shape is deterministic: fixed
/// output-token count, response text cycled from the request's own prompt
/// tokens (see `mock-server/src/tokens.rs::cycle_tokens`).
fn fast_mock_config() -> MockServerConfig {
    MockServerConfig {
        no_tokenizer: true,
        ttft: 0.0,
        itl: 0.0,
        ttft_jitter_cv: 0.0,
        itl_jitter_cv: 0.0,
        scheduler_enabled: false,
        fixed_output_tokens: Some(OSL),
        workers: 1,
        ..Default::default()
    }
}

fn x_request_id(record: &Value) -> &str {
    record["metadata"]["x_request_id"]
        .as_str()
        .expect("x_request_id present")
}

/// Reconstruct a TGI stream's response content by concatenating each SSE
/// frame's `token.text`, mirroring the production reduction in
/// `request-execution/src/reduce.rs::visible_token_counts`.
fn reconstruct_tgi_content(record: &Value) -> String {
    record["responses"]
        .as_array()
        .expect("responses array")
        .iter()
        .filter_map(|frame| {
            frame["packets"].as_array().and_then(|packets| {
                packets
                    .iter()
                    .find_map(|p| (p["name"] == "data").then(|| p["value"].as_str()).flatten())
            })
        })
        .filter(|raw| *raw != "[DONE]")
        .filter_map(|raw| serde_json::from_str::<Value>(raw).ok())
        .filter_map(|chunk| chunk["token"]["text"].as_str().map(str::to_string))
        .collect()
}

/// Count of streamed data frames carrying a `token`, i.e. what a per-response-event
/// counter would report as OSL (the wrong count this test must not see).
fn response_token_frame_count(record: &Value) -> usize {
    record["responses"]
        .as_array()
        .expect("responses array")
        .iter()
        .filter_map(|frame| {
            frame["packets"].as_array().and_then(|packets| {
                packets
                    .iter()
                    .find_map(|p| (p["name"] == "data").then(|| p["value"].as_str()).flatten())
            })
        })
        .filter(|raw| *raw != "[DONE]")
        .filter_map(|raw| serde_json::from_str::<Value>(raw).ok())
        .filter(|chunk| chunk["token"].is_object())
        .count()
}

#[tokio::test]
async fn test_huggingface_generate_streaming_visible_osl_matches_tokenizer_over_reconstructed_text()
{
    let h = AIPerfHarness::new_with(fast_mock_config()).await;
    let r = h.run(&format!(
        "--model gpt-4 --url {} --endpoint-type huggingface_generate --streaming \
         --tokenizer cl100k_base \
         --concurrency 1 --request-count 4 \
         --synthetic-input-tokens-mean 48 --synthetic-input-tokens-stddev 0 \
         --output-tokens-mean {OSL} --output-tokens-stddev 0 \
         --export-level raw --ui simple",
        h.mock.url
    ));
    assert!(
        r.success(),
        "run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        r.exit_code,
        r.stdout,
        r.stderr
    );

    let tokenizer = TiktokenTokenizer::new(TiktokenEncoding::Cl100kBase);
    let metric_rows = r.artifacts.jsonl();
    let raw_rows = r.artifacts.raw_records();
    assert_eq!(metric_rows.len(), 4, "expected 4 per-record metric rows");
    assert_eq!(raw_rows.len(), 4, "expected 4 raw records");

    let mut saw_divergence_from_frame_count = false;
    for raw in &raw_rows {
        let uuid = x_request_id(raw);
        let metric_row = metric_rows
            .iter()
            .find(|row| x_request_id(row) == uuid)
            .unwrap_or_else(|| panic!("no metric row for x_request_id {uuid}"));

        let reported_osl = metric_row["metrics"]["output_sequence_length"]["value"]
            .as_f64()
            .unwrap_or_else(|| {
                panic!("record {uuid}: missing output_sequence_length\n{metric_row}")
            });

        let content = reconstruct_tgi_content(raw);
        assert!(
            !content.is_empty(),
            "record {uuid}: empty reconstructed content"
        );
        let expected_osl = tokenizer
            .count(&content)
            .expect("tokenizing the reconstructed response text");

        assert_eq!(
            reported_osl.round() as usize,
            expected_osl,
            "record {uuid}: visible OSL must equal the tokenizer's count over the \
             reconstructed response text, not the mock's per-chunk generation count"
        );

        let frame_count = response_token_frame_count(raw);
        assert_eq!(
            frame_count, OSL,
            "record {uuid}: sanity check — the mock always emits exactly OSL token frames"
        );
        if expected_osl != frame_count {
            saw_divergence_from_frame_count = true;
        }
    }

    assert!(
        saw_divergence_from_frame_count,
        "expected at least one record where the tokenizer count over reconstructed text \
         diverges from the mock's per-SSE-frame token count, proving OSL is not a \
         chunk-count proxy"
    );
}

#[tokio::test]
async fn test_huggingface_generate_non_streaming_visible_osl_matches_tokenizer_over_response_text()
{
    let h = AIPerfHarness::new_with(fast_mock_config()).await;
    let r = h.run(&format!(
        "--model gpt-4 --url {} --endpoint-type huggingface_generate \
         --tokenizer cl100k_base \
         --concurrency 1 --request-count 4 \
         --synthetic-input-tokens-mean 48 --synthetic-input-tokens-stddev 0 \
         --output-tokens-mean {OSL} --output-tokens-stddev 0 \
         --export-level raw --ui simple",
        h.mock.url
    ));
    assert!(
        r.success(),
        "run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        r.exit_code,
        r.stdout,
        r.stderr
    );

    let tokenizer = TiktokenTokenizer::new(TiktokenEncoding::Cl100kBase);
    let metric_rows = r.artifacts.jsonl();
    let raw_rows = r.artifacts.raw_records();
    assert_eq!(metric_rows.len(), 4);
    assert_eq!(raw_rows.len(), 4);

    for raw in &raw_rows {
        let uuid = x_request_id(raw);
        let metric_row = metric_rows
            .iter()
            .find(|row| x_request_id(row) == uuid)
            .unwrap_or_else(|| panic!("no metric row for x_request_id {uuid}"));

        let reported_osl = metric_row["metrics"]["output_sequence_length"]["value"]
            .as_f64()
            .unwrap_or_else(|| {
                panic!("record {uuid}: missing output_sequence_length\n{metric_row}")
            });

        let body = raw["responses"]
            .as_array()
            .expect("responses array")
            .iter()
            .find_map(|frame| frame.get("text").and_then(Value::as_str))
            .and_then(|text| serde_json::from_str::<Value>(text).ok())
            .unwrap_or_else(|| panic!("record {uuid}: could not parse non-streaming body"));
        let content = body["generated_text"]
            .as_str()
            .unwrap_or_else(|| panic!("record {uuid}: missing generated_text"));

        let expected_osl = tokenizer
            .count(content)
            .expect("tokenizing the response text");

        assert_eq!(
            reported_osl.round() as usize,
            expected_osl,
            "record {uuid}: visible OSL must equal the tokenizer's count over the response text"
        );
    }
}
