// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Parity: `usage_total_tokens` must stay absent when the provider
//! never reports a total-tokens synonym, matching Python's `Usage.total_tokens`,
//! which is a pure synonym lookup and never derives `prompt_tokens +
//! completion_tokens`. Anthropic's `messages` wire never emits `total_tokens`
//! (`anthropic_usage` in `rust/mock-server/src/handlers.rs`), so it exercises
//! the divergence.

use crate::common;
use common::*;

const REQUEST_COUNT: u32 = 4;

fn record_metric_keys(record: &serde_json::Value) -> Vec<String> {
    record
        .get("metrics")
        .and_then(|m| m.as_object())
        .map(|m| m.keys().cloned().collect())
        .unwrap_or_default()
}

fn metric_value(record: &serde_json::Value, tag: &str) -> Option<f64> {
    record
        .get("metrics")
        .and_then(|m| m.get(tag))
        .and_then(|m| m.get("value"))
        .and_then(serde_json::Value::as_f64)
}

/// Parses the split streamed `usage` pair out of an Anthropic `messages` raw
/// streaming response: `message_start` carries the input counts, and the LAST
/// `message_delta` carries only `output_tokens`. Returns
/// `(start_input_tokens, last_delta_usage_object)` exactly as the wire reported
/// it — never a derived total. Non-data packets and non-JSON SSE sentinels
/// (`[DONE]`, `event:` lines) are skipped; a JSON-looking payload that fails
/// to parse fails loudly.
fn wire_split_usage(record: &serde_json::Value) -> (Option<f64>, Option<serde_json::Value>) {
    let mut input_tokens = None;
    let mut last_delta_usage = None;
    for response in record["responses"].as_array().into_iter().flatten() {
        for packet in response["packets"].as_array().into_iter().flatten() {
            let Some(value) = packet["value"].as_str() else {
                // Non-data packets (perf envelopes, lifecycle frames) are not
                // SSE payloads.
                continue;
            };
            // SSE payloads may carry a `data: ` prefix; sentinels such as
            // `[DONE]` and `event:` lines are not JSON frames and carry no
            // usage data.
            let payload = value.strip_prefix("data: ").unwrap_or(value).trim_start();
            if !payload.starts_with('{') {
                continue;
            }
            let frame: serde_json::Value = serde_json::from_str(payload)
                .expect("raw data packet payload is the verbatim SSE frame JSON");
            match frame["type"].as_str() {
                Some("message_start") => {
                    input_tokens = frame["message"]["usage"]["input_tokens"].as_f64();
                }
                Some("message_delta") => {
                    if let Some(usage) = frame.get("usage") {
                        last_delta_usage = Some(usage.clone());
                    }
                }
                _ => {}
            }
        }
    }
    (input_tokens, last_delta_usage)
}

/// Parses the verbatim wire `usage` object out of a non-streaming Anthropic
/// `messages` raw response body.
fn wire_usage(record: &serde_json::Value) -> serde_json::Value {
    let text = record["responses"][0]["text"]
        .as_str()
        .expect("non-streaming response body is a JSON string");
    let body: serde_json::Value = serde_json::from_str(text).expect("response body is valid JSON");
    body["usage"].clone()
}

#[tokio::test]
async fn anthropic_messages_never_derives_usage_total_tokens() {
    let h = AIPerfHarness::new().await;
    let r = h.run(&format!(
        "--model claude-mock --url {} --endpoint-type messages \
         --request-count {REQUEST_COUNT} --concurrency 2 --workers-max 1 \
         --synthetic-input-tokens-mean 8 --synthetic-input-tokens-stddev 0 \
         --output-tokens-mean 4 --export-level raw --ui simple",
        h.mock.url
    ));
    assert!(r.success(), "stderr: {}", r.stderr);

    let records = r.artifacts.raw_records();
    assert_eq!(records.len(), REQUEST_COUNT as usize);
    for record in &records {
        assert_eq!(record["status"], 200, "request failed: {record}");
    }

    let profile_records = r.artifacts.jsonl();
    assert_eq!(profile_records.len(), REQUEST_COUNT as usize);
    for raw in &records {
        let request_id = raw["metadata"]["x_request_id"]
            .as_str()
            .expect("raw record has metadata.x_request_id");
        let profiled = profile_records
            .iter()
            .find(|p| p["metadata"]["x_request_id"].as_str() == Some(request_id))
            .unwrap_or_else(|| panic!("no profiled record for x_request_id {request_id}"));
        let keys = record_metric_keys(profiled);
        assert!(
            keys.iter().any(|k| k == "usage_prompt_tokens"),
            "expected usage_prompt_tokens in record metrics: {profiled}"
        );
        assert!(
            keys.iter().any(|k| k == "usage_completion_tokens"),
            "expected usage_completion_tokens in record metrics: {profiled}"
        );
        assert!(
            !keys.iter().any(|k| k == "usage_total_tokens"),
            "usage_total_tokens must stay absent when Anthropic never reports it: {profiled}"
        );

        // Verbatim provider fields feed the normalized metrics unaltered: the
        // wire `input_tokens`/`output_tokens` values must reach
        // `usage_prompt_tokens`/`usage_completion_tokens` exactly, proving
        // this is a synonym pass-through and not a re-derived quantity.
        let wire = wire_usage(raw);
        assert_eq!(
            metric_value(profiled, "usage_prompt_tokens"),
            wire["input_tokens"].as_f64(),
            "usage_prompt_tokens must equal the verbatim wire input_tokens: raw={raw} profiled={profiled}"
        );
        assert_eq!(
            metric_value(profiled, "usage_completion_tokens"),
            wire["output_tokens"].as_f64(),
            "usage_completion_tokens must equal the verbatim wire output_tokens: raw={raw} profiled={profiled}"
        );
    }

    let summary = r.artifacts.json();
    assert!(
        summary.get("usage_total_tokens").is_none() || summary["usage_total_tokens"].is_null(),
        "summary usage_total_tokens must stay absent: {summary}"
    );
}

/// Anthropic's streamed `messages` wire splits usage across two frames:
/// `message_start` reports `{input_tokens, output_tokens: 1}` (the API's
/// opening accounting), and the later `message_delta` reports only
/// `{output_tokens}` — no `input_tokens` key at all. Before record reduction,
/// Python's Messages endpoint reconciles these split fields
/// (oracle `62510dc2b`). Rust's Messages
/// endpoint must likewise retain the reported input count and the final
/// output count, without synthesizing a total that neither frame reported.
///
/// The scenario needs the mock's `anthropic_split_usage` opt-in: the
/// mock's DEFAULT `message_delta` carries the cumulative usage
/// object (the oracle's default shape), so the split shape this test pins
/// must be requested explicitly. The cumulative default is pinned separately
/// by `anthropic_messages_streaming_cumulative_usage_is_the_default`.
#[tokio::test]
async fn anthropic_messages_streaming_reconciles_split_usage_without_deriving_total_tokens() {
    let cfg = MockServerConfig {
        fast: true,
        workers: 8,
        no_tokenizer: true,
        anthropic_split_usage: true,
        ..Default::default()
    };
    let h = AIPerfHarness::new_with(cfg).await;
    let r = h.run(&format!(
        "--model claude-mock --url {} --endpoint-type messages --streaming \
         --request-count {REQUEST_COUNT} --concurrency 2 --workers-max 1 \
         --synthetic-input-tokens-mean 8 --synthetic-input-tokens-stddev 0 \
         --output-tokens-mean 4 --export-level raw --ui simple",
        h.mock.url
    ));
    assert!(r.success(), "stderr: {}", r.stderr);

    let records = r.artifacts.raw_records();
    assert_eq!(records.len(), REQUEST_COUNT as usize);
    for record in &records {
        assert_eq!(record["status"], 200, "request failed: {record}");
    }

    let profile_records = r.artifacts.jsonl();
    assert_eq!(profile_records.len(), REQUEST_COUNT as usize);
    for raw in &records {
        let request_id = raw["metadata"]["x_request_id"]
            .as_str()
            .expect("raw record has metadata.x_request_id");
        let profiled = profile_records
            .iter()
            .find(|p| p["metadata"]["x_request_id"].as_str() == Some(request_id))
            .unwrap_or_else(|| panic!("no profiled record for x_request_id {request_id}"));
        let keys = record_metric_keys(profiled);

        // The fold must retain the wire's own split fields verbatim: the
        // profiled prompt count is `message_start`'s `input_tokens` and the
        // completion count is the LAST `message_delta`'s `output_tokens`.
        // The mock bills its own tokenization, so pin the wire values rather
        // than a workload constant.
        let (wire_input, last_delta) = wire_split_usage(raw);
        assert!(
            wire_input.is_some(),
            "raw record has no message_start input_tokens: {raw}"
        );
        let last_delta = last_delta.expect("raw record has a message_delta usage frame");
        assert!(
            last_delta.get("input_tokens").is_none(),
            "scenario must stay the split shape: the final message_delta carries no input_tokens (a cumulative frame would leave the fold untested): {last_delta}"
        );
        assert!(
            last_delta.get("total_tokens").is_none(),
            "scenario must stay the split shape: the final message_delta carries no total_tokens: {last_delta}"
        );
        let wire_output = last_delta["output_tokens"].as_f64();
        assert!(
            wire_output.is_some(),
            "final message_delta carries output_tokens: {last_delta}"
        );
        assert_eq!(
            metric_value(profiled, "usage_prompt_tokens"),
            wire_input,
            "split usage must retain the message_start input_tokens verbatim: raw={raw} profiled={profiled}"
        );
        assert_eq!(
            metric_value(profiled, "usage_completion_tokens"),
            wire_output,
            "split usage must report the final message_delta output_tokens verbatim: raw={raw} profiled={profiled}"
        );
        assert!(
            !keys.iter().any(|k| k == "usage_total_tokens"),
            "usage_total_tokens must stay absent when Anthropic never reports it: {profiled}"
        );
    }
}

/// The default (oracle-aligned): `message_delta` carries the
/// CUMULATIVE usage object — the final frame reports `input_tokens`, so
/// `usage_prompt_tokens` IS reported.
#[tokio::test]
async fn anthropic_messages_streaming_cumulative_usage_is_the_default() {
    let h = AIPerfHarness::new().await;
    let r = h.run(&format!(
        "--model claude-mock --url {} --endpoint-type messages --streaming \
         --request-count {REQUEST_COUNT} --concurrency 2 --workers-max 1 \
         --synthetic-input-tokens-mean 8 --synthetic-input-tokens-stddev 0 \
         --output-tokens-mean 4 --export-level raw --ui simple",
        h.mock.url
    ));
    assert!(r.success(), "stderr: {}", r.stderr);

    let records = r.artifacts.raw_records();
    assert_eq!(records.len(), REQUEST_COUNT as usize);
    for record in &records {
        assert_eq!(record["status"], 200, "request failed: {record}");
    }

    let profile_records = r.artifacts.jsonl();
    assert_eq!(profile_records.len(), REQUEST_COUNT as usize);
    for record in &profile_records {
        let keys = record_metric_keys(record);
        assert!(
            keys.iter().any(|k| k == "usage_prompt_tokens"),
            "the default message_delta reports cumulative usage incl. input_tokens: {record}"
        );
        assert!(
            keys.iter().any(|k| k == "usage_completion_tokens"),
            "expected usage_completion_tokens from the final message_delta frame: {record}"
        );
    }
}
