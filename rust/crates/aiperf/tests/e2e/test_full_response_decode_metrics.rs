// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! End-to-end coverage for the full-response decode metric family.
//!
//! `DecodeDuration` stops at the last content-bearing response; the
//! full-response family runs to the transport terminal. A streaming run whose
//! final frame is a usage-only chunk therefore reports a strictly larger
//! `full_decode_duration`, and that gap is what this test pins.
//! Ports SemiAnalysis agentx-harness 743fb82a.

use crate::common;
use common::*;
use serde_json::Value;

const TTFT_MS: f64 = 100.0;
const ITL_MS: f64 = 10.0;
const OSL: usize = 8;
const TRAILING_USAGE_DELAY_MS: f64 = 250.0;
const REQUEST_COUNT: usize = 3;
const EPSILON: f64 = 0.000_001;

fn metric(record: &Value, tag: &str) -> f64 {
    record["metrics"][tag]["value"]
        .as_f64()
        .unwrap_or_else(|| panic!("missing {tag} on per-record metric row: {record}"))
}

fn profile_args(url: &str, streaming: bool) -> String {
    let streaming = if streaming { "--streaming" } else { "" };
    format!(
        "--model gpt-4 --url {url} --endpoint-type chat --tokenizer cl100k_base {streaming} \
         --concurrency 1 --request-count {REQUEST_COUNT} \
         --synthetic-input-tokens-mean 64 --synthetic-input-tokens-stddev 0 \
         --output-tokens-mean {OSL} --output-tokens-stddev 0 \
         --export-level raw --ui simple"
    )
}

fn response_chunks(record: &Value) -> impl Iterator<Item = (i64, Value)> {
    record["responses"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|response| {
            let perf_ns = response["perf_ns"].as_i64()?;
            response["packets"]
                .as_array()?
                .iter()
                .filter(|packet| packet["name"] == "data")
                .filter_map(move |packet| {
                    serde_json::from_str(packet["value"].as_str()?)
                        .ok()
                        .map(|chunk| (perf_ns, chunk))
                })
                .next()
        })
}

fn assert_streaming_raw_records(records: &[Value]) {
    for (index, record) in records.iter().enumerate() {
        let timing = extract_timing(record);
        assert_eq!(timing.status, Some(200), "record {index}: {record}");
        assert_eq!(timing.osl, OSL, "record {index}: {record}");
        assert_eq!(
            timing.model.as_deref(),
            Some("gpt-4"),
            "record {index}: {record}"
        );
        assert!(record["error"].is_null(), "record {index}: {record}");
        assert_eq!(
            record["payload"]["stream"], true,
            "record {index}: {record}"
        );
        let ttft = timing
            .ttft_ms
            .unwrap_or_else(|| panic!("record {index} did not observe TTFT: {record}"));
        assert!(
            (ttft - TTFT_MS).abs() <= 40.0,
            "record {index}: TTFT {ttft:.2}ms differs from {TTFT_MS}ms"
        );
        let itl = timing
            .itl_ms
            .unwrap_or_else(|| panic!("record {index} did not observe ITL: {record}"));
        assert!(
            (itl - ITL_MS).abs() <= 2.0,
            "record {index}: ITL {itl:.2}ms differs from {ITL_MS}ms"
        );

        let chunks: Vec<_> = response_chunks(record).collect();
        let last_content = chunks
            .iter()
            .filter(|(_, chunk)| {
                chunk
                    .pointer("/choices/0/delta/content")
                    .and_then(Value::as_str)
                    .is_some()
            })
            .map(|(perf_ns, _)| *perf_ns)
            .next_back()
            .unwrap_or_else(|| panic!("record {index} has no content chunk: {record}"));
        let usage = chunks
            .iter()
            .find(|(_, chunk)| {
                chunk["choices"].as_array().is_some_and(Vec::is_empty) && chunk["usage"].is_object()
            })
            .map(|(perf_ns, _)| *perf_ns)
            .unwrap_or_else(|| panic!("record {index} has no usage-only terminal: {record}"));
        let terminal_gap_ms = (usage - last_content) as f64 / 1_000_000.0;
        assert!(
            terminal_gap_ms >= TRAILING_USAGE_DELAY_MS - 40.0,
            "record {index}: usage terminal arrived {terminal_gap_ms:.2}ms after content, \
             expected at least {}ms",
            TRAILING_USAGE_DELAY_MS - 40.0
        );
    }
}

#[tokio::test]
async fn full_response_decode_metrics_include_the_trailing_usage_terminal() {
    if cfg!(target_os = "macos") {
        return;
    }

    let mut cfg = tuned_mock_config(TTFT_MS, ITL_MS);
    cfg.trailing_usage_delay_ms = TRAILING_USAGE_DELAY_MS;
    let h = AIPerfHarness::new_with(cfg).await;

    let streaming = h.run_in(&profile_args(&h.mock.url, true), "streaming");
    assert!(
        streaming.success(),
        "streaming tuned run failed: {}",
        streaming.stderr
    );
    let raw_records = streaming.artifacts.raw_records();
    assert_eq!(raw_records.len(), REQUEST_COUNT, "expected raw records");
    if timing_fast_forwarded(&raw_records, TTFT_MS) {
        return;
    }
    assert_streaming_raw_records(&raw_records);

    let records = streaming.artifacts.jsonl();
    assert_eq!(records.len(), REQUEST_COUNT, "expected metric records");
    for record in &records {
        assert_eq!(record["metadata"]["benchmark_phase"], "profiling");
        assert_eq!(record["metadata"]["was_cancelled"], false);
        assert!(record["error"].is_null(), "successful stream: {record}");
        assert!(
            metric(record, "input_sequence_length") > 0.0,
            "streaming record needs a visible input sequence length: {record}"
        );
        let output_sequence_length = metric(record, "output_sequence_length");
        assert!(
            output_sequence_length >= 2.0,
            "streaming record needs at least two visible output tokens: {record}"
        );

        let decode_duration = metric(record, "decode_duration");
        let full_decode_duration = metric(record, "full_decode_duration");
        let full_itl = metric(record, "full_response_inter_token_latency");
        let full_throughput = metric(record, "full_response_output_token_throughput_per_user");
        assert!(
            full_decode_duration > decode_duration,
            "trailing usage terminal must extend full decode duration: {record}"
        );
        assert!(
            (full_itl - full_decode_duration / (output_sequence_length - 1.0)).abs() < EPSILON,
            "full-response ITL must use full decode duration: {record}"
        );
        assert!(
            (full_throughput - 1_000.0 / full_itl).abs() < EPSILON,
            "full-response throughput must be the reciprocal of full-response ITL: {record}"
        );
    }

    let non_streaming = h.run_in(&profile_args(&h.mock.url, false), "non-streaming");
    assert!(
        non_streaming.success(),
        "non-streaming tuned run failed: {}",
        non_streaming.stderr
    );
    let non_streaming_raw_records = non_streaming.artifacts.raw_records();
    assert_eq!(
        non_streaming_raw_records.len(),
        REQUEST_COUNT,
        "expected non-streaming raw records"
    );
    for (index, record) in non_streaming_raw_records.iter().enumerate() {
        assert_eq!(record["status"], 200, "record {index}: {record}");
        assert_eq!(
            record["payload"]["model"], "gpt-4",
            "record {index}: {record}"
        );
        assert_eq!(
            record["payload"]["stream"], false,
            "record {index}: {record}"
        );
        assert!(record["error"].is_null(), "record {index}: {record}");
        let response: Value = serde_json::from_str(
            record["responses"][0]["text"]
                .as_str()
                .unwrap_or_else(|| panic!("record {index} lacks a JSON response: {record}")),
        )
        .unwrap_or_else(|error| panic!("record {index} response is not JSON: {error}: {record}"));
        assert!(
            response["usage"]["prompt_tokens"]
                .as_u64()
                .is_some_and(|isl| isl > 0),
            "record {index}: {record}"
        );
        assert_eq!(
            response["usage"]["completion_tokens"], OSL,
            "record {index}: {record}"
        );
        assert_eq!(response["model"], "gpt-4", "record {index}: {record}");
    }

    let non_streaming_records = non_streaming.artifacts.jsonl();
    assert_eq!(
        non_streaming_records.len(),
        REQUEST_COUNT,
        "expected non-streaming metric records"
    );
    for record in &non_streaming_records {
        assert_eq!(record["metadata"]["benchmark_phase"], "profiling");
        assert_eq!(record["metadata"]["was_cancelled"], false);
        assert!(
            record["error"].is_null(),
            "successful non-streaming response: {record}"
        );
        assert!(
            metric(record, "input_sequence_length") > 0.0,
            "non-streaming record needs a visible input sequence length: {record}"
        );
        assert!(
            metric(record, "output_sequence_length") >= 1.0,
            "non-streaming record needs a visible output sequence length: {record}"
        );
        for tag in [
            "full_decode_duration",
            "full_response_inter_token_latency",
            "full_response_output_token_throughput_per_user",
        ] {
            assert!(
                record["metrics"].get(tag).is_none(),
                "{tag} must be absent for a non-streaming response: {record}"
            );
        }
    }
}

fn empty_content_profile_args(url: &str, allow_empty: bool, per_chunk_usage: bool) -> String {
    let allow_empty = if allow_empty {
        "--allow-empty-content"
    } else {
        ""
    };
    let per_chunk_usage = if per_chunk_usage {
        "--use-server-token-count --per-chunk-usage"
    } else {
        ""
    };
    format!(
        "--model gpt-4 --url {url} --endpoint-type chat --tokenizer cl100k_base --streaming \
         {allow_empty} {per_chunk_usage} --concurrency 1 --workers-max 1 --request-count 1 \
         --random-seed 0 --synthetic-input-tokens-mean 64 --synthetic-input-tokens-stddev 0 \
         --output-tokens-mean {OSL} --output-tokens-stddev 0 --wait-for-model-timeout 0 \
         --no-server-metrics --no-gpu-telemetry --export-level raw --ui none"
    )
}

/// The explicit empty opener moves TTFT, not TTFO or OSL. Both ITL
/// families divide their measured decode windows by the whole OSL, independent
/// of per-chunk usage. The mock's empty opener has no usage by default and
/// reports zero completion tokens when continuous usage is requested.
#[tokio::test]
async fn explicit_empty_chunk_uses_full_osl_for_both_itl_families() {
    let mut cfg = tuned_mock_config(TTFT_MS, ITL_MS);
    cfg.emit_empty_chat_content = true;
    cfg.fixed_output_tokens = Some(OSL);
    cfg.random_seed = Some(0);
    let h = AIPerfHarness::new_with(cfg).await;

    for per_chunk_usage in [false, true] {
        let off_result = h.run_in(
            &empty_content_profile_args(&h.mock.url, false, per_chunk_usage),
            &format!("empty-content-off-{per_chunk_usage}"),
        );
        assert!(
            off_result.success(),
            "flag-off run failed: {}",
            off_result.stderr
        );
        let on_result = h.run_in(
            &empty_content_profile_args(&h.mock.url, true, per_chunk_usage),
            &format!("empty-content-on-{per_chunk_usage}"),
        );
        assert!(
            on_result.success(),
            "flag-on run failed: {}",
            on_result.stderr
        );

        let off_records = off_result.artifacts.jsonl();
        let on_records = on_result.artifacts.jsonl();
        assert_eq!(off_records.len(), 1);
        assert_eq!(on_records.len(), 1);
        let off = &off_records[0];
        let on = &on_records[0];
        let osl = metric(off, "output_sequence_length");
        assert!(
            osl >= 2.0,
            "flag-off OSL must support the ITL divisor: {off}"
        );
        assert_eq!(
            metric(on, "output_sequence_length"),
            osl,
            "empty content must not change OSL: {on}"
        );
        assert_eq!(
            metric(off, "time_to_first_token"),
            metric(off, "time_to_first_output_token"),
            "without opt-in, the ignored empty opener cannot split TTFT from TTFO: {off}"
        );
        assert!(
            metric(on, "time_to_first_token") < metric(on, "time_to_first_output_token"),
            "the empty opener must anchor TTFT before non-empty output: {on}"
        );

        for (record, divisor) in [(off, osl - 1.0), (on, osl)] {
            let decode = metric(record, "decode_duration");
            let full_decode = metric(record, "full_decode_duration");
            let itl = metric(record, "inter_token_latency");
            let full_itl = metric(record, "full_response_inter_token_latency");
            assert!(
                (itl - decode / divisor).abs() < EPSILON,
                "per_chunk_usage={per_chunk_usage}: ITL {itl} != {decode} / {divisor}: {record}"
            );
            assert!(
                (full_itl - full_decode / divisor).abs() < EPSILON,
                "per_chunk_usage={per_chunk_usage}: full-response ITL {full_itl} != \
                 {full_decode} / {divisor}: {record}"
            );
        }

        let raw = on_result.artifacts.raw_records();
        let chunks: Vec<_> = response_chunks(&raw[0]).collect();
        let empty = chunks
            .iter()
            .map(|(_, chunk)| chunk)
            .find(|chunk| {
                chunk
                    .pointer("/choices/0/delta/content")
                    .and_then(Value::as_str)
                    == Some("")
            })
            .unwrap_or_else(|| panic!("raw record lacks the explicit empty opener: {raw:?}"));
        if per_chunk_usage {
            assert_eq!(
                empty["usage"]["completion_tokens"], 0,
                "continuous usage must report zero tokens on the empty opener: {empty}"
            );
        } else {
            assert!(
                empty.get("usage").is_none_or(Value::is_null),
                "the default empty opener carries no usage: {empty}"
            );
        }
    }
}
