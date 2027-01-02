// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#![allow(clippy::field_reassign_with_default)]

//! Reported vs actual input length.
//!
//! Recomputes, independently of the metrics path, the token count of the exact
//! prompt text that reached the wire, and compares it with the reported
//! `input_sequence_length`. Also checks that a configured synthetic ISL lands
//! on the wire as that many tokens (less the tokenizer's special tokens).

use crate::common;
use common::*;

use aiperf_core::model::exchange::TextTokenizer;
use aiperf_core::tokenizers::HuggingFaceTokenizer;
use std::path::{Path, PathBuf};

const REQUEST_COUNT: u32 = 4;

fn fixture_tokenizer() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/random_range_tokenizer_two_special")
}

fn fast_mock_config() -> MockServerConfig {
    let mut cfg = MockServerConfig::default();
    cfg.no_tokenizer = true;
    cfg.ttft = 0.0;
    cfg.itl = 0.0;
    cfg.ttft_jitter_cv = 0.0;
    cfg.itl_jitter_cv = 0.0;
    cfg.scheduler_enabled = false;
    cfg.fixed_output_tokens = Some(5);
    cfg.workers = 1;
    // Raw request capture is off by default; this probe reads the exact wire
    // bodies.
    cfg.request_capture_capacity = 64;
    cfg
}

fn run_args(isl: usize) -> String {
    format!(
        "--model gpt-4 --endpoint-type chat --streaming \
         --tokenizer {} \
         --concurrency 1 --request-count {REQUEST_COUNT} \
         --synthetic-input-tokens-mean {isl} --synthetic-input-tokens-stddev 0 \
         --output-tokens-mean 5 --output-tokens-stddev 0 \
         --export-level raw --ui simple",
        fixture_tokenizer().display()
    )
}

/// Prompt text of one captured chat request body.
fn prompt_text(body: &[u8]) -> String {
    let value: serde_json::Value = serde_json::from_slice(body).expect("request body is JSON");
    let messages = value["messages"].as_array().expect("messages array");
    messages
        .iter()
        .map(|message| {
            message["content"]
                .as_str()
                .unwrap_or_else(|| panic!("content is a string: {message}"))
                .to_string()
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn reported_isl(record: &serde_json::Value) -> f64 {
    record["metrics"]["input_sequence_length"]["value"]
        .as_f64()
        .unwrap_or_else(|| panic!("reported ISL missing: {record}"))
}

#[tokio::test]
async fn reported_input_length_matches_the_wire_prompt_token_count() {
    let tokenizer =
        HuggingFaceTokenizer::from_directory(fixture_tokenizer()).expect("load fixture tokenizer");
    let special = tokenizer.num_special_tokens_to_add();
    eprintln!("special_tokens_to_add={special}");

    for isl in [16usize, 64, 1, 2, 3] {
        let h = AIPerfHarness::new_with(fast_mock_config()).await;
        let args = format!("--url {} {}", h.mock.url, run_args(isl));
        let r = h.run(&args);
        assert!(r.success(), "aiperf profile failed: {}", r.output());

        let records = r.artifacts.jsonl();
        let captures = h.mock.state.request_captures();
        let bodies: Vec<&Vec<u8>> = captures
            .iter()
            .filter(|capture| capture.route.contains("chat/completions"))
            .map(|capture| &capture.body)
            .collect();
        assert_eq!(bodies.len(), REQUEST_COUNT as usize, "captured requests");
        assert_eq!(records.len(), REQUEST_COUNT as usize, "records");

        for (index, (record, body)) in records.iter().zip(bodies.iter()).enumerate() {
            let text = prompt_text(body);
            let actual = tokenizer.count(&text).expect("count wire prompt");
            let reported = reported_isl(record);
            eprintln!(
                "isl={isl} request={index} reported={reported} actual={actual} \
                 chars={} expected_wire={}",
                text.chars().count(),
                isl.saturating_sub(special).max(1)
            );
            assert_eq!(
                reported, actual as f64,
                "isl={isl} request={index}: reported ISL {reported} != wire token count {actual}"
            );
            assert_eq!(
                actual,
                isl.saturating_sub(special).max(1),
                "isl={isl} request={index}: wire token count {actual} != requested {isl} \
                 minus {special} special tokens"
            );
        }
    }
}
