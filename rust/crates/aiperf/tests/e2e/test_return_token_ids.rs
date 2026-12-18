// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#![allow(clippy::field_reassign_with_default)]

//! End-to-end coverage for vLLM's `return_token_ids` echo: the mock server's
//! chat SSE fast path attaches per-delta output `token_ids` and a first-frame
//! top-level `prompt_token_ids`, and the runtime decodes, folds, and retains
//! the output IDs through to `outputs.json`.

use crate::common;
use common::*;

use std::path::{Path, PathBuf};

use serde_json::Value;

const REQUEST_COUNT: u32 = 4;
const OSL: usize = 5;

/// A local tokenizer snapshot, so the run never calls out to the Hugging Face
/// Hub for `--tokenizer` resolution (see [`common::DEFAULT_MODEL`]'s doc).
fn fixture_tokenizer() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/random_range_tokenizer_two_special")
}

/// Zero-latency, no-scheduler mock config: `LatencySimulator::is_fast()` is
/// only true under these conditions, and only that path
/// (`render_chat_fast_body`) implements the real `return_token_ids` echo.
fn fast_mock_config() -> MockServerConfig {
    let mut cfg = MockServerConfig::default();
    cfg.no_tokenizer = true;
    cfg.ttft = 0.0;
    cfg.itl = 0.0;
    cfg.ttft_jitter_cv = 0.0;
    cfg.itl_jitter_cv = 0.0;
    cfg.scheduler_enabled = false;
    cfg.fixed_output_tokens = Some(OSL);
    cfg.workers = 1;
    cfg
}

fn run_args(extra_inputs: &str) -> String {
    format!(
        "--model gpt-4 --endpoint-type chat --streaming \
         --tokenizer {} \
         --concurrency 1 --request-count {REQUEST_COUNT} \
         --synthetic-input-tokens-mean 16 --synthetic-input-tokens-stddev 0 \
         --output-tokens-mean {OSL} --output-tokens-stddev 0 \
         {extra_inputs} \
         --export-level raw --export-outputs-json --ui simple",
        fixture_tokenizer().display()
    )
}

/// One data chunk's parsed `chat.completion.chunk` JSON, or `None` for the
/// `[DONE]` sentinel.
fn data_chunk_values(record: &Value) -> Vec<Value> {
    record["responses"]
        .as_array()
        .expect("responses array")
        .iter()
        .filter_map(|frame| {
            frame["packets"].as_array().and_then(|packets| {
                packets.iter().find_map(|p| {
                    if p["name"] == "data" {
                        p["value"].as_str()
                    } else {
                        None
                    }
                })
            })
        })
        .filter(|raw| *raw != "[DONE]")
        .map(|raw| serde_json::from_str(raw).unwrap_or_else(|e| panic!("parse chunk {raw}: {e}")))
        .collect()
}

fn choice_token_ids(chunk: &Value) -> Option<Vec<u64>> {
    chunk["choices"][0]["token_ids"].as_array().map(|ids| {
        ids.iter()
            .map(|v| v.as_u64().expect("token id is a u64"))
            .collect()
    })
}

fn top_level_prompt_token_ids(chunk: &Value) -> Option<Vec<u64>> {
    chunk["prompt_token_ids"].as_array().map(|ids| {
        ids.iter()
            .map(|v| v.as_u64().expect("prompt token id is a u64"))
            .collect()
    })
}

#[tokio::test]
async fn return_token_ids_echoes_through_wire_and_outputs_json() {
    let h = AIPerfHarness::new_with(fast_mock_config()).await;
    let args = format!(
        "--url {} {}",
        h.mock.url,
        run_args("--extra-inputs return_token_ids:true")
    );
    let r = h.run(&args);
    assert!(r.success(), "aiperf profile failed: {}", r.stderr);

    let records = r.artifacts.raw_records();
    assert_eq!(
        records.len(),
        REQUEST_COUNT as usize,
        "expected raw records"
    );

    for record in &records {
        let chunks = data_chunk_values(record);
        assert!(!chunks.is_empty(), "expected data chunks");

        let mut output_ids: Vec<u64> = Vec::new();
        let mut prompt_ids_seen: Vec<Vec<u64>> = Vec::new();
        for chunk in &chunks {
            if let Some(ids) = choice_token_ids(chunk) {
                output_ids.extend(ids);
            }
            if let Some(ids) = top_level_prompt_token_ids(chunk) {
                prompt_ids_seen.push(ids);
            }
        }

        let expected_output: Vec<u64> = (0..OSL as u64).collect();
        assert_eq!(
            output_ids, expected_output,
            "per-delta token_ids should be exact-count monotonic IDs"
        );

        assert_eq!(
            prompt_ids_seen.len(),
            1,
            "prompt_token_ids should be echoed exactly once, on the first frame"
        );
        let prompt_ids = &prompt_ids_seen[0];
        assert!(
            !prompt_ids.is_empty(),
            "prompt_token_ids should be non-empty"
        );
        assert!(
            prompt_ids.iter().all(|id| *id >= 1_000_000),
            "prompt token IDs should be offset into a disjoint range from output IDs: {prompt_ids:?}"
        );
        let expected_prompt: Vec<u64> = (0..prompt_ids.len() as u64)
            .map(|i| i + 1_000_000)
            .collect();
        assert_eq!(
            *prompt_ids, expected_prompt,
            "prompt_token_ids should be exact-count monotonic IDs offset by 1_000_000"
        );
    }

    let outputs = r.artifacts.read_json_file("**/outputs.json");
    let rows = outputs["data"].as_array().expect("outputs.json data array");
    assert_eq!(
        rows.len(),
        REQUEST_COUNT as usize,
        "expected one output row per request"
    );
    for row in rows {
        let ids = row["output_token_ids"]
            .as_array()
            .unwrap_or_else(|| panic!("output_token_ids missing from output row: {row}"));
        let ids: Vec<u64> = ids.iter().map(|v| v.as_u64().unwrap()).collect();
        assert_eq!(
            ids,
            (0..OSL as u64).collect::<Vec<_>>(),
            "outputs.json output_token_ids should match the echoed wire IDs"
        );
    }
}

#[tokio::test]
async fn return_token_ids_absent_when_not_requested() {
    let h = AIPerfHarness::new_with(fast_mock_config()).await;
    let args = format!("--url {} {}", h.mock.url, run_args(""));
    let r = h.run(&args);
    assert!(r.success(), "aiperf profile failed: {}", r.stderr);

    let records = r.artifacts.raw_records();
    assert_eq!(
        records.len(),
        REQUEST_COUNT as usize,
        "expected raw records"
    );
    for record in &records {
        for chunk in data_chunk_values(record) {
            assert!(
                choice_token_ids(&chunk).is_none(),
                "token_ids should be absent when return_token_ids is not requested: {chunk}"
            );
            assert!(
                top_level_prompt_token_ids(&chunk).is_none(),
                "prompt_token_ids should be absent when return_token_ids is not requested: {chunk}"
            );
        }
    }

    let outputs = r.artifacts.read_json_file("**/outputs.json");
    let rows = outputs["data"].as_array().expect("outputs.json data array");
    assert_eq!(
        rows.len(),
        REQUEST_COUNT as usize,
        "expected one output row per request"
    );
    for row in rows {
        assert!(
            row.get("output_token_ids").is_none(),
            "output_token_ids should be omitted, not present: {row}"
        );
    }
}
