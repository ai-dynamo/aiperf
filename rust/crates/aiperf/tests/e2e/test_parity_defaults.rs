// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Wire- and artifact-level coverage for two Python-parity defaults.
//!
//! * The verbatim system prompt merges into an authored leading system message
//!   with `SYSTEM_PROMPT_JOIN_SEP` (`"\n\n"`) in warmup exactly as in profiling
//!   (`openai_chat.py:_format_messages` has no phase branch).
//! * An unbounded rate-paced run keeps the flat default of ten requests while a
//!   concurrency run scales it (`_converter_profiling.py:_default_stop_condition`).

use crate::common;
use common::*;

use serde_json::Value;

fn chat_bodies(h: &AIPerfHarness) -> Vec<Value> {
    h.mock
        .state
        .request_captures()
        .iter()
        .filter(|capture| capture.route == "/v1/chat/completions")
        .map(|capture| serde_json::from_slice::<Value>(&capture.body).unwrap())
        .collect()
}

#[tokio::test]
async fn warmup_system_prompt_merge_matches_profiling_on_the_wire() {
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        request_capture_capacity: 16,
        ..MockServerConfig::default()
    })
    .await;
    let trace = h.artifact_path().join("trace.jsonl");
    std::fs::write(
        &trace,
        "{\"session_id\":\"a\",\"messages\":[{\"role\":\"system\",\"content\":\"authored\"},\
         {\"role\":\"user\",\"content\":\"question\"}],\"output_length\":4}\n",
    )
    .expect("write trace");
    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
         --custom-dataset-type mooncake_trace --input-file {} \
         --system-prompt host --warmup-request-count 1 --request-count 1 --concurrency 1",
        h.mock.url,
        trace.display()
    ));
    assert!(r.success(), "run failed: {} {}", r.stderr, r.stdout);
    let bodies = chat_bodies(&h);
    assert_eq!(bodies.len(), 2, "one warmup and one profiling request");
    for (index, body) in bodies.iter().enumerate() {
        let messages = body["messages"].as_array().expect("messages");
        assert_eq!(messages[0]["role"], "system", "request {index}: {body}");
        assert_eq!(
            messages[0]["content"],
            "host\n\nauthored",
            "request {index} ({}): {body}",
            if index == 0 { "warmup" } else { "profiling" }
        );
    }
}

#[tokio::test]
async fn rate_paced_default_request_count_stays_ten_while_concurrency_scales() {
    for (extra, expected) in [("--request-rate 200", 10.0), ("", 40.0)] {
        let h = AIPerfHarness::new().await;
        let r = h.run(&format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --concurrency 20 \
             --num-dataset-entries 5 --prompt-input-tokens-mean 10 \
             --prompt-output-tokens-mean 5 --workers-max 1 {extra}",
            h.mock.url
        ));
        assert!(r.success(), "{extra:?} failed: {} {}", r.stderr, r.stdout);
        assert_eq!(r.artifacts.request_count(), expected, "{extra:?}");
    }
}
