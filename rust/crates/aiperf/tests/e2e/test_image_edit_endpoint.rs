// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use crate::common;
use common::*;

#[tokio::test]
async fn test_image_edit_produces_no_streaming_metrics() {
    let h = AIPerfHarness::new().await;
    let r = h.run(&format!(
        "--model black-forest-labs/FLUX.2-klein-4B \
         --tokenizer gpt2 \
         --url {} \
         --endpoint-type image_edit \
         --image-batch-size 1 \
         --image-width-mean 64 \
         --image-height-mean 64 \
         --synthetic-input-tokens-mean 50 \
         --synthetic-input-tokens-stddev 10 \
         --request-count 10 \
         --concurrency 2 \
         --workers-max 1 \
         --ui simple",
        h.mock.url
    ));
    assert!(r.success(), "exit={}: {}", r.exit_code, r.output());
    assert_eq!(r.artifacts.request_count() as u32, 10);

    let json = r.artifacts.json();
    assert!(json["time_to_first_token"].is_null());
    assert!(json["inter_token_latency"].is_null());
    assert!(json["time_to_second_token"].is_null());

    assert!(!json["request_latency"].is_null());
    assert!(!json["request_throughput"].is_null());
}

#[tokio::test]
async fn test_image_edit_extra_inputs_pass_through() {
    let h = AIPerfHarness::new().await;
    let r = h.run(&format!(
        "--model black-forest-labs/FLUX.2-klein-4B \
         --tokenizer gpt2 \
         --url {} \
         --endpoint-type image_edit \
         --image-batch-size 1 \
         --image-width-mean 64 \
         --image-height-mean 64 \
         --extra-inputs size:512x512 num_inference_steps:4 guidance_scale:1.0 \
         --request-count 10 \
         --concurrency 2 \
         --workers-max 1 \
         --ui simple",
        h.mock.url
    ));
    assert!(r.success(), "exit={}: {}", r.exit_code, r.output());
    assert_eq!(r.artifacts.request_count() as u32, 10);

    let json = r.artifacts.json();
    assert!(!json["request_latency"].is_null());
    assert!(!json["request_throughput"].is_null());
}

/// `prompt` is endpoint-managed, so an authored `--extra-inputs prompt:...` is
/// dropped. The oracle warns per dropped key; the native run must surface the
/// same line on the operator's console instead of silently discarding the
/// override, while the endpoint keeps its own prompt on the wire.
#[tokio::test]
async fn test_image_edit_discloses_reserved_extra_inputs() {
    let h = AIPerfHarness::new().await;
    let r = h.run(&format!(
        "--model black-forest-labs/FLUX.2-klein-4B \
         --tokenizer gpt2 \
         --url {} \
         --endpoint-type image_edit \
         --image-batch-size 1 \
         --image-width-mean 64 \
         --image-height-mean 64 \
         --extra-inputs prompt:override size:512x512 \
         --request-count 2 \
         --concurrency 1 \
         --workers-max 1 \
         --ui simple",
        h.mock.url
    ));
    assert!(r.success(), "exit={}: {}", r.exit_code, r.output());
    assert_eq!(r.artifacts.request_count() as u32, 2);

    let output = r.output();
    assert!(
        output.contains("--extra-inputs 'prompt' is managed by the endpoint and was ignored."),
        "the dropped reserved key must be disclosed: {output}"
    );
    // The unreserved key still travels, so the disclosure is not a blanket
    // "extras ignored" message.
    assert!(!output.contains("--extra-inputs 'size'"), "{output}");
}
