// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use crate::common;
use common::*;

/// Video generation is an async submit-and-poll endpoint: it fires a POST
/// then polls GET /v1/videos/{id} until completion. There are no streaming
/// token frames, so TTFT/ITL/TST metrics stay absent.
#[tokio::test]
async fn test_video_generation_produces_no_streaming_metrics() {
    let h = AIPerfHarness::new().await;
    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} \
         --url {} \
         --endpoint-type video_generation \
         --synthetic-input-tokens-mean 150 \
         --synthetic-input-tokens-stddev 30 \
         --request-count 10 \
         --concurrency 2 \
         --workers-max 1 \
         --ui simple",
        h.mock.url
    ));
    assert!(
        r.success(),
        "video generation run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        r.exit_code,
        r.stdout,
        r.stderr
    );
    assert_eq!(r.artifacts.request_count() as u32, 10);

    let json = r.artifacts.json();

    assert!(json["time_to_first_token"].is_null());
    assert!(json["inter_token_latency"].is_null());
    assert!(json["time_to_second_token"].is_null());

    assert!(!json["request_latency"].is_null());
    assert!(!json["request_throughput"].is_null());
}

/// When `--endpoint-config '{{"download_video_content":true}}'` is set,
/// the completed poll response carries a content URL the poll/download
/// pipeline fetches, producing non-zero request-response bytes.
#[tokio::test]
async fn test_video_generation_downloads_content_with_download_flag() {
    let h = AIPerfHarness::new().await;
    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} \
         --url {} \
         --endpoint-type video_generation \
         --download-video-content \
         --synthetic-input-tokens-mean 50 \
         --synthetic-input-tokens-stddev 10 \
         --request-count 5 \
         --concurrency 1 \
         --workers-max 1 \
         --ui simple",
        h.mock.url
    ));
    assert!(
        r.success(),
        "video generation run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        r.exit_code,
        r.stdout,
        r.stderr
    );
    assert_eq!(r.artifacts.request_count() as u32, 5);

    let json = r.artifacts.json();
    assert!(!json["request_latency"].is_null());
}

/// `--extra-inputs` pass through to the multipart form body fields.
#[tokio::test]
async fn test_video_generation_extra_inputs_pass_through() {
    let h = AIPerfHarness::new().await;
    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} \
         --url {} \
         --endpoint-type video_generation \
         --extra-inputs size:1920x1080 seconds:1 quality:hd \
         --request-count 5 \
         --concurrency 1 \
         --workers-max 1 \
         --ui simple",
        h.mock.url
    ));
    assert!(
        r.success(),
        "video generation run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        r.exit_code,
        r.stdout,
        r.stderr
    );
    assert_eq!(r.artifacts.request_count() as u32, 5);

    let json = r.artifacts.json();
    assert!(!json["request_latency"].is_null());
}
