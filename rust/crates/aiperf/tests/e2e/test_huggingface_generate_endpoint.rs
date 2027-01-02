// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use crate::common;
use common::*;

#[tokio::test]
async fn test_huggingface_generate_non_streaming() {
    let h = AIPerfHarness::new().await;
    let r = h.run(&format!(
        "--model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --url {} \
         --endpoint-type huggingface_generate --request-count 10 --ui simple",
        h.mock.url
    ));
    assert!(r.success());
    assert_eq!(r.artifacts.request_count() as u32, 10);
    assert_streaming_arrival_metrics_absent(&r.artifacts);
}

#[tokio::test]
async fn test_huggingface_generate_streaming() {
    let h = AIPerfHarness::new().await;
    let r = h.run(&format!(
        "--model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --url {} \
         --endpoint-type huggingface_generate --streaming --request-count 10 --ui simple",
        h.mock.url
    ));
    assert!(r.success());
    assert_eq!(r.artifacts.request_count() as u32, 10);
    assert_streaming_arrival_metrics_present(&r.artifacts);
}
