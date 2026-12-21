// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `output_tokens_per_joule`'s numerator must be total output sequence length
//! (completion + reasoning tokens), matching the Python oracle's
//! `output_tokens_per_joule` metric's `total_osl`. A reasoning-capable model
//! with nonzero `total_reasoning_tokens` makes the two candidate numerators
//! (`total_output_tokens` vs `total_output_sequence_length`) diverge, so the
//! test fails if the metric is computed against completion tokens alone.

use crate::common;
use common::*;

fn metric(json: &serde_json::Value, metric: &str, key: &str) -> f64 {
    json[metric][key]
        .as_f64()
        .unwrap_or_else(|| panic!("missing numeric {metric}.{key} in aiperf.json"))
}

#[tokio::test]
async fn test_output_tokens_per_joule_numerator_includes_reasoning_tokens() {
    if cfg!(target_os = "windows") || cfg!(target_os = "macos") {
        return;
    }
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        workers: 1,
        dcgm_seed: Some(23),
        ..MockServerConfig::default()
    })
    .await;
    let dcgm = h.mock.dcgm_urls().join(" ");

    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
         --gpu-telemetry {dcgm} \
         --output-tokens-mean 512 --output-tokens-stddev 0 \
         --request-count {DEFAULT_REQUEST_COUNT} --concurrency {DEFAULT_CONCURRENCY} \
         --ui simple",
        h.mock.url
    ));
    assert!(r.success(), "profile failed: {}", r.stderr);

    let json = r.artifacts.json();

    let total_output_tokens = metric(&json, "total_output_tokens", "avg");
    let total_reasoning_tokens = metric(&json, "total_reasoning_tokens", "avg");
    // `total_osl` is the stable report spelling for `TotalOutputSequenceLength`
    // (`rust/core/src/metric_tag.rs`).
    let total_output_sequence_length = metric(&json, "total_osl", "avg");
    let total_gpu_energy = metric(&json, "total_gpu_energy", "avg");
    let output_tokens_per_joule = metric(&json, "output_tokens_per_joule", "avg");

    assert!(
        total_reasoning_tokens > 0.0,
        "expected the reasoning model to produce reasoning tokens; total_reasoning_tokens = {total_reasoning_tokens}"
    );
    assert!(
        (total_output_sequence_length - (total_output_tokens + total_reasoning_tokens)).abs()
            < 1e-6,
        "total_output_sequence_length ({total_output_sequence_length}) should equal \
         total_output_tokens ({total_output_tokens}) + total_reasoning_tokens ({total_reasoning_tokens})"
    );
    assert!(total_gpu_energy > 0.0, "expected nonzero total_gpu_energy");

    let expected = total_output_sequence_length / total_gpu_energy;
    let wrong = total_output_tokens / total_gpu_energy;
    assert!(
        (output_tokens_per_joule - expected).abs() < 1e-6,
        "output_tokens_per_joule ({output_tokens_per_joule}) must be total_output_sequence_length \
         / total_gpu_energy ({expected}), matching the Python oracle's total_osl-based numerator; \
         got the completion-only numerator ({wrong}) instead"
    );
}
