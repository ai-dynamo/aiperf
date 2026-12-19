// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Environment thresholds must reach the executed metrics accumulator, not just
//! the expanded plan or the console warning text.

use crate::common;
use common::*;

#[tokio::test]
async fn test_osl_mismatch_environment_thresholds_change_raw_summary() {
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        workers: 1,
        fixed_output_tokens: Some(8),
        ..Default::default()
    })
    .await;
    let args = format!(
        "--model test-chat-model --url {} --endpoint-type chat \
         --output-tokens-mean 10 --output-tokens-stddev 0 \
         --request-count 1 --concurrency 1 --workers-max 1 \
         --use-server-token-count --ui none",
        h.mock.url
    );
    let cases: [_; 3] = [
        ("default", &[] as &[(&str, &str)], 1.0),
        (
            "relaxed",
            &[("AIPERF_METRICS_OSL_MISMATCH_PCT_THRESHOLD", "50")],
            0.0,
        ),
        (
            "capped",
            &[
                ("AIPERF_METRICS_OSL_MISMATCH_PCT_THRESHOLD", "50"),
                ("AIPERF_METRICS_OSL_MISMATCH_MAX_TOKEN_THRESHOLD", "1"),
            ],
            1.0,
        ),
    ];
    for (name, env, expected) in cases {
        let result = h.run_env_in(&args, name, env);
        assert!(result.success(), "{name}: {}", result.stderr);
        let raw = result.artifacts.json();
        assert_eq!(
            raw["osl_mismatch_count"]["avg"].as_f64(),
            Some(expected),
            "{name}: output_sequence_length={:?}, usage_completion_tokens={:?}, cfg={:?}",
            raw["output_sequence_length"],
            raw["usage_completion_tokens"],
            raw["input_config"]["metrics"]
        );
    }
}

#[tokio::test]
async fn test_usage_discrepancy_environment_threshold_changes_raw_summary() {
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        workers: 1,
        fixed_output_tokens: Some(8),
        ..Default::default()
    })
    .await;
    // The mock's reply is eight of its own pseudo-tokens: a slice of the
    // process-global corpus when some earlier test in this binary loaded it
    // (`load_corpus`; test_tls/test_uds do), otherwise the prompt's own first
    // eight pseudo-tokens via `cycle_tokens`' `cycle_prompt` fallback — this
    // in-process harness never loads it. The client-side completion count is a
    // retokenization of that reply, so its size depends on the synthetic
    // prompt, which an unseeded run draws from an entropy-backed
    // `dataset.prompt.corpus` stream (`CorpusPromptGenerator::sample_tokens`).
    // When that count is exactly 8 and the prompt channel also stays under
    // threshold, the completion diff reads 0% and the default case fails
    // (~27% of unseeded draws in the unloaded state, ~32% loaded). Pin the
    // seed and backend: seed 52 on the native backend keeps the completion
    // diff at 27% in BOTH corpus states, comfortably over the 10% default.
    // The shipped backend is Python, whose seed-52 reply happens
    // to retokenize to eight tokens (0% diff). This threshold-plumbing fixture
    // pins its native draw rather than relying on either backend's default;
    // unset-backend oracle journeys are covered separately.
    let args = format!(
        "--model test-chat-model --url {} --endpoint-type chat \
         --output-tokens-mean 10 --output-tokens-stddev 0 \
         --request-count 1 --concurrency 1 --workers-max 1 --random-seed 52 --ui none",
        h.mock.url
    );
    for (name, env, expected) in [
        ("usage-default", None, 1.0),
        ("usage-relaxed", Some("100"), 0.0),
    ] {
        let mut variables = vec![("AIPERF_RNG_BACKEND", "rust")];
        if let Some(value) = env {
            variables.push(("AIPERF_METRICS_USAGE_PCT_DIFF_THRESHOLD", value));
        }
        let result = h.run_env_in(&args, name, &variables);
        assert!(result.success(), "{name}: {}", result.stderr);
        let raw = result.artifacts.json();
        if name == "usage-default" {
            // Fixture premise: the seeded reply must keep the client/server
            // completion-token gap above the default threshold (10%, owned by
            // `MetricsConfig::usage_diff_threshold_pct`), or the count below cannot
            // distinguish working threshold plumbing from a zeroed
            // diff metric.
            let diff_pct = raw["usage_completion_tokens_diff_pct"]["avg"].as_f64();
            assert!(
                diff_pct.is_some_and(|value| value > 10.0),
                "usage_completion_tokens_diff_pct={diff_pct:?} must exceed the default 10% \
                 threshold: the seeded fixture drifted or the diff metric zeroed"
            );
        }
        assert_eq!(
            raw["usage_discrepancy_count"]["avg"].as_f64(),
            Some(expected),
            "{name}: usage_completion_tokens_diff_pct={:?}, cfg={:?}",
            raw["usage_completion_tokens_diff_pct"],
            raw["input_config"]["metrics"]
        );
    }
}
