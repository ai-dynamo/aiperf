// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#![allow(clippy::field_reassign_with_default)]

use crate::common;
use common::*;

use aiperf_mock_server::config::MockServerConfig;

/// Independent per-worker sources clamp to corpus size. Centralized dispatch
/// instead shares one corpus issuer and does not impose this per-worker clamp.
#[tokio::test]
async fn workers_max_clamped_by_small_corpus_records_topology_in_summary() {
    let mut cfg = MockServerConfig::default();
    cfg.fast = true;
    cfg.no_tokenizer = true;
    cfg.workers = 1;
    let h = AIPerfHarness::new_with(cfg).await;

    let config_dir = tempfile::TempDir::new().expect("config tempdir");
    let config_path = config_dir.path().join("corpus_reduction.yaml");
    let config_body = format!(
        r#"schemaVersion: "2.0"

benchmark:
  model: {model}
  endpoint:
    url: {url}
    type: chat
    streaming: true
  dataset:
    type: synthetic
    entries: 2
    prompts:
      isl: 8
      osl: 4
  phases:
    - name: profiling
      type: concurrency
      # Workers are capped by max profiling concurrency; isolate corpus clamping.
      concurrency: 4
      requests: 4
"#,
        model = DEFAULT_MODEL,
        url = h.mock.url,
    );
    std::fs::write(&config_path, config_body).expect("write config file");

    let r = h.run_timeout(
        &format!(
            "--config {} --workers-max 4 --dispatch independent --ui none",
            config_path.display()
        ),
        300,
    );

    assert_eq!(r.exit_code, 0, "stderr: {}", r.stderr);
    assert!(!r.artifacts.was_cancelled());

    let run = &r.artifacts.native_json()["run"];
    assert_eq!(run["requested_workers"], serde_json::json!(4));
    assert_eq!(run["executed_workers"], serde_json::json!(2));
    assert_eq!(
        run["worker_reduction_reasons"],
        serde_json::json!(["corpus_size"])
    );
}

/// Native resolution caps workers by maximum profiling concurrency independently of corpus size.
#[tokio::test]
async fn workers_max_clamped_by_profiling_concurrency_records_topology_in_summary() {
    let mut cfg = MockServerConfig::default();
    cfg.fast = true;
    cfg.no_tokenizer = true;
    cfg.workers = 1;
    let h = AIPerfHarness::new_with(cfg).await;
    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
         --concurrency 1 --request-count 4 --num-conversations 8 \
         --synthetic-input-tokens-mean 8 --output-tokens-mean 4 \
         --workers-max 4 --ui none",
        h.mock.url
    ));
    assert!(r.success(), "concurrency-cap run failed: {}", r.stderr);
    assert!(!r.artifacts.was_cancelled());
    let run = &r.artifacts.native_json()["run"];
    // The cap applies during native resolution: workers-max is a ceiling, not a
    // request for four workers after profiling concurrency capped the selection.
    assert_eq!(run["requested_workers"], serde_json::json!(1));
    assert_eq!(run["executed_workers"], serde_json::json!(1));
}

/// An `adaptive_scale` phase pins execution to one worker regardless of
/// the requested count; the summary must record the requested and executed
/// counts plus the `adaptive_scale` reduction reason.
#[tokio::test]
async fn workers_max_clamped_by_adaptive_scale_records_topology_in_summary() {
    let mut cfg = MockServerConfig::default();
    cfg.ttft = 15.0;
    cfg.itl = 0.0;
    cfg.ttft_concurrency_quad_ms = 3.0;
    cfg.ttft_jitter_cv = 0.0;
    cfg.itl_jitter_cv = 0.0;
    cfg.workers = 1;
    let h = AIPerfHarness::new_with(cfg).await;

    let config_dir = tempfile::TempDir::new().expect("config tempdir");
    let config_path = config_dir.path().join("adaptive_scale_reduction.yaml");
    let config_body = format!(
        r#"schemaVersion: "2.0"

benchmark:
  model: {model}
  endpoint:
    url: {url}
    type: chat
    streaming: true
  dataset:
    type: synthetic
    entries: 1000
    prompts:
      isl: 32
      osl: 8
  phases:
    - name: profiling
      type: concurrency
      concurrency: 8
      duration: 8.0
      adaptive_scale:
        enabled: true
        control_variable: concurrency
        min_concurrency: 1
        assessment_period: 1.0
        min_completed_requests: 1
        sustain_duration: 1.0
        strategy:
          type: ramp_until_fail
          step_policy: sla_margin
          base_step: 3
          max_step_multiplier: 1
      sla:
        request_latency:
          p95:
            le: 100
        goodput:
          avg:
            ge: 0.1
"#,
        model = DEFAULT_MODEL,
        url = h.mock.url,
    );
    std::fs::write(&config_path, config_body).expect("write config file");

    let r = h.run_timeout(
        &format!(
            "--config {} --extra-inputs ignore_eos:true --workers-max 4 --ui none",
            config_path.display()
        ),
        900,
    );

    assert_eq!(r.exit_code, 0, "stderr: {}", r.stderr);
    assert!(!r.artifacts.was_cancelled());

    let run = &r.artifacts.native_json()["run"];
    assert_eq!(run["requested_workers"], serde_json::json!(4));
    assert_eq!(run["executed_workers"], serde_json::json!(1));
    assert_eq!(
        run["worker_reduction_reasons"],
        serde_json::json!(["adaptive_scale"])
    );
}
