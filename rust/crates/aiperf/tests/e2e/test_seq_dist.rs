// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use crate::common;
use common::*;

/// A model the mock does not classify as a reasoning model
/// (`is_reasoning_model` matches `gpt-oss`/`qwen`), so its provider completion
/// count is the requested OSL. Client retokenization is independent.
const PLAIN_MODEL: &str = "meta-llama/Llama-3.1-8B";

fn assert_client_output_metrics(request: &serde_json::Value) {
    let metrics = &request["metrics"];
    let osl = metrics["output_sequence_length"]["value"]
        .as_f64()
        .expect("client OSL metric");
    assert!(
        osl.is_finite() && osl > 0.0,
        "nonempty client output: {request}"
    );
    let usage = metrics["usage_completion_tokens"]["value"]
        .as_f64()
        .expect("provider completion count");
    let difference = metrics["usage_completion_tokens_diff_pct"]["value"]
        .as_f64()
        .expect("client/provider completion discrepancy metric");
    assert!(
        (difference - (usage - osl).abs() / osl * 100.0).abs() < 1e-9,
        "client/provider completion discrepancy must preserve both independent counts: {request}"
    );
}

#[tokio::test]
async fn test_sequence_length_distribution() {
    let h = AIPerfHarness::new().await;
    let r = h.run_timeout(
        &format!(
            "--model Qwen/Qwen3-0.6B --endpoint-type chat --endpoint /v1/chat/completions \
             --streaming --url {} \
             --sequence-distribution \"64|10,32|8:70;256|40,128|20:20;1024|100,512|50:10\" \
             --ui simple",
            h.mock.url
        ),
        120,
    );
    assert!(r.success());

    for request in r.artifacts.jsonl() {
        let isl = &request["metrics"]["input_sequence_length"];
        let osl = &request["metrics"]["output_sequence_length"];
        assert!(!isl.is_null());
        assert!(!osl.is_null());
        assert!(isl["value"].as_f64().unwrap() > 0.0);
        assert!(osl["value"].as_f64().unwrap() > 0.0);
    }
}

/// The ordinary `ISL,OSL:PROB` form omits the standard deviation. The grammar
/// leaves `stddev` unset, and the engine's `DistributionSpec` rejects a
/// mean-only object during preparation (`distribution object must contain one
/// of: value, mean+stddev, mean+median, peaks, points`). A unit test on the
/// intermediate entries cannot catch that: only a real run proves the authored
/// dataset is runnable.
#[tokio::test]
async fn test_sequence_length_distribution_mean_only_is_runnable() {
    let h = AIPerfHarness::new().await;
    let r = h.run_timeout(
        &format!(
            "--model {PLAIN_MODEL} --endpoint-type chat --endpoint /v1/chat/completions \
             --streaming --url {} --sequence-distribution \"32,8:100\" \
             --request-count 2 --concurrency 1 --workers-max 1 --ui none",
            h.mock.url
        ),
        120,
    );
    assert!(
        r.success(),
        "a mean-only --seq-dist must produce a runnable dataset; stdout:\n{}\nstderr:\n{}",
        r.stdout,
        r.stderr
    );
    let requests = r.artifacts.jsonl();
    assert_eq!(requests.len(), 2, "two completed requests");
    for request in requests {
        assert_eq!(
            request["metrics"]["input_sequence_length"]["value"].as_f64(),
            Some(32.0),
            "ISL comes from the mean-only entry: {request}"
        );
        // Provider usage proves the authored OSL reached the mock. Its text
        // can retokenize to fewer or more tokens in the selected client
        // tokenizer; that independent count must not be bounded by the budget.
        assert_eq!(
            request["metrics"]["usage_completion_tokens"]["value"].as_f64(),
            Some(8.0),
            "OSL comes from the mean-only entry: {request}"
        );
        assert_client_output_metrics(&request);
    }
}

/// The same grammar through the `--config` override path. The CLI-only fill and
/// the authored-dataset overlay share the parsing helper, so both must lower
/// `32,8:100` to a shape the engine accepts. The control run authors ISL 16 /
/// OSL 4; the override must replace them.
#[tokio::test]
async fn test_sequence_length_distribution_mean_only_over_authored_config() {
    let h = AIPerfHarness::new().await;
    let config = write_text(
        h.artifact_path(),
        "seq-dist-mean-only.yaml",
        &format!(
            r#"schemaVersion: "2.0"
benchmark:
  model: {PLAIN_MODEL}
  endpoint:
    url: {}
    type: chat
    streaming: true
  dataset:
    type: synthetic
    entries: 2
    prompts:
      isl: 16
      osl: 4
  phases: {{type: concurrency, requests: 2, concurrency: 1}}
"#,
            h.mock.url
        ),
    );
    let r = h.run_timeout(
        &format!(
            "--config {} --sequence-distribution \"32,8:100\" --workers-max 1 --ui none",
            config.display()
        ),
        120,
    );
    assert!(
        r.success(),
        "a mean-only --seq-dist over an authored dataset must be runnable; \
         stdout:\n{}\nstderr:\n{}",
        r.stdout,
        r.stderr
    );
    let requests = r.artifacts.jsonl();
    assert_eq!(requests.len(), 2, "two completed requests");
    for request in requests {
        assert_eq!(
            request["metrics"]["input_sequence_length"]["value"].as_f64(),
            Some(32.0),
            "the override replaces the authored ISL 16: {request}"
        );
        assert_eq!(
            request["metrics"]["usage_completion_tokens"]["value"].as_f64(),
            Some(8.0),
            "the override replaces the authored OSL 4: {request}"
        );
        assert_client_output_metrics(&request);
    }
}
