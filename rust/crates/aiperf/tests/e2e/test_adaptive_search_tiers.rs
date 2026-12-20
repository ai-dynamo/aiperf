// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! End-to-end coverage for the multi-tier `search_history.json` extension
//! blocks: a real `aiperf profile` sweep with two SLA tiers writes the file,
//! and the test reads the raw artifact from disk and checks that
//! `tier_results` describes the same trajectory `iterations` records.
//!
//! The planner seam is the repository's own `aiperf.planner_shim` (the
//! protocol-v2 helper the native product launches), so the proposals are the
//! real multi-tier planner's, closed over the measured verdicts. The target is
//! a scripted-delay server: each recorded probe sleeps a fixed amount before
//! its first content frame, which makes every iteration's measured TTFT
//! deterministic without depending on load.
//!
//! The delay script is positional and the trajectory below is the sequence the
//! planner actually proposes for it: the exponential ramp to 64, then
//! bisection over the shared brackets. It is asserted against `iterations`, so
//! a planner change that produced a different sequence fails here rather than
//! silently agreeing with the replay.

#![cfg(unix)]

use crate::common::*;

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use serde_json::{Value, json};

/// The swept concurrency values the multi-tier planner proposes for
/// [`DELAYS_MS`]: `1..32` pass both tiers, `64` fails both, and bisection
/// resolves `preferred` at `[50, 52]` — `2/52 = 3.85% < 5%` — then
/// `acceptable` at `[58, 60]`.
const EXPECTED_TRAJECTORY: &[u32] = &[1, 2, 4, 8, 16, 32, 64, 48, 56, 52, 60, 50, 58];

/// Scripted TTFT (ms) per recorded probe. 10ms passes both tiers (250ms and
/// 450ms), 350ms fails only the stricter 250ms tier, and 800ms fails both. The
/// margins are at least 100ms on every side so scheduler noise cannot flip a
/// verdict.
const DELAYS_MS: &[u64] = &[10, 10, 10, 10, 10, 10, 800, 10, 350, 350, 800, 10, 350];

/// A deterministic chat target whose per-probe TTFT is scripted by request
/// order. One request per iteration keeps the counter aligned with the
/// recorded trajectory.
fn scripted_ttft_harness(delays_ms: &'static [u64]) -> AIPerfHarness {
    use axum::{
        Json,
        body::Body,
        http::{StatusCode, header},
        routing::post,
    };
    let seen = Arc::new(AtomicUsize::new(0));
    let mock = MockServer::start_with_router(
        MockServerConfig {
            no_tokenizer: true,
            ..Default::default()
        },
        move |router, _| {
            router.route(
                "/tiered",
                post(move |Json(payload): Json<Value>| {
                    let seen = Arc::clone(&seen);
                    async move {
                        if payload["stream"] == false {
                            return (
                                StatusCode::OK,
                                [(header::CONTENT_TYPE, "application/json")],
                                Body::from(
                                    json!({
                                        "id": "tiered",
                                        "object": "chat.completion",
                                        "model": "test-model",
                                        "choices": [{
                                            "index": 0,
                                            "message": {"role": "assistant", "content": "X"},
                                            "finish_reason": "stop",
                                        }],
                                        "usage": {"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12},
                                    })
                                    .to_string(),
                                ),
                            );
                        }
                        let index = seen.fetch_add(1, Ordering::SeqCst);
                        let delay = delays_ms.get(index).copied().unwrap_or(10);
                        tokio::time::sleep(std::time::Duration::from_millis(delay)).await;
                        let frames = vec![
                            format!(
                                "data: {}\n\n",
                                json!({
                                    "id": "tiered",
                                    "object": "chat.completion.chunk",
                                    "model": "test-model",
                                    "choices": [{"index": 0, "delta": {"content": "X"}}],
                                })
                            ),
                            format!(
                                "data: {}\n\n",
                                json!({
                                    "id": "tiered",
                                    "object": "chat.completion.chunk",
                                    "model": "test-model",
                                    "choices": [],
                                    "usage": {"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12},
                                })
                            ),
                            "data: [DONE]\n\n".to_owned(),
                            String::new(),
                        ];
                        let body = futures::stream::iter(
                            frames.into_iter().map(Ok::<_, std::io::Error>),
                        );
                        (
                            StatusCode::OK,
                            [(header::CONTENT_TYPE, "text/event-stream")],
                            Body::from_stream(body),
                        )
                    }
                }),
            )
        },
    );
    AIPerfHarness {
        mock,
        artifact_dir: tempfile::tempdir().expect("create artifact directory"),
    }
}

fn read_search_history(artifact_dir: &std::path::Path) -> Value {
    let path = artifact_dir.join("search_history.json");
    let bytes =
        std::fs::read(&path).unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
    serde_json::from_slice(&bytes)
        .unwrap_or_else(|error| panic!("parse {}: {error}", path.display()))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn multi_tier_search_history_tier_results_describe_the_recorded_iterations() {
    let h = scripted_ttft_harness(DELAYS_MS);
    let (fixture, binary) = crate::adaptive_fixture::installed_real_shim();
    // A complete Config-v2 fixture rather than search flags, because the SLA
    // probe phases need `slaWarmupSeconds: 0`. The injected warmup is 60s for a
    // value's first probe and 15s for repeats, and this fixture drives thirteen
    // distinct values against a 180s bound, so leaving warmup on makes the test
    // structurally unable to finish. Zero keeps the search itself unchanged:
    // every planner, mock and artifact assertion below still applies.
    let config = h.artifact_dir.path().join("multi-tier.yaml");
    std::fs::write(
        &config,
        format!(
            "schemaVersion: \"2.0\"\n\
             benchmark:\n\
             \x20 model: test-model\n\
             \x20 endpoint: {{url: {}, path: /tiered, type: chat, streaming: true}}\n\
             \x20 tokenizer: {{name: builtin}}\n\
             \x20 dataset: {{type: synthetic, prompts: {{isl: 8, osl: 4}}}}\n\
             \x20 phases: {{type: concurrency, concurrency: 1, requests: 1}}\n\
             runtime: {{ui: none}}\n\
             sweep:\n\
             \x20 type: adaptive_search\n\
             \x20 planner: optuna\n\
             \x20 maxIterations: 20\n\
             \x20 nInitialPoints: 1\n\
             \x20 slaWarmupSeconds: 0\n\
             \x20 searchSpace:\n\
             \x20   - {{path: phases.profiling.concurrency, lo: 1, hi: 64, kind: int}}\n\
             \x20 objectives:\n\
             \x20   - {{metric: output_token_throughput, direction: maximize}}\n\
             \x20 slaTiers:\n\
             \x20   - {{label: preferred, orderingRank: 0, filters: [{{metric_tag: time_to_first_token, stat: p95, op: le, threshold: 250.0}}]}}\n\
             \x20   - {{label: acceptable, orderingRank: 1, filters: [{{metric_tag: time_to_first_token, stat: p95, op: le, threshold: 450.0}}]}}\n",
            h.mock.url,
        ),
    )
    .expect("write multi-tier config");
    let args = format!(
        // `--workers-max 1` pins the sender thread count: the flag lowers to
        // `runtime.workers` (`--workers-max` is the CLI spelling of that field),
        // which native execution consumes. The authored `runtime.workersMax`
        // field is a different, admission-only field with no oracle key, and the
        // direct wire rejects it — that one must not be authored here.
        // Keep the shared harness from appending its online default tokenizer:
        // an explicit CLI value prevents that injection and matches the config.
        "--config '{}' --workers-max 1 --random-seed 42 --tokenizer builtin --no-gpu-telemetry \
         --no-server-metrics --wait-for-model-timeout 0",
        config.display()
    );
    let result = h.run_timeout_with_binary(&binary, &args, 180);
    drop(fixture);
    assert!(
        result.success(),
        "multi-tier sweep failed:\nstdout:\n{}\nstderr:\n{}",
        result.stdout,
        result.stderr
    );

    let history = read_search_history(&result.artifacts.dir);
    let iterations = history["iterations"].as_array().expect("iterations array");
    let swept: Vec<i64> = iterations
        .iter()
        .map(|iteration| {
            iteration["variation_values"]["phases.profiling.concurrency"]
                .as_i64()
                .expect("swept concurrency")
        })
        .collect();
    assert_eq!(
        swept,
        EXPECTED_TRAJECTORY
            .iter()
            .map(|value| i64::from(*value))
            .collect::<Vec<_>>(),
        "the installed multi-tier planner must propose this trajectory: {history}"
    );
    let feasible: Vec<bool> = iterations
        .iter()
        .map(|iteration| iteration["feasible"].as_bool().expect("feasible flag"))
        .collect();
    // A value is feasible when any tier passes it; 800ms probes fail both.
    let expected_feasible: Vec<bool> = DELAYS_MS.iter().map(|delay| *delay < 450).collect();
    assert_eq!(
        feasible, expected_feasible,
        "the scripted TTFT must decide each iteration's feasibility: {history}"
    );

    let tiers = history["tier_results"]
        .as_array()
        .expect("tier_results array");
    assert_eq!(tiers.len(), 2, "one record per authored tier");

    let preferred = &tiers[0];
    assert_eq!(preferred["label"], "preferred");
    assert_eq!(
        preferred["boundary_concurrency"].as_i64(),
        Some(50),
        "the stricter tier resolves at 50 without probing 51: {preferred}"
    );
    assert_eq!(preferred["bracket_lower"].as_i64(), Some(50));
    assert_eq!(preferred["bracket_upper"].as_i64(), Some(52));
    assert_eq!(preferred["convergence_status"], "converged");
    assert_eq!(
        preferred["convergence_reason"],
        "multi_tier_precision_reached"
    );
    assert_eq!(
        preferred["probe_count"].as_u64(),
        Some(12),
        "the converged tier stops absorbing probes: {preferred}"
    );
    let preferred_breach = &preferred["binding_constraint"];
    assert_eq!(preferred_breach["threshold"].as_f64(), Some(250.0));
    assert!(
        preferred_breach["observed"]
            .as_f64()
            .is_some_and(|value| value > 250.0),
        "the recorded breach must name the 350ms observation: {preferred_breach}"
    );

    let acceptable = &tiers[1];
    assert_eq!(acceptable["label"], "acceptable");
    assert_eq!(acceptable["boundary_concurrency"].as_i64(), Some(58));
    assert_eq!(acceptable["bracket_upper"].as_i64(), Some(60));
    assert_eq!(acceptable["convergence_status"], "converged");
    assert_eq!(acceptable["probe_count"].as_u64(), Some(13));
    assert!(
        acceptable["binding_constraint"]["observed"]
            .as_f64()
            .is_some_and(|value| value > 450.0),
        "the lenient tier's breach is the 800ms observation: {acceptable}"
    );

    assert_eq!(
        history["tier_metadata"],
        json!({
            "actual_probe_count": EXPECTED_TRAJECTORY.len(),
            "tier_evaluation_count": 25,
            "ordering_detected": true,
            "ordering_pairs": [{"strict": "preferred", "lenient": "acceptable"}],
        }),
        "12 + 13 tier evaluations over 13 probes, with the ordered pair detected"
    );
    assert_eq!(
        history["convergence_reason"], "multi_tier_all_converged",
        "the planner's own run-level reason reaches the artifact: {history}"
    );
}

/// Scale the 40 * concurrency, 100/200ms regression by ten to leave at
/// least 200ms of timing margin while exercising the same terminal ask.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn terminal_ask_latches_the_lenient_tier_in_the_raw_artifact() {
    let h = scripted_ttft_harness(&[400, 800, 1600, 1200]);
    let (fixture, binary) = crate::adaptive_fixture::installed_real_shim();
    let config = h.artifact_dir.path().join("terminal-tier.yaml");
    std::fs::write(
        &config,
        format!(
            "schemaVersion: \"2.0\"\n\
             benchmark:\n\
             \x20 model: test-model\n\
             \x20 endpoint: {{url: {}, path: /tiered, type: chat, streaming: true}}\n\
             \x20 tokenizer: {{name: builtin}}\n\
             \x20 dataset: {{type: synthetic, prompts: {{isl: 8, osl: 4}}}}\n\
             \x20 phases: {{type: concurrency, concurrency: 1, requests: 1}}\n\
             runtime: {{ui: none}}\n\
             sweep:\n\
             \x20 type: adaptive_search\n\
             \x20 planner: optuna\n\
             \x20 maxIterations: 20\n\
             \x20 nInitialPoints: 1\n\
             \x20 slaWarmupSeconds: 0\n\
             \x20 searchSpace:\n\
             \x20   - {{path: phases.profiling.concurrency, lo: 1, hi: 4, kind: int}}\n\
             \x20 objectives:\n\
             \x20   - {{metric: output_token_throughput, direction: maximize}}\n\
             \x20 slaTiers:\n\
             \x20   - {{label: preferred, filters: [{{metric_tag: time_to_first_token, stat: p95, op: le, threshold: 1000.0}}]}}\n\
             \x20   - {{label: acceptable, filters: [{{metric_tag: time_to_first_token, stat: p95, op: le, threshold: 2000.0}}]}}\n",
            h.mock.url,
        ),
    ).expect("write terminal-tier config");
    let args = format!(
        "--config '{}' --workers-max 1 --random-seed 42 --tokenizer builtin --no-gpu-telemetry \
         --no-server-metrics --wait-for-model-timeout 0",
        config.display()
    );
    let result = h.run_timeout_with_binary(&binary, &args, 180);
    drop(fixture);
    assert!(
        result.success(),
        "stdout: {}\nstderr: {}",
        result.stdout,
        result.stderr
    );
    let history = read_search_history(&result.artifacts.dir);
    let trajectory: Vec<i64> = history["iterations"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            row["variation_values"]["phases.profiling.concurrency"]
                .as_i64()
                .unwrap()
        })
        .collect();
    assert_eq!(trajectory, [1, 2, 4, 3], "{history}");
    assert_eq!(history["convergence_reason"], "multi_tier_all_converged");
    assert_eq!(
        history["tier_results"][0]["convergence_status"],
        "converged"
    );
    let lenient = &history["tier_results"][1];
    assert_eq!(lenient["convergence_status"], "no_failure_in_range");
    assert_eq!(lenient["convergence_reason"], "no_failure_in_range");
    assert_eq!(lenient["boundary_concurrency"], 4);
    assert_eq!(lenient["bracket_upper"], Value::Null);
    assert_eq!(lenient["probe_count"], 4);
    assert_eq!(history["tier_metadata"]["tier_evaluation_count"], 8);
}
