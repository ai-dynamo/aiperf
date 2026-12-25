// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! AgentX metric-duration coverage, including a production-pipeline acceptance
//! test from native application execution through coverage, coordinator failure,
//! and the actual summary JSON exporter. The production recorded-response model
//! runs on `SimClock`: it models an inference server that stops emitting tokens
//! halfway through profiling, without a live HTTP server or wall-clock sleeps.
//! The smaller accumulator tests below isolate passing and failing ratios.

use aiperf_core::model::metrics::RecordIngest;
use aiperf_core::model::metrics::window::{ExportContext, Phase};
use aiperf_engine::kernel::event_writer::Sequencer;
use aiperf_engine::runtime::application::{Application, EnvelopeV2, OperationV2};
use aiperf_results::metrics::MetricsAccumulator;
use aiperf_workloads::agentx::scenario::get_scenario;
use serde_json::{Value, json};

#[test]
fn mvp_modeled_server_stall_at_half_duration_exits_one_and_exports_invalid_submission() {
    let root = tempfile::tempdir().unwrap();
    let trace_path = root.path().join("stall.json");
    let artifacts = root.path().join("artifacts");
    // One output token at t=450s; the next response cannot produce its first
    // token until t=2250s. The real phase runner stops profiling at 900s and
    // drains for 30s, so the last observed signal stays exactly at 50%.
    // api_time drives the production recorded-response latency model; these
    // are workload inputs, not preconstructed metric records or export data.
    let trace = json!({
        "id": "stall-at-half-duration",
        "models": ["mock"],
        "block_size": 16,
        "hash_id_scope": "local",
        "tool_tokens": 0,
        "system_tokens": 0,
        "requests": [
            {"t": 0.0, "type": "s", "model": "mock", "in": 32, "out": 1,
             "hash_ids": [1, 2], "api_time": 450.0},
            {"t": 450.0, "type": "s", "model": "mock", "in": 48, "out": 1,
             "hash_ids": [1, 2, 3], "api_time": 1800.0}
        ]
    });
    std::fs::write(&trace_path, serde_json::to_vec(&trace).unwrap()).unwrap();
    let run = serde_json::from_value(json!({
        "benchmark_id": "mvp-modeled-stall",
        "artifact_dir": artifacts,
        "cli_command": "aiperf profile --scenario inferencex-agentx-mvp",
        "label": "mvp-modeled-stall",
        "random_seed": 17,
        "planned_replay_traces": [],
        "sweep_id": null,
        "trial": 0,
        "variation": null,
        "variables": {},
        "cfg": {
            "scenario": "inferencex-agentx-mvp",
            "unsafe_override": true,
            "system_idle_gap_cap_seconds": 10.0,
            "models": {"strategy": "round_robin", "items": [{"name": "mock"}]},
            "endpoint": {"type": "chat", "urls": ["http://127.0.0.1:9/v1"], "url_strategy": "round_robin",
                "streaming": true, "use_legacy_max_tokens": false, "use_server_token_count": false,
                "per_chunk_usage": false,
                "timeout_seconds": 0.0, "connection_reuse": "pooled", "ssl_verify": true,
                "connection_limit": 2500, "keepalive_timeout": 300.0,
                "download_video_content": false, "polling_interval_seconds": 0.1,
                "extra": {}, "headers": {}, "http2": false,
                "wait_for_model_timeout": 0.0, "wait_for_model_interval": 5.0,
                "wait_for_model_mode": "inference", "proxy_from_env": false},
            "tokenizer": {"name": "builtin", "revision": "main", "trust_remote_code": false, "apply_chat_template": false},
            "transport": {"type": "dry_run", "clock": "sim", "latency_model": "recorded",
                "ttft_jitter_cv": 0.0, "itl_jitter_cv": 0.0},
            "runtime": {"workers": 1, "workers_min": null, "worker_groups": 1, "ui": "none"},
            "replay_engine": "graph",
            "datasets": [{"options": {}, "type": "file", "path": trace_path, "format": "weka_trace",
                "sampling": "sequential", "cache_bust": {"target": "first_turn_prefix"}}],
            "phases": [{"type": "concurrency", "name": "profiling", "kind": "profiling",
                "timing_mode": "agentic_replay", "duration": 900.0,
                "grace_period": 30.0, "concurrency": 1,
                "exclude_from_results": false, "seamless": false}],
            "artifacts": {"trace": false, "inputs_path": "inputs.json",
                "records_path": "profile_export.jsonl"},
            "export": {
                "visibility": {"dev_mode": false, "show_internal_metrics": false, "show_experimental_metrics": false},
                "genai_perf": {"enabled": true, "json": true, "csv": false},
                "console_txt": {"enabled": false, "width": 140, "title": "stall", "metrics": {},
                    "model_names": [], "usage_diff_threshold_pct": 10.0,
                    "osl_mismatch_threshold_pct": 5.0, "osl_mismatch_max_tokens": 50.0}}
        }
    }))
    .unwrap();
    // Stock composition uses the explicitly selected graph engine and the
    // native transport/model, phase lifecycle, accumulator and coordinator.
    let app = Application::stock(format!("blake3:{}", "a".repeat(64))).unwrap();
    let result = app.handle_v2(
        EnvelopeV2 {
            protocol_version: 2,
            operation: OperationV2::Execute,
            run,
        },
        &Sequencer::new(),
        None,
    );
    assert_eq!(result.exit_code, 1, "{:?}", result.response);
    let terminal = serde_json::to_value(&result.response).unwrap();
    assert_eq!(terminal["success"], false);
    assert_eq!(terminal["stage"], "execution");
    assert_eq!(
        terminal["errors"][0]["code"], "insufficient_profile_metric_coverage",
        "terminal={terminal}"
    );
    assert!(artifacts.join("aiperf-v2.json").is_file());
    let bytes = std::fs::read(artifacts.join("profile_export_aiperf.json"))
        .expect("coverage failure must still write the actual summary export");
    let export: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(export["schema_version"], "1.7");
    assert_eq!(
        export["was_cancelled"], false,
        "phase drain is not run cancellation"
    );
    let coverage = export["metadata"]["metric_duration_coverage"]
        .as_array()
        .unwrap();
    assert_eq!(coverage.len(), 1);
    assert_eq!(coverage[0]["phase_name"], "profiling");
    assert_eq!(coverage[0]["expected_duration_seconds"], 900.0);
    assert_eq!(coverage[0]["required_ratio"], 0.95);
    assert_eq!(coverage[0]["ttft_ratio"], 0.5);
    assert_eq!(coverage[0]["inter_token_latency_ratio"], 0.0);
    assert_eq!(export["metadata"]["scenario"], "inferencex-agentx-mvp");
    // The local fixture requires unsafe_override, so the overall verdict alone
    // cannot prove coverage failure. The exact coverage ratios and runtime
    // reason below establish that the recorded server stall was detected.
    for reasons in [
        &export["runtime_submission_invalid_reasons"],
        &export["metadata"]["submission_invalid_reasons"],
    ] {
        assert!(
            reasons
                .as_array()
                .unwrap()
                .iter()
                .any(|reason| { reason.as_str() == Some("insufficient_profile_metric_coverage") }),
            "missing coverage failure reason: {reasons}"
        );
    }
}

/// One profiling-phase record whose first token (TTFT) is observed at `ttft_ns`.
/// A single output token keeps inter-token latency unset, so `passed()` in
/// these tests depends solely on the TTFT coverage ratio under test.
fn record_with_ttft(correlation: &str, end_ns: i64, ttft_ns: i64) -> RecordIngest {
    let mut ingest = RecordIngest::minimal(0, end_ns, Phase::Profiling);
    ingest.correlation_id = correlation.to_string();
    ingest.first_token_ns = Some(ttft_ns);
    ingest.first_output_token_ns = ingest.first_token_ns;
    ingest.tokens.input = Some(10);
    ingest.tokens.output = Some(1);
    ingest
}

/// The real `inferencex-agentx-mvp` scenario's coverage numbers, so the test
/// exercises the exact thresholds production enforces.
fn scenario_coverage_inputs() -> (f64, f64) {
    let spec =
        get_scenario("inferencex-agentx-mvp").expect("inferencex-agentx-mvp is a stock scenario");
    let required_ratio = spec
        .minimum_profile_metric_coverage_ratio
        .expect("the mvp scenario requires profile metric coverage");
    (spec.min_benchmark_duration_seconds as f64, required_ratio)
}

#[test]
fn coverage_passes_when_last_ttft_lands_near_the_end_of_the_configured_duration() {
    let (expected_duration_seconds, required_ratio) = scenario_coverage_inputs();
    let duration_ns = (expected_duration_seconds * 1_000_000_000.0) as i64;
    // Last TTFT observed at 96% of the configured duration clears the 95% bar.
    let ttft_ns = (duration_ns as f64 * 0.96) as i64;

    let mut accumulator = MetricsAccumulator::new();
    accumulator.process_record(&record_with_ttft("r0", ttft_ns, ttft_ns));

    let ctx = ExportContext {
        start_ns: Some(0),
        end_ns: None,
        phase: Some(Phase::Profiling),
        phase_index: None,
    };
    let coverage = accumulator
        .profile_metric_duration_coverage(&ctx, expected_duration_seconds, required_ratio)
        .expect("a populated profiling phase yields a coverage result");
    assert!(
        coverage.passed(),
        "ttft_ratio {} should clear required_ratio {required_ratio}",
        coverage.ttft_ratio
    );
}

#[test]
fn coverage_fails_when_the_last_observed_signal_stalls_early() {
    let (expected_duration_seconds, required_ratio) = scenario_coverage_inputs();
    let duration_ns = (expected_duration_seconds * 1_000_000_000.0) as i64;
    // Last TTFT observed at 50% of the configured duration: the server went
    // silent for the second half of the run, proving a stall.
    let ttft_ns = (duration_ns as f64 * 0.5) as i64;

    let mut accumulator = MetricsAccumulator::new();
    accumulator.process_record(&record_with_ttft("r0", ttft_ns, ttft_ns));

    let ctx = ExportContext {
        start_ns: Some(0),
        end_ns: None,
        phase: Some(Phase::Profiling),
        phase_index: None,
    };
    let coverage = accumulator
        .profile_metric_duration_coverage(&ctx, expected_duration_seconds, required_ratio)
        .expect("a populated profiling phase yields a coverage result");
    assert!(
        !coverage.passed(),
        "ttft_ratio {} must not clear required_ratio {required_ratio}",
        coverage.ttft_ratio
    );
}
