// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Shared integration-test support.

use serde_json::{Value, json};

/// Remove ambient `AIPERF_*` variables before applying explicit child overlays.
///
/// `profile`, `config validate`, and non-adaptive `config expand` warn about
/// unrecognized names, including developer-harness variables such as
/// `AIPERF_DEV_PID_DIR`. Keep child output independent of the invoking harness.
/// This changes only the command's environment, never the parent process.
/// Shared by controller-input and Kubernetes suites, including lean builds.
pub(crate) fn scrub_ambient_aiperf_env(command: &mut std::process::Command) {
    for (key, _) in std::env::vars_os() {
        if key.to_string_lossy().starts_with("AIPERF_") {
            command.env_remove(key);
        }
    }
}

/// Publish an executable without exposing a writable destination fd to other
/// harness threads' concurrent forks (which can otherwise cause ETXTBSY).
#[cfg(unix)]
pub(crate) fn copy_executable(source: impl AsRef<std::path::Path>, destination: &std::path::Path) {
    let status = std::process::Command::new("cp")
        .arg(source.as_ref())
        .arg(destination)
        .status()
        .expect("start executable fixture copier");
    assert!(status.success(), "copy executable fixture: {status}");
}

/// Convert a fixture's run object into the complete direct-request
/// envelope used by the engine binary. Fixtures keep their scenario-specific
/// config concise while every subprocess still receives the canonical shape.
pub(crate) fn direct_request(mut request: Value) -> Value {
    request
        .as_object_mut()
        .expect("fixture request is an object")
        .remove("operation");
    let run = request["run"]
        .as_object_mut()
        .expect("fixture request contains a run object");
    for (field, value) in [
        ("cli_command", Value::Null),
        ("label", Value::String(String::new())),
        ("random_seed", Value::Null),
        ("planned_replay_traces", json!([])),
        ("sweep_id", Value::Null),
        ("trial", json!(0)),
        ("variation", Value::Null),
        ("variables", json!({})),
    ] {
        run.entry(field).or_insert(value);
    }
    let cfg = run
        .get_mut("cfg")
        .and_then(Value::as_object_mut)
        .expect("fixture run contains a cfg object");
    for (field, value) in [
        ("tokenizer", Value::Null),
        (
            "metrics",
            json!({"slos": {}, "steady_state": {"enabled": false}}),
        ),
        (
            "artifacts",
            json!({"trace": false, "inputs_path": "inputs.json"}),
        ),
        (
            "export",
            json!({
                "visibility": {"dev_mode": false, "show_internal_metrics": false, "show_experimental_metrics": false},
                "genai_perf": {"enabled": false, "json": false, "csv": false},
                "console_txt": {
                    "enabled": false, "width": 140,
                    "title": "AIPerf", "metrics": {}, "model_names": [],
                    "usage_diff_threshold_pct": 10.0,
                    "osl_mismatch_threshold_pct": 5.0,
                    "osl_mismatch_max_tokens": 50.0
                },
                "server_metrics": {"json": false, "csv": false},
                "plugin_exporters": []
            }),
        ),
        (
            "gpu_telemetry",
            json!({
                "enabled": false, "collector": "dcgm", "mode": "summary",
                "metrics_file": null, "urls": []
            }),
        ),
        (
            "server_metrics",
            json!({
                "enabled": false, "formats": ["json", "csv"], "urls": [],
                "discovery": {"mode": "auto", "namespace": null, "label_selector": null}
            }),
        ),
        (
            "network_latency",
            json!({"enabled": false, "mean_ms": null, "ping_interval": 1.0}),
        ),
        ("accuracy", Value::Null),
        ("agent", Value::Null),
        ("endpoint_profiles", json!({})),
        ("scenario", Value::Null),
        ("replay_engine", Value::Null),
        ("burst_phase_starts", Value::Null),
        ("system_idle_gap_cap_seconds", Value::Null),
        ("ignore_trace_delays", Value::Bool(false)),
        ("trajectory_start_min_ratio", json!(0.25)),
        ("trajectory_start_max_ratio", json!(0.75)),
        ("unsafe_override", Value::Bool(false)),
    ] {
        cfg.entry(field).or_insert(value);
    }
    // The runtime section's always-emitted members are required on the wire;
    // concise fixtures name only the workers they vary.
    if let Some(runtime) = cfg.get_mut("runtime").and_then(Value::as_object_mut) {
        for (field, value) in [
            ("workers_min", Value::Null),
            ("worker_groups", json!(1)),
            ("ui", Value::String("none".to_owned())),
        ] {
            runtime.entry(field).or_insert(value);
        }
    }
    // The materialized models section always carries its resolved strategy.
    if let Some(models) = cfg.get_mut("models").and_then(Value::as_object_mut) {
        models
            .entry("strategy")
            .or_insert_with(|| Value::String("round_robin".to_owned()));
    }
    // Every materialized phase carries its common toggles and its kind's
    // required members; concise fixtures name only the fields they vary.
    if let Some(phases) = cfg.get_mut("phases").and_then(Value::as_array_mut) {
        for phase in phases.iter_mut().filter_map(Value::as_object_mut) {
            phase.entry("exclude_from_results").or_insert(json!(false));
            phase.entry("seamless").or_insert(json!(false));
            match phase.get("type").and_then(Value::as_str) {
                Some("concurrency") => {
                    phase.entry("concurrency").or_insert(json!(1));
                }
                Some("fixed_schedule") => {
                    phase.entry("auto_offset").or_insert(json!(true));
                }
                _ => {}
            }
        }
    }
    // The endpoint section's always-emitted members are required on the wire;
    // concise fixtures name only the dialect, URLs, and fields they vary.
    if let Some(endpoint) = cfg.get_mut("endpoint").and_then(Value::as_object_mut) {
        for (field, value) in [
            ("url_strategy", json!("round_robin")),
            ("streaming", json!(false)),
            ("allow_empty_content", json!(false)),
            ("use_legacy_max_tokens", json!(false)),
            ("use_server_token_count", json!(false)),
            ("per_chunk_usage", json!(false)),
            ("timeout_seconds", json!(21600.0)),
            ("connection_reuse", json!("pooled")),
            ("ssl_verify", json!(true)),
            ("connection_limit", json!(2500)),
            ("keepalive_timeout", json!(300.0)),
            ("download_video_content", json!(false)),
            ("polling_interval_seconds", json!(0.1)),
            ("extra", json!({})),
            ("headers", json!({})),
            ("http2", json!(false)),
            ("wait_for_model_timeout", json!(0.0)),
            ("wait_for_model_interval", json!(5.0)),
            ("wait_for_model_mode", json!("inference")),
            ("proxy_from_env", json!(false)),
        ] {
            endpoint.entry(field).or_insert(value);
        }
    }
    request
}
