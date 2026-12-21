// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Strict protocol-v2 projection coverage for recorded-agent replay.

use aiperf_core::config::model::BenchmarkRun;
use aiperf_core::config::model::dataset::{RecordedAgentGraphConfig, RecordedAgentSourceFormat};
use aiperf_core::protocol::runner_v2::{PROTOCOL_V2, RunRequestV2, decode_run_request_v2};
use serde_json::{Value, json};

/// A graph fixture carrying the wire-required declared defaults with the
/// test's authored members overlaid, so concise fixtures name only the fields
/// they vary.
fn graph_with(overrides: Value) -> Value {
    let mut graph = serde_json::to_value(RecordedAgentGraphConfig::default())
        .expect("the default recorded-agent graph encodes");
    graph
        .as_object_mut()
        .expect("graph object")
        .extend(overrides.as_object().expect("overrides object").clone());
    graph
}

fn run_with_artifacts(artifacts: Value) -> BenchmarkRun {
    serde_json::from_value(json!({
        "benchmark_id": "recorded-agent-protocol",
        "cli_command": null,
        "label": "",
        "random_seed": null,
        "planned_replay_traces": [],
        "sweep_id": null,
        "trial": 0,
        "variation": null,
        "variables": {},
        "artifact_dir": "/tmp/recorded-agent-protocol",
        "cfg": {
            "models": {"strategy": "round_robin", "items": [{"name": "model"}]},
            "endpoint": {
                "type": "messages", "urls": ["http://127.0.0.1:8000"], "url_strategy": "round_robin",
                "streaming": true,
                "use_legacy_max_tokens": false, "use_server_token_count": false,
                "per_chunk_usage": false,
                "timeout_seconds": 30.0, "connection_reuse": "pooled", "ssl_verify": true,
                "connection_limit": 1, "keepalive_timeout": 1.0,
                "download_video_content": false, "polling_interval_seconds": 0.1,
                "extra": {}, "headers": {}, "http2": false,
                "wait_for_model_timeout": 0.0, "wait_for_model_interval": 1.0,
                "wait_for_model_mode": "inference", "proxy_from_env": false
            },
            "tokenizer": {"name": "model", "revision": "main", "trust_remote_code": false, "apply_chat_template": false},
            "transport": {"type": "http"},
            "runtime": {"workers": 1, "workers_min": null, "worker_groups": 1, "ui": "none"},
            "metrics": {"slos": {}, "steady_state": {"enabled": false}},
            "datasets": [{
                "type": "file", "format": "agent_recording", "path": "/tmp/recording.json",
                "sampling": "sequential", "options": {},
                "graph": {
                    "replay_root": "/tmp/replay", "source_format": "mini_swe_agent",
                    "execute_tools": true,
                    "tool_image": "creative@sha256:0000000000000000000000000000000000000000000000000000000000000000",
                    "command_timeout_seconds": 9.5, "container_stop_timeout_seconds": 4.0,
                    "session_close_grace_seconds": 1.5,
                    "emit_warmup": true, "resume": false
                }
            }],
            "phases": [{"name": "profiling", "type": "concurrency", "concurrency": 1, "exclude_from_results": false, "seamless": false, "requests": 1}],
            "metadata": {"hardware": "unknown", "endpoint_placement": "remote"},
            "trajectory_start_min_ratio": 0.25, "trajectory_start_max_ratio": 0.75,
            "artifacts": artifacts,
            "export": {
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
            },
            "gpu_telemetry": {
                "enabled": false, "collector": "dcgm", "mode": "summary",
                "metrics_file": null, "urls": []
            },
            "server_metrics": {
                "enabled": false, "formats": ["json", "csv"], "urls": [],
                "discovery": {"mode": "auto", "namespace": null, "label_selector": null}
            },
            "network_latency": {"enabled": false, "mean_ms": null, "ping_interval": 1.0}
        }
    }))
    .expect("recorded-agent run must decode")
}

#[test]
fn recorded_agent_import_contract_round_trips_graph_source_configuration() {
    let artifacts = json!({
        "trace": false, "inputs_path": "inputs.json",
        "graph_tool_time_path": "tool-time.json",
        "graph_trace_summary_path": "trace-summary.json",
        "graph_replay_metrics_path": "metrics.json",
        "graph_replay_metrics_csv_path": "metrics.csv",
        "graph_replay_failures_path": "failures.tsv",
        "graph_replay_provenance_path": "provenance.json",
        "graph_replay_backend_metadata_path": "backend.json"
    });
    let run = run_with_artifacts(artifacts);
    run.validate_run_outer().expect("artifact paths validate");
    let dataset: Value =
        serde_json::to_value(run.cfg.datasets.as_ref().expect("dataset")[0].clone())
            .expect("serialize graph dataset");
    assert_eq!(dataset["format"], "agent_recording");
    assert_eq!(dataset["graph"]["source_format"], "mini_swe_agent");
    assert_eq!(dataset["graph"]["execute_tools"], true);
    assert_eq!(dataset["graph"]["command_timeout_seconds"], 9.5);
    let artifacts = run.cfg.artifacts.as_ref().expect("artifacts");
    assert_eq!(
        artifacts.graph_replay_metrics_csv_path.as_deref(),
        Some("metrics.csv")
    );
    assert_eq!(
        artifacts.graph_replay_backend_metadata_path.as_deref(),
        Some("backend.json")
    );

    let bad_artifacts = json!({
        "trace": false, "inputs_path": "inputs.json",
        "graph_tool_time_path": "../tool-time.json"
    });
    let error = run_with_artifacts(bad_artifacts)
        .validate_run_outer()
        .expect_err("parent traversal is rejected")
        .to_string();
    assert!(error.contains("graph_tool_time_path") && error.contains("normal relative"));
}

#[test]
fn request_only_source_formats_have_exact_external_spellings() {
    for (spelling, expected) in [
        ("hermes", RecordedAgentSourceFormat::Hermes),
        (
            "exo_hermes_sanity_checks",
            RecordedAgentSourceFormat::ExoHermesSanityChecks,
        ),
    ] {
        assert_eq!(
            spelling.parse::<RecordedAgentSourceFormat>().unwrap(),
            expected
        );
        let graph: RecordedAgentGraphConfig =
            serde_json::from_value(graph_with(json!({ "source_format": spelling })))
                .expect("request-only source format decodes");
        assert_eq!(graph.source_format, expected);
        assert_eq!(
            serde_json::to_value(graph).expect("source format encodes")["source_format"],
            spelling
        );
    }
    for alias in ["Hermes", "hermès", "exo-hermes-sanity-checks"] {
        assert!(alias.parse::<RecordedAgentSourceFormat>().is_err());
        assert!(
            serde_json::from_value::<RecordedAgentGraphConfig>(graph_with(
                json!({ "source_format": alias })
            ))
            .is_err()
        );
    }
}

#[test]
fn protocol_v2_round_trip_preserves_request_only_replay_source_facts() {
    let mut run_value = serde_json::to_value(run_with_artifacts(json!({
        "trace": false,
        "inputs_path": "inputs.json"
    })))
    .expect("fixture run serializes");
    run_value["cfg"]["datasets"][0] = json!({
        "type": "file",
        "format": "agent_recording",
        "path": "manifest.json",
        "sampling": "sequential",
        "options": {},
        "graph": {"execute_tools": false, "emit_warmup": false, "resume": false, "container_stop_timeout_seconds": 5.0, "session_close_grace_seconds": 1.0,
            "replay_root": "/tmp/sanitized-exo",
            "source_format": "exo_hermes_sanity_checks"
        }
    });
    let run: BenchmarkRun = serde_json::from_value(run_value).expect("request replay run decodes");
    let wire = serde_json::to_vec(&RunRequestV2 {
        protocol_version: PROTOCOL_V2,
        run,
    })
    .expect("protocol request encodes");

    let decoded = decode_run_request_v2(&wire).expect("protocol request decodes");
    assert_eq!(decoded.protocol_version, 2);
    let dataset =
        serde_json::to_value(decoded.run.cfg.datasets.as_ref().expect("dataset")[0].clone())
            .expect("dataset serializes");
    assert_eq!(dataset["format"], "agent_recording");
    assert_eq!(dataset["path"], "manifest.json");
    assert_eq!(dataset["graph"]["replay_root"], "/tmp/sanitized-exo");
    assert_eq!(
        dataset["graph"]["source_format"],
        "exo_hermes_sanity_checks"
    );
}

#[test]
fn request_only_options_fail_config_validation() {
    for source_format in ["hermes", "exo_hermes_sanity_checks"] {
        for (field, option_value) in [
            ("execute_tools", json!(true)),
            ("tool_image", json!("tool:latest")),
            ("pinch_image", json!("pinch:latest")),
            ("command_timeout_seconds", json!(5.0)),
            ("container_stop_timeout_seconds", json!(6.0)),
            ("session_close_grace_seconds", json!(2.0)),
            ("include_subagents", json!(true)),
        ] {
            let mut run_value = serde_json::to_value(run_with_artifacts(json!({
                "trace": false,
                "inputs_path": "inputs.json"
            })))
            .expect("fixture run serializes");
            run_value["cfg"]["datasets"][0]["graph"] =
                graph_with(json!({ "source_format": source_format, field: option_value }));
            let run: BenchmarkRun =
                serde_json::from_value(run_value).expect("request-only fixture run decodes");
            let error = aiperf_core::config::validate::validate(&run.cfg)
                .expect_err("request-only option must fail config validation")
                .to_string();
            assert!(
                error.contains(field),
                "unexpected error for {field}: {error}"
            );
        }
    }
}

#[test]
fn request_only_sources_reject_recorded_agent_default_scenario() {
    for source_format in ["hermes", "exo_hermes_sanity_checks"] {
        let mut run_value = serde_json::to_value(run_with_artifacts(json!({
            "trace": false,
            "inputs_path": "inputs.json"
        })))
        .expect("fixture run serializes");
        run_value["cfg"]["scenario"] = json!("recorded-agent-default");
        run_value["cfg"]["datasets"][0]["graph"] =
            graph_with(json!({ "source_format": source_format }));
        let run: BenchmarkRun =
            serde_json::from_value(run_value).expect("request-only fixture run decodes");
        let error = aiperf_core::config::validate::validate(&run.cfg)
            .expect_err("request-only source must reject recorded-agent-default")
            .to_string();
        assert!(error.contains("recorded-agent-default"), "{error}");
    }
}
