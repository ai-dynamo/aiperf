// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Dispatch Mode Tests for the parent module.

use super::*;

fn endpoint() -> Value {
    serde_json::json!({
        "type": "chat", "urls": ["http://127.0.0.1:8000"], "url_strategy": "round_robin",
        "streaming": true, "per_chunk_usage": false, "polling_interval_seconds": 0.1,
        "proxy_from_env": false,
        "use_legacy_max_tokens": false, "use_server_token_count": false,
        "timeout_seconds": 21600.0, "connection_reuse": "pooled", "ssl_verify": true,
        "connection_limit": 2500, "keepalive_timeout": 300.0,
        "download_video_content": false, "extra": {}, "headers": {}, "http2": false,
        "wait_for_model_timeout": 0.0, "wait_for_model_interval": 5.0,
        "wait_for_model_mode": "inference"
    })
}

fn synthetic_ds() -> Value {
    serde_json::json!({
        "type": "synthetic", "entries": 1,
        "prompts": {"batch_size": 1, "isl": {"mean": 550.0, "stddev": 0.0},
            "random_corpus_style": "vllm"},
        "sampling": "sequential", "turn_delay_ratio": 1.0
    })
}

fn graph_ds() -> Value {
    serde_json::json!({
        "type": "file", "format": "dag_jsonl", "sampling": "sequential", "options": {}
    })
}

fn base_cfg(dataset: Value, transport: Value, runtime: Value) -> Value {
    serde_json::json!({
        "models": {"strategy": "round_robin", "items": [{"name": "model"}]},
        "endpoint": endpoint(),
        "tokenizer": {"name": "model", "revision": "main", "trust_remote_code": false, "apply_chat_template": false},
        "transport": transport, "runtime": runtime, "datasets": [dataset],
        "phases": [{"name": "profiling", "type": "concurrency", "concurrency": 1,
            "exclude_from_results": false, "seamless": false, "requests": 1}],
    })
}

fn rt(workers: u32, worker_groups: u32) -> Value {
    serde_json::json!({"workers": workers, "workers_min": null, "worker_groups": worker_groups, "ui": "none"})
}

fn run(dataset: Value, transport: Value, runtime: Value) -> BenchmarkRun {
    serde_json::from_value(serde_json::json!({
        "benchmark_id": "run-1", "artifact_dir": "/tmp/not-created",
        "cfg": base_cfg(dataset, transport, runtime),
        "cli_command": null,
        "label": "",
        "random_seed": null,
        "planned_replay_traces": [],
        "sweep_id": null,
        "trial": 0,
        "variation": null,
        "variables": {},
    }))
    .unwrap_or_else(|error| panic!("build typed run: {error}"))
}

#[test]
fn graph_autodetection_selects_graph_factory_for_direct_runs() {
    let directory = tempfile::tempdir().unwrap();
    for (format, suffix, row) in [
        (
            "dag_jsonl",
            "jsonl",
            serde_json::json!({"session_id":"s", "turns":[{"messages":[]}]}),
        ),
        (
            "weka_trace",
            "json",
            serde_json::json!({"id":"s", "models":[], "block_size":64, "hash_id_scope":"local", "requests":[]}),
        ),
        (
            "tracelab",
            "jsonl",
            serde_json::json!({"session_id":"s", "round_index":0, "input_tokens_total":1, "prefix_tokens":0, "newly_append_tokens":1, "timing_events":[]}),
        ),
    ] {
        let path = directory.path().join(format!("{format}.{suffix}"));
        std::fs::write(&path, row.to_string()).unwrap();
        let run = run(
            serde_json::json!({"type":"file", "path":path, "sampling": "sequential", "options": {}}),
            serde_json::json!({"type":"http"}),
            rt(1, 1),
        );
        let (id, config) = workload(&run);
        assert_eq!(id, "graph");
        assert_eq!(config["dataset"]["format"], format);
    }
}

fn workload(run: &BenchmarkRun) -> (String, Value) {
    let (id, config) = factory_workload_input(run).expect("project typed workload");
    let config = serde_json::from_str(config.get()).expect("workload config JSON");
    (id.into_string(), config)
}

/// Two adjacent recorded identifiers above `u64::MAX` that share one f64.
const WIDE_RECORD_A: &str = "18446744073709551616";
const WIDE_RECORD_B: &str = "18446744073709551617";

/// The factory workload handoff writes the typed dataset
/// verbatim — a file dataset's retained raw `records` text keeps every
/// digit instead of rounding through the 64-bit `Value` projection.
#[test]
fn factory_workload_input_keeps_wide_record_ids_exact() {
    let mut run = run(
        serde_json::json!({"type":"file", "format":"weka_trace", "sampling":"sequential", "options": {}}),
        serde_json::json!({"type": "http"}),
        rt(1, 1),
    );
    let authored = format!(r#"[{{"hash_ids":[{WIDE_RECORD_A},{WIDE_RECORD_B}]}}]"#);
    let Some(Dataset::File(file)) = run
        .cfg
        .datasets
        .as_mut()
        .and_then(|datasets| datasets.first_mut())
    else {
        panic!("file dataset");
    };
    file.records = Some(RawValue::from_string(authored.clone()).expect("valid raw JSON"));

    let (_, config) = factory_workload_input(&run).expect("project typed workload");
    let text = config.get();
    assert!(
        text.contains(&format!(r#""records":{authored}"#)),
        "the exact authored records text survives the factory handoff: {text}"
    );
    // A plain `Value` view cannot distinguish the adjacent ids, which is
    // why the raw text must win.
    let rounded: Value = serde_json::from_str(text).expect("workload config JSON");
    let ids = rounded["dataset"]["records"][0]["hash_ids"]
        .as_array()
        .expect("hash_ids array");
    assert_eq!(ids[0], ids[1], "both ids round to the same f64 in a Value");
}

/// The `generated_agent` graph source alone projects the `continue`
/// failure policy; every other graph format keeps the `null` that selects
/// its workload's own closed default (`Abort` for graphs).
#[test]
fn generated_agent_projects_the_continue_failure_policy() {
    let mut generated = run(
        serde_json::json!({"type":"file", "format":"generated_agent",
            "path":"/tmp/not-read/profile.json", "sampling":"sequential", "options": {}}),
        serde_json::json!({"type": "http"}),
        rt(1, 1),
    );
    generated.cfg.phases = Some(
        serde_json::from_value(serde_json::json!([{"name": "profiling",
            "type": "source_paced", "exclude_from_results": false, "seamless": false}]))
        .expect("source_paced phase"),
    );
    let (id, config) = workload(&generated);
    assert_eq!(id, "graph");
    assert_eq!(config["failure_policy"], serde_json::json!("continue"));

    let weka = run(
        serde_json::json!({"type":"file", "format":"weka_trace", "sampling":"sequential", "options": {}}),
        serde_json::json!({"type": "http"}),
        rt(1, 1),
    );
    let (id, config) = workload(&weka);
    assert_eq!(id, "graph");
    assert_eq!(config["failure_policy"], Value::Null);
}

/// A named scenario stamps `timing_mode` onto profiling phases after
/// construction, and the complete `BenchmarkRun` keeps it for scenario
/// validation. The factory workload projection must drop it through the typed
/// config→protocol conversion rather than by scrubbing serialized config, and
/// the emitted phase objects must be the strict protocol shape.
#[test]
fn scenario_stamped_timing_mode_projects_into_protocol_phases() {
    let mut run = run(
        synthetic_ds(),
        serde_json::json!({"type": "http"}),
        rt(1, 1),
    );
    let mut phase = run.cfg.phases.as_mut().expect("phases").remove(0);
    phase.common.timing_mode = Some("agentic_replay".to_owned());
    run.cfg.phases = Some(vec![phase]);

    let (_, config) = workload(&run);

    let phases = config["phases"].as_array().expect("phases array");
    assert_eq!(phases.len(), 1);
    assert!(
        phases[0].get("timing_mode").is_none(),
        "timing_mode must not reach the protocol contract: {phases:?}"
    );
    assert_eq!(phases[0]["type"], serde_json::json!("concurrency"));
    assert_eq!(phases[0]["concurrency"], serde_json::json!(1));
    let decoded: Vec<aiperf_core::protocol::protocol_dto::PhaseSpec> =
        serde_json::from_value(config["phases"].clone()).expect("protocol phases decode");
    assert_eq!(decoded.len(), 1);
}

fn generated_agent_run(options: Value) -> BenchmarkRun {
    run(
        serde_json::json!({"type":"file", "format":"generated_agent",
            "path":"/tmp/not-read/profile.toml", "sampling":"sequential", "options": options}),
        serde_json::json!({"type": "http"}),
        rt(1, 1),
    )
}

fn refusal(run: &BenchmarkRun, toggle: bool) -> String {
    format!(
        "{:#}",
        generated_agent::refuse_unrunnable_run(run, toggle)
            .expect_err("generated_agent refuses the run")
    )
}

#[test]
fn generated_agent_accepts_a_plain_run_with_or_without_the_toggle() {
    let plain = generated_agent_run(serde_json::json!({}));
    generated_agent::refuse_unrunnable_run(&plain, false).expect("plain run");
    // With no dialect the toggle cannot contradict a planned header.
    generated_agent::refuse_unrunnable_run(&plain, true).expect("no dialect");
    let dialect = generated_agent_run(serde_json::json!({"harness_headers": "claude-code"}));
    generated_agent::refuse_unrunnable_run(&dialect, false).expect("dialect, toggle off");
}

#[test]
fn generated_agent_refuses_an_authored_run_seed() {
    let mut seeded = generated_agent_run(serde_json::json!({}));
    seeded.random_seed = Some(7);
    assert!(refusal(&seeded, false).contains("--random-seed"));
}

#[test]
fn generated_agent_refuses_managed_header_names_whatever_the_dialect() {
    for dialect in ["none", "claude-code", "codex"] {
        for name in [
            "x-dynamo-session-id",
            "X-Claude-Code-Session-Id",
            "x-request-id",
        ] {
            let mut authored = generated_agent_run(serde_json::json!({"harness_headers": dialect}));
            authored
                .cfg
                .endpoint
                .as_mut()
                .expect("endpoint")
                .headers
                .insert(name.to_owned(), "v".to_owned());
            let message = refusal(&authored, false);
            assert!(message.contains("managed harness header"), "{message}");

            let mut renamed = generated_agent_run(serde_json::json!({"harness_headers": dialect}));
            renamed
                .cfg
                .endpoint
                .as_mut()
                .expect("endpoint")
                .session_header = Some(name.to_owned());
            let message = refusal(&renamed, false);
            assert!(message.contains("--session-header"), "{message}");
        }
    }
    let mut unmanaged = generated_agent_run(serde_json::json!({}));
    unmanaged
        .cfg
        .endpoint
        .as_mut()
        .expect("endpoint")
        .headers
        .insert("x-tenant".to_owned(), "a".to_owned());
    generated_agent::refuse_unrunnable_run(&unmanaged, false).expect("unmanaged header");
}

#[test]
fn generated_agent_refuses_a_dialect_with_the_correlation_id_dynamo_toggle() {
    for dialect in ["claude-code", "codex"] {
        let run = generated_agent_run(serde_json::json!({"harness_headers": dialect}));
        let message = refusal(&run, true);
        assert!(
            message.contains("AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID"),
            "{message}"
        );
    }
}

#[test]
fn absent_tokenizer_derives_the_primary_model_for_workload_decoding() {
    let mut run = run(
        synthetic_ds(),
        serde_json::json!({"type": "http"}),
        rt(1, 1),
    );
    run.cfg.tokenizer = None;

    let (_, config) = workload(&run);

    assert_eq!(config["tokenizer"], serde_json::json!({"name": "model"}));
}

#[test]
fn nameless_tokenizer_with_placeholder_model_derives_builtin() {
    // Oracle parity: a tokenizer policy without a name still
    // runs the placeholder swap (the oracle's predicate is
    // `not (tokenizer_cfg and tokenizer_cfg.name)`), so the engine never
    // derives a fake model name as a Hub repository id.
    let mut absent_run = run(
        synthetic_ds(),
        serde_json::json!({"type": "http"}),
        rt(1, 1),
    );
    absent_run.cfg.models.as_mut().expect("models").items[0].name = "mock-llama".to_owned();
    absent_run.cfg.tokenizer = None;

    let (_, config) = workload(&absent_run);

    assert_eq!(config["tokenizer"], serde_json::json!({"name": "builtin"}));

    // A nameless section (not just an absent one) swaps the same way.
    let mut section_run = run(
        synthetic_ds(),
        serde_json::json!({"type": "http"}),
        rt(1, 1),
    );
    section_run.cfg.models.as_mut().expect("models").items[0].name = "mock-llama".to_owned();
    section_run.cfg.tokenizer = serde_json::from_value(serde_json::json!({
        "revision": "main",
        "trust_remote_code": true,
        "apply_chat_template": false
    }))
    .expect("decode nameless tokenizer policy");

    let (_, config) = workload(&section_run);

    assert_eq!(config["tokenizer"]["name"], serde_json::json!("builtin"));
    assert_eq!(
        config["tokenizer"]["trust_remote_code"],
        serde_json::json!(true),
        "the section's own fields survive the derived name"
    );
}

#[test]
fn partial_tokenizer_policy_is_defaulted_only_at_the_native_boundary() {
    let mut cfg = base_cfg(
        synthetic_ds(),
        serde_json::json!({"type": "http"}),
        rt(1, 1),
    );
    cfg["tokenizer"] = serde_json::json!({
        "server_url": "http://tokenizer.internal:8000",
        "revision": "main", "trust_remote_code": false, "apply_chat_template": false
    });
    let run: BenchmarkRun = serde_json::from_value(serde_json::json!({
        "benchmark_id": "run-1", "artifact_dir": "/tmp/not-created",
        "cfg": cfg, "cli_command": null, "label": "", "random_seed": null,
        "planned_replay_traces": [], "sweep_id": null, "trial": 0,
        "variation": null, "variables": {},
    }))
    .expect("decode partial tokenizer policy");

    let (_, config) = workload(&run);

    assert_eq!(
        config["tokenizer"],
        serde_json::json!({
            "name": "model",
            "revision": "main",
            "trust_remote_code": false,
            "apply_chat_template": false,
            "server_url": "http://tokenizer.internal:8000",
        })
    );
}

#[test]
fn typed_bare_run_preserves_planned_replay_traces() {
    let mut run = run(
        synthetic_ds(),
        serde_json::json!({"type": "http"}),
        rt(1, 1),
    );
    run.planned_replay_traces = serde_json::from_value(serde_json::json!([{
        "worker_group_id": 2, "template_trace_id": "template-1", "trajectory_id": "trajectory-1", "trace_id": "trace-1::instance-0"
    }])).expect("planned replay traces");
    let (_, config) = workload(&run);
    assert_eq!(
        config["planned_replay_traces"],
        Value::Null,
        "scheduled config must omit graph-only traces"
    );
    run.cfg.datasets = Some(vec![
        serde_json::from_value(graph_ds()).expect("graph dataset"),
    ]);
    let (_, config) = workload(&run);
    assert_eq!(
        config["planned_replay_traces"][0]["trace_id"],
        "trace-1::instance-0"
    );
}

#[test]
fn typed_projection_selects_components_and_graph_fields() {
    let scheduled = run(
        synthetic_ds(),
        serde_json::json!({"type": "http"}),
        rt(1, 1),
    );
    assert_eq!(
        factory_transport_input(&scheduled).unwrap().0.as_str(),
        "http"
    );
    assert_eq!(workload(&scheduled).0, "scheduled");
    assert_eq!(dispatch_for_run(&scheduled), DispatchMode::Centralized);

    let mut graph = run(graph_ds(), serde_json::json!({"type": "grpc"}), rt(4, 1));
    graph.cfg.replay_engine = Some("trajectory".to_owned());
    graph.cfg.ignore_trace_delays = true;
    let (id, config) = workload(&graph);
    assert_eq!(id, "graph");
    assert_eq!(factory_transport_input(&graph).unwrap().0.as_str(), "grpc");
    assert_eq!(config["replay_engine"], "trajectory");
    assert_eq!(config["ignore_trace_delays"], true);

    let distributed = run(
        synthetic_ds(),
        serde_json::json!({"type": "http"}),
        rt(4, 4),
    );
    assert_eq!(dispatch_for_run(&distributed), DispatchMode::Centralized);
}

#[test]
fn graph_only_fields_are_omitted_from_scheduled_projection() {
    let mut scheduled = run(
        synthetic_ds(),
        serde_json::json!({"type": "http"}),
        rt(1, 1),
    );
    scheduled.cfg.replay_engine = Some("trajectory".to_owned());
    scheduled.cfg.ignore_trace_delays = true;
    let (_, config) = workload(&scheduled);
    assert!(config.get("replay_engine").is_none());
    assert_eq!(config["ignore_trace_delays"], true);
}

#[test]
fn content_server_config_lowers_a_run_owned_sidecar() {
    let mut cfg = base_cfg(
        synthetic_ds(),
        serde_json::json!({"type": "http"}),
        rt(1, 1),
    );
    cfg["content_server"] = serde_json::json!({
        "enabled": true,
        "host": "127.0.0.1",
        "port": 8090,
        "content_dir": "/tmp/aiperf-content",
        "max_tracked_records": 1000,
    });
    let run: BenchmarkRun = serde_json::from_value(serde_json::json!({
        "benchmark_id": "run-1", "artifact_dir": "/tmp/not-created",
        "cfg": cfg, "cli_command": null, "label": "", "random_seed": null,
        "planned_replay_traces": [], "sweep_id": null, "trial": 0,
        "variation": null, "variables": {},
    }))
    .expect("decode content-server config");

    let sidecars = sidecars_for_run(&run).expect("lower content-server sidecar");
    let spec: Value = serde_json::from_str(
        sidecars
            .content_server
            .as_deref()
            .expect("content-server sidecar")
            .get(),
    )
    .expect("content-server sidecar JSON");
    assert_eq!(spec["host"], "127.0.0.1");
    assert_eq!(spec["port"], 8090);
    assert_eq!(spec["content_dir"], "/tmp/aiperf-content");
    assert_eq!(spec["max_tracked_records"], 1000);
}

#[test]
fn disabled_content_server_config_lowers_no_sidecar() {
    let mut cfg = base_cfg(
        synthetic_ds(),
        serde_json::json!({"type": "http"}),
        rt(1, 1),
    );
    cfg["content_server"] = serde_json::json!({
        "enabled": false,
        "host": "127.0.0.1",
        "port": 8090,
        "content_dir": "/tmp/aiperf-content",
        "max_tracked_records": 1000,
    });
    let run: BenchmarkRun = serde_json::from_value(serde_json::json!({
        "benchmark_id": "run-1", "artifact_dir": "/tmp/not-created",
        "cfg": cfg, "cli_command": null, "label": "", "random_seed": null,
        "planned_replay_traces": [], "sweep_id": null, "trial": 0,
        "variation": null, "variables": {},
    }))
    .expect("decode disabled content-server config");

    let sidecars = sidecars_for_run(&run).expect("lower sidecars");
    assert!(
        sidecars.content_server.is_none(),
        "a disabled content server must not lower a sidecar"
    );
}

#[test]
fn sidecars_are_lowered_only_from_typed_telemetry_policies() {
    let mut run = run(
        synthetic_ds(),
        serde_json::json!({"type": "http"}),
        rt(1, 1),
    );
    run.cfg.gpu_telemetry = Some(aiperf_core::config::model::telemetry::GpuTelemetryConfig {
        urls: vec!["dcgm.test:9400".to_owned()],
        ..Default::default()
    });
    run.cfg.server_metrics = Some(aiperf_core::config::model::telemetry::ServerMetricsConfig {
        formats: vec!["jsonl".to_owned(), "parquet".to_owned()],
        urls: vec![
            "metrics.test:8001".to_owned(),
            "other-metrics.test:8002".to_owned(),
            "metrics.test:8001".to_owned(),
        ],
        ..Default::default()
    });
    run.cfg.network_latency = Some(
        aiperf_core::config::model::telemetry::NetworkLatencyConfig {
            enabled: true,
            mean_ms: Some(2.5),
            ..Default::default()
        },
    );

    let sidecars = sidecars_for_run(&run).expect("lower canonical policies");
    let gpu: Value = serde_json::from_str(
        sidecars
            .gpu_telemetry
            .as_deref()
            .expect("gpu sidecar")
            .get(),
    )
    .expect("gpu sidecar JSON");
    assert_eq!(gpu["sources"][2]["url"], "http://dcgm.test:9400/metrics");

    let server: Value = serde_json::from_str(
        sidecars
            .server_metrics
            .as_deref()
            .expect("server sidecar")
            .get(),
    )
    .expect("server sidecar JSON");
    assert_eq!(
        server["urls"],
        serde_json::json!([
            "http://127.0.0.1:8000/metrics",
            "http://metrics.test:8001/metrics",
            "http://other-metrics.test:8002/metrics",
        ])
    );
    assert_eq!(server["jsonl_path"], "server_metrics_export.jsonl");
    assert_eq!(
        server["parquet_wire_path"],
        ".aiperf-server-metrics-parquet-wire.jsonl"
    );

    let network: Value = serde_json::from_str(
        sidecars
            .network_latency
            .as_deref()
            .expect("network sidecar")
            .get(),
    )
    .expect("network sidecar JSON");
    assert_eq!(network["mean_rtt_ns"], 2_500_000.0);
    assert!(network["probe"].is_null());
}

#[test]
fn dry_run_lowers_no_server_metrics_sidecar_without_urls() {
    // Dry-run needs no implicit scrape target but honors explicit scrape URLs.
    let mut run = run(
        synthetic_ds(),
        serde_json::json!({"type": "dry_run"}),
        rt(1, 1),
    );
    let endpoint = run.cfg.endpoint.as_mut().expect("endpoint");
    endpoint.urls.clear();
    run.cfg.server_metrics = Some(Default::default());

    let sidecars = sidecars_for_run(&run).expect("dry-run needs no scrape target");
    assert!(sidecars.server_metrics.is_none());

    // Explicitly authored scrape urls are still honored.
    run.cfg.server_metrics = Some(aiperf_core::config::model::telemetry::ServerMetricsConfig {
        urls: vec!["metrics.test:8001".to_owned()],
        ..Default::default()
    });
    let sidecars = sidecars_for_run(&run).expect("explicit scrape urls lower a sidecar");
    let server: Value = serde_json::from_str(
        sidecars
            .server_metrics
            .as_deref()
            .expect("server sidecar")
            .get(),
    )
    .expect("server sidecar JSON");
    assert_eq!(
        server["urls"],
        serde_json::json!(["http://metrics.test:8001/metrics"])
    );

    run.cfg.transport = Some(aiperf_core::config::model::transport::Transport::Http);
    // Dialing dialects keep the scrape-target requirement when discovery is
    // disabled: nothing else can supply an endpoint.
    run.cfg.endpoint.as_mut().expect("endpoint").endpoint_type =
        aiperf_core::config::model::endpoint::EndpointType("chat".to_owned());
    run.cfg.server_metrics = Some(aiperf_core::config::model::telemetry::ServerMetricsConfig {
        discovery: aiperf_core::config::model::telemetry::ServerMetricsDiscovery {
            mode: "disabled".to_owned(),
            ..Default::default()
        },
        ..Default::default()
    });
    let error = sidecars_for_run(&run)
        .map_err(|error| format!("{error:#}"))
        .expect_err("chat endpoint without urls fails closed");
    assert!(error.contains("requires cfg.endpoint.urls"), "{error}");

    // In-cluster pod discovery may supply the scrape targets, so the same
    // dialing run lowers a sidecar with no authored URL.
    run.cfg.server_metrics = Some(Default::default());
    let sidecars = sidecars_for_run(&run).expect("discovery may supply scrape targets");
    let server: Value = serde_json::from_str(
        sidecars
            .server_metrics
            .as_deref()
            .expect("server sidecar")
            .get(),
    )
    .expect("server sidecar JSON");
    assert_eq!(server["urls"], serde_json::json!([]));
    assert_eq!(
        server["discovery"],
        serde_json::json!({
            "mode": "auto",
            "namespace": serde_json::Value::Null,
            "label_selector": serde_json::Value::Null,
        })
    );
}

#[test]
fn typed_telemetry_policy_rejects_unsupported_collector_and_formats() {
    let mut run = run(
        synthetic_ds(),
        serde_json::json!({"type": "http"}),
        rt(1, 1),
    );
    run.cfg.gpu_telemetry = Some(aiperf_core::config::model::telemetry::GpuTelemetryConfig {
        collector: "not-a-collector".to_owned(),
        ..Default::default()
    });
    let error = sidecars_for_run(&run).expect_err("unknown collector must fail closed");
    assert!(error.to_string().contains("collector"), "{error}");

    run.cfg.gpu_telemetry = None;
    run.cfg.server_metrics = Some(aiperf_core::config::model::telemetry::ServerMetricsConfig {
        formats: vec!["yaml".to_owned()],
        ..Default::default()
    });
    let error = sidecars_for_run(&run).expect_err("unknown format must fail closed");
    assert!(error.to_string().contains("formats"), "{error}");
}

#[test]
fn endpoint_tls_material_paths_lower_into_the_server_metrics_sidecar() {
    let mut run = run(
        synthetic_ds(),
        serde_json::json!({"type": "http"}),
        rt(1, 1),
    );
    let endpoint = run.cfg.endpoint.as_mut().expect("endpoint");
    endpoint.ssl_ca_bundle_path = Some("/tls/ca.pem".to_owned());
    endpoint.ssl_client_cert_path = Some("/tls/cert.pem".to_owned());
    endpoint.ssl_client_key_path = Some("/tls/key.pem".to_owned());
    run.cfg.server_metrics = Some(aiperf_core::config::model::telemetry::ServerMetricsConfig {
        urls: vec!["metrics.test:8001".to_owned()],
        ..Default::default()
    });

    let sidecars = sidecars_for_run(&run).expect("lower server metrics sidecar");
    let server: Value = serde_json::from_str(
        sidecars
            .server_metrics
            .as_deref()
            .expect("server sidecar")
            .get(),
    )
    .expect("server sidecar JSON");
    // Both the endpoint-derived and the explicitly authored scrape URLs
    // are collected; only the endpoint-derived URL carries the endpoint's
    // authored TLS policy so the cross-origin target never sees the
    // benchmark endpoint's client identity.
    assert_eq!(
        server["urls"],
        serde_json::json!([
            "http://127.0.0.1:8000/metrics",
            "http://metrics.test:8001/metrics",
        ])
    );
    assert_eq!(
        server["tls"],
        serde_json::json!({
            "ssl_ca_bundle_path": "/tls/ca.pem",
            "ssl_client_cert_path": "/tls/cert.pem",
            "ssl_client_key_path": "/tls/key.pem",
        })
    );
    assert_eq!(
        server["tls_urls"],
        serde_json::json!(["http://127.0.0.1:8000/metrics"])
    );
}

#[test]
fn server_metrics_sidecar_carries_no_tls_block_without_authored_material() {
    let mut run = run(
        synthetic_ds(),
        serde_json::json!({"type": "http"}),
        rt(1, 1),
    );
    run.cfg.server_metrics = Some(Default::default());

    let sidecars = sidecars_for_run(&run).expect("lower server metrics sidecar");
    let server: Value = serde_json::from_str(
        sidecars
            .server_metrics
            .as_deref()
            .expect("server sidecar")
            .get(),
    )
    .expect("server sidecar JSON");
    assert_eq!(server["tls"], Value::Null);
    assert_eq!(server["tls_urls"], serde_json::json!([]));
}

#[test]
fn collection_intervals_follow_python_environment_settings() {
    let defaults = SidecarCollectionSettings::from_raw(None, None, None, None, None, None, None)
        .expect("defaults");
    assert_eq!(defaults.gpu_ns, 333_000_000);
    assert_eq!(defaults.server_metrics_ns, 333_000_000);
    assert_eq!(defaults.server_metrics_max_series, 20_000);
    assert_eq!(defaults.server_metrics_storage_max_bytes, 17_179_869_184);
    assert_eq!(defaults.server_metrics_storage_flush_bytes, 8_388_608);
    assert_eq!(defaults.server_metrics_flush_period_ns, 2_000_000_000);
    assert_eq!(defaults.server_metrics_warmup_boundary_timeout_ns, 0);

    let tuned = SidecarCollectionSettings::from_raw(
        Some("0.01"),
        Some(" 0.001 "),
        Some(" 5000 "),
        Some("1048576"),
        Some("4096"),
        Some("0"),
        Some("1.5"),
    )
    .expect("inclusive lower bounds");
    assert_eq!(tuned.gpu_ns, 10_000_000);
    assert_eq!(tuned.server_metrics_ns, 1_000_000);
    assert_eq!(tuned.server_metrics_max_series, 5_000);
    assert_eq!(tuned.server_metrics_storage_max_bytes, 1_048_576);
    assert_eq!(tuned.server_metrics_storage_flush_bytes, 4_096);
    assert_eq!(tuned.server_metrics_flush_period_ns, 0);
    assert_eq!(
        tuned.server_metrics_warmup_boundary_timeout_ns,
        1_500_000_000
    );
    SidecarCollectionSettings::from_raw(
        Some("300"),
        Some("300"),
        Some("1"),
        Some("17179869184"),
        Some("8388608"),
        None,
        None,
    )
    .expect("inclusive upper storage bounds");
    SidecarCollectionSettings::from_raw(
        Some("300"),
        Some("300"),
        Some("1"),
        None,
        None,
        Some("30"),
        Some("3600"),
    )
    .expect("inclusive upper timing bounds");

    for invalid in ["0.005", "abc", "nan"] {
        let error =
            SidecarCollectionSettings::from_raw(Some(invalid), None, None, None, None, None, None)
                .expect_err("invalid GPU interval must fail closed");
        assert!(
            error.to_string().contains("AIPERF_GPU_COLLECTION_INTERVAL"),
            "{invalid:?}: {error}"
        );
    }
    let error =
        SidecarCollectionSettings::from_raw(None, Some("0.0005"), None, None, None, None, None)
            .expect_err("invalid server-metrics interval must fail closed");
    assert!(
        error
            .to_string()
            .contains("AIPERF_SERVER_METRICS_COLLECTION_INTERVAL"),
        "{error}"
    );
    for invalid in ["0", "abc", "-1", "1.5"] {
        let error =
            SidecarCollectionSettings::from_raw(None, None, Some(invalid), None, None, None, None)
                .expect_err("invalid series budget must fail closed");
        assert!(
            error
                .to_string()
                .contains("AIPERF_SERVER_METRICS_MAX_SERIES"),
            "{invalid:?}: {error}"
        );
    }
    for (name, raw) in [
        ("AIPERF_SERVER_METRICS_STORAGE_MAX_BYTES", "1048575"),
        ("AIPERF_SERVER_METRICS_STORAGE_FLUSH_BYTES", "4095"),
    ] {
        let (max_bytes, flush_bytes) = if name.ends_with("MAX_BYTES") {
            (Some(raw), None)
        } else {
            (None, Some(raw))
        };
        let error = SidecarCollectionSettings::from_raw(
            None,
            None,
            None,
            max_bytes,
            flush_bytes,
            None,
            None,
        )
        .expect_err("below-minimum storage budget must fail closed");
        assert!(error.to_string().contains(name), "{name}: {error}");
    }
    for (index, variable, invalid) in [
        (5, "AIPERF_SERVER_METRICS_COLLECTION_FLUSH_PERIOD", "30.1"),
        (6, "AIPERF_SERVER_METRICS_WARMUP_BOUNDARY_TIMEOUT", "3600.1"),
        (5, "AIPERF_SERVER_METRICS_COLLECTION_FLUSH_PERIOD", "-0.1"),
        (6, "AIPERF_SERVER_METRICS_WARMUP_BOUNDARY_TIMEOUT", "-0.1"),
    ] {
        let mut values = [None, None, None, None, None, None, None];
        values[index] = Some(invalid);
        let [
            gpu,
            server,
            max_series,
            storage_max,
            storage_flush,
            flush,
            timeout,
        ] = values;
        let error = SidecarCollectionSettings::from_raw(
            gpu,
            server,
            max_series,
            storage_max,
            storage_flush,
            flush,
            timeout,
        )
        .expect_err("out-of-range barrier setting must fail closed");
        assert!(error.to_string().contains(variable), "{error}");
    }
}

#[test]
fn lowered_sidecars_carry_the_resolved_collection_intervals() {
    let mut run = run(
        synthetic_ds(),
        serde_json::json!({"type": "http"}),
        rt(1, 1),
    );
    run.cfg.gpu_telemetry = Some(aiperf_core::config::model::telemetry::GpuTelemetryConfig {
        enabled: true,
        ..Default::default()
    });
    run.cfg.server_metrics = Some(aiperf_core::config::model::telemetry::ServerMetricsConfig {
        enabled: true,
        urls: vec!["metrics.test:8001".to_owned()],
        ..Default::default()
    });
    let sidecars = sidecars_for_run_with_settings(
        &run,
        SidecarCollectionSettings {
            gpu_ns: 50_000_000,
            server_metrics_ns: 2_000_000_000,
            server_metrics_max_series: 4_096,
            server_metrics_storage_max_bytes: 1_048_576,
            server_metrics_storage_flush_bytes: 4_096,
            server_metrics_flush_period_ns: 1_250_000_000,
            server_metrics_warmup_boundary_timeout_ns: 9_000_000_000,
        },
    )
    .expect("lower telemetry");
    let gpu: Value = serde_json::from_str(sidecars.gpu_telemetry.as_deref().expect("gpu").get())
        .expect("gpu JSON");
    let server: Value =
        serde_json::from_str(sidecars.server_metrics.as_deref().expect("server").get())
            .expect("server JSON");
    assert_eq!(gpu["collection_interval_ns"], 50_000_000);
    assert_eq!(server["collection_interval_ns"], 2_000_000_000_i64);
    assert_eq!(server["max_series"], 4_096);
    assert_eq!(server["storage_max_bytes"], 1_048_576);
    assert_eq!(server["storage_flush_bytes"], 4_096);
    assert_eq!(server["collection_flush_period_ns"], 1_250_000_000_i64);
    assert_eq!(server["warmup_boundary_timeout_ns"], 9_000_000_000_i64);
}

#[test]
fn sidecar_resource_presence_comes_from_enabled_typed_policy() {
    let mut run = run(
        synthetic_ds(),
        serde_json::json!({"type": "http"}),
        rt(1, 1),
    );
    assert!(!has_enabled_telemetry_sidecar_policy(&run));

    run.cfg.gpu_telemetry = Some(aiperf_core::config::model::telemetry::GpuTelemetryConfig {
        enabled: false,
        ..Default::default()
    });
    assert!(!has_enabled_telemetry_sidecar_policy(&run));

    run.cfg.network_latency = Some(
        aiperf_core::config::model::telemetry::NetworkLatencyConfig {
            enabled: true,
            ..Default::default()
        },
    );
    assert!(has_enabled_telemetry_sidecar_policy(&run));
}

/// Every field the authored `otel` block serializes must have a counterpart
/// on the strict export policy `export_for_run` decodes it into.
///
/// The two types are owned by different crates —
/// `aiperf_core::config::model::export::OtelExport` is what the CLI/YAML front end
/// writes into `cfg.export`, and `aiperf_core::model::report::export_config::OtelExportConfig`
/// is the `deny_unknown_fields` policy `export_for_run` reads it back as — so
/// nothing but a test binds them. A field added to the authoring type alone
/// would make the strict decode reject **every** run that configures OTLP at
/// all, from `Coordinator::validate_run_static` onward.
///
/// The struct literal below is deliberate: a field added to the authoring type
/// breaks this test at compile time, before it can break a run.
#[test]
fn the_authored_otel_export_block_decodes_into_the_strict_export_policy() {
    let authored = aiperf_core::config::model::export::OtelExport {
        enabled: true,
        endpoint: "http://127.0.0.1:4318/v1/metrics".to_owned(),
        provider: Some("nvidia".to_owned()),
        stream_metrics_enabled: true,
        stream_timing_enabled: false,
        resource_attributes: std::collections::BTreeMap::from([(
            "deployment.environment".to_owned(),
            "test".to_owned(),
        )]),
        buffer_capacity: Some(64),
        max_batch_records: Some(2),
        flush_interval_seconds: Some(1.0),
    };
    let wire = serde_json::to_value(&authored).expect("serialize authored otel block");
    let policy: aiperf_core::model::report::export_config::OtelExportConfig =
        serde_json::from_value(wire).unwrap_or_else(|error| {
            panic!(
                "the strict export policy must accept the whole authored otel block; \
                 a field exists on one side only: {error}"
            )
        });
    assert!(policy.enabled);
    assert_eq!(
        policy.endpoint.as_deref(),
        Some("http://127.0.0.1:4318/v1/metrics")
    );
    assert_eq!(policy.max_batch_records, Some(2));
}

#[test]
fn telemetry_sidecar_paths_follow_the_export_stem() {
    let mut run = run(
        synthetic_ds(),
        serde_json::json!({"type": "http"}),
        rt(1, 1),
    );
    run.cfg.artifacts = Some(aiperf_core::config::model::artifacts::Artifacts {
        export_stem: Some("bench".to_owned()),
        ..Default::default()
    });
    run.cfg.gpu_telemetry = Some(aiperf_core::config::model::telemetry::GpuTelemetryConfig {
        urls: vec!["dcgm.test:9400".to_owned()],
        ..Default::default()
    });
    run.cfg.server_metrics = Some(aiperf_core::config::model::telemetry::ServerMetricsConfig {
        formats: vec!["jsonl".to_owned()],
        urls: vec!["metrics.test:8001".to_owned()],
        ..Default::default()
    });
    run.cfg.network_latency = Some(
        aiperf_core::config::model::telemetry::NetworkLatencyConfig {
            enabled: true,
            ..Default::default()
        },
    );

    let sidecars = sidecars_for_run(&run).expect("lower canonical policies");
    let gpu: Value = serde_json::from_str(
        sidecars
            .gpu_telemetry
            .as_deref()
            .expect("gpu sidecar")
            .get(),
    )
    .expect("gpu sidecar JSON");
    assert_eq!(gpu["records_path"], "bench_gpu_telemetry.jsonl");
    let server: Value = serde_json::from_str(
        sidecars
            .server_metrics
            .as_deref()
            .expect("server sidecar")
            .get(),
    )
    .expect("server sidecar JSON");
    assert_eq!(server["jsonl_path"], "bench_server_metrics.jsonl");
    let network: Value = serde_json::from_str(
        sidecars
            .network_latency
            .as_deref()
            .expect("network-latency sidecar")
            .get(),
    )
    .expect("network-latency sidecar JSON");
    assert_eq!(
        network["probe"]["records_path"],
        "bench_network_latency.jsonl"
    );
}

#[test]
fn typed_runtime_rejects_unknown_dispatch() {
    let mut runtime = rt(1, 1);
    runtime["dispatch"] = serde_json::json!("bogus");
    let result = serde_json::from_value::<BenchmarkRun>(serde_json::json!({
        "benchmark_id": "run-1", "artifact_dir": "/tmp/not-created",
        "cfg": base_cfg(synthetic_ds(), serde_json::json!({"type": "http"}), runtime),
    }));
    assert!(
        result.is_err(),
        "unknown runtime.dispatch must fail typed wire decode"
    );
}

#[test]
fn typed_runtime_rejects_worker_routing_as_an_unknown_field() {
    // `worker_routing` is not a runtime field: least-loaded sticky routing
    // is the sole centralized worker-assignment policy, so there is nothing
    // to select. Strict serde must reject it like any other unrecognized
    // field.
    let mut runtime = rt(1, 1);
    runtime["worker_routing"] = serde_json::json!("least-loaded");
    let result = serde_json::from_value::<BenchmarkRun>(serde_json::json!({
        "benchmark_id": "run-1", "artifact_dir": "/tmp/not-created",
        "cfg": base_cfg(synthetic_ds(), serde_json::json!({"type": "http"}), runtime),
    }));
    assert!(
        result.is_err(),
        "runtime.worker_routing must fail typed wire decode as an unknown field"
    );
}

#[test]
fn typed_runtime_preserves_dispatch() {
    for (wire_value, expected) in [
        ("independent", DispatchMode::Independent),
        ("centralized", DispatchMode::Centralized),
    ] {
        let mut runtime = rt(1, 1);
        runtime["dispatch"] = serde_json::json!(wire_value);
        assert_eq!(
            dispatch_for_run(&run(
                synthetic_ds(),
                serde_json::json!({"type": "http"}),
                runtime
            )),
            expected
        );
    }
}

/// A run whose authored export block enables OTLP with the given queue budget.
fn otlp_run(workers: u32, buffer_capacity: Option<usize>) -> BenchmarkRun {
    let mut run = run(
        synthetic_ds(),
        serde_json::json!({"type": "http"}),
        rt(workers, 1),
    );
    let otel = aiperf_core::config::model::export::OtelExport {
        enabled: true,
        endpoint: "http://127.0.0.1:4318/v1/metrics".to_owned(),
        provider: None,
        stream_metrics_enabled: true,
        stream_timing_enabled: true,
        resource_attributes: std::collections::BTreeMap::new(),
        buffer_capacity,
        max_batch_records: None,
        flush_interval_seconds: None,
    };
    run.cfg.export = Some(
        serde_json::from_value(serde_json::json!({
            "visibility": {"dev_mode": false, "show_internal_metrics": false, "show_experimental_metrics": false},
            "genai_perf": {"enabled": false, "json": false, "csv": false},
            "console_txt": {"enabled": false, "width": 80, "title": "test", "metrics": {},
                "model_names": [], "usage_diff_threshold_pct": 1.0,
                "osl_mismatch_threshold_pct": 1.0, "osl_mismatch_max_tokens": 1.0},
            "otel": otel,
        }))
        .expect("export policy with OTLP"),
    );
    run
}

/// The lowered live-streaming sidecar's queue budget for `run`.
fn lowered_otel_buffer_capacity(run: &BenchmarkRun) -> u64 {
    let sidecars = sidecars_for_run(run).expect("lower canonical policies");
    let live: Value = serde_json::from_str(
        sidecars
            .live_streaming
            .as_deref()
            .expect("live-streaming sidecar")
            .get(),
    )
    .expect("live-streaming sidecar JSON");
    live["buffer_capacity"]
        .as_u64()
        .expect("lowered buffer_capacity is an integer")
}

/// The oracle's `AIPERF_OTEL_MAX_BUFFERED_RECORDS` defaults to 10000 events;
/// native lowers 250, which sheds live telemetry on any realistic request rate.
#[test]
fn otlp_default_buffer_capacity_is_at_least_the_oracle_default() {
    let capacity = lowered_otel_buffer_capacity(&otlp_run(1, None));
    assert!(
        capacity >= 10_000,
        "an unauthored OTLP queue budget must not be below the oracle's 10000, got {capacity}"
    );
}

/// The native service refuses a budget smaller than its producer-lane count
/// (`workers + 1`), so the default budget must scale past the worker count
/// instead of failing a healthy run that merely uses many workers.
#[test]
fn otlp_default_buffer_capacity_covers_every_worker_lane_of_a_wide_run() {
    let workers = 300u32;
    let capacity = lowered_otel_buffer_capacity(&otlp_run(workers, None));
    assert!(
        capacity > u64::from(workers),
        "default OTLP queue budget {capacity} cannot allocate one lane for each of {workers} \
         workers plus the phase lane, so live OTLP would refuse the run at startup"
    );
}

/// `AIPERF_OTEL_MAX_BUFFERED_RECORDS` supplies the budget when none is
/// authored, and an authored value wins without the variable being read.
#[test]
fn otlp_buffer_capacity_honors_the_oracle_environment_variable() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::otlp_buffer_capacity_honors_the_oracle_environment_variable"
        ),
        &[("AIPERF_OTEL_MAX_BUFFERED_RECORDS", Some("7"))],
    ) {
        return;
    }
    assert_eq!(
        lowered_otel_buffer_capacity(&otlp_run(1, None)),
        7,
        "AIPERF_OTEL_MAX_BUFFERED_RECORDS must set the unauthored queue budget"
    );
    assert_eq!(
        lowered_otel_buffer_capacity(&otlp_run(1, Some(64))),
        64,
        "an authored budget must win over the environment"
    );
}

/// The oracle exposes the probe floor, connect timeout and final top-up budget
/// as `AIPERF_NETWORK_LATENCY_{MIN_SAMPLES,CONNECT_TIMEOUT,COMPLETE_TOPUP_TIMEOUT}`.
/// Native hard-codes 5, 5 s and 3 s (the oracle defaults). Either behavior is an
/// explicit contract: honor the variable, or refuse it by name so a user is
/// never silently ignored. Silently ignoring it is the one disallowed outcome.
#[test]
fn network_latency_probe_knobs_are_honored_or_refused_by_name() {
    const KNOBS: [(&str, &str); 3] = [
        ("AIPERF_NETWORK_LATENCY_MIN_SAMPLES", "7"),
        ("AIPERF_NETWORK_LATENCY_CONNECT_TIMEOUT", "2"),
        ("AIPERF_NETWORK_LATENCY_COMPLETE_TOPUP_TIMEOUT", "1.5"),
    ];
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::network_latency_probe_knobs_are_honored_or_refused_by_name"
        ),
        &KNOBS.map(|(name, value)| (name, Some(value))),
    ) {
        return;
    }
    let mut run = run(
        synthetic_ds(),
        serde_json::json!({"type": "http"}),
        rt(1, 1),
    );
    run.cfg.network_latency = Some(
        aiperf_core::config::model::telemetry::NetworkLatencyConfig {
            enabled: true,
            ..Default::default()
        },
    );
    let sidecars = match sidecars_for_run(&run) {
        Ok(sidecars) => sidecars,
        Err(error) => {
            let message = format!("{error:#}");
            assert!(
                KNOBS.iter().any(|(name, _)| message.contains(name)),
                "a refusal must name the AIPERF_NETWORK_LATENCY_* variable it rejects: {message}"
            );
            return;
        }
    };
    let network: Value = serde_json::from_str(
        sidecars
            .network_latency
            .as_deref()
            .expect("network-latency sidecar")
            .get(),
    )
    .expect("network-latency sidecar JSON");
    let probe = &network["probe"];
    assert_eq!(
        probe["min_successful_samples"], 7,
        "AIPERF_NETWORK_LATENCY_MIN_SAMPLES was silently ignored: {probe}"
    );
    assert_eq!(
        probe["connect_timeout_ns"], 2_000_000_000_i64,
        "AIPERF_NETWORK_LATENCY_CONNECT_TIMEOUT was silently ignored: {probe}"
    );
    assert_eq!(
        probe["complete_topup_timeout_ns"], 1_500_000_000_i64,
        "AIPERF_NETWORK_LATENCY_COMPLETE_TOPUP_TIMEOUT was silently ignored: {probe}"
    );
}
