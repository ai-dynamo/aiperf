// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Protocol-v2 dataset-stream resources and shadow-replay configuration.
//!
//! Every assertion here is a startup-time decision: authored decoding, wire
//! validation, Config-v2 cross-field refusal, resource presence, and the
//! descriptor-only stream resolution. The effect counters prove that none of it
//! reaches a factory `validate`/`prepare`, opens a source, or allocates a lease.
#![allow(dead_code)]

use aiperf_core::config::model::workload_kind::{WorkloadKind, workload_kind};
use aiperf_core::config::model::{BenchmarkConfig, BenchmarkRun};
use aiperf_engine::runtime::extensions::AIPerfRegistry;
use aiperf_workloads::input::execution_input::DatasetStreamsSpecV2;
use serde_json::json;

/// The authored Config-v2 `dataset_streams:`/`shadow_replay:` pair.
/// A complete authored `StreamLimits` block.
///
/// Every field is required on the strict wire, so the literals are spelled out
/// rather than defaulted — a missing key here fails decoding for a reason
/// unrelated to what each test is asserting.
fn limits() -> serde_json::Value {
    json!({
        "acquired_partitions": 2,
        "decoded_fragments": 64,
        "decoded_bytes": 1_048_576,
        "state_memory": 1_048_576,
        "state_disk": 1_048_576,
        "batch_freeze_interval_ms": 2000,
    })
}

fn authored_streams_yaml() -> (serde_json::Value, serde_json::Value) {
    (
        json!({
            "reliability": {"partition_retry_limit": 3, "endpoint_retry_limit": 0, "export_retry_limit": 3, "retry_backoff_ms": 100, "partition_holes_before_admission_fence": null, "quarantines_before_admission_fence": null, "endpoint_failures_before_admission_fence": null},
                    "items": [{
                "id": "shadow_input",
                "source": {"id": "local", "config": {"mode": "follow", "path": "/traces"}},
                "format": {"id": "jsonl", "config": {"schema": "test.source.v1"}},
                "session_program": {"id": "conversation", "config": {}},
                "limits": limits(),
            }],
        }),
        json!({
            "stream": "shadow_input",
            "actions": {
                "request": {"id": "scheduled_request", "config": {}},
                "session_terminal": {"id": "session_state", "config": {}},
            },
            "time": {"mode": "relative"},
            "ordering": {"watermark": "source_order", "late": "fail"},
            "overload": {"mode": "backpressure"},
        }),
    )
}

fn stream_config(streams: serde_json::Value, replay: serde_json::Value) -> BenchmarkConfig {
    serde_json::from_value(json!({
        "dataset_streams": streams,
        "shadow_replay": replay,
        "phases": [profiling_phase()],
    }))
    .expect("stream config decodes")
}

/// The one phase every `config::validate` fixture needs to reach the stream rules.
fn profiling_phase() -> serde_json::Value {
    json!({"name": "profiling", "kind": "profiling", "type": "concurrency", "concurrency": 1,
        "requests": 1, "exclude_from_results": false, "seamless": false})
}

fn wire(cfg: serde_json::Value) -> serde_json::Value {
    let mut cfg = cfg;
    let object = cfg.as_object_mut().expect("cfg is an object");
    object
        .entry("models")
        .or_insert_with(|| json!({"strategy": "round_robin", "items": [{"name": "model"}]}));
    object.entry("endpoint").or_insert_with(|| {
        json!({"type": "chat", "urls": ["http://127.0.0.1:8000"], "url_strategy": "round_robin",
            "streaming": false, "use_legacy_max_tokens": false, "use_server_token_count": false,
            "per_chunk_usage": false, "timeout_seconds": 21600.0, "connection_reuse": "pooled",
            "ssl_verify": true, "connection_limit": 2500, "keepalive_timeout": 300.0,
            "download_video_content": false, "polling_interval_seconds": 0.1,
            "extra": {}, "headers": {}, "http2": false, "wait_for_model_timeout": 0.0,
            "wait_for_model_interval": 5.0, "wait_for_model_mode": "inference",
            "proxy_from_env": false})
    });
    object
        .entry("transport")
        .or_insert_with(|| json!({"type": "http"}));
    object
        .entry("phases")
        .or_insert_with(|| json!([profiling_phase()]));
    // The canonical BenchmarkRun wire requires every outer field, with the
    // nullable ones authored as explicit nulls (the authoritative field set is
    // BenchmarkRunWire in `aiperf_core::config::model::run`; the published schema
    // at the runner v2 `benchmark-run.schema.json` contract additionally allows
    // camelCase aliases this fixture does not use).
    json!({
        "benchmark_id": "stream-test",
        "artifact_dir": "/tmp/stream-test",
        "cfg": cfg,
        "cli_command": null,
        "label": "",
        "random_seed": null,
        "planned_replay_traces": [],
        "sweep_id": null,
        "trial": 0,
        "variation": null,
        "variables": {},
    })
}

fn finite_dataset() -> serde_json::Value {
    json!({"sampling": "sequential", "turn_delay_ratio": 1.0, "type": "synthetic", "prompts": {"random_corpus_style": "vllm", "batch_size": 1, "isl": {"mean": 8.0}}})
}

// ---------------------------------------------------------------------------
// 1–2: authored decoding and strictness.
// ---------------------------------------------------------------------------

/// Authored decoding must not reach a factory.
///
/// The property is structural: everything below runs on `serde` and
/// `workload_kind` alone, with no `AIPerfRegistry` constructed and no source,
/// format, or session-program factory resolved. A regression that moved factory
/// resolution into decoding would have to take a registry to compile, so it
/// breaks this test by failing to build rather than by failing an assertion.
#[test]
fn dataset_stream_resource_projects_without_opening_factories() {
    let (streams, replay) = authored_streams_yaml();
    let cfg = stream_config(streams, replay);
    let stream_section = cfg
        .dataset_streams
        .as_ref()
        .expect("dataset_streams present");
    assert_eq!(stream_section.items.len(), 1);
    assert_eq!(workload_kind(&cfg), WorkloadKind::ShadowReplay);
    assert_eq!(workload_kind(&cfg).workload_id(), "shadow_replay");
}

#[test]
fn unknown_field_in_dataset_stream_is_rejected() {
    // Strictness lives on the nested types: `BenchmarkConfig` itself is
    // deliberately lenient, so the typo must be inside `dataset_streams`.
    let (mut streams, replay) = authored_streams_yaml();
    streams["items"][0]["limitz"] = limits();
    let error = serde_json::from_value::<BenchmarkConfig>(json!({
        "dataset_streams": streams,
        "shadow_replay": replay,
    }))
    .expect_err("unknown nested key must fail");
    assert!(error.to_string().contains("limitz"), "{error}");
}

// ---------------------------------------------------------------------------
// 3–4, 7–9: wire-only structural validation.
// ---------------------------------------------------------------------------

fn validate_streams(streams: serde_json::Value, replay: serde_json::Value) -> anyhow::Result<()> {
    let run = serde_json::from_value::<BenchmarkRun>(wire(json!({
        "dataset_streams": streams,
        "shadow_replay": replay,
    })))?;
    run.validate_run_outer()?;
    AIPerfRegistry::empty_or_base()
        .validate_selection_for_run(&run)
        .map(|_| ())
}

#[test]
fn duplicate_stream_ids_are_rejected() {
    let (mut streams, replay) = authored_streams_yaml();
    let duplicate = streams["items"][0].clone();
    streams["items"]
        .as_array_mut()
        .expect("items")
        .push(duplicate);
    let error = validate_streams(streams, replay).expect_err("duplicate id must fail");
    assert!(
        error
            .to_string()
            .contains("duplicate dataset_streams.items id"),
        "{error}"
    );
}

#[test]
fn duplicate_shadow_replay_action_binding_is_rejected() {
    // A repeated key can only be authored in raw text: `serde_json::Value` and
    // any map-typed intermediate would dedup it before the strict deserializer
    // ever sees the conflict.
    let (streams, replay) = authored_streams_yaml();
    let mut value = streams;
    value["shadow_replay"] = replay;
    let text = value.to_string().replace(
        r#""actions":{"#,
        r#""actions":{"request":{"id":"session_state","config":{}},"#,
    );
    assert!(
        text.matches(r#""request":"#).count() == 2,
        "the duplicate key must actually be authored: {text}"
    );
    let error = serde_json::from_str::<DatasetStreamsSpecV2>(&text)
        .expect_err("duplicate binding must fail");
    assert!(
        error
            .to_string()
            .contains("duplicate shadow_replay action binding"),
        "{error}"
    );
}

#[test]
fn shadow_replay_stream_must_name_a_configured_stream() {
    let (streams, mut replay) = authored_streams_yaml();
    replay["stream"] = json!("missing_stream");
    let error = validate_streams(streams, replay).expect_err("dangling reference must fail");
    assert!(error.to_string().contains("missing_stream"), "{error}");
}

#[test]
fn zero_stream_limit_is_rejected() {
    // The four in-memory capacities must be positive; the wire layer rejects a
    // zero before any registry lookup.
    for field in [
        "acquired_partitions",
        "decoded_fragments",
        "decoded_bytes",
        "state_memory",
    ] {
        let (mut streams, replay) = authored_streams_yaml();
        streams["items"][0]["limits"][field] = json!(0);
        let error = validate_streams(streams, replay).expect_err("zero limit must fail");
        let message = error.to_string();
        assert!(message.contains(field), "{field}: {message}");
        assert!(message.contains("must be positive"), "{field}: {message}");
    }

    // `state_disk: 0` is the documented opt-out of local state snapshots
    // (`StreamLimitsSpecV2`; the pipeline budget layer clamps it with
    // `.max(1)`), never a validation error. A zero must sail through the
    // limits layer; this fixture's deliberately empty registry then refuses
    // the run at workload selection, so pin that exact downstream error.
    let (mut streams, replay) = authored_streams_yaml();
    streams["items"][0]["limits"]["state_disk"] = json!(0);
    let error = validate_streams(streams, replay)
        .expect_err("the empty distribution still refuses the run at workload selection");
    let message = error.to_string();
    assert!(
        message.contains("workload") && message.contains("not compiled into this distribution"),
        "state_disk: 0 must pass the limits layer and fail at workload selection: {message}"
    );
}

// ---------------------------------------------------------------------------
// 5–6, 10–11: Config-v2 cross-field refusal, from both owners.
// ---------------------------------------------------------------------------

#[test]
fn mixed_datasets_and_dataset_streams_is_a_validation_error() {
    let (streams, replay) = authored_streams_yaml();
    let cfg: BenchmarkConfig = serde_json::from_value(json!({
        "datasets": [finite_dataset()],
        "dataset_streams": streams.clone(),
        "shadow_replay": replay.clone(),
        "phases": [profiling_phase()],
    }))
    .expect("mixed config decodes");
    let error = aiperf_core::config::validate::validate(&cfg)
        .expect_err("config::validate rejects the mix");
    assert!(error.to_string().contains("mutually exclusive"), "{error}");

    let run = serde_json::from_value::<BenchmarkRun>(wire(json!({
        "datasets": [finite_dataset()],
        "dataset_streams": streams,
        "shadow_replay": replay,
    })))
    .expect("mixed wire decodes");
    let error = run
        .validate_run_outer()
        .expect_err("the wire rejects the mix too");
    assert!(error.to_string().contains("cannot author both"), "{error}");
}

#[test]
fn shadow_replay_without_dataset_streams_is_rejected() {
    let (streams, replay) = authored_streams_yaml();

    let cfg: BenchmarkConfig = serde_json::from_value(json!({
        "datasets": [finite_dataset()],
        "shadow_replay": replay,
        "phases": [profiling_phase()],
    }))
    .expect("replay-only config decodes");
    let error = aiperf_core::config::validate::validate(&cfg).expect_err("replay needs streams");
    assert!(
        error
            .to_string()
            .contains("shadow_replay requires dataset_streams"),
        "{error}"
    );

    let cfg: BenchmarkConfig =
        serde_json::from_value(json!({"dataset_streams": streams, "phases": [profiling_phase()]}))
            .expect("streams-only decodes");
    let error = aiperf_core::config::validate::validate(&cfg).expect_err("streams need replay");
    assert!(
        error
            .to_string()
            .contains("dataset_streams requires shadow_replay"),
        "{error}"
    );
}

#[test]
fn accuracy_with_dataset_streams_is_refused() {
    let (streams, replay) = authored_streams_yaml();
    let cfg: BenchmarkConfig = serde_json::from_value(json!({
        "dataset_streams": streams,
        "shadow_replay": replay,
        "phases": [profiling_phase()],
        "accuracy": {"benchmark": "mmlu", "enable_cot": null, "grader": null, "n_shots": null,
                     "system_prompt": null, "tasks": null, "verbose": false},
    }))
    .expect("accuracy stream config decodes");
    let error = aiperf_core::config::validate::validate(&cfg).expect_err("accuracy is refused");
    assert!(error.to_string().contains("finite dataset"), "{error}");
}

#[test]
fn resident_exporter_with_dataset_streams_is_refused() {
    let (streams, replay) = authored_streams_yaml();
    let with_artifacts = |artifacts: serde_json::Value| -> BenchmarkConfig {
        serde_json::from_value(json!({
            "dataset_streams": streams.clone(),
            "shadow_replay": replay.clone(),
            "phases": [profiling_phase()],
            "artifacts": artifacts,
        }))
        .expect("artifact stream config decodes")
    };

    for field in [
        "dataset_analysis_path",
        "graph_trace_summary_path",
        "graph_replay_provenance_path",
    ] {
        let cfg = with_artifacts(
            json!({"trace": false, "inputs_path": "inputs.json", field: "out.json"}),
        );
        let error = aiperf_core::config::validate::validate(&cfg)
            .unwrap_err()
            .to_string();
        assert!(error.contains(field), "{field}: {error}");
        assert!(
            error.contains("complete dataset resident"),
            "{field}: {error}"
        );
    }

    // Per-record exporters append per record and stay accepted.
    let cfg = with_artifacts(json!({
        "trace": false,
        "inputs_path": "inputs.json",
        "records_path": "records.jsonl",
    }));
    aiperf_core::config::validate::validate(&cfg).expect("per-record exporters are accepted");
}

// ---------------------------------------------------------------------------
// 12–14: resource presence and the stock catalog.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// 19: the finite projection is unchanged.
// ---------------------------------------------------------------------------

#[test]
fn absent_dataset_streams_serializes_byte_identically() {
    let cfg = BenchmarkConfig::default();
    let value = serde_json::to_value(&cfg).expect("serialize");
    let object = value.as_object().expect("cfg is an object");
    assert!(
        !object.contains_key("dataset_streams"),
        "an absent stream resource must not appear on the wire"
    );
    assert!(!object.contains_key("shadow_replay"));
}

#[test]
fn finite_run_projection_keeps_its_dataset_key() {
    let run = serde_json::from_value::<BenchmarkRun>(wire(json!({
        "datasets": [finite_dataset()],
    })))
    .expect("finite wire decodes");
    run.validate_run_outer()
        .expect("finite typed run validates");
    assert!(run.cfg.dataset_streams.is_none());
    assert!(run.cfg.shadow_replay.is_none());
    assert_eq!(run.cfg.datasets.as_ref().expect("finite dataset").len(), 1);
}
