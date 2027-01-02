// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Export lowering tests for the parent module.

use std::collections::{BTreeMap, BTreeSet};

use super::*;
use aiperf_core::config::model::dataset::Dataset;
use aiperf_core::config::model::workload_kind::{WorkloadKind, workload_kind};
use aiperf_core::cpython_compat::repr::float_str;
use aiperf_core::model::report::export_config::{
    apply_resolved_sessions, resolved_sessions_from_phases,
};

fn decoded_config(value: Value) -> aiperf_core::model::report::export_config::ProjectedConfigView {
    aiperf_core::model::report::export_config::ProjectedConfigView::new(
        value,
        Vec::new(),
        aiperf_core::model::report::export_config::PROJECTED_CONFIG_LIMITS,
    )
    .unwrap()
}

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
fn exported_input_config_redacts_all_endpoint_control_paths() {
    use aiperf_core::config::model::endpoint::{ResetKvCacheConfig, ServerProfilerConfig};

    let mut run = run(
        synthetic_ds(),
        serde_json::json!({"type": "http"}),
        rt(1, 1),
    );
    let endpoint = run.cfg.endpoint.as_mut().expect("endpoint fixture");
    endpoint.api_key = Some("run-export-segment".to_owned());
    endpoint.path = Some("/v1/run-export-segment?api_key=run-export-direct&keep=1".to_owned());
    endpoint.readiness_path = Some("/ready?token=run-export-ready".to_owned());
    endpoint.reset_kv_cache = Some(ResetKvCacheConfig {
        path: Some("/reset/run-export-segment?api_key=run-export-reset".to_owned()),
        ..Default::default()
    });
    endpoint.server_profiler = Some(ServerProfilerConfig {
        start_path: Some("/start/run-export-segment?token=run-export-start".to_owned()),
        stop_path: Some("/stop?token=run-export-stop".to_owned()),
        ..Default::default()
    });
    run.cfg.input_config_fields = Some(BTreeSet::from([
        "endpoint.api_key".to_owned(),
        "endpoint.path".to_owned(),
        "endpoint.readiness_path".to_owned(),
        "endpoint.reset_kv_cache.path".to_owned(),
        "endpoint.server_profiler.start_path".to_owned(),
        "endpoint.server_profiler.stop_path".to_owned(),
    ]));

    let export = export_for_run(&run).expect("export endpoint control paths");
    let input = export.timeslice.input_config.view();
    let serialized = serde_json::to_string(input).unwrap();
    for secret in [
        "run-export-segment",
        "run-export-direct",
        "run-export-ready",
        "run-export-reset",
        "run-export-start",
        "run-export-stop",
    ] {
        assert!(
            !serialized.contains(secret),
            "exported input_config leaked {secret}: {serialized}"
        );
    }
    let endpoint = &input["endpoint"];
    assert_eq!(endpoint["path"], "/v1/<redacted>?api_key=<redacted>&keep=1");
    assert_eq!(endpoint["readiness_path"], "/ready?token=<redacted>");
    assert_eq!(
        endpoint["reset_kv_cache"]["path"],
        "/reset/<redacted>?api_key=<redacted>"
    );
    assert_eq!(
        endpoint["server_profiler"]["start_path"],
        "/start/<redacted>?token=<redacted>"
    );
    assert_eq!(
        endpoint["server_profiler"]["stop_path"],
        "/stop?token=<redacted>"
    );

    let runtime = run.cfg.endpoint.as_ref().expect("runtime endpoint");
    assert_eq!(
        runtime.path.as_deref(),
        Some("/v1/run-export-segment?api_key=run-export-direct&keep=1")
    );
    assert_eq!(
        runtime
            .reset_kv_cache
            .as_ref()
            .and_then(|config| config.path.as_deref()),
        Some("/reset/run-export-segment?api_key=run-export-reset")
    );
    assert_eq!(
        runtime
            .server_profiler
            .as_ref()
            .and_then(|config| config.start_path.as_deref()),
        Some("/start/run-export-segment?token=run-export-start")
    );
}

#[test]
fn export_for_run_lowers_resolved_server_metric_summary_formats() {
    for (formats, expected_json, expected_csv, expected_parquet) in [
        (&["json"][..], true, false, false),
        (&["csv"][..], false, true, false),
        (&["jsonl"][..], false, false, false),
        (&["parquet"][..], false, false, true),
    ] {
        let mut run = run(
            synthetic_ds(),
            serde_json::json!({"type": "http", "urls": ["http://127.0.0.1:8000"]}),
            rt(1, 1),
        );
        run.cfg.server_metrics = Some(aiperf_core::config::model::telemetry::ServerMetricsConfig {
            enabled: true,
            formats: formats.iter().map(|format| (*format).to_owned()).collect(),
            ..Default::default()
        });
        let export = export_for_run(&run).unwrap();
        assert_eq!(export.server_metrics.json, expected_json, "{formats:?}");
        assert_eq!(export.server_metrics.csv, expected_csv, "{formats:?}");
        assert_eq!(export.parquet.enabled, expected_parquet, "{formats:?}");
        assert!(!export.parquet.preserve_wire);
    }
}

#[test]
fn export_for_run_does_not_infer_scenario_violations_from_override_flag() {
    let mut run = run(
        synthetic_ds(),
        serde_json::json!({"type": "http"}),
        rt(1, 1),
    );
    run.cfg.scenario = Some("inferencex-agentx-mvp".to_owned());
    run.cfg.unsafe_override = true;
    let export = export_for_run(&run).expect("override export");
    let submission = export
        .genai_perf
        .envelope
        .submission
        .expect("scenario submission");
    assert!(submission.submission_valid);
    assert!(submission.submission_invalid_reasons.is_empty());

    run.cfg.scenario = None;
    let export = export_for_run(&run).expect("override without scenario export");
    assert!(export.genai_perf.envelope.submission.is_none());
}

fn selected_summary_run() -> BenchmarkRun {
    let (id, meta) = aiperf_core::config::model::public_catalog::lookup_entry(
        "SEMIANALYSIS-CC-TRACES-WEKA-062126",
    )
    .unwrap();
    let mut run = run(
        serde_json::json!({"type": "public", "name": id.to_uppercase().replace('_', "-"),
            "format": meta.format, "source": meta.source, "options": meta.options,
            "sampling": "sequential"}),
        serde_json::json!({"type": "http"}),
        rt(1, 1),
    );
    run.cfg.phases = Some(
        serde_json::from_value(serde_json::json!([
            {"name": "warmup", "type": "concurrency", "concurrency": 1,
                "exclude_from_results": true, "seamless": false, "requests": 1},
            {"name": "measured-custom", "kind": "profiling", "type": "concurrency",
                "concurrency": 2, "timing_mode": "agentic_replay",
                "exclude_from_results": false, "seamless": false, "requests": 1},
            {"name": "later", "kind": "profiling", "type": "concurrency",
                "concurrency": 3, "timing_mode": "agentic_replay",
                "exclude_from_results": false, "seamless": false, "requests": 1}
        ]))
        .unwrap(),
    );
    run
}

fn selected_summary_artifacts() -> ArtifactSpecV2 {
    ArtifactSpecV2 {
        profile_contract: Some(ProfileArtifactContract::AgentX1_0_12),
        records_path: Some("actual-records.jsonl".into()),
        raw_path: None,
        ..Default::default()
    }
}

#[test]
fn local_artifact_lowering_retains_selected_without_enabling_capture() {
    let mut run = selected_summary_run();
    run.cfg.artifacts = Some(aiperf_core::config::model::artifacts::Artifacts {
        inputs_path: "inputs.json".to_owned(),
        ..Default::default()
    });
    let native = artifacts_for_run(&run).unwrap();
    run.cfg.artifacts.as_mut().unwrap().profile_contract =
        Some(ProfileArtifactContract::AgentX1_0_12);
    let selected = artifacts_for_run(&run).unwrap();
    assert_eq!(
        selected.profile_contract,
        Some(ProfileArtifactContract::AgentX1_0_12)
    );
    assert_eq!(selected.outputs_path, native.outputs_path);
    assert_eq!(selected.records_path, native.records_path);
    assert_eq!(selected.raw_path, native.raw_path);
}

#[test]
fn selected_shadow_artifact_admission_uses_effective_requested_surfaces() {
    let mut run = selected_summary_run();
    run.cfg.datasets = None;
    run.cfg.dataset_streams = Some(
        serde_json::from_value(serde_json::json!({
            "reliability": {
                "partition_retry_limit": 3, "endpoint_retry_limit": 0,
                "export_retry_limit": 3, "retry_backoff_ms": 100,
                "partition_holes_before_admission_fence": null,
                "quarantines_before_admission_fence": null,
                "endpoint_failures_before_admission_fence": null
            },
            "items": [{
                "id": "shadow_input",
                "source": {"id": "local", "config": {"mode": "follow", "path": "/traces"}},
                "format": {"id": "jsonl", "config": {"schema": "test.source.v1"}},
                "session_program": {"id": "conversation", "config": {}},
                "limits": {
                    "acquired_partitions": 2, "decoded_fragments": 64,
                    "decoded_bytes": 1048576, "state_memory": 1048576,
                    "state_disk": 1048576, "batch_freeze_interval_ms": 2000
                }
            }]
        }))
        .unwrap(),
    );
    run.cfg.shadow_replay = Some(
        serde_json::from_value(serde_json::json!({
            "stream": "shadow_input",
            "actions": {"request": {"id": "scheduled_request", "config": {}}},
            "time": {"mode": "relative"},
            "ordering": {"watermark": "source_order", "late": "fail"},
            "overload": {"mode": "backpressure"}
        }))
        .unwrap(),
    );
    assert_eq!(workload_kind(&run.cfg), WorkloadKind::ShadowReplay);
    let export_policy = |enabled, json| {
        serde_json::from_value(serde_json::json!({
        "visibility": {"dev_mode": false, "show_internal_metrics": false, "show_experimental_metrics": false},
        "genai_perf": {"enabled": enabled, "json": json, "csv": true},
        "console_txt": {"enabled": false, "width": 80, "title": "test", "metrics": {},
            "model_names": [], "usage_diff_threshold_pct": 1.0,
            "osl_mismatch_threshold_pct": 1.0, "osl_mismatch_max_tokens": 1.0}
    })).unwrap()
    };
    for contract in [
        None,
        Some(ProfileArtifactContract::Native),
        Some(ProfileArtifactContract::AgentX1_0_12),
    ] {
        for export in [
            None,
            Some(export_policy(false, false)),
            Some(export_policy(false, true)),
            Some(export_policy(true, false)),
            Some(export_policy(true, true)),
        ] {
            for outputs in [None, Some("outputs.json".to_owned())] {
                run.cfg.export = export.clone();
                run.cfg.artifacts = Some(aiperf_core::config::model::artifacts::Artifacts {
                    profile_contract: contract,
                    inputs_path: "inputs.json".to_owned(),
                    outputs_path: outputs.clone(),
                    records_path: Some("records.jsonl".to_owned()),
                    raw_path: Some("raw.jsonl".to_owned()),
                    ..Default::default()
                });
                let selected_json = export
                    .as_ref()
                    .is_some_and(|export| export.genai_perf.enabled && export.genai_perf.json);
                let refused = contract == Some(ProfileArtifactContract::AgentX1_0_12)
                    && (outputs.is_some() || selected_json);
                let result = artifacts_for_run(&run);
                if refused {
                    let error = result.unwrap_err().to_string();
                    assert!(error.contains("shadow_replay"), "{error}");
                    assert!(error.contains("agentx-1.0.12"), "{error}");
                    // The actual coordinator invokes export lowering even
                    // when summary JSON is off, before source preparation.
                    assert!(
                        export_for_run(&run)
                            .unwrap_err()
                            .to_string()
                            .contains("shadow_replay")
                    );
                } else {
                    let artifacts = result.unwrap();
                    assert_eq!(artifacts.profile_contract, contract);
                    assert_eq!(
                        artifacts.outputs_path.as_deref(),
                        outputs.as_deref().map(std::path::Path::new)
                    );
                    assert_eq!(
                        artifacts.records_path.as_deref(),
                        Some(std::path::Path::new("records.jsonl"))
                    );
                    assert_eq!(
                        artifacts.raw_path.as_deref(),
                        Some(std::path::Path::new("raw.jsonl"))
                    );
                }
            }
        }
    }
}

#[test]
fn selected_summary_context_uses_catalog_and_first_authored_profiling_only() {
    use aiperf_core::model::report::export_config::ProfileSummaryPhaseRole;
    use aiperf_core::model::report::export_config::ProfileSummaryPolicy;
    let run = selected_summary_run();
    let artifacts = selected_summary_artifacts();
    let context = profile_summary_context_for_run(&run, &artifacts)
        .unwrap()
        .unwrap();
    assert_eq!(
        context.public_datasets,
        BTreeMap::from([(0, "semianalysis_cc_traces_weka_062126".to_owned())])
    );
    assert!(context.records_jsonl_enabled);
    assert!(!context.raw_enabled);
    assert_eq!(context.phase_targets.len(), 3);
    assert_eq!(
        context.phase_targets[0].role,
        ProfileSummaryPhaseRole::Warmup
    );
    for (index, phase) in context.phase_targets.iter().enumerate() {
        assert_eq!(phase.index, index);
        if index == 1 {
            assert_eq!(phase.role, ProfileSummaryPhaseRole::Profiling);
            assert_eq!(
                phase.policies,
                BTreeSet::from([
                    ProfileSummaryPolicy::SystemIdleGapCapSeconds,
                    ProfileSummaryPolicy::TrajectoryStartMinRatio,
                    ProfileSummaryPolicy::TrajectoryStartMaxRatio,
                ])
            );
        } else {
            assert!(phase.policies.is_empty());
        }
    }
    let artifacts = ArtifactSpecV2 {
        raw_path: Some("actual-raw.jsonl".into()),
        records_path: None,
        ..selected_summary_artifacts()
    };
    let context = profile_summary_context_for_run(&run, &artifacts)
        .unwrap()
        .unwrap();
    assert!(!context.records_jsonl_enabled);
    assert!(context.raw_enabled);
}

#[test]
fn selected_summary_unknown_roles_and_catalogs_fail_without_changing_native() {
    let mut run = selected_summary_run();
    run.cfg.phases.as_mut().unwrap()[1].common.kind = None;
    assert!(profile_summary_context_for_run(&run, &selected_summary_artifacts()).is_err());
    for contract in [None, Some(ProfileArtifactContract::Native)] {
        let native = ArtifactSpecV2 {
            profile_contract: contract,
            ..Default::default()
        };
        assert!(
            profile_summary_context_for_run(&run, &native)
                .unwrap()
                .is_none()
        );
    }
    let mut run = selected_summary_run();
    let Dataset::Public(dataset) = &mut run.cfg.datasets.as_mut().unwrap()[0] else {
        panic!("public fixture");
    };
    dataset.name = "not-a-resolved-catalog-id".to_owned();
    assert!(profile_summary_context_for_run(&run, &selected_summary_artifacts()).is_err());
    assert!(
        profile_summary_context_for_run(&run, &ArtifactSpecV2::default())
            .unwrap()
            .is_none()
    );
}

fn selected_summary_public_input() -> Value {
    // Shape/preflight fixture with genuine concurrency stops, not evidence
    // of full pinned-loader acceptance. The selected exporter owns derived
    // canonical warmup role/exclusion fields and reconstruction pointers.
    serde_json::json!({
        "models": {"items": [{"name": "model"}]},
        "endpoint": {"type": "chat", "urls": ["http://127.0.0.1:1"]},
        "datasets": [{"type": "public", "name": "authored-display"}],
        "phases": [
            {"name": "warmup", "type": "concurrency", "concurrency": 1, "requests": 1},
            {"name": "measured-custom", "kind": "profiling", "type": "concurrency", "concurrency": 2, "requests": 1},
            {"name": "later", "kind": "profiling", "type": "concurrency", "concurrency": 3, "requests": 1}
        ],
        "system_idle_gap_cap_seconds": 10.0,
        "trajectory_start_min_ratio": 0.25,
        "trajectory_start_max_ratio": 0.75
    })
}

#[test]
fn selected_summary_default_legacy_route_scopes_first_authored_profile_without_timing_override() {
    use aiperf_core::model::report::export_config::ProfileSummaryPolicy;
    let mut run = selected_summary_run();
    assert!(run.cfg.replay_engine.is_none());
    for phase in run.cfg.phases.as_mut().unwrap() {
        phase.common.timing_mode = None;
    }
    let context = profile_summary_context_for_run(&run, &selected_summary_artifacts())
        .unwrap()
        .unwrap();
    assert_eq!(context.phase_targets[1].index, 1);
    assert_eq!(
        context.phase_targets[1].policies,
        BTreeSet::from([
            ProfileSummaryPolicy::SystemIdleGapCapSeconds,
            ProfileSummaryPolicy::TrajectoryStartMinRatio,
            ProfileSummaryPolicy::TrajectoryStartMaxRatio,
        ])
    );
    assert!(context.phase_targets[0].policies.is_empty());
    assert!(context.phase_targets[2].policies.is_empty());
    crate::export::selected_summary::validate_input_config(
        &selected_summary_public_input(),
        &context,
    )
    .unwrap();
}

#[test]
fn selected_summary_scheduled_mooncake_scopes_first_authored_profile() {
    use aiperf_core::model::report::export_config::ProfileSummaryPolicy;
    let mut run = selected_summary_run();
    run.cfg.datasets = Some(
        serde_json::from_value(serde_json::json!([{
            "type": "file", "format": "mooncake_trace",
            "sampling": "sequential", "options": {}
        }]))
        .unwrap(),
    );
    let context = profile_summary_context_for_run(&run, &selected_summary_artifacts())
        .unwrap()
        .unwrap();
    assert!(context.public_datasets.is_empty());
    assert_eq!(
        context.phase_targets[1].policies,
        BTreeSet::from([
            ProfileSummaryPolicy::SystemIdleGapCapSeconds,
            ProfileSummaryPolicy::TrajectoryStartMinRatio,
            ProfileSummaryPolicy::TrajectoryStartMaxRatio,
        ])
    );
    assert!(context.phase_targets[0].policies.is_empty());
    assert!(context.phase_targets[2].policies.is_empty());
    let mut input = selected_summary_public_input();
    input["datasets"] = serde_json::json!([{"name": "mooncake-test", "type": "file"}]);
    crate::export::selected_summary::validate_input_config(&input, &context).unwrap();
}

#[test]
fn selected_summary_untyped_agentx_scenario_scopes_first_authored_profile() {
    use aiperf_core::model::report::export_config::ProfileSummaryPolicy;
    let mut run = selected_summary_run();
    run.cfg.datasets = Some(
        serde_json::from_value(serde_json::json!([{
            "type": "file", "sampling": "sequential", "options": {}
        }]))
        .unwrap(),
    );
    run.cfg.scenario = Some("inferencex-agentx-mvp".to_owned());
    let context = profile_summary_context_for_run(&run, &selected_summary_artifacts())
        .unwrap()
        .unwrap();
    assert_eq!(
        context.phase_targets[1].policies,
        BTreeSet::from([
            ProfileSummaryPolicy::SystemIdleGapCapSeconds,
            ProfileSummaryPolicy::TrajectoryStartMinRatio,
            ProfileSummaryPolicy::TrajectoryStartMaxRatio,
        ])
    );
    let mut input = selected_summary_public_input();
    input["datasets"] = serde_json::json!([{"name": "mooncake-test", "type": "file"}]);
    crate::export::selected_summary::validate_input_config(&input, &context).unwrap();
}

#[test]
fn selected_summary_untyped_graph_engine_keeps_policies_unscoped() {
    for selector in ["graph", "Graph", " graph "] {
        let mut run = selected_summary_run();
        run.cfg.datasets = Some(
            serde_json::from_value(serde_json::json!([{
                "type": "file", "sampling": "sequential", "options": {}
            }]))
            .unwrap(),
        );
        run.cfg.scenario = Some("inferencex-agentx-mvp".to_owned());
        run.cfg.replay_engine = Some(selector.to_owned());
        let context = profile_summary_context_for_run(&run, &selected_summary_artifacts())
            .unwrap()
            .unwrap();
        assert!(
            context
                .phase_targets
                .iter()
                .all(|phase| phase.policies.is_empty()),
            "{selector:?}"
        );
    }
}

#[test]
fn selected_summary_unproven_phase_scope_is_not_broadcast() {
    for graph in [false, true] {
        let mut run = selected_summary_run();
        if graph {
            run.cfg.replay_engine = Some("graph".to_owned());
        } else {
            let (id, meta) =
                aiperf_core::config::model::public_catalog::lookup_entry("sharegpt").unwrap();
            let Dataset::Public(dataset) = &mut run.cfg.datasets.as_mut().unwrap()[0] else {
                panic!("public fixture");
            };
            dataset.name = id.to_owned();
            dataset.format = meta.format.clone();
            dataset.source = meta.source.clone();
            dataset.options = meta.options.clone();
            assert_ne!(dataset.format, "weka_trace");
        }
        let context = profile_summary_context_for_run(&run, &selected_summary_artifacts())
            .unwrap()
            .unwrap();
        assert!(
            context
                .phase_targets
                .iter()
                .all(|phase| phase.policies.is_empty())
        );
        let error = crate::export::selected_summary::validate_input_config(
            &selected_summary_public_input(),
            &context,
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("root phase policy scope missing"), "{error}");
    }
}

#[test]
fn selected_summary_typed_runtime_worker_groups_survive_fixed_residual_projection() {
    use crate::report::model::exporter::Exporter;
    for workers in [1, 2] {
        let typed = aiperf_core::config::model::runtime::Runtime {
            workers: Some(workers),
            worker_groups: 1,
            ..Default::default()
        };
        let serialized = serde_json::to_value(&typed).unwrap();
        assert_eq!(serialized["worker_groups"], 1);
        assert!(serialized.get("workerGroups").is_none());
        let fields = BTreeSet::from([
            "runtime.workers".to_owned(),
            "runtime.worker_groups".to_owned(),
        ]);
        let projected = aiperf_core::model::report::input_config::project_authored(
            serde_json::json!({"runtime": serialized}),
            Some(&fields),
        )
        .view;
        assert_eq!(
            projected["runtime"],
            serde_json::json!({"workers": workers, "worker_groups": 1})
        );
        let mut run = selected_summary_run();
        run.cfg.runtime = Some(typed);
        let context = profile_summary_context_for_run(&run, &selected_summary_artifacts())
            .unwrap()
            .unwrap();
        let mut original = selected_summary_public_input();
        original["runtime"] = projected["runtime"].clone();
        crate::export::selected_summary::validate_input_config(&original, &context).unwrap();
        let mut export = aiperf_core::model::report::export_config::ExportConfig::default();
        export.genai_perf.enabled = true;
        export.genai_perf.json = true;
        export.genai_perf.csv = false;
        export.genai_perf.envelope.profile_contract = ProfileArtifactContract::AgentX1_0_12;
        export.genai_perf.envelope.profile_summary_context = Some(context);
        export.genai_perf.envelope.input_config = Some(decoded_config(original.clone()));
        let report = aiperf_core::model::metrics::NativeReport::new(
            &aiperf_core::model::metrics::AccumulatorSummary::new(),
            None,
        );
        let dir = tempfile::tempdir().unwrap();
        crate::export::genai_perf::GenaiPerfV1Exporter
            .export(&report, dir.path(), &export)
            .unwrap();
        let output: Value = serde_json::from_slice(
            &std::fs::read(dir.path().join("profile_export_aiperf.json")).unwrap(),
        )
        .unwrap();
        let namespace = &output["metadata"]["aiperf_native"];
        assert_eq!(
            output["input_config"]["runtime"],
            serde_json::json!({"workers": workers})
        );
        assert_eq!(
            namespace["input_config_residual"]["/runtime/worker_groups"],
            1
        );
        assert!(
            namespace["input_config_derived"]
                .get("/input_config/runtime/workers")
                .is_none()
        );
        // Independent expected value is held before selected rendering. This
        // inverse covers the ONE fixed runtime leaf, not a generic patcher.
        let mut runtime_restored = output["input_config"]["runtime"].clone();
        runtime_restored["worker_groups"] =
            namespace["input_config_residual"]["/runtime/worker_groups"].clone();
        assert_eq!(runtime_restored, original["runtime"]);
        assert_eq!(
            export
                .genai_perf
                .envelope
                .input_config
                .as_ref()
                .map(|config| config.view()),
            Some(&original)
        );
        original["runtime"]["unrelated_future_policy"] = serde_json::json!(true);
        assert!(
            crate::export::selected_summary::validate_input_config(
                &original,
                export
                    .genai_perf
                    .envelope
                    .profile_summary_context
                    .as_ref()
                    .unwrap(),
            )
            .is_err()
        );
    }
}

#[test]
fn selected_full_pass_preflight_defers_until_sessions_are_resolved() {
    let mut run = selected_summary_run();
    run.cfg.phases.as_mut().unwrap()[0].common.sessions =
        Some(aiperf_core::config::model::phase::PhaseSessions::All);
    let context = profile_summary_context_for_run(&run, &selected_summary_artifacts())
        .unwrap()
        .unwrap();
    assert!(context.phase_targets[0].resolved_sessions.is_none());
    let mut original = selected_summary_public_input();
    let phase = original["phases"][0].as_object_mut().unwrap();
    phase.remove("requests");
    phase.insert("sessions".to_owned(), Value::String("all".to_owned()));
    let mut export = aiperf_core::model::report::export_config::ExportConfig::default();
    export.genai_perf.enabled = true;
    export.genai_perf.json = true;
    export.genai_perf.envelope.profile_contract = ProfileArtifactContract::AgentX1_0_12;
    export.genai_perf.envelope.profile_summary_context = Some(context.clone());
    export.genai_perf.envelope.input_config = Some(decoded_config(original.clone()));
    validate_selected_summary_export(&export).expect("preflight accepts unresolved all");
    assert!(
        crate::export::selected_summary::validate_input_config(&original, &context).is_err(),
        "the real render refuses a stopless unresolved phase"
    );
    apply_resolved_sessions(&mut export, &BTreeMap::from([(0, 4)]));
    validate_selected_summary_export(&export).expect("resolved count validates");
    crate::export::selected_summary::validate_input_config(
        &original,
        export
            .genai_perf
            .envelope
            .profile_summary_context
            .as_ref()
            .unwrap(),
    )
    .unwrap();
}

#[test]
fn resolved_sessions_skip_synthesized_warmup_phases() {
    let phases: Vec<aiperf_core::protocol::protocol_dto::PhaseSpec> =
        serde_json::from_value(serde_json::json!([
            {"type":"concurrency", "name":"warmup", "concurrency":1, "sessions":1, "exclude_from_results": true},
            {"type":"concurrency", "name":"profiling", "concurrency":1, "sessions":4, "exclude_from_results": false},
        ]))
        .unwrap();
    let resolved = resolved_sessions_from_phases(&phases, &[None, Some(0)]);
    assert_eq!(resolved, BTreeMap::from([(0, 4)]));
}

#[test]
fn selected_summary_preflight_gates_json_and_reads_current_public_input() {
    let mut export = aiperf_core::model::report::export_config::ExportConfig::default();
    export.genai_perf.envelope.profile_contract = ProfileArtifactContract::AgentX1_0_12;
    assert!(validate_selected_summary_export(&export).is_ok());
    export.genai_perf.enabled = true;
    export.genai_perf.json = false;
    assert!(validate_selected_summary_export(&export).is_ok());
    export.genai_perf.json = true;
    assert!(validate_selected_summary_export(&export).is_err());
    export.genai_perf.envelope.input_config = Some(decoded_config(selected_summary_public_input()));
    assert!(validate_selected_summary_export(&export).is_err());
    export.genai_perf.envelope.profile_summary_context =
        profile_summary_context_for_run(&selected_summary_run(), &selected_summary_artifacts())
            .unwrap();
    export
        .genai_perf
        .envelope
        .input_config
        .as_mut()
        .unwrap()
        .view_mut()["random_seed_replay_scope"] = serde_json::json!("late-coordinator-scope");
    export
        .genai_perf
        .envelope
        .input_config
        .as_mut()
        .unwrap()
        .view_mut()["endpoint"]["extra"] = serde_json::json!({"redacted": "<redacted>"});
    let before = export
        .genai_perf
        .envelope
        .input_config
        .as_ref()
        .unwrap()
        .view()
        .clone();
    validate_selected_summary_export(&export).unwrap();
    assert_eq!(
        export
            .genai_perf
            .envelope
            .input_config
            .as_ref()
            .unwrap()
            .view(),
        &before
    );
    export
        .genai_perf
        .envelope
        .input_config
        .as_mut()
        .unwrap()
        .view_mut()["system_idle_gap_cap_seconds"] = serde_json::json!("late-invalid-value");
    assert!(validate_selected_summary_export(&export).is_err());
    export.genai_perf.envelope.profile_contract = ProfileArtifactContract::Native;
    assert!(validate_selected_summary_export(&export).is_ok());
}

/// The exported `input_config` materializes the oracle's default
/// sink policy keys — top-level `otel` / `mlflow` / `wandb`
/// appear as `{}` when no sink is configured, without changing the typed
/// canonical config or the wire shape.
#[test]
fn export_for_run_materializes_default_sink_policy_keys() {
    let run: BenchmarkRun = serde_json::from_value(serde_json::json!({
        "benchmark_id": "sink-defaults-id",
        "artifact_dir": "/tmp/not-created/profile_runs/run_sink",
        "cfg": base_cfg(synthetic_ds(), serde_json::json!({"type": "http"}), rt(1, 1)),
        "cli_command": null,
        "label": "",
        "random_seed": null,
        "planned_replay_traces": [],
        "sweep_id": null,
        "trial": 0,
        "variation": null,
        "variables": {},
    }))
    .expect("typed run");
    let export = export_for_run(&run).expect("run export");
    for (name, input_config) in [
        ("summary", export.genai_perf.envelope.input_config.clone()),
        ("timeslice", Some(export.timeslice.input_config.clone())),
        (
            "server_metrics",
            Some(export.server_metrics.input_config.clone()),
        ),
    ] {
        let input_config = input_config.expect("input config present");
        let input_config = input_config.view();
        assert!(
            input_config.get("export").is_none(),
            "{name} must not invent an export envelope"
        );
        for key in ["otel", "mlflow", "wandb"] {
            assert_eq!(
                input_config.get(key),
                Some(&serde_json::json!({})),
                "{name} input_config materializes the default {key} sink policy"
            );
        }
    }
}

#[test]
fn export_for_run_preserves_authored_native_sink_fields_without_adding_policies() {
    let mut cfg = base_cfg(
        synthetic_ds(),
        serde_json::json!({"type": "http"}),
        rt(1, 1),
    );
    cfg["export"] = serde_json::json!({
            "visibility": {"dev_mode": false, "show_internal_metrics": false, "show_experimental_metrics": false},
        "genai_perf": {"enabled": true, "json": true, "csv": true},
        "console_txt": {
            "enabled": false,
            "width": 140,
            "title": "AIPerf",
            "metrics": {},
            "model_names": [],
            "usage_diff_threshold_pct": 10.0,
            "osl_mismatch_threshold_pct": 5.0,
            "osl_mismatch_max_tokens": 50.0,
        },
        "otel": {
            "enabled": false,
            "endpoint": "http://localhost:4318/v1/metrics",
            "stream_metrics_enabled": false,
            "stream_timing_enabled": false,
            "resource_attributes": {},
        },
    });
    cfg["input_config_fields"] =
        serde_json::json!(["export.otel.endpoint", "export.visibility.dev_mode",]);
    let run: BenchmarkRun = serde_json::from_value(serde_json::json!({
        "benchmark_id": "authored-sink-id",
        "artifact_dir": "/tmp/not-created/profile_runs/run_sink",
        "cfg": cfg,
        "cli_command": null,
        "label": "",
        "random_seed": null,
        "planned_replay_traces": [],
        "sweep_id": null,
        "trial": 0,
        "variation": null,
        "variables": {},
    }))
    .expect("typed authored run");
    let export = export_for_run(&run).expect("run export");
    for input_config in [
        export.genai_perf.envelope.input_config.unwrap(),
        export.timeslice.input_config,
        export.server_metrics.input_config,
    ] {
        let input_config = input_config.view();
        assert_eq!(
            input_config["export"],
            serde_json::json!({
                "visibility": {"dev_mode": false},
                "otel": {"endpoint": "http://localhost:4318/v1/metrics"},
            }),
            "retain authored native policy fields without absent sink defaults"
        );
        assert_eq!(
            input_config["otel"],
            serde_json::json!({"metrics_url": "http://localhost:4318/v1/metrics"})
        );
        assert_eq!(input_config["mlflow"], serde_json::json!({}));
        assert_eq!(input_config["wandb"], serde_json::json!({}));
    }
}

/// `run_info.cli_command` projects the run's captured
/// invocation; a populated field exports the redacted string, and an
/// unauthored one exports the oracle's documented null.
#[test]
fn run_info_projects_the_captured_cli_command() {
    let base = serde_json::json!({
        "benchmark_id": "cli-command-id",
        "artifact_dir": "/tmp/not-created/profile_runs/run_cli",
        "cfg": base_cfg(synthetic_ds(), serde_json::json!({"type": "http"}), rt(1, 1)),
        "label": "",
        "random_seed": null,
        "planned_replay_traces": [],
        "sweep_id": null,
        "trial": 0,
        "variation": null,
        "variables": {},
    });
    let mut unauthored = base.clone();
    unauthored["cli_command"] = serde_json::Value::Null;
    let unauthored: BenchmarkRun =
        serde_json::from_value(unauthored).expect("typed run without cli_command");
    let export = export_for_run(&unauthored).expect("export");
    assert_eq!(
        export.genai_perf.envelope.run_info.as_ref().unwrap()["cli_command"],
        serde_json::Value::Null,
        "an unauthored cli_command projects the oracle's documented null"
    );

    let mut captured = base;
    captured["cli_command"] = serde_json::json!(
        "aiperf profile --model 'model' --api-key <redacted> --url 'http://127.0.0.1:1'"
    );
    let run: BenchmarkRun =
        serde_json::from_value(captured).expect("typed run with captured cli_command");
    let export = export_for_run(&run).expect("export");
    assert_eq!(
        export.genai_perf.envelope.run_info.unwrap()["cli_command"],
        "aiperf profile --model 'model' --api-key <redacted> --url 'http://127.0.0.1:1'"
    );
}

#[test]
fn export_for_run_preserves_producer_identity_and_uses_native_report_version() {
    let run: BenchmarkRun = serde_json::from_value(serde_json::json!({
        "benchmark_id": "producer-boundary-id",
        "artifact_dir": "/tmp/not-created/profile_runs/run_0002",
        "cfg": base_cfg(synthetic_ds(), serde_json::json!({"type": "http"}), rt(1, 1)),
        "cli_command": null,
        "label": "",
        "random_seed": null,
        "planned_replay_traces": [],
        "sweep_id": null,
        "trial": 1,
        "variation": null,
        "variables": {},
    }))
    .expect("typed producer run");
    let export = export_for_run(&run).expect("project producer run export");
    // None makes each exporter read the report version, not a frozen
    // schema-compatibility release or an independently manufactured value.
    assert!(export.genai_perf.envelope.aiperf_version.is_none());
    assert!(export.server_metrics.aiperf_version.is_none());
    assert!(export.mlflow.aiperf_version.is_none());
    assert!(export.wandb.aiperf_version.is_none());
    assert_eq!(
        export.genai_perf.envelope.benchmark_id,
        Some(serde_json::json!(run.benchmark_id))
    );
    assert_eq!(
        export.server_metrics.benchmark_id.as_deref(),
        Some(run.benchmark_id.as_str())
    );
    assert_eq!(
        export.mlflow.benchmark_id.as_deref(),
        Some(run.benchmark_id.as_str())
    );
    assert_eq!(
        export.wandb.benchmark_id.as_deref(),
        Some(run.benchmark_id.as_str())
    );
    let run_info = export.genai_perf.envelope.run_info.expect("run info");
    assert_eq!(run_info["benchmark_id"], run.benchmark_id);
    assert_eq!(
        run_info["artifact_dir"],
        serde_json::json!(run.artifact_dir)
    );
    assert_eq!(run_info["trial"], 1);
    for seed in [0, u64::MAX] {
        let mut effective = run.clone();
        effective.random_seed = Some(seed);
        let export = export_for_run(&effective).expect("seeded export");
        assert_eq!(
            export.genai_perf.envelope.run_info.unwrap()["random_seed"],
            seed
        );
        assert_eq!(
            export.genai_perf.envelope.input_config.unwrap().view()["random_seed"],
            seed
        );
        assert_eq!(export.timeslice.input_config.view()["random_seed"], seed);
        assert_eq!(
            export.server_metrics.input_config.view()["random_seed"],
            seed
        );
        let generated =
            export_for_run_with_authored_seed(&effective, None).expect("generated effective seed");
        assert_eq!(
            generated.genai_perf.envelope.run_info.unwrap()["random_seed"],
            seed
        );
        let input = generated.genai_perf.envelope.input_config.unwrap();
        let input = input.view();
        assert!(input.get("random_seed").is_none());
        assert!(input["datasets"][0].get("random_seed").is_none());
        assert!(
            generated
                .timeslice
                .input_config
                .view()
                .get("random_seed")
                .is_none()
        );
        assert!(
            generated
                .server_metrics
                .input_config
                .view()
                .get("random_seed")
                .is_none()
        );
    }
}

/// The producer half of the server-metrics Parquet provenance contract.
///
/// `aiperf.model_names` must name the models the run measured.
/// `console_txt.model_names` is a *display filter* for model-labeled server
/// metrics and is independently authorable, so it can name a model the run
/// never dialed; the producer must not copy it into provenance.
///
/// The Parquet writer's own test sets `server_metrics.model_names` directly, so
/// it cannot see this layer: if the producer stopped filling the field, that
/// test would still pass and the artifact would silently export `[]`.
#[test]
fn export_for_run_takes_server_metrics_model_provenance_from_the_run_not_the_console_filter() {
    let mut cfg = base_cfg(
        synthetic_ds(),
        serde_json::json!({"type": "http"}),
        rt(1, 1),
    );
    cfg["export"] = serde_json::json!({
        "visibility": {"dev_mode": false, "show_internal_metrics": false, "show_experimental_metrics": false},
        "genai_perf": {"enabled": true, "json": true, "csv": true},
        "console_txt": {
            "enabled": true,
            "width": 140,
            "title": "AIPerf",
            "metrics": {},
            "model_names": ["some-other-model"],
            "usage_diff_threshold_pct": 10.0,
            "osl_mismatch_threshold_pct": 5.0,
            "osl_mismatch_max_tokens": 50.0,
        },
    });
    let run: BenchmarkRun = serde_json::from_value(serde_json::json!({
        "benchmark_id": "provenance-model-id",
        "artifact_dir": "/tmp/not-created/profile_runs/run_provenance",
        "cfg": cfg,
        "cli_command": null,
        "label": "",
        "random_seed": null,
        "planned_replay_traces": [],
        "sweep_id": null,
        "trial": 0,
        "variation": null,
        "variables": {},
    }))
    .expect("typed run with an authored console display filter");

    let export = export_for_run(&run).expect("run export");

    assert_eq!(
        export.server_metrics.model_names,
        vec!["model".to_string()],
        "provenance names the run's models, not the console display filter"
    );
    assert_eq!(
        export.console_txt.model_names,
        vec!["some-other-model".to_string()],
        "the authored display filter is preserved for the console table"
    );
}

#[test]
fn export_for_run_maps_default_records_path_to_no_stem() {
    let mut default_cfg = base_cfg(
        synthetic_ds(),
        serde_json::json!({"type": "http"}),
        rt(1, 1),
    );
    default_cfg["artifacts"] = serde_json::json!({
        "trace": false, "inputs_path": "inputs.json",
        "records_path": "profile_export.jsonl"
    });
    let default_run: BenchmarkRun = serde_json::from_value(serde_json::json!({
        "benchmark_id": "run-1", "artifact_dir": "/tmp/not-created",
        "cfg": default_cfg,
        "cli_command": null,
        "label": "",
        "random_seed": null,
        "planned_replay_traces": [],
        "sweep_id": null,
        "trial": 0,
        "variation": null,
        "variables": {},
    }))
    .unwrap_or_else(|error| panic!("build typed run: {error}"));
    let export = export_for_run(&default_run).expect("export config for default stem");
    // A records_path-only producer of the default records name gets no
    // stem, so the exporters keep the default `profile_export_aiperf.*`
    // names.
    assert_eq!(export.genai_perf.stem, None);
    assert_eq!(export.timeslice.stem, None);

    let mut cfg = base_cfg(
        synthetic_ds(),
        serde_json::json!({"type": "http"}),
        rt(1, 1),
    );
    cfg["artifacts"] = serde_json::json!({
        "trace": false, "inputs_path": "inputs.json",
        "records_path": "myrun.jsonl"
    });
    let custom_run: BenchmarkRun = serde_json::from_value(serde_json::json!({
        "benchmark_id": "run-1", "artifact_dir": "/tmp/not-created",
        "cfg": cfg,
        "cli_command": null,
        "label": "",
        "random_seed": null,
        "planned_replay_traces": [],
        "sweep_id": null,
        "trial": 0,
        "variation": null,
        "variables": {},
    }))
    .unwrap_or_else(|error| panic!("build typed run: {error}"));
    let export = export_for_run(&custom_run).expect("export config for custom stem");
    assert_eq!(export.genai_perf.stem.as_deref(), Some("myrun"));
    assert_eq!(export.timeslice.stem.as_deref(), Some("myrun"));

    let mut custom_run = custom_run;
    custom_run.cfg.artifacts.as_mut().unwrap().records_path =
        Some("nested/records.data".to_owned());
    let export = export_for_run(&custom_run).expect("non-jsonl records export");
    assert_eq!(export.genai_perf.stem.as_deref(), Some("records.data"));
    assert_eq!(export.timeslice.stem.as_deref(), Some("records.data"));
}

#[test]
fn export_for_run_applies_export_stem_without_records_path() {
    // `--export-level summary --profile-export-prefix foo`: the overlay
    // nulls the records paths, but the oracle still renames the summary,
    // timeslice, and server-metrics exports from the prefix.
    let mut cfg = base_cfg(
        synthetic_ds(),
        serde_json::json!({"type": "http"}),
        rt(1, 1),
    );
    cfg["artifacts"] = serde_json::json!({
        "trace": false, "inputs_path": "inputs.json",
        "export_stem": "foo"
    });
    let stem_only_run: BenchmarkRun = serde_json::from_value(serde_json::json!({
        "benchmark_id": "run-1", "artifact_dir": "/tmp/not-created",
        "cfg": cfg,
        "cli_command": null,
        "label": "",
        "random_seed": null,
        "planned_replay_traces": [],
        "sweep_id": null,
        "trial": 0,
        "variation": null,
        "variables": {},
    }))
    .unwrap_or_else(|error| panic!("build typed run: {error}"));
    let export = export_for_run(&stem_only_run).expect("export config for stem-only run");
    assert_eq!(export.genai_perf.stem.as_deref(), Some("foo"));
    assert_eq!(export.timeslice.stem.as_deref(), Some("foo"));
    assert_eq!(export.server_metrics.stem.as_deref(), Some("foo"));
    assert_eq!(export.parquet.stem.as_deref(), Some("foo"));
    assert_eq!(export.console_txt.stem.as_deref(), Some("foo"));
    assert_eq!(export.accuracy_jsonl.stem.as_deref(), Some("foo"));
}

#[test]
fn export_for_run_explicit_default_stem_renames_the_export_family() {
    // The oracle keys the rename on whether `prefix` is set, never on its
    // value: an authored `profile_export` stem renames exactly like any
    // other stem.
    let mut cfg = base_cfg(
        synthetic_ds(),
        serde_json::json!({"type": "http"}),
        rt(1, 1),
    );
    cfg["artifacts"] = serde_json::json!({
        "trace": false, "inputs_path": "inputs.json",
        "records_path": "profile_export.jsonl",
        "export_stem": "profile_export"
    });
    let default_run: BenchmarkRun = serde_json::from_value(serde_json::json!({
        "benchmark_id": "run-1", "artifact_dir": "/tmp/not-created",
        "cfg": cfg,
        "cli_command": null,
        "label": "",
        "random_seed": null,
        "planned_replay_traces": [],
        "sweep_id": null,
        "trial": 0,
        "variation": null,
        "variables": {},
    }))
    .unwrap_or_else(|error| panic!("build typed run: {error}"));
    let export = export_for_run(&default_run).expect("export config for default stem");
    assert_eq!(export.genai_perf.stem.as_deref(), Some("profile_export"));
    assert_eq!(export.timeslice.stem.as_deref(), Some("profile_export"));
    assert_eq!(
        export.server_metrics.stem.as_deref(),
        Some("profile_export")
    );
    assert_eq!(export.parquet.stem.as_deref(), Some("profile_export"));
    assert_eq!(export.console_txt.stem.as_deref(), Some("profile_export"));
}

#[test]
fn export_for_run_enables_timeslice_sinks_only_when_sliced() {
    let run_with = |metrics: Value, genai_perf: Value| -> BenchmarkRun {
        let mut cfg = base_cfg(
            synthetic_ds(),
            serde_json::json!({"type": "http"}),
            rt(1, 1),
        );
        let mut metrics = metrics;
        metrics
            .as_object_mut()
            .expect("metrics object")
            .entry("slos")
            .or_insert_with(|| serde_json::json!({}));
        cfg["metrics"] = metrics;
        cfg["export"] = serde_json::json!({
            "visibility": {"dev_mode": false, "show_internal_metrics": false, "show_experimental_metrics": false},
            "genai_perf": genai_perf,
            "console_txt": {
                "enabled": false,
                "width": 140,
                "title": "AIPerf",
                "metrics": {},
                "model_names": [],
                "usage_diff_threshold_pct": 10.0,
                "osl_mismatch_threshold_pct": 5.0,
                "osl_mismatch_max_tokens": 50.0,
            },
        });
        serde_json::from_value(serde_json::json!({
            "benchmark_id": "run-slices", "artifact_dir": "/tmp/not-created",
            "cfg": cfg,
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
    };
    let summary_on = serde_json::json!({"enabled": true, "json": true, "csv": true});
    let sliced = serde_json::json!({"slice_duration_seconds": 1.5});

    let export = export_for_run(&run_with(serde_json::json!({}), summary_on.clone()))
        .expect("unsliced export config");
    assert!(!export.timeslice.json && !export.timeslice.csv);

    let export = export_for_run(&run_with(sliced.clone(), summary_on)).expect("sliced");
    assert!(export.timeslice.json && export.timeslice.csv);

    // Python's timeslice JSON inherits the summary-JSON gate; its CSV does not.
    let summary_json_off = serde_json::json!({"enabled": true, "json": false, "csv": true});
    let export = export_for_run(&run_with(sliced, summary_json_off)).expect("json off");
    assert!(!export.timeslice.json && export.timeslice.csv);
}

#[test]
fn export_for_run_enables_accuracy_file_sinks() {
    // Accuracy mode enables the CSV and JSONL sinks (the oracle activates
    // its own accuracy CSV exporter the same way).
    let run_with = |accuracy: Value| -> BenchmarkRun {
        let mut cfg = base_cfg(
            synthetic_ds(),
            serde_json::json!({"type": "http"}),
            rt(1, 1),
        );
        cfg["accuracy"] = accuracy;
        serde_json::from_value(serde_json::json!({
            "benchmark_id": "run-accuracy-sinks", "artifact_dir": "/tmp/not-created",
            "cfg": cfg,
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
    };

    let export = export_for_run(&run_with(serde_json::json!({
        "benchmark": "mmlu",
        "enable_cot": null,
        "grader": null,
        "n_shots": null,
        "system_prompt": null,
        "tasks": null,
        "verbose": false,
    })))
    .expect("accuracy export config");
    assert!(export.accuracy_csv.enabled);
    assert!(export.accuracy_jsonl.enabled);

    let export = export_for_run(&run_with(Value::Null)).expect("no accuracy block");
    assert!(!export.accuracy_csv.enabled);
    assert!(!export.accuracy_jsonl.enabled);
}

#[test]
fn export_for_run_projects_redacted_canonical_mlflow_params() {
    let mut cfg = base_cfg(
        synthetic_ds(),
        serde_json::json!({"type": "http"}),
        rt(1, 1),
    );
    cfg["models"] = serde_json::json!({
        "strategy": "round_robin",
        "items": [{"name": "model-a"}, {"name": "model-b"}],
    });
    cfg["endpoint"]["urls"] = serde_json::json!([
        "https://user:top-secret@first.example.test/v1?api_key=query-secret&region=us-west&token_count=64&api%5Fkey=encoded-secret#section",
        "http://second.example.test:8000?x-goog-signature=cloud-secret&model=keep-me",
    ]);
    cfg["endpoint"]["api_key"] = serde_json::json!("endpoint-secret");
    cfg["endpoint"]["headers"]["Authorization"] = serde_json::json!("Bearer header-secret");
    cfg["phases"] = serde_json::json!([
        {"exclude_from_results": false, "seamless": false,
            "name": "profiling",
            "kind": "warmup",
            "type": "concurrency",
            "concurrency": 2,
            "requests": 3,
        },
        {
            "name": "measure",
            "kind": "profiling",
            "type": "constant",
            "rate": 1e-7,
            "concurrency": 7,
            "requests": 42,
            "duration": 3.0,
            "exclude_from_results": false,
            "seamless": false,
        },
    ]);
    cfg["export"] = serde_json::json!({
            "visibility": {"dev_mode": false, "show_internal_metrics": false, "show_experimental_metrics": false},
        "genai_perf": {"enabled": false, "json": false, "csv": false},
        "console_txt": {
            "enabled": false,
            "width": 140,
            "title": "AIPerf",
            "metrics": {},
            "model_names": [],
            "usage_diff_threshold_pct": 10.0,
            "osl_mismatch_threshold_pct": 5.0,
            "osl_mismatch_max_tokens": 50.0,
        },
        "mlflow": {
            "enabled": true,
            "artifact_globs": [],
            "tracking_uri": "file:///tmp/mlruns",
            "tags": {},
            "params": {
                "custom.keep": "authored",
                "endpoint.type": "forged",
                "loadgen.request_count": "999",
            },
        },
    });
    let run: BenchmarkRun = serde_json::from_value(serde_json::json!({
        "benchmark_id": "run-mlflow-params",
        "artifact_dir": "/tmp/mlflow-artifacts",
        "cfg": cfg,
        "cli_command": "aiperf profile --api-key <redacted>",
        "label": "",
        "random_seed": null,
        "planned_replay_traces": [],
        "sweep_id": null,
        "trial": 0,
        "variation": null,
        "variables": {},
    }))
    .unwrap_or_else(|error| panic!("build typed run: {error}"));

    let export = export_for_run(&run).expect("export config with MLflow params");
    let expected = BTreeMap::from([
        (
            "aiperf.cli_command".to_owned(),
            "aiperf profile --api-key <redacted>".to_owned(),
        ),
        ("custom.keep".to_owned(), "authored".to_owned()),
        ("endpoint.models".to_owned(), "model-a,model-b".to_owned()),
        ("endpoint.type".to_owned(), "chat".to_owned()),
        (
            "endpoint.urls".to_owned(),
            "https://<redacted>@first.example.test/v1?api_key=<redacted>&region=us-west&token_count=64&api%5Fkey=<redacted>#section,http://second.example.test:8000?x-goog-signature=<redacted>&model=keep-me".to_owned(),
        ),
        ("loadgen.benchmark_duration".to_owned(), "3.0".to_owned()),
        ("loadgen.concurrency".to_owned(), "7".to_owned()),
        ("loadgen.request_count".to_owned(), "42".to_owned()),
        ("loadgen.request_rate".to_owned(), "1e-07".to_owned()),
        (
            "output.artifact_directory".to_owned(),
            "/tmp/mlflow-artifacts".to_owned(),
        ),
        ("timing.mode".to_owned(), "constant".to_owned()),
    ]);
    assert_eq!(export.mlflow.params, expected);

    let keys = export.mlflow.params.keys().cloned().collect::<Vec<_>>();
    let mut sorted_keys = keys.clone();
    sorted_keys.sort();
    assert_eq!(keys, sorted_keys, "MLflow parameter order must be stable");
    let serialized = serde_json::to_string(&export.mlflow.params)
        .expect("serialize deterministic MLflow parameters");
    assert_eq!(
        serialized,
        serde_json::to_string(&expected).expect("serialize expected MLflow parameters")
    );
    for secret in [
        "top-secret",
        "query-secret",
        "encoded-secret",
        "cloud-secret",
        "endpoint-secret",
        "header-secret",
        "forged",
        "999",
    ] {
        assert!(
            !serialized.contains(secret),
            "secret or overridden canonical value leaked into MLflow params: {secret}"
        );
    }
    assert!(serialized.contains("region=us-west"));
    assert!(serialized.contains("token_count=64"));
    assert!(serialized.contains("model=keep-me"));
}

#[test]
fn export_for_run_redacts_protocol_cli_command_in_mlflow_params() {
    let mut cfg = base_cfg(
        synthetic_ds(),
        serde_json::json!({"type": "http"}),
        rt(1, 1),
    );
    cfg["export"] = serde_json::json!({
            "visibility": {"dev_mode": false, "show_internal_metrics": false, "show_experimental_metrics": false},
        "genai_perf": {"enabled": false, "json": false, "csv": false},
        "console_txt": {
            "enabled": false,
            "width": 140,
            "title": "AIPerf",
            "metrics": {},
            "model_names": [],
            "usage_diff_threshold_pct": 10.0,
            "osl_mismatch_threshold_pct": 5.0,
            "osl_mismatch_max_tokens": 50.0,
        },
        "mlflow": {
            "enabled": true,
            "artifact_globs": [],
            "tracking_uri": "file:///tmp/mlruns",
            "tags": {},
            "params": {},
        },
    });
    let run: BenchmarkRun = serde_json::from_value(serde_json::json!({
        "benchmark_id": "protocol-command-redaction",
        "artifact_dir": "/tmp/mlflow-artifacts",
        "cfg": cfg,
        "cli_command": concat!(
            "aiperf profile --api-key api-secret --auth-token=auth-secret ",
            "--token token-secret --header \"Authorization: Bearer header-secret\" ",
            "--header X-Api-Key:key-secret --url ",
            "https://bucket.test/input?X-Amz-Signature=signed-url-secret&keep=yes#source ",
            "--tokenizer builtin --token-count 64"
        ),
        "label": "",
        "random_seed": null,
        "planned_replay_traces": [],
        "sweep_id": null,
        "trial": 0,
        "variation": null,
        "variables": {},
    }))
    .unwrap_or_else(|error| panic!("build typed run: {error}"));

    let export = export_for_run(&run).expect("project MLflow params");
    let command = export
        .mlflow
        .params
        .get("aiperf.cli_command")
        .expect("canonical MLflow command parameter");
    for secret in [
        "api-secret",
        "auth-secret",
        "token-secret",
        "header-secret",
        "key-secret",
        "signed-url-secret",
    ] {
        assert!(
            !command.contains(secret),
            "protocol secret leaked: {secret}"
        );
    }
    assert!(command.contains("--tokenizer builtin"));
    assert!(command.contains("--token-count 64"));
    assert!(command.contains("X-Amz-Signature=<redacted>&keep=yes#source"));
}

#[test]
fn mlflow_url_params_redact_sensitive_query_names_without_normalizing_others() {
    let url = "https://example.test/v1?token=token-secret&secret=secret-value&\
               api+key=plus-secret&access%5Ftoken=encoded-token&\
               token_count=2048&monkey=banana&to-ken=keep-one&\
               api__key=keep-two&x_amz_signature=keep-three&\
               aws_access_key_id=keep-four&&flag#fragment";
    assert_eq!(
        aiperf_core::model::exchange::redact::redact_url(url),
        "https://example.test/v1?token=<redacted>&secret=<redacted>&\
         api+key=<redacted>&access%5Ftoken=<redacted>&\
         token_count=2048&monkey=banana&to-ken=keep-one&\
         api__key=keep-two&x_amz_signature=keep-three&\
         aws_access_key_id=keep-four&&flag#fragment"
    );
}

#[test]
fn mlflow_float_params_match_python_string_spelling() {
    for (value, expected) in [
        (3.0, "3.0"),
        (-0.0, "-0.0"),
        (0.0001, "0.0001"),
        (1e-7, "1e-07"),
        (1e15, "1000000000000000.0"),
        (1e16, "1e+16"),
        (1e20, "1e+20"),
        (-2.5e-9, "-2.5e-09"),
    ] {
        assert_eq!(float_str(value), expected, "value {value}");
    }
}

#[test]
fn mlflow_phase_params_cover_every_timing_mode_and_optional_value() {
    let cases = [
        (
            serde_json::json!({"exclude_from_results": false, "seamless": false,
                "name": "profiling",
                "type": "concurrency",
                "concurrency": 9,
            }),
            "concurrency",
            Some("9"),
            None,
        ),
        (
            serde_json::json!({"exclude_from_results": false, "seamless": false,
                "name": "profiling",
                "type": "poisson",
                "rate": 4.25,
                "concurrency": null,
            }),
            "poisson",
            None,
            Some("4.25"),
        ),
        (
            serde_json::json!({"exclude_from_results": false, "seamless": false,
                "name": "profiling",
                "type": "gamma",
                "rate": 5.5,
                "concurrency": 6,
                "smoothness": 0.8,
            }),
            "gamma",
            Some("6"),
            Some("5.5"),
        ),
        (
            serde_json::json!({"exclude_from_results": false, "seamless": false,
                "name": "profiling",
                "type": "constant",
                "rate": 6.5,
                "rate_series": {
                    "points": [
                        {"time_s": 0.0, "qps": 6.5},
                        {"time_s": 10.0, "qps": 8.0},
                    ],
                },
                "concurrency": 12,
            }),
            "constant",
            Some("12"),
            Some("6.5"),
        ),
        (
            serde_json::json!({"exclude_from_results": false, "seamless": false,
                "name": "profiling",
                "type": "user_centric",
                "rate": 1.25,
                "users": 4,
                "concurrency": null,
            }),
            "user_centric",
            None,
            Some("1.25"),
        ),
        (
            serde_json::json!({"exclude_from_results": false, "seamless": false,
                "name": "profiling",
                "type": "fixed_schedule",
                "auto_offset": true,
            }),
            "fixed_schedule",
            None,
            None,
        ),
    ];

    for (phase, expected_mode, expected_concurrency, expected_rate) in cases {
        let mut run = run(
            synthetic_ds(),
            serde_json::json!({"type": "http"}),
            rt(1, 1),
        );
        run.cfg.phases = Some(vec![
            serde_json::from_value(phase).expect("decode phase test case"),
        ]);
        let params = export_for_run(&run)
            .expect("export phase test case")
            .mlflow
            .params;
        assert_eq!(
            params.get("timing.mode").map(String::as_str),
            Some(expected_mode)
        );
        assert_eq!(
            params.get("loadgen.concurrency").map(String::as_str),
            expected_concurrency,
            "concurrency projection for {expected_mode}"
        );
        assert_eq!(
            params.get("loadgen.request_rate").map(String::as_str),
            expected_rate,
            "request-rate projection for {expected_mode}"
        );
        assert!(
            !params.contains_key("loadgen.request_count"),
            "absent request bound for {expected_mode}"
        );
        assert!(
            !params.contains_key("loadgen.benchmark_duration"),
            "absent duration bound for {expected_mode}"
        );
    }
}

#[test]
fn export_for_run_emits_typed_agentx_provenance() {
    for scenario in [
        aiperf_core::model::report::agentx_provenance::AGENTX_SCENARIO,
        aiperf_core::model::report::agentx_provenance::AGENTX_PRESET_SCENARIO,
    ] {
        assert_export_emits_typed_agentx_provenance(scenario);
    }
}

fn assert_export_emits_typed_agentx_provenance(scenario: &str) {
    let dataset = serde_json::json!({
        "type": "public",
        "name": "semianalysis_cc_traces_weka_062126",
        "format": "weka_trace",
        "source": {
            "dataset": "semianalysisai/cc-traces-weka-062126",
            "subset": "default",
            "split": "train",
            "revision": "23f152f6f0f9399a85901b89a6458def0ef16729"
        },
        "sampling": "sequential",
        "entries": 393,
        "synthesis": {
            "max_context_length": 128000,
            "allow_dataset_wrap": false
        },
        "cache_bust": {"target": "first_turn_prefix"},
        "options": {"tool_shaped_messages": true}
    });
    let mut cfg = base_cfg(dataset, serde_json::json!({"type": "http"}), rt(1, 1));
    cfg["scenario"] = serde_json::json!(scenario);
    cfg["system_idle_gap_cap_seconds"] = serde_json::json!(10.0);
    cfg["metadata"] = serde_json::json!({
        "hardware": "B200",
        "endpoint_placement": "remote"
    });
    cfg["models"] = serde_json::json!({
        "strategy": "round_robin",
        "items": [{"name": "agent-model"}]
    });
    cfg["phases"][0]["kind"] = serde_json::json!("profiling");
    cfg["phases"][0]["duration"] = serde_json::json!(1800.0);
    cfg["phases"][0]["timing_mode"] = serde_json::json!("agentic_replay");
    cfg["phases"][0]["warmup_requests_per_lane"] = serde_json::json!(10);
    cfg["artifacts"] = serde_json::json!({
        "trace": false,
        "inputs_path": "inputs.json",
        "records_path": "profile_export.jsonl"
    });
    let run: BenchmarkRun = serde_json::from_value(serde_json::json!({
        "benchmark_id": "run-agentx",
        "artifact_dir": "/tmp/not-created",
        "cfg": cfg,
        "cli_command": concat!(
            "aiperf profile --api-key super-secret --hf-token=hf-secret ",
            "--url 'https://bucket.test/input?",
            "X-Amz-Signature=signed-url-secret&keep=yes#source' ",
            "--url \"https://bucket.test/encoded?",
            "X%2dAmz%2dSignature=encoded-url-secret&region=us-west#fragment\""
        ),
        "label": "",
        "random_seed": 20260707,
        "planned_replay_traces": [],
        "sweep_id": null,
        "trial": 0,
        "variation": null,
        "variables": {}
    }))
    .unwrap_or_else(|error| panic!("build typed AgentX run: {error}"));

    let export = export_for_run(&run).expect("export AgentX run");
    let run_info = export
        .genai_perf
        .envelope
        .run_info
        .expect("run_info envelope");
    let provenance = &run_info["agentx"];
    let decoded =
        aiperf_core::model::report::agentx_provenance::AgentxProvenance::from_run_info(&run_info)
            .expect("typed run-info adapter decodes");
    assert_eq!(decoded.schema_version, "agentx-provenance-v1");
    assert!(decoded.evidence_only);
    assert_eq!(provenance["schema_version"], "agentx-provenance-v1");
    assert_eq!(provenance["scenario"], scenario);
    assert!(provenance["native_submission_valid"].is_null());
    assert_eq!(provenance["evidence_only"], true);
    assert_eq!(provenance["scenario_locks_valid"], serde_json::Value::Null);
    assert_eq!(
        provenance["dataset"]["hf_dataset"],
        "semianalysisai/cc-traces-weka-062126"
    );
    assert_eq!(
        provenance["dataset"]["hf_revision"],
        "23f152f6f0f9399a85901b89a6458def0ef16729"
    );
    assert_eq!(provenance["dataset"]["hf_subset"], "default");
    assert_eq!(provenance["dataset"]["hf_split"], "train");
    assert!(provenance["dataset"]["entries_actual"].is_null());
    assert!(provenance["dataset"]["distinct_traces"].is_null());
    assert!(provenance["dataset"]["sampler"].is_null());
    assert!(provenance["dataset"]["dataset_wrap_used"].is_null());
    let reasons = provenance["native_submission_invalid_reasons"]
        .as_array()
        .expect("unavailable identity reasons");
    for reason in [
        "actual_entry_count_unavailable",
        "distinct_trace_count_unavailable",
        "sampler_identity_unavailable",
        "dataset_wrap_usage_unavailable",
    ] {
        assert!(reasons.iter().any(|value| value == reason));
    }
    assert_eq!(provenance["dataset"]["variant"], "full_context");
    assert_eq!(provenance["dataset"]["tool_shaped_messages"], true);
    assert_eq!(provenance["replay"]["assistant_response_mode"], "recorded");
    assert_eq!(provenance["replay"]["execution_variant"], "unresolved");
    assert!(
        provenance["native_submission_invalid_reasons"]
            .as_array()
            .is_some_and(|reasons| reasons
                .iter()
                .any(|reason| { reason == "execution_variant_unavailable" }))
    );
    assert_eq!(
        provenance["replay"]["cache_bust_target"],
        "first_turn_prefix"
    );
    assert_eq!(provenance["timing"]["random_seed"], 20260707);
    assert_eq!(provenance["timing"]["profile_duration_seconds"], 1800.0);
    assert_eq!(provenance["timing"]["warmup_requests_per_lane"], 10);
    assert_eq!(provenance["timeouts"]["request_timeout_seconds"], 21600.0);
    assert_eq!(provenance["hardware"], "B200");
    assert_eq!(provenance["endpoint_placement"], "remote");
    assert_eq!(provenance["models"], serde_json::json!(["agent-model"]));
    assert!(provenance["topology"].as_str().is_some());
    assert_eq!(provenance["active_lanes"], 1);
    assert!(
        provenance["config_digest"]
            .as_str()
            .is_some_and(|digest| digest.starts_with("sha256:"))
    );
    assert_eq!(
        provenance["command"],
        concat!(
            "aiperf profile --api-key <redacted> --hf-token=<redacted> ",
            "--url 'https://bucket.test/input?",
            "X-Amz-Signature=<redacted>&keep=yes#source' ",
            "--url \"https://bucket.test/encoded?",
            "X%2dAmz%2dSignature=<redacted>&region=us-west#fragment\""
        )
    );
    assert_eq!(
        run_info["cli_command"],
        concat!(
            "aiperf profile --api-key <redacted> --hf-token=<redacted> ",
            "--url 'https://bucket.test/input?",
            "X-Amz-Signature=<redacted>&keep=yes#source' ",
            "--url \"https://bucket.test/encoded?",
            "X%2dAmz%2dSignature=<redacted>&region=us-west#fragment\""
        )
    );
}
