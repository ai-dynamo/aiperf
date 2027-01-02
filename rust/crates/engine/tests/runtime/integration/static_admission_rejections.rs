// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The accept/reject set of `Coordinator::validate_run_static`.
//!
//! Every case below is a run the admission seam must refuse, paired with the
//! diagnostic it must produce. The table pins the seam's behavior so a change
//! to how admission is organized (for example resolving omitted dataset
//! formats once, or reusing a composed loader registry) cannot quietly stop
//! rejecting a run it must reject.
//!
//! The format-scoped cases are the important ones: an omitted file format is
//! resolved during admission, and the guards that bind only an explicitly set
//! format must still run against the resolved config.

use aiperf_core::config::model::BenchmarkRun;
use aiperf_engine::runtime::application::Application;
use aiperf_workloads::static_validation::RunRole;
use serde_json::{Value, json};

/// A valid baseline run: one synthetic dataset, one valid gamma phase.
fn baseline() -> Value {
    json!({
        "benchmark_id": "admission-rejections",
        "artifact_dir": "/tmp/aiperf-admission-rejections",
        "cfg": {
            "models": {"strategy": "round_robin", "items": [{"name": "model"}]},
            "transport": {"type": "http"},
            "endpoint": {
                "type": "chat", "urls": ["http://127.0.0.1:9"],
                "url_strategy": "round_robin", "streaming": true,
                "use_legacy_max_tokens": false, "use_server_token_count": false,
                "per_chunk_usage": false, "timeout_seconds": 21600.0,
                "connection_reuse": "pooled", "ssl_verify": true,
                "connection_limit": 2500, "keepalive_timeout": 300.0,
                "download_video_content": false, "polling_interval_seconds": 0.1,
                "extra": {}, "headers": {}, "http2": false,
                "wait_for_model_timeout": 0.0, "wait_for_model_interval": 5.0,
                "wait_for_model_mode": "inference", "proxy_from_env": false
            },
            "datasets": [{
                "prompts": {
                    "batch_size": 1,
                    "isl": {"mean": 550.0, "stddev": 0.0},
                    "random_corpus_style": "vllm"
                },
                "sampling": "sequential",
                "turn_delay_ratio": 1.0,
                "type": "synthetic"
            }],
            "phases": [{
                "exclude_from_results": false, "seamless": false,
                "name": "profiling", "kind": "profiling", "type": "gamma",
                "rate": 5.0, "requests": 2, "smoothness": 1.0
            }]
        },
        "cli_command": null, "label": "", "random_seed": 1,
        "planned_replay_traces": [], "sweep_id": null,
        "trial": 0, "variation": null, "variables": {}
    })
}

/// Decode one run and assert admission refuses it with `expected`.
fn assert_rejected(label: &str, run: Value, expected: &str) {
    let run: BenchmarkRun = serde_json::from_value(run)
        .unwrap_or_else(|error| panic!("{label}: run must decode: {error}"));
    let application =
        Application::stock(format!("blake3:{}", "a".repeat(64))).expect("stock application");
    let error = application
        .validate_run_static(&run, RunRole::InitialPython)
        .expect_err(&format!("{label}: admission must refuse this run"));
    let message = format!("{error:#}");
    assert!(
        message.contains(expected),
        "{label}: expected diagnostic containing {expected:?}, got {message:?}"
    );
}

/// A linked format whose accepted hint overlaps a stock graph row shape.
struct CustomHintLoader(std::sync::Arc<dyn aiperf_workloads::dataset::DatasetLoader>);

#[async_trait::async_trait]
impl aiperf_workloads::dataset::DatasetLoader for CustomHintLoader {
    fn name(&self) -> &str {
        "custom_trace"
    }

    fn can_load(&self, probe: &aiperf_workloads::dataset::DatasetProbe) -> bool {
        probe.value.as_ref().is_some_and(|value| {
            value.get("type").and_then(Value::as_str) == Some(self.name())
                && value.get("text").is_some_and(Value::is_string)
        })
    }

    async fn load(
        &self,
        config: &aiperf_workloads::dataset::LoadConfig,
    ) -> aiperf_workloads::dataset::Result<Vec<aiperf_workloads::dataset::RawRow>> {
        use aiperf_workloads::dataset::{DatasetError, DatasetSource};
        let values = aiperf_workloads::dataset::loader::jsonl_rows(&config.source)?
            .into_iter()
            .map(|row| {
                if row.value.get("type").and_then(Value::as_str) != Some(self.name()) {
                    return Err(DatasetError::Validation("expected custom_trace row".into()));
                }
                let text = row
                    .value
                    .get("text")
                    .and_then(Value::as_str)
                    .ok_or_else(|| DatasetError::Validation("custom_trace requires text".into()))?;
                // The custom format owns its metadata; the paired single-turn
                // parser consumes only its normalized inference text.
                Ok(json!({"text": text}))
            })
            .collect::<aiperf_workloads::dataset::Result<Vec<_>>>()?;
        let mut normalized = config.clone();
        normalized.source = DatasetSource::Inline(Value::Array(values));
        self.0.load(&normalized).await
    }
}

struct CustomHintRegistryFactory;

impl aiperf_engine::runtime::extensions::AIPerfRegistryFactory for CustomHintRegistryFactory {
    fn build(
        &self,
    ) -> Result<
        aiperf_engine::runtime::extensions::AIPerfRegistry,
        aiperf_engine::runtime::extensions::ExtensionError,
    > {
        use aiperf_engine::runtime::extensions::BuiltinAIPerfRegistryFactory;
        use aiperf_workloads::dataset::loaders::DatasetFormatRegistration;
        let mut registry = aiperf_engine::runtime::extensions::AIPerfRegistryFactory::build(
            &BuiltinAIPerfRegistryFactory,
        )?;
        let single_turn = registry.dataset_formats().get("single_turn")?.clone();
        registry
            .dataset_formats_mut()
            .register(DatasetFormatRegistration::new(
                std::sync::Arc::new(CustomHintLoader(single_turn.loader)),
                single_turn.composer,
            ))?;
        let projection = registry
            .dataset_formats()
            .option_capability_projection("custom_trace")?;
        registry.register_option_capability_projection(projection)?;
        Ok(registry)
    }
}

#[tokio::test]
async fn inline_custom_hint_uses_the_frozen_registry_at_selection_and_public_admission() {
    use aiperf_core::protocol::sidecar_input::BuiltinRunnerSidecarInputAdapterResolver;
    use aiperf_engine::runtime::execution_factories::native_execution_factories;
    use aiperf_workloads::input::dataset_input::BuiltinRunnerDatasetInputAdapterResolver;
    use aiperf_workloads::input::graph_input::BuiltinRunnerGraphInputAdapterResolver;
    use std::sync::Arc;

    let custom = Application::new(
        format!("blake3:{}", "a".repeat(64)),
        &CustomHintRegistryFactory,
        native_execution_factories(),
        Arc::new(BuiltinRunnerGraphInputAdapterResolver::new()),
        Arc::new(BuiltinRunnerDatasetInputAdapterResolver::new()),
        Arc::new(BuiltinRunnerSidecarInputAdapterResolver::new()),
    )
    .expect("custom application");
    let stock =
        Application::stock(format!("blake3:{}", "a".repeat(64))).expect("stock application");
    let parent = tempfile::tempdir().expect("artifact parent");
    let mut authored = baseline();
    authored["artifact_dir"] = json!(parent.path().join("not-created"));
    // Leave the replay engine unset: an explicit graph selector would override
    // the registry-based auto-selection that this custom hint must exercise.
    authored["cfg"]["datasets"] = json!([{
        "type":"file", "sampling":"sequential", "options":{},
        "records":[{
            "type":"custom_trace", "text":"hello", "session_id":"s", "round_index":0,
            "input_tokens_total":1, "prefix_tokens":0, "newly_append_tokens":1,
            "timing_events":[]
        }]
    }]);
    let mut run: BenchmarkRun = serde_json::from_value(authored).expect("inline run");
    let selected = custom
        .product_registry()
        .validate_selection_for_run(&run)
        .expect("registered custom hint selects its linear workload");
    assert_eq!(selected.workload_id(), "scheduled");
    let aiperf_core::config::model::dataset::Dataset::File(file) =
        &run.cfg.datasets.as_ref().unwrap()[0]
    else {
        panic!("file dataset")
    };
    let records =
        serde_json::from_str(file.records.as_ref().unwrap().get()).expect("custom records");
    let rows = custom
        .product_registry()
        .dataset_formats()
        .get("custom_trace")
        .unwrap()
        .loader
        .load(&aiperf_workloads::dataset::LoadConfig::new(
            aiperf_workloads::dataset::DatasetSource::Inline(records),
        ))
        .await
        .expect("the registered loader really accepts its custom row");
    assert_eq!(rows.len(), 1);
    custom
        .validate_run_static(&run, RunRole::InitialPython)
        .expect("public admission preserves the custom composition");
    let stock_selection = stock
        .product_registry()
        .validate_selection_for_run(&run)
        .expect("without the custom registration the structural graph route applies");
    assert_eq!(stock_selection.workload_id(), "graph");
    let aiperf_core::config::model::dataset::Dataset::File(file) =
        &mut run.cfg.datasets.as_mut().unwrap()[0]
    else {
        panic!("file dataset")
    };
    assert!(file.format.is_none(), "admission must not mutate authoring");
    file.format = Some("custom_trace".to_owned());
    custom
        .validate_run_static(&run, RunRole::InitialPython)
        .expect("explicit custom format is registered");
    let error = stock
        .validate_run_static(&run, RunRole::InitialPython)
        .expect_err("an explicit unavailable format must fail closed");
    assert!(format!("{error:#}").contains("custom_trace"), "{error:#}");
    assert!(
        !run.artifact_dir.exists(),
        "static admission creates no artifacts"
    );
}

#[test]
fn graph_fixed_schedule_offsets_and_ramps_fail_at_static_admission() {
    for (field, value, expected) in [
        ("start_offset", json!(5), "start_offset/end_offset"),
        ("end_offset", json!(5), "start_offset/end_offset"),
        (
            "concurrency_ramp",
            json!({"duration": 5.0, "strategy": "linear"}),
            "do not accept ramps",
        ),
        (
            "prefill_ramp",
            json!({"duration": 5.0, "strategy": "linear"}),
            "do not accept ramps",
        ),
        (
            "rate_ramp",
            json!({"duration": 5.0, "strategy": "linear"}),
            "do not accept ramps",
        ),
    ] {
        let mut run = baseline();
        run["cfg"]["datasets"] = json!([{
            "type": "file", "format": "weka_trace", "path": "/unopened-trace.jsonl",
            "sampling": "sequential", "options": {}
        }]);
        run["cfg"]["phases"][0] = json!({
            "name": "profiling", "kind": "profiling", "exclude_from_results": false,
            "seamless": false, "requests": 2, "type": "fixed_schedule", "auto_offset": false
        });
        run["cfg"]["phases"][0][field] = value;
        assert_rejected(field, run, expected);
    }
}

#[test]
fn admission_rejections_are_unchanged() {
    let application =
        Application::stock(format!("blake3:{}", "a".repeat(64))).expect("stock application");
    let valid: BenchmarkRun = serde_json::from_value(baseline()).expect("baseline run decodes");
    application
        .validate_run_static(&valid, RunRole::InitialPython)
        .expect("baseline run is admitted");

    // Role: an initial Python request may not carry planned replay traces.
    let mut run = baseline();
    run["planned_replay_traces"] = json!([{
        "worker_group_id": 0,
        "template_trace_id": null,
        "trajectory_id": "trajectory-a",
        "trace_id": "trace-a"
    }]);
    assert_rejected(
        "role",
        run,
        "run.planned_replay_traces must be empty on an initial Python request",
    );

    // Run envelope: identity and resource are required.
    let mut run = baseline();
    run["benchmark_id"] = json!(" ");
    assert_rejected(
        "run_outer_identity",
        run,
        "run.benchmark_id cannot be empty",
    );

    let mut run = baseline();
    run["artifact_dir"] = json!("");
    assert_rejected(
        "run_outer_artifact_dir",
        run,
        "run.artifact_dir cannot be empty",
    );

    // Config cross-field: a gamma phase needs a positive finite shape.
    let mut run = baseline();
    run["cfg"]["phases"][0]["smoothness"] = json!(0.0);
    assert_rejected(
        "config_gamma_shape",
        run,
        "smoothness must be finite and greater than 0",
    );

    // Config cross-field: an endpoint needs at least one URL.
    let mut run = baseline();
    run["cfg"]["endpoint"]["urls"] = json!([]);
    assert_rejected(
        "config_endpoint_urls",
        run,
        "urls must contain at least one",
    );

    // Config cross-field: a phase name must match the artifact-path pattern.
    let mut run = baseline();
    run["cfg"]["phases"][0]["name"] = json!("1bad name");
    assert_rejected(
        "config_phase_name",
        run,
        "must match pattern '^[A-Za-z_][A-Za-z0-9_-]*$'",
    );
}

/// An omitted file format is resolved during admission, and the guards that
/// bind only an explicitly set format must run against the resolved config.
/// A run that is accepted unresolved must still be rejected once the probe
/// identifies the format.
#[test]
fn resolved_format_guards_still_bind() {
    let directory = tempfile::tempdir().expect("temporary root");
    let trace = directory.path().join("trace.json");
    // A minimal record the Weka detector recognizes.
    std::fs::write(
        &trace,
        r#"{"id":"s","models":[],"block_size":64,"hash_id_scope":"local","requests":[]}"#,
    )
    .expect("weka fixture");

    let mut run = baseline();
    run["cfg"]["datasets"] = json!([{
        "type": "file",
        "path": trace,
        "sampling": "sequential",
        "options": {}
    }]);
    // The run is admitted with the detected format and no extra options.
    let accepted: BenchmarkRun = serde_json::from_value(run.clone()).expect("run decodes");
    let application =
        Application::stock(format!("blake3:{}", "a".repeat(64))).expect("stock application");
    application
        .validate_run_static(&accepted, RunRole::InitialPython)
        .expect("a weka trace with no extra options is admitted");

    // An unsupported WEKA loader option is invisible while the format is
    // unset; the resolved-format re-validation must still refuse it.
    run["cfg"]["datasets"][0]["options"] = json!({"bogus_option": 1});
    assert_rejected(
        "resolved_weka_option",
        run,
        "unsupported WEKA loader option \"bogus_option\"",
    );
}

/// `finite_replay` requires a weka_trace dataset on the trajectory replay engine. A run whose
/// format stays unresolved must be refused after the resolution attempt.
#[test]
fn finite_replay_resolution_guard_still_binds() {
    let directory = tempfile::tempdir().expect("temporary root");
    let missing = directory.path().join("not-there.jsonl");
    let mut run = baseline();
    run["cfg"]["finite_replay"] = json!(true);
    run["cfg"]["datasets"] = json!([{
        "type": "file",
        "path": missing,
        "sampling": "sequential",
        "options": {}
    }]);
    assert_rejected(
        "finite_replay_unresolved",
        run,
        "finite_replay requires a weka_trace dataset on the trajectory replay engine",
    );
}

/// A protocol-v2 public dataset is admitted by `format`, not by its catalog
/// name. `max_context_length` is only consumed by the recorded Weka-style
/// compilers, so a Weka-looking public name routed to `aiperf_trace` — whose
/// compiler ignores the value — must be refused at admission instead of
/// running with the filter silently dropped. The same cap on a genuinely
/// consuming format is still admitted.
#[test]
fn public_max_context_length_requires_a_consuming_format() {
    let mut run = baseline();
    run["cfg"]["datasets"] = json!([{
        "type": "public",
        "name": "review-weka",
        "format": "aiperf_trace",
        "source": {"type": "url", "url": "https://example.invalid/trace.jsonl"},
        "options": {},
        "sampling": "sequential",
        "synthesis": {"max_context_length": 1}
    }]);
    assert_rejected(
        "public_aiperf_trace_cap",
        run.clone(),
        "got public dataset review-weka with format aiperf_trace",
    );

    // Control: the same name and cap on a format that does consume it.
    run["cfg"]["datasets"][0]["format"] = json!("weka_trace");
    let accepted: BenchmarkRun = serde_json::from_value(run).expect("control run decodes");
    let application =
        Application::stock(format!("blake3:{}", "a".repeat(64))).expect("stock application");
    application
        .validate_run_static(&accepted, RunRole::InitialPython)
        .expect("a Weka public dataset with a consuming format is admitted");
}
