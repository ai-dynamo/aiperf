// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tests for the parent module.

use aiperf_core::config::failure::OnFailure;
use aiperf_core::protocol::protocol_dto::{MetricsSpec, ModelsSpec};
use aiperf_core::tokenizers::TiktokenTokenizer;
use aiperf_workloads::multiturn::PreparedEndpointTableResolver;
use aiperf_workloads::plan::CanonicalSidecarPlan;
use serde_json::json;

use super::*;

#[cfg(feature = "grpc")]
#[test]
fn raw_token_grpc_defaults_admit_known_input_without_text_tokenization() {
    use aiperf_core::clock::SimClock;
    use aiperf_core::endpoints::RawEndpointConfig;
    use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
    use aiperf_core::model::exchange::dispatch::RequestObserver;
    use aiperf_core::model::exchange::measure::ConnectionReuseStrategy;
    use aiperf_core::model::metrics::MetricsConfig;
    use aiperf_core::model::report::metric_tag::MetricTagId;
    use aiperf_core::registry::EndpointId;
    use aiperf_results::metrics::observer::NativeMetricsObserver;

    let registry = aiperf_core::endpoints::registry::EndpointRegistry::builtin().unwrap();
    let endpoint_id = EndpointId::new("sglang_runtime_v1_generate").unwrap();
    let descriptor = registry.resolve_factory(&endpoint_id).unwrap().descriptor();
    assert!(!descriptor.tokenizes_input);
    assert!(descriptor.requires_raw_token_ids);
    let plan = aiperf_workloads::scheduling::endpoint_plan::CanonicalEndpointPlan::Prepared(
        Arc::new(vec![ValidatedEndpointProfileV2 {
            profile_id: "default".into(),
            endpoint_id,
            config: RawEndpointConfig {
                streaming: true,
                ..RawEndpointConfig::default()
            },
            connection_reuse: ConnectionReuseStrategy::Pooled,
            client: Default::default(),
            session_header: None,
        }]),
    );
    let clock = Rc::new(SimClock::new());
    let observer = NativeMetricsObserver::new(
        clock.clone(),
        0,
        MetricsConfig {
            run_capabilities: plan.run_capabilities(false, &registry).unwrap(),
            ..MetricsConfig::default()
        },
    );
    let uuid = uuid::Uuid::from_u128(2630);
    let ids = [101, 102, 103, 104];
    observer.on_arrival(uuid, 0, ids.len(), 3);
    // gRPC currently relies on pure-profile bootstrap defaults rather than
    // a selected-request eligibility callback (mixed narrowing).
    observer.on_admit(uuid, 0, 0);
    observer.on_output_tokens(uuid, 10_000_000, 3);
    clock.advance_to(100_000_000);
    observer.on_terminal(uuid, ReplayTerminalStatus::Completed);
    let collection = observer.finish_with_records();
    assert_eq!(collection.records[0].1.tokens.input, Some(4));
    assert_eq!(
        collection
            .summary
            .finite_value(MetricTagId::TotalInputSequenceLength),
        Some(4.0)
    );
}

/// Streamable artifacts do not disqualify exact-fold, `inputs.json` included: it is
/// always generated up front, and Parquet always streams through the lane.
#[test]
fn exact_fold_gate_accepts_streamed_artifacts_and_rejects_retained_ones() {
    use aiperf_core::protocol::protocol_dto::ArtifactSpec;

    let eligible = |artifacts: &ArtifactSpec| {
        exact_fold_eligible(ExactFoldInputs {
            sketch_mode: false,
            shardable: false,
            is_distributed: false,
            has_accuracy: false,
            wants_adaptive_record: false,
            live_demand: None,
            wants_per_record_artifacts: wants_per_record_artifacts(artifacts),
        })
    };

    // No artifacts require retention.
    assert!(eligible(&ArtifactSpec::default()));

    // The lane streams records, raw data, and CSV; per-record OTLP folds at
    // completion and does not participate in this gate.
    let streamed = ArtifactSpec {
        records_path: Some("profile_export.jsonl".into()),
        raw_path: Some("profile_export_raw.jsonl".into()),
        records_csv_path: Some("profile_export_records.csv".into()),
        trace: true,
        ..ArtifactSpec::default()
    };
    assert!(eligible(&streamed));

    // Parquet streams through the lane in every build (an ordinary dependency).
    let parquet = ArtifactSpec {
        records_parquet_path: Some("profile_export.parquet".into()),
        ..ArtifactSpec::default()
    };
    assert!(eligible(&parquet), "parquet streams through the lane");

    // outputs.json streams through the lane.
    let outputs = ArtifactSpec {
        outputs_path: Some("outputs.json".into()),
        ..ArtifactSpec::default()
    };
    assert!(eligible(&outputs), "outputs.json streams at completion");

    // inputs.json is always generated up front, so it never disqualifies.
    let inputs = ArtifactSpec {
        inputs_path: Some("inputs.json".into()),
        ..ArtifactSpec::default()
    };
    assert!(
        eligible(&inputs),
        "up-front inputs.json does not disqualify exact-fold"
    );
}

/// The exact-fold gate accepts a clean scheduled metrics run and rejects every
/// remaining disqualifier independently. Since the thread-per-core sharded
/// arm (`shardable`) is accepted, so a metrics-only sharded run selects
/// exact-fold. A distributed child (`is_distributed`) is likewise accepted for
/// a metrics-only run (it ships its folded store to the controller). A distributed run
/// that also wants an unstreamable per-record artifact rejects via
/// `wants_per_record_artifacts`. Graph datasets never reach this scheduled path.
#[test]
fn exact_fold_gate_accepts_clean_run_and_rejects_disqualifiers() {
    // A clean single-thread scheduled metrics-only run: every disqualifier false.
    let clean = ExactFoldInputs {
        sketch_mode: false,
        shardable: false,
        is_distributed: false,
        has_accuracy: false,
        wants_adaptive_record: false,
        live_demand: None,
        wants_per_record_artifacts: false,
    };
    assert!(
        exact_fold_eligible(clean),
        "a clean single-thread scheduled metrics-only run is eligible"
    );
    // Each disqualifier, toggled on in isolation, must reject the fold.
    assert!(
        !exact_fold_eligible(ExactFoldInputs {
            sketch_mode: true,
            ..clean
        }),
        "sketch mode has its own fold path"
    );
    // The thread-per-core sharded arm does not disqualify: a
    // metrics-only `workers > 1` run folds each shard into its own exact
    // accumulator with a LOCAL-dense fold ordinal and merges via `append_store`.
    assert!(
        exact_fold_eligible(ExactFoldInputs {
            shardable: true,
            ..clean
        }),
        "the sharded arm selects exact-fold (local-dense fold)"
    );
    // A metrics-only distributed child does not disqualify: it folds into
    // its own dense-LOCAL exact accumulator and ships the folded store to the
    // controller (`WorkerGroupMessage::StorePartition`), which appends every worker group's store.
    assert!(
        exact_fold_eligible(ExactFoldInputs {
            is_distributed: true,
            ..clean
        }),
        "a metrics-only distributed child selects exact-fold (store shipping)"
    );
    // An unstreamable per-record artifact keeps a distributed run on retention.
    assert!(
        !exact_fold_eligible(ExactFoldInputs {
            is_distributed: true,
            wants_per_record_artifacts: true,
            ..clean
        }),
        "distributed + per-record artifacts stays on retain (deferred)"
    );
    // Records, raw data, CSV, Parquet, and outputs stream and merge across shards.
    // `wants_per_record_artifacts` only flags the residual unstreamable case
    // (dataset analysis), which STILL rejects even when sharded because the
    // fold-and-drop path cannot derive it.
    assert!(
        !exact_fold_eligible(ExactFoldInputs {
            shardable: true,
            wants_per_record_artifacts: true,
            ..clean
        }),
        "an unstreamable output (dataset analysis) stays on retain even sharded"
    );
    assert!(
        !exact_fold_eligible(ExactFoldInputs {
            has_accuracy: true,
            ..clean
        }),
        "accuracy stays on the retain path"
    );
    assert!(
        !exact_fold_eligible(ExactFoldInputs {
            wants_adaptive_record: true,
            ..clean
        }),
        "adaptive samples retained records"
    );
    assert!(
        !exact_fold_eligible(ExactFoldInputs {
            live_demand: Some(crate::capture::execute::live_fanout::Demand::RETAINED),
            ..clean
        }),
        "a live consumer requiring RETAINED_RECORD disqualifies exact-fold"
    );
    assert!(
        !exact_fold_eligible(ExactFoldInputs {
            wants_per_record_artifacts: true,
            ..clean
        }),
        "per-record artifacts still read the retained records"
    );
}

/// The native OTLP live sink enqueues before fold/retention, so it has no
/// fold-ordering conflict and must never disqualify exact-fold on its own.
#[test]
fn native_otel_sink_alone_does_not_disqualify_exact_fold() {
    assert!(exact_fold_eligible(ExactFoldInputs {
        sketch_mode: false,
        shardable: false,
        is_distributed: false,
        has_accuracy: false,
        wants_adaptive_record: false,
        live_demand: None,
        wants_per_record_artifacts: false,
    }));
}

/// A metrics-only graph run and graph runs requesting streamable per-record
/// artifacts select exact-fold because [`RecordArtifactLane`] writes each row before
/// the fold drops it. Only sketch mode (its own bounded
/// fold, no store-merge path) keeps the run on retain. A bare
/// `inputs_path` — always present in the canonical direct config but never written by the graph
/// path — does NOT disqualify.
#[test]
fn graph_exact_fold_gate_streams_artifacts_and_rejects_sketch() {
    use aiperf_core::protocol::protocol_dto::ArtifactSpec;

    // The production graph caller wires none of the retain-forcing consumers:
    // wires NONE of the retain-forcing per-record consumers, so it feeds the shared
    // `exact_fold_eligible` gate `false` for them and `wants_per_record_artifacts`
    // The graph path never writes inputs.json.
    let graph_gate = |artifacts: &ArtifactSpec, sketch: bool| {
        exact_fold_eligible(ExactFoldInputs {
            sketch_mode: sketch,
            shardable: false,
            is_distributed: false,
            has_accuracy: false,
            wants_adaptive_record: false,
            live_demand: None,
            wants_per_record_artifacts: wants_per_record_artifacts(artifacts),
        })
    };

    // Metrics-only (no per-record file artifacts), not sketch → eligible.
    let metrics_only = ArtifactSpec::default();
    assert!(
        graph_gate(&metrics_only, false),
        "a metrics-only graph run is exact-fold-eligible"
    );

    // `inputs_path` is a no-op on the graph path (never written), so it must not
    // disqualify — otherwise every graph run (the direct config always sets it) would retain.
    assert!(
        graph_gate(
            &ArtifactSpec {
                inputs_path: Some("inputs.json".into()),
                ..ArtifactSpec::default()
            },
            false,
        ),
        "a bare inputs_path (never written on the graph path) does not disqualify"
    );

    // Sketch mode has its own bounded fold and no store-merge path → rejected.
    assert!(
        !graph_gate(&metrics_only, true),
        "sketch mode is not eligible for the graph exact-fold store path"
    );

    // Each streamable per-record artifact stays on exact-fold because the graph
    // fold-drop pass writes each row through the lane, Parquet included.
    for (label, artifacts) in [
        (
            "records_path",
            ArtifactSpec {
                records_path: Some("profile_export.jsonl".into()),
                ..ArtifactSpec::default()
            },
        ),
        (
            "records_csv_path",
            ArtifactSpec {
                records_csv_path: Some("profile_export_records.csv".into()),
                ..ArtifactSpec::default()
            },
        ),
        (
            "raw_path",
            ArtifactSpec {
                raw_path: Some("profile_export_raw.jsonl".into()),
                ..ArtifactSpec::default()
            },
        ),
        (
            "outputs_path",
            ArtifactSpec {
                outputs_path: Some("outputs.json".into()),
                ..ArtifactSpec::default()
            },
        ),
    ] {
        assert!(
            graph_gate(&artifacts, false),
            "a requested {label} now streams through the lane and stays on exact-fold"
        );
    }

    // Parquet streams through the lane in every build, so it stays on exact-fold.
    let with_parquet = ArtifactSpec {
        records_parquet_path: Some("profile_export.parquet".into()),
        ..ArtifactSpec::default()
    };
    assert!(
        graph_gate(&with_parquet, false),
        "the Parquet sidecar streams through the lane (exact-fold)"
    );
}

/// gate wiring: a run requesting records/raw/CSV/parquet/outputs (and no dataset
/// analysis) does NOT set `wants_per_record_artifacts`, so a `workers > 1` run with
/// every streamed artifact is exact-fold-eligible (the per-shard lanes + coordinator
/// concat handle them). Dataset analysis remains the only retain trigger.
#[test]
fn wants_per_record_artifacts_streamed_set_is_not_a_disqualifier() {
    use aiperf_core::protocol::protocol_dto::ArtifactSpec;

    let streamed = ArtifactSpec {
        records_path: Some(PathBuf::from("profile_export.jsonl")),
        raw_path: Some(PathBuf::from("profile_export_raw.jsonl")),
        records_csv_path: Some(PathBuf::from("profile_export_records.csv")),
        records_parquet_path: Some(PathBuf::from("profile_export.parquet")),
        outputs_path: Some(PathBuf::from("outputs.json")),
        inputs_path: Some(PathBuf::from("inputs.json")),
        trace: false,
        dataset_analysis_path: None,
        ..Default::default()
    };
    assert!(
        !wants_per_record_artifacts(&streamed),
        "records/raw/CSV/parquet/outputs stream+merge — not a disqualifier"
    );
    // Sharded runs remain eligible with all streamable artifacts.
    assert!(exact_fold_eligible(ExactFoldInputs {
        sketch_mode: false,
        shardable: true,
        is_distributed: false,
        has_accuracy: false,
        wants_adaptive_record: false,
        live_demand: None,
        wants_per_record_artifacts: wants_per_record_artifacts(&streamed),
    }));
    // Dataset analysis reads the retained records, so it still disqualifies.
    let analysis = ArtifactSpec {
        dataset_analysis_path: Some(PathBuf::from("dataset_analysis")),
        ..streamed
    };
    assert!(wants_per_record_artifacts(&analysis));
}

struct ViewRecordingSourceFactory<'a> {
    inner: PreparedNativeConversationSourceFactory<'a>,
    views: Rc<RefCell<Vec<aiperf_workloads::dataset::ResidentDatasetView>>>,
}

impl NativeConversationSourceFactory for ViewRecordingSourceFactory<'_> {
    fn build(
        &self,
        view: aiperf_workloads::dataset::ResidentDatasetView,
        model: String,
        default_output_tokens: usize,
        rng_root: RngRoot,
        tokenizer: Arc<dyn TextTokenizer>,
        sequential: bool,
        phase_draw_base: u64,
        cache_bust: Option<(
            &str,
            aiperf_core::model::exchange::cache_bust::CacheBustTarget,
        )>,
    ) -> Result<Box<dyn ConversationSource>> {
        self.views.borrow_mut().push(view.clone());
        self.inner.build(
            view,
            model,
            default_output_tokens,
            rng_root,
            tokenizer,
            sequential,
            phase_draw_base,
            cache_bust,
        )
    }
}

fn prepared_chat_resolver() -> Rc<dyn PreparedTurnEndpointResolver> {
    let endpoint_id = aiperf_core::registry::registry_id::RegistryId::new("chat").unwrap();
    let prepared = aiperf_core::endpoints::EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &endpoint_id,
            aiperf_core::endpoints::RawEndpointConfig::default(),
        )
        .unwrap();
    let mut table = aiperf_core::endpoints::PreparedEndpointTable::new();
    let key = table.push(prepared).unwrap();
    Rc::new(
        PreparedEndpointTableResolver::single(
            Rc::new(table),
            aiperf_core::model::exchange::credit::PreparedEndpointReference { key, endpoint_id },
        )
        .unwrap(),
    )
}

async fn prepared_test_view_with_timestamps(
    rows: serde_json::Value,
) -> aiperf_workloads::dataset::ResidentDatasetView {
    let spec: FileDatasetSpec = serde_json::from_value(json!({
        "format": "mooncake_trace",
        "records": rows,
    }))
    .unwrap();
    let registry = aiperf_workloads::input::dataset_builders::builtin_dataset_formats();
    let models: ModelsSpec = serde_json::from_value(json!({
        "strategy": "round_robin",
        "items": [{"name": "test-model"}],
    }))
    .unwrap();
    let dataset = build_file_dataset(
        &spec,
        FileDatasetBuildContext {
            endpoint_extra: None,
            inline_message_lowerer: None,
            media_resolver: None,
            dataset_formats: &registry,
            models: &models,
            run_rng_root: RngRoot::new(Some(1)),
            tokenizer: &TiktokenTokenizer::builtin(),
            trace_prompt_storage: Arc::new(
                aiperf_workloads::dataset::loaders::compose::MaterializedTracePromptStorage,
            ),
            requires_raw_token_ids: false,
            requires_inline_media: false,
            token_context_policy: aiperf_core::endpoints::TokenContextPolicy::None,
            consumes_system_message: false,
            load_timing: None,
            trace_window: Default::default(),
        },
    )
    .await
    .unwrap();
    let resolver = prepared_chat_resolver();
    let resident = aiperf_workloads::multiturn::prepare_resident_dataset(
        dataset,
        resolver.as_ref(),
        "test-model",
        &aiperf_workloads::multiturn::DEFAULT_RESIDENT_DATASET_LOWERER,
    )
    .unwrap();
    aiperf_workloads::dataset::ResidentDatasetView::full(resident)
}

fn test_view_factory<'a>(
    samplers: &'a aiperf_workloads::dataset::SamplerRegistry,
    views: Rc<RefCell<Vec<aiperf_workloads::dataset::ResidentDatasetView>>>,
) -> ViewRecordingSourceFactory<'a> {
    ViewRecordingSourceFactory {
        inner: PreparedNativeConversationSourceFactory {
            endpoint_resolver: prepared_chat_resolver(),
            samplers,
            materializer: Arc::new(aiperf_workloads::dataset::EndpointRequestMaterializer),
            defer_grpc_operations: false,
            ignore_trace_delays: false,
            end_conversation_on_truncation: false,
            cache_bust_media_uuids: false,
            worker_group_partition: None,
            whole_corpus_positions: false,
            run_sampler: RunScopedSampler::new(),
        },
        views,
    }
}

#[tokio::test]
async fn input_sessions_materialize_the_supplied_view_in_position_order() {
    let view = prepared_test_view_with_timestamps(json!([
        {"session_id": "zeta", "input_length": 4, "output_length": 2, "timestamp": 10.0},
        {"session_id": "alpha", "input_length": 4, "output_length": 2, "timestamp": 20.0},
        {"session_id": "mu", "input_length": 4, "output_length": 2, "timestamp": 30.0},
    ]))
    .await;
    let samplers = aiperf_workloads::dataset::SamplerRegistry::with_builtin_strategies().unwrap();
    let views = Rc::new(RefCell::new(Vec::new()));
    let factory = test_view_factory(&samplers, views.clone());

    let sessions = build_up_front_input_sessions(
        &view,
        &factory,
        "test-model",
        2,
        RngRoot::new(Some(1)),
        Arc::new(TiktokenTokenizer::builtin()),
    )
    .unwrap();

    assert_eq!(
        sessions
            .iter()
            .map(|session| session.session_id.as_str())
            .collect::<Vec<_>>(),
        ["zeta", "alpha", "mu"]
    );
    let built_views = views.borrow();
    assert_eq!(built_views.len(), 1);
    assert!(built_views[0].shares_resident_dataset_with(&view));
    assert_eq!(
        built_views[0].selected_positions().collect::<Vec<_>>(),
        vec![0, 1, 2]
    );

    let temporary = tempfile::tempdir().unwrap();
    let path = temporary.path().join("inputs.json");
    write_inputs_json(&path, &sessions).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    // The document is the reference `orjson.OPT_INDENT_2` rendering: each
    // payload re-serializes compactly to the source's exact request bytes
    // (key order and values intact), sessions keep position order, and the
    // whole file equals the pretty rendering with no trailing newline.
    let document: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    let rows = document["data"].as_array().unwrap();
    assert_eq!(
        rows.iter()
            .map(|row| row["session_id"].as_str().unwrap())
            .collect::<Vec<_>>(),
        ["zeta", "alpha", "mu"]
    );
    for (session, row) in sessions.iter().zip(rows) {
        let payloads = row["payloads"].as_array().unwrap();
        assert_eq!(payloads.len(), session.payloads.len());
        for (payload, rendered) in session.payloads.iter().zip(payloads) {
            assert_eq!(
                serde_json::to_vec(rendered).unwrap(),
                payload.as_ref(),
                "inputs.json must carry the source's request body exactly"
            );
        }
    }
    assert_eq!(bytes, serde_json::to_vec_pretty(&document).unwrap());
}

#[test]
fn scheduled_resources_start_at_resolved_caps_before_phase_configuration() {
    let phase: PhaseSpec = serde_json::from_value(json!({
        "type": "constant", "name": "profiling", "rate": 10.0,
        "concurrency": 7, "prefill_concurrency": 3, "exclude_from_results": false,
    }))
    .unwrap();
    let resources = native_scheduled_resources(std::slice::from_ref(&phase));
    assert_eq!(resources.session.unwrap().current_limit(), 7);
    assert_eq!(resources.prefill.unwrap().current_limit(), 3);
}

#[tokio::test]
async fn fixed_schedule_phase_uses_a_derived_resident_view() {
    let view = prepared_test_view_with_timestamps(json!([
        {"session_id": "first", "input_length": 4, "output_length": 2, "timestamp": 10.0},
        {"session_id": "middle", "input_length": 4, "output_length": 2, "timestamp": 20.0},
        {"session_id": "last", "input_length": 4, "output_length": 2, "timestamp": 30.0},
    ]))
    .await;
    let phase: PhaseSpec = serde_json::from_value(json!({
        "type": "fixed_schedule",
        "name": "profiling",
        "exclude_from_results": false,
        "auto_offset": false,
        "start_offset": 10.0,
        "end_offset": 20.0,
    }))
    .unwrap();
    let samplers = aiperf_workloads::dataset::SamplerRegistry::with_builtin_strategies().unwrap();
    let views = Rc::new(RefCell::new(Vec::new()));
    let factory = test_view_factory(&samplers, views.clone());
    let shared = native_scheduled_resources(std::slice::from_ref(&phase));

    build_native_scheduled_phase_plan_with_source_factory(
        0,
        Some(0),
        Some(0),
        &phase,
        false,
        &view,
        "test-model",
        2,
        RngRoot::new(Some(1)),
        RngRoot::new(Some(2)),
        RngRoot::new(Some(2)),
        &factory,
        Arc::new(TiktokenTokenizer::builtin()),
        Rc::new(aiperf_core::clock::SimClock::new()),
        0,
        "benchmark",
        Path::new("."),
        &["http://127.0.0.1:0".to_string()],
        &shared,
        None,
        OnFailure::Continue,
        None,
        None,
        std::sync::Arc::default(),
        std::sync::Arc::default(),
        aiperf_workloads::scheduling::agentic_tree::empty_warmup_handoff_carrier(),
        false,
        // Single-phase test: no prior-phase draws to offset by.
        0,
        None,
        aiperf_core::model::distributed::ModuloWorkerGroupPartition::direct(),
        aiperf_workloads::scheduling::user_centric::UserCentricPhaseScope::single(),
    )
    .unwrap();

    let built_views = views.borrow();
    assert_eq!(built_views.len(), 1);
    assert!(built_views[0].shares_resident_dataset_with(&view));
    assert_eq!(
        built_views[0].selected_positions().collect::<Vec<_>>(),
        vec![0, 1]
    );
}

/// Serializes the `AIPERF_RUNTIME_EXACT_FOLD`-mutating tests.
static EXACT_FOLD_ENV_GUARD: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn clear_exact_fold_env() {
    unsafe { std::env::remove_var(EXACT_FOLD_ENV) };
}

#[test]
fn exact_fold_missing_env_defaults_to_enabled() {
    let _guard = EXACT_FOLD_ENV_GUARD
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    clear_exact_fold_env();
    assert!(
        exact_fold_enabled_by_env(),
        "unset must default to enabled (inverted default)"
    );
}

#[test]
fn exact_fold_falsy_spellings_disable_it() {
    let _guard = EXACT_FOLD_ENV_GUARD
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    for value in ["0", "false", "off", "no", "FALSE", " Off ", "NO"] {
        clear_exact_fold_env();
        unsafe { std::env::set_var(EXACT_FOLD_ENV, value) };
        assert!(
            !exact_fold_enabled_by_env(),
            "{value:?} must disable exact-fold"
        );
    }
    clear_exact_fold_env();
}

#[test]
fn exact_fold_other_values_leave_it_enabled() {
    let _guard = EXACT_FOLD_ENV_GUARD
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    for value in ["1", "true", "yes", "on", "garbage", ""] {
        clear_exact_fold_env();
        unsafe { std::env::set_var(EXACT_FOLD_ENV, value) };
        assert!(
            exact_fold_enabled_by_env(),
            "{value:?} must leave exact-fold enabled"
        );
    }
    clear_exact_fold_env();
}

fn series_phase(mut variant: serde_json::Value, series: serde_json::Value) -> PhaseSpec {
    let object = variant.as_object_mut().expect("variant object");
    object.insert("name".into(), json!("profiling"));
    object.insert("exclude_from_results".into(), json!(false));
    object.insert("rate_series".into(), series);
    serde_json::from_value(variant).expect("phase decodes")
}

#[test]
fn rate_series_on_non_rate_phases_is_rejected() {
    // The oracle authors rate_series only on RatePhaseConfig, so
    // a series on any other phase type is a structural unknown-field
    // failure there; the shared wire field must reject it explicitly.
    let series = || json!({"points": [{"time_s": 0.0, "qps": 2.0}, {"time_s": 5.0, "qps": 7.0}]});
    for variant in [
        json!({"type": "concurrency", "concurrency": 1}),
        json!({"type": "fixed_schedule"}),
        json!({"type": "agentic_replay", "concurrency": 1}),
    ] {
        let phase = series_phase(variant, series());
        let error = validate_phase_rate_series(0, &phase)
            .expect_err("series on a non-rate phase must be rejected");
        assert!(
            format!("{error:#}").contains("rate_series requires a rate-controlled phase type"),
            "unexpected error: {error:#}"
        );
    }

    // User-centric keeps its more specific rejection, which fires first.
    let phase = series_phase(
        json!({"type": "user_centric", "rate": 5.0, "users": 1}),
        series(),
    );
    let error =
        validate_phase_rate_series(0, &phase).expect_err("user-centric series must be rejected");
    assert!(
        format!("{error:#}").contains("user-centric phases do not support rate_series"),
        "unexpected error: {error:#}"
    );
}

#[test]
fn rate_series_points_are_validated_on_the_wire() {
    let poisson = |series| series_phase(json!({"type": "poisson", "rate": 5.0}), series);
    validate_phase_rate_series(
        0,
        &poisson(json!({"points": [{"time_s": 0.0, "qps": 2.0}, {"time_s": 5.0, "qps": 7.0}]})),
    )
    .expect("a well-formed series on a rate phase passes");

    for (series, expected) in [
        (
            json!({"points": [{"time_s": 0.0, "qps": 2.0}]}),
            "requires at least two points",
        ),
        (
            json!({"points": [{"time_s": 0.0, "qps": 2.0}, {"time_s": 0.0, "qps": 7.0}]}),
            "time_s values must be strictly increasing",
        ),
        (
            json!({"points": [{"time_s": -1.0, "qps": 2.0}, {"time_s": 5.0, "qps": 7.0}]}),
            "time_s must be non-negative",
        ),
        (
            json!({"points": [{"time_s": 0.0, "qps": 0.0}, {"time_s": 5.0, "qps": 7.0}]}),
            "qps must be greater than 0",
        ),
    ] {
        let error = validate_phase_rate_series(0, &poisson(series))
            .expect_err("degenerate series must be rejected");
        let message = format!("{error:#}");
        assert!(
            message.contains("phase 0 rate_series"),
            "phase context missing: {message}"
        );
        assert!(
            message.contains(expected),
            "expected {expected:?}: {message}"
        );
    }

    // JSON decode rejects a beyond-f64 literal as out of range, so the
    // finite rule is reachable only from in-process construction.
    let mut phase =
        poisson(json!({"points": [{"time_s": 0.0, "qps": 2.0}, {"time_s": 5.0, "qps": 7.0}]}));
    let PhaseSpec::Poisson { common, .. } = &mut phase else {
        panic!("poisson fixture")
    };
    common.rate_series.as_mut().expect("series present").points[0].qps = f64::INFINITY;
    let error = validate_phase_rate_series(0, &phase)
        .expect_err("non-finite series values must be rejected");
    assert!(
        format!("{error:#}").contains("values must be finite"),
        "unexpected error: {error:#}"
    );
}

/// Block on a future on a current-thread runtime with a `LocalSet`, so the
/// dataset fixture below builds without a multi-threaded runtime.
fn block_on_local<F: std::future::Future>(fut: F) -> F::Output {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let local = tokio::task::LocalSet::new();
    local.block_on(&runtime, fut)
}

/// One `fixed_schedule` phase for the `validate_plan` cases.
///
/// `extra` may override `name`, `kind` and `exclude_from_results`; the defaults
/// are the canonical `profiling` name with the matching role.
fn validation_phase(extra: serde_json::Value) -> PhaseSpec {
    let mut variant = extra;
    let object = variant.as_object_mut().expect("variant object");
    object.insert("type".into(), json!("fixed_schedule"));
    if !object.contains_key("name") {
        object.insert("name".into(), json!("profiling"));
    }
    if !object.contains_key("exclude_from_results") {
        object.insert("exclude_from_results".into(), json!(false));
    }
    serde_json::from_value::<PhaseSpec>(variant).expect("phase decodes")
}

/// Canonical-plan fixture shared by the `validate_plan` cases: one chat
/// endpoint profile, a one-entry synthetic dataset, and the caller's phases.
fn validation_plan(phases: Vec<PhaseSpec>) -> NativeWorkloadPlan {
    use aiperf_core::endpoints::RawEndpointConfig;
    use aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2;
    use aiperf_core::model::exchange::measure::ConnectionReuseStrategy;
    use aiperf_core::registry::EndpointId;
    use {
        aiperf_core::protocol::sidecar_input::BuiltinRunnerSidecarInputAdapterResolver,
        aiperf_core::protocol::sidecar_input::SidecarInputAdapterResolver,
    };

    let registry = aiperf_workloads::input::dataset_builders::builtin_dataset_formats();
    let models: ModelsSpec = serde_json::from_value(json!({
        "strategy": "round_robin",
        "items": [{"name": "mock-model"}],
    }))
    .unwrap();
    let spec: aiperf_workloads::input::dataset_input::SyntheticDatasetSpec =
        serde_json::from_value(json!({
            "entries": 1,
            "random_seed": 7,
            "sampling": "sequential",
            "prompts": {
                "batch_size": 1,
                "sequence_distribution": [{
                    "isl": {"value": 4.0},
                    "osl": {"value": 2.0},
                    "probability": 100.0,
                }],
            },
        }))
        .unwrap();
    let tokenizer = TiktokenTokenizer::builtin();
    let dataset = std::sync::Arc::new(
        block_on_local(build_synthetic_dataset(
            &spec,
            SyntheticDatasetBuildContext {
                cancellation: None,
                dataset_formats: &registry,
                models: &models,
                rng_root: RngRoot::new(Some(7)),
                tokenizer: &tokenizer,
                rankings: false,
                media_generator_factory: std::sync::Arc::new(
                    aiperf_workloads::dataset::synthesis::generator::NativeSyntheticMediaGeneratorFactory::default(),
                ),
                prompt_budget: Default::default(),
                requires_raw_token_ids: false,
                token_context_policy: aiperf_core::endpoints::TokenContextPolicy::None,
                load_timing: None,
            },
        ))
        .unwrap(),
    );
    let authored_phase_indices = (0..phases.len()).map(Some).collect::<Vec<_>>();
    NativeWorkloadPlan {
        export: Default::default(),
        benchmark_id: "plan-validation".into(),
        random_seed: Some(7),
        planned_replay_traces: std::collections::BTreeSet::new(),
        workers: 1,
        artifact_dir: std::path::PathBuf::from("validate-plan"),
        models: models.clone(),
        endpoint: aiperf_workloads::scheduling::endpoint_plan::CanonicalEndpointPlan::Prepared(
            std::sync::Arc::new(vec![ValidatedEndpointProfileV2 {
                profile_id: "default".into(),
                endpoint_id: EndpointId::new("chat").unwrap(),
                config: RawEndpointConfig {
                    urls: vec!["http://127.0.0.1:9".into()],
                    streaming: true,
                    ..RawEndpointConfig::default()
                },
                connection_reuse: ConnectionReuseStrategy::Pooled,
                client: Default::default(),
                session_header: None,
            }]),
        ),
        dataset: NativeDatasetPlan::PreparedLinear(
            aiperf_workloads::input::dataset_input::PreparedDatasetInput {
                dataset: dataset.clone(),
                resident_endpoint_binding: None,
                detected_input_format: None,
                random_seed: Some(7),
                default_output_tokens: 2,
                skip_inputs_json: true,
                cache_bust_target: None,
                cache_bust_media_uuids: false,
                agentic_cache_bust_target: None,
                agentic_trees: std::sync::Arc::default(),
                agentic_lanes: std::sync::Arc::default(),
                warmup_handoff:
                    aiperf_workloads::scheduling::agentic_tree::empty_warmup_handoff_carrier(),
                remote_provenance: None,
                end_conversation_on_truncation: false,
            },
        ),
        tokenizer: aiperf_core::protocol::protocol_dto::TokenizerSpec {
            name: "builtin".into(),
            apply_chat_template: false,
            server_url: None,
            per_model: Default::default(),
            identity: Default::default(),
            per_model_identity: Default::default(),
        },
        prepared_tokenizer: None,
        phases,
        authored_phase_indices,
        metrics: MetricsSpec::default(),
        live_stats_interval: std::time::Duration::from_secs(30),
        artifacts: aiperf_core::protocol::protocol_dto::ArtifactSpec::default(),
        sidecars: CanonicalSidecarPlan::Prepared(std::sync::Arc::new(
            BuiltinRunnerSidecarInputAdapterResolver::new()
                .prepare(&[])
                .unwrap(),
        )),
        user_files: Vec::new(),
        failure_policy: None,
        ignore_trace_delays: false,
        native: Default::default(),
        dispatch_mode: DispatchMode::Independent,
        virtual_worker_width: None,
        scenario: None,
        requested_workers: 1,
        worker_reduction_reasons: Vec::new(),
        recorded_replay_provenance: None,
        live_sweeps: true,
    }
}

/// The auto-offset/start-offset conflict is rejected by the shared
/// engine-side `validate_plan` — the backstop every non-CLI entry point
/// (protocol-v2 `RunRequest`, kube resolved runs) flows through — not only
/// by the CLI flags and Config-v2 conversion at authoring time.
#[test]
fn validate_plan_rejects_fixed_schedule_offset_conflict() {
    let plan = |phase: PhaseSpec| validation_plan(vec![phase]);

    let error = validate_plan(&plan(validation_phase(json!({
        "auto_offset": true,
        "start_offset": 500.0,
    }))))
    .expect_err("auto_offset with start_offset must be rejected");
    assert!(
        format!("{error:#}").contains("auto_offset cannot be true when start_offset is set"),
        "unexpected error: {error:#}"
    );

    // The realistic wire case: `start_offset` authored with `auto_offset`
    // omitted — the serde default is `true` (protocol_dto.rs), so this is
    // the conflict hand-authored plans actually hit.
    let error = validate_plan(&plan(validation_phase(json!({
        "start_offset": 500.0,
    }))))
    .expect_err("omitted auto_offset defaults to true and must still be rejected");
    assert!(
        format!("{error:#}").contains("auto_offset cannot be true when start_offset is set"),
        "unexpected error: {error:#}"
    );

    // Every non-conflicting anchoring combination passes the same validator.
    for extra in [
        json!({"auto_offset": true}),
        json!({"auto_offset": false, "start_offset": 500.0}),
        json!({"auto_offset": false}),
    ] {
        validate_plan(&plan(validation_phase(extra)))
            .expect("non-conflicting fixed-schedule anchoring must pass");
    }
}

/// The artifact writers downstream derive `profiling_index` two ways:
/// `compose_sidecars`/`sharding`/`graph_phase_runtime` count the phases with
/// `!exclude_from_results`, while `phase_manifest` and the per-record export
/// identity count the resolved `semantic_role()`. The two predicates are only
/// interchangeable because this validator forces them to agree, so a phase
/// that contradicts its own kind must be refused here rather than reach a
/// writer whose two spellings would then disagree about which phase is which.
#[test]
fn validate_plan_rejects_exclude_from_results_that_contradicts_the_phase_kind() {
    // A valid profiling phase keeps the "a profiling phase is required" gate
    // satisfied so the per-phase role check is the one that fires.
    let error = validate_plan(&validation_plan(vec![
        validation_phase(json!({"name": "profiling", "exclude_from_results": false})),
        validation_phase(json!({
            "name": "measure",
            "kind": "profiling",
            "exclude_from_results": true,
        })),
    ]))
    .expect_err("exclude_from_results contradicting the phase kind must be rejected");
    assert!(
        format!("{error:#}").contains("disagrees with its semantic kind"),
        "unexpected error: {error:#}"
    );

    // The mirrored case: a warmup that claims inclusion.
    let error = validate_plan(&validation_plan(vec![
        validation_phase(json!({"name": "profiling", "exclude_from_results": false})),
        validation_phase(json!({
            "name": "warmup",
            "kind": "warmup",
            "exclude_from_results": false,
        })),
    ]))
    .expect_err("a warmup that claims inclusion must be rejected");
    assert!(
        format!("{error:#}").contains("disagrees with its semantic kind"),
        "unexpected error: {error:#}"
    );

    // A kindless non-canonical phase resolves its role from
    // `exclude_from_results`, so the two predicates agree and the plan is
    // accepted (native accepts kindless phases; the oracle rejects them).
    validate_plan(&validation_plan(vec![validation_phase(json!({
        "name": "custom",
        "exclude_from_results": false,
    }))]))
    .expect("a kindless phase resolves its role from exclude_from_results");
}

#[test]
fn resident_source_resolver_uses_retained_binding_before_factory() {
    let registry = aiperf_core::endpoints::EndpointRegistry::builtin().unwrap();
    let endpoint_id = aiperf_core::registry::registry_id::RegistryId::new("chat").unwrap();
    let endpoint = registry
        .prepare(
            &endpoint_id,
            aiperf_core::endpoints::RawEndpointConfig {
                streaming: true,
                ..aiperf_core::endpoints::RawEndpointConfig::default()
            },
        )
        .unwrap();
    let mut table = aiperf_core::endpoints::PreparedEndpointTable::new();
    let key = table.push(endpoint).unwrap();
    let binding = ResidentDatasetEndpointBinding::new(
        std::sync::Arc::new(table),
        aiperf_core::model::exchange::credit::PreparedEndpointReference { key, endpoint_id },
    );
    // This factory has no default profile, so attempting a factory
    // fallback would fail before a source can be constructed.
    let empty_factory =
        aiperf_workloads::input::endpoint_table::NativePreparedEndpointTableFactory::new(
            registry,
            std::sync::Arc::new(Vec::new()),
        );

    let resolver = resident_dataset_source_resolver(Some(&binding), &empty_factory).unwrap();
    let resolved =
        aiperf_workloads::multiturn::PreparedTurnEndpointResolver::resolve(resolver.as_ref(), None)
            .unwrap();
    assert_eq!(resolved.reference.key.index(), binding.default.key.index());
    assert_eq!(
        resolved.reference.endpoint_id.as_str(),
        binding.default.endpoint_id.as_str()
    );
}
