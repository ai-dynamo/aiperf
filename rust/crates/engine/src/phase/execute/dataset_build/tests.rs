// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tests for the parent module.

use aiperf_core::protocol::protocol_dto::ModelsSpec;
use aiperf_workloads::dataset::Dataset;
use aiperf_workloads::dataset::synthesis::generator::SyntheticImageFormat;
use aiperf_workloads::dataset::synthesis::generator::SyntheticImageSource;
use aiperf_workloads::dataset::synthesis::generator::SyntheticVideoPattern;
use aiperf_workloads::scheduled_phase::policy::phase_seamless_to_next;
use aiperf_workloads::timing::{BernoulliFixedDelay, CancellationPolicy};

use aiperf_core::tokenizers::TiktokenTokenizer;
use aiperf_workloads::input::dataset_builders::FileDatasetBuildContext;
use aiperf_workloads::input::dataset_builders::SyntheticDatasetBuildContext;
use aiperf_workloads::input::dataset_builders::build_file_dataset_with_format;
use aiperf_workloads::input::dataset_builders::build_synthetic_dataset;
use aiperf_workloads::input::dataset_builders::effective_public_dataset_options;
use aiperf_workloads::input::dataset_builders::explicit_public_dataset_entries;
use aiperf_workloads::input::dataset_builders::public_dataset_max_rows;
use aiperf_workloads::input::dataset_builders::sequence_length_distribution;
use aiperf_workloads::input::dataset_builders::synthetic_config;
use aiperf_workloads::input::dataset_builders::synthetic_image;
use aiperf_workloads::input::dataset_input::FileDatasetSpec;
use aiperf_workloads::input::dataset_input::PublicDatasetSpec;
use aiperf_workloads::input::dataset_input::SyntheticDatasetSpec;
use aiperf_workloads::input::dataset_input::SyntheticImageSpec;
use serde_json::json;

use super::*;

#[test]
fn uncapped_paced_phase_bypasses_closed_and_foreign_phase_pools() {
    let uncapped: PhaseSpec = serde_json::from_value(json!({
        "type": "constant", "name": "profiling", "rate": 10.0,
        "exclude_from_results": false,
    }))
    .unwrap();
    let capped: PhaseSpec = serde_json::from_value(json!({
        "type": "constant", "name": "profiling", "rate": 10.0,
        "exclude_from_results": false, "concurrency": 50,
        "prefill_concurrency": 7,
    }))
    .unwrap();
    let shared = native_scheduled_resources(std::slice::from_ref(&capped));
    shared.session.as_ref().unwrap().set_limit(0);
    shared.prefill.as_ref().unwrap().set_limit(0);
    let (session, prefill) = paced_phase_pools(&uncapped, &shared);
    assert!(session.is_none());
    assert!(prefill.is_none());
    let (session, prefill) = paced_phase_pools(&capped, &shared);
    assert_eq!(session.unwrap().current_limit(), 0);
    assert_eq!(prefill.unwrap().current_limit(), 0);
    shared
        .phase
        .configure(&phase_config(&capped, false).unwrap())
        .unwrap();
    assert_eq!(shared.session.as_ref().unwrap().current_limit(), 50);
    assert_eq!(shared.prefill.as_ref().unwrap().current_limit(), 7);
}

#[test]
fn live_sweeps_follow_only_the_dashboard() {
    use {
        aiperf_core::config::model::runtime::Runtime, aiperf_core::config::model::runtime::UiType,
    };

    // An absent runtime section is not a dashboard run: its live sweeps and
    // its cadence agree on the non-dashboard reading, not the model default.
    assert!(!live_sweeps_for_runtime(None));
    assert_eq!(
        Runtime::realtime_metrics_interval_of(None),
        Runtime {
            ui: UiType::None,
            ..Runtime::default()
        }
        .realtime_metrics_interval()
    );
    for (ui, api_port, expected) in [
        (UiType::None, None, false),
        (UiType::Simple, None, false),
        (UiType::Dashboard, None, true),
        (UiType::None, Some(8080), false),
        (UiType::Simple, Some(8080), false),
        (UiType::Dashboard, Some(8080), true),
    ] {
        let runtime = Runtime {
            ui,
            api_port,
            ..Runtime::default()
        };
        assert_eq!(
            live_sweeps_for_runtime(Some(&runtime)),
            expected,
            "ui={ui:?} api_port={api_port:?}"
        );
        // Live sweeps and the dashboard cadence select together.
        assert_eq!(
            Runtime::realtime_metrics_interval_of(Some(&runtime))
                == Some(std::time::Duration::from_secs(5)),
            expected,
            "ui={ui:?} api_port={api_port:?}"
        );
    }
}

#[test]
fn profiling_cancellation_default_uses_first_author_and_preserves_overrides() {
    let mut phases: Vec<PhaseSpec> = serde_json::from_value(json!([
        {"name": "warm", "kind": "warmup", "exclude_from_results": true, "type": "concurrency", "concurrency": 1,
         "cancellation": {"rate": 100, "delay": 0.75}},
        {"name": "P0", "kind": "profiling", "exclude_from_results": false, "type": "concurrency", "concurrency": 1},
        {"name": "P1", "kind": "profiling", "exclude_from_results": false, "type": "concurrency", "concurrency": 1,
         "cancellation": {"rate": 50, "delay": 0.25}},
        {"name": "P2", "kind": "profiling", "exclude_from_results": false, "type": "concurrency", "concurrency": 1},
        {"name": "P3", "kind": "profiling", "exclude_from_results": false, "type": "concurrency", "concurrency": 1,
         "cancellation": {"rate": 100, "delay": 0.5}},
        {"name": "later-warm", "kind": "warmup", "exclude_from_results": true, "type": "concurrency", "concurrency": 1},
        {"name": "disabled", "kind": "profiling", "exclude_from_results": false, "type": "concurrency", "concurrency": 1,
         "cancellation": {"rate": 0, "delay": 0}}
    ]))
    .unwrap();
    inherit_profiling_cancellation(&mut phases);
    for (index, expected) in [
        (0, Some((100.0, 0.75))),
        (1, Some((50.0, 0.25))),
        (2, Some((50.0, 0.25))),
        (3, Some((50.0, 0.25))),
        (4, Some((100.0, 0.5))),
        (5, None),
        (6, Some((0.0, 0.0))),
    ] {
        assert_eq!(
            phases[index]
                .common()
                .cancellation
                .map(|spec| (spec.rate, spec.delay)),
            expected
        );
    }
    for index in [0, 5] {
        let mut policies = ancillary_policies(&phases[index], &[], RngRoot::new(Some(42))).unwrap();
        assert_eq!(policies.phase, aiperf_workloads::timing::Phase::Warmup);
        if let Some(policy) = policies.cancellation_policy.as_mut() {
            assert!((0..64).all(|_| policy.next_cancel_delay_ns(policies.phase).is_none()));
        }
    }
    let mut override_policy = ancillary_policies(&phases[4], &[], RngRoot::new(Some(42)))
        .unwrap()
        .cancellation_policy
        .unwrap();
    assert!((0..64).all(|_| {
        override_policy.next_cancel_delay_ns(aiperf_workloads::timing::Phase::Profiling)
            == Some(500_000_000)
    }));
}

#[test]
fn profiling_cancellation_default_preserves_phase_sampler_roots() {
    let mut phases: Vec<PhaseSpec> = serde_json::from_value(json!([
        {"name": "P1", "exclude_from_results": false, "type": "concurrency", "concurrency": 1,
         "cancellation": {"rate": 50, "delay": 0.25}},
        {"name": "P2", "exclude_from_results": false, "type": "concurrency", "concurrency": 1}
    ]))
    .unwrap();
    inherit_profiling_cancellation(&mut phases);
    let run_root = RngRoot::new(Some(42));
    for root in [
        run_root,
        run_root.derive_indexed_root("timing.request.cancellation.worker", 3),
    ] {
        let mut expected = BernoulliFixedDelay::new(Some(50.0), 0.25, root).unwrap();
        let expected: Vec<_> = (0..64)
            .map(|_| expected.next_cancel_delay_ns(aiperf_workloads::timing::Phase::Profiling))
            .collect();
        assert!(expected.iter().any(Option::is_some));
        assert!(expected.iter().any(Option::is_none));
        for phase in &phases {
            let mut policies = ancillary_policies(phase, &[], root).unwrap();
            let policy = policies.cancellation_policy.as_mut().unwrap();
            let observed: Vec<_> = (0..64)
                .map(|_| policy.next_cancel_delay_ns(policies.phase))
                .collect();
            assert_eq!(observed, expected, "{}", phase.common().name);
        }
    }
}

#[test]
fn profiling_cancellation_default_absence_and_explicit_disable_stay_inert() {
    for (profiling, expected) in [
        (json!(null), None),
        (json!({"rate": 0, "delay": 0.25}), Some((0.0, 0.25))),
    ] {
        let mut phases: Vec<PhaseSpec> = serde_json::from_value(json!([
            {"name": "warm", "kind": "warmup", "exclude_from_results": true, "type": "concurrency", "concurrency": 1,
             "cancellation": {"rate": 100, "delay": 0}},
            {"name": "P1", "exclude_from_results": false, "type": "concurrency", "concurrency": 1, "cancellation": profiling},
            {"name": "P2", "exclude_from_results": false, "type": "concurrency", "concurrency": 1}
        ]))
        .unwrap();
        inherit_profiling_cancellation(&mut phases);
        assert_eq!(
            phases[2]
                .common()
                .cancellation
                .map(|spec| (spec.rate, spec.delay)),
            expected
        );
        let mut policies = ancillary_policies(&phases[2], &[], RngRoot::new(Some(42))).unwrap();
        if let Some(policy) = policies.cancellation_policy.as_mut() {
            assert!((0..64).all(|_| policy.next_cancel_delay_ns(policies.phase).is_none()));
        }
    }
}

#[test]
fn python_sampler_root_is_run_scoped_and_native_root_remains_phase_scoped() {
    use {aiperf_core::rng::RuntimeRngBackend::Python, aiperf_core::rng::RuntimeRngBackend::Rust};

    for run_root in [RngRoot::new(Some(42)), RngRoot::new(None)] {
        for dataset_root in [run_root, RngRoot::new(Some(7))] {
            for phase in [0, 1, 7] {
                assert_eq!(
                    scheduled_dataset_sampler_root(dataset_root, run_root, phase, Python),
                    run_root
                );
                let native = scheduled_dataset_sampler_root(dataset_root, run_root, phase, Rust);
                assert_eq!(
                    native,
                    dataset_root.derive_root(&format!("runner.phase.{phase}.dataset"))
                );
                if dataset_root.seed().is_some() {
                    assert_ne!(native, dataset_root);
                    assert_ne!(
                        native,
                        scheduled_dataset_sampler_root(dataset_root, run_root, phase + 1, Rust)
                    );
                } else {
                    assert_eq!(native, RngRoot::new(None));
                }
            }
        }
    }
}

/// Test tokenizer that encodes to a fixed token run and refuses to decode.
///
/// `aiperf_workloads::dataset` keeps its own `#[cfg(test)]` copy for the raw-token
/// composition tests it owns; a `#[cfg(test)]` item is not reachable across
/// a crate boundary, so the raw-token dataset-build tests below carry this
/// identical double rather than exporting a panicking helper from the
/// dataset crate's shipped API.
struct NoDecodeTokenizer;

impl aiperf_core::model::exchange::TextTokenizer for NoDecodeTokenizer {
    fn encode(&self, _text: &str) -> aiperf_core::model::exchange::TokenizerResult<Vec<u32>> {
        Ok(vec![9, 10, 9, 11])
    }

    fn decode(&self, _token_ids: &[u32]) -> aiperf_core::model::exchange::TokenizerResult<String> {
        panic!("raw-token composition must not decode")
    }

    fn bos_token_id(&self) -> Option<u32> {
        None
    }

    fn eos_token_id(&self) -> Option<u32> {
        Some(9)
    }

    fn vocab_size(&self) -> Option<u32> {
        Some(12)
    }

    fn name(&self) -> &str {
        "no-decode"
    }
}

fn synthetic(value: serde_json::Value) -> SyntheticDatasetSpec {
    serde_json::from_value(value).unwrap()
}

fn agentic_warmup_spec(cache_warmup_duration: Option<f64>) -> PhaseSpec {
    let common: aiperf_core::protocol::protocol_dto::PhaseCommonSpec =
        serde_json::from_value(json!({
            "name": "warmup",
            "kind": "warmup",
            "exclude_from_results": true,
            "requests": 8,
            "agentic_cache_warmup_duration": cache_warmup_duration,
        }))
        .unwrap();
    PhaseSpec::AgenticReplay {
        common,
        start_min_ratio: 0.0,
        start_max_ratio: 1.0,
        idle_gap_cap_seconds: Some(10.0),
        system_idle_gap_cap_seconds: None,
        burst_phase_starts: false,
        finite_replay: false,
        concurrency: 1,
    }
}

fn agentic_lineage_tree() -> aiperf_workloads::scheduling::agentic_tree::TreeSpec {
    // A root with one flat child that the root joins at its original turn
    // 1. Branch/interval facts are out of scope for these lineage tests.
    aiperf_workloads::scheduling::agentic_tree::TreeSpec {
        root: "root".to_string(),
        children: vec!["root::fa:000".to_string()],
        lineage: [
            (
                "root".to_string(),
                aiperf_workloads::scheduling::agentic_tree::TreeMemberLineage {
                    depth: 0,
                    parent: None,
                },
            ),
            (
                "root::fa:000".to_string(),
                aiperf_workloads::scheduling::agentic_tree::TreeMemberLineage {
                    depth: 1,
                    parent: Some("root".to_string()),
                },
            ),
        ]
        .into_iter()
        .collect(),
        joins: vec![aiperf_workloads::scheduling::agentic_tree::JoinGateSpec {
            parent_template: "root".to_string(),
            turn_index: 1,
            branch_id: "root::fa:000".to_string(),
            required_children: vec!["root::fa:000".to_string()],
        }],
        branches: Vec::new(),
        recorded_intervals: Vec::new(),
        prefix_cache_blocks_by_member: Default::default(),
        replay_dependencies: true,
    }
}

#[test]
fn agentic_pressure_warmup_retains_lineage_for_handoff() {
    // Pressure warmup stamps lineage onto the frontier handed to
    // profiling; the handoff reads the same tree facts.
    let tree = agentic_lineage_tree();
    let selected = agentic_phase_tree_specs(std::slice::from_ref(&tree));
    assert_eq!(selected.as_slice(), std::slice::from_ref(&tree));
    assert_eq!(selected[0].lineage["root::fa:000"].depth, 1);
    assert_eq!(
        selected[0].lineage["root::fa:000"].parent.as_deref(),
        Some("root")
    );
}

#[test]
fn agentic_snapshot_primer_warmup_retains_tree_specs() {
    // An ordinary (non-pressure) primer warmup keeps full tree lineage:
    // the primer bypasses the join gates at runtime, never its lineage.
    let tree = agentic_lineage_tree();
    let selected = agentic_phase_tree_specs(std::slice::from_ref(&tree));
    assert_eq!(selected.as_slice(), std::slice::from_ref(&tree));
    assert_eq!(selected[0].lineage["root::fa:000"].depth, 1);
}

#[test]
fn agentic_profiling_retains_tree_specs() {
    let trees = vec![agentic_lineage_tree()];
    assert_eq!(agentic_phase_tree_specs(&trees).as_ref(), &trees);
}

#[test]
fn finite_replay_engine_entry_rejects_authored_cutoffs() {
    let mut spec = agentic_warmup_spec(None);
    if let PhaseSpec::AgenticReplay { finite_replay, .. } = &mut spec {
        *finite_replay = true;
    }
    for (key, value) in [
        ("sessions", serde_json::json!(2)),
        ("requests", serde_json::json!(2)),
        ("duration", serde_json::json!(1.0)),
    ] {
        if let PhaseSpec::AgenticReplay { common, .. } = &mut spec {
            let mut object = serde_json::json!({
                "name": "profiling",
                "kind": "profiling",
                "exclude_from_results": false,
            });
            object[key] = value;
            *common = serde_json::from_value(object).unwrap();
        }
        match phase_config(&spec, false) {
            Ok(_) => panic!("finite replay must reject an authored {key} cutoff"),
            Err(error) => assert!(
                format!("{error:#}").contains("finite_replay"),
                "unexpected error for {key}: {error:#}"
            ),
        }
    }
    // Positive control: finite without an authored bound reaches the engine.
    if let PhaseSpec::AgenticReplay { common, .. } = &mut spec {
        *common = serde_json::from_value(serde_json::json!({
            "name": "profiling",
            "kind": "profiling",
            "exclude_from_results": false,
        }))
        .unwrap();
    }
    assert!(phase_config(&spec, false).is_ok());
}

#[test]
fn agentic_warmup_phase_owns_completion_without_count_stop() {
    for duration in [None, Some(3.0)] {
        let spec = agentic_warmup_spec(duration);
        assert_eq!(spec.common().requests, Some(8), "ordinal reservation");
        assert_eq!(
            phase_config(&spec, false)
                .unwrap()
                .stop
                .total_expected_requests,
            None,
            "baseline and pressure warmup must publish their handoff before completion"
        );
    }
}

#[test]
fn agentic_profiling_phase_retains_request_stop_bound() {
    let mut spec = agentic_warmup_spec(None);
    let PhaseSpec::AgenticReplay { common, .. } = &mut spec else {
        panic!("unexpected test case");
    };
    *common = serde_json::from_value(json!({
        "name": "profiling", "kind": "profiling", "exclude_from_results": false,
        "requests": 8
    }))
    .unwrap();
    assert_eq!(
        phase_config(&spec, false)
            .unwrap()
            .stop
            .total_expected_requests,
        Some(8)
    );
}

#[test]
fn ordinary_warmup_retains_request_stop_bound() {
    let spec = PhaseSpec::Concurrency {
        common: agentic_warmup_spec(None).common().clone(),
        concurrency: 1,
    };
    assert_eq!(
        phase_config(&spec, false)
            .unwrap()
            .stop
            .total_expected_requests,
        Some(8)
    );
}

#[test]
fn quota_warmup_owns_finalize_without_an_outer_count_stop() {
    let mut spec = agentic_warmup_spec(None);
    let PhaseSpec::AgenticReplay { common, .. } = &mut spec else {
        panic!("unexpected test case");
    };
    common.warmup_requests_per_lane = Some(3);
    assert_eq!(
        common.requests,
        Some(8),
        "ordinal reservation remains intact"
    );
    assert_eq!(
        phase_config(&spec, false)
            .unwrap()
            .stop
            .total_expected_requests,
        None
    );
}

/// Fixed-schedule replay keeps the smaller of the authored cap and the trace's
/// turn count. The session count follows the trace, while duration is preserved.
#[tokio::test]
async fn fixed_schedule_plan_preserves_request_cap_within_trace_dimensions() {
    let model = "mock-model";
    let spec: FileDatasetSpec = serde_json::from_value(json!({
        "format": "mooncake_trace",
        "records": [
            {"session_id": "s1", "timestamp": 0, "text_input": "s1 first", "output_length": 2},
            {"session_id": "s2", "timestamp": 10, "text_input": "s2 first", "output_length": 2},
            {"session_id": "s1", "timestamp": 30, "text_input": "s1 second", "output_length": 2},
            {"session_id": "s2", "timestamp": 40, "text_input": "s2 second", "output_length": 2},
        ]
    }))
    .unwrap();
    let registry = aiperf_workloads::input::dataset_builders::builtin_dataset_formats();
    let dataset = build_file_dataset(
        &spec,
        FileDatasetBuildContext {
            endpoint_extra: None,
            inline_message_lowerer: None,
            media_resolver: None,
            dataset_formats: &registry,
            models: &models(),
            run_rng_root: RngRoot::new(Some(23)),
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
    let view = aiperf_workloads::dataset::ResidentDatasetView::full(Arc::new(dataset));
    let phase: PhaseSpec = serde_json::from_value(json!({
        "name": "replay",
        "kind": "profiling",
        "exclude_from_results": false,
        "type": "fixed_schedule",
        "requests": 2,
        "sessions": 1,
        "duration": 60.0
    }))
    .unwrap();
    let samplers = aiperf_workloads::dataset::SamplerRegistry::with_builtin_strategies().unwrap();
    let factory = PreparedNativeConversationSourceFactory {
        endpoint_resolver: prepared_chat_resolver(),
        samplers: &samplers,
        materializer: Arc::new(aiperf_workloads::dataset::EndpointRequestMaterializer),
        defer_grpc_operations: false,
        ignore_trace_delays: false,
        end_conversation_on_truncation: false,
        cache_bust_media_uuids: false,
        worker_group_partition: None,
        whole_corpus_positions: false,
        run_sampler: RunScopedSampler::new(),
    };
    let phases = [phase.clone()];
    let shared = native_scheduled_resources(&phases);
    let plan = build_native_scheduled_phase_plan_with_source_factory(
        0,
        Some(0),
        Some(0),
        &phase,
        false,
        &view,
        model,
        1,
        RngRoot::new(Some(31)),
        RngRoot::new(Some(42)),
        // Single-issuer wiring: the cancellation slot carries the run
        // root, exactly as compose_sidecars and the offline path pass it.
        RngRoot::new(Some(42)),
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
        // Single-phase test: no prior-phase draws, and this source is
        // unpartitioned (Owned), so the base is inert.
        0,
        None,
        ModuloWorkerGroupPartition::direct(),
        aiperf_workloads::scheduling::user_centric::UserCentricPhaseScope::single(),
    )
    .unwrap();
    assert_eq!(
        plan.config.stop.total_expected_requests,
        Some(2),
        "fixed-schedule request bound must preserve a tighter authored cap"
    );
    assert_eq!(
        plan.config.stop.expected_num_sessions,
        Some(2),
        "fixed-schedule session bound must follow the trace's conversation count"
    );
    assert_eq!(
        plan.config.stop.expected_duration_ns,
        Some(60_000_000_000),
        "the authored duration bound is preserved"
    );
}

/// A four-conversation `random` corpus: enough that a replayed cursor is
/// overwhelmingly unlikely to look like a continued one.
async fn random_sampled_dataset(model: &str) -> Dataset {
    let conversations = (0..4)
        .map(|index| {
            json!({
                "session_id": format!("session_{index:04}"),
                "turns": [{"text": format!("prompt {index}"), "output_length": 1}],
            })
        })
        .collect::<Vec<_>>();
    let mut load = aiperf_workloads::dataset::LoadConfig::new(
        aiperf_workloads::dataset::DatasetSource::Inline(json!(conversations)),
    );
    load.sampling_strategy = Some("random".into());
    aiperf_workloads::dataset::loaders::LoaderRegistry::with_core_formats()
        .unwrap()
        .build_dataset(
            Some("multi_turn"),
            &load,
            &aiperf_workloads::dataset::loaders::compose::ComposeConfig::new(
                model,
                RngRoot::new(Some(1)),
            ),
            &TiktokenTokenizer::builtin(),
        )
        .await
        .unwrap()
}

fn prepared_chat_resolver() -> Rc<dyn aiperf_workloads::multiturn::PreparedTurnEndpointResolver> {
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
        aiperf_workloads::multiturn::PreparedEndpointTableResolver::single(
            Rc::new(table),
            aiperf_core::model::exchange::credit::PreparedEndpointReference { key, endpoint_id },
        )
        .unwrap(),
    )
}

#[tokio::test]
async fn scheduled_ignore_trace_delays_is_run_owned_for_materialized_and_deferred_sources() {
    let model = "mock-model";
    let dataset = aiperf_workloads::dataset::loaders::LoaderRegistry::with_core_formats()
        .unwrap()
        .build_dataset(
            Some("mooncake_trace"),
            &aiperf_workloads::dataset::LoadConfig::new(aiperf_workloads::dataset::DatasetSource::Inline(json!([
                {"session_id":"a", "timestamp":100, "input_length":4, "output_length":1},
                {"session_id":"a", "timestamp":800, "delay":400, "input_length":4, "output_length":1}
            ]))),
            &aiperf_workloads::dataset::loaders::compose::ComposeConfig::new(model, RngRoot::new(Some(1))),
            &TiktokenTokenizer::builtin(),
        )
        .await
        .unwrap();
    let resolver = prepared_chat_resolver();
    let resident = aiperf_workloads::multiturn::prepare_resident_dataset(
        dataset,
        resolver.as_ref(),
        model,
        &aiperf_workloads::multiturn::DEFAULT_RESIDENT_DATASET_LOWERER,
    )
    .unwrap();
    let view = aiperf_workloads::dataset::ResidentDatasetView::full(resident.clone());
    let position = view.selected_positions().next().unwrap();
    let original = view.metadata_at(position).unwrap().clone();
    let samplers = aiperf_workloads::dataset::SamplerRegistry::with_builtin_strategies().unwrap();
    for (sequential, whole_corpus_positions) in [(true, false), (false, false), (false, true)] {
        for defer in [false, true] {
            let mut authored_bodies = None;
            for ignore in [false, true, false] {
                let factory = PreparedNativeConversationSourceFactory {
                    endpoint_resolver: resolver.clone(),
                    samplers: &samplers,
                    materializer: Arc::new(aiperf_workloads::dataset::EndpointRequestMaterializer),
                    defer_grpc_operations: defer,
                    ignore_trace_delays: ignore,
                    end_conversation_on_truncation: false,
                    cache_bust_media_uuids: false,
                    worker_group_partition: Some(ModuloWorkerGroupPartition::new(0, 1).unwrap()),
                    whole_corpus_positions,
                    run_sampler: RunScopedSampler::new(),
                };
                let mut source = factory
                    .build(
                        view.clone(),
                        model.into(),
                        1,
                        RngRoot::new(Some(1)),
                        Arc::new(TiktokenTokenizer::builtin()),
                        sequential,
                        0,
                        None,
                    )
                    .unwrap();
                let bodies = source.materialize_input_payloads().unwrap().unwrap();
                let bodies: Vec<_> = bodies
                    .into_iter()
                    .flat_map(|session| session.payloads)
                    .collect();
                if let Some(expected) = &authored_bodies {
                    assert_eq!(
                        &bodies, expected,
                        "timing policy must not rewrite request bodies"
                    );
                } else {
                    authored_bodies = Some(bodies);
                }
                let session = source.next(Some("scheduled-timing".into())).unwrap();
                let first = session
                    .build_first_turn(
                        None,
                        aiperf_core::dispatch::turn::TurnBuildOptions {
                            phase: aiperf_core::model::exchange::credit::CreditPhase::Profiling,
                            ..Default::default()
                        },
                    )
                    .unwrap();
                assert_eq!(first.timestamp_ms, Some(100.0));
                assert_eq!(first.deferred_body, defer);
                let metadata = source.next_turn_metadata(&first).unwrap();
                assert_eq!(metadata.timestamp_ms, Some(800.0));
                assert_eq!(metadata.delay_ms, (!ignore).then_some(400.0));
                let next = if defer {
                    session
                        .build_deferred_turn(
                            1,
                            None,
                            aiperf_core::dispatch::turn::TurnBuildOptions {
                                phase: aiperf_core::model::exchange::credit::CreditPhase::Profiling,
                                ..Default::default()
                            },
                        )
                        .unwrap()
                } else {
                    let response = aiperf_core::dispatch::turn::ReplyCapturePreparation::ready(
                        aiperf_core::model::exchange::credit::TurnResponse {
                            text: String::new(),
                            assistant_message: None,
                            assistant_raw_messages: None,
                            output_token_ids: None,
                            completion_tokens: Some(0),
                            client_completion_tokens: None,
                            terminal:
                                aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed,
                        },
                    )
                    .await
                    .unwrap();
                    source
                        .next_turn(
                            &first,
                            response,
                            aiperf_core::dispatch::turn::TurnBuildOptions {
                                phase: aiperf_core::model::exchange::credit::CreditPhase::Profiling,
                                ..Default::default()
                            },
                        )
                        .unwrap()
                        .unwrap()
                };
                assert_eq!(next.timestamp_ms, Some(800.0));
                assert_eq!(next.delay_ms, (!ignore).then_some(400.0));
                assert_eq!(next.deferred_body, defer);
                assert_eq!(next.turn_index, 1);
                assert_eq!(next.num_turns, 2);
                assert_eq!(view.metadata_at(position).unwrap(), &original);
                assert_eq!(resident.conversations()[0].turns[1].delay_ms, Some(400.0));
            }
        }
    }
}

/// One phase's worth of draws using the native-default source root policy.
fn phase_draws(
    factory: &PreparedNativeConversationSourceFactory<'_>,
    view: &aiperf_workloads::dataset::ResidentDatasetView,
    model: &str,
    phase_index: usize,
    dataset_rng_root: RngRoot,
    phase_draw_base: u64,
) -> Vec<String> {
    let phase_rng = scheduled_dataset_sampler_root(
        dataset_rng_root,
        dataset_rng_root,
        phase_index,
        RuntimeRngBackend::Rust,
    );
    let mut source = factory
        .build(
            view.clone(),
            model.to_owned(),
            1,
            phase_rng,
            Arc::new(TiktokenTokenizer::builtin()),
            false,
            phase_draw_base,
            None,
        )
        .unwrap();
    (0..16)
        .map(|_| source.next(None).unwrap().conversation_id)
        .collect()
}

/// Direct source draws share the owned sampler cursor rather than rebuilding
/// it on a phase-derived seed. This bypasses workload construction/admission
/// prefetch and does not prove issued-request continuity.
#[tokio::test]
async fn run_scoped_sampler_continues_across_phases() {
    let model = "mock-model";
    let dataset = random_sampled_dataset(model).await;
    let view = aiperf_workloads::dataset::ResidentDatasetView::full(Arc::new(dataset));
    let samplers = aiperf_workloads::dataset::SamplerRegistry::with_builtin_strategies().unwrap();
    let dataset_rng_root = RngRoot::new(Some(31));
    let factory = || PreparedNativeConversationSourceFactory {
        endpoint_resolver: prepared_chat_resolver(),
        samplers: &samplers,
        materializer: Arc::new(aiperf_workloads::dataset::EndpointRequestMaterializer),
        defer_grpc_operations: false,
        ignore_trace_delays: false,
        end_conversation_on_truncation: false,
        cache_bust_media_uuids: false,
        worker_group_partition: None,
        whole_corpus_positions: false,
        run_sampler: RunScopedSampler::new(),
    };

    // One run-scoped factory serving both phases, as every call site builds it.
    let shared = factory();
    let mut continued = phase_draws(&shared, &view, model, 0, dataset_rng_root, 0);
    continued.extend(phase_draws(&shared, &view, model, 1, dataset_rng_root, 0));

    // The same 32 draws taken without ever crossing a phase boundary: the
    // run's sequence must not notice where the boundary fell.
    let uninterrupted = {
        let single = factory();
        let mut draws = phase_draws(&single, &view, model, 0, dataset_rng_root, 0);
        draws.extend(phase_draws(&single, &view, model, 0, dataset_rng_root, 0));
        draws
    };
    assert_eq!(
        continued, uninterrupted,
        "phase two must continue the run's one cursor across the boundary"
    );

    // A sampler rebuilt for phase two rewinds the cursor and re-enters the
    // corpus on its own per-phase seed; the authored order must still hold.
    // That this differs is what makes the equality above load-bearing.
    let rebuilt = phase_draws(&factory(), &view, model, 1, dataset_rng_root, 0);
    assert_ne!(
        continued[16..],
        rebuilt[..],
        "a per-phase sampler restarts rather than continues"
    );
}

#[tokio::test]
async fn phase_plan_cancellation_policy_uses_run_root_for_python_parity() {
    let model = "mock-model";
    let phase: PhaseSpec = serde_json::from_value(json!({
        "name": "cancellation_stress",
        "kind": "profiling",
        "exclude_from_results": false,
        "type": "concurrency",
        "concurrency": 4,
        "requests": 8,
        "cancellation": {"rate": 50, "delay": 0}
    }))
    .unwrap();
    let dataset = sequential_dataset(model).await;
    let view = aiperf_workloads::dataset::ResidentDatasetView::full(Arc::new(dataset));
    let samplers = aiperf_workloads::dataset::SamplerRegistry::with_builtin_strategies().unwrap();
    let factory = PreparedNativeConversationSourceFactory {
        endpoint_resolver: prepared_chat_resolver(),
        samplers: &samplers,
        materializer: Arc::new(aiperf_workloads::dataset::EndpointRequestMaterializer),
        defer_grpc_operations: false,
        ignore_trace_delays: false,
        end_conversation_on_truncation: false,
        cache_bust_media_uuids: false,
        worker_group_partition: None,
        whole_corpus_positions: false,
        run_sampler: RunScopedSampler::new(),
    };
    let phases = [phase.clone()];
    let shared = native_scheduled_resources(&phases);
    let plan = build_native_scheduled_phase_plan_with_source_factory(
        2,
        Some(1),
        Some(2),
        &phase,
        false,
        &view,
        model,
        1,
        RngRoot::new(Some(31)),
        RngRoot::new(Some(42)),
        // Single-issuer wiring: the cancellation slot carries the run
        // root, exactly as compose_sidecars and the offline path pass it.
        RngRoot::new(Some(42)),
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
        // Single-phase tests: no prior-phase draws, and these sources are
        // unpartitioned (Owned), so the base is inert.
        0,
        None,
        ModuloWorkerGroupPartition::direct(),
        aiperf_workloads::scheduling::user_centric::UserCentricPhaseScope::single(),
    )
    .unwrap();

    let mut from_plan = plan.ancillary.cancellation_policy.unwrap();
    let mut reference =
        aiperf_workloads::timing::BernoulliFixedDelay::new(Some(50.0), 0.0, RngRoot::new(Some(42)))
            .unwrap();
    let observed: Vec<_> = (0..8)
        .map(|_| from_plan.next_cancel_delay_ns(aiperf_workloads::timing::Phase::Profiling))
        .collect();
    let expected: Vec<_> = (0..8)
        .map(|_| reference.next_cancel_delay_ns(aiperf_workloads::timing::Phase::Profiling))
        .collect();

    assert_eq!(observed, expected);
}

/// The cancellation policy must draw from the dedicated cancellation root
/// slot, never from the run root that feeds arrival and ramp. Distinct
/// roots make a swapped argument observable: the plan's draws must match a
/// reference policy built on the cancellation root and differ from one
/// built on the run root.
#[tokio::test]
async fn phase_plan_cancellation_policy_uses_cancellation_rng_root() {
    let model = "mock-model";
    let phase: PhaseSpec = serde_json::from_value(json!({
        "name": "cancellation_stress",
        "kind": "profiling",
        "exclude_from_results": false,
        "type": "concurrency",
        "concurrency": 4,
        "requests": 8,
        "cancellation": {"rate": 50, "delay": 0}
    }))
    .unwrap();
    let dataset = sequential_dataset(model).await;
    let view = aiperf_workloads::dataset::ResidentDatasetView::full(Arc::new(dataset));
    let samplers = aiperf_workloads::dataset::SamplerRegistry::with_builtin_strategies().unwrap();
    let factory = PreparedNativeConversationSourceFactory {
        endpoint_resolver: prepared_chat_resolver(),
        samplers: &samplers,
        materializer: Arc::new(aiperf_workloads::dataset::EndpointRequestMaterializer),
        defer_grpc_operations: false,
        ignore_trace_delays: false,
        end_conversation_on_truncation: false,
        cache_bust_media_uuids: false,
        worker_group_partition: None,
        whole_corpus_positions: false,
        run_sampler: RunScopedSampler::new(),
    };
    let phases = [phase.clone()];
    let shared = native_scheduled_resources(&phases);
    let plan = build_native_scheduled_phase_plan_with_source_factory(
        2,
        Some(1),
        Some(2),
        &phase,
        false,
        &view,
        model,
        1,
        RngRoot::new(Some(31)),
        RngRoot::new(Some(42)),
        RngRoot::new(Some(7)),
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
        // Single-phase tests: no prior-phase draws, and these sources are
        // unpartitioned (Owned), so the base is inert.
        0,
        None,
        ModuloWorkerGroupPartition::direct(),
        aiperf_workloads::scheduling::user_centric::UserCentricPhaseScope::single(),
    )
    .unwrap();

    let mut from_plan = plan.ancillary.cancellation_policy.unwrap();
    let mut on_cancellation_root =
        aiperf_workloads::timing::BernoulliFixedDelay::new(Some(50.0), 0.0, RngRoot::new(Some(7)))
            .unwrap();
    let mut on_run_root =
        aiperf_workloads::timing::BernoulliFixedDelay::new(Some(50.0), 0.0, RngRoot::new(Some(42)))
            .unwrap();
    let observed: Vec<_> = (0..8)
        .map(|_| from_plan.next_cancel_delay_ns(aiperf_workloads::timing::Phase::Profiling))
        .collect();
    let cancellation_draws: Vec<_> = (0..8)
        .map(|_| {
            on_cancellation_root.next_cancel_delay_ns(aiperf_workloads::timing::Phase::Profiling)
        })
        .collect();
    let run_root_draws: Vec<_> = (0..8)
        .map(|_| on_run_root.next_cancel_delay_ns(aiperf_workloads::timing::Phase::Profiling))
        .collect();

    assert_eq!(
        observed, cancellation_draws,
        "the plan's cancellation policy must draw from the cancellation root"
    );
    assert_ne!(
        observed, run_root_draws,
        "drawing from the run root instead is the swapped-argument bug"
    );
}

/// A deterministically-ordered corpus, so the sampler exposes a closed-form
/// `at_position` and the source selects `DrawMode::Position`.
async fn sequential_dataset(model: &str) -> Dataset {
    // 17, not 16: with a 4-wide shard stride, a 16-conversation corpus
    // makes every phase's owned-position cycle land back on the same
    // four sessions regardless of whether the cursor continues or
    // restarts, so `Owned`, `Position`, and a hypothetically-fixed
    // `Position` all draw the identical sequence -- the equality below
    // would pass even if `Position` addressing were never selected. A
    // corpus size coprime with the stride breaks that coincidence.
    let conversations = (0..17)
        .map(|index| {
            json!({
                "session_id": format!("session_{index:04}"),
                "turns": [{"text": format!("prompt {index}"), "output_length": 1}],
            })
        })
        .collect::<Vec<_>>();
    let mut load = aiperf_workloads::dataset::LoadConfig::new(
        aiperf_workloads::dataset::DatasetSource::Inline(json!(conversations)),
    );
    load.sampling_strategy = Some("sequential".into());
    aiperf_workloads::dataset::loaders::LoaderRegistry::with_core_formats()
        .unwrap()
        .build_dataset(
            Some("multi_turn"),
            &load,
            &aiperf_workloads::dataset::loaders::compose::ComposeConfig::new(
                model,
                RngRoot::new(Some(1)),
            ),
            &TiktokenTokenizer::builtin(),
        )
        .await
        .unwrap()
}

#[tokio::test]
async fn fixed_schedule_plan_anchors_stop_totals_to_each_shards_own_partition() {
    // 8 two-turn conversations windowed to 4
    // (8 turns). At W4 every shard's plan must carry its OWN partition's
    // totals (1 conversation, 2 turns) so merged progress sums to the
    // trace's 8 turns / 4 conversations — never each shard re-anchored
    // to the full view (which summed to 32/16).
    let model = "mock-model";
    let conversations = (0..8)
        .map(|index| {
            json!({
                "session_id": format!("s{index}"),
                "turns": [
                    {"timestamp": 1000 + index * 10, "text": format!("prompt {index}a"), "output_length": 1},
                    {"delay": 5, "text": format!("prompt {index}b"), "output_length": 1},
                ],
            })
        })
        .collect::<Vec<_>>();
    let mut load = aiperf_workloads::dataset::LoadConfig::new(
        aiperf_workloads::dataset::DatasetSource::Inline(json!(conversations)),
    );
    load.sampling_strategy = Some("sequential".into());
    let dataset = aiperf_workloads::dataset::loaders::LoaderRegistry::with_core_formats()
        .unwrap()
        .build_dataset(
            Some("multi_turn"),
            &load,
            &aiperf_workloads::dataset::loaders::compose::ComposeConfig::new(
                model,
                RngRoot::new(Some(1)),
            ),
            &TiktokenTokenizer::builtin(),
        )
        .await
        .unwrap();
    let view = aiperf_workloads::dataset::ResidentDatasetView::full(Arc::new(dataset));
    let phase: PhaseSpec = serde_json::from_value(json!({
        "name": "trace",
        "kind": "profiling",
        "exclude_from_results": false,
        "type": "fixed_schedule",
        "auto_offset": false,
        "start_offset": 1030,
        "end_offset": 1060
    }))
    .unwrap();
    let samplers = aiperf_workloads::dataset::SamplerRegistry::with_builtin_strategies().unwrap();
    let build = |phase: &PhaseSpec, partition: Option<ModuloWorkerGroupPartition>| {
        let factory = PreparedNativeConversationSourceFactory {
            endpoint_resolver: prepared_chat_resolver(),
            samplers: &samplers,
            materializer: Arc::new(aiperf_workloads::dataset::EndpointRequestMaterializer),
            defer_grpc_operations: false,
            ignore_trace_delays: false,
            end_conversation_on_truncation: false,
            cache_bust_media_uuids: false,
            worker_group_partition: partition,
            whole_corpus_positions: false,
            run_sampler: RunScopedSampler::new(),
        };
        let shared = native_scheduled_resources(std::slice::from_ref(phase));
        build_native_scheduled_phase_plan_with_source_factory(
            0,
            None,
            Some(0),
            phase,
            false,
            &view,
            model,
            1,
            RngRoot::new(Some(31)),
            RngRoot::new(Some(42)),
            RngRoot::new(Some(42)),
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
            0,
            None,
            ModuloWorkerGroupPartition::direct(),
            aiperf_workloads::scheduling::user_centric::UserCentricPhaseScope::single(),
        )
        .unwrap()
    };

    // The single-worker path is unchanged: the unpartitioned view is the
    // whole windowed population (4 conversations, 8 turns).
    let single = build(&phase, None);
    assert_eq!(single.config.stop.total_expected_requests, Some(8));
    assert_eq!(single.config.stop.expected_num_sessions, Some(4));

    // At W4 each shard anchors to its own partition: modulo ownership
    // over the windowed sampleable set [s3, s4, s5, s6] gives every shard
    // exactly one conversation (2 turns).
    let mut merged_turns = 0_u64;
    let mut merged_sessions = 0_u64;
    for shard in 0..4_u32 {
        let plan = build(
            &phase,
            Some(
                aiperf_core::model::distributed::ModuloWorkerGroupPartition::new(shard, 4).unwrap(),
            ),
        );
        assert_eq!(
            plan.config.stop.total_expected_requests,
            Some(2),
            "shard {shard} must anchor to its own partition, not the full view"
        );
        assert_eq!(plan.config.stop.expected_num_sessions, Some(1));
        merged_turns += plan.config.stop.total_expected_requests.unwrap();
        merged_sessions += plan.config.stop.expected_num_sessions.unwrap();
    }
    assert_eq!(
        (merged_turns, merged_sessions),
        (8, 4),
        "merged sharded progress must sum to the trace's totals, not quadruple them"
    );

    // A tighter authored wire cap is covered by
    // `fixed_schedule_plan_preserves_request_cap_within_trace_dimensions`.
}

#[tokio::test]
async fn scheduled_factory_shares_marker_identity_without_marking_inputs() {
    use aiperf_core::model::exchange::cache_bust::CacheBustTarget;
    use aiperf_core::model::exchange::cache_bust::build_cache_bust_marker;
    use aiperf_core::model::exchange::credit::CreditPhase;

    let model = "mock-model";
    let view = aiperf_workloads::dataset::ResidentDatasetView::full(Arc::new(
        sequential_dataset(model).await,
    ));
    let samplers = aiperf_workloads::dataset::SamplerRegistry::with_builtin_strategies().unwrap();
    let factory = PreparedNativeConversationSourceFactory {
        endpoint_resolver: prepared_chat_resolver(),
        samplers: &samplers,
        materializer: Arc::new(aiperf_workloads::dataset::EndpointRequestMaterializer),
        defer_grpc_operations: true,
        ignore_trace_delays: false,
        end_conversation_on_truncation: false,
        cache_bust_media_uuids: false,
        worker_group_partition: None,
        whole_corpus_positions: false,
        run_sampler: RunScopedSampler::new(),
    };
    for ordinal in 0..2 {
        let mut source = factory
            .build(
                view.clone(),
                model.to_owned(),
                1,
                RngRoot::new(Some(7)),
                Arc::new(TiktokenTokenizer::builtin()),
                true,
                0,
                Some(("cache-probe", CacheBustTarget::SystemPrefix)),
            )
            .unwrap();
        let marker_phase = source.cache_bust_phase().unwrap();
        marker_phase.activate(ordinal as u64).unwrap();
        let inputs = source.materialize_input_payloads().unwrap().unwrap();
        assert!(!inputs.is_empty());
        for input in inputs {
            for payload in input.payloads {
                assert!(!String::from_utf8_lossy(&payload).contains("[rid:"));
            }
        }
        let session = source.next(None).unwrap();
        let turn = session
            .build_deferred_turn(
                0,
                None,
                aiperf_core::dispatch::turn::TurnBuildOptions {
                    phase: CreditPhase::Profiling,
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(
            turn.cache_bust.unwrap().text.as_ref(),
            build_cache_bust_marker(
                "cache-probe",
                ordinal,
                ordinal,
                &session.conversation_id,
                CacheBustTarget::SystemPrefix,
            )
            .unwrap()
        );
        assert_eq!(marker_phase.seal().unwrap(), ordinal as u64 + 1);
    }
    assert!(
        factory
            .run_sampler
            .cache_bust_markers("different-run", CacheBustTarget::SystemPrefix, None)
            .is_err()
    );
    assert!(
        factory
            .run_sampler
            .cache_bust_markers("cache-probe", CacheBustTarget::SystemSuffix, None)
            .is_err()
    );
}

#[tokio::test]
async fn grpc_deferred_dispatch_does_not_make_inputs_artifacts_bodyless() {
    let model = "mock-model";
    let view = aiperf_workloads::dataset::ResidentDatasetView::full(Arc::new(
        sequential_dataset(model).await,
    ));
    let samplers = aiperf_workloads::dataset::SamplerRegistry::with_builtin_strategies().unwrap();
    let factory = PreparedNativeConversationSourceFactory {
        endpoint_resolver: prepared_chat_resolver(),
        samplers: &samplers,
        materializer: Arc::new(aiperf_workloads::dataset::EndpointRequestMaterializer),
        defer_grpc_operations: true,
        ignore_trace_delays: false,
        end_conversation_on_truncation: false,
        cache_bust_media_uuids: false,
        worker_group_partition: None,
        whole_corpus_positions: false,
        run_sampler: RunScopedSampler::new(),
    };
    let source = factory
        .build(
            view,
            model.to_string(),
            1,
            RngRoot::new(Some(7)),
            Arc::new(TiktokenTokenizer::builtin()),
            true,
            0,
            None,
        )
        .expect("gRPC source builds");

    let sessions = source
        .materialize_input_payloads()
        .expect("artifact projection must use materialized request bodies")
        .expect("reproducible single-turn corpus has inputs");
    assert!(!sessions.is_empty());
    assert!(sessions.iter().all(|session| !session.payloads.is_empty()));
}

fn models() -> ModelsSpec {
    serde_json::from_value(json!({
        "strategy": "round_robin",
        "items": [{"name": "mock-model"}]
    }))
    .unwrap()
}

async fn synthetic_dataset_for_prompt_corpus(
    corpus: &str,
    input_tokens: usize,
    tokenizer: &dyn TextTokenizer,
    requires_raw_token_ids: bool,
) -> Dataset {
    let spec = synthetic(json!({
        "entries": 1,
        "random_seed": 17,
        "prompts": {
            "isl": {"value": input_tokens as f64},
            "corpus": corpus
        }
    }));
    let registry = aiperf_workloads::input::dataset_builders::builtin_dataset_formats();
    build_synthetic_dataset(
        &spec,
        SyntheticDatasetBuildContext {
            cancellation: None,
            dataset_formats: &registry,
            models: &models(),
            rng_root: RngRoot::new(Some(17)),
            tokenizer,
            rankings: false,
            media_generator_factory: Arc::new(
                aiperf_workloads::dataset::synthesis::generator::NativeSyntheticMediaGeneratorFactory::default(
                ),
            ),
            prompt_budget: Default::default(),
            requires_raw_token_ids,
            token_context_policy: aiperf_core::endpoints::TokenContextPolicy::None,
            load_timing: None,
        },
    )
    .await
    .unwrap()
}

async fn file_trace_dataset_for_prompt_corpus(
    corpus: &str,
    hash_ids: serde_json::Value,
    tokenizer: &dyn TextTokenizer,
) -> Dataset {
    let spec: FileDatasetSpec = serde_json::from_value(json!({
        "format": "mooncake_trace",
        "records": [{
            "session_id": "root",
            "input_length": 16,
            "output_length": 3,
            "hash_ids": hash_ids,
        }],
        "prompts": {
            "corpus": corpus
        }
    }))
    .unwrap();
    let registry = aiperf_workloads::input::dataset_builders::builtin_dataset_formats();
    build_file_dataset(
        &spec,
        FileDatasetBuildContext {
            endpoint_extra: None,
            inline_message_lowerer: None,
            media_resolver: None,
            dataset_formats: &registry,
            models: &models(),
            run_rng_root: RngRoot::new(Some(23)),
            tokenizer,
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
    .unwrap()
}

fn first_text_tokens(dataset: &Dataset, tokenizer: &dyn TextTokenizer) -> Vec<u32> {
    let handle = dataset.conversations()[0].turns[0].content[0].handles[0];
    let store = dataset.segments();
    let node = store.node(handle).unwrap();
    let aiperf_core::segment_store::segment::ContentMetadata::Text { token_count, .. } =
        node.metadata
    else {
        panic!("synthetic prompt must be stored as text");
    };
    let bytes = store.bytes(node.bytes.unwrap()).unwrap();
    let text = std::str::from_utf8(bytes).unwrap();
    let tokens = tokenizer.encode(text).unwrap();
    assert_eq!(tokens.len(), token_count as usize);
    tokens
}

fn write_baseten_fixture(directory: &std::path::Path) -> PathBuf {
    use std::sync::Arc as StdArc;

    use parquet::data_type::{ByteArrayType, Int64Type};
    use parquet::file::writer::SerializedFileWriter;
    use parquet::schema::parser::parse_message_type;

    let schema = StdArc::new(
        parse_message_type(
            "message schema {
                REQUIRED INT64 timestamp_start_unix_ms;
                REQUIRED BYTE_ARRAY prompt (UTF8);
                REQUIRED INT64 input_tokens;
                REQUIRED INT64 output_tokens;
                REQUIRED BYTE_ARRAY provided_session_id (UTF8);
                REQUIRED INT64 duration_e2e_ms;
            }",
        )
        .unwrap(),
    );
    let path = directory.join("baseten.parquet");
    let file = std::fs::File::create(&path).unwrap();
    let mut writer = SerializedFileWriter::new(file, schema, Default::default()).unwrap();
    let mut row_group = writer.next_row_group().unwrap();

    let mut column = row_group.next_column().unwrap().unwrap();
    column
        .typed::<Int64Type>()
        .write_batch(&[0_i64], None, None)
        .unwrap();
    column.close().unwrap();

    let mut column = row_group.next_column().unwrap().unwrap();
    column
        .typed::<ByteArrayType>()
        .write_batch(
            &[parquet::data_type::ByteArray::from(b"hi".to_vec())],
            None,
            None,
        )
        .unwrap();
    column.close().unwrap();

    let mut column = row_group.next_column().unwrap().unwrap();
    column
        .typed::<Int64Type>()
        .write_batch(&[3_i64], None, None)
        .unwrap();
    column.close().unwrap();

    let mut column = row_group.next_column().unwrap().unwrap();
    column
        .typed::<Int64Type>()
        .write_batch(&[100_i64], None, None)
        .unwrap();
    column.close().unwrap();

    let mut column = row_group.next_column().unwrap().unwrap();
    column
        .typed::<ByteArrayType>()
        .write_batch(
            &[parquet::data_type::ByteArray::from(b"s1".to_vec())],
            None,
            None,
        )
        .unwrap();
    column.close().unwrap();

    let mut column = row_group.next_column().unwrap().unwrap();
    column
        .typed::<Int64Type>()
        .write_batch(&[0_i64], None, None)
        .unwrap();
    column.close().unwrap();

    row_group.close().unwrap();
    writer.close().unwrap();
    path
}

/// A two-record SageMaker data-capture JSONL: each endpoint input carries its
/// own `messages` and `max_tokens`, and the output records a prompt-token
/// count. Distinct `inferenceTime` values give the loader a stable order.
fn write_sagemaker_capture_fixture(directory: &std::path::Path) -> PathBuf {
    write_sagemaker_capture_fixture_with_prompt_tokens(directory, Some(28))
}

/// [`write_sagemaker_capture_fixture`] with the recorded `usage.prompt_tokens`
/// supplied (or omitted when `None`) on both captured responses.
fn write_sagemaker_capture_fixture_with_prompt_tokens(
    directory: &std::path::Path,
    prompt_tokens: Option<u64>,
) -> PathBuf {
    let record = |content: &str, max_tokens: u64, inference_time: &str| {
        let encode = |payload: serde_json::Value| serde_json::to_string(&payload).unwrap();
        let usage = match prompt_tokens {
            Some(tokens) => json!({"prompt_tokens": tokens, "completion_tokens": 5}),
            None => json!({"completion_tokens": 5}),
        };
        json!({
            "captureData": {
                "endpointInput": {
                    "data": encode(json!({
                        "messages": [{"role": "user", "content": content}],
                        "max_tokens": max_tokens,
                    })),
                    "encoding": "JSON",
                },
                "endpointOutput": {
                    "data": encode(json!({"usage": usage})),
                    "encoding": "JSON",
                },
            },
            "eventMetadata": {"eventId": "e-1", "inferenceTime": inference_time},
        })
    };
    let body = [
        record("first captured request", 50, "2026-04-29T00:00:00Z"),
        record("second captured request", 80, "2026-04-29T00:00:02.003Z"),
    ]
    .iter()
    .map(|value| serde_json::to_string(value).unwrap())
    .collect::<Vec<_>>()
    .join("\n");
    let path = directory.join("capture.jsonl");
    std::fs::write(&path, format!("{body}\n")).unwrap();
    path
}

#[test]
fn authored_seamless_is_incoming_for_every_transition() {
    assert_eq!(
        lowered_seamless_handoffs(&[false, true, false, true]),
        [true, false, true, false]
    );
    assert_eq!(lowered_seamless_handoffs(&[true, false]), [false, false]);
}

fn lowered_seamless_handoffs(authored: &[bool]) -> Vec<bool> {
    let phases = authored
        .iter()
        .enumerate()
        .map(|(index, &seamless)| {
            serde_json::from_value(json!({
                "type": "concurrency",
                "name": format!("phase-{index}"),
                "exclude_from_results": false,
                "requests": 1,
                "concurrency": 1,
                "seamless": seamless
            }))
            .unwrap()
        })
        .collect::<Vec<PhaseSpec>>();

    phases
        .iter()
        .enumerate()
        .map(|(index, phase)| {
            phase_config(phase, phase_seamless_to_next(&phases, index))
                .unwrap()
                .seamless
        })
        .collect()
}

#[test]
fn complete_synthetic_shape_maps_to_native_generation_config() {
    let spec = synthetic(json!({
        "entries": 3,
        "random_seed": 41,
        "sampling": "shuffle",
        "prompts": {
            "isl": {"value": 12.0},
            "osl": {"value": 5.0},
            "block_size": 16,
            "batch_size": 2,
            "sequence_distribution": [
                {
                    "isl": {"value": 12.0},
                    "osl": {"value": 5.0},
                    "probability": 40.0
                },
                {
                    "isl": {"mean": 24.0, "stddev": 2.0},
                    "osl": {"mean": 7.0, "stddev": 1.0},
                    "probability": 60.0
                }
            ]
        },
        "prefix_prompts": {
            "shared_system_length": 4,
            "user_context_length": 3
        },
        "turns": {"value": 2.0},
        "turn_delay_ms": {"value": 7.0},
        "turn_delay_ratio": 0.5,
        "images": {
            "batch_size": 1,
            "width": {"value": 8.0},
            "height": {"value": 6.0},
            "format": "png",
            "source": "noise",
            "source_sampling": "random-with-replacement"
        },
        "audio": {
            "batch_size": 1,
            "length": {"value": 0.02},
            "format": "wav",
            "sample_rates": [16.0],
            "depths": [16],
            "channels": 1
        },
        "video": {
            "batch_size": 1,
            "duration": 0.25,
            "fps": 4,
            "width": 8,
            "height": 6,
            "format": "webm",
            "codec": "libvpx-vp9",
            "synth_type": "grid_clock",
            "audio": {
                "sample_rate": 44.1,
                "channels": 1,
                "codec": "libvorbis",
                "depth": 16
            }
        },
        "rankings": {
            "passages": {"value": 3.0},
            "passage_tokens": {"value": 9.0},
            "query_tokens": {"value": 4.0}
        }
    }));

    let native = synthetic_config(&spec).unwrap();

    assert_eq!(native.entries, 3);
    assert_eq!(native.prompts.unwrap().batch_size, 2);
    assert_eq!(native.prefixes.shared_system_tokens, Some(4));
    assert_eq!(native.prefixes.user_context_tokens, Some(3));
    assert_eq!(native.images.unwrap().format, SyntheticImageFormat::Png);
    assert_eq!(native.audio.unwrap().sample_rates_hz, vec![16_000]);
    let video = native.video.unwrap();
    assert_eq!((video.width, video.height), (8, 6));
    assert_eq!(video.pattern, SyntheticVideoPattern::GridClock);
    assert_eq!(video.audio.sample_rate_hz, 44_100);
    assert_eq!(native.rankings.unwrap().query_tokens.expected_value(), 4.0);
    let paired = sequence_length_distribution(
        spec.prompts
            .as_ref()
            .unwrap()
            .sequence_distribution
            .as_deref()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(paired.pairs()[1].input_seq_len, 24);
    assert_eq!(paired.pairs()[1].input_seq_len_stddev, 2.0);
    assert_eq!(paired.pairs()[1].output_seq_len_stddev, 1.0);
}

#[test]
fn synthetic_image_and_audio_batch_size_are_disabled_when_expected_value_is_zero() {
    // Python's `_include_image`/`_include_audio` gate on `_expected(distribution) > 0`, unlike
    // `_include_video`'s raw width/height truthiness. Confirmed against a real
    // Python run:
    //   ImageConfig(batch_size=3, width=0, height=0) -> _expected(width) == 0.0
    //     -> _include_image == False
    //   AudioConfig(batch_size=3, length=0) -> _expected(length) == 0.0
    //     -> _include_audio == False
    // `synthetic_image()`/`synthetic_audio()` in dataset_build.rs must zero
    // batch_size under the same condition.
    let spec = synthetic(json!({
        "entries": 1,
        "images": {
            "batch_size": 3,
            "width": {"value": 0.0},
            "height": {"value": 0.0},
            "format": "png",
            "source": "noise",
            "source_sampling": "random-with-replacement"
        },
        "audio": {
            "batch_size": 3,
            "length": {"value": 0.0},
            "format": "wav",
            "sample_rates": [16.0],
            "depths": [16],
            "channels": 1
        }
    }));

    let native = synthetic_config(&spec).unwrap();
    assert_eq!(
        native.images.unwrap().batch_size,
        0,
        "image.batch_size must be forced to 0 when width/height expected value is 0, \
         matching Python's _include_image=False"
    );
    assert_eq!(
        native.audio.unwrap().batch_size,
        0,
        "audio.batch_size must be forced to 0 when length expected value is 0, \
         matching Python's _include_audio=False"
    );
}

fn synthetic_image_spec(source: &str) -> SyntheticImageSpec {
    synthetic(json!({
        "entries": 1,
        "images": {
            "batch_size": 1,
            "width": {"value": 8.0},
            "height": {"value": 8.0},
            "format": "png",
            "source": source,
            "source_sampling": "random-with-replacement"
        }
    }))
    .images
    .expect("images spec")
}

#[test]
fn image_source_directory_expands_home_tilde() {
    // Oracle `ImageConfig.source` directory values pass through
    // `Path.expanduser()`; native expands
    // at engine lowering (dataset_build.rs synthetic_image).
    let Some(home) = std::env::var_os("HOME")
        .filter(|value| !value.is_empty())
        .or_else(|| std::env::var_os("USERPROFILE").filter(|value| !value.is_empty()))
    else {
        return;
    };
    let config = synthetic_image(&synthetic_image_spec("~/aiperf-image-source-probe"))
        .expect("image config");
    let mut expected = PathBuf::from(home);
    expected.push("aiperf-image-source-probe");
    assert!(
        matches!(config.source, SyntheticImageSource::Directory(ref dir) if *dir == expected),
        "expected {expected:?}, got {:?}",
        config.source
    );
}

#[test]
fn image_source_enum_names_are_not_tilde_expanded() {
    // The oracle tries the enum names before constructing a Path, so
    // `noise`/`assets` must keep their builtin meaning.
    let noise = synthetic_image(&synthetic_image_spec("noise")).expect("image config");
    assert!(matches!(noise.source, SyntheticImageSource::Noise));
    let assets = synthetic_image(&synthetic_image_spec("assets")).expect("image config");
    assert!(matches!(assets.source, SyntheticImageSource::BundledAssets));
}

#[test]
fn image_source_enum_names_match_case_insensitively() {
    // Oracle parity: `ImageSource` is a `CaseInsensitiveStrEnum`, so any
    // ASCII casing of `noise`/`assets` resolves to the enum member (pinned
    // ai-dynamo/aiperf @ 62510dc2b). Live pinned-oracle probe:
    // Noise/NOISE/nOiSe -> NOISE; Assets/ASSETS/aSsEtS -> ASSETS.
    for spelling in ["Noise", "NOISE", "nOiSe"] {
        let config = synthetic_image(&synthetic_image_spec(spelling)).expect("image config");
        assert!(
            matches!(config.source, SyntheticImageSource::Noise),
            "{spelling:?} must resolve to Noise"
        );
    }
    for spelling in ["Assets", "ASSETS", "aSsEtS"] {
        let config = synthetic_image(&synthetic_image_spec(spelling)).expect("image config");
        assert!(
            matches!(config.source, SyntheticImageSource::BundledAssets),
            "{spelling:?} must resolve to BundledAssets"
        );
    }
}

#[test]
fn image_source_non_members_stay_directory_with_original_string() {
    // Oracle parity: strings that are not case-insensitive enum spellings
    // fall through to `Path(value).expanduser()`, which preserves case, dashes, and
    // whitespace. Live pinned-oracle probe: `noise `, ` noise`, `no-ise`,
    // `assets2` -> Path. Empty string: oracle `Path("")` normalizes to
    // `PosixPath('.')`; native keeps the empty path — a pre-existing
    // representation delta inside the same directory fallback, disclosed.
    for spelling in ["noise ", " noise", "no-ise", "assets2", ""] {
        let config = synthetic_image(&synthetic_image_spec(spelling)).expect("image config");
        assert!(
            matches!(config.source, SyntheticImageSource::Directory(ref dir) if dir.as_path() == Path::new(spelling)),
            "{spelling:?} must stay a literal Directory, got {:?}",
            config.source
        );
    }
}

#[test]
fn image_source_tilde_path_preserves_case() {
    // `~/Assets` is not an enum spelling; the oracle expands it to
    // `$HOME/Assets` with case preserved, so the native Directory fallback
    // must not lowercase it either.
    let Some(home) = std::env::var_os("HOME")
        .filter(|value| !value.is_empty())
        .or_else(|| std::env::var_os("USERPROFILE").filter(|value| !value.is_empty()))
    else {
        return;
    };
    let config = synthetic_image(&synthetic_image_spec("~/Assets")).expect("image config");
    let mut expected = PathBuf::from(home);
    expected.push("Assets");
    assert!(
        matches!(config.source, SyntheticImageSource::Directory(ref dir) if *dir == expected),
        "expected {expected:?}, got {:?}",
        config.source
    );
}

#[test]
fn image_source_tilde_user_stays_literal() {
    // Recorded divergence: the oracle resolves `~user` through the passwd
    // database; native leaves it literal (Python's own failure mode for an
    // unresolvable home also returns the path unchanged).
    let config = synthetic_image(&synthetic_image_spec("~root/images")).expect("image config");
    assert!(
        matches!(config.source, SyntheticImageSource::Directory(ref dir) if dir.as_path() == Path::new("~root/images")),
        "expected literal ~user path, got {:?}",
        config.source
    );
}

#[test]
fn synthetic_video_batch_size_is_disabled_when_width_or_height_is_unset() {
    // Python's `_include_video`
    // is `bool(dataset.video is not None and dataset.video.width and dataset.video.height)`
    // -- raw truthiness of width/height, unlike every other modality's
    // `_expected(distribution) > 0` criterion. `VideoConfig.width`/`height`
    // Python AIPerf video defaults use `None`, so a
    // `video:` section with only `batch_size` set (width/height left unset)
    // must generate zero video, matching Python's behavior of never calling
    // the video generator in that case.
    let spec = synthetic(json!({
        "entries": 1,
        "video": {
            "batch_size": 3,
            "duration": 0.25,
            "fps": 4,
            "format": "webm",
            "codec": "libvpx-vp9",
            "synth_type": "grid_clock",
            "audio": {
                "sample_rate": 44.1,
                "channels": 0,
                "depth": 16
            }
        }
    }));

    let native = synthetic_config(&spec).unwrap();
    let video = native.video.unwrap();
    assert!(!video.dimensions_enabled);
    assert_eq!(
        video.batch_size, 0,
        "video.batch_size must be forced to 0 when width/height are unset, \
         matching Python's _include_video=False; otherwise Rust silently \
         generates 640x480 video that Python never produces"
    );
}

#[tokio::test]
async fn prompt_corpus_selection_reaches_native_text_dataset() {
    let tokenizer = TiktokenTokenizer::builtin();
    let sonnet = synthetic_dataset_for_prompt_corpus("sonnet", 16, &tokenizer, false).await;
    let coding = synthetic_dataset_for_prompt_corpus("coding", 16, &tokenizer, false).await;
    let random = synthetic_dataset_for_prompt_corpus("random", 16, &tokenizer, false).await;

    let sonnet_tokens = first_text_tokens(&sonnet, &tokenizer);
    let coding_tokens = first_text_tokens(&coding, &tokenizer);
    let random_tokens = first_text_tokens(&random, &tokenizer);

    assert_eq!(sonnet.conversations()[0].turns[0].input_tokens, Some(16));
    assert_eq!(coding.conversations()[0].turns[0].input_tokens, Some(16));
    assert_eq!(random.conversations()[0].turns[0].input_tokens, Some(16));
    assert_ne!(coding_tokens, sonnet_tokens);
    assert_ne!(random_tokens, sonnet_tokens);
}

#[tokio::test]
async fn random_prompt_corpus_reaches_native_raw_token_dataset() {
    let dataset = synthetic_dataset_for_prompt_corpus("random", 8, &NoDecodeTokenizer, true).await;
    let turn = &dataset.conversations()[0].turns[0];
    assert_eq!(turn.input_tokens, Some(8));
    let handle = *turn.body.first().expect("raw token handle");
    let aiperf_core::segment_store::segment::ContentMetadata::TokenIds { token_ids } =
        dataset.segments().node(handle).unwrap().metadata
    else {
        panic!("random raw-token prompt must be stored as token IDs");
    };
    assert_eq!(token_ids.len(), 8);
    assert!(!token_ids.contains(&9));
}

#[tokio::test]
async fn random_range_ratio_reaches_composed_native_lengths_in_reference_order() {
    let spec = synthetic(json!({
        "entries": 4,
        "prompts": {
            "isl": {"value": 100.0},
            "osl": {"value": 20.0},
            "corpus": "random",
            "random_range_ratio": {"input": 0.3, "output": 0.5},
            "random_corpus_style": "vllm"
        }
    }));
    let registry = aiperf_workloads::input::dataset_builders::builtin_dataset_formats();
    let dataset = build_synthetic_dataset(
        &spec,
        SyntheticDatasetBuildContext {
            cancellation: None,
            dataset_formats: &registry,
            models: &models(),
            rng_root: RngRoot::new(Some(42)),
            tokenizer: &NoDecodeTokenizer,
            rankings: false,
            media_generator_factory: Arc::new(
                aiperf_workloads::dataset::synthesis::generator::NativeSyntheticMediaGeneratorFactory::default(
                ),
            ),
            prompt_budget: Default::default(),
            requires_raw_token_ids: true,
            token_context_policy: aiperf_core::endpoints::TokenContextPolicy::None,
            load_timing: None,
        },
    )
    .await
    .unwrap();

    let inputs: Vec<_> = dataset
        .conversations()
        .iter()
        .map(|conversation| conversation.turns[0].input_tokens.unwrap())
        .collect();
    let outputs: Vec<_> = dataset
        .conversations()
        .iter()
        .map(|conversation| conversation.turns[0].max_tokens.unwrap())
        .collect();
    assert_eq!(inputs, [75, 117, 109, 96]);
    assert_eq!(outputs, [19, 28, 11, 24]);
}

/// Oracle-captured expectations from the workloads dataset-loader fixture
/// `synthetic_composer_streams_oracle_62510dc2b.json`
/// (pinned ai-dynamo/aiperf @ 62510dc2b): `random_range_ratio` preseeds the pair
/// cache only for the RANDOM corpus;
/// every other corpus
/// live-draws each turn on the derived `models.range_ratio.distribution`
/// PCG64 stream, and a
/// RANDOM-corpus run past the preseed cache continues on that same stream.
#[tokio::test]
async fn random_range_ratio_pairs_follow_oracle_stream_routing() {
    let cases = [
        // Non-RANDOM corpus: no preseed; all six turns live-draw.
        (
            "sonnet",
            3_usize,
            2.0_f64,
            vec![125, 83, 72, 112, 95, 103],
            vec![20, 26, 15, 26, 21, 20],
        ),
        // RANDOM corpus: two preseeded pairs, then the same live stream.
        (
            "random",
            2_usize,
            3.0_f64,
            vec![75, 117, 125, 83, 72, 112],
            vec![22, 19, 20, 26, 15, 26],
        ),
    ];
    for (corpus, entries, turns, expected_inputs, expected_outputs) in cases {
        let spec = synthetic(json!({
            "entries": entries,
            "turns": {"value": turns},
            "prompts": {
                "isl": {"value": 100.0},
                "osl": {"value": 20.0},
                "corpus": corpus,
                "random_range_ratio": 0.3,
                "random_corpus_style": "vllm"
            }
        }));
        let registry = aiperf_workloads::input::dataset_builders::builtin_dataset_formats();
        let dataset = build_synthetic_dataset(
            &spec,
            SyntheticDatasetBuildContext {
                cancellation: None,
                dataset_formats: &registry,
                models: &models(),
                rng_root: RngRoot::new(Some(42)),
                tokenizer: &NoDecodeTokenizer,
                rankings: false,
                media_generator_factory: Arc::new(
                    aiperf_workloads::dataset::synthesis::generator::NativeSyntheticMediaGeneratorFactory::default(),
                ),
                prompt_budget: Default::default(),
                requires_raw_token_ids: true,
                token_context_policy: aiperf_core::endpoints::TokenContextPolicy::None,
                load_timing: None,
            },
        )
        .await
        .unwrap();

        let pairs: Vec<(u64, u32)> = dataset
            .conversations()
            .iter()
            .flat_map(|conversation| conversation.turns.iter())
            .map(|turn| (turn.input_tokens.unwrap(), turn.max_tokens.unwrap()))
            .collect();
        let expected: Vec<(u64, u32)> = expected_inputs
            .into_iter()
            .zip(expected_outputs)
            .map(|(input, output)| (input as u64, output as u32))
            .collect();
        assert_eq!(pairs, expected, "corpus {corpus}");
    }
}

#[tokio::test]
async fn prompt_corpus_selection_reaches_count_only_file_trace_dataset() {
    let tokenizer = TiktokenTokenizer::builtin();
    let sonnet = file_trace_dataset_for_prompt_corpus("sonnet", json!([]), &tokenizer).await;
    let coding = file_trace_dataset_for_prompt_corpus("coding", json!([]), &tokenizer).await;
    let random = file_trace_dataset_for_prompt_corpus("random", json!([]), &tokenizer).await;

    let sonnet_tokens = first_text_tokens(&sonnet, &tokenizer);
    let coding_tokens = first_text_tokens(&coding, &tokenizer);
    let random_tokens = first_text_tokens(&random, &tokenizer);

    assert_eq!(sonnet.conversations()[0].turns[0].input_tokens, Some(16));
    assert_eq!(coding.conversations()[0].turns[0].input_tokens, Some(16));
    assert_eq!(random.conversations()[0].turns[0].input_tokens, Some(16));
    assert_ne!(coding_tokens, sonnet_tokens);
    assert_ne!(random_tokens, sonnet_tokens);
}

#[tokio::test]
async fn prompt_corpus_selection_reaches_hash_backed_file_trace_dataset() {
    let tokenizer = TiktokenTokenizer::builtin();
    let sonnet = file_trace_dataset_for_prompt_corpus("sonnet", json!([7]), &tokenizer).await;
    let coding = file_trace_dataset_for_prompt_corpus("coding", json!([7]), &tokenizer).await;
    let random = file_trace_dataset_for_prompt_corpus("random", json!([7]), &tokenizer).await;

    let sonnet_tokens = first_text_tokens(&sonnet, &tokenizer);
    let coding_tokens = first_text_tokens(&coding, &tokenizer);
    let random_tokens = first_text_tokens(&random, &tokenizer);

    assert_eq!(sonnet.conversations()[0].turns[0].input_tokens, Some(16));
    assert_eq!(coding.conversations()[0].turns[0].input_tokens, Some(16));
    assert_eq!(random.conversations()[0].turns[0].input_tokens, Some(16));
    assert_ne!(coding_tokens, sonnet_tokens);
    assert_ne!(random_tokens, sonnet_tokens);
}

#[tokio::test]
async fn paired_lengths_and_sampling_policy_reach_the_native_dataset() {
    let spec = synthetic(json!({
        "entries": 2,
        "random_seed": 73,
        "sampling": "shuffle",
        "prompts": {
            "batch_size": 1,
            "sequence_distribution": [{
                "isl": {"value": 6.0},
                "osl": {"value": 3.0},
                "probability": 100.0
            }]
        }
    }));
    let registry = aiperf_workloads::input::dataset_builders::builtin_dataset_formats();
    let dataset = build_synthetic_dataset(
        &spec,
        SyntheticDatasetBuildContext {
            cancellation: None,
            dataset_formats: &registry,
            models: &models(),
            rng_root: RngRoot::new(Some(73)),
            tokenizer: &TiktokenTokenizer::builtin(),
            rankings: false,
            media_generator_factory: Arc::new(
                aiperf_workloads::dataset::synthesis::generator::NativeSyntheticMediaGeneratorFactory::default(
                ),
            ),
            prompt_budget: Default::default(),
            requires_raw_token_ids: false,
            token_context_policy: aiperf_core::endpoints::TokenContextPolicy::None,
            load_timing: None,
        },
    )
    .await
    .unwrap();

    assert_eq!(dataset.metadata().sampling_strategy, "shuffle");
    assert_eq!(dataset.conversations().len(), 2);
    for conversation in dataset.conversations() {
        assert_eq!(conversation.turns[0].max_tokens, Some(3));
        assert_eq!(conversation.turns[0].input_tokens, Some(6));
    }
}

#[tokio::test]
async fn ranking_endpoint_selects_the_native_rankings_composer() {
    let spec = synthetic(json!({
        "entries": 1,
        "prompts": null,
        "rankings": {
            "passages": {"value": 2.0},
            "passage_tokens": {"value": 5.0},
            "query_tokens": {"value": 4.0}
        }
    }));
    let registry = aiperf_workloads::input::dataset_builders::builtin_dataset_formats();
    let dataset = build_synthetic_dataset(
        &spec,
        SyntheticDatasetBuildContext {
            cancellation: None,
            dataset_formats: &registry,
            models: &models(),
            rng_root: RngRoot::new(Some(3)),
            tokenizer: &TiktokenTokenizer::builtin(),
            rankings: true,
            media_generator_factory: Arc::new(
                aiperf_workloads::dataset::synthesis::generator::NativeSyntheticMediaGeneratorFactory::default(
                ),
            ),
            prompt_budget: Default::default(),
            requires_raw_token_ids: false,
            token_context_policy: aiperf_core::endpoints::TokenContextPolicy::None,
            load_timing: None,
        },
    )
    .await
    .unwrap();

    let turn = &dataset.conversations()[0].turns[0];
    assert_eq!(turn.content[0].name, "query");
    assert_eq!(turn.content[1].name, "passages");
    assert_eq!(turn.content[1].handles.len(), 2);
    assert_eq!(turn.input_tokens, Some(14));
}

#[tokio::test]
async fn h_cua_perf_file_synthesis_preserves_recorded_message_and_delay_semantics() {
    use aiperf_core::segment_store::segment::ContentMetadata;
    use aiperf_workloads::dataset::model::ConversationContextMode;
    use sha2::Digest;

    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("derived.jsonl");
    let messages = [
        json!([{"role": "user", "content": [{"type":"image_url", "image_url":{"url":"data:image/png;base64,fixture"}}]}]),
        json!([
            {"role": "user", "content": [{"type":"image_url", "image_url":{"url":"data:image/png;base64,fixture"}}]},
            {"role":"assistant", "content":"recorded answer"},
            {"role":"user", "content":"next observation"}
        ]),
    ];
    let trace = format!(
        "{}\n{}\n",
        json!({"session_id":"a", "messages":messages[0], "output_length":10, "timestamp":1000}),
        json!({"session_id":"a", "messages":messages[1], "output_length":11, "delay":2000, "timestamp":3000})
    );
    std::fs::write(&path, &trace).unwrap();
    std::fs::write(
        directory.path().join("derived.meta.json"),
        json!({
            "session_turns":{"a":2},
            "sha256":{"derived.jsonl":format!("{:x}", sha2::Sha256::digest(trace.as_bytes()))}
        })
        .to_string(),
    )
    .unwrap();
    let spec: FileDatasetSpec = serde_json::from_value(json!({
        "path":path, "format":"h_cua_perf", "synthesis": {
            "speedup_ratio":2.0, "output_len_multiplier":2.0,
            "prefix_len_multiplier":1.0, "prefix_root_multiplier":1,
            "prompt_len_multiplier":1.0
        }
    }))
    .unwrap();
    let registry = aiperf_workloads::input::dataset_builders::builtin_dataset_formats();
    let dataset = build_file_dataset(
        &spec,
        FileDatasetBuildContext {
            endpoint_extra: None,
            inline_message_lowerer: None,
            media_resolver: None,
            dataset_formats: &registry,
            models: &models(),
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
    let conversation = &dataset.conversations()[0];
    assert_eq!(
        conversation.context_mode,
        Some(ConversationContextMode::MessageArrayWithResponses)
    );
    assert_eq!(conversation.turns.len(), 2);
    for (step, turn) in conversation.turns.iter().enumerate() {
        assert_eq!(turn.max_tokens, Some(20 + 2 * step as u32));
        assert_eq!(turn.timestamp_ms, Some([500.0, 1500.0][step]));
        // Speedup transforms absolute timestamps, not recorded relative waits.
        assert_eq!(turn.delay_ms, if step == 0 { None } else { Some(2000.0) });
        let store = dataset.segments();
        let node = store.node(turn.raw_messages.unwrap()).unwrap();
        assert!(
            matches!(node.metadata, ContentMetadata::Raw),
            "recorded full messages"
        );
        let wire = store.bytes(node.bytes.unwrap()).unwrap();
        let actual: serde_json::Value = serde_json::from_slice(wire).unwrap();
        assert_eq!(
            actual, messages[step],
            "history remains full, never incremental/delta"
        );
    }
}

#[tokio::test]
async fn random_pool_entries_project_actual_oracle_composed_counts() {
    use aiperf_workloads::dataset::loaders::compose::MaterializedTracePromptStorage;

    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../../../contracts/dataset/v1/pool_goldens.json"
    ))
    .unwrap();
    assert_eq!(
        fixture["oracle_revision"],
        "62510dc2b2d86a2d7a07be1a4eacdefb03369f89"
    );
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("pool.jsonl");
    let rows = fixture["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| format!("{row}\n"))
        .collect::<String>();
    std::fs::write(&path, rows).unwrap();
    let registry = aiperf_workloads::input::dataset_builders::builtin_dataset_formats();
    for case in fixture["cases"].as_array().unwrap() {
        let spec: FileDatasetSpec = serde_json::from_value(json!({
            "path":path,
            "format":if case["explicit_format"] == true {"random_pool"} else {""},
            "entries":case["entries"],
            "random_seed":case["dataset_seed"],
        }))
        .unwrap();
        let (dataset, format) = build_file_dataset_with_format(
            &spec,
            FileDatasetBuildContext {
                endpoint_extra: None,
                inline_message_lowerer: None,
                dataset_formats: &registry,
                models: &models(),
                run_rng_root: RngRoot::new(case["run_seed"].as_u64()),
                tokenizer: &TiktokenTokenizer::builtin(),
                trace_prompt_storage: Arc::new(MaterializedTracePromptStorage),
                requires_raw_token_ids: false,
                requires_inline_media: false,
                media_resolver: None,
                token_context_policy: aiperf_core::endpoints::TokenContextPolicy::None,
                consumes_system_message: false,
                load_timing: None,
                trace_window: Default::default(),
            },
        )
        .await
        .unwrap();
        assert_eq!(format, case["detected"].as_str().unwrap());
        assert_eq!(
            dataset.conversations().len() as u64,
            case["count"].as_u64().unwrap(),
            "{case}"
        );
    }
}

/// File `entries` (authored, or backfilled from `--request-count`) never
/// truncates source rows: the oracle loads the whole file, so a 3-row
/// single-turn file and a 3-row mooncake trace both compose 3 conversations
/// under `entries: 1`.
#[tokio::test]
async fn file_entries_never_cap_source_rows() {
    use aiperf_workloads::dataset::loaders::compose::MaterializedTracePromptStorage;

    let directory = tempfile::tempdir().unwrap();
    let ordinary = directory.path().join("ordinary.jsonl");
    std::fs::write(
        &ordinary,
        "{\"session_id\":\"s0\",\"text\":\"a\"}\n{\"session_id\":\"s1\",\"text\":\"b\"}\n{\"session_id\":\"s2\",\"text\":\"c\"}\n",
    )
    .unwrap();
    let trace = directory.path().join("trace.jsonl");
    std::fs::write(
        &trace,
        "{\"timestamp\":0,\"input_length\":8,\"output_length\":2}\n{\"timestamp\":5,\"input_length\":8,\"output_length\":2}\n{\"timestamp\":9,\"input_length\":8,\"output_length\":2}\n",
    )
    .unwrap();
    let registry = aiperf_workloads::input::dataset_builders::builtin_dataset_formats();
    for (path, format) in [(&ordinary, "single_turn"), (&trace, "mooncake_trace")] {
        let spec: FileDatasetSpec =
            serde_json::from_value(json!({"path":path,"format":format,"entries":1})).unwrap();
        let dataset = build_file_dataset(
            &spec,
            FileDatasetBuildContext {
                endpoint_extra: None,
                inline_message_lowerer: None,
                dataset_formats: &registry,
                models: &models(),
                run_rng_root: RngRoot::new(Some(42)),
                tokenizer: &TiktokenTokenizer::builtin(),
                trace_prompt_storage: Arc::new(MaterializedTracePromptStorage),
                requires_raw_token_ids: false,
                requires_inline_media: false,
                media_resolver: None,
                token_context_policy: aiperf_core::endpoints::TokenContextPolicy::None,
                consumes_system_message: false,
                load_timing: None,
                trace_window: Default::default(),
            },
        )
        .await
        .unwrap();
        assert_eq!(dataset.conversations().len(), 3, "{format}");
    }
}

#[tokio::test]
async fn baseten_trace_accepts_output_length_synthesis_and_rejects_reshaping() {
    // Mirrors the baseten_trace loader's __init__ rejection check: only
    // speedup_ratio and the three prefix/prompt multipliers are
    // rejected (they'd desync the forwarded hash_ids KV hints);
    // output-length synthesis and the max_isl/max_osl caps are accepted.
    use aiperf_workloads::dataset::loaders::compose::MaterializedTracePromptStorage;

    let directory = tempfile::tempdir().unwrap();
    let path = write_baseten_fixture(directory.path());
    let registry = aiperf_workloads::input::dataset_builders::builtin_dataset_formats();

    let accepted: FileDatasetSpec = serde_json::from_value(json!({
        "path": path,
        "format": "baseten_trace",
        "synthesis": {
            "speedup_ratio": 1.0,
            "prefix_len_multiplier": 1.0,
            "prefix_root_multiplier": 1,
            "prompt_len_multiplier": 1.0,
            "output_len_multiplier": 1.0,
            "max_osl": 10
        }
    }))
    .unwrap();
    let dataset = build_file_dataset(
        &accepted,
        FileDatasetBuildContext {
            endpoint_extra: None,
            inline_message_lowerer: None,
            media_resolver: None,
            dataset_formats: &registry,
            models: &models(),
            run_rng_root: RngRoot::new(Some(1)),
            tokenizer: &TiktokenTokenizer::builtin(),
            trace_prompt_storage: Arc::new(MaterializedTracePromptStorage),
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
    assert_eq!(dataset.conversations()[0].turns[0].max_tokens, Some(10));

    // The one structural transform the oracle keeps for this loader: the
    // recorded 100-token output length doubles: the composer must apply the
    // authored multiplier, so 100 becomes 200.
    let scaled: FileDatasetSpec = serde_json::from_value(json!({
        "path": path,
        "format": "baseten_trace",
        "synthesis": {
            "speedup_ratio": 1.0,
            "prefix_len_multiplier": 1.0,
            "prefix_root_multiplier": 1,
            "prompt_len_multiplier": 1.0,
            "output_len_multiplier": 2.0
        }
    }))
    .unwrap();
    let dataset = build_file_dataset(
        &scaled,
        FileDatasetBuildContext {
            endpoint_extra: None,
            inline_message_lowerer: None,
            dataset_formats: &registry,
            models: &models(),
            run_rng_root: RngRoot::new(Some(1)),
            tokenizer: &TiktokenTokenizer::builtin(),
            trace_prompt_storage: Arc::new(MaterializedTracePromptStorage),
            requires_raw_token_ids: false,
            requires_inline_media: false,
            media_resolver: None,
            token_context_policy: aiperf_core::endpoints::TokenContextPolicy::None,
            consumes_system_message: false,
            load_timing: None,
            trace_window: Default::default(),
        },
    )
    .await
    .unwrap();
    assert_eq!(
        dataset.conversations()[0].turns[0].max_tokens,
        Some(200),
        "output_len_multiplier scales the recorded output length"
    );

    let rejected: FileDatasetSpec = serde_json::from_value(json!({
        "path": path,
        "format": "baseten_trace",
        "synthesis": {
            "speedup_ratio": 2.0,
            "prefix_len_multiplier": 1.0,
            "prefix_root_multiplier": 1,
            "prompt_len_multiplier": 1.0,
            "output_len_multiplier": 1.0
        }
    }))
    .unwrap();
    let error = build_file_dataset(
        &rejected,
        FileDatasetBuildContext {
            endpoint_extra: None,
            inline_message_lowerer: None,
            media_resolver: None,
            dataset_formats: &registry,
            models: &models(),
            run_rng_root: RngRoot::new(Some(1)),
            tokenizer: &TiktokenTokenizer::builtin(),
            trace_prompt_storage: Arc::new(MaterializedTracePromptStorage),
            requires_raw_token_ids: false,
            requires_inline_media: false,
            token_context_policy: aiperf_core::endpoints::TokenContextPolicy::None,
            consumes_system_message: false,
            load_timing: None,
            trace_window: Default::default(),
        },
    )
    .await
    .unwrap_err();
    assert!(
        error.to_string().contains("baseten_trace loader"),
        "unexpected error: {error}"
    );
}

#[tokio::test]
async fn sagemaker_capture_applies_output_length_synthesis() {
    // The oracle's `is_trace` registry flag covers `sagemaker_data_capture`, so
    // the converter admits the synthesis knobs and the loader runs the shared
    // `Synthesizer` over the captured
    // `timestamp`/`input_length`/`output_length` while keeping the recorded
    // messages (`sagemaker_data_capture.py`). Before the capability
    // list carried this format the build refused any synthesis block outright.
    use aiperf_workloads::dataset::loaders::compose::MaterializedTracePromptStorage;

    let directory = tempfile::tempdir().unwrap();
    let path = write_sagemaker_capture_fixture(directory.path());
    let registry = aiperf_workloads::input::dataset_builders::builtin_dataset_formats();

    let spec: FileDatasetSpec = serde_json::from_value(json!({
        "path": path,
        "format": "sagemaker_data_capture",
        "synthesis": {
            "speedup_ratio": 1.0,
            "prefix_len_multiplier": 1.0,
            "prefix_root_multiplier": 1,
            "prompt_len_multiplier": 1.0,
            "output_len_multiplier": 2.0,
            "max_osl": 120
        }
    }))
    .unwrap();
    let dataset = build_file_dataset(
        &spec,
        FileDatasetBuildContext {
            endpoint_extra: None,
            inline_message_lowerer: None,
            dataset_formats: &registry,
            models: &models(),
            run_rng_root: RngRoot::new(Some(1)),
            tokenizer: &TiktokenTokenizer::builtin(),
            trace_prompt_storage: Arc::new(MaterializedTracePromptStorage),
            requires_raw_token_ids: false,
            requires_inline_media: false,
            media_resolver: None,
            token_context_policy: aiperf_core::endpoints::TokenContextPolicy::None,
            consumes_system_message: false,
            load_timing: None,
            trace_window: Default::default(),
        },
    )
    .await
    .unwrap();
    let mut max_tokens = dataset
        .conversations()
        .iter()
        .map(|conversation| conversation.turns[0].max_tokens)
        .collect::<Vec<_>>();
    max_tokens.sort_unstable();
    assert_eq!(
        max_tokens,
        vec![Some(100), Some(120)],
        "recorded 50 and 80 scale by 2.0 to 100 and 160, the latter capped at 120"
    );
    // The capture's recorded prompt token count survives the transform: it is
    // the measurement channel, not a synthesized hint.
    assert!(
        dataset
            .conversations()
            .iter()
            .all(|conversation| conversation.turns[0].input_tokens == Some(28)),
        "the recorded prompt_tokens count is preserved"
    );
}

#[tokio::test]
async fn sagemaker_capture_synthesis_leaves_unrecorded_prompt_tokens_to_tokenization() {
    use aiperf_workloads::dataset::loaders::compose::MaterializedTracePromptStorage;

    // A capture that recorded no `prompt_tokens` has no recorded input length
    // for the synthesizer to carry; the measured count must stay whatever the
    // composer tokenizes, identical to a run with no synthesis block.
    let directory = tempfile::tempdir().unwrap();
    let path = write_sagemaker_capture_fixture_with_prompt_tokens(directory.path(), None);
    let registry = aiperf_workloads::input::dataset_builders::builtin_dataset_formats();
    let input_tokens = |spec: FileDatasetSpec| {
        let registry = &registry;
        async move {
            let dataset = build_file_dataset(
                &spec,
                FileDatasetBuildContext {
                    endpoint_extra: None,
                    inline_message_lowerer: None,
                    dataset_formats: registry,
                    models: &models(),
                    run_rng_root: RngRoot::new(Some(1)),
                    tokenizer: &TiktokenTokenizer::builtin(),
                    trace_prompt_storage: Arc::new(MaterializedTracePromptStorage),
                    requires_raw_token_ids: false,
                    requires_inline_media: false,
                    media_resolver: None,
                    token_context_policy: aiperf_core::endpoints::TokenContextPolicy::None,
                    consumes_system_message: false,
                    load_timing: None,
                    trace_window: Default::default(),
                },
            )
            .await
            .unwrap();
            dataset
                .conversations()
                .iter()
                .map(|conversation| conversation.turns[0].input_tokens)
                .collect::<Vec<_>>()
        }
    };
    let plain: FileDatasetSpec = serde_json::from_value(json!({
        "path": path,
        "format": "sagemaker_data_capture",
    }))
    .unwrap();
    let synthesized: FileDatasetSpec = serde_json::from_value(json!({
        "path": path,
        "format": "sagemaker_data_capture",
        "synthesis": {
            "speedup_ratio": 1.0,
            "prefix_len_multiplier": 1.0,
            "prefix_root_multiplier": 1,
            "prompt_len_multiplier": 1.0,
            "output_len_multiplier": 2.0
        }
    }))
    .unwrap();
    let baseline = input_tokens(plain).await;
    assert_eq!(baseline.len(), 2);
    assert!(
        baseline
            .iter()
            .all(|tokens| tokens.is_some_and(|tokens| tokens > 0 && tokens != 28)),
        "unrecorded prompt_tokens fall back to tokenizing the messages: {baseline:?}"
    );
    assert_eq!(
        input_tokens(synthesized).await,
        baseline,
        "output-length synthesis must not invent or change an unrecorded input length"
    );
}

#[tokio::test]
async fn sagemaker_capture_scales_and_truncates_fixed_schedule_timestamps() {
    use aiperf_workloads::dataset::loaders::compose::MaterializedTracePromptStorage;

    let directory = tempfile::tempdir().unwrap();
    let path = write_sagemaker_capture_fixture(directory.path());
    let registry = aiperf_workloads::input::dataset_builders::builtin_dataset_formats();
    let spec: FileDatasetSpec = serde_json::from_value(json!({
        "path": path,
        "format": "sagemaker_data_capture",
        "synthesis": {
            "speedup_ratio": 2.0,
            "prefix_len_multiplier": 1.0,
            "prefix_root_multiplier": 1,
            "prompt_len_multiplier": 1.0,
            "output_len_multiplier": 1.0
        }
    }))
    .unwrap();
    let dataset = build_file_dataset(
        &spec,
        FileDatasetBuildContext {
            endpoint_extra: None,
            inline_message_lowerer: None,
            dataset_formats: &registry,
            models: &models(),
            run_rng_root: RngRoot::new(Some(1)),
            tokenizer: &TiktokenTokenizer::builtin(),
            trace_prompt_storage: Arc::new(MaterializedTracePromptStorage),
            requires_raw_token_ids: false,
            requires_inline_media: false,
            media_resolver: None,
            token_context_policy: aiperf_core::endpoints::TokenContextPolicy::None,
            consumes_system_message: false,
            load_timing: None,
            trace_window: Default::default(),
        },
    )
    .await
    .unwrap();
    let timestamps = dataset
        .conversations()
        .iter()
        .map(|conversation| conversation.turns[0].timestamp_ms)
        .collect::<Vec<_>>();
    assert_eq!(
        timestamps,
        vec![Some(0.0), Some(1001.0)],
        "the zero-aligned 2003 ms gap scales to 1001.5 ms and truncates to 1001 ms"
    );
}

fn public_spec(
    name: &str,
    entries: Option<usize>,
    options: serde_json::Value,
) -> PublicDatasetSpec {
    let mut value = json!({
        "name": name,
        "format": "hf_instruction_response",
        "source": {
            "type": "hugging_face",
            "dataset": "tatsu-lab/alpaca",
            "subset": "default",
            "split": "train"
        },
    });
    if let Some(entries) = entries {
        value["entries"] = json!(entries);
    }
    value["options"] = options;
    serde_json::from_value(value).expect("public dataset spec fixture")
}

// The oracle bounds streaming public-dataset loads at the
// largest profiling-phase request count,
// computed per loader from the run config. The native catalog carries the
// same rule as data (`public_catalog::max_conversations`) but nothing
// called it, so an uncapped public streaming dataset loaded its full
// split. The pass-through assertions pin that an authored
// `max_conversations` option and uncatalogued names stay untouched.

/// Explicit `--num-dataset-entries` reaches session-planned loaders; the
/// request-count backfill does not (oracle `_entries_explicit`).
#[test]
fn explicit_entries_follow_the_sentinel() {
    let with_sentinel = |explicit: Option<bool>| {
        let mut value = json!({
            "name": "any",
            "format": "hf_instruction_response",
            "source": {"type": "hugging_face", "dataset": "o/r", "subset": "default", "split": "train"},
            "entries": 7,
        });
        if let Some(explicit) = explicit {
            value["entries_explicit"] = json!(explicit);
        }
        serde_json::from_value::<PublicDatasetSpec>(value).expect("spec with sentinel")
    };
    assert_eq!(
        explicit_public_dataset_entries(&with_sentinel(Some(true))),
        Some(7)
    );
    assert_eq!(
        explicit_public_dataset_entries(&with_sentinel(Some(false))),
        None
    );
    // Unpinned (programmatically authored) config: a present entries is
    // explicit intent (oracle `_resolve_entries_explicit`).
    assert_eq!(
        explicit_public_dataset_entries(&with_sentinel(None)),
        Some(7)
    );
}

#[test]
fn catalog_cap_uses_the_profiling_request_count_for_streaming_datasets() {
    // alpaca: streaming, not entries_first.
    let spec = public_spec("alpaca", None, json!({}));
    let options = effective_public_dataset_options(&spec, Some(300));
    assert_eq!(options.get("max_conversations"), Some(&json!(300)));
}

#[test]
fn catalog_cap_prefers_entries_for_entries_first_datasets() {
    // exgentic: entries_first.
    let spec = public_spec("exgentic", Some(50), json!({}));
    let options = effective_public_dataset_options(&spec, Some(300));
    assert_eq!(options.get("max_conversations"), Some(&json!(50)));
}

#[test]
fn catalog_cap_outranks_entries_for_streaming_datasets() {
    // Streaming loaders follow the request cap whenever it exists;
    // `entries` only reaches `max_conversations` when no profiling phase
    // carries a request bound, and
    // the same precedence drives the fetch bound.
    let spec = public_spec("alpaca", Some(50), json!({}));
    let options = effective_public_dataset_options(&spec, Some(300));
    assert_eq!(options.get("max_conversations"), Some(&json!(300)));
    assert_eq!(public_dataset_max_rows(&spec, &options), Some(300));
}

#[test]
fn authored_max_conversations_always_wins() {
    let spec = public_spec("alpaca", Some(50), json!({"max_conversations": 7}));
    let options = effective_public_dataset_options(&spec, Some(300));
    assert_eq!(options.get("max_conversations"), Some(&json!(7)));
    assert_eq!(public_dataset_max_rows(&spec, &options), Some(7));
}

#[test]
fn uncatalogued_dataset_options_pass_through_unchanged() {
    let spec = public_spec("not-in-the-catalog", None, json!({"prompt_column": "x"}));
    let options = effective_public_dataset_options(&spec, Some(300));
    assert_eq!(options.len(), 1);
    assert_eq!(options.get("prompt_column"), Some(&json!("x")));
}

#[test]
fn no_cap_is_inserted_without_profiling_requests_or_entries() {
    let spec = public_spec("alpaca", None, json!({}));
    let options = effective_public_dataset_options(&spec, None);
    assert!(options.get("max_conversations").is_none());
}

/// The validated t-digest compression reaches the sketch storage
/// mode from the typed run; a direct typed run outside the oracle's
/// inclusive 20..=10000 bounds fails closed naming the field, and absent
/// selects the documented default 500.
#[test]
fn metrics_config_carries_validated_tdigest_compression() {
    let spec = |tdigest_compression: Option<u32>| MetricsSpec {
        sketch: true,
        tdigest_compression,
        ..MetricsSpec::default()
    };
    let visibility = aiperf_core::model::report::export_config::MetricVisibility::default();
    let config = metrics_config(
        &spec(Some(750)),
        false,
        aiperf_core::model::metrics::capabilities::Capabilities::all(),
        visibility,
        true,
        false,
    )
    .expect("in-range compression must build");
    match config.storage_mode {
        aiperf_core::model::metrics::MetricsStorageMode::Sketch { compression } => {
            assert_eq!(compression, 750.0)
        }
        aiperf_core::model::metrics::MetricsStorageMode::Exact => panic!("sketch mode expected"),
    }

    let config = metrics_config(
        &spec(None),
        false,
        aiperf_core::model::metrics::capabilities::Capabilities::all(),
        visibility,
        true,
        false,
    )
    .expect("absent compression selects the default");
    match config.storage_mode {
        aiperf_core::model::metrics::MetricsStorageMode::Sketch { compression } => {
            assert_eq!(compression, 500.0)
        }
        aiperf_core::model::metrics::MetricsStorageMode::Exact => panic!("sketch mode expected"),
    }

    for bad in [Some(0), Some(19), Some(10_001)] {
        let error = metrics_config(
            &spec(bad),
            false,
            aiperf_core::model::metrics::capabilities::Capabilities::all(),
            visibility,
            true,
            false,
        )
        .expect_err("out-of-range compression must fail closed");
        let text = format!("{error:#}");
        assert!(
            text.contains("metrics.tdigest_compression")
                && text.contains("AIPERF_METRICS_TDIGEST_COMPRESSION"),
            "direct typed-run rejection must name the field and the variable: {text}"
        );
    }
}
