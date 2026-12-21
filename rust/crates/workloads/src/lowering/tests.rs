// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tests for workload-owned canonical lowering.

use std::sync::Arc;

use aiperf_core::config::model::dataset::RecordedAgentGraphConfig;
use aiperf_core::model::graph::driver::ReplayTraceMetadata;
use aiperf_core::model::graph::input::{GraphInputBundle, GraphInputMetadata, GraphRefusalSet};
use aiperf_core::model::graph::model::{
    GraphRecord, GraphTracePlan, GraphTraceProgram, TraceRecord,
};
use aiperf_core::segment_store::LayeredSegmentBuilder;
use serde_json::{Value, json};

use crate::graph::recorded_agent::CanonicalReplayFixture;
use crate::input::graph_input::PreparedRunnerGraphInput;

#[test]
fn scheduled_wrap_policy_preserves_null_fallback_and_explicit_boolean_precedence() {
    let values = [
        None,
        Some(Value::Null),
        Some(json!(false)),
        Some(json!(true)),
    ];
    for synthesis in &values {
        for options in &values {
            let mut dataset = json!({"synthesis": {}, "options": {}});
            if let Some(value) = synthesis {
                dataset["synthesis"]["allow_dataset_wrap"] = value.clone();
            }
            if let Some(value) = options {
                dataset["options"]["allow_dataset_wrap"] = value.clone();
            }
            super::legacy_weka_replay_options(&dataset).unwrap();
            let workload: super::ScheduledWorkloadConfigV2 = serde_json::from_value(json!({
                "worker_count": 1, "dataset": dataset, "tokenizer": {}, "phases": [],
            }))
            .unwrap();
            let expected = synthesis
                .as_ref()
                .and_then(Value::as_bool)
                .or_else(|| options.as_ref().and_then(Value::as_bool))
                .unwrap_or(false);
            assert_eq!(super::dataset_allows_wrap(&dataset), expected, "{dataset}");
            assert_eq!(
                super::scheduled_agentic_cache_bust_policy(&workload)
                    .unwrap()
                    .1,
                expected,
                "{dataset}",
            );
        }
    }
}

#[test]
fn legacy_wrap_options_reject_malformed_booleans_and_unknown_fields() {
    for value in [json!("true"), json!(0), json!([]), json!({})] {
        let error = super::legacy_weka_replay_options(&json!({
            "options": {"allow_dataset_wrap": value},
        }))
        .err()
        .unwrap();
        assert!(format!("{error:#}").contains("expected a boolean"));
    }
    let error = super::legacy_weka_replay_options(&json!({
        "options": {"allow_dataset_wrap": true, "unknown_wrap_option": true},
    }))
    .err()
    .unwrap();
    assert!(format!("{error:#}").contains("unknown field `unknown_wrap_option`"));
}

#[test]
fn null_synthesis_wrap_preserves_opt_in_for_oversubscribed_trajectory_lanes() {
    use crate::agentx::loader::{ReconstructedConversation, ReconstructedTurn};
    use crate::agentx::synth::ChatMessage;
    use crate::agentx::weka_dataset::{
        TrajectoryLaneOptions, TrajectorySelectionError, select_trajectory_lanes,
    };

    let source = [ReconstructedConversation {
        session_id: "root".into(),
        replay_scope_id: "root".into(),
        parent_conversation_id: None,
        turns: [0.0, 100.0]
            .into_iter()
            .map(|timestamp| ReconstructedTurn {
                timestamp_ms: Some(timestamp),
                delay_ms: None,
                api_time_ms: Some(5.0),
                source_trace_id: "recording".into(),
                source_outer_idx: 0,
                source_inner_idx: None,
                source_kind: "weka_main".into(),
                model: "recorded".into(),
                max_tokens: 8,
                raw_messages: vec![ChatMessage::plain("user", "source")],
                reset_context: false,
                theoretical_prefix_cache_hit_blocks: 0,
                theoretical_prefix_cache_total_blocks: 0,
                input_kind: None,
                spawn_branch: Vec::new(),
                join_prerequisite: Vec::new(),
            })
            .collect(),
    }];
    for (synthesis, permitted) in [(Value::Null, true), (json!(false), false)] {
        let workload: super::ScheduledWorkloadConfigV2 = serde_json::from_value(json!({
            "worker_count": 1,
            "dataset": {
                "synthesis": {"allow_dataset_wrap": synthesis, "cache_bust_target": "none"},
                "options": {"allow_dataset_wrap": true},
            },
            "tokenizer": {}, "phases": [],
        }))
        .unwrap();
        let dataset: Value = serde_json::from_str(workload.dataset.get()).unwrap();
        super::legacy_weka_replay_options(&dataset).unwrap();
        let (cache_bust, scheduled_allow_dataset_wrap) =
            super::scheduled_agentic_cache_bust_policy(&workload).unwrap();
        let allow_dataset_wrap = super::dataset_allows_wrap(&dataset);
        assert_eq!(allow_dataset_wrap, scheduled_allow_dataset_wrap);
        let options = TrajectoryLaneOptions {
            concurrency: 2,
            base_seed: 7,
            start_min_ratio: 0.5,
            start_max_ratio: 0.5,
            allow_dataset_wrap,
            cache_bust_enabled: cache_bust
                != aiperf_core::model::exchange::cache_bust::CacheBustTarget::None,
            expected_num_sessions: None,
            full_pass: false,
            total_expected_requests: None,
            expected_duration_sec: Some(1.0),
        };
        let result = select_trajectory_lanes(&source, &options);
        if permitted {
            let selected = result.unwrap();
            assert_eq!(selected.lanes.len(), 2);
            assert!(selected.lanes.iter().all(|lane| lane.root_id == "root"));
        } else {
            assert!(matches!(
                result,
                Err(TrajectorySelectionError::WrapPolicy(_))
            ));
        }
    }
}

/// The graph loop's composed phase pair: a primer-only WARMUP bound by the
/// plan's primer count ahead of the authored PROFILING phase, with every other
/// bound and control dropped so priming drains outside the measured window.
#[test]
fn a_graph_loop_composes_a_primer_only_warmup_ahead_of_profiling() {
    use aiperf_core::protocol::protocol_dto::{PhaseRoleSpec, PhaseSpec};

    let authored = serde_json::from_value::<PhaseSpec>(serde_json::json!({
        "type": "concurrency",
        "name": "profiling",
        "exclude_from_results": false,
        "concurrency": 2,
        "duration": 60.0,
        "grace_period": 5.0,
        "seamless": true,
        "prefill_concurrency": 1,
        "warmup_requests_per_lane": 3,
        "failed_request_threshold": 0.5,
    }))
    .unwrap();
    let phases = super::graph_loop_phases(std::slice::from_ref(&authored), 3);
    let names: Vec<&str> = phases
        .iter()
        .map(|phase| phase.common().name.as_str())
        .collect();
    assert_eq!(names, ["warmup", "profiling"]);
    let (warmup, profiling) = (&phases[0], &phases[1]);
    assert_eq!(warmup.common().name, "warmup");
    assert_eq!(warmup.common().kind, Some(PhaseRoleSpec::Warmup));
    assert!(warmup.common().is_warmup());
    assert!(warmup.common().exclude_from_results);
    assert_eq!(
        warmup.common().requests,
        Some(3),
        "the warmup dispatches exactly the plan's primers"
    );
    assert_eq!(warmup.common().sessions, None);
    assert_eq!(warmup.common().duration, None);
    assert_eq!(warmup.common().grace_period, None);
    assert!(!warmup.common().seamless);
    assert!(warmup.common().concurrency_ramp.is_none());
    assert!(warmup.common().prefill_ramp.is_none());
    assert!(warmup.common().rate_ramp.is_none());
    assert!(warmup.common().cancellation.is_none());
    assert!(warmup.common().adaptive_scale.is_none());
    assert_eq!(warmup.common().warmup_requests_per_lane, None);
    assert_eq!(warmup.common().failed_request_threshold, None);
    assert_eq!(
        warmup.concurrency(),
        Some(2),
        "the warmup keeps one slot per loop lane"
    );
    // The authored profiling phase is untouched.
    assert_eq!(profiling.common().name, "profiling");
    assert_eq!(profiling.common().requests, None);
    assert_eq!(profiling.common().duration, Some(60.0));
    assert_eq!(profiling.common().grace_period, Some(5.0));
    assert!(profiling.common().seamless);

    let without_primers = super::graph_loop_phases(std::slice::from_ref(&authored), 0);
    assert_eq!(
        without_primers[0].common().requests,
        None,
        "an empty primer source is already bounded; zero is not a valid request bound"
    );
}

/// Adapter-output seam: canonical admission identities/digests, with no model
/// calls or tools to execute. The tests exercise phase normalization and the
/// production graph-plan finalizer, not a fixture-seeded scenario verdict.
fn canonical_recorded_input(fixture: &CanonicalReplayFixture) -> PreparedRunnerGraphInput {
    let programs = fixture
        .manifest
        .tasks
        .iter()
        .enumerate()
        .map(|(ordinal, task)| {
            let key = format!("{}:{}", task.identity.adapter, task.identity.task_id);
            let mut program = GraphTraceProgram::static_graph(GraphTracePlan {
                graph: GraphRecord::default(),
                trace: TraceRecord {
                    id: format!("canonical-{ordinal}"),
                    graph_ref: None,
                    initial_state: Default::default(),
                },
                arrival_offset_ns: None,
            });
            program.replay = Some(ReplayTraceMetadata {
                manifest_ordinal: ordinal,
                identity: task.identity.clone(),
                source_digest: fixture.digest_index.recordings[&key].clone(),
                normalization_target_digest: None,
                target_output_tokens: Vec::new(),
                expected_llm_node_count: 0,
                expected_tool_node_count: 0,
                request_profile_identity: "admission-test".to_string(),
                comparability_annotations: Default::default(),
            });
            program
        })
        .collect();
    PreparedRunnerGraphInput {
        bundle: GraphInputBundle {
            programs,
            segments: Arc::new(LayeredSegmentBuilder::new().freeze().unwrap()),
            metadata: GraphInputMetadata {
                format: "agent_recording".to_string(),
                root_count: fixture.manifest.tasks.len(),
                node_count: 0,
                warning_facts: Vec::new(),
            },
            concurrent_windows: None,
        },
        remote_provenance: None,
        random_seed: None,
        default_output_tokens: 1,
        allow_dataset_wrap: false,
        t_star_window: Default::default(),
        cache_bust_target: crate::input::graph_input::CacheBustTarget::FirstTurnPrefix,
        cache_bust_media_uuids: false,
        recorded_agent_manifest_digest: Some(fixture.manifest_digest.clone()),
        catalog: None,
        lazy_recipe: None,
        refusal_set: GraphRefusalSet::Unchecked,
    }
}

fn lower_recorded_scenario(
    phases: Value,
    unsafe_override: bool,
) -> anyhow::Result<crate::plan::CanonicalWorkloadPlan> {
    let fixture = CanonicalReplayFixture::load()?;
    let mut run = crate::input::graph_input::graph_cycle_test_support::run();
    run.cfg.scenario = Some("recorded-agent-default".to_string());
    run.cfg.unsafe_override = unsafe_override;
    run.cfg.runtime = Some(aiperf_core::config::model::runtime::Runtime {
        workers: Some(1),
        ..Default::default()
    });
    run.cfg.endpoint.as_mut().unwrap().use_server_token_count = true;
    run.cfg.metadata = Some(aiperf_core::config::model::config::Metadata {
        hardware: Some("unknown".to_string()),
        endpoint_placement: "unknown".to_string(),
    });
    let graph = RecordedAgentGraphConfig {
        execute_tools: true,
        emit_warmup: true,
        pinch_image: Some("aiperf-recorded-agent-pinchbench:v1".to_string()),
        ..Default::default()
    };
    let dataset = json!({
        "type": "file", "format": "agent_recording", "sampling": "sequential",
        "options": {}, "graph": graph,
    });
    run.cfg.datasets = Some(vec![serde_json::from_value(dataset.clone())?]);
    // Fixtures enter the resolved config directly, so required common fields
    // (including seamless) must already contain their materialized defaults.
    run.cfg.phases = Some(serde_json::from_value(phases)?);
    // The real resolved-run -> graph factory projection owns PhaseSpec and
    // recorded-agent scenario selection. Do not construct that projection by hand.
    let (kind, raw) = crate::input::execution_input::factory_workload_input_resolved(&run)?;
    assert_eq!(kind.as_str(), "graph");
    let workload: super::GraphWorkloadConfigV2 = serde_json::from_str(raw.get())?;
    assert!(workload.recorded_agent_default);
    if !workload.phases.is_empty() {
        crate::graph::phase_runtime::validate_graph_phases(&workload.phases)?;
    }
    let context = super::LoweringContext::new(
        aiperf_core::endpoints::EndpointRegistry::builtin()?,
        crate::dataset::loaders::LoaderRegistry::with_core_formats()?,
        Arc::new(crate::input::graph_input::BuiltinRunnerGraphInputAdapterResolver::new()),
        Arc::new(crate::input::dataset_input::BuiltinRunnerDatasetInputAdapterResolver::new()),
        Arc::default(),
        vec![
            aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2 {
                profile_id: "default".to_string(),
                endpoint_id: aiperf_core::registry::registry_id::RegistryId::new("chat")?,
                config: Default::default(),
                connection_reuse: Default::default(),
                client: Default::default(),
                session_header: None,
            },
        ],
        None,
    )?;
    super::finish_graph_plan(
        &run,
        &context,
        &workload,
        canonical_recorded_input(&fixture),
        serde_json::from_str(workload.tokenizer.get())?,
        dataset,
    )
}

fn recorded_concurrency_phase(concurrency: usize) -> Value {
    json!({
        "name": "profiling", "kind": "profiling", "type": "concurrency", "exclude_from_results": false, "seamless": false,
        "concurrency": concurrency, "sessions": 8,
    })
}

fn recorded_adaptive(variable: &str, maximum: usize) -> Value {
    json!({
        "control_variable": variable, "minimum": 1, "maximum": maximum,
        "assessment_period_seconds": 1.0, "sustain_duration_seconds": 1.0,
        "min_completed_requests": 1, "strategy_type": "ramp_until_fail",
        "step_policy": "sla_margin", "base_step": 1, "max_step_multiplier": 1,
        "step_percent": 10.0,
        "sla_filters": [{"metric_tag": "request_latency", "stat": "p99", "op": "le", "threshold": 1000.0}],
    })
}

#[test]
fn recorded_scenario_lowering_preserves_comparable_single_trace_phases() {
    let single = recorded_concurrency_phase(1);
    let mut ramp = single.clone();
    ramp["concurrency_ramp"] = json!({"duration": 1.0, "strategy": "linear"});
    let mut rate = json!({
        "name": "profiling", "kind": "profiling", "type": "poisson", "exclude_from_results": false, "seamless": false,
        "rate": 1.0, "concurrency": 1, "duration": 10.0,
    });
    // Rate control changes arrivals, not the one-session cap.
    rate["adaptive_scale"] = recorded_adaptive("request_rate", 2);
    for phase in [single.clone(), ramp, rate] {
        let plan = lower_recorded_scenario(json!([phase]), false).unwrap();
        assert_eq!(plan.phases[0].concurrency(), Some(1));
        let facts = plan.recorded_replay_provenance.unwrap();
        assert!(facts.submission_valid);
        assert!(facts.debug_overrides.is_empty());
    }
    // Phase-local one-session limits are not added together.
    let mut warmup = single.clone();
    warmup["name"] = json!("prime");
    warmup["kind"] = json!("warmup");
    warmup["exclude_from_results"] = json!(true);
    let plan = lower_recorded_scenario(json!([warmup, single.clone()]), false).unwrap();
    let facts = plan.recorded_replay_provenance.unwrap();
    assert!(facts.submission_valid);
    assert!(facts.debug_overrides.is_empty());

    // Merely opting in must not invent a concurrency violation.
    let plan = lower_recorded_scenario(json!([single]), true).unwrap();
    let facts = plan.recorded_replay_provenance.unwrap();
    assert!(facts.submission_valid);
    assert!(facts.debug_overrides.is_empty());
}

#[test]
fn recorded_scenario_lowering_refuses_and_labels_actual_trace_concurrency() {
    let mut ramp = recorded_concurrency_phase(3);
    ramp["concurrency_ramp"] = json!({"duration": 1.0, "strategy": "poisson"});
    let mut adaptive = recorded_concurrency_phase(1);
    adaptive["duration"] = json!(10.0);
    adaptive["adaptive_scale"] = recorded_adaptive("concurrency", 4);
    let mut adaptive_lower_target = recorded_concurrency_phase(5);
    adaptive_lower_target["duration"] = json!(10.0);
    adaptive_lower_target["adaptive_scale"] = recorded_adaptive("concurrency", 2);
    let mut adaptive_uncapped = json!({
        "name": "profiling", "kind": "profiling", "type": "poisson", "exclude_from_results": false, "seamless": false,
        "rate": 1.0, "duration": 10.0,
    });
    adaptive_uncapped["adaptive_scale"] = recorded_adaptive("concurrency", 2);
    let mut warmup = recorded_concurrency_phase(2);
    warmup["name"] = json!("excluded-prime");
    warmup["kind"] = json!("warmup");
    warmup["exclude_from_results"] = json!(true);
    let single = recorded_concurrency_phase(1);
    let uncapped = json!({
        "name": "uncapped", "kind": "profiling", "type": "constant", "exclude_from_results": false, "seamless": false,
        "rate": 1.0, "sessions": 8, "prefill_concurrency": 1,
    });
    for (phases, expected) in [
        (json!([recorded_concurrency_phase(2)]), "2"),
        (json!([ramp]), "3"),
        (json!([adaptive]), "4"),
        (json!([adaptive_lower_target]), "2"),
        (json!([adaptive_uncapped]), "2"),
        (json!([warmup, single.clone()]), "2"),
        (
            json!([single.clone(), {"name": "later", "kind": "profiling", "type": "concurrency", "exclude_from_results": false, "seamless": false, "concurrency": 5, "sessions": 8}]),
            "5",
        ),
        (json!([uncapped.clone(), single.clone()]), "uncapped"),
        (json!([single, uncapped]), "uncapped"),
        // Empty phases are not a supported execution (validate_graph_phases
        // refuses them); the finalizer must not invent one active trace either.
        (json!([]), "0"),
    ] {
        let error = lower_recorded_scenario(phases.clone(), false)
            .err()
            .expect("noncanonical session envelope must refuse admission");
        let lock = error
            .downcast_ref::<crate::agentx::scenario::ScenarioLockError>()
            .expect("refusal comes from the scenario lock, not another validation");
        assert!(lock.bypassable);
        assert_eq!(lock.violations.len(), 1, "{error:#}");
        assert_eq!(lock.violations[0].flag, "runtime.active_traces");
        assert_eq!(lock.violations[0].current_value, expected);
        assert_eq!(lock.violations[0].required_value, "1");

        let plan = lower_recorded_scenario(phases, true).unwrap();
        let facts = plan.recorded_replay_provenance.unwrap();
        assert!(!facts.submission_valid);
        assert_eq!(
            facts.debug_overrides,
            ["unsafe_override", "non_comparable", "runtime.active_traces"],
            "an override must retain the specific cause, not merely a generic unsafe label"
        );
    }
}
