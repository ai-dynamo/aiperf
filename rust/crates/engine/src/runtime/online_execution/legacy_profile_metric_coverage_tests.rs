// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Actual legacy lowering through native capture to scenario coverage selection.

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::rc::Rc;
use std::sync::Arc;

use crate::phase::execute::plan::NativeWorkloadPlan;
use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClockAnchor;
use aiperf_core::clock::SimClock;
use aiperf_core::clock::drive_sim;
use aiperf_core::config::failure::OnFailure;
use aiperf_core::model::distributed::issuance::DirectIssuanceAuthority;
use aiperf_core::model::metrics::window::ExportContext;
use aiperf_core::model::metrics::{MetricsConfig, Phase as MetricsPhase};
use aiperf_core::model::report::metric_tag::MetricTagId;
use aiperf_core::rng::RngRoot;
use aiperf_results::metrics::MetricsAccumulator;
use aiperf_results::records::writers::{
    OutputsWallClock, write_raw_record_jsonl_row, write_record_jsonl_row,
};
use aiperf_workloads::timing::{NoopPhaseObserver, PhaseKind};
use serde_json::{Value, json};
use uuid::Uuid;

use crate::capture::execute::capture_service::RunCapturePolicy;
use crate::kernel::profile_metric_coverage::evaluate_profile_metric_coverage;
use aiperf_workloads::lowering::GraphWorkloadConfigV2;
use aiperf_workloads::scheduled_phase::runtime::run_scheduled_phases;
use aiperf_workloads::scheduling::phase_identity::phase_identity_from_spec;
use {
    crate::capture::execute::capture::CapturePhaseProcessor,
    crate::capture::execute::capture::ConfiguredDispatcher,
    crate::capture::execute::capture::RunCapture,
};
use {
    crate::phase::execute::dataset_build::PreparedNativeConversationSourceFactory,
    crate::phase::execute::dataset_build::build_native_scheduled_phase_plan_with_source_factory,
    crate::phase::execute::plan::NativeDatasetPlan,
    crate::phase::execute::plan::native_scheduled_resources,
};
use {
    crate::request::transport::dry_run::DryRunTransportConfigV2,
    crate::request::transport::dry_run::FakeRequestExecutorFactory,
};
use {
    crate::request::turn_execution::ExecutionBackendConfig,
    crate::request::turn_execution::ExecutionTransportPolicy,
    crate::request::turn_execution::RequestExecutorFactory,
};
use {
    crate::runtime::online_execution::NativeOnlineTokenizerSourceResolver,
    crate::runtime::online_execution::lower_legacy_agentic,
};

#[test]
fn lowered_legacy_profile_coverage_selects_authored_zero_after_synthetic_warmup() {
    // Lowering owns the synthesized warmup and its origin map. Do this before
    // drive_sim: the actual legacy lowerer owns a reconstruction runtime.
    let mut run = aiperf_workloads::input::graph_input::graph_cycle_test_support::run();
    run.random_seed = Some(42);
    run.cfg.scenario = Some("inferencex-agentx-mvp".into());
    run.cfg
        .runtime
        .get_or_insert_with(Default::default)
        .dispatch = Some(aiperf_core::config::model::DispatchMode::Centralized);
    run.cfg.trajectory_start_min_ratio = Some(0.0);
    run.cfg.trajectory_start_max_ratio = Some(0.0);
    let context = crate::runtime::graph_cycle_fixtures::context();
    let workload: GraphWorkloadConfigV2 = serde_json::from_value(json!({
        "worker_count": 1,
        "replay_engine": "trajectory",
        "tokenizer": {"name": "builtin"},
        "system_idle_gap_cap_seconds": 10.0,
        "dataset": {
            "type": "file", "format": "weka_trace", "sampling": "sequential",
            "prompts": {"corpus": "sonnet"},
            "synthesis": {
                "speedup_ratio": 1.0, "prefix_len_multiplier": 1.0,
                "prefix_root_multiplier": 1, "prompt_len_multiplier": 1.0,
                "output_len_multiplier": 1.0, "cache_bust_target": "first_turn_prefix"
            },
            "records": {
                "id": "coverage-root", "models": ["model"],
                "block_size": 8, "hash_id_scope": "local",
                "requests": [
                    {"t": 0.0, "type": "n", "model": "model", "in": 16, "out": 2, "hash_ids": [1,2], "api_time": 0.001},
                    {"t": 1.0, "type": "n", "model": "model", "in": 24, "out": 2, "hash_ids": [1,2,3], "api_time": 0.001}
                ]
            }
        },
        "phases": [{
            "seamless": false, "type": "concurrency", "name": "measured",
            "kind": "profiling", "exclude_from_results": false,
            "concurrency": 1, "requests": 1, "duration": 900.0,
            "grace_period": 0.0, "warmup_requests_per_lane": 1
        }]
    }))
    .unwrap();
    let lowered: NativeWorkloadPlan = lower_legacy_agentic(
        &run,
        context.lowering_context(),
        &workload,
        &NativeOnlineTokenizerSourceResolver::default(),
    )
    .unwrap();
    assert_eq!(lowered.authored_phase_indices, [None, Some(0)]);
    assert_eq!(lowered.phases.len(), 2);
    assert!(lowered.phases[0].common().is_warmup());
    assert!(!lowered.phases[1].common().is_warmup());
    assert_eq!(lowered.phases[1].common().duration, Some(900.0));
    assert_eq!(lowered.scenario.as_deref(), Some("inferencex-agentx-mvp"));
    let NativeDatasetPlan::PreparedLinear(input) = &lowered.dataset else {
        panic!("legacy lowering must supply the native resident dataset");
    };
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let metrics = MetricsConfig::default();
    let capture = Rc::new(RunCapture::from_policy(
        runtime_clock.clone(),
        0,
        metrics.clone(),
        RunCapturePolicy {
            is_raw_enabled: true,
            needs_live_record: false,
            needs_adaptive_record: false,
            is_exact_fold: false,
            drops_agentic_overflow_records: true,
        },
        Rc::new(DirectIssuanceAuthority::new()),
        HashMap::new(),
    ));
    let samplers = aiperf_workloads::dataset::SamplerRegistry::with_builtin_strategies().unwrap();
    let factory = PreparedNativeConversationSourceFactory {
        endpoint_resolver: input
            .resident_endpoint_binding
            .as_ref()
            .unwrap()
            .resolver()
            .unwrap(),
        samplers: &samplers,
        materializer: Arc::new(aiperf_workloads::dataset::EndpointRequestMaterializer),
        defer_grpc_operations: false,
        ignore_trace_delays: false,
        end_conversation_on_truncation: false,
        cache_bust_media_uuids: false,
        worker_group_partition: None,
        whole_corpus_positions: false,
        run_sampler: aiperf_workloads::multiturn::RunScopedSampler::new(),
    };
    let shared = native_scheduled_resources(&lowered.phases);
    let mut plans = Vec::new();
    let mut profiling_ordinal = 0;
    for (execution_index, phase) in lowered.phases.iter().enumerate() {
        let profiling_index = if phase.common().is_warmup() {
            None
        } else {
            let index = profiling_ordinal;
            profiling_ordinal += 1;
            Some(index)
        };
        let authored_index = lowered.authored_phase_indices[execution_index];
        let mut plan = build_native_scheduled_phase_plan_with_source_factory(
            execution_index,
            profiling_index,
            authored_index,
            phase,
            false,
            &input.full_view(),
            "model",
            input.default_output_tokens,
            RngRoot::new(Some(42)),
            RngRoot::new(Some(42)),
            RngRoot::new(Some(42)),
            &factory,
            Arc::new(aiperf_core::tokenizers::TiktokenTokenizer::builtin()),
            runtime_clock.clone(),
            0,
            &run.benchmark_id,
            Path::new("."),
            &["http://dry-run.invalid".into()],
            &shared,
            None,
            OnFailure::Continue,
            input.agentic_cache_bust_target,
            input.cache_bust_target,
            input.agentic_trees.clone(),
            input.agentic_lanes.clone(),
            input.warmup_handoff.clone(),
            false,
            0,
            None,
            aiperf_core::model::distributed::ModuloWorkerGroupPartition::direct(),
            aiperf_workloads::scheduling::user_centric::UserCentricPhaseScope::single(),
        )
        .unwrap();
        assert_eq!(plan.config.authored_phase_index, authored_index);
        // Use the same identity constructor and origin map as composition, not
        // a handwritten PhaseIdentity or manually patched RecordIngest.
        let identity =
            phase_identity_from_spec(phase, execution_index, authored_index, profiling_index);
        let has_credit_timestamp = plan.workload.has_credit_timestamps();
        assert!(has_credit_timestamp);
        let processor = Rc::new(CapturePhaseProcessor {
            capture: capture.clone(),
            phase: if identity.phase_kind == PhaseKind::Warmup {
                MetricsPhase::Warmup
            } else {
                MetricsPhase::Profiling
            },
            identity,
            has_credit_timestamp,
            fanout: None,
        });
        plan.record_processors.push(processor);
        plans.push(plan.with_credit_dispatch(true));
    }
    let outcome = drive_sim(clock, move |_| async move {
        // One warmup token takes860s; profiling's two tokens then deliver TTFT
        // at860s and ITL at860.001s into its ACTUAL 900s configured window.
        let params: DryRunTransportConfigV2 = serde_json::from_value(json!({
            "ttft_ms": 860000.0,
            "itl_ms": 1.0,
            "ttft_jitter_cv": 0.0,
            "itl_jitter_cv": 0.0,
            "clock": "sim"
        }))
        .unwrap();
        let backend = FakeRequestExecutorFactory::new(params.params())
            .build(ExecutionBackendConfig {
                workers: 1,
                coordinator_clock: runtime_clock.clone(),
                real_clock_anchor: RealClockAnchor::now(),
                base_urls: vec!["http://dry-run.invalid".into()],
                model: "model".into(),
                transport: ExecutionTransportPolicy {
                    raw_capture: true,
                    ..Default::default()
                },
                prepared_endpoints: None,
                credit_materializer: None,
                virtual_worker_width: None,
                worker_labels: None,
                token_accounting: None,
                content_server_base: None,
            })
            .unwrap();
        backend.set_run_origin(0).unwrap();
        let dispatcher = Rc::new(ConfiguredDispatcher::new(
            backend.clone(),
            "model".into(),
            capture.clone(),
        ));
        dispatcher.reports.configure().unwrap();
        let report = run_scheduled_phases(
            plans,
            runtime_clock.clone(),
            dispatcher.clone(),
            Rc::new(NoopPhaseObserver),
            aiperf_results::metrics::native_report_observer_factory(),
        )
        .await
        .unwrap();
        assert_eq!(report.phases.len(), 2);
        assert_eq!(report.reports.len(), 2);
        for phase in &report.reports {
            assert_eq!(phase.report.session_retire_errors, 0);
        }
        for stats in &report.phases {
            assert_eq!(stats.requests_sent, 1);
            assert_eq!(stats.requests_completed, 1);
            assert_eq!(stats.requests_cancelled, 0);
            assert_eq!(stats.request_errors, 0);
            assert_eq!(stats.in_flight_requests, 0);
            assert_eq!(stats.pending_branch_work, 0);
            assert!(!stats.was_cancelled);
            assert!(!stats.forced_completion);
        }
        // The root spans warmup and profiling; only its final turn completes it.
        assert_eq!(report.phases[0].sent_sessions, 1);
        assert_eq!(report.phases[0].completed_sessions, 0);
        assert_eq!(report.phases[0].in_flight_sessions, 1);
        assert_eq!(report.phases[1].sent_sessions, 1);
        assert_eq!(report.phases[1].completed_sessions, 1);
        assert_eq!(report.phases[1].in_flight_sessions, 0);
        assert_eq!(report.phases[0].phase_index, 0);
        assert_eq!(report.phases[0].authored_phase_index, None);
        assert_eq!(report.phases[1].phase_index, 1);
        assert_eq!(report.phases[1].authored_phase_index, Some(0));
        let profile_start = report.phases[1].start_ns.unwrap();
        assert!(profile_start > 0, "actual warmup must precede profiling");
        assert_eq!(report.reports[0].report.turns[0].turn_index, 0);
        assert_eq!(report.reports[1].report.turns[0].turn_index, 1);
        let all_turns = report
            .reports
            .iter()
            .flat_map(|phase| &phase.report.turns)
            .collect::<Vec<_>>();
        assert_eq!(all_turns.len(), 2);
        assert_eq!(all_turns[0].x_correlation_id, all_turns[1].x_correlation_id);
        let report_ids = all_turns
            .iter()
            .map(|turn| turn.uuid)
            .collect::<HashSet<_>>();
        assert_eq!(report_ids.len(), 2);
        let issued_times = all_turns
            .iter()
            .map(|turn| (turn.uuid, turn.issued_offset_ns))
            .collect();
        dispatcher.reports.seal_reports().await.unwrap();
        let drained = backend.drain_records(runtime_clock.now_ns()).unwrap();
        assert_eq!(drained.len(), 2);
        assert_eq!(
            drained
                .iter()
                .map(|(uuid, _)| *uuid)
                .collect::<HashSet<_>>(),
            report_ids
        );
        backend.shutdown().await.unwrap();
        let records = capture.finish(&issued_times, drained).unwrap();
        // Capture must preserve each actual issuer receipt, including tick zero;
        // it must not substitute the later transport start or authored schedule.
        for record in &records {
            assert_eq!(
                record.ingest.admit_ns,
                issued_times.get(&record.uuid).copied()
            );
            assert!(record.ingest.admit_ns.unwrap() <= record.ingest.start_ns);
        }
        assert_eq!(records.len(), 2);
        assert_eq!(
            records
                .iter()
                .map(|record| record.uuid)
                .collect::<HashSet<_>>(),
            report_ids
        );
        let warmup = &records[0];
        let profiling = &records[1];
        assert_eq!(warmup.ingest.turn_index, 0);
        assert_eq!(warmup.ingest.phase, MetricsPhase::Warmup);
        assert_eq!(warmup.ingest.phase_index, None);
        assert_eq!(warmup.ingest.phase_name, None);
        assert_eq!(profiling.ingest.turn_index, 1);
        assert_eq!(profiling.ingest.phase, MetricsPhase::Profiling);
        assert_eq!(profiling.ingest.phase_index, Some(0));
        assert_eq!(profiling.ingest.phase_name.as_deref(), Some("measured"));
        assert_eq!(profiling.ingest.profiling_index, Some(0));
        assert_eq!(profiling.x_correlation_id, warmup.x_correlation_id);
        assert_eq!(
            profiling.ingest.first_token_ns.unwrap() - profile_start,
            860_000_000_000
        );
        assert_eq!(profiling.ingest.end_ns - profile_start, 860_001_000_000);

        let mut accumulator = MetricsAccumulator::with_config(metrics.clone());
        let mut raw_bytes = Vec::new();
        let mut metric_bytes = Vec::new();
        for record in &records {
            assert!(!record.ingest.errored);
            assert!(!record.ingest.canceled);
            accumulator.process_record(&record.ingest);
            write_raw_record_jsonl_row(
                &mut raw_bytes,
                record,
                aiperf_core::model::report::profile_contract::ProfileArtifactContract::Native,
                &OutputsWallClock::Virtual,
            )
            .unwrap();
            write_record_jsonl_row(
                &mut metric_bytes,
                record,
                &metrics,
                false,
                &OutputsWallClock::Virtual,
            )
            .unwrap();
        }
        for phase in [MetricsPhase::Warmup, MetricsPhase::Profiling] {
            let summary = accumulator.export_results(&ExportContext::phase(phase));
            for tag in [
                MetricTagId::CreditToStartLatency,
                MetricTagId::EffectiveLatency,
            ] {
                assert!(
                    summary.result(tag).is_some(),
                    "missing {tag:?} for {phase:?}"
                );
            }
        }
        for bytes in [&raw_bytes, &metric_bytes] {
            let rows = std::str::from_utf8(bytes)
                .unwrap()
                .lines()
                .map(|line| serde_json::from_str::<Value>(line).unwrap())
                .collect::<Vec<_>>();
            assert_eq!(rows.len(), 2);
            assert_eq!(
                rows.iter()
                    .map(
                        |row| Uuid::parse_str(row["metadata"]["x_request_id"].as_str().unwrap())
                            .unwrap()
                    )
                    .collect::<HashSet<_>>(),
                report_ids
            );
            assert!(rows[0]["metadata"].get("phase_index").is_none());
            assert!(rows[0]["metadata"].get("phase_name").is_none());
            assert_eq!(rows[1]["metadata"]["phase_index"], json!(0));
            assert_eq!(rows[1]["metadata"]["phase_name"], json!("measured"));
        }
        let actual_phase_starts = lowered
            .phases
            .iter()
            .enumerate()
            .map(|(execution_index, _)| {
                report
                    .phases
                    .iter()
                    .find(|stats| stats.phase_index == execution_index)
                    .and_then(|stats| stats.start_ns)
            })
            .collect::<Vec<_>>();
        let was_cancelled = report.phases.iter().any(|stats| stats.was_cancelled);
        let (coverage, errors) = evaluate_profile_metric_coverage(
            &accumulator,
            lowered.scenario.as_deref(),
            &lowered.phases,
            &lowered.authored_phase_indices,
            &actual_phase_starts,
            was_cancelled,
        );
        assert!(errors.is_empty(), "{errors:?}");
        assert_eq!(coverage.len(), 1);
        let measured = &coverage[0];
        assert_eq!(measured.phase_name, "measured");
        assert_eq!(measured.expected_duration_seconds, 900.0);
        assert_eq!(measured.required_ratio, 0.95);
        assert!((measured.ttft_ratio - 860.0 / 900.0).abs() < 1e-12);
        assert!((measured.inter_token_latency_ratio - 860.001 / 900.0).abs() < 1e-12);
        assert!(measured.passed());

        // Negative control: the real EXECUTION index1 selects no records in
        // the authored-index column. No producer identity or record is mutated.
        let wrong_namespace = accumulator
            .profile_metric_duration_coverage(
                &ExportContext {
                    start_ns: Some(profile_start),
                    end_ns: None,
                    phase: Some(MetricsPhase::Profiling),
                    phase_index: Some(report.phases[1].phase_index),
                },
                900.0,
                0.95,
            )
            .unwrap();
        assert_eq!(wrong_namespace.ttft_ratio, 0.0);
        assert_eq!(wrong_namespace.inter_token_latency_ratio, 0.0);
        assert!(!wrong_namespace.passed());
    });
    assert!(!outcome.deadlocked);
}
