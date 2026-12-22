// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tests for the parent module.

use std::path::PathBuf;

use super::*;
use crate::capture::network_latency::NetworkLatencyRun;
use crate::capture::server_metrics::ServerMetricsRun;
use aiperf_core::clock::SimClock;
use aiperf_core::protocol::sidecar_input::SidecarInputAdapterResolver;
use aiperf_core::protocol::sidecar_input::{NetworkLatencySpec, ServerMetricsSpec};
use aiperf_workloads::scheduled_phase::runtime::{finish_phase_sidecars, start_phase_sidecars};

#[test]
fn hosted_graph_plan_preserves_server_tokenizer_selection_in_the_consumer() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::hosted_graph_plan_preserves_server_tokenizer_selection_in_the_consumer"
        ),
        &[
            ("AIPERF_WEKA_LOWER_STATS", None),
            ("AIPERF_WEKA_TIMING", None),
            ("AIPERF_DATASET_TIMING", None),
        ],
    ) {
        return;
    }
    let directory = tempfile::tempdir().unwrap();
    let mut run = aiperf_workloads::input::graph_input::graph_cycle_test_support::run();
    run.random_seed = Some(42);
    run.artifact_dir = directory.path().to_path_buf();
    let profiles = crate::runtime::graph_cycle_fixtures::context().endpoint_profiles_handle();
    let context = crate::runtime::registry::RunContext::new(
        format!("blake3:{}", "a".repeat(64)),
        Arc::new(crate::runtime::extensions::AIPerfRegistry::builtin().unwrap()),
        crate::runtime::execution_factories::native_execution_factories(),
        Arc::new(
            aiperf_workloads::input::graph_input::BuiltinRunnerGraphInputAdapterResolver::new(),
        ),
        Arc::new(
            aiperf_workloads::input::dataset_input::BuiltinRunnerDatasetInputAdapterResolver::new(),
        ),
        Arc::new(aiperf_core::protocol::sidecar_input::PreparedSidecarInputs::default()),
        profiles.as_ref().clone(),
    )
    .unwrap();
    for server_url in [None, Some("http://127.0.0.1:1")] {
        let workload = serde_json::from_value(serde_json::json!({
            "worker_count":1,
            "tokenizer":{"name":"cl100k_base", "server_url":server_url},
            "phases":[],
            "dataset":{"type":"file", "format":"weka_trace", "sampling":"sequential",
                "records":[{"id":"one", "models":["model"], "block_size":16,
                    "hash_id_scope":"global", "requests":[
                        {"type":"n", "t":0, "model":"model", "in":16,
                         "out":1, "hash_ids":[1]}
                    ]}]}
        }))
        .unwrap();
        let plan = aiperf_workloads::lowering::graph::lower_hosted_graph(
            &run,
            context.lowering_context(),
            &workload,
            &aiperf_workloads::input::online_tokenizer::CachedOnlineTokenizerSourceResolver::default(),
        )
        .unwrap();
        assert_eq!(plan.tokenizer.server_url.as_deref(), server_url);
        assert_eq!(plan.prepared_tokenizer.is_some(), server_url.is_none());
        let selected = response_tokenizer(&plan).unwrap();
        if let Some(url) = server_url {
            // Construction starts no HTTP request; the diagnostic identity proves
            // the server implementation, rather than the local vocabulary, won.
            assert_eq!(selected.name(), format!("server:{url}"));
        } else {
            assert!(Arc::ptr_eq(
                &selected,
                plan.prepared_tokenizer.as_ref().unwrap()
            ));
        }
    }
}

#[tokio::test]
async fn static_accuracy_full_pass_uses_evaluator_view_for_draw_base() {
    let conversations = (0..4)
        .map(|index| {
            serde_json::json!({
                "session_id": format!("root-{index}"),
                "turns": [
                    {"text": format!("root {index} turn 0"),
                        "output_length": 1, "timestamp": index * 1000},
                    {"text": format!("root {index} turn 1"),
                        "output_length": 1, "timestamp": index * 1000 + 1},
                ],
            })
        })
        .collect::<Vec<_>>();
    let dataset = aiperf_workloads::dataset::loaders::LoaderRegistry::with_core_formats()
        .unwrap()
        .build_dataset(
            Some("multi_turn"),
            &aiperf_workloads::dataset::LoadConfig::new(
                aiperf_workloads::dataset::DatasetSource::Inline(serde_json::json!(conversations)),
            ),
            &aiperf_workloads::dataset::loaders::compose::ComposeConfig::new(
                "accuracy-test-model",
                RngRoot::new(Some(7)),
            ),
            &aiperf_core::tokenizers::TiktokenTokenizer::builtin(),
        )
        .await
        .unwrap();
    let view = aiperf_workloads::dataset::ResidentDatasetView::full(Arc::new(dataset));
    let plan =
        NativeDatasetPlan::StaticAccuracy(crate::phase::execute::plan::NativeStaticAccuracyPlan {
            benchmark: "draw-base-test".into(),
            tasks: None,
            n_shots: None,
            enable_cot: None,
            grader: None,
            system_prompt: None,
            verbose: false,
            process: crate::phase::execute::plan::StaticAccuracyEvaluatorProcessSpec {
                python_executable: "/usr/bin/python".into(),
                worker_module: "not-spawned".into(),
                grader_engine: Some(aiperf_core::model::metrics::GraderEngine::Python),
                grader_pool_start: crate::capture::accuracy::native::GraderPoolStart::AtLoad,
            },
            evaluator_factory: Arc::new(
                crate::phase::precache::UnreachableStaticAccuracyEvaluatorFactory,
            ),
            prepared: None,
        });
    let phases: Vec<PhaseSpec> = serde_json::from_value(serde_json::json!([
        {"type": "concurrency", "name": "warmup", "exclude_from_results": true,
            "sessions": 1, "concurrency": 1},
        {"type": "concurrency", "name": "profiling", "exclude_from_results": false,
            "sessions": "all", "concurrency": 1},
    ]))
    .unwrap();
    let stops = phases
        .iter()
        .map(crate::phase::sharded_scheduled::PhaseDrawStop::from)
        .collect::<Vec<_>>();
    let (turn_counts, full_pass_count, turn_order_known) =
        scheduled_draw_base_view_inputs(&plan, &view);
    assert_eq!(turn_counts.as_deref(), Some(&[2, 2, 2, 2][..]));
    assert_eq!(full_pass_count, Some(4));
    assert!(turn_order_known);
    let bases = crate::phase::sharded_scheduled::compute_phase_draw_bases(
        &stops,
        turn_counts.as_deref(),
        full_pass_count,
        turn_order_known,
    )
    .unwrap();
    assert_eq!(bases.get("profiling"), Some(&2));
    let covered = view
        .sampleable_positions()
        .collect::<Vec<_>>()
        .into_iter()
        .cycle()
        .skip(bases["profiling"])
        .take(full_pass_count.unwrap() as usize)
        .collect::<Vec<_>>();
    assert_eq!(covered, vec![2, 3, 0, 1]);
}

fn coverage_phases() -> Vec<PhaseSpec> {
    vec![
        phase("warmup"),
        serde_json::from_value(serde_json::json!({
            "type": "concurrency", "name": "profiling", "kind": "profiling",
            "exclude_from_results": false, "concurrency": 2, "duration": 900.0,
        }))
        .unwrap(),
    ]
}

#[test]
fn profile_metric_coverage_uses_rebased_merged_shard_windows() {
    const SECOND: i64 = 1_000_000_000;
    const ORIGIN: i64 = 50 * SECOND;
    let mut warmup = lifecycle_stats(0, PhaseKind::Warmup, ORIGIN, ORIGIN, ORIGIN);
    warmup.authored_phase_index = None;
    let mut profiling = lifecycle_stats(
        1,
        PhaseKind::Profiling,
        ORIGIN + 100 * SECOND,
        ORIGIN + 1000 * SECOND,
        ORIGIN + 1000 * SECOND,
    );
    profiling.authored_phase_index = Some(0);
    // Shards return lifecycle windows, not coordinator phase reports. Reverse
    // their order to require execution-index lookup rather than Vec position.
    let mut windows = vec![
        crate::kernel::phase_window::PhaseWindowFact::from_stats(&profiling),
        crate::kernel::phase_window::PhaseWindowFact::from_stats(&warmup),
    ];
    let mut later_shard = profiling.clone();
    later_shard.start_ns = Some(ORIGIN + 101 * SECOND);
    crate::kernel::phase_window::merge_phase_window_facts(
        &mut windows,
        vec![crate::kernel::phase_window::PhaseWindowFact::from_stats(
            &later_shard,
        )],
    );
    let windows = windows
        .into_iter()
        .map(|fact| fact.relative_to(ORIGIN))
        .collect::<Vec<_>>();
    let phases = coverage_phases();
    let starts = profile_metric_phase_starts(phases.len(), &windows);
    assert_eq!(starts, vec![Some(0), Some(100 * SECOND)]);

    let mut accumulator = MetricsAccumulator::new();
    let mut record = RecordIngest::minimal(963 * SECOND, 964 * SECOND, MetricsPhase::Profiling);
    record.first_token_ns = Some(964 * SECOND);
    record.first_output_token_ns = Some(964 * SECOND);
    record.tokens.input = Some(10);
    record.tokens.output = Some(1);
    record.phase_index = Some(0);
    accumulator.process_record(&record);
    let (coverage, errors) = evaluate_profile_metric_coverage(
        &accumulator,
        Some("inferencex-agentx-mvp"),
        &phases,
        &[None, Some(0)],
        &starts,
        false,
    );
    assert!(errors.is_empty(), "{errors:?}");
    assert_eq!(coverage.len(), 1);
    assert_eq!(coverage[0].phase_name, "profiling");
    assert!((coverage[0].ttft_ratio - 0.96).abs() < 1e-12);
    assert!(coverage[0].passed());
}

#[test]
fn profile_metric_coverage_unknown_window_start_still_fails() {
    let phases = coverage_phases();
    let mut unknown = lifecycle_stats(1, PhaseKind::Profiling, 0, 0, 0);
    unknown.start_ns = None;
    for windows in [
        Vec::new(),
        vec![crate::kernel::phase_window::PhaseWindowFact::from_stats(
            &unknown,
        )],
    ] {
        let starts = profile_metric_phase_starts(phases.len(), &windows);
        assert_eq!(starts, vec![None, None]);
        let (coverage, errors) = evaluate_profile_metric_coverage(
            &MetricsAccumulator::new(),
            Some("inferencex-agentx-mvp"),
            &phases,
            &[None, Some(0)],
            &starts,
            false,
        );
        assert!(coverage.is_empty());
        assert_eq!(errors.len(), 1);
        assert_eq!(errors[0].error_type, "ProfileMetricCoverageValidationError");
        assert_eq!(
            errors[0].message,
            "Profiling metric coverage could not be validated for phase 'profiling' because its start time is unavailable."
        );
    }
}

#[test]
fn profile_metric_coverage_known_window_start_without_records_is_zero() {
    let phases = coverage_phases();
    for start_ns in [0, 100_000_000_000] {
        let stats = lifecycle_stats(1, PhaseKind::Profiling, start_ns, start_ns, start_ns);
        let windows = vec![crate::kernel::phase_window::PhaseWindowFact::from_stats(
            &stats,
        )];
        let starts = profile_metric_phase_starts(phases.len(), &windows);
        assert_eq!(starts, vec![None, Some(start_ns)]);
        let (coverage, errors) = evaluate_profile_metric_coverage(
            &MetricsAccumulator::new(),
            Some("inferencex-agentx-mvp"),
            &phases,
            &[None, Some(0)],
            &starts,
            false,
        );
        assert!(errors.is_empty(), "{errors:?}");
        assert_eq!(coverage.len(), 1);
        assert_eq!(coverage[0].ttft_ratio, 0.0);
        assert_eq!(coverage[0].inter_token_latency_ratio, 0.0);
        assert!(!coverage[0].passed());
    }
}

/// Structural call-site pin plus real exporter faults: the validated
/// partition selector is consumed with `?` before summarization/shipping,
/// and the saved local error returns after summary work. Whitespace and the
/// selector's optional trailing comma are normalized for rustfmt reflow.
/// It does not run a controller transport or prove partition-barrier delivery.
#[test]
fn phase_export_failure_stops_worker_partitions_before_finalization() {
    let source = include_str!("../compose_sidecars.rs")
        .chars()
        .filter(|character| !character.is_whitespace())
        .collect::<String>();
    let driver = source.split("#[cfg(test)]modtests{").next().unwrap();
    let decision = driver
        .find("let(phase_records,phase_export_error)=defer_local_phase_export_outcome(")
        .unwrap();
    // The finalized media drain counters are attached to the terminal
    // payload before the deferred phase-export error is even computed, so
    // a worker-group phase-export fault returns before any ship (the
    // attached counters never leave the group) and a local saved error
    // builds no report for them — the drain's artifact is already complete
    // either way.
    let attach = driver
        .find("attach_media_counters(media_counters)")
        .unwrap();
    assert!(
        attach < decision,
        "the media counters attach precedes the deferred phase-export error"
    );
    let tail = &driver[decision..];
    let decision_tail = tail.replacen("worker_group_partition,)", "worker_group_partition)", 1);
    assert!(decision_tail.contains("worker_group_partition)?;letgpu_telemetry"));
    assert!(decision < driver.find("shipper.ship(payload)?").unwrap());
    assert!(
        tail.find("summarize_run_metrics(").unwrap()
            < tail.find("ifletSome(error)=phase_export_error").unwrap()
    );
    for partition in [
        None,
        Some(ModuloWorkerGroupPartition::new(1, 2).unwrap()),
        Some(ModuloWorkerGroupPartition::direct()),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let request = phase_export_plan(dir.path());
        std::fs::create_dir_all(dir.path().join("phases")).unwrap();
        std::fs::write(dir.path().join("phases/warmup"), "blocks export").unwrap();
        let result = defer_local_phase_export_outcome(
            write_phase_summary_exports_with_records(
                &request,
                &MetricsAccumulator::with_config(MetricsConfig::default()),
                PhaseExportContext {
                    prefix_cache: None,
                    branch_stats: None,
                    captured: &[],
                    windows: &[
                        crate::kernel::phase_window::PhaseWindowFact {
                            phase_index: 0,
                            phase_id: "warmup".to_owned(),
                            is_profiling: false,
                            was_cancelled: false,
                            sent_end_ns: None,
                            window: crate::kernel::phase_window::PhaseWindow {
                                start_ns: Some(0),
                                requests_end_ns: Some(1),
                            },
                        },
                        crate::kernel::phase_window::PhaseWindowFact {
                            phase_index: 1,
                            phase_id: "profiling".to_owned(),
                            is_profiling: true,
                            was_cancelled: false,
                            sent_end_ns: None,
                            window: crate::kernel::phase_window::PhaseWindow {
                                start_ns: Some(1),
                                requests_end_ns: Some(2),
                            },
                        },
                    ],
                    run_origin_utc_ns: None,
                    incomplete_phase: None,
                },
                None,
                None,
                None,
            ),
            partition,
        );
        let error = if partition.is_some() {
            result.unwrap_err()
        } else {
            let (records, error) = result.unwrap();
            assert!(
                records.is_some(),
                "a write failure must not discard computed local phase records"
            );
            error.unwrap()
        };
        assert!(format!("{error:#}").contains("warmup"));
        assert!(dir.path().join("phase_manifest.json").is_file());
        assert!(
            defer_local_phase_export_outcome(Ok((None, None)), partition)
                .unwrap()
                .1
                .is_none()
        );
    }
}

/// One completed phase's lifecycle snapshot with distinct start, issuance
/// closure and return-drain bounds on the raw clock.
fn lifecycle_stats(
    phase_index: usize,
    kind: aiperf_workloads::timing::PhaseKind,
    start: i64,
    sent_end: i64,
    requests_end: i64,
) -> aiperf_workloads::timing::PhaseStats {
    aiperf_workloads::timing::PhaseStats {
        phase_id: format!("phase-{phase_index}"),
        phase_index,
        // This fixture's phases are authored 1:1, so the export origin is
        // the identity of the execution position.
        authored_phase_index: Some(phase_index),
        kind,
        state: aiperf_workloads::timing::PhaseState::Complete,
        start_ns: Some(start),
        sent_end_ns: Some(sent_end),
        requests_end_ns: Some(requests_end),
        total_expected_requests: None,
        expected_num_sessions: None,
        expected_duration_ns: None,
        grace_period: aiperf_workloads::timing::GracePeriod::Disabled,
        requests_sent: 0,
        benchmark_requests_sent: None,
        requests_completed: 0,
        requests_cancelled: 0,
        request_errors: 0,
        sent_sessions: 0,
        completed_sessions: 0,
        cancelled_sessions: 0,
        total_session_turns: 0,
        in_flight_requests: 0,
        in_flight_sessions: 0,
        in_flight_prefills: 0,
        pending_branch_work: 0,
        stuck_session_slots_released: 0,
        stuck_prefill_slots_released: 0,
        final_requests_sent: None,
        final_requests_completed: None,
        final_requests_cancelled: None,
        final_request_errors: None,
        final_sent_sessions: None,
        final_completed_sessions: None,
        final_cancelled_sessions: None,
        timeout_triggered: false,
        grace_period_timeout_triggered: false,
        cancel_drain_timeout_triggered: false,
        forced_completion: false,
        was_cancelled: false,
        completion_reason: Some(aiperf_workloads::timing::PhaseCompletionReason::Completed),
        sessions_ended_on_truncation: 0,
        turns_skipped_on_truncation: 0,
    }
}

/// Writer-arithmetic control for the graph producer's projection
/// (`PhaseWindowFact::from_stats` + `relative_to`, as
/// `execute_graph_native` composes it): with manually supplied stats, the
/// manifest must date entries from rebased return-drain bounds, never
/// issuance closure or request extrema, over a nonzero run origin. The
/// actual producer seam (real orchestrator/runner lifecycle stamps on an
/// injected clock, feeding this same projection and the summarization
/// window) is covered by
/// `phase_export_consumes_actual_orchestrator_lifecycle_on_shifted_clock`.
#[test]
fn phase_export_dates_rebased_lifecycle_drain_not_issuance_or_rows() {
    let dir = tempfile::tempdir().unwrap();
    let request = phase_export_plan(dir.path());
    let facts: Vec<crate::kernel::phase_window::PhaseWindowFact> = [
        lifecycle_stats(
            0,
            aiperf_workloads::timing::PhaseKind::Warmup,
            1_000,
            1_400,
            1_600,
        ),
        lifecycle_stats(
            1,
            aiperf_workloads::timing::PhaseKind::Profiling,
            2_000,
            2_500,
            2_900,
        ),
    ]
    .into_iter()
    .map(|stats| crate::kernel::phase_window::PhaseWindowFact::from_stats(&stats))
    .map(|fact| fact.relative_to(400))
    .collect();
    let (_, error) = write_phase_summary_exports_with_records(
        &request,
        &MetricsAccumulator::with_config(MetricsConfig::default()),
        PhaseExportContext {
            prefix_cache: None,
            branch_stats: None,
            captured: &[],
            windows: &facts,
            run_origin_utc_ns: Some(10_000),
            incomplete_phase: None,
        },
        None,
        None,
        None,
    )
    .unwrap();
    assert!(error.is_none());
    let manifest: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(dir.path().join("phase_manifest.json")).unwrap(),
    )
    .unwrap();
    let phases = manifest["phases"].as_array().unwrap();
    assert_eq!(phases.len(), 2, "{manifest}");
    // Rebased once onto the UTC origin; the ends are the return-drain
    // bounds (1_600/2_900), never issuance closure (1_400/2_500).
    assert_eq!(phases[0]["start_ns"].as_i64(), Some(10_600), "{manifest}");
    assert_eq!(phases[0]["end_ns"].as_i64(), Some(11_200), "{manifest}");
    assert_eq!(phases[1]["start_ns"].as_i64(), Some(11_600), "{manifest}");
    assert_eq!(phases[1]["end_ns"].as_i64(), Some(12_500), "{manifest}");
}

/// The graph executor's phase artifacts consume `PhaseStats` produced by
/// this same orchestrator/runner pair (`graph_phase_runtime` drives its
/// execution strategies through `ClockPhaseOrchestrator`), so this is the
/// actual producer seam for the lifecycle projection — no fabricated
/// snapshot. With the clock held at a nonzero setup origin and each
/// phase's send scripted apart from its return, the written manifest must
/// date each phase from its return-drain bound (never issuance closure or
/// request extrema), rebased onto the UTC origin exactly once; and the
/// profiling window the entrypoint hands to metric summarization
/// (`profiling_window(&phase_facts)`) must be that same lifecycle window,
/// observable in the window-scoped request rate (one request over the
/// 400..1300 window divides by 900ns, not the record's own 300ns span).
#[test]
fn phase_export_consumes_actual_orchestrator_lifecycle_on_shifted_clock() {
    use aiperf_core::model::metrics::RecordIngest;
    use aiperf_workloads::timing::StopConfig;
    use aiperf_workloads::timing::phase::{
        ClockPhaseOrchestrator, ClockPhaseRunnerFactory, LocalPhaseFuture, NoopPhaseObserver,
        PhaseConfig, PhaseContext, PhaseExecution, PhaseExecutionError, PhaseExecutionFactory,
        PhaseKind, PhaseOrchestrator, PhaseReturn, PhaseSend,
    };
    use std::cell::RefCell;
    use std::rc::Rc;

    /// Nonzero injected setup origin: every lifecycle stamp below is
    /// absolute on this clock, so the projection's rebase is observable.
    const ORIGIN: i64 = 7_000_000_000;
    /// The scripted gap between phase start and the send that closes
    /// issuance.
    const SEND_DELAY: i64 = 150;
    /// The scripted return-drain instants the test driver advances to.
    const WARMUP_RETURN: i64 = 400;
    const PROFILING_RETURN: i64 = 1_300;
    /// Wall-clock origin the writer dates relative windows through.
    const UTC_ORIGIN: i64 = 1_000_000_000_000;

    /// One send scripted `SEND_DELAY` after phase start; the return is
    /// recorded by the test driver through the captured context, so
    /// issuance closure and return drain are distinct clock readings.
    struct DelayedSendExecution {
        context: PhaseContext,
    }
    impl PhaseExecution for DelayedSendExecution {
        fn execute(&self) -> LocalPhaseFuture<Result<(), PhaseExecutionError>> {
            let context = self.context.clone();
            Box::pin(async move {
                let clock = context.clock();
                clock.sleep(SEND_DELAY).await;
                context
                    .record_sent(PhaseSend::single_turn_session())
                    .map_err(|error| PhaseExecutionError::new(error.to_string()))?;
                Ok(())
            })
        }
    }

    #[derive(Default)]
    struct DelayedSendFactory {
        contexts: RefCell<Vec<PhaseContext>>,
    }
    impl PhaseExecutionFactory for DelayedSendFactory {
        fn create(&self, _config: &PhaseConfig, context: PhaseContext) -> Rc<dyn PhaseExecution> {
            self.contexts.borrow_mut().push(context.clone());
            Rc::new(DelayedSendExecution { context })
        }
    }

    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    let stats = tokio::task::LocalSet::new().block_on(&runtime, async {
        let clock = Rc::new(SimClock::new());
        clock.advance_to(ORIGIN);
        let execution = Rc::new(DelayedSendFactory::default());
        let observer = Rc::new(NoopPhaseObserver);
        let stop = || StopConfig {
            total_expected_requests: Some(1),
            ..StopConfig::default()
        };
        let configs = vec![
            PhaseConfig::new("warmup", PhaseKind::Warmup, stop()).with_phase_index(0),
            PhaseConfig::new("profiling", PhaseKind::Profiling, stop()).with_phase_index(1),
        ];
        let orchestrator = ClockPhaseOrchestrator::new(
            configs,
            Rc::new(ClockPhaseRunnerFactory::new(
                clock.clone(),
                observer.clone(),
                execution.clone(),
            )),
            observer,
        )
        .unwrap();
        let operation = tokio::task::spawn_local(orchestrator.run_all());
        // Drive each phase's scripted send, then hold its return until the
        // scripted drain instant. Sends land when the clock crosses the
        // registered sleep deadline; returns stamp wherever the driver
        // leaves the clock. The pre-walk yields let the runner start the
        // phase and register the send sleep while the clock holds at the
        // phase's start instant.
        for (phase_slot, return_at) in [(0usize, WARMUP_RETURN), (1, PROFILING_RETURN)] {
            for _ in 0..16 {
                tokio::task::yield_now().await;
            }
            loop {
                let sent = execution
                    .contexts
                    .borrow()
                    .get(phase_slot)
                    .is_some_and(|context| context.progress().snapshot().in_flight_requests() > 0);
                if sent {
                    break;
                }
                let now = clock.now_ns();
                assert!(
                    now < ORIGIN + return_at,
                    "phase {phase_slot} never issued its scripted send"
                );
                clock.advance_to(now + 50);
                tokio::task::yield_now().await;
            }
            clock.advance_to(ORIGIN + return_at);
            execution.contexts.borrow()[phase_slot].record_returned(PhaseReturn {
                completes_session: true,
                ..PhaseReturn::default()
            });
        }
        for _ in 0..64 {
            tokio::task::yield_now().await;
            if operation.is_finished() {
                break;
            }
        }
        operation.await.unwrap().unwrap()
    });
    // The producer observed phase start, issuance closure and return drain
    // as three distinct instants on the shifted clock.
    assert_eq!(stats.len(), 2, "{stats:?}");
    let warmup = &stats[0];
    assert_eq!(warmup.start_ns, Some(ORIGIN), "{warmup:?}");
    assert_eq!(
        warmup.requests_end_ns,
        Some(ORIGIN + WARMUP_RETURN),
        "{warmup:?}"
    );
    assert!(
        warmup.start_ns < warmup.sent_end_ns && warmup.sent_end_ns < warmup.requests_end_ns,
        "issuance closure must sit strictly between start and return drain: {warmup:?}"
    );
    let profiling = &stats[1];
    assert_eq!(
        profiling.start_ns,
        Some(ORIGIN + WARMUP_RETURN),
        "{profiling:?}"
    );
    assert_eq!(
        profiling.requests_end_ns,
        Some(ORIGIN + PROFILING_RETURN),
        "{profiling:?}"
    );
    assert!(
        profiling.start_ns < profiling.sent_end_ns
            && profiling.sent_end_ns < profiling.requests_end_ns,
        "{profiling:?}"
    );

    // The graph entrypoint's exact projection, over the actual stats.
    let facts: Vec<crate::kernel::phase_window::PhaseWindowFact> = stats
        .iter()
        .map(crate::kernel::phase_window::PhaseWindowFact::from_stats)
        .map(|fact| fact.relative_to(ORIGIN))
        .collect();
    assert_eq!(facts[0].window.start_ns, Some(0));
    assert_eq!(facts[0].window.requests_end_ns, Some(WARMUP_RETURN));
    assert_eq!(facts[1].window.start_ns, Some(WARMUP_RETURN));
    assert_eq!(facts[1].window.requests_end_ns, Some(PROFILING_RETURN));
    let window = crate::kernel::phase_window::profiling_window(&facts);
    assert_eq!(window.start_ns, Some(WARMUP_RETURN));
    assert_eq!(window.requests_end_ns, Some(PROFILING_RETURN));

    // One successful profiling record inside the window: the phase export
    // and the run summarization both read the lifecycle window, so the
    // written rate divides by the 900ns drain span, not the record's own
    // 300ns span or the whole-run fallback.
    let mut accumulator = MetricsAccumulator::with_config(MetricsConfig::default());
    let mut record = RecordIngest::minimal(
        WARMUP_RETURN + 100,
        WARMUP_RETURN + 400,
        MetricsPhase::Profiling,
    );
    record.phase_index = Some(1);
    record.dimensions.model = Some("fixture".into());
    record.last_content_ns = Some(WARMUP_RETURN + 400);
    accumulator.process_record(&record);

    // Staged localization before the writer, so a failure names its
    // stage: (a) plain ingestion must count the record; (b) the exact
    // per-phase export context the writer builds below must carry the
    // count and the window-scoped rate. Only then does the written JSON
    // prove the report/exporter link.
    let whole = accumulator.summarize();
    assert_eq!(
        whole.finite_value(MetricTagId::RequestCount),
        Some(1.0),
        "ingestion must count the successful record: {whole:?}"
    );
    let expected_throughput = 1.0 / ((PROFILING_RETURN - WARMUP_RETURN) as f64 * 1e-9);
    let writer_context = accumulator.export_results(&ExportContext {
        start_ns: window.start_ns,
        end_ns: window.requests_end_ns,
        phase: Some(MetricsPhase::Profiling),
        phase_index: Some(1),
    });
    assert_eq!(
        writer_context.finite_value(MetricTagId::RequestCount),
        Some(1.0),
        "the writer's exact phase context must count the record: {writer_context:?}"
    );
    let context_throughput = writer_context
        .finite_value(MetricTagId::RequestThroughput)
        .expect("window-scoped throughput in the writer context");
    assert!(
        ((context_throughput - expected_throughput) / expected_throughput).abs() < 1e-9,
        "{context_throughput} vs {expected_throughput}"
    );

    // Exporters select a unique unlabeled aggregate, distinct from the
    // fixture model's labeled inference series.
    let report = NativeReport::from_outcome(&writer_context, &RunOutcome::default());
    for tag in [MetricTagId::RequestCount, MetricTagId::RequestThroughput] {
        let entry = &report.metrics[tag.as_str()];
        assert!(
            matches!(
                aiperf_core::model::report::report_output::summary_series(&entry.series),
                aiperf_core::model::report::report_output::SummarySeries::Selected(_)
            ),
            "{tag:?} must have an exportable aggregate: {entry:?}"
        );
    }

    let dir = tempfile::tempdir().unwrap();
    let request = phase_export_plan(dir.path());
    let (_, error) = write_phase_summary_exports_with_records(
        &request,
        &accumulator,
        PhaseExportContext {
            prefix_cache: None,
            branch_stats: None,
            captured: &[],
            windows: &facts,
            run_origin_utc_ns: Some(UTC_ORIGIN),
            incomplete_phase: None,
        },
        None,
        None,
        None,
    )
    .unwrap();
    assert!(error.is_none());
    let manifest: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(dir.path().join("phase_manifest.json")).unwrap(),
    )
    .unwrap();
    let phases = manifest["phases"].as_array().unwrap();
    assert_eq!(phases.len(), 2, "{manifest}");
    // Dated from return drain, rebased exactly once onto the UTC origin:
    // issuance closure would date the ends at +150/+550 and a repeated
    // rebase would clamp them toward the origin.
    assert_eq!(
        phases[0]["start_ns"].as_i64(),
        Some(UTC_ORIGIN),
        "{manifest}"
    );
    assert_eq!(
        phases[0]["end_ns"].as_i64(),
        Some(UTC_ORIGIN + WARMUP_RETURN),
        "{manifest}"
    );
    assert_eq!(
        phases[1]["start_ns"].as_i64(),
        Some(UTC_ORIGIN + WARMUP_RETURN),
        "{manifest}"
    );
    assert_eq!(
        phases[1]["end_ns"].as_i64(),
        Some(UTC_ORIGIN + PROFILING_RETURN),
        "{manifest}"
    );
    let profiling_json: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(dir.path().join(phases[1]["metrics_json"].as_str().unwrap()))
            .unwrap(),
    )
    .unwrap();
    assert_eq!(
        profiling_json["request_count"]["avg"].as_f64(),
        Some(1.0),
        "{profiling_json}"
    );
    let expected_throughput = 1.0 / ((PROFILING_RETURN - WARMUP_RETURN) as f64 * 1e-9);
    let written_throughput = profiling_json["request_throughput"]["avg"]
        .as_f64()
        .expect("window-scoped request throughput: {profiling_json}");
    assert!(
        ((written_throughput - expected_throughput) / expected_throughput).abs() < 1e-9,
        "written throughput must divide by the lifecycle window: \
         {written_throughput} vs {expected_throughput}"
    );
    // The same window is what the entrypoint hands the run summarization
    // (`summarize_run_metrics(.., profiling_window(&phase_facts))`).
    let summary = accumulator.export_phase_results(
        MetricsPhase::Profiling,
        window.start_ns,
        window.requests_end_ns,
    );
    assert_eq!(summary.finite_value(MetricTagId::RequestCount), Some(1.0));
    let summary_throughput = summary
        .finite_value(MetricTagId::RequestThroughput)
        .expect("window-scoped run throughput");
    assert!(
        ((summary_throughput - expected_throughput) / expected_throughput).abs() < 1e-9,
        "{summary_throughput} vs {expected_throughput}"
    );

    // Exercise the actual run-summary producer, not only the accumulator
    // helper. Warmup issuance closure and last-content extent are both
    // strictly earlier than the actual orchestrator return drain.
    let mut warmup_record = RecordIngest::minimal(100, 300, MetricsPhase::Warmup);
    warmup_record.last_content_ns = Some(300);
    accumulator.process_record(&warmup_record);
    let summaries = summarize_run_metrics(
        &mut accumulator,
        None,
        None,
        None,
        &request,
        &MetricsConfig::default(),
        true,
        ORIGIN,
        window,
        crate::kernel::phase_window::warmup_window(&facts),
        crate::kernel::phase_window::profiling_active_duration_ns(&facts, &request.phases),
        crate::kernel::phase_window::warmup_active_duration_ns(&facts, &request.phases),
    )
    .unwrap();
    let warmup_summary = summaries.warmup.unwrap();
    let expected_warmup_rate = 1.0 / (WARMUP_RETURN as f64 * 1e-9);
    let actual_warmup_rate = warmup_summary
        .finite_value(MetricTagId::RequestThroughput)
        .unwrap();
    assert!((actual_warmup_rate / expected_warmup_rate - 1.0).abs() < 1e-12);
    assert_ne!(actual_warmup_rate, 1.0 / (200.0 * 1e-9));
    assert_eq!(
        warmup_summary.finite_value(MetricTagId::RequestCount),
        Some(1.0)
    );
    assert_eq!(
        summaries
            .profiling_metrics
            .finite_value(MetricTagId::RequestCount),
        Some(1.0)
    );
}

/// Run-level lifecycle windows are run-origin-relative while GPU samples use
/// the raw clock. Exercise the actual summary seam with a nonzero origin and a
/// scheduled phase callback that starts before the lifecycle start.
#[test]
fn run_summary_rebases_profiling_window_onto_gpu_clock() {
    use aiperf_results::gpu_telemetry::accumulator::GpuPhaseBoundary;
    use aiperf_results::gpu_telemetry::model::{GpuBoundarySnapshot, GpuMetadata};
    use aiperf_results::gpu_telemetry::{GpuTelemetryAccumulator, GpuTelemetryRecord};
    use std::rc::Rc;

    const ORIGIN: i64 = 7_000_000_000;
    let record = |timestamp_ns: i64, power: f64, energy: f64| GpuTelemetryRecord {
        timestamp_ns,
        endpoint_url: "http://dcgm/metrics".to_string(),
        metadata: GpuMetadata {
            gpu_index: 0,
            gpu_uuid: "GPU-0".to_string(),
            gpu_model_name: "H100".to_string(),
            pci_bus_id: None,
            device: None,
            hostname: Some("node".to_string()),
            namespace: None,
            pod_name: None,
            platform: aiperf_results::gpu_telemetry::model::NVIDIA_GPU_TELEMETRY_PLATFORM
                .to_string(),
        },
        metrics: std::collections::BTreeMap::from([
            ("nvidia_power_usage".to_string(), power),
            ("nvidia_energy_consumption".to_string(), energy),
        ]),
    };
    let snapshot = |timestamp_ns: i64, sample: GpuTelemetryRecord| {
        GpuBoundarySnapshot::from_scrape(&aiperf_results::gpu_telemetry::GpuScrape {
            timestamp_ns,
            endpoint_url: "http://dcgm/metrics".to_string(),
            records: vec![sample],
        })
    };
    let opening = record(ORIGIN + 900, 5.0, 9.0);
    let start = record(ORIGIN + 1_000, 10.0, 10.0);
    let request_end = record(ORIGIN + 2_000, 20.0, 20.0);
    let phase_end = record(ORIGIN + 2_500, 200.0, 25.0);
    let closing = record(ORIGIN + 2_600, 40.0, 40.0);
    let beyond_grace = record(ORIGIN + 3_001, 999.0, 100.0);
    let mut accumulator = GpuTelemetryAccumulator::new();
    for sample in [
        &opening,
        &start,
        &request_end,
        &phase_end,
        &closing,
        &beyond_grace,
    ] {
        accumulator.ingest_record(sample);
    }
    accumulator.set_phase_boundary(
        GpuPhaseBoundary::new(
            snapshot(ORIGIN + 900, opening),
            snapshot(ORIGIN + 2_500, phase_end),
        )
        .unwrap()
        .with_energy_grace_ns(1_000)
        .unwrap()
        .with_gauge_window(ORIGIN + 900, ORIGIN + 2_600),
    );
    let clock = Rc::new(SimClock::new());
    let gpu = GpuTelemetryRun::from_accumulator_for_test(clock, accumulator, 1_000);
    let directory = tempfile::tempdir().unwrap();
    let request = phase_export_plan(directory.path());
    let mut metrics = MetricsAccumulator::with_config(MetricsConfig::default());
    let summaries = summarize_run_metrics(
        &mut metrics,
        Some(&gpu),
        None,
        None,
        &request,
        &MetricsConfig::default(),
        false,
        ORIGIN,
        crate::kernel::phase_window::PhaseWindow {
            start_ns: Some(1_000),
            requests_end_ns: Some(2_000),
        },
        crate::kernel::phase_window::PhaseWindow::default(),
        None,
        None,
    )
    .unwrap();

    let summary = summaries.profiling_metrics;
    assert_eq!(
        summary.finite_value(MetricTagId::TotalGpuEnergy),
        Some(31_000_000.0),
        "strict pre-start baseline and request-end grace use the raw GPU clock"
    );
    assert_eq!(
        summary.finite_value(MetricTagId::TotalGpuPower),
        Some(15.0),
        "the power join closes at request end on that same clock"
    );
    let gauge = &summary.sidecar_metrics()["nvidia_power_usage"].series[0].stats;
    let aiperf_core::model::metrics::SidecarStats::Gauge(gauge) = gauge else {
        panic!("expected scheduled power gauge")
    };
    assert_eq!(
        gauge.avg.as_f64(),
        Some(55.0),
        "the scheduled opening and closing scrapes survive the seam"
    );
    let counter = &summary.sidecar_metrics()["nvidia_energy_consumption"].series[0].stats;
    let aiperf_core::model::metrics::SidecarStats::Counter { total, .. } = counter else {
        panic!("expected scheduled energy counter")
    };
    assert_eq!(total.as_f64(), Some(31.0));
}

/// The writer reads `captured` only for terminal-error grouping, whose
/// predicate matches exact-fold's retention: an error-only captured
/// subset must produce the same manifest error groups as the full
/// retained set.
#[test]
fn phase_export_error_groups_are_retention_mode_invariant() {
    use aiperf_core::model::exchange::measure::ErrorDetails;
    use aiperf_core::model::metrics::{Phase, RecordIngest};
    let record = |uuid: u128, errored: bool| {
        let mut ingest = RecordIngest::minimal(1, 2, Phase::Profiling);
        ingest.phase_index = Some(1);
        ingest.errored = errored;
        if errored {
            ingest.error_details = Some(ErrorDetails::other("injected"));
        }
        CapturedRecord {
            uuid: uuid::Uuid::from_u128(uuid),
            x_correlation_id: "retention-fixture".into(),
            output: aiperf_core::model::metrics::captured::CapturedModelOutput::default(),
            raw: None,
            ingest,
        }
    };
    let full = vec![record(1, false), record(2, true), record(3, true)];
    let errors_only: Vec<_> = full
        .iter()
        .filter(|record| record.ingest.errored)
        .cloned()
        .collect();
    let facts: Vec<crate::kernel::phase_window::PhaseWindowFact> = [
        lifecycle_stats(
            0,
            aiperf_workloads::timing::PhaseKind::Warmup,
            1_000,
            1_400,
            1_600,
        ),
        lifecycle_stats(
            1,
            aiperf_workloads::timing::PhaseKind::Profiling,
            2_000,
            2_500,
            2_900,
        ),
    ]
    .into_iter()
    .map(|stats| crate::kernel::phase_window::PhaseWindowFact::from_stats(&stats))
    .collect();
    let mut summaries = Vec::new();
    for captured in [&full, &errors_only] {
        let dir = tempfile::tempdir().unwrap();
        let request = phase_export_plan(dir.path());
        let (_, error) = write_phase_summary_exports_with_records(
            &request,
            &MetricsAccumulator::with_config(MetricsConfig::default()),
            PhaseExportContext {
                prefix_cache: None,
                branch_stats: None,
                captured,
                windows: &facts,
                run_origin_utc_ns: None,
                incomplete_phase: None,
            },
            None,
            None,
            None,
        )
        .unwrap();
        assert!(error.is_none());
        let manifest: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(dir.path().join("phase_manifest.json")).unwrap(),
        )
        .unwrap();
        summaries.push(manifest["phases"][1]["error_summary"].clone());
    }
    let retained = &summaries[0];
    let folded = &summaries[1];
    assert_eq!(
        folded, retained,
        "error grouping must not depend on retention"
    );
    assert_eq!(folded.as_array().unwrap().len(), 1, "{folded}");
    assert_eq!(folded[0]["count"].as_u64(), Some(2), "{folded}");
}

/// The concrete identity of one named test phase, as sidecar composition takes it.
fn identity(name: &str) -> PhaseIdentity {
    phase_identities(&[phase(name)], &[]).remove(0)
}

fn phase(name: &str) -> PhaseSpec {
    serde_json::from_value(serde_json::json!({
        "type": "concurrency",
        "name": name,
        "exclude_from_results": name != "profiling",
        "requests": 4,
        "concurrency": 2,
    }))
    .unwrap()
}

fn phase_export_plan(artifact_dir: &std::path::Path) -> NativeWorkloadPlan {
    let sidecars =
        aiperf_core::protocol::sidecar_input::BuiltinRunnerSidecarInputAdapterResolver::new()
            .prepare(&[])
            .unwrap();
    NativeWorkloadPlan {
        benchmark_id: "phase-export-failure".into(),
        random_seed: Some(7),
        planned_replay_traces: Default::default(),
        workers: 1,
        artifact_dir: artifact_dir.to_path_buf(),
        models: serde_json::from_value(serde_json::json!({
            "strategy": "round_robin", "items": [{"name": "fixture"}],
        }))
        .unwrap(),
        endpoint: aiperf_workloads::scheduling::endpoint_plan::CanonicalEndpointPlan::Prepared(
            Arc::new(Vec::new()),
        ),
        dataset: NativeDatasetPlan::PreparedLinear(
            aiperf_workloads::input::dataset_input::PreparedDatasetInput {
                dataset: Arc::new(
                    aiperf_workloads::dataset::Dataset::new(
                        Vec::new(),
                        Arc::new(
                            aiperf_core::segment_store::layered::LayeredSegmentStore::default(),
                        ),
                        Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
                        "sequential",
                        Default::default(),
                    )
                    .unwrap(),
                ),
                resident_endpoint_binding: None,
                detected_input_format: None,
                random_seed: Some(7),
                default_output_tokens: 1,
                skip_inputs_json: true,
                cache_bust_target: None,
                cache_bust_media_uuids: false,
                agentic_cache_bust_target: None,
                agentic_trees: Arc::default(),
                agentic_lanes: Arc::default(),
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
        phases: vec![phase("warmup"), phase("profiling")],
        authored_phase_indices: vec![Some(0), Some(1)],
        metrics: MetricsSpec::default(),
        live_stats_interval: std::time::Duration::from_secs(30),
        artifacts: Default::default(),
        export: Default::default(),
        sidecars: CanonicalSidecarPlan::Prepared(Arc::new(sidecars)),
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

#[test]
fn prefix_cache_phase_bundle_uses_authored_holes_not_execution_positions() {
    let dir = tempfile::tempdir().unwrap();
    let mut request = phase_export_plan(dir.path());
    request.phases = ["warmup", "profile-a", "profile-b"]
        .into_iter()
        .map(|name| {
            serde_json::from_value(serde_json::json!({
                "type": "concurrency", "name": name,
                "exclude_from_results": name == "warmup", "requests": 1, "concurrency": 1,
            }))
            .unwrap()
        })
        .collect();
    request.authored_phase_indices = vec![None, Some(2), Some(7)];
    let mut source = aiperf_workloads::scheduling::agentic_tree::test_support::source_fixture();
    source[0].turns[0].theoretical_prefix_cache_hit_blocks = 1;
    source[0].turns[0].theoretical_prefix_cache_total_blocks = 2;
    source[0].turns[1].theoretical_prefix_cache_hit_blocks = 90;
    source[0].turns[1].theoretical_prefix_cache_total_blocks = 100;
    let member = source[0].session_id.clone();
    let lookup = PrefixCacheLookup::from_trees(Arc::new(
        aiperf_workloads::scheduling::agentic_tree::build_tree_specs(&source).unwrap(),
    ))
    .unwrap()
    .unwrap();
    let mut totals = PrefixCacheTotals::default();
    let mut accumulator = MetricsAccumulator::with_config(MetricsConfig::default());
    let mut windows = Vec::new();
    for (execution, authored, turn, kind) in [
        (0, None, 0, PhaseKind::Warmup),
        (1, Some(2), 0, PhaseKind::Profiling),
        (2, Some(7), 1, PhaseKind::Profiling),
    ] {
        let start = execution as i64 * 1_000;
        let phase = if kind == PhaseKind::Warmup {
            MetricsPhase::Warmup
        } else {
            MetricsPhase::Profiling
        };
        let mut ingest = RecordIngest::minimal(start + 10, start + 20, phase);
        ingest.phase_index = authored;
        ingest.conversation_id = Some(member.clone());
        ingest.turn_index = turn;
        ingest.first_token_ns = Some(start + 11);
        ingest.last_content_ns = Some(start + 19);
        lookup.record_into(&mut totals, &ingest).unwrap();
        accumulator.process_record(&ingest);
        windows.push(crate::kernel::phase_window::PhaseWindowFact::from_stats(
            &lifecycle_stats(execution, kind, start, start + 30, start + 40),
        ));
    }
    let (_, error) = write_phase_summary_exports_with_records(
        &request,
        &accumulator,
        PhaseExportContext {
            incomplete_phase: None,
            prefix_cache: Some(&totals),
            branch_stats: None,
            captured: &[],
            windows: &windows,
            run_origin_utc_ns: None,
        },
        None,
        None,
        None,
    )
    .unwrap();
    assert!(error.is_none());
    for (name, hits, total, average) in [("profile-a", 1, 2, 50.0), ("profile-b", 90, 100, 90.0)] {
        let base = dir
            .path()
            .join(format!("phases/{name}/profile_export_aiperf"));
        let json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(base.with_extension("json")).unwrap())
                .unwrap();
        let metric = &json["theoretical_prefix_cache_hit"];
        assert_eq!(metric["count"], total);
        assert_eq!(metric["sum"], hits);
        assert_eq!(metric["avg"].as_f64(), Some(average));
        let csv = std::fs::read_to_string(base.with_extension("csv")).unwrap();
        let row = csv
            .lines()
            .find(|line| line.contains("Theoretical Prefix Cache Hit"))
            .unwrap();
        assert!(row.contains(&format!("{average:.2}")), "{row}");
    }
    assert!(!dir.path().join("phases/warmup").exists());
    let manifest: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(dir.path().join("phase_manifest.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(manifest["phases"][0]["phase_index"], 2);
    assert_eq!(manifest["phases"][1]["phase_index"], 7);
}

#[test]
fn phase_error_artifacts_are_completion_ordered_across_retention_and_shards() {
    use aiperf_core::model::exchange::measure::ErrorDetails;
    use aiperf_core::model::metrics::captured::CapturedModelOutput;

    let mut records = Vec::new();
    let mut windows = Vec::new();
    for phase_index in 0..2 {
        let start = phase_index as i64 * 10_000_000;
        let phase = if phase_index == 0 {
            MetricsPhase::Warmup
        } else {
            MetricsPhase::Profiling
        };
        // Vector order is late-z, early-z, b, a; dispatch-ordinal order is
        // late-z, early-z, a, b. Completion order starts a, b (same end,
        // ordinal wins despite opposing UUIDs), then early-z.
        for (uuid, ordinal, end, message, cause) in [
            (1, 0, 900_000, "z", "late"),
            (2, 1, 200_000, "z", "early"),
            (3, 3, 100_000, "b", "b-root"),
            (10, 2, 100_000, "a", "a-root"),
        ] {
            let mut ingest = RecordIngest::minimal(start, start + end, phase);
            ingest.phase_index = Some(phase_index);
            ingest.phase_name = Some(
                if phase_index == 0 {
                    "warmup"
                } else {
                    "profiling"
                }
                .into(),
            );
            ingest.request_index = Some(records.len());
            ingest.global_dispatch_index = Some(phase_index * 6 + ordinal);
            ingest.errored = true;
            let mut error = ErrorDetails::other(message);
            error.cause = Some(cause.into());
            error.cause_chain = Some(vec![cause.into()]);
            ingest.error_details = Some(error);
            records.push(CapturedRecord {
                uuid: uuid::Uuid::from_u128(uuid + phase_index as u128 * 100),
                x_correlation_id: "phase-error-fixture".into(),
                output: CapturedModelOutput::default(),
                raw: None,
                ingest,
            });
        }
        let mut cancellation = records.last().unwrap().clone();
        cancellation.uuid = uuid::Uuid::from_u128(40 + phase_index as u128 * 100);
        cancellation.ingest.request_index = Some(records.len());
        cancellation.ingest.global_dispatch_index = Some(phase_index * 6 + 4);
        cancellation.ingest.end_ns = start + 300_000;
        cancellation.ingest.errored = false;
        cancellation.ingest.canceled = true;
        cancellation.ingest.error_details = None;
        records.push(cancellation);
        let mut ingest = RecordIngest::minimal(start, start + 1_000_000, phase);
        ingest.phase_index = Some(phase_index);
        ingest.request_index = Some(records.len());
        ingest.global_dispatch_index = Some(phase_index * 6 + 5);
        ingest.last_content_ns = Some(start + 500_000);
        ingest.first_token_ns = Some(start + 100_000);
        ingest.second_token_ns = Some(start + 200_000);
        ingest.last_token_ns = Some(start + 500_000);
        ingest.token_frame_count = 3;
        ingest.gaps_ns = vec![100_000, 300_000];
        records.push(CapturedRecord {
            uuid: uuid::Uuid::from_u128(50 + phase_index as u128 * 100),
            x_correlation_id: "success-fixture".into(),
            output: CapturedModelOutput::default(),
            raw: None,
            ingest,
        });
        windows.push(crate::kernel::phase_window::PhaseWindowFact {
            phase_index,
            phase_id: format!("phase-{phase_index}"),
            is_profiling: phase_index == 1,
            was_cancelled: false,
            sent_end_ns: None,
            window: crate::kernel::phase_window::PhaseWindow {
                start_ns: Some(start),
                requests_end_ns: Some(start + 1_000_000),
            },
        });
    }

    for record in &mut records {
        record.ingest.admit_ns = Some(record.ingest.start_ns);
        record.ingest.http.agentx_metadata_end_offset_ns = Some(if record.ingest.errored {
            0
        } else if record.ingest.canceled {
            250_000
        } else {
            500_000
        });
    }

    let turn_for = |record: &CapturedRecord| TurnToSend {
        cache_bust: None,
        is_spawn: false,
        credit_phase: aiperf_core::model::exchange::credit::CreditPhase::Profiling,
        uuid: record.uuid,
        effective_model: None,
        conversation_id: "phase-error-fixture".into(),
        x_correlation_id: record.x_correlation_id.clone(),
        request_correlation_id: "request".into(),
        turn_index: 0,
        num_turns: 1,
        input_length: 1,
        input_tokens: Some(1),
        max_output_tokens: 1,
        max_output_tokens_authored: true,
        messages: Vec::new(),
        request_body: None,
        request_headers: Default::default(),
        request_parameters: Default::default(),
        endpoint_path: None,
        endpoint: aiperf_core::model::exchange::credit::TurnEndpoint::Prepared(
            aiperf_core::model::exchange::credit::PreparedEndpointReference {
                key: aiperf_core::model::exchange::endpoint_models::EndpointKey::from_index(0),
                endpoint_id: aiperf_core::registry::EndpointId::new("kserve_v2_infer").unwrap(),
            },
        ),
        streaming: false,
        audio_duration_seconds: None,
        image_count: None,
        num_choices: None,
        timestamp_ms: None,
        delay_ms: None,
        trace_hash_ids: None,
        raw_token_ids: None,
        data_policy: aiperf_core::model::exchange::credit::TurnDataPolicy::ordinary(),
        response_capture: aiperf_core::model::exchange::transport::ResponseCapture::Auto,
        cancel_after_ns: None,
        url_index: None,
        deferred_body: false,
        session: aiperf_core::dispatch::turn::SampledSession {
            conversation_id: "phase-error-fixture".into(),
            x_correlation_id: record.x_correlation_id.clone(),
            backend: Rc::new(aiperf_workloads::multiturn::AuthoredTurnBackend {
                planned_turns: 1,
                is_owner_managed: false,
            }),
        },
        generate: None,
        source_kind: None,
        replay_source: None,
        agent_depth: 0,
        parent_correlation_id: None,
        root_correlation_id: None,
        accounting: aiperf_core::model::exchange::credit::TurnAccounting::Session,
        cache_bust_marker: None,
        cache_bust_target: None,
        outside_slice: false,
        slice_lane: None,
        output_token_limit_override: None,
        current_turn_boundary: None,
    };
    for mode in [
        "completion-sorted-retained",
        "single-fold",
        "two-shard-fold",
        "retained",
        "reversed-shards",
        "sketch-shards",
        "three-shard-sketch",
    ] {
        let dir = tempfile::tempdir().unwrap();
        let request = phase_export_plan(dir.path());
        let sketch = matches!(mode, "sketch-shards" | "three-shard-sketch");
        let config = MetricsConfig {
            storage_mode: if sketch {
                aiperf_core::model::metrics::MetricsStorageMode::Sketch { compression: 500.0 }
            } else {
                aiperf_core::model::metrics::MetricsStorageMode::Exact
            },
            ..MetricsConfig::default()
        };
        let mut accumulator = MetricsAccumulator::with_config(config.clone());
        let mut captured = records.clone();
        if mode == "completion-sorted-retained" {
            captured.sort_by_key(|r| (r.ingest.end_ns, r.ingest.global_dispatch_index, r.uuid));
        }
        if !matches!(mode, "retained" | "completion-sorted-retained") {
            let shard_count = match mode {
                "single-fold" => 1,
                "three-shard-sketch" => 3,
                _ => 2,
            };
            let mut shards = (0..shard_count)
                .map(|shard| {
                    let capture = crate::capture::execute::capture::RunCapture::from_policy(
                        Rc::new(SimClock::new()),
                        0,
                        config.clone(),
                        crate::capture::execute::capture_service::RunCapturePolicy {
                            is_raw_enabled: false,
                            needs_live_record: false,
                            needs_adaptive_record: false,
                            is_exact_fold: !sketch,
                            drops_agentic_overflow_records: false,
                        },
                        Rc::new(
                            aiperf_core::model::distributed::issuance::DistributedAutonomousIssuer::new(
                                aiperf_core::model::distributed::ModuloWorkerGroupPartition::new(
                                    shard as u32,
                                    shard_count as u32,
                                )
                                .unwrap(),
                            ),
                        ),
                        HashMap::from([("profiling".to_owned(), 6)]),
                    );
                    let mut issued = records
                        .iter()
                        .filter(|record| {
                            record.ingest.global_dispatch_index.unwrap() % shard_count == shard
                        })
                        .collect::<Vec<_>>();
                    issued.sort_by_key(|record| record.ingest.global_dispatch_index);
                    // Begin every turn in issuance order, before any completion.
                    // No worker record supplies a global key to fold settlement.
                    for record in &issued {
                        capture.begin(&turn_for(record));
                    }
                    for (local, record) in issued.iter().enumerate().rev() {
                        let mut ingest = record.ingest.clone();
                        let expected_ordinal = ingest.global_dispatch_index.take().unwrap();
                        ingest.request_index = Some(local);
                        let phase = ingest.phase;
                        let phase_index = ingest.phase_index.unwrap();
                        let identity = aiperf_workloads::scheduling::phase_identity::PhaseIdentity {
                            phase_index,
                            authored_phase_index: Some(phase_index),
                            phase_name: if phase_index == 0 {
                                "warmup"
                            } else {
                                "profiling"
                            }
                            .into(),
                            phase_kind: if phase_index == 0 {
                                PhaseKind::Warmup
                            } else {
                                PhaseKind::Profiling
                            },
                            profiling_index: (phase_index == 1).then_some(0),
                        };
                        let credit = aiperf_core::model::exchange::credit::IssuedCredit::new(
                            ((expected_ordinal % 6) / shard_count) as u64,
                            record.ingest.start_ns,
                            record.uuid,
                            "phase-error-fixture".into(),
                            record.x_correlation_id.clone(),
                            "request".into(),
                            0,
                            1,
                            1,
                            Some(1),
                            1,
                            None,
                            None,
                            0,
                            None,
                            None,
                            aiperf_core::model::exchange::credit::TurnAccounting::Session,
                        );
                        let row =
                            (!sketch).then(|| capture.take_fold_ordinal(record.uuid).unwrap());
                        capture
                            .fold_streaming(ingest, phase, &identity, true, row, &credit)
                            .unwrap();
                    }
                    let (accumulator, errored) = capture.take_streamed();
                    for error in &errored {
                        let issued_record =
                            records.iter().find(|r| r.uuid == error.uuid).unwrap();
                        assert_eq!(
                            error.ingest.global_dispatch_index,
                            issued_record.ingest.global_dispatch_index,
                            "{mode}: issuance, not the worker, supplies the global error key"
                        );
                    }
                    crate::capture::execute::capture_service::processors::ShardRecords::Folded {
                        accumulator: Box::new(accumulator),
                        errored,
                    }
                })
                .collect::<Vec<_>>();
            if mode == "reversed-shards" {
                shards.reverse();
            }
            let mut shards = shards.into_iter();
            let mut combined = shards.next().unwrap();
            for other in shards {
                combined.absorb(other).unwrap();
            }
            let crate::capture::execute::capture_service::processors::ShardRecords::Folded {
                accumulator: folded,
                errored,
            } = combined
            else {
                panic!("unexpected test case")
            };
            let mut borrowed_control = MetricsAccumulator::with_config(config.clone());
            borrowed_control.set_warns_osl_mismatch(true);
            borrowed_control.merge(&folded).unwrap();
            let start_buffer = folded.column_store().start_ns().as_ptr();
            captured = consume_shard_records(
                crate::capture::execute::capture_service::processors::ShardRecords::Folded {
                    accumulator: folded,
                    errored,
                },
                &mut accumulator,
            );
            assert!(accumulator.warns_osl_mismatch(), "{mode}");
            if !sketch {
                assert!(!accumulator.column_store().start_ns().is_empty());
                assert_eq!(accumulator.column_store().start_ns().as_ptr(), start_buffer);
            }
            assert_eq!(
                accumulator.network_rtt_by_worker_group(),
                borrowed_control.network_rtt_by_worker_group()
            );
            assert_eq!(
                accumulator.error_summary().iter().collect::<Vec<_>>(),
                borrowed_control.error_summary().iter().collect::<Vec<_>>()
            );
            for (index, phase) in [MetricsPhase::Warmup, MetricsPhase::Profiling]
                .into_iter()
                .enumerate()
            {
                let context = ExportContext {
                    start_ns: windows[index].window.start_ns,
                    end_ns: windows[index].window.requests_end_ns,
                    phase: Some(phase),
                    phase_index: Some(index),
                };
                let adopted = accumulator.export_results(&context);
                let copied = borrowed_control.export_results(&context);
                assert_eq!(adopted, copied, "{mode}: adopted phase {index}");
                let reference = adopted
                    .agentx_effective_latency()
                    .unwrap_or_else(|| panic!("{mode}: adopted phase {index} reference"));
                let distribution = reference.distribution().unwrap_or_else(|| {
                    panic!("{mode}: adopted phase {index} reference distribution")
                });
                assert_eq!(distribution.count, 6, "{mode}/{index}");
                assert_eq!(
                    distribution.avg,
                    aiperf_core::model::metrics::MetricValue::Finite(0.125),
                    "{mode}/{index}"
                );
            }
        } else {
            captured = consume_shard_records(
                crate::capture::execute::capture_service::processors::ShardRecords::Retained(
                    captured,
                ),
                &mut accumulator,
            );
            if mode == "completion-sorted-retained" {
                captured.retain(|record| {
                    (record.ingest.errored || record.ingest.canceled)
                        && !record.ingest.context_overflow_skip
                });
            }
        }
        // Run-level grouping already supplies the expected completion-order baseline.
        let expected = group_record_errors(&captured);
        assert_eq!(
            expected
                .iter()
                .take(3)
                .map(|e| e.message.as_str())
                .collect::<Vec<_>>(),
            ["a", "b", "z"]
        );
        assert_eq!(expected[2].cause.as_deref(), Some("early"));
        assert_eq!(expected.len(), 4);
        assert_eq!(expected[3].code, Some(499));
        let (_, error) = write_phase_summary_exports_with_records(
            &request,
            &accumulator,
            PhaseExportContext {
                prefix_cache: None,
                branch_stats: None,
                captured: &captured,
                windows: &windows,
                run_origin_utc_ns: Some(1_000_000_000),
                incomplete_phase: None,
            },
            None,
            None,
            None,
        )
        .unwrap();
        assert!(error.is_none());
        let read = |path| {
            serde_json::from_slice::<serde_json::Value>(&std::fs::read(path).unwrap()).unwrap()
        };
        let manifest = read(dir.path().join("phase_manifest.json"));
        for (index, name) in ["warmup", "profiling"].iter().enumerate() {
            let summary = read(
                dir.path()
                    .join(format!("phases/{name}/profile_export_aiperf.json")),
            );
            for errors in [
                &manifest["phases"][index]["error_summary"],
                &summary["error_summary"],
            ] {
                let groups = errors.as_array().unwrap();
                assert_eq!(
                    groups
                        .iter()
                        .take(3)
                        .map(|e| e["error_details"]["message"].as_str().unwrap())
                        .collect::<Vec<_>>(),
                    ["a", "b", "z"],
                    "{mode}/{name}"
                );
                assert_eq!(groups.len(), 4, "{mode}/{name}");
                assert_eq!(groups[3]["count"], 1, "{mode}/{name}");
                assert_eq!(groups[3]["error_details"]["code"], 499, "{mode}/{name}");
                assert_eq!(
                    groups[3]["error_details"]["type"], "RequestCancellationError",
                    "{mode}/{name}"
                );
                assert_eq!(groups[2]["count"], 2, "{mode}/{name}");
                assert_eq!(
                    groups[2]["error_details"]["cause"], "early",
                    "{mode}/{name}"
                );
                assert_eq!(
                    groups[2]["error_details"]["cause_chain"],
                    serde_json::json!(["early"]),
                    "{mode}/{name}"
                );
            }
        }
    }
}

#[test]
fn partial_phase_exports_keep_prior_complete_failed_incomplete_and_unstarted_absent() {
    use aiperf_results::report::model::exporter::Exporter;
    for failed_has_record in [false, true] {
        for retain_records in [false, true] {
            let dir = tempfile::tempdir().unwrap();
            let mut request = phase_export_plan(dir.path());
            request.phases = ["prior", "failed", "unstarted"]
                .into_iter()
                .map(|name| {
                    serde_json::from_value(serde_json::json!({
                        "type": "concurrency", "name": name,
                        "exclude_from_results": false, "requests": 4, "concurrency": 2,
                    }))
                    .unwrap()
                })
                .collect();
            request.authored_phase_indices = vec![Some(0), Some(1), Some(2)];
            let config = MetricsConfig::default();
            let mut accumulator = MetricsAccumulator::with_config(config.clone());
            let captured =
                (0..=usize::from(failed_has_record))
                    .map(|index| {
                        let start = index as i64 * 10;
                        let mut ingest = RecordIngest {
                            phase_index: Some(index),
                            phase_name: Some(request.phases[index].common().name.clone()),
                            phase_kind: Some("profiling".into()),
                            profiling_index: Some(index),
                            last_content_ns: Some(start + 2),
                            ..RecordIngest::minimal(start + 1, start + 2, MetricsPhase::Profiling)
                        };
                        ingest.dimensions.model = Some("fixture".into());
                        assert_eq!(ingest.phase, metrics_phase(&request.phases[index]).unwrap());
                        accumulator.process_record(&ingest);
                        CapturedRecord {
                        uuid: uuid::Uuid::from_u128(index as u128 + 1),
                        x_correlation_id: format!("phase-{index}:completed"),
                        output:
                            aiperf_core::model::metrics::captured::CapturedModelOutput::from_parts(
                                "completed",
                                None,
                            ),
                        raw: Some(aiperf_core::model::metrics::captured::CapturedHttpExchange {
                            request_payload: bytes::Bytes::from_static(b"{\"model\":\"fixture\"}"),
                            record: aiperf_core::model::exchange::measure::RequestRecord {
                                status: Some(200),
                                start_ns: start + 1,
                                end_ns: Some(start + 2),
                                responses: vec![
                                    aiperf_core::model::exchange::measure::Response::Text(
                                        aiperf_core::model::exchange::measure::TextResponse {
                                            perf_ns: start + 2,
                                            text: "{\"text\":\"completed\"}".into(),
                                            body: bytes::Bytes::from_static(
                                                b"{\"text\":\"completed\"}",
                                            ),
                                            content_type: Some("application/json".into()),
                                        },
                                    ),
                                ],
                                ..Default::default()
                            },
                        }),
                        ingest,
                    }
                    })
                    .collect::<Vec<_>>();
            let raw_path = dir.path().join("raw.jsonl");
            aiperf_results::records::write_raw_records_jsonl(
                &raw_path,
                &captured,
                aiperf_core::model::report::profile_contract::ProfileArtifactContract::Native,
                &aiperf_results::records::OutputsWallClock::Virtual,
            )
            .unwrap();
            let facts = [
                lifecycle_stats(0, aiperf_workloads::timing::PhaseKind::Profiling, 0, 5, 9),
                lifecycle_stats(
                    1,
                    aiperf_workloads::timing::PhaseKind::Profiling,
                    10,
                    15,
                    19,
                ),
            ]
            .into_iter()
            .map(|mut stats| {
                stats.phase_id = request.phases[stats.phase_index].common().name.clone();
                crate::kernel::phase_window::PhaseWindowFact::from_stats(&stats)
            })
            .collect::<Vec<_>>();
            // The snapshot can truthfully say Completed before finalize fails.
            // The typed failure's authored index, not that reason or name, qualifies B.
            let retained = if retain_records {
                captured.as_slice()
            } else {
                &[]
            };
            let row_dimensions = captured
                .iter()
                .take(2)
                .map(|record| {
                    let ingest = &record.ingest;
                    (
                        ingest.phase,
                        ingest.phase_index,
                        ingest.phase_name.as_deref(),
                        ingest.phase_kind.as_deref(),
                        ingest.profiling_index,
                        ingest.dimensions.model.as_deref(),
                        ingest.dimensions.endpoint_url.as_deref(),
                        ingest.start_ns,
                        ingest.end_ns,
                    )
                })
                .collect::<Vec<_>>();
            for fact in &facts {
                let phase = &request.phases[fact.phase_index];
                let role = metrics_phase(phase).unwrap();
                let scoped = accumulator.export_results(&ExportContext {
                    start_ns: fact.window.start_ns,
                    end_ns: fact.window.requests_end_ns,
                    phase: Some(role),
                    phase_index: Some(fact.phase_index),
                });
                let count = scoped.finite_value(MetricTagId::RequestCount);
                eprintln!(
                    "partial-phase fixture failed_has_record={failed_has_record} folded={} phase_index={} name={:?} role={role:?} fact_name={:?} fact_profiling={} bounds={:?} rows={row_dimensions:?} request_count={count:?} request_latency={:?}",
                    !retain_records,
                    fact.phase_index,
                    phase.common().name,
                    fact.phase_id,
                    fact.is_profiling,
                    (fact.window.start_ns, fact.window.requests_end_ns),
                    scoped.finite_value(MetricTagId::RequestLatency),
                );
                assert_eq!(role, MetricsPhase::Profiling);
                assert!(fact.is_profiling);
                assert_eq!(fact.phase_id, phase.common().name);
                let expected = (fact.phase_index == 0 || failed_has_record).then_some(1.0);
                assert_eq!(
                    count, expected,
                    "exact phase context must retain its real population"
                );
                if expected.is_some() {
                    let scoped_report = NativeReport::from_outcome(&scoped, &RunOutcome::default());
                    let count_entry = scoped_report
                        .metrics
                        .get(MetricTagId::RequestCount.as_str())
                        .expect("selected phase count reaches report input");
                    assert!(
                        matches!(
                            aiperf_core::model::report::report_output::summary_series(
                                &count_entry.series
                            ),
                            aiperf_core::model::report::report_output::SummarySeries::Selected(_)
                        ),
                        "phase count needs a unique aggregate: {count_entry:?}"
                    );
                }
            }
            let (_, error) = write_phase_summary_exports_with_records(
                &request,
                &accumulator,
                PhaseExportContext {
                    prefix_cache: None,
                    branch_stats: None,
                    captured: retained,
                    windows: &facts,
                    run_origin_utc_ns: None,
                    incomplete_phase: Some((1, "second node refused")),
                },
                None,
                None,
                None,
            )
            .unwrap();
            assert!(error.is_none());
            let summary = accumulator.summarize();
            let root_count = summary.finite_value(MetricTagId::RequestCount);
            eprintln!(
                "partial-phase fixture failed_has_record={failed_has_record} folded={} root_request_count={root_count:?} root_request_latency={:?}",
                !retain_records,
                summary.finite_value(MetricTagId::RequestLatency),
            );
            assert_eq!(
                root_count,
                Some(captured.len() as f64),
                "actual ingestion count before report projection"
            );
            let mut report = NativeReport::from_outcome(&summary, &RunOutcome::default());
            let count_entry = report
                .metrics
                .get(MetricTagId::RequestCount.as_str())
                .expect("ingested request count reaches the native report");
            assert!(
                matches!(
                    aiperf_core::model::report::report_output::summary_series(&count_entry.series),
                    aiperf_core::model::report::report_output::SummarySeries::Selected(_)
                ),
                "request count needs a unique exportable aggregate: {count_entry:?}"
            );
            report.summary.incomplete_reason = Some("second node refused".into());
            let mut export = request.export.clone();
            export.genai_perf.enabled = true;
            export.genai_perf.json = true;
            aiperf_results::export::genai_perf::GenaiPerfV1Exporter
                .export(&report, dir.path(), &export)
                .unwrap();
            let read = |path| {
                serde_json::from_slice::<serde_json::Value>(&std::fs::read(path).unwrap()).unwrap()
            };
            let root = read(dir.path().join("profile_export_aiperf.json"));
            assert_eq!(root["is_complete"], false);
            assert_eq!(root["incomplete_reason"], "second node refused");
            assert_eq!(
                root["request_count"]["avg"],
                captured.len() as f64,
                "{root}"
            );
            let prior = read(dir.path().join("phases/prior/profile_export_aiperf.json"));
            let failed = read(dir.path().join("phases/failed/profile_export_aiperf.json"));
            assert_eq!(prior["is_complete"], true);
            assert!(prior.get("incomplete_reason").is_none());
            assert_eq!(prior["request_count"]["avg"], 1.0, "{prior}");
            assert_eq!(failed["is_complete"], false);
            assert_eq!(failed["incomplete_reason"], "second node refused");
            let manifest = read(dir.path().join("phase_manifest.json"));
            assert_eq!(manifest["phases"].as_array().unwrap().len(), 2);
            assert_eq!(manifest["phases"][0]["successful_request_count"], 1);
            assert_eq!(
                manifest["phases"][1]["successful_request_count"],
                usize::from(failed_has_record)
            );
            assert!(!dir.path().join("phases/unstarted").exists());
            assert!(!dir.path().join(".aiperf_results_ready.json").exists());
            let raw = std::fs::read_to_string(raw_path).unwrap();
            assert_eq!(raw.lines().count(), captured.len());
            for (line, record) in raw.lines().zip(&captured) {
                let value: serde_json::Value = serde_json::from_str(line).unwrap();
                assert!(line.contains(&record.uuid.to_string()));
                assert_eq!(value["status"], 200);
            }
        }
    }
}

#[test]
fn phase_export_failures_preserve_counts_continue_artifacts_and_write_manifest() {
    for directory_failure in [true, false] {
        let dir = tempfile::tempdir().unwrap();
        let request = phase_export_plan(dir.path());
        let warmup_dir = dir.path().join("phases/warmup");
        std::fs::create_dir_all(warmup_dir.parent().unwrap()).unwrap();
        if directory_failure {
            std::fs::write(&warmup_dir, "blocks phase directory").unwrap();
        } else {
            std::fs::create_dir_all(warmup_dir.join("profile_export_aiperf.json")).unwrap();
        }
        let mut accumulator = MetricsAccumulator::with_config(MetricsConfig::default());
        let mut windows = Vec::new();
        for index in 0..2 {
            let start = index as i64 * 10_000_000;
            let metrics_phase = if index == 0 {
                MetricsPhase::Warmup
            } else {
                MetricsPhase::Profiling
            };
            accumulator.process_record(&RecordIngest {
                phase_index: Some(index),
                last_content_ns: Some(start + 500_000),
                ..RecordIngest::minimal(start, start + 1_000_000, metrics_phase)
            });
            windows.push(crate::kernel::phase_window::PhaseWindowFact {
                phase_index: index,
                phase_id: format!("phase-{index}"),
                is_profiling: index == 1,
                was_cancelled: index == 0,
                sent_end_ns: None,
                window: crate::kernel::phase_window::PhaseWindow {
                    start_ns: Some(start),
                    requests_end_ns: Some(start + 1_000_000),
                },
            });
        }
        let (records, error) = write_phase_summary_exports_with_records(
            &request,
            &accumulator,
            PhaseExportContext {
                prefix_cache: None,
                branch_stats: None,
                captured: &[],
                windows: &windows,
                run_origin_utc_ns: Some(1_000_000_000),
                incomplete_phase: None,
            },
            None,
            None,
            None,
        )
        .unwrap();
        assert!(
            records.is_some(),
            "a write failure must not discard computed phase records"
        );
        let error = error.expect("the phase artifact write failure is retained");
        assert!(format!("{error:#}").contains("warmup"), "{error:#}");
        let manifest: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.path().join("phase_manifest.json")).unwrap())
                .unwrap();
        let phases = manifest["phases"].as_array().unwrap();
        assert_eq!(phases.len(), 2);
        assert_eq!(phases[0]["successful_request_count"], 1);
        assert_eq!(phases[0]["total_request_count"], 1);
        assert_eq!(phases[0]["was_cancelled"], true);
        assert_eq!(phases[0]["start_ns"], 1_000_000_000);
        assert!(phases[0].get("metrics_json").is_none());
        if directory_failure {
            assert!(phases[0].get("metrics_csv").is_none());
        } else {
            assert_eq!(
                phases[0]["metrics_csv"],
                "phases/warmup/profile_export_aiperf.csv"
            );
            assert!(warmup_dir.join("profile_export_aiperf.csv").is_file());
        }
        assert_eq!(phases[1]["profiling_index"], 0);
        assert_eq!(phases[1]["successful_request_count"], 1);
        for key in ["metrics_json", "metrics_csv"] {
            let path = phases[1][key].as_str().unwrap();
            assert!(dir.path().join(path).is_file());
        }
    }
}

fn server_metrics_spec() -> ServerMetricsSpec {
    serde_json::from_value(serde_json::json!({
        "collection_interval_ns": 1_000_000,
        "reachability_timeout_ns": 1_000_000,
        "urls": ["http://localhost:9400/metrics"],
        "formats": [],
    }))
    .unwrap()
}

fn server_metrics_run(clock: Rc<dyn Clock>) -> ServerMetricsRun {
    ServerMetricsRun::new(&server_metrics_spec(), clock, None, None).unwrap()
}

fn network_latency_run(clock: Rc<dyn Clock>) -> NetworkLatencyRun {
    let spec: NetworkLatencySpec = serde_json::from_value(serde_json::json!({
        "probe": {
            "ping_interval_ns": 1_000_000,
            "connect_timeout_ns": 1_000_000,
            "complete_topup_timeout_ns": 1_000_000,
            "min_successful_samples": 1,
            "records_path": "network_latency.jsonl",
        }
    }))
    .unwrap();
    NetworkLatencyRun::new(
        "bench-id",
        &spec,
        std::slice::from_ref(&"http://localhost:8000".to_string()),
        clock,
    )
    .unwrap()
}

fn resources(
    server_metrics: Option<ServerMetricsRun>,
    network_latency: Option<NetworkLatencyRun>,
) -> PreparedNativeSidecarResources {
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    PreparedNativeSidecarResources {
        output_worker: None,
        shard_artifacts: Default::default(),
        results_root: None,
        real_clock_anchor: RealClockAnchor::now(),
        run_utc_anchor: None,
        clock,
        content_server: None,
        gpu_telemetry: None,
        network_latency,
        server_metrics,
        request_checkpoint: None,
        server_profiler: None,
        #[cfg(feature = "otel")]
        native_otel: None,
        #[cfg(feature = "mlflow")]
        native_mlflow: None,
        gpu_records_path: None,
        network_latency_records_path: None,
        server_metrics_jsonl_path: None,
        server_metrics_history_path: PathBuf::new(),
        stream_server_metrics_history: false,
        server_metrics_parquet_wire_path: None,
        media_handle: None,
        media_record_sender: None,
        #[cfg(feature = "distributed")]
        media_records_path: None,
    }
}

#[tokio::test]
async fn fatal_abort_removes_parquet_wire_only_when_not_preserved() {
    for preserve_wire in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let wire = dir.path().join(".aiperf-server-metrics-parquet-wire.jsonl");
        std::fs::write(&wire, b"private wire\n").unwrap();
        let mut request = phase_export_plan(dir.path());
        request.export.parquet.enabled = true;
        request.export.parquet.preserve_wire = preserve_wire;
        request.export.server_metrics.json = true;
        let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
        let mut sidecars = resources(Some(server_metrics_run(clock)), None);
        sidecars.server_metrics_parquet_wire_path = Some(wire.clone());
        let abort = aiperf_workloads::scheduled_phase::runtime::ProfileCancelAbort {
            reason: "test_abort",
            reason_detail: "fatal abort cleanup fixture".to_owned(),
        };
        let result =
            finalize_abort_sidecars::<()>(Err(anyhow::anyhow!(abort)), &request, &mut sidecars)
                .await;
        assert!(result.is_err(), "the fatal abort must remain authoritative");
        assert_eq!(
            wire.exists(),
            preserve_wire,
            "preserve_wire={preserve_wire}: local abort cleanup must not delete a worker's controller input"
        );
    }
}

#[tokio::test]
async fn real_collector_cancellation_reaches_the_distributed_warmup_sidecar() {
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let sidecars = resources(Some(server_metrics_run(clock)), None);
    let cancellation = aiperf_core::clock::cancellation::RunCancellation::new();
    observe_server_metrics_cancellation(&sidecars, Some(&cancellation));
    cancellation.cancel();

    let sidecar = sidecars
        .server_metrics
        .as_ref()
        .expect("real collector")
        .distributed_warmup_boundary_sidecar("warmup".to_owned());
    sidecar
        .start()
        .await
        .expect("cancellation skips START before requiring controller transport");
}

#[test]
fn compose_phase_sidecars_empty_when_no_resources() {
    let sidecars = resources(None, None);
    assert!(
        compose_phase_sidecars(
            &phase("warmup"),
            &identity("warmup"),
            false,
            &sidecars,
            None,
            None,
        )
        .unwrap()
        .is_empty(),
        "no configured resources composes to no warmup sidecars"
    );
    assert!(
        compose_phase_sidecars(
            &phase("profiling"),
            &identity("profiling"),
            true,
            &sidecars,
            None,
            None,
        )
        .unwrap()
        .is_empty(),
        "no configured resources composes to no profiling sidecars"
    );
}

#[test]
fn compose_phase_sidecars_gates_profiling_only_resources_out_of_warmup() {
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    // Both server metrics (every phase) and network-latency calibration
    // (profiling only) are configured.
    let sidecars = resources(
        Some(server_metrics_run(clock.clone())),
        Some(network_latency_run(clock)),
    );

    // Local warmup runs server metrics only — the profiling-only network probe
    // and distributed controller acknowledgement are both excluded even though
    // server metrics are configured and stock CLI startup registers hooks.
    let warmup = compose_phase_sidecars(
        &phase("warmup"),
        &identity("warmup"),
        false,
        &sidecars,
        Some(&server_metrics_spec()),
        None,
    )
    .unwrap();
    assert_eq!(
        warmup.len(),
        1,
        "local warmup composes server metrics only, without a controller gate"
    );

    // Profiling adds the network-latency calibration on top of server metrics.
    let profiling = compose_phase_sidecars(
        &phase("profiling"),
        &identity("profiling"),
        true,
        &sidecars,
        None,
        None,
    )
    .unwrap();
    assert_eq!(
        profiling.len(),
        2,
        "profiling composes server metrics plus the network-latency probe"
    );
}

#[derive(Clone, Debug, Default)]
struct ProfilerOrderHttp {
    events: Rc<std::cell::RefCell<Vec<String>>>,
}

impl crate::endpoint_control::EndpointControlHttpProvider for ProfilerOrderHttp {
    fn prepare(
        &self,
        _profile: crate::endpoint_control::ValidatedEndpointControlProfile,
    ) -> Result<
        Rc<dyn crate::endpoint_control::EndpointControlHttp>,
        crate::endpoint_control::EndpointControlPrepareError,
    > {
        Ok(Rc::new(self.clone()))
    }
}

#[async_trait::async_trait(?Send)]
impl crate::endpoint_control::EndpointControlHttp for ProfilerOrderHttp {
    async fn execute(
        &self,
        request: crate::endpoint_control::EndpointControlRequest,
        _absolute_deadline_ns: i64,
        _cancellation: crate::endpoint_control::LocalCancellationSignal,
    ) -> Result<
        crate::endpoint_control::EndpointControlResponse,
        crate::endpoint_control::EndpointControlHttpError,
    > {
        self.events.borrow_mut().push(request.path);
        Ok(crate::endpoint_control::EndpointControlResponse {
            status: 204,
            headers: Default::default(),
            encoded_body: Default::default(),
            timings: Default::default(),
        })
    }
}

#[tokio::test(flavor = "current_thread")]
async fn profiler_phase_order_excludes_warmup_and_restarts_after_each_boundary() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::profiler_phase_order_excludes_warmup_and_restarts_after_each_boundary"
        ),
        &[
            ("AIPERF_WORKER_GROUP_ID", None),
            ("AIPERF_WORKER_GROUP_COUNT", None),
        ],
    ) {
        return;
    }
    for sharded in [false, true] {
        let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
        let http = ProfilerOrderHttp::default();
        let profile = aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2 {
            profile_id: "default".into(),
            endpoint_id: aiperf_core::registry::EndpointId::new("chat").unwrap(),
            config: aiperf_core::endpoints::RawEndpointConfig {
                urls: vec!["http://127.0.0.1:8000".into()],
                server_profiler: Some(serde_json::from_value(serde_json::json!({})).unwrap()),
                ..Default::default()
            },
            client: Default::default(),
            connection_reuse: Default::default(),
            session_header: None,
        };
        let prepared = crate::capture::control_hooks::prepare_endpoint_control_hooks(
            clock.clone(),
            &http,
            &profile,
        )
        .unwrap();
        let mut sidecars = resources(None, None);
        sidecars.server_profiler = Some(Rc::new(
            crate::capture::control_hooks::ServerProfilerCoordinator::new(
                prepared.server_profiler.unwrap(),
            ),
        ));
        let run_window = if sharded {
            compose_sharded_run_window_sidecars(&sidecars)
        } else {
            Vec::new()
        };
        start_phase_sidecars(&run_window, clock.as_ref(), "test")
            .await
            .unwrap();
        for (index, (name, warmup)) in [
            ("primer", true),
            ("measure-a", false),
            ("interlude", true),
            ("measure-b", false),
            ("cooldown", true),
        ]
        .into_iter()
        .enumerate()
        {
            let phase: PhaseSpec = serde_json::from_value(serde_json::json!({
                "type": "concurrency", "name": name, "exclude_from_results": warmup,
                "requests": 1, "concurrency": 1,
            }))
            .unwrap();
            let identity = phase_identity_from_spec(&phase, index, Some(index + 2), None);
            let compose = if sharded {
                compose_sharded_phase_sidecars
            } else {
                compose_phase_sidecars
            };
            let phase_sidecars =
                compose(&phase, &identity, index == 4, &sidecars, None, None).unwrap();
            start_phase_sidecars(&phase_sidecars, clock.as_ref(), "test")
                .await
                .unwrap();
            http.events.borrow_mut().push(format!("work:{name}"));
            finish_phase_sidecars(&phase_sidecars, clock.as_ref(), "test", true)
                .await
                .unwrap();
        }
        finish_phase_sidecars(&run_window, clock.as_ref(), "test", true)
            .await
            .unwrap();
        assert_eq!(
            http.events.borrow().as_slice(),
            &[
                "work:primer",
                "/start_profile",
                "work:measure-a",
                "/stop_profile",
                "work:interlude",
                "/start_profile",
                "work:measure-b",
                "/stop_profile",
                "work:cooldown",
            ],
            "sharded={sharded}: profiler traffic must bracket each profiling phase, not the run"
        );
    }
}

#[tokio::test(flavor = "current_thread")]
async fn sharded_phase_composition_excludes_run_window_collectors() {
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let mut sidecars = resources(
        Some(server_metrics_run(clock.clone())),
        Some(network_latency_run(clock.clone())),
    );
    sidecars.gpu_telemetry = Some(GpuTelemetryRun::empty_for_test(clock.clone()).unwrap());
    sidecars.server_profiler = Some(Rc::new(
        crate::capture::control_hooks::ServerProfilerCoordinator::new(
            crate::capture::control_hooks::PreparedServerProfilerHook::empty_for_test(
                clock.clone(),
            ),
        ),
    ));
    for (name, is_final) in [("warmup", false), ("profiling", true)] {
        let phase_sidecars = compose_server_metrics_phase_sidecars(
            &phase(name),
            &identity(name),
            is_final,
            &sidecars,
            None,
            None,
        )
        .unwrap();
        assert_eq!(
            phase_sidecars.len(),
            1,
            "each sharded phase contains only its server-metrics lifecycle"
        );
    }
    assert_eq!(
        compose_sharded_run_window_sidecars(&sidecars).len(),
        1,
        "GPU collection retains one whole-run sidecar; network calibration and the server \
         profiler are phase-scoped"
    );
    let warmup_phase = compose_sharded_phase_sidecars(
        &phase("warmup"),
        &identity("warmup"),
        false,
        &sidecars,
        None,
        None,
    )
    .unwrap();
    assert_eq!(
        warmup_phase.len(),
        1,
        "a warmup phase is never probed or profiled, sharded or not"
    );
    let profiling_phase = compose_sharded_phase_sidecars(
        &phase("profiling"),
        &identity("profiling"),
        true,
        &sidecars,
        None,
        None,
    )
    .unwrap();
    assert_eq!(
        profiling_phase.len(),
        3,
        "a results phase adds the network probe and the server profiler to its \
         server-metrics lifecycle"
    );

    // Drive the source-free GPU fixture once, independently of both phase
    // sets, so the original overlapping-state regression cannot silently
    // return behind a composition-only assertion.
    sidecars.network_latency = None;
    let run_window = compose_sharded_run_window_sidecars(&sidecars);
    assert_eq!(run_window.len(), 1);
    for sidecar in run_window {
        sidecar.start().await.unwrap();
        sidecar.on_phase_start(0);
        sidecar.on_phase_end(1);
        sidecar.finish().await.unwrap();
    }
}

#[tokio::test(flavor = "current_thread")]
async fn local_composed_warmup_finishes_without_controller_transport() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
            let sidecars = resources(Some(server_metrics_run(clock.clone())), None);
            let warmup = compose_phase_sidecars(
                &phase("warmup"),
                &identity("warmup"),
                false,
                &sidecars,
                Some(&server_metrics_spec()),
                None,
            )
            .unwrap();
            assert_eq!(warmup.len(), 1);
            for sidecar in &warmup {
                sidecar.start().await.unwrap();
                sidecar.on_phase_start(0);
                sidecar.on_phase_end(1);
                sidecar.finish().await.unwrap();
            }
        })
        .await
}

#[derive(Debug, Default)]
struct CompositionHooks {
    signals: std::sync::Mutex<Vec<String>>,
}

#[async_trait::async_trait(?Send)]
impl crate::kernel::distributed_hooks::DistributedExecutionHooks for CompositionHooks {
    async fn ship_artifacts_if_enabled(
        &self,
        _worker_group_dir: &std::path::Path,
        _artifacts: &aiperf_core::protocol::protocol_dto::ArtifactSpec,
        _additional_relatives: &[std::path::PathBuf],
    ) -> Result<()> {
        Ok(())
    }

    fn records_shipper_from_env(
        &self,
    ) -> Result<Option<Box<dyn crate::kernel::distributed_hooks::DistributedRecordsShipper>>> {
        Ok(None)
    }

    fn worker_group_live_sink_from_env(
        &self,
        _benchmark_id: &str,
    ) -> Result<
        Option<
            std::sync::Arc<dyn crate::kernel::distributed_hooks::DistributedWorkerGroupLiveSink>,
        >,
    > {
        Ok(None)
    }

    fn controller_resolved_tokenizer_repository(&self, _name: &str) -> Option<String> {
        None
    }

    async fn await_controller_phase_advance(&self, _phase: &str) -> Result<()> {
        Ok(())
    }

    async fn send_controller_phase_signal(
        &self,
        phase: &str,
        signal: crate::kernel::distributed_hooks::WorkerGroupPhaseSignal,
    ) -> Result<()> {
        assert!(matches!(
            signal,
            crate::kernel::distributed_hooks::WorkerGroupPhaseSignal::WarmupEnd
                | crate::kernel::distributed_hooks::WorkerGroupPhaseSignal::Complete
        ));
        self.signals.lock().unwrap().push(phase.to_owned());
        Ok(())
    }

    #[cfg(feature = "distributed")]
    async fn connect_credit_work_source(
        &self,
        _worker_slots: u32,
    ) -> Result<Option<Rc<dyn aiperf_workloads::scheduling::credit_work::CreditWorkSource>>> {
        Ok(None)
    }
}

#[test]
fn distributed_warmup_without_collector_resource_still_acknowledges_once() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::distributed_warmup_without_collector_resource_still_acknowledges_once"
        ),
        &[
            ("AIPERF_WORKER_GROUP_ID", Some("0")),
            ("AIPERF_WORKER_GROUP_COUNT", Some("1")),
        ],
    ) {
        return;
    }
    let hooks = std::sync::Arc::new(CompositionHooks::default());
    crate::kernel::distributed_hooks::set_global_distributed_hooks(hooks.clone());
    let sidecars = resources(None, None);
    let warmup = compose_phase_sidecars(
        &phase("warmup"),
        &identity("warmup"),
        false,
        &sidecars,
        Some(&server_metrics_spec()),
        None,
    )
    .unwrap();
    assert_eq!(warmup.len(), 1);
    tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap()
        .block_on(async {
            for sidecar in &warmup {
                sidecar.finish().await.unwrap();
            }
        });
    assert_eq!(hooks.signals.lock().unwrap().len(), 2);
}

#[test]
fn compose_phase_sidecars_fixed_rtt_network_has_no_probe_sidecar() {
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    // A fixed mean-RTT network-latency config owns no probe, so it contributes
    // no phase sidecar even during profiling.
    let spec: NetworkLatencySpec = serde_json::from_value(serde_json::json!({
        "mean_rtt_ns": 500_000.0,
    }))
    .unwrap();
    let fixed = NetworkLatencyRun::new("bench-id", &spec, &[], clock.clone()).unwrap();
    let sidecars = resources(Some(server_metrics_run(clock)), Some(fixed));
    let profiling = compose_phase_sidecars(
        &phase("profiling"),
        &identity("profiling"),
        true,
        &sidecars,
        None,
        None,
    )
    .unwrap();
    assert_eq!(
        profiling.len(),
        1,
        "a fixed-RTT network config adds no profiling probe sidecar"
    );
}

/// Non-identity authored-origin case: the legacy agentic lowering
/// prepends a synthetic warmup (no authored ordinal) ahead of the authored
/// profiling phases, so execution positions and authored indices differ
/// (`[None, Some(0), Some(1)]`). Records ingest under the AUTHORED index,
/// so each phase's export must select its own rows — an execution-index
/// query would read the other profile's rows or none. Distinct sentinel
/// counts prove there is no shift and no empty selection.
#[test]
fn nonidentity_authored_origin_exports_each_profiles_own_rows() {
    let dir = tempfile::tempdir().unwrap();
    let mut request = phase_export_plan(dir.path());
    // The two authored phases must carry the PROFILING role honestly:
    // `phase()` marks any non-"profiling" name excluded, and the semantic
    // role fallback treats excluded kindless phases as warmup — which
    // would route their export queries to the warmup phase instead of the
    // ingested profiling rows this test proves selection for.
    let profiling_phase = |name: &str| {
        serde_json::from_value::<PhaseSpec>(serde_json::json!({
            "type": "concurrency",
            "name": name,
            "exclude_from_results": false,
            "requests": 4,
            "concurrency": 2,
        }))
        .unwrap()
    };
    request.phases = vec![
        phase("warmup"),
        profiling_phase("profile-a"),
        profiling_phase("profile-b"),
    ];
    request.authored_phase_indices = vec![None, Some(0), Some(1)];

    // All three execution phases ran (concrete windows); the authored-only
    // concrete count is two, so the per-phase bundle exists.
    let windows: Vec<crate::kernel::phase_window::PhaseWindowFact> = (0..3usize)
        .map(|phase_index| crate::kernel::phase_window::PhaseWindowFact {
            phase_index,
            phase_id: ["warmup", "profile-a", "profile-b"][phase_index].to_owned(),
            is_profiling: phase_index > 0,
            was_cancelled: false,
            sent_end_ns: None,
            window: crate::kernel::phase_window::PhaseWindow {
                start_ns: Some(phase_index as i64 * 1_000_000),
                requests_end_ns: Some(phase_index as i64 * 1_000_000 + 500_000),
            },
        })
        .collect();

    // Records ingest under AUTHORED indices and physically fall inside
    // the execution window of the phase carrying that authored index:
    // profile-a (authored 0, execution 1) owns one request; profile-b
    // (authored 1, execution 2) owns three.
    let mut accumulator = MetricsAccumulator::with_config(MetricsConfig::default());
    for (authored_index, count) in [(0usize, 1usize), (1, 3)] {
        let base = (authored_index as i64 + 1) * 1_000_000;
        for record_index in 0..count {
            let mut ingest = RecordIngest::minimal(
                base + 100 + record_index as i64 * 100,
                base + 400 + record_index as i64 * 100,
                MetricsPhase::Profiling,
            );
            ingest.phase_index = Some(authored_index);
            ingest.last_content_ns = Some(base + 400 + record_index as i64 * 100);
            // A model label keeps the aggregate series the UNIQUE
            // unlabeled one (Selected at export); an unlabeled
            // default-dimension series would make it Ambiguous and the
            // renderer would drop the metric entirely.
            ingest.dimensions.model = Some("fixture".into());
            accumulator.process_record(&ingest);
        }
    }

    // Staged localization before the writer, so a failure names its stage
    // (mirrors the lifecycle export test's staging):
    // (a) whole-run ingestion must count all four successful records;
    let whole = accumulator.summarize();
    assert_eq!(
        whole.finite_value(MetricTagId::RequestCount),
        Some(4.0),
        "ingestion must count all four successful records: {whole:?}"
    );
    // (b) the exact per-phase writer contexts must carry each profile's
    // own sentinel count — authored index 0 for profile-a, 1 for
    // profile-b — before any file is written;
    let context_a = accumulator.export_results(&ExportContext {
        start_ns: windows[1].window.start_ns,
        end_ns: windows[1].window.requests_end_ns,
        phase: Some(MetricsPhase::Profiling),
        phase_index: Some(0),
    });
    assert_eq!(
        context_a.finite_value(MetricTagId::RequestCount),
        Some(1.0),
        "profile-a's exact writer context must count its own record: {context_a:?}"
    );
    let context_b = accumulator.export_results(&ExportContext {
        start_ns: windows[2].window.start_ns,
        end_ns: windows[2].window.requests_end_ns,
        phase: Some(MetricsPhase::Profiling),
        phase_index: Some(1),
    });
    assert_eq!(
        context_b.finite_value(MetricTagId::RequestCount),
        Some(3.0),
        "profile-b's exact writer context must count its own records: {context_b:?}"
    );
    // (c) the aggregate series must be the UNIQUE unlabeled one so the
    // exporter selects it — the same eligibility the lifecycle export
    // sibling asserts;
    let report_a = NativeReport::from_outcome(&context_a, &RunOutcome::default());
    let entry = &report_a.metrics[MetricTagId::RequestCount.as_str()];
    assert!(
        matches!(
            aiperf_core::model::report::report_output::summary_series(&entry.series),
            aiperf_core::model::report::report_output::SummarySeries::Selected(_)
        ),
        "profile-a request_count must have an exportable aggregate: {entry:?}"
    );

    let (_, error) = write_phase_summary_exports_with_records(
        &request,
        &accumulator,
        PhaseExportContext {
            incomplete_phase: None,
            prefix_cache: None,
            branch_stats: None,
            captured: &[],
            windows: &windows,
            run_origin_utc_ns: None,
        },
        None,
        None,
        None,
    )
    .unwrap();
    assert!(error.is_none());

    // The synthetic warmup owns no artifact directory and no manifest
    // entry; the two authored profiles carry their authored indices.
    assert!(!dir.path().join("phases/warmup").exists());
    let manifest: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(dir.path().join("phase_manifest.json")).unwrap(),
    )
    .unwrap();
    let phases = manifest["phases"].as_array().unwrap();
    assert_eq!(phases.len(), 2, "{manifest}");
    assert_eq!(phases[0]["phase_index"].as_u64(), Some(0), "{manifest}");
    assert_eq!(
        phases[0]["phase_name"].as_str(),
        Some("profile-a"),
        "{manifest}"
    );
    assert_eq!(phases[1]["phase_index"].as_u64(), Some(1), "{manifest}");
    assert_eq!(
        phases[1]["phase_name"].as_str(),
        Some("profile-b"),
        "{manifest}"
    );
    // The manifest count reads the SAME per-phase summary the metrics
    // export writes from, inside the loop: it localizes an empty export
    // to the summary (count 0 here) versus the report/exporter link
    // (count correct here but absent from the written JSON).
    assert_eq!(
        phases[0]["successful_request_count"].as_u64(),
        Some(1),
        "profile-a manifest entry must carry its own count: {manifest}"
    );
    assert_eq!(
        phases[1]["successful_request_count"].as_u64(),
        Some(3),
        "profile-b manifest entry must carry its own count: {manifest}"
    );
    // Post-writer re-query of profile-a's exact context: the writer holds
    // the accumulator by shared reference, so an unchanged result proves
    // no in-loop state mutation; a changed result localizes there.
    let context_a_after = accumulator.export_results(&ExportContext {
        start_ns: windows[1].window.start_ns,
        end_ns: windows[1].window.requests_end_ns,
        phase: Some(MetricsPhase::Profiling),
        phase_index: Some(0),
    });
    assert_eq!(
        context_a_after.finite_value(MetricTagId::RequestCount),
        Some(1.0),
        "writer must not mutate accumulator state: {context_a_after:?}"
    );

    // Each profile's export selects its own ingested rows: the
    // phase+index mask ignores row time (store `mask_for`), so the
    // distinct 1-vs-3 sentinels are what catch an index shift — an
    // execution-index query would select another phase's rows or none.
    let profile_a: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(dir.path().join(phases[0]["metrics_json"].as_str().unwrap()))
            .unwrap(),
    )
    .unwrap();
    assert_eq!(
        profile_a["request_count"]["avg"].as_f64(),
        Some(1.0),
        "profile-a must count its own single record: {profile_a}"
    );
    let profile_b: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(dir.path().join(phases[1]["metrics_json"].as_str().unwrap()))
            .unwrap(),
    )
    .unwrap();
    assert_eq!(
        profile_b["request_count"]["avg"].as_f64(),
        Some(3.0),
        "profile-b must count its own three records: {profile_b}"
    );
}

fn capture_lifecycle_report_logs(level: tracing::Level, run: impl FnOnce()) -> String {
    use std::io::Write;
    use std::sync::{Arc, Mutex};

    struct CaptureWriter(Arc<Mutex<Vec<u8>>>);
    impl Write for CaptureWriter {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(bytes);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    let bytes = Arc::new(Mutex::new(Vec::new()));
    let writer_bytes = bytes.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_max_level(level)
        .without_time()
        .with_ansi(false)
        .with_target(false)
        .with_writer(move || CaptureWriter(writer_bytes.clone()))
        .finish();
    tracing::subscriber::with_default(subscriber, run);
    String::from_utf8(bytes.lock().unwrap().clone()).unwrap()
}

fn phase_artifact_bytes(
    root: &std::path::Path,
) -> std::collections::BTreeMap<std::path::PathBuf, Vec<u8>> {
    fn visit(
        root: &std::path::Path,
        directory: &std::path::Path,
        files: &mut std::collections::BTreeMap<std::path::PathBuf, Vec<u8>>,
    ) {
        for entry in std::fs::read_dir(directory).unwrap() {
            let path = entry.unwrap().path();
            assert!(!path.is_symlink());
            if path.is_dir() {
                visit(root, &path, files);
            } else {
                files.insert(
                    path.strip_prefix(root).unwrap().to_owned(),
                    std::fs::read(path).unwrap(),
                );
            }
        }
    }
    let mut files = std::collections::BTreeMap::new();
    visit(root, root, &mut files);
    files
}

#[test]
fn phase_lifecycle_report_keeps_exact_optional_bounds_and_phase_identity() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(phase_lifecycle_report_keeps_exact_optional_bounds_and_phase_identity)
        ),
        &[
            ("AIPERF_WORKER_GROUP_ID", None),
            ("AIPERF_WORKER_GROUP_COUNT", None),
        ],
    ) {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let mut request = phase_export_plan(dir.path());
    request.authored_phase_indices = vec![None, Some(7)];
    let windows = vec![
        crate::kernel::phase_window::PhaseWindowFact {
            phase_index: 1,
            phase_id: "profiling".to_owned(),
            is_profiling: true,
            window: crate::kernel::phase_window::PhaseWindow {
                start_ns: Some(0),
                requests_end_ns: None,
            },
            sent_end_ns: Some(0),
            was_cancelled: true,
        },
        crate::kernel::phase_window::PhaseWindowFact {
            phase_index: 0,
            phase_id: "warmup".to_owned(),
            is_profiling: false,
            window: crate::kernel::phase_window::PhaseWindow {
                start_ns: Some(0),
                requests_end_ns: Some(0),
            },
            sent_end_ns: Some(0),
            was_cancelled: false,
        },
    ];
    let accumulator = MetricsAccumulator::new();
    let output = capture_lifecycle_report_logs(tracing::Level::DEBUG, || {
        let (_, error) = write_phase_summary_exports_with_records(
            &request,
            &accumulator,
            PhaseExportContext {
                incomplete_phase: None,
                prefix_cache: None,
                branch_stats: None,
                captured: &[],
                windows: &windows,
                run_origin_utc_ns: Some(0),
            },
            None,
            None,
            None,
        )
        .unwrap();
        assert!(error.is_none());
    });
    let lines: Vec<_> = output
        .lines()
        .filter(|line| line.contains("phase_lifecycle_report"))
        .collect();
    assert_eq!(lines.len(), 2, "{output}");
    let warmup = lines
        .iter()
        .find(|line| line.contains("execution_phase_index=0"))
        .unwrap();
    let profiling = lines
        .iter()
        .find(|line| line.contains("execution_phase_index=1"))
        .unwrap();
    for line in &lines {
        assert!(line.contains("fact_present=true"), "{line}");
        assert!(line.contains("run_origin_utc_ns=Some(0)"), "{line}");
        assert!(line.contains("start_ns=Some(0)"), "{line}");
        assert!(line.contains("sent_end_ns=Some(0)"), "{line}");
        assert!(line.contains("worker_group_id=None"), "{line}");
    }
    assert!(warmup.contains("authored_phase_index=None"), "{warmup}");
    assert!(warmup.contains("requests_end_ns=Some(0)"), "{warmup}");
    assert!(warmup.contains("was_cancelled=Some(false)"), "{warmup}");
    assert!(
        profiling.contains("authored_phase_index=Some(7)"),
        "{profiling}"
    );
    assert!(profiling.contains("requests_end_ns=None"), "{profiling}");
    assert!(
        profiling.contains("was_cancelled=Some(true)"),
        "{profiling}"
    );
    assert!(!dir.path().join("phase_manifest.json").exists());
    assert!(!dir.path().join("phases").exists());
}

#[test]
fn phase_lifecycle_report_keeps_absent_facts_and_undated_origin() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(phase_lifecycle_report_keeps_absent_facts_and_undated_origin)
        ),
        &[
            ("AIPERF_WORKER_GROUP_ID", None),
            ("AIPERF_WORKER_GROUP_COUNT", None),
        ],
    ) {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let request = phase_export_plan(dir.path());
    let accumulator = MetricsAccumulator::new();
    let output = capture_lifecycle_report_logs(tracing::Level::DEBUG, || {
        let (_, error) = write_phase_summary_exports_with_records(
            &request,
            &accumulator,
            PhaseExportContext {
                incomplete_phase: None,
                prefix_cache: None,
                branch_stats: None,
                captured: &[],
                windows: &[],
                run_origin_utc_ns: None,
            },
            None,
            None,
            None,
        )
        .unwrap();
        assert!(error.is_none());
    });
    let lines: Vec<_> = output
        .lines()
        .filter(|line| line.contains("phase_lifecycle_report"))
        .collect();
    assert_eq!(lines.len(), 2, "{output}");
    for line in lines {
        for field in [
            "fact_present=false",
            "run_origin_utc_ns=None",
            "start_ns=None",
            "sent_end_ns=None",
            "requests_end_ns=None",
            "was_cancelled=None",
        ] {
            assert!(line.contains(field), "{line}");
        }
    }
    assert!(phase_artifact_bytes(dir.path()).is_empty());
}

#[test]
fn phase_lifecycle_report_is_member_scoped_and_does_not_change_artifacts() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(phase_lifecycle_report_is_member_scoped_and_does_not_change_artifacts)
        ),
        &[
            ("AIPERF_WORKER_GROUP_ID", Some("0")),
            ("AIPERF_WORKER_GROUP_COUNT", Some("2")),
        ],
    ) {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let request = phase_export_plan(dir.path());
    let windows: Vec<_> = (0..2)
        .map(|phase_index| crate::kernel::phase_window::PhaseWindowFact {
            phase_index,
            phase_id: ["warmup", "profiling"][phase_index].to_owned(),
            is_profiling: phase_index == 1,
            window: crate::kernel::phase_window::PhaseWindow {
                start_ns: Some(phase_index as i64 * 10),
                requests_end_ns: Some(phase_index as i64 * 10 + 5),
            },
            sent_end_ns: Some(phase_index as i64 * 10 + 3),
            was_cancelled: false,
        })
        .collect();
    let accumulator = MetricsAccumulator::new();
    let emit = |level| {
        capture_lifecycle_report_logs(level, || {
            let (_, error) = write_phase_summary_exports_with_records(
                &request,
                &accumulator,
                PhaseExportContext {
                    incomplete_phase: None,
                    prefix_cache: None,
                    branch_stats: None,
                    captured: &[],
                    windows: &windows,
                    run_origin_utc_ns: Some(1_000),
                },
                None,
                None,
                None,
            )
            .unwrap();
            assert!(error.is_none());
        })
    };
    let debug = emit(tracing::Level::DEBUG);
    let before = phase_artifact_bytes(dir.path());
    assert!(before.contains_key(std::path::Path::new("phase_manifest.json")));
    let info = emit(tracing::Level::INFO);
    assert_eq!(phase_artifact_bytes(dir.path()), before);
    let lines: Vec<_> = debug
        .lines()
        .filter(|line| line.contains("phase_lifecycle_report"))
        .collect();
    assert_eq!(lines.len(), 2, "{debug}");
    for line in lines {
        assert!(line.contains("worker_group_id=Some(0)"), "{line}");
        assert!(line.contains("worker_group_count=Some(2)"), "{line}");
        assert!(line.contains("worker_group_member"), "{line}");
        assert!(line.contains("run_origin_utc_ns=Some(1000)"), "{line}");
    }
    assert!(!info.contains("phase_lifecycle_report"), "{info}");
}

#[test]
fn phase_bundle_skips_unconsumed_reductions_and_preserves_authoritative_summary() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(
                phase_bundle_skips_unconsumed_reductions_and_preserves_authoritative_summary
            )
        ),
        &[
            ("AIPERF_WORKER_GROUP_ID", None),
            ("AIPERF_WORKER_GROUP_COUNT", None),
        ],
    ) {
        return;
    }
    const SECOND: i64 = 1_000_000_000;
    for authored in [vec![None, Some(7)], vec![Some(2), Some(7)]] {
        for started in [[false, false], [true, false], [true, true]] {
            for rows_per_phase in [0, 32] {
                let dir = tempfile::tempdir().unwrap();
                let mut request = phase_export_plan(dir.path());
                request.authored_phase_indices = authored.clone();
                let windows: Vec<_> = (0..2)
                    .map(|index| crate::kernel::phase_window::PhaseWindowFact {
                        phase_index: index,
                        phase_id: ["warmup", "profiling"][index].into(),
                        is_profiling: index == 1,
                        was_cancelled: index == 1,
                        sent_end_ns: started[index].then_some((index as i64 * 10 + 3) * SECOND),
                        window: crate::kernel::phase_window::PhaseWindow {
                            start_ns: started[index].then_some((index as i64 * 10 + 1) * SECOND),
                            requests_end_ns: started[index]
                                .then_some((index as i64 * 10 + 4) * SECOND),
                        },
                    })
                    .collect();
                let mut accumulator = MetricsAccumulator::with_config(MetricsConfig {
                    slice_duration_ns: Some(SECOND),
                    ..MetricsConfig::default()
                });
                for (index, phase) in [MetricsPhase::Warmup, MetricsPhase::Profiling]
                    .into_iter()
                    .enumerate()
                {
                    for row in 0..rows_per_phase {
                        let start = (index as i64 * 10 + 1) * SECOND + row * 1_000_000;
                        let mut record = RecordIngest::minimal(start, start + 10_000_000, phase);
                        record.phase_index = authored[index];
                        record.first_token_ns = Some(start + 1_000_000);
                        record.first_output_token_ns = record.first_token_ns;
                        record.tokens.input = Some(100);
                        record.tokens.output = Some(10);
                        accumulator.process_record(&record);
                    }
                }
                let authoritative = || {
                    let metrics = accumulator.export_results(&ExportContext::default());
                    serde_json::to_vec(&NativeReport::from_outcome(
                        &metrics,
                        &RunOutcome::default(),
                    ))
                    .unwrap()
                };
                let before = authoritative();
                std::fs::write(dir.path().join("phase_manifest.json"), "setup").unwrap();
                PHASE_METRICS_EXPORTS.with(|calls| calls.set(0));
                let (_, error) = write_phase_summary_exports_with_records(
                    &request,
                    &accumulator,
                    PhaseExportContext {
                        incomplete_phase: None,
                        prefix_cache: None,
                        branch_stats: None,
                        captured: &[],
                        windows: &windows,
                        run_origin_utc_ns: Some(1_700_000_000_000_000_000),
                    },
                    None,
                    None,
                    Some(SECOND),
                )
                .unwrap();
                assert!(error.is_none());
                let eligible = (0..2)
                    .filter(|&index| started[index] && authored[index].is_some())
                    .count();
                PHASE_METRICS_EXPORTS
                    .with(|calls| assert_eq!(calls.get(), if eligible > 1 { eligible } else { 0 }));
                assert_eq!(authoritative(), before);
                if eligible <= 1 {
                    assert!(!dir.path().join("phase_manifest.json").exists());
                    assert!(!dir.path().join("phases").exists());
                } else {
                    let manifest: serde_json::Value = serde_json::from_slice(
                        &std::fs::read(dir.path().join("phase_manifest.json")).unwrap(),
                    )
                    .unwrap();
                    assert_eq!(manifest["phases"].as_array().unwrap().len(), 2);
                    assert_eq!(manifest["phases"][0]["phase_index"], 2);
                    assert_eq!(manifest["phases"][1]["phase_index"], 7);
                }
            }
        }
    }
}

#[test]
fn singleton_phase_bundle_preserves_setup_manifest_cleanup_failure() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(singleton_phase_bundle_preserves_setup_manifest_cleanup_failure)
        ),
        &[],
    ) {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let request = phase_export_plan(dir.path());
    std::fs::create_dir(dir.path().join("phase_manifest.json")).unwrap();
    PHASE_METRICS_EXPORTS.with(|calls| calls.set(0));
    let error = write_phase_summary_exports_with_records(
        &request,
        &MetricsAccumulator::new(),
        PhaseExportContext {
            incomplete_phase: None,
            prefix_cache: None,
            branch_stats: None,
            captured: &[],
            windows: &[],
            run_origin_utc_ns: None,
        },
        None,
        None,
        None,
    )
    .unwrap_err();
    assert!(format!("{error:#}").contains("removing the setup-time phase manifest"));
    PHASE_METRICS_EXPORTS.with(|calls| assert_eq!(calls.get(), 0));
    assert!(dir.path().join("phase_manifest.json").is_dir());
}

/// The oracle's singleton suppression counts AUTHORED concrete phases only
/// (`_iter_concrete_phase_stats` drops `phase_index is None` before the
/// <=1 gate): a synthetic warmup barrier that ran alongside one authored
/// profiling phase must not lift the count, so no per-phase bundle — and
/// no setup-time manifest — survives.
#[test]
fn synthetic_warmup_does_not_lift_the_singleton_suppression() {
    let dir = tempfile::tempdir().unwrap();
    let mut request = phase_export_plan(dir.path());
    request.authored_phase_indices = vec![None, Some(0)];
    let windows: Vec<crate::kernel::phase_window::PhaseWindowFact> = (0..2usize)
        .map(|phase_index| crate::kernel::phase_window::PhaseWindowFact {
            phase_index,
            phase_id: ["warmup", "profiling"][phase_index].to_owned(),
            is_profiling: phase_index == 1,
            was_cancelled: false,
            sent_end_ns: None,
            window: crate::kernel::phase_window::PhaseWindow {
                start_ns: Some(phase_index as i64 * 1_000_000),
                requests_end_ns: Some(phase_index as i64 * 1_000_000 + 500_000),
            },
        })
        .collect();
    // The setup-time identity manifest must not survive a run whose
    // authored concrete phase set is a singleton.
    std::fs::write(dir.path().join("phase_manifest.json"), "{}").unwrap();

    let (_, error) = write_phase_summary_exports_with_records(
        &request,
        &MetricsAccumulator::with_config(MetricsConfig::default()),
        PhaseExportContext {
            incomplete_phase: None,
            prefix_cache: None,
            branch_stats: None,
            captured: &[],
            windows: &windows,
            run_origin_utc_ns: None,
        },
        None,
        None,
        None,
    )
    .unwrap();
    assert!(error.is_none());

    assert!(!dir.path().join("phase_manifest.json").exists());
    assert!(!dir.path().join("phases").exists());
}

/// The spawned worker count is `admitting_workers`' clamp of the authored
/// `workers`: `Independent` clamps to the smallest statically-thread-split cap
/// (here a `user_centric` phase's `users`), `Centralized` runs one issuer with
/// no per-thread floor and keeps the authored count, and a distributed
/// child's worker-group-local budget is already narrowed upstream.
#[test]
fn spawned_worker_count_is_the_admitted_worker_count() {
    let warmup: PhaseSpec = serde_json::from_value(serde_json::json!({
        "type": "constant",
        "name": "warmup",
        "exclude_from_results": true,
        "requests": 8,
        "rate": 200.0,
    }))
    .unwrap();
    let profiling: PhaseSpec = serde_json::from_value(serde_json::json!({
        "type": "user_centric",
        "name": "profiling",
        "exclude_from_results": false,
        "sessions": 4,
        "rate": 200.0,
        "users": 2,
    }))
    .unwrap();
    let phases = [warmup, profiling];
    for (dispatch_mode, worker_groups, expected_workers) in [
        (DispatchMode::Independent, 1, 2),
        (DispatchMode::Independent, 2, 4),
        (DispatchMode::Centralized, 1, 4),
    ] {
        assert_eq!(
            crate::phase::sharded_scheduled::admitting_workers(
                &phases,
                4,
                worker_groups,
                dispatch_mode,
            ),
            expected_workers,
            "{dispatch_mode:?} with {worker_groups} worker groups"
        );
    }
}
