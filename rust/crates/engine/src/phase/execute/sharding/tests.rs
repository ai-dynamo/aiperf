// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tests for the parent module.

use super::*;
use crate::capture::execute::prefix_cache::PrefixCacheTotals;

use aiperf_core::model::report::metric_tag::MetricTagId;
use aiperf_results::metrics::MetricsAccumulator;
use {
    aiperf_core::model::metrics::ExportContext, aiperf_core::model::metrics::MetricsConfig,
    aiperf_core::model::metrics::RecordIngest,
};
use {
    aiperf_core::model::metrics::captured::CapturedModelOutput,
    aiperf_core::model::metrics::captured::CapturedRecord,
};

#[test]
fn fixed_replay_request_caps_use_uneven_partition_capacity() {
    for capacities in [vec![2, 6], vec![8, 1, 1], vec![0, 7, 2, 1]] {
        let total: u64 = capacities.iter().sum();
        for cap in 0..=total + 2 {
            let budgets = fixed_replay_request_budgets(&capacities, cap);
            assert_eq!(budgets.iter().sum::<u64>(), cap.min(total));
            assert!(
                budgets
                    .iter()
                    .zip(&capacities)
                    .all(|(budget, capacity)| budget <= capacity)
            );
        }
    }
    assert_eq!(fixed_replay_request_budgets(&[2, 6], 7), [2, 5]);
    assert_eq!(fixed_replay_request_budgets(&[4, 4], 3), [2, 1]);
}

#[test]
fn fixed_replay_ordinals_are_dense_across_uneven_capped_and_complete_phases() {
    use aiperf_core::model::distributed::{
        DistributedAutonomousIssuer, IssuanceAuthority, ModuloWorkerGroupPartition,
    };
    let capacities = [2, 6];
    let caps = [7, 8];
    let bases = [0, 7];
    let mut global = Vec::new();
    let mut local = [Vec::new(), Vec::new()];
    for thread_id in 0..2 {
        let partition = ModuloWorkerGroupPartition::new(thread_id as u32, 2).unwrap();
        let issuer = FixedReplayIssuance {
            fallback: Rc::new(DistributedAutonomousIssuer::new(partition)),
            thread_id,
            phases: caps
                .iter()
                .zip(bases)
                .map(|(cap, _global_base)| Some(fixed_replay_request_budgets(&capacities, *cap)))
                .collect(),
        };
        for (phase_index, (cap, base)) in caps.iter().zip(bases).enumerate() {
            let budgets = fixed_replay_request_budgets(&capacities, *cap);
            for within in 0..budgets[thread_id] as usize {
                global.push(issuer.global_ordinal(0, base, within, Some(phase_index)));
                local[phase_index].push(issuer.phase_local_ordinal(Some(phase_index), within));
            }
        }
    }
    global.sort_unstable();
    assert_eq!(global, (0..15).collect::<Vec<_>>());
    for (mut ordinals, cap) in local.into_iter().zip(caps) {
        ordinals.sort_unstable();
        assert_eq!(ordinals, (0..cap as usize).collect::<Vec<_>>());
    }
}

#[test]
fn fixed_replay_ordinals_use_phase_identity_when_static_bases_are_equal() {
    use aiperf_core::model::distributed::{
        DistributedAutonomousIssuer, IssuanceAuthority, ModuloWorkerGroupPartition,
    };
    let partition = ModuloWorkerGroupPartition::new(1, 2).unwrap();
    // A duration-only phase has no static request reservation. Its following
    // fixed phase can therefore have the same base but a different issuer map.
    let issuer = FixedReplayIssuance {
        fallback: Rc::new(DistributedAutonomousIssuer::new(partition)),
        thread_id: 1,
        phases: vec![None, Some(vec![2, 5])],
    };
    assert_eq!(issuer.global_ordinal(2, 0, 2, Some(0)), 5);
    assert_eq!(issuer.global_ordinal(2, 0, 2, Some(1)), 4);
    assert_eq!(issuer.phase_local_ordinal(Some(0), 2), 5);
    assert_eq!(issuer.phase_local_ordinal(Some(1), 2), 4);
}

#[test]
fn authored_cohort_requires_actual_thread_slicing_not_transport_width() {
    let authored: PhaseSpec = serde_json::from_value(serde_json::json!({
        "type": "user_centric",
        "name": "profiling",
        "exclude_from_results": false,
        "sessions": 12,
        "rate": 200.0,
        "users": 4,
    }))
    .unwrap();
    assert!(authored_user_centric_cohort(&authored, Some(&authored), 0, 4).is_none());
    assert!(authored_user_centric_cohort(&authored, Some(&authored), 0, 1).is_none());
    for shard_id in 0..4 {
        let sliced = crate::phase::sharded_scheduled::slice_phase_for_thread(
            &authored,
            shard_id,
            4,
            aiperf_core::config::model::DispatchMode::Independent,
        );
        let cohort = authored_user_centric_cohort(&sliced, Some(&authored), shard_id, 4).unwrap();
        assert_eq!(cohort.users, 4);
        assert_eq!(cohort.thread_id, shard_id as u32);
        assert_eq!(cohort.workers, 4);
    }
}

#[cfg(not(feature = "distributed"))]
#[tokio::test(flavor = "current_thread")]
async fn execute_scheduled_pipeline_rejects_controller_credits_before_setup() {
    use aiperf_core::clock::SimClock;
    use aiperf_core::endpoints::RawEndpointConfig;
    use aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2;
    use aiperf_core::model::exchange::credit::PreparedEndpointReference;
    use aiperf_core::model::exchange::endpoint_models::EndpointKey;
    use aiperf_core::model::exchange::measure::ConnectionReuseStrategy;
    use aiperf_core::registry::registry_id::RegistryId;
    use aiperf_core::request_execution::dispatch::{
        MeasuredContext, MeasuredOutcome, PreparedTurn, RequestReportDelivery,
    };
    use aiperf_core::request_execution::token_accounting::AuthoredInputTokenCounter;
    use async_trait::async_trait;
    use tokio_util::sync::CancellationToken;
    use {
        crate::phase::agent::session_runner::SessionEnvelope,
        crate::phase::agent::workload::AgentRunInputs,
        crate::phase::agent::workload::empty_agent_dataset_view,
    };
    use {
        aiperf_workloads::scheduling::agent_task::AgentTaskEntry,
        aiperf_workloads::scheduling::agent_task::AgentTaskPlan,
    };
    use {
        aiperf_workloads::scheduling::credit_work::ControllerWorkCommand,
        aiperf_workloads::scheduling::credit_work::CreditWorkSource,
        aiperf_workloads::scheduling::credit_work::WorkerCreditEvent,
    };

    struct UnusedCreditSource;

    #[async_trait(?Send)]
    impl CreditWorkSource for UnusedCreditSource {
        async fn recv(&self) -> Result<Option<ControllerWorkCommand>> {
            panic!("lean pipeline must reject controller credits before receiving work")
        }

        async fn report(&self, _event: WorkerCreditEvent) -> Result<()> {
            panic!("lean pipeline must reject controller credits before reporting events")
        }

        fn worker_slots(&self) -> u32 {
            panic!("lean pipeline must reject controller credits before inspecting the lane")
        }
    }

    struct UnusedExecutor;

    // This fixture must refuse before configuring or invoking the prepared
    // executor, not only before asking its factory to construct a backend.
    #[async_trait(?Send)]
    impl RequestExecutor for UnusedExecutor {
        fn set_run_origin(&self, _: i64) -> Result<()> {
            panic!("lean pipeline must reject controller credits before backend setup")
        }

        fn is_response_settled(&self, _: uuid::Uuid) -> bool {
            panic!("lean pipeline must reject controller credits before settlement lookup")
        }

        fn inference_dimensions(
            &self,
            _: &aiperf_core::dispatch::turn::TurnToSend,
        ) -> aiperf_core::model::metrics::ModelEndpoint {
            panic!("lean pipeline must reject controller credits before dimension lookup")
        }

        fn configure_measurement(
            &self,
            _: MetricsConfig,
            _: i64,
            _: tokio::sync::mpsc::UnboundedSender<RequestReportDelivery>,
        ) -> Result<()> {
            panic!("lean pipeline must reject controller credits before measurement setup")
        }

        async fn execute_turn_measured_cancellable(
            &self,
            _: aiperf_core::dispatch::turn::TurnToSend,
            _: &str,
            _: MeasuredContext,
            _: &dyn Fn(i64),
            _: CancellationToken,
        ) -> Result<MeasuredOutcome> {
            panic!("lean pipeline must reject controller credits before turn execution")
        }

        async fn execute_measured_cancellable(
            &self,
            _: PreparedTurn,
            _: MeasuredContext,
            _: &dyn Fn(i64),
            _: CancellationToken,
        ) -> Result<MeasuredOutcome> {
            panic!("lean pipeline must reject controller credits before request execution")
        }

        async fn execute_measured_streaming_cancellable(
            &self,
            _: PreparedTurn,
            _: MeasuredContext,
            _: &dyn Fn(i64),
            _: &dyn aiperf_core::model::exchange::measure::TurnResponseObserver,
            _: CancellationToken,
        ) -> Result<MeasuredOutcome> {
            panic!("lean pipeline must reject controller credits before streaming execution")
        }

        async fn finish_reports(&self) -> Result<()> {
            panic!("lean pipeline must reject controller credits before report completion")
        }

        async fn seal_reports(&self) -> Result<()> {
            panic!("lean pipeline must reject controller credits before report sealing")
        }
    }

    impl RequestExecutorFactory for UnusedExecutor {
        fn build(&self, _config: ExecutionBackendConfig) -> Result<Rc<dyn RequestExecutor>> {
            panic!("lean pipeline must reject controller credits before backend construction")
        }
    }

    let endpoints = aiperf_core::endpoints::EndpointRegistryBuilder::with_builtins()
        .expect("builtin endpoints")
        .freeze();
    let samplers = aiperf_workloads::dataset::SamplerRegistry::with_builtin_strategies()
        .expect("builtin samplers");
    let endpoint_id = RegistryId::new("chat").expect("chat endpoint id");
    let endpoint_urls = vec!["http://127.0.0.1:1".to_owned()];
    let table_factory = Arc::new(NativePreparedEndpointTableFactory::new(
        endpoints,
        Arc::new(vec![ValidatedEndpointProfileV2 {
            profile_id: "default".to_owned(),
            endpoint_id: endpoint_id.clone(),
            config: RawEndpointConfig {
                urls: endpoint_urls.clone(),
                ..RawEndpointConfig::default()
            },
            connection_reuse: ConnectionReuseStrategy::Pooled,
            client: Default::default(),
            session_header: None,
        }]),
    ));
    let phase: PhaseSpec = serde_json::from_value(serde_json::json!({
        "type": "concurrency",
        "name": "profiling",
        "exclude_from_results": false,
        "requests": 1,
        "concurrency": 1
    }))
    .expect("profiling phase");
    let agent = serde_json::from_value(serde_json::json!({
        "kind": "native",
        "preset": "echo",
        "limits": { "model_calls": 1 },
        "sampling": { "temperature": 0.0, "max_output_tokens": 16 },
        "environment": { "kind": "none", "allow_docker": false },
        "trajectory": "off",
        "delegation": null
    }))
    .expect("echo agent policy");
    let agent_plan = AgentTaskPlan::new(
        agent,
        vec![AgentTaskEntry {
            task_id: "task-0".to_owned(),
            instruction: "echo the task".to_owned(),
        }],
        None,
    )
    .expect("environment-free echo agent plan");

    // Neither a native phase nor the Agent-first plan branch may bypass
    // the entry guard. Exact-fold makes capture setup observable on disk.
    for is_agent in [false, true] {
        let artifact_dir = tempfile::tempdir().expect("artifact directory");
        let agent_inputs = is_agent.then(|| {
            AgentRunInputs::new(
                agent_plan.clone(),
                SessionEnvelope {
                    streaming: true,
                    uses_codex_instructions: false,
                    secret_values: Default::default(),
                    request_headers: Default::default(),
                    model: "test-model".to_owned(),
                    use_legacy_max_tokens: false,
                    continuous_usage: false,
                    extra: None,
                },
                PreparedEndpointReference {
                    key: EndpointKey::from_index(0),
                    endpoint_id: endpoint_id.clone(),
                },
                endpoint_urls.clone(),
                vec![Some(1)],
                artifact_dir.path().to_owned(),
            )
            .expect("the run inputs mint a label root")
        });
        let output = crate::kernel::output_worker::OutputWorker::start().unwrap();
        let shared = ShardedShared {
            output_worker: output.handle(),
            connect_backoff_notice: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            cancellation: None,
            profile_contract:
                aiperf_core::model::report::profile_contract::ProfileArtifactContract::Native,
            diagnostics_tx: None,
            fixed_schedule_origins: HashMap::new(),
            marker_frontiers:
                aiperf_workloads::scheduling::marker_frontier::MarkerPhaseFrontiers::new(1, 1, None),
            transport_factory: Arc::new(UnusedExecutor),
            table_factory: table_factory.clone(),
            resident_endpoint_binding: None,
            samplers: samplers.clone(),
            // The entry guard must return before either branch samples a view.
            dataset: empty_agent_dataset_view().expect("empty resident view"),
            cache_bust_target: None,
            scheduled_cache_bust_target: None,
            cache_bust_media_uuids: false,
            agentic_trees: Arc::new(Vec::new()),
            prefix_cache_lookup: None,
            agentic_lanes: Arc::default(),
            warmup_handoff:
                aiperf_workloads::scheduling::agentic_tree::empty_warmup_handoff_carrier(),
            agent: agent_inputs,
            primary_model: "test-model".to_owned(),
            metrics_config: MetricsConfig::default(),
            request_checkpoint: None,
            live_stats_interval: std::time::Duration::from_secs(1),
            tokenizer: Arc::new(aiperf_core::tokenizers::TiktokenTokenizer::builtin()),
            token_accounting: RecordTokenAccounting::new(
                Arc::new(aiperf_core::tokenizers::TiktokenTokenizer::builtin()),
                Arc::new(AuthoredInputTokenCounter),
            ),
            endpoint_urls: endpoint_urls.clone(),
            transport_config: Default::default(),
            request_materializer: Arc::new(aiperf_workloads::dataset::EndpointRequestMaterializer),
            default_output_tokens: 16,
            dataset_rng_root: RngRoot::new(Some(42)),
            rng_root: RngRoot::new(Some(42)),
            phases: vec![phase.clone()],
            authored_phase_indices: vec![Some(0)],
            benchmark_id: "lean-credit-refusal".to_owned(),
            artifact_dir: artifact_dir.path().to_owned(),
            raw_enabled: false,
            drops_agentic_overflow_records: false,
            records_path: Some(PathBuf::from("records.jsonl")),
            raw_path: None,
            records_csv_path: None,
            records_parquet_path: None,
            outputs: None,
            selected_outputs: None,
            include_trace: false,
            records_wall_clock: OutputsWallClock::Virtual,
            wants_adaptive_record: false,
            content_server_base: None,
            #[cfg(feature = "otel")]
            native_otel_workers: None,
            #[cfg(feature = "mlflow")]
            native_mlflow_phase_aggregator: None,
            accuracy_associations: None,
            exact_fold: true,
            on_failure: OnFailure::for_scheduled_default(),
            real_clock_anchor: RealClockAnchor::now(),
            start_ns: 0,
            worker_group_id: 0,
            worker_groups: 1,
            workers: 1,
            phase_ordinal_bases: HashMap::new(),
            phase_draw_bases: HashMap::new(),
            dispatch_mode: DispatchMode::Centralized,
            ignore_trace_delays: false,
            end_conversation_on_truncation: false,
            live_heartbeat_tx: None,
            has_live_presentation: false,
            worker_group_live: None,
        };
        let error = futures::executor::block_on(execute_scheduled_pipeline(
            &shared,
            0,
            aiperf_core::model::distributed::ModuloWorkerGroupPartition::new(0, 1)
                .expect("identity partition"),
            vec![phase.clone()],
            Rc::new(SimClock::new()),
            Rc::new(UnusedExecutor),
            None,
            &crate::phase::centralized::ShardDispatch::Awaited,
            Some(Rc::new(UnusedCreditSource)),
            aiperf_workloads::scheduled_phase::runtime::PhaseSidecarSets::default(),
        ))
        .err()
        .expect("lean pipeline must reject a supplied controller credit source");
        output.shutdown().await.unwrap();
        assert_eq!(
            error.to_string(),
            "controller-issued scheduled credits require the distributed feature",
            "is_agent={is_agent}"
        );
        assert!(
            !artifact_dir.path().join(".shard-0").exists(),
            "refusal must precede capture/artifact setup, is_agent={is_agent}"
        );
    }
}

/// A single-issuer (`centralized`) pipeline draws the oracle's own
/// `timing.request.cancellation` stream off the run root, unsplit.
#[test]
fn single_issuer_pipeline_keeps_cancellation_on_the_run_root() {
    let run_root = RngRoot::new(Some(42));
    let scope = CancellationRngScope::for_pipeline(DispatchMode::Centralized, 3);
    assert_eq!(scope, CancellationRngScope::RunRoot);
    assert_eq!(scope.root(run_root), run_root);
}

/// Thread shards split ONLY cancellation: distinct roots across shards,
/// stable within one shard, derived under
/// `timing.request.cancellation.worker` from the run root, and seedless
/// when the run root is seedless.
#[test]
fn thread_shards_split_cancellation_per_shard() {
    let run_root = RngRoot::new(Some(42));
    {
        let mode = DispatchMode::Independent;
        let shard = |id| CancellationRngScope::for_pipeline(mode, id).root(run_root);
        assert_eq!(
            shard(0),
            run_root.derive_indexed_root(namespace::TIMING_REQUEST_CANCELLATION_WORKER, 0)
        );
        assert_eq!(shard(0), shard(0), "a shard reproduces its own root");
        assert_ne!(shard(0), shard(1), "distinct shards draw distinct streams");
        assert_ne!(shard(0).seed(), run_root.seed());
    }
    assert_eq!(
        CancellationRngScope::PerShard(3).root(RngRoot::new(None)),
        RngRoot::new(None)
    );
}

/// A retained record stamped with `request_index`, the field `merge_shards`
/// later sorts on.
fn retained_record(index: usize) -> CapturedRecord {
    let mut ingest = RecordIngest::minimal(0, 1_000, MetricsPhase::Profiling);
    ingest.request_index = Some(index);
    CapturedRecord {
        uuid: uuid::Uuid::from_u128(index as u128),
        x_correlation_id: format!("corr-{index}"),
        output: CapturedModelOutput::default(),
        raw: None,
        ingest,
    }
}

/// A bounded accumulator carrying `count` completed profiling records, the
/// fold-and-drop shard's per-shard partition. Records carry a content
/// marker: without one a record classifies as `Outcome::Empty`, which is
/// not a success, so the store never counts it toward RequestCount.
fn folded_accumulator(count: usize) -> MetricsAccumulator {
    let mut accumulator = MetricsAccumulator::with_config(MetricsConfig::default());
    for index in 0..count {
        let mut record =
            RecordIngest::minimal(index as i64, index as i64 + 1_000, MetricsPhase::Profiling);
        record.first_token_ns = Some(index as i64 + 1);
        accumulator.process_record(&record);
    }
    accumulator
}

fn request_count(accumulator: &MetricsAccumulator) -> Option<f64> {
    accumulator
        .export_results(&ExportContext::phase(MetricsPhase::Profiling))
        .finite_value(MetricTagId::RequestCount)
}

#[test]
fn shard_records_absorb_concatenates_retained_in_source_order() {
    let mut left =
        crate::capture::execute::capture_service::processors::ShardRecords::Retained(vec![
            retained_record(0),
            retained_record(2),
        ]);
    let right = crate::capture::execute::capture_service::processors::ShardRecords::Retained(vec![
        retained_record(1),
    ]);
    left.absorb(right).unwrap();
    let crate::capture::execute::capture_service::processors::ShardRecords::Retained(records) =
        left
    else {
        panic!("absorbing two retained shards must stay retained");
    };
    // Concatenation preserves source order (self then other); the coordinator
    // re-sorts by `request_index` later, so absorb itself does not reorder.
    assert_eq!(
        records
            .iter()
            .map(|record| record.ingest.request_index)
            .collect::<Vec<_>>(),
        vec![Some(0), Some(2), Some(1)],
    );
}

#[test]
fn shard_records_absorb_merges_folded_accumulators_and_errored() {
    let mut left = crate::capture::execute::capture_service::processors::ShardRecords::Folded {
        accumulator: Box::new(folded_accumulator(2)),
        errored: vec![retained_record(10)],
    };
    let right = crate::capture::execute::capture_service::processors::ShardRecords::Folded {
        accumulator: Box::new(folded_accumulator(3)),
        errored: vec![retained_record(11)],
    };
    left.absorb(right).unwrap();
    let crate::capture::execute::capture_service::processors::ShardRecords::Folded {
        accumulator,
        errored,
    } = left
    else {
        panic!("absorbing two folded shards must stay folded");
    };
    // The merged accumulator sums both shards' record counts (2 + 3)...
    assert_eq!(request_count(&accumulator), Some(5.0));
    // ...and the errored-record lists concatenate.
    assert_eq!(errored.len(), 2);
}

#[test]
fn processor_records_merge_absolute_slots_and_reject_overlap_before_mutation() {
    let folded = |slot| {
        let mut accumulator = MetricsAccumulator::with_config(MetricsConfig::default());
        let mut record =
            RecordIngest::minimal(slot as i64, slot as i64 + 1_000, MetricsPhase::Profiling);
        record.request_index = Some(slot);
        record.first_token_ns = Some(slot as i64 + 1);
        accumulator.process_record(&record);
        crate::capture::execute::capture_service::processors::ShardRecords::Folded {
            accumulator: Box::new(accumulator),
            errored: Vec::new(),
        }
    };
    let mut records = folded(19);
    records.absorb_processors(vec![folded(3)]).unwrap();
    assert!(records.absorb_processors(vec![folded(19)]).is_err());
    let crate::capture::execute::capture_service::processors::ShardRecords::Folded {
        accumulator,
        ..
    } = records
    else {
        panic!("folded")
    };
    assert_eq!(accumulator.ingested_count(), 2);
    assert_eq!(accumulator.column_store().row_count(), 20);
    assert_eq!(accumulator.column_store().start_ns()[3], 3.0);
    assert_eq!(accumulator.column_store().start_ns()[19], 19.0);
    assert!(accumulator.column_store().start_ns()[4].is_nan());
    let mut retained =
        crate::capture::execute::capture_service::processors::ShardRecords::Retained(vec![
            retained_record(19),
        ]);
    retained
        .absorb_processors(vec![
            crate::capture::execute::capture_service::processors::ShardRecords::Retained(vec![
                retained_record(3),
            ]),
        ])
        .unwrap();
    assert!(
        retained
            .absorb_processors(vec![
                crate::capture::execute::capture_service::processors::ShardRecords::Retained(vec![
                    retained_record(19)
                ])
            ])
            .is_err()
    );
    let crate::capture::execute::capture_service::processors::ShardRecords::Retained(records) =
        retained
    else {
        panic!("retained")
    };
    assert_eq!(
        records
            .iter()
            .map(|record| record.ingest.request_index)
            .collect::<Vec<_>>(),
        vec![Some(3), Some(19)]
    );
}

#[test]
fn processor_retained_batch_validates_all_partitions_before_mutation() {
    let mut records =
        crate::capture::execute::capture_service::processors::ShardRecords::Retained(vec![
            retained_record(19),
        ]);
    assert!(
        records
            .absorb_processors(vec![
                crate::capture::execute::capture_service::processors::ShardRecords::Retained(vec![
                    retained_record(3)
                ]),
                crate::capture::execute::capture_service::processors::ShardRecords::Retained(vec![
                    retained_record(3)
                ]),
            ])
            .is_err()
    );
    let crate::capture::execute::capture_service::processors::ShardRecords::Retained(rows) =
        &records
    else {
        panic!("retained")
    };
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].ingest.request_index, Some(19));
    records
        .absorb_processors(vec![
            crate::capture::execute::capture_service::processors::ShardRecords::Retained(vec![
                retained_record(7),
            ]),
            crate::capture::execute::capture_service::processors::ShardRecords::Retained(vec![
                retained_record(3),
            ]),
        ])
        .unwrap();
    let crate::capture::execute::capture_service::processors::ShardRecords::Retained(rows) =
        records
    else {
        panic!("retained")
    };
    assert_eq!(
        rows.iter()
            .map(|row| row.ingest.request_index)
            .collect::<Vec<_>>(),
        vec![Some(3), Some(7), Some(19)]
    );
}

#[test]
fn shard_records_absorb_rejects_storage_mode_mismatch() {
    let mut retained =
        crate::capture::execute::capture_service::processors::ShardRecords::Retained(vec![
            retained_record(0),
        ]);
    let folded = crate::capture::execute::capture_service::processors::ShardRecords::Folded {
        accumulator: Box::new(folded_accumulator(1)),
        errored: Vec::new(),
    };
    let error = retained.absorb(folded).unwrap_err().to_string();
    assert!(
        error.contains("storage mode"),
        "mixed retained/folded shards must fail closed, got: {error}"
    );
}

#[test]
fn scheduled_shard_outcome_absorb_concatenates_records_and_ors_flags() {
    let mut left = ScheduledShardOutcome {
        records: crate::capture::execute::capture_service::processors::ShardRecords::Retained(
            vec![retained_record(0)],
        ),
        prefix_cache_totals: PrefixCacheTotals::default(),
        selected_outputs: Vec::new(),
        native_output_receipts: Vec::new(),
        accuracy_captures: Vec::new(),
        was_cancelled: false,
        report_tail_throttled: false,
        has_warmup: true,
        phase_windows: Vec::new(),
        branch_stats: Default::default(),
        sessions_ended_on_truncation: 2,
        turns_skipped_on_truncation: 5,
    };
    let right = ScheduledShardOutcome {
        records: crate::capture::execute::capture_service::processors::ShardRecords::Retained(
            vec![retained_record(1)],
        ),
        prefix_cache_totals: PrefixCacheTotals::default(),
        selected_outputs: Vec::new(),
        native_output_receipts: Vec::new(),
        accuracy_captures: Vec::new(),
        // Cancellation on any shard must propagate; warmup ORs to true.
        was_cancelled: true,
        report_tail_throttled: true,
        has_warmup: false,
        phase_windows: Vec::new(),
        branch_stats: Default::default(),
        sessions_ended_on_truncation: 3,
        turns_skipped_on_truncation: 7,
    };
    left.absorb(right).unwrap();
    assert!(left.was_cancelled, "cancellation ORs across shards");
    assert!(
        left.report_tail_throttled,
        "report-tail disclosure ORs across shards"
    );
    assert!(left.has_warmup, "warmup presence ORs across shards");
    assert_eq!(
        left.sessions_ended_on_truncation, 5,
        "truncation early ends sum across shards"
    );
    assert_eq!(
        left.turns_skipped_on_truncation, 12,
        "skipped turns sum across shards"
    );
    let crate::capture::execute::capture_service::processors::ShardRecords::Retained(records) =
        left.records
    else {
        panic!("retained shards stay retained through outcome absorb");
    };
    assert_eq!(
        records.len(),
        2,
        "records concatenate through outcome absorb"
    );
}
