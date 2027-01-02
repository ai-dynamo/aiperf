// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Original source operands through strict prepared archives and actual replay populations.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::rc::Rc;
use std::sync::Arc;

use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClockAnchor;
use aiperf_core::clock::SimClock;
use aiperf_core::model::distributed::issuance::DirectIssuanceAuthority;
use aiperf_core::model::exchange::cache_bust::CacheBustTarget;
use aiperf_core::model::metrics::{AccumulatorSummary, MetricsConfig, Phase};
use aiperf_core::model::report::metric_tag::MetricTagId;
use aiperf_results::records::{OutputsWallClock, RecordArtifact, write_records_jsonl};
use aiperf_workloads::agentx::loader::{ReconstructedConversation, SpawnBranch};
use aiperf_workloads::agentx::trajectory_snapshot::CanonicalTraceIndex;
use aiperf_workloads::timing::{
    GracePeriod, NoopPhaseObserver, PhaseConfig, PhaseKind, StopConfig,
};
use serde_json::{Value, json};

#[path = "../support/pool_wakes.rs"]
mod pool_wakes;
#[path = "../support/prefix_source_fixtures.rs"]
mod prefix_source_fixtures;
use aiperf_engine::capture::execute::prefix_cache::PrefixCacheLookup;
use aiperf_engine::kernel::output_worker::RecordLanePaths;
use aiperf_engine::phase::precache::RuntimePreparedInputSnapshot;
use aiperf_workloads::input::dataset_input::PreparedDatasetInput;
use aiperf_workloads::input::dataset_input::integration_support::PreparedDatasetInputProbeParts;
use aiperf_workloads::plan::CanonicalDatasetPlan;
use aiperf_workloads::scheduling::agentic_tree::{
    AgenticLanePlan, build_tree_specs, empty_warmup_handoff_carrier, validate_agentic_plan,
};
use aiperf_workloads::scheduling::phase_identity::PhaseIdentity;
use aiperf_workloads::scheduling::scheduled::{ScheduledAncillaryPolicies, Workload};
use prefix_source_fixtures::{assert_ratio, conversations, native_source_from_dataset};
use {
    aiperf_engine::capture::execute::capture::CapturePhaseProcessor,
    aiperf_engine::capture::execute::capture::RunCapture,
};
use {
    aiperf_engine::capture::execute::capture_service::CaptureService,
    aiperf_engine::capture::execute::capture_service::CaptureServiceRequest,
    aiperf_engine::capture::execute::capture_service::RunCapturePolicy,
};
use {
    aiperf_engine::phase::execute::plan::NativeStaticAccuracyPlan,
    aiperf_engine::phase::execute::plan::StaticAccuracyEvaluatorFactory,
    aiperf_engine::phase::execute::plan::StaticAccuracyEvaluatorProcessSpec,
};

type NativeDatasetPlan = CanonicalDatasetPlan<NativeStaticAccuracyPlan>;
use {
    aiperf_engine::request::transport::dry_run::DryRunTransportConfigV2,
    aiperf_engine::request::transport::dry_run::FakeRequestExecutorFactory,
};
use {
    aiperf_engine::request::turn_execution::ExecutionBackendConfig,
    aiperf_engine::request::turn_execution::RequestExecutorFactory,
};
use {
    aiperf_workloads::phase_decision::agentic_replay::AgenticPhase,
    aiperf_workloads::phase_decision::agentic_replay::AgenticReplayConfig,
    aiperf_workloads::phase_decision::agentic_replay::AgenticReplayWorkload,
    aiperf_workloads::phase_decision::agentic_replay::new_warmup_handoff_carrier,
};
use {
    aiperf_workloads::scheduled_phase::runtime::ScheduledPhasePlan,
    aiperf_workloads::scheduled_phase::runtime::run_scheduled_phases,
};

#[derive(Debug)]
struct NeverEvaluator;

#[async_trait::async_trait(?Send)]
impl StaticAccuracyEvaluatorFactory for NeverEvaluator {
    async fn spawn(
        &self,
        _: &StaticAccuracyEvaluatorProcessSpec,
    ) -> anyhow::Result<Box<dyn aiperf_results::accuracy::AccuracyEvaluator>> {
        anyhow::bail!("scheduled archive test must never spawn an accuracy evaluator")
    }
}

fn prepared(rows: &[ReconstructedConversation], t_star_ms: f64) -> PreparedDatasetInput {
    let dataset = aiperf_workloads::agentx::source_programs::compile_dataset(
        rows,
        true,
        false,
        CacheBustTarget::None,
        aiperf_workloads::agentx::source_programs::SourceInputCounts::Client(&str::len),
    )
    .unwrap();
    let snapshot = CanonicalTraceIndex::build(rows)
        .unwrap()
        .snapshot_at("root", t_star_ms)
        .unwrap()
        .unwrap();
    let trees = Arc::new(build_tree_specs(rows).unwrap());
    let lanes = Arc::new(AgenticLanePlan {
        lanes: vec![snapshot],
        recycle_roots: vec!["root".into()],
        sampler_draws: 1,
        loop_layout: None,
    });
    validate_agentic_plan(&dataset, &trees, &lanes).unwrap();
    PreparedDatasetInputProbeParts {
        dataset: Arc::new(dataset),
        resident_endpoint_binding: None,
        random_seed: Some(17),
        default_output_tokens: 1,
        skip_inputs_json: true,
        cache_bust_target: None,
        agentic_cache_bust_target: Some(CacheBustTarget::None),
        agentic_trees: trees,
        agentic_lanes: lanes,
        warmup_handoff: empty_warmup_handoff_carrier(),
        end_conversation_on_truncation: false,
    }
    .into_prepared_input()
}

struct Completed {
    rows: Vec<Value>,
    warmup: AccumulatorSummary,
    profiling: AccumulatorSummary,
    authored: AccumulatorSummary,
}

/// Runs one supported central issuer pipeline, not an independent shard layout.
fn execute(
    input: PreparedDatasetInput,
    warmup: bool,
    quota: Option<u32>,
    requests: u64,
    folded: bool,
) -> Completed {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let dir = tempfile::tempdir().unwrap();
    let records_path = dir.path().join("completed.jsonl");
    let path = records_path.clone();
    let summaries = Rc::new(RefCell::new(None));
    let completed_summaries = summaries.clone();
    pool_wakes::drive_sim_body_with_pool_wakes(clock, async move {
        let metrics = MetricsConfig::default();
        let lookup = PrefixCacheLookup::from_trees(input.agentic_trees.clone())
            .unwrap()
            .unwrap();
        let parameters: DryRunTransportConfigV2 = serde_json::from_value(json!({
            "ttft_ms": 1.0, "itl_ms": 0.0, "ttft_jitter_cv": 0.0, "itl_jitter_cv": 0.0, "clock": "sim"
        })).unwrap();
        let backend = FakeRequestExecutorFactory::new(parameters.params())
            .build(ExecutionBackendConfig {
                workers: 1,
                coordinator_clock: runtime_clock.clone(),
                real_clock_anchor: RealClockAnchor::now(),
                base_urls: vec!["http://dry-run.invalid".into()],
                model: "test-model".into(),
                transport: Default::default(),
                prepared_endpoints: None,
                credit_materializer: None,
                worker_labels: None,
                virtual_worker_width: None,
                token_accounting: None,
                content_server_base: None,
            })
            .unwrap();
        backend.set_run_origin(0).unwrap();
        let warmup_slots = if warmup {
            input
                .agentic_lanes
                .lanes
                .iter()
                .map(|lane| {
                    lane.members
                        .iter()
                        .filter(|member| member.next_turn_index > 0)
                        .count()
                })
                .sum::<usize>()
                + quota.unwrap_or(0) as usize * input.agentic_lanes.lanes.len()
        } else {
            0
        };
        let output = aiperf_engine::kernel::output_worker::OutputWorker::start().unwrap();
        let service = CaptureService::build(CaptureServiceRequest {
            request_checkpoint: None,
            output_worker: Some(output.handle()),
            selected_outputs: None,
            profile_contract:
                aiperf_core::model::report::profile_contract::ProfileArtifactContract::Native,
            clock: runtime_clock.clone(),
            origin_ns: 0,
            metrics_config: metrics.clone(),
            policy: RunCapturePolicy {
                is_raw_enabled: false,
                needs_live_record: false,
                needs_adaptive_record: false,
                is_exact_fold: folded,
                drops_agentic_overflow_records: true,
            },
            issuance: Rc::new(DirectIssuanceAuthority::new()),
            phase_ordinal_bases: HashMap::from([
                ("warmup".to_owned(), 0),
                ("profiling".to_owned(), warmup_slots),
            ]),
            lane_paths: RecordLanePaths {
                records: Some(RecordArtifact {
                    path: path.clone(),
                    wall_clock: OutputsWallClock::Virtual,
                }),
                ..Default::default()
            },
            execution_backend: backend.clone(),
            model: "test-model".into(),
            worker_label: None,
            prefix_cache_lookup: Some(lookup),
        })
        .unwrap()
        .into_probe_parts();
        let capture: Rc<RunCapture> = service.capture;
        let handoff = new_warmup_handoff_carrier();
        let mut plans = Vec::new();
        for is_warmup in [true, false] {
            if is_warmup && !warmup {
                continue;
            }
            let phase = if is_warmup {
                AgenticPhase::Warmup
            } else {
                AgenticPhase::Profiling
            };
            let kind = if is_warmup {
                PhaseKind::Warmup
            } else {
                PhaseKind::Profiling
            };
            let role = if is_warmup {
                Phase::Warmup
            } else {
                Phase::Profiling
            };
            let name = if is_warmup {
                "warmup"
            } else {
                "profile-source"
            };
            let authored = (!is_warmup).then_some(7);
            let execution = plans.len();
            let config = AgenticReplayConfig {
                phase,
                system_idle_gap_cap_ms: Some(10.0),
                burst_phase_starts: false,
                benchmark_id: "prefix-source-propagation".into(),
                cache_bust_target: CacheBustTarget::None,
                trees: Rc::new(input.agentic_trees.as_ref().clone()),
                concurrency: 1,
                lanes: input.agentic_lanes.clone(),
                cache_warmup_duration_s: None,
                warmup_requests_per_lane: if is_warmup { quota } else { None },
                max_tokens_override: None,
                warmup_handoff: handoff.clone(),
                root_idle_gap_cap_seconds: None,
            };
            // This consumes the actual admitted/restored immutable dataset. There
            // is no source-row recompile or body/token reconstruction in this path.
            let source = native_source_from_dataset(input.dataset.as_ref().clone());
            let workload = Rc::new(AgenticReplayWorkload::new(source, config).unwrap());
            let stop = if is_warmup {
                StopConfig::default()
            } else {
                StopConfig {
                    total_expected_requests: Some(requests),
                    expected_duration_ns: Some(1_000_000_000),
                    ..Default::default()
                }
            };
            let lifecycle = PhaseConfig::new(name, kind, stop)
                .with_authored_phase_index(authored)
                .with_grace_period(GracePeriod::Infinite)
                .with_runtime_intervals(1_000_000, 1_000_000);
            let processor = Rc::new(CapturePhaseProcessor {
                capture: capture.clone(),
                phase: role,
                identity: PhaseIdentity {
                    phase_index: execution,
                    authored_phase_index: authored,
                    phase_name: name.into(),
                    phase_kind: kind,
                    profiling_index: (!is_warmup).then_some(0),
                },
                has_credit_timestamp: false,
                fanout: None,
            });
            plans.push(
                ScheduledPhasePlan::new(
                    lifecycle,
                    workload as Rc<dyn Workload>,
                    ScheduledAncillaryPolicies::default(),
                )
                .with_start_ns(0)
                .with_credit_dispatch(true)
                .with_enforce_stop(false)
                .with_record_processors(vec![processor]),
            );
        }
        let phased = run_scheduled_phases(
            plans,
            runtime_clock.clone(),
            service.dispatcher,
            Rc::new(NoopPhaseObserver),
            aiperf_results::metrics::native_report_observer_factory(),
        )
        .await
        .unwrap();
        assert!(
            phased
                .phases
                .iter()
                .all(|phase| !phase.was_cancelled && phase.request_errors == 0)
        );
        let issued = phased
            .reports
            .iter()
            .flat_map(|report| &report.report.turns)
            .map(|turn| (turn.uuid, turn.issued_offset_ns))
            .collect::<HashMap<_, _>>();
        service.reports.seal_reports().await.unwrap();
        let drained = if folded {
            Vec::new()
        } else {
            backend.drain_records(runtime_clock.now_ns()).unwrap()
        };
        backend.shutdown().await.unwrap();
        let retained = if folded {
            Vec::new()
        } else {
            capture.finish_for_probe(&issued, drained).unwrap()
        };
        if folded {
            aiperf_engine::capture::output_probes::finish_record_lane(&capture)
                .await
                .unwrap();
        } else {
            write_records_jsonl(
                &path,
                &retained,
                &metrics,
                false,
                &OutputsWallClock::Virtual,
            )
            .unwrap();
        }
        output.shutdown().await.unwrap();
        let totals = capture.prefix_cache_totals(&retained).unwrap();
        let mut warmup = AccumulatorSummary::default();
        let mut profiling = AccumulatorSummary::default();
        let mut authored = AccumulatorSummary::default();
        totals.inject_summary(Phase::Warmup, &mut warmup);
        totals.inject_summary(Phase::Profiling, &mut profiling);
        totals.inject_authored(7, Phase::Profiling, &mut authored);
        *completed_summaries.borrow_mut() = Some((warmup, profiling, authored));
    });
    let (warmup, profiling, authored) = summaries.borrow_mut().take().unwrap();
    let rows = std::fs::read_to_string(records_path)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str::<Value>(line).unwrap())
        .collect();
    Completed {
        rows,
        warmup,
        profiling,
        authored,
    }
}

fn population(completed: &Completed) -> Vec<(String, String, u64)> {
    let mut rows = completed
        .rows
        .iter()
        .map(|row| {
            let metadata = &row["metadata"];
            (
                metadata["benchmark_phase"].as_str().unwrap().into(),
                metadata["conversation_id"].as_str().unwrap().into(),
                metadata["turn_index"].as_u64().unwrap(),
            )
        })
        .collect::<Vec<_>>();
    rows.sort();
    rows
}

/// Independent expected operands come from pre-archive reconstructed source,
/// joined to ACTUAL completed rows, not the runtime lookup or requested budget.
fn reconcile(source: &[ReconstructedConversation], completed: &Completed) {
    let mut ids = BTreeSet::new();
    let mut counts: BTreeMap<&str, (u64, u64)> = BTreeMap::new();
    for row in &completed.rows {
        assert!(row.get("error").is_none_or(Value::is_null), "{row}");
        let metadata = &row["metadata"];
        assert_eq!(metadata["was_cancelled"], false);
        assert_eq!(metadata["context_overflow_skip"], false);
        assert!(ids.insert(metadata["x_request_id"].as_str().unwrap().to_owned()));
        let member = metadata["conversation_id"].as_str().unwrap();
        let position = metadata["turn_index"].as_u64().unwrap() as usize;
        let conversation = source
            .iter()
            .find(|conversation| conversation.session_id == member)
            .unwrap();
        let turn = &conversation.turns[position];
        assert_eq!(metadata["source_outer_idx"], turn.source_outer_idx);
        assert_eq!(metadata["source_trace_id"], turn.source_trace_id);
        let total = turn.theoretical_prefix_cache_total_blocks;
        if total > 0 {
            let pair = counts
                .entry(metadata["benchmark_phase"].as_str().unwrap())
                .or_default();
            pair.0 += turn.theoretical_prefix_cache_hit_blocks.clamp(0, total) as u64;
            pair.1 += total as u64;
        }
    }
    for (phase, summary) in [
        ("warmup", &completed.warmup),
        ("profiling", &completed.profiling),
    ] {
        match counts.get(phase) {
            Some(&(hits, total)) => assert_ratio(summary, hits, total),
            None => assert!(
                summary
                    .result(MetricTagId::TheoreticalPrefixCacheHit)
                    .is_none()
            ),
        }
    }
    if let Some(&(hits, total)) = counts.get("profiling") {
        assert_ratio(&completed.authored, hits, total);
    }
}

#[test]
fn strict_nonzero_archive_executes_restored_programs_and_cache_lookup() {
    let mut source = conversations();
    for (turn, (hits, total)) in source[0].turns.iter_mut().zip([
        (5, 10),
        (2, 4),
        (7, 14),
        (1, 2),
        (90, 100),
        (-8, 3),
        (77, 0),
    ]) {
        turn.theoretical_prefix_cache_hit_blocks = hits;
        turn.theoretical_prefix_cache_total_blocks = total;
    }
    let plan = NativeDatasetPlan::PreparedLinear(prepared(&source, 5.0));
    let bytes = RuntimePreparedInputSnapshot::from_dataset_plan(&plan)
        .unwrap()
        .encode()
        .unwrap();
    let decoded = RuntimePreparedInputSnapshot::decode(&bytes).unwrap();
    assert_eq!(decoded.encode().unwrap(), bytes);
    for folded in [false, true] {
        let NativeDatasetPlan::PreparedLinear(restored) =
            decoded.restore(Arc::new(NeverEvaluator)).unwrap()
        else {
            panic!("expected strict scheduled archive");
        };
        let fresh = execute(prepared(&source, 5.0), true, Some(2), 4, folded);
        let archived = execute(restored, true, Some(2), 4, folded);
        assert_eq!(fresh.rows.len(), 7);
        assert_eq!(population(&fresh), population(&archived));
        reconcile(&source, &fresh);
        reconcile(&source, &archived);
        assert_ratio(&archived.warmup, 14, 28);
        assert_ratio(&archived.profiling, 91, 105);
    }
}

fn child_fixture(repeated: bool) -> Vec<ReconstructedConversation> {
    let mut source = conversations();
    source[0].turns.truncate(2);
    let mut child = source[0].clone();
    child.session_id = "child".into();
    child.parent_conversation_id = Some("root".into());
    child.turns.truncate(if repeated { 1 } else { 2 });
    child.turns[0].timestamp_ms = Some(5.0);
    child.turns[0].delay_ms = None;
    child.turns[0].source_outer_idx = 701;
    child.turns[0].theoretical_prefix_cache_hit_blocks = if repeated { 7 } else { 8 };
    child.turns[0].theoretical_prefix_cache_total_blocks = if repeated { 11 } else { 13 };
    if !repeated {
        child.turns[1].timestamp_ms = Some(20.0);
        child.turns[1].delay_ms = Some(14.0);
        child.turns[1].source_outer_idx = 709;
        child.turns[1].theoretical_prefix_cache_hit_blocks = 19;
        child.turns[1].theoretical_prefix_cache_total_blocks = 29;
    }
    source[0].turns[0].theoretical_prefix_cache_hit_blocks = 1;
    source[0].turns[0].theoretical_prefix_cache_total_blocks = 2;
    source[0].turns[1].theoretical_prefix_cache_hit_blocks = 3;
    source[0].turns[1].theoretical_prefix_cache_total_blocks = 5;
    source[0].turns[0].spawn_branch.push(SpawnBranch {
        branch_id: "child-facts".into(),
        source_order: 0,
        child_session_ids: if repeated {
            vec!["child".into(), "child".into()]
        } else {
            vec!["child".into()]
        },
        background: true,
        mode_fork: false,
        start_timestamp_ms: Some(5.0),
        overlaps_parent_issue: false,
    });
    source.push(child);
    source
}

#[test]
fn rootless_snapshot_child_primer_and_completion_use_original_child_blocks() {
    let source = child_fixture(false);
    let input = prepared(&source, 15.0);
    let snapshot = &input.agentic_lanes.lanes[0];
    assert_eq!(snapshot.root_id, "root");
    assert_eq!(snapshot.completed_prefixes.get("root"), Some(&2));
    assert_eq!(snapshot.members.len(), 1);
    assert_eq!(snapshot.members[0].template_id, "child");
    assert_eq!(snapshot.members[0].next_turn_index, 1);
    for folded in [false, true] {
        let completed = execute(prepared(&source, 15.0), true, None, 1, folded);
        assert_eq!(
            population(&completed),
            vec![
                ("profiling".into(), "child".into(), 1),
                ("warmup".into(), "child".into(), 0)
            ]
        );
        reconcile(&source, &completed);
        assert_ratio(&completed.warmup, 8, 13);
        assert_ratio(&completed.profiling, 19, 29);
        let roots = completed
            .rows
            .iter()
            .map(|row| row["metadata"]["root_correlation_id"].as_str().unwrap())
            .collect::<BTreeSet<_>>();
        assert_eq!(
            roots.len(),
            1,
            "same rootless instance crosses the warmup handoff"
        );
        assert!(completed.rows.iter().all(
            |row| row["metadata"]["x_correlation_id"] != row["metadata"]["root_correlation_id"]
        ));
    }
}

#[test]
fn repeated_child_occurrences_and_whole_tree_recycle_reuse_source_not_runtime_ids() {
    let source = child_fixture(true);
    for folded in [false, true] {
        let completed = execute(prepared(&source, 0.0), false, None, 8, folded);
        assert_eq!(completed.rows.len(), 8);
        reconcile(&source, &completed);
        assert_ratio(&completed.profiling, 36, 58);
        assert!(
            completed
                .warmup
                .result(MetricTagId::TheoreticalPrefixCacheHit)
                .is_none()
        );
        let mut roots: BTreeMap<&str, Vec<&Value>> = BTreeMap::new();
        for row in &completed.rows {
            roots
                .entry(row["metadata"]["root_correlation_id"].as_str().unwrap())
                .or_default()
                .push(row);
        }
        assert_eq!(
            roots.len(),
            2,
            "one complete tree plus one whole-tree recycle"
        );
        for rows in roots.values() {
            let children = rows
                .iter()
                .filter(|row| row["metadata"]["conversation_id"] == "child")
                .collect::<Vec<_>>();
            assert_eq!(rows.len(), 4);
            assert_eq!(children.len(), 2);
            let sessions = children
                .iter()
                .map(|row| row["metadata"]["x_correlation_id"].as_str().unwrap())
                .collect::<BTreeSet<_>>();
            assert_eq!(
                sessions.len(),
                2,
                "same source child has distinct occurrence UUIDs"
            );
            assert!(children.iter().all(|row| row["metadata"]["turn_index"] == 0
                && row["metadata"]["source_outer_idx"] == 701));
        }
        let root_requests = completed
            .rows
            .iter()
            .filter(|row| {
                row["metadata"]["conversation_id"] == "root" && row["metadata"]["turn_index"] == 0
            })
            .collect::<Vec<_>>();
        assert_eq!(root_requests.len(), 2);
        assert_ne!(
            root_requests[0]["metadata"]["x_correlation_id"],
            root_requests[1]["metadata"]["x_correlation_id"]
        );
    }
}
