// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Repeated system-idle caps through native preparation, execution and capture.

#[path = "agentic_return_child_capture_tests.rs"]
mod return_child_capture_tests;

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use std::sync::Arc;

use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClockAnchor;
use aiperf_core::clock::SimClock;
use aiperf_core::clock::drive_sim;
use aiperf_core::model::distributed::issuance::DirectIssuanceAuthority;
use aiperf_core::model::exchange::cache_bust::CacheBustTarget;
use aiperf_core::model::exchange::credit::PreparedEndpointReference;
use aiperf_core::registry::EndpointId;
use aiperf_workloads::agentx::synth::ChatMessage;
use aiperf_workloads::agentx::trajectory_snapshot::CanonicalTraceIndex;
use serde_json::{Value, json};
use uuid::Uuid;
use {
    aiperf_core::endpoints::EndpointRegistry, aiperf_core::endpoints::PreparedEndpointTable,
    aiperf_core::endpoints::RawEndpointConfig,
};
use {
    aiperf_core::model::metrics::MetricsConfig, aiperf_core::model::metrics::Phase as MetricsPhase,
};
use {
    aiperf_results::records::writers::OutputsWallClock,
    aiperf_results::records::writers::write_raw_record_jsonl_row,
    aiperf_results::records::writers::write_record_jsonl_row,
};
use {
    aiperf_workloads::agentx::handoff::WarmupHandoff,
    aiperf_workloads::agentx::handoff::WarmupHandoffMode,
};
use {
    aiperf_workloads::agentx::loader::ReconstructedConversation,
    aiperf_workloads::agentx::loader::ReconstructedTurn,
};
use {
    aiperf_workloads::multiturn::ConversationSource,
    aiperf_workloads::multiturn::NativeDatasetConversationSource,
    aiperf_workloads::multiturn::PreparedEndpointTableResolver,
    aiperf_workloads::multiturn::prepare_resident_dataset,
};
use {
    aiperf_workloads::timing::GracePeriod, aiperf_workloads::timing::PhaseBranchStats,
    aiperf_workloads::timing::PhaseConfig, aiperf_workloads::timing::PhaseKind,
    aiperf_workloads::timing::PhaseObserver, aiperf_workloads::timing::PhaseStats,
    aiperf_workloads::timing::StopConfig,
};

use crate::capture::execute::capture_service::RunCapturePolicy;
use aiperf_workloads::scheduling::phase_identity::PhaseIdentity;
use {
    crate::capture::execute::capture::CapturePhaseProcessor,
    crate::capture::execute::capture::ConfiguredDispatcher,
    crate::capture::execute::capture::RunCapture,
};
use {
    crate::request::transport::dry_run::DryRunTransportConfigV2,
    crate::request::transport::dry_run::FakeRequestExecutorFactory,
};
use {
    crate::request::turn_execution::ExecutionBackendConfig,
    crate::request::turn_execution::RequestExecutorFactory,
};
use {
    aiperf_workloads::phase_decision::agentic_replay::AgenticPhase,
    aiperf_workloads::phase_decision::agentic_replay::AgenticReplayConfig,
    aiperf_workloads::phase_decision::agentic_replay::AgenticReplayWorkload,
    aiperf_workloads::phase_decision::agentic_replay::WarmupHandoffCarrier,
    aiperf_workloads::phase_decision::agentic_replay::new_warmup_handoff_carrier,
};
use {
    aiperf_workloads::scheduled_phase::runtime::ScheduledPhasePlan,
    aiperf_workloads::scheduled_phase::runtime::run_scheduled_phases,
};
use {
    aiperf_workloads::scheduling::agentic_tree::AgenticLanePlan,
    aiperf_workloads::scheduling::agentic_tree::build_tree_specs,
};
use {
    aiperf_workloads::scheduling::scheduled::ScheduledAncillaryPolicies,
    aiperf_workloads::scheduling::scheduled::Workload,
};

pub(super) fn conversations() -> Vec<ReconstructedConversation> {
    let timing = [
        (0.0, None),
        (10.0, Some(9.0)),
        (20.0, Some(9.0)),
        (30.0, Some(9.0)),
        (1031.0, Some(1000.0)),
        (1035.0, Some(3.0)),
        (3036.0, Some(2000.0)),
    ];
    vec![ReconstructedConversation {
        session_id: "root".into(),
        replay_scope_id: "root".into(),
        parent_conversation_id: None,
        turns: timing
            .into_iter()
            .enumerate()
            .map(|(index, (timestamp_ms, delay_ms))| ReconstructedTurn {
                timestamp_ms: Some(timestamp_ms),
                delay_ms,
                api_time_ms: Some(1.0),
                source_trace_id: "pair03-source".into(),
                // Source coordinates deliberately differ from original Vec positions.
                source_outer_idx: 90 + index as i64,
                source_inner_idx: None,
                source_kind: "weka_main".into(),
                model: "test-model".into(),
                max_tokens: 1,
                raw_messages: vec![ChatMessage::plain("user", format!("turn-{index}"))],
                reset_context: false,
                theoretical_prefix_cache_hit_blocks: 0,
                theoretical_prefix_cache_total_blocks: 1,
                input_kind: None,
                spawn_branch: Vec::new(),
                join_prerequisite: Vec::new(),
            })
            .collect(),
    }]
}

fn native_source(rows: &[ReconstructedConversation]) -> Box<dyn ConversationSource> {
    let dataset = aiperf_workloads::agentx::source_programs::compile_dataset(
        rows,
        true,
        false,
        CacheBustTarget::None,
        aiperf_workloads::agentx::source_programs::SourceInputCounts::Client(&str::len),
    )
    .unwrap();
    native_source_from_dataset(dataset)
}

pub(super) fn native_source_from_dataset(
    dataset: aiperf_workloads::dataset::Dataset,
) -> Box<dyn ConversationSource> {
    let endpoint_id = EndpointId::new("chat").unwrap();
    let endpoint = EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &endpoint_id,
            RawEndpointConfig {
                streaming: true,
                use_server_token_count: true,
                ..Default::default()
            },
        )
        .unwrap();
    let mut table = PreparedEndpointTable::new();
    let key = table.push(endpoint).unwrap();
    let resolver = Rc::new(
        PreparedEndpointTableResolver::single(
            Rc::new(table),
            PreparedEndpointReference { key, endpoint_id },
        )
        .unwrap(),
    );
    let resident = prepare_resident_dataset(
        dataset,
        resolver.as_ref(),
        "test-model",
        &aiperf_workloads::multiturn::DEFAULT_RESIDENT_DATASET_LOWERER,
    )
    .unwrap();
    Box::new(
        NativeDatasetConversationSource::sequential_with_prepared_resolver(
            aiperf_workloads::dataset::ResidentDatasetView::full(resident),
            "test-model",
            1,
            resolver,
        )
        .unwrap(),
    )
}

// Observe the finalized carrier before profiling setup consumes it. The accelerated
// cache-warmup contract requires profiling setup before the phase clock starts; on_phase_start is
// too late.
// Never fabricate resume state or retain the consumed carrier in production.
struct HandoffObserver {
    carrier: WarmupHandoffCarrier,
    seen: RefCell<Option<WarmupHandoff>>,
}

impl PhaseObserver for HandoffObserver {
    fn on_phase_start(&self, _: &PhaseConfig, _: PhaseStats) {}
    fn on_progress(&self, _: PhaseStats) {}
    fn on_sending_complete(&self, _: PhaseStats) {}

    fn on_phase_complete(&self, stats: PhaseStats, _: Option<PhaseBranchStats>) {
        if stats.kind == PhaseKind::Warmup {
            *self.seen.borrow_mut() = self.carrier.lock().unwrap().clone();
        }
    }
}

pub(super) fn phase_plan(
    rows: &[ReconstructedConversation],
    handoff: WarmupHandoffCarrier,
    capture: Rc<RunCapture>,
    is_warmup: bool,
    credit_dispatch: bool,
) -> ScheduledPhasePlan {
    let snapshot = CanonicalTraceIndex::build(rows)
        .unwrap()
        .snapshot_at("root", 5.0)
        .unwrap()
        .unwrap();
    let config = AgenticReplayConfig {
        phase: if is_warmup {
            AgenticPhase::Warmup
        } else {
            AgenticPhase::Profiling
        },
        system_idle_gap_cap_ms: Some(10.0),
        burst_phase_starts: false,
        benchmark_id: "pair03-repeated-idle".into(),
        cache_bust_target: CacheBustTarget::None,
        trees: Rc::new(build_tree_specs(rows).unwrap()),
        concurrency: 1,
        lanes: Arc::new(AgenticLanePlan {
            lanes: vec![snapshot],
            recycle_roots: vec!["root".into()],
            sampler_draws: 1,
            loop_layout: None,
        }),
        cache_warmup_duration_s: None,
        warmup_requests_per_lane: is_warmup.then_some(2),
        max_tokens_override: is_warmup.then_some(1),
        warmup_handoff: handoff,
        root_idle_gap_cap_seconds: None,
    };
    let workload = Rc::new(AgenticReplayWorkload::new(native_source(rows), config).unwrap());
    let kind = if is_warmup {
        PhaseKind::Warmup
    } else {
        PhaseKind::Profiling
    };
    let name = if is_warmup { "warmup" } else { "profiling" };
    let authored_index = (!is_warmup).then_some(0);
    let phase = PhaseConfig::new(
        name,
        kind,
        if is_warmup {
            StopConfig::default()
        } else {
            StopConfig {
                total_expected_requests: Some(4),
                expected_duration_ns: Some(30_000_000),
                ..Default::default()
            }
        },
    )
    .with_authored_phase_index(authored_index)
    .with_grace_period(GracePeriod::Infinite)
    .with_runtime_intervals(1_000_000, 1_000_000);
    let processor = Rc::new(CapturePhaseProcessor {
        capture,
        phase: if is_warmup {
            MetricsPhase::Warmup
        } else {
            MetricsPhase::Profiling
        },
        identity: PhaseIdentity {
            phase_index: usize::from(!is_warmup),
            authored_phase_index: authored_index,
            phase_name: name.into(),
            phase_kind: kind,
            profiling_index: (!is_warmup).then_some(0),
        },
        has_credit_timestamp: false,
        fanout: None,
    });
    ScheduledPhasePlan::new(
        phase,
        workload as Rc<dyn Workload>,
        ScheduledAncillaryPolicies::default(),
    )
    .with_start_ns(0)
    .with_credit_dispatch(credit_dispatch)
    .with_enforce_stop(false)
    .with_record_processors(vec![processor])
}

fn json_rows(bytes: &[u8]) -> Vec<Value> {
    std::str::from_utf8(bytes)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

fn row_ids(rows: &[Value]) -> HashSet<Uuid> {
    rows.iter()
        .map(|row| Uuid::parse_str(row["metadata"]["x_request_id"].as_str().unwrap()).unwrap())
        .collect()
}

fn assert_repeated_idle_caps(credit_dispatch: bool) {
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let outcome = drive_sim(clock, move |_| async move {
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
            HashMap::from([("warmup".to_owned(), 0), ("profiling".to_owned(), 3)]),
        ));
        let params: DryRunTransportConfigV2 = serde_json::from_value(json!({
            "ttft_ms": 1.0,
            "itl_ms": 0.0,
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
                model: "test-model".into(),
                transport: crate::request::turn_execution::ExecutionTransportPolicy {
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
            "test-model".into(),
            capture.clone(),
        ));
        dispatcher.reports.configure().unwrap();
        let reports = dispatcher.reports.clone();
        let rows = conversations();
        let handoff = new_warmup_handoff_carrier();
        let observer = Rc::new(HandoffObserver {
            carrier: handoff.clone(),
            seen: RefCell::new(None),
        });
        let report = run_scheduled_phases(
            vec![
                phase_plan(
                    &rows,
                    handoff.clone(),
                    capture.clone(),
                    true,
                    credit_dispatch,
                ),
                phase_plan(&rows, handoff, capture.clone(), false, credit_dispatch),
            ],
            runtime_clock.clone(),
            dispatcher,
            observer.clone(),
            aiperf_results::metrics::native_report_observer_factory(),
        )
        .await
        .unwrap();
        assert_eq!(report.phases.len(), 2);
        assert_eq!(report.reports.len(), 2);
        let warmup = &report.reports[0].report;
        let profiling = &report.reports[1].report;
        assert_eq!(
            warmup
                .turns
                .iter()
                .map(|turn| turn.turn_index)
                .collect::<Vec<_>>(),
            [0, 1, 2]
        );
        assert_eq!(
            profiling
                .turns
                .iter()
                .map(|turn| turn.turn_index)
                .collect::<Vec<_>>(),
            [3, 4, 5, 6]
        );
        // AgentX closes sessions only on the final root return.
        assert_eq!(report.phases[0].completed_sessions, 0);
        assert_eq!(report.phases[0].in_flight_sessions, 1);
        assert_eq!(report.phases[1].completed_sessions, 1);
        assert_eq!(report.phases[1].in_flight_sessions, 0);
        for phase in &report.phases {
            assert_eq!(phase.sent_sessions, 1);
            assert_eq!(phase.cancelled_sessions, 0);
            // The root stays live across warmup and completes on profiling's final turn.
            let is_warmup = phase.kind == PhaseKind::Warmup;
            assert_eq!(phase.completed_sessions, u64::from(!is_warmup));
            assert_eq!(phase.in_flight_sessions, u64::from(is_warmup));
            assert_eq!(phase.in_flight_requests, 0);
            assert_eq!(phase.pending_branch_work, 0);
            assert_eq!(phase.request_errors, 0);
            assert_eq!(phase.requests_cancelled, 0);
            assert!(!phase.forced_completion);
            assert!(!phase.was_cancelled);
        }
        assert_eq!(warmup.session_retire_errors, 0);
        assert_eq!(profiling.session_retire_errors, 0);
        let relative_issue_ns = profiling
            .turns
            .iter()
            .map(|turn| turn.issued_offset_ns - profiling.turns[0].issued_offset_ns)
            .collect::<Vec<_>>();
        assert_eq!(relative_issue_ns, [0, 11_000_000, 15_000_000, 26_000_000]);
        let profile_start = report.phases[1].start_ns.unwrap();
        assert!(profiling.turns[3].terminal_offset_ns.unwrap() < profile_start + 30_000_000);

        let boundary = observer
            .seen
            .borrow()
            .clone()
            .expect("real finalized handoff at warmup completion");
        assert_eq!(boundary.mode, WarmupHandoffMode::Pressure);
        assert_eq!(boundary.recycle_draws, 0);
        assert_eq!(boundary.lanes.len(), 1);
        let lane = boundary.lanes.get(&0).unwrap();
        assert_eq!(lane.root_template, "root");
        assert_eq!(lane.origin_ms, 5.0);
        assert_eq!(lane.marker_hex, None);
        assert_eq!(lane.members.len(), 1);
        let member = &lane.members[0];
        assert_eq!(member.template_id, "root");
        assert_eq!(member.session_uuid, lane.root_uuid);
        assert_eq!(member.next_turn_index, 3);
        assert!(!member.waiting_on_children);
        assert!(member.join_memberships.is_empty());
        assert!(lane.fired_branches.is_empty());
        assert_eq!(lane.completed_prefixes.get("root"), Some(&3));

        let turns = warmup
            .turns
            .iter()
            .chain(&profiling.turns)
            .collect::<Vec<_>>();
        let report_ids = turns.iter().map(|turn| turn.uuid).collect::<HashSet<_>>();
        assert_eq!(turns.len(), 7);
        assert_eq!(report_ids.len(), 7);
        for turn in &turns {
            assert_eq!(turn.conversation_id.as_deref(), Some("root"));
            assert_eq!(
                turn.x_correlation_id.as_deref(),
                Some(lane.root_uuid.as_str())
            );
            assert_eq!(turn.num_turns, 7);
        }
        let issued_times = turns
            .iter()
            .map(|turn| (turn.uuid, turn.issued_offset_ns))
            .collect::<HashMap<_, _>>();
        reports.seal_reports().await.unwrap();
        let drained = backend.drain_records(runtime_clock.now_ns()).unwrap();
        assert_eq!(drained.len(), 7);
        let backend_ids = drained
            .iter()
            .map(|(uuid, _)| *uuid)
            .collect::<HashSet<_>>();
        assert_eq!(backend_ids.len(), 7);
        assert_eq!(backend_ids, report_ids);
        backend.shutdown().await.unwrap();
        assert_eq!(capture.identities.borrow().len(), 7);
        assert_eq!(capture.labels.borrow().len(), 7);
        assert_eq!(capture.raw_exchanges.borrow().len(), 7);
        let records = capture.finish(&issued_times, drained).unwrap();
        assert_eq!(records.len(), 7);
        let captured_ids = records
            .iter()
            .map(|record| record.uuid)
            .collect::<HashSet<_>>();
        assert_eq!(captured_ids.len(), 7);
        assert_eq!(captured_ids, report_ids);

        let mut raw_bytes = Vec::new();
        let mut metric_bytes = Vec::new();
        for (index, record) in records.iter().enumerate() {
            assert_eq!(record.ingest.turn_index as usize, index);
            assert_eq!(record.x_correlation_id, lane.root_uuid);
            let source = record.ingest.replay_source.as_ref().unwrap();
            assert_eq!(source.trace_id, "pair03-source");
            assert_eq!(source.outer_index, 90 + index as i64);
            assert_eq!(source.inner_index, None);
            assert_eq!(source.kind, "weka_main");
            assert!(record.raw.is_some());
            assert!(!record.ingest.errored);
            assert!(!record.ingest.canceled);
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
        let raw = json_rows(&raw_bytes);
        let metric = json_rows(&metric_bytes);
        assert_eq!(raw.len(), 7);
        assert_eq!(metric.len(), 7);
        assert_eq!(row_ids(&raw).len(), 7);
        assert_eq!(row_ids(&metric).len(), 7);
        assert_eq!(row_ids(&raw), report_ids);
        assert_eq!(row_ids(&metric), report_ids);
        for artifact in [&raw, &metric] {
            for (index, row) in artifact.iter().enumerate() {
                let metadata = &row["metadata"];
                assert_eq!(metadata["turn_index"], json!(index));
                assert_eq!(
                    metadata["x_request_id"],
                    json!(records[index].uuid.to_string())
                );
                assert_eq!(metadata["x_correlation_id"], json!(lane.root_uuid));
                assert_eq!(metadata["root_correlation_id"], json!(lane.root_uuid));
                assert_eq!(metadata["source_trace_id"], json!("pair03-source"));
                assert_eq!(metadata["source_outer_idx"], json!(90 + index));
                assert_eq!(metadata["agent_depth"], json!(0));
                assert_eq!(metadata["was_cancelled"], json!(false));
                assert_eq!(
                    metadata["phase_kind"],
                    json!(if index < 3 { "warmup" } else { "profiling" })
                );
                if index < 3 {
                    for key in ["phase_name", "phase_index", "profiling_index"] {
                        assert!(
                            metadata.get(key).is_none(),
                            "synthetic warmup {key}: {metadata}"
                        );
                    }
                } else {
                    assert_eq!(metadata["phase_name"], json!("profiling"));
                    assert_eq!(metadata["phase_index"], json!(0));
                    assert_eq!(metadata["profiling_index"], json!(0));
                }
            }
        }
    });
    assert!(
        !outcome.deadlocked,
        "real replay/capture pipeline must drain"
    );
}

#[test]
fn repeated_system_idle_caps_rearm_after_warmup_with_awaited_executor() {
    assert_repeated_idle_caps(false);
}

#[test]
fn repeated_system_idle_caps_rearm_after_warmup_with_credit_executor() {
    assert_repeated_idle_caps(true);
}

/// The oracle emits one INFO `Global system-idle cap summary` per configured
/// phase, with the positive-shift count and skipped time. Both plans in this
/// harness configure a 10 ms cap, so the SimClock run must log exactly two,
/// and the active cap must have advanced at least one timer.
#[test]
fn system_idle_cap_summary_is_logged_once_per_configured_phase() {
    use std::io::Write;
    use std::sync::Mutex;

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
        .with_max_level(tracing::Level::INFO)
        .without_time()
        .with_ansi(false)
        .with_writer(move || CaptureWriter(writer_bytes.clone()))
        .finish();
    tracing::subscriber::with_default(subscriber, || assert_repeated_idle_caps(false));

    let captured = String::from_utf8(bytes.lock().unwrap().clone()).unwrap();
    let summaries: Vec<&str> = captured
        .lines()
        .filter(|line| line.contains("Global system-idle cap summary:"))
        .collect();
    assert_eq!(
        summaries.len(),
        2,
        "one summary per configured phase: {captured}"
    );
    for line in &summaries {
        assert!(line.contains("limit=0.01s"), "{line}");
    }
    let jumps: Vec<u64> = summaries
        .iter()
        .map(|line| {
            line.split("jumps=")
                .nth(1)
                .and_then(|rest| rest.split(',').next())
                .and_then(|value| value.parse().ok())
                .unwrap_or_else(|| panic!("summary has a jumps count: {line}"))
        })
        .collect();
    assert!(
        jumps.iter().any(|&count| count > 0),
        "the active cap must have advanced at least one timer: {jumps:?}"
    );
}
