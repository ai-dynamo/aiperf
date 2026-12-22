// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tests for the parent module.

use super::partial_inputs::*;
use crate::prepared_run::PreparedRunFailure;
use aiperf_core::config::model::phase::PhaseSessions;
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashSet};
use std::rc::Rc;
use std::sync::Arc;

use crate::graph::errors::TraceError;
use {crate::adaptive::SharedWindowSampler, crate::adaptive::TumblingWindowSampler};
use {
    crate::graph::replay::CompletedReplayTask, crate::graph::replay::ReplayCheckpoint,
    crate::graph::replay::ReplayRunIdentity,
};
use {crate::graph::tstar::GraphSamplingStrategy, crate::input::graph_input::CacheBustTarget};
use {crate::graph::tstar::sampler_random_seed, crate::graph::tstar::sampler_shuffle_seed};
use {crate::graph::workload::GraphWorkloadReport, crate::graph::workload::TraceAdmissionInfo};
use {
    aiperf_core::model::graph::driver::ReplayTaskIdentity,
    aiperf_core::model::graph::driver::ReplayTraceMetadata,
};
use {
    aiperf_core::model::graph::model::ExecutableGraphNode,
    aiperf_core::model::graph::model::GraphRecord,
    aiperf_core::model::graph::model::GraphTracePlan,
    aiperf_core::model::graph::model::GraphTraceProgram,
    aiperf_core::model::graph::model::TraceRecord,
};

/// Blocking adapter for the async trace seam, so the source-arithmetic
/// tests below stay straight-line `from_fn` draws. Test-only: production
/// always awaits `next_trace` directly.
trait BlockingTraceSource {
    fn next_trace_blocking(
        &self,
    ) -> std::result::Result<Option<GraphTraceProgram>, GraphWorkloadError>;
}

impl<T: GraphTraceSource + ?Sized> BlockingTraceSource for T {
    fn next_trace_blocking(
        &self,
    ) -> std::result::Result<Option<GraphTraceProgram>, GraphWorkloadError> {
        tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("a current-thread runtime for a synchronous source test")
            .block_on(self.next_trace())
    }
}
use aiperf_core::segment_store::LayeredSegmentBuilder;
use uuid::Uuid;
use {crate::timing::PhaseReturn, crate::timing::PhaseSend};

/// Drops every event; the anchor sink under test only needs a successor.
struct DiscardingEventSink;

impl GraphExecutionEventSink for DiscardingEventSink {
    fn emit(&self, _event: GraphExecutionEvent) -> std::result::Result<(), TraceError> {
        Ok(())
    }
}

/// A real `NodeFinished` event, routed through `StreamAnchorEventSink`,
/// releases the stream slot of the root execution instance it names, and
/// only when it names that root's anchor node. No trace completion is
/// reported, so the successor's start time can come only from the anchor.
#[test]
fn a_node_finished_event_on_the_anchor_releases_the_stream_slot() {
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    let plans = vec![
        pressure_one_node_plan("tree-0"),
        pressure_one_node_plan("tree-1"),
    ];
    let start = |tree_index: u64, restart_delay_ms: u64| StreamStart {
        tree_index,
        concurrent_streams: 1,
        startup_interval_ms: 0,
        restart_delay_ms,
        start_deadline_ms: None,
        anchor_node_id: "n_0".into(),
    };
    let mut input = wrap_policy_input(2);
    input.programs = plans
        .iter()
        .cloned()
        .zip([start(0, 0), start(1, 40)])
        .map(|(plan, stream)| {
            let mut program = GraphTraceProgram::static_graph(plan);
            program.driver = program.driver.with_stream_start(stream);
            program
        })
        .collect();
    let board = StreamAnchorBoard::new();
    let source = build_stream_paced_source(
        clock.clone(),
        &input,
        plans,
        board.clone(),
        None,
        None,
        GraphTraceInstanceSequence::default(),
    )
    .unwrap();
    let sink = StreamAnchorEventSink {
        inner: Arc::new(DiscardingEventSink),
        board,
    };
    let finished = |trace_id: &str, node_id: &str, at_ns: i64| {
        let mut finished = fixture_operation(&graph_phase_record(trace_id, false, false));
        finished.run_origin_ns = 0;
        finished.settlement.at_ns = at_ns;
        GraphExecutionEvent::NodeFinished {
            trace_id: trace_id.to_owned(),
            node_id: Some(node_id.to_owned()),
            issue: None,
            finished,
        }
    };
    let started = Rc::new(RefCell::new(Vec::new()));
    let recorded = started.clone();
    let driver_clock = clock.clone();
    let output = aiperf_core::clock::drive_sim(clock.clone(), move |_handle| async move {
        let origin = driver_clock.now_ns();
        let first = source.next_trace().await.unwrap().unwrap();
        let first_id = first.profiling.trace.id.clone();
        assert!(first_id.starts_with("tree-0::instance-"), "{first_id}");
        let emit_clock = driver_clock.clone();
        tokio::task::spawn_local(async move {
            let ms = 1_000_000_i64;
            emit_clock.clone().sleep(50 * ms).await;
            // A non-anchor node and the bare template id release nothing.
            sink.emit(finished(&first_id, "other", emit_clock.now_ns()))
                .unwrap();
            sink.emit(finished("tree-0", "n_0", emit_clock.now_ns()))
                .unwrap();
            emit_clock.clone().sleep(50 * ms).await;
            sink.emit(finished(&first_id, "n_0", emit_clock.now_ns()))
                .unwrap();
        });
        let second = source.next_trace().await.unwrap().unwrap();
        recorded.borrow_mut().push((
            second.profiling.trace.id.clone(),
            (driver_clock.now_ns() - origin) / 1_000_000,
        ));
    });
    assert!(!output.deadlocked);
    let started = started.borrow();
    assert_eq!(started.len(), 1);
    assert!(started[0].0.starts_with("tree-1::instance-"), "{started:?}");
    // Anchor at 100 ms plus tree 1's 40 ms restart delay.
    assert_eq!(started[0].1, 140, "{started:?}");
}

#[tokio::test(flavor = "current_thread")]
async fn on_demand_trigger_publishes_one_census_per_request() {
    let recorded = Rc::new(RecordingInventorySink::default());
    let trigger = Arc::new(MemoryCensusTrigger::default());
    let clock: Rc<dyn Clock> = Rc::new(aiperf_core::clock::SimClock::new());
    let observer = OnDemandCensusObserver {
        delegate: Rc::new(NoopPhaseObserver),
        trigger: trigger.clone(),
        sink: recorded.clone(),
        placements: Rc::new(Vec::new()),
        clock,
        admission_root: aiperf_core::host_probe::memory_footprint::MemoryTracker::default()
            .finish(),
        in_flight: Rc::new(RefCell::new(None)),
    };
    tokio::task::LocalSet::new()
        .run_until(async {
            observer.maybe_census();
            assert!(recorded.0.borrow().is_empty(), "no request, no census");
            assert!(trigger.request());
            observer.maybe_census();
            tokio::task::yield_now().await;
            assert_eq!(
                recorded.0.borrow().as_slice(),
                &[MemoryInventoryPointV2::OnDemand]
            );
            assert!(!trigger.is_pending(), "the request is consumed");
            observer.maybe_census();
            tokio::task::yield_now().await;
            assert_eq!(
                recorded.0.borrow().len(),
                1,
                "requests do not queue into repeated censuses"
            );
            // A completed census frees the next request.
            assert!(trigger.request());
            observer.maybe_census();
            tokio::task::yield_now().await;
            assert_eq!(
                recorded.0.borrow().len(),
                2,
                "a completed census frees the next request"
            );
        })
        .await;
}

use super::*;

fn prepare_handoff_control(index: usize, warmup: bool) -> (PhaseSpec, PreparedGraphPhase) {
    let phase: PhaseSpec = serde_json::from_value(serde_json::json!({
        "type": "concurrency", "name": format!("handoff-{index}"),
        "kind": if warmup { "warmup" } else { "profiling" },
        "exclude_from_results": warmup, "concurrency": 1, "requests": 1,
    }))
    .unwrap();
    // Cycling preparation requires dispatchable roots; retain two templates so
    // handoff cursor tests exercise the same two-entry corpus.
    let mut input = wrap_policy_input(2);
    input.programs = ["handoff-0", "handoff-1"]
        .into_iter()
        .map(|name| GraphTraceProgram::static_graph(pressure_one_node_plan(name)))
        .collect();
    input.metadata.node_count = 2;
    let prepared = prepare_graph_phase(
        index,
        (!warmup).then_some(index),
        &phase,
        RecordedSchedule::Off,
        "handoff-control",
        Path::new("."),
        &input,
        Rc::new(aiperf_core::clock::SimClock::new()),
        None,
        RngRoot::new(Some(7)),
        TStarWindow::default(),
        GraphTraceInstanceSequence::default().in_phase(index),
        GraphReportSessionSequence::new(None),
        Some(Rc::new(SlotPool::new(1))),
        &NoopGraphPhaseBackendFactory,
        OnFailure::Abort,
        None,
        None,
        true,
        None,
        &mut None,
    )
    .unwrap();
    (phase, prepared)
}

fn handoff_control_factory(
    prepared: Vec<PreparedGraphPhase>,
    ordinary_full_pass_warmups: HashSet<usize>,
) -> Rc<GraphPhaseExecutionFactory> {
    Rc::new(GraphPhaseExecutionFactory {
        placements: prepared
            .iter()
            .map(|phase| phase.placement.clone() as Rc<dyn TracePlacement>)
            .collect(),
        phases: RefCell::new(
            prepared
                .into_iter()
                .map(|phase| (phase.phase_identity.phase_index, phase))
                .collect(),
        ),
        completions: Rc::new(RefCell::new(BTreeMap::new())),
        sidecars: RefCell::new(HashMap::new()),
        captured: Rc::new(RefCell::new(Vec::new())),
        supplement: Rc::new(RefCell::new(GraphPhaseSupplement::new())),
        terminal_callback: None,
        record_callback: None,
        outcome: Rc::new(RefCell::new(GraphWorkloadReport::default())),
        measured: Rc::new(GraphMeasuredTraceCells::default()),
        warmup_failed_trace_ids: Rc::new(RefCell::new(Vec::new())),
        warmup_lane_ledger: Rc::new(RefCell::new(None)),
        warmup_handoff: Rc::new(RefCell::new(None)),
        ordinary_full_pass_warmups,
        branch_tally: Rc::new(RefCell::new(None)),
    })
}

fn create_handoff_control(
    factory: Rc<GraphPhaseExecutionFactory>,
    phase: &PhaseSpec,
    index: usize,
) -> (Rc<dyn PhaseExecution>, PhaseConfig) {
    struct Capture {
        delegate: Rc<GraphPhaseExecutionFactory>,
        created: RefCell<Option<Rc<dyn PhaseExecution>>>,
    }
    impl PhaseExecutionFactory for Capture {
        fn create(&self, config: &PhaseConfig, context: PhaseContext) -> Rc<dyn PhaseExecution> {
            let execution = self.delegate.create(config, context);
            *self.created.borrow_mut() = Some(execution.clone());
            execution
        }
        fn cancel_all(&self) -> LocalPhaseFuture<std::result::Result<(), PhaseExecutionError>> {
            self.delegate.cancel_all()
        }
    }
    let capture = Rc::new(Capture {
        delegate: factory,
        created: RefCell::new(None),
    });
    let mut config = phase_config(phase, false).unwrap();
    config.phase_index = index;
    let _runner = aiperf_workloads::timing::ClockPhaseRunner::new(
        config.clone(),
        Rc::new(aiperf_core::clock::SimClock::new()),
        Rc::new(NoopPhaseObserver),
        capture.clone(),
    )
    .unwrap();
    let execution = capture.created.borrow_mut().take().unwrap();
    (execution, config)
}

#[test]
fn graph_required_handoff_absence_fails_create_without_fresh_start() {
    let (phase, mut prepared) = prepare_handoff_control(1, false);
    assert!(prepared.resume.is_some());
    prepared.required_handoff = Some(RequiredGraphHandoff::CorpusCursor);
    let factory = handoff_control_factory(vec![prepared], HashSet::new());
    let (execution, config) = create_handoff_control(factory.clone(), &phase, 1);
    let error = execution.configure(&config).unwrap_err().to_string();
    assert!(error.contains("absent or already consumed"), "{error}");
    assert_eq!(factory.outcome.borrow().admitted, 0);
    assert!(factory.completions.borrow().is_empty());
}

#[test]
fn graph_required_handoff_without_resume_inputs_does_not_discard_payload() {
    let (phase, mut prepared) = prepare_handoff_control(1, false);
    prepared.resume = None;
    prepared.required_handoff = Some(RequiredGraphHandoff::CorpusCursor);
    let factory = handoff_control_factory(vec![prepared], HashSet::new());
    *factory.warmup_handoff.borrow_mut() = Some(GraphWarmupHandoff {
        pressure_lane_count: 0,
        lanes: BTreeMap::new(),
        corpus_cursor: 1,
    });
    let (execution, config) = create_handoff_control(factory.clone(), &phase, 1);
    assert!(
        execution
            .configure(&config)
            .unwrap_err()
            .to_string()
            .contains("no prepared resume inputs")
    );
    assert!(factory.warmup_handoff.borrow().is_some());
    assert_eq!(factory.outcome.borrow().admitted, 0);
}

#[test]
fn graph_designated_handoff_receiver_consumes_once_and_later_profiling_needs_none() {
    let (_, warmup) = prepare_handoff_control(0, true);
    let (first_phase, first) = prepare_handoff_control(1, false);
    let (later_phase, later) = prepare_handoff_control(2, false);
    assert!(first.resume.is_some() && later.resume.is_some());
    let mut prepared = vec![warmup, first, later];
    bind_required_graph_handoffs(&mut prepared, &HashSet::from([0])).unwrap();
    assert_eq!(
        prepared[1].required_handoff,
        Some(RequiredGraphHandoff::CorpusCursor)
    );
    assert_eq!(prepared[2].required_handoff, None);
    let factory = handoff_control_factory(prepared, HashSet::from([0]));
    *factory.warmup_handoff.borrow_mut() = Some(GraphWarmupHandoff {
        pressure_lane_count: 0,
        lanes: BTreeMap::new(),
        corpus_cursor: 0,
    });
    let (first, config) = create_handoff_control(factory.clone(), &first_phase, 1);
    first.configure(&config).unwrap();
    assert!(factory.warmup_handoff.borrow().is_none());
    let (later, config) = create_handoff_control(factory.clone(), &later_phase, 2);
    later.configure(&config).unwrap();
    assert!(factory.warmup_handoff.borrow().is_none());
    let (duplicate, config) = create_handoff_control(factory, &first_phase, 1);
    assert!(
        duplicate.configure(&config).is_err(),
        "a prepared receiver cannot be created twice"
    );
}

#[tokio::test(start_paused = true)]
async fn graph_payload_and_barrier_finalization_fails_closed_before_publication() {
    for needs_payload in [false, true] {
        for failed in [false, true] {
            let (phase, prepared) = prepare_handoff_control(0, true);
            let ordinary = if needs_payload {
                HashSet::from([0])
            } else {
                HashSet::new()
            };
            assert_eq!(
                graph_drain_requirement(&prepared, &ordinary),
                if needs_payload {
                    DrainRequirement::PayloadAndBarrier(RequiredGraphHandoff::CorpusCursor)
                } else {
                    DrainRequirement::Barrier
                }
            );
            let factory = handoff_control_factory(vec![prepared], ordinary);
            let (execution, config) = create_handoff_control(factory.clone(), &phase, 0);
            execution.configure(&config).unwrap();
            if failed {
                factory
                    .warmup_failed_trace_ids
                    .borrow_mut()
                    .push("failed-warmup".into());
            }
            let result = execution.finalize(true).await;
            assert_eq!(result.is_err(), failed);
            assert_eq!(
                factory.warmup_handoff.borrow().is_some(),
                needs_payload && !failed
            );
            if needs_payload && !failed {
                assert!(
                    execution.finalize(true).await.is_err(),
                    "finalize must not replace unconsumed payload"
                );
            }
        }
    }
}
use aiperf_core::model::graph::driver::TraceDriverSpec;

#[test]
fn trace_instance_sequence_strides_only_for_multi_group_partitions() {
    // Absent partition (single-process run) and the identity partition both
    // keep the dense (start 0, step 1) space byte-identical.
    for partition in [None, Some(ModuloWorkerGroupPartition::direct())] {
        let sequence = trace_instance_sequence_for_partition(partition).unwrap();
        assert_eq!(sequence.take().unwrap(), 0);
        assert_eq!(sequence.take().unwrap(), 1);
        assert_eq!(sequence.take().unwrap(), 2);
    }
}

#[test]
fn trace_instance_sequence_mints_group_disjoint_ordinals_across_worker_groups() {
    // The distributed shape this fixes: two worker-group processes,
    // each resolving its run-scoped sequence from its own partition, mint
    // disjoint ordinals whose union is the dense run-wide space.
    let group0 =
        trace_instance_sequence_for_partition(Some(ModuloWorkerGroupPartition::new(0, 2).unwrap()))
            .unwrap();
    let group1 =
        trace_instance_sequence_for_partition(Some(ModuloWorkerGroupPartition::new(1, 2).unwrap()))
            .unwrap();
    let mut minted = Vec::new();
    for _ in 0..3 {
        minted.push(group0.take().unwrap());
        minted.push(group1.take().unwrap());
    }
    minted.sort_unstable();
    assert_eq!(minted, vec![0, 1, 2, 3, 4, 5]);
}

#[derive(Clone)]
struct ArrivalRecordingBackend {
    clock: Rc<dyn Clock>,
    starts: Rc<RefCell<Vec<i64>>>,
}

impl GraphPhaseBackendFactory for ArrivalRecordingBackend {
    fn prepare_backend(
        &self,
        _config: GraphPhaseBackendConfig,
    ) -> Result<PreparedGraphPhaseBackend> {
        Ok(PreparedGraphPhaseBackend {
            allocation: crate::graph::placement::PreparedGraphAllocation::new(1).unwrap(),
            placement: Rc::new(self.clone()),
            requires_node_records: false,
        })
    }
}

#[async_trait::async_trait(?Send)]
impl TracePlacement for ArrivalRecordingBackend {
    async fn execute_trace(
        &self,
        _program: GraphTraceProgram,
        cancellation: Option<crate::graph::execution::TraceCancellation>,
    ) -> Result<TraceCompletion, TraceError> {
        assert!(cancellation.is_none());
        self.starts.borrow_mut().push(self.clock.now_ns());
        Ok(TraceCompletion::Exhausted)
    }

    async fn finish_trace_reports(
        &self,
        _trace_id: &str,
        execution: Result<TraceCompletion, TraceError>,
    ) -> crate::graph::execution::TraceFinalization {
        // This arrival-only fixture creates no native operation or report tail.
        crate::graph::execution::TraceFinalization::reportless(execution)
    }
}

fn graph_rate_starts(
    series: Option<serde_json::Value>,
    ramp: Option<serde_json::Value>,
) -> Vec<i64> {
    graph_pattern_starts("constant", series, ramp)
}

fn graph_pattern_starts(
    pattern: &str,
    series: Option<serde_json::Value>,
    ramp: Option<serde_json::Value>,
) -> Vec<i64> {
    let mut input = wrap_policy_input(32);
    input.programs = (0..32)
        .map(|index| GraphTraceProgram::static_graph(pressure_one_node_plan(&format!("r{index}"))))
        .collect();
    input.metadata.node_count = 32;
    let phase = serde_json::from_value(serde_json::json!({
        "type": pattern, "name": "profiling", "exclude_from_results": false,
        "rate": 4.0, "sessions": 32, "rate_series": series, "rate_ramp": ramp,
    }))
    .unwrap();
    let sim = Rc::new(aiperf_core::clock::SimClock::new());
    let starts = Rc::new(RefCell::new(Vec::new()));
    let backend = ArrivalRecordingBackend {
        clock: sim.clone(),
        starts: starts.clone(),
    };
    let output = aiperf_core::clock::drive_sim(sim.clone(), |_handle| async {
        let report = run_graph_phases(
            &[phase],
            "benchmark",
            Path::new("."),
            &input,
            sim.clone(),
            None,
            RngRoot::new(Some(7)),
            false,
            false,
            TStarWindow::default(),
            vec![Vec::new()],
            &backend,
            OnFailure::Abort,
            None,
            None,
            Rc::new(NoopPhaseObserver),
            None,
            None,
            None,
        )
        .await
        .unwrap();
        assert_eq!(report.workload.completed, 32);
    });
    assert!(!output.deadlocked);
    assert_eq!(starts.borrow().len(), 32);
    if pattern == "constant" {
        assert!(
            sim.now_ns() < 20_000_000_000,
            "series task must not keep the phase alive"
        );
    }
    starts.take()
}

#[test]
fn clustered_graph_arrivals_reproduce_and_respond_to_rate_series() {
    for pattern in ["neyman_scott", "bartlett_lewis", "cox"] {
        let flat = Some(serde_json::json!({"points": [
            {"time_s": 0.0, "qps": 4.0}, {"time_s": 0.1, "qps": 4.0},
        ]}));
        let changing = Some(serde_json::json!({"points": [
            {"time_s": 0.0, "qps": 4.0}, {"time_s": 0.1, "qps": 12.0},
        ]}));
        let baseline = graph_pattern_starts(pattern, flat, None);
        let starts = graph_pattern_starts(pattern, changing.clone(), None);
        assert_eq!(
            starts.first(),
            Some(&0),
            "graph first-arrival policy is unchanged"
        );
        assert_ne!(
            starts, baseline,
            "{pattern} must retain rate-series control"
        );
        assert_eq!(
            starts,
            graph_pattern_starts(pattern, changing, None),
            "{pattern} seed must repeat"
        );
    }
}

#[test]
fn graph_rate_series_drives_root_arrivals_up_and_down() {
    let starts = graph_rate_starts(
        Some(serde_json::json!({"points": [
            {"time_s": 0.0, "qps": 4.0}, {"time_s": 1.0, "qps": 4.0},
            {"time_s": 1.1, "qps": 8.0}, {"time_s": 3.0, "qps": 8.0},
            {"time_s": 3.1, "qps": 4.0}, {"time_s": 20.0, "qps": 4.0},
        ]})),
        None,
    );
    for (low, high, gap) in [
        (0, 900_000_000, 250_000_000),
        (1_500_000_000, 2_800_000_000, 125_000_000),
        (3_500_000_000, 4_800_000_000, 250_000_000),
    ] {
        let gaps: Vec<_> = starts
            .windows(2)
            .filter(|pair| pair[0] >= low && pair[1] <= high)
            .map(|pair| pair[1] - pair[0])
            .collect();
        assert!(gaps.len() >= 2, "missing plateau: {starts:?}");
        assert!(gaps.iter().all(|actual| *actual == gap), "{gaps:?}");
    }
    let baseline = graph_rate_starts(None, None);
    assert_eq!(
        baseline,
        (0..32).map(|n| n * 250_000_000).collect::<Vec<_>>()
    );
}

#[test]
fn graph_rate_series_starts_after_rate_ramp_without_retiming_pending_arrival() {
    let starts = graph_rate_starts(
        Some(serde_json::json!({"points": [
            {"time_s": 0.0, "qps": 4.0}, {"time_s": 0.1, "qps": 8.0},
            {"time_s": 20.0, "qps": 8.0},
        ]})),
        Some(serde_json::json!({"duration": 0.5})),
    );
    // The ramp starts at 4 * (cadence / duration), not the series' initial rate.
    let cadence = crate::timing::rate_ramp_update_interval_override_ns()
        .unwrap()
        .unwrap_or(crate::timing::RATE_RAMP_UPDATE_INTERVAL_NS);
    let initial_gap = (1e9 / (4.0 * cadence as f64 / 500_000_000.0)).round() as i64;
    assert_eq!(starts[0], 0);
    assert_eq!(starts[1], initial_gap);
    assert!(
        starts
            .windows(2)
            .skip(1)
            .all(|pair| pair[1] - pair[0] == 125_000_000)
    );
}

#[test]
fn graph_adaptive_phases_reuse_the_raw_run_anchor_without_rebasing() {
    let anchor =
        aiperf_core::clock::UtcMonotonicAnchor::new(1_700_000_000_000_000_000, 5_000_000, 2)
            .unwrap();
    let run_origin_ns = 8_000_000;
    // Preparation removes empty static graphs before building the cycling source.
    // Use a dispatchable root so this test reaches adaptive clock correlation.
    let mut input = wrap_policy_input(1);
    input.programs = vec![GraphTraceProgram::static_graph(pressure_one_node_plan(
        "anchor-root",
    ))];
    input.metadata.node_count = 1;
    for (index, raw_now_ns) in [(0, 9_000_000), (3, 29_000_000)] {
        let phase: PhaseSpec = serde_json::from_value(serde_json::json!({
            "type": "concurrency", "name": format!("profiling-{index}"),
            "exclude_from_results": false, "duration": 3.0, "concurrency": 2,
            "adaptive_scale": {
                "control_variable": "concurrency", "minimum": 1.0, "maximum": 2.0,
                "assessment_period_seconds": 1.0, "sustain_duration_seconds": 1.0,
                "min_completed_requests": 1, "strategy_type": "ramp_until_fail",
                "step_policy": "sla_margin", "base_step": 1, "max_step_multiplier": 1,
                "step_percent": 10.0,
                "sla_filters": [{"metric_tag": "request_latency", "stat": "p95",
                    "op": "le", "threshold": 100.0}]
            }
        }))
        .unwrap();
        for supplied in [Some(anchor), None] {
            let prepared = prepare_graph_phase(
                index,
                Some(index),
                &phase,
                phase_recorded_schedule(
                    &input.metadata.format,
                    std::slice::from_ref(&phase),
                    &phase,
                ),
                "anchor-run",
                Path::new("."),
                &input,
                Rc::new(aiperf_core::clock::SimClock::new()),
                supplied,
                RngRoot::new(Some(7)),
                TStarWindow::default(),
                GraphTraceInstanceSequence::default(),
                GraphReportSessionSequence::new(None),
                Some(Rc::new(SlotPool::new(2))),
                &NoopGraphPhaseBackendFactory,
                OnFailure::Abort,
                None,
                None,
                false,
                None,
                &mut None,
            )
            .unwrap();
            let correlation = prepared.adaptive.unwrap().correlation;
            assert_eq!(
                correlation.runtime_origin_ns,
                supplied.map(|a| a.monotonic_ns)
            );
            assert_eq!(correlation.wall_clock_origin_ns, supplied.map(|a| a.utc_ns));
            assert_eq!(
                correlation.wall_clock_ns(raw_now_ns),
                supplied.map(|a| a.utc_ns_at(raw_now_ns).unwrap())
            );
            if supplied.is_some() {
                // Observer records subtract run_origin_ns; adaptive windows do not.
                assert_ne!(
                    correlation.wall_clock_ns(raw_now_ns - run_origin_ns),
                    correlation.wall_clock_ns(raw_now_ns)
                );
            }
        }
    }
}

#[test]
fn graph_adaptive_rate_rejects_series_but_concurrency_control_allows_it() {
    let mut value = serde_json::json!({
        "type": "constant", "name": "profiling", "exclude_from_results": false,
        "rate": 4.0, "duration": 5.0, "concurrency": 8,
        "rate_series": {"points": [{"time_s": 0.0, "qps": 4.0}, {"time_s": 2.0, "qps": 8.0}]},
        "adaptive_scale": {
            "control_variable": "request_rate", "minimum": 1.0, "maximum": 8.0,
            "assessment_period_seconds": 1.0, "sustain_duration_seconds": 1.0,
            "min_completed_requests": 1, "strategy_type": "ramp_until_fail",
            "step_policy": "sla_margin", "base_step": 1, "max_step_multiplier": 1,
            "step_percent": 10.0, "sla_filters": [],
        },
    });
    let phase = serde_json::from_value(value.clone()).unwrap();
    let error = validate_graph_phases(&[phase]).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("cannot be combined with rate_ramp or rate_series")
    );
    value["adaptive_scale"]["control_variable"] = serde_json::json!("concurrency");
    validate_graph_phases(&[serde_json::from_value(value).unwrap()]).unwrap();
}

/// `adaptive_scale` is a profiling-phase control: `adaptive_run_config`
/// refuses it on any `exclude_from_results` phase, and every graph phase —
/// a warmup directive included — is lowered through this same
/// `graph_adaptive_config` call before it runs. This is the invariant the
/// controller's own admission refusal mirrors
/// (`crate::distributed`'s `plan_controller_owned_routing`), so it is pinned
/// here rather than left implicit: a warmup directive's authored
/// `adaptive_scale` is refused before the phase is prepared, not silently
/// ignored.
#[test]
fn graph_warmup_adaptive_scale_is_refused() {
    let value = serde_json::json!({
        "type": "concurrency", "name": "warmup", "exclude_from_results": true,
        "seamless": false, "duration": 5.0, "concurrency": 4,
        "warmup_requests_per_lane": 1,
        "adaptive_scale": {
            "control_variable": "concurrency", "minimum": 1.0, "maximum": 8.0,
            "assessment_period_seconds": 1.0, "sustain_duration_seconds": 1.0,
            "min_completed_requests": 1, "strategy_type": "ramp_until_fail",
            "step_policy": "sla_margin", "base_step": 1, "max_step_multiplier": 1,
            "step_percent": 10.0, "sla_filters": [],
        },
    });
    let phase: PhaseSpec = serde_json::from_value(value).unwrap();
    assert!(is_graph_warmup_directive(phase.common()));
    let error = validate_graph_phases(&[phase]).unwrap_err();
    assert!(error.to_string().contains("profiling phases"), "{error:#}");
}

/// The graph arm executes a recorded `fixed_schedule` phase. The
/// phase owns its arrival plan, so it is admitted, and the trace-filtering
/// offsets it cannot honor are refused rather than silently ignored.
#[test]
fn validate_graph_phases_admits_a_fixed_schedule_and_refuses_offsets() {
    let phase: PhaseSpec = serde_json::from_value(serde_json::json!({
        "type": "fixed_schedule", "name": "profiling", "exclude_from_results": false,
        "auto_offset": true,
    }))
    .unwrap();
    validate_graph_phases(&[phase]).expect("a plain fixed_schedule phase is admitted");

    let phase: PhaseSpec = serde_json::from_value(serde_json::json!({
        "type": "fixed_schedule", "name": "profiling", "exclude_from_results": false,
        "auto_offset": false, "start_offset": 1000.0,
    }))
    .unwrap();
    let error = validate_graph_phases(&[phase]).unwrap_err();
    assert!(
        error.to_string().contains("start_offset/end_offset"),
        "{error:#}"
    );

    let phase: PhaseSpec = serde_json::from_value(serde_json::json!({
        "type": "fixed_schedule", "name": "profiling", "exclude_from_results": false,
        "auto_offset": true, "start_offset": 1000.0,
    }))
    .unwrap();
    let error = validate_graph_phases(&[phase]).unwrap_err();
    assert!(error.to_string().contains("auto_offset"), "{error:#}");
}

/// Mechanical cross-crate guard for the config-checkable fixed-schedule
/// subset. The auto_offset conflict has a distinct runtime diagnostic and is
/// intentionally excluded from byte equality here.
#[test]
fn static_and_runtime_fixed_schedule_refusals_agree() {
    for field in [
        None,
        Some("start_offset"),
        Some("end_offset"),
        Some("concurrency_ramp"),
        Some("prefill_ramp"),
        Some("rate_ramp"),
    ] {
        let mut phase = serde_json::json!({
            "name": "profiling", "kind": "profiling", "exclude_from_results": false,
            "seamless": false, "requests": 2, "type": "fixed_schedule", "auto_offset": false
        });
        if let Some(field) = field {
            phase[field] = if field.ends_with("_ramp") {
                serde_json::json!({"duration": 5.0, "strategy": "linear"})
            } else {
                serde_json::json!(5)
            };
        }
        let config: aiperf_core::config::model::BenchmarkConfig =
            serde_json::from_value(serde_json::json!({
                "datasets": [{"type": "file", "format": "weka_trace", "path": "/trace.jsonl",
                    "sampling": "sequential", "options": {}}],
                "phases": [phase],
            }))
            .unwrap();
        let runtime_phase: PhaseSpec = serde_json::from_value(phase).unwrap();
        let static_error = aiperf_core::config::validate::validate(&config)
            .err()
            .map(|error| error.to_string());
        let runtime_error = validate_graph_phases(&[runtime_phase])
            .err()
            .map(|error| error.to_string());
        assert_eq!(static_error, runtime_error, "{field:?}");
        if let Some(field) = field {
            let error = static_error.expect("the authored conflict must be refused");
            assert!(
                error.contains(if field.ends_with("_ramp") {
                    "do not accept ramps"
                } else {
                    "start_offset/end_offset"
                }),
                "{error}"
            );
        } else {
            assert!(
                static_error.is_none(),
                "plain fixed_schedule must stay admitted"
            );
        }
    }
}

#[derive(Clone)]
struct ReportProgramBackend {
    programs: Rc<RefCell<Vec<GraphTraceProgram>>>,
}

impl GraphPhaseBackendFactory for ReportProgramBackend {
    fn prepare_backend(
        &self,
        _config: GraphPhaseBackendConfig,
    ) -> Result<PreparedGraphPhaseBackend> {
        Ok(PreparedGraphPhaseBackend {
            allocation: crate::graph::placement::PreparedGraphAllocation::new(1).unwrap(),
            placement: Rc::new(self.clone()),
            requires_node_records: false,
        })
    }
}

#[async_trait::async_trait(?Send)]
impl TracePlacement for ReportProgramBackend {
    async fn execute_trace(
        &self,
        program: GraphTraceProgram,
        cancellation: Option<crate::graph::execution::TraceCancellation>,
    ) -> Result<TraceCompletion, TraceError> {
        assert!(cancellation.is_none());
        self.programs.borrow_mut().push(program);
        Ok(TraceCompletion::Exhausted)
    }

    async fn finish_trace_reports(
        &self,
        _trace_id: &str,
        execution: Result<TraceCompletion, TraceError>,
    ) -> crate::graph::execution::TraceFinalization {
        // This admission-only backend owns no native operation or report tail.
        crate::graph::execution::TraceFinalization::reportless(execution)
    }
}

#[test]
fn graph_report_admissions_restart_for_independently_prepared_phases() {
    let phases: Vec<PhaseSpec> = ["first", "second"]
        .into_iter()
        .map(|name| {
            serde_json::from_value(serde_json::json!({
                "type": "concurrency", "name": name, "exclude_from_results": false,
                "concurrency": 1, "sessions": 2,
            }))
            .unwrap()
        })
        .collect();
    let mut input = wrap_policy_input(2);
    input.programs = (0..2)
        .map(|index| {
            GraphTraceProgram::static_graph(pressure_one_node_plan(&format!("root-{index}")))
        })
        .collect();
    input.metadata.node_count = 2;
    let programs = Rc::new(RefCell::new(Vec::new()));
    let backend = ReportProgramBackend {
        programs: programs.clone(),
    };
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    let output = aiperf_core::clock::drive_sim(clock.clone(), |_handle| async {
        let report = run_graph_phases(
            &phases,
            "report-admissions",
            Path::new("."),
            &input,
            clock.clone(),
            None,
            RngRoot::new(Some(7)),
            false,
            false,
            TStarWindow::default(),
            vec![Vec::new(), Vec::new()],
            &backend,
            OnFailure::Abort,
            None,
            None,
            Rc::new(NoopPhaseObserver),
            None,
            None,
            None,
        )
        .await
        .unwrap();
        assert_eq!(report.workload.completed, 4);
    });
    assert!(!output.deadlocked);
    assert_eq!(
        programs
            .borrow()
            .iter()
            .map(|program| program.report_session_num)
            .collect::<Vec<_>>(),
        vec![Some(0), Some(1), Some(0), Some(1)],
    );
}

#[derive(Default)]
struct NoopTracePlacement;

#[async_trait::async_trait(?Send)]
impl TracePlacement for NoopTracePlacement {
    async fn execute_trace(
        &self,
        _program: GraphTraceProgram,
        cancellation: Option<crate::graph::execution::TraceCancellation>,
    ) -> Result<TraceCompletion, TraceError> {
        assert!(
            cancellation.is_none(),
            "test backend does not support trace-local cancellation"
        );
        Ok(TraceCompletion::Exhausted)
    }

    async fn finish_trace_reports(
        &self,
        _trace_id: &str,
        execution: Result<TraceCompletion, TraceError>,
    ) -> crate::graph::execution::TraceFinalization {
        // These fixture operations publish synchronously and own no report tail.
        crate::graph::execution::TraceFinalization::reportless(execution)
    }
}

struct NoopGraphPhaseBackendFactory;

impl GraphPhaseBackendFactory for NoopGraphPhaseBackendFactory {
    fn prepare_backend(
        &self,
        _config: GraphPhaseBackendConfig,
    ) -> Result<PreparedGraphPhaseBackend> {
        Ok(PreparedGraphPhaseBackend {
            allocation: crate::graph::placement::PreparedGraphAllocation::new(1).unwrap(),
            placement: Rc::new(NoopTracePlacement),
            requires_node_records: false,
        })
    }
}

struct WidthBackendFactory {
    widths: Vec<usize>,
    prepared: Cell<usize>,
}

impl GraphPhaseBackendFactory for WidthBackendFactory {
    fn prepare_backend(
        &self,
        _config: GraphPhaseBackendConfig,
    ) -> Result<PreparedGraphPhaseBackend> {
        let index = self.prepared.get();
        self.prepared.set(index + 1);
        Ok(PreparedGraphPhaseBackend {
            allocation: crate::graph::placement::PreparedGraphAllocation::new(self.widths[index])?,
            placement: Rc::new(PendingTracePlacement {
                dropped: Rc::new(Cell::new(0)),
            }),
            requires_node_records: false,
        })
    }
}

#[test]
fn eager_phase_width_is_uniform_not_a_roster_sum() {
    let two = crate::graph::placement::PreparedGraphAllocation::new(2).unwrap();
    let three = crate::graph::placement::PreparedGraphAllocation::new(3).unwrap();
    assert_eq!(
        super::uniform_prepared_graph_allocation([two, two])
            .unwrap()
            .width(),
        2
    );
    assert!(super::uniform_prepared_graph_allocation([two, three]).is_err());
    assert!(
        super::uniform_prepared_graph_allocation::<
            crate::graph::placement::PreparedGraphAllocation,
        >([])
        .is_err()
    );
}

// Preserve nonvirtual phase dispatch while all timers share paused Tokio time.
struct NonvirtualPausedClock(Rc<aiperf_core::clock::test_util::paused_clock::PausedClock>);

impl NonvirtualPausedClock {
    fn new() -> Rc<Self> {
        let clock = Rc::new(Self(
            aiperf_core::clock::test_util::paused_clock::PausedClock::new(),
        ));
        assert!(!clock.is_virtual());
        clock
    }
}

impl Clock for NonvirtualPausedClock {
    fn now_ns(&self) -> i64 {
        self.0.now_ns()
    }

    fn sleep(
        self: Rc<Self>,
        duration_ns: i64,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = ()>>> {
        self.0.clone().sleep(duration_ns)
    }

    fn drive(
        self: std::rc::Rc<Self>,
        body: std::pin::Pin<Box<dyn std::future::Future<Output = ()> + '_>>,
    ) -> aiperf_core::clock::RunOutcome {
        aiperf_core::clock::drive_local(body)
    }
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn eager_preparation_width_survives_unstarted_phases_and_rejects_mismatch() {
    let input = GraphInputBundle {
        programs: vec![GraphTraceProgram::static_graph(pressure_one_node_plan(
            "root",
        ))],
        segments: Arc::new(LayeredSegmentBuilder::new().freeze().unwrap()),
        metadata: aiperf_core::model::graph::input::GraphInputMetadata {
            format: "dag_jsonl".into(),
            root_count: 1,
            node_count: 1,
            warning_facts: vec![],
        },
        concurrent_windows: None,
    };
    let phases = ["first", "never-started"].map(|name| {
        serde_json::from_value(serde_json::json!({
            "type": "concurrency", "name": name, "exclude_from_results": false, "concurrency": 1, "sessions": 1,
        }))
        .unwrap()
    });
    for widths in [vec![2, 2], vec![2, 3]] {
        let backend = WidthBackendFactory {
            widths: widths.clone(),
            prepared: Cell::new(0),
        };
        let cancellation = aiperf_core::clock::cancellation::RunCancellation::new();
        cancellation.force();
        let result = tokio::task::LocalSet::new()
            .run_until(run_graph_phases(
                &phases,
                "benchmark",
                Path::new("."),
                &input,
                NonvirtualPausedClock::new(),
                None,
                RngRoot::new(Some(7)),
                false,
                false,
                TStarWindow::default(),
                vec![vec![], vec![]],
                &backend,
                OnFailure::Abort,
                None,
                None,
                Rc::new(NoopPhaseObserver),
                Some(cancellation),
                None,
                None,
            ))
            .await;
        assert_eq!(
            backend.prepared.get(),
            2,
            "all authored placements prepare before phase start"
        );
        if widths[0] == widths[1] {
            let output = result.unwrap();
            assert_eq!(output.allocation.width(), 2);
            assert!(
                output.phases.len() < 2,
                "cancellation must leave the later phase unstarted"
            );
        } else {
            let error = result
                .err()
                .expect("inconsistent phase widths must fail preparation");
            assert!(error.to_string().contains("inconsistent prepared widths"));
        }
    }
}

struct PartialFailureBackend {
    emits_record: bool,
}

impl GraphPhaseBackendFactory for PartialFailureBackend {
    fn prepare_backend(
        &self,
        config: GraphPhaseBackendConfig,
    ) -> Result<PreparedGraphPhaseBackend> {
        Ok(PreparedGraphPhaseBackend {
            allocation: crate::graph::placement::PreparedGraphAllocation::new(1).unwrap(),
            placement: Rc::new(PartialFailurePlacement {
                events: config.events,
                emits_record: self.emits_record,
            }),
            requires_node_records: true,
        })
    }
}

struct PartialFailurePlacement {
    events: Arc<dyn GraphExecutionEventSink>,
    emits_record: bool,
}

#[async_trait::async_trait(?Send)]
impl TracePlacement for PartialFailurePlacement {
    async fn execute_trace(
        &self,
        program: GraphTraceProgram,
        _cancellation: Option<crate::graph::execution::TraceCancellation>,
    ) -> Result<TraceCompletion, TraceError> {
        if self.emits_record {
            emit_fixture_report(
                self.events.as_ref(),
                GraphExecutionEvent::Record {
                    trace_id: program.profiling.trace.id.clone(),
                    record: Box::new(graph_phase_record(
                        &program.profiling.trace.id,
                        false,
                        false,
                    )),
                    node_id: Some("n_0".into()),
                    issue: None,
                    provider_origin: None,
                },
            )?;
        }
        Err(TraceError::Other(
            "second node materialization refused".into(),
        ))
    }

    async fn finish_trace_reports(
        &self,
        _trace_id: &str,
        execution: Result<TraceCompletion, TraceError>,
    ) -> crate::graph::execution::TraceFinalization {
        // These fixture operations publish synchronously and own no report tail.
        crate::graph::execution::TraceFinalization::reportless(execution)
    }
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn ordinary_graph_failure_retains_real_records_and_failed_phase_only() {
    for emits_record in [false, true] {
        for observe in [false, true] {
            let mut input = wrap_policy_input(1);
            input.programs = vec![GraphTraceProgram::static_graph(two_turn_chain_plan())];
            let first = concurrency_phase(1, Some(1));
            let mut later = concurrency_phase(1, Some(1));
            if let PhaseSpec::Concurrency { common, .. } = &mut later {
                common.name = "later".into();
            }
            let delegate = Rc::new(crate::timing::RecordingPhaseObserver::default());
            let observer: Rc<dyn PhaseObserver> = if observe {
                delegate.clone()
            } else {
                Rc::new(NoopPhaseObserver)
            };
            let result = tokio::task::LocalSet::new()
                .run_until(run_graph_phases(
                    &[first, later],
                    "partial",
                    Path::new("."),
                    &input,
                    NonvirtualPausedClock::new(),
                    None,
                    RngRoot::new(Some(7)),
                    false,
                    false,
                    TStarWindow::default(),
                    vec![vec![], vec![]],
                    &PartialFailureBackend { emits_record },
                    OnFailure::Abort,
                    None,
                    None,
                    observer,
                    None,
                    None,
                    None,
                ))
                .await;
            let failure = result
                .err()
                .expect("ordinary execution must still fail")
                .downcast::<GraphPhaseRunFailure>()
                .expect("drained partial output");
            assert!(
                failure
                    .source
                    .to_string()
                    .contains("second node materialization refused")
            );
            assert_eq!(failure.partial.captured.len(), usize::from(emits_record));
            assert_eq!(
                failure.partial.phases.len(),
                1,
                "unstarted phase is not fabricated"
            );
            let phase = &failure.partial.phases[0];
            assert_eq!(phase.phase_id, "profiling");
            assert_eq!(
                phase.completion_reason,
                Some(crate::timing::PhaseCompletionReason::Failed)
            );
            assert!(!phase.was_cancelled);
            if observe {
                assert!(delegate.events().iter().any(|event| {
                    event.kind == crate::timing::PhaseEventKind::Complete && event.stats == *phase
                }));
            }
            assert_eq!(failure.partial.workload.failed, 1);
            assert_eq!(failure.partial.workload.completed, 0);
        }
    }
}

#[test]
fn graph_partial_requires_started_drained_execution_and_terminal_snapshot() {
    fn assert_owned_error<T: Send + Sync + 'static>() {}
    assert_owned_error::<GraphPhaseRunFailure>();
    let config = PhaseConfig::new(
        "profiling",
        PhaseKind::Profiling,
        crate::timing::StopConfig::default(),
    );
    let clock: Rc<dyn Clock> = Rc::new(aiperf_core::clock::SimClock::new());
    let mut lifecycle = crate::timing::PhaseLifecycle::new(clock, &config);
    lifecycle.start().unwrap();
    lifecycle.mark_sending_complete(false).unwrap();
    lifecycle
        .mark_complete(crate::timing::PhaseCompletionReason::Failed)
        .unwrap();
    let progress = crate::timing::PhaseProgress::new(config.stop);
    let mut stats = PhaseStats::snapshot(&config, &lifecycle, &progress);
    let observer = GraphTerminalPhaseObserver {
        delegate: Rc::new(NoopPhaseObserver),
        phase_count: 1,
        terminal: RefCell::new(BTreeMap::new()),
    };
    let completion = Rc::new(GraphWorkloadCompletion::default());
    let completions = BTreeMap::from([(0, completion.clone())]);
    let error = crate::timing::PhaseOrchestratorError::Runner {
        phase_id: "profiling".into(),
        source: crate::timing::PhaseRunError::Execution(PhaseExecutionError::new("refused")),
    };
    observer.on_phase_complete(stats.clone(), None);
    assert!(
        observer.partial_stats(&error, &completions).is_none(),
        "preparation must not salvage"
    );
    completion.started.set(true);
    assert!(
        observer.partial_stats(&error, &completions).is_none(),
        "incomplete drain must not salvage"
    );
    completion.drained.set(true);
    assert!(observer.partial_stats(&error, &completions).is_none());
    completion.execution_failed.set(true);
    assert_eq!(
        observer.partial_stats(&error, &completions).unwrap(),
        (vec![stats.clone()], 0)
    );
    stats.completion_reason = Some(crate::timing::PhaseCompletionReason::Completed);
    observer.on_phase_complete(stats.clone(), None);
    assert_eq!(
        observer.partial_stats(&error, &completions).unwrap(),
        (vec![stats.clone()], 0),
        "a real terminal snapshot need not be relabeled after finalize fails"
    );
    for reason in [
        crate::timing::PhaseCompletionReason::Cancelled,
        crate::timing::PhaseCompletionReason::GraceTimeout,
        crate::timing::PhaseCompletionReason::ForceCompleted,
    ] {
        let mut excluded = stats.clone();
        excluded.completion_reason = Some(reason);
        observer.on_phase_complete(excluded, None);
        assert!(observer.partial_stats(&error, &completions).is_none());
    }
    let mut nonterminal = stats.clone();
    nonterminal.state = crate::timing::PhaseState::SendingComplete;
    observer.on_phase_complete(nonterminal, None);
    assert!(observer.partial_stats(&error, &completions).is_none());
    observer.on_phase_complete(stats.clone(), None);
    completion.forced.set(true);
    assert!(
        observer.partial_stats(&error, &completions).is_none(),
        "forced cleanup is not a completed drain"
    );
    completion.forced.set(false);
    stats.was_cancelled = true;
    observer.on_phase_complete(stats, None);
    assert!(
        observer.partial_stats(&error, &completions).is_none(),
        "cancellation stays separate"
    );
    assert!(
        observer
            .partial_stats(
                &crate::timing::PhaseOrchestratorError::AlreadyRun,
                &completions
            )
            .is_none()
    );
    assert_eq!(observer.terminal.borrow().len(), 1);
}

#[test]
fn partial_failure_identity_uses_execution_index_not_duplicate_phase_name() {
    // Artificial snapshots bypass the orchestrator, which rejects duplicate
    // phase IDs; this checks only the collector's defensive owner attribution.
    let config = PhaseConfig::new(
        "same-name",
        PhaseKind::Profiling,
        crate::timing::StopConfig::default(),
    );
    let mut lifecycle =
        crate::timing::PhaseLifecycle::new(Rc::new(aiperf_core::clock::SimClock::new()), &config);
    lifecycle.start().unwrap();
    lifecycle.mark_sending_complete(false).unwrap();
    lifecycle
        .mark_complete(crate::timing::PhaseCompletionReason::Failed)
        .unwrap();
    let progress = crate::timing::PhaseProgress::new(config.stop);
    let prior = PhaseStats::snapshot(&config, &lifecycle, &progress);
    let mut actual = prior.clone();
    actual.phase_index = 1;
    actual.completion_reason = Some(crate::timing::PhaseCompletionReason::Completed);
    let observer = GraphTerminalPhaseObserver {
        delegate: Rc::new(NoopPhaseObserver),
        phase_count: 2,
        terminal: RefCell::new(BTreeMap::new()),
    };
    observer.on_phase_complete(prior.clone(), None);
    observer.on_phase_complete(actual.clone(), None);
    let first = Rc::new(GraphWorkloadCompletion::default());
    let second = Rc::new(GraphWorkloadCompletion::default());
    for completion in [&first, &second] {
        completion.started.set(true);
        completion.drained.set(true);
    }
    let completions = BTreeMap::from([(0, first.clone()), (1, second.clone())]);
    let error = crate::timing::PhaseOrchestratorError::Runner {
        phase_id: "same-name".into(),
        source: crate::timing::PhaseRunError::Execution(PhaseExecutionError::new("refused")),
    };
    assert!(
        observer.partial_stats(&error, &completions).is_none(),
        "a same-name Failed snapshot does not identify an execution failure"
    );
    second.execution_failed.set(true);
    assert_eq!(
        observer.partial_stats(&error, &completions).unwrap(),
        (vec![prior, actual], 1)
    );
    first.execution_failed.set(true);
    assert!(
        observer.partial_stats(&error, &completions).is_none(),
        "ambiguous execution ownership must refuse salvage"
    );
}

struct SendingGateObserver {
    gate: Arc<tokio::sync::Semaphore>,
    terminal: RefCell<Vec<PhaseStats>>,
}

impl PhaseObserver for SendingGateObserver {
    fn on_phase_start(&self, _: &PhaseConfig, _: PhaseStats) {
        // Sending completes only once every admitted trace has issued
        // everything it will, and an admitted trace holds its branch-work lease
        // until it finishes. A trace therefore cannot be held open *until*
        // sending completes — that is a cycle. Release it at phase start; the
        // failure is still late relative to the phase's own records.
        self.gate.add_permits(1);
    }
    fn on_progress(&self, _: PhaseStats) {}
    fn on_sending_complete(&self, _: PhaseStats) {}
    fn on_phase_complete(&self, stats: PhaseStats, _: Option<PhaseBranchStats>) {
        self.terminal.borrow_mut().push(stats);
    }
}

struct LateFailureBackend {
    gate: Arc<tokio::sync::Semaphore>,
    clock: Rc<dyn Clock>,
    prepared: Cell<usize>,
    fail_index: usize,
    emits_record: bool,
}

impl GraphPhaseBackendFactory for LateFailureBackend {
    fn prepare_backend(
        &self,
        config: GraphPhaseBackendConfig,
    ) -> Result<PreparedGraphPhaseBackend> {
        let index = self.prepared.get();
        self.prepared.set(index + 1);
        Ok(PreparedGraphPhaseBackend {
            allocation: crate::graph::placement::PreparedGraphAllocation::new(1).unwrap(),
            placement: Rc::new(LateFailurePlacement {
                events: config.events,
                gate: self.gate.clone(),
                clock: self.clock.clone(),
                phase_index: index,
                fails: index == self.fail_index,
                emits_record: self.emits_record,
            }),
            requires_node_records: true,
        })
    }
}

struct LateFailurePlacement {
    events: Arc<dyn GraphExecutionEventSink>,
    gate: Arc<tokio::sync::Semaphore>,
    clock: Rc<dyn Clock>,
    phase_index: usize,
    fails: bool,
    emits_record: bool,
}

#[async_trait::async_trait(?Send)]
impl TracePlacement for LateFailurePlacement {
    async fn execute_trace(
        &self,
        program: GraphTraceProgram,
        _: Option<crate::graph::execution::TraceCancellation>,
    ) -> Result<TraceCompletion, TraceError> {
        self.gate.acquire().await.unwrap().forget();
        let count = if self.fails {
            usize::from(self.emits_record)
        } else {
            2
        };
        for index in 0..count {
            let mut record = graph_phase_record(&program.profiling.trace.id, false, false);
            record.uuid =
                Uuid::from_u128(((self.phase_index as u128 + 1) << 64) | (index as u128 + 1));
            let end = self.clock.now_ns();
            record.ingest.start_ns = end.saturating_sub(1);
            record.ingest.end_ns = end;
            record.ingest.last_content_ns = Some(end);
            emit_fixture_report(
                self.events.as_ref(),
                GraphExecutionEvent::Record {
                    trace_id: program.profiling.trace.id.clone(),
                    record: Box::new(record),
                    node_id: Some(format!("n_{index}")),
                    issue: None,
                    provider_origin: None,
                },
            )?;
        }
        if self.fails {
            Err(TraceError::Other(
                "late second node materialization refused".into(),
            ))
        } else {
            Ok(TraceCompletion::Exhausted)
        }
    }

    async fn finish_trace_reports(
        &self,
        _trace_id: &str,
        execution: Result<TraceCompletion, TraceError>,
    ) -> crate::graph::execution::TraceFinalization {
        // These fixture operations publish synchronously and own no report tail.
        crate::graph::execution::TraceFinalization::reportless(execution)
    }
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn late_finalize_failure_preserves_completed_snapshot_and_prior_phase() {
    for fail_index in [0, 1] {
        for emits_record in [false, true] {
            let mut input = wrap_policy_input(1);
            input.programs = vec![GraphTraceProgram::static_graph(two_turn_chain_plan())];
            let phases = ["first", "second", "unstarted"].map(|name| {
                let mut phase = concurrency_phase(1, Some(1));
                if let PhaseSpec::Concurrency { common, .. } = &mut phase {
                    common.name = name.into();
                }
                phase
            });
            let gate = Arc::new(tokio::sync::Semaphore::new(0));
            let observer = Rc::new(SendingGateObserver {
                gate: gate.clone(),
                terminal: RefCell::new(vec![]),
            });
            let clock = NonvirtualPausedClock::new();
            // Records retain a one-nanosecond interval, never a negative origin.
            clock.clone().sleep(1_000_000).await;
            let backend = LateFailureBackend {
                gate,
                clock: clock.clone(),
                prepared: Cell::new(0),
                fail_index,
                emits_record,
            };
            let result = tokio::task::LocalSet::new()
                .run_until(run_graph_phases(
                    &phases,
                    "late-partial",
                    Path::new("."),
                    &input,
                    clock,
                    None,
                    RngRoot::new(Some(7)),
                    false,
                    false,
                    TStarWindow::default(),
                    vec![vec![], vec![], vec![]],
                    &backend,
                    OnFailure::Abort,
                    None,
                    None,
                    observer.clone(),
                    None,
                    None,
                    None,
                ))
                .await;
            let error = result.err().unwrap_or_else(|| {
                panic!(
                    "late failure required: fail_index={fail_index}, emits_record={emits_record}"
                )
            });
            let diagnostic = format!(
                "late fixture fail_index={fail_index}, emits_record={emits_record}: {error:#}; debug={error:?}"
            );
            eprintln!("{diagnostic}");
            let failure = error
                .downcast::<GraphPhaseRunFailure>()
                .unwrap_or_else(|error| {
                    panic!("owned partial failure required: {error:#}; {diagnostic}")
                });
            assert!(
                failure
                    .source
                    .to_string()
                    .contains("late second node materialization refused"),
                "{diagnostic}"
            );
            let Some(crate::timing::PhaseOrchestratorError::Runner {
                phase_id,
                source: crate::timing::PhaseRunError::Execution(cause),
            }) = failure
                .source
                .downcast_ref::<crate::timing::PhaseOrchestratorError>()
            else {
                panic!("typed ordinary runner execution failure required: {diagnostic}");
            };
            assert_eq!(phase_id, &phases[fail_index].common().name, "{diagnostic}");
            assert!(
                cause
                    .message()
                    .contains("late second node materialization refused"),
                "{diagnostic}"
            );
            assert_eq!(failure.phase_index, fail_index);
            assert_eq!(
                failure.partial.captured.len(),
                fail_index * 2 + usize::from(emits_record)
            );
            assert!(failure.partial.captured.iter().all(|record| {
                record.ingest.start_ns >= 0 && record.ingest.end_ns - record.ingest.start_ns == 1
            }));
            let unique_requests = failure
                .partial
                .captured
                .iter()
                .map(|record| record.uuid)
                .collect::<std::collections::BTreeSet<_>>();
            assert_eq!(unique_requests.len(), failure.partial.captured.len());
            assert_eq!(
                failure.partial.record_trace_ids.len(),
                failure.partial.captured.len()
            );
            assert_eq!(failure.partial.phases.len(), fail_index + 1);
            assert_eq!(failure.partial.phases, *observer.terminal.borrow());
            // The failing phase fails inside its own execution rather than
            // after it: an admitted trace holds a branch-work lease that keeps
            // the phase open until the trace settles, so a trace cannot
            // outlive its phase's execution. Prior phases still complete.
            for (index, stats) in failure.partial.phases.iter().enumerate() {
                assert_eq!(stats.state, crate::timing::PhaseState::Complete);
                let expected = if index == fail_index {
                    crate::timing::PhaseCompletionReason::Failed
                } else {
                    crate::timing::PhaseCompletionReason::Completed
                };
                assert_eq!(stats.completion_reason, Some(expected));
                assert!(!stats.was_cancelled && !stats.forced_completion);
            }
            assert_eq!(failure.partial.workload.completed, fail_index as u64);
            assert_eq!(failure.partial.workload.failed, 1);
        }
    }
}

#[test]
fn terminal_phase_collector_forwards_live_mirror_and_every_lifecycle_hook() {
    #[derive(Default)]
    struct Delegate {
        events: RefCell<Vec<&'static str>>,
        mirror: RefCell<Option<Arc<PhaseLiveCounters>>>,
    }
    impl PhaseObserver for Delegate {
        fn on_phase_start(&self, _: &PhaseConfig, _: PhaseStats) {
            self.events.borrow_mut().push("start");
        }
        fn on_progress(&self, _: PhaseStats) {
            self.events.borrow_mut().push("progress");
        }
        fn on_sending_complete(&self, _: PhaseStats) {
            self.events.borrow_mut().push("sending");
        }
        fn on_phase_complete(&self, _: PhaseStats, _: Option<PhaseBranchStats>) {
            self.events.borrow_mut().push("complete");
        }
        fn on_phases_complete(&self, _: Vec<PhaseStats>) {
            self.events.borrow_mut().push("all");
        }
        fn wants_live_counters(&self) -> bool {
            true
        }
        fn on_live_counters(&self, _: usize, counters: Arc<PhaseLiveCounters>) {
            *self.mirror.borrow_mut() = Some(counters);
        }
    }
    let config = PhaseConfig::new(
        "profiling",
        PhaseKind::Profiling,
        crate::timing::StopConfig::default(),
    );
    let lifecycle =
        crate::timing::PhaseLifecycle::new(Rc::new(aiperf_core::clock::SimClock::new()), &config);
    let progress = crate::timing::PhaseProgress::new(config.stop);
    let stats = PhaseStats::snapshot(&config, &lifecycle, &progress);
    let delegate = Rc::new(Delegate::default());
    let observer = GraphTerminalPhaseObserver {
        delegate: delegate.clone(),
        phase_count: 1,
        terminal: RefCell::new(BTreeMap::new()),
    };
    assert!(observer.wants_live_counters());
    let mirror = Arc::new(PhaseLiveCounters::default());
    observer.on_live_counters(0, mirror.clone());
    assert!(Arc::ptr_eq(
        delegate.mirror.borrow().as_ref().unwrap(),
        &mirror
    ));
    observer.on_phase_start(&config, stats.clone());
    for _ in 0..32 {
        observer.on_progress(stats.clone());
    }
    assert!(
        observer.terminal.borrow().is_empty(),
        "progress is not retained"
    );
    observer.on_sending_complete(stats.clone());
    observer.on_phase_complete(stats.clone(), None);
    observer.on_phase_complete(stats.clone(), None);
    let mut unknown = stats.clone();
    unknown.phase_index = 1;
    observer.on_phase_complete(unknown, None);
    observer.on_phases_complete(vec![stats]);
    assert_eq!(
        observer.terminal.borrow().len(),
        1,
        "bounded by authored phases, not events"
    );
    let events = delegate.events.borrow();
    assert_eq!(events[0], "start");
    assert_eq!(
        events.iter().filter(|event| **event == "progress").count(),
        32
    );
    assert_eq!(
        &events[33..],
        &["sending", "complete", "complete", "complete", "all"]
    );
}

struct DelayedTerminalSupplementBackendFactory;

impl GraphPhaseBackendFactory for DelayedTerminalSupplementBackendFactory {
    fn prepare_backend(
        &self,
        config: GraphPhaseBackendConfig,
    ) -> Result<PreparedGraphPhaseBackend> {
        Ok(PreparedGraphPhaseBackend {
            allocation: crate::graph::placement::PreparedGraphAllocation::new(1).unwrap(),
            placement: Rc::new(DelayedTerminalSupplementPlacement {
                events: config.events,
            }),
            requires_node_records: true,
        })
    }
}

struct DelayedTerminalSupplementPlacement {
    events: Arc<dyn GraphExecutionEventSink>,
}

#[async_trait::async_trait(?Send)]
impl TracePlacement for DelayedTerminalSupplementPlacement {
    async fn execute_trace(
        &self,
        program: GraphTraceProgram,
        cancellation: Option<crate::graph::execution::TraceCancellation>,
    ) -> Result<TraceCompletion, TraceError> {
        assert!(
            cancellation.is_none(),
            "test backend does not support trace-local cancellation"
        );
        let trace_id = program.profiling.trace.id.clone();
        emit_fixture_report(
            self.events.as_ref(),
            GraphExecutionEvent::Record {
                trace_id: trace_id.clone(),
                record: Box::new(graph_phase_record(&trace_id, false, false)),
                node_id: Some("n_0".into()),
                issue: None,
                provider_origin: None,
            },
        )?;
        for _ in 0..8 {
            tokio::task::yield_now().await;
        }
        self.events.emit(GraphExecutionEvent::TraceSupplement {
            supplement: TraceTerminalSupplement::new(
                "run".into(),
                format!("{trace_id}::trajectory"),
                trace_id,
                0,
                "recorded_replay",
            ),
        })?;
        Ok(TraceCompletion::Exhausted)
    }

    async fn finish_trace_reports(
        &self,
        _trace_id: &str,
        execution: Result<TraceCompletion, TraceError>,
    ) -> crate::graph::execution::TraceFinalization {
        // These fixture operations publish synchronously and own no report tail.
        crate::graph::execution::TraceFinalization::reportless(execution)
    }
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn graph_phase_folds_terminal_supplement_after_last_node_satisfies_phase_stop() {
    let mut program = GraphTraceProgram::static_graph(pressure_one_node_plan("recorded-root"));
    program.driver = TraceDriverSpec::recorded_replay();
    let input = GraphInputBundle {
        programs: vec![program],
        segments: Arc::new(
            LayeredSegmentBuilder::new()
                .freeze()
                .expect("test store freezes"),
        ),
        metadata: aiperf_core::model::graph::input::GraphInputMetadata {
            format: "agent_recording".into(),
            root_count: 1,
            node_count: 1,
            warning_facts: Vec::new(),
        },
        concurrent_windows: None,
    };

    let output = tokio::task::LocalSet::new()
        .run_until(run_graph_phases(
            &[concurrency_phase(1, Some(1))],
            "benchmark",
            Path::new("."),
            &input,
            NonvirtualPausedClock::new(),
            None,
            RngRoot::new(Some(7)),
            false,
            false,
            TStarWindow::default(),
            vec![Vec::new()],
            &DelayedTerminalSupplementBackendFactory,
            OnFailure::Abort,
            None,
            None,
            Rc::new(NoopPhaseObserver),
            None,
            None,
            None,
        ))
        .await
        .expect("successful recorded trace reaches terminal folding");

    assert_eq!(output.captured.len(), 1);
    assert_eq!(output.supplement.traces.len(), 1);
    assert_eq!(
        output.supplement.traces[0].trace_id,
        "phase-0::recorded-root::instance-0"
    );
}

struct PendingTracePlacement {
    dropped: Rc<Cell<u64>>,
}

struct PendingTraceGuard {
    dropped: Rc<Cell<u64>>,
}

impl Drop for PendingTraceGuard {
    fn drop(&mut self) {
        self.dropped.set(self.dropped.get() + 1);
    }
}

#[async_trait::async_trait(?Send)]
impl TracePlacement for PendingTracePlacement {
    async fn execute_trace(
        &self,
        _program: GraphTraceProgram,
        cancellation: Option<crate::graph::execution::TraceCancellation>,
    ) -> Result<TraceCompletion, TraceError> {
        assert!(
            cancellation.is_none(),
            "test backend does not support trace-local cancellation"
        );
        let _guard = PendingTraceGuard {
            dropped: self.dropped.clone(),
        };
        std::future::pending().await
    }

    fn cancel_inflight(&self) -> Result<(), TraceError> {
        Ok(())
    }

    async fn finish_trace_reports(
        &self,
        _trace_id: &str,
        execution: Result<TraceCompletion, TraceError>,
    ) -> crate::graph::execution::TraceFinalization {
        // These fixture operations publish synchronously and own no report tail.
        crate::graph::execution::TraceFinalization::reportless(execution)
    }
}

struct PendingTraceBackendFactory {
    dropped: Rc<Cell<u64>>,
}

impl GraphPhaseBackendFactory for PendingTraceBackendFactory {
    fn prepare_backend(
        &self,
        _config: GraphPhaseBackendConfig,
    ) -> Result<PreparedGraphPhaseBackend> {
        Ok(PreparedGraphPhaseBackend {
            allocation: crate::graph::placement::PreparedGraphAllocation::new(1).unwrap(),
            placement: Rc::new(PendingTracePlacement {
                dropped: self.dropped.clone(),
            }),
            requires_node_records: true,
        })
    }
}

struct PendingTraceDropSidecar {
    dropped: Rc<Cell<u64>>,
}

impl ScheduledPhaseSidecar for PendingTraceDropSidecar {
    fn start(&self) -> LocalPhaseFuture<Result<()>> {
        Box::pin(async { Ok(()) })
    }

    fn finish(&self) -> LocalPhaseFuture<Result<()>> {
        let dropped = self.dropped.clone();
        Box::pin(async move {
            ensure!(
                dropped.get() == 1,
                "pending placement survived graph phase finalization"
            );
            Ok(())
        })
    }
}

#[test]
fn graph_phase_force_completion_aborts_and_joins_pending_workload() {
    let sim = Rc::new(aiperf_core::clock::SimClock::new());
    let input = GraphInputBundle {
        programs: vec![GraphTraceProgram::static_graph(pressure_one_node_plan(
            "pending-root",
        ))],
        segments: Arc::new(
            LayeredSegmentBuilder::new()
                .freeze()
                .expect("test store freezes"),
        ),
        metadata: aiperf_core::model::graph::input::GraphInputMetadata {
            format: "weka_trace".into(),
            root_count: 1,
            node_count: 1,
            warning_facts: Vec::new(),
        },
        concurrent_windows: None,
    };
    let phase: PhaseSpec = serde_json::from_value(serde_json::json!({
        "type": "concurrency",
        "name": "profiling",
        "exclude_from_results": false,
        "concurrency": 1,
        "sessions": 1,
        "duration": 0.000000001,
        "grace_period": 0.0,
    }))
    .unwrap();
    let dropped = Rc::new(Cell::new(0));
    let backend = PendingTraceBackendFactory {
        dropped: dropped.clone(),
    };
    let sidecar: Rc<dyn ScheduledPhaseSidecar> = Rc::new(PendingTraceDropSidecar {
        dropped: dropped.clone(),
    });
    let clock: Rc<dyn Clock> = sim.clone();

    let output = aiperf_core::clock::drive_sim(sim.clone(), |_handle| async {
        let _ = run_graph_phases(
            &[phase],
            "benchmark",
            Path::new("."),
            &input,
            clock,
            None,
            RngRoot::new(Some(7)),
            false,
            false,
            TStarWindow::default(),
            vec![vec![sidecar]],
            &backend,
            OnFailure::Abort,
            None,
            None,
            Rc::new(NoopPhaseObserver),
            None,
            None,
            None,
        )
        .await;
    });

    assert!(!output.deadlocked);
    assert_eq!(sim.now_ns(), 10_000_000_001);
    assert_eq!(dropped.get(), 1, "pending placement must be dropped once");
}

fn cache_pressure_warmup(seamless_profiling: bool) -> Vec<PhaseSpec> {
    let warmup: PhaseSpec = serde_json::from_value(serde_json::json!({
        "type": "concurrency",
        "name": "warmup",
        "exclude_from_results": true,
        "concurrency": 2,
        "agentic_cache_warmup_duration": 12.5,
    }))
    .unwrap();
    let profiling: PhaseSpec = serde_json::from_value(serde_json::json!({
        "type": "concurrency",
        "name": "profiling",
        "exclude_from_results": false,
        "concurrency": 2,
        "seamless": seamless_profiling,
    }))
    .unwrap();
    vec![warmup, profiling]
}

#[test]
fn unbound_warmup_inherits_a_bounded_deadline_from_the_run_budget() {
    let warmup: PhaseSpec = serde_json::from_value(serde_json::json!({
        "type": "concurrency",
        "name": "warmup",
        "exclude_from_results": true,
        "concurrency": 2,
    }))
    .unwrap();
    let profiling: PhaseSpec = serde_json::from_value(serde_json::json!({
        "type": "concurrency",
        "name": "profiling",
        "exclude_from_results": false,
        "concurrency": 2,
        "duration": 120.0,
    }))
    .unwrap();
    let phases = vec![warmup, profiling];
    let mut configs = phases
        .iter()
        .enumerate()
        .map(|(index, spec)| phase_config(spec, phase_seamless_to_next(&phases, index)))
        .collect::<Result<Vec<_>>>()
        .unwrap();

    // Without a deadline the lifecycle reports no time left, so neither
    // `stop_issuing` nor `cancel_inflight` can ever fire on the warmup.
    assert_eq!(configs[0].stop.expected_duration_ns, None);
    assert_eq!(configs[0].grace_period, GracePeriod::Infinite);

    bound_unbound_warmup_phases(&phases, &mut configs).unwrap();

    // A quarter of the 120s budget is below the floor, so the floor applies.
    assert_eq!(
        configs[0].stop.expected_duration_ns,
        Some(seconds_to_ns(30.0).unwrap())
    );
    assert_eq!(configs[0].grace_period, GracePeriod::Finite(0));
    // Profiling keeps its own authored budget and grace policy.
    assert_eq!(
        configs[1].stop.expected_duration_ns,
        Some(seconds_to_ns(120.0).unwrap())
    );
}

#[test]
fn authored_full_pass_warmup_is_not_rebounded_by_profiling_duration() {
    let warmup: PhaseSpec = serde_json::from_value(serde_json::json!({
        "type": "concurrency",
        "name": "warmup",
        "kind": "warmup",
        "exclude_from_results": true,
        "concurrency": 2,
        "sessions": "all",
    }))
    .unwrap();
    let profiling: PhaseSpec = serde_json::from_value(serde_json::json!({
        "type": "concurrency",
        "name": "profiling",
        "exclude_from_results": false,
        "concurrency": 2,
        "duration": 1.0,
    }))
    .unwrap();
    let phases = vec![warmup, profiling];
    let mut configs = phases
        .iter()
        .enumerate()
        .map(|(index, spec)| phase_config(spec, phase_seamless_to_next(&phases, index)))
        .collect::<Result<Vec<_>>>()
        .unwrap();
    bound_unbound_warmup_phases(&phases, &mut configs).unwrap();
    assert_eq!(configs[0].stop.expected_duration_ns, None);
    assert_eq!(configs[0].grace_period, GracePeriod::Infinite);
    assert_eq!(
        configs[1].stop.expected_duration_ns,
        Some(seconds_to_ns(1.0).unwrap())
    );
}

#[test]
fn cache_pressure_warmup_keeps_its_own_authored_bound() {
    let phases = cache_pressure_warmup(false);
    let mut configs = phases
        .iter()
        .enumerate()
        .map(|(index, spec)| phase_config(spec, phase_seamless_to_next(&phases, index)))
        .collect::<Result<Vec<_>>>()
        .unwrap();
    let before = configs[0].grace_period;
    bound_unbound_warmup_phases(&phases, &mut configs).unwrap();
    assert_eq!(configs[0].stop.expected_duration_ns, None);
    assert_eq!(configs[0].grace_period, before);
}

/// The profiling-carried per-lane quota warmup synthesized by
/// `resolve_weka_graph_phases` has no request/session/duration bound of its
/// own, but its quota ends it. Like the AgentX 1.1 oracle, it must not
/// inherit the profiling-derived deadline, and without an explicit agentic
/// grace its barrier stays infinite instead of cancelling in-flight primes.
#[test]
fn per_lane_quota_warmup_is_not_bound_by_the_profiling_budget() {
    for (grace, expected_grace) in [
        (None, GracePeriod::Infinite),
        (
            Some(1800.0),
            GracePeriod::Finite(seconds_to_ns(1800.0).unwrap()),
        ),
    ] {
        let mut warmup = serde_json::json!({
            "type": "concurrency",
            "name": "warmup",
            "kind": "warmup",
            "exclude_from_results": true,
            "concurrency": 2,
            "warmup_requests_per_lane": 10,
        });
        if let Some(grace) = grace {
            warmup["grace_period"] = serde_json::json!(grace);
        }
        let warmup: PhaseSpec = serde_json::from_value(warmup).unwrap();
        let profiling: PhaseSpec = serde_json::from_value(serde_json::json!({
            "type": "concurrency",
            "name": "profiling",
            "exclude_from_results": false,
            "concurrency": 2,
            "duration": 900.0,
            "warmup_requests_per_lane": 10,
        }))
        .unwrap();
        let phases = vec![warmup, profiling];
        let mut configs = phases
            .iter()
            .enumerate()
            .map(|(index, spec)| phase_config(spec, phase_seamless_to_next(&phases, index)))
            .collect::<Result<Vec<_>>>()
            .unwrap();
        bound_unbound_warmup_phases(&phases, &mut configs).unwrap();
        assert_eq!(
            configs[0].stop.expected_duration_ns, None,
            "a quota warmup must not receive the injected 225s deadline (grace {grace:?})"
        );
        assert_eq!(configs[0].stop.total_expected_requests, None);
        assert_eq!(configs[0].grace_period, expected_grace);
        assert_eq!(
            configs[1].stop.expected_duration_ns,
            Some(seconds_to_ns(900.0).unwrap())
        );
    }
}

#[test]
fn cache_pressure_warmup_waits_for_drain_with_or_without_seamless_profiling() {
    for seamless in [false, true] {
        validate_graph_phases(&cache_pressure_warmup(seamless)).unwrap();
    }
}

#[test]
fn recorded_graph_wrap_policy_rejects_unintentional_lane_cloning() {
    let input = wrap_policy_input(2);
    let phases = [concurrency_phase(3, Some(3))];
    let error = validate_dataset_wrap_policy(&phases, &input, false, false).unwrap_err();
    assert!(format!("{error:#}").contains("dataset wrapping is disabled"));
    validate_dataset_wrap_policy(&phases, &input, true, false).unwrap();
}

#[test]
fn wrap_policy_counts_each_phases_selected_program_subset() {
    let mut input = wrap_policy_input(2);
    input.programs[0].driver = input.programs[0].driver.clone().with_warmup_phase();

    let profiling = concurrency_phase(2, Some(2));
    let mut warmup = concurrency_phase(2, Some(2));
    let PhaseSpec::Concurrency { common, .. } = &mut warmup else {
        panic!("the fixture is a concurrency phase")
    };
    common.name = "warmup".into();
    common.kind = Some(aiperf_core::protocol::protocol_dto::PhaseRoleSpec::Warmup);
    common.exclude_from_results = true;

    for phase in [warmup, profiling] {
        let error =
            validate_dataset_wrap_policy(std::slice::from_ref(&phase), &input, false, false)
                .expect_err("two lanes over one same-role program must be refused");
        assert!(
            format!("{error:#}").contains("exceeds the 1 distinct loaded traces"),
            "unexpected refusal for {}: {error:#}",
            phase.common().name
        );
    }
}

#[test]
fn recorded_graph_wrap_policy_allows_wrapping_when_cache_bust_is_enabled() {
    let input = wrap_policy_input(2);
    let phases = [concurrency_phase(3, Some(3))];
    // `run_graph_phases` passes `allow_dataset_wrap || cache_bust_enabled`.
    let cache_bust_enabled = CacheBustTarget::FirstTurnPrefix.is_enabled();
    validate_dataset_wrap_policy(&phases, &input, false || cache_bust_enabled, false).unwrap();
    assert!(!CacheBustTarget::None.is_enabled());
}

#[test]
fn recorded_graph_wrap_policy_allows_bounded_or_one_pass_corpora() {
    let input = wrap_policy_input(2);
    validate_dataset_wrap_policy(&[concurrency_phase(3, Some(2))], &input, false, false).unwrap();
    validate_dataset_wrap_policy(&[concurrency_phase(3, None)], &input, false, false).unwrap();
}

/// Cross-crate adapter-to-policy proof for the authored-graph wrap authority:
/// a `dag_jsonl` dataset that sets `dataset.synthesis.allow_dataset_wrap: false`
/// must reach this gate as `false`, so one loaded trace under two concurrent
/// lanes is refused instead of silently wrapping. Loading through the real
/// adapter (not a synthetic bundle) is what ties the refusal to the authored
/// setting rather than to the policy in isolation.
#[tokio::test]
async fn authored_dag_jsonl_wrap_disabled_refuses_oversubscription() {
    use crate::input::graph_input::{
        BuiltinRunnerGraphInputAdapterResolver, GraphInputAdapterResolver, GraphInputContext,
    };
    use aiperf_core::tokenizers::TiktokenTokenizer;

    let resolver = BuiltinRunnerGraphInputAdapterResolver::new();
    let raw = serde_json::value::to_raw_value(&serde_json::json!({
        "type": "file",
        "format": "dag_jsonl",
        "sampling": "sequential",
        "records": [{
            "session_id": "root",
            "turns": [{"messages": [{"role": "user", "content": "hello"}]}]
        }],
        "synthesis": {
            "speedup_ratio": 1.0,
            "prefix_len_multiplier": 1.0,
            "prefix_root_multiplier": 1,
            "prompt_len_multiplier": 1.0,
            "output_len_multiplier": 1.0,
            "allow_dataset_wrap": false
        }
    }))
    .unwrap();
    let prepared = resolver
        .load(
            &raw,
            &GraphInputContext {
                tokenizer: &TiktokenTokenizer::builtin(),
                run_random_seed: Some(42),
                load_timing: None,
            },
        )
        .await
        .expect("authored dag_jsonl lowers");
    assert_eq!(prepared.bundle.metadata.root_count, 1);
    assert!(
        !prepared.allow_dataset_wrap,
        "the authored `false` must reach the gate"
    );

    // One loaded trace, two concurrent lanes, wrapping disabled: the gate must
    // refuse rather than recycle the single trace.
    let phases = [concurrency_phase(2, Some(2))];
    let error = validate_dataset_wrap_policy(
        &phases,
        &prepared.bundle,
        prepared.allow_dataset_wrap,
        false,
    )
    .expect_err("wrapping disabled must refuse two lanes over one trace");
    assert!(
        format!("{error:#}").contains("dataset wrapping is disabled"),
        "unexpected refusal: {error:#}"
    );
}

/// A phase whose trees are planned on demand retains no recorded corpus, so
/// the gate that protects a finite corpus from over-subscription does not
/// apply: the bundle has no programs, and the source generates a distinct
/// tree per slot rather than recycling one.
#[test]
fn plan_on_demand_phases_are_exempt_from_the_wrap_policy() {
    let input = wrap_policy_input(0);
    let phases = [concurrency_phase(4, Some(40))];
    let error = validate_dataset_wrap_policy(&phases, &input, false, false).unwrap_err();
    assert!(
        format!("{error:#}").contains("exceeds the 0 distinct loaded traces"),
        "a recorded bundle with no corpus still fails closed"
    );
    validate_dataset_wrap_policy(&phases, &input, false, true).unwrap();
}

/// In-memory `tracing` writer for observability assertions.
#[derive(Clone, Default)]
struct Capture(std::sync::Arc<std::sync::Mutex<Vec<u8>>>);

impl std::io::Write for Capture {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Capture {
    fn contents(&self) -> String {
        String::from_utf8(self.0.lock().unwrap().clone()).unwrap()
    }

    /// Run `f` with an INFO-level fmt subscriber writing into this capture.
    fn record<T>(&self, f: impl FnOnce() -> T) -> T {
        let _guard = tracing::subscriber::set_default(
            tracing_subscriber::fmt()
                .with_ansi(false)
                .with_max_level(tracing::Level::INFO)
                .with_writer({
                    let capture = self.clone();
                    move || capture.clone()
                })
                .finish(),
        );
        f()
    }
}

/// The wrap observability record names the distinct trace count, the
/// per-phase lanes, the duplication factor, and the wrap permission with
/// its two sources.
#[test]
fn wrap_observability_records_lanes_duplication_and_permission() {
    let capture = Capture::default();
    capture.record(|| {
        let input = wrap_policy_input(2);
        let phases = [concurrency_phase(3, Some(3))];
        log_dataset_wrap_observability(&phases, &input, true, false, false);
    });

    let log = capture.contents();
    assert!(
        log.contains(
            "graph dataset wrap policy: 2 distinct loaded traces, 3 lane(s) across 1 \
             phase(s) [profiling=3], avg 1.5 lanes per trace; wrapping permitted \
             (allow_dataset_wrap=true, cache_bust_enabled=false, planned_on_demand=false)"
        ),
        "{log}"
    );
    assert!(log.contains("distinct_traces=2"), "{log}");
    assert!(log.contains("avg_lanes_per_trace=1.5"), "{log}");
    assert!(log.contains("wrapping_permitted=true"), "{log}");
}

/// The lane model mirrors the validator: one-pass phases run each trace
/// once, sessions bounded within the corpus are the lane count, and every
/// other phase is measured by its concurrency.
#[test]
fn wrap_observability_mirrors_the_validator_lane_model() {
    let capture = Capture::default();
    capture.record(|| {
        let input = wrap_policy_input(2);
        let phases = [
            concurrency_phase(3, None),     // one-pass: 2 lanes
            concurrency_phase(5, Some(2)),  // bounded sessions: 2 lanes
            concurrency_phase(1, Some(40)), // over-corpus sessions: 1 lane
        ];
        log_dataset_wrap_observability(&phases, &input, false, false, false);
    });

    let log = capture.contents();
    assert!(
        log.contains(
            "graph dataset wrap policy: 2 distinct loaded traces, 5 lane(s) across 3 \
             phase(s) [profiling=2, profiling=2, profiling=1], avg 2.5 lanes per trace; \
             wrapping disabled (allow_dataset_wrap=false, cache_bust_enabled=false, \
             planned_on_demand=false)"
        ),
        "{log}"
    );
    assert!(log.contains("total_lanes=5"), "{log}");
    assert!(log.contains("wrapping_permitted=false"), "{log}");
}

/// An empty corpus records a zero duplication factor rather than dividing
/// by zero.
#[test]
fn wrap_observability_handles_an_empty_corpus() {
    let capture = Capture::default();
    capture.record(|| {
        let input = wrap_policy_input(0);
        log_dataset_wrap_observability(&[concurrency_phase(1, None)], &input, false, true, false);
    });

    let log = capture.contents();
    assert!(
        log.contains(
            "graph dataset wrap policy: 0 distinct loaded traces, 0 lane(s) across 1 \
             phase(s) [profiling=0], avg 0.0 lanes per trace; wrapping permitted \
             (allow_dataset_wrap=false, cache_bust_enabled=true, planned_on_demand=false)"
        ),
        "{log}"
    );
}

#[test]
fn prepare_graph_phase_accepts_recorded_replay_programs_without_static_projection() {
    let mut recorded = GraphTraceProgram::static_graph(GraphTracePlan {
        graph: GraphRecord::default(),
        trace: TraceRecord {
            id: "recorded-root".into(),
            graph_ref: None,
            initial_state: Default::default(),
        },
        arrival_offset_ns: None,
    });
    recorded.driver = TraceDriverSpec::recorded_replay();
    recorded.replay = Some(ReplayTraceMetadata {
        manifest_ordinal: 0,
        identity: ReplayTaskIdentity {
            adapter: "adapter".into(),
            family: "family".into(),
            task_id: "task".into(),
            primary_role: None,
        },
        source_digest: "digest".into(),
        normalization_target_digest: None,
        target_output_tokens: vec![8],
        expected_llm_node_count: 1,
        expected_tool_node_count: 0,
        request_profile_identity: "profile".into(),
        comparability_annotations: BTreeMap::new(),
    });
    let input = GraphInputBundle {
        programs: vec![recorded],
        segments: Arc::new(
            LayeredSegmentBuilder::new()
                .freeze()
                .expect("test store freezes"),
        ),
        metadata: aiperf_core::model::graph::input::GraphInputMetadata {
            format: "agent_recording".into(),
            root_count: 1,
            node_count: 0,
            warning_facts: Vec::new(),
        },
        concurrent_windows: None,
    };
    let phase = concurrency_phase(1, Some(1));

    prepare_graph_phase(
        0,
        Some(0),
        &phase,
        phase_recorded_schedule(&input.metadata.format, std::slice::from_ref(&phase), &phase),
        "benchmark",
        Path::new("."),
        &input,
        Rc::new(aiperf_core::clock::SimClock::new()),
        None,
        RngRoot::new(Some(7)),
        TStarWindow::default(),
        GraphTraceInstanceSequence::default(),
        GraphReportSessionSequence::new(None),
        Some(Rc::new(SlotPool::new(1))),
        &NoopGraphPhaseBackendFactory,
        OnFailure::Abort,
        None,
        None,
        false,
        None,
        &mut None,
    )
    .expect("recorded replay programs should bypass static-graph projection");
}

#[test]
fn recorded_replay_full_pass_resume_continues_at_the_warmup_cursor() {
    let programs = (0..3)
        .map(|index| {
            let id = index.to_string();
            let mut program = GraphTraceProgram::static_graph(pressure_one_node_plan(&id));
            program.driver = TraceDriverSpec::recorded_replay();
            program.replay = Some(ReplayTraceMetadata {
                manifest_ordinal: index,
                identity: ReplayTaskIdentity {
                    adapter: "adapter".into(),
                    family: "family".into(),
                    task_id: format!("task-{id}"),
                    primary_role: None,
                },
                source_digest: format!("digest-{id}"),
                normalization_target_digest: None,
                target_output_tokens: vec![8],
                expected_llm_node_count: 1,
                expected_tool_node_count: 0,
                request_profile_identity: "profile".into(),
                comparability_annotations: BTreeMap::new(),
            });
            program
        })
        .collect::<Vec<_>>();
    let input = GraphInputBundle {
        programs: programs.clone(),
        segments: Arc::new(
            LayeredSegmentBuilder::new()
                .freeze()
                .expect("test store freezes"),
        ),
        metadata: aiperf_core::model::graph::input::GraphInputMetadata {
            format: "agent_recording".into(),
            root_count: 3,
            node_count: 3,
            warning_facts: Vec::new(),
        },
        concurrent_windows: None,
    };
    let mut phase = concurrency_phase(1, Some(3));
    phase.common_mut().sessions = Some(PhaseSessions::All);
    let mut prepared = prepare_graph_phase(
        0,
        Some(0),
        &phase,
        phase_recorded_schedule(&input.metadata.format, std::slice::from_ref(&phase), &phase),
        "benchmark",
        Path::new("."),
        &input,
        Rc::new(aiperf_core::clock::SimClock::new()),
        None,
        RngRoot::new(Some(7)),
        TStarWindow::default(),
        GraphTraceInstanceSequence::default(),
        GraphReportSessionSequence::new(None),
        Some(Rc::new(SlotPool::new(1))),
        &NoopGraphPhaseBackendFactory,
        OnFailure::Abort,
        None,
        None,
        false,
        None,
        &mut None,
    )
    .expect("recorded full-pass preparation retains resume inputs");
    let resume = prepared.resume.take().expect("recorded replay resume");
    let recorded = resume
        .recorded_replay_programs
        .clone()
        .expect("recorded replay programs are retained");
    let source = build_recorded_replay_full_pass_resume_source(&resume, recorded, 1)
        .expect("resume starts after one admitted warmup root");
    let replayed = std::iter::from_fn(|| source.next_trace_blocking().unwrap()).collect::<Vec<_>>();
    let roots = replayed
        .iter()
        .map(|program| {
            program
                .profiling
                .trace
                .id
                .rsplit_once("::instance-")
                .map(|(template, _)| template.to_owned())
                .unwrap()
        })
        .collect::<Vec<_>>();
    assert_eq!(roots, ["1", "2", "0"]);
    assert!(
        replayed.iter().all(|program| {
            program.driver.kind == "recorded_replay" && program.replay.is_some()
        }),
        "recorded replay driver and metadata must survive the resume"
    );
}

/// The shared runtime/prepared-bundle gate refuses every fixed schedule,
/// warmup included, on a format that cannot honour recorded starts; the
/// prepared path applies the same gate to warmup phases. Controls: the same
/// phases are admitted on recorded formats, and ordinary phases pass on any format.
#[test]
fn graph_fixed_schedule_gate_covers_warmup_on_every_format() {
    let fixed = |name: &str, kind: &str| {
        serde_json::from_value::<PhaseSpec>(serde_json::json!({
            "type": "fixed_schedule", "name": name, "kind": kind,
            "exclude_from_results": kind == "warmup", "auto_offset": true,
        }))
        .unwrap()
    };
    let warmup = fixed("warmup", "warmup");
    let profiling = fixed("profiling", "profiling");
    let ordinary = named_concurrency_phase("ordinary");
    for format in ["agent_recording", "conditional_graph"] {
        for phases in [
            vec![warmup.clone(), ordinary.clone()],
            vec![ordinary.clone(), profiling.clone()],
        ] {
            let error = admit_fixed_schedule_format(format, &phases)
                .expect_err("a fixed schedule needs absolute recorded starts");
            assert_eq!(
                error.to_string(),
                format!(
                    "graph fixed_schedule requires a format whose recorded starts are \
                     absolute (weka_trace, tracelab, or a timestamped dag_jsonl); \
                     {format:?} cannot honor a recorded timeline"
                )
            );
        }
        admit_fixed_schedule_format(format, std::slice::from_ref(&ordinary))
            .expect("no fixed schedule, nothing to refuse");
    }
    for format in ["weka_trace", "tracelab"] {
        admit_fixed_schedule_format(format, &[warmup.clone(), profiling.clone()])
            .expect("recorded formats admit warmup and profiling fixed schedules");
    }
    admit_fixed_schedule_format("dag_jsonl", &[ordinary.clone(), profiling.clone()])
        .expect("a profiling dag_jsonl fixed schedule is admitted");
    assert_eq!(
        admit_fixed_schedule_format("dag_jsonl", &[warmup, profiling])
            .expect_err("a dag_jsonl warmup fixed schedule is refused")
            .to_string(),
        aiperf_core::config::validate::DAG_WARMUP_FIXED_SCHEDULE_REFUSAL
    );
}

/// Only a profiling `fixed_schedule` phase replays a timestamped `dag_jsonl`
/// with recorded floors, anchored at its own `auto_offset`. An ordinary phase
/// of the same run reads the shared, unstamped corpus, so its timestamps stay
/// inert there, and a warmup fixed schedule is refused rather than run untimed.
#[tokio::test]
async fn recorded_dag_floors_are_stamped_for_the_profiling_fixed_phase_only() {
    use crate::dataset::graph_input_config::GraphInputConfig;
    use crate::dataset::{DatasetSource, LoadConfig};
    use aiperf_core::tokenizers::TiktokenTokenizer;

    let input = crate::graph::input::compile_dag_jsonl_input(
        GraphInputConfig {
            load: LoadConfig::new(DatasetSource::Inline(serde_json::json!([
                {"session_id": "a", "turns": [
                    {"messages": [{"role": "user", "content": "a0"}], "timestamp": 4_000},
                    {"messages": [{"role": "user", "content": "a1"}], "timestamp": 6_000}
                ]}
            ]))),
            root_limit: None,
        },
        &TiktokenTokenizer::builtin(),
    )
    .await
    .expect("compile the corpus");
    let floors = |bundle: &GraphInputBundle| {
        let mut floors = bundle
            .programs
            .iter()
            .flat_map(|program| program.profiling.graph.nodes.values())
            .filter_map(|node| node.as_llm())
            .filter_map(|node| {
                node.metadata
                    .get(aiperf_core::model::graph::input::ARRIVAL_OFFSET_US_METADATA)?
                    .as_f64()
            })
            .collect::<Vec<_>>();
        floors.sort_by(f64::total_cmp);
        floors
    };
    let phase = |value: serde_json::Value| serde_json::from_value::<PhaseSpec>(value).unwrap();

    let ordinary = named_concurrency_phase("ordinary");
    assert!(
        recorded_fixed_schedule_input(&ordinary, RecordedSchedule::Off, &input)
            .unwrap()
            .is_none(),
        "timestamps stay inert outside the profiling fixed schedule"
    );
    // A warmup fixed schedule would run the corpus untimed, so phase
    // preparation refuses it with the admission message rather than run it.
    let warmup_fixed = phase(serde_json::json!({
        "type": "fixed_schedule", "name": "warmup", "kind": "warmup",
        "exclude_from_results": true, "auto_offset": true,
    }));
    assert_eq!(
        recorded_fixed_schedule_input(&warmup_fixed, RecordedSchedule::Off, &input)
            .err()
            .expect("a dag_jsonl warmup fixed schedule is refused")
            .to_string(),
        aiperf_core::config::validate::DAG_WARMUP_FIXED_SCHEDULE_REFUSAL
    );
    // The shared runtime/prepared-bundle guard: refused only for dag_jsonl
    // with a warmup fixed schedule; a profiling one and other formats pass.
    let profiling_fixed = phase(serde_json::json!({
        "type": "fixed_schedule", "name": "profiling", "exclude_from_results": false,
        "auto_offset": true,
    }));
    assert!(
        refuse_dag_warmup_fixed_schedule(
            "dag_jsonl",
            &[warmup_fixed.clone(), profiling_fixed.clone()]
        )
        .is_err()
    );
    refuse_dag_warmup_fixed_schedule("dag_jsonl", &[ordinary.clone(), profiling_fixed])
        .expect("a profiling fixed schedule stays admitted");
    refuse_dag_warmup_fixed_schedule("weka_trace", &[warmup_fixed])
        .expect("other recorded formats keep their warmup behaviour");
    assert!(
        floors(&input).is_empty(),
        "the shared corpus stays unstamped"
    );

    for (auto_offset, expected) in [
        (true, [0.0, 2_000_000.0]),
        (false, [4_000_000.0, 6_000_000.0]),
    ] {
        let fixed = phase(serde_json::json!({
            "type": "fixed_schedule", "name": "profiling", "exclude_from_results": false,
            "auto_offset": auto_offset,
        }));
        assert_eq!(
            phase_recorded_schedule("dag_jsonl", std::slice::from_ref(&fixed), &fixed),
            RecordedSchedule::PhaseOrigin
        );
        let stamped = recorded_fixed_schedule_input(&fixed, RecordedSchedule::PhaseOrigin, &input)
            .unwrap()
            .expect("the profiling fixed schedule replays recorded instants");
        assert_eq!(floors(&stamped), expected, "auto_offset={auto_offset}");
    }
}

#[derive(Clone)]
struct FixedPhaseWallTargetBackend {
    clock: Rc<dyn Clock>,
    seen: Rc<RefCell<Vec<Vec<f64>>>>,
}

impl GraphPhaseBackendFactory for FixedPhaseWallTargetBackend {
    fn prepare_backend(
        &self,
        _config: GraphPhaseBackendConfig,
    ) -> Result<PreparedGraphPhaseBackend> {
        Ok(PreparedGraphPhaseBackend {
            allocation: crate::graph::placement::PreparedGraphAllocation::new(1).unwrap(),
            placement: Rc::new(self.clone()),
            requires_node_records: false,
        })
    }
}

#[async_trait::async_trait(?Send)]
impl TracePlacement for FixedPhaseWallTargetBackend {
    async fn execute_trace(
        &self,
        program: GraphTraceProgram,
        _cancellation: Option<crate::graph::execution::TraceCancellation>,
    ) -> Result<TraceCompletion, TraceError> {
        if self.seen.borrow().is_empty() {
            self.clock.clone().sleep(1_000_000_000).await;
        }
        let mut targets = program
            .profiling
            .graph
            .nodes
            .values()
            .filter_map(|node| node.as_llm())
            .filter_map(|node| {
                node.metadata
                    .get(aiperf_core::model::graph::input::RECORDED_START_WALL_US_METADATA)?
                    .as_f64()
            })
            .collect::<Vec<_>>();
        targets.sort_by(f64::total_cmp);
        self.seen.borrow_mut().push(targets);
        Ok(TraceCompletion::Exhausted)
    }

    async fn finish_trace_reports(
        &self,
        _trace_id: &str,
        execution: Result<TraceCompletion, TraceError>,
    ) -> crate::graph::execution::TraceFinalization {
        crate::graph::execution::TraceFinalization::reportless(execution)
    }
}

/// Two fixed phases with different auto_offset values consume independent
/// stamped inputs and wall origins instead of sharing the first phase's copy.
#[test]
fn fixed_phases_with_different_auto_offsets_keep_independent_origins() {
    use crate::dataset::graph_input_config::GraphInputConfig;
    use crate::dataset::{DatasetSource, LoadConfig};
    use aiperf_core::tokenizers::TiktokenTokenizer;

    let input = tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("outer runtime for async DAG lowering")
        .block_on(crate::graph::input::compile_dag_jsonl_input(
            GraphInputConfig {
                load: LoadConfig::new(DatasetSource::Inline(serde_json::json!([
                    {"session_id": "a", "turns": [
                        {"messages": [{"role": "user", "content": "a0"}], "timestamp": 4_000},
                        {"messages": [{"role": "user", "content": "a1"}], "timestamp": 6_000}
                    ]}
                ]))),
                root_limit: None,
            },
            &TiktokenTokenizer::builtin(),
        ))
        .expect("compile the corpus");
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    let seen = Rc::new(RefCell::new(Vec::new()));
    let backend = FixedPhaseWallTargetBackend {
        clock: clock.clone(),
        seen: seen.clone(),
    };
    let phase = |name: &str, auto_offset| {
        serde_json::from_value::<PhaseSpec>(serde_json::json!({
            "type": "fixed_schedule", "name": name, "exclude_from_results": false,
            "auto_offset": auto_offset, "seamless": false,
        }))
        .unwrap()
    };
    aiperf_core::clock::drive_sim(clock.clone(), |_handle| async {
        run_graph_phases(
            &[phase("first", true), phase("second", false)],
            "benchmark",
            Path::new("."),
            &input,
            clock.clone(),
            None,
            RngRoot::new(Some(7)),
            false,
            false,
            TStarWindow::default(),
            vec![Vec::new(), Vec::new()],
            &backend,
            OnFailure::Abort,
            None,
            None,
            Rc::new(NoopPhaseObserver),
            None,
            None,
            None,
        )
        .await
        .expect("both fixed phases complete");
    });
    let seen = seen.borrow();
    assert_eq!(seen.len(), 2, "one placement per fixed phase");
    assert_eq!(seen[0], [0.0, 2_000_000.0], "auto_offset=true");
    assert_eq!(seen[1], [5_000_000.0, 7_000_000.0], "auto_offset=false");
}

/// One recorded schedule per phase. `weka_trace`/`tracelab` keep the base,
/// oracle-keyed run-level behaviour (`_ignore_trace_delays_effective`): every
/// profiling phase of a run that authors a profiling fixed schedule replays its
/// trace-origin floors, and a warmup — fixed schedule included — never does. A
/// timestamped `dag_jsonl` replays phase-origin floors inside its own
/// profiling fixed-schedule phase alone.
#[test]
fn recorded_schedule_is_computed_once_per_phase_and_format() {
    let fixed = |name: &str, kind: &str| {
        serde_json::from_value::<PhaseSpec>(serde_json::json!({
            "type": "fixed_schedule", "name": name, "kind": kind,
            "exclude_from_results": kind == "warmup", "auto_offset": true,
        }))
        .unwrap()
    };
    let warmup_fixed = fixed("warmup", "warmup");
    let profiling_fixed = fixed("profiling", "profiling");
    let ordinary = named_concurrency_phase("ordinary");
    let warmup_ordinary = serde_json::from_value::<PhaseSpec>(serde_json::json!({
        "type": "concurrency", "name": "warmup", "kind": "warmup",
        "exclude_from_results": true, "concurrency": 1,
    }))
    .unwrap();
    assert!(warmup_ordinary.common().is_warmup());

    for format in ["weka_trace", "tracelab"] {
        let run = [
            warmup_fixed.clone(),
            ordinary.clone(),
            profiling_fixed.clone(),
        ];
        let schedules = run
            .iter()
            .map(|phase| phase_recorded_schedule(format, &run, phase))
            .collect::<Vec<_>>();
        assert_eq!(
            schedules,
            [
                RecordedSchedule::Off,
                RecordedSchedule::TraceOrigin,
                RecordedSchedule::TraceOrigin,
            ],
            "{format}: a warmup fixed schedule keeps its base edge timing"
        );
        // A run whose only fixed schedule is a warmup replays nothing.
        let run = [warmup_fixed.clone(), ordinary.clone()];
        assert!(
            run.iter()
                .all(|phase| phase_recorded_schedule(format, &run, phase) == RecordedSchedule::Off),
            "{format}"
        );
    }

    let run = [
        warmup_ordinary.clone(),
        ordinary.clone(),
        profiling_fixed.clone(),
    ];
    assert_eq!(
        run.iter()
            .map(|phase| phase_recorded_schedule("dag_jsonl", &run, phase))
            .collect::<Vec<_>>(),
        [
            RecordedSchedule::Off,
            RecordedSchedule::Off,
            RecordedSchedule::PhaseOrigin,
        ]
    );
    for format in ["agent_recording", "conditional_graph"] {
        assert_eq!(
            phase_recorded_schedule(
                format,
                std::slice::from_ref(&profiling_fixed),
                &profiling_fixed
            ),
            RecordedSchedule::Off,
            "{format}"
        );
    }
}

/// The shared admission gate runs the dag_jsonl timing check, including the
/// recorded-offset range conversion, at each profiling fixed schedule's own
/// `auto_offset`, so both seams refuse an unreplayable corpus before any
/// placement is built.
#[tokio::test]
async fn admission_refuses_an_unreplayable_dag_corpus_before_placement() {
    use crate::dataset::graph_input_config::GraphInputConfig;
    use crate::dataset::{DatasetSource, LoadConfig};
    use aiperf_core::tokenizers::TiktokenTokenizer;

    let compile = |records: serde_json::Value| async move {
        crate::graph::input::compile_dag_jsonl_input(
            GraphInputConfig {
                load: LoadConfig::new(DatasetSource::Inline(records)),
                root_limit: None,
            },
            &TiktokenTokenizer::builtin(),
        )
        .await
        .expect("compile the corpus")
    };
    let fixed = |auto_offset: bool| {
        serde_json::from_value::<PhaseSpec>(serde_json::json!({
            "type": "fixed_schedule", "name": "profiling", "exclude_from_results": false,
            "auto_offset": auto_offset,
        }))
        .unwrap()
    };
    let untimed = compile(serde_json::json!([
        {"session_id": "u", "turns": [{"messages": [{"role": "user", "content": "u0"}]}]}
    ]))
    .await;
    assert!(
        admit_graph_fixed_schedule(&untimed, &[fixed(true)])
            .unwrap_err()
            .to_string()
            .starts_with("First turn of u missing a finite timestamp_ms; ")
    );
    admit_graph_fixed_schedule(&untimed, &[named_concurrency_phase("ordinary")])
        .expect("an untimed corpus is fine without a fixed schedule");

    let far = compile(serde_json::json!([
        {"session_id": "far", "turns": [
            {"messages": [{"role": "user", "content": "f0"}], "timestamp": 10_000_000_000_000_u64}
        ]}
    ]))
    .await;
    admit_graph_fixed_schedule(&far, &[fixed(true)]).expect("auto_offset rebases to zero");
    assert_eq!(
        admit_graph_fixed_schedule(&far, &[fixed(false)])
            .unwrap_err()
            .to_string(),
        "Turn 0 of far has timestamp 10000000000000ms that the graph clock cannot place: the \
         value is outside the graph clock's signed 64-bit nanosecond range"
    );
}

#[test]
fn fixed_schedule_warmup_does_not_create_an_ordinary_full_pass_handoff() {
    let fixed = serde_json::from_value::<PhaseSpec>(serde_json::json!({
        "type": "fixed_schedule", "name": "warmup", "kind": "warmup",
        "exclude_from_results": true, "requests": 1, "auto_offset": true,
    }))
    .unwrap();
    let mut profiling = named_concurrency_phase("profiling");
    profiling.common_mut().sessions = Some(PhaseSessions::All);
    assert!(
        ordinary_full_pass_warmup_indices(&[fixed, profiling.clone()], false).is_empty(),
        "fixed schedules do not consume the shared graph sampler"
    );

    let mut ordinary = named_concurrency_phase("warmup");
    ordinary.common_mut().sessions = Some(PhaseSessions::Count(1));
    assert_eq!(
        ordinary_full_pass_warmup_indices(&[ordinary, profiling], false),
        HashSet::from([0])
    );
}

/// Supplies the run's AgentPerf v2 loop plan, as a loop run's backend does.
struct LoopBackendFactory(Arc<crate::graph::loop_plan::GraphLoopPlan>);

impl GraphPhaseBackendFactory for LoopBackendFactory {
    fn prepare_backend(
        &self,
        config: GraphPhaseBackendConfig,
    ) -> Result<PreparedGraphPhaseBackend> {
        NoopGraphPhaseBackendFactory.prepare_backend(config)
    }

    fn loop_plan(&self) -> Option<Arc<crate::graph::loop_plan::GraphLoopPlan>> {
        Some(self.0.clone())
    }
}

/// A primed loop's WARMUP and PROFILING phases are both prepared before
/// WARMUP runs (production order), so preparing PROFILING must not demand a
/// drained WARMUP. At run time WARMUP primes every lane, and PROFILING then
/// replays each lane under its primer's identity.
#[tokio::test]
async fn a_primed_loop_prepares_both_phases_before_warmup_runs() {
    use serde_json::json;
    use std::collections::BTreeSet;
    let turn = |text: &str, timestamp: u64| json!({"messages":[{"role":"user","content":text}],"timestamp":timestamp,"max_tokens":4});
    // Two lanes on a 45 s loop with a 7 s burn-in: lane 0 enters `b` at 38 s
    // and lane 1 enters `a` at 15.5 s, both mid-chain, so both lanes prime.
    let rows = json!([
        {"session_id":"a","turns":[turn("a0", 0), turn("a1", 10_000), turn("a2", 20_000)]},
        {"session_id":"b","turns":[turn("b0", 30_000), turn("b1", 40_000), turn("b2", 45_000)]},
    ]);
    let input = crate::graph::input::compile_dag_jsonl_input(
        crate::dataset::graph_input_config::GraphInputConfig {
            load: crate::dataset::LoadConfig::new(crate::dataset::DatasetSource::Inline(rows)),
            root_limit: None,
        },
        &aiperf_core::tokenizers::TiktokenTokenizer::builtin(),
    )
    .await
    .expect("compile the loop fixture");
    let rules = crate::agentx::scenario::LoopRules::new(7.0, 10.0, vec![1.0], 30.0).unwrap();
    let plan = Arc::new(
        crate::graph::loop_plan::GraphLoopPlan::build(&input.programs, &rules, 2, false)
            .expect("loop plan"),
    );
    assert_eq!(plan.primer_requests(), 2, "both lanes prime");
    let phases: Vec<PhaseSpec> = vec![
        serde_json::from_value(json!({
            "type": "concurrency", "name": "warmup", "kind": "warmup",
            "exclude_from_results": true, "concurrency": 2, "requests": 2,
        }))
        .unwrap(),
        serde_json::from_value(json!({
            "type": "concurrency", "name": "profiling",
            "exclude_from_results": false, "concurrency": 2,
        }))
        .unwrap(),
    ];
    let factory = LoopBackendFactory(plan);
    let mut local_loop_replay = None;
    let prepared: Vec<_> = phases
        .iter()
        .enumerate()
        .map(|(phase_index, phase)| {
            prepare_graph_phase(
                phase_index,
                (phase_index == 1).then_some(0),
                phase,
                phase_recorded_schedule(&input.metadata.format, std::slice::from_ref(phase), phase),
                "benchmark",
                Path::new("."),
                &input,
                Rc::new(aiperf_core::clock::SimClock::new()),
                None,
                RngRoot::new(Some(7)),
                TStarWindow::default(),
                GraphTraceInstanceSequence::default().in_phase(phase_index),
                GraphReportSessionSequence::new(None),
                Some(Rc::new(SlotPool::new(2))),
                &factory,
                OnFailure::Abort,
                None,
                None,
                true,
                None,
                &mut local_loop_replay,
            )
            .unwrap_or_else(|error| panic!("prepare loop phase {phase_index}: {error:#}"))
        })
        .collect();
    let driver = |index: usize| match prepared[index].loop_replay.as_ref() {
        Some(LoopDriver::Local(driver)) => driver.clone(),
        _ => panic!("loop phase {index} has no local lane driver"),
    };
    let (warmup, profiling) = (driver(0), driver(1));

    let primers = [
        warmup.next_trace().await.unwrap().expect("first primer"),
        warmup.next_trace().await.unwrap().expect("second primer"),
    ];
    for primer in &primers {
        warmup.on_trace_complete(&primer.profiling.trace.id);
    }
    assert!(
        warmup.next_trace().await.unwrap().is_none(),
        "WARMUP drained"
    );
    let primer_ids: BTreeSet<String> = primers
        .iter()
        .map(|primer| primer.profiling.trace.id.clone())
        .collect();
    let continued: BTreeSet<String> = [
        profiling.next_trace().await.unwrap().expect("lane replay"),
        profiling.next_trace().await.unwrap().expect("lane replay"),
    ]
    .into_iter()
    .map(|replay| {
        replay
            .request_identity
            .expect("a primed lane continues its primer")
    })
    .collect();
    assert_eq!(continued, primer_ids);
}

#[test]
fn agentperf_loop_guard_ignores_recycle_seed_and_sampling() {
    assert!(!has_authored_t_star_sampling(&TStarWindow {
        run_random_seed: 7,
        sampling_strategy: GraphSamplingStrategy::Shuffle,
        ..TStarWindow::default()
    }));
    assert!(has_authored_t_star_sampling(&TStarWindow {
        start_min_ratio: 0.25,
        ..TStarWindow::default()
    }));
    assert!(has_authored_t_star_sampling(&TStarWindow {
        random_seed: 1,
        ..TStarWindow::default()
    }));
}

#[test]
fn graph_full_pass_refuses_random_replacement_draws() {
    for raw in ["random", "Random"] {
        let mut phase = concurrency_phase(1, Some(1));
        phase.common_mut().sessions = Some(PhaseSessions::All);
        let input = wrap_policy_input(2);
        let error = prepare_graph_phase(
            0,
            Some(0),
            &phase,
            phase_recorded_schedule(&input.metadata.format, std::slice::from_ref(&phase), &phase),
            "benchmark",
            Path::new("."),
            &input,
            Rc::new(aiperf_core::clock::SimClock::new()),
            None,
            RngRoot::new(Some(7)),
            TStarWindow {
                sampling_strategy: GraphSamplingStrategy::parse(Some(raw)).unwrap(),
                ..TStarWindow::default()
            },
            GraphTraceInstanceSequence::default(),
            GraphReportSessionSequence::new(None),
            Some(Rc::new(SlotPool::new(1))),
            &NoopGraphPhaseBackendFactory,
            OnFailure::Abort,
            None,
            None,
            false,
            None,
            &mut None,
        )
        .map_or_else(
            |error| error,
            |_| panic!("random replacement cannot establish a full pass"),
        );
        assert!(
            error.to_string().contains("sequential or shuffle"),
            "{error:#}"
        );
    }
}

#[test]
fn controller_full_pass_resume_uses_filtered_plans_without_a_local_budget() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(controller_full_pass_resume_uses_filtered_plans_without_a_local_budget)
        ),
        &[],
    ) {
        return;
    }
    controller_full_pass_resume_uses_filtered_plans_without_a_local_budget_inner();
}

fn controller_full_pass_resume_uses_filtered_plans_without_a_local_budget_inner() {
    let mut phase = concurrency_phase(1, Some(1));
    phase.common_mut().sessions = Some(PhaseSessions::All);
    aiperf_core::model::distributed::install_controller_phase_draw_bases(BTreeMap::from([(
        phase.common().name.clone(),
        0,
    )]));
    let mut input = wrap_policy_input(2);
    input.programs = (0..2)
        .map(|index| GraphTraceProgram::static_graph(pressure_one_node_plan(&index.to_string())))
        .collect();
    input.metadata.node_count = 2;
    let lane = crate::graph::credit_work::ControllerGraphLane::new(Rc::new(UnusedCreditLane));
    let mut prepared = prepare_graph_phase(
        0,
        Some(0),
        &phase,
        phase_recorded_schedule(&input.metadata.format, std::slice::from_ref(&phase), &phase),
        "benchmark",
        Path::new("."),
        &input,
        Rc::new(aiperf_core::clock::SimClock::new()),
        None,
        RngRoot::new(Some(7)),
        TStarWindow::default(),
        GraphTraceInstanceSequence::default(),
        GraphReportSessionSequence::new(None),
        Some(Rc::new(SlotPool::new(1))),
        &NoopGraphPhaseBackendFactory,
        OnFailure::Abort,
        None,
        Some(&lane),
        true,
        None,
        &mut None,
    )
    .expect("controller-owned full-pass preparation succeeds");
    let mut resume = prepared.resume.take().expect("warmup resume inputs");
    resume.filtered_plans = Some(Rc::new(vec![resume.original_plans[0].clone()]));
    resume.session_limit = Some(1);
    let pressure_handoff = GraphWarmupHandoff {
        lanes: BTreeMap::new(),
        corpus_cursor: 1,
        pressure_lane_count: 1,
    };
    let error =
        match rebuild_resume_workload(&resume, prepared.placement.clone(), &pressure_handoff) {
            Err(error) => error,
            Ok(_) => panic!("pressure resume must fail closed for a centralized full pass"),
        };
    assert!(error.to_string().contains("cache-pressure"), "{error:#}");
    let handoff = GraphWarmupHandoff {
        lanes: BTreeMap::new(),
        corpus_cursor: 1,
        pressure_lane_count: 0,
    };
    rebuild_resume_workload(&resume, prepared.placement.clone(), &handoff)
        .expect("controller admission uses filtered plans and the global credit budget");
}

#[test]
fn full_pass_root_count_excludes_empty_effective_snapshots() {
    let mut phase = concurrency_phase(1, Some(1));
    phase.common_mut().sessions = Some(PhaseSessions::All);
    let mut input = wrap_policy_input(2);
    input.programs = (0..2)
        .map(|index| GraphTraceProgram::static_graph(pressure_one_node_plan(&index.to_string())))
        .collect();
    input.metadata.node_count = 2;
    input.programs[0].profiling.graph.nodes = Arc::new(BTreeMap::new());
    assert_eq!(
        full_pass_sampleable_root_count(&input, &phase, TStarWindow::default()).unwrap(),
        1
    );
}

/// A credit lane that is never driven.
///
/// The refusal under test fires during preparation, before the phase can
/// receive a command or report an event, so both work methods are
/// unreachable. `worker_slots` stays answerable: it is a plain accessor the
/// lane may be asked for while the phase is being bound.
struct UnusedCreditLane;

#[async_trait::async_trait(?Send)]
impl crate::scheduling::credit_work::CreditWorkSource for UnusedCreditLane {
    async fn recv(
        &self,
    ) -> anyhow::Result<Option<crate::scheduling::credit_work::ControllerWorkCommand>> {
        panic!("a source_paced phase refuses the controller lane before receiving work")
    }

    async fn report(
        &self,
        _event: crate::scheduling::credit_work::WorkerCreditEvent,
    ) -> anyhow::Result<()> {
        panic!("a source_paced phase refuses the controller lane before reporting")
    }

    fn worker_slots(&self) -> u32 {
        1
    }
}

/// A `source_paced` phase paces from the source's own seeded plan, which each
/// worker group drives locally. A controller-owned phase forces an immediate
/// arrival, which would override that pace, so the graph runtime refuses the
/// combination outright rather than silently re-pacing the run.
///
/// The refusal is what makes the source-paced exemption from the controller
/// lane enforceable, so it is asserted here rather than left to the admission
/// layer that keeps such a run from being planned in the first place.
#[test]
fn prepare_graph_phase_refuses_a_source_paced_phase_on_the_controller_lane() {
    let input = GraphInputBundle {
        programs: vec![GraphTraceProgram::static_graph(GraphTracePlan {
            graph: GraphRecord::default(),
            trace: TraceRecord {
                id: "source-paced-root".into(),
                graph_ref: None,
                initial_state: Default::default(),
            },
            arrival_offset_ns: None,
        })],
        segments: Arc::new(
            LayeredSegmentBuilder::new()
                .freeze()
                .expect("test store freezes"),
        ),
        metadata: aiperf_core::model::graph::input::GraphInputMetadata {
            format: "generated_agent".into(),
            root_count: 1,
            node_count: 0,
            warning_facts: Vec::new(),
        },
        concurrent_windows: None,
    };
    let phase: PhaseSpec = serde_json::from_value(serde_json::json!({
        "type": "source_paced",
        "name": "profiling",
        "exclude_from_results": false,
    }))
    .expect("a source_paced phase decodes");
    let lane = crate::graph::credit_work::ControllerGraphLane::new(Rc::new(UnusedCreditLane));

    let error = prepare_graph_phase(
        0,
        Some(0),
        &phase,
        phase_recorded_schedule(&input.metadata.format, std::slice::from_ref(&phase), &phase),
        "benchmark",
        Path::new("."),
        &input,
        Rc::new(aiperf_core::clock::SimClock::new()),
        None,
        RngRoot::new(Some(7)),
        TStarWindow::default(),
        GraphTraceInstanceSequence::default(),
        GraphReportSessionSequence::new(None),
        Some(Rc::new(SlotPool::new(1))),
        &NoopGraphPhaseBackendFactory,
        OnFailure::Abort,
        None,
        Some(&lane),
        false,
        None,
        &mut None,
    )
    // `PreparedGraphPhase` carries no `Debug`, so the success value cannot be
    // printed by `expect_err`; discard it and keep the message on the error.
    .err()
    .expect("a source_paced phase must not run on the controller credit lane");

    assert!(
        format!("{error:#}").contains("cannot run on the controller credit lane"),
        "unexpected error: {error:#}"
    );
}

/// A lazily planned phase has no lowered roots: its source admits from the
/// plan as it goes. A per-dispatch request budget cannot be honoured there —
/// the coordinator counts a whole tree as sent when it is admitted, while the
/// dispatch layer still enforces the budget — so accepting one would deliver
/// fewer requests than authored while reporting success. Preparation refuses
/// it instead.
///
/// The refusal fires before the source is built, so `build` is unreachable.
struct UnbuiltLazySourceFactory;

impl crate::input::graph_input::LazyGraphTraceSourceFactory for UnbuiltLazySourceFactory {
    fn build(
        &self,
        _is_warmup: bool,
        _clock: Rc<dyn aiperf_core::clock::Clock>,
        _board: crate::graph::stream_source::StreamAnchorBoard,
        _instances: GraphTraceInstanceSequence,
        _session_limit: Option<u64>,
        _request_limit: Option<u64>,
    ) -> Result<Rc<dyn crate::graph::workload::GraphTraceSource>> {
        panic!("the request-budget refusal fires before the source is built")
    }
}

/// A backend that carries a lazily planned source, which is what makes the
/// phase take the lazy branch at all.
struct LazyGraphPhaseBackendFactory;

impl GraphPhaseBackendFactory for LazyGraphPhaseBackendFactory {
    fn prepare_backend(
        &self,
        config: GraphPhaseBackendConfig,
    ) -> Result<PreparedGraphPhaseBackend> {
        NoopGraphPhaseBackendFactory.prepare_backend(config)
    }

    fn lazy_trace_source(
        &self,
    ) -> Option<Rc<dyn crate::input::graph_input::LazyGraphTraceSourceFactory>> {
        Some(Rc::new(UnbuiltLazySourceFactory))
    }
}

#[test]
fn prepare_graph_phase_refuses_a_request_budget_on_a_lazily_planned_phase() {
    use crate::graph::policy::{DagChildTruncationLedger, GraphRequestBudget};

    let input = GraphInputBundle {
        programs: Vec::new(),
        segments: Arc::new(
            LayeredSegmentBuilder::new()
                .freeze()
                .expect("test store freezes"),
        ),
        metadata: aiperf_core::model::graph::input::GraphInputMetadata {
            format: "generated_agent".into(),
            root_count: 0,
            node_count: 0,
            warning_facts: Vec::new(),
        },
        concurrent_windows: None,
    };
    let phase: PhaseSpec = serde_json::from_value(serde_json::json!({
        "type": "source_paced",
        "name": "profiling",
        "exclude_from_results": false,
        "requests": 5,
    }))
    .expect("a source_paced phase decodes");
    // Laziness comes from the backend carrying a lazy source, not from any
    // field on the phase, so the fixture authors none.
    let stop = crate::timing::StopConfig::default();
    let dag_child_stop = crate::graph::policy::DagChildStopConfig {
        checker: Arc::new(crate::timing::StopChecker::new(&stop)),
        run_state: crate::timing::RunState::default().into_shared(),
        truncations: DagChildTruncationLedger::default(),
        request_budget: Some(GraphRequestBudget::new(5)),
    };

    let error = prepare_graph_phase(
        0,
        Some(0),
        &phase,
        phase_recorded_schedule(&input.metadata.format, std::slice::from_ref(&phase), &phase),
        "benchmark",
        Path::new("."),
        &input,
        Rc::new(aiperf_core::clock::SimClock::new()),
        None,
        RngRoot::new(Some(7)),
        TStarWindow::default(),
        GraphTraceInstanceSequence::default(),
        GraphReportSessionSequence::new(None),
        Some(Rc::new(SlotPool::new(1))),
        &LazyGraphPhaseBackendFactory,
        OnFailure::Abort,
        Some(dag_child_stop),
        None,
        false,
        None,
        &mut None,
    )
    .err()
    .expect("a lazily planned phase must refuse a per-dispatch request budget");

    let text = format!("{error:#}");
    assert!(
        text.contains("cannot be bounded by a request count"),
        "{text}"
    );
    assert!(text.contains("--num-sessions"), "{text}");
}

fn named_concurrency_phase(name: &str) -> PhaseSpec {
    serde_json::from_value(serde_json::json!({
        "type": "concurrency",
        "name": name,
        "exclude_from_results": false,
        "concurrency": 1,
    }))
    .unwrap()
}

fn tstar_chain_plan() -> Vec<GraphTracePlan> {
    use serde_json::json;
    use std::collections::BTreeMap;
    use {
        aiperf_core::model::graph::model::ChannelRequirement,
        aiperf_core::model::graph::model::LlmNode, aiperf_core::model::graph::model::StaticEdge,
    };

    let node = |id: &str, arrival: u64, inputs: &[&str]| {
        let mut metadata = BTreeMap::new();
        metadata.insert("arrival_offset_us".to_owned(), json!(arrival));
        metadata.insert("conversation_id".to_owned(), json!("n"));
        ExecutableGraphNode::Llm(LlmNode {
            output: format!("{id}_out"),
            streaming: true,
            inputs: inputs
                .iter()
                .map(|c| ChannelRequirement {
                    channel: (*c).to_owned(),
                    count: Default::default(),
                })
                .collect(),
            min_start_delay_us: None,
            max_tokens: None,
            program: Default::default(),
            request: None,
            recorded_assistant_response: None,
            current_turn_messages: None,
            metadata,
        })
    };
    let edge = |source: &str, target: &str| StaticEdge {
        source: source.to_owned(),
        target: target.to_owned(),
        delay_after_predecessor_us: None,
        min_start_delay_us: None,
        delay_after_predecessor_start_us: None,
        delay_after_predecessor_first_token_us: None,
    };
    let mut nodes = BTreeMap::new();
    nodes.insert("n_0".to_owned(), node("n_0", 0, &[]));
    nodes.insert("n_1".to_owned(), node("n_1", 1_000_000, &["n_0_out"]));
    nodes.insert("n_2".to_owned(), node("n_2", 2_000_000, &["n_1_out"]));
    let graph = GraphRecord {
        nodes: nodes.into(),
        edges: vec![
            edge("START", "n_0"),
            edge("n_0", "n_1"),
            edge("n_1", "n_2"),
            edge("n_2", "END"),
        ],
        ..Default::default()
    };
    vec![GraphTracePlan {
        graph,
        trace: TraceRecord {
            id: "t".to_owned(),
            graph_ref: None,
            initial_state: Default::default(),
        },
        arrival_offset_ns: None,
    }]
}

fn node_ids(plans: &[GraphTracePlan]) -> Vec<String> {
    plans[0].graph.nodes.keys().cloned().collect()
}

fn plan_node_ids(plan: &GraphTracePlan) -> Vec<String> {
    plan.graph.nodes.keys().cloned().collect()
}

#[test]
fn semantic_named_warmup_preserves_graph_handoff_prime_split_and_resume() {
    let window = TStarWindow {
        start_min_ratio: 0.5,
        start_max_ratio: 0.5,
        random_seed: 0,
        ..Default::default()
    };
    for name in ["warmup", "named-primer"] {
        let warmup: PhaseSpec = serde_json::from_value(serde_json::json!({
            "type": "concurrency",
            "name": name,
            "kind": "warmup",
            "exclude_from_results": true,
            "concurrency": 1,
        }))
        .unwrap();
        assert!(is_unbound_warmup(warmup.common()), "{name}");
        assert!(is_lane_prime_warmup(warmup.common(), window), "{name}");
        let profiling: PhaseSpec = serde_json::from_value(serde_json::json!({
            "type": "concurrency",
            "name": "profiling",
            "kind": "profiling",
            "exclude_from_results": false,
            "concurrency": 1,
            "seamless": true,
        }))
        .unwrap();
        validate_graph_phases(&[warmup.clone(), profiling])
            .expect("incoming seamless and drained warmup transitions are accepted");
        let split = apply_tstar_split(&tstar_chain_plan(), &warmup, window);
        assert_eq!(node_ids(&split), vec!["n_0".to_owned()], "{name}");
        let input = GraphInputBundle {
            programs: tstar_chain_plan()
                .into_iter()
                .map(GraphTraceProgram::static_graph)
                .collect(),
            segments: Arc::new(
                LayeredSegmentBuilder::new()
                    .freeze()
                    .expect("test store freezes"),
            ),
            metadata: aiperf_core::model::graph::input::GraphInputMetadata {
                format: "dag_jsonl".into(),
                root_count: 1,
                node_count: 3,
                warning_facts: Vec::new(),
            },
            concurrent_windows: None,
        };
        let prepared = prepare_graph_phase(
            0,
            None,
            &warmup,
            phase_recorded_schedule(
                &input.metadata.format,
                std::slice::from_ref(&warmup),
                &warmup,
            ),
            "benchmark",
            Path::new("."),
            &input,
            Rc::new(aiperf_core::clock::SimClock::new()),
            None,
            RngRoot::new(Some(7)),
            window,
            GraphTraceInstanceSequence::default(),
            GraphReportSessionSequence::new(None),
            Some(Rc::new(SlotPool::new(1))),
            &NoopGraphPhaseBackendFactory,
            OnFailure::Continue,
            None,
            None,
            true,
            None,
            &mut None,
        )
        .unwrap();
        assert!(prepared.is_warmup, "{name}");
        assert_eq!(
            graph_drain_requirement(&prepared, &HashSet::new()),
            DrainRequirement::PayloadAndBarrier(RequiredGraphHandoff::LaneFrontier)
        );
        assert!(
            prepared.resume.is_none(),
            "{name} must not consume a profiling frontier"
        );
        assert!(
            prepared.pressure.unwrap().prime_once,
            "{name} must prime warmup lanes"
        );
    }
}

#[test]
fn semantic_named_pressure_warmup_preserves_bound_and_handoff_barrier() {
    let pressure: PhaseSpec = serde_json::from_value(serde_json::json!({
        "type": "concurrency", "name": "named-pressure", "kind": "warmup",
        "exclude_from_results": true, "concurrency": 1,
        "agentic_cache_warmup_duration": 12.5,
    }))
    .unwrap();
    for seamless in [false, true] {
        let profiling: PhaseSpec = serde_json::from_value(serde_json::json!({
            "type": "concurrency", "name": "profiling", "kind": "profiling",
            "exclude_from_results": false, "concurrency": 1, "seamless": seamless,
        }))
        .unwrap();
        let phases = vec![pressure.clone(), profiling];
        assert!(
            validate_graph_phases(&phases).is_ok(),
            "incoming seamless={seamless} must not reject a fully drained warmup"
        );
        let mut configs = phases
            .iter()
            .enumerate()
            .map(|(index, phase)| phase_config(phase, phase_seamless_to_next(&phases, index)))
            .collect::<Result<Vec<_>>>()
            .unwrap();
        let before = configs[0].grace_period;
        bound_unbound_warmup_phases(&phases, &mut configs).unwrap();
        assert_eq!(configs[0].stop.expected_duration_ns, None);
        assert_eq!(configs[0].grace_period, before);
    }
    let plans = tstar_chain_plan();
    let prepared = build_pressure_recycle(
        &plans,
        &plans,
        &[0],
        &pressure,
        pressure.common(),
        TStarWindow::default(),
        GraphTraceInstanceSequence::default(),
    )
    .unwrap()
    .unwrap();
    assert_eq!(prepared.duration_ns, 12_500_000_000);
    assert!(!prepared.prime_once);
}

#[test]
fn extended_pressure_warmup_keeps_filtered_plans_aligned_with_originals() {
    let originals = [
        pressure_one_node_plan("a"),
        multi_chain_plans(&["b"]).remove(0),
    ];
    let input = GraphInputBundle {
        programs: originals
            .iter()
            .cloned()
            .map(GraphTraceProgram::static_graph)
            .collect(),
        segments: Arc::new(
            LayeredSegmentBuilder::new()
                .freeze()
                .expect("test store freezes"),
        ),
        metadata: aiperf_core::model::graph::input::GraphInputMetadata {
            format: "dag_jsonl".into(),
            root_count: 2,
            node_count: 4,
            warning_facts: Vec::new(),
        },
        concurrent_windows: None,
    };
    let phase = warmup_pressure_phase(1, Some(2.0));
    let window = TStarWindow {
        start_min_ratio: 0.5,
        start_max_ratio: 0.5,
        random_seed: 0,
        ..TStarWindow::default()
    };
    let expected_t_star_us = sample_plan_tstar(&originals[1], window);
    let expected_duration_us = plan_trace_duration_us(&originals[1]);

    // A's zero-duration snapshot is empty and is removed. B survives at a
    // nonzero t*, so its template must retain B's original graph and timing.
    let prepared = prepare_graph_phase(
        0,
        None,
        &phase,
        phase_recorded_schedule(&input.metadata.format, std::slice::from_ref(&phase), &phase),
        "benchmark",
        Path::new("."),
        &input,
        Rc::new(aiperf_core::clock::SimClock::new()),
        None,
        RngRoot::new(Some(7)),
        window,
        GraphTraceInstanceSequence::default(),
        GraphReportSessionSequence::new(None),
        Some(Rc::new(SlotPool::new(1))),
        &NoopGraphPhaseBackendFactory,
        OnFailure::Continue,
        None,
        None,
        true,
        None,
        &mut None,
    )
    .unwrap();
    let pressure = prepared.pressure.expect("extended pressure warmup");
    assert_eq!(pressure.templates.len(), 1);
    let template = &pressure.templates[0];
    assert_eq!(template.template_id, "b");
    assert_eq!(template.plan.trace.id, "b");
    assert!(!template.plan.graph.nodes.is_empty());
    assert_eq!(template.original_plan.trace.id, "b");
    assert!(Arc::ptr_eq(
        &template.original_plan.graph.nodes,
        &originals[1].graph.nodes
    ));
    assert_eq!(template.t_star_us, expected_t_star_us);
    assert_eq!(template.duration_us, expected_duration_us);
}

#[test]
fn semantic_profiling_named_warmup_keeps_frontier_and_does_not_prime() {
    let phase: PhaseSpec = serde_json::from_value(serde_json::json!({
        "type": "concurrency", "name": "warmup", "kind": "profiling",
        "exclude_from_results": false, "concurrency": 1,
    }))
    .unwrap();
    let next: PhaseSpec = serde_json::from_value(serde_json::json!({
        "type": "concurrency", "name": "next", "kind": "profiling",
        "exclude_from_results": false, "concurrency": 1, "seamless": true,
    }))
    .unwrap();
    validate_graph_phases(&[phase.clone(), next]).unwrap();
    let window = TStarWindow {
        start_min_ratio: 0.5,
        start_max_ratio: 0.5,
        random_seed: 0,
        ..Default::default()
    };
    assert!(!is_unbound_warmup(phase.common()));
    assert!(!is_lane_prime_warmup(phase.common(), window));
    assert_eq!(
        node_ids(&apply_tstar_split(&tstar_chain_plan(), &phase, window)),
        vec!["n_1".to_owned(), "n_2".to_owned()]
    );
    let input = GraphInputBundle {
        programs: tstar_chain_plan()
            .into_iter()
            .map(GraphTraceProgram::static_graph)
            .collect(),
        segments: Arc::new(
            LayeredSegmentBuilder::new()
                .freeze()
                .expect("test store freezes"),
        ),
        metadata: aiperf_core::model::graph::input::GraphInputMetadata {
            format: "dag_jsonl".into(),
            root_count: 1,
            node_count: 3,
            warning_facts: Vec::new(),
        },
        concurrent_windows: None,
    };
    let prepared = prepare_graph_phase(
        0,
        Some(0),
        &phase,
        phase_recorded_schedule(&input.metadata.format, std::slice::from_ref(&phase), &phase),
        "benchmark",
        Path::new("."),
        &input,
        Rc::new(aiperf_core::clock::SimClock::new()),
        None,
        RngRoot::new(Some(7)),
        window,
        GraphTraceInstanceSequence::default(),
        GraphReportSessionSequence::new(None),
        Some(Rc::new(SlotPool::new(1))),
        &NoopGraphPhaseBackendFactory,
        OnFailure::Continue,
        None,
        None,
        true,
        None,
        &mut None,
    )
    .unwrap();
    assert!(!prepared.is_warmup);
    assert!(prepared.resume.is_some());
    assert!(prepared.pressure.is_none());
}

#[test]
fn profiling_without_a_warmup_phase_does_not_retain_the_original_plans() {
    // A warmup handoff is the only reader of a profiling phase's retained
    // pre-t* plans, and it can only come from a warmup phase in the same run.
    // With none authored, preparation must not hold a second full copy of the
    // corpus: the split consumes the only copy and the phase keeps no resume.
    let phase: PhaseSpec = serde_json::from_value(serde_json::json!({
        "type": "concurrency", "name": "profiling", "kind": "profiling",
        "exclude_from_results": false, "concurrency": 1,
    }))
    .unwrap();
    let window = TStarWindow {
        start_min_ratio: 0.5,
        start_max_ratio: 0.5,
        random_seed: 0,
        ..Default::default()
    };
    let input = GraphInputBundle {
        programs: tstar_chain_plan()
            .into_iter()
            .map(GraphTraceProgram::static_graph)
            .collect(),
        segments: Arc::new(
            LayeredSegmentBuilder::new()
                .freeze()
                .expect("test store freezes"),
        ),
        metadata: aiperf_core::model::graph::input::GraphInputMetadata {
            format: "dag_jsonl".into(),
            root_count: 1,
            node_count: 3,
            warning_facts: Vec::new(),
        },
        concurrent_windows: None,
    };
    let prepared = prepare_graph_phase(
        0,
        Some(0),
        &phase,
        phase_recorded_schedule(&input.metadata.format, std::slice::from_ref(&phase), &phase),
        "benchmark",
        Path::new("."),
        &input,
        Rc::new(aiperf_core::clock::SimClock::new()),
        None,
        RngRoot::new(Some(7)),
        window,
        GraphTraceInstanceSequence::default(),
        GraphReportSessionSequence::new(None),
        Some(Rc::new(SlotPool::new(1))),
        &NoopGraphPhaseBackendFactory,
        OnFailure::Continue,
        None,
        None,
        false,
        None,
        &mut None,
    )
    .unwrap();
    assert!(!prepared.is_warmup);
    assert!(prepared.resume.is_none());
    assert!(prepared.pressure.is_none());
}

#[test]
fn consuming_tstar_split_is_the_identity_for_the_default_window() {
    // The default window is the common case; its split must return the very
    // plans it was handed, so phase preparation never copies the corpus twice.
    let plans = tstar_chain_plan();
    let phase: PhaseSpec = serde_json::from_value(serde_json::json!({
        "type": "concurrency", "name": "profiling", "kind": "profiling",
        "exclude_from_results": false, "concurrency": 1,
    }))
    .unwrap();
    let split = apply_tstar_split_into(plans.clone(), &phase, TStarWindow::default());
    assert_eq!(split.len(), plans.len());
    for (split_plan, original) in split.iter().zip(&plans) {
        assert_eq!(split_plan.trace.id, original.trace.id);
        assert_eq!(plan_node_ids(split_plan), plan_node_ids(original));
    }
}

#[test]
fn tstar_split_profiling_keeps_only_post_tstar_frontier() {
    let window = TStarWindow {
        start_min_ratio: 0.5,
        start_max_ratio: 0.5,
        random_seed: 0,
        ..Default::default()
    };
    let split = apply_tstar_split(
        &tstar_chain_plan(),
        &named_concurrency_phase("profiling"),
        window,
    );
    assert_eq!(node_ids(&split), vec!["n_1".to_owned(), "n_2".to_owned()]);
}

#[test]
fn tstar_split_warmup_primes_boundary_turns() {
    let window = TStarWindow {
        start_min_ratio: 0.5,
        start_max_ratio: 0.5,
        random_seed: 0,
        ..Default::default()
    };
    let split = apply_tstar_split(
        &tstar_chain_plan(),
        &named_concurrency_phase("warmup"),
        window,
    );
    assert_eq!(node_ids(&split), vec!["n_0".to_owned()]);
    assert!(
        split[0].graph.nodes["n_0"]
            .as_llm()
            .unwrap()
            .inputs
            .is_empty()
    );
    assert_eq!(split[0].graph.edges.len(), 1);
    assert_eq!(split[0].graph.edges[0].source, "START");
    assert_eq!(split[0].graph.edges[0].target, "n_0");
}

#[test]
fn tstar_default_window_is_unchanged_full_replay() {
    let window = TStarWindow::default();
    let original = tstar_chain_plan();
    let profiling = apply_tstar_split(
        &tstar_chain_plan(),
        &named_concurrency_phase("profiling"),
        window,
    );
    assert_eq!(
        node_ids(&profiling),
        vec!["n_0".to_owned(), "n_1".to_owned(), "n_2".to_owned()]
    );
    assert_eq!(
        profiling[0].graph.edges.len(),
        original[0].graph.edges.len()
    );

    let warmup = apply_tstar_split(
        &tstar_chain_plan(),
        &named_concurrency_phase("warmup"),
        window,
    );
    assert_eq!(
        node_ids(&warmup),
        vec!["n_0".to_owned(), "n_1".to_owned(), "n_2".to_owned()]
    );
    assert_eq!(warmup[0].graph.edges.len(), original[0].graph.edges.len());
}

#[derive(Default)]
struct RecordingGraphPhaseProgressSink {
    sent: RefCell<Vec<PhaseSend>>,
    returned: RefCell<Vec<PhaseReturn>>,
    first_tokens: Cell<u64>,
    all_sent: Cell<bool>,
    branch_work: Cell<u64>,
    session_terminals: Cell<u64>,
}

impl GraphPhaseProgressSink for RecordingGraphPhaseProgressSink {
    fn record_graph_node_sent(&self, sent: PhaseSend) -> Result<(), String> {
        self.sent.borrow_mut().push(sent);
        Ok(())
    }

    fn record_session_terminal(&self, _cancelled: bool) {
        self.session_terminals
            .set(self.session_terminals.get().saturating_add(1));
    }

    fn begin_branch_work(&self) {
        self.branch_work
            .set(self.branch_work.get().saturating_add(1));
    }

    fn finish_branch_work(&self) -> Result<(), String> {
        self.branch_work
            .set(self.branch_work.get().saturating_sub(1));
        Ok(())
    }

    fn record_first_token(&self) {
        self.first_tokens
            .set(self.first_tokens.get().saturating_add(1));
    }

    fn record_returned(&self, returned: PhaseReturn) {
        self.returned.borrow_mut().push(returned);
    }

    fn mark_all_sent(&self) {
        self.all_sent.set(true);
    }
}

fn progress(
    sink: Rc<RecordingGraphPhaseProgressSink>,
    failures: Rc<GraphPhaseFailures>,
) -> (GraphPhaseProgress, Rc<RefCell<GraphWorkloadReport>>) {
    let outcome = Rc::new(RefCell::new(GraphWorkloadReport::default()));
    (
        GraphPhaseProgress::new(
            sink,
            failures,
            outcome.clone(),
            Rc::new(GraphMeasuredTraceCells::default()),
            Rc::new(GraphLaneLedger::default()),
            false,
            Rc::new(RefCell::new(Vec::new())),
            DagChildTruncationLedger::default(),
            Rc::new(RefCell::new(None)),
        ),
        outcome,
    )
}

/// Admit a trace and issue every node it planned — the shape a trace that
/// actually ran has under dispatch counting, where `expected_nodes` grows from
/// issues rather than from the plan.
fn admit_and_issue(progress: &GraphPhaseProgress, trace_id: &str, node_count: usize) {
    progress.admit(&TraceAdmissionInfo {
        trace_id: trace_id.into(),
        node_count,
        arrival_ns: 0,
    });
    for _ in 0..node_count {
        progress.issued(trace_id);
    }
}

fn warmup_progress(
    sink: Rc<RecordingGraphPhaseProgressSink>,
    failures: Rc<GraphPhaseFailures>,
) -> (GraphPhaseProgress, Rc<RefCell<Vec<String>>>) {
    let outcome = Rc::new(RefCell::new(GraphWorkloadReport::default()));
    let ledger = Rc::new(RefCell::new(Vec::new()));
    (
        GraphPhaseProgress::new(
            sink,
            failures,
            outcome,
            Rc::new(GraphMeasuredTraceCells::default()),
            Rc::new(GraphLaneLedger::default()),
            true,
            ledger.clone(),
            DagChildTruncationLedger::default(),
            Rc::new(RefCell::new(None)),
        ),
        ledger,
    )
}

impl GraphPhaseProgress {
    /// Older capacity fixtures now drive both explicit lifecycle inputs.
    /// Separation regressions call finished/record independently below.
    fn finish_fixture_record(&self, trace_id: &str, record: &CapturedRecord) -> bool {
        let mut operation = fixture_operation(record);
        if self.is_warmup {
            operation.phase = aiperf_core::model::metrics::Phase::Warmup;
        }
        self.finished(trace_id, &operation);
        self.record(trace_id, record)
    }
}

#[test]
fn graph_operation_returns_once_while_report_identity_survives_in_both_arrival_orders() {
    for report_first in [false, true] {
        let sink = Rc::new(RecordingGraphPhaseProgressSink::default());
        let failures = Rc::new(GraphPhaseFailures::default());
        let (progress, _) = progress(sink.clone(), failures.clone());
        let trace_id = "independent-report";
        admit_and_issue(&progress, trace_id, 1);
        let record = graph_phase_record(trace_id, false, false);
        let operation = fixture_operation(&record);
        if report_first {
            assert!(progress.record(trace_id, &record));
            assert!(
                sink.returned.borrow().is_empty(),
                "a report cannot return capacity"
            );
        }
        assert!(progress.finished(trace_id, &operation));
        assert_eq!(sink.returned.borrow().len(), 1);
        progress.complete(trace_id, 1, true, &Ok(TraceCompletion::Exhausted));
        assert!(
            progress.traces.borrow().contains_key(trace_id),
            "execution retains report identity"
        );
        if !report_first {
            assert!(progress.record(trace_id, &record));
        }
        assert_eq!(
            sink.returned.borrow().len(),
            1,
            "late reports cannot return twice"
        );
        progress.complete_reports(trace_id, 1, true);
        assert!(!progress.traces.borrow().contains_key(trace_id));
        assert!(failures.first().is_none());
    }
}

#[test]
fn unavailable_operation_scalars_keep_known_return_and_live_first_token_authority() {
    for report_first in [false, true] {
        for has_token in [false, true] {
            let sink = Rc::new(RecordingGraphPhaseProgressSink::default());
            let failures = Rc::new(GraphPhaseFailures::default());
            let (progress, _) = progress(sink.clone(), failures.clone());
            let trace_id = "unavailable-scalars";
            admit_and_issue(&progress, trace_id, 1);
            let mut record = graph_phase_record(trace_id, false, false);
            record.ingest.first_token_ns = has_token.then_some(5);
            if has_token {
                progress.first_token(trace_id, record.uuid);
            }
            let mut operation = fixture_operation(&record);
            operation.observations = None;
            assert_eq!(operation.observed_first_token(), None);
            if report_first {
                assert!(progress.record(trace_id, &record));
            }
            assert!(progress.finished(trace_id, &operation));
            assert!(
                !progress.traces.borrow()[trace_id]
                    .finished_first_tokens
                    .contains_key(&record.uuid)
            );
            assert_eq!(
                sink.returned.borrow().as_slice(),
                [PhaseReturn {
                    completes_session: false,
                    releases_prefill: !has_token,
                    ..PhaseReturn::default()
                }]
            );
            if !report_first {
                assert!(progress.record(trace_id, &record));
            }
            progress.complete(trace_id, 1, true, &Ok(TraceCompletion::Exhausted));
            progress.complete_reports(trace_id, 1, true);
            assert_eq!(sink.returned.borrow().len(), 1);
            assert_eq!(sink.first_tokens.get(), u64::from(has_token));
            assert!(failures.first().is_none());
        }
    }
}

#[test]
fn unavailable_operation_scalars_do_not_hide_a_complete_record_first_token_mismatch() {
    let sink = Rc::new(RecordingGraphPhaseProgressSink::default());
    let failures = Rc::new(GraphPhaseFailures::default());
    let (progress, _) = progress(sink.clone(), failures.clone());
    let trace_id = "unavailable-scalars-mismatch";
    admit_and_issue(&progress, trace_id, 1);
    let record = graph_phase_record(trace_id, false, false);
    progress.first_token(trace_id, record.uuid);
    let mut operation = fixture_operation(&record);
    operation.observations = None;
    assert!(progress.finished(trace_id, &operation));
    assert!(
        failures.first().is_none(),
        "unknown scalars cannot assert a false token fact"
    );
    assert!(progress.record(trace_id, &record));
    assert!(
        failures
            .first()
            .unwrap()
            .contains("first-token event/record mismatch: event=true record=false")
    );
    assert_eq!(sink.returned.borrow().len(), 1);
    assert!(!sink.returned.borrow()[0].releases_prefill);
}

#[test]
fn scoped_graph_callback_keeps_execution_identity_independent_of_authored_export() {
    for (execution_index, authored_index, kind) in [
        (0, None, PhaseKind::Warmup),
        (7, Some(3), PhaseKind::Profiling),
    ] {
        let sink = Rc::new(RecordingGraphPhaseProgressSink::default());
        let failures = Rc::new(GraphPhaseFailures::default());
        let (progress, _) = progress(sink, failures.clone());
        admit_and_issue(&progress, "scoped-callback", 1);
        let identity = PhaseIdentity {
            phase_index: execution_index,
            authored_phase_index: authored_index,
            phase_name: "selected".into(),
            phase_kind: kind,
            profiling_index: authored_index.map(|_| 1),
        };
        let called = Rc::new(Cell::new(false));
        let observed = called.clone();
        let callback: GraphRecordCallback = Rc::new(move |record, execution| {
            assert_eq!(execution, Some(execution_index));
            assert_eq!(record.ingest.phase_index, authored_index);
            assert_eq!(
                record.ingest.phase_name.as_deref(),
                authored_index.map(|_| "selected")
            );
            observed.set(true);
        });
        ingest_graph_execution_event_for_phase(
            &Rc::new(RefCell::new(Vec::new())),
            &Rc::new(RefCell::new(GraphPhaseSupplement::new())),
            None,
            &progress,
            &identity,
            None,
            Some(&callback),
            GraphExecutionEvent::Record {
                trace_id: "scoped-callback".into(),
                node_id: None,
                issue: None,
                provider_origin: None,
                record: Box::new(graph_phase_record("scoped-callback", false, false)),
            },
        );
        assert!(called.get());
        assert!(failures.first().is_none());
    }
}

#[test]
fn graph_record_callback_observes_terminal_record_before_retention() {
    let sink = Rc::new(RecordingGraphPhaseProgressSink::default());
    let failures = Rc::new(GraphPhaseFailures::default());
    let (progress, _outcome) = progress(sink, failures);
    let captured = Rc::new(RefCell::new(Vec::new()));
    let supplement = Rc::new(RefCell::new(GraphPhaseSupplement::new()));
    let delivered = Rc::new(Cell::new(0));
    let delivered_callback = delivered.clone();
    admit_and_issue(&progress, "trace-live", 1);
    let callback: GraphRecordCallback = Rc::new(move |record, execution_phase_index| {
        assert_eq!(execution_phase_index, None);
        assert_eq!(record.x_correlation_id, "trace-live");
        delivered_callback.set(delivered_callback.get() + 1);
    });

    ingest_graph_execution_event(
        &captured,
        &supplement,
        None,
        &progress,
        GraphEventCallbacks {
            terminal: None,
            record: Some(&callback),
        },
        None,
        GraphExecutionEvent::Record {
            trace_id: "trace-live".into(),
            record: Box::new(graph_phase_record("trace-live", false, false)),
            node_id: None,
            issue: None,
            provider_origin: None,
        },
    );

    assert_eq!(delivered.get(), 1);
    assert_eq!(captured.borrow().len(), 1);
}

#[tokio::test(flavor = "current_thread")]
async fn graph_workload_recycles_after_an_underfilled_conditional_trace() {
    struct UnderfilledPlacement {
        budget: GraphRequestBudget,
        completed: Cell<u64>,
    }

    #[async_trait::async_trait(?Send)]
    impl TracePlacement for UnderfilledPlacement {
        async fn execute_trace(
            &self,
            _program: GraphTraceProgram,
            cancellation: Option<crate::graph::execution::TraceCancellation>,
        ) -> Result<TraceCompletion, TraceError> {
            assert!(
                cancellation.is_none(),
                "test backend does not support trace-local cancellation"
            );
            let first = self.completed.get() == 0;
            for _ in 0..if first { 2 } else { 1 } {
                assert!(self.budget.try_issue());
            }
            self.completed.set(self.completed.get() + 1);
            Ok(if first {
                TraceCompletion::completed_by_node()
            } else {
                TraceCompletion::Exhausted
            })
        }

        async fn finish_trace_reports(
            &self,
            _trace_id: &str,
            execution: Result<TraceCompletion, TraceError>,
        ) -> crate::graph::execution::TraceFinalization {
            // These fixture operations publish synchronously and own no report tail.
            crate::graph::execution::TraceFinalization::reportless(execution)
        }
    }

    let plan = GraphTraceProgram::static_graph(tstar_chain_plan().remove(0));
    let template_id = plan.profiling.trace.id.clone();
    let inner: Rc<dyn GraphTraceSource> =
        Rc::new(CyclingGraphTraceSource::with_budgets(vec![plan], None, None).unwrap());
    let budget = GraphRequestBudget::new(3);
    let source = Rc::new(WireCappedGraphTraceSource {
        inner,
        budget: budget.clone(),
        max_in_flight: 1,
        in_flight: Cell::new(0),
        template_indices: HashMap::from([(template_id, 0)]),
        unseen_templates: Cell::new(1),
        seen_templates: RefCell::new(vec![false]),
        in_flight_templates: RefCell::new(HashMap::new()),
        completed: Notify::new(),
    });
    let placement = Rc::new(UnderfilledPlacement {
        budget: budget.clone(),
        completed: Cell::new(0),
    });
    let workload = GraphWorkload::new(
        Rc::new(aiperf_core::clock::SimClock::new()),
        source,
        placement.clone(),
    );
    let report = tokio::task::LocalSet::new()
        .run_until(workload.execute())
        .await
        .unwrap();

    assert_eq!(report.admitted, 2);
    assert_eq!(placement.completed.get(), 2);
    assert_eq!(budget.issued(), 3);
}

#[tokio::test]
async fn wire_capped_source_resamples_after_conditional_trace_underfills() {
    let plan = GraphTraceProgram::static_graph(tstar_chain_plan().remove(0));
    let template_id = plan.profiling.trace.id.clone();
    let inner: Rc<dyn GraphTraceSource> =
        Rc::new(CyclingGraphTraceSource::with_budgets(vec![plan], None, None).unwrap());
    let budget = GraphRequestBudget::new(3);
    let source = WireCappedGraphTraceSource::new(inner, budget.clone(), vec![template_id]);

    let first = source.next_trace().await.unwrap().unwrap();
    assert!(budget.try_issue());
    assert!(budget.try_issue());
    source.on_trace_complete(&first.profiling.trace.id);
    let second = source.next_trace().await.unwrap().unwrap();
    assert!(budget.try_issue());
    source.on_trace_complete(&second.profiling.trace.id);
    assert!(source.next_trace().await.unwrap().is_none());
}

/// A source that declares cancel-safety, so the wrapper's forwarding of it
/// is observable. `CyclingGraphTraceSource` keeps the default `false`.
struct DeclaredCancelSafeSource;

#[async_trait::async_trait(?Send)]
impl GraphTraceSource for DeclaredCancelSafeSource {
    async fn next_trace(
        &self,
    ) -> std::result::Result<Option<GraphTraceProgram>, GraphWorkloadError> {
        Ok(None)
    }

    fn is_wait_cancel_safe(&self) -> bool {
        true
    }
}

/// The wire cap must not withdraw the source's declared cancel-safety. An
/// authored `--request-count` installs it, and the `source_paced` stream
/// source's stop-and-cancel-while-waiting rule has to survive that; a
/// wrapper that kept the default would wait out a slot, startup offset,
/// restart delay or anchor past the phase stop deadline and past
/// `cancel()`.
#[test]
fn wire_capped_source_forwards_the_inner_cancel_safety() {
    let wrapped = WireCappedGraphTraceSource::new(
        Rc::new(DeclaredCancelSafeSource),
        GraphRequestBudget::new(3),
        Vec::new(),
    );
    assert!(wrapped.is_wait_cancel_safe());

    // Forwarding, not a blanket `true`: a source that parks on a controller
    // command keeps the default, because dropping it mid-receive would lose
    // a credit the controller still expects back.
    let plans: Vec<GraphTraceProgram> = Vec::new();
    let wrapped = WireCappedGraphTraceSource::new(
        Rc::new(crate::graph::workload::VecGraphTraceSource::new(plans)),
        GraphRequestBudget::new(3),
        Vec::new(),
    );
    assert!(!wrapped.is_wait_cancel_safe());
}

// Fail excess authored admissions in the root future, not inside a worker task.
struct FixtureAdmissionBound {
    maximum: u64,
    admitted: Cell<u64>,
}

impl FixtureAdmissionBound {
    fn new(maximum: u64) -> Rc<Self> {
        Rc::new(Self {
            maximum,
            admitted: Cell::new(0),
        })
    }
}

impl crate::graph::workload::GraphWorkloadObserver for FixtureAdmissionBound {
    fn on_trace_admit(&self, _: &TraceAdmissionInfo, _: i64) {
        let admitted = self.admitted.get() + 1;
        self.admitted.set(admitted);
        assert!(
            admitted <= self.maximum,
            "source admitted {admitted} traces beyond fixture bound {}",
            self.maximum
        );
    }
}

#[test]
fn request_only_zero_wire_corpus_stops_after_every_template_completes() {
    struct VirtualOnlyPlacement;

    #[async_trait::async_trait(?Send)]
    impl TracePlacement for VirtualOnlyPlacement {
        async fn execute_trace(
            &self,
            _program: GraphTraceProgram,
            cancellation: Option<crate::graph::execution::TraceCancellation>,
        ) -> Result<TraceCompletion, TraceError> {
            assert!(
                cancellation.is_none(),
                "test backend does not support trace-local cancellation"
            );
            Ok(TraceCompletion::completed_by_node())
        }

        async fn finish_trace_reports(
            &self,
            _trace_id: &str,
            execution: Result<TraceCompletion, TraceError>,
        ) -> crate::graph::execution::TraceFinalization {
            // These fixture operations publish synchronously and own no report tail.
            crate::graph::execution::TraceFinalization::reportless(execution)
        }
    }

    let plan = GraphTraceProgram::static_graph(tstar_chain_plan().remove(0));
    let template_id = plan.profiling.trace.id.clone();
    let inner: Rc<dyn GraphTraceSource> =
        Rc::new(CyclingGraphTraceSource::with_budgets(vec![plan], None, None).unwrap());
    let budget = GraphRequestBudget::new(3);
    let source = Rc::new(WireCappedGraphTraceSource::new(
        inner,
        budget.clone(),
        vec![template_id],
    ));
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    let workload = GraphWorkload::new(clock.clone(), source, Rc::new(VirtualOnlyPlacement))
        .with_observer(FixtureAdmissionBound::new(budget.limit()));
    let report = aiperf_core::clock::drive_sim_body(clock, workload.execute())
        .expect("zero-wire source must terminate without reaching the request cap");
    assert!((1..=budget.limit()).contains(&report.admitted));
    assert_eq!(report.completed, report.admitted);
    assert_eq!(budget.issued(), 0);
}

#[test]
fn partitioned_zero_wire_corpus_terminates_in_every_worker_group() {
    struct VirtualOnlyPlacement {
        seen: RefCell<Vec<String>>,
    }

    #[async_trait::async_trait(?Send)]
    impl TracePlacement for VirtualOnlyPlacement {
        async fn execute_trace(
            &self,
            program: GraphTraceProgram,
            cancellation: Option<crate::graph::execution::TraceCancellation>,
        ) -> Result<TraceCompletion, TraceError> {
            assert!(
                cancellation.is_none(),
                "test backend does not support trace-local cancellation"
            );
            self.seen.borrow_mut().push(program.profiling.trace.id);
            Ok(TraceCompletion::completed_by_node())
        }

        async fn finish_trace_reports(
            &self,
            _trace_id: &str,
            execution: Result<TraceCompletion, TraceError>,
        ) -> crate::graph::execution::TraceFinalization {
            // These fixture operations publish synchronously and own no report tail.
            crate::graph::execution::TraceFinalization::reportless(execution)
        }
    }

    let mut first = tstar_chain_plan().remove(0);
    first.trace.id = "zero-a".into();
    let mut second = first.clone();
    second.trace.id = "zero-b".into();
    let programs = vec![
        GraphTraceProgram::static_graph(first),
        GraphTraceProgram::static_graph(second),
    ];
    let template_ids: Vec<String> = vec!["zero-a".into(), "zero-b".into()];
    for worker_group_id in 0..2_u32 {
        // Sequential residue: group 0 only ever draws zero-a, group 1 zero-b.
        let inner: Rc<dyn GraphTraceSource> = Rc::new(
            PartitionedGraphTraceSource::new(programs.clone(), None, worker_group_id, 2).unwrap(),
        );
        assert_eq!(
            inner.reachable_template_ids(),
            Some(vec![template_ids[worker_group_id as usize].clone()])
        );
        let budget = GraphRequestBudget::new(3);
        let source = Rc::new(WireCappedGraphTraceSource::new(
            inner,
            budget.clone(),
            template_ids.clone(),
        ));
        assert_eq!(source.unseen_templates.get(), 1);
        let placement = Rc::new(VirtualOnlyPlacement {
            seen: RefCell::new(Vec::new()),
        });
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        let workload = GraphWorkload::new(clock.clone(), source.clone(), placement.clone())
            .with_observer(FixtureAdmissionBound::new(budget.limit()));
        let report = aiperf_core::clock::drive_sim_body(clock, workload.execute())
            .expect("a partitioned zero-wire source must terminate");
        assert!((1..=budget.limit()).contains(&report.admitted));
        assert_eq!(report.completed, report.admitted);
        assert_eq!(budget.issued(), 0);
        let expected_prefix = format!("{}::", template_ids[worker_group_id as usize]);
        assert!(
            placement
                .seen
                .borrow()
                .iter()
                .all(|id| id.starts_with(&expected_prefix))
        );
        assert_eq!(source.in_flight.get(), 0);
        assert!(source.in_flight_templates.borrow().is_empty());
    }
}

#[tokio::test(flavor = "current_thread")]
async fn wire_capped_source_releases_trace_abandoned_before_spawn() {
    struct FailingArrival;

    #[async_trait::async_trait(?Send)]
    impl GraphArrivalPolicy for FailingArrival {
        async fn wait_for_arrival(
            &self,
            _clock: Rc<dyn Clock>,
            _run_start_ns: i64,
            _ordinal: u64,
            _plan: &GraphTraceProgram,
        ) -> Result<(), GraphWorkloadError> {
            Err(GraphWorkloadError("arrival failed before spawn".into()))
        }
    }

    struct UnreachablePlacement;

    #[async_trait::async_trait(?Send)]
    impl TracePlacement for UnreachablePlacement {
        async fn execute_trace(
            &self,
            _program: GraphTraceProgram,
            cancellation: Option<crate::graph::execution::TraceCancellation>,
        ) -> Result<TraceCompletion, TraceError> {
            assert!(
                cancellation.is_none(),
                "test backend does not support trace-local cancellation"
            );
            panic!("an abandoned trace must not be spawned");
        }

        async fn finish_trace_reports(
            &self,
            _trace_id: &str,
            execution: Result<TraceCompletion, TraceError>,
        ) -> crate::graph::execution::TraceFinalization {
            // These fixture operations publish synchronously and own no report tail.
            crate::graph::execution::TraceFinalization::reportless(execution)
        }
    }

    let plan = GraphTraceProgram::static_graph(tstar_chain_plan().remove(0));
    let template_id = plan.profiling.trace.id.clone();
    let inner: Rc<dyn GraphTraceSource> =
        Rc::new(CyclingGraphTraceSource::with_budgets(vec![plan], None, None).unwrap());
    let budget = GraphRequestBudget::new(3);
    let source = Rc::new(WireCappedGraphTraceSource::new(
        inner,
        budget,
        vec![template_id],
    ));
    let workload = GraphWorkload::new(
        Rc::new(aiperf_core::clock::SimClock::new()),
        source.clone(),
        Rc::new(UnreachablePlacement),
    )
    .with_arrival(Rc::new(FailingArrival));
    let error = tokio::task::LocalSet::new()
        .run_until(workload.execute())
        .await
        .expect_err("arrival failure aborts the workload");
    assert!(error.0.contains("arrival failed before spawn"));
    assert!(source.in_flight_templates.borrow().is_empty());
    assert_eq!(source.in_flight.get(), 0);
    // Abandonment frees the slot without proving the template zero-wire.
    assert_eq!(source.unseen_templates.get(), 1);
}

#[test]
fn mixed_random_corpus_reaches_wire_cap_after_repeated_virtual_roots() {
    struct MixedPlacement {
        budget: GraphRequestBudget,
        virtual_roots: Cell<u64>,
        productive_roots: Cell<u64>,
    }

    #[async_trait::async_trait(?Send)]
    impl TracePlacement for MixedPlacement {
        async fn execute_trace(
            &self,
            program: GraphTraceProgram,
            cancellation: Option<crate::graph::execution::TraceCancellation>,
        ) -> Result<TraceCompletion, TraceError> {
            assert!(
                cancellation.is_none(),
                "test backend does not support trace-local cancellation"
            );
            if program.profiling.trace.id.starts_with("virtual::") {
                self.virtual_roots.set(self.virtual_roots.get() + 1);
                Ok(TraceCompletion::completed_by_node())
            } else {
                self.productive_roots.set(self.productive_roots.get() + 1);
                let _ = self.budget.try_issue();
                Ok(TraceCompletion::Exhausted)
            }
        }

        async fn finish_trace_reports(
            &self,
            _trace_id: &str,
            execution: Result<TraceCompletion, TraceError>,
        ) -> crate::graph::execution::TraceFinalization {
            // These fixture operations publish synchronously and own no report tail.
            crate::graph::execution::TraceFinalization::reportless(execution)
        }
    }

    let seed = (0..10_000)
        .find(|&seed| {
            let draw = PermutationDraw::random(seed);
            (0..6).all(|ordinal| draw.index(ordinal, 2) == 0)
                && (6..128)
                    .filter(|&ordinal| draw.index(ordinal, 2) == 1)
                    .take(3)
                    .count()
                    == 3
        })
        .expect("a deterministic seed repeats virtual roots before drawing productive");
    let mut virtual_plan = tstar_chain_plan().remove(0);
    virtual_plan.trace.id = "virtual".into();
    let mut productive_plan = virtual_plan.clone();
    productive_plan.trace.id = "productive".into();
    let inner: Rc<dyn GraphTraceSource> = Rc::new(
        CyclingGraphTraceSource::with_budgets(
            vec![
                GraphTraceProgram::static_graph(virtual_plan),
                GraphTraceProgram::static_graph(productive_plan),
            ],
            None,
            None,
        )
        .unwrap()
        .with_sampling(PermutationDraw::random(seed)),
    );
    let budget = GraphRequestBudget::new(3);
    let source = Rc::new(WireCappedGraphTraceSource::new(
        inner,
        budget.clone(),
        vec!["virtual".into(), "productive".into()],
    ));
    let placement = Rc::new(MixedPlacement {
        budget: budget.clone(),
        virtual_roots: Cell::new(0),
        productive_roots: Cell::new(0),
    });
    let draw = PermutationDraw::random(seed);
    let productive_ordinal = (0..128)
        .filter(|&ordinal| draw.index(ordinal, 2) == 1)
        .nth(usize::try_from(budget.limit() - 1).unwrap())
        .expect("the fixture's finite draw window contains every required productive root");
    // The final productive draw satisfies the cap; only an in-flight window
    // admitted before that issue can overshoot its ordinal.
    let maximum_admissions = productive_ordinal + 1 + budget.limit();
    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    let workload = GraphWorkload::new(clock.clone(), source, placement.clone())
        .with_observer(FixtureAdmissionBound::new(maximum_admissions));
    let report = aiperf_core::clock::drive_sim_body(clock, workload.execute())
        .expect("productive random template must eventually satisfy the cap");
    assert!(placement.virtual_roots.get() >= 6);
    assert!(placement.productive_roots.get() >= 3);
    assert_eq!(budget.issued(), 3);
    assert_eq!(report.completed, report.admitted);
}

#[test]
fn request_capped_graph_admits_overlapping_traces_without_prespending_wire_budget() {
    let sink = Rc::new(RecordingGraphPhaseProgressSink::default());
    let failures = Rc::new(GraphPhaseFailures::default());
    let progress = GraphPhaseProgress::new(
        sink.clone(),
        failures.clone(),
        Rc::new(RefCell::new(GraphWorkloadReport::default())),
        Rc::new(GraphMeasuredTraceCells::default()),
        Rc::new(GraphLaneLedger::default()),
        false,
        Rc::new(RefCell::new(Vec::new())),
        DagChildTruncationLedger::default(),
        Rc::new(RefCell::new(None)),
    );
    for trace_id in ["first", "controller-issued-second"] {
        progress.admit(&TraceAdmissionInfo {
            trace_id: trace_id.into(),
            node_count: 3,
            arrival_ns: 0,
        });
    }

    assert!(
        sink.sent.borrow().is_empty(),
        "admission is not a wire send"
    );
    assert!(
        failures.first().is_none(),
        "ordinary cap exhaustion is not a phase failure"
    );
}

#[test]
fn graph_phase_progress_counts_only_issued_wire_nodes() {
    let sink = Rc::new(RecordingGraphPhaseProgressSink::default());
    let failures = Rc::new(GraphPhaseFailures::default());
    let budget = GraphRequestBudget::new(3);
    let progress = GraphPhaseProgress::new(
        sink.clone(),
        failures.clone(),
        Rc::new(RefCell::new(GraphWorkloadReport::default())),
        Rc::new(GraphMeasuredTraceCells::default()),
        Rc::new(GraphLaneLedger::default()),
        false,
        Rc::new(RefCell::new(Vec::new())),
        DagChildTruncationLedger::default(),
        Rc::new(RefCell::new(None)),
    );
    progress.admit(&TraceAdmissionInfo {
        trace_id: "partial-trace".into(),
        node_count: 5,
        arrival_ns: 0,
    });

    assert!(sink.sent.borrow().is_empty());
    for _ in 0..3 {
        assert!(budget.try_issue());
        progress.issued("partial-trace");
    }
    assert!(!budget.try_issue());
    assert_eq!(sink.sent.borrow().len(), 3);
    assert_eq!(sink.branch_work.get(), 1);
    progress.complete(
        "partial-trace",
        5,
        true,
        &Err(TraceError::Cancelled("request cap".into())),
    );
    assert_eq!(sink.returned.borrow().len(), 3);
    assert_eq!(sink.session_terminals.get(), 1);
    assert_eq!(sink.branch_work.get(), 0);
    assert!(failures.first().is_none());
}

#[test]
fn graph_phase_progress_preserves_completed_nodes_before_trace_cancellation() {
    let sink = Rc::new(RecordingGraphPhaseProgressSink::default());
    let failures = Rc::new(GraphPhaseFailures::default());
    let (progress, outcome) = progress(sink.clone(), failures.clone());
    admit_and_issue(&progress, "trace-cancelled", 3);
    progress.finish_fixture_record(
        "trace-cancelled",
        &graph_phase_record("trace-cancelled", false, false),
    );
    progress.complete(
        "trace-cancelled",
        3,
        true,
        &Err(TraceError::Cancelled("phase grace expired".into())),
    );

    assert_eq!(
        *sink.sent.borrow(),
        vec![
            PhaseSend::single_turn_session(),
            PhaseSend::dag_child(),
            PhaseSend::dag_child(),
        ]
    );
    assert_eq!(
        *sink.returned.borrow(),
        vec![
            PhaseReturn {
                releases_prefill: true,
                ..PhaseReturn::default()
            },
            PhaseReturn {
                cancelled: true,
                releases_prefill: true,
                ..PhaseReturn::default()
            },
            PhaseReturn {
                completes_session: false,
                cancelled: true,
                releases_prefill: true,
                ..PhaseReturn::default()
            },
        ]
    );
    assert_eq!(outcome.borrow().admitted, 1);
    assert_eq!(outcome.borrow().cancelled, 1);
    assert!(failures.first().is_none());
}

#[test]
fn node_completed_trace_prefix_releases_skipped_successor_without_a_drop_failure() {
    let sink = Rc::new(RecordingGraphPhaseProgressSink::default());
    let failures = Rc::new(GraphPhaseFailures::default());
    let (progress, _outcome) = progress(sink.clone(), failures.clone());
    admit_and_issue(&progress, "trace-completed-by-node", 2);
    progress.finish_fixture_record(
        "trace-completed-by-node",
        &graph_phase_record("trace-completed-by-node", false, false),
    );

    progress.complete(
        "trace-completed-by-node",
        2,
        true,
        &Ok(TraceCompletion::completed_by_node()),
    );

    assert!(failures.first().is_none());
    assert_eq!(sink.returned.borrow().len(), 2);
    assert!(!sink.returned.borrow()[1].errored);
    assert!(
        !sink.returned.borrow()[1].completes_session,
        "returns never carry the session terminal"
    );
    assert_eq!(
        sink.session_terminals.get(),
        1,
        "complete() books the one session terminal"
    );
}

#[test]
fn graph_phase_progress_never_masks_backend_failure_as_cancellation() {
    let sink = Rc::new(RecordingGraphPhaseProgressSink::default());
    let failures = Rc::new(GraphPhaseFailures::default());
    let (progress, outcome) = progress(sink.clone(), failures.clone());
    admit_and_issue(&progress, "trace-failed", 2);
    progress.finish_fixture_record(
        "trace-failed",
        &graph_phase_record("trace-failed", false, false),
    );
    progress.complete(
        "trace-failed",
        2,
        true,
        &Err(TraceError::Other("backend failed".into())),
    );

    assert_eq!(
        *sink.returned.borrow(),
        vec![
            PhaseReturn {
                releases_prefill: true,
                ..PhaseReturn::default()
            },
            PhaseReturn {
                completes_session: false,
                errored: true,
                releases_prefill: true,
                ..PhaseReturn::default()
            },
        ]
    );
    assert_eq!(outcome.borrow().failed, 1);
    assert_eq!(
        failures.first().as_deref(),
        Some("graph trace \"trace-failed\" failed: backend failed")
    );
}

#[test]
fn graph_first_token_reaches_progress_before_adaptive_terminal_record() {
    let sink = Rc::new(RecordingGraphPhaseProgressSink::default());
    let failures = Rc::new(GraphPhaseFailures::default());
    let (progress, _outcome) = progress(sink.clone(), failures);
    admit_and_issue(&progress, "trace-adaptive", 1);
    let mut record = graph_phase_record("trace-adaptive", false, false);
    record.ingest.first_token_ns = Some(5);
    record.ingest.set_token_arrivals(&[5]);
    record.ingest.usage.completion_tokens = Some(1);
    let sampler: SharedWindowSampler =
        Rc::new(RefCell::new(Box::new(TumblingWindowSampler::new(0))));
    let captured = Rc::new(RefCell::new(Vec::new()));
    let supplement = Rc::new(RefCell::new(GraphPhaseSupplement::new()));

    ingest_graph_execution_event(
        &captured,
        &supplement,
        Some(&sampler),
        &progress,
        GraphEventCallbacks::default(),
        None,
        GraphExecutionEvent::FirstToken {
            trace_id: "trace-adaptive".into(),
            uuid: Uuid::nil(),
        },
    );
    let mut operation = fixture_operation(&record);
    operation
        .observations
        .as_mut()
        .unwrap()
        .usage
        .completion_tokens = Some(1);
    ingest_graph_execution_event(
        &captured,
        &supplement,
        Some(&sampler),
        &progress,
        GraphEventCallbacks::default(),
        None,
        GraphExecutionEvent::NodeFinished {
            trace_id: "trace-adaptive".into(),
            node_id: None,
            issue: None,
            finished: operation,
        },
    );
    assert_eq!(
        sink.returned.borrow().len(),
        1,
        "adaptive progress precedes the report"
    );
    ingest_graph_execution_event(
        &captured,
        &supplement,
        Some(&sampler),
        &progress,
        GraphEventCallbacks::default(),
        None,
        GraphExecutionEvent::Record {
            trace_id: "trace-adaptive".into(),
            record: Box::new(record),
            node_id: None,
            issue: None,
            provider_origin: None,
        },
    );

    let window = sampler.borrow_mut().take(10);
    assert_eq!(window.completed(), 1);
    assert_eq!(captured.borrow().len(), 1);
    assert_eq!(sink.first_tokens.get(), 1);
    assert_eq!(
        *sink.returned.borrow(),
        vec![PhaseReturn {
            completes_session: false,
            releases_prefill: false,
            ..PhaseReturn::default()
        }]
    );
}

#[test]
fn phase_fold_retains_only_successful_worker_terminal_supplements() {
    let sink = Rc::new(RecordingGraphPhaseProgressSink::default());
    let failures = Rc::new(GraphPhaseFailures::default());
    let (progress, _outcome) = progress(sink, failures.clone());
    let captured = Rc::new(RefCell::new(Vec::new()));
    let supplement = Rc::new(RefCell::new(GraphPhaseSupplement::new()));

    ingest_graph_execution_event(
        &captured,
        &supplement,
        None,
        &progress,
        GraphEventCallbacks::default(),
        None,
        GraphExecutionEvent::TraceSupplement {
            supplement: crate::graph::supplement::TraceTerminalSupplement::new(
                "run".into(),
                "trajectory".into(),
                "trace-success".into(),
                0,
                "recorded_replay",
            ),
        },
    );

    assert_eq!(supplement.borrow().traces.len(), 1);
    assert!(failures.first().is_none());
}

#[test]
fn successful_trace_checkpoint_survives_a_later_trace_failure() {
    let sink = Rc::new(RecordingGraphPhaseProgressSink::default());
    let failures = Rc::new(GraphPhaseFailures::default());
    let (progress, _outcome) = progress(sink, failures.clone());
    let captured = Rc::new(RefCell::new(Vec::new()));
    let supplement = Rc::new(RefCell::new(GraphPhaseSupplement::new()));
    let output = tempfile::tempdir().expect("checkpoint directory");
    let path = output.path().join("checkpoint.json");
    let task = ReplayTaskIdentity {
        adapter: "adapter".into(),
        family: "family".into(),
        task_id: "task".into(),
        primary_role: None,
    };
    let run = ReplayRunIdentity::for_checkpoint(
        "run",
        "root",
        "manifest",
        BTreeMap::from([("adapter:task".into(), "recording".into())]),
        BTreeMap::from([("adapter:task".into(), "profile".into())]),
        "namespace",
    );
    let checkpoint = Rc::new(RefCell::new(ReplayCheckpoint::new(run.clone(), "manifest")));
    let checkpoint_for_callback = checkpoint.clone();
    let callback_path = path.clone();
    let callback_task = task.clone();
    let callback: GraphTraceTerminalCallback = Rc::new(move |trace| {
        checkpoint_for_callback.borrow_mut().completed.insert(
            callback_task.clone(),
            CompletedReplayTask::successful(
                0,
                "recording",
                "profile",
                "environment",
                trace.calls.len() as u64,
            ),
        );
        checkpoint_for_callback
            .borrow()
            .write_atomic(&callback_path)
            .map_err(|error| anyhow!(error.to_string()))
    });

    ingest_graph_execution_event(
        &captured,
        &supplement,
        None,
        &progress,
        GraphEventCallbacks {
            terminal: Some(&callback),
            record: None,
        },
        None,
        GraphExecutionEvent::TraceSupplement {
            supplement: crate::graph::supplement::TraceTerminalSupplement::new(
                "run".into(),
                "trajectory".into(),
                "first".into(),
                0,
                "recorded_replay",
            ),
        },
    );
    ingest_graph_execution_event(
        &captured,
        &supplement,
        None,
        &progress,
        GraphEventCallbacks::default(),
        None,
        GraphExecutionEvent::TraceComplete {
            trace_id: "second".into(),
            node_count: 0,
            requires_node_records: false,
            result: Err(TraceError::Other("interrupted after first task".into())),
        },
    );

    assert!(failures.first().is_some());
    let restored = ReplayCheckpoint::read_for_resume(
        &path,
        &run,
        &crate::graph::replay::ReplayTopologyFacts::default(),
    )
    .expect("first successful task remains durable after later failure");
    assert!(restored.should_skip(&task, 0, "recording", "profile", 0));
}

#[test]
fn graph_phase_rejects_duplicate_first_token_for_one_request() {
    let sink = Rc::new(RecordingGraphPhaseProgressSink::default());
    let failures = Rc::new(GraphPhaseFailures::default());
    let (progress, _outcome) = progress(sink.clone(), failures.clone());
    admit_and_issue(&progress, "trace-duplicate-token", 2);
    let uuid = Uuid::from_u128(7);
    progress.first_token("trace-duplicate-token", uuid);
    progress.first_token("trace-duplicate-token", uuid);

    assert_eq!(sink.first_tokens.get(), 1);
    assert_eq!(
        failures.first().as_deref(),
        Some(
            "graph trace \"trace-duplicate-token\" emitted duplicate first-token event for request 00000000-0000-0000-0000-000000000007"
        )
    );
}

#[test]
fn graph_phase_rejects_duplicate_terminal_record_without_double_return() {
    let sink = Rc::new(RecordingGraphPhaseProgressSink::default());
    let failures = Rc::new(GraphPhaseFailures::default());
    let (progress, _outcome) = progress(sink.clone(), failures.clone());
    admit_and_issue(&progress, "trace-duplicate-terminal", 2);
    let record = graph_phase_record("trace-duplicate-terminal", false, false);
    progress.finish_fixture_record("trace-duplicate-terminal", &record);
    progress.record("trace-duplicate-terminal", &record);

    assert_eq!(sink.returned.borrow().len(), 1);
    assert_eq!(
        failures.first().as_deref(),
        Some(
            "graph trace \"trace-duplicate-terminal\" emitted duplicate terminal record for request 00000000-0000-0000-0000-000000000000"
        )
    );
}

#[test]
fn graph_phase_uses_live_first_token_membership_when_record_metadata_disagrees() {
    let sink = Rc::new(RecordingGraphPhaseProgressSink::default());
    let failures = Rc::new(GraphPhaseFailures::default());
    let (progress, _outcome) = progress(sink.clone(), failures.clone());
    admit_and_issue(&progress, "trace-token-mismatch", 1);
    let mut record = graph_phase_record("trace-token-mismatch", false, false);
    record.ingest.first_token_ns = Some(5);
    progress.finish_fixture_record("trace-token-mismatch", &record);

    assert_eq!(
        *sink.returned.borrow(),
        vec![PhaseReturn {
            completes_session: false,
            releases_prefill: true,
            ..PhaseReturn::default()
        }]
    );
    assert_eq!(
        failures.first().as_deref(),
        Some(
            "graph trace \"trace-token-mismatch\" request 00000000-0000-0000-0000-000000000000 first-token event/record mismatch: event=false record=true"
        )
    );
}

#[test]
fn graph_phase_rejects_first_token_after_terminal_record() {
    let sink = Rc::new(RecordingGraphPhaseProgressSink::default());
    let failures = Rc::new(GraphPhaseFailures::default());
    let (progress, _outcome) = progress(sink.clone(), failures.clone());
    admit_and_issue(&progress, "trace-late-token", 1);
    let record = graph_phase_record("trace-late-token", false, false);
    progress.finish_fixture_record("trace-late-token", &record);
    progress.first_token("trace-late-token", record.uuid);

    assert_eq!(sink.first_tokens.get(), 0);
    assert_eq!(
        failures.first().as_deref(),
        Some(
            "graph trace \"trace-late-token\" emitted first-token event after terminal record for request 00000000-0000-0000-0000-000000000000"
        )
    );
}

#[test]
fn graph_phase_does_not_double_release_orphan_first_token_on_cancellation() {
    let sink = Rc::new(RecordingGraphPhaseProgressSink::default());
    let failures = Rc::new(GraphPhaseFailures::default());
    let (progress, _outcome) = progress(sink.clone(), failures.clone());
    admit_and_issue(&progress, "trace-orphan-token", 2);
    progress.first_token("trace-orphan-token", Uuid::from_u128(11));
    progress.complete(
        "trace-orphan-token",
        2,
        true,
        &Err(TraceError::Cancelled("phase cancelled".into())),
    );

    assert_eq!(sink.first_tokens.get(), 1);
    assert_eq!(
        *sink.returned.borrow(),
        vec![
            PhaseReturn {
                cancelled: true,
                releases_prefill: false,
                ..PhaseReturn::default()
            },
            PhaseReturn {
                completes_session: false,
                cancelled: true,
                releases_prefill: true,
                ..PhaseReturn::default()
            },
        ]
    );
    assert!(failures.first().is_none());
}

#[test]
fn warmup_terminal_node_failure_is_ledgered_for_abort_gate() {
    let sink = Rc::new(RecordingGraphPhaseProgressSink::default());
    let failures = Rc::new(GraphPhaseFailures::default());
    let (progress, ledger) = warmup_progress(sink, failures);
    admit_and_issue(&progress, "warmup-fail", 1);
    progress.finish_fixture_record(
        "warmup-fail",
        &graph_phase_record("warmup-fail", true, false),
    );
    assert_eq!(*ledger.borrow(), vec!["warmup-fail".to_owned()]);
}

#[test]
fn warmup_context_overflow_record_is_not_a_terminal_failure() {
    // A classified context overflow (dispatcher-stamped
    // `context_overflow`) is a workload/window mismatch recorded for the
    // export, not a degraded pool — it must not enter the abort ledger.
    let sink = Rc::new(RecordingGraphPhaseProgressSink::default());
    let failures = Rc::new(GraphPhaseFailures::default());
    let (progress, ledger) = warmup_progress(sink, failures);
    admit_and_issue(&progress, "warmup-overflow", 1);
    let mut record = graph_phase_record("warmup-overflow", true, false);
    record.ingest.context_overflow = true;
    progress.finish_fixture_record("warmup-overflow", &record);
    assert!(ledger.borrow().is_empty());
}

#[test]
fn warmup_trace_abort_is_ledgered_for_abort_gate() {
    let sink = Rc::new(RecordingGraphPhaseProgressSink::default());
    let failures = Rc::new(GraphPhaseFailures::default());
    let (progress, ledger) = warmup_progress(sink, failures.clone());
    admit_and_issue(&progress, "warmup-abort", 1);
    progress.complete(
        "warmup-abort",
        1,
        true,
        &Err(TraceError::Other("boom".into())),
    );
    assert_eq!(*ledger.borrow(), vec!["warmup-abort".to_owned()]);
    assert!(failures.first().is_some());
}

#[test]
fn warmup_cancelled_return_is_not_a_terminal_failure() {
    let sink = Rc::new(RecordingGraphPhaseProgressSink::default());
    let failures = Rc::new(GraphPhaseFailures::default());
    let (progress, ledger) = warmup_progress(sink, failures);
    admit_and_issue(&progress, "warmup-cancelled", 1);
    progress.finish_fixture_record(
        "warmup-cancelled",
        &graph_phase_record("warmup-cancelled", true, true),
    );
    assert!(ledger.borrow().is_empty());
    let sink = Rc::new(RecordingGraphPhaseProgressSink::default());
    let failures = Rc::new(GraphPhaseFailures::default());
    let (progress, ledger) = warmup_progress(sink, failures);
    admit_and_issue(&progress, "warmup-drain", 1);
    progress.complete(
        "warmup-drain",
        1,
        true,
        &Err(TraceError::Cancelled("phase grace expired".into())),
    );
    assert!(ledger.borrow().is_empty());
}

#[test]
fn profiling_phase_never_ledgers_warmup_failures() {
    let sink = Rc::new(RecordingGraphPhaseProgressSink::default());
    let failures = Rc::new(GraphPhaseFailures::default());
    let outcome = Rc::new(RefCell::new(GraphWorkloadReport::default()));
    let ledger = Rc::new(RefCell::new(Vec::new()));
    let progress = GraphPhaseProgress::new(
        sink,
        failures,
        outcome,
        Rc::new(GraphMeasuredTraceCells::default()),
        Rc::new(GraphLaneLedger::default()),
        false,
        ledger.clone(),
        DagChildTruncationLedger::default(),
        Rc::new(RefCell::new(None)),
    );
    admit_and_issue(&progress, "profiling-fail", 1);
    progress.finish_fixture_record(
        "profiling-fail",
        &graph_phase_record("profiling-fail", true, false),
    );
    assert!(ledger.borrow().is_empty());
}

fn lane_identity(template: &str, instance: &str, t_star_us: f64) -> GraphLaneIdentity {
    GraphLaneIdentity {
        template_trace_id: template.into(),
        template_occurrence: 0,
        instance_id: instance.into(),
        request_identity: None,
        t_star_us,
    }
}

#[test]
fn recycled_lane_keeps_only_its_current_instance_frontier() {
    let ledger = GraphLaneLedger::default();
    ledger.register_lane(0, lane_identity("first", "first#0", 0.0));
    ledger.observe_return("first#0", "n_0");
    ledger.register_lane(0, lane_identity("first", "first#0", 0.0));
    assert!(ledger.executed_node_ids(0).contains("n_0"));
    ledger.register_lane(0, lane_identity("next", "next#1", 0.0));
    ledger.observe_return("first#0", "n_1");
    assert!(ledger.executed_node_ids(0).is_empty());
    ledger.observe_return("next#1", "n_0");
    assert_eq!(
        ledger.executed_node_ids(0),
        BTreeSet::from(["n_0".to_owned()])
    );
}

#[test]
fn lane_ledger_records_executed_nodes_per_registered_instance() {
    let ledger = GraphLaneLedger::default();
    ledger.register_lane(0, lane_identity("tmpl-a", "tmpl-a::inst-a", 1_000.0));
    ledger.register_lane(1, lane_identity("tmpl-b", "tmpl-b::inst-b", 2_000.0));

    ledger.observe_return("tmpl-a::inst-a", "n_0");
    ledger.observe_return("tmpl-a::inst-a", "n_1");
    ledger.observe_return("tmpl-b::inst-b", "n_0");
    ledger.observe_return("tmpl-c::inst-c", "n_0");

    assert_eq!(
        ledger.executed_node_ids(0),
        BTreeSet::from(["n_0".to_owned(), "n_1".to_owned()])
    );
    assert_eq!(
        ledger.executed_node_ids(1),
        BTreeSet::from(["n_0".to_owned()])
    );
    assert_eq!(
        ledger.lane_identity(0),
        Some(lane_identity("tmpl-a", "tmpl-a::inst-a", 1_000.0))
    );
    assert_eq!(ledger.registered_lanes(), vec![0, 1]);
    assert_eq!(ledger.registered_lanes().len(), 2);
}

#[test]
fn lane_frontier_excludes_cancelled_returns() {
    let sink = Rc::new(RecordingGraphPhaseProgressSink::default());
    let failures = Rc::new(GraphPhaseFailures::default());
    let outcome = Rc::new(RefCell::new(GraphWorkloadReport::default()));
    let lanes = Rc::new(GraphLaneLedger::default());
    lanes.register_lane(0, lane_identity("tmpl-a", "tmpl-a::inst-a", 1_000.0));
    let progress = GraphPhaseProgress::new(
        sink,
        failures.clone(),
        outcome,
        Rc::new(GraphMeasuredTraceCells::default()),
        lanes.clone(),
        false,
        Rc::new(RefCell::new(Vec::new())),
        DagChildTruncationLedger::default(),
        Rc::new(RefCell::new(None)),
    );
    admit_and_issue(&progress, "tmpl-a::inst-a", 3);
    let captured = Rc::new(RefCell::new(Vec::new()));
    let supplement = Rc::new(RefCell::new(GraphPhaseSupplement::new()));

    let feed = |node_id: &str, uuid: u128, canceled: bool, _at_ns: i64| {
        let mut record = graph_phase_record("tmpl-a::inst-a", canceled, canceled);
        record.uuid = Uuid::from_u128(uuid);
        ingest_graph_execution_event(
            &captured,
            &supplement,
            None,
            &progress,
            GraphEventCallbacks::default(),
            None,
            GraphExecutionEvent::NodeFinished {
                trace_id: "tmpl-a::inst-a".into(),
                node_id: Some(node_id.to_owned()),
                issue: None,
                finished: fixture_operation(&record),
            },
        );
        ingest_graph_execution_event(
            &captured,
            &supplement,
            None,
            &progress,
            GraphEventCallbacks::default(),
            None,
            GraphExecutionEvent::Record {
                trace_id: "tmpl-a::inst-a".into(),
                record: Box::new(record),
                node_id: Some(node_id.to_owned()),
                issue: None,
                provider_origin: None,
            },
        );
    };
    feed("n_0", 1, false, 5_000);
    feed("n_1", 2, false, 9_000);
    feed("n_2", 3, true, 20_000);

    assert!(failures.first().is_none());
    assert_eq!(
        lanes.executed_node_ids(0),
        BTreeSet::from(["n_0".to_owned(), "n_1".to_owned()])
    );
}

#[test]
fn lane_return_without_a_node_id_is_not_ledgered() {
    let sink = Rc::new(RecordingGraphPhaseProgressSink::default());
    let failures = Rc::new(GraphPhaseFailures::default());
    let outcome = Rc::new(RefCell::new(GraphWorkloadReport::default()));
    let lanes = Rc::new(GraphLaneLedger::default());
    lanes.register_lane(0, lane_identity("tmpl-a", "tmpl-a::inst-a", 0.0));
    let progress = GraphPhaseProgress::new(
        sink,
        failures,
        outcome,
        Rc::new(GraphMeasuredTraceCells::default()),
        lanes.clone(),
        false,
        Rc::new(RefCell::new(Vec::new())),
        DagChildTruncationLedger::default(),
        Rc::new(RefCell::new(None)),
    );
    admit_and_issue(&progress, "tmpl-a::inst-a", 1);
    let captured = Rc::new(RefCell::new(Vec::new()));
    let supplement = Rc::new(RefCell::new(GraphPhaseSupplement::new()));
    let record = graph_phase_record("tmpl-a::inst-a", false, false);
    ingest_graph_execution_event(
        &captured,
        &supplement,
        None,
        &progress,
        GraphEventCallbacks::default(),
        None,
        GraphExecutionEvent::NodeFinished {
            trace_id: "tmpl-a::inst-a".into(),
            node_id: None,
            issue: None,
            finished: fixture_operation(&record),
        },
    );
    ingest_graph_execution_event(
        &captured,
        &supplement,
        None,
        &progress,
        GraphEventCallbacks::default(),
        None,
        GraphExecutionEvent::Record {
            trace_id: "tmpl-a::inst-a".into(),
            record: Box::new(record),
            node_id: None,
            issue: None,
            provider_origin: None,
        },
    );
    assert!(lanes.executed_node_ids(0).is_empty());
}

#[test]
fn graph_record_correlation_does_not_replace_execution_trace_identity() {
    let sink = Rc::new(RecordingGraphPhaseProgressSink::default());
    let failures = Rc::new(GraphPhaseFailures::default());
    let outcome = Rc::new(RefCell::new(GraphWorkloadReport::default()));
    let lanes = Rc::new(GraphLaneLedger::default());
    lanes.register_lane(0, lane_identity("tmpl-a", "tmpl-a::inst-a", 0.0));
    let progress = GraphPhaseProgress::new(
        sink,
        failures.clone(),
        outcome,
        Rc::new(GraphMeasuredTraceCells::default()),
        lanes.clone(),
        false,
        Rc::new(RefCell::new(Vec::new())),
        DagChildTruncationLedger::default(),
        Rc::new(RefCell::new(None)),
    );
    admit_and_issue(&progress, "tmpl-a::inst-a", 1);
    let captured = Rc::new(RefCell::new(Vec::new()));
    let supplement = Rc::new(RefCell::new(GraphPhaseSupplement::new()));
    let record = graph_phase_record("tmpl-a::inst-a:node-a", false, false);
    ingest_graph_execution_event(
        &captured,
        &supplement,
        None,
        &progress,
        GraphEventCallbacks::default(),
        None,
        GraphExecutionEvent::NodeFinished {
            trace_id: "tmpl-a::inst-a".into(),
            node_id: Some("node-a".into()),
            issue: None,
            finished: fixture_operation(&record),
        },
    );
    ingest_graph_execution_event(
        &captured,
        &supplement,
        None,
        &progress,
        GraphEventCallbacks::default(),
        None,
        GraphExecutionEvent::Record {
            trace_id: "tmpl-a::inst-a".into(),
            record: Box::new(record),
            node_id: Some("node-a".into()),
            issue: None,
            provider_origin: None,
        },
    );

    assert!(failures.first().is_none());
    assert_eq!(
        lanes.executed_node_ids(0),
        BTreeSet::from(["node-a".to_owned()])
    );
    assert_eq!(
        captured.borrow()[0].record.x_correlation_id,
        "tmpl-a::inst-a:node-a"
    );
}

#[test]
fn trajectory_warmup_failed_error_downcasts_to_execution_stage_failure() {
    let error = trajectory_warmup_failed_error(&["trace-a".to_owned(), "trace-b".to_owned()]);
    let failure = error
        .downcast_ref::<PreparedRunFailure>()
        .expect("structured warmup failure");
    assert_eq!(failure.stage, FailureStageV2::Execution);
    assert_eq!(failure.code, "trajectory_warmup_failed");
    assert!(failure.message.contains("trace-a"));
    assert!(failure.message.contains("trace-b"));
    assert!(failure.message.contains("2 trace(s)"));
}

#[test]
fn pressure_lane_count_applies_bounds() {
    assert_eq!(pressure_resolve_lane_count(8, 2, None, true), 8);
    assert_eq!(pressure_resolve_lane_count(8, 2, Some(3), true), 3);
    assert_eq!(pressure_resolve_lane_count(8, 2, None, false), 2);
    assert_eq!(pressure_resolve_lane_count(0, 0, None, true), 1);
}

#[test]
fn pressure_draw_index_is_sequential_wrap() {
    let draw = PermutationDraw::sequential();
    assert_eq!(draw.index(0, 3), 0);
    assert_eq!(draw.index(2, 3), 2);
    assert_eq!(draw.index(3, 3), 0);
    assert_eq!(draw.index(7, 3), 1);
    assert_eq!(draw.index(5, 0), 0);
}

#[test]
fn pressure_pass0_lanes_skip_empty_and_report_cursor() {
    let mut empty = pressure_one_node_plan("b");
    Arc::make_mut(&mut empty.graph.nodes).clear();
    let templates = vec![
        PressureTemplate {
            plan: pressure_one_node_plan("a"),
            template_id: "a".into(),
            template_occurrence: 0,
            t_star_us: 0.0,
            duration_us: 0.0,
            original_plan: pressure_one_node_plan("a"),
        },
        PressureTemplate {
            plan: empty,
            template_id: "b".into(),
            template_occurrence: 0,
            t_star_us: 0.0,
            duration_us: 0.0,
            original_plan: pressure_one_node_plan("b"),
        },
        PressureTemplate {
            plan: pressure_one_node_plan("c"),
            template_id: "c".into(),
            template_occurrence: 0,
            t_star_us: 0.0,
            duration_us: 0.0,
            original_plan: pressure_one_node_plan("c"),
        },
    ];
    let window = TStarWindow::default();
    let draw = PressureDraw::from_window(window);
    let cache: RefCell<HashMap<(usize, u64), GraphTracePlan>> = RefCell::new(HashMap::new());
    let (pass0, cursor) = pressure_resolve_pass0_lanes(&templates, 2, &draw, window, &cache);
    assert_eq!(pass0, vec![0, 2]);
    assert_eq!(cursor, 3);
}

#[test]
fn pressure_draw_sequential_default_is_byte_unchanged() {
    let draw = PressureDraw::from_window(TStarWindow::default());
    for x in 0u64..20 {
        for total in 1usize..7 {
            assert_eq!(draw.index(x, total), (x % total as u64) as usize);
        }
    }
    assert_eq!(draw.index(5, 0), 0);
}

#[test]
fn pressure_draw_shuffle_matches_reference_and_covers_each_pass() {
    let window = TStarWindow {
        start_min_ratio: 0.0,
        start_max_ratio: 0.0,
        random_seed: 0,
        run_random_seed: 0,
        sampling_strategy: GraphSamplingStrategy::Shuffle,
    };
    let draw = PressureDraw::from_window(window);
    let reference = PermutationDraw::shuffle(sampler_shuffle_seed(0));
    let total = 8usize;
    for pass in 0u64..3 {
        let mut seen = Vec::new();
        for offset in 0..total as u64 {
            let x = pass * total as u64 + offset;
            let idx = draw.index(x, total);
            assert_eq!(idx, reference.index(x, total));
            seen.push(idx);
        }
        seen.sort_unstable();
        assert_eq!(seen, (0..total).collect::<Vec<_>>(), "pass {pass} coverage");
    }
}

#[test]
fn pressure_draw_random_is_with_replacement_and_distinct_from_shuffle() {
    let root = 42u64;
    let shuffle_window = TStarWindow {
        run_random_seed: root,
        sampling_strategy: GraphSamplingStrategy::Shuffle,
        ..Default::default()
    };
    let random_window = TStarWindow {
        run_random_seed: root,
        sampling_strategy: GraphSamplingStrategy::Random,
        ..Default::default()
    };
    let shuffle_draw = PressureDraw::from_window(shuffle_window);
    let random_draw = PressureDraw::from_window(random_window);
    let reference = PermutationDraw::random(sampler_random_seed(root));
    let total = 8usize;
    let mut diverged = false;
    for x in 0u64..20 {
        assert_eq!(random_draw.index(x, total), reference.index(x, total));
        if random_draw.index(x, total) != shuffle_draw.index(x, total) {
            diverged = true;
        }
    }
    assert!(
        diverged,
        "random must diverge from shuffle (with replacement)"
    );
}

#[test]
fn sample_lane_tstar_salts_higher_lanes_and_keeps_lane0_and_default_identity() {
    let window = TStarWindow {
        start_min_ratio: 0.2,
        start_max_ratio: 0.8,
        random_seed: 0,
        ..Default::default()
    };
    let sampler = WindowTStarSampler {
        start_min_ratio: window.start_min_ratio,
        start_max_ratio: window.start_max_ratio,
        random_seed: window.random_seed,
    };
    let duration_us = 1_000.0;
    let lane0_expected = sampler.sample_t_star("t", 0, duration_us);
    let template = PressureTemplate {
        plan: pressure_one_node_plan("t"),
        template_id: "t".into(),
        template_occurrence: 0,
        t_star_us: lane0_expected,
        duration_us,
        original_plan: pressure_one_node_plan("t"),
    };

    assert_eq!(sample_lane_tstar(&template, 0, window), lane0_expected);
    let lane1 = sample_lane_tstar(&template, 1, window);
    let lane2 = sample_lane_tstar(&template, 2, window);
    assert_eq!(lane1, sampler.sample_t_star("t", 1, duration_us));
    assert_eq!(lane2, sampler.sample_t_star("t", 2, duration_us));
    assert_ne!(lane1, lane0_expected, "lane 1 must not reuse lane 0's t*");
    assert_ne!(lane2, lane1, "distinct lanes must draw distinct t*");

    let default_window = TStarWindow::default();
    let default_template = PressureTemplate {
        plan: pressure_one_node_plan("t"),
        template_id: "t".into(),
        template_occurrence: 0,
        t_star_us: 0.0,
        duration_us,
        original_plan: pressure_one_node_plan("t"),
    };
    for lane in 0..3u64 {
        assert_eq!(
            sample_lane_tstar(&default_template, lane, default_window),
            0.0,
            "default window lane {lane} must stay at t*=0"
        );
    }
}

fn tstar_chain_pressure_template(window: TStarWindow) -> PressureTemplate {
    let original = tstar_chain_plan().remove(0);
    let lane0_t_star = sample_plan_tstar(&original, window);
    let parsed = single_trace_parsed(&original);
    let warmup = rewrite_for_warmup(&parsed, lane0_t_star);
    PressureTemplate {
        plan: GraphTracePlan {
            graph: warmup.graph,
            trace: original.trace.clone(),
            arrival_offset_ns: original.arrival_offset_ns,
        },
        template_id: original.trace.id.clone(),
        template_occurrence: 0,
        t_star_us: lane0_t_star,
        duration_us: plan_trace_duration_us(&original),
        original_plan: original,
    }
}

#[test]
fn pressure_plan_for_lane_reprimes_higher_lanes_at_their_own_tstar() {
    let window = TStarWindow {
        start_min_ratio: 0.2,
        start_max_ratio: 0.8,
        random_seed: 0,
        ..Default::default()
    };
    let template = tstar_chain_pressure_template(window);
    let templates = vec![template.clone()];
    let cache: RefCell<HashMap<(usize, u64), GraphTracePlan>> = RefCell::new(HashMap::new());

    let lane0 = pressure_plan_for_lane(&templates, 0, 0, template.t_star_us, window, &cache);
    assert_eq!(plan_node_ids(&lane0), plan_node_ids(&template.plan));
    assert_eq!(lane0.graph.edges.len(), template.plan.graph.edges.len());
    assert!(cache.borrow().is_empty(), "lane 0 must not cache a rewrite");

    let lane1_t_star = sample_lane_tstar(&template, 1, window);
    let expected = GraphTracePlan {
        graph: rewrite_for_warmup(&single_trace_parsed(&template.original_plan), lane1_t_star)
            .graph,
        trace: template.original_plan.trace.clone(),
        arrival_offset_ns: template.original_plan.arrival_offset_ns,
    };
    let lane1 = pressure_plan_for_lane(&templates, 0, 1, lane1_t_star, window, &cache);
    assert_eq!(plan_node_ids(&lane1), plan_node_ids(&expected));
    assert_eq!(lane1.graph.edges.len(), expected.graph.edges.len());
    assert_eq!(cache.borrow().len(), 1);
    let lane1_again = pressure_plan_for_lane(&templates, 0, 1, lane1_t_star, window, &cache);
    assert_eq!(plan_node_ids(&lane1_again), plan_node_ids(&lane1));
    assert_eq!(cache.borrow().len(), 1, "repeat pass must reuse the cache");

    let lane0_nodes = plan_node_ids(&lane0);
    let diverged = (1..32u64).any(|lane| {
        let t = sample_lane_tstar(&template, lane, window);
        let plan = pressure_plan_for_lane(&templates, 0, lane, t, window, &cache);
        plan_node_ids(&plan) != lane0_nodes
    });
    assert!(
        diverged,
        "no higher lane primed a boundary set distinct from lane 0"
    );
}

/// A quota recycle's first post-primer instance replays the lane's post-`t*`
/// remainder; every later recycle draws the fresh full trajectory at origin
/// 0 — the oracle's fresh-root recycle draw (`_dispatch_recycled_on_lane`).
/// Replaying the remainder on every recycle re-sent its leading turn and left
/// the lane's frontier a turn later.
#[test]
fn quota_recycle_plan_keeps_the_first_remainder_then_draws_fresh_full() {
    let window = TStarWindow {
        start_min_ratio: 0.25,
        start_max_ratio: 0.25,
        random_seed: 0,
        ..Default::default()
    };
    let template = tstar_chain_pressure_template(window);
    let lane_t_star_us = sample_lane_tstar(&template, 0, window);
    assert!(
        lane_t_star_us > 0.0,
        "the fixture must chop at a real nonzero t*"
    );

    // First post-primer recycle: the post-t* remainder, keeping the lane's
    // own replay origin.
    let (first, first_origin) = quota_recycle_plan(&template, lane_t_star_us, false);
    assert_eq!(
        plan_node_ids(&first),
        vec!["n_1".to_owned(), "n_2".to_owned()]
    );
    assert_eq!(first_origin, lane_t_star_us);

    // Later recycles: the full original trajectory, replayed from turn 0.
    let (later, later_origin) = quota_recycle_plan(&template, lane_t_star_us, true);
    assert_eq!(
        plan_node_ids(&later),
        vec!["n_0".to_owned(), "n_1".to_owned(), "n_2".to_owned()]
    );
    assert_eq!(later_origin, 0.0);
}

#[test]
fn pressure_plan_for_lane_default_window_is_lane0_for_every_lane() {
    let window = TStarWindow::default();
    let template = tstar_chain_pressure_template(window);
    let templates = vec![template.clone()];
    let cache: RefCell<HashMap<(usize, u64), GraphTracePlan>> = RefCell::new(HashMap::new());
    for lane in 0..5u64 {
        let t = sample_lane_tstar(&template, lane, window);
        let plan = pressure_plan_for_lane(&templates, 0, lane, t, window, &cache);
        assert_eq!(
            plan_node_ids(&plan),
            plan_node_ids(&template.plan),
            "default window lane {lane} must reuse the prebuilt lane-0 graph"
        );
        assert_eq!(plan.graph.edges.len(), template.plan.graph.edges.len());
    }
    assert!(
        cache.borrow().is_empty(),
        "default window must never cache a per-lane rewrite"
    );
}

fn pressure_template_for(original: GraphTracePlan, window: TStarWindow) -> PressureTemplate {
    let lane0_t_star = sample_plan_tstar(&original, window);
    let parsed = single_trace_parsed(&original);
    let warmup = rewrite_for_warmup(&parsed, lane0_t_star);
    PressureTemplate {
        plan: GraphTracePlan {
            graph: warmup.graph,
            trace: original.trace.clone(),
            arrival_offset_ns: original.arrival_offset_ns,
        },
        template_id: original.trace.id.clone(),
        template_occurrence: 0,
        t_star_us: lane0_t_star,
        duration_us: plan_trace_duration_us(&original),
        original_plan: original,
    }
}

#[test]
fn pressure_resolve_pass0_judges_spawnability_at_each_lane_tstar() {
    let base = |seed| TStarWindow {
        start_min_ratio: 0.1,
        start_max_ratio: 0.9,
        random_seed: seed,
        ..Default::default()
    };
    let empty_at = |template: &PressureTemplate, lane: u64, window: TStarWindow| -> bool {
        let cache: RefCell<HashMap<(usize, u64), GraphTracePlan>> = RefCell::new(HashMap::new());
        let templates = std::slice::from_ref(template);
        let t = sample_lane_tstar(template, lane, window);
        pressure_plan_for_lane(templates, 0, lane, t, window, &cache)
            .graph
            .nodes
            .is_empty()
    };
    let seed = (0u64..10_000)
        .find(|&s| {
            let w = base(s);
            let template = pressure_template_for(two_turn_chain_plan(), w);
            !empty_at(&template, 0, w) && empty_at(&template, 1, w)
        })
        .expect("a base seed with lane 0 spawnable but lane 1 empty must exist");
    let window = base(seed);
    let templates = vec![pressure_template_for(two_turn_chain_plan(), window)];
    let cache: RefCell<HashMap<(usize, u64), GraphTracePlan>> = RefCell::new(HashMap::new());
    let draw = PressureDraw::from_window(window);
    let (pass0, cursor) = pressure_resolve_pass0_lanes(&templates, 2, &draw, window, &cache);

    assert_eq!(
        pass0,
        vec![0],
        "empty-at-lane-1 template must not fill lane 1"
    );
    assert_eq!(cursor, 3);
    for (lane, &idx) in pass0.iter().enumerate() {
        let l = lane as u64;
        let t = sample_lane_tstar(&templates[idx], l, window);
        assert!(
            !pressure_plan_for_lane(&templates, idx, l, t, window, &cache)
                .graph
                .nodes
                .is_empty(),
            "lane {l} assigned a template it dispatches empty at"
        );
    }
}

#[test]
fn pressure_resolve_pass0_default_window_is_byte_unchanged() {
    let mut empty = pressure_one_node_plan("b");
    Arc::make_mut(&mut empty.graph.nodes).clear();
    let templates = vec![
        PressureTemplate {
            plan: pressure_one_node_plan("a"),
            template_id: "a".into(),
            template_occurrence: 0,
            t_star_us: 0.0,
            duration_us: 0.0,
            original_plan: pressure_one_node_plan("a"),
        },
        PressureTemplate {
            plan: empty,
            template_id: "b".into(),
            template_occurrence: 0,
            t_star_us: 0.0,
            duration_us: 0.0,
            original_plan: pressure_one_node_plan("b"),
        },
        PressureTemplate {
            plan: pressure_one_node_plan("c"),
            template_id: "c".into(),
            template_occurrence: 0,
            t_star_us: 0.0,
            duration_us: 0.0,
            original_plan: pressure_one_node_plan("c"),
        },
    ];
    let window = TStarWindow::default();
    let draw = PressureDraw::from_window(window);
    let cache: RefCell<HashMap<(usize, u64), GraphTracePlan>> = RefCell::new(HashMap::new());
    let (pass0, cursor) = pressure_resolve_pass0_lanes(&templates, 2, &draw, window, &cache);
    assert_eq!(pass0, vec![0, 2]);
    assert_eq!(cursor, 3);
    assert!(cache.borrow().is_empty(), "default window must not cache");
}

#[test]
fn profiling_plan_for_lane_chops_higher_lanes_at_their_own_tstar() {
    let window = TStarWindow {
        start_min_ratio: 0.2,
        start_max_ratio: 0.8,
        random_seed: 0,
        ..Default::default()
    };
    let original = tstar_chain_plan().remove(0);
    let originals = vec![original.clone()];
    let lane0_t = sample_plan_tstar(&original, window);
    let split = vec![GraphTracePlan {
        graph: chop_trie_at_tstar(&single_trace_parsed(&original), lane0_t).graph,
        trace: original.trace.clone(),
        arrival_offset_ns: original.arrival_offset_ns,
    }];
    let cache: RefCell<HashMap<(usize, u64), GraphTracePlan>> = RefCell::new(HashMap::new());

    let lane0 = profiling_plan_for_lane(&originals, &split, 0, 0, window, &cache);
    assert_eq!(plan_node_ids(&lane0), plan_node_ids(&split[0]));
    assert!(cache.borrow().is_empty(), "lane 0 must not cache a chop");

    let lane1_t = profiling_sample_lane_tstar(&original, 1, window);
    assert_eq!(
        lane1_t,
        sample_lane_tstar(&pressure_template_for(original.clone(), window), 1, window),
        "profiling and warmup lane t* must agree for the same (template, lane)"
    );
    let expected = chop_trie_at_tstar(&single_trace_parsed(&original), lane1_t).graph;
    let lane1 = profiling_plan_for_lane(&originals, &split, 0, 1, window, &cache);
    assert_eq!(
        plan_node_ids(&lane1),
        expected.nodes.keys().cloned().collect::<Vec<_>>()
    );
    assert_eq!(cache.borrow().len(), 1);
    let lane1_again = profiling_plan_for_lane(&originals, &split, 0, 1, window, &cache);
    assert_eq!(plan_node_ids(&lane1_again), plan_node_ids(&lane1));
    assert_eq!(cache.borrow().len(), 1, "repeat pass must reuse the cache");

    let lane0_nodes = plan_node_ids(&lane0);
    let diverged = (1..32u64).any(|lane| {
        let plan = profiling_plan_for_lane(&originals, &split, 0, lane, window, &cache);
        plan_node_ids(&plan) != lane0_nodes
    });
    assert!(
        diverged,
        "no higher profiling lane chopped a distinct frontier"
    );
}

#[test]
fn profiling_plan_for_lane_default_window_is_lane0_split_for_every_lane() {
    let window = TStarWindow::default();
    let original = tstar_chain_plan().remove(0);
    let originals = vec![original.clone()];
    let split = apply_tstar_split(&originals, &named_concurrency_phase("profiling"), window);
    let cache: RefCell<HashMap<(usize, u64), GraphTracePlan>> = RefCell::new(HashMap::new());
    for lane in 0..5u64 {
        let plan = profiling_plan_for_lane(&originals, &split, 0, lane, window, &cache);
        assert_eq!(
            plan_node_ids(&plan),
            plan_node_ids(&split[0]),
            "default window lane {lane} must reuse the lane-0 split"
        );
    }
    assert!(
        cache.borrow().is_empty(),
        "default window must never cache a per-lane chop"
    );
}

struct RecycleClockPlacement {
    clock: Rc<dyn aiperf_core::clock::Clock>,
    per_trace_ns: i64,
    dispatched: Rc<RefCell<Vec<String>>>,
}

#[async_trait::async_trait(?Send)]
impl crate::graph::execution::TracePlacement for RecycleClockPlacement {
    async fn execute_trace(
        &self,
        plan: GraphTraceProgram,
        cancellation: Option<crate::graph::execution::TraceCancellation>,
    ) -> Result<TraceCompletion, TraceError> {
        assert!(
            cancellation.is_none(),
            "test backend does not support trace-local cancellation"
        );
        self.dispatched
            .borrow_mut()
            .push(plan.profiling.trace.id.clone());
        self.clock.clone().sleep(self.per_trace_ns).await;
        Ok(TraceCompletion::Exhausted)
    }
    async fn finish_trace_reports(
        &self,
        _trace_id: &str,
        execution: Result<TraceCompletion, TraceError>,
    ) -> crate::graph::execution::TraceFinalization {
        // These clock-only fixtures own no deferred report work.
        crate::graph::execution::TraceFinalization::reportless(execution)
    }
}

#[test]
fn pressure_recycle_recycles_beyond_one_corpus_pass_and_registers_lanes() {
    let sim = Rc::new(aiperf_core::clock::SimClock::new());
    let clock: Rc<dyn aiperf_core::clock::Clock> = sim.clone();
    let dispatched = Rc::new(RefCell::new(Vec::new()));
    let placement: Rc<dyn crate::graph::execution::TracePlacement> =
        Rc::new(RecycleClockPlacement {
            clock: clock.clone(),
            per_trace_ns: 40,
            dispatched: dispatched.clone(),
        });
    let sink = Rc::new(RecordingGraphPhaseProgressSink::default());
    let failures = Rc::new(GraphPhaseFailures::default());
    let ledger = Rc::new(GraphLaneLedger::default());
    let progress = Rc::new(GraphPhaseProgress::new(
        sink,
        failures,
        Rc::new(RefCell::new(GraphWorkloadReport::default())),
        Rc::new(GraphMeasuredTraceCells::default()),
        ledger.clone(),
        true,
        Rc::new(RefCell::new(Vec::new())),
        DagChildTruncationLedger::default(),
        Rc::new(RefCell::new(None)),
    ));
    let templates = Rc::new(vec![
        PressureTemplate {
            plan: pressure_one_node_plan("a"),
            template_id: "a".into(),
            template_occurrence: 0,
            t_star_us: 0.0,
            duration_us: 0.0,
            original_plan: pressure_one_node_plan("a"),
        },
        PressureTemplate {
            plan: pressure_one_node_plan("b"),
            template_id: "b".into(),
            template_occurrence: 0,
            t_star_us: 0.0,
            duration_us: 0.0,
            original_plan: pressure_one_node_plan("b"),
        },
    ]);
    let recycle = Rc::new(GraphPressureRecycle {
        prepared: PreparedPressureRecycle {
            identity_scope: aiperf_core::dispatch::identity::IdentityScope::local_declared(
                "test-pressure",
            ),
            templates,
            duration_ns: 100,
            lane_target: 2,
            session_limit: None,
            recycle_bounded: false,
            t_star: TStarWindow::default(),
            prime_once: false,
            requests_per_lane: None,
            trace_instances: GraphTraceInstanceSequence::default(),
        },
        clock: clock.clone(),
        placement,
        progress,
        cancelled: Rc::new(Cell::new(false)),
        cancel_notify: Rc::new(Notify::new()),
        pressure_lane_count: Cell::new(0),
        lane_tasks: RefCell::new(tokio::task::JoinSet::new()),
        trace_reports: Rc::new(RefCell::new(BTreeMap::new())),
    });
    let run_recycle = recycle.clone();
    let outcome = aiperf_core::clock::drive_sim(sim, move |_handle| async move {
        run_recycle.run().await;
    });
    assert!(!outcome.deadlocked);

    assert!(
        ledger.corpus_cursor() > 2,
        "corpus cursor {} did not advance past the 2-template corpus",
        ledger.corpus_cursor()
    );
    assert!(
        dispatched.borrow().len() > 2,
        "only {} instances dispatched; expected recycle beyond one pass",
        dispatched.borrow().len()
    );
    assert_eq!(ledger.registered_lanes(), vec![0, 1]);
    assert!(
        dispatched
            .borrow()
            .iter()
            .all(|id| id.starts_with("a::") || id.starts_with("b::"))
    );
}

#[test]
fn session_bounded_pressure_recycle_stops_after_one_root_per_template() {
    // Random replacement draws can repeat a root and skip another, which is why
    // `sessions: all` refuses that strategy outright; this proof covers the two
    // strategies a full pass admits.
    for sampling_strategy in [
        GraphSamplingStrategy::Sequential,
        GraphSamplingStrategy::Shuffle,
    ] {
        for session_limit in [1usize, 2] {
            let templates = ["a", "b"]
                .iter()
                .map(|id| PressureTemplate {
                    plan: pressure_one_node_plan(id),
                    template_id: (*id).into(),
                    template_occurrence: 0,
                    t_star_us: 0.0,
                    duration_us: 0.0,
                    original_plan: pressure_one_node_plan(id),
                })
                .collect::<Vec<_>>();
            let prepared = PreparedPressureRecycle {
                identity_scope: aiperf_core::dispatch::identity::IdentityScope::local_declared(
                    "test-full-pass-pressure",
                ),
                templates: Rc::new(templates),
                duration_ns: 1_000,
                lane_target: session_limit,
                session_limit: Some(session_limit as u64),
                recycle_bounded: true,
                t_star: TStarWindow {
                    sampling_strategy,
                    ..TStarWindow::default()
                },
                prime_once: false,
                requests_per_lane: None,
                trace_instances: GraphTraceInstanceSequence::default(),
            };
            let set = plan_pressure_lanes(&prepared)
                .expect("the lane set resolves")
                .expect("two templates produce a lane set");
            // Lanes issue concurrently in production, so step them round-robin:
            // a shared session budget must let each lane take its own root
            // rather than one lane draining the budget before its siblings run.
            let mut dispatched = Vec::new();
            let mut drivers = set.drivers;
            let mut progressed = true;
            while progressed {
                progressed = false;
                for driver in &mut drivers {
                    match driver.next_step(false).expect("a lane decision") {
                        PressureLaneStep::Dispatch(dispatch) => {
                            progressed = true;
                            dispatched.push(dispatch.program.profiling.trace.id.clone());
                            driver.observe_result(
                                PressureLaneReturn::Completed,
                                1,
                                0,
                                1_000,
                                false,
                            );
                        }
                        PressureLaneStep::Retry => progressed = true,
                        PressureLaneStep::Finished => {}
                    }
                }
            }
            assert_eq!(
                dispatched.len(),
                session_limit,
                "{sampling_strategy:?}: {dispatched:?}"
            );
            let roots = dispatched
                .iter()
                .map(|id| id.split("::").next().unwrap().to_owned())
                .collect::<BTreeSet<_>>();
            assert_eq!(roots.len(), session_limit);
            if session_limit == 2 {
                assert_eq!(roots, BTreeSet::from(["a".to_owned(), "b".to_owned()]));
            }
        }
    }
}

/// Same source and lane histories, with the two lanes settling at different rates.
struct LaneOrderPlacement {
    clock: Rc<dyn Clock>,
    ledger: Rc<GraphLaneLedger>,
    per_lane_ns: [i64; 2],
    ids: Rc<RefCell<[Vec<String>; 2]>>,
}

#[async_trait::async_trait(?Send)]
impl TracePlacement for LaneOrderPlacement {
    async fn execute_trace(
        &self,
        plan: GraphTraceProgram,
        _: Option<crate::graph::execution::TraceCancellation>,
    ) -> Result<TraceCompletion, TraceError> {
        let id = plan.profiling.trace.id;
        let lane = (0..2)
            .find(|&lane| {
                self.ledger
                    .lane_identity(lane as u64)
                    .is_some_and(|identity| identity.instance_id == id)
            })
            .unwrap();
        self.ids.borrow_mut()[lane].push(id);
        self.clock.clone().sleep(self.per_lane_ns[lane]).await;
        Ok(TraceCompletion::Exhausted)
    }

    async fn finish_trace_reports(
        &self,
        _: &str,
        execution: Result<TraceCompletion, TraceError>,
    ) -> crate::graph::execution::TraceFinalization {
        crate::graph::execution::TraceFinalization::reportless(execution)
    }
}

fn pressure_ids_with_lane_delays(
    per_lane_ns: [i64; 2],
    partition: ModuloWorkerGroupPartition,
) -> [Vec<String>; 2] {
    let sim = Rc::new(aiperf_core::clock::SimClock::new());
    let clock: Rc<dyn Clock> = sim.clone();
    let ledger = Rc::new(GraphLaneLedger::default());
    let ids = Rc::new(RefCell::new([Vec::new(), Vec::new()]));
    let placement = Rc::new(LaneOrderPlacement {
        clock: clock.clone(),
        ledger: ledger.clone(),
        per_lane_ns,
        ids: ids.clone(),
    });
    let progress = Rc::new(GraphPhaseProgress::new(
        Rc::new(RecordingGraphPhaseProgressSink::default()),
        Rc::new(GraphPhaseFailures::default()),
        Rc::new(RefCell::new(GraphWorkloadReport::default())),
        Rc::new(GraphMeasuredTraceCells::default()),
        ledger,
        true,
        Rc::new(RefCell::new(Vec::new())),
        DagChildTruncationLedger::default(),
        Rc::new(RefCell::new(None)),
    ));
    let recycle = Rc::new(GraphPressureRecycle {
        prepared: PreparedPressureRecycle {
            identity_scope: aiperf_core::dispatch::identity::IdentityScope {
                lane: aiperf_core::dispatch::identity::absolute_lane(
                    partition.worker_group_id(),
                    0,
                ),
                ..aiperf_core::dispatch::identity::IdentityScope::local_declared("lane-order")
            },
            templates: Rc::new(vec![PressureTemplate {
                plan: pressure_one_node_plan("root"),
                template_id: "root".into(),
                template_occurrence: 0,
                t_star_us: 0.0,
                duration_us: 0.0,
                original_plan: pressure_one_node_plan("root"),
            }]),
            duration_ns: 100,
            lane_target: 2,
            session_limit: None,
            recycle_bounded: true,
            t_star: TStarWindow::default(),
            prime_once: false,
            requests_per_lane: None,
            trace_instances: trace_instance_sequence_for_partition(Some(partition)).unwrap(),
        },
        clock,
        placement,
        progress,
        cancelled: Rc::new(Cell::new(false)),
        cancel_notify: Rc::new(Notify::new()),
        pressure_lane_count: Cell::new(0),
        lane_tasks: RefCell::new(tokio::task::JoinSet::new()),
        trace_reports: Rc::new(RefCell::new(BTreeMap::new())),
    });
    let outcome = aiperf_core::clock::drive_sim(sim, move |_| async move {
        recycle.run().await;
    });
    assert!(!outcome.deadlocked);
    ids.borrow().clone()
}

#[test]
fn pressure_lane_generations_do_not_depend_on_other_lane_completion_order() {
    let first = pressure_ids_with_lane_delays([30, 40], ModuloWorkerGroupPartition::direct());
    let swapped = pressure_ids_with_lane_delays([40, 30], ModuloWorkerGroupPartition::direct());
    for lane in 0..2 {
        assert!(first[lane].len() >= 3 && swapped[lane].len() >= 3);
        assert_eq!(
            first[lane][..3],
            swapped[lane][..3],
            "same template/lane/generation must keep its own identity"
        );
    }
}

#[test]
fn pressure_recycle_group_lanes_keep_disjoint_stable_generation_prefixes() {
    let mut all_ids = BTreeSet::new();
    for group in 0..3 {
        let partition = ModuloWorkerGroupPartition::new(group, 3).unwrap();
        let first = pressure_ids_with_lane_delays([30, 40], partition);
        let swapped = pressure_ids_with_lane_delays([40, 30], partition);
        for lane in 0..2 {
            assert_eq!(first[lane][..3], swapped[lane][..3]);
            for (generation, id) in first[lane].iter().enumerate() {
                let ordinal = (generation * 2 + lane) * 3 + group as usize;
                assert!(id.ends_with(&format!("::instance-{ordinal}")), "{id}");
                assert!(
                    all_ids.insert(id.clone()),
                    "group/lane identity reused {id}"
                );
            }
        }
    }
}

/// A placement that records dispatch instants and, once the cancel latch is
/// tripped, cuts the in-flight trace the way `cancel_inflight` does.
struct DeadlinePlacement {
    clock: Rc<dyn aiperf_core::clock::Clock>,
    per_trace_ns: i64,
    cancelled: Rc<Cell<bool>>,
    /// Clock instant at which each trace was admitted.
    starts: Rc<RefCell<Vec<i64>>>,
}

#[async_trait::async_trait(?Send)]
impl crate::graph::execution::TracePlacement for DeadlinePlacement {
    async fn execute_trace(
        &self,
        _plan: GraphTraceProgram,
        cancellation: Option<crate::graph::execution::TraceCancellation>,
    ) -> Result<TraceCompletion, TraceError> {
        assert!(
            cancellation.is_none(),
            "test backend does not support trace-local cancellation"
        );
        self.starts.borrow_mut().push(self.clock.now_ns());
        self.clock.clone().sleep(self.per_trace_ns).await;
        if self.cancelled.get() {
            return Err(TraceError::Cancelled("cut in flight".into()));
        }
        Ok(TraceCompletion::Exhausted)
    }
    async fn finish_trace_reports(
        &self,
        _trace_id: &str,
        execution: Result<TraceCompletion, TraceError>,
    ) -> crate::graph::execution::TraceFinalization {
        // These clock-only fixtures own no deferred report work.
        crate::graph::execution::TraceFinalization::reportless(execution)
    }
}

fn deadline_recycle(
    clock: Rc<dyn aiperf_core::clock::Clock>,
    placement: Rc<dyn crate::graph::execution::TracePlacement>,
    cancelled: Rc<Cell<bool>>,
    duration_ns: i64,
) -> Rc<GraphPressureRecycle> {
    let progress = Rc::new(GraphPhaseProgress::new(
        Rc::new(RecordingGraphPhaseProgressSink::default()),
        Rc::new(GraphPhaseFailures::default()),
        Rc::new(RefCell::new(GraphWorkloadReport::default())),
        Rc::new(GraphMeasuredTraceCells::default()),
        Rc::new(GraphLaneLedger::default()),
        true,
        Rc::new(RefCell::new(Vec::new())),
        DagChildTruncationLedger::default(),
        Rc::new(RefCell::new(None)),
    ));
    Rc::new(GraphPressureRecycle {
        prepared: PreparedPressureRecycle {
            identity_scope: aiperf_core::dispatch::identity::IdentityScope::local_declared(
                "test-pressure",
            ),
            templates: Rc::new(vec![PressureTemplate {
                plan: pressure_one_node_plan("a"),
                template_id: "a".into(),
                template_occurrence: 0,
                t_star_us: 0.0,
                duration_us: 0.0,
                original_plan: pressure_one_node_plan("a"),
            }]),
            duration_ns,
            lane_target: 1,
            session_limit: None,
            recycle_bounded: false,
            t_star: TStarWindow::default(),
            prime_once: false,
            requests_per_lane: None,
            trace_instances: GraphTraceInstanceSequence::default(),
        },
        clock,
        placement,
        progress,
        cancelled,
        cancel_notify: Rc::new(Notify::new()),
        pressure_lane_count: Cell::new(0),
        lane_tasks: RefCell::new(tokio::task::JoinSet::new()),
        trace_reports: Rc::new(RefCell::new(BTreeMap::new())),
    })
}

struct PressureReportReconciliation {
    reporting_fails: bool,
    retirement_fails: bool,
    finalized: Rc<Cell<usize>>,
}

#[async_trait::async_trait(?Send)]
impl TracePlacement for PressureReportReconciliation {
    async fn execute_trace(
        &self,
        _program: GraphTraceProgram,
        _cancellation: Option<crate::graph::execution::TraceCancellation>,
    ) -> Result<TraceCompletion, TraceError> {
        panic!("report reconciliation must not execute a trace again");
    }

    async fn finish_trace_reports(
        &self,
        _trace_id: &str,
        execution: Result<TraceCompletion, TraceError>,
    ) -> crate::graph::execution::TraceFinalization {
        self.finalized.set(self.finalized.get() + 1);
        crate::graph::execution::TraceFinalization {
            execution,
            reporting: if self.reporting_fails {
                Err(TraceError::Other(
                    "required report acceptance failed".into(),
                ))
            } else {
                Ok(())
            },
            retirement: if self.retirement_fails {
                Err(TraceError::Other(
                    "original owner retirement unknown".into(),
                ))
            } else {
                Ok(())
            },
        }
    }
}

#[test]
fn pressure_report_recovery_preserves_execution_and_both_finalization_failures() {
    let sim = Rc::new(aiperf_core::clock::SimClock::new());
    let clock = sim.clone();
    let outcome = sim.drive(Box::pin(async move {
        for original in [
            Ok(TraceCompletion::Exhausted),
            Err(TraceError::ProviderFailure),
            Err(TraceError::Cancelled("original cancellation".into())),
        ] {
            for reporting_fails in [false, true] {
                for retirement_fails in [false, true] {
                    let finalized = Rc::new(Cell::new(0));
                    let recycle = deadline_recycle(
                        clock.clone(),
                        Rc::new(PressureReportReconciliation {
                            reporting_fails,
                            retirement_fails,
                            finalized: finalized.clone(),
                        }),
                        Rc::new(Cell::new(false)),
                        100,
                    );
                    recycle.trace_reports.borrow_mut().extend([
                        ("first".into(), original.clone()),
                        ("second".into(), Ok(TraceCompletion::Exhausted)),
                    ]);
                    let result = recycle.stop_and_join_lanes().await;
                    assert_eq!(finalized.get(), 2, "every accepted receipt is reconciled");
                    assert!(recycle.trace_reports.borrow().is_empty());
                    if reporting_fails || retirement_fails {
                        let message = result.unwrap_err().to_string();
                        assert!(message.contains(&format!("operation={original:?}")));
                        assert_eq!(
                            message.contains("required report acceptance failed"),
                            reporting_fails
                        );
                        assert_eq!(
                            message.contains("original owner retirement unknown"),
                            retirement_fails
                        );
                    } else {
                        result.unwrap();
                    }
                }
            }
        }
    }));
    assert!(!outcome.deadlocked);
}

struct PressureLaneDropProbe {
    entered: Rc<Cell<usize>>,
    dropped: Rc<Cell<u64>>,
}

#[async_trait::async_trait(?Send)]
impl TracePlacement for PressureLaneDropProbe {
    async fn execute_trace(
        &self,
        _program: GraphTraceProgram,
        _cancellation: Option<crate::graph::execution::TraceCancellation>,
    ) -> Result<TraceCompletion, TraceError> {
        self.entered.set(self.entered.get() + 1);
        let _guard = PendingTraceGuard {
            dropped: self.dropped.clone(),
        };
        std::future::pending().await
    }

    async fn finish_trace_reports(
        &self,
        _trace_id: &str,
        execution: Result<TraceCompletion, TraceError>,
    ) -> crate::graph::execution::TraceFinalization {
        // These fixture operations publish synchronously and own no report tail.
        crate::graph::execution::TraceFinalization::reportless(execution)
    }
}

#[test]
fn sim_drive_pressure_lanes_are_joined_after_issuing_future_is_aborted() {
    let sim = Rc::new(aiperf_core::clock::SimClock::new());
    let entered = Rc::new(Cell::new(0));
    let dropped = Rc::new(Cell::new(0));
    let placement = Rc::new(PressureLaneDropProbe {
        entered: entered.clone(),
        dropped: dropped.clone(),
    });
    let weak_placement = Rc::downgrade(&placement);
    let recycle = deadline_recycle(sim.clone(), placement, Rc::new(Cell::new(false)), 100);
    let clock = sim.clone();
    let checked = Rc::new(Cell::new(false));
    let checked_in_body = checked.clone();
    let outcome = sim.clone().drive(Box::pin(async move {
        let run_recycle = recycle.clone();
        let issuing = tokio::task::spawn_local(async move { run_recycle.run().await });
        clock.sleep(1).await;
        assert_eq!(entered.get(), 1, "the lane must actually be running");
        issuing.abort();
        assert!(issuing.await.unwrap_err().is_cancelled());
        assert_eq!(
            dropped.get(),
            0,
            "dropping issuance alone does not reap the lane"
        );
        recycle.abort_lanes();
        recycle.stop_and_join_lanes().await.unwrap();
        assert_eq!(
            dropped.get(),
            1,
            "lane future must be gone before finalization continues"
        );
        assert!(recycle.lane_tasks.borrow().is_empty());
        drop(recycle);
        assert!(
            weak_placement.upgrade().is_none(),
            "no lane retains the placement"
        );
        checked_in_body.set(true);
    }));
    assert!(!outcome.deadlocked);
    assert!(checked.get());
    assert_eq!(sim.now_ns(), 1, "teardown must not invent a clock timeout");
}

struct BackoffPlacement {
    calls: Rc<Cell<usize>>,
}

#[async_trait::async_trait(?Send)]
impl TracePlacement for BackoffPlacement {
    async fn execute_trace(
        &self,
        _program: GraphTraceProgram,
        _cancellation: Option<crate::graph::execution::TraceCancellation>,
    ) -> Result<TraceCompletion, TraceError> {
        self.calls.set(self.calls.get() + 1);
        Err(TraceError::Other("backoff fixture".into()))
    }

    async fn finish_trace_reports(
        &self,
        _trace_id: &str,
        execution: Result<TraceCompletion, TraceError>,
    ) -> crate::graph::execution::TraceFinalization {
        // These fixture operations publish synchronously and own no report tail.
        crate::graph::execution::TraceFinalization::reportless(execution)
    }
}

#[test]
fn sim_drive_pressure_cancel_wakes_backoff_and_joins_without_clock_advance() {
    let sim = Rc::new(aiperf_core::clock::SimClock::new());
    let calls = Rc::new(Cell::new(0));
    let placement = Rc::new(BackoffPlacement {
        calls: calls.clone(),
    });
    let weak_placement = Rc::downgrade(&placement);
    let recycle = deadline_recycle(
        sim.clone(),
        placement,
        Rc::new(Cell::new(false)),
        1_000_000_000,
    );
    let clock = sim.clone();
    let checked = Rc::new(Cell::new(false));
    let checked_in_body = checked.clone();
    let outcome = sim.clone().drive(Box::pin(async move {
        let run_recycle = recycle.clone();
        let issuing = tokio::task::spawn_local(async move { run_recycle.run().await });
        clock.sleep(1).await;
        assert_eq!(
            calls.get(),
            1,
            "the lane must be parked in its error backoff"
        );
        issuing.abort();
        assert!(issuing.await.unwrap_err().is_cancelled());
        recycle.stop_and_join_lanes().await.unwrap();
        assert!(recycle.lane_tasks.borrow().is_empty());
        assert_eq!(
            calls.get(),
            1,
            "cancelled backoff must never dispatch another trace"
        );
        drop(recycle);
        assert!(weak_placement.upgrade().is_none());
        checked_in_body.set(true);
    }));
    assert!(!outcome.deadlocked);
    assert!(checked.get());
    assert_eq!(
        sim.now_ns(),
        1,
        "cleanup must not wait out the 500ms backoff"
    );
}

#[test]
fn pressure_recycle_issues_no_trace_after_the_duration_deadline() {
    let sim = Rc::new(aiperf_core::clock::SimClock::new());
    let clock: Rc<dyn aiperf_core::clock::Clock> = sim.clone();
    let cancelled = Rc::new(Cell::new(false));
    let starts = Rc::new(RefCell::new(Vec::new()));
    // Each trace outlives the whole duration budget, so the very first
    // instance already carries the loop past its deadline.
    let placement: Rc<dyn crate::graph::execution::TracePlacement> = Rc::new(DeadlinePlacement {
        clock: clock.clone(),
        per_trace_ns: 500,
        cancelled: cancelled.clone(),
        starts: starts.clone(),
    });
    let deadline_ns = 100;
    let recycle = deadline_recycle(clock.clone(), placement, cancelled, deadline_ns);
    let run_recycle = recycle.clone();
    let outcome = aiperf_core::clock::drive_sim(sim, move |_handle| async move {
        run_recycle.run().await;
    });
    assert!(!outcome.deadlocked);

    let starts = starts.borrow();
    assert_eq!(
        starts.len(),
        1,
        "the loop issued {} traces; nothing may be admitted past the deadline",
        starts.len()
    );
    assert!(
        starts.iter().all(|start| *start <= deadline_ns),
        "trace admitted after the deadline: {starts:?}"
    );
    // The overrun is the in-flight trace, which the phase lifecycle cuts via
    // `cancel_inflight`; the recycle loop only stops the next issuance.
    assert_eq!(clock.now_ns(), 500);
}

#[test]
fn pressure_recycle_lane_ends_on_a_cancelled_in_flight_trace() {
    let sim = Rc::new(aiperf_core::clock::SimClock::new());
    let clock: Rc<dyn aiperf_core::clock::Clock> = sim.clone();
    let cancelled = Rc::new(Cell::new(false));
    let starts = Rc::new(RefCell::new(Vec::new()));
    let placement: Rc<dyn crate::graph::execution::TracePlacement> = Rc::new(DeadlinePlacement {
        clock: clock.clone(),
        per_trace_ns: 10,
        cancelled: cancelled.clone(),
        starts: starts.clone(),
    });
    // A large budget: only the cancel latch can end this lane.
    let recycle = deadline_recycle(clock.clone(), placement, cancelled.clone(), 1_000_000);
    let run_recycle = recycle.clone();
    let latch = recycle.clone();
    let outcome = aiperf_core::clock::drive_sim(sim, move |_handle| async move {
        let cancel_at = latch.clock.clone();
        tokio::task::spawn_local(async move {
            cancel_at.clone().sleep(35).await;
            latch.cancel();
        });
        run_recycle.run().await;
    });
    assert!(!outcome.deadlocked);
    assert!(
        clock.now_ns() < 1_000_000,
        "lane ran to its duration budget instead of ending on cancellation"
    );
    assert!(
        !starts.borrow().is_empty(),
        "no trace was ever admitted before cancellation"
    );
}

#[test]
fn unbound_warmup_deadline_is_a_floored_capped_fraction_of_the_budget() {
    // Floor dominates a short budget.
    assert_eq!(unbound_warmup_deadline_sec(120.0), 30.0);
    // Fraction applies in the middle of the range.
    assert_eq!(unbound_warmup_deadline_sec(400.0), 100.0);
    // Cap dominates a long budget.
    assert_eq!(unbound_warmup_deadline_sec(7_200.0), 300.0);
    // The warmup never outlasts the profiling phase it precedes.
    assert_eq!(unbound_warmup_deadline_sec(10.0), 10.0);
}

#[test]
fn unbound_warmup_deadline_uses_the_shortest_non_excluded_budget() {
    let warmup: PhaseSpec = serde_json::from_value(serde_json::json!({
        "type": "concurrency",
        "name": "warmup",
        "exclude_from_results": true,
        "concurrency": 2,
    }))
    .unwrap();
    let long: PhaseSpec = serde_json::from_value(serde_json::json!({
        "type": "concurrency",
        "name": "profiling",
        "exclude_from_results": false,
        "concurrency": 2,
        "duration": 4_000.0,
    }))
    .unwrap();
    let short: PhaseSpec = serde_json::from_value(serde_json::json!({
        "type": "concurrency",
        "name": "profiling-short",
        "exclude_from_results": false,
        "concurrency": 2,
        "duration": 20.0,
    }))
    .unwrap();
    let phases = vec![warmup, long, short];
    let mut configs = phases
        .iter()
        .enumerate()
        .map(|(index, spec)| phase_config(spec, phase_seamless_to_next(&phases, index)))
        .collect::<Result<Vec<_>>>()
        .unwrap();
    bound_unbound_warmup_phases(&phases, &mut configs).unwrap();
    assert_eq!(
        configs[0].stop.expected_duration_ns,
        Some(seconds_to_ns(20.0).unwrap()),
        "the warmup must be sized off the shortest profiling budget"
    );
}

fn warmup_pressure_phase(concurrency: usize, duration: Option<f64>) -> PhaseSpec {
    let mut value = serde_json::json!({
        "type": "concurrency",
        "name": "warmup",
        "exclude_from_results": true,
        "concurrency": concurrency,
    });
    if let Some(duration) = duration {
        value["agentic_cache_warmup_duration"] = serde_json::json!(duration);
    }
    serde_json::from_value(value).unwrap()
}

#[test]
fn custom_warmup_role_preserves_pressure_and_unbound_directive_selection() {
    let phase: PhaseSpec = serde_json::from_value(serde_json::json!({
        "type": "concurrency", "name": "cache-prime", "kind": "warmup",
        "exclude_from_results": true, "concurrency": 4, "agentic_cache_warmup_duration": 1.0,
    }))
    .unwrap();
    assert!(is_graph_warmup_directive(phase.common()));
    let plans = vec![pressure_one_node_plan("a")];
    assert!(
        build_pressure_recycle(
            &plans,
            &plans,
            &vec![0; plans.len()],
            &phase,
            phase.common(),
            TStarWindow::default(),
            GraphTraceInstanceSequence::default()
        )
        .unwrap()
        .is_some()
    );
    let unbound: PhaseSpec = serde_json::from_value(serde_json::json!({
        "type": "concurrency", "name": "prime-barrier", "kind": "warmup",
        "exclude_from_results": true, "concurrency": 4,
    }))
    .unwrap();
    assert!(is_unbound_warmup(unbound.common()));
    assert!(is_graph_warmup_directive(unbound.common()));
}

#[test]
fn build_pressure_recycle_engages_for_duration_or_lane_prime() {
    let plans = vec![pressure_one_node_plan("a"), pressure_one_node_plan("b")];
    let default_window = TStarWindow::default();

    let phase = warmup_pressure_phase(4, Some(2.0));
    let prepared = build_pressure_recycle(
        &plans,
        &plans,
        &vec![0; plans.len()],
        &phase,
        phase.common(),
        default_window,
        GraphTraceInstanceSequence::default(),
    )
    .unwrap()
    .expect("warmup with cache-pressure duration engages the recycle");
    assert_eq!(prepared.lane_target, 4);
    assert_eq!(prepared.templates.len(), 2);
    assert_eq!(prepared.duration_ns, 2_000_000_000);
    assert!(!prepared.recycle_bounded);
    assert!(!prepared.prime_once);
    assert!(prepared.templates.iter().all(|t| t.t_star_us == 0.0));

    // Unbound warmup without a t* window stays on the one-pass workload path.
    let phase = warmup_pressure_phase(4, None);
    assert!(
        build_pressure_recycle(
            &plans,
            &plans,
            &vec![0; plans.len()],
            &phase,
            phase.common(),
            default_window,
            GraphTraceInstanceSequence::default(),
        )
        .unwrap()
        .is_none()
    );

    // Unbound warmup + active t* window → AgentX lane-prime.
    let active = TStarWindow {
        start_min_ratio: 0.5,
        start_max_ratio: 0.5,
        random_seed: 0,
        ..TStarWindow::default()
    };
    let chain = tstar_chain_plan();
    let prepared = build_pressure_recycle(
        &chain,
        &chain,
        &[0],
        &phase,
        phase.common(),
        active,
        GraphTraceInstanceSequence::default(),
    )
    .unwrap()
    .expect("unbound warmup with t* window engages lane-prime");
    assert!(prepared.prime_once);
    assert_eq!(prepared.duration_ns, 0);
    assert_eq!(prepared.lane_target, 4);
    assert_eq!(prepared.session_limit, Some(4));
    assert_eq!(prepared.templates.len(), 1);
    assert!(!prepared.templates[0].plan.graph.nodes.is_empty());

    let mut profiling = warmup_pressure_phase(4, Some(2.0));
    if let PhaseSpec::Concurrency { common, .. } = &mut profiling {
        common.name = "profiling".into();
        common.kind = Some(aiperf_core::protocol::protocol_dto::PhaseRoleSpec::Profiling);
    }
    assert!(
        build_pressure_recycle(
            &plans,
            &plans,
            &vec![0; plans.len()],
            &profiling,
            profiling.common(),
            default_window,
            GraphTraceInstanceSequence::default(),
        )
        .unwrap()
        .is_none()
    );
}

#[test]
fn pressure_full_pass_uses_the_filtered_template_count() {
    let original = vec![pressure_one_node_plan("a"), pressure_one_node_plan("b")];
    let filtered = vec![pressure_one_node_plan("a")];
    let mut phase = warmup_pressure_phase(2, Some(2.0));
    if let PhaseSpec::Concurrency { common, .. } = &mut phase {
        common.sessions = Some(PhaseSessions::All);
    }
    let prepared = build_pressure_recycle(
        &filtered,
        &original,
        &[0, 0],
        &phase,
        phase.common(),
        TStarWindow::default(),
        GraphTraceInstanceSequence::default(),
    )
    .unwrap()
    .expect("cache-pressure full pass");
    assert_eq!(prepared.session_limit, Some(1));
}

fn multi_chain_plans(ids: &[&str]) -> Vec<GraphTracePlan> {
    ids.iter()
        .map(|id| {
            let mut plan = tstar_chain_plan().remove(0);
            plan.trace.id = (*id).to_owned();
            plan
        })
        .collect()
}

#[test]
fn lane_prime_c1_dispatches_one_root_session_and_stops() {
    let sim = Rc::new(aiperf_core::clock::SimClock::new());
    let clock: Rc<dyn aiperf_core::clock::Clock> = sim.clone();
    let dispatched = Rc::new(RefCell::new(Vec::new()));
    let placement: Rc<dyn crate::graph::execution::TracePlacement> =
        Rc::new(RecycleClockPlacement {
            clock: clock.clone(),
            per_trace_ns: 40,
            dispatched: dispatched.clone(),
        });
    let sink = Rc::new(RecordingGraphPhaseProgressSink::default());
    let failures = Rc::new(GraphPhaseFailures::default());
    let ledger = Rc::new(GraphLaneLedger::default());
    let progress = Rc::new(GraphPhaseProgress::new(
        sink,
        failures,
        Rc::new(RefCell::new(GraphWorkloadReport::default())),
        Rc::new(GraphMeasuredTraceCells::default()),
        ledger.clone(),
        true,
        Rc::new(RefCell::new(Vec::new())),
        DagChildTruncationLedger::default(),
        Rc::new(RefCell::new(None)),
    ));
    let window = TStarWindow {
        start_min_ratio: 0.5,
        start_max_ratio: 0.5,
        random_seed: 0,
        ..TStarWindow::default()
    };
    let phase = warmup_pressure_phase(1, None);
    let plans = multi_chain_plans(&["a", "b", "c"]);
    let prepared = build_pressure_recycle(
        &plans,
        &plans,
        &vec![0; plans.len()],
        &phase,
        phase.common(),
        window,
        GraphTraceInstanceSequence::default(),
    )
    .unwrap()
    .expect("lane-prime");
    assert!(prepared.prime_once);
    assert_eq!(prepared.session_limit, Some(1));
    let recycle = Rc::new(GraphPressureRecycle {
        prepared: PreparedPressureRecycle {
            identity_scope: prepared.identity_scope,
            templates: prepared.templates,
            duration_ns: prepared.duration_ns,
            lane_target: prepared.lane_target,
            session_limit: prepared.session_limit,
            recycle_bounded: prepared.recycle_bounded,
            t_star: prepared.t_star,
            prime_once: prepared.prime_once,
            requests_per_lane: prepared.requests_per_lane,
            trace_instances: prepared.trace_instances,
        },
        clock: clock.clone(),
        placement,
        progress,
        cancelled: Rc::new(Cell::new(false)),
        cancel_notify: Rc::new(Notify::new()),
        pressure_lane_count: Cell::new(0),
        lane_tasks: RefCell::new(tokio::task::JoinSet::new()),
        trace_reports: Rc::new(RefCell::new(BTreeMap::new())),
    });
    let run_recycle = recycle.clone();
    let outcome = aiperf_core::clock::drive_sim(sim, move |_handle| async move {
        run_recycle.run().await;
    });
    assert!(!outcome.deadlocked);
    assert_eq!(recycle.pressure_lane_count.get(), 1);
    assert_eq!(ledger.registered_lanes(), vec![0]);
    assert_eq!(
        dispatched.borrow().len(),
        1,
        "c=1 lane-prime must dispatch exactly one root session, got {:?}",
        dispatched.borrow()
    );
    assert!(dispatched.borrow()[0].starts_with("a::"));
}

/// Clock-only placement that records each dispatched plan and returns its
/// nodes, in node-id order and up to the driver's request limit, to the lane
/// ledger as if the server had answered them.
struct QuotaLedgerPlacement {
    ledger: Rc<GraphLaneLedger>,
    dispatched: Rc<RefCell<Vec<DispatchedPlan>>>,
}

/// One dispatched instance: its trace id, its plan's node ids, and the wire
/// identity its requests carry (`GraphTraceProgram::wire_identity`).
type DispatchedPlan = (String, Vec<String>, String);

#[async_trait::async_trait(?Send)]
impl crate::graph::execution::TracePlacement for QuotaLedgerPlacement {
    async fn execute_trace(
        &self,
        plan: GraphTraceProgram,
        cancellation: Option<crate::graph::execution::TraceCancellation>,
    ) -> Result<TraceCompletion, TraceError> {
        assert!(cancellation.is_none());
        let trace_id = plan.profiling.trace.id.clone();
        let limit = plan
            .driver
            .request_limit()
            .and_then(|limit| usize::try_from(limit).ok())
            .unwrap_or(usize::MAX);
        let node_ids = plan_node_ids(&plan.profiling);
        for node_id in node_ids.iter().take(limit) {
            self.ledger.observe_return(&trace_id, node_id);
        }
        let wire_identity = plan.wire_identity().to_owned();
        self.dispatched
            .borrow_mut()
            .push((trace_id, node_ids, wire_identity));
        Ok(TraceCompletion::Exhausted)
    }
    async fn finish_trace_reports(
        &self,
        _trace_id: &str,
        execution: Result<TraceCompletion, TraceError>,
    ) -> crate::graph::execution::TraceFinalization {
        crate::graph::execution::TraceFinalization::reportless(execution)
    }
}

/// Execution receipts arrive without any corresponding record-drain ledger
/// updates. A third dispatch is the over-issue control: it latches cancellation
/// so the buggy lane terminates instead of spinning forever without a quota
/// backstop.
struct LaggingDrainPlacement {
    dispatched: Rc<RefCell<Vec<DispatchedPlan>>>,
    cancelled: Rc<Cell<bool>>,
    cancel_notify: Rc<Notify>,
}

#[async_trait::async_trait(?Send)]
impl crate::graph::execution::TracePlacement for LaggingDrainPlacement {
    async fn execute_trace(
        &self,
        plan: GraphTraceProgram,
        cancellation: Option<crate::graph::execution::TraceCancellation>,
    ) -> Result<TraceCompletion, TraceError> {
        assert!(cancellation.is_none());
        let trace_id = plan.profiling.trace.id.clone();
        let wire_identity = plan.wire_identity().to_owned();
        let node_ids = plan_node_ids(&plan.profiling);
        self.dispatched
            .borrow_mut()
            .push((trace_id, node_ids, wire_identity));
        if self.dispatched.borrow().len() > 2 {
            self.cancelled.set(true);
            self.cancel_notify.notify_waiters();
            return Err(TraceError::Cancelled(
                "quota lane issued beyond the test's post-primer quota".into(),
            ));
        }
        Ok(TraceCompletion::Exhausted)
    }

    async fn finish_trace_reports(
        &self,
        _trace_id: &str,
        execution: Result<TraceCompletion, TraceError>,
    ) -> crate::graph::execution::TraceFinalization {
        crate::graph::execution::TraceFinalization::reportless(execution)
    }
}

/// With two distinct conversations and one sequential quota lane, the lane
/// primes template `a` and then replays `a`'s post-`t*` remainder as a new
/// instance of the same template; only the next recycle advances the
/// corpus cursor and draws a fresh full trajectory of `b`, replayed from
/// origin `0.0`.
#[test]
fn quota_lane_replays_its_primed_template_remainder_before_drawing_fresh() {
    let sim = Rc::new(aiperf_core::clock::SimClock::new());
    let clock: Rc<dyn aiperf_core::clock::Clock> = sim.clone();
    let ledger = Rc::new(GraphLaneLedger::default());
    let dispatched = Rc::new(RefCell::new(Vec::new()));
    let placement: Rc<dyn crate::graph::execution::TracePlacement> =
        Rc::new(QuotaLedgerPlacement {
            ledger: ledger.clone(),
            dispatched: dispatched.clone(),
        });
    let progress = Rc::new(GraphPhaseProgress::new(
        Rc::new(RecordingGraphPhaseProgressSink::default()),
        Rc::new(GraphPhaseFailures::default()),
        Rc::new(RefCell::new(GraphWorkloadReport::default())),
        Rc::new(GraphMeasuredTraceCells::default()),
        ledger.clone(),
        true,
        Rc::new(RefCell::new(Vec::new())),
        DagChildTruncationLedger::default(),
        Rc::new(RefCell::new(None)),
    ));
    let window = TStarWindow {
        start_min_ratio: 0.25,
        start_max_ratio: 0.25,
        random_seed: 0,
        ..TStarWindow::default()
    };
    let phase: PhaseSpec = serde_json::from_value(serde_json::json!({
        "type": "concurrency", "name": "warmup", "exclude_from_results": true,
        "concurrency": 1, "warmup_requests_per_lane": 3,
    }))
    .unwrap();
    let plans = multi_chain_plans(&["a", "b"]);
    let prepared = build_pressure_recycle(
        &plans,
        &plans,
        &vec![0; plans.len()],
        &phase,
        phase.common(),
        window,
        GraphTraceInstanceSequence::default(),
    )
    .unwrap()
    .expect("quota warmup recycle");
    assert_eq!(prepared.requests_per_lane, Some(3));
    let recycle = Rc::new(GraphPressureRecycle {
        prepared: PreparedPressureRecycle {
            identity_scope: prepared.identity_scope,
            templates: prepared.templates,
            duration_ns: prepared.duration_ns,
            lane_target: prepared.lane_target,
            session_limit: prepared.session_limit,
            recycle_bounded: prepared.recycle_bounded,
            t_star: prepared.t_star,
            prime_once: prepared.prime_once,
            requests_per_lane: prepared.requests_per_lane,
            trace_instances: prepared.trace_instances,
        },
        clock: clock.clone(),
        placement,
        progress,
        cancelled: Rc::new(Cell::new(false)),
        cancel_notify: Rc::new(Notify::new()),
        pressure_lane_count: Cell::new(0),
        lane_tasks: RefCell::new(tokio::task::JoinSet::new()),
        trace_reports: Rc::new(RefCell::new(BTreeMap::new())),
    });
    let run_recycle = recycle.clone();
    let outcome = aiperf_core::clock::drive_sim(sim, move |_handle| async move {
        run_recycle.run().await;
    });
    assert!(!outcome.deadlocked);
    assert_eq!(recycle.pressure_lane_count.get(), 1);

    let dispatched = dispatched.borrow();
    let template_of = |trace_id: &str| trace_id.split("::").next().unwrap().to_owned();
    assert_eq!(dispatched.len(), 3, "{dispatched:?}");
    // Primer, then the same conversation's post-t* remainder.
    assert_eq!(dispatched[0].1, vec!["n_0".to_owned()], "{dispatched:?}");
    assert_eq!(
        template_of(&dispatched[1].0),
        template_of(&dispatched[0].0),
        "the lane must replay the template it primed: {dispatched:?}"
    );
    assert_eq!(
        dispatched[1].1,
        vec!["n_1".to_owned(), "n_2".to_owned()],
        "{dispatched:?}"
    );
    // The quota's last request lands on a fresh full trajectory drawn
    // from the next corpus slot: the primer must not have advanced the
    // cursor, so the fresh draw is `b`, not `a` again.
    assert_ne!(
        dispatched[1].0, dispatched[0].0,
        "the remainder is a new instance identity: {dispatched:?}"
    );
    assert_eq!(template_of(&dispatched[2].0), "b", "{dispatched:?}");
    assert_eq!(
        dispatched[2].1,
        vec!["n_0".to_owned(), "n_1".to_owned(), "n_2".to_owned()],
        "{dispatched:?}"
    );
    assert_eq!(ledger.corpus_cursor(), 2);
    let identity = ledger.lane_identity(0).expect("lane 0 registered");
    assert_eq!(identity.instance_id, dispatched[2].0);
    assert_eq!(identity.template_trace_id, "b");
    assert_eq!(identity.t_star_us, 0.0);
}

/// Run one sequential quota lane over conversations `a` and `b` (three
/// chained nodes each, lane `t*` at 25%) with `requests_per_lane`
/// post-primer requests and the supplied execution/return binding.
fn run_quota_lane_with_placement(
    requests_per_lane: u32,
    ledger: Rc<GraphLaneLedger>,
    placement: Rc<dyn crate::graph::execution::TracePlacement>,
    cancelled: Rc<Cell<bool>>,
    cancel_notify: Rc<Notify>,
) -> Rc<GraphPhaseFailures> {
    let sim = Rc::new(aiperf_core::clock::SimClock::new());
    let clock: Rc<dyn aiperf_core::clock::Clock> = sim.clone();
    let failures = Rc::new(GraphPhaseFailures::default());
    let progress = Rc::new(GraphPhaseProgress::new(
        Rc::new(RecordingGraphPhaseProgressSink::default()),
        failures.clone(),
        Rc::new(RefCell::new(GraphWorkloadReport::default())),
        Rc::new(GraphMeasuredTraceCells::default()),
        ledger,
        true,
        Rc::new(RefCell::new(Vec::new())),
        DagChildTruncationLedger::default(),
        Rc::new(RefCell::new(None)),
    ));
    let phase: PhaseSpec = serde_json::from_value(serde_json::json!({
        "type": "concurrency", "name": "warmup", "exclude_from_results": true,
        "concurrency": 1, "warmup_requests_per_lane": requests_per_lane,
    }))
    .unwrap();
    let plans = multi_chain_plans(&["a", "b"]);
    let prepared = build_pressure_recycle(
        &plans,
        &plans,
        &vec![0; plans.len()],
        &phase,
        phase.common(),
        quota_lane_window(),
        GraphTraceInstanceSequence::default(),
    )
    .unwrap()
    .expect("quota warmup recycle");
    let recycle = Rc::new(GraphPressureRecycle {
        prepared: PreparedPressureRecycle {
            identity_scope: prepared.identity_scope,
            templates: prepared.templates,
            duration_ns: prepared.duration_ns,
            lane_target: prepared.lane_target,
            session_limit: prepared.session_limit,
            recycle_bounded: prepared.recycle_bounded,
            t_star: prepared.t_star,
            prime_once: prepared.prime_once,
            requests_per_lane: prepared.requests_per_lane,
            trace_instances: prepared.trace_instances,
        },
        clock,
        placement,
        progress,
        cancelled,
        cancel_notify,
        pressure_lane_count: Cell::new(0),
        lane_tasks: RefCell::new(tokio::task::JoinSet::new()),
        trace_reports: Rc::new(RefCell::new(BTreeMap::new())),
    });
    let outcome = aiperf_core::clock::drive_sim(sim, move |_handle| async move {
        recycle.run().await;
    });
    assert!(!outcome.deadlocked);
    failures
}

/// Return every dispatched instance and the ledger for a synchronous-return
/// quota placement.
fn run_quota_lane(requests_per_lane: u32) -> (Vec<DispatchedPlan>, Rc<GraphLaneLedger>) {
    let ledger = Rc::new(GraphLaneLedger::default());
    let dispatched = Rc::new(RefCell::new(Vec::new()));
    let placement: Rc<dyn crate::graph::execution::TracePlacement> =
        Rc::new(QuotaLedgerPlacement {
            ledger: ledger.clone(),
            dispatched: dispatched.clone(),
        });
    let failures = run_quota_lane_with_placement(
        requests_per_lane,
        ledger.clone(),
        placement,
        Rc::new(Cell::new(false)),
        Rc::new(Notify::new()),
    );
    assert!(
        failures.first().is_none(),
        "every instance must admit under a unique trace id"
    );
    let dispatched = dispatched.borrow().clone();
    (dispatched, ledger)
}

#[test]
fn quota_lane_debits_dispatched_requests_while_the_drain_lags() {
    let ledger = Rc::new(GraphLaneLedger::default());
    let dispatched = Rc::new(RefCell::new(Vec::new()));
    let cancelled = Rc::new(Cell::new(false));
    let cancel_notify = Rc::new(Notify::new());
    let placement: Rc<dyn crate::graph::execution::TracePlacement> =
        Rc::new(LaggingDrainPlacement {
            dispatched: dispatched.clone(),
            cancelled: cancelled.clone(),
            cancel_notify: cancel_notify.clone(),
        });

    let failures = run_quota_lane_with_placement(
        1,
        ledger.clone(),
        placement,
        cancelled.clone(),
        cancel_notify,
    );

    assert!(failures.first().is_none(), "{:?}", failures.first());
    assert!(
        !cancelled.get(),
        "the quota-only lane issued beyond its quota: {:?}",
        dispatched.borrow()
    );
    assert_eq!(dispatched.borrow().len(), 2, "{:?}", dispatched.borrow());
    assert_eq!(
        ledger.executed_node_count(0),
        0,
        "the control drain never populated the return ledger"
    );
}

fn quota_lane_window() -> TStarWindow {
    TStarWindow {
        start_min_ratio: 0.25,
        start_max_ratio: 0.25,
        random_seed: 0,
        ..TStarWindow::default()
    }
}

/// The marker native dispatch derives for a dispatched instance.
fn first_turn_marker(wire_identity: &str) -> String {
    crate::graph::cache_bust::GraphCacheBust {
        benchmark_id: "bench".to_owned(),
        target: crate::input::graph_input::CacheBustTarget::FirstTurnPrefix,
        prefix_hex_digits: 16,
        media_uuids: false,
    }
    .marker(wire_identity)
    .expect("FirstTurnPrefix mints a marker")
}

/// The post-`t*` remainder continues the primed conversation, so
/// under `FirstTurnPrefix` it must carry the primer's correlation id and
/// cache-bust marker and reach the prefix KV the primer built, as the oracle
/// continues a session under its existing identity (`agentic_replay.py`
/// 858-881 and 906-907; `resolve_tree_marker` reuse in `cache_bust.py`
/// 69-71). A later recycle is a fresh root and must mint its own. Each
/// instance still keeps a unique trace id for admission and reports.
#[test]
fn quota_lane_continuation_reuses_the_primed_identity_and_marker() {
    let (dispatched, _ledger) = run_quota_lane(3);
    assert_eq!(dispatched.len(), 3, "{dispatched:?}");
    let (primer, continuation, fresh) = (&dispatched[0], &dispatched[1], &dispatched[2]);
    assert_eq!(primer.1, vec!["n_0".to_owned()], "{dispatched:?}");
    assert_eq!(
        continuation.1,
        vec!["n_1".to_owned(), "n_2".to_owned()],
        "{dispatched:?}"
    );
    assert!(fresh.0.starts_with("b::"), "{dispatched:?}");

    // The primer and the fresh recycle send under their own trace ids.
    assert_eq!(primer.2, primer.0);
    assert_eq!(fresh.2, fresh.0);
    // The continuation sends under the primer's identity, so native
    // dispatch derives the primer's marker from it ...
    assert_eq!(continuation.2, primer.0, "{dispatched:?}");
    // ... while keeping its own unique trace id.
    assert_ne!(continuation.0, primer.0, "{dispatched:?}");
    // A later recycle mints a fresh identity and marker.
    assert_ne!(fresh.2, primer.2, "{dispatched:?}");
    assert_ne!(
        first_turn_marker(&fresh.2),
        first_turn_marker(&primer.2),
        "a fresh recycle must not reuse the primed marker"
    );
}

/// A continuation still live at drain hands the primer's identity across the
/// warmup->profiling boundary: the profiling resume keeps the continuation's
/// trace id and sends under the primer's identity and marker.
#[test]
fn quota_lane_continuation_hands_the_primed_identity_to_profiling() {
    let (dispatched, ledger) = run_quota_lane(1);
    assert_eq!(dispatched.len(), 2, "{dispatched:?}");
    let (primer, continuation) = (&dispatched[0], &dispatched[1]);
    assert_eq!(continuation.2, primer.0, "{dispatched:?}");

    let identity = ledger.lane_identity(0).expect("lane 0 registered");
    assert_eq!(identity.instance_id, continuation.0);
    assert_eq!(
        identity.request_identity.as_deref(),
        Some(primer.0.as_str())
    );
    let handoff = build_warmup_handoff(&ledger, 1);
    assert_eq!(handoff.lanes[&0].instance_id, continuation.0);
    assert_eq!(
        handoff.lanes[&0].request_identity.as_deref(),
        Some(primer.0.as_str())
    );

    let profiling = serde_json::from_value::<PhaseSpec>(serde_json::json!({
        "type": "concurrency",
        "name": "profiling",
        "exclude_from_results": false,
        "concurrency": 1,
        "duration": 1.0,
    }))
    .unwrap();
    let plans = multi_chain_plans(&["a", "b"]);
    let (resumes, _) = build_profiling_resume_lane_plans(
        &plans,
        &profiling,
        quota_lane_window(),
        &handoff,
        None,
        true,
    );
    assert_eq!(resumes.len(), 1);
    assert_eq!(
        plan_node_ids(&resumes[0].plan),
        vec!["n_2".to_owned()],
        "the resume continues the remainder's unexecuted frontier"
    );
    let source = lane_resume_source(
        resumes,
        None,
        None,
        ModuloWorkerGroupPartition::new(0, 1).unwrap(),
    );
    let program = source
        .next_trace_blocking()
        .unwrap()
        .expect("the resumed lane");
    assert_eq!(program.profiling.trace.id, continuation.0);
    assert_eq!(program.wire_identity(), primer.0);
}

#[test]
fn lane_prime_c2_registers_two_lanes_and_builds_handoff() {
    let sim = Rc::new(aiperf_core::clock::SimClock::new());
    let clock: Rc<dyn aiperf_core::clock::Clock> = sim.clone();
    let dispatched = Rc::new(RefCell::new(Vec::new()));
    let placement: Rc<dyn crate::graph::execution::TracePlacement> =
        Rc::new(RecycleClockPlacement {
            clock: clock.clone(),
            per_trace_ns: 40,
            dispatched: dispatched.clone(),
        });
    let sink = Rc::new(RecordingGraphPhaseProgressSink::default());
    let failures = Rc::new(GraphPhaseFailures::default());
    let ledger = Rc::new(GraphLaneLedger::default());
    let progress = Rc::new(GraphPhaseProgress::new(
        sink,
        failures,
        Rc::new(RefCell::new(GraphWorkloadReport::default())),
        Rc::new(GraphMeasuredTraceCells::default()),
        ledger.clone(),
        true,
        Rc::new(RefCell::new(Vec::new())),
        DagChildTruncationLedger::default(),
        Rc::new(RefCell::new(None)),
    ));
    let window = TStarWindow {
        start_min_ratio: 0.5,
        start_max_ratio: 0.5,
        random_seed: 0,
        ..TStarWindow::default()
    };
    let phase = warmup_pressure_phase(2, None);
    let plans = multi_chain_plans(&["a", "b", "c"]);
    let prepared = build_pressure_recycle(
        &plans,
        &plans,
        &vec![0; plans.len()],
        &phase,
        phase.common(),
        window,
        GraphTraceInstanceSequence::default(),
    )
    .unwrap()
    .expect("lane-prime");
    let recycle = Rc::new(GraphPressureRecycle {
        prepared: PreparedPressureRecycle {
            identity_scope: prepared.identity_scope,
            templates: prepared.templates,
            duration_ns: prepared.duration_ns,
            lane_target: prepared.lane_target,
            session_limit: prepared.session_limit,
            recycle_bounded: prepared.recycle_bounded,
            t_star: prepared.t_star,
            prime_once: prepared.prime_once,
            requests_per_lane: prepared.requests_per_lane,
            trace_instances: prepared.trace_instances,
        },
        clock: clock.clone(),
        placement,
        progress,
        cancelled: Rc::new(Cell::new(false)),
        cancel_notify: Rc::new(Notify::new()),
        pressure_lane_count: Cell::new(0),
        lane_tasks: RefCell::new(tokio::task::JoinSet::new()),
        trace_reports: Rc::new(RefCell::new(BTreeMap::new())),
    });
    let run_recycle = recycle.clone();
    let outcome = aiperf_core::clock::drive_sim(sim, move |_handle| async move {
        run_recycle.run().await;
    });
    assert!(!outcome.deadlocked);
    assert_eq!(recycle.pressure_lane_count.get(), 2);
    assert_eq!(ledger.registered_lanes(), vec![0, 1]);
    assert_eq!(dispatched.borrow().len(), 2);

    // Simulate observed returns so the handoff carries executed-node sets.
    let id0 = ledger.lane_identity(0).unwrap().instance_id;
    let id1 = ledger.lane_identity(1).unwrap().instance_id;
    ledger.observe_return(&id0, "n_0");
    ledger.observe_return(&id1, "n_0");
    let handoff = build_warmup_handoff(&ledger, recycle.pressure_lane_count.get());
    assert_eq!(handoff.pressure_lane_count, 2);
    assert_eq!(handoff.lanes.len(), 2);
    assert_eq!(handoff.lanes[&0].instance_id, id0);
    assert_eq!(handoff.lanes[&1].instance_id, id1);
    assert!(handoff.lanes[&0].executed_node_ids.contains("n_0"));
    assert!(handoff.lanes[&1].executed_node_ids.contains("n_0"));

    // Profiling resume must reuse the warmup instance ids for marker continuity.
    let profiling = serde_json::from_value::<PhaseSpec>(serde_json::json!({
        "type": "concurrency",
        "name": "profiling",
        "exclude_from_results": false,
        "concurrency": 2,
        "duration": 1.0,
    }))
    .unwrap();
    let (resumes, _) =
        build_profiling_resume_lane_plans(&plans, &profiling, window, &handoff, None, true);
    assert_eq!(resumes.len(), 2);
    assert_eq!(resumes[0].resume_instance_id.as_deref(), Some(id0.as_str()));
    assert_eq!(resumes[1].resume_instance_id.as_deref(), Some(id1.as_str()));
    // Warmup-executed n_0 must not be re-dispatched on the resume frontier.
    for resume in &resumes {
        assert!(
            !resume.plan.graph.nodes.contains_key("n_0"),
            "resume must drop warmup-executed n_0; got {:?}",
            plan_node_ids(&resume.plan)
        );
    }
}

#[test]
fn profiling_resume_uses_absolute_occurrence_after_empty_same_id_snapshot() {
    let window = TStarWindow {
        start_min_ratio: 0.5,
        start_max_ratio: 0.5,
        random_seed: 0,
        ..TStarWindow::default()
    };
    let phase = warmup_pressure_phase(1, Some(1.0));
    let mut first = pressure_one_node_plan("duplicate");
    first.arrival_offset_ns = Some(1_111_111_111);
    Arc::make_mut(&mut first.graph.nodes)
        .get_mut("n_0")
        .and_then(|node| node.as_llm_mut())
        .expect("the first original is an LLM node")
        .metadata
        .insert("arrival_offset_us".into(), serde_json::json!(2_000_000));
    let first_node = Arc::make_mut(&mut first.graph.nodes)
        .remove("n_0")
        .expect("the first original starts with one node");
    Arc::make_mut(&mut first.graph.nodes).insert("first_0".into(), first_node);
    for edge in &mut first.graph.edges {
        if edge.target == "n_0" {
            edge.target = "first_0".into();
        }
    }
    let mut second = tstar_chain_plan().remove(0);
    second.trace.id = "duplicate".into();
    second
        .trace
        .initial_state
        .insert("occurrence".into(), serde_json::json!(1));
    second.arrival_offset_ns = Some(2_222_222_222);
    let originals = vec![first, second];
    let occurrences = pressure_template_occurrences(&originals);
    assert_eq!(occurrences, vec![0, 1]);

    let split = apply_tstar_split(&originals, &phase, window);
    assert!(split[0].graph.nodes.is_empty(), "occurrence zero drops out");
    assert!(!split[1].graph.nodes.is_empty(), "occurrence one is live");
    let warmup_plans = vec![split[1].clone()];
    let retained_originals = vec![originals[1].clone()];
    let retained_occurrences = vec![occurrences[1]];

    // Retain the focused missing-original control inside this cross-seam test.
    let error = build_pressure_recycle(
        &warmup_plans,
        &[],
        &[],
        &phase,
        phase.common(),
        window,
        GraphTraceInstanceSequence::default(),
    )
    .err()
    .expect("a surviving warmup without its original is rejected");
    assert!(
        error
            .to_string()
            .contains("has no original plan in the retained corpus"),
        "{error}"
    );

    let prepared = build_pressure_recycle(
        &warmup_plans,
        &retained_originals,
        &retained_occurrences,
        &phase,
        phase.common(),
        window,
        GraphTraceInstanceSequence::default(),
    )
    .expect("the retained occurrence builds")
    .expect("extended pressure prepares");
    assert_eq!(prepared.templates[0].template_occurrence, 1);
    let mut drivers = plan_pressure_lanes(&prepared)
        .expect("pressure lanes resolve")
        .expect("one live occurrence drives one lane")
        .drivers;
    let dispatch = match drivers
        .remove(0)
        .next_step(false)
        .expect("the live occurrence dispatches")
    {
        PressureLaneStep::Dispatch(dispatch) => dispatch,
        other => panic!("expected a dispatch, got {other:?}"),
    };
    let identity = dispatch.identity;
    assert_eq!(identity.template_occurrence, 1);
    let instance_id = identity.instance_id.clone();
    let ledger = GraphLaneLedger::default();
    ledger.register_lane(0, identity);
    ledger.observe_return(&instance_id, "n_0");
    let handoff = build_warmup_handoff(&ledger, 1);
    assert_eq!(handoff.lanes[&0].template_occurrence, 1);
    let handoff: GraphWarmupHandoff = serde_json::from_value(
        serde_json::to_value(&handoff).expect("the local handoff serializes"),
    )
    .expect("the local handoff deserializes");

    let (resumes, _) = build_profiling_resume_lane_plans(
        &originals,
        &named_concurrency_phase("profiling"),
        window,
        &handoff,
        Some(1),
        false,
    );
    assert_eq!(resumes.len(), 1);
    assert_eq!(
        resumes[0].resume_instance_id.as_deref(),
        Some(instance_id.as_str())
    );
    assert_eq!(
        plan_node_ids(&resumes[0].plan),
        vec!["n_1".to_owned(), "n_2".to_owned()],
        "resume must chop occurrence one, not occurrence zero's post-t* node"
    );
    assert_eq!(
        resumes[0].plan.trace.initial_state, originals[1].trace.initial_state,
        "resume retains occurrence one's initial state"
    );
    assert_eq!(
        resumes[0].plan.arrival_offset_ns, originals[1].arrival_offset_ns,
        "resume retains occurrence one's arrival offset"
    );

    let handcrafted = |occurrence, instance_id: &str| GraphWarmupHandoff {
        lanes: BTreeMap::from([(
            0,
            LaneHandoff {
                template_trace_id: "duplicate".into(),
                template_occurrence: occurrence,
                instance_id: instance_id.into(),
                request_identity: None,
                t_star_us: 1_000_000.0,
                executed_node_ids: BTreeSet::new(),
            },
        )]),
        corpus_cursor: 0,
        pressure_lane_count: 1,
    };
    let (lane_zero, _) = build_profiling_resume_lane_plans(
        &originals,
        &named_concurrency_phase("profiling"),
        window,
        &handcrafted(0, "lane-zero"),
        Some(1),
        false,
    );
    assert_eq!(lane_zero.len(), 1);
    assert_eq!(plan_node_ids(&lane_zero[0].plan), vec!["first_0"]);
    assert_eq!(
        lane_zero[0].plan.arrival_offset_ns,
        originals[0].arrival_offset_ns
    );
    assert_eq!(
        lane_zero[0].plan.trace.initial_state,
        originals[0].trace.initial_state
    );

    let (foreign, _) = build_profiling_resume_lane_plans(
        &originals,
        &named_concurrency_phase("profiling"),
        window,
        &handcrafted(2, "foreign"),
        Some(1),
        false,
    );
    assert_eq!(foreign.len(), 1);
    assert_eq!(foreign[0].resume_instance_id, None);
    assert_eq!(
        plan_node_ids(&foreign[0].plan),
        vec!["first_0"],
        "an unresolvable occurrence keeps the pass-zero fallback"
    );
}

#[test]
fn warmup_handoff_carries_ledger_executed_sets_cursor_and_lane_count() {
    let ledger = GraphLaneLedger::default();
    ledger.register_lane(0, lane_identity("t", "t::inst-0", 1_000.0));
    ledger.register_lane(1, lane_identity("u", "u::inst-1", 0.0));
    ledger.observe_return("t::inst-0", "n_0");
    ledger.observe_return("t::inst-0", "n_1");
    ledger.observe_return("u::inst-1", "n_0");
    ledger.set_corpus_cursor(7);

    let handoff = build_warmup_handoff(&ledger, 2);
    assert_eq!(handoff.corpus_cursor, 7);
    assert_eq!(handoff.pressure_lane_count, 2);
    assert_eq!(handoff.lanes.len(), 2);

    let lane0 = &handoff.lanes[&0];
    assert_eq!(lane0.template_trace_id, "t");
    assert_eq!(lane0.instance_id, "t::inst-0");
    assert_eq!(lane0.t_star_us, 1_000.0);
    assert_eq!(
        lane0.executed_node_ids,
        BTreeSet::from(["n_0".to_owned(), "n_1".to_owned()])
    );
    assert_eq!(
        handoff.lanes[&1].executed_node_ids,
        BTreeSet::from(["n_0".to_owned()])
    );
}

#[test]
fn profiling_resume_frontier_drops_only_executed_nodes() {
    let window = TStarWindow::default();
    let handoff = GraphWarmupHandoff {
        lanes: BTreeMap::from([(
            0u64,
            LaneHandoff {
                template_trace_id: "t".to_owned(),
                template_occurrence: 0,
                instance_id: "t::inst-0".to_owned(),
                request_identity: None,
                t_star_us: 0.0,
                executed_node_ids: BTreeSet::from(["n_0".to_owned()]),
            },
        )]),
        corpus_cursor: 1,
        pressure_lane_count: 1,
    };
    let (prefix, fresh) = build_profiling_resume_lane_plans(
        &tstar_chain_plan(),
        &named_concurrency_phase("profiling"),
        window,
        &handoff,
        Some(1),
        true,
    );
    assert_eq!(prefix.len(), 1);
    assert_eq!(prefix[0].lane, 0);
    assert_eq!(
        plan_node_ids(&prefix[0].plan),
        vec!["n_1".to_owned(), "n_2".to_owned()]
    );
    assert_eq!(fresh, 0);
}

#[test]
fn profiling_resume_frontier_combines_t_star_and_executed() {
    let window = TStarWindow::default();
    let handoff = GraphWarmupHandoff {
        lanes: BTreeMap::from([(
            0u64,
            LaneHandoff {
                template_trace_id: "t".to_owned(),
                template_occurrence: 0,
                instance_id: "t::inst-0".to_owned(),
                request_identity: None,
                t_star_us: 1_000_000.0,
                executed_node_ids: BTreeSet::from(["n_1".to_owned()]),
            },
        )]),
        corpus_cursor: 1,
        pressure_lane_count: 1,
    };
    let (prefix, _) = build_profiling_resume_lane_plans(
        &tstar_chain_plan(),
        &named_concurrency_phase("profiling"),
        window,
        &handoff,
        Some(1),
        true,
    );
    assert_eq!(prefix.len(), 1);
    assert_eq!(plan_node_ids(&prefix[0].plan), vec!["n_2".to_owned()]);
}

#[test]
fn profiling_resume_two_lanes_same_template_are_two_instances() {
    let window = TStarWindow::default();
    let handoff = GraphWarmupHandoff {
        lanes: BTreeMap::from([
            (
                0u64,
                LaneHandoff {
                    template_trace_id: "t".to_owned(),
                    template_occurrence: 0,
                    instance_id: "t::inst-0".to_owned(),
                    request_identity: None,
                    t_star_us: 0.0,
                    executed_node_ids: BTreeSet::from(["n_0".to_owned()]),
                },
            ),
            (
                1u64,
                LaneHandoff {
                    template_trace_id: "t".to_owned(),
                    template_occurrence: 0,
                    instance_id: "t::inst-1".to_owned(),
                    request_identity: None,
                    t_star_us: 0.0,
                    executed_node_ids: BTreeSet::from(["n_1".to_owned()]),
                },
            ),
        ]),
        corpus_cursor: 2,
        pressure_lane_count: 2,
    };
    let (prefix, _) = build_profiling_resume_lane_plans(
        &tstar_chain_plan(),
        &named_concurrency_phase("profiling"),
        window,
        &handoff,
        Some(2),
        true,
    );
    assert_eq!(prefix.len(), 2);
    assert_eq!(prefix[0].lane, 0);
    assert_eq!(prefix[1].lane, 1);
    assert_eq!(
        plan_node_ids(&prefix[0].plan),
        vec!["n_1".to_owned(), "n_2".to_owned()]
    );
    assert_eq!(
        plan_node_ids(&prefix[1].plan),
        vec!["n_0".to_owned(), "n_2".to_owned()]
    );
    assert_ne!(
        plan_node_ids(&prefix[0].plan),
        plan_node_ids(&prefix[1].plan)
    );
    assert_eq!(prefix[0].resume_instance_id.as_deref(), Some("t::inst-0"));
    assert_eq!(prefix[1].resume_instance_id.as_deref(), Some("t::inst-1"));
}

#[test]
fn profiling_resume_empty_lane_fresh_starts_from_cursor() {
    let window = TStarWindow::default();
    let corpus = vec![
        pressure_one_node_plan("a"),
        pressure_one_node_plan("b"),
        pressure_one_node_plan("c"),
    ];
    let handoff = GraphWarmupHandoff {
        lanes: BTreeMap::from([(
            0u64,
            LaneHandoff {
                template_trace_id: "a".to_owned(),
                template_occurrence: 0,
                instance_id: "a::inst-0".to_owned(),
                request_identity: None,
                t_star_us: 0.0,
                executed_node_ids: BTreeSet::new(),
            },
        )]),
        corpus_cursor: 1,
        pressure_lane_count: 2,
    };
    let (prefix, fresh) = build_profiling_resume_lane_plans(
        &corpus,
        &named_concurrency_phase("profiling"),
        window,
        &handoff,
        Some(3),
        true,
    );
    assert_eq!(prefix.len(), 2);
    assert_eq!(prefix[0].lane, 0);
    assert_eq!(prefix[0].plan.trace.id, "a");
    assert_eq!(prefix[1].lane, 1);
    assert_eq!(prefix[1].plan.trace.id, "b");
    assert_eq!(plan_node_ids(&prefix[1].plan), vec!["n_0".to_owned()]);
    assert_eq!(fresh, 1);
    assert_eq!(prefix[0].resume_instance_id.as_deref(), Some("a::inst-0"));
    assert_eq!(prefix[1].resume_instance_id, None);
}

#[test]
fn profiling_resume_spent_frontier_fresh_starts_from_cursor() {
    let corpus = vec![pressure_one_node_plan("a"), pressure_one_node_plan("b")];
    let handoff = GraphWarmupHandoff {
        lanes: BTreeMap::from([(
            0,
            LaneHandoff {
                template_trace_id: "a".into(),
                template_occurrence: 0,
                instance_id: "spent-instance".into(),
                request_identity: None,
                t_star_us: 0.0,
                executed_node_ids: BTreeSet::from(["n_0".into()]),
            },
        )]),
        corpus_cursor: 1,
        pressure_lane_count: 1,
    };
    let (prefix, fresh) = build_profiling_resume_lane_plans(
        &corpus,
        &named_concurrency_phase("profiling"),
        TStarWindow::default(),
        &handoff,
        Some(2),
        true,
    );
    assert_eq!(prefix.len(), 1, "one authored concurrency lane");
    assert_eq!(prefix[0].plan.trace.id, "b");
    assert_eq!(prefix[0].resume_instance_id, None);
    assert_eq!(plan_node_ids(&prefix[0].plan), vec!["n_0".to_owned()]);
    assert_eq!(
        fresh, 1,
        "spent lane consumes exactly one fresh corpus draw"
    );
    assert!(
        prefix
            .iter()
            .all(|entry| !entry.plan.graph.nodes.is_empty())
    );
    let (single_pass, fresh) = build_profiling_resume_lane_plans(
        &corpus,
        &named_concurrency_phase("profiling"),
        TStarWindow::default(),
        &handoff,
        None,
        false,
    );
    assert_eq!(fresh, 0);
    assert!(
        single_pass
            .iter()
            .all(|entry| !entry.plan.graph.nodes.is_empty())
    );
    assert_eq!(single_pass[0].resume_instance_id, None);
}

#[test]
fn profiling_resume_without_matching_lane_equals_tstar_split() {
    let window = TStarWindow::default();
    let base = apply_tstar_split(
        &tstar_chain_plan(),
        &named_concurrency_phase("profiling"),
        window,
    );

    let empty = GraphWarmupHandoff::default();
    let (prefix_empty, fresh_empty) = build_profiling_resume_lane_plans(
        &tstar_chain_plan(),
        &named_concurrency_phase("profiling"),
        window,
        &empty,
        Some(1),
        true,
    );
    assert_eq!(prefix_empty.len(), 1);
    assert_eq!(plan_node_ids(&prefix_empty[0].plan), node_ids(&base));
    assert_eq!(fresh_empty, 0);

    let foreign = GraphWarmupHandoff {
        lanes: BTreeMap::from([(
            0u64,
            LaneHandoff {
                template_trace_id: "not-in-corpus".to_owned(),
                ..Default::default()
            },
        )]),
        ..Default::default()
    };
    let (prefix_foreign, _) = build_profiling_resume_lane_plans(
        &tstar_chain_plan(),
        &named_concurrency_phase("profiling"),
        window,
        &foreign,
        Some(1),
        true,
    );
    assert_eq!(prefix_foreign.len(), 1);
    assert_eq!(plan_node_ids(&prefix_foreign[0].plan), node_ids(&base));
    assert_eq!(prefix_foreign[0].resume_instance_id, None);
}

fn lane_resume_source(
    prefix: Vec<LaneResumePlan>,
    session_limit: Option<u64>,
    request_limit: Option<u64>,
    partition: ModuloWorkerGroupPartition,
) -> LaneResumeGraphTraceSource {
    lane_resume_source_with_recycle(
        prefix,
        vec![pressure_one_node_plan("t")],
        session_limit,
        request_limit,
        0,
        partition,
    )
}

fn lane_resume_source_with_recycle(
    prefix: Vec<LaneResumePlan>,
    recycle_plans: Vec<GraphTracePlan>,
    session_limit: Option<u64>,
    request_limit: Option<u64>,
    local_start_ordinal: u64,
    partition: ModuloWorkerGroupPartition,
) -> LaneResumeGraphTraceSource {
    LaneResumeGraphTraceSource::new(
        prefix,
        recycle_plans,
        session_limit,
        request_limit,
        // Match production: every source in this phase consumes the group's
        // strided identity space, independent of its local corpus draw cursor.
        trace_instance_sequence_for_partition(Some(partition)).unwrap(),
        local_start_ordinal,
        TStarWindow::default(),
        Some(partition),
        false,
    )
    .unwrap()
}

fn drawn_trace_ids(source: &LaneResumeGraphTraceSource) -> Vec<String> {
    let mut ids = Vec::new();
    loop {
        match source.next_trace_blocking() {
            Ok(Some(plan)) => ids.push(plan.profiling.trace.id),
            Ok(None) => return ids,
            Err(error) => panic!("after {ids:?}: {error}"),
        }
    }
}

#[test]
fn full_pass_resume_replaces_the_warmed_root_at_its_rotated_position() {
    let window = TStarWindow {
        sampling_strategy: GraphSamplingStrategy::Shuffle,
        ..TStarWindow::default()
    };
    let plans = (0..4)
        .map(|index| pressure_one_node_plan(&index.to_string()))
        .collect::<Vec<_>>();
    let warmed = window.recycle_draw().index(0, plans.len()).to_string();
    let prefix = vec![LaneResumePlan {
        lane: 0,
        plan: pressure_one_node_plan(&warmed),
        resume_instance_id: Some(format!("{warmed}::warmed")),
        resume_request_identity: None,
    }];
    let source = LaneResumeGraphTraceSource::new(
        prefix,
        plans,
        Some(4),
        None,
        GraphTraceInstanceSequence::default(),
        1,
        window,
        Some(ModuloWorkerGroupPartition::direct()),
        true,
    )
    .unwrap();
    let ids = drawn_trace_ids(&source);
    assert_eq!(ids.len(), 4, "{ids:?}");
    assert_eq!(ids.iter().collect::<HashSet<_>>().len(), 4, "{ids:?}");
    assert_eq!(ids.last(), Some(&format!("{warmed}::warmed")));
    for root in (0..4).map(|index| index.to_string()) {
        assert_eq!(
            ids.iter()
                .filter(|id| id.starts_with(&format!("{root}::")))
                .count(),
            1,
            "{ids:?}"
        );
    }
}

#[test]
fn full_pass_covers_wrapping_and_skipped_warmup_history() {
    for cursor in [1, 99] {
        let source = LaneResumeGraphTraceSource::new(
            Vec::new(),
            (0..4)
                .map(|index| pressure_one_node_plan(&index.to_string()))
                .collect(),
            Some(4),
            None,
            GraphTraceInstanceSequence::default(),
            cursor,
            TStarWindow {
                sampling_strategy: GraphSamplingStrategy::Shuffle,
                ..TStarWindow::default()
            },
            Some(ModuloWorkerGroupPartition::direct()),
            true,
        )
        .unwrap();
        let ids = drawn_trace_ids(&source);
        let draw = TStarWindow {
            sampling_strategy: GraphSamplingStrategy::Shuffle,
            ..TStarWindow::default()
        }
        .recycle_draw();
        let epoch_start = cursor - cursor % 4;
        let pass_cursor = cursor % 4;
        let expected = (0..4)
            .map(|offset| {
                draw.index(epoch_start + (pass_cursor + offset) % 4, 4)
                    .to_string()
            })
            .collect::<Vec<_>>();
        let actual = ids
            .iter()
            .map(|id| id.split("::").next().unwrap().to_owned())
            .collect::<Vec<_>>();
        assert_eq!(actual, expected, "cursor {cursor}: {ids:?}");
    }
}

#[test]
fn full_pass_resume_preserves_an_authored_request_budget() {
    let source = LaneResumeGraphTraceSource::new(
        Vec::new(),
        (0..4)
            .map(|index| pressure_one_node_plan(&index.to_string()))
            .collect(),
        Some(4),
        Some(2),
        GraphTraceInstanceSequence::default(),
        1,
        TStarWindow::default(),
        Some(ModuloWorkerGroupPartition::direct()),
        true,
    )
    .unwrap();
    assert_eq!(drawn_trace_ids(&source).len(), 2);
}

#[test]
fn full_pass_request_cap_can_stop_before_a_resume_prefix() {
    let source = LaneResumeGraphTraceSource::new(
        vec![LaneResumePlan {
            lane: 0,
            plan: pressure_one_node_plan("0"),
            resume_instance_id: Some("0::warmed".into()),
            resume_request_identity: None,
        }],
        (0..4)
            .map(|index| pressure_one_node_plan(&index.to_string()))
            .collect(),
        Some(4),
        Some(1),
        GraphTraceInstanceSequence::default(),
        1,
        TStarWindow::default(),
        Some(ModuloWorkerGroupPartition::direct()),
        true,
    )
    .unwrap();
    let ids = drawn_trace_ids(&source);
    assert_eq!(ids.len(), 1, "{ids:?}");
    assert!(ids[0].starts_with("1::"), "{ids:?}");
}

#[test]
fn full_pass_resume_rejects_duplicate_and_unmatched_warmup_roots() {
    let duplicate = || LaneResumePlan {
        lane: 0,
        plan: pressure_one_node_plan("0"),
        resume_instance_id: Some("0::warmed".into()),
        resume_request_identity: None,
    };
    let error = LaneResumeGraphTraceSource::new(
        vec![duplicate(), duplicate()],
        (0..2)
            .map(|index| pressure_one_node_plan(&index.to_string()))
            .collect(),
        Some(2),
        None,
        GraphTraceInstanceSequence::default(),
        0,
        TStarWindow::default(),
        Some(ModuloWorkerGroupPartition::direct()),
        true,
    )
    .map_or_else(
        |error| error,
        |_| panic!("duplicate warmup roots must fail closed"),
    );
    assert!(error.to_string().contains("duplicate warmup roots"));

    let source = LaneResumeGraphTraceSource::new(
        vec![LaneResumePlan {
            lane: 0,
            plan: pressure_one_node_plan("unmatched"),
            resume_instance_id: Some("unmatched::warmed".into()),
            resume_request_identity: None,
        }],
        (0..2)
            .map(|index| pressure_one_node_plan(&index.to_string()))
            .collect(),
        Some(2),
        None,
        GraphTraceInstanceSequence::default(),
        0,
        TStarWindow::default(),
        Some(ModuloWorkerGroupPartition::direct()),
        true,
    )
    .unwrap();
    for _ in 0..2 {
        let _ = source.next_trace_blocking().unwrap();
    }
    let error = match source.next_trace_blocking() {
        Err(error) => error,
        Ok(_) => panic!("an unmatched warmup root must fail instead of exceeding the budget"),
    };
    assert!(
        error
            .to_string()
            .contains("could not place warmup resume roots")
    );
}

#[test]
fn sequential_full_pass_continues_at_the_warmup_cursor_and_resumes_the_wrapped_root() {
    let prefix = vec![LaneResumePlan {
        lane: 0,
        plan: pressure_one_node_plan("0"),
        resume_instance_id: Some("0::warmed".into()),
        resume_request_identity: None,
    }];
    let source = LaneResumeGraphTraceSource::new(
        prefix,
        (0..4)
            .map(|index| pressure_one_node_plan(&index.to_string()))
            .collect(),
        Some(4),
        None,
        GraphTraceInstanceSequence::default(),
        1,
        TStarWindow::default(),
        Some(ModuloWorkerGroupPartition::direct()),
        true,
    )
    .unwrap();
    let ids = drawn_trace_ids(&source);
    assert_eq!(ids.len(), 4, "{ids:?}");
    for (index, id) in ids[..3].iter().enumerate() {
        assert!(id.starts_with(&format!("{}::", index + 1)), "{ids:?}");
    }
    assert_eq!(ids[3], "0::warmed");
}

#[test]
fn distributed_full_pass_resume_uses_one_shared_remaining_corpus() {
    for sampling_strategy in [
        GraphSamplingStrategy::Sequential,
        GraphSamplingStrategy::Shuffle,
    ] {
        let window = TStarWindow {
            sampling_strategy,
            ..TStarWindow::default()
        };
        let plans = (0..4)
            .map(|index| pressure_one_node_plan(&index.to_string()))
            .collect::<Vec<_>>();
        let mut all_ids = Vec::new();
        for group in 0..2u32 {
            let partition = ModuloWorkerGroupPartition::new(group, 2).unwrap();
            let warmed = window.recycle_draw().index(u64::from(group), plans.len());
            let prefix = vec![LaneResumePlan {
                lane: 0,
                plan: plans[warmed].clone(),
                resume_instance_id: Some(format!("{warmed}::warmed-{group}")),
                resume_request_identity: None,
            }];
            let source = LaneResumeGraphTraceSource::new(
                prefix,
                plans.clone(),
                Some(4),
                None,
                trace_instance_sequence_for_partition(Some(partition)).unwrap(),
                1,
                window,
                Some(partition),
                true,
            )
            .unwrap();
            all_ids.extend(drawn_trace_ids(&source));
        }
        assert_eq!(all_ids.len(), 4, "{sampling_strategy:?}: {all_ids:?}");
        assert_eq!(
            all_ids.iter().collect::<HashSet<_>>().len(),
            4,
            "{sampling_strategy:?}: {all_ids:?}"
        );
        for root in 0..4 {
            let prefix = format!("{root}::");
            assert_eq!(
                all_ids.iter().filter(|id| id.starts_with(&prefix)).count(),
                1,
                "{sampling_strategy:?}: {all_ids:?}"
            );
        }
        for group in 0..2u32 {
            let warmed = window.recycle_draw().index(u64::from(group), plans.len());
            assert!(
                all_ids
                    .iter()
                    .any(|id| id == &format!("{warmed}::warmed-{group}")),
                "{sampling_strategy:?}: {all_ids:?}"
            );
        }
    }
}

#[test]
fn distributed_full_pass_preserves_resume_ownership_when_groups_do_not_divide_the_corpus() {
    let plans = (0..4)
        .map(|index| pressure_one_node_plan(&index.to_string()))
        .collect::<Vec<_>>();
    let mut all_ids = Vec::new();
    for group in 0..3u32 {
        let partition = ModuloWorkerGroupPartition::new(group, 3).unwrap();
        let prefix = vec![LaneResumePlan {
            lane: 0,
            plan: plans[group as usize].clone(),
            resume_instance_id: Some(format!("{group}::warmed-{group}")),
            resume_request_identity: None,
        }];
        let source = LaneResumeGraphTraceSource::new(
            prefix,
            plans.clone(),
            Some(4),
            None,
            trace_instance_sequence_for_partition(Some(partition)).unwrap(),
            3,
            TStarWindow::default(),
            Some(partition),
            true,
        )
        .unwrap();
        all_ids.extend(drawn_trace_ids(&source));
    }
    assert_eq!(all_ids.len(), 4, "{all_ids:?}");
    assert_eq!(
        all_ids.iter().collect::<HashSet<_>>().len(),
        4,
        "{all_ids:?}"
    );
    for root in 0..4 {
        let prefix = format!("{root}::");
        assert_eq!(
            all_ids.iter().filter(|id| id.starts_with(&prefix)).count(),
            1,
            "{all_ids:?}"
        );
    }
    for group in 0..3u32 {
        assert!(
            all_ids
                .iter()
                .any(|id| id == &format!("{group}::warmed-{group}")),
            "{all_ids:?}"
        );
    }
}

#[test]
fn lane_resume_source_truncates_prefix_at_session_budget() {
    let prefix = (0..3)
        .map(|lane| LaneResumePlan {
            lane,
            plan: pressure_one_node_plan("t"),
            resume_instance_id: Some(format!("t::warmup-{lane}")),
            resume_request_identity: None,
        })
        .collect();
    let source = lane_resume_source(prefix, Some(2), None, ModuloWorkerGroupPartition::direct());

    assert_eq!(drawn_trace_ids(&source), vec!["t::warmup-0", "t::warmup-1"]);
}

#[test]
fn lane_resume_source_counts_prefix_and_recycle_against_one_session_budget() {
    let prefix = vec![
        LaneResumePlan {
            lane: 0,
            plan: pressure_one_node_plan("t"),
            resume_instance_id: None,
            resume_request_identity: None,
        },
        LaneResumePlan {
            lane: 1,
            plan: pressure_one_node_plan("t"),
            resume_instance_id: None,
            resume_request_identity: None,
        },
    ];
    let source = lane_resume_source(prefix, Some(4), None, ModuloWorkerGroupPartition::direct());
    assert_eq!(
        drawn_trace_ids(&source),
        vec![
            "t::resume-lane-0::instance-0".to_owned(),
            "t::resume-lane-1::instance-1".to_owned(),
            "t::instance-2".to_owned(),
            "t::instance-3".to_owned(),
        ]
    );
}

#[test]
fn lane_resume_source_stops_before_an_over_budget_prefix_trace() {
    let prefix = vec![
        LaneResumePlan {
            lane: 0,
            plan: pressure_one_node_plan("one"),
            resume_instance_id: None,
            resume_request_identity: None,
        },
        LaneResumePlan {
            lane: 1,
            plan: tstar_chain_plan().remove(0),
            resume_instance_id: None,
            resume_request_identity: None,
        },
    ];
    let source = lane_resume_source(prefix, None, Some(2), ModuloWorkerGroupPartition::direct());

    assert_eq!(
        drawn_trace_ids(&source),
        vec!["one::resume-lane-0::instance-0"]
    );
}

#[test]
fn lane_resume_source_fallback_ids_survive_cross_worker_group_fold() {
    let source = |worker_group_id| {
        lane_resume_source(
            vec![LaneResumePlan {
                lane: 0,
                plan: pressure_one_node_plan("prefix"),
                resume_instance_id: None,
                resume_request_identity: None,
            }],
            Some(2),
            None,
            ModuloWorkerGroupPartition::new(worker_group_id, 2).unwrap(),
        )
    };
    let ids = [source(0), source(1)]
        .iter()
        .flat_map(drawn_trace_ids)
        .collect::<Vec<_>>();
    let folded_ids = ids.iter().collect::<BTreeSet<_>>();

    assert_eq!(folded_ids.len(), 2);
    assert_eq!(
        ids,
        vec![
            "prefix::resume-worker-group-0-lane-0::instance-0",
            "prefix::resume-worker-group-1-lane-0::instance-1",
        ]
    );
}

/// Worker groups still receive disjoint ordinals, but those ordinals are now
/// **phase-local** rather than `local_cursor * worker_count + group`.
///
/// The corpus cursor and the identity ordinal were separated deliberately: a
/// time-bounded warm-up consumes a variable number of corpus entries, so letting
/// the cursor drive identity made every later id depend on how much warm-up ran.
/// The stride survives — group 0 takes even ordinals, group 1 odd — which is the
/// property this test exists for.
#[test]
fn lane_resume_source_gives_each_worker_group_disjoint_phase_local_ordinals() {
    let make_prefix = || {
        vec![LaneResumePlan {
            lane: 0,
            plan: pressure_one_node_plan("prefix"),
            resume_instance_id: None,
            resume_request_identity: None,
        }]
    };
    let recycle = || {
        vec![
            pressure_one_node_plan("a"),
            pressure_one_node_plan("b"),
            pressure_one_node_plan("c"),
        ]
    };
    let handoff_cursor = 5;
    let worker_group_0 = lane_resume_source_with_recycle(
        make_prefix(),
        recycle(),
        Some(5),
        None,
        handoff_cursor,
        ModuloWorkerGroupPartition::new(0, 2).unwrap(),
    );
    let worker_group_1 = lane_resume_source_with_recycle(
        make_prefix(),
        recycle(),
        Some(5),
        None,
        handoff_cursor,
        ModuloWorkerGroupPartition::new(1, 2).unwrap(),
    );

    let worker_group_0_ids = drawn_trace_ids(&worker_group_0);
    let worker_group_1_ids = drawn_trace_ids(&worker_group_1);

    // Contract progression: corpus-cursor base (10,12) -> phase-local base
    // (0,2) -> shared strided consumption (2,4). The fresh fallback consumed
    // group 0's 0 and group 1's 1; recycling must not restart those identities.
    // Corpus draw selection remains b,a / c, and the session counts are unchanged.
    assert_eq!(&worker_group_0_ids[1..], ["b::instance-2", "a::instance-4"]);
    assert_eq!(&worker_group_1_ids[1..], ["c::instance-3"]);
}

#[test]
fn lane_resume_source_uneven_distributed_concurrency_keeps_groups_disjoint_from_a_phase_local_base()
{
    let prefix = |global_ordinals: &[u64]| {
        global_ordinals
            .iter()
            .enumerate()
            .map(|(lane, ordinal)| LaneResumePlan {
                lane: lane as u64,
                plan: pressure_one_node_plan("prefix"),
                resume_instance_id: Some(format!("warmup-{ordinal}")),
                resume_request_identity: None,
            })
            .collect()
    };
    let source = |worker_group_id, local_cursor, prefix| {
        lane_resume_source_with_recycle(
            prefix,
            vec![pressure_one_node_plan("t")],
            Some(8),
            None,
            local_cursor,
            ModuloWorkerGroupPartition::new(worker_group_id, 3).unwrap(),
        )
    };

    let worker_group_0 = source(0, 2, prefix(&[0, 3]));
    let worker_group_1 = source(1, 1, prefix(&[1]));
    let worker_group_2 = source(2, 1, prefix(&[2]));

    assert_eq!(
        drawn_trace_ids(&worker_group_0),
        vec!["warmup-0", "warmup-3", "t::instance-0"]
    );
    assert_eq!(
        drawn_trace_ids(&worker_group_1),
        vec!["warmup-1", "t::instance-1", "t::instance-4"]
    );
    assert_eq!(
        drawn_trace_ids(&worker_group_2),
        vec!["warmup-2", "t::instance-2"]
    );
}

#[test]
fn lane_resume_source_reuses_pressure_instance_id_for_marker_continuity() {
    let prefix = vec![
        LaneResumePlan {
            lane: 0,
            plan: pressure_one_node_plan("t"),
            resume_instance_id: Some("t::inst-0".to_owned()),
            resume_request_identity: None,
        },
        LaneResumePlan {
            lane: 1,
            plan: pressure_one_node_plan("t"),
            resume_instance_id: Some("t::inst-1".to_owned()),
            resume_request_identity: None,
        },
    ];
    let source = lane_resume_source(prefix, Some(4), None, ModuloWorkerGroupPartition::direct());
    assert_eq!(
        drawn_trace_ids(&source),
        vec![
            "t::inst-0".to_owned(),
            "t::inst-1".to_owned(),
            "t::instance-0".to_owned(),
            "t::instance-1".to_owned(),
        ]
    );
}

#[tokio::test]
async fn lane_resume_source_reports_template_for_prefix_and_recycle() {
    let source = lane_resume_source(
        vec![LaneResumePlan {
            lane: 0,
            plan: pressure_one_node_plan("t"),
            resume_instance_id: Some("warmup-instance".to_owned()),
            resume_request_identity: None,
        }],
        Some(2),
        None,
        ModuloWorkerGroupPartition::direct(),
    );
    let (prefix, prefix_template) = source.next_trace_with_template().await.unwrap().unwrap();
    assert_eq!(prefix.profiling.trace.id, "warmup-instance");
    assert_eq!(prefix_template, "t");
    let (recycle, recycle_template) = source.next_trace_with_template().await.unwrap().unwrap();
    assert_eq!(recycle.profiling.trace.id, "t::instance-0");
    assert_eq!(recycle_template, "t");
}

#[test]
fn build_profiling_resume_lane_plans_carries_pressure_instance_id() {
    let window = TStarWindow::default();
    let handoff = GraphWarmupHandoff {
        lanes: BTreeMap::from([(
            0u64,
            LaneHandoff {
                template_trace_id: "t".to_owned(),
                template_occurrence: 0,
                instance_id: "t::inst-0".to_owned(),
                request_identity: None,
                t_star_us: 0.0,
                executed_node_ids: BTreeSet::from(["n_0".to_owned()]),
            },
        )]),
        corpus_cursor: 1,
        pressure_lane_count: 1,
    };
    let (prefix, _) = build_profiling_resume_lane_plans(
        &tstar_chain_plan(),
        &named_concurrency_phase("profiling"),
        window,
        &handoff,
        Some(1),
        true,
    );
    assert_eq!(prefix.len(), 1);
    assert_eq!(prefix[0].resume_instance_id.as_deref(), Some("t::inst-0"));
}

#[test]
fn build_graph_trace_source_resumes_from_corpus_cursor() {
    let plans = vec![
        pressure_one_node_plan("a"),
        pressure_one_node_plan("b"),
        pressure_one_node_plan("c"),
    ];
    let source = build_graph_trace_source(
        plans,
        Some(3),
        None,
        GraphTraceInstanceSequence::default(),
        4,
        None,
        TStarWindow::default(),
        None,
        None,
    )
    .unwrap();
    let drawn: Vec<String> = std::iter::from_fn(|| {
        source.next_trace_blocking().unwrap().map(|plan| {
            plan.profiling
                .trace
                .id
                .split_once("::")
                .unwrap()
                .0
                .to_owned()
        })
    })
    .collect();
    assert_eq!(drawn, vec!["b", "c", "a"]);
}

#[test]
fn build_graph_trace_source_zero_cursor_is_unchanged() {
    let plans = vec![pressure_one_node_plan("a"), pressure_one_node_plan("b")];
    let source = build_graph_trace_source(
        plans,
        Some(2),
        None,
        GraphTraceInstanceSequence::default(),
        0,
        None,
        TStarWindow::default(),
        None,
        None,
    )
    .unwrap();
    let drawn: Vec<String> = std::iter::from_fn(|| {
        source.next_trace_blocking().unwrap().map(|plan| {
            plan.profiling
                .trace
                .id
                .split_once("::")
                .unwrap()
                .0
                .to_owned()
        })
    })
    .collect();
    assert_eq!(drawn, vec!["a", "b"]);
}

/// Sending is counted per issued wire request, never from the trace's planned
/// node count.
///
/// Booking the plan at admission made `requests_sent` equal the trace's planned
/// node count, so a duration-bounded run reported its entire planned workload as
/// sent and as completed while the record count showed what actually ran.
#[test]
fn admission_books_no_sends_until_a_node_is_issued() {
    let sink = Rc::new(RecordingGraphPhaseProgressSink::default());
    let failures = Rc::new(GraphPhaseFailures::default());
    let (progress, _) = progress(sink.clone(), failures.clone());
    let trace_id = "dispatch-counted";
    progress.admit(&TraceAdmissionInfo {
        trace_id: trace_id.into(),
        node_count: 4,
        arrival_ns: 0,
    });
    assert!(
        sink.sent.borrow().is_empty(),
        "admission must not book the planned node count as sent: {:?}",
        sink.sent.borrow(),
    );
    assert_eq!(
        progress.traces.borrow()[trace_id].expected_nodes,
        0,
        "the expected count grows from issues, not from the plan",
    );

    progress.issued(trace_id);
    progress.issued(trace_id);
    assert_eq!(
        sink.sent.borrow().len(),
        2,
        "two issues book two sends: {:?}",
        sink.sent.borrow(),
    );
    assert_eq!(
        progress.traces.borrow()[trace_id].expected_nodes,
        2,
        "the expected count follows the issues",
    );
    assert!(
        failures.first().is_none(),
        "no accounting failure: {:?}",
        failures.first(),
    );
}

/// The branch-work lease is not cap-gated: an uncapped graph phase holds it for
/// every measured trace. That is what keeps sending open while the trace issues
/// reactive children after the source drains, and it is why the phase's
/// sending-complete timestamp is the last trace's completion rather than its
/// admission — the attribution the phase-timing fields report.
#[test]
fn an_uncapped_trace_holds_a_branch_work_lease_until_it_completes() {
    let sink = Rc::new(RecordingGraphPhaseProgressSink::default());
    let failures = Rc::new(GraphPhaseFailures::default());
    // `progress()` builds a tracker with no request budget: the uncapped shape.
    let (progress, _) = progress(sink.clone(), failures.clone());
    let trace_id = "uncapped";
    progress.admit(&TraceAdmissionInfo {
        trace_id: trace_id.into(),
        node_count: 1,
        arrival_ns: 0,
    });
    assert_eq!(
        sink.branch_work.get(),
        1,
        "an uncapped trace must take the lease; without it the source drain \
         would freeze sending while the trace still issues children",
    );
    progress.complete(trace_id, 1, false, &Ok(TraceCompletion::Exhausted));
    assert_eq!(sink.branch_work.get(), 0, "completion releases the lease");
    assert!(
        failures.first().is_none(),
        "the lease lifecycle is not a failure: {:?}",
        failures.first(),
    );
}

/// A shortfall is an issued request that did not return — a genuinely dropped
/// record — never a branch the cutoff skipped, because a skipped branch was
/// never issued and so never entered the expected count.
#[test]
fn shortfall_is_an_issued_request_not_a_skipped_branch() {
    let sink = Rc::new(RecordingGraphPhaseProgressSink::default());
    let failures = Rc::new(GraphPhaseFailures::default());
    let (progress, _) = progress(sink.clone(), failures.clone());
    let trace_id = "issued-shortfall";
    progress.admit(&TraceAdmissionInfo {
        trace_id: trace_id.into(),
        node_count: 4,
        arrival_ns: 0,
    });
    // Two of the four planned nodes were issued; one returned.
    progress.issued(trace_id);
    progress.issued(trace_id);
    let record = graph_phase_record(trace_id, false, false);
    assert!(progress.finish_fixture_record(trace_id, &record));

    // The sending deadline cuts the trace off.
    progress.note_sending_cutoff_truncations();
    progress.complete(trace_id, 4, true, &Ok(TraceCompletion::Exhausted));

    let returned = sink.returned.borrow();
    assert_eq!(
        returned.len(),
        2,
        "one real return plus one synthesised for the issued-but-unreturned request",
    );
    assert!(
        !returned[1].cancelled,
        "an issued request that did not return is a drop, not a cancellation: {:?}",
        returned[1],
    );
    assert!(
        returned[1].errored,
        "the drop must stay visible as an error: {:?}",
        returned[1],
    );
    assert!(
        failures
            .first()
            .is_some_and(|failure| failure.contains("without 1 accounted node records")),
        "the shortfall must stay visible: {:?}",
        failures.first(),
    );
}

/// A trace that issued nothing books nothing: the cutoff that cut it off before
/// its first dispatch leaves the sent and completed populations untouched.
#[test]
fn a_trace_cut_off_before_its_first_issue_books_nothing() {
    let sink = Rc::new(RecordingGraphPhaseProgressSink::default());
    let failures = Rc::new(GraphPhaseFailures::default());
    let (progress, _) = progress(sink.clone(), failures.clone());
    let trace_id = "never-issued";
    progress.admit(&TraceAdmissionInfo {
        trace_id: trace_id.into(),
        node_count: 4,
        arrival_ns: 0,
    });
    progress.note_sending_cutoff_truncations();
    progress.complete(trace_id, 4, true, &Ok(TraceCompletion::Exhausted));

    assert!(
        sink.returned.borrow().is_empty(),
        "nothing was issued, so nothing may be booked as returned: {:?}",
        sink.returned.borrow(),
    );
    assert!(
        sink.sent.borrow().is_empty(),
        "nothing was issued, so nothing may be booked as sent: {:?}",
        sink.sent.borrow(),
    );
}

/// A chain issues and finishes one node at a time, so returns catch up with
/// issues at every step. The session terminal must still be booked exactly once:
/// `expected_nodes` grows per issue, so deciding it on a catch-up would close
/// the session on every node.
#[test]
fn interleaved_issue_and_finish_books_one_session_terminal() {
    let sink = Rc::new(RecordingGraphPhaseProgressSink::default());
    let failures = Rc::new(GraphPhaseFailures::default());
    let (progress, _) = progress(sink.clone(), failures.clone());
    let trace_id = "chain";
    progress.admit(&TraceAdmissionInfo {
        trace_id: trace_id.into(),
        node_count: 2,
        arrival_ns: 0,
    });

    // A -> B, one node at a time, the order a chain actually produces.
    for index in 0..2u128 {
        progress.issued(trace_id);
        let mut record = graph_phase_record(trace_id, false, false);
        record.uuid = Uuid::from_u128(index + 1);
        assert!(progress.finish_fixture_record(trace_id, &record));
    }
    progress.complete(trace_id, 2, true, &Ok(TraceCompletion::Exhausted));

    assert_eq!(
        sink.session_terminals.get(),
        1,
        "one trace books one session terminal",
    );
    let returned = sink.returned.borrow();
    assert_eq!(returned.len(), 2, "two nodes, two returns");
    assert!(
        returned.iter().all(|one| !one.completes_session),
        "returns never carry the session terminal: {returned:?}",
    );
    assert!(
        failures.first().is_none(),
        "no accounting failure: {:?}",
        failures.first(),
    );
}

#[test]
fn phase_local_fresh_numbers_preserve_explicit_warmup_continuations() {
    let plans = vec![pressure_one_node_plan("a")];
    let phase = concurrency_phase(1, Some(2));
    let handoff = GraphWarmupHandoff {
        lanes: BTreeMap::from([(
            0,
            LaneHandoff {
                template_trace_id: "a".into(),
                template_occurrence: 0,
                instance_id: "a::warmed::instance-91".into(),
                request_identity: Some("a::primer::instance-90".into()),
                t_star_us: 0.0,
                executed_node_ids: Default::default(),
            },
        )]),
        corpus_cursor: 1,
        pressure_lane_count: 1,
    };
    let (prefix, _) = build_profiling_resume_lane_plans(
        &plans,
        &phase,
        TStarWindow::default(),
        &handoff,
        Some(2),
        true,
    );
    let source = LaneResumeGraphTraceSource::new(
        prefix,
        plans,
        Some(2),
        None,
        GraphTraceInstanceSequence::default().in_phase(1),
        1,
        TStarWindow::default(),
        None,
        false,
    )
    .unwrap();
    let resumed = source.next_trace_blocking().unwrap().unwrap();
    assert_eq!(resumed.profiling.trace.id, "a::warmed::instance-91");
    assert_eq!(resumed.wire_identity(), "a::primer::instance-90");
    let fresh = source.next_trace_blocking().unwrap().unwrap();
    assert_eq!(fresh.profiling.trace.id, "phase-1::a::instance-0");
    assert!(fresh.request_identity.is_none());
}

/// Exercise the actual phase-to-backend producer boundary with two group
/// identities. Controller instance names are global; autonomous names may be local.
#[test]
fn controller_identity_namespace_ignores_group_placement_but_autonomous_keeps_it() {
    struct CaptureIdentity(RefCell<Vec<uuid::Uuid>>);
    impl GraphPhaseBackendFactory for CaptureIdentity {
        fn prepare_backend(
            &self,
            config: GraphPhaseBackendConfig,
        ) -> Result<PreparedGraphPhaseBackend> {
            assert_eq!(config.run_seed, 7);
            assert_eq!(config.phase_index, 3);
            let scope = crate::graph::request_identity::source_scope(
                config.run_seed,
                config.phase_index,
                config.identity_partition,
            );
            self.0.borrow_mut().push(
                crate::graph::request_identity::NodeRequestIdentities::new(scope)
                    .mint("template::instance-2", "node")?,
            );
            NoopGraphPhaseBackendFactory.prepare_backend(config)
        }
    }
    // Empty graphs are pruned before backend preparation. Keep one real root
    // per autonomous partition so both groups reach the boundary under test.
    let mut input = wrap_policy_input(2);
    input.programs = (0..2)
        .map(|group| {
            GraphTraceProgram::static_graph(pressure_one_node_plan(&format!("template-{group}")))
        })
        .collect();
    input.metadata.format = "dag_jsonl".into();
    input.metadata.node_count = 2;
    let phase = concurrency_phase(1, Some(4));
    let lane = crate::graph::credit_work::ControllerGraphLane::new(Rc::new(UnusedCreditLane));
    for controller in [false, true] {
        let backend = CaptureIdentity(RefCell::new(Vec::new()));
        for group in 0..2 {
            let partition = Some(ModuloWorkerGroupPartition::new(group, 2).unwrap());
            prepare_graph_phase(
                3,
                Some(3),
                &phase,
                phase_recorded_schedule(
                    &input.metadata.format,
                    std::slice::from_ref(&phase),
                    &phase,
                ),
                "benchmark",
                Path::new("."),
                &input,
                Rc::new(aiperf_core::clock::SimClock::new()),
                None,
                RngRoot::new(Some(7)),
                TStarWindow::default(),
                trace_instance_sequence_for_partition(partition).unwrap(),
                GraphReportSessionSequence::new(partition),
                Some(Rc::new(SlotPool::new(1))),
                &backend,
                OnFailure::Abort,
                None,
                controller.then_some(&lane),
                false,
                partition,
                &mut None,
            )
            .unwrap();
        }
        let ids = backend.0.borrow();
        assert_eq!(ids.len(), 2);
        if controller {
            assert_eq!(ids[0], ids[1]);
        } else {
            assert_ne!(ids[0], ids[1]);
        }
    }
}

#[test]
fn branch_stats_fold_preserves_orchestrator_counters() {
    let sink = Rc::new(RecordingGraphPhaseProgressSink::default());
    let failures = Rc::new(GraphPhaseFailures::default());
    let (progress, _) = progress(sink, failures);
    let captured = Rc::new(RefCell::new(Vec::new()));
    let supplement = Rc::new(RefCell::new(GraphPhaseSupplement::new()));
    for event in [
        GraphExecutionEvent::BranchTally {
            trace_id: "gated".into(),
            children_spawned: 2,
            children_completed: 2,
            children_errored: 0,
            children_truncated: 0,
            children_delayed: 1,
            joins_suppressed: 0,
            parents_suspended: 1,
            parents_resumed: 1,
            graphs_admitted: 1,
            graphs_completed_to_end: 1,
        },
        GraphExecutionEvent::BranchTally {
            trace_id: "fire-and-forget".into(),
            children_spawned: 2,
            children_completed: 1,
            children_errored: 1,
            children_truncated: 0,
            children_delayed: 0,
            joins_suppressed: 1,
            parents_suspended: 0,
            parents_resumed: 0,
            graphs_admitted: 1,
            graphs_completed_to_end: 0,
        },
    ] {
        ingest_graph_execution_event(
            &captured,
            &supplement,
            None,
            &progress,
            GraphEventCallbacks::default(),
            None,
            event,
        );
    }
    let expected = BranchStats {
        children_spawned: 4,
        children_completed: 3,
        children_errored: 1,
        children_delayed: 1,
        joins_suppressed: 1,
        parents_suspended: 1,
        parents_resumed: 1,
        graphs_admitted: 2,
        graphs_completed_to_end: 1,
        ..BranchStats::default()
    };

    assert_eq!(finish_branch_stats(&progress.branch_tally), Some(expected));
    assert!(progress.branch_tally.borrow().is_none());
}

/// Reports every LLM node of each dispatched program through the phase's
/// ordered event lane, then resolves the trace at the same Clock instant.
struct InstantReportPlacement {
    events: Arc<dyn GraphExecutionEventSink>,
    next_uuid: Cell<u128>,
    dispatched: Rc<RefCell<Vec<String>>>,
}

#[async_trait::async_trait(?Send)]
impl TracePlacement for InstantReportPlacement {
    async fn execute_trace(
        &self,
        program: GraphTraceProgram,
        _cancellation: Option<crate::graph::execution::TraceCancellation>,
    ) -> Result<TraceCompletion, TraceError> {
        let trace_id = program.profiling.trace.id.clone();
        self.dispatched.borrow_mut().push(trace_id.clone());
        let nodes = program
            .profiling
            .graph
            .nodes
            .iter()
            .filter(|(_, node)| node.as_llm().is_some())
            .map(|(node_id, _)| node_id.clone())
            .collect::<Vec<_>>();
        for node_id in nodes {
            let uuid = self.next_uuid.get() + 1;
            self.next_uuid.set(uuid);
            let mut record = graph_phase_record(&trace_id, false, false);
            record.uuid = Uuid::from_u128(uuid);
            emit_fixture_report(
                self.events.as_ref(),
                GraphExecutionEvent::Record {
                    trace_id: trace_id.clone(),
                    record: Box::new(record),
                    node_id: Some(node_id),
                    issue: None,
                    provider_origin: None,
                },
            )?;
        }
        Ok(TraceCompletion::completed_by_node())
    }

    async fn finish_trace_reports(
        &self,
        _trace_id: &str,
        execution: Result<TraceCompletion, TraceError>,
    ) -> crate::graph::execution::TraceFinalization {
        // These fixture operations publish synchronously and own no report tail.
        crate::graph::execution::TraceFinalization::reportless(execution)
    }
}

struct InstantReportBackendFactory {
    dispatched: Rc<RefCell<Vec<String>>>,
}

impl GraphPhaseBackendFactory for InstantReportBackendFactory {
    fn prepare_backend(
        &self,
        config: GraphPhaseBackendConfig,
    ) -> Result<PreparedGraphPhaseBackend> {
        Ok(PreparedGraphPhaseBackend {
            allocation: crate::graph::placement::PreparedGraphAllocation::new(1).unwrap(),
            placement: Rc::new(InstantReportPlacement {
                events: config.events,
                next_uuid: Cell::new(0),
                dispatched: self.dispatched.clone(),
            }),
            requires_node_records: true,
        })
    }
}

/// Restores the thread's drain consumer lag even when an assertion panics.
struct DrainConsumerLag;

impl DrainConsumerLag {
    fn set(lag_ns: i64) -> Self {
        DRAIN_CONSUMER_LAG_NS.with(|lag| lag.set(lag_ns));
        Self
    }
}

impl Drop for DrainConsumerLag {
    fn drop(&mut self) {
        DRAIN_CONSUMER_LAG_NS.with(|lag| lag.set(0));
    }
}

/// Holds the record drain on the SimClock so workload completion precedes
/// ingestion. Each phase must finalize with every issued node counted before
/// its successor starts.
#[test]
fn graph_phase_resolves_only_after_its_queued_events_are_ingested() {
    let sim = Rc::new(aiperf_core::clock::SimClock::new());
    let window = TStarWindow {
        start_min_ratio: 0.5,
        start_max_ratio: 0.5,
        random_seed: 0,
        ..Default::default()
    };
    let warmup: PhaseSpec = serde_json::from_value(serde_json::json!({
        "type": "concurrency",
        "name": "warmup",
        "kind": "warmup",
        "exclude_from_results": true,
        "concurrency": 1,
        "seamless": false,
    }))
    .unwrap();
    let profiling: PhaseSpec = serde_json::from_value(serde_json::json!({
        "type": "concurrency",
        "name": "profiling",
        "kind": "profiling",
        "exclude_from_results": false,
        "concurrency": 1,
        "sessions": 1,
        "seamless": false,
    }))
    .unwrap();
    assert!(is_lane_prime_warmup(warmup.common(), window));
    let input = GraphInputBundle {
        programs: tstar_chain_plan()
            .into_iter()
            .map(GraphTraceProgram::static_graph)
            .collect(),
        segments: Arc::new(
            LayeredSegmentBuilder::new()
                .freeze()
                .expect("test store freezes"),
        ),
        metadata: aiperf_core::model::graph::input::GraphInputMetadata {
            format: "dag_jsonl".into(),
            root_count: 1,
            node_count: 3,
            warning_facts: Vec::new(),
        },
        concurrent_windows: None,
    };
    let dispatched = Rc::new(RefCell::new(Vec::new()));
    let backend = InstantReportBackendFactory {
        dispatched: dispatched.clone(),
    };
    let observer = Rc::new(crate::timing::RecordingPhaseObserver::default());
    let clock: Rc<dyn Clock> = sim.clone();
    let _lag = DrainConsumerLag::set(1_000_000);
    let result = Rc::new(RefCell::new(None));
    let slot = result.clone();
    let phase_observer: Rc<dyn PhaseObserver> = observer.clone();
    let outcome = aiperf_core::clock::drive_sim(sim.clone(), move |_handle| async move {
        let output = run_graph_phases(
            &[warmup, profiling],
            "benchmark",
            Path::new("."),
            &input,
            clock,
            None,
            RngRoot::new(Some(7)),
            false,
            false,
            window,
            vec![vec![], vec![]],
            &backend,
            OnFailure::Abort,
            None,
            None,
            phase_observer,
            None,
            None,
            None,
        )
        .await;
        *slot.borrow_mut() = Some(output.map_err(|error| format!("{error:#}")));
    });
    assert!(!outcome.deadlocked);
    let output = result
        .borrow_mut()
        .take()
        .expect("graph phases ran")
        .expect("each phase must finalize after ingesting its own events");
    assert_eq!(dispatched.borrow().len(), 2, "{:?}", dispatched.borrow());
    let [warmup, profiling] = output.phases.as_slice() else {
        panic!("expected warmup and profiling stats: {:?}", output.phases);
    };
    for stats in [warmup, profiling] {
        assert_eq!(
            stats.completion_reason,
            Some(crate::timing::PhaseCompletionReason::Completed),
            "{stats:?}"
        );
        assert!(
            stats.final_requests_sent.is_some_and(|sent| sent > 0),
            "{stats:?}"
        );
        assert_eq!(
            stats.final_requests_sent,
            Some(stats.requests_completed),
            "every issued node is counted before the freeze: {stats:?}"
        );
    }
    // The successor starts only after its predecessor completed.
    let events = observer.events();
    let warmup_complete = events
        .iter()
        .position(|event| {
            event.kind == crate::timing::PhaseEventKind::Complete
                && event.stats.phase_id == "warmup"
        })
        .expect("warmup completes");
    let profiling_start = events
        .iter()
        .position(|event| {
            event.kind == crate::timing::PhaseEventKind::Start
                && event.stats.phase_id == "profiling"
        })
        .expect("profiling starts");
    assert!(warmup_complete < profiling_start, "{events:?}");
}
