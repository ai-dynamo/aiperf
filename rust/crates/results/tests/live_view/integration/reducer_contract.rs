// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Reducer contract: what the shared view state must and must not do.

use aiperf_core::protocol::runner_v2::MetricSum;
use aiperf_core::protocol::runner_v2::event::{
    GpuTelemetryGpuV2, GpuTelemetryMetricV2, GpuTelemetryV2, LiveMetricV2, LiveMetricsV2,
    MetricsSnapshotV2, PhaseKindV2, PhaseLifecycleStateV2, PhaseProgressStatsV2, PhaseProgressV2,
    PhaseStateV2, RunEventKindV2, RunEventV2, RunStartedV2, SnapshotCoverageV2, SnapshotScopeV2,
    WorkerHealthV2, WorkerStatusEntryV2, WorkerStatusV2,
};
use aiperf_results::live_view::bounds::MAX_SERIES_POINTS;
use aiperf_results::live_view::envelope::{LiveFrame, SnapshotPart, SnapshotPayload};
use aiperf_results::live_view::error::LiveViewError;
use aiperf_results::live_view::identity::{LiveIdentity, SubjectKind};
use aiperf_results::live_view::reducer::Reducer;
use aiperf_results::live_view::value::DecimalU64;
use aiperf_results::live_view::view::{PhaseCompletionReason, PhaseState, TerminalState};

fn identity() -> LiveIdentity {
    LiveIdentity {
        subject: SubjectKind::Run,
        id: "run-1".to_owned(),
        incarnation: DecimalU64(1),
    }
}

fn coverage() -> SnapshotCoverageV2 {
    SnapshotCoverageV2 {
        worker_groups_observed: 1,
        worker_groups_expected: 1,
        stale_worker_groups: Vec::new(),
    }
}

fn run_started(sequence: u64) -> RunEventV2 {
    RunEventV2::RunStarted(RunStartedV2 {
        protocol_version: 2,
        event: RunEventKindV2::RunStarted,
        sequence,
        benchmark_id: "bench-1".to_owned(),
        started_at_ns: 1_700_000_000_000_000_000,
    })
}

fn phase_state(sequence: u64, state: PhaseLifecycleStateV2) -> RunEventV2 {
    RunEventV2::PhaseState(PhaseStateV2 {
        protocol_version: 2,
        event: RunEventKindV2::PhaseState,
        sequence,
        benchmark_id: "bench-1".to_owned(),
        phase_index: 0,
        phase_name: "profiling".to_owned(),
        phase_kind: PhaseKindV2::Profiling,
        revision: sequence,
        state,
        observed_at_ns: 1_700_000_000_000_000_000 + sequence as i64,
        completion_reason: (state == PhaseLifecycleStateV2::Complete).then_some(
            aiperf_core::protocol::runner_v2::event::PhaseCompletionReasonV2::GraceTimeout,
        ),
    })
}

fn phase_progress(sequence: u64, completed: u64, observed_at_ns: i64) -> RunEventV2 {
    RunEventV2::PhaseProgress(PhaseProgressV2 {
        protocol_version: 2,
        event: RunEventKindV2::PhaseProgress,
        sequence,
        benchmark_id: "bench-1".to_owned(),
        phase_index: 0,
        phase_name: "profiling".to_owned(),
        phase_kind: PhaseKindV2::Profiling,
        revision: sequence,
        observed_at_ns,
        stats: PhaseProgressStatsV2 {
            start_ns: Some(1_700_000_000_000_000_000),
            requests_sent: completed,
            requests_completed: completed,
            total_expected_requests: Some(1000),
            requests_per_second: Some(41.5),
            requests_eta_sec: Some(12.0),
            ..PhaseProgressStatsV2::default()
        },
    })
}

fn live_metrics(sequence: u64, observed_at_ns: i64, avg: f64) -> RunEventV2 {
    RunEventV2::LiveMetrics(LiveMetricsV2 {
        profiling_final_sequence: None,
        protocol_version: 2,
        event: RunEventKindV2::LiveMetrics,
        sequence,
        benchmark_id: "bench-1".to_owned(),
        scope: SnapshotScopeV2::Run,
        revision: sequence,
        observed_at_ns,
        coverage: coverage(),
        metrics: vec![LiveMetricV2 {
            tag: "output_token_throughput".to_owned(),
            header: "Output Token Throughput".to_owned(),
            unit: "tok/s".to_owned(),
            avg: Some(avg),
            min: Some(avg - 10.0),
            max: Some(avg + 10.0),
            p1: None,
            p5: None,
            p10: None,
            p25: None,
            p50: Some(avg),
            p75: Some(avg + 2.5),
            p90: Some(avg + 5.0),
            p95: Some(avg + 7.0),
            p99: Some(avg + 9.0),
            std: Some(1.5),
            count: Some(120),
            sum: None,
            current: None,
        }],
    })
}

#[test]
fn folds_a_run_into_view_state_with_producer_rates_preserved() {
    let mut reducer = Reducer::new(identity());
    reducer.apply(&run_started(1)).unwrap();
    reducer
        .apply(&phase_state(2, PhaseLifecycleStateV2::Started))
        .unwrap();
    reducer
        .apply(&phase_progress(3, 250, 1_700_000_000_000_000_500))
        .unwrap();
    reducer
        .apply(&live_metrics(4, 1_700_000_000_000_000_500, 6200.0))
        .unwrap();

    let view = reducer.view();
    assert_eq!(view.run.benchmark_id.as_deref(), Some("bench-1"));
    let phase = view.phases.get("0").expect("phase row");
    assert_eq!(phase.state, PhaseState::Started);
    assert_eq!(phase.stats.requests_completed, 250);
    // The producer's own rate and ETA are authoritative observations.
    assert_eq!(phase.stats.requests_per_second, Some(41.5));
    assert_eq!(phase.stats.requests_eta_sec, Some(12.0));
    let metric = view
        .metrics
        .get("output_token_throughput")
        .expect("metric row");
    assert_eq!(metric.unit, "tok/s");
    assert_eq!(metric.avg, Some(6200.0));
    assert_eq!(view.coverage.last_sequence, Some(DecimalU64(4)));
    assert_eq!(view.revision, DecimalU64(4));
}

#[test]
fn non_finite_peer_fields_are_absent_without_poisoning_the_snapshot() {
    let mut reducer = Reducer::new(identity());
    let mut progress = phase_progress(1, 10, 1_700_000_000_000_000_000);
    if let RunEventV2::PhaseProgress(progress) = &mut progress {
        progress.stats.expected_duration_sec = Some(f64::NAN);
        progress.stats.requests_per_second = Some(f64::NAN);
        progress.stats.records_per_second = Some(f64::INFINITY);
    }
    reducer.apply(&progress).unwrap();
    let stats = &reducer.view().phases["0"].stats;
    assert_eq!(stats.expected_duration_sec, None);
    assert_eq!(stats.requests_per_second, None);
    assert_eq!(stats.records_per_second, None);
    assert_eq!(stats.requests_eta_sec, Some(12.0));

    let mut metrics = live_metrics(2, 1_700_000_000_000_000_000, f64::NAN);
    if let RunEventV2::LiveMetrics(metrics) = &mut metrics {
        let metric = &mut metrics.metrics[0];
        metric.min = Some(f64::NEG_INFINITY);
        metric.max = Some(10.0);
        metric.p50 = Some(5.0);
        metric.sum = Some(MetricSum::Float(f64::NAN));
        metric.current = Some(12.0);
    }
    reducer.apply(&metrics).unwrap();
    let metric = &reducer.view().metrics["output_token_throughput"];
    assert_eq!(metric.avg, None);
    assert_eq!(metric.min, None);
    assert_eq!(metric.max, Some(10.0));
    assert_eq!(metric.p50, Some(5.0));
    assert_eq!(metric.sum, None);
    assert_eq!(metric.current, Some(12.0));
    let series = &reducer.view().series["output_token_throughput"].points[0].values;
    assert_eq!(series.avg, None);
    assert_eq!(series.p50, Some(5.0));

    reducer
        .apply(&RunEventV2::MetricsSnapshot(MetricsSnapshotV2 {
            protocol_version: 2,
            event: RunEventKindV2::MetricsSnapshot,
            sequence: 3,
            benchmark_id: "bench-1".to_owned(),
            scope: SnapshotScopeV2::Run,
            revision: 3,
            observed_at_ns: 1_700_000_000_000_000_000,
            coverage: coverage(),
            metrics: std::collections::BTreeMap::from([
                ("bad_snapshot".to_owned(), Some(f64::NAN)),
                ("good_snapshot".to_owned(), Some(3.0)),
            ]),
        }))
        .unwrap();
    assert_eq!(reducer.view().metrics["bad_snapshot"].avg, None);
    assert_eq!(reducer.view().metrics["good_snapshot"].avg, Some(3.0));

    reducer
        .apply(&RunEventV2::WorkerStatus(WorkerStatusV2 {
            protocol_version: 2,
            event: RunEventKindV2::WorkerStatus,
            sequence: 4,
            benchmark_id: "bench-1".to_owned(),
            revision: 4,
            observed_at_ns: 1_700_000_000_000_000_000,
            workers: vec![WorkerStatusEntryV2 {
                worker_id: "worker-0".to_owned(),
                status: WorkerHealthV2::Healthy,
                tasks_total: 1,
                tasks_completed: 0,
                tasks_failed: 0,
                cpu_percent: Some(f64::INFINITY),
                rss_bytes: Some(10),
                read_chars: None,
                write_chars: None,
            }],
        }))
        .unwrap();
    assert_eq!(reducer.view().workers["worker-0"].cpu_percent, None);
    assert_eq!(reducer.view().workers["worker-0"].rss_bytes, Some(10));

    reducer
        .apply(&RunEventV2::GpuTelemetry(GpuTelemetryV2 {
            protocol_version: 2,
            event: RunEventKindV2::GpuTelemetry,
            sequence: 5,
            benchmark_id: "bench-1".to_owned(),
            revision: 5,
            observed_at_ns: 1_700_000_000_000_000_000,
            gpus: vec![GpuTelemetryGpuV2 {
                endpoint: "gpu-0".to_owned(),
                gpu_index: 0,
                gpu_uuid: "uuid-0".to_owned(),
                model: "test-gpu".to_owned(),
                metrics: vec![GpuTelemetryMetricV2 {
                    tag: "power".to_owned(),
                    name: "Power".to_owned(),
                    unit: "W".to_owned(),
                    current: Some(f64::NAN),
                    avg: Some(4.0),
                    min: None,
                    max: None,
                    p99: None,
                    p90: None,
                    p50: Some(f64::INFINITY),
                    std: None,
                }],
            }],
            omitted_gpus: 0,
        }))
        .unwrap();
    let gpu = &reducer.view().gpus["gpu-0#0"].metrics[0];
    assert_eq!(gpu.current, None);
    assert_eq!(gpu.avg, Some(4.0));
    assert_eq!(gpu.p50, None);

    let frame = LiveFrame::SnapshotPart(SnapshotPart {
        index: 0,
        payload: SnapshotPayload::Run {
            view: Box::new(reducer.view().clone()),
        },
    });
    frame
        .encode()
        .expect("one bad peer field must not reject the whole snapshot");
}

#[test]
fn a_source_sequence_gap_is_coalescing_not_loss() {
    // Protocol v2 coalesces live views, so emitted sequence values may skip
    // values the producer never published. The coverage high-water mark
    // advances across the gap, but the gap alone is not proof of missed
    // lifecycle and must not mark the projection lossy.
    let mut reducer = Reducer::new(identity());
    reducer.apply(&run_started(1)).unwrap();
    reducer
        .apply(&phase_state(4, PhaseLifecycleStateV2::Started))
        .unwrap();

    let view = reducer.view();
    assert_eq!(view.coverage.last_sequence, Some(DecimalU64(4)));
    assert!(!view.coverage.lossy);
}

#[test]
fn a_late_progress_snapshot_cannot_reopen_a_terminal_phase() {
    let mut reducer = Reducer::new(identity());
    reducer.apply(&run_started(1)).unwrap();
    reducer
        .apply(&phase_state(2, PhaseLifecycleStateV2::Complete))
        .unwrap();
    reducer
        .apply(&phase_progress(3, 999, 1_700_000_000_000_000_900))
        .unwrap();

    let phase = reducer.view().phases.get("0").expect("phase row");
    assert_eq!(phase.state, PhaseState::Complete);
    assert_eq!(
        phase.completion_reason,
        Some(PhaseCompletionReason::GraceTimeout)
    );
    // The late counters did not overwrite the terminal phase's stats.
    assert_eq!(phase.stats.requests_completed, 0);
}

fn phase_progress_with_records(
    sequence: u64,
    success_records: u64,
    error_records: u64,
    records_end_ns: Option<i64>,
) -> RunEventV2 {
    let mut event = phase_progress(sequence, 10, 1_700_000_000_000_000_000 + sequence as i64);
    if let RunEventV2::PhaseProgress(progress) = &mut event {
        progress.stats.success_records = success_records;
        progress.stats.error_records = error_records;
        progress.stats.records_end_ns = records_end_ns;
    }
    event
}

#[test]
fn late_record_counters_advance_on_a_completed_phase_without_reopening_it() {
    // Records fold through the report join after a phase's terminal
    // transition, and every producer (the local publisher's late-record hook,
    // the controller's per-tick progress) publishes their cumulative counters
    // as further `phase_progress` events. The scheduler counters and the
    // lifecycle freeze at completion, but the record counters must keep
    // advancing, or the phase row and `records` row disagree with the metric
    // table (`request_count`, `completed_request_count`) the same late
    // records already updated.
    let mut reducer = Reducer::new(identity());
    reducer.apply(&run_started(1)).unwrap();
    reducer
        .apply(&phase_state(2, PhaseLifecycleStateV2::Started))
        .unwrap();
    reducer
        .apply(&phase_progress_with_records(3, 7, 1, None))
        .unwrap();
    reducer
        .apply(&phase_state(4, PhaseLifecycleStateV2::Complete))
        .unwrap();
    reducer
        .apply(&phase_progress_with_records(
            5,
            9,
            1,
            Some(1_700_000_000_000_000_900),
        ))
        .unwrap();

    let view = reducer.view();
    let phase = view.phases.get("0").expect("phase row");
    assert_eq!(phase.state, PhaseState::Complete, "never reopened");
    assert_eq!(
        phase.completion_reason,
        Some(PhaseCompletionReason::GraceTimeout)
    );
    assert_eq!(phase.stats.success_records, 9, "late successes land");
    assert_eq!(phase.stats.error_records, 1);
    assert_eq!(view.records.success_records, 9);
    assert_eq!(view.records.error_records, 1);

    // Cumulative counters never regress: a stale, lower observation that
    // arrives afterwards is ignored.
    reducer
        .apply(&phase_progress_with_records(6, 8, 1, None))
        .unwrap();
    let phase = reducer.view().phases.get("0").expect("phase row");
    assert_eq!(phase.stats.success_records, 9, "counters never regress");
}

#[test]
fn a_late_predecessor_record_end_does_not_close_successor_processing_in_the_snapshot() {
    const END: i64 = 1_700_000_000_000_000_900;
    for predecessor_kind in [PhaseKindV2::Warmup, PhaseKindV2::Profiling] {
        let predecessor = |mut event: RunEventV2| {
            match &mut event {
                RunEventV2::PhaseState(state) => state.phase_kind = predecessor_kind,
                RunEventV2::PhaseProgress(progress) => progress.phase_kind = predecessor_kind,
                _ => unreachable!("phase fixture"),
            }
            event
        };
        let successor = |mut event: RunEventV2| {
            match &mut event {
                RunEventV2::PhaseState(state) => {
                    state.phase_index = 1;
                    state.phase_name = "successor".to_owned();
                }
                RunEventV2::PhaseProgress(progress) => {
                    progress.phase_index = 1;
                    progress.phase_name = "successor".to_owned();
                }
                _ => unreachable!("phase fixture"),
            }
            event
        };
        let mut reducer = Reducer::new(identity());
        reducer.apply(&run_started(1)).unwrap();
        reducer
            .apply(&predecessor(phase_state(2, PhaseLifecycleStateV2::Started)))
            .unwrap();
        reducer
            .apply(&predecessor(phase_progress_with_records(3, 7, 1, None)))
            .unwrap();
        reducer
            .apply(&predecessor(phase_state(
                4,
                PhaseLifecycleStateV2::Complete,
            )))
            .unwrap();
        reducer
            .apply(&successor(phase_state(5, PhaseLifecycleStateV2::Started)))
            .unwrap();
        reducer
            .apply(&successor(phase_progress_with_records(6, 20, 2, None)))
            .unwrap();

        // The old phase's publisher can report its record tail after the next
        // phase starts. Its end closes only that phase's record window.
        reducer
            .apply(&predecessor(phase_progress_with_records(
                7,
                9,
                1,
                Some(END),
            )))
            .unwrap();
        let view = reducer.view();
        assert_eq!(view.phases["0"].state, PhaseState::Complete);
        assert_eq!(view.phases["0"].stats.success_records, 9);
        assert_eq!(view.phases["0"].stats.records_end_ns.unwrap().0, END);
        assert_eq!(view.phases["1"].state, PhaseState::Started);
        assert!(view.records.active);
        assert_eq!(view.records.records_end_ns, None);

        // Inspect the same snapshot envelope clients install, not only the
        // private fold, so phase-local and run-wide state stay distinct on wire.
        let frame = LiveFrame::SnapshotPart(SnapshotPart {
            index: 0,
            payload: SnapshotPayload::Run {
                view: Box::new(view.clone()),
            },
        });
        let raw: serde_json::Value = serde_json::from_slice(&frame.encode().unwrap()).unwrap();
        let projected = &raw["payload"]["view"];
        assert_eq!(projected["records"]["active"], true);
        assert!(projected["records"].get("records_end_ns").is_none());
        assert_eq!(
            projected["phases"]["0"]["stats"]["records_end_ns"],
            END.to_string()
        );

        // A current successor observation can still report its own end.
        reducer
            .apply(&successor(phase_progress_with_records(
                8,
                21,
                2,
                Some(END + 100),
            )))
            .unwrap();
        assert!(!reducer.view().records.active);
        assert_eq!(reducer.view().records.records_end_ns.unwrap().0, END + 100);
    }
}

#[test]
fn end_condition_flags_land_independently_even_after_the_terminal_transition() {
    // The local publisher queues the phase-complete transition before the
    // snapshot that carries the completion-time flags, so a late snapshot must
    // still record them; a cancelled phase whose grace period also expired
    // reports both facts.
    let mut reducer = Reducer::new(identity());
    reducer.apply(&run_started(1)).unwrap();
    reducer
        .apply(&phase_state(2, PhaseLifecycleStateV2::Started))
        .unwrap();
    let mut cancelled = phase_progress(3, 5, 1_700_000_000_000_000_003);
    if let RunEventV2::PhaseProgress(progress) = &mut cancelled {
        progress.stats.was_cancelled = true;
    }
    reducer.apply(&cancelled).unwrap();
    reducer
        .apply(&phase_state(4, PhaseLifecycleStateV2::Complete))
        .unwrap();
    let mut late = phase_progress(5, 5, 1_700_000_000_000_000_005);
    if let RunEventV2::PhaseProgress(progress) = &mut late {
        progress.stats.was_cancelled = true;
        progress.stats.grace_period_timeout_triggered = true;
    }
    reducer.apply(&late).unwrap();

    let phase = reducer.view().phases.get("0").expect("phase row");
    assert_eq!(phase.state, PhaseState::Complete);
    assert!(phase.stats.was_cancelled);
    assert!(phase.stats.grace_period_timeout_triggered);
    assert!(!phase.stats.cancel_drain_timeout_triggered);
    assert!(!phase.stats.forced_completion);

    // A flag never clears once observed.
    reducer
        .apply(&phase_progress(6, 5, 1_700_000_000_000_000_006))
        .unwrap();
    let phase = reducer.view().phases.get("0").expect("phase row");
    assert!(phase.stats.was_cancelled);
    assert!(phase.stats.grace_period_timeout_triggered);
}

#[test]
fn progress_published_before_the_terminal_transition_lands_on_the_completed_phase() {
    // The controller publishes a tick's `phase_progress` ahead of that tick's
    // `phase_state` transitions, so a run shorter than the publish cadence —
    // whose single final tick carries terminal states — still lands every
    // phase's final counters before the row closes.
    let mut reducer = Reducer::new(identity());
    reducer.apply(&run_started(1)).unwrap();
    reducer
        .apply(&phase_progress(2, 999, 1_700_000_000_000_000_900))
        .unwrap();
    reducer
        .apply(&phase_state(3, PhaseLifecycleStateV2::Complete))
        .unwrap();

    let phase = reducer.view().phases.get("0").expect("phase row");
    assert_eq!(phase.state, PhaseState::Complete);
    assert_eq!(phase.stats.requests_sent, 999);
    assert_eq!(phase.stats.requests_completed, 999);
    assert_eq!(phase.stats.total_expected_requests, Some(1000));
}

#[test]
fn a_phase_identity_change_fails_closed() {
    let mut reducer = Reducer::new(identity());
    reducer
        .apply(&phase_state(1, PhaseLifecycleStateV2::Started))
        .unwrap();
    let mut conflicting = phase_progress(2, 10, 1_700_000_000_000_000_100);
    if let RunEventV2::PhaseProgress(progress) = &mut conflicting {
        progress.phase_name = "warmup".to_owned();
    }
    let error = reducer
        .apply(&conflicting)
        .expect_err("identity change refused");
    assert!(matches!(error, LiveViewError::Unrepresentable { .. }));
}

#[test]
fn series_buckets_keep_the_latest_observation_and_never_duplicate() {
    let mut reducer = Reducer::new(identity());
    // Two observations inside one bucket, then one in the next bucket.
    reducer
        .apply(&live_metrics(1, 1_700_000_000_000_000_000, 100.0))
        .unwrap();
    reducer
        .apply(&live_metrics(2, 1_700_000_000_000_000_500, 200.0))
        .unwrap();
    reducer
        .apply(&live_metrics(3, 1_700_000_004_000_000_000, 300.0))
        .unwrap();

    let series = reducer
        .view()
        .series
        .get("output_token_throughput")
        .expect("series");
    assert_eq!(series.points.len(), 2, "same bucket replaced, not appended");
    assert_eq!(series.points[0].values.avg, Some(200.0));
    assert_eq!(series.points[1].values.avg, Some(300.0));

    // A reconnect that re-sends the same observation does not add a sample.
    reducer
        .apply(&live_metrics(4, 1_700_000_004_000_000_000, 300.0))
        .unwrap();
    let series = reducer
        .view()
        .series
        .get("output_token_throughput")
        .unwrap();
    assert_eq!(series.points.len(), 2);
}

#[test]
fn series_history_is_bounded_and_reports_truncation() {
    let mut reducer = Reducer::new(identity());
    let step_ns = 3_000_000_000i64; // wider than the default bucket
    for index in 0..(MAX_SERIES_POINTS as i64 + 20) {
        let at = 1_700_000_000_000_000_000 + index * step_ns;
        reducer
            .apply(&live_metrics(index as u64 + 1, at, index as f64))
            .unwrap();
    }
    let series = reducer
        .view()
        .series
        .get("output_token_throughput")
        .unwrap();
    assert!(series.points.len() <= MAX_SERIES_POINTS);
    assert!(series.truncated, "dropping history must be reported");
}

#[test]
fn terminal_received_is_not_a_verified_outcome_until_finalized() {
    let mut reducer = Reducer::new(identity());
    reducer.apply(&run_started(1)).unwrap();
    reducer
        .apply(&phase_progress_with_records(2, 7, 1, None))
        .unwrap();
    assert!(reducer.view().records.active);
    reducer.note_host_clock(1_700_000_000_000_000_100);
    let terminal = RunEventV2::RunTerminal(aiperf_core::protocol::runner_v2::RunTerminalV2 {
        protocol_version: 2,
        event: RunEventKindV2::RunTerminal,
        sequence: 3,
        benchmark_id: Some("bench-1".to_owned()),
        outcome: aiperf_core::protocol::runner_v2::RunOutcomeV2::Succeeded,
        success: true,
        report_path: None,
        summary_observation: None,
        stage: None,
        errors: Vec::new(),
        diagnostic_artifacts: Vec::new(),
        run_metadata: std::collections::BTreeMap::new(),
    });
    reducer.apply(&terminal).unwrap();
    assert!(matches!(
        reducer.view().run.terminal,
        TerminalState::Received { .. }
    ));
    assert!(reducer.view().records.active, "receipt is not verification");
    reducer
        .apply(&phase_progress_with_records(4, 8, 1, None))
        .unwrap();
    assert!(
        reducer.view().records.active,
        "buffered progress still folds"
    );

    reducer.finalize(true);
    assert_eq!(
        reducer.view().run.terminal,
        TerminalState::Finalized { success: true }
    );
    assert!(!reducer.view().records.active);
    assert_eq!(reducer.view().records.records_end_ns, None);
    assert!(
        !reducer.view().records.complete,
        "no all-records receipt invented"
    );
    assert_eq!(reducer.view().records.success_records, 8);
    assert_eq!(reducer.view().records.error_records, 1);

    // A presentation task can fold buffered progress after host finalization.
    // Keep its observed counters without reopening processing or inventing an end.
    reducer
        .apply(&phase_progress_with_records(5, 9, 1, None))
        .unwrap();
    assert_eq!(reducer.view().records.success_records, 9);
    assert!(!reducer.view().records.active);
    assert_eq!(reducer.view().records.records_end_ns, None);
    assert!(!reducer.view().records.complete);

    // Losing observations is reported, never hidden.
    reducer.mark_lossy();
    assert!(reducer.view().coverage.lossy);
}

#[test]
fn failed_host_finalization_closes_activity_but_keeps_late_phase_facts() {
    let mut reducer = Reducer::new(identity());
    reducer
        .apply(&phase_progress_with_records(1, 2, 3, None))
        .unwrap();
    reducer
        .apply(&phase_state(2, PhaseLifecycleStateV2::Complete))
        .unwrap();
    reducer.finalize(false);
    assert_eq!(
        reducer.view().run.terminal,
        TerminalState::Finalized { success: false }
    );
    assert!(!reducer.view().records.active);
    assert_eq!(reducer.view().records.records_end_ns, None);
    assert!(!reducer.view().records.complete);
    assert_eq!(reducer.view().records.success_records, 2);
    assert_eq!(reducer.view().records.error_records, 3);

    const END: i64 = 1_700_000_000_000_000_900;
    reducer
        .apply(&phase_progress_with_records(3, 3, 4, Some(END)))
        .unwrap();
    let view = reducer.view();
    assert_eq!(view.phases["0"].stats.records_end_ns.unwrap().0, END);
    assert_eq!(view.phases["0"].stats.success_records, 3);
    assert_eq!(view.phases["0"].stats.error_records, 4);
    assert!(!view.records.active);
    assert_eq!(view.records.records_end_ns, None);
    assert!(!view.records.complete);
}

#[test]
fn a_late_event_after_the_terminal_never_lowers_the_coverage_high_water_mark() {
    // A presentation task resumed after the reader's bounded flush timeout
    // can still fold an old event after the terminal one; the coverage cursor
    // is the HIGHEST folded sequence and must not regress (99 then 3 stays 99).
    let mut reducer = Reducer::new(identity());
    reducer.apply(&run_started(1)).unwrap();
    reducer.note_host_clock(1_700_000_000_000_000_100);
    let terminal = RunEventV2::RunTerminal(aiperf_core::protocol::runner_v2::RunTerminalV2 {
        protocol_version: 2,
        event: RunEventKindV2::RunTerminal,
        sequence: 99,
        benchmark_id: Some("bench-1".to_owned()),
        outcome: aiperf_core::protocol::runner_v2::RunOutcomeV2::Succeeded,
        success: true,
        report_path: None,
        summary_observation: None,
        stage: None,
        errors: Vec::new(),
        diagnostic_artifacts: Vec::new(),
        run_metadata: std::collections::BTreeMap::new(),
    });
    reducer.apply(&terminal).unwrap();
    reducer.finalize(true);
    reducer.mark_lossy();

    reducer
        .apply(&live_metrics(3, 1_700_000_000_000_000_050, 6200.0))
        .unwrap();

    let view = reducer.view();
    assert_eq!(view.coverage.last_sequence, Some(DecimalU64(99)));
    assert!(matches!(
        view.run.terminal,
        TerminalState::Finalized { success: true }
    ));
    assert!(view.coverage.lossy);
}

#[test]
fn reseed_starts_a_new_incarnation_and_keeps_the_reset_count() {
    let mut reducer = Reducer::new(identity());
    reducer.apply(&run_started(1)).unwrap();
    reducer
        .apply(&live_metrics(2, 1_700_000_000_000_000_000, 10.0))
        .unwrap();

    let mut next = identity();
    next.incarnation = DecimalU64(2);
    reducer.reseed(next.clone());

    let view = reducer.view();
    assert_eq!(view.identity, next);
    assert!(view.metrics.is_empty(), "history discarded on reseed");
    assert_eq!(view.revision, DecimalU64(0));
    assert_eq!(view.coverage.upstream_resets, 1);
    assert!(view.coverage.lossy);
}
