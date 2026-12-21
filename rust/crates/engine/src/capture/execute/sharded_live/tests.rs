// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tests for the parent module.

use super::*;
use aiperf_core::clock::SimClock;
use aiperf_core::model::metrics::Phase;
use {
    crate::capture::execute::live_presentation::LiveTimeline,
    crate::capture::execute::live_presentation::merge_phase_progress,
    crate::capture::execute::live_presentation::phase_progress_stats,
};
use {
    aiperf_workloads::timing::PhaseConfig, aiperf_workloads::timing::PhaseLifecycle,
    aiperf_workloads::timing::PhaseProgress, aiperf_workloads::timing::StopConfig,
};

fn sample_ingest(start_ns: i64, ttft_ns: i64, latency_ns: i64) -> RecordIngest {
    let mut ingest = RecordIngest::minimal(start_ns, start_ns + latency_ns, Phase::Profiling);
    ingest.first_token_ns = Some(start_ns + ttft_ns);
    ingest
}

#[test]
fn shard_counters_preserve_admissions_and_accumulate_across_phases() {
    let clock = Rc::new(SimClock::new());
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let handle = ShardLiveHandle::new(
        0,
        clock.clone(),
        Duration::from_millis(100),
        0,
        tx,
        Capabilities::all(),
        None,
    );

    let warmup_config = PhaseConfig::new(
        "warmup",
        aiperf_workloads::timing::PhaseKind::Warmup,
        StopConfig::default(),
    );
    let mut warmup_lifecycle = PhaseLifecycle::new(clock.clone(), &warmup_config);
    warmup_lifecycle.start().unwrap();
    let mut warmup = PhaseStats::snapshot(
        &warmup_config,
        &warmup_lifecycle,
        &PhaseProgress::new(warmup_config.stop),
    );
    warmup.requests_sent = 10;
    warmup.benchmark_requests_sent = Some(10);
    warmup.requests_completed = 5;
    warmup.in_flight_requests = 5;
    handle.observe_phase(&warmup, Some(10), true);
    assert_eq!(rx.try_recv().unwrap().heartbeat.counters.issued, 10);

    clock.advance_to(Duration::from_millis(100).as_nanos() as i64);
    handle.observe_record(&sample_ingest(0, 10_000_000, 50_000_000), Some(0));
    let after_record = rx.try_recv().unwrap().heartbeat;
    assert_eq!(after_record.counters.issued, 10);
    assert_eq!(after_record.counters.completed, 1);
    assert_eq!(after_record.saturation.in_flight, 5);

    let profiling_config = PhaseConfig::new(
        "profiling",
        aiperf_workloads::timing::PhaseKind::Profiling,
        StopConfig::default(),
    );
    let mut profiling_lifecycle = PhaseLifecycle::new(clock, &profiling_config);
    profiling_lifecycle.start().unwrap();
    let mut profiling = PhaseStats::snapshot(
        &profiling_config,
        &profiling_lifecycle,
        &PhaseProgress::new(profiling_config.stop),
    );
    profiling.requests_sent = 2;
    profiling.benchmark_requests_sent = Some(2);
    profiling.in_flight_requests = 2;
    handle.observe_phase(&profiling, Some(2), true);
    let after_profiling = rx.try_recv().unwrap().heartbeat;
    assert_eq!(after_profiling.counters.issued, 12);
    assert_eq!(after_profiling.counters.completed, 1);
    assert_eq!(after_profiling.saturation.in_flight, 2);
}

#[test]
fn record_phase_provenance_never_uses_authored_or_current_identity() {
    let (sender, _receiver) = tokio::sync::mpsc::unbounded_channel();
    let handle = ShardLiveHandle::new(
        0,
        Rc::new(SimClock::new()),
        Duration::ZERO,
        0,
        sender,
        Capabilities::all(),
        None,
    );
    handle.state.borrow_mut().current_phase = Some(2);
    let mut ingest = RecordIngest::minimal(0, 10, Phase::Profiling);
    ingest.first_token_ns = Some(5);
    ingest.phase_index = Some(0);
    handle.observe_record(&ingest, Some(1));
    handle.observe_record(&ingest, None);
    let state = handle.state.borrow();
    assert_eq!(
        state.facts.records.get(&1).map(|counts| counts.success),
        Some(1)
    );
    assert!(!state.facts.records.contains_key(&0));
    assert!(!state.facts.records.contains_key(&2));
    assert_eq!(ingest.phase_index, Some(0));
}

#[test]
fn sharded_live_metrics_match_report_exactly_with_uneven_shards() {
    use aiperf_core::model::report::metric_tag::MetricTagId;
    let clock = Rc::new(SimClock::new());
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let handles = [
        ShardLiveHandle::new(
            0,
            clock.clone(),
            Duration::from_secs(30),
            0,
            tx.clone(),
            Capabilities::all(),
            Some(MetricsConfig::default()),
        ),
        ShardLiveHandle::new(
            1,
            clock,
            Duration::from_secs(30),
            0,
            tx,
            Capabilities::all(),
            Some(MetricsConfig::default()),
        ),
    ];
    let mut report = MetricsAccumulator::with_config(MetricsConfig::default());
    for (index, latency_ms) in [10, 10, 100].into_iter().enumerate() {
        let mut record = sample_ingest(0, 2_000_000, (latency_ms + 200) * 1_000_000);
        record.last_content_ns = Some(latency_ms * 1_000_000);
        record.tokens.output = Some(6);
        record.tokens.first_content_chunk_tokens = Some(2);
        record.usage.completion_tokens = Some(99); // not the reconciled OSL
        handles[usize::from(index == 2)].observe_record(&record, Some(0));
        report.process_record(&record);
    }
    let mut cancelled = sample_ingest(0, 1_000_000, 1_000_000_000);
    cancelled.canceled = true;
    handles[1].observe_record(&cancelled, Some(0));
    report.process_record(&cancelled);
    let mut prewarm = sample_ingest(0, 1_000_000, 1_000_000_000);
    prewarm.is_prewarm = true;
    handles[0].observe_record(&prewarm, Some(0));
    report.process_record(&prewarm);
    let empty = RecordIngest::minimal(0, 1_000_000_000, Phase::Profiling);
    handles[0].observe_record(&empty, Some(0));
    report.process_record(&empty);
    let mut failed = sample_ingest(0, 1_000_000, 1_000_000_000);
    failed.errored = true;
    handles[1].observe_record(&failed, Some(0));
    report.process_record(&failed);
    let mut skipped = sample_ingest(0, 1_000_000, 1_000_000_000);
    skipped.context_overflow_skip = true;
    handles[0].observe_record(&skipped, Some(0));
    report.process_record(&skipped);

    // Timing completions include failed/empty/skipped terminal work. They
    // must not inflate the public successful-record count, even when the
    // phase snapshot has more completions than the report-eligible fold.
    let config = PhaseConfig::new(
        "profiling",
        aiperf_workloads::timing::PhaseKind::Profiling,
        StopConfig::default(),
    );
    let phase_clock = Rc::new(SimClock::new());
    let mut lifecycle = PhaseLifecycle::new(phase_clock, &config);
    lifecycle.start().unwrap();
    let mut stats = PhaseStats::snapshot(&config, &lifecycle, &PhaseProgress::new(config.stop));
    stats.requests_sent = 10;
    stats.benchmark_requests_sent = Some(10);
    stats.requests_completed = 5;
    stats.request_errors = 1;
    handles[0].observe_phase(&stats, Some(10), true);
    // Drop flushes the late records even though no display tick occurred.
    drop(handles);
    let (events, _join) = crate::kernel::event_writer::spawn(
        std::io::sink(),
        SimClock::new(),
        crate::kernel::event_writer::EVENT_WRITE_DEADLINE,
    );
    let mut presentation = ShardedPresentation::new(
        2,
        events,
        Arc::new(Sequencer::new()),
        "bm-means".to_owned(),
        None,
    );
    while let Ok(update) = rx.try_recv() {
        presentation.absorb(
            update.shard_id,
            update.facts,
            update.presentation.unwrap(),
            0,
        );
    }
    // Per-shard deltas merge into exactly the report's own fold.
    let live = live_metrics_from_summary(&presentation.accumulator.as_ref().unwrap().summarize());
    let summary = report.summarize();
    let expected = live_metrics_from_summary(&summary);
    assert_eq!(live, expected);
    for tag in [
        MetricTagId::TimeToFirstToken,
        MetricTagId::InterTokenLatency,
        MetricTagId::RequestLatency,
        MetricTagId::RequestCount,
    ] {
        let actual = live
            .iter()
            .find(|metric| metric.tag == tag.as_str())
            .and_then(|metric| metric.avg)
            .unwrap();
        assert!((actual - summary.finite_value(tag).unwrap()).abs() < 1e-9);
    }
    assert!(presentation.publish_metrics(0));
}

#[test]
fn internal_heartbeat_is_capped_at_two_seconds_and_nonstreaming_ttft_stays_absent() {
    let clock = Rc::new(SimClock::new());
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let handle = ShardLiveHandle::new(
        0,
        clock.clone(),
        Duration::from_secs(30),
        0,
        tx,
        Capabilities::empty(),
        None,
    );
    handle.observe_record(&sample_ingest(0, 1_000_000, 2_000_000), Some(0));
    assert!(rx.try_recv().is_err());
    clock.advance_to(2_000_000_000);
    handle.observe_record(&sample_ingest(0, 1_000_000, 5_000_000), Some(0));
    let update = rx.try_recv().unwrap();
    assert_eq!(update.heartbeat.counters.completed, 2);
    assert!(update.presentation.is_none());
    assert!(update.heartbeat.ttft_ms.is_empty());
}

fn presentation_update(
    stats: Vec<PhaseStats>,
    records: u64,
) -> (ShardFacts, ShardPresentationUpdate) {
    let mut metrics_delta = MetricsAccumulator::with_config(MetricsConfig::default());
    for index in 0..records {
        metrics_delta.process_record(
            &crate::capture::execute::live_presentation::successful_test_ingest(
                index as i64,
                index as i64 + 5_000_000,
            ),
        );
    }
    (
        ShardFacts {
            phase_stats: stats
                .into_iter()
                .map(|stats| (stats.phase_index, stats))
                .collect(),
            records: [(
                0,
                RecordCounters {
                    success: records,
                    error: 0,
                },
            )]
            .into(),
            live_counters: BTreeMap::new(),
        },
        ShardPresentationUpdate {
            metrics_delta,
            ordinals: None,
            thread_id: None,
        },
    )
}

fn profiling_stats(started: bool, sent: u64, completed: u64) -> PhaseStats {
    let clock = Rc::new(SimClock::new());
    let config = PhaseConfig::new(
        "profiling",
        aiperf_workloads::timing::PhaseKind::Profiling,
        StopConfig {
            total_expected_requests: Some(10),
            ..StopConfig::default()
        },
    );
    let mut lifecycle = PhaseLifecycle::new(clock, &config);
    if started {
        lifecycle.start().unwrap();
    }
    let mut stats = PhaseStats::snapshot(&config, &lifecycle, &PhaseProgress::new(config.stop));
    stats.requests_sent = sent;
    stats.benchmark_requests_sent = Some(sent);
    stats.requests_completed = completed;
    stats
}

#[derive(Clone, Default)]
struct Frames(Arc<std::sync::Mutex<Vec<u8>>>);

impl std::io::Write for Frames {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Drive one mirrored phase progress through `sent` issues and
/// `returned` successful returns.
fn mirrored(sent: u64, returned: u64) -> (PhaseProgress, Arc<PhaseLiveCounters>) {
    let live = Arc::new(PhaseLiveCounters::default());
    let progress = PhaseProgress::with_live_mirror(StopConfig::default(), Some(live.clone()));
    for _ in 0..sent {
        progress
            .record_sent(aiperf_workloads::timing::PhaseSend::single_turn_session())
            .unwrap();
    }
    for _ in 0..returned {
        progress.record_returned(aiperf_workloads::timing::PhaseReturn {
            completes_session: true,
            cancelled: false,
            errored: false,
            releases_prefill: false,
        });
    }
    (progress, live)
}

#[test]
fn aggregate_stall_resets_when_any_shard_completes() {
    let (stuck, stuck_live) = mirrored(1, 0);
    let (moving, moving_live) = mirrored(2, 0);
    let facts = vec![
        ShardFacts {
            phase_stats: [(0, profiling_stats(true, 1, 0))].into(),
            live_counters: [(0, stuck_live)].into(),
            ..Default::default()
        },
        ShardFacts {
            phase_stats: [(0, profiling_stats(true, 2, 0))].into(),
            live_counters: [(0, moving_live)].into(),
            ..Default::default()
        },
    ];
    let mut gate = aiperf_workloads::timing::ProgressStallWatchdog::new(
        aiperf_workloads::timing::ProgressStallConfig {
            timeout_ns: 5_000_000_000,
            check_interval_ns: 1_000_000_000,
        },
    );
    assert!(
        gate.check_aggregate(0, &progress_stall_snapshots(&facts), &[])
            .is_none()
    );
    moving.record_returned(aiperf_workloads::timing::PhaseReturn {
        completes_session: true,
        ..Default::default()
    });
    assert!(
        gate.check_aggregate(5_000_000_000, &progress_stall_snapshots(&facts), &[])
            .is_none()
    );
    assert!(
        gate.check_aggregate(9_000_000_000, &progress_stall_snapshots(&facts), &[])
            .is_none()
    );
    assert_eq!(
        gate.check_aggregate(10_000_000_000, &progress_stall_snapshots(&facts), &[])
            .unwrap()
            .reason,
        aiperf_workloads::timing::RunAbortReason::ProgressStall
    );
    assert_eq!(stuck.snapshot().requests_completed, 0);
    assert!(progress_stall_snapshots(&facts[..1]).len() == 1);
    let missing = vec![facts[0].clone(), ShardFacts::default()];
    assert!(progress_stall_snapshots(&missing).is_empty());
}

#[test]
fn merged_in_flight_is_one_instant_despite_staggered_snapshots_and_slot_migration() {
    // A shared concurrency pool of 2. Shard 0 snapshots at t0 holding
    // both slots (2 sent, 0 returned). Both requests then return and the
    // slots migrate to shard 1, which snapshots at t1 holding both
    // (2 sent, 0 returned). The true global in-flight count is 2 at
    // every instant.
    let shard0_at_t0 = profiling_stats(true, 2, 0);
    let shard1_at_t1 = profiling_stats(true, 2, 0);
    let staggered = merge_phase_progress(&[
        phase_progress_stats(
            &shard0_at_t0,
            RecordCounters::default(),
            &LiveTimeline::default(),
            0,
        ),
        phase_progress_stats(
            &shard1_at_t1,
            RecordCounters::default(),
            &LiveTimeline::default(),
            0,
        ),
    ]);
    // The defect: summing staggered snapshots counts 4 in flight.
    assert_eq!(
        staggered.requests_sent - staggered.requests_completed - staggered.requests_cancelled,
        4
    );

    // The mirrors hold each shard's state at t1.
    let (_shard0, live0) = mirrored(2, 2);
    let (_shard1, live1) = mirrored(2, 0);
    let frames = Frames::default();
    let (events, join) = crate::kernel::event_writer::spawn(
        frames.clone(),
        SimClock::new(),
        crate::kernel::event_writer::EVENT_WRITE_DEADLINE,
    );
    let mut presentation = ShardedPresentation::new(
        2,
        events.clone(),
        Arc::new(Sequencer::new()),
        "bm-skew".to_owned(),
        None,
    );
    for (shard_id, stats, live) in [(0, shard0_at_t0, live0), (1, shard1_at_t1, live1)] {
        let (mut facts, update) = presentation_update(vec![stats], 0);
        facts.live_counters.insert(0, live);
        presentation.absorb(shard_id, facts, update, 0);
    }
    presentation.finish(1);
    drop(presentation);
    drop(events);
    join.join().unwrap();
    let raw = frames.0.lock().unwrap();
    let progress = std::str::from_utf8(&raw)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
        .rfind(|frame| frame["event"] == "phase_progress")
        .expect("phase_progress");
    let stats = &progress["stats"];
    let in_flight = stats["requests_sent"].as_u64().unwrap()
        - stats["requests_completed"].as_u64().unwrap()
        - stats["requests_cancelled"].as_u64().unwrap();
    assert_eq!(in_flight, 2, "{stats}");
    assert_eq!(stats["requests_sent"], 4);
    assert_eq!(stats["requests_completed"], 2);
}

#[test]
fn worker_group_observation_carries_one_instant_phase_progress() {
    // The same staggered-snapshot slot migration as the duplex test, now
    // inside one distributed worker group's shard merge.
    let heartbeat = HeartbeatAccumulator::new().snapshot(
        0,
        HeartbeatCounters::default(),
        HeartbeatSaturation::default(),
    );
    let (_shard0, live0) = mirrored(2, 2);
    let (_shard1, live1) = mirrored(2, 0);
    let facts: Vec<ShardFacts> = [live0, live1]
        .into_iter()
        .map(|live| ShardFacts {
            phase_stats: [(0, profiling_stats(true, 2, 0))].into(),
            records: BTreeMap::new(),
            live_counters: [(0, live)].into(),
        })
        .collect();
    let state = |shard| {
        let mut phases = ShardPhaseStates::new();
        phases.insert(
            (0, "profiling".to_owned()),
            phase_state(
                0,
                "profiling",
                PhaseKindV2::Profiling,
                PhaseLifecycleStateV2::Started,
                0,
                shard,
            ),
        );
        phases
    };
    let observation = merge_worker_group_observation(
        &[Some(heartbeat.clone()), Some(heartbeat)],
        &[state(1), state(2)],
        &facts,
        ProgressInstant {
            timeline: &LiveTimeline::default(),
            now_wall: 5,
        },
        5,
    )
    .unwrap();
    let progress = observation.phases[0].progress.as_ref().expect("progress");
    assert_eq!(progress.requests_sent, 4);
    assert_eq!(progress.requests_completed, 2);
    assert_eq!(
        progress.requests_sent - progress.requests_completed - progress.requests_cancelled,
        2
    );
}

#[test]
fn consistent_read_never_counts_a_migrating_slot_twice() {
    // Shard 0 returns its request and shard 1 reuses the slot *between*
    // the reader's issued reads and terminal reads: the issued-first read
    // order can only undercount the moving slot, never double it.
    let (progress0, live0) = mirrored(1, 0);
    let (progress1, live1) = mirrored(0, 0);
    let issued = [live0.load_issued(), live1.load_issued()];
    progress0.record_returned(aiperf_workloads::timing::PhaseReturn {
        completes_session: true,
        cancelled: false,
        errored: false,
        releases_prefill: false,
    });
    progress1
        .record_sent(aiperf_workloads::timing::PhaseSend::single_turn_session())
        .unwrap();
    let terminal = [live0.load_terminal(), live1.load_terminal()];
    let in_flight: u64 = issued
        .iter()
        .zip(terminal)
        .map(|((sent, _), terminal)| {
            sent.saturating_sub(terminal.requests_completed + terminal.requests_cancelled)
        })
        .sum();
    assert!(in_flight <= 1, "{in_flight}");
    // And the helper's own read of the settled state is exact.
    let settled = PhaseLiveCountersSnapshot::read_consistent([live0.as_ref(), live1.as_ref()]);
    assert_eq!(
        settled
            .iter()
            .map(PhaseLiveCountersSnapshot::in_flight_requests)
            .sum::<u64>(),
        1
    );
}

#[test]
fn centralized_presentation_keeps_scheduler_and_record_owners_separate() {
    let frames = Frames::default();
    let (events, join) = crate::kernel::event_writer::spawn(
        frames.clone(),
        SimClock::new(),
        crate::kernel::event_writer::EVENT_WRITE_DEADLINE,
    );
    let mut presentation = ShardedPresentation::new(
        2,
        events.clone(),
        Arc::new(Sequencer::new()),
        "bm-centralized".to_owned(),
        None,
    )
    .with_centralized_phases();
    let (mut scheduler, _) = presentation_update(vec![profiling_stats(true, 7, 3)], 99);
    let (_, live_counters) = mirrored(7, 3);
    scheduler.live_counters.insert(0, live_counters);
    presentation.absorb_update(
        ShardLiveUpdate {
            shard_id: 2,
            heartbeat: HeartbeatAccumulator::new().snapshot(
                0,
                HeartbeatCounters::default(),
                HeartbeatSaturation::default(),
            ),
            phases: ShardPhaseStates::new(),
            facts: scheduler.clone(),
            presentation: None,
        },
        0,
    );
    assert_eq!(presentation.covered_phases().len(), 1);
    assert!(presentation.accumulator.is_none());
    for (worker, ordinals) in [(0, vec![6, 1]), (1, vec![4])] {
        let (mut facts, mut update) = presentation_update(Vec::new(), ordinals.len() as u64);
        // Even a malformed processor scheduler stamp is not a second issuer.
        facts.phase_stats.insert(0, profiling_stats(true, 100, 100));
        update.ordinals = Some(ordinals);
        presentation.absorb(worker, facts, update, 1);
    }
    presentation.absorb_centralized_phase(scheduler, 2);
    assert!(!presentation.metrics_summary_lost);
    assert!(presentation.publish_metrics(2));
    let facts = presentation.centralized_progress_facts().unwrap();
    assert_eq!(facts.records[&0].success, 3);
    assert_eq!(facts.phase_stats[&0].requests_sent, 7);
    let (residual_facts, mut residual) = presentation_update(Vec::new(), 1);
    residual.ordinals = Some(vec![3]);
    presentation.absorb_update(
        ShardLiveUpdate {
            shard_id: 3,
            heartbeat: HeartbeatAccumulator::new().snapshot(
                0,
                HeartbeatCounters::default(),
                HeartbeatSaturation::default(),
            ),
            phases: ShardPhaseStates::new(),
            facts: residual_facts,
            presentation: Some(residual),
        },
        3,
    );
    assert!(!presentation.metrics_summary_lost);
    assert_eq!(
        presentation.accumulator.as_ref().unwrap().ingested_count(),
        4
    );
    assert_eq!(
        presentation.centralized_progress_facts().unwrap().records[&0].success,
        4
    );
    assert_eq!(presentation.shards.len(), 2);
    presentation.finish(3);
    drop(presentation);
    drop(events);
    join.join().unwrap();
    let raw = frames.0.lock().unwrap();
    let frames: Vec<serde_json::Value> = std::str::from_utf8(&raw)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    let progress = frames
        .iter()
        .rfind(|frame| frame["event"] == "phase_progress")
        .unwrap();
    assert_eq!(progress["stats"]["requests_sent"], 7);
    assert_eq!(progress["stats"]["requests_completed"], 3);
    assert_eq!(progress["stats"]["total_expected_requests"], 10);
    assert_eq!(progress["stats"]["success_records"], 4);
    let workers = frames
        .iter()
        .rfind(|frame| frame["event"] == "worker_status")
        .unwrap();
    assert_eq!(workers["workers"].as_array().unwrap().len(), 2);
}

#[test]
fn presentation_publishes_full_coverage_phase_progress_workers_and_metrics() {
    let frames = Frames::default();
    let (events, join) = crate::kernel::event_writer::spawn(
        frames.clone(),
        SimClock::new(),
        crate::kernel::event_writer::EVENT_WRITE_DEADLINE,
    );
    let mut presentation = ShardedPresentation::new(
        2,
        events.clone(),
        Arc::new(Sequencer::new()),
        "bm-shards".to_owned(),
        None,
    );
    let (facts, update) = presentation_update(vec![profiling_stats(true, 4, 2)], 2);
    presentation.absorb(0, facts, update, 0);
    // Metrics wait for every shard: a 1/1 coverage claim must be honest.
    assert!(!presentation.publish_metrics(0));
    let (facts, update) = presentation_update(vec![profiling_stats(true, 3, 1)], 1);
    presentation.absorb(1, facts, update, 1);
    assert!(presentation.publish_metrics(1));
    presentation.finish(2);
    // Dropping every handle lets the writer drain every retained
    // coalesced event and exit (a terminal would discard them).
    drop(presentation);
    drop(events);
    let _ = join.join();
    let raw = frames.0.lock().unwrap();
    let frames: Vec<serde_json::Value> = std::str::from_utf8(&raw)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    let states: Vec<&str> = frames
        .iter()
        .filter(|frame| frame["event"] == "phase_state")
        .map(|frame| frame["state"].as_str().unwrap())
        .collect();
    // The phase becomes visible only once both shards reported it.
    assert_eq!(states, ["created", "started"]);
    let progress = frames
        .iter()
        .rfind(|frame| frame["event"] == "phase_progress")
        .expect("phase_progress");
    assert_eq!(progress["stats"]["requests_sent"], 7);
    assert_eq!(progress["stats"]["requests_completed"], 3);
    assert_eq!(progress["stats"]["total_expected_requests"], 20);
    assert_eq!(progress["stats"]["success_records"], 3);
    let workers = frames
        .iter()
        .rfind(|frame| frame["event"] == "worker_status")
        .expect("worker_status");
    assert_eq!(workers["workers"][0]["worker_id"], "worker_0");
    assert_eq!(workers["workers"][1]["tasks_total"], 3);
    let live = frames
        .iter()
        .find(|frame| frame["event"] == "live_metrics")
        .expect("live_metrics");
    let request_count = live["metrics"]
        .as_array()
        .unwrap()
        .iter()
        .find(|metric| metric["tag"] == "request_count")
        .unwrap();
    assert_eq!(request_count["avg"], 3.0);
}

/// The coordinator publishes a profiling phase-scoped table beside the
/// run table once every shard reports the profiling phase, and that
/// table excludes warmup records; while only warmup is covered, it
/// publishes the run table alone.
#[test]
fn presentation_publishes_a_profiling_scope_that_excludes_warmup() {
    const UTC_EPOCH_NS: i64 = 1_700_000_000_000_000_000;
    const PUBLISH_NOW_NS: i64 = 2_000_000_000;

    fn delta(phase: Phase, records: i64) -> ShardPresentationUpdate {
        let mut metrics_delta = MetricsAccumulator::with_config(MetricsConfig::default());
        for index in 0..records {
            let mut record = crate::capture::execute::live_presentation::successful_test_ingest(
                index,
                index + 5_000_000,
            );
            record.phase = phase;
            metrics_delta.process_record(&record);
        }
        ShardPresentationUpdate {
            metrics_delta,
            ordinals: None,
            thread_id: None,
        }
    }
    fn facts(stats: Vec<PhaseStats>) -> ShardFacts {
        ShardFacts {
            phase_stats: stats
                .into_iter()
                .map(|stats| (stats.phase_index, stats))
                .collect(),
            records: BTreeMap::new(),
            live_counters: BTreeMap::new(),
        }
    }
    let mut warmup = profiling_stats(true, 2, 2);
    warmup.phase_id = "warmup".to_owned();
    warmup.kind = aiperf_workloads::timing::PhaseKind::Warmup;
    warmup.phase_index = 0;
    let mut profiling = profiling_stats(true, 3, 3);
    profiling.phase_index = 1;

    let frames = Frames::default();
    let (events, join) = crate::kernel::event_writer::spawn(
        frames.clone(),
        SimClock::new(),
        crate::kernel::event_writer::EVENT_WRITE_DEADLINE,
    );
    let mut presentation = ShardedPresentation::new(
        2,
        events.clone(),
        Arc::new(Sequencer::new()),
        "bm-scopes".to_owned(),
        Some(
            aiperf_core::clock::UtcMonotonicAnchor::new(UTC_EPOCH_NS, 0, 0)
                .expect("fixed test anchor is post-epoch"),
        ),
    );
    // Warmup only: the run table, and no phase table.
    for shard in 0..2 {
        presentation.absorb(
            shard,
            facts(vec![warmup.clone()]),
            delta(Phase::Warmup, 1),
            0,
        );
    }
    assert!(presentation.profiling_phase().is_none());
    assert!(presentation.publish_metrics(1));
    // Profiling covered on every shard: both scopes.
    for shard in 0..2 {
        presentation.absorb(
            shard,
            facts(vec![warmup.clone(), profiling.clone()]),
            delta(Phase::Profiling, 2),
            2,
        );
    }
    assert_eq!(
        presentation.profiling_phase(),
        Some((1, "profiling".to_owned()))
    );
    assert!(presentation.publish_metrics(PUBLISH_NOW_NS));
    drop(presentation);
    drop(events);
    let _ = join.join();
    let raw = frames.0.lock().unwrap();
    let frames: Vec<serde_json::Value> = std::str::from_utf8(&raw)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    let request_count = |frame: &serde_json::Value| {
        frame["metrics"]
            .as_array()
            .unwrap()
            .iter()
            .find(|metric| metric["tag"] == "request_count")
            .and_then(|metric| metric["avg"].as_f64())
    };
    let live: Vec<&serde_json::Value> = frames
        .iter()
        .filter(|frame| frame["event"] == "live_metrics")
        .collect();
    // No warmup-scoped table is ever published.
    assert!(
        live.iter()
            .all(|frame| frame["scope"]["kind"] == "run"
                || frame["scope"]["phase_name"] == "profiling"),
        "{live:#?}"
    );
    let run = live
        .iter()
        .rfind(|frame| frame["scope"]["kind"] == "run")
        .expect("run-scoped live_metrics");
    assert_eq!(request_count(run), Some(6.0), "2 warmup + 4 profiling");
    let phase: Vec<&&serde_json::Value> = live
        .iter()
        .filter(|frame| frame["scope"]["kind"] == "phase")
        .collect();
    assert_eq!(phase.len(), 1, "{live:#?}");
    assert_eq!(phase[0]["scope"]["phase_index"], 1);
    assert_eq!(phase[0]["revision"], 0);
    assert_eq!(request_count(phase[0]), Some(4.0), "profiling records only");
    // The profiling phase's counters are republished at the table's own
    // instant and ahead of it, so a consumer never pairs the table with
    // counters up to a worker-health interval stale.
    let progress = frames
        .iter()
        .rfind(|frame| frame["event"] == "phase_progress" && frame["phase_index"] == 1)
        .expect("profiling phase_progress");
    assert_eq!(progress["observed_at_ns"], phase[0]["observed_at_ns"]);
    assert_eq!(phase[0]["observed_at_ns"], UTC_EPOCH_NS + PUBLISH_NOW_NS);
    // The UTC anchor moves absolute observation instants only: this rate still
    // uses the two-second monotonic span from the phase's zero start.
    assert_eq!(progress["stats"]["requests_per_second"], 3.0);
    assert!(
        progress["sequence"].as_u64() < phase[0]["sequence"].as_u64(),
        "progress precedes the table: {progress:#} vs {:#}",
        phase[0]
    );
    let phase_snapshot = frames
        .iter()
        .rfind(|frame| frame["event"] == "metrics_snapshot" && frame["scope"]["kind"] == "phase")
        .expect("phase-scoped metrics_snapshot");
    assert_eq!(phase_snapshot["metrics"]["request_count"], 4.0);
    assert_eq!(phase_snapshot["observed_at_ns"], phase[0]["observed_at_ns"]);
    assert_eq!(
        phase_snapshot["observed_at_ns"],
        UTC_EPOCH_NS + PUBLISH_NOW_NS
    );
}

fn phase_state(
    phase_index: u32,
    phase_name: &str,
    phase_kind: PhaseKindV2,
    state: PhaseLifecycleStateV2,
    revision: u64,
    observed_at_ns: i64,
) -> DistributedWorkerGroupPhaseState {
    DistributedWorkerGroupPhaseState {
        phase_index,
        phase_name: phase_name.to_owned(),
        phase_kind,
        revision,
        state,
        observed_at_ns,
        completion_reason: None,
        progress: None,
    }
}

#[test]
fn merge_worker_group_observation_requires_full_per_phase_shard_coverage() {
    let heartbeat = HeartbeatAccumulator::new().snapshot(
        10,
        HeartbeatCounters::default(),
        HeartbeatSaturation::default(),
    );
    let heartbeats = vec![Some(heartbeat.clone()), Some(heartbeat)];

    // Shard zero has already entered profiling, while shard one has only
    // reached warmup. Profiling must not leak as a partial group phase, and
    // warmup must remain present once profiling appears on both shards.
    let mut first = ShardPhaseStates::new();
    first.insert(
        (0, "warmup".to_owned()),
        phase_state(
            0,
            "warmup",
            PhaseKindV2::Warmup,
            PhaseLifecycleStateV2::Complete,
            2,
            20,
        ),
    );
    first.insert(
        (1, "profiling".to_owned()),
        phase_state(
            1,
            "profiling",
            PhaseKindV2::Profiling,
            PhaseLifecycleStateV2::Started,
            0,
            30,
        ),
    );
    let mut second = ShardPhaseStates::new();
    second.insert(
        (0, "warmup".to_owned()),
        phase_state(
            0,
            "warmup",
            PhaseKindV2::Warmup,
            PhaseLifecycleStateV2::Started,
            0,
            25,
        ),
    );

    let mixed_phase = merge_worker_group_observation(
        &heartbeats,
        &[first.clone(), second.clone()],
        &[ShardFacts::default(), ShardFacts::default()],
        ProgressInstant {
            timeline: &LiveTimeline::default(),
            now_wall: 40,
        },
        40,
    )
    .expect("both shards reported heartbeats");
    assert_eq!(mixed_phase.phases.len(), 1);
    assert_eq!(mixed_phase.phases[0].phase_name, "warmup");
    assert_eq!(
        mixed_phase.phases[0].state,
        PhaseLifecycleStateV2::Started,
        "the merged phase holds at the slowest shard's lifecycle frontier"
    );
    assert_eq!(mixed_phase.phases[0].revision, 0);

    second.insert(
        (1, "profiling".to_owned()),
        phase_state(
            1,
            "profiling",
            PhaseKindV2::Profiling,
            PhaseLifecycleStateV2::Started,
            0,
            35,
        ),
    );
    let fully_covered = merge_worker_group_observation(
        &heartbeats,
        &[first, second],
        &[ShardFacts::default(), ShardFacts::default()],
        ProgressInstant {
            timeline: &LiveTimeline::default(),
            now_wall: 50,
        },
        50,
    )
    .unwrap();
    let phase_names: Vec<_> = fully_covered
        .phases
        .iter()
        .map(|phase| phase.phase_name.as_str())
        .collect();
    assert_eq!(phase_names, ["warmup", "profiling"]);
    assert_eq!(
        fully_covered.phases[0].state,
        PhaseLifecycleStateV2::Started,
        "completed predecessor phases remain while profiling begins"
    );
}

/// `Independent` is the partition mode: each shard admits against its own
/// disjoint `owned_cap` slice of the worker-group cap, so the merged
/// limit is the SUM of the slices — the group cap reconstructed exactly.
#[test]
fn independent_concurrency_limit_sums_disjoint_shard_slices() {
    let slice = || {
        HeartbeatAccumulator::new().snapshot(
            10,
            HeartbeatCounters::default(),
            HeartbeatSaturation {
                in_flight: 1,
                concurrency_limit: 2,
            },
        )
    };
    let heartbeats = [Some(slice()), Some(slice()), Some(slice()), Some(slice())];
    let phases: [ShardPhaseStates; 4] = std::array::from_fn(|_| ShardPhaseStates::new());
    let facts: [ShardFacts; 4] = std::array::from_fn(|_| ShardFacts::default());
    let observation = merge_worker_group_observation(
        &heartbeats,
        &phases,
        &facts,
        ProgressInstant {
            timeline: &LiveTimeline::default(),
            now_wall: 40,
        },
        40,
    )
    .expect("every shard reported a heartbeat");
    assert_eq!(
        observation.heartbeat.saturation.concurrency_limit, 8,
        "four disjoint 2-wide slices must sum back to the 8-wide group cap"
    );
    assert_eq!(observation.heartbeat.saturation.in_flight, 4);
}

/// `UserCentric` slices its `concurrency` cap per thread
/// (`owned_share`, an exact unfloored partition — admission is a shard-local
/// pool), so its stamps are partitions and must SUM back to the group cap.
#[test]
fn user_centric_concurrency_limit_sums_thread_shares() {
    // `slice_phase_for_thread` on a user_centric phase with concurrency 8
    // over 4 threads: each shard stamps its exact 2-wide share.
    let share = || {
        HeartbeatAccumulator::new().snapshot(
            10,
            HeartbeatCounters::default(),
            HeartbeatSaturation {
                in_flight: 1,
                concurrency_limit: 2,
            },
        )
    };
    let heartbeats = [Some(share()), Some(share()), Some(share()), Some(share())];
    let phases: [ShardPhaseStates; 4] = std::array::from_fn(|_| ShardPhaseStates::new());
    let facts: [ShardFacts; 4] = std::array::from_fn(|_| ShardFacts {
        phase_stats: [(0, profiling_stats(true, 2, 0))].into(),
        ..Default::default()
    });
    let observation = merge_worker_group_observation(
        &heartbeats,
        &phases,
        &facts,
        ProgressInstant {
            timeline: &LiveTimeline::default(),
            now_wall: 40,
        },
        40,
    )
    .expect("every shard reported a heartbeat");
    assert_eq!(
        observation.heartbeat.saturation.concurrency_limit, 8,
        "four exact 2-wide user shares must sum back to the 8-wide group cap"
    );
}

/// The off-thread tick path must summarize an exact as-of-tick snapshot:
/// its summary equals a from-scratch fold of exactly the records absorbed
/// BEFORE the take across every catalog field (count/sum/avg/std/
/// quantiles/absence/order all ride `AccumulatorSummary`'s `PartialEq`),
/// and deltas absorbed while the snapshot is out fold into the single
/// pending aggregate in arrival order and merge back once, so the restored
/// fold equals the full from-scratch fold.
#[test]
fn tick_snapshot_summarizes_the_exact_as_of_cut_and_restores_without_loss() {
    fn phased_ingest(start_ns: i64, ttft_ns: i64, latency_ns: i64, phase: Phase) -> RecordIngest {
        let mut ingest = RecordIngest::minimal(start_ns, start_ns + latency_ns, phase);
        ingest.first_token_ns = Some(start_ns + ttft_ns);
        ingest
    }

    let clock = Rc::new(SimClock::new());
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let handle = ShardLiveHandle::new(
        0,
        clock,
        Duration::from_secs(30),
        0,
        tx,
        Capabilities::all(),
        Some(MetricsConfig::default()),
    );
    let (events, _join) = crate::kernel::event_writer::spawn(
        std::io::sink(),
        SimClock::new(),
        crate::kernel::event_writer::EVENT_WRITE_DEADLINE,
    );
    let mut presentation =
        ShardedPresentation::new(1, events, Arc::new(Sequencer::new()), "bm".to_owned(), None);
    // The take keeps the no-publish gate: nothing until the shard reports.
    assert!(presentation.take_metrics_snapshot().is_none());

    // Batch 1: mixed population (unequal latency/TTFT/OSL, sparse TTFT,
    // an error row, a warmup-phase row) so percentile/std/order and phase
    // partitioning are all observable in the exact summary.
    let mut streaming = phased_ingest(0, 2_000_000, 210_000_000, Phase::Profiling);
    streaming.last_content_ns = Some(10_000_000);
    streaming.tokens.output = Some(6);
    streaming.tokens.first_content_chunk_tokens = Some(2);
    let mut warmup = phased_ingest(1_000_000, 1_000_000, 20_000_000, Phase::Warmup);
    warmup.tokens.output = Some(3);
    let mut failed = phased_ingest(2_000_000, 1_000_000, 900_000_000, Phase::Profiling);
    failed.errored = true;
    let sparse = RecordIngest::minimal(3_000_000, 900_000_000, Phase::Profiling);
    let batch1 = [streaming, warmup, failed, sparse];
    let mut reference = MetricsAccumulator::with_config(MetricsConfig::default());
    for record in &batch1 {
        handle.observe_record(record, Some(0));
        reference.process_record(record);
    }
    // Force the batch-1 heartbeat (terminal phase observation sends
    // immediately) and absorb it: the shard has reported.
    let config = PhaseConfig::new(
        "profiling",
        aiperf_workloads::timing::PhaseKind::Profiling,
        StopConfig::default(),
    );
    let phase_clock = Rc::new(SimClock::new());
    let mut lifecycle = PhaseLifecycle::new(phase_clock, &config);
    lifecycle.start().unwrap();
    let stats = PhaseStats::snapshot(&config, &lifecycle, &PhaseProgress::new(config.stop));
    handle.observe_phase(&stats, None, true);
    while let Ok(update) = rx.try_recv() {
        presentation.absorb(
            update.shard_id,
            update.facts,
            update.presentation.unwrap(),
            0,
        );
    }

    // The off-thread cut: take the owned snapshot and compute exactly what
    // the blocking-pool job computes.
    let snapshot = presentation
        .take_metrics_snapshot()
        .expect("the reported shard's fold snapshots");
    assert!(presentation.accumulator.is_none());
    // A second take while one is out is refused: single in-flight.
    assert!(presentation.take_metrics_snapshot().is_none());
    let cut_summary = snapshot.summarize();
    let reference_summary = reference.summarize();
    assert_eq!(cut_summary, reference_summary);
    assert_eq!(
        live_metrics_from_summary(&cut_summary),
        live_metrics_from_summary(&reference_summary)
    );
    assert_eq!(
        snapshot_metrics(&live_metrics_from_summary(&cut_summary)),
        snapshot_metrics(&live_metrics_from_summary(&reference_summary))
    );

    // Batches 2 and 3 arrive while the snapshot is out: both deltas fold
    // into the ONE pending aggregate in arrival order instead of merging
    // into the missing fold (and neither adopts as a fresh history).
    let mut late = phased_ingest(4_000_000, 3_000_000, 150_000_000, Phase::Profiling);
    late.last_content_ns = Some(50_000_000);
    late.tokens.output = Some(9);
    late.tokens.first_content_chunk_tokens = Some(4);
    handle.observe_record(&late, Some(0));
    reference.process_record(&late);
    handle.observe_phase(&stats, None, true);
    while let Ok(update) = rx.try_recv() {
        presentation.absorb(
            update.shard_id,
            update.facts,
            update.presentation.unwrap(),
            0,
        );
    }
    assert!(presentation.accumulator.is_none());
    assert!(presentation.pending_metrics_delta.is_some());
    let mut later = phased_ingest(5_000_000, 500_000, 75_000_000, Phase::Profiling);
    later.tokens.output = Some(2);
    let mut later_errored = phased_ingest(6_000_000, 1_500_000, 300_000_000, Phase::Profiling);
    later_errored.errored = true;
    handle.observe_record(&later, Some(0));
    handle.observe_record(&later_errored, Some(0));
    reference.process_record(&later);
    reference.process_record(&later_errored);
    handle.observe_phase(&stats, None, true);
    while let Ok(update) = rx.try_recv() {
        presentation.absorb(
            update.shard_id,
            update.facts,
            update.presentation.unwrap(),
            0,
        );
    }
    assert!(presentation.accumulator.is_none());

    // Restore merges the pending aggregate once, its rows still in arrival
    // order: the fold equals the from-scratch fold of all three batches (a
    // double-merge, a lost record, or a reordered row would diverge
    // somewhere in the exact summary).
    presentation.restore_metrics_snapshot(snapshot);
    assert!(!presentation.summary_snapshot_pending);
    assert!(presentation.pending_metrics_delta.is_none());
    let restored = presentation
        .take_metrics_snapshot()
        .expect("the restored fold snapshots again");
    assert_eq!(restored.summarize(), reference.summarize());
}

#[test]
fn absolute_handle_emits_compact_maps_and_sketch_uses_append_mode() {
    for storage_mode in [
        aiperf_core::model::metrics::MetricsStorageMode::Exact,
        aiperf_core::model::metrics::MetricsStorageMode::Sketch { compression: 100.0 },
    ] {
        let is_exact = matches!(
            storage_mode,
            aiperf_core::model::metrics::MetricsStorageMode::Exact
        );
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let handle = ShardLiveHandle::new(
            0,
            Rc::new(SimClock::new()),
            Duration::from_secs(2),
            0,
            tx,
            Capabilities::all(),
            Some(MetricsConfig {
                storage_mode,
                ..MetricsConfig::default()
            }),
        )
        .with_absolute_ordinals();
        handle.observe_record_at(
            &sample_ingest(0, 1_000_000, 5_000_000),
            Some(0),
            Some(10_000),
        );
        handle.send_if_due(&mut handle.state.borrow_mut(), true);
        let update = rx.try_recv().unwrap().presentation.unwrap();
        if is_exact {
            assert_eq!(update.ordinals, Some(vec![10_000]));
            assert_eq!(update.metrics_delta.column_store().row_count(), 1);
        } else {
            assert!(update.ordinals.is_none());
        }
    }
}

#[test]
fn centralized_exact_live_prewarm_then_profiling_publishes_correct_snapshot() {
    for flush_prewarm in [false, true] {
        let clock = Rc::new(SimClock::new());
        let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();
        let handles: Vec<_> = (0..2)
            .map(|worker| {
                ShardLiveHandle::new(
                    worker,
                    clock.clone(),
                    Duration::from_secs(2),
                    0,
                    sender.clone(),
                    Capabilities::all(),
                    Some(MetricsConfig::default()),
                )
                .with_absolute_ordinals()
            })
            .collect();
        let frames = Frames::default();
        let (events, join) = crate::kernel::event_writer::spawn(
            frames.clone(),
            SimClock::new(),
            crate::kernel::event_writer::EVENT_WRITE_DEADLINE,
        );
        let mut presentation = ShardedPresentation::new(
            2,
            events.clone(),
            Arc::new(Sequencer::new()),
            "bm-prewarm".to_owned(),
            None,
        )
        .with_centralized_phases();
        let mut reference = MetricsAccumulator::new();
        let mut prewarm = sample_ingest(0, 1_000_000, 900_000_000);
        prewarm.is_prewarm = true; // Authored generate: false turn.
        prewarm.request_index = Some(0);
        handles[0].observe_record_at(&prewarm, Some(0), Some(0));
        reference.process_record(&prewarm);
        if flush_prewarm {
            handles[0].flush();
            let update = receiver.try_recv().unwrap();
            let delta = update.presentation.as_ref().unwrap();
            assert_eq!(delta.ordinals, Some(vec![]));
            assert_eq!(delta.metrics_delta.column_store().row_count(), 0);
            presentation.absorb_update(update, 0);
            assert!(!presentation.metrics_summary_lost);
        }
        // Out-of-order processor completion retains absolute identity,
        // including the gap left by the non-generating prewarm turn.
        for (worker, ordinal, latency_ns) in [(0, 2, 30_000_000), (1, 1, 10_000_000)] {
            let mut record = sample_ingest(1_000_000_000, 2_000_000, latency_ns);
            record.request_index = Some(ordinal);
            handles[worker].observe_record_at(&record, Some(0), Some(ordinal));
            reference.process_record(&record);
        }
        let mut skipped = sample_ingest(1_000_000_000, 1_000_000, 5_000_000);
        skipped.context_overflow_skip = true;
        skipped.request_index = Some(3);
        handles[0].observe_record_at(&skipped, Some(0), Some(3));
        reference.process_record(&skipped);
        for (worker, ordinal) in [(0, 2), (1, 1)] {
            handles[worker].flush();
            let update = receiver.try_recv().unwrap();
            let delta = update.presentation.as_ref().unwrap();
            assert_eq!(delta.ordinals, Some(vec![ordinal]));
            assert_eq!(delta.metrics_delta.column_store().row_count(), 1);
            presentation.absorb_update(update, 1_000_000_000);
        }
        assert!(!presentation.metrics_summary_lost);
        let snapshot = presentation
            .take_metrics_snapshot()
            .expect("exact live snapshot");
        assert_eq!(snapshot.ingested_count(), 2);
        assert_eq!(snapshot.column_store().row_count(), 3);
        assert_eq!(snapshot.summarize(), reference.summarize());
        let expected = live_metrics_from_summary(
            &reference
                .export_metric_results(&aiperf_core::model::metrics::window::ExportContext::all()),
        );
        presentation.restore_metrics_snapshot(snapshot);
        assert!(presentation.publish_metrics(1_000_000_000));
        drop(handles);
        drop(presentation);
        drop(events);
        join.join().unwrap();
        let raw = frames.0.lock().unwrap();
        let frames: Vec<serde_json::Value> = std::str::from_utf8(&raw)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        let snapshot = frames
            .iter()
            .rfind(|frame| frame["event"] == "metrics_snapshot")
            .expect("metrics_snapshot after prewarm");
        assert_eq!(
            snapshot["metrics"],
            serde_json::to_value(snapshot_metrics(&expected)).unwrap()
        );
        let live = frames
            .iter()
            .rfind(|frame| frame["event"] == "live_metrics")
            .expect("live_metrics after prewarm");
        assert_eq!(live["metrics"], serde_json::to_value(&expected).unwrap());
        let count = live["metrics"]
            .as_array()
            .unwrap()
            .iter()
            .find(|metric| metric["tag"] == "request_count")
            .unwrap();
        assert_eq!(count["avg"], 2.0);
    }
}

#[test]
fn centralized_exact_live_real_row_map_mismatch_stays_fail_closed() {
    for extra_ordinal in [false, true] {
        let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();
        let handle = ShardLiveHandle::new(
            0,
            Rc::new(SimClock::new()),
            Duration::from_secs(2),
            0,
            sender,
            Capabilities::all(),
            Some(MetricsConfig::default()),
        )
        .with_absolute_ordinals();
        let (events, join) = crate::kernel::event_writer::spawn(
            std::io::sink(),
            SimClock::new(),
            crate::kernel::event_writer::EVENT_WRITE_DEADLINE,
        );
        let mut presentation = ShardedPresentation::new(
            1,
            events,
            Arc::new(Sequencer::new()),
            "bm-mismatch".to_owned(),
            None,
        )
        .with_centralized_phases();
        // A real row without an ordinal must not be silently omitted.
        handle.observe_record_at(&sample_ingest(0, 1, 2), Some(0), None);
        handle.flush();
        let mut update = receiver.try_recv().unwrap();
        let delta = update.presentation.as_mut().unwrap();
        assert_eq!(delta.metrics_delta.column_store().row_count(), 1);
        assert_eq!(delta.ordinals, Some(vec![]));
        if extra_ordinal {
            delta.ordinals = Some(vec![0, 1]);
        }
        presentation.absorb_update(update, 0);
        assert!(presentation.metrics_summary_lost);
        handle.observe_record_at(&sample_ingest(10, 1, 2), Some(0), Some(2));
        handle.flush();
        presentation.absorb_update(receiver.try_recv().unwrap(), 10);
        assert!(presentation.metrics_summary_lost);
        assert!(presentation.take_metrics_snapshot().is_none());
        assert!(!presentation.publish_metrics(10));
        drop(handle);
        drop(presentation);
        join.join().unwrap();
    }
}

#[test]
fn idle_processor_updates_establish_exact_live_coverage_without_records() {
    let (events, _join) = crate::kernel::event_writer::spawn(
        std::io::sink(),
        SimClock::new(),
        crate::kernel::event_writer::EVENT_WRITE_DEADLINE,
    );
    let mut presentation =
        ShardedPresentation::new(4, events, Arc::new(Sequencer::new()), "bm".to_owned(), None);
    let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();
    let handles: Vec<_> = (0..4)
        .map(|worker| {
            ShardLiveHandle::new(
                worker,
                Rc::new(SimClock::new()),
                Duration::from_secs(30),
                0,
                sender.clone(),
                Capabilities::all(),
                Some(MetricsConfig::default()),
            )
            .with_absolute_ordinals()
        })
        .collect();
    for handle in &handles {
        assert!(presentation.take_metrics_snapshot().is_none());
        handle.flush();
        let update = receiver.try_recv().unwrap();
        assert_eq!(update.heartbeat.counters, HeartbeatCounters::default());
        assert_eq!(update.presentation.as_ref().unwrap().ordinals, Some(vec![]));
        presentation.absorb_update(update, 0);
    }
    let snapshot = presentation.take_metrics_snapshot().unwrap();
    assert_eq!(snapshot.ingested_count(), 0);
    assert_eq!(snapshot.column_store().row_count(), 0);
    presentation.restore_metrics_snapshot(snapshot);
    handles[0].observe_record_at(&sample_ingest(0, 1, 2), Some(0), Some(7));
    handles[0].flush();
    presentation.absorb_update(receiver.try_recv().unwrap(), 0);
    let snapshot = presentation.take_metrics_snapshot().unwrap();
    assert_eq!(snapshot.ingested_count(), 1);
    assert_eq!(snapshot.column_store().row_count(), 8);
    assert!(!presentation.metrics_summary_lost);
}

#[test]
fn compact_absolute_deltas_preserve_slots_across_snapshot_restore() {
    let (events, _join) = crate::kernel::event_writer::spawn(
        std::io::sink(),
        SimClock::new(),
        crate::kernel::event_writer::EVENT_WRITE_DEADLINE,
    );
    let mut presentation =
        ShardedPresentation::new(1, events, Arc::new(Sequencer::new()), "bm".to_owned(), None);
    let mut reference = MetricsAccumulator::new();
    let mut absorb = |presentation: &mut ShardedPresentation, ordinals: &[usize]| {
        let mut delta = MetricsAccumulator::new();
        for &ordinal in ordinals {
            let mut ingest = sample_ingest(
                ordinal as i64 * 1_000_000,
                2_000_000,
                10_000_000 + ordinal as i64 * 100_000,
            );
            ingest.request_index = Some(ordinal);
            reference.process_record(&ingest);
            delta.process_record_unindexed(&ingest);
        }
        assert_eq!(delta.column_store().row_count(), ordinals.len());
        presentation.absorb(
            0,
            ShardFacts::default(),
            ShardPresentationUpdate {
                metrics_delta: delta,
                ordinals: Some(ordinals.to_vec()),
                thread_id: None,
            },
            0,
        );
    };
    absorb(&mut presentation, &[31, 2]);
    let snapshot = presentation.take_metrics_snapshot().unwrap();
    assert_eq!(snapshot.column_store().row_count(), 32);
    absorb(&mut presentation, &[19]);
    absorb(&mut presentation, &[7, 40]);
    presentation.restore_metrics_snapshot(snapshot);
    let restored = presentation.take_metrics_snapshot().unwrap();
    assert_eq!(restored.column_store().row_count(), 41);
    assert_eq!(restored.summarize(), reference.summarize());
    // Replaying a slot while the snapshot is out must not resurrect a
    // partial fold when the owned snapshot returns.
    let mut duplicate = MetricsAccumulator::new();
    duplicate.process_record_unindexed(&sample_ingest(0, 1_000_000, 5_000_000));
    presentation.absorb(
        0,
        ShardFacts::default(),
        ShardPresentationUpdate {
            metrics_delta: duplicate,
            ordinals: Some(vec![19]),
            thread_id: None,
        },
        0,
    );
    let stale_summary = LiveTickSummary::compute(&restored);
    presentation.restore_metrics_snapshot(restored);
    assert!(presentation.metrics_summary_lost);
    assert!(!presentation.publish_computed_summary(0, stale_summary));
    assert!(presentation.take_metrics_snapshot().is_none());
    assert!(!presentation.publish_metrics(0));
}

/// Sketch stores never offload: the take refuses so the run keeps the
/// synchronous sequential absorb/summarize path (the bounded sketch
/// summary is cheap, and its non-associative merge statistics must not
/// change grouping). The synchronous publish keeps working unchanged.
#[test]
fn tick_snapshot_refuses_sketch_storage_and_sync_publish_is_unchanged() {
    let clock = Rc::new(SimClock::new());
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let sketch_config = MetricsConfig {
        storage_mode: aiperf_core::model::metrics::MetricsStorageMode::Sketch {
            compression: 100.0,
        },
        ..MetricsConfig::default()
    };
    let handle = ShardLiveHandle::new(
        0,
        clock,
        Duration::from_secs(30),
        0,
        tx,
        Capabilities::all(),
        Some(sketch_config.clone()),
    );
    let (events, _join) = crate::kernel::event_writer::spawn(
        std::io::sink(),
        SimClock::new(),
        crate::kernel::event_writer::EVENT_WRITE_DEADLINE,
    );
    let mut presentation =
        ShardedPresentation::new(1, events, Arc::new(Sequencer::new()), "bm".to_owned(), None);
    let mut reference = MetricsAccumulator::with_config(sketch_config);
    let first = sample_ingest(0, 2_000_000, 210_000_000);
    let second = sample_ingest(1_000_000, 1_000_000, 90_000_000);
    for record in [&first, &second] {
        handle.observe_record(record, Some(0));
        reference.process_record(record);
    }
    let config = PhaseConfig::new(
        "profiling",
        aiperf_workloads::timing::PhaseKind::Profiling,
        StopConfig::default(),
    );
    let phase_clock = Rc::new(SimClock::new());
    let mut lifecycle = PhaseLifecycle::new(phase_clock, &config);
    lifecycle.start().unwrap();
    let stats = PhaseStats::snapshot(&config, &lifecycle, &PhaseProgress::new(config.stop));
    handle.observe_phase(&stats, None, true);
    while let Ok(update) = rx.try_recv() {
        presentation.absorb(
            update.shard_id,
            update.facts,
            update.presentation.unwrap(),
            0,
        );
    }

    // The offload gate refuses the sketch store and leaves the fold in
    // place; the synchronous publish summarizes the same sketch state.
    assert!(presentation.take_metrics_snapshot().is_none());
    assert!(presentation.accumulator.is_some());
    assert!(!presentation.summary_snapshot_pending);
    let fold = presentation
        .accumulator
        .as_ref()
        .expect("the sketch fold stays put");
    assert_eq!(fold.summarize(), reference.summarize());
    assert!(presentation.publish_metrics(0));
}

/// The single pending aggregate must reproduce the serial merge chain
/// exactly: folding every mid-compute heartbeat delta into one aggregate
/// in arrival order and merging once at restore equals the serial
/// `fold.merge(d1); fold.merge(d2); ...` chain over the same deltas — row
/// order and every catalog value. Sixteen mid-compute deltas of
/// mixed-magnitude finite integer-ns rows with sparse TTFT, sparse error
/// rows, and warmup/profiling mixes.
#[test]
fn pending_aggregate_matches_the_old_serial_merge_chain_exactly() {
    // Deterministic mixed-shape batches: large and small unequal
    // latencies, sparse TTFT, sparse errors, alternating phases.
    let make_batch = |index: usize| -> Vec<RecordIngest> {
        (0..3)
            .map(|slot| {
                let start_ns = (index * 3 + slot) as i64 * 7_000_003 + 1_000_000;
                let latency_ns = if (index + slot).is_multiple_of(3) {
                    900_000_000 - index as i64 * 1_000
                } else {
                    1_000 + (index as i64 * 977 + slot as i64 * 31) % 50_000
                };
                let phase = if index % 4 == 1 {
                    Phase::Warmup
                } else {
                    Phase::Profiling
                };
                let mut ingest = RecordIngest::minimal(start_ns, start_ns + latency_ns, phase);
                if slot % 2 == 0 {
                    ingest.first_token_ns = Some(start_ns + latency_ns / 5 + 1);
                }
                if index % 5 == 4 && slot == 2 {
                    ingest.errored = true;
                }
                if slot == 1 {
                    ingest.tokens.output = Some((index + 1) as u64);
                }
                ingest
            })
            .collect()
    };
    let make_delta = |records: &[RecordIngest]| {
        let mut delta = MetricsAccumulator::with_config(MetricsConfig::default());
        for record in records {
            delta.process_record(record);
        }
        delta
    };
    let absorb_delta = |presentation: &mut ShardedPresentation, delta: MetricsAccumulator| {
        presentation.absorb(
            0,
            ShardFacts::default(),
            ShardPresentationUpdate {
                metrics_delta: delta,
                ordinals: None,
                thread_id: None,
            },
            0,
        );
    };

    let (events, _join) = crate::kernel::event_writer::spawn(
        std::io::sink(),
        SimClock::new(),
        crate::kernel::event_writer::EVENT_WRITE_DEADLINE,
    );
    let mut presentation =
        ShardedPresentation::new(1, events, Arc::new(Sequencer::new()), "bm".to_owned(), None);

    // The serial reference: one cumulative fold merging every heartbeat
    // delta in arrival order.
    let batches: Vec<Vec<RecordIngest>> = (0..17).map(make_batch).collect();
    let mut serial = make_delta(&batches[0]);
    for batch in &batches[1..] {
        serial.merge(&make_delta(batch)).unwrap();
    }

    // The off-thread path: the pre-tick batch is adopted, the snapshot
    // moves out, and all 16 mid-compute deltas fold into the single
    // pending aggregate in arrival order before the restore merges once.
    absorb_delta(&mut presentation, make_delta(&batches[0]));
    let snapshot = presentation
        .take_metrics_snapshot()
        .expect("the reported shard's fold snapshots");
    for batch in &batches[1..] {
        absorb_delta(&mut presentation, make_delta(batch));
    }
    assert!(presentation.accumulator.is_none());
    assert!(presentation.pending_metrics_delta.is_some());
    presentation.restore_metrics_snapshot(snapshot);
    let restored = presentation
        .take_metrics_snapshot()
        .expect("the restored fold snapshots again");

    let restored_summary = restored.summarize();
    let serial_summary = serial.summarize();
    assert_eq!(restored_summary, serial_summary);
    assert_eq!(
        live_metrics_from_summary(&restored_summary),
        live_metrics_from_summary(&serial_summary)
    );
    assert_eq!(
        snapshot_metrics(&live_metrics_from_summary(&restored_summary)),
        snapshot_metrics(&live_metrics_from_summary(&serial_summary))
    );
}
