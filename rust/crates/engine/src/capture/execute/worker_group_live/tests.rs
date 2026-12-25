// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tests for the parent module.

use std::path::{Path, PathBuf};
use std::rc::Rc;

use aiperf_core::clock::SimClock;
use aiperf_core::model::metrics::Phase;
use aiperf_core::protocol::protocol_dto::ArtifactSpec;
use {
    aiperf_workloads::timing::PhaseConfig, aiperf_workloads::timing::PhaseLifecycle,
    aiperf_workloads::timing::PhaseObserver, aiperf_workloads::timing::PhaseProgress,
    aiperf_workloads::timing::StopConfig,
};

use super::*;
use {
    crate::capture::execute::live_fanout::LiveFanout,
    crate::capture::execute::live_fanout::RecordView,
};

#[derive(Debug, Default)]
struct RecordingSink {
    offers: Mutex<Vec<DistributedWorkerGroupLiveObservation>>,
    finishes: Mutex<Vec<DistributedWorkerGroupLiveObservation>>,
    delivery_finishes: Mutex<usize>,
}

impl DistributedWorkerGroupLiveSink for RecordingSink {
    fn offer(
        &self,
        observed_at_ns: i64,
        phases: Vec<DistributedWorkerGroupPhaseState>,
        records_folded: u64,
        heartbeat: &mut dyn FnMut() -> MetricsHeartbeat,
    ) {
        self.offers
            .lock()
            .push(DistributedWorkerGroupLiveObservation {
                observed_at_ns,
                phases,
                heartbeat: heartbeat(),
                records_folded,
            });
    }

    fn finish(&self, observation: DistributedWorkerGroupLiveObservation) {
        self.finishes.lock().push(observation);
    }

    fn finish_delivery(&self) {
        *self.delivery_finishes.lock() += 1;
    }

    fn offer_memory_inventory(
        &self,
        _census: aiperf_core::protocol::runner_v2::event::MemoryInventoryV2,
    ) {
    }
}

#[test]
fn delivery_lifetime_outlives_the_final_measurement_observation() {
    let sink = Arc::new(RecordingSink::default());
    {
        let _delivery = WorkerGroupLiveDeliveryGuard::new(Some(sink.clone()));
        let observer = WorkerGroupLiveObserver::new(
            sink.clone(),
            LiveTimeline::default(),
            aiperf_core::model::metrics::capabilities::Capabilities::all(),
        );
        observer.finish(0);
        assert_eq!(sink.finishes.lock().len(), 1);
        assert_eq!(
            *sink.delivery_finishes.lock(),
            0,
            "phase finish must not close liveness before upload"
        );
        drop(observer);
        assert_eq!(
            *sink.delivery_finishes.lock(),
            0,
            "dropping an inner phase observer cannot close run delivery"
        );
    }
    assert_eq!(*sink.delivery_finishes.lock(), 1);
}

#[test]
fn delivery_lifetime_closes_on_execution_error_without_synthesizing_a_measurement() {
    let sink = Arc::new(RecordingSink::default());
    let execute = || -> anyhow::Result<()> {
        let _delivery = WorkerGroupLiveDeliveryGuard::new(Some(sink.clone()));
        anyhow::bail!("scripted artifact upload failure")
    };
    assert!(execute().is_err());
    assert_eq!(*sink.delivery_finishes.lock(), 1);
    assert!(sink.finishes.lock().is_empty());
}

#[test]
fn processor_partitions_replace_cumulatively_under_one_phase_authority() {
    let sink = Arc::new(RecordingSink::default());
    let observer = WorkerGroupLiveObserver::new(
        sink.clone(),
        LiveTimeline::default(),
        aiperf_core::model::metrics::capabilities::Capabilities::all(),
    );
    let clock = Rc::new(SimClock::new());
    let stats = with_phase_counters(
        started_phase_stats(
            clock.clone(),
            "profiling",
            aiperf_workloads::timing::PhaseKind::Profiling,
        ),
        9,
        4,
        0,
        5,
    );
    observer.observe_phase(&stats, 0, 0, Some(12));
    let residual = crate::capture::execute::live_presentation::successful_test_ingest(0, 5_000_000);
    observer.observe_record(&residual, Some(0), 0, 0);
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    for worker in 0..3 {
        let handle = super::super::sharded_live::ShardLiveHandle::new(
            worker,
            clock.clone(),
            std::time::Duration::from_secs(2),
            0,
            tx.clone(),
            aiperf_core::model::metrics::capabilities::Capabilities::all(),
            None,
        );
        for index in 0..=worker {
            let record = crate::capture::execute::live_presentation::successful_test_ingest(
                index as i64,
                index as i64 + 5_000_000,
            );
            handle.observe_record(&record, Some(0));
        }
        handle.flush();
        let update = rx.try_recv().unwrap();
        observer.absorb_processor(&update, 1, 1);
        observer.absorb_processor(&update, 2, 2);
        // Drop sends the same cumulative state again, not another delta.
        drop(handle);
        observer.absorb_processor(&rx.try_recv().unwrap(), 3, 3);
    }
    observer.observe_record(&residual, Some(0), 3, 3);
    observer.finish(4);
    let finishes = sink.finishes.lock();
    let final_state = finishes.last().unwrap();
    assert_eq!(final_state.heartbeat.counters.issued, 9);
    assert_eq!(final_state.heartbeat.counters.completed, 8);
    assert_eq!(final_state.heartbeat.counters.errored, 0);
    assert_eq!(final_state.heartbeat.saturation.in_flight, 5);
    assert_eq!(final_state.heartbeat.saturation.concurrency_limit, 12);
    assert_eq!(final_state.heartbeat.latency_ms.count(), 8);
    let progress = final_state.phases[0].progress.as_ref().unwrap();
    assert_eq!(progress.success_records, 8);
    assert_eq!(progress.requests_sent, 9);
}

/// The completion-stall progress key is the cumulative folded PROFILING record
/// count. Warmup records arrive before credits complete and must not mask a
/// profiling stall, so they are excluded.
#[test]
fn records_folded_counts_only_profiling_phase_records() {
    let sink = Arc::new(RecordingSink::default());
    let observer = WorkerGroupLiveObserver::new(
        sink.clone(),
        LiveTimeline::default(),
        aiperf_core::model::metrics::capabilities::Capabilities::all(),
    );
    let clock = Rc::new(SimClock::new());
    let mut warmup = with_phase_counters(
        started_phase_stats(
            clock.clone(),
            "warmup",
            aiperf_workloads::timing::PhaseKind::Warmup,
        ),
        2,
        2,
        0,
        0,
    );
    warmup.phase_index = 0;
    let mut profiling = with_phase_counters(
        started_phase_stats(
            clock.clone(),
            "profiling",
            aiperf_workloads::timing::PhaseKind::Profiling,
        ),
        4,
        3,
        1,
        0,
    );
    profiling.phase_index = 1;
    observer.observe_phase(&warmup, 0, 0, None);
    observer.observe_phase(&profiling, 0, 0, None);

    let record = crate::capture::execute::live_presentation::successful_test_ingest(0, 5_000_000);
    observer.observe_record(&record, Some(0), 0, 0);
    observer.observe_record(&record, Some(1), 0, 0);
    observer.observe_record(&record, Some(1), 0, 0);

    let offers = sink.offers.lock();
    assert_eq!(
        offers.last().expect("an offer was produced").records_folded,
        2,
        "only profiling-phase records advance the completion-stall key"
    );
}

#[test]
fn observer_returns_the_same_sink_instance_it_was_built_with() {
    let sink: Arc<dyn DistributedWorkerGroupLiveSink> = Arc::new(RecordingSink::default());
    let observer = WorkerGroupLiveObserver::new(
        sink.clone(),
        super::super::live_presentation::LiveTimeline::new(None),
        aiperf_core::model::metrics::capabilities::Capabilities::default(),
    );
    assert!(
        Arc::ptr_eq(&observer.sink(), &sink),
        "the observer must hand back the identical session Arc"
    );
}

#[derive(Debug)]
struct RecordingHooks {
    sink: Arc<RecordingSink>,
}

#[async_trait::async_trait(?Send)]
impl crate::kernel::distributed_hooks::DistributedExecutionHooks for RecordingHooks {
    async fn ship_artifacts_if_enabled(
        &self,
        _worker_group_dir: &Path,
        _artifacts: &ArtifactSpec,
        _additional_relatives: &[PathBuf],
    ) -> anyhow::Result<()> {
        Ok(())
    }

    fn records_shipper_from_env(
        &self,
    ) -> anyhow::Result<Option<Box<dyn crate::kernel::distributed_hooks::DistributedRecordsShipper>>>
    {
        Ok(None)
    }

    fn worker_group_live_sink_from_env(
        &self,
        _benchmark_id: &str,
    ) -> anyhow::Result<
        Option<Arc<dyn crate::kernel::distributed_hooks::DistributedWorkerGroupLiveSink>>,
    > {
        Ok(Some(self.sink.clone()))
    }

    fn controller_resolved_tokenizer_repository(&self, _name: &str) -> Option<String> {
        None
    }

    async fn await_controller_phase_advance(&self, _phase: &str) -> anyhow::Result<()> {
        Ok(())
    }

    async fn send_controller_phase_signal(
        &self,
        _phase: &str,
        _signal: crate::kernel::distributed_hooks::WorkerGroupPhaseSignal,
    ) -> anyhow::Result<()> {
        Ok(())
    }

    #[cfg(feature = "distributed")]
    async fn connect_credit_work_source(
        &self,
        _worker_slots: u32,
    ) -> anyhow::Result<Option<Rc<dyn aiperf_workloads::scheduling::credit_work::CreditWorkSource>>>
    {
        Ok(None)
    }
}

#[test]
fn distributed_heartbeat_excludes_empty_prewarm_and_nonstreaming_token_timings() {
    let sink = Arc::new(RecordingSink::default());
    let observer = WorkerGroupLiveObserver::new(
        sink.clone(),
        LiveTimeline::default(),
        aiperf_core::model::metrics::capabilities::Capabilities::all()
            .difference(aiperf_core::model::metrics::capabilities::Capabilities::STREAMING),
    );
    let mut record =
        aiperf_core::model::metrics::RecordIngest::minimal(0, 100_000_000, Phase::Profiling);
    record.first_token_ns = Some(record.end_ns);
    record.tokens.output = Some(10);
    observer.observe_record(&record, Some(0), 100_000_000, 100_000_000);
    let mut empty = record.clone();
    empty.first_token_ns = None;
    empty.last_content_ns = None;
    observer.observe_record(&empty, Some(0), 110_000_000, 110_000_000);
    record.is_prewarm = true;
    observer.observe_record(&record, Some(0), 120_000_000, 120_000_000);
    let stats = with_phase_counters(
        started_phase_stats(
            Rc::new(SimClock::new()),
            "profiling",
            aiperf_workloads::timing::PhaseKind::Profiling,
        ),
        2,
        2,
        0,
        0,
    );
    observer.observe_phase(&stats, 130_000_000, 130_000_000, None);
    let mirror = Arc::new(PhaseLiveCounters::default());
    let progress = aiperf_workloads::timing::PhaseProgress::with_live_mirror(
        aiperf_workloads::timing::StopConfig::default(),
        Some(mirror.clone()),
    );
    for _ in 0..2 {
        progress
            .record_sent(aiperf_workloads::timing::PhaseSend::single_turn_session())
            .unwrap();
        progress.record_returned(aiperf_workloads::timing::PhaseReturn {
            completes_session: true,
            cancelled: false,
            errored: false,
            releases_prefill: false,
        });
    }
    observer.attach_live_counters(stats.phase_index, mirror);
    observer.observe_phase(&stats, 140_000_000, 140_000_000, None);
    observer.finish(150_000_000);
    let periodic = sink.offers.lock().last().cloned().unwrap();
    let terminal = sink.finishes.lock().last().cloned().unwrap();
    assert_eq!(periodic.heartbeat.counters, terminal.heartbeat.counters);
    let heartbeat = &terminal.heartbeat;
    assert_eq!(heartbeat.latency_ms.count(), 1);
    assert_eq!(heartbeat.ttft_ms.count(), 0);
    assert_eq!(heartbeat.itl_ms.count(), 0);
    assert_eq!(heartbeat.counters.completed, 1);
    assert_eq!(heartbeat.counters.errored, 1);
    assert_eq!(heartbeat.counters.issued, 2);
}

#[test]
fn fanout_preserves_content_latency_and_bundled_itl_in_terminal_heartbeat() {
    let sink = Arc::new(RecordingSink::default());
    let observer = WorkerGroupLiveObserver::new(
        sink.clone(),
        LiveTimeline::default(),
        aiperf_core::model::metrics::capabilities::Capabilities::all(),
    );
    let clock = Rc::new(SimClock::new());
    let fanout = LiveFanout::new(
        None,
        None,
        None,
        None,
        None,
        Some(observer.clone()),
        clock,
        0,
    );
    let mut record =
        aiperf_core::model::metrics::RecordIngest::minimal(0, 140_000_000, Phase::Profiling);
    record.set_token_arrivals(&[20_000_000, 100_000_000]);
    record.last_content_ns = Some(100_000_000);
    record.tokens.output = Some(10);
    record.usage.completion_tokens = Some(99);
    record.tokens.first_content_chunk_tokens = Some(4);
    fanout
        .on_record(&RecordView {
            execution_phase_index: Some(0),
            ingest: &record,
            output: None,
            raw: None,
            dispatch_ordinal: None,
            uuid: uuid::Uuid::nil(),
            x_correlation_id: "heartbeat-formulas",
        })
        .unwrap();
    observer.finish(140_000_000);
    let terminal = sink.finishes.lock().last().cloned().unwrap();
    let line = heartbeat_lane::heartbeat_event_line(&terminal.heartbeat).unwrap();
    let raw: serde_json::Value = serde_json::from_slice(&line).unwrap();
    assert_eq!(raw["latency_ms"]["count"], 1);
    assert_eq!(raw["latency_ms"]["min"], 100.0);
    assert_eq!(raw["ttft_ms"]["min"], 20.0);
    let itl = raw["itl_ms"]["min"].as_f64().unwrap();
    assert!((itl - 80.0 / 6.0).abs() < 1e-12);
}

#[test]
fn late_records_refresh_final_sink_progress_without_changing_lifecycle() {
    use aiperf_workloads::timing::PhaseCompletionReason;
    for kind in [
        aiperf_workloads::timing::PhaseKind::Warmup,
        aiperf_workloads::timing::PhaseKind::Profiling,
    ] {
        let sink = Arc::new(RecordingSink::default());
        let observer = WorkerGroupLiveObserver::new(
            sink.clone(),
            LiveTimeline::default(),
            aiperf_core::model::metrics::capabilities::Capabilities::all(),
        );
        let clock = Rc::new(SimClock::new());
        clock.advance_to(1000);
        let config = PhaseConfig::new("first", kind, StopConfig::default()).with_phase_index(0);
        let mut lifecycle = PhaseLifecycle::new(clock.clone(), &config);
        lifecycle.start().unwrap();
        clock.advance_to(1100);
        lifecycle.mark_sending_complete(false).unwrap();
        lifecycle
            .mark_complete(PhaseCompletionReason::Completed)
            .unwrap();
        let mut stats = PhaseStats::snapshot(
            &config,
            &lifecycle,
            &aiperf_workloads::timing::PhaseProgress::new(config.stop),
        );
        stats.final_requests_completed = Some(3);
        observer.observe_phase(&stats, 100, 1100, None);
        let initial = sink.offers.lock().last().unwrap().phases[0].clone();
        let next = PhaseConfig::new(
            "second",
            aiperf_workloads::timing::PhaseKind::Profiling,
            StopConfig::default(),
        )
        .with_phase_index(1);
        let mut lifecycle = PhaseLifecycle::new(clock.clone(), &next);
        lifecycle.start().unwrap();
        observer.observe_phase(
            &PhaseStats::snapshot(
                &next,
                &lifecycle,
                &aiperf_workloads::timing::PhaseProgress::new(next.stop),
            ),
            100,
            1100,
            None,
        );
        let mut ingest = aiperf_core::model::metrics::RecordIngest::minimal(
            0,
            100,
            if kind == aiperf_workloads::timing::PhaseKind::Warmup {
                Phase::Warmup
            } else {
                Phase::Profiling
            },
        );
        ingest.first_token_ns = Some(10);
        ingest.phase_index = if kind == aiperf_workloads::timing::PhaseKind::Warmup {
            None
        } else {
            Some(7)
        };
        observer.observe_record(&ingest, Some(0), 200, 1200);
        ingest.errored = true;
        observer.observe_record(&ingest, Some(0), 210, 1210);
        ingest.errored = false;
        ingest.canceled = true;
        observer.observe_record(&ingest, Some(0), 220, 1220);
        observer.finish(230);
        let offered = sink.offers.lock().last().cloned().unwrap();
        let terminal = sink.finishes.lock().last().cloned().unwrap();
        for observation in [&offered, &terminal] {
            let phase = observation
                .phases
                .iter()
                .find(|phase| phase.phase_index == 0)
                .unwrap();
            let progress = phase.progress.as_ref().unwrap();
            assert_eq!((progress.success_records, progress.error_records), (1, 2));
            assert_eq!(phase.state, initial.state);
            assert_eq!(phase.revision, initial.revision);
            assert_eq!(phase.completion_reason, initial.completion_reason);
            assert_eq!(
                progress.start_ns,
                initial.progress.as_ref().unwrap().start_ns
            );
            assert_eq!(
                progress.requests_end_ns,
                initial.progress.as_ref().unwrap().requests_end_ns
            );
            assert!(progress.records_per_second.is_some());
            assert_eq!(
                observation
                    .phases
                    .iter()
                    .find(|phase| phase.phase_index == 1)
                    .unwrap()
                    .progress
                    .as_ref()
                    .unwrap()
                    .success_records,
                0
            );
        }
    }
}

#[test]
fn record_phase_provenance_never_uses_authored_or_current_identity() {
    let observer = WorkerGroupLiveObserver::new(
        Arc::new(RecordingSink::default()),
        LiveTimeline::default(),
        aiperf_core::model::metrics::capabilities::Capabilities::all(),
    );
    observer.state.lock().current_phase = Some(2);
    let mut ingest = aiperf_core::model::metrics::RecordIngest::minimal(0, 10, Phase::Profiling);
    ingest.first_token_ns = Some(5);
    ingest.phase_index = Some(0);
    observer.observe_record(&ingest, Some(1), 10, 10);
    observer.observe_record(&ingest, None, 11, 11);
    let state = observer.state.lock();
    assert_eq!(
        state.phase_records.get(&1).map(|counts| counts.success),
        Some(1)
    );
    assert!(!state.phase_records.contains_key(&0));
    assert!(!state.phase_records.contains_key(&2));
    assert_eq!(ingest.phase_index, Some(0));
}

#[test]
fn reduction_emits_completed_records_phase_transitions_and_terminal_flush() {
    let sink = Arc::new(RecordingSink::default());
    let observer = WorkerGroupLiveObserver {
        sink: sink.clone(),
        timeline: LiveTimeline::default(),
        run_capabilities: aiperf_core::model::metrics::capabilities::Capabilities::all(),
        state: Mutex::new(WorkerGroupLiveState::default()),
    };
    let mut record = aiperf_core::model::metrics::RecordIngest::minimal(0, 10, Phase::Profiling);
    record.first_token_ns = Some(5);
    observer.observe_record(&record, Some(0), 5, 5);

    let clock = Rc::new(SimClock::new());
    let config = PhaseConfig::new(
        "profiling",
        aiperf_workloads::timing::PhaseKind::Profiling,
        StopConfig::default(),
    );
    let mut lifecycle = PhaseLifecycle::new(clock, &config);
    lifecycle.start().unwrap();
    let mut started = PhaseStats::snapshot(&config, &lifecycle, &PhaseProgress::new(config.stop));
    started.requests_sent = 3;
    started.benchmark_requests_sent = Some(3);
    started.requests_completed = 1;
    started.requests_cancelled = 1;
    started.request_errors = 1;
    started.in_flight_requests = 1;
    observer.observe_phase(&started, 10, 10, Some(4));

    lifecycle.mark_sending_complete(false).unwrap();
    lifecycle
        .mark_complete(PhaseCompletionReason::Completed)
        .unwrap();
    let mut complete = PhaseStats::snapshot(&config, &lifecycle, &PhaseProgress::new(config.stop));
    complete.final_requests_sent = Some(3);
    complete.benchmark_requests_sent = Some(3);
    complete.final_requests_completed = Some(1);
    complete.final_requests_cancelled = Some(1);
    complete.final_request_errors = Some(1);
    observer.observe_phase(&complete, 20, 20, None);
    observer.finish(30);

    let offers = sink.offers.lock();
    assert_eq!(offers.len(), 3);
    let terminal = offers.last().unwrap();
    assert_eq!(terminal.heartbeat.counters.issued, 3);
    assert_eq!(terminal.heartbeat.counters.completed, 1);
    assert_eq!(terminal.heartbeat.counters.errored, 0);
    assert_eq!(terminal.heartbeat.saturation.concurrency_limit, 4);
    assert_eq!(terminal.heartbeat.ttft_ms.count(), 1);
    assert_eq!(terminal.phases.len(), 1);
    assert_eq!(terminal.phases[0].state, PhaseLifecycleStateV2::Complete);
    // Per-phase progress rides the phase state (frozen final counters).
    let progress = terminal.phases[0]
        .progress
        .as_ref()
        .expect("phase progress");
    assert_eq!(progress.requests_sent, 3);
    assert_eq!(progress.requests_completed, 1);
    assert_eq!(progress.requests_cancelled, 1);
    assert_eq!(progress.request_errors, 1);
    assert_eq!(
        terminal.phases[0].completion_reason,
        Some(PhaseCompletionReasonV2::Completed)
    );
    assert!(terminal.phases[0].revision > 0);

    let finishes = sink.finishes.lock();
    assert_eq!(finishes.len(), 1);
    assert_eq!(finishes[0].observed_at_ns, 30);
}

/// Between progress snapshots (every 2 s) the heartbeat still sees the
/// requests outstanding: it reads the phase's live mirror, so a busy group
/// never reads as idle, and errored returns count once.
#[test]
fn a_busy_group_reads_its_in_flight_requests_between_progress_snapshots() {
    let sink = Arc::new(RecordingSink::default());
    let observer = WorkerGroupLiveObserver {
        sink: sink.clone(),
        timeline: LiveTimeline::default(),
        run_capabilities: aiperf_core::model::metrics::capabilities::Capabilities::all(),
        state: Mutex::new(WorkerGroupLiveState::default()),
    };
    let clock: Rc<dyn aiperf_core::clock::Clock> = Rc::new(SimClock::new());
    let live = Arc::new(PhaseLiveCounters::default());
    let progress = aiperf_workloads::timing::PhaseProgress::with_live_mirror(
        aiperf_workloads::timing::StopConfig::default(),
        Some(live.clone()),
    );
    let send = |n: usize| {
        for _ in 0..n {
            progress
                .record_sent(aiperf_workloads::timing::PhaseSend::single_turn_session())
                .unwrap();
        }
    };
    let send_back = |n: usize, errored: bool| {
        for _ in 0..n {
            progress.record_returned(aiperf_workloads::timing::PhaseReturn {
                completes_session: true,
                cancelled: false,
                errored,
                releases_prefill: false,
            });
        }
    };
    send(20);
    let stats = with_phase_counters(
        started_phase_stats(
            clock,
            "profiling",
            aiperf_workloads::timing::PhaseKind::Profiling,
        ),
        20,
        0,
        0,
        20,
    );
    observer.attach_live_counters(stats.phase_index, live);
    observer.observe_phase(&stats, 10, 10, Some(20));
    // 40 more issued, 40 succeeded and 4 errored, with no new snapshot.
    send(40);
    send_back(40, false);
    send_back(4, true);
    for i in 0..44_i64 {
        let mut record = aiperf_core::model::metrics::RecordIngest::minimal(0, 1, Phase::Profiling);
        record.first_token_ns = Some(0);
        record.errored = i >= 40;
        observer.observe_record(&record, Some(0), 11 + i, 11 + i);
    }
    let last = sink.offers.lock().last().cloned().unwrap();
    let counters = last.heartbeat.counters;
    assert_eq!(
        (counters.issued, counters.completed, counters.errored),
        (60, 40, 4)
    );
    assert_eq!(last.heartbeat.saturation.in_flight, 16);
}

/// A sink that mimics the distributed adapter's cadence gate: the
/// observation is materialized only when the offer is due, exactly as
/// `WorkerGroupLiveSnapshotSession::offer` does.
#[derive(Debug)]
struct CadenceSink {
    interval_ns: i64,
    last_published_ns: Mutex<Option<i64>>,
    builds: Mutex<usize>,
    published: Mutex<Vec<DistributedWorkerGroupLiveObservation>>,
}

impl CadenceSink {
    fn new(interval_ns: i64) -> Self {
        Self {
            interval_ns,
            last_published_ns: Mutex::new(None),
            builds: Mutex::new(0),
            published: Mutex::new(Vec::new()),
        }
    }
}

impl DistributedWorkerGroupLiveSink for CadenceSink {
    fn offer(
        &self,
        observed_at_ns: i64,
        phases: Vec<DistributedWorkerGroupPhaseState>,
        records_folded: u64,
        heartbeat: &mut dyn FnMut() -> MetricsHeartbeat,
    ) {
        let mut last = self.last_published_ns.lock();
        if last.is_some_and(|last| observed_at_ns.saturating_sub(last) < self.interval_ns) {
            return;
        }
        *last = Some(observed_at_ns);
        *self.builds.lock() += 1;
        self.published
            .lock()
            .push(DistributedWorkerGroupLiveObservation {
                observed_at_ns,
                phases,
                heartbeat: heartbeat(),
                records_folded,
            });
    }

    fn finish(&self, observation: DistributedWorkerGroupLiveObservation) {
        self.published.lock().push(observation);
    }

    fn offer_memory_inventory(
        &self,
        _census: aiperf_core::protocol::runner_v2::event::MemoryInventoryV2,
    ) {
    }
}

/// Deferring the observation build must not move the cadence and must not
/// lose a folded record: the offers the adapter drops still fold their
/// counters, and the next published heartbeat carries every one of them.
#[test]
fn cadence_gated_offers_publish_at_the_same_times_and_lose_no_folded_record() {
    const INTERVAL_NS: i64 = 10_000_000;
    let sink = Arc::new(CadenceSink::new(INTERVAL_NS));
    let observer = WorkerGroupLiveObserver::new(
        sink.clone(),
        LiveTimeline::default(),
        aiperf_core::model::metrics::capabilities::Capabilities::all(),
    );
    // 100 completed records, one per millisecond, each carrying one latency
    // fact, so a lost fold would show in the published digest count.
    for step in 0..100_i64 {
        let observed_at_ns = step * 1_000_000;
        let mut record =
            aiperf_core::model::metrics::RecordIngest::minimal(0, 100_000_000, Phase::Profiling);
        record.first_token_ns = Some(record.end_ns);
        record.tokens.output = Some(10);
        observer.observe_record(&record, Some(0), observed_at_ns, observed_at_ns);
    }
    observer.finish(200_000_000);

    let published = sink.published.lock();
    let terminal = published.last().expect("terminal observation");
    let times: Vec<i64> = published[..published.len() - 1]
        .iter()
        .map(|observation| observation.observed_at_ns)
        .collect();
    // The cadence rule is unchanged: the first offer publishes, then each
    // offer at least one interval after the last published one.
    assert_eq!(
        times,
        (0..10).map(|step| step * INTERVAL_NS).collect::<Vec<_>>()
    );
    // Every materialized observation was published: no build is wasted.
    assert_eq!(*sink.builds.lock(), times.len());
    // The deferred build lost no fold — the last periodic heartbeat and the
    // terminal one both see every record folded so far.
    assert_eq!(
        published[published.len() - 2].heartbeat.latency_ms.count(),
        91
    );
    assert_eq!(terminal.heartbeat.latency_ms.count(), 100);
}

#[test]
fn phase_counters_preserve_admissions_and_accumulate_across_phases() {
    let sink = Arc::new(RecordingSink::default());
    let observer = WorkerGroupLiveObserver {
        sink: sink.clone(),
        timeline: LiveTimeline::default(),
        run_capabilities: aiperf_core::model::metrics::capabilities::Capabilities::all(),
        state: Mutex::new(WorkerGroupLiveState::default()),
    };
    let clock: Rc<dyn aiperf_core::clock::Clock> = Rc::new(SimClock::new());

    let warmup = with_phase_counters(
        started_phase_stats(
            clock.clone(),
            "warmup",
            aiperf_workloads::timing::PhaseKind::Warmup,
        ),
        10,
        5,
        0,
        5,
    );
    observer.observe_phase(&warmup, 10, 10, Some(10));

    let record = aiperf_core::model::metrics::RecordIngest::minimal(0, 1, Phase::Warmup);
    observer.observe_record(&record, Some(0), 11, 11);

    let after_record = sink.offers.lock().last().cloned().unwrap();
    assert_eq!(after_record.heartbeat.counters.issued, 10);
    assert_eq!(after_record.heartbeat.counters.completed, 0);
    assert_eq!(after_record.heartbeat.saturation.in_flight, 5);

    let profiling = with_phase_counters(
        started_phase_stats(
            clock,
            "profiling",
            aiperf_workloads::timing::PhaseKind::Profiling,
        ),
        2,
        0,
        0,
        2,
    );
    observer.observe_phase(&profiling, 12, 12, Some(2));

    let after_profiling = sink.offers.lock().last().cloned().unwrap();
    assert_eq!(after_profiling.heartbeat.counters.issued, 12);
    assert_eq!(after_profiling.heartbeat.counters.completed, 0);
    assert_eq!(after_profiling.heartbeat.saturation.in_flight, 2);
}

#[test]
fn fanout_uses_worker_group_registry_sink_for_record_phase_and_finish() {
    let _guard = WORKER_GROUP_ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let previous_id = std::env::var_os(aiperf_core::model::distributed::WORKER_GROUP_ID_ENV);
    let previous_count = std::env::var_os(aiperf_core::model::distributed::WORKER_GROUP_COUNT_ENV);
    // SAFETY: WORKER_GROUP_ENV_LOCK excludes concurrent test mutation of this pair.
    unsafe {
        std::env::set_var(aiperf_core::model::distributed::WORKER_GROUP_ID_ENV, "0");
        std::env::set_var(aiperf_core::model::distributed::WORKER_GROUP_COUNT_ENV, "1");
    }

    let sink = Arc::new(RecordingSink::default());
    let hooks: Arc<dyn crate::kernel::distributed_hooks::DistributedExecutionHooks> =
        Arc::new(RecordingHooks { sink: sink.clone() });
    let observer = WorkerGroupLiveObserver::from_env(
        Some(hooks.as_ref()),
        "worker-group-live",
        LiveTimeline::default(),
        aiperf_core::model::metrics::capabilities::Capabilities::all(),
    )
    .unwrap()
    .expect("worker-group environment enables live sink");
    let clock = Rc::new(SimClock::new());
    let fanout = LiveFanout::new(
        None,
        None,
        None,
        None,
        None,
        Some(observer.clone()),
        clock.clone(),
        0,
    );
    let ingest = aiperf_core::model::metrics::RecordIngest::minimal(0, 10, Phase::Profiling);
    let view = RecordView {
        execution_phase_index: Some(0),
        ingest: &ingest,
        output: None,
        raw: None,
        dispatch_ordinal: None,
        uuid: uuid::Uuid::nil(),
        x_correlation_id: "worker-group-live",
    };
    fanout.on_record(&view).unwrap();

    let config = PhaseConfig::new(
        "profiling",
        aiperf_workloads::timing::PhaseKind::Profiling,
        StopConfig::default(),
    );
    let mut lifecycle = PhaseLifecycle::new(clock, &config);
    lifecycle.start().unwrap();
    let stats = PhaseStats::snapshot(&config, &lifecycle, &PhaseProgress::new(config.stop));
    fanout.on_phase_start(&config, stats);
    observer.finish(10);

    // SAFETY: restore both variables before releasing WORKER_GROUP_ENV_LOCK.
    unsafe {
        match previous_id {
            Some(value) => {
                std::env::set_var(aiperf_core::model::distributed::WORKER_GROUP_ID_ENV, value)
            }
            None => std::env::remove_var(aiperf_core::model::distributed::WORKER_GROUP_ID_ENV),
        }
        match previous_count {
            Some(value) => std::env::set_var(
                aiperf_core::model::distributed::WORKER_GROUP_COUNT_ENV,
                value,
            ),
            None => std::env::remove_var(aiperf_core::model::distributed::WORKER_GROUP_COUNT_ENV),
        }
    }
    assert_eq!(sink.offers.lock().len(), 3);
    assert_eq!(sink.finishes.lock().len(), 1);
}
