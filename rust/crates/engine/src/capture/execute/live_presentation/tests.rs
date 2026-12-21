// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tests for the parent module.

use super::*;
use {
    aiperf_workloads::timing::PhaseConfig, aiperf_workloads::timing::PhaseLifecycle,
    aiperf_workloads::timing::PhaseProgress, aiperf_workloads::timing::StopConfig,
};

const SEC: i64 = 1_000_000_000;

#[test]
fn memory_artifact_has_census_identity_without_a_transport_sequence() {
    let event: MemoryInventoryV2 = serde_json::from_str(include_str!(
        "../../../../../../contracts/runner/v2/fixtures/event_memory_inventory.json"
    ))
    .unwrap();
    let artifact: serde_json::Value =
        serde_json::from_slice(&encode_memory_inventory_artifact(&event).unwrap()).unwrap();
    assert_eq!(artifact["artifact_version"], 1);
    assert!(artifact.get("sequence").is_none());
    assert_eq!(artifact["benchmark_id"], event.benchmark_id);
    assert_eq!(artifact["revision"], event.revision);
    assert_eq!(
        artifact["point"],
        serde_json::to_value(event.point).unwrap()
    );
    assert_eq!(
        artifact["scopes"],
        serde_json::to_value(&event.scopes).unwrap()
    );
    assert_eq!(
        artifact["coverage"],
        serde_json::to_value(&event.coverage).unwrap()
    );
}

#[test]
fn bridge_offers_fitted_census_to_the_attached_session_sink() {
    #[derive(Debug, Default)]
    struct RecordingMemorySink {
        offered: std::sync::Mutex<Vec<MemoryInventoryV2>>,
    }

    impl DistributedWorkerGroupLiveSink for RecordingMemorySink {
        fn offer(
            &self,
            _observed_at_ns: i64,
            _phases: Vec<crate::kernel::distributed_hooks::DistributedWorkerGroupPhaseState>,
            _records_folded: u64,
            _heartbeat: &mut dyn FnMut() -> aiperf_core::model::distributed::heartbeat::MetricsHeartbeat,
        ) {
        }
        fn finish(
            &self,
            _observation: crate::kernel::distributed_hooks::DistributedWorkerGroupLiveObservation,
        ) {
        }
        fn offer_memory_inventory(&self, census: MemoryInventoryV2) {
            self.offered.lock().unwrap().push(census);
        }
    }

    let (events, _writer) = crate::kernel::event_writer::spawn(
        std::io::sink(),
        aiperf_core::clock::SimClock::new(),
        std::time::Duration::from_secs(5),
    );
    let recording = Arc::new(RecordingMemorySink::default());
    let sink: Arc<dyn DistributedWorkerGroupLiveSink> = recording.clone();
    let artifact_dir = tempfile::tempdir().expect("temporary artifact directory");
    let bridge = LiveMemoryInventoryBridge::new(LiveMemoryInventoryBridgeConfig {
        events,
        sequencer: Arc::new(Sequencer::new()),
        benchmark_id: "bm-test".to_owned(),
        clock: Rc::new(aiperf_core::clock::SimClock::new()),
        run_utc_anchor: UtcMonotonicAnchor::new(1_700_000_000_000_000_000, 0, 0)
            .expect("test anchor"),
        artifact_dir: artifact_dir.path().to_path_buf(),
        owned_tree: None,
        live_sink: Some(sink),
    });
    bridge.publish(
        MemoryInventoryPointV2::Admission,
        MemoryInventoryCensus {
            root: aiperf_core::host_probe::memory_footprint::MemoryTracker::default().finish(),
            workers: Vec::new(),
            coverage: aiperf_workloads::scheduling::memory_inventory::memory_inventory_coverage(
                &[],
                Vec::new(),
                Vec::new(),
            ),
        },
    );
    let offered = recording.offered.lock().unwrap();
    assert_eq!(offered.len(), 1, "the fitted census reaches the carrier");
    assert_eq!(offered[0].benchmark_id, "bm-test");
    assert!(matches!(
        offered[0].point,
        MemoryInventoryPointV2::Admission
    ));
    assert_eq!(offered[0].coverage.workers_expected, 0);
    assert!(
        offered[0].coverage.classes_absent.contains(
            &aiperf_core::protocol::runner_v2::event::MemoryInventoryClassV2::WorkerStatics
        ),
        "zero observed workers lists worker-local state absent, not zero"
    );
}

#[test]
fn bridge_appends_residency_scoping_to_a_producer_note() {
    #[derive(Debug, Default)]
    struct RecordingMemorySink {
        offered: std::sync::Mutex<Vec<MemoryInventoryV2>>,
    }

    impl DistributedWorkerGroupLiveSink for RecordingMemorySink {
        fn offer(
            &self,
            _observed_at_ns: i64,
            _phases: Vec<crate::kernel::distributed_hooks::DistributedWorkerGroupPhaseState>,
            _records_folded: u64,
            _heartbeat: &mut dyn FnMut() -> aiperf_core::model::distributed::heartbeat::MetricsHeartbeat,
        ) {
        }
        fn finish(
            &self,
            _observation: crate::kernel::distributed_hooks::DistributedWorkerGroupLiveObservation,
        ) {
        }
        fn offer_memory_inventory(&self, census: MemoryInventoryV2) {
            self.offered.lock().unwrap().push(census);
        }
    }

    let (events, _writer) = crate::kernel::event_writer::spawn(
        std::io::sink(),
        aiperf_core::clock::SimClock::new(),
        std::time::Duration::from_secs(5),
    );
    let recording = Arc::new(RecordingMemorySink::default());
    let sink: Arc<dyn DistributedWorkerGroupLiveSink> = recording.clone();
    let artifact_dir = tempfile::tempdir().expect("temporary artifact directory");
    let bridge = LiveMemoryInventoryBridge::new(LiveMemoryInventoryBridgeConfig {
        events,
        sequencer: Arc::new(Sequencer::new()),
        benchmark_id: "bm-notes".to_owned(),
        clock: Rc::new(aiperf_core::clock::SimClock::new()),
        run_utc_anchor: UtcMonotonicAnchor::new(1_700_000_000_000_000_000, 0, 0)
            .expect("test anchor"),
        artifact_dir: artifact_dir.path().to_path_buf(),
        owned_tree: None,
        live_sink: Some(sink),
    });
    let mut coverage = aiperf_workloads::scheduling::memory_inventory::memory_inventory_coverage(
        &[],
        Vec::new(),
        Vec::new(),
    );
    coverage.residency_note = Some("pipeline writers opaque to the census".to_owned());
    bridge.publish(
        MemoryInventoryPointV2::Final,
        MemoryInventoryCensus {
            root: aiperf_core::host_probe::memory_footprint::MemoryTracker::default().finish(),
            workers: Vec::new(),
            coverage,
        },
    );
    let offered = recording.offered.lock().unwrap();
    let note = offered[0]
        .coverage
        .residency_note
        .as_deref()
        .expect("combined note present");
    assert!(
        note.starts_with("pipeline writers opaque to the census;"),
        "producer note preserved first: {note}"
    );
    assert!(
        note.contains("residency"),
        "residency scoping appended, never overwritten: {note}"
    );
}

#[test]
fn write_memory_artifact_refuses_planted_paths_and_never_corrupts() {
    let directory = tempfile::tempdir().expect("temporary artifact directory");

    // A symlink planted at the target is replaced by the rename, never
    // followed: the victim keeps its bytes.
    let victim = directory.path().join("victim.json");
    std::fs::write(&victim, b"original").expect("write victim");
    #[cfg(unix)]
    {
        let target = directory.path().join("memory_inventory_admission.json");
        std::os::unix::fs::symlink(&victim, &target).expect("plant symlink");
        write_memory_artifact(&target, b"payload").expect("write over planted symlink");
        assert_eq!(std::fs::read(&victim).unwrap(), b"original");
        assert_eq!(std::fs::read(&target).unwrap(), b"payload");
        assert!(
            std::fs::symlink_metadata(&target)
                .unwrap()
                .file_type()
                .is_file(),
            "rename replaced the link rather than writing through it"
        );

        // The exclusive create refuses a planted temporary-path entry
        // instead of truncating it (witnessed at the helper level: the
        // writer's counter makes such names unique per call).
        let planted = directory.path().join("planted.fixture");
        std::fs::write(&planted, b"keep me").expect("write planted file");
        let error = create_artifact_tmp(&planted).unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::AlreadyExists);
        assert_eq!(std::fs::read(&planted).unwrap(), b"keep me");
        let planted_link = directory.path().join("planted-link.fixture");
        std::os::unix::fs::symlink(&victim, &planted_link).expect("plant tmp symlink");
        assert!(create_artifact_tmp(&planted_link).is_err());
        let planted_hard_link = directory.path().join("planted-hard-link.fixture");
        std::fs::hard_link(&victim, &planted_hard_link).expect("plant tmp hard link");
        assert!(create_artifact_tmp(&planted_hard_link).is_err());
        assert_eq!(std::fs::read(&victim).unwrap(), b"original");
    }

    // No temporary file survives a successful write.
    let leftovers = std::fs::read_dir(directory.path())
        .unwrap()
        .filter_map(|entry| entry.ok())
        .filter(|entry| entry.file_name().to_string_lossy().ends_with(".tmp"))
        .count();
    assert_eq!(leftovers, 0);
}

fn stats_with(start_ns: Option<i64>) -> PhaseProgressStatsV2 {
    PhaseProgressStatsV2 {
        start_ns,
        ..PhaseProgressStatsV2::default()
    }
}

// -- oracle progress parity

#[test]
fn requests_percent_is_none_before_start_and_100_once_complete() {
    assert_eq!(requests_progress_percent(&stats_with(None), 0), None);
    let complete = PhaseProgressStatsV2 {
        requests_end_ns: Some(5 * SEC),
        ..stats_with(Some(0))
    };
    assert_eq!(requests_progress_percent(&complete, 10 * SEC), Some(100.0));
}

#[test]
fn requests_percent_takes_the_highest_condition_capped_at_100() {
    // count 50/200 = 25%, time 30s/60s = 50%,
    // sessions 9/10 = 90% -> max 90%.
    let stats = PhaseProgressStatsV2 {
        requests_completed: 50,
        total_expected_requests: Some(200),
        expected_duration_sec: Some(60.0),
        completed_sessions: 9,
        expected_num_sessions: Some(10),
        ..stats_with(Some(0))
    };
    assert_eq!(requests_progress_percent(&stats, 30 * SEC), Some(90.0));
    // Time overrun is capped at 100.
    let overrun = PhaseProgressStatsV2 {
        expected_duration_sec: Some(10.0),
        ..stats_with(Some(0))
    };
    assert_eq!(requests_progress_percent(&overrun, 30 * SEC), Some(100.0));
    // No condition -> None.
    assert_eq!(requests_progress_percent(&stats_with(Some(0)), SEC), None);
}

#[test]
fn records_percent_prefers_final_completed_then_expected_requests() {
    let stats = PhaseProgressStatsV2 {
        success_records: 30,
        error_records: 10,
        total_expected_requests: Some(200),
        ..PhaseProgressStatsV2::default()
    };
    assert_eq!(records_progress_percent(&stats), Some(20.0));
    let finalized = PhaseProgressStatsV2 {
        final_requests_completed: Some(80),
        ..stats.clone()
    };
    assert_eq!(records_progress_percent(&finalized), Some(50.0));
    assert_eq!(
        records_progress_percent(&PhaseProgressStatsV2::default()),
        None
    );
}

#[test]
fn rate_and_eta_follow_the_progress_tracker_formula() {
    // 25% done after 10s with 50
    // finished -> 5/s and (100-25)/(25/10) = 30s remaining.
    assert_eq!(
        rate_and_eta(Some(25.0), 50, Some(0), 10 * SEC),
        (Some(5.0), Some(30.0))
    );
    // `not pct` (None or 0) or nothing finished -> both None.
    assert_eq!(rate_and_eta(None, 50, Some(0), SEC), (None, None));
    assert_eq!(rate_and_eta(Some(0.0), 50, Some(0), SEC), (None, None));
    assert_eq!(rate_and_eta(Some(10.0), 0, Some(0), SEC), (None, None));
    // Zero elapsed (the oracle's ZeroDivisionError) -> None.
    assert_eq!(rate_and_eta(Some(10.0), 5, None, SEC), (None, None));
}

#[test]
fn phase_progress_projects_timestamps_and_maps_counters() {
    let clock = std::rc::Rc::new(aiperf_core::clock::SimClock::new());
    let config = PhaseConfig::new(
        "profiling",
        PhaseKind::Profiling,
        StopConfig {
            total_expected_requests: Some(100),
            ..StopConfig::default()
        },
    );
    let mut lifecycle = PhaseLifecycle::new(clock.clone(), &config);
    lifecycle.start().unwrap();
    let mut stats = PhaseStats::snapshot(&config, &lifecycle, &PhaseProgress::new(config.stop));
    stats.requests_sent = 30;
    stats.requests_completed = 25;
    stats.request_errors = 5;
    let anchor = UtcMonotonicAnchor::new(1_700_000_000 * SEC, 0, 0).unwrap();
    let timeline = LiveTimeline::new(Some(anchor));
    let now = timeline.wall_ns(10 * SEC);
    let progress = phase_progress_stats(
        &stats,
        RecordCounters {
            success: 20,
            error: 5,
        },
        &timeline,
        now,
    );
    assert_eq!(progress.start_ns, Some(1_700_000_000 * SEC));
    assert_eq!(progress.requests_completed, 25);
    assert_eq!(progress.total_expected_requests, Some(100));
    // 25% after 10s with 25 completed -> 2.5/s, 30s ETA.
    assert_eq!(progress.requests_per_second, Some(2.5));
    assert_eq!(progress.requests_eta_sec, Some(30.0));
    // records 25/100 = 25% -> 2.5/s, 30s ETA.
    assert_eq!(progress.records_per_second, Some(2.5));
    assert_eq!(progress.records_eta_sec, Some(30.0));
    assert_eq!(progress.records_end_ns, None);
    assert!(!progress.was_cancelled);
    assert!(!progress.grace_period_timeout_triggered);

    // Each end-condition flag is copied from the phase stats on its own.
    stats.was_cancelled = true;
    stats.grace_period_timeout_triggered = true;
    let flagged = phase_progress_stats(
        &stats,
        RecordCounters {
            success: 20,
            error: 5,
        },
        &timeline,
        now,
    );
    assert!(flagged.was_cancelled);
    assert!(flagged.grace_period_timeout_triggered);
    assert!(!flagged.cancel_drain_timeout_triggered);
    assert!(!flagged.forced_completion);
}

#[test]
fn merged_progress_sums_counters_and_requires_every_end() {
    let left = PhaseProgressStatsV2 {
        start_ns: Some(10),
        sent_end_ns: Some(50),
        requests_sent: 3,
        total_expected_requests: Some(5),
        ..PhaseProgressStatsV2::default()
    };
    let right = PhaseProgressStatsV2 {
        start_ns: Some(5),
        requests_sent: 4,
        total_expected_requests: Some(5),
        ..PhaseProgressStatsV2::default()
    };
    let merged = merge_phase_progress(&[left.clone(), right]);
    assert_eq!(merged.start_ns, Some(5));
    assert_eq!(merged.sent_end_ns, None);
    assert_eq!(merged.requests_sent, 7);
    assert_eq!(merged.total_expected_requests, Some(10));
    let both = merge_phase_progress(&[
        left.clone(),
        PhaseProgressStatsV2 {
            sent_end_ns: Some(70),
            ..left
        },
    ]);
    assert_eq!(both.sent_end_ns, Some(70));
}

#[test]
fn merged_progress_keeps_each_end_condition_flag_independently() {
    let cancelled = PhaseProgressStatsV2 {
        was_cancelled: true,
        cancel_drain_timeout_triggered: true,
        ..PhaseProgressStatsV2::default()
    };
    let grace_expired = PhaseProgressStatsV2 {
        grace_period_timeout_triggered: true,
        ..PhaseProgressStatsV2::default()
    };
    let merged = merge_phase_progress(&[cancelled, grace_expired]);
    assert!(merged.was_cancelled);
    assert!(merged.grace_period_timeout_triggered);
    assert!(merged.cancel_drain_timeout_triggered);
    assert!(!merged.forced_completion);
    assert!(!merged.timeout_triggered);
}

// -- phase_state lifecycle ------------------------------------------------

#[test]
fn phase_state_tracker_emits_each_state_once_in_order() {
    let mut tracker = PhaseStateTracker::default();
    let mut sequence = 0;
    let mut next = || {
        sequence += 1;
        sequence
    };
    let started = tracker.advance(
        "bm",
        0,
        "warmup",
        PhaseKindV2::Warmup,
        PhaseLifecycleStateV2::Started,
        None,
        1,
        &mut next,
    );
    assert_eq!(
        started
            .iter()
            .map(|event| (event.state, event.revision))
            .collect::<Vec<_>>(),
        [
            (PhaseLifecycleStateV2::Created, 0),
            (PhaseLifecycleStateV2::Started, 1)
        ]
    );
    assert!(
        tracker
            .advance(
                "bm",
                0,
                "warmup",
                PhaseKindV2::Warmup,
                PhaseLifecycleStateV2::Started,
                None,
                2,
                &mut next
            )
            .is_empty()
    );
    let complete = tracker.advance(
        "bm",
        0,
        "warmup",
        PhaseKindV2::Warmup,
        PhaseLifecycleStateV2::Complete,
        Some(PhaseCompletionReasonV2::Cancelled),
        3,
        &mut next,
    );
    assert_eq!(complete.len(), 2);
    assert_eq!(complete[0].state, PhaseLifecycleStateV2::SendingComplete);
    assert_eq!(complete[0].completion_reason, None);
    assert_eq!(complete[1].revision, 3);
    assert_eq!(
        complete[1].completion_reason,
        Some(PhaseCompletionReasonV2::Cancelled)
    );
    // Sequences are strictly increasing across emissions.
    assert!(complete[0].sequence > started[1].sequence);
}

// -- oracle worker status parity -------------------------------------------

fn counters(total: u64, completed: u64, failed: u64) -> WorkerTaskCounters {
    WorkerTaskCounters {
        total,
        completed,
        failed,
    }
}

fn cpu(percent: f64) -> ProcessHealth {
    ProcessHealth {
        cpu_percent: Some(percent),
        ..ProcessHealth::default()
    }
}

#[test]
fn worker_status_follows_the_oracle_priority_and_recovery_windows() {
    let mut worker = WorkerStatusTracker::new("worker_0");
    let t0 = 100 * SEC;
    // No tasks -> IDLE.
    worker.update(counters(0, 0, 0), cpu(1.0), t0);
    assert_eq!(worker.entry().status, WorkerHealthV2::Idle);
    // In-progress work -> HEALTHY.
    worker.update(counters(10, 4, 0), cpu(10.0), t0 + SEC);
    assert_eq!(worker.entry().status, WorkerHealthV2::Healthy);
    // A new failure -> ERROR ...
    worker.update(counters(10, 4, 1), cpu(10.0), t0 + 2 * SEC);
    assert_eq!(worker.entry().status, WorkerHealthV2::Error);
    // ... held for ERROR_RECOVERY_TIME=3s ...
    worker.update(counters(10, 5, 1), cpu(10.0), t0 + 4 * SEC);
    assert_eq!(worker.entry().status, WorkerHealthV2::Error);
    // ... then high CPU > 85% -> HIGH_LOAD ...
    worker.update(counters(10, 5, 1), cpu(90.0), t0 + 6 * SEC);
    assert_eq!(worker.entry().status, WorkerHealthV2::HighLoad);
    // ... held for HIGH_LOAD_RECOVERY_TIME=5s ...
    worker.update(counters(12, 6, 1), cpu(5.0), t0 + 10 * SEC);
    assert_eq!(worker.entry().status, WorkerHealthV2::HighLoad);
    // ... then back to HEALTHY; finished work -> IDLE.
    worker.update(counters(12, 6, 1), cpu(5.0), t0 + 12 * SEC);
    assert_eq!(worker.entry().status, WorkerHealthV2::Healthy);
    worker.update(counters(12, 11, 1), cpu(5.0), t0 + 13 * SEC);
    assert_eq!(worker.entry().status, WorkerHealthV2::Idle);
    // STALE after STALE_TIME=10s without an update.
    worker.mark_stale(t0 + 23 * SEC);
    assert_eq!(worker.entry().status, WorkerHealthV2::Idle);
    worker.mark_stale(t0 + 23 * SEC + 1);
    assert_eq!(worker.entry().status, WorkerHealthV2::Stale);
}

#[test]
fn missing_cpu_sample_never_classifies_as_high_load() {
    let mut worker = WorkerStatusTracker::new("worker_0");
    worker.update(counters(4, 1, 0), ProcessHealth::default(), 50 * SEC);
    assert_eq!(worker.entry().status, WorkerHealthV2::Healthy);
    assert_eq!(worker.entry().cpu_percent, None);
}

/// `AIPERF_WORKER_HIGH_LOAD_CPU_USAGE` (oracle default 85, bounded 50..=100)
/// moves the HIGH_LOAD threshold; 90% CPU is healthy under a 95% threshold.
#[test]
fn worker_high_load_threshold_follows_the_environment() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::worker_high_load_threshold_follows_the_environment"
        ),
        &[("AIPERF_WORKER_HIGH_LOAD_CPU_USAGE", Some("95"))],
    ) {
        return;
    }
    let mut worker = WorkerStatusTracker::new("worker_0");
    worker.update(counters(10, 4, 0), cpu(90.0), 10 * SEC);
    assert_eq!(worker.entry().status, WorkerHealthV2::Healthy);
    worker.update(counters(10, 4, 0), cpu(96.0), 12 * SEC);
    assert_eq!(worker.entry().status, WorkerHealthV2::HighLoad);
}

/// `AIPERF_WORKER_HIGH_LOAD_RECOVERY_TIME` (oracle default 5s) bounds how long
/// HIGH_LOAD is held after the CPU drops.
#[test]
fn worker_high_load_recovery_follows_the_environment() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::worker_high_load_recovery_follows_the_environment"
        ),
        &[("AIPERF_WORKER_HIGH_LOAD_RECOVERY_TIME", Some("1"))],
    ) {
        return;
    }
    let mut worker = WorkerStatusTracker::new("worker_0");
    worker.update(counters(10, 4, 0), cpu(90.0), 10 * SEC);
    assert_eq!(worker.entry().status, WorkerHealthV2::HighLoad);
    worker.update(counters(10, 4, 0), cpu(5.0), 12 * SEC);
    assert_eq!(worker.entry().status, WorkerHealthV2::Healthy);
}

/// The oracle warns on every observation above the CPU threshold that the
/// results may be inaccurate; a healthy observation is silent.
#[test]
fn high_load_observation_warns_that_results_may_be_inaccurate() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::high_load_observation_warns_that_results_may_be_inaccurate"
        ),
        &[],
    ) {
        return;
    }
    let mut worker = WorkerStatusTracker::new("worker_0");
    let (_, quiet) = aiperf_test_support::tracing_capture::capture_logs(|| {
        worker.update(counters(10, 4, 0), cpu(10.0), 10 * SEC);
    });
    assert!(!quiet.contains("inaccurate"), "{quiet}");
    let (_, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
        worker.update(counters(10, 4, 0), cpu(90.0), 12 * SEC);
    });
    assert!(
        logs.contains("worker_0"),
        "the warning names the unit: {logs}"
    );
    assert!(logs.contains("inaccurate"), "{logs}");
}

#[test]
fn task_counters_map_native_returns_onto_oracle_task_stats() {
    let clock = std::rc::Rc::new(aiperf_core::clock::SimClock::new());
    let config = PhaseConfig::new("profiling", PhaseKind::Profiling, StopConfig::default());
    let lifecycle = PhaseLifecycle::new(clock, &config);
    let mut stats = PhaseStats::snapshot(&config, &lifecycle, &PhaseProgress::new(config.stop));
    stats.requests_sent = 10;
    stats.requests_completed = 6;
    stats.request_errors = 2;
    stats.requests_cancelled = 1;
    assert_eq!(WorkerTaskCounters::of_phase(&stats), counters(10, 4, 3));
}

// -- /proc parsing ---------------------------------------------------------

#[test]
fn proc_parsers_handle_spaces_in_the_command_name() {
    let stat = "1234 (my (odd) proc) S 1 2 3 4 5 6 7 8 9 10 111 22 0 0 20 0 1 0";
    assert_eq!(parse_stat_cpu_ticks(stat), Some(133));
    assert_eq!(parse_statm_rss_pages("100 25 3 1 0 9 0\n"), Some(25));
    let io = "rchar: 4096\nwchar: 8192\nsyscr: 1\n";
    assert_eq!(parse_io_field(io, "rchar"), Some(4096));
    assert_eq!(parse_io_field(io, "wchar"), Some(8192));
    assert_eq!(parse_io_field(io, "read_bytes"), None);
}

#[cfg(target_os = "linux")]
#[test]
fn sampler_reports_cpu_only_after_its_baseline() {
    let mut sampler = ProcSampler::new(ProcTarget::CurrentProcess);
    let first = sampler.sample(0);
    assert_eq!(first.cpu_percent, None);
    assert!(first.rss_bytes.is_some_and(|rss| rss > 0));
    let second = sampler.sample(SEC);
    assert!(second.cpu_percent.is_some());
    let mut thread = ProcSampler::new(ProcTarget::CurrentProcessThread(
        current_thread_id().unwrap(),
    ));
    assert_eq!(thread.sample(0).rss_bytes, None);
}

// -- live metrics -----------------------------------------------------------

#[test]
fn live_metrics_carry_full_distribution_and_scalar_avg_only() {
    let mut accumulator = aiperf_results::metrics::MetricsAccumulator::with_config(
        aiperf_core::model::metrics::MetricsConfig::default(),
    );
    for latency_ms in [10_i64, 20, 30] {
        accumulator.process_record(&successful_test_ingest(0, latency_ms * 1_000_000));
    }
    let metrics = live_metrics_from_summary(&accumulator.summarize());
    let tags: Vec<&str> = metrics.iter().map(|metric| metric.tag.as_str()).collect();
    // Every distribution carries its full display-unit statistics.
    let distribution = metrics
        .iter()
        .find(|metric| metric.count == Some(3))
        .unwrap_or_else(|| panic!("a 3-sample distribution among {tags:?}"));
    let (min, avg, max) = (
        distribution.min.unwrap(),
        distribution.avg.unwrap(),
        distribution.max.unwrap(),
    );
    assert!(min <= avg && avg <= max, "{distribution:?}");
    assert!(distribution.p50.is_some() && distribution.p90.is_some());
    assert!(distribution.p99.is_some() && distribution.std.is_some());
    // Scalars carry only `avg`.
    let count = metrics
        .iter()
        .find(|metric| metric.tag == "request_count")
        .unwrap_or_else(|| panic!("request_count among {tags:?}"));
    assert_eq!(count.avg, Some(3.0));
    assert_eq!((count.min, count.p99, count.count), (None, None, None));
    // Sorted by catalog display order (unordered tags last).
    let orders: Vec<u32> = metrics
        .iter()
        .map(|metric| {
            MetricTagId::resolve(&metric.tag)
                .and_then(|tag| spec_for(tag).display_order())
                .unwrap_or(u32::MAX)
        })
        .collect();
    assert!(orders.windows(2).all(|pair| pair[0] <= pair[1]), "{tags:?}");
    let snapshot = snapshot_metrics(&metrics);
    assert_eq!(snapshot["request_count"], Some(3.0));
    assert_eq!(snapshot[&distribution.tag], distribution.avg);
}
