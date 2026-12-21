// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Actual blocking summary and event-writer lifecycle proofs.

use aiperf_engine::capture::execute::capture_service::processors::ScheduledShardOutcome;
use aiperf_engine::capture::execute::sharded_live as summary_owner;
use aiperf_engine::capture::live_summary_inputs;
use std::sync::{Arc, Mutex};
use summary_owner::{ShardLiveUpdate, ShardPhaseStates, ShardedLiveInputs};
use {
    aiperf_engine::phase::sharded_scheduled::integration_support::CollectWorkerResultsInputs,
    aiperf_engine::phase::sharded_scheduled::integration_support::ShardPhaseInputs,
    aiperf_engine::phase::sharded_scheduled::integration_support::collect_worker_results,
    aiperf_engine::phase::sharded_scheduled::integration_support::drive_centralized_live,
    aiperf_engine::phase::sharded_scheduled::integration_support::merge_shards,
    aiperf_engine::phase::sharded_scheduled::integration_support::spawn_summary_job,
    aiperf_engine::phase::sharded_scheduled::test_summary_gate,
};

#[derive(Clone, Default)]
struct SnapshotBytes(Arc<Mutex<Vec<u8>>>);

impl std::io::Write for SnapshotBytes {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn live_update(shard_id: usize, completed: u64) -> ShardLiveUpdate {
    live_update_from(shard_id, completed, 0)
}

/// A shard update whose `completed` records carry distinct timestamps
/// starting at `base`, so several updates to the SAME shard fold like
/// real heartbeat deltas (no row repeats).
fn live_update_from(shard_id: usize, completed: u64, base: i64) -> ShardLiveUpdate {
    ShardLiveUpdate {
        shard_id,
        heartbeat: aiperf_core::model::distributed::heartbeat::HeartbeatAccumulator::new()
            .snapshot(
                0,
                aiperf_core::model::distributed::heartbeat::HeartbeatCounters {
                    issued: completed + 10,
                    completed,
                    errored: 0,
                },
                aiperf_core::model::distributed::heartbeat::HeartbeatSaturation::default(),
            ),
        phases: ShardPhaseStates::new(),
        facts: Default::default(),
        presentation: Some(summary_owner::ShardPresentationUpdate {
            metrics_delta: {
                let mut delta = aiperf_results::metrics::MetricsAccumulator::with_config(
                    aiperf_core::model::metrics::MetricsConfig::default(),
                );
                for index in 0..completed {
                    delta.process_record(&live_summary_inputs::successful_test_ingest(
                        base + index as i64,
                        base + index as i64 + 1_000_000,
                    ));
                }
                delta
            },
            thread_id: None,
            ordinals: None,
        }),
    }
}

fn frames(bytes: &SnapshotBytes) -> Vec<serde_json::Value> {
    let raw = bytes.0.lock().unwrap();
    std::str::from_utf8(&raw)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

fn presentation(
    events: aiperf_engine::kernel::event_writer::EventWriterHandle,
    sequencer: Arc<aiperf_engine::kernel::event_writer::Sequencer>,
    benchmark_id: &str,
) -> Option<summary_owner::ShardedPresentation> {
    Some(summary_owner::ShardedPresentation::new(
        2,
        events,
        sequencer,
        benchmark_id.to_owned(),
        None,
    ))
}

/// The timer publishes even without a new heartbeat, and closing the
/// update channel does not remove the publisher. Each tick snapshot is
/// summarized by a blocking-pool job, so after every injected cut the test
/// polls the driver until the coordinator's completion arm has actually
/// consumed the job and handed the snapshot to the writer (the test-only
/// publication acknowledgment), so the final expectations are deterministic
/// under the offloaded publish. Process-global publication counter ⇒
/// child-isolated.
#[tokio::test]
async fn coordinator_timer_publishes_without_a_new_heartbeat_and_retains_closed_duplex() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(
                coordinator_timer_publishes_without_a_new_heartbeat_and_retains_closed_duplex
            )
        ),
        &[],
    ) {
        return;
    }
    use aiperf_core::clock::SimClock;
    use aiperf_engine::kernel::event_writer;
    let clock = std::rc::Rc::new(SimClock::new());
    let bytes = SnapshotBytes::default();
    let (events, writer) = event_writer::spawn(
        bytes.clone(),
        SimClock::new(),
        event_writer::EVENT_WRITE_DEADLINE,
    );
    let sequencer = Arc::new(event_writer::Sequencer::new());
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    tx.send(live_update(0, 3)).unwrap();
    tx.send(live_update(1, 4)).unwrap();
    drop(tx);
    let (result_tx, result_rx) = tokio::sync::mpsc::unbounded_channel();
    let inputs = ShardedLiveInputs::new(
        rx,
        presentation(events, sequencer.clone(), "bm-timer"),
        None,
        Default::default(),
    );
    let collect = collect_worker_results(CollectWorkerResultsInputs {
        workers: 2,
        live_interval: std::time::Duration::from_secs(5),
        coordinator_clock: clock.clone(),
        live: Some(inputs),
        result_rx,
        diagnostics_rx: None,
        phases: ShardPhaseInputs {
            configs: Vec::new(),
            cancellation: None,
            startup_error: None,
        },
    });
    tokio::pin!(collect);
    assert!(futures::poll!(&mut collect).is_pending());
    // Tick 1 snapshots and offloads; poll until the coordinator has
    // actually consumed the job and published revision 0 (the deadline is
    // a failure bound, never a CPU-speed assumption).
    let baseline = test_summary_gate::publications();
    clock.advance_to(5_000_000_000);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    while test_summary_gate::publications() < baseline + 1 {
        assert!(
            std::time::Instant::now() < deadline,
            "the first tick summary was never published"
        );
        assert!(futures::poll!(&mut collect).is_pending());
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    // Tick 2 does the same without any new heartbeat: revision 1.
    clock.advance_to(10_000_000_000);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    while test_summary_gate::publications() < baseline + 2 {
        assert!(
            std::time::Instant::now() < deadline,
            "the second tick summary was never published"
        );
        assert!(futures::poll!(&mut collect).is_pending());
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    result_tx
        .send((0, Ok(ScheduledShardOutcome::default())))
        .unwrap();
    result_tx
        .send((1, Ok(ScheduledShardOutcome::default())))
        .unwrap();
    let (_, end_ns) = collect.await.unwrap();
    assert_eq!(end_ns, 10_000_000_000);
    writer.join().unwrap();
    let frames = frames(&bytes);
    let snapshots: Vec<&serde_json::Value> = frames
        .iter()
        .filter(|frame| frame["event"] == "metrics_snapshot")
        .collect();
    // Two timer snapshots (the closed rx does not remove the publisher)
    // plus the unconditional final one; coalescing may merge unwritten
    // ones but never reorders or loses the latest.
    let final_snapshot = snapshots.last().unwrap();
    assert_eq!(final_snapshot["revision"], 2);
    assert_eq!(final_snapshot["metrics"]["request_count"], 7.0);
    assert_eq!(final_snapshot["coverage"]["worker_groups_observed"], 1);
    let live = frames
        .iter()
        .rfind(|frame| frame["event"] == "live_metrics")
        .expect("live_metrics");
    assert_eq!(live["revision"], 2);
    let request_count = live["metrics"]
        .as_array()
        .unwrap()
        .iter()
        .find(|metric| metric["tag"] == "request_count")
        .unwrap();
    assert_eq!(request_count["avg"], 7.0);
    let workers = frames
        .iter()
        .rfind(|frame| frame["event"] == "worker_status")
        .expect("worker_status");
    let ids: Vec<&str> = workers["workers"]
        .as_array()
        .unwrap()
        .iter()
        .map(|worker| worker["worker_id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, ["worker_0", "worker_1"]);
    let sequences: Vec<u64> = frames
        .iter()
        .map(|frame| frame["sequence"].as_u64().unwrap())
        .collect();
    assert!(sequences.windows(2).all(|pair| pair[0] < pair[1]));
}

#[tokio::test]
async fn results_first_cancellation_publishes_final_snapshot_after_terminal_update_drain() {
    use aiperf_core::clock::SimClock;
    use aiperf_engine::kernel::event_writer;
    let bytes = SnapshotBytes::default();
    let (events, writer) = event_writer::spawn(
        bytes.clone(),
        SimClock::new(),
        event_writer::EVENT_WRITE_DEADLINE,
    );
    let sequencer = Arc::new(event_writer::Sequencer::new());
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    // Each update carries only the records folded since its shard's
    // previous update, so shard 0's two deltas add up to 3.
    tx.send(live_update(0, 1)).unwrap();
    tx.send(live_update(0, 2)).unwrap();
    tx.send(live_update(1, 4)).unwrap();
    let (result_tx, result_rx) = tokio::sync::mpsc::unbounded_channel();
    for worker_id in 0..2 {
        let mut outcome = ScheduledShardOutcome::default();
        outcome.set_was_cancelled_for_probe(true);
        result_tx.send((worker_id, Ok(outcome))).unwrap();
    }
    let (shards, _) = collect_worker_results(CollectWorkerResultsInputs {
        workers: 2,
        live_interval: std::time::Duration::from_secs(30),
        coordinator_clock: std::rc::Rc::new(SimClock::new()),
        live: Some(
            ShardedLiveInputs::new(
                rx,
                presentation(events, sequencer, "bm-cancel"),
                None,
                Default::default(),
            )
            .with_force_results_first(true),
        ),
        result_rx,
        diagnostics_rx: None,
        phases: ShardPhaseInputs {
            configs: Vec::new(),
            cancellation: None,
            startup_error: None,
        },
    })
    .await
    .unwrap();
    assert!(
        merge_shards(shards, Ok(()), 2, None)
            .await
            .unwrap()
            .was_cancelled_for_probe()
    );
    writer.join().unwrap();
    let snapshots: Vec<serde_json::Value> = frames(&bytes)
        .into_iter()
        .filter(|frame| frame["event"] == "metrics_snapshot")
        .collect();
    assert_eq!(snapshots.len(), 1);
    assert_eq!(snapshots[0]["revision"], 0);
    assert_eq!(snapshots[0]["observed_at_ns"], 0);
    assert_eq!(snapshots[0]["metrics"]["request_count"], 7.0);
    assert_eq!(snapshots[0]["coverage"]["worker_groups_expected"], 1);
}

/// A panic inside the off-thread summary compute is contained by the
/// job's unwind guard: the accumulator comes back with the error, the
/// restored fold keeps absorbing (records land exactly once), and the
/// final publish still offers the exact state. Process-global gate ⇒
/// child-isolated.
#[tokio::test]
async fn live_summary_compute_panic_restores_the_fold_for_the_final_publish() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(live_summary_compute_panic_restores_the_fold_for_the_final_publish)
        ),
        &[],
    ) {
        return;
    }
    test_summary_gate::install_panic();

    use aiperf_core::clock::SimClock;
    use aiperf_core::model::metrics::capabilities::Capabilities;
    use aiperf_core::model::metrics::{MetricsConfig, Phase, RecordIngest};
    use aiperf_workloads::timing::{
        PhaseConfig, PhaseLifecycle, PhaseProgress, PhaseStats, StopConfig,
    };

    let clock = std::rc::Rc::new(SimClock::new());
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let handle = summary_owner::ShardLiveHandle::new(
        0,
        clock,
        std::time::Duration::from_millis(100),
        0,
        tx,
        Capabilities::all(),
        Some(MetricsConfig::default()),
    );
    let (events, _writer_join) = aiperf_engine::kernel::event_writer::spawn(
        std::io::sink(),
        SimClock::new(),
        aiperf_engine::kernel::event_writer::EVENT_WRITE_DEADLINE,
    );
    let mut presentation = summary_owner::ShardedPresentation::new(
        1,
        events,
        Arc::new(aiperf_engine::kernel::event_writer::Sequencer::new()),
        "bm".to_owned(),
        None,
    );

    // One record reported through the real heartbeat path, so the shard
    // has reported and the fold is nonempty.
    handle.observe_record(
        &RecordIngest::minimal(0, 1_000_000, Phase::Profiling),
        Some(0),
    );
    let config = PhaseConfig::new(
        "profiling",
        aiperf_workloads::timing::PhaseKind::Profiling,
        StopConfig::default(),
    );
    let phase_clock = std::rc::Rc::new(SimClock::new());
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
    let snapshot = presentation
        .take_metrics_snapshot()
        .expect("the reported shard's fold snapshots");

    // The gated job panics inside the unwind guard; the accumulator comes
    // back with the error instead of being lost with the job.
    let (result, snapshot) = spawn_summary_job(snapshot).await.expect("job joins");
    assert!(result.is_err(), "the injected panic maps to Err");
    assert_eq!(test_summary_gate::spawns(), 1);
    presentation.restore_metrics_snapshot(snapshot);

    // The restored fold keeps absorbing and the final publish still
    // offers the exact state.
    handle.observe_record(
        &RecordIngest::minimal(2_000_000, 3_000_000, Phase::Profiling),
        Some(stats.phase_index),
    );
    handle.observe_phase(&stats, None, true);
    while let Ok(update) = rx.try_recv() {
        presentation.absorb(
            update.shard_id,
            update.facts,
            update.presentation.unwrap(),
            0,
        );
    }
    assert!(presentation.publish_metrics(0));
}

/// Done while an exact summary job is parked: the recovery await restores
/// the fold, every heartbeat absorbed mid-compute (folded into the single
/// pending aggregate in arrival order) lands exactly once, the stale
/// as-of-tick summary is never published over the final cut, the final
/// timestamp is frozen at the done observation (BEFORE the recovery
/// await), and the final live offers carry the full fold.
///
/// The offers are captured by dropping the writer handle with the driver
/// (no terminal handoff): the writer drains pending coalesced snapshots on
/// disconnect, so the final offers are observable here — unlike the
/// production terminal, which intentionally discards them.
///
/// Process-global gate ⇒ child-isolated; the gate's `release` drop frees
/// the parked job on every exit path.
#[tokio::test]
async fn done_while_summary_parked_recovers_the_full_fold_for_the_final_publish() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(done_while_summary_parked_recovers_the_full_fold_for_the_final_publish)
        ),
        &[],
    ) {
        return;
    }
    use aiperf_core::clock::SimClock;
    use aiperf_engine::kernel::event_writer;

    let gate = test_summary_gate::install();
    let clock = std::rc::Rc::new(SimClock::new());
    let bytes = SnapshotBytes::default();
    let (events, writer) = event_writer::spawn(
        bytes.clone(),
        SimClock::new(),
        event_writer::EVENT_WRITE_DEADLINE,
    );
    let sequencer = Arc::new(event_writer::Sequencer::new());
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    tx.send(live_update_from(0, 1, 0)).unwrap();
    let (done_tx, done_rx) = tokio::sync::oneshot::channel();
    let inputs = ShardedLiveInputs::new(
        rx,
        Some(summary_owner::ShardedPresentation::new(
            1,
            events,
            sequencer,
            "bm-parked".to_owned(),
            None,
        )),
        None,
        Default::default(),
    );
    let driver = drive_centralized_live(
        std::time::Duration::from_secs(5),
        clock.clone(),
        inputs,
        done_rx,
    );
    tokio::pin!(driver);
    // Absorb batch 1 (1 record), then let the first tick move the snapshot
    // out and park the job on the blocking pool.
    assert!(futures::poll!(&mut driver).is_pending());
    clock.advance_to(5_000_000_000);
    assert!(futures::poll!(&mut driver).is_pending());
    gate.entered
        .recv_timeout(std::time::Duration::from_secs(30))
        .expect("the first tick parks its summary job");
    // Two heartbeats land mid-compute: the single pending aggregate folds
    // them in arrival order (2 + 1 records). Another tick coalesces into
    // a refresh instead of spawning a second job.
    tx.send(live_update_from(0, 2, 10)).unwrap();
    assert!(futures::poll!(&mut driver).is_pending());
    tx.send(live_update_from(0, 1, 20)).unwrap();
    assert!(futures::poll!(&mut driver).is_pending());
    clock.advance_to(10_000_000_000);
    assert!(futures::poll!(&mut driver).is_pending());
    assert_eq!(
        test_summary_gate::spawns(),
        1,
        "the mid-park tick coalesced onto the parked job"
    );
    // Done arrives while the job still parks: the loop breaks into the
    // recovery await, which cannot complete until the gate releases.
    done_tx.send(()).unwrap();
    assert!(futures::poll!(&mut driver).is_pending());
    // Move the clock PAST the done observation while the recovery await is
    // stuck: the final cut must stay frozen at the done instant.
    clock.advance_to(15_000_000_000);
    drop(gate.release);
    driver.await;
    // The writer handle dropped with the driver: the writer drains the
    // pending coalesced final offers on disconnect.
    writer.join().unwrap();
    let frames = frames(&bytes);
    let live_frames: Vec<&serde_json::Value> = frames
        .iter()
        .filter(|frame| frame["event"] == "live_metrics")
        .collect();
    // Exactly one publish happened: the final drain. The parked job's
    // stale as-of-tick summary (batch 1 alone) was never published over
    // the final cut, and no partial fold ever appeared.
    assert_eq!(live_frames.len(), 1);
    let request_count = live_frames[0]["metrics"]
        .as_array()
        .unwrap()
        .iter()
        .find(|metric| metric["tag"] == "request_count")
        .unwrap();
    assert_eq!(request_count["avg"], 4.0, "1 + 2 + 1 records, once each");
    let snapshot = frames
        .iter()
        .rfind(|frame| frame["event"] == "metrics_snapshot")
        .expect("metrics_snapshot");
    assert_eq!(snapshot["metrics"]["request_count"], 4.0);
    assert_eq!(
        snapshot["observed_at_ns"], 10_000_000_000_i64,
        "the final cut froze at the done observation, before the recovery await"
    );
}

/// A summary job whose compute panics completes through the DRIVER's
/// failure arm (not just job-level containment): the fold is restored
/// (the next tick can snapshot again — proving the restore), no partial
/// summary is published for the failed tick, heartbeats keep folding, and
/// the final publish carries the full fold.
///
/// Process-global gate ⇒ child-isolated.
#[tokio::test]
async fn live_summary_compute_failure_completes_through_the_driver() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(live_summary_compute_failure_completes_through_the_driver)
        ),
        &[],
    ) {
        return;
    }
    use aiperf_core::clock::SimClock;
    use aiperf_engine::kernel::event_writer;

    test_summary_gate::install_panic();
    let clock = std::rc::Rc::new(SimClock::new());
    let bytes = SnapshotBytes::default();
    let (events, writer) = event_writer::spawn(
        bytes.clone(),
        SimClock::new(),
        event_writer::EVENT_WRITE_DEADLINE,
    );
    let sequencer = Arc::new(event_writer::Sequencer::new());
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    tx.send(live_update_from(0, 1, 0)).unwrap();
    let (done_tx, done_rx) = tokio::sync::oneshot::channel();
    let inputs = ShardedLiveInputs::new(
        rx,
        Some(summary_owner::ShardedPresentation::new(
            1,
            events,
            sequencer,
            "bm-panic".to_owned(),
            None,
        )),
        None,
        Default::default(),
    );
    let driver = drive_centralized_live(
        std::time::Duration::from_secs(5),
        clock.clone(),
        inputs,
        done_rx,
    );
    tokio::pin!(driver);
    assert!(futures::poll!(&mut driver).is_pending());
    // The first tick spawns the job; it panics inside the unwind guard and
    // returns the accumulator with Err. The driver's completion arm
    // restores the fold WITHOUT publishing the failed tick's partial
    // state.
    clock.advance_to(5_000_000_000);
    assert!(futures::poll!(&mut driver).is_pending());
    // The fold is restored only when the driver's failure arm has run; the
    // next tick can then snapshot again (spawns reaches 2).
    clock.advance_to(10_000_000_000);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    while test_summary_gate::spawns() < 2 {
        assert!(
            std::time::Instant::now() < deadline,
            "the driver never restored the fold after the failed summary"
        );
        assert!(futures::poll!(&mut driver).is_pending());
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    // A late heartbeat folds into the restored accumulator (or the pending
    // aggregate if the retry job is still out — either way, once).
    tx.send(live_update_from(0, 2, 10)).unwrap();
    assert!(futures::poll!(&mut driver).is_pending());
    done_tx.send(()).unwrap();
    driver.await;
    writer.join().unwrap();
    let frames = frames(&bytes);
    let live = frames
        .iter()
        .rfind(|frame| frame["event"] == "live_metrics")
        .expect("live_metrics");
    let request_count = live["metrics"]
        .as_array()
        .unwrap()
        .iter()
        .find(|metric| metric["tag"] == "request_count")
        .unwrap();
    assert_eq!(request_count["avg"], 3.0, "1 + 2 records, once each");
    let snapshot = frames
        .iter()
        .rfind(|frame| frame["event"] == "metrics_snapshot")
        .expect("metrics_snapshot");
    assert_eq!(snapshot["metrics"]["request_count"], 3.0);
    assert_eq!(snapshot["observed_at_ns"], 10_000_000_000_i64);
}
