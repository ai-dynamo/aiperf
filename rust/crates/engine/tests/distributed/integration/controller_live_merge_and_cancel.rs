// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Controller-side live-snapshot merge and broadcast-cancel semantics.
//!
//! These construct [`WorkerGroupLiveSnapshotV2`]/[`WorkerGroupControlAckV2`]
//! values directly rather than driving a real multi-process
//! `--worker-groups N` run: the `aiperf` end-to-end suite is a full-stack, real-subprocess
//! harness with no hook to inject synthetic worker-group live traffic, and no
//! real controller-to-worker-group velo control-push channel exists yet for a
//! genuine broadcast to travel over (see `controller.rs`'s module-level gap
//! note above `ControllerLiveMerger`). Exercising the merge/cancel state
//! machines directly against the DTOs is the substitute.

use std::collections::BTreeSet;
use std::time::Duration;
use tokio::sync::watch;

use anyhow::{Result, bail};
use async_trait::async_trait;

use aiperf_core::model::distributed::heartbeat::{
    HeartbeatCounters, HeartbeatSaturation, MetricsHeartbeat,
};
use aiperf_core::protocol::runner_v2::ControlOutcomeV2;
use aiperf_engine::distributed::controller::{
    ControllerLiveMerger, WorkerGroupControlChannel, broadcast_cancel_and_await_acks,
};
use aiperf_engine::distributed::worker_group::live::{
    MergeableAccumulatorV2, WorkerGroupControlAckV2, WorkerGroupControlV2,
    WorkerGroupLiveSnapshotV2,
};
use aiperf_engine::kernel::event_writer::Sequencer;

fn heartbeat(issued: u64, completed: u64) -> MetricsHeartbeat {
    MetricsHeartbeat {
        observed_at_ns: 0,
        counters: HeartbeatCounters {
            issued,
            completed,
            errored: 0,
        },
        saturation: HeartbeatSaturation {
            in_flight: 0,
            concurrency_limit: 1,
        },
        ttft_ms: aiperf_core::model::report::sketch::TDigest::new(),
        itl_ms: aiperf_core::model::report::sketch::TDigest::new(),
        latency_ms: aiperf_core::model::report::sketch::TDigest::new(),
    }
}

fn snapshot(
    worker_group_id: u32,
    revision: u64,
    issued: u64,
    completed: u64,
) -> WorkerGroupLiveSnapshotV2 {
    WorkerGroupLiveSnapshotV2 {
        protocol_version: 2,
        benchmark_id: "bm-1".to_owned(),
        worker_group_id,
        revision,
        observed_at_ns: 0,
        phases: Vec::new(),
        accumulator: MergeableAccumulatorV2 {
            schema_version: 1,
            heartbeat: heartbeat(issued, completed),
        },
        health: None,
        gpus: Vec::new(),
        stream_chunks_received: None,
        records_folded: None,
        memory: None,
    }
}

/// Real producer accumulation survives the worker-group wire boundary and the
/// controller's unequal-population merge without reverting to terminal timing.
#[test]
fn heartbeat_formulas_match_final_metrics_across_worker_group_wire_and_merge() {
    use aiperf_core::model::distributed::heartbeat::HeartbeatAccumulator;
    use aiperf_core::model::metrics::{Phase, RecordIngest};
    use aiperf_core::model::report::metric_tag::MetricTagId;
    use aiperf_results::metrics::MetricsAccumulator;

    for run_capabilities in [
        aiperf_core::model::metrics::capabilities::Capabilities::all(),
        aiperf_core::model::metrics::capabilities::Capabilities::all()
            .difference(aiperf_core::model::metrics::capabilities::Capabilities::STREAMING),
    ] {
        let mut final_metrics =
            MetricsAccumulator::with_config(aiperf_core::model::metrics::MetricsConfig {
                run_capabilities,
                ..Default::default()
            });
        let mut merger = ControllerLiveMerger::new("bm-1", 2);
        for (group_id, latencies) in [(0, &[100][..]), (1, &[200, 300][..])] {
            let mut accumulator = HeartbeatAccumulator::new();
            let mut counters = HeartbeatCounters::default();
            for &latency_ms in latencies {
                let mut record =
                    RecordIngest::minimal(0, (latency_ms + 40) * 1_000_000, Phase::Profiling);
                record.set_token_arrivals(&[20_000_000, latency_ms * 1_000_000]);
                record.last_content_ns = Some(latency_ms * 1_000_000);
                record.tokens.output = Some(10);
                record.usage.completion_tokens = Some(99);
                record.tokens.first_content_chunk_tokens = Some(4);
                let mut records = vec![record.clone()];
                for excluded in 0..5 {
                    let mut failed = record.clone();
                    match excluded {
                        0 => failed.errored = true,
                        1 => failed.canceled = true,
                        2 => {
                            failed.first_token_ns = None;
                            failed.last_content_ns = None;
                            failed.token_frame_count = 0;
                        }
                        3 => failed.is_prewarm = true,
                        _ => failed.context_overflow_skip = true,
                    }
                    records.push(failed);
                }
                for record in &records {
                    aiperf_engine::kernel::heartbeat_lane::observe_counters(&mut counters, record);
                    let _ = aiperf_engine::kernel::heartbeat_lane::observe_ingest(
                        &mut accumulator,
                        record,
                        run_capabilities,
                    );
                    final_metrics.process_record(record);
                }
            }
            let mut wire = snapshot(group_id, 1, 0, 0);
            wire.accumulator.heartbeat =
                accumulator.snapshot(0, counters, HeartbeatSaturation::default());
            let encoded = serde_json::to_vec(&wire).unwrap();
            let decoded: WorkerGroupLiveSnapshotV2 = serde_json::from_slice(&encoded).unwrap();
            assert!(merger.ingest(decoded, 0));
        }
        let published = merger.publish(&Sequencer::new(), 0, 250_000_000).unwrap();
        let raw = serde_json::to_value(&published).unwrap();
        let summary = final_metrics.summarize();
        for tag in [
            MetricTagId::TimeToFirstToken,
            MetricTagId::RequestLatency,
            MetricTagId::InterTokenLatency,
        ] {
            let expected = summary
                .result(tag)
                .and_then(|result| result.distribution())
                .and_then(|stats| stats.avg.as_f64());
            let actual = raw["metrics"][tag.as_str()].as_f64();
            match (actual, expected) {
                (Some(actual), Some(expected)) => assert!(
                    (actual - expected).abs() < 1e-12,
                    "{tag:?}: {actual} != {expected}"
                ),
                (actual, expected) => assert_eq!(actual, expected, "{tag:?} presence"),
            }
        }
        assert_eq!(raw["metrics"]["request_count"], 3.0);
        assert_eq!(raw["metrics"]["requests_completed"], 3.0);
        assert_eq!(raw["metrics"]["requests_errored"], 9.0);
        assert_eq!(raw["metrics"]["requests_issued"], 15.0);
    }
}

/// Spin up N fake worker groups by ingesting a snapshot from N-1 of them:
/// no controller-level `metrics_snapshot` merge is produced until the Nth
/// group also reports, then exactly one merge becomes available.
#[test]
fn controller_withholds_first_snapshot_until_every_group_reports() {
    let mut merger = ControllerLiveMerger::new("bm-1", 3);
    let sequencer = Sequencer::new();

    assert!(merger.ingest(snapshot(0, 1, 10, 5), 1_000));
    assert!(merger.ingest(snapshot(1, 1, 20, 10), 1_000));
    assert!(
        merger
            .publish(
                &sequencer,
                1_000,
                Duration::from_millis(250).as_nanos() as i64
            )
            .is_none(),
        "must not publish before every registered worker group has reported"
    );

    assert!(merger.ingest(snapshot(2, 1, 5, 2), 1_000));
    let published = merger
        .publish(
            &sequencer,
            1_000,
            Duration::from_millis(250).as_nanos() as i64,
        )
        .expect("every group has now reported; the withheld snapshot must publish");
    assert_eq!(published.coverage.worker_groups_observed, 3);
    assert_eq!(published.coverage.worker_groups_expected, 3);
    assert!(published.coverage.stale_worker_groups.is_empty());
    assert_eq!(
        published.metrics.get("requests_issued").copied().flatten(),
        Some(35.0),
        "merged counters must sum every worker group's latest accumulator"
    ); // Catalog tags ride alongside the counter keys so every live consumer
    // renders the same metric band on the distributed path.
    assert_eq!(
        published.metrics.get("request_count").copied().flatten(),
        Some(17.0)
    );
}

/// Every group reports once; one publish interval passes with no fresh report
/// from group 2; the next publish marks group 2 stale but still folds its
/// last reported cumulative counters into the merge.
#[test]
fn controller_marks_stale_group_but_retains_its_last_cumulative_state() {
    let mut merger = ControllerLiveMerger::new("bm-1", 3);
    let sequencer = Sequencer::new();
    let publish_interval_ns = Duration::from_millis(250).as_nanos() as i64;

    assert!(merger.ingest(snapshot(0, 1, 10, 5), 0));
    assert!(merger.ingest(snapshot(1, 1, 20, 10), 0));
    assert!(merger.ingest(snapshot(2, 1, 7, 3), 0));
    let first = merger
        .publish(&sequencer, 0, publish_interval_ns)
        .expect("full coverage on the first tick");
    assert!(first.coverage.stale_worker_groups.is_empty());

    // Groups 0 and 1 refresh; group 2 does not.
    let now_ns = publish_interval_ns + 1;
    assert!(merger.ingest(snapshot(0, 2, 12, 6), now_ns));
    assert!(merger.ingest(snapshot(1, 2, 21, 11), now_ns));

    let second = merger
        .publish(&sequencer, now_ns, publish_interval_ns)
        .expect("still full coverage from stored state");
    assert_eq!(
        second.coverage.stale_worker_groups,
        vec![2],
        "group 2 missed a full publish interval and must be reported stale"
    );
    assert_eq!(
        second.metrics.get("requests_issued").copied().flatten(),
        Some((12 + 21 + 7) as f64),
        "group 2's last cumulative state (issued=7) must still be folded into the merge"
    );
}

#[test]
fn controller_rejects_duplicate_and_regressing_snapshot_revisions() {
    let mut merger = ControllerLiveMerger::new("bm-1", 1);

    assert!(merger.ingest(snapshot(0, 2, 10, 5), 1_000));
    assert!(!merger.ingest(snapshot(0, 2, 999, 999), 2_000));
    assert!(!merger.ingest(snapshot(0, 1, 999, 999), 3_000));
}

/// A fake control channel that never acks worker group 1 until explicitly
/// told to, and immediately acks every other group.
struct WithholdingChannel {
    withheld: u32,
    release: watch::Receiver<bool>,
}

#[async_trait]
impl WorkerGroupControlChannel for WithholdingChannel {
    async fn send_and_await_ack(
        &self,
        worker_group_id: u32,
        control: &WorkerGroupControlV2,
        _route_deadline: Duration,
        _ack_deadline: Duration,
    ) -> Result<WorkerGroupControlAckV2> {
        if worker_group_id == self.withheld {
            let mut release = self.release.clone();
            release
                .wait_for(|released| *released)
                .await
                .expect("release gate");
        }
        Ok(WorkerGroupControlAckV2 {
            protocol_version: 2,
            benchmark_id: control.benchmark_id.clone(),
            worker_group_id,
            command_id: control.command_id.clone(),
            outcome: ControlOutcomeV2::Accepted,
            final_phase_revisions: Default::default(),
        })
    }
}

/// A controller-level cancel broadcasts `WorkerGroupControlV2` to every
/// registered group and does not consider the broadcast satisfied until every
/// group's ack arrives (within the drain deadline).
#[tokio::test(start_paused = true)]
async fn broadcast_cancel_waits_for_every_group_ack_before_terminal_cancelled() {
    let (release, gate) = watch::channel(false);
    let channel = WithholdingChannel {
        withheld: 1,
        release: gate,
    };

    // A short deadline that elapses before the withheld group's ack arrives:
    // the pending set must still name the group that never acked.
    let pending = broadcast_cancel_and_await_acks(
        &channel,
        "bm-1",
        "cmd-1",
        3,
        Duration::from_millis(50),
        Duration::from_millis(50),
    )
    .await;
    assert_eq!(
        pending,
        BTreeSet::from([1]),
        "the terminal cancelled outcome must not be considered reached while any group's ack is outstanding"
    );

    // Supplying the missing ack (a longer deadline this time) lets every
    // group's ack land, so nothing remains pending -- the terminal cancelled
    // outcome can now be emitted.
    release.send(true).expect("release missing acknowledgement");
    let pending = broadcast_cancel_and_await_acks(
        &channel,
        "bm-1",
        "cmd-2",
        3,
        Duration::from_secs(1),
        Duration::from_secs(1),
    )
    .await;
    assert!(
        pending.is_empty(),
        "once every group has acknowledged, none should remain pending"
    );
}

/// A malformed/failing group never acks; the broadcast must still name it as
/// unacknowledged rather than treating the failure as an implicit ack.
#[tokio::test]
async fn broadcast_cancel_treats_a_failed_send_as_unacknowledged() {
    struct AlwaysFailsChannel;

    #[async_trait]
    impl WorkerGroupControlChannel for AlwaysFailsChannel {
        async fn send_and_await_ack(
            &self,
            worker_group_id: u32,
            _control: &WorkerGroupControlV2,
            _route_deadline: Duration,
            _ack_deadline: Duration,
        ) -> Result<WorkerGroupControlAckV2> {
            bail!("worker group {worker_group_id} unreachable")
        }
    }

    let pending = broadcast_cancel_and_await_acks(
        &AlwaysFailsChannel,
        "bm-1",
        "cmd-1",
        2,
        Duration::from_millis(50),
        Duration::from_millis(50),
    )
    .await;
    assert_eq!(pending, BTreeSet::from([0, 1]));
}
