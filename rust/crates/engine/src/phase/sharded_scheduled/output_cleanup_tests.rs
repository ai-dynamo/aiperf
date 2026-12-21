// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Failed scheduled census must reconcile healthy peers' actual output receipts.

use std::rc::Rc;

use super::*;
use aiperf_core::fsio::results_root::PreparedResultsRoot;
use {crate::kernel::output_worker::OutputProducer, crate::kernel::output_worker::OutputWorker};
use {
    aiperf_core::model::metrics::MetricsConfig, aiperf_core::model::metrics::Phase,
    aiperf_core::model::metrics::RecordIngest,
};
use {
    aiperf_core::model::metrics::captured::CapturedModelOutput,
    aiperf_core::model::metrics::captured::CapturedRecord,
};
use {
    aiperf_results::records::selected_outputs::FragmentPresence,
    aiperf_results::records::selected_outputs::SelectedOutputsSpool,
};

#[derive(Debug, thiserror::Error)]
#[error("injected scheduled worker failure")]
struct WorkerFailure;

#[derive(Debug, thiserror::Error)]
#[error("injected later scheduled worker failure")]
struct LaterWorkerFailure;

#[derive(Debug, thiserror::Error)]
#[error("injected scheduled startup failure")]
struct StartupFailure;

#[derive(Debug, thiserror::Error)]
#[error("injected typed startup context")]
struct StartupContext;

fn producer(output: &OutputWorker, path: &std::path::Path) -> OutputProducer {
    let root = PreparedResultsRoot::prepare(path).unwrap();
    output
        .handle()
        .adopt_selected(
            SelectedOutputsSpool::new(
                crate::kernel::results_marker::selected_outputs_scratch(&root).unwrap(),
                FragmentPresence::Present,
            ),
            MetricsConfig::default(),
            None,
        )
        .unwrap()
}

fn accepted(producer: &OutputProducer, id: u128) -> ScheduledShardOutcome {
    let mut ingest = RecordIngest::minimal(1_000_000, 10_000_000, Phase::Profiling);
    ingest.first_token_ns = Some(2_000_000);
    ingest.tokens.input = Some(8);
    ingest.tokens.output = Some(3);
    let mut output = CapturedModelOutput::from_parts("selected text", None);
    output.retain_selected_response_text("selected text");
    producer
        .submit_selected(&mut CapturedRecord {
            uuid: uuid::Uuid::from_u128(id),
            x_correlation_id: format!("peer-{id}"),
            output,
            raw: None,
            ingest,
        })
        .unwrap();
    ScheduledShardOutcome {
        selected_outputs: vec![producer.close().unwrap()],
        ..Default::default()
    }
}

fn assert_receipts(error: &anyhow::Error, count: usize) {
    let cleanup = error.downcast_ref::<ScheduledOutputCleanup>().unwrap();
    assert_eq!(cleanup.receipts.len(), count);
    assert!(cleanup.failures.is_empty(), "{error:#}");
    for receipt in &cleanup.receipts {
        assert_eq!(receipt.accepted_records, 1);
        assert_eq!(receipt.processed_records, 1);
        assert_eq!(receipt.selected_rows, 1);
    }
}

#[tokio::test(flavor = "current_thread")]
async fn first_or_later_failed_or_missing_worker_drains_the_healthy_peer() {
    for case in 0..3 {
        let dir = tempfile::tempdir().unwrap();
        let output = OutputWorker::start().unwrap();
        let peer = producer(&output, dir.path());
        let (_, release) = output.handle().gate_for_test().await.unwrap();
        let healthy = Some(Ok(accepted(&peer, 1)));
        let shards = match case {
            0 => vec![Some(Err(WorkerFailure.into())), healthy],
            1 => vec![healthy, Some(Err(WorkerFailure.into()))],
            _ => vec![None, healthy],
        };
        let mut merge = Box::pin(merge_shards(shards, Ok(()), 2, None, None, None));
        assert!(
            futures::poll!(merge.as_mut()).is_pending(),
            "cleanup must wait for the owned receipt"
        );
        assert!(output.handle().failures().borrow().is_none());
        release.send(false).unwrap();
        let error = merge.await.err().unwrap();
        if case < 2 {
            assert!(error.downcast_ref::<WorkerFailure>().is_some());
        }
        assert_receipts(&error, 1);
        let census = error.downcast_ref::<ScheduledOutputCleanup>().unwrap();
        assert_eq!(census.admitted, 2);
        assert_eq!(census.returned, if case < 2 { 2 } else { 1 });
        assert_eq!(census.successful, 1);
        assert_eq!(census.failed, usize::from(case < 2));
        assert_eq!(census.excess, 0);
        assert!(!dir.path().join("outputs.json").exists());
        let failure = output.shutdown().await.unwrap_err();
        assert_eq!(
            failure.stage, "custody",
            "explicit failed-run disposal is not a dropped drain"
        );
    }
}

#[tokio::test(flavor = "current_thread")]
async fn no_abort_keeps_the_first_worker_failure_primary() {
    let error = merge_shards(
        vec![
            Some(Err(WorkerFailure.into())),
            Some(Err(LaterWorkerFailure.into())),
        ],
        Ok(()),
        2,
        None,
        None,
        None,
    )
    .await
    .err()
    .unwrap();
    let cleanup = error.downcast_ref::<ScheduledOutputCleanup>().unwrap();
    assert_eq!(cleanup.primary, "injected scheduled worker failure");
    assert_eq!(cleanup.secondary.len(), 1);
    assert!(
        cleanup.secondary[0]
            .downcast_ref::<LaterWorkerFailure>()
            .is_some()
    );
    assert!(
        error
            .downcast_ref::<aiperf_workloads::scheduled_phase::runtime::ProfileCancelAbort>()
            .is_none()
    );
}

#[tokio::test(flavor = "current_thread")]
async fn incompatible_absorb_keeps_every_precollected_owner_until_all_drains_resolve() {
    let dir = tempfile::tempdir().unwrap();
    let output = OutputWorker::start().unwrap();
    let first = producer(&output, dir.path());
    let later = producer(&output, dir.path());
    let (_, release) = output.handle().gate_for_test().await.unwrap();
    let retained = accepted(&first, 1);
    let mut folded = accepted(&later, 2);
    folded.records = crate::capture::execute::capture_service::processors::ShardRecords::Folded {
        accumulator: Box::new(MetricsAccumulator::with_config(MetricsConfig::default())),
        errored: Vec::new(),
    };
    let mut merge = Box::pin(merge_shards(
        vec![Some(Ok(retained)), Some(Ok(folded))],
        Ok(()),
        2,
        None,
        None,
        None,
    ));
    assert!(futures::poll!(merge.as_mut()).is_pending());
    release.send(false).unwrap();
    let error = merge.await.err().unwrap();
    assert!(format!("{error:#}").contains("storage mode"));
    assert_receipts(&error, 2);
    assert_eq!(output.shutdown().await.unwrap_err().stage, "custody");
}

#[tokio::test(flavor = "current_thread")]
async fn sidecar_or_join_failure_reconciles_collected_successful_owners() {
    let dir = tempfile::tempdir().unwrap();
    let output = OutputWorker::start().unwrap();
    let peer = producer(&output, dir.path());
    let (_, release) = output.handle().gate_for_test().await.unwrap();
    let mut cleanup = Box::pin(merge_shards(
        vec![Some(Ok(accepted(&peer, 1)))],
        Err(WorkerFailure.into()),
        1,
        None,
        None,
        None,
    ));
    assert!(futures::poll!(cleanup.as_mut()).is_pending());
    release.send(false).unwrap();
    let error = cleanup.await.err().unwrap();
    assert!(error.downcast_ref::<WorkerFailure>().is_some());
    assert_receipts(&error, 1);
    assert_eq!(output.shutdown().await.unwrap_err().stage, "custody");
}

#[tokio::test(flavor = "current_thread")]
async fn first_drain_failure_does_not_abandon_the_later_owner() {
    let dir = tempfile::tempdir().unwrap();
    let output = OutputWorker::start().unwrap();
    let first = producer(&output, dir.path());
    let later = producer(&output, dir.path());
    let (_, release) = output.handle().gate_for_test().await.unwrap();
    let mut failures = output.handle().failures();
    let shards = vec![
        Some(Err(WorkerFailure.into())),
        Some(Ok(accepted(&first, 1))),
        Some(Ok(accepted(&later, 2))),
    ];
    let mut merge = Box::pin(merge_shards(shards, Ok(()), 3, None, None, None));
    assert!(futures::poll!(merge.as_mut()).is_pending());
    release.send(true).unwrap();
    let error = merge.await.err().unwrap();
    assert!(error.downcast_ref::<WorkerFailure>().is_some());
    let cleanup = error.downcast_ref::<ScheduledOutputCleanup>().unwrap();
    assert_eq!(
        cleanup.failures.len(),
        2,
        "every owner must return its actual failure receipt"
    );
    if failures.borrow().is_none() {
        failures.changed().await.unwrap();
    }
    assert_eq!(output.shutdown().await.unwrap_err().stage, "panic");
}

#[tokio::test(flavor = "current_thread")]
async fn closed_result_channel_reconciles_the_already_received_peer() {
    let dir = tempfile::tempdir().unwrap();
    let output = OutputWorker::start().unwrap();
    let peer = producer(&output, dir.path());
    let (_, release) = output.handle().gate_for_test().await.unwrap();
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    assert!(tx.send((0, Ok(accepted(&peer, 1)))).is_ok());
    drop(tx);
    let mut collect = Box::pin(collect_worker_results(
        2,
        std::time::Duration::from_secs(30),
        Rc::new(aiperf_core::clock::SimClock::new()),
        None,
        rx,
        None,
        ShardPhaseInputs {
            configs: Vec::new(),
            cancellation: None,
            startup_error: None,
        },
    ));
    assert!(futures::poll!(collect.as_mut()).is_pending());
    release.send(false).unwrap();
    let error = collect.await.err().unwrap();
    assert!(format!("{error:#}").contains("exited before delivering"));
    assert_receipts(&error, 1);
    assert_eq!(output.shutdown().await.unwrap_err().stage, "custody");
}

#[tokio::test(flavor = "current_thread")]
async fn startup_failure_stays_primary_through_short_census_and_receipt_cleanup() {
    let dir = tempfile::tempdir().unwrap();
    let output = OutputWorker::start().unwrap();
    let peer = producer(&output, dir.path());
    let (_, release) = output.handle().gate_for_test().await.unwrap();
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    assert!(tx.send((0, Ok(accepted(&peer, 1)))).is_ok());
    drop(tx);
    let mut collect = Box::pin(collect_worker_results(
        2,
        std::time::Duration::from_secs(30),
        Rc::new(aiperf_core::clock::SimClock::new()),
        None,
        rx,
        None,
        ShardPhaseInputs {
            configs: Vec::new(),
            cancellation: None,
            startup_error: Some(StartupFailure.into()),
        },
    ));
    assert!(futures::poll!(collect.as_mut()).is_pending());
    assert!(output.handle().failures().borrow().is_none());
    release.send(false).unwrap();
    let error = collect.await.err().unwrap();
    assert!(
        error.downcast_ref::<StartupFailure>().is_some(),
        "{error:#}"
    );
    assert!(
        error
            .to_string()
            .starts_with("injected scheduled startup failure")
    );
    assert_receipts(&error, 1);
    let census = error.downcast_ref::<ScheduledOutputCleanup>().unwrap();
    assert_eq!(
        (
            census.admitted,
            census.returned,
            census.successful,
            census.failed,
            census.excess
        ),
        (2, 1, 1, 0, 0)
    );
    assert!(
        census
            .secondary
            .iter()
            .any(|cause| cause.to_string().contains("exited before delivering"))
    );
    assert_eq!(output.shutdown().await.unwrap_err().stage, "custody");
}

#[tokio::test(flavor = "current_thread")]
async fn startup_context_and_typed_worker_secondary_survive_receipt_cleanup() {
    let dir = tempfile::tempdir().unwrap();
    let output = OutputWorker::start().unwrap();
    let peer = producer(&output, dir.path());
    let (_, release) = output.handle().gate_for_test().await.unwrap();
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    assert!(tx.send((0, Err(WorkerFailure.into()))).is_ok());
    assert!(tx.send((1, Ok(accepted(&peer, 1)))).is_ok());
    drop(tx);
    let mut collect = Box::pin(collect_worker_results(
        3,
        std::time::Duration::from_secs(30),
        Rc::new(aiperf_core::clock::SimClock::new()),
        None,
        rx,
        None,
        ShardPhaseInputs {
            configs: Vec::new(),
            cancellation: None,
            startup_error: Some(anyhow::Error::new(StartupFailure).context(StartupContext)),
        },
    ));
    assert!(futures::poll!(collect.as_mut()).is_pending());
    release.send(false).unwrap();
    let error = collect.await.err().unwrap();
    assert!(
        error.downcast_ref::<StartupFailure>().is_some(),
        "{error:#}"
    );
    assert!(
        error.downcast_ref::<StartupContext>().is_some(),
        "{error:#}"
    );
    assert_receipts(&error, 1);
    let census = error.downcast_ref::<ScheduledOutputCleanup>().unwrap();
    assert!(
        census
            .secondary
            .iter()
            .any(|cause| cause.downcast_ref::<WorkerFailure>().is_some())
    );
    assert_eq!(
        (
            census.admitted,
            census.returned,
            census.successful,
            census.failed,
            census.excess
        ),
        (3, 2, 1, 1, 0)
    );
    assert_eq!(output.shutdown().await.unwrap_err().stage, "custody");
}

#[tokio::test(flavor = "current_thread")]
async fn duplicate_and_out_of_range_owners_drain_without_enlarging_admitted_census() {
    for duplicate in [true, false] {
        let dir = tempfile::tempdir().unwrap();
        let output = OutputWorker::start().unwrap();
        let valid = producer(&output, dir.path());
        let extra = producer(&output, dir.path());
        let (_, release) = output.handle().gate_for_test().await.unwrap();
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        if duplicate {
            assert!(tx.send((0, Ok(accepted(&valid, 1)))).is_ok());
            assert!(tx.send((0, Ok(accepted(&extra, 2)))).is_ok());
        } else {
            assert!(tx.send((9, Ok(accepted(&extra, 2)))).is_ok());
            assert!(tx.send((0, Ok(accepted(&valid, 1)))).is_ok());
        }
        drop(tx);
        let mut collect = Box::pin(collect_worker_results(
            1,
            std::time::Duration::from_secs(30),
            Rc::new(aiperf_core::clock::SimClock::new()),
            None,
            rx,
            None,
            ShardPhaseInputs {
                configs: Vec::new(),
                cancellation: None,
                startup_error: None,
            },
        ));
        assert!(futures::poll!(collect.as_mut()).is_pending());
        assert!(output.handle().failures().borrow().is_none());
        release.send(false).unwrap();
        let error = collect.await.err().unwrap();
        assert_receipts(&error, 2);
        let census = error.downcast_ref::<ScheduledOutputCleanup>().unwrap();
        assert_eq!(
            (
                census.admitted,
                census.returned,
                census.successful,
                census.failed,
                census.excess
            ),
            (1, 1, 1, 0, 1)
        );
        assert!(error.to_string().contains("1/1 admitted handoffs"));
        assert!(error.to_string().contains("1 excess handoff(s)"));
        assert!(!dir.path().join("outputs.json").exists());
        assert_eq!(output.shutdown().await.unwrap_err().stage, "custody");
    }
}

struct ManualClock(Rc<aiperf_core::clock::SimClock>);

impl Clock for ManualClock {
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

fn stalled_update(shard_id: usize, clock: Rc<dyn Clock>) -> ShardLiveUpdate {
    let config = aiperf_workloads::timing::PhaseConfig::new(
        "profiling",
        aiperf_workloads::timing::PhaseKind::Profiling,
        Default::default(),
    );
    let mut lifecycle = aiperf_workloads::timing::PhaseLifecycle::new(clock, &config);
    lifecycle.start().unwrap();
    let mut stats = aiperf_workloads::timing::PhaseStats::snapshot(
        &config,
        &lifecycle,
        &aiperf_workloads::timing::PhaseProgress::new(config.stop),
    );
    stats.in_flight_requests = 1;
    ShardLiveUpdate {
        shard_id,
        heartbeat: aiperf_core::model::distributed::heartbeat::HeartbeatAccumulator::new()
            .snapshot(0, Default::default(), Default::default()),
        phases: Default::default(),
        facts: crate::capture::execute::sharded_live::ShardFacts {
            phase_stats: [(0, stats)].into(),
            ..Default::default()
        },
        presentation: None,
    }
}

async fn aggregate_stall_error(
    second: Result<ScheduledShardOutcome>,
    extra: Option<(usize, Result<ScheduledShardOutcome>)>,
) -> (anyhow::Error, i64) {
    let dir = tempfile::tempdir().unwrap();
    let output = OutputWorker::start().unwrap();
    let peer = producer(&output, dir.path());
    let (_, release) = output.handle().gate_for_test().await.unwrap();
    let clock = Rc::new(ManualClock(Rc::new(aiperf_core::clock::SimClock::new())));
    let cancellation = RunCancellation::new();
    let config = aiperf_workloads::timing::phase::progress_stall_config().unwrap();
    assert!(config.timeout_ns > 0);
    let (live_tx, live_rx) = tokio::sync::mpsc::unbounded_channel();
    for id in 0..2 {
        assert!(live_tx.send(stalled_update(id, clock.clone())).is_ok());
    }
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    assert!(tx.send((0, Ok(accepted(&peer, 1)))).is_ok());
    let mut collect = Box::pin(collect_worker_results(
        2,
        std::time::Duration::from_secs(30),
        clock.clone(),
        Some(
            crate::capture::execute::sharded_live::ShardedLiveInputs::new(
                live_rx,
                None,
                None,
                Default::default(),
            ),
        ),
        rx,
        None,
        ShardPhaseInputs {
            configs: Vec::new(),
            cancellation: Some(cancellation.clone()),
            startup_error: None,
        },
    ));
    assert!(futures::poll!(collect.as_mut()).is_pending());
    clock.0.advance_to(config.check_interval_ns);
    assert!(futures::poll!(collect.as_mut()).is_pending());
    clock
        .0
        .advance_to(config.check_interval_ns.saturating_add(config.timeout_ns));
    assert!(futures::poll!(collect.as_mut()).is_pending());
    assert!(
        cancellation.is_cancelled(),
        "actual aggregate watchdog must latch the stall"
    );
    assert!(tx.send((1, second)).is_ok());
    if let Some((worker_id, outcome)) = extra {
        assert!(tx.send((worker_id, outcome)).is_ok());
    }
    drop(tx);
    assert!(
        futures::poll!(collect.as_mut()).is_pending(),
        "stall may not drop the healthy peer's receipt"
    );
    assert!(output.handle().failures().borrow().is_none());
    let observed_end_ns = clock.now_ns();
    clock
        .0
        .advance_to(observed_end_ns.saturating_add(1_000_000));
    release.send(false).unwrap();
    let error = collect.await.err().unwrap();
    assert_receipts(&error, 1);
    assert_eq!(output.shutdown().await.unwrap_err().stage, "custody");
    (error, observed_end_ns)
}

fn assert_typed_abort_with_context(error: &anyhow::Error, reason: &str, context: &str) {
    assert_eq!(
        error
            .downcast_ref::<aiperf_workloads::scheduled_phase::runtime::ProfileCancelAbort>()
            .unwrap()
            .reason,
        reason
    );
    let published = &error
        .downcast_ref::<aiperf_workloads::prepared_run::PreparedRunFailure>()
        .unwrap()
        .message;
    assert_eq!(
        error
            .downcast_ref::<aiperf_workloads::prepared_run::PreparedRunFailure>()
            .unwrap()
            .code,
        reason
    );
    assert!(published.contains(context), "{published}");
}

#[tokio::test(flavor = "current_thread")]
async fn aggregate_stall_reconciles_received_peers_before_returning_typed_abort() {
    let (error, observed_end_ns) = aggregate_stall_error(Ok(Default::default()), None).await;
    assert_eq!(
        error
            .downcast_ref::<ScheduledOutputCleanup>()
            .unwrap()
            .observed_end_ns,
        Some(observed_end_ns),
        "writer drain delay must not stretch the collector's terminal observation",
    );
    assert_typed_abort_with_context(&error, "progress_stall", "Benchmark stalled");
}

#[tokio::test(flavor = "current_thread")]
async fn aggregate_stall_with_failed_peer_preserves_abort_and_publishes_peer_error() {
    let (error, _) = aggregate_stall_error(Err(WorkerFailure.into()), None).await;
    assert_typed_abort_with_context(&error, "progress_stall", "Benchmark stalled");
    assert_typed_abort_with_context(
        &error,
        "progress_stall",
        "injected scheduled worker failure",
    );
}

#[tokio::test(flavor = "current_thread")]
async fn aggregate_stall_with_excess_shard_preserves_abort_and_collection_error() {
    let (error, _) =
        aggregate_stall_error(Ok(Default::default()), Some((2, Err(WorkerFailure.into())))).await;
    assert_typed_abort_with_context(&error, "progress_stall", "excess shard");
    assert_typed_abort_with_context(
        &error,
        "progress_stall",
        "injected scheduled worker failure",
    );
    assert_eq!(
        error
            .downcast_ref::<ScheduledOutputCleanup>()
            .unwrap()
            .excess,
        1
    );
}

#[tokio::test(flavor = "current_thread")]
async fn failed_threshold_abort_outranks_lower_index_worker_failure_in_sharded_merge() {
    let abort = aiperf_workloads::timing::RunAbort {
        reason: aiperf_workloads::timing::RunAbortReason::FailedRequestThreshold,
        detail: "threshold witness".to_owned(),
    };
    let error = merge_shards(
        vec![
            Some(Err(WorkerFailure.into())),
            Some(Err(
                aiperf_workloads::scheduled_phase::runtime::profile_cancel_abort_error(&abort),
            )),
        ],
        Ok(()),
        2,
        None,
        None,
        None,
    )
    .await
    .err()
    .unwrap();
    assert_typed_abort_with_context(&error, "failed_request_threshold", "threshold witness");
    assert_typed_abort_with_context(
        &error,
        "failed_request_threshold",
        "injected scheduled worker failure",
    );
}

async fn failed_coordinator_bridge_result() -> anyhow::Error {
    let (sender, receiver) = tokio::sync::mpsc::unbounded_channel();
    sender
        .send(aiperf_workloads::scheduled_phase::runtime::CoordinatorSidecarEvent::retire(0))
        .unwrap();
    drop(sender);
    CoordinatorSidecarBridge::new(
        1,
        aiperf_workloads::scheduled_phase::runtime::PhaseSidecarSets::new(Vec::new()),
        Rc::new(aiperf_core::clock::SimClock::new()),
        None,
    )
    .run(receiver)
    .await
    .err()
    .unwrap()
}

#[tokio::test(flavor = "current_thread")]
async fn lone_threshold_abort_does_not_publish_duplicate_bridge_retirement() {
    let abort = aiperf_workloads::timing::RunAbort {
        reason: aiperf_workloads::timing::RunAbortReason::FailedRequestThreshold,
        detail: "clean threshold witness".to_owned(),
    };
    let bridge = failed_coordinator_bridge_result().await;
    let shutdown = crate::kernel::shutdown::finish_with_shutdown(
        Ok(()),
        Err(bridge),
        "coordinator sidecar bridge",
    )
    .err()
    .unwrap();
    let error = merge_shards(
        vec![Some(Err(
            aiperf_workloads::scheduled_phase::runtime::profile_cancel_abort_error(&abort),
        ))],
        Err(shutdown),
        1,
        None,
        None,
        None,
    )
    .await
    .err()
    .unwrap();
    let failure = error
        .downcast_ref::<aiperf_workloads::prepared_run::PreparedRunFailure>()
        .unwrap();
    assert_eq!(failure.code, "failed_request_threshold");
    assert_eq!(failure.message, abort.detail);
    let cleanup = error.downcast_ref::<ScheduledOutputCleanup>().unwrap();
    assert_eq!(cleanup.secondary.len(), 1);
    assert!(
        format!("{:#}", cleanup.secondary[0])
            .contains("worker 0 retired with a panic or execution failure"),
        "the duplicate bridge report must remain available in cleanup memory"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn bundled_cleanup_does_not_publish_duplicate_bridge_retirement() {
    let abort = aiperf_workloads::timing::RunAbort {
        reason: aiperf_workloads::timing::RunAbortReason::FailedRequestThreshold,
        detail: "clean threshold witness".to_owned(),
    };
    let bridge = failed_coordinator_bridge_result().await;
    let cleanup = crate::kernel::shutdown::finish_with_shutdown(
        Ok(()),
        Err(anyhow!("injected first cleanup failure")),
        "sharded scheduled sidecar",
    )
    .err()
    .unwrap();
    let cleanup = crate::kernel::shutdown::finish_with_shutdown(
        Err::<(), _>(cleanup),
        Err(anyhow!("injected second cleanup failure")),
        "second scheduled sidecar",
    )
    .err()
    .unwrap();
    let shutdown = crate::kernel::shutdown::finish_with_shutdown(
        Err::<(), _>(cleanup),
        Err(bridge),
        "coordinator sidecar bridge",
    )
    .err()
    .unwrap();
    let error = merge_shards(
        vec![Some(Err(
            aiperf_workloads::scheduled_phase::runtime::profile_cancel_abort_error(&abort),
        ))],
        Err(shutdown),
        1,
        None,
        None,
        None,
    )
    .await
    .err()
    .unwrap();
    let failure = error
        .downcast_ref::<aiperf_workloads::prepared_run::PreparedRunFailure>()
        .unwrap();
    assert_eq!(
        failure.message,
        "clean threshold witness; scheduled run also failed: second scheduled sidecar also failed during shutdown: injected second cleanup failure: shutting down sharded scheduled sidecar: injected first cleanup failure"
    );
    assert!(!failure.message.contains("panic or execution failure"));
    let cleanup = error.downcast_ref::<ScheduledOutputCleanup>().unwrap();
    assert!(
        format!("{:#}", cleanup.secondary[0]).contains("panic or execution failure"),
        "typed suppression must not discard the bridge error from cleanup memory"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn separate_bridge_failure_remains_in_abort_message() {
    let abort = aiperf_workloads::timing::RunAbort {
        reason: aiperf_workloads::timing::RunAbortReason::FailedRequestThreshold,
        detail: "threshold witness".to_owned(),
    };
    let error = merge_shards(
        vec![Some(Err(
            aiperf_workloads::scheduled_phase::runtime::profile_cancel_abort_error(&abort),
        ))],
        Err(anyhow!("injected separate coordinator bridge failure")
            .context("shutting down coordinator sidecar bridge")),
        1,
        None,
        None,
        None,
    )
    .await
    .err()
    .unwrap();
    let failure = error
        .downcast_ref::<aiperf_workloads::prepared_run::PreparedRunFailure>()
        .unwrap();
    assert_eq!(
        failure.message,
        format!(
            "{}; scheduled run also failed: shutting down coordinator sidecar bridge: injected separate coordinator bridge failure",
            abort.detail
        )
    );
}

#[tokio::test(flavor = "current_thread")]
async fn later_abort_cannot_replace_first_or_duplicate_its_detail() {
    let first_abort = aiperf_workloads::timing::RunAbort {
        reason: aiperf_workloads::timing::RunAbortReason::FailedRequestThreshold,
        detail: "first threshold witness".to_owned(),
    };
    let later_abort = aiperf_workloads::timing::RunAbort {
        reason: aiperf_workloads::timing::RunAbortReason::ProgressStall,
        detail: "later stall witness".to_owned(),
    };
    let mut later_error =
        aiperf_workloads::scheduled_phase::runtime::profile_cancel_abort_error(&later_abort);
    later_error
        .downcast_mut::<aiperf_workloads::prepared_run::PreparedRunFailure>()
        .unwrap()
        .message
        .push_str("; phase also failed: injected later runner failure");
    let error = merge_shards(
        vec![
            Some(Err(WorkerFailure.into())),
            Some(Err(LaterWorkerFailure.into())),
            Some(Err(
                aiperf_workloads::scheduled_phase::runtime::profile_cancel_abort_error(
                    &first_abort,
                ),
            )),
            Some(Err(later_error)),
        ],
        Ok(()),
        4,
        None,
        None,
        None,
    )
    .await
    .err()
    .unwrap();
    assert_eq!(
        error
            .downcast_ref::<aiperf_workloads::scheduled_phase::runtime::ProfileCancelAbort>()
            .unwrap()
            .reason,
        "failed_request_threshold"
    );
    let failure = error
        .downcast_ref::<aiperf_workloads::prepared_run::PreparedRunFailure>()
        .unwrap();
    assert_eq!(
        failure.message,
        "first threshold witness; scheduled run also failed: injected scheduled worker failure; scheduled run also failed: injected later scheduled worker failure; additional self-abort: later stall witness; phase also failed: injected later runner failure"
    );
    assert_eq!(failure.code, "failed_request_threshold");
    assert_eq!(
        failure.message.matches("first threshold witness").count(),
        1
    );
    assert_eq!(failure.message.matches("later stall witness").count(), 1);
    assert_eq!(
        failure
            .message
            .matches("injected later runner failure")
            .count(),
        1
    );
    let cleanup = error.downcast_ref::<ScheduledOutputCleanup>().unwrap();
    assert_eq!(cleanup.secondary.len(), 3);
    assert!(
        cleanup.secondary[0]
            .downcast_ref::<WorkerFailure>()
            .is_some()
    );
    assert!(
        cleanup.secondary[1]
            .downcast_ref::<LaterWorkerFailure>()
            .is_some()
    );
    assert!(
        cleanup.secondary[2]
            .downcast_ref::<aiperf_workloads::scheduled_phase::runtime::ProfileCancelAbort>()
            .is_some()
    );
}
