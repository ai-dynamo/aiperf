// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tests for the parent module.

use crate::kernel::distributed_hooks::DistributedWorkerGroupLiveObservation;
use crate::kernel::distributed_hooks::DistributedWorkerGroupLiveSink;
use crate::kernel::distributed_hooks::DistributedWorkerGroupPhaseState;

use crate::kernel::worker_group_origin::two_level_partition;

use aiperf_core::clock::SimClock;
use aiperf_core::model::distributed::heartbeat::MetricsHeartbeat;
use aiperf_workloads::timing::PhaseStats;

use crate::capture::execute::live_presentation::LiveTimeline;

use crate::capture::execute::worker_group_live::WorkerGroupLiveObserver;

use std::rc::Rc;
use std::sync::{Arc, Mutex};

use super::*;

fn stop_facts(phases: &[PhaseSpec]) -> Vec<PhaseDrawStop<'_>> {
    phases.iter().map(PhaseDrawStop::from).collect()
}
use aiperf_core::model::distributed::WorkerGroupPartition;

struct RecordingBridgeSidecar {
    phase: &'static str,
    events: Rc<std::cell::RefCell<Vec<(&'static str, &'static str)>>>,
}

impl ScheduledPhaseSidecar for RecordingBridgeSidecar {
    fn start(&self) -> aiperf_workloads::timing::LocalPhaseFuture<anyhow::Result<()>> {
        self.events.borrow_mut().push((self.phase, "start"));
        Box::pin(async { Ok(()) })
    }

    fn finish(&self) -> aiperf_workloads::timing::LocalPhaseFuture<anyhow::Result<()>> {
        self.events.borrow_mut().push((self.phase, "finish"));
        Box::pin(async { Ok(()) })
    }
}

#[test]
fn phase_sidecar_sets_distinguish_real_barriers_from_empty_phases() {
    let events = Rc::new(std::cell::RefCell::new(Vec::new()));
    let sets = aiperf_workloads::scheduled_phase::runtime::PhaseSidecarSets::new(vec![
        Vec::new(),
        vec![Rc::new(RecordingBridgeSidecar {
            phase: "profiling",
            events,
        })],
    ]);
    assert!(!sets.has_sidecars(0));
    assert!(sets.has_sidecars(1));
}

#[tokio::test]
async fn coordinator_sidecar_bridge_orders_warmup_finish_before_profiling_start() {
    let clock = Rc::new(SimClock::new());
    let events = Rc::new(std::cell::RefCell::new(Vec::new()));
    let sets = aiperf_workloads::scheduled_phase::runtime::PhaseSidecarSets::new(vec![
        vec![Rc::new(RecordingBridgeSidecar {
            phase: "warmup",
            events: events.clone(),
        })],
        vec![Rc::new(RecordingBridgeSidecar {
            phase: "profiling",
            events: events.clone(),
        })],
    ]);
    let (sender, receiver) = tokio::sync::mpsc::unbounded_channel();
    let bridge = CoordinatorSidecarBridge::new(2, sets, clock.clone(), None).run(receiver);
    tokio::task::LocalSet::new()
        .run_until(async move {
            let bridge = tokio::task::spawn_local(bridge);
            let proxy = |worker_id, phase_index, wait_for_finish| {
                Rc::new(
                    aiperf_workloads::scheduled_phase::runtime::CoordinatorSidecar {
                        worker_id,
                        phase_index,
                        wait_for_finish,
                        clock: clock.clone(),
                        sender: sender.clone(),
                        phase_end_ns: std::cell::Cell::new(None),
                    },
                )
            };
            let warmups = [proxy(0, 0, true), proxy(1, 0, true)];
            let (first, second) = futures::join!(warmups[0].start(), warmups[1].start());
            first.unwrap();
            second.unwrap();
            for warmup in &warmups {
                warmup.on_phase_start(clock.now_ns());
            }
            for warmup in &warmups {
                warmup.on_phase_end(clock.now_ns());
            }
            let (first, second) = futures::join!(warmups[0].finish(), warmups[1].finish());
            first.unwrap();
            second.unwrap();

            let profiling = [proxy(0, 1, false), proxy(1, 1, false)];
            let (first, second) = futures::join!(profiling[0].start(), profiling[1].start());
            first.unwrap();
            second.unwrap();
            for sidecar in &profiling {
                sidecar.on_phase_start(clock.now_ns());
                sidecar.on_phase_end(clock.now_ns());
            }
            for sidecar in &profiling {
                sidecar.finish().await.unwrap();
            }
            drop(profiling);
            drop(warmups);
            drop(sender);
            bridge.await.unwrap().unwrap();
        })
        .await;
    assert_eq!(
        events.borrow().as_slice(),
        &[
            ("warmup", "start"),
            ("warmup", "finish"),
            ("profiling", "start"),
            ("profiling", "finish"),
        ]
    );
}

struct RetirementFixture {
    clock: Rc<SimClock>,
    events: Rc<std::cell::RefCell<Vec<(&'static str, &'static str)>>>,
    sender: tokio::sync::mpsc::UnboundedSender<
        aiperf_workloads::scheduled_phase::runtime::CoordinatorSidecarEvent,
    >,
    receiver: tokio::sync::mpsc::UnboundedReceiver<
        aiperf_workloads::scheduled_phase::runtime::CoordinatorSidecarEvent,
    >,
    sets: aiperf_workloads::scheduled_phase::runtime::PhaseSidecarSets,
}

fn retirement_bridge() -> RetirementFixture {
    let clock = Rc::new(SimClock::new());
    let events = Rc::new(std::cell::RefCell::new(Vec::new()));
    let sets =
        aiperf_workloads::scheduled_phase::runtime::PhaseSidecarSets::new(vec![vec![Rc::new(
            RecordingBridgeSidecar {
                phase: "warmup",
                events: events.clone(),
            },
        )]]);
    let (sender, receiver) = tokio::sync::mpsc::unbounded_channel();
    RetirementFixture {
        clock,
        events,
        sender,
        receiver,
        sets,
    }
}

#[tokio::test]
async fn completed_retirement_closes_the_sidecar_channel_and_bridge() {
    let clock = Rc::new(SimClock::new());
    let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();
    let retirement = WorkerSidecarRetirement {
        worker_id: 0,
        sender,
        armed: true,
    };
    let (bridge_sender, bridge_receiver) = tokio::sync::mpsc::unbounded_channel();
    let bridge = CoordinatorSidecarBridge::new(
        1,
        aiperf_workloads::scheduled_phase::runtime::PhaseSidecarSets::new(Vec::new()),
        clock,
        None,
    )
    .run(bridge_receiver);
    retirement.complete(true);
    let event = receiver.recv().await.expect("retirement event");
    assert!(matches!(
        event.kind,
        aiperf_workloads::scheduled_phase::runtime::CoordinatorSidecarEventKind::Retire {
            failed: false
        }
    ));
    assert!(receiver.recv().await.is_none(), "sender was released");
    drop(bridge_sender);
    bridge.await.expect("clean bridge");
}

#[tokio::test]
async fn partial_launch_retirement_releases_the_remaining_warmup_worker() {
    let RetirementFixture {
        clock,
        events,
        sender,
        receiver,
        sets,
    } = retirement_bridge();
    tokio::task::LocalSet::new()
        .run_until(async {
            let bridge = tokio::task::spawn_local(
                CoordinatorSidecarBridge::new(2, sets, clock.clone(), None).run(receiver),
            );
            sender
                .send(aiperf_workloads::scheduled_phase::runtime::CoordinatorSidecarEvent::retire_success(1))
                .unwrap();
            let warmup = aiperf_workloads::scheduled_phase::runtime::CoordinatorSidecar {
                worker_id: 0,
                phase_index: 0,
                wait_for_finish: true,
                clock: clock.clone(),
                sender: sender.clone(),
                phase_end_ns: std::cell::Cell::new(None),
            };
            warmup.start().await.unwrap();
            warmup.on_phase_end(clock.now_ns());
            warmup.finish().await.unwrap();
            drop(warmup);
            drop(sender);
            bridge.await.unwrap().unwrap();
        })
        .await;
    assert_eq!(
        events.borrow().as_slice(),
        &[("warmup", "start"), ("warmup", "finish")]
    );
}

#[tokio::test]
async fn failed_worker_exit_fails_a_peer_waiting_for_warmup_start_without_real_finish() {
    let RetirementFixture {
        clock,
        events,
        sender,
        receiver,
        sets,
    } = retirement_bridge();
    tokio::task::LocalSet::new()
        .run_until(async {
            let bridge = tokio::task::spawn_local(
                CoordinatorSidecarBridge::new(2, sets, clock.clone(), None).run(receiver),
            );
            let warmup = aiperf_workloads::scheduled_phase::runtime::CoordinatorSidecar {
                worker_id: 0,
                phase_index: 0,
                wait_for_finish: true,
                clock: clock.clone(),
                sender: sender.clone(),
                phase_end_ns: std::cell::Cell::new(None),
            };
            let start = warmup.start();
            tokio::pin!(start);
            assert!(futures::poll!(start.as_mut()).is_pending());
            sender
                .send(
                    aiperf_workloads::scheduled_phase::runtime::CoordinatorSidecarEvent::retire(1),
                )
                .unwrap();
            let error = start
                .await
                .expect_err("failed retirement is not a START vote");
            assert!(
                error.to_string().contains("panic or execution failure"),
                "{error:#}"
            );
            drop(warmup);
            drop(sender);
            bridge
                .await
                .unwrap()
                .expect_err("bridge retains the worker failure");
        })
        .await;
    assert!(events.borrow().is_empty(), "no real START or finish runs");
}

#[tokio::test]
async fn failed_worker_exit_fails_a_pending_warmup_finish() {
    let RetirementFixture {
        clock,
        events,
        sender,
        receiver,
        sets,
    } = retirement_bridge();
    tokio::task::LocalSet::new()
        .run_until(async {
            let bridge = tokio::task::spawn_local(
                CoordinatorSidecarBridge::new(2, sets, clock.clone(), None).run(receiver),
            );
            let proxy = |worker_id| {
                Rc::new(
                    aiperf_workloads::scheduled_phase::runtime::CoordinatorSidecar {
                        worker_id,
                        phase_index: 0,
                        wait_for_finish: true,
                        clock: clock.clone(),
                        sender: sender.clone(),
                        phase_end_ns: std::cell::Cell::new(None),
                    },
                )
            };
            let first = proxy(0);
            let second = proxy(1);
            let (started, other_started) = futures::join!(first.start(), second.start());
            started.unwrap();
            other_started.unwrap();
            first.on_phase_end(clock.now_ns());
            second.on_phase_end(clock.now_ns());
            let finish = first.finish();
            tokio::pin!(finish);
            assert!(futures::poll!(finish.as_mut()).is_pending());
            sender
                .send(
                    aiperf_workloads::scheduled_phase::runtime::CoordinatorSidecarEvent::retire(1),
                )
                .unwrap();
            finish
                .await
                .expect_err("failure cannot satisfy the pending warmup rendezvous");
            drop(first);
            drop(second);
            drop(sender);
            bridge
                .await
                .unwrap()
                .expect_err("bridge retains the worker failure");
        })
        .await;
    assert_eq!(
        events.borrow().as_slice(),
        &[("warmup", "start"), ("warmup", "finish")],
        "the final event is unconditional cleanup after the failed acknowledgement"
    );
}

#[tokio::test]
async fn retirement_does_not_recount_a_workers_detached_final_finish() {
    let clock = Rc::new(SimClock::new());
    let events = Rc::new(std::cell::RefCell::new(Vec::new()));
    let sets =
        aiperf_workloads::scheduled_phase::runtime::PhaseSidecarSets::new(vec![vec![Rc::new(
            RecordingBridgeSidecar {
                phase: "profiling",
                events: events.clone(),
            },
        )]]);
    let (sender, receiver) = tokio::sync::mpsc::unbounded_channel();
    tokio::task::LocalSet::new()
        .run_until(async {
            let bridge = tokio::task::spawn_local(
                CoordinatorSidecarBridge::new(2, sets, clock.clone(), None).run(receiver),
            );
            let proxy = |worker_id| {
                Rc::new(aiperf_workloads::scheduled_phase::runtime::CoordinatorSidecar {
                    worker_id,
                    phase_index: 0,
                    wait_for_finish: false,
                    clock: clock.clone(),
                    sender: sender.clone(),
                    phase_end_ns: std::cell::Cell::new(None),
                })
            };
            let first = proxy(0);
            let second = proxy(1);
            let (started, other_started) = futures::join!(first.start(), second.start());
            started.unwrap();
            other_started.unwrap();
            first.on_phase_end(1);
            second.on_phase_end(1);
            first.finish().await.unwrap();
            sender
                .send(aiperf_workloads::scheduled_phase::runtime::CoordinatorSidecarEvent::retire_success(0))
                .unwrap();
            tokio::task::yield_now().await;
            assert_eq!(events.borrow().as_slice(), &[("profiling", "start")]);

            second.finish().await.unwrap();
            drop(first);
            drop(second);
            drop(sender);
            bridge.await.unwrap().unwrap();
        })
        .await;
    assert_eq!(
        events.borrow().as_slice(),
        &[("profiling", "start"), ("profiling", "finish")]
    );
}

#[test]
fn supplied_sharded_cancellation_retains_owner_without_a_signal_listener() {
    let source = RunCancellation::new();
    let (resolved, guard) = prepare_sharded_cancellation(false, Some(source.clone())).unwrap();
    assert!(guard.handle.is_none());
    resolved.unwrap().cancel();
    assert!(source.is_cancelled());
}

#[test]
fn virtual_sharded_cancellation_stays_signal_free_without_a_runtime() {
    let (resolved, guard) = prepare_sharded_cancellation(true, None).unwrap();
    assert!(resolved.is_none());
    assert!(guard.handle.is_none());
}

#[tokio::test]
async fn sharded_signal_notifications_cancel_once_then_force_without_output() {
    let source = RunCancellation::new();
    let (tx, mut rx) = tokio::sync::mpsc::channel(2);
    let signals = futures::stream::poll_fn(move |cx| rx.poll_recv(cx));
    let drive = drive_sharded_signals(source.clone(), signals);
    tokio::pin!(drive);
    assert!(futures::poll!(&mut drive).is_pending());
    tx.try_send(()).unwrap();
    assert!(futures::poll!(&mut drive).is_pending());
    assert!(source.is_cancelled());
    assert!(!source.is_forced());
    tx.try_send(()).unwrap();
    drive.await;
    assert!(source.is_forced());
}

#[tokio::test]
async fn closed_sharded_signal_stream_does_not_fabricate_cancellation() {
    let source = RunCancellation::new();
    drive_sharded_signals(source.clone(), futures::stream::empty()).await;
    assert!(!source.is_cancelled());
    assert!(!source.is_forced());
}

#[tokio::test]
async fn dropped_sharded_signal_guard_aborts_its_listener() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let (tx, rx) = tokio::sync::oneshot::channel::<()>();
            let handle = tokio::task::spawn_local(async move {
                let _sender = tx;
                std::future::pending::<()>().await;
            });
            drop(ShardedSignalGuard {
                handle: Some(handle),
            });
            assert!(rx.await.is_err(), "aborting the listener drops its state");
        })
        .await;
}

fn test_fixed_origins() -> std::collections::HashMap<
    usize,
    Arc<aiperf_workloads::scheduling::fixed_schedule::FixedScheduleOrigin>,
> {
    (0..2)
        .map(|index| {
            (
                index,
                aiperf_workloads::scheduling::fixed_schedule::FixedScheduleOrigin::new(
                    2, None, None,
                ),
            )
        })
        .collect()
}

#[test]
fn worker_initialization_error_aborts_every_origin_before_execution() {
    let origins = test_fixed_origins();
    let marker_frontiers =
        aiperf_workloads::scheduling::marker_frontier::MarkerPhaseFrontiers::new(2, 2, None);
    let outcome = run_initialized_worker(
        &origins,
        &marker_frontiers,
        || Err::<(), _>(anyhow!("injected runtime initialization failure")),
        |()| panic!("execution must not start after initialization failure"),
    );
    assert!(
        outcome
            .err()
            .unwrap()
            .to_string()
            .contains("initialization failure")
    );
    assert!(origins.values().all(|origin| origin.is_aborted()));
    assert!(marker_frontiers.is_aborted());
}

#[test]
fn worker_initialization_and_execution_panics_abort_every_origin() {
    for during_initialization in [true, false] {
        let origins = test_fixed_origins();
        let marker_frontiers =
            aiperf_workloads::scheduling::marker_frontier::MarkerPhaseFrontiers::new(2, 2, None);
        let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            run_initialized_worker(
                &origins,
                &marker_frontiers,
                || {
                    assert!(!during_initialization, "injected initialization panic");
                    Ok(())
                },
                |()| panic!("injected execution panic"),
            )
        }));
        assert!(panic.is_err());
        assert!(origins.values().all(|origin| origin.is_aborted()));
        assert!(marker_frontiers.is_aborted());
    }
}

#[test]
fn partial_launcher_error_and_panic_abort_every_origin() {
    for should_panic in [false, true] {
        let origins = test_fixed_origins();
        let marker_frontiers =
            aiperf_workloads::scheduling::marker_frontier::MarkerPhaseFrontiers::new(2, 2, None);
        let mut launched = Vec::new();
        let attempt = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            launch_workers(2, &origins, &marker_frontiers, |worker_id| {
                launched.push(worker_id);
                if worker_id == 0 {
                    return Ok(());
                }
                assert!(!should_panic, "injected launcher panic");
                Err(anyhow!("injected launcher failure"))
            })
        }));
        if should_panic {
            assert!(attempt.is_err());
        } else {
            assert!(
                attempt
                    .unwrap()
                    .1
                    .unwrap_err()
                    .to_string()
                    .contains("launcher failure")
            );
        }
        assert_eq!(launched, [0, 1]);
        assert!(origins.values().all(|origin| origin.is_aborted()));
        assert!(marker_frontiers.is_aborted());
    }
}

#[test]
fn successful_launch_and_worker_do_not_abort_origins() {
    let origins = test_fixed_origins();
    let marker_frontiers =
        aiperf_workloads::scheduling::marker_frontier::MarkerPhaseFrontiers::new(2, 2, None);
    let (handles, result) = launch_workers(2, &origins, &marker_frontiers, Ok);
    result.unwrap();
    assert_eq!(handles, [0, 1]);
    run_initialized_worker(
        &origins,
        &marker_frontiers,
        || Ok(()),
        |()| Ok(crate::capture::execute::capture_service::processors::ScheduledShardOutcome::default()),
    )
    .unwrap();
    assert!(origins.values().all(|origin| !origin.is_aborted()));
    assert!(!marker_frontiers.is_aborted());
}

#[test]
fn independent_arrival_stagger_lands_on_single_issuer_grid_points() {
    // W=4 threads slicing a 200/s constant phase: each thread's rate is 50/s,
    // so the thread-period is 20ms and thread k shifts by k*20ms/4 = k*5ms —
    // exactly the k-th point of the single-issuer 200/s grid.
    let stagger = |k| independent_arrival_stagger_ns(DispatchMode::Independent, 4, k, 50.0);
    assert_eq!(stagger(0), 0);
    assert_eq!(stagger(1), 5_000_000);
    assert_eq!(stagger(2), 10_000_000);
    assert_eq!(stagger(3), 15_000_000);
}

#[test]
fn independent_arrival_stagger_truncates_below_one_nanosecond() {
    // W=3 slicing 300/s: thread-period 10ms, k=2 -> 20ms/3 = 6_666_666.67ns.
    // Multiply-first keeps the truncation under one ns.
    assert_eq!(
        independent_arrival_stagger_ns(DispatchMode::Independent, 3, 2, 100.0),
        6_666_666
    );
}

#[test]
fn independent_arrival_stagger_is_zero_outside_sharded_independent_rate_phases() {
    // Centralized paces from a single issuer.
    assert_eq!(
        independent_arrival_stagger_ns(DispatchMode::Centralized, 4, 1, 50.0),
        0
    );
    // One thread is already the single issuer.
    assert_eq!(
        independent_arrival_stagger_ns(DispatchMode::Independent, 1, 0, 50.0),
        0
    );
    // No rate to stagger (a `Concurrency` phase never calls this, but the
    // helper fails safe rather than dividing by zero).
    assert_eq!(
        independent_arrival_stagger_ns(DispatchMode::Independent, 4, 1, 0.0),
        0
    );
    assert_eq!(
        independent_arrival_stagger_ns(DispatchMode::Independent, 4, 1, f64::NAN),
        0
    );
}

#[derive(Debug, Default)]
struct RecordingWorkerGroupSink {
    offers: Mutex<Vec<crate::kernel::distributed_hooks::DistributedWorkerGroupLiveObservation>>,
    events: Mutex<Vec<&'static str>>,
}

impl crate::kernel::distributed_hooks::DistributedWorkerGroupLiveSink for RecordingWorkerGroupSink {
    fn offer(
        &self,
        observed_at_ns: i64,
        phases: Vec<crate::kernel::distributed_hooks::DistributedWorkerGroupPhaseState>,
        records_folded: u64,
        heartbeat: &mut dyn FnMut() -> aiperf_core::model::distributed::heartbeat::MetricsHeartbeat,
    ) {
        self.events.lock().unwrap().push("offer");
        self.offers.lock().unwrap().push(
            crate::kernel::distributed_hooks::DistributedWorkerGroupLiveObservation {
                observed_at_ns,
                phases,
                heartbeat: heartbeat(),
                records_folded,
            },
        );
    }

    fn finish(
        &self,
        _observation: crate::kernel::distributed_hooks::DistributedWorkerGroupLiveObservation,
    ) {
        self.events.lock().unwrap().push("finish");
    }

    fn offer_memory_inventory(
        &self,
        _census: aiperf_core::protocol::runner_v2::event::MemoryInventoryV2,
    ) {
    }
}

#[test]
fn terminal_channel_drain_offers_full_worker_group_observation_before_finish() {
    let recording = Arc::new(RecordingWorkerGroupSink::default());
    let sink: Arc<dyn crate::kernel::distributed_hooks::DistributedWorkerGroupLiveSink> =
        recording.clone();
    let heartbeat = |observed_at_ns| {
        aiperf_core::model::distributed::heartbeat::HeartbeatAccumulator::new().snapshot(
            observed_at_ns,
            aiperf_core::model::distributed::heartbeat::HeartbeatCounters::default(),
            aiperf_core::model::distributed::heartbeat::HeartbeatSaturation::default(),
        )
    };
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    tx.send(ShardLiveUpdate {
        shard_id: 0,
        heartbeat: heartbeat(11),
        phases: ShardPhaseStates::new(),
        facts: Default::default(),
        presentation: None,
    })
    .unwrap();
    tx.send(ShardLiveUpdate {
        shard_id: 1,
        heartbeat: heartbeat(12),
        phases: ShardPhaseStates::new(),
        facts: Default::default(),
        presentation: None,
    })
    .unwrap();
    let mut heartbeats = vec![None, None];
    let mut phases = vec![ShardPhaseStates::new(), ShardPhaseStates::new()];

    // Model the results-first select outcome: result receipt has ended the
    // coordinator loop while each shard's forced terminal heartbeat remains
    // queued on its separate channel.
    drain_and_offer_worker_group_observation(
        &mut rx,
        Some(&sink),
        &mut heartbeats,
        &mut phases,
        &mut [Default::default(), Default::default()],
        &Default::default(),
        None,
        13,
    );
    let final_observation = merge_worker_group_observation(
        &heartbeats,
        &phases,
        &[Default::default(), Default::default()],
        crate::capture::execute::sharded_live::ProgressInstant {
            timeline: &Default::default(),
            now_wall: 13,
        },
        13,
    )
    .unwrap();
    sink.finish(final_observation);

    let offers = recording.offers.lock().unwrap();
    assert_eq!(offers.len(), 1);
    assert_eq!(offers[0].observed_at_ns, 13);
    drop(offers);
    assert_eq!(&*recording.events.lock().unwrap(), &["offer", "finish"]);
}

#[test]
fn two_level_partition_nests_and_tiles() {
    for worker_groups in 1..=4u32 {
        for workers in 1..=4u32 {
            let mut seen = vec![0u32; (worker_groups * workers) as usize];
            for worker_group_id in 0..worker_groups {
                for thread_id in 0..workers {
                    let partition = two_level_partition(
                        worker_group_id,
                        worker_groups,
                        thread_id as usize,
                        workers,
                    )
                    .unwrap();
                    assert_eq!(
                        partition.worker_group_id() % worker_groups,
                        worker_group_id,
                        "worker groups={worker_groups} workers={workers}: thread residue must nest in its worker group"
                    );
                    assert_eq!(partition.worker_group_count(), worker_groups * workers);
                    seen[partition.worker_group_id() as usize] += 1;
                }
            }
            assert!(
                seen.iter().all(|&count| count == 1),
                "worker groups={worker_groups} workers={workers}: residues must tile exactly once, got {seen:?}"
            );
        }
    }
}

#[test]
fn per_thread_slice_counts_match_global_two_level() {
    for global in [0u64, 1, 5, 10, 11, 37, 100] {
        for worker_groups in 1..=4u32 {
            for workers in 1..=4u32 {
                let mut total = 0u64;
                for worker_group_id in 0..worker_groups {
                    let worker_group_requests =
                        owned_positions(global, worker_group_id, worker_groups);
                    for thread_id in 0..workers {
                        let nested = owned_positions(worker_group_requests, thread_id, workers);
                        let flat = owned_positions(
                            global,
                            worker_group_id + worker_groups * thread_id,
                            worker_groups * workers,
                        );
                        assert_eq!(
                            nested, flat,
                            "global={global} worker groups={worker_groups} workers={workers} \
                             worker group={worker_group_id} thread={thread_id}: nested slice must equal \
                             the flat two-level share"
                        );
                        total += nested;
                    }
                }
                assert_eq!(
                    total, global,
                    "global={global} worker groups={worker_groups} workers={workers}: shares must tile the total"
                );
            }
        }
    }
}

#[test]
fn concurrency_phase_slices_requests_and_concurrency_by_w() {
    let phase: PhaseSpec = serde_json::from_value(serde_json::json!({
        "type": "concurrency",
        "name": "profiling",
        "exclude_from_results": false,
        "requests": 100,
        "concurrency": 8,
        "prefill_concurrency": 4,
    }))
    .unwrap();
    let sliced = slice_phase_for_thread(&phase, 0, 4, DispatchMode::Independent);
    assert_eq!(sliced.common().requests, Some(25));
    assert_eq!(sliced.common().prefill_concurrency, Some(1));
    assert_eq!(sliced.concurrency(), Some(2));
    let total: u64 = (0..4)
        .map(|t| {
            slice_phase_for_thread(&phase, t, 4, DispatchMode::Independent)
                .common()
                .requests
                .unwrap()
        })
        .sum();
    assert_eq!(total, 100);
}

/// A `sessions`-bounded multi-turn phase must partition its conversation
/// budget across threads in EVERY dispatch mode. Leaving it unsliced would
/// run the full budget per thread (`workers`x over-dispatch).
#[test]
fn sessions_budget_slices_across_threads_in_every_dispatch_mode() {
    let phase: PhaseSpec = serde_json::from_value(serde_json::json!({
        "type": "concurrency",
        "name": "profiling",
        "exclude_from_results": false,
        "sessions": 12,
        "concurrency": 6,
    }))
    .unwrap();
    for mode in [DispatchMode::Independent, DispatchMode::Centralized] {
        let total: u64 = (0..4)
            .map(|t| {
                slice_phase_for_thread(&phase, t, 4, mode)
                    .common()
                    .sessions
                    .and_then(aiperf_core::config::model::phase::PhaseSessions::count)
                    .unwrap()
            })
            .sum();
        assert_eq!(total, 12, "sessions must sum to the authored budget");
        assert_eq!(
            slice_phase_for_thread(&phase, 0, 4, mode).common().sessions,
            Some(aiperf_core::config::model::phase::PhaseSessions::Count(3))
        );
    }
}

#[test]
fn centralized_mode_also_does_not_slice_rate_but_still_slices_requests() {
    let phase: PhaseSpec = serde_json::from_value(serde_json::json!({
        "type": "poisson",
        "name": "profiling",
        "exclude_from_results": false,
        "requests": 50,
        "rate": 10.0,
        "concurrency": 2,
    }))
    .unwrap();
    let sliced = slice_phase_for_thread(&phase, 3, 4, DispatchMode::Centralized);
    assert_eq!(sliced.common().requests, Some(12));
    assert_eq!(sliced.rate(), Some(10.0));
    assert_eq!(sliced.concurrency(), Some(2));
}

#[test]
fn sharded_mode_still_slices_prefill_concurrency_per_thread() {
    let phase: PhaseSpec = serde_json::from_value(serde_json::json!({
        "type": "concurrency",
        "name": "profiling",
        "exclude_from_results": false,
        "requests": 100,
        "concurrency": 8,
        "prefill_concurrency": 6,
    }))
    .unwrap();
    let sliced = slice_phase_for_thread(&phase, 0, 4, DispatchMode::Independent);
    assert_eq!(sliced.common().prefill_concurrency, Some(2));
}

#[test]
fn sharded_mode_slices_requests_and_concurrency() {
    let phase: PhaseSpec = serde_json::from_value(serde_json::json!({
        "type": "concurrency",
        "name": "profiling",
        "exclude_from_results": false,
        "requests": 100,
        "concurrency": 8,
    }))
    .unwrap();
    let sliced = slice_phase_for_thread(&phase, 0, 4, DispatchMode::Independent);
    assert_eq!(sliced.common().requests, Some(25));
    assert_eq!(sliced.concurrency(), Some(2));
}

#[test]
fn independent_series_slices_qps_preserving_shape_and_shared_controls() {
    for kind in ["constant", "poisson", "gamma"] {
        let mut value = serde_json::json!({
            "type": kind, "name": "profiling", "exclude_from_results": false,
            "rate": 64.0, "duration": 2.0,
            "rate_ramp": {"duration": 0.3, "strategy": "poisson"},
            "rate_series": {"points": [
                {"time_s": 0.0, "qps": 64.0},
                {"time_s": 0.2, "qps": 192.0},
                {"time_s": 0.7, "qps": 32.0},
            ]},
        });
        if kind == "gamma" {
            value["smoothness"] = serde_json::json!(2.0);
        }
        let phase: PhaseSpec = serde_json::from_value(value).unwrap();
        let original = &phase.common().rate_series.as_ref().unwrap().points;
        for workers in [1, 3, 4] {
            let mut totals = vec![0.0; original.len()];
            for thread in 0..workers {
                let sliced = slice_phase_for_thread(
                    &phase,
                    thread as usize,
                    workers,
                    DispatchMode::Independent,
                );
                let common = sliced.common();
                let points = &common.rate_series.as_ref().unwrap().points;
                assert_eq!(points.len(), original.len());
                assert_eq!(common.duration, phase.common().duration);
                assert_eq!(common.rate_ramp.as_ref().unwrap().duration, 0.3);
                assert!(matches!(
                    common.rate_ramp.as_ref().unwrap().strategy,
                    aiperf_core::protocol::protocol_dto::RampStrategySpec::Poisson
                ));
                assert_eq!(
                    sliced.request_arrival().unwrap().0,
                    phase.request_arrival().unwrap().0
                );
                assert_eq!(
                    sliced.request_arrival().unwrap().2,
                    phase.request_arrival().unwrap().2
                );
                for (index, (point, authored)) in points.iter().zip(original).enumerate() {
                    assert_eq!(point.time_s, authored.time_s);
                    assert_eq!(point.qps, authored.qps / workers as f64);
                    totals[index] += point.qps;
                }
            }
            for (total, authored) in totals.iter().zip(original) {
                assert!((total - authored.qps).abs() < 1e-9);
            }
        }
        {
            let mode = DispatchMode::Centralized;
            let sliced = slice_phase_for_thread(&phase, 0, 4, mode);
            for (point, authored) in sliced
                .common()
                .rate_series
                .as_ref()
                .unwrap()
                .points
                .iter()
                .zip(original)
            {
                assert_eq!((point.time_s, point.qps), (authored.time_s, authored.qps));
            }
            assert_eq!(sliced.rate(), phase.rate());
        }
        // Slicing mutates only the cloned worker-local phase, never the run.
        assert_eq!(
            original.iter().map(|point| point.qps).collect::<Vec<_>>(),
            [64.0, 192.0, 32.0]
        );
    }
}

struct InstantSeriesDispatcher;

#[async_trait::async_trait(?Send)]
impl aiperf_workloads::scheduling::scheduled::TurnDispatcher for InstantSeriesDispatcher {
    async fn dispatch_turn(
        &self,
        turn: aiperf_core::dispatch::turn::TurnToSend,
        observer: &dyn aiperf_core::model::exchange::dispatch::RequestObserver,
        _on_first_token: &dyn Fn(i64),
    ) -> Result<aiperf_core::model::exchange::measure::TurnDispatchOutcome> {
        let terminal = aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed;
        observer.on_terminal(turn.uuid, terminal);
        Ok(aiperf_core::model::exchange::measure::TurnDispatchOutcome {
            completion_error:
                aiperf_core::model::exchange::measure::observe::CompletionError::Unknown,
            start_ns: 0,
            end_ns: 0,
            last_content_ns: None,
            terminal,
            response_text: String::new(),
            model_response: Default::default(),
            chat_capture: None,
            prompt_tokens: None,
            completion_tokens: None,
            http: Default::default(),
        })
    }
}

// Exercise the production slice -> controller -> workload -> admission path
// directly. Public local dynamic-rate runs intentionally collapse to one
// issuer; this seam still serves genuinely independent sharded execution.
fn independent_series_admissions(has_series: bool, kind: &str, seed: u64) -> Vec<i64> {
    use aiperf_core::clock::SimClock;
    use aiperf_core::clock::drive_sim;
    use std::cell::RefCell;
    use std::rc::Rc;
    use {
        aiperf_workloads::scheduling::request_rate::RequestRateConfig,
        aiperf_workloads::scheduling::request_rate::RequestRateWorkload,
    };

    let mut offsets = Vec::new();
    for worker in 0..4 {
        let mut value = serde_json::json!({
            "type": kind, "name": "profiling",
            "exclude_from_results": false, "duration": 0.5, "rate": 64.0,
        });
        if kind == "gamma" {
            value["smoothness"] = serde_json::json!(2.0);
        }
        if has_series {
            value["rate_series"] = serde_json::json!({"points": [
                {"time_s": 0.0, "qps": 64.0},
                {"time_s": 0.5, "qps": 64.0},
            ]});
        }
        let phase: PhaseSpec = serde_json::from_value(value).unwrap();
        let sliced = slice_phase_for_thread(&phase, worker, 4, DispatchMode::Independent);
        let clock = Rc::new(SimClock::new());
        let output = Rc::new(RefCell::new(Vec::new()));
        let recorded = output.clone();
        let runtime_clock: Rc<dyn Clock> = clock.clone();
        let outcome = drive_sim(clock, move |_handle| async move {
            let source = aiperf_workloads::scheduling::test_util::synthetic_prepared_source(
                1,
                8,
                4,
                Some(seed),
                "m",
            )
            .await;
            let (pattern, rate, smoothness) = sliced.request_arrival().unwrap();
            let workload = Rc::new(
                RequestRateWorkload::new(
                    RequestRateConfig {
                        arrival_pattern: pattern,
                        request_rate: rate,
                        arrival_smoothness: smoothness,
                        session_concurrency: None,
                        prefill_concurrency: None,
                        seed,
                    },
                    source,
                )
                .unwrap()
                .with_arrival_stagger_ns(independent_arrival_stagger_ns(
                    DispatchMode::Independent,
                    4,
                    worker,
                    rate.unwrap(),
                )),
            );
            let controller = aiperf_workloads::phase_decision::ramp::ramp_controller(
                &sliced,
                runtime_clock.clone(),
                workload.intervals(),
                None,
                None,
                aiperf_core::rng::RngRoot::new(Some(seed)),
            )
            .unwrap();
            controller.start().unwrap();
            let report = crate::phase::phase_runtime::run_scheduled_workload(
                workload,
                runtime_clock,
                0,
                Rc::new(InstantSeriesDispatcher),
                aiperf_workloads::timing::StopConfig {
                    expected_duration_ns: Some(500_000_000),
                    ..Default::default()
                },
                true,
            )
            .await
            .unwrap();
            controller.stop().await.unwrap();
            *recorded.borrow_mut() = report
                .turns
                .into_iter()
                .map(|turn| {
                    assert_eq!(
                        turn.terminal_status,
                        Some(
                            aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed
                        )
                    );
                    turn.issued_offset_ns
                })
                .collect();
        });
        assert!(!outcome.deadlocked);
        offsets.extend(output.borrow().iter().copied());
    }
    offsets.sort_unstable();
    offsets
}

#[test]
fn independent_flat_series_matches_scalar_admission_count_and_timeline() {
    let scalar = independent_series_admissions(false, "constant", 7);
    let series = independent_series_admissions(true, "constant", 7);
    eprintln!(
        "independent W=4, 64 QPS, 0.5s: scalar={} series={}",
        scalar.len(),
        series.len()
    );
    assert_eq!(
        series.len(),
        scalar.len(),
        "series must not repeat the global rate on every worker"
    );
    assert_eq!(
        series, scalar,
        "flat series must preserve the seeded scalar schedule"
    );
}

#[test]
fn independent_flat_series_preserves_seeded_poisson_and_gamma_draws() {
    for kind in ["poisson", "gamma"] {
        for seed in [0, 7] {
            assert_eq!(
                independent_series_admissions(true, kind, seed),
                independent_series_admissions(false, kind, seed),
                "flat series must preserve {kind} seed={seed} draws and stagger"
            );
        }
    }
}

#[test]
fn rate_phase_splits_rate_by_w_and_floors_caps() {
    let phase: PhaseSpec = serde_json::from_value(serde_json::json!({
        "type": "poisson",
        "name": "profiling",
        "exclude_from_results": false,
        "requests": 50,
        "rate": 10.0,
        "concurrency": 2,
    }))
    .unwrap();
    let sliced = slice_phase_for_thread(&phase, 3, 4, DispatchMode::Independent);
    assert_eq!(sliced.rate(), Some(2.5));
    assert_eq!(sliced.concurrency(), Some(1));
}

#[test]
fn phase_ordinal_bases_are_cumulative_prior_requests() {
    let phases: Vec<PhaseSpec> = serde_json::from_value(serde_json::json!([
        {"type": "concurrency", "name": "warmup", "exclude_from_results": true, "requests": 8, "concurrency": 2},
        {"type": "concurrency", "name": "profiling", "exclude_from_results": false, "requests": 200, "concurrency": 4},
    ]))
    .unwrap();
    let bases = compute_phase_ordinal_bases(&phases).unwrap();
    assert_eq!(bases.get("warmup"), Some(&0));
    assert_eq!(bases.get("profiling"), Some(&8));
}

#[test]
fn phase_draw_bases_exclude_fixed_schedule_budgets() {
    // An authored fixed schedule replays its trace and never advances the
    // sampler, so its request budget must not push a later phase's draw
    // base; the stamp-side ordinal bases above still count it.
    let phases: Vec<PhaseSpec> = serde_json::from_value(serde_json::json!([
        {"type": "fixed_schedule", "name": "warmup", "exclude_from_results": true, "requests": 8},
        {"type": "concurrency", "name": "profiling", "exclude_from_results": false, "requests": 200, "concurrency": 4},
    ]))
    .unwrap();
    let draw_bases = compute_phase_draw_bases(&stop_facts(&phases), None, None, true).unwrap();
    assert_eq!(draw_bases.get("warmup"), Some(&0));
    assert_eq!(draw_bases.get("profiling"), Some(&0));
    let ordinal_bases = compute_phase_ordinal_bases(&phases).unwrap();
    assert_eq!(ordinal_bases.get("profiling"), Some(&8));
}

#[test]
fn phase_draw_bases_use_the_first_mixed_stop_bound() {
    let phases: Vec<PhaseSpec> = serde_json::from_value(serde_json::json!([
        {"type": "concurrency", "name": "warmup", "exclude_from_results": true, "requests": 1, "sessions": 100, "concurrency": 1},
        {"type": "concurrency", "name": "profiling", "exclude_from_results": false, "requests": 4, "sessions": 2, "concurrency": 1},
        {"type": "concurrency", "name": "later", "exclude_from_results": false, "requests": 1, "concurrency": 1},
    ]))
    .unwrap();
    let draw_bases = compute_phase_draw_bases(&stop_facts(&phases), None, None, true).unwrap();
    assert_eq!(draw_bases.get("warmup"), Some(&0));
    assert_eq!(draw_bases.get("profiling"), Some(&1));
    assert_eq!(draw_bases.get("later"), Some(&3));
}

#[test]
fn agentic_ordinal_requests_do_not_advance_the_sampler_base() {
    let mut phases: Vec<PhaseSpec> = serde_json::from_value(serde_json::json!([
        {"type": "agentic_replay", "name": "warmup", "exclude_from_results": true,
            "requests": 99, "concurrency": 2},
        {"type": "agentic_replay", "name": "profiling", "exclude_from_results": false,
            "sessions": "all", "concurrency": 2},
    ]))
    .unwrap();
    let bases = compute_phase_draw_bases(&stop_facts(&phases), None, Some(5), true).unwrap();
    assert_eq!(bases.get("profiling"), Some(&0));
    phases[0].common_mut().sessions = Some(PhaseSessions::Count(2));
    let bases = compute_phase_draw_bases(&stop_facts(&phases), None, Some(5), true).unwrap();
    assert_eq!(
        bases.get("profiling"),
        Some(&0),
        "session and request stops stay out of the shared scheduled sampler"
    );
}

#[test]
fn phase_draw_bases_count_a_request_cap_inside_a_long_root_once() {
    let phases: Vec<PhaseSpec> = serde_json::from_value(serde_json::json!([
        {"type": "concurrency", "name": "warmup", "exclude_from_results": true, "requests": 3, "sessions": 2, "concurrency": 1},
        {"type": "concurrency", "name": "profiling", "exclude_from_results": false, "requests": 4, "sessions": 2, "concurrency": 1},
        {"type": "concurrency", "name": "later", "exclude_from_results": false, "requests": 1, "concurrency": 1},
    ]))
    .unwrap();
    let turn_counts = [5, 1];
    let sequential =
        compute_phase_draw_bases(&stop_facts(&phases), Some(&turn_counts), None, true).unwrap();
    assert_eq!(sequential.get("profiling"), Some(&2));
    assert_eq!(sequential.get("later"), Some(&4));
    let short_first = [1, 5];
    let sequential =
        compute_phase_draw_bases(&stop_facts(&phases), Some(&short_first), None, true).unwrap();
    assert_eq!(sequential.get("profiling"), Some(&3));
    // Unknown or shuffled order retains the previous one-turn fallback rather
    // than treating corpus order as the sampler's permutation.
    let fallback = compute_phase_draw_bases(&stop_facts(&phases), None, None, true).unwrap();
    assert_eq!(fallback.get("profiling"), Some(&2));
}

#[test]
fn full_pass_rejects_underdetermined_multi_turn_predecessors() {
    let phases: Vec<PhaseSpec> = serde_json::from_value(serde_json::json!([
        {"type": "concurrency", "name": "warmup", "exclude_from_results": true, "requests": 3, "sessions": 2, "concurrency": 2},
        {"type": "concurrency", "name": "profiling", "exclude_from_results": false, "sessions": "all", "concurrency": 1},
    ]))
    .unwrap();
    let turn_counts = [5, 1];
    let stops = phases.iter().map(PhaseDrawStop::from).collect::<Vec<_>>();
    let error = validate_full_pass_draw_bases(&stops, Some(&turn_counts), true)
        .expect_err("concurrent mixed stops do not have a deterministic cursor");
    assert!(error.to_string().contains("scheduler timing"), "{error:#}");
    let error = validate_full_pass_draw_bases(&stops, Some(&turn_counts), false)
        .expect_err("a shuffled mixed stop hides its terminal root");
    assert!(
        error.to_string().contains("shuffled terminal root"),
        "{error:#}"
    );

    let phases: Vec<PhaseSpec> = serde_json::from_value(serde_json::json!([
        {"type": "concurrency", "name": "warmup", "exclude_from_results": true, "requests": 100, "duration": 0.01, "concurrency": 1},
        {"type": "concurrency", "name": "profiling", "exclude_from_results": false, "sessions": "all", "concurrency": 1},
    ]))
    .unwrap();
    let stops = phases.iter().map(PhaseDrawStop::from).collect::<Vec<_>>();
    let error = validate_full_pass_draw_bases(&stops, Some(&[1, 1, 1, 1]), true)
        .expect_err("a duration can stop before the authored request count");
    assert!(error.to_string().contains("duration"), "{error:#}");
}

#[test]
fn sessions_only_predecessor_without_lookahead_is_exact_at_any_concurrency() {
    let phases: Vec<PhaseSpec> = serde_json::from_value(serde_json::json!([
        {"type": "concurrency", "name": "warmup", "exclude_from_results": true, "sessions": 2, "concurrency": 4},
        {"type": "concurrency", "name": "profiling", "exclude_from_results": false, "sessions": "all", "concurrency": 1},
    ]))
    .unwrap();
    let mut stops = phases.iter().map(PhaseDrawStop::from).collect::<Vec<_>>();
    stops[0].lookahead = false;
    validate_full_pass_draw_bases(&stops, Some(&[2, 2, 2, 2]), true)
        .expect("sessions-only warmup has one exact draw per root at every concurrency");
    let bases = compute_phase_draw_bases(&stops, Some(&[2, 2, 2, 2]), Some(4), true)
        .expect("compute the exact warmup frontier");
    assert_eq!(bases.get("profiling"), Some(&2));
}

#[test]
fn dynamic_policy_is_refused_only_before_a_later_full_pass() {
    let stop = |name, dynamic, full_pass| PhaseDrawStop {
        name,
        sessions: Some(if full_pass {
            PhaseSessions::All
        } else {
            PhaseSessions::Count(1)
        }),
        requests: None,
        duration: None,
        concurrency: 1,
        fixed_schedule: false,
        agentic_replay: false,
        full_pass,
        request_rate: true,
        lookahead: false,
        rate_gated: false,
        dynamic,
    };
    validate_full_pass_draw_bases(&[stop("full", true, true)], Some(&[2]), false)
        .expect("a full pass with no successor needs no predecessor frontier");
    validate_full_pass_draw_bases(
        &[stop("full", false, true), stop("dynamic", true, false)],
        Some(&[2, 2]),
        false,
    )
    .expect("a dynamic phase after the final full pass does not affect its base");
    let error = validate_full_pass_draw_bases(
        &[
            stop("first", false, true),
            stop("dynamic", true, false),
            stop("second", false, true),
        ],
        Some(&[2, 2, 2]),
        false,
    )
    .expect_err("a dynamic phase before a later full pass makes its base inexact");
    assert!(error.to_string().contains("dynamic"), "{error:#}");
}

#[test]
fn consecutive_multi_turn_full_passes_include_the_unused_lookahead() {
    let phases: Vec<PhaseSpec> = serde_json::from_value(serde_json::json!([
        {"type": "concurrency", "name": "warmup", "exclude_from_results": true, "requests": 1, "concurrency": 1},
        {"type": "concurrency", "name": "first", "exclude_from_results": false, "sessions": "all", "concurrency": 1},
        {"type": "concurrency", "name": "second", "exclude_from_results": false, "sessions": "all", "concurrency": 1},
    ]))
    .unwrap();
    let turn_counts = [2, 2, 2, 2];
    for turn_order_known in [true, false] {
        let stops = phases.iter().map(PhaseDrawStop::from).collect::<Vec<_>>();
        validate_full_pass_draw_bases(&stops, Some(&turn_counts), turn_order_known).unwrap();
        let bases = compute_phase_draw_bases(
            &stop_facts(&phases),
            Some(&turn_counts),
            Some(4),
            turn_order_known,
        )
        .unwrap();
        assert_eq!(bases.get("warmup"), Some(&0));
        assert_eq!(bases.get("first"), Some(&1));
        assert_eq!(bases.get("second"), Some(&6));
    }
}

/// Both base maps are keyed by the authored phase name, so a duplicate must be
/// refused rather than silently collapsing two phases onto one range. Upstream
/// `validate_phase_names_unique` already rejects duplicates; this pins the local
/// guard that keeps the producer correct on its own.
#[test]
fn duplicate_authored_phase_names_are_refused_by_both_base_producers() {
    let phases: Vec<PhaseSpec> = serde_json::from_value(serde_json::json!([
        {"type": "concurrency", "name": "warmup", "exclude_from_results": true, "requests": 8, "concurrency": 2},
        {"type": "concurrency", "name": "profiling", "exclude_from_results": false, "requests": 200, "concurrency": 4},
        {"type": "concurrency", "name": "warmup", "exclude_from_results": true, "requests": 12, "concurrency": 2},
    ]))
    .unwrap();

    let ordinal_err = compute_phase_ordinal_bases(&phases)
        .expect_err("duplicate authored phase names must not produce ordinal bases");
    assert!(
        ordinal_err
            .to_string()
            .contains("duplicate authored phase name 'warmup'"),
        "unexpected ordinal-base error: {ordinal_err}"
    );

    let draw_err = compute_phase_draw_bases(&stop_facts(&phases), None, None, true)
        .expect_err("duplicate authored phase names must not produce draw bases");
    assert!(
        draw_err
            .to_string()
            .contains("duplicate authored phase name 'warmup'"),
        "unexpected draw-base error: {draw_err}"
    );

    ensure_phase_names_unique(&phases).expect_err("the shared guard must reject the duplicate");
    ensure_phase_names_unique(&phases[..2]).expect("distinct names must pass the guard");
}

/// Base/issuer arithmetic for autonomous (`independent`) dispatch.
/// A trailing warmup-role `recovery` must not overwrite Warmup's base; if
/// warmup inherited recovery's later base while its role counter continued,
/// this shape would produce gaps and reordered phases, not duplicate rejection. This unit test
/// models the slots; the distributed integration suite drives capture and merge.
#[test]
fn interleaved_warmup_phase_tiles_the_run_densely() {
    let phases: Vec<PhaseSpec> = serde_json::from_value(serde_json::json!([
        {"type": "concurrency", "name": "warmup", "exclude_from_results": true, "requests": 8, "concurrency": 2},
        {"type": "concurrency", "name": "profiling", "exclude_from_results": false, "requests": 200, "concurrency": 4},
        {"type": "concurrency", "name": "recovery", "exclude_from_results": true, "requests": 12, "concurrency": 2},
    ]))
    .unwrap();
    let bases = compute_phase_ordinal_bases(&phases).unwrap();
    assert_eq!(bases.get("warmup"), Some(&0));
    assert_eq!(bases.get("profiling"), Some(&8));
    assert_eq!(bases.get("recovery"), Some(&208));

    const GROUPS: u32 = 2;
    let mut ordinals = std::collections::BTreeSet::new();
    let mut total = 0usize;
    for phase in &phases {
        let base = bases[phase.common().name.as_str()];
        let requests = phase.common().requests.unwrap() as usize;
        assert_eq!(requests % GROUPS as usize, 0);
        for group in 0..GROUPS {
            let issuer = aiperf_core::model::distributed::DistributedAutonomousIssuer::new(
                aiperf_core::model::distributed::ModuloWorkerGroupPartition::new(group, GROUPS)
                    .unwrap(),
            );
            for slot in 0..requests / GROUPS as usize {
                let ordinal = aiperf_core::model::distributed::IssuanceAuthority::global_ordinal(
                    &issuer, 0, base, slot, None,
                );
                assert!(
                    ordinals.insert(ordinal),
                    "phase {} group {group} slot {slot} collided",
                    phase.common().name
                );
            }
        }
        total += requests;
    }
    assert_eq!(ordinals.len(), total, "the run must tile densely");
    assert_eq!(ordinals.iter().next(), Some(&0));
    assert_eq!(ordinals.iter().next_back(), Some(&(total - 1)));
}

/// Extract `PhaseSpec::UserCentric::users` for the assertions below; the enum
/// has no public accessor because `concurrency()`/`rate()` are the only fields
/// shared across every request-rate shape.
fn user_centric_users(phase: &PhaseSpec) -> usize {
    match phase {
        PhaseSpec::UserCentric { users, .. } => *users,
        _ => panic!("expected PhaseSpec::UserCentric"),
    }
}

/// `admitting_workers` must clamp the SPAWNED thread count
/// to the smallest authored `UserCentric` cap under `Independent`
/// (the reachable dispatch mode for this case), and must be a no-op under
/// `Centralized` (single coordinator loop, no per-thread floor to
/// over-subscribe) and for a distributed child (`worker_groups != 1`).
#[test]
fn admitting_workers_clamps_to_smallest_authored_user_centric_cap() {
    let phase: PhaseSpec = serde_json::from_value(serde_json::json!({
        "type": "user_centric",
        "name": "profiling",
        "exclude_from_results": false,
        "rate": 5.0,
        "users": 8,
    }))
    .unwrap();
    // The reported bug: `--user-centric-rate 5 --num-users 8` on 16 worker
    // threads must spawn exactly 8 threads, not 16.
    assert_eq!(
        admitting_workers(
            std::slice::from_ref(&phase),
            16,
            1,
            DispatchMode::Independent
        ),
        8
    );
    assert_eq!(
        admitting_workers(
            std::slice::from_ref(&phase),
            16,
            1,
            DispatchMode::Centralized
        ),
        16,
        "Centralized's single coordinator loop has no per-thread floor to over-subscribe"
    );
    assert_eq!(
        admitting_workers(
            std::slice::from_ref(&phase),
            16,
            2,
            DispatchMode::Independent
        ),
        16,
        "a distributed child's worker-group-local budget is already narrowed upstream"
    );
    assert_eq!(
        admitting_workers(
            std::slice::from_ref(&phase),
            1,
            1,
            DispatchMode::Independent
        ),
        1,
        "a single thread has nothing to clamp"
    );
    // A cap that already exceeds the thread count leaves the thread count
    // untouched (every thread still gets a genuine, possibly uneven, share).
    assert_eq!(
        admitting_workers(
            std::slice::from_ref(&phase),
            4,
            1,
            DispatchMode::Independent
        ),
        4
    );
}

/// A user-centric phase's `prefill_concurrency` is a statically
/// partitioned cap under `Independent`, so it joins the spawned-thread
/// clamp exactly like `users`/`concurrency`; `Centralized` holds the
/// authored cap in one issuer and no clamp applies.
#[test]
fn admitting_workers_clamps_user_centric_prefill_under_independent_only() {
    let phase: PhaseSpec = serde_json::from_value(serde_json::json!({
        "type": "user_centric",
        "name": "profiling",
        "exclude_from_results": false,
        "rate": 5.0,
        "users": 16,
        "prefill_concurrency": 3,
    }))
    .unwrap();
    // 16 threads against a prefill cap of 3 would floor every share to 1
    // and over-subscribe to 16; clamping spawns only 3.
    assert_eq!(
        admitting_workers(
            std::slice::from_ref(&phase),
            16,
            1,
            DispatchMode::Independent
        ),
        3
    );
    // Centralized holds the cap in one issuer, so the full thread count is
    // preserved.
    assert_eq!(
        admitting_workers(
            std::slice::from_ref(&phase),
            16,
            1,
            DispatchMode::Centralized
        ),
        16
    );
    // The bound is reported only under Independent.
    assert!(
        static_cap_bounds(&phase, DispatchMode::Independent)
            .iter()
            .any(
                |bound| matches!(bound.field, StaticCapField::UserCentricPrefillConcurrency)
                    && bound.value == 3
            )
    );
    assert!(
        !static_cap_bounds(&phase, DispatchMode::Centralized)
            .iter()
            .any(|bound| matches!(bound.field, StaticCapField::UserCentricPrefillConcurrency))
    );
    // After the clamp, every spawned thread's sliced prefill share sums
    // back to the authored cap exactly (3 threads, 1 each).
    let spawned = 3u32;
    let total: usize = (0..spawned)
        .map(|t| {
            slice_phase_for_thread(&phase, t as usize, spawned, DispatchMode::Independent)
                .common()
                .prefill_concurrency
                .unwrap()
        })
        .sum();
    assert_eq!(total, 3);
}

/// Exact total `users`/`concurrency` across every spawned
/// thread must equal the authored value, never more, at a range of worker
/// counts (even and uneven splits) under the per-thread dispatch mode —
/// including the reported `num_users=8, workers=16` case landing on exactly 8.
#[test]
fn user_centric_totals_never_exceed_authored_across_worker_counts_and_modes() {
    for &(authored_users, authored_concurrency) in &[(8usize, 4usize), (5, 3), (1, 1), (10, 7)] {
        for workers in [1u32, 2, 3, 4, 7, 16] {
            {
                let mode = DispatchMode::Independent;
                let phase: PhaseSpec = serde_json::from_value(serde_json::json!({
                    "type": "user_centric",
                    "name": "profiling",
                    "exclude_from_results": false,
                    "rate": 5.0,
                    "users": authored_users,
                    "concurrency": authored_concurrency,
                }))
                .unwrap();
                let spawned = admitting_workers(std::slice::from_ref(&phase), workers, 1, mode);
                assert!(
                    spawned >= 1,
                    "users={authored_users} workers={workers} {mode:?}: must spawn at least one thread"
                );

                let mut total_users = 0usize;
                let mut total_concurrency = 0usize;
                let mut total_rate = 0.0f64;
                for t in 0..spawned {
                    let sliced = slice_phase_for_thread(&phase, t as usize, spawned, mode);
                    let users = user_centric_users(&sliced);
                    assert!(
                        users >= 1,
                        "users={authored_users} workers={workers} {mode:?} thread={t}: \
                         admitting_workers must guarantee every spawned thread a genuine share"
                    );
                    total_users += users;
                    total_concurrency += sliced.concurrency().unwrap();
                    total_rate += sliced.rate().unwrap();
                }
                assert_eq!(
                    total_users, authored_users,
                    "users={authored_users} workers={workers} {mode:?}: spawned threads' users \
                     must sum to exactly the authored total, not over-subscribe it"
                );
                assert_eq!(
                    total_concurrency, authored_concurrency,
                    "concurrency={authored_concurrency} workers={workers} {mode:?}: spawned \
                     threads' concurrency must sum to exactly the authored total"
                );
                assert!(
                    (total_rate - 5.0).abs() < 1e-9,
                    "workers={workers} {mode:?}: spawned threads' rate must sum back to the \
                     authored aggregate rate, got {total_rate}"
                );
            }
        }
    }
}

/// `admitting_workers` must extend the same
/// participating-thread clamp to a request-rate phase's `concurrency` cap
/// under `Sharded`, so the aggregate wire-observed peak concurrency never
/// exceeds the authored cap — matching what the `UserCentric` clamp tests
/// already proved. A no-op under `Centralized`, whose single issuer holds the
/// cap without any per-thread floor to over-subscribe.
#[test]
fn admitting_workers_clamps_to_smallest_authored_concurrency_cap_under_sharded() {
    let phase: PhaseSpec = serde_json::from_value(serde_json::json!({
        "type": "concurrency",
        "name": "profiling",
        "exclude_from_results": false,
        "requests": 24,
        "concurrency": 3,
    }))
    .unwrap();
    assert_eq!(
        admitting_workers(
            std::slice::from_ref(&phase),
            4,
            1,
            DispatchMode::Independent
        ),
        3,
        "a concurrency cap of 3 on 4 threads must spawn exactly 3, not floor a 4th to 1"
    );
    assert_eq!(
        admitting_workers(
            std::slice::from_ref(&phase),
            4,
            1,
            DispatchMode::Centralized
        ),
        4,
        "Centralized's single issuer holds the cap without a per-thread floor, so nothing to clamp"
    );
}

/// Exact total `concurrency` across every spawned thread
/// under `Sharded` must equal the authored cap, never more, mirroring
/// `user_centric_totals_never_exceed_authored_across_worker_counts_and_modes`.
#[test]
fn sharded_concurrency_totals_never_exceed_authored_across_worker_counts() {
    for &(authored_concurrency, authored_requests) in &[(3usize, 24u64), (5, 40), (1, 8), (7, 70)] {
        for workers in [1u32, 2, 3, 4, 7, 16] {
            let phase: PhaseSpec = serde_json::from_value(serde_json::json!({
                "type": "concurrency",
                "name": "profiling",
                "exclude_from_results": false,
                "requests": authored_requests,
                "concurrency": authored_concurrency,
            }))
            .unwrap();
            let spawned = admitting_workers(
                std::slice::from_ref(&phase),
                workers,
                1,
                DispatchMode::Independent,
            );
            assert!(
                spawned >= 1,
                "concurrency={authored_concurrency} workers={workers}: must spawn at least one thread"
            );

            let mut total_concurrency = 0usize;
            for t in 0..spawned {
                let sliced =
                    slice_phase_for_thread(&phase, t as usize, spawned, DispatchMode::Independent);
                let cap = sliced.concurrency().unwrap();
                assert!(
                    cap >= 1,
                    "concurrency={authored_concurrency} workers={workers} thread={t}: \
                     admitting_workers must guarantee every spawned thread a genuine share"
                );
                total_concurrency += cap;
            }
            assert_eq!(
                total_concurrency, authored_concurrency,
                "concurrency={authored_concurrency} workers={workers}: spawned threads' \
                 concurrency must sum to exactly the authored total, not over-subscribe it"
            );
        }
    }
}

#[tokio::test]
async fn centralized_driver_drains_processor_partitions_before_distributed_finish() {
    for done_first in [false, true] {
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
            7,
            3,
            0,
            4,
        );
        observer.observe_phase(&stats, 0, 0, Some(8));
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        let (done_tx, done_rx) = tokio::sync::oneshot::channel();
        let driver = crate::phase::sharded_scheduled::drive_centralized_live(
            std::time::Duration::from_secs(2),
            clock.clone(),
            crate::capture::execute::sharded_live::ShardedLiveInputs::new(
                rx,
                None,
                None,
                LiveTimeline::default(),
            ),
            done_rx,
            Some((observer.clone(), 2, 0)),
        );
        tokio::pin!(driver);
        if !done_first {
            assert!(futures::poll!(&mut driver).is_pending());
        }
        for worker in 0..=2 {
            let handle = crate::capture::execute::sharded_live::ShardLiveHandle::new(
                worker,
                clock.clone(),
                std::time::Duration::from_secs(2),
                0,
                tx.clone(),
                aiperf_core::model::metrics::capabilities::Capabilities::all(),
                None,
            );
            // Index two is the scheduler-only channel, not a third record
            // partition. Its deliberately invalid record facts must not leak.
            for index in 0..=worker {
                handle.observe_record(
                    &crate::capture::execute::live_presentation::successful_test_ingest(
                        index as i64,
                        index as i64 + 5_000_000,
                    ),
                    Some(0),
                );
            }
            handle.flush();
            drop(handle);
            if !done_first && worker == 0 {
                assert!(futures::poll!(&mut driver).is_pending());
            }
        }
        done_tx.send(()).unwrap();
        driver.await;
        observer.finish(0);
        let finishes = sink.finishes.lock();
        let final_state = finishes.last().unwrap();
        assert_eq!(final_state.heartbeat.counters.issued, 7);
        assert_eq!(final_state.heartbeat.counters.completed, 3);
        assert_eq!(final_state.heartbeat.latency_ms.count(), 3);
        assert_eq!(final_state.heartbeat.saturation.in_flight, 4);
        assert_eq!(final_state.heartbeat.saturation.concurrency_limit, 8);
        let progress = final_state.phases[0].progress.as_ref().unwrap();
        assert_eq!(progress.success_records, 3);
        assert_eq!(progress.requests_sent, 7);
    }
}

#[cfg(test)]
fn started_phase_stats(
    clock: Rc<dyn aiperf_core::clock::Clock>,
    name: &str,
    kind: aiperf_workloads::timing::PhaseKind,
) -> PhaseStats {
    let config = aiperf_workloads::timing::PhaseConfig::new(
        name,
        kind,
        aiperf_workloads::timing::StopConfig::default(),
    );
    let mut lifecycle = aiperf_workloads::timing::PhaseLifecycle::new(clock, &config);
    lifecycle.start().expect("phase starts");
    PhaseStats::snapshot(
        &config,
        &lifecycle,
        &aiperf_workloads::timing::PhaseProgress::new(config.stop),
    )
}

#[cfg(test)]
fn with_phase_counters(
    mut stats: PhaseStats,
    issued: u64,
    completed: u64,
    errored: u64,
    in_flight: u64,
) -> PhaseStats {
    stats.requests_sent = issued;
    stats.benchmark_requests_sent = Some(issued);
    stats.requests_completed = completed;
    stats.request_errors = errored;
    stats.in_flight_requests = in_flight;
    stats
}

#[derive(Debug, Default)]
struct RecordingSink {
    offers: parking_lot::Mutex<Vec<DistributedWorkerGroupLiveObservation>>,
    finishes: parking_lot::Mutex<Vec<DistributedWorkerGroupLiveObservation>>,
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

    fn offer_memory_inventory(
        &self,
        _census: aiperf_core::protocol::runner_v2::event::MemoryInventoryV2,
    ) {
    }
}
