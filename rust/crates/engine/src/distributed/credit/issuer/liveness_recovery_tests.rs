// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Injected-clock controls for eviction during submission and warmup gate waits.

use super::super::super::graph_phase_control::GraphPhaseMode;
use super::super::protocol::{
    ControllerCreditCommand, RoutedCreditCommand, worker_group_worker_id,
};
use super::super::router::ControllerCreditRouter;
use super::super::transport::{
    CreditSend, LoopbackCreditTransport, LoopbackEventSource, LoopbackWorkerGroupCredits,
    WorkerGroupCreditClient,
};
use super::*;
use aiperf_core::clock::SimClock;
use aiperf_workloads::routing::ids::Tick;
use std::future::Future;
use std::pin::Pin;

const POLICY: LivenessPolicy = LivenessPolicy {
    timeout_ns: 10,
    sweep_interval_ns: 5,
};

type Deliveries = Rc<RefCell<Vec<(u32, ControllerCreditCommand)>>>;

/// A wake-capable release gate for held submissions. A bare `Cell<bool>`
/// deadlocks a held future that is only re-polled when woken — the offered
/// pump's in-flight low-level send parks on it, and nothing re-schedules that
/// task. Registering the waker on `Pending` and firing it in `set(true)`
/// keeps the hold observable for task-driven consumers while the issuer's
/// manual re-polls keep working exactly as before.
#[derive(Clone, Default)]
struct ReleaseGate {
    released: Rc<Cell<bool>>,
    wakers: Rc<RefCell<Vec<std::task::Waker>>>,
}

impl ReleaseGate {
    fn get(&self) -> bool {
        self.released.get()
    }

    fn set(&self, value: bool) {
        self.released.set(value);
        if value {
            for waker in self.wakers.borrow_mut().drain(..) {
                waker.wake();
            }
        }
    }

    fn register(&self, cx: &mut std::task::Context<'_>) {
        self.wakers.borrow_mut().push(cx.waker().clone());
    }
}

#[derive(Clone)]
struct HeldSink {
    held: Vec<u32>,
    hold_boundaries_only: bool,
    release: ReleaseGate,
    fail: bool,
    delivered: Deliveries,
    dropped: Rc<Cell<usize>>,
}

struct Dropped(Rc<Cell<usize>>);
impl Drop for Dropped {
    fn drop(&mut self) {
        self.0.set(self.0.get() + 1);
    }
}

impl CreditCommandSink for HeldSink {
    fn send_cursor(&mut self, frame: RoutedCreditCommand) -> CreditSend {
        let held = self.held.contains(&frame.worker_group_id)
            && (!self.hold_boundaries_only
                || matches!(frame.command, ControllerCreditCommand::PhaseComplete { .. }));
        let fail = self.fail;
        let release = self.release.clone();
        let delivered = self.delivered.clone();
        let dropped = self.dropped.clone();
        Box::pin(async move {
            if held {
                let _dropped = Dropped(dropped);
                std::future::poll_fn(|cx| {
                    if release.get() {
                        std::task::Poll::Ready(())
                    } else {
                        release.register(cx);
                        std::task::Poll::Pending
                    }
                })
                .await;
            }
            if fail {
                return Err(CreditTransportError::Io(
                    "injected live directive failure".into(),
                ));
            }
            delivered
                .borrow_mut()
                .push((frame.worker_group_id, frame.command));
            Ok(())
        })
    }
}

type Issuer = ControllerCreditIssuer<HeldSink, CorpusConversationCursor>;

type Rig = (
    Issuer,
    LoopbackEventSource,
    Vec<LoopbackWorkerGroupCredits>,
    Rc<SimClock>,
    Deliveries,
    Rc<Cell<usize>>,
);

fn rig(held: Vec<u32>) -> Rig {
    let clock = Rc::new(SimClock::new());
    clock.advance_to(1);
    let (transport, ends) = LoopbackCreditTransport::pair(2);
    let (_, source) = transport.split();
    let delivered = Deliveries::default();
    let dropped = Rc::new(Cell::new(0));
    let dispatcher = ControllerCreditDispatcher::new(
        ControllerCreditRouter::new(2, clock.clone()),
        HeldSink {
            held,
            hold_boundaries_only: false,
            release: ReleaseGate::default(),
            fail: false,
            delivered: delivered.clone(),
            dropped: dropped.clone(),
        },
    );
    let mut issuer = ControllerCreditIssuer::new(
        dispatcher,
        CorpusConversationCursor::uniform(8, 1),
        clock.clone(),
    )
    .with_graph_control()
    .unwrap()
    .with_liveness(POLICY);
    issuer.graph_run = true;
    for group in 0..2 {
        issuer
            .apply_event(&WorkerGroupCreditFrame::new(
                group,
                0,
                WorkerGroupCreditEvent::Connected {
                    worker: worker_group_worker_id(group),
                    worker_slots: 1,
                    at: Tick(1),
                },
            ))
            .unwrap();
        issuer
            .apply_event(&WorkerGroupCreditFrame::new(
                group,
                1,
                WorkerGroupCreditEvent::GraphPhaseReady {
                    worker: worker_group_worker_id(group),
                    phase: 0,
                    at: Tick(1),
                },
            ))
            .unwrap();
    }
    (issuer, source, ends, clock, delivered, dropped)
}

async fn heartbeat(end: &mut LoopbackWorkerGroupCredits, group: u32, now: i64) {
    end.send(&WorkerGroupCreditEvent::Pong {
        worker: worker_group_worker_id(group),
        ping_at: Tick(0),
        at: Tick(now as u64),
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn graph_directive_submission_retires_only_the_evicted_peer() {
    // Every directive family, with a blocked cursor before AND after the live
    // member in roster order. No task scheduling or wall-clock timing decides loss.
    for family in 0..6 {
        for dead in 0..2 {
            let live = 1 - dead;
            let (mut issuer, mut source, mut ends, clock, delivered, dropped) = rig(vec![dead]);
            let dir = tempfile::tempdir().unwrap();
            let phase = IssuerPhase {
                graph_mode: Some(GraphPhaseMode::WarmupDirective),
                graph_artifact_dir: Some(dir.path().to_owned()),
                concurrency: Some(1),
                prefill_concurrency: Some(1),
                ..IssuerPhase::default()
            };
            let mut operation: Pin<Box<dyn Future<Output = Result<(), CreditIssuerError>> + '_>> =
                match family {
                    0 => Box::pin(issuer.graph_node_target(&mut source, 0, 1, dir.path())),
                    1 => Box::pin(async {
                        issuer
                            .begin_graph_phase(&mut source, 0, &phase)
                            .await
                            .map(|_| ())
                    }),
                    2 => Box::pin(issuer.flush_graph_window(&mut source, 0)),
                    3 => Box::pin(issuer.complete_phase(&mut source, 0)),
                    5 => Box::pin(issuer.broadcast_adaptive_sustain(&mut source, 0)),
                    _ => {
                        let sends = issuer.dispatcher.graph_loop_finish_cursors(0).unwrap();
                        Box::pin(issuer.submit_graph_directives(&mut source, sends))
                    }
                };
            assert!(futures::poll!(&mut operation).is_pending());
            assert_eq!(
                delivered.borrow().len(),
                1,
                "live peer must not wait behind blocked peer (family {family}, dead {dead})"
            );
            assert_eq!(delivered.borrow()[0].0, live);
            assert_eq!(
                dropped.get(),
                0,
                "no pending cursor may be abandoned before eviction"
            );
            assert!(
                !dir.path()
                    .join("graph_warmup_directive-phase-0.json")
                    .exists()
            );
            let mut finished = false;
            for step in 1..=5 {
                let now = 1 + 5 * step;
                clock.advance_to(now);
                heartbeat(&mut ends[live as usize], live, now).await;
                if let std::task::Poll::Ready(result) = futures::poll!(&mut operation) {
                    result.unwrap();
                    assert!(family >= 3, "survivor acknowledgement is still owed");
                    finished = true;
                    break;
                }
            }
            if family < 3 {
                assert!(!finished);
                assert_eq!(
                    dropped.get(),
                    1,
                    "confirmed eviction drops exactly its original cursor"
                );
                let worker = worker_group_worker_id(live);
                let at = Tick(clock.now_ns() as u64);
                let event = match &delivered.borrow()[0].1 {
                    ControllerCreditCommand::GraphPrefillTarget {
                        phase,
                        generation,
                        limit,
                    } => WorkerGroupCreditEvent::GraphPrefillApplied {
                        worker,
                        phase: *phase,
                        generation: *generation,
                        limit: *limit,
                        at,
                    },
                    ControllerCreditCommand::BeginGraphPhase { phase } => {
                        WorkerGroupCreditEvent::GraphWarmupCompleted {
                            worker,
                            phase: *phase,
                            successful: true,
                            at,
                        }
                    }
                    ControllerCreditCommand::FlushGraphWindow { phase } => {
                        WorkerGroupCreditEvent::GraphWindowFlushed {
                            worker,
                            phase: *phase,
                            at,
                        }
                    }
                    other => panic!("unexpected directive {other:?}"),
                };
                ends[live as usize].send(&event).await.unwrap();
                assert!(matches!(
                    futures::poll!(&mut operation),
                    std::task::Poll::Ready(Ok(()))
                ));
            } else {
                assert!(finished);
            }
            drop(operation);
            assert_eq!(dropped.get(), 1);
            assert!(issuer.graph_control().unwrap().is_evicted(dead));
            assert!(issuer.dispatcher.router().is_registered(live));
            if family <= 1 {
                let name = if family == 0 {
                    "graph_prefill_status-phase-0-generation-1.json"
                } else {
                    "graph_warmup_directive-phase-0.json"
                };
                let status: serde_json::Value =
                    serde_json::from_slice(&std::fs::read(dir.path().join(name)).unwrap()).unwrap();
                assert_eq!(
                    status["evicted_worker_group_ids"],
                    serde_json::json!([dead])
                );
                assert_eq!(status["floor_applied"], live == 1);
                if family == 0 {
                    assert_eq!(status["effective_configured_capacity"], 1);
                } else {
                    assert_eq!(status["effective_configured_session_capacity"], 1);
                    assert_eq!(status["effective_configured_node_capacity"], 1);
                }
            }
        }
    }
}

#[tokio::test]
async fn final_phase_status_observes_eviction_during_phase_complete() {
    let (mut issuer, mut source, mut ends, clock, delivered, _) = rig(vec![1]);
    issuer.dispatcher.sink_mut().hold_boundaries_only = true;
    let dir = tempfile::tempdir().unwrap();
    let phases = [IssuerPhase {
        graph_mode: Some(GraphPhaseMode::TraceCredits),
        graph_artifact_dir: Some(dir.path().to_owned()),
        prefill_concurrency: Some(1),
        requests: Some(0),
        ..IssuerPhase::default()
    }];
    let mut run = Box::pin(issuer.run(&mut source, &phases));
    assert!(futures::poll!(&mut run).is_pending());
    for group in 0..2 {
        let (generation, limit) = delivered
            .borrow()
            .iter()
            .find_map(|(owner, command)| {
                if *owner != group {
                    return None;
                }
                match command {
                    ControllerCreditCommand::GraphPrefillTarget {
                        generation, limit, ..
                    } => Some((*generation, *limit)),
                    _ => None,
                }
            })
            .unwrap();
        ends[group as usize]
            .send(&WorkerGroupCreditEvent::GraphPrefillApplied {
                worker: worker_group_worker_id(group),
                phase: 0,
                generation,
                limit,
                at: Tick(1),
            })
            .await
            .unwrap();
    }
    assert!(futures::poll!(&mut run).is_pending());
    assert!(delivered.borrow().iter().any(|(group, command)| *group == 0
        && matches!(command, ControllerCreditCommand::PhaseComplete { phase: 0 })));
    let generation_path = dir
        .path()
        .join("graph_prefill_status-phase-0-generation-1.json");
    let before = std::fs::read(&generation_path).unwrap();
    let generation: serde_json::Value = serde_json::from_slice(&before).unwrap();
    assert_eq!(generation["effective_configured_capacity"], 2);
    assert!(
        !dir.path()
            .join("graph_prefill_status-phase-0.json")
            .exists(),
        "final boundary is still pending"
    );
    let mut finished = false;
    for step in 1..=5 {
        let now = 1 + 5 * step;
        clock.advance_to(now);
        heartbeat(&mut ends[0], 0, now).await;
        if let std::task::Poll::Ready(result) = futures::poll!(&mut run) {
            result.unwrap();
            finished = true;
            break;
        }
    }
    assert!(finished);
    drop(run);
    let final_status: serde_json::Value = serde_json::from_slice(
        &std::fs::read(dir.path().join("graph_prefill_status-phase-0.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(final_status["effective_configured_capacity"], 1);
    assert_eq!(final_status["floor_applied"], false);
    assert_eq!(
        final_status["evicted_worker_group_ids"],
        serde_json::json!([1])
    );
    assert_eq!(
        final_status["capacity_scope"],
        "surviving_worker_groups_at_phase_finalization"
    );
    assert_eq!(
        std::fs::read(generation_path).unwrap(),
        before,
        "historical generation is never rewritten"
    );
}

#[tokio::test]
async fn graph_eviction_retires_the_real_offered_pump_before_survivor_warmup_ack() {
    for dead in 0..2 {
        tokio::task::LocalSet::new()
            .run_until(async move {
                let live = 1 - dead;
                let (mut original, source, mut ends, clock, delivered, dropped) = rig(vec![dead]);
                let raw = original.dispatcher.sink_mut().clone();
                drop(original);
                let (sink, mut source) = super::super::transport::offered::lane(raw, source, 2);
                let dispatcher = ControllerCreditDispatcher::new(
                    ControllerCreditRouter::new(2, clock.clone()),
                    sink,
                );
                let mut issuer = ControllerCreditIssuer::new(
                    dispatcher,
                    CorpusConversationCursor::uniform(8, 1),
                    clock.clone(),
                )
                .with_graph_control()
                .unwrap()
                .with_liveness(POLICY);
                for group in 0..2 {
                    issuer
                        .apply_event(&WorkerGroupCreditFrame::new(
                            group,
                            0,
                            WorkerGroupCreditEvent::Connected {
                                worker: worker_group_worker_id(group),
                                worker_slots: 1,
                                at: Tick(1),
                            },
                        ))
                        .unwrap();
                    issuer
                        .apply_event(&WorkerGroupCreditFrame::new(
                            group,
                            1,
                            WorkerGroupCreditEvent::GraphPhaseReady {
                                worker: worker_group_worker_id(group),
                                phase: 0,
                                at: Tick(1),
                            },
                        ))
                        .unwrap();
                }
                let dir = tempfile::tempdir().unwrap();
                let phase = IssuerPhase {
                    graph_mode: Some(GraphPhaseMode::WarmupDirective),
                    graph_artifact_dir: Some(dir.path().to_owned()),
                    ..IssuerPhase::default()
                };
                let mut begin = Box::pin(issuer.begin_graph_phase(&mut source, 0, &phase));
                for _ in 0..4 {
                    assert!(futures::poll!(&mut begin).is_pending());
                    tokio::task::yield_now().await;
                }
                assert_eq!(delivered.borrow().len(), 1);
                assert_eq!(delivered.borrow()[0].0, live);
                for step in 1..=5 {
                    let now = 1 + 5 * step;
                    clock.advance_to(now);
                    heartbeat(&mut ends[live as usize], live, now).await;
                    assert!(futures::poll!(&mut begin).is_pending());
                    tokio::task::yield_now().await;
                }
                assert_eq!(
                    dropped.get(),
                    1,
                    "absorbing issuer eviction must reach the actual inner pump cursor"
                );
                ends[live as usize]
                    .send(&WorkerGroupCreditEvent::GraphWarmupCompleted {
                        worker: worker_group_worker_id(live),
                        phase: 0,
                        successful: true,
                        at: Tick(clock.now_ns() as u64),
                    })
                    .await
                    .unwrap();
                assert!(matches!(
                    futures::poll!(&mut begin),
                    std::task::Poll::Ready(Ok(true))
                ));
                drop(begin);
                assert!(
                    source.submission_failure().is_none(),
                    "deliberate retirement is not a new global failure"
                );
                assert_eq!(issuer.outcome.idle_evicted_worker_groups, [dead]);
            })
            .await;
    }
}

#[tokio::test]
async fn graph_submission_fails_for_live_delivery_error_unexcused_loss_and_all_lost() {
    let (mut issuer, mut source, _ends, _, _, _) = rig(vec![]);
    issuer.dispatcher.sink_mut().fail = true;
    let sends = issuer.dispatcher.graph_phase_start_cursors(0).unwrap();
    assert!(
        issuer
            .submit_graph_directives(&mut source, sends)
            .await
            .unwrap_err()
            .to_string()
            .contains("injected live directive failure")
    );

    let (mut issuer, mut source, _ends, _, _, _) = rig(vec![]);
    let sends = issuer.dispatcher.graph_phase_start_cursors(0).unwrap();
    issuer
        .dispatcher
        .router_mut()
        .replace_worker_group_incarnation(0)
        .unwrap();
    assert!(
        issuer
            .submit_graph_directives(&mut source, sends)
            .await
            .unwrap_err()
            .to_string()
            .contains("authority or frontier")
    );

    let (mut issuer, mut source, _ends, clock, _, dropped) = rig(vec![0, 1]);
    let sends = issuer.dispatcher.graph_phase_start_cursors(0).unwrap();
    let mut operation = Box::pin(issuer.submit_graph_directives(&mut source, sends));
    assert!(futures::poll!(&mut operation).is_pending());
    for step in 1..=3 {
        clock.advance_to(1 + 5 * step);
        assert!(futures::poll!(&mut operation).is_pending());
    }
    clock.advance_to(21);
    assert!(
        matches!(futures::poll!(&mut operation), std::task::Poll::Ready(Err(CreditIssuerError::Actuator(message))) if message.contains("no worker groups remain"))
    );
    drop(operation);
    assert_eq!(dropped.get(), 2);
}

pub(crate) async fn warmup_metrics_wait_with_loss(
    on_notice: impl FnOnce(
        &crate::distributed::phaser::Phaser,
        super::super::activation::IssuerEvictionNotice,
    ),
) {
    use crate::distributed::phaser::{PhaseTransition, Phaser};
    let (issuer, mut source, mut ends, clock, _, _) = rig(vec![]);
    let phaser = Phaser::with_planned_membership(2);
    phaser.advance(PhaseTransition::Started);
    let (tx, mut notices) = tokio::sync::mpsc::unbounded_channel();
    let mut issuer = issuer
        .with_warmup_metrics_barrier(phaser.subscribe())
        .with_eviction_notifications(tx);
    let phase = IssuerPhase {
        name: "warmup".into(),
        is_warmup: true,
        graph_mode: Some(GraphPhaseMode::WarmupDirective),
        ..IssuerPhase::default()
    };
    let mut wait = Box::pin(issuer.await_warmup_metrics_barrier(&mut source, &phase));
    assert!(
        futures::poll!(&mut wait).is_pending(),
        "loss happens only after entering the gate wait"
    );
    for step in 1..=5 {
        let now = 1 + 5 * step;
        clock.advance_to(now);
        heartbeat(&mut ends[0], 0, now).await;
        assert!(
            futures::poll!(&mut wait).is_pending(),
            "eviction alone cannot fabricate metrics completion"
        );
    }
    let notice = notices
        .try_recv()
        .expect("issuer must notify collection while the metrics gate is still pending");
    assert_eq!(notice.worker_group_id, 1);
    assert!(notices.try_recv().is_err());
    on_notice(&phaser, notice);
    assert!(matches!(
        futures::poll!(&mut wait),
        std::task::Poll::Ready(Ok(()))
    ));
    drop(wait);
    assert!(issuer.warmup_metrics_subscription.is_some());
    assert_eq!(issuer.next_dispatch_ordinal, 0);
}

pub(crate) async fn ordinary_idle_rejoin_outcome() -> IssuerOutcome {
    let (mut issuer, mut source, _ends, clock, delivered, _) = rig(vec![]);
    issuer.graph_control = None;
    issuer.graph_run = false;
    let (tx, mut notices) = tokio::sync::mpsc::unbounded_channel();
    issuer = issuer.with_eviction_notifications(tx);
    for step in 1..=5 {
        let now = 1 + 5 * step;
        clock.advance_to(now);
        issuer
            .apply_event(&WorkerGroupCreditFrame::new(
                0,
                step as u64 + 2,
                WorkerGroupCreditEvent::Pong {
                    worker: worker_group_worker_id(0),
                    ping_at: Tick(0),
                    at: Tick(now as u64),
                },
            ))
            .unwrap();
        issuer.sweep_stale_worker_groups(POLICY).unwrap();
    }
    assert_eq!(issuer.outcome.idle_evicted_worker_groups, [1]);
    assert!(
        notices.try_recv().is_err(),
        "ordinary idle rejoin must not race absorbing collector exclusion"
    );
    // A genuine phase boundary fired while this identity was absent. The
    // returning same process or fresh successor must catch up before placement.
    issuer.complete_phase(&mut source, 0).await.unwrap();
    issuer
        .apply_event(&WorkerGroupCreditFrame::new(
            1,
            2,
            WorkerGroupCreditEvent::Connected {
                worker: worker_group_worker_id(1),
                worker_slots: 1,
                at: Tick(clock.now_ns() as u64),
            },
        ))
        .unwrap();
    assert!(issuer.outcome.idle_evicted_worker_groups.is_empty());
    assert!(issuer.dispatcher.router().is_registered(1));
    assert_eq!(
        issuer
            .pending_boundary_replays
            .iter()
            .copied()
            .collect::<Vec<_>>(),
        [1]
    );
    issuer
        .replay_missed_phase_boundaries(&mut source)
        .await
        .unwrap();
    assert!(matches!(
        delivered.borrow().last(),
        Some((1, ControllerCreditCommand::PhaseComplete { phase: 0 }))
    ));
    for (group, dispatchable) in [(0, false), (1, true)] {
        issuer
            .apply_event(&WorkerGroupCreditFrame::new(
                group,
                20,
                WorkerGroupCreditEvent::Dispatchable {
                    worker: worker_group_worker_id(group),
                    dispatchable,
                    at: Tick(clock.now_ns() as u64),
                },
            ))
            .unwrap();
    }
    let planned = issuer
        .cursor
        .next_credit(CursorAdmission::ANY)
        .unwrap()
        .unwrap();
    let issue = IssueCredit {
        cache_bust: planned.cache_bust,
        x_correlation_id: planned.x_correlation_id,
        parent_correlation_id: None,
        conversation_index: planned.conversation_index,
        turn_index: planned.turn_index,
        is_final_turn: planned.is_final_turn,
        has_forks: false,
        dispatch_ordinal: 0,
        phase_credit_index: 0,
        no_request: false,
        agentic: None,
        graph_loop: None,
    };
    let placement = issuer.dispatcher.issue(&issue).await.unwrap().unwrap();
    assert_eq!(
        placement.worker_group_id, 1,
        "the recovered member receives real placement"
    );
    issuer.outcome.placements.insert(1, 1);
    assert!(notices.try_recv().is_err());
    issuer.outcome.clone()
}

#[tokio::test]
async fn ordinary_idle_rejoin_during_boundary_submission_receives_that_boundary_before_work() {
    let (mut issuer, mut source, mut ends, clock, delivered, _) = rig(vec![0]);
    issuer.graph_control = None;
    issuer.graph_run = false;
    issuer.dispatcher.sink_mut().hold_boundaries_only = true;
    let release = issuer.dispatcher.sink_mut().release.clone();
    for step in 1..=5 {
        let now = 1 + 5 * step;
        clock.advance_to(now);
        issuer
            .apply_event(&WorkerGroupCreditFrame::new(
                0,
                step as u64 + 2,
                WorkerGroupCreditEvent::Pong {
                    worker: worker_group_worker_id(0),
                    ping_at: Tick(0),
                    at: Tick(now as u64),
                },
            ))
            .unwrap();
        issuer.sweep_stale_worker_groups(POLICY).unwrap();
    }
    assert_eq!(issuer.outcome.idle_evicted_worker_groups, [1]);
    let mut boundary = Box::pin(issuer.complete_phase(&mut source, 0));
    assert!(futures::poll!(&mut boundary).is_pending());
    ends[1]
        .send(&WorkerGroupCreditEvent::Connected {
            worker: worker_group_worker_id(1),
            worker_slots: 1,
            at: Tick(clock.now_ns() as u64),
        })
        .await
        .unwrap();
    assert!(futures::poll!(&mut boundary).is_pending());
    release.set(true);
    assert!(matches!(
        futures::poll!(&mut boundary),
        std::task::Poll::Ready(Ok(()))
    ));
    drop(boundary);
    assert_eq!(issuer.phase_boundaries_fired, 1);
    assert!(issuer.pending_boundary_replays.is_empty());
    assert!(issuer.outcome.idle_evicted_worker_groups.is_empty());
    let seen = delivered.borrow();
    assert_eq!(seen.len(), 2);
    assert!(matches!(
        seen[0],
        (0, ControllerCreditCommand::PhaseComplete { phase: 0 })
    ));
    assert!(matches!(
        seen[1],
        (1, ControllerCreditCommand::PhaseComplete { phase: 0 })
    ));
}

pub(crate) async fn ordinary_warmup_cohort_loss(
    mut on_notice: impl FnMut(
        &crate::distributed::phaser::Phaser,
        super::super::activation::IssuerEvictionNotice,
        bool,
    ),
) {
    use crate::distributed::phaser::{PhaseTransition, Phaser};
    for completing in [false, true] {
        let (mut issuer, mut source, mut ends, clock, _, _) = rig(vec![]);
        issuer.graph_control = None;
        issuer.graph_run = false;
        let phaser = Phaser::with_planned_membership(2);
        phaser.advance(PhaseTransition::Started);
        let (tx, mut notices) = tokio::sync::mpsc::unbounded_channel();
        issuer = issuer
            .with_warmup_metrics_barrier(phaser.subscribe())
            .with_eviction_notifications(tx);
        let phase = IssuerPhase {
            name: "warmup".into(),
            is_warmup: true,
            ..Default::default()
        };
        issuer
            .enroll_warmup_metrics_cohort(&mut source, 0, &phase)
            .unwrap();
        assert_eq!(
            issuer.warmup_metrics_cohort,
            Some(0),
            "enrolled before PhaseStarted/START"
        );
        issuer.next_sweep_at_ns = Some(6);
        if completing {
            let mut wait = Box::pin(issuer.await_warmup_metrics_barrier(&mut source, &phase));
            for step in 1..=5 {
                let now = 1 + 5 * step;
                clock.advance_to(now);
                heartbeat(&mut ends[0], 0, now).await;
                assert!(futures::poll!(&mut wait).is_pending());
            }
            let notice = notices
                .try_recv()
                .expect("completion wait must publish confirmed loss");
            assert_eq!(
                (notice.worker_group_id, notice.placed, notice.is_idle),
                (1, 0, false)
            );
            on_notice(&phaser, notice, true);
            assert!(matches!(
                futures::poll!(&mut wait),
                std::task::Poll::Ready(Ok(()))
            ));
            drop(wait);
            assert!(issuer.warmup_metrics_subscription.is_some());
            assert_eq!(issuer.warmup_metrics_cohort, None);
        } else {
            // START has no completion-wait future yet. This is the actual
            // event service run_agentic drives before PhaseStarted.
            for step in 1..=5 {
                let now = 1 + 5 * step;
                clock.advance_to(now);
                heartbeat(&mut ends[0], 0, now).await;
                issuer.service_one_event(&mut source, 0).await.unwrap();
            }
            let notice = notices
                .try_recv()
                .expect("START wait must publish confirmed loss");
            assert_eq!(
                (notice.worker_group_id, notice.placed, notice.is_idle),
                (1, 0, false)
            );
            on_notice(&phaser, notice, false);
        }
        assert_eq!(issuer.outcome.evicted_worker_groups, [1]);
        assert!(issuer.outcome.idle_evicted_worker_groups.is_empty());
        issuer
            .apply_event(&WorkerGroupCreditFrame::new(
                1,
                100,
                WorkerGroupCreditEvent::Connected {
                    worker: worker_group_worker_id(1),
                    worker_slots: 1,
                    at: Tick(clock.now_ns() as u64),
                },
            ))
            .unwrap();
        assert!(
            !issuer.dispatcher.router().is_registered(1),
            "post-cutover identity cannot restore excluded metrics"
        );
    }
}

#[tokio::test]
async fn pacing_confirmation_reconciles_victim_liveness_behind_another_peers_frame() {
    use aiperf_workloads::routing::events::CreditHeartbeatEvent;

    for (proves_liveness, reconnects) in [(false, false), (true, false), (true, true)] {
        let (mut issuer, mut source, mut ends, clock, _, _) = rig(vec![]);
        issuer.next_sweep_at_ns = Some(6);
        for now in [6, 11, 16] {
            clock.advance_to(now);
            heartbeat(&mut ends[0], 0, now).await;
            assert!(issuer.sweep_if_due(&mut source, POLICY).unwrap());
        }
        assert!(issuer.dispatcher.router().is_registered(1));
        clock.advance_to(21);
        // The first ready frame belongs to the other peer. A one-frame poll
        // before confirmation would still miss the victim's queued proof.
        heartbeat(&mut ends[0], 0, 21).await;
        if reconnects {
            ends[1]
                .send(&WorkerGroupCreditEvent::Connected {
                    worker: worker_group_worker_id(1),
                    worker_slots: 1,
                    at: Tick(21),
                })
                .await
                .unwrap();
        }
        if proves_liveness {
            // Connected alone does not refresh an existing staleness baseline.
            ends[1]
                .send(&WorkerGroupCreditEvent::Heartbeat(CreditHeartbeatEvent {
                    worker: worker_group_worker_id(1),
                    credit: CreditId(0),
                    at: Tick(21),
                }))
                .await
                .unwrap();
        }
        // Even an already-due pacing target checks the shared sweep boundary.
        issuer.pace_until(&mut source, 21).await.unwrap();
        assert_eq!(issuer.dispatcher.router().is_registered(1), proves_liveness);
        assert_eq!(issuer.next_sweep_at_ns, Some(26));
        assert!(issuer.dispatcher.router().is_registered(0));
        assert!(source.take_ready_snapshot().is_empty());
    }
}

#[tokio::test]
async fn ordinary_warmup_cohort_prioritizes_queued_preconfirmation_return_and_promotes_only_absence()
 {
    use crate::distributed::phaser::Phaser;
    let (mut issuer, mut source, mut ends, clock, _, _) = rig(vec![]);
    issuer.graph_control = None;
    issuer.graph_run = false;
    let phaser = Phaser::with_planned_membership(2);
    let (tx, mut notices) = tokio::sync::mpsc::unbounded_channel();
    issuer = issuer
        .with_warmup_metrics_barrier(phaser.subscribe())
        .with_eviction_notifications(tx);
    let phase = IssuerPhase {
        name: "warmup".into(),
        is_warmup: true,
        ..Default::default()
    };
    issuer
        .enroll_warmup_metrics_cohort(&mut source, 0, &phase)
        .unwrap();
    issuer.next_sweep_at_ns = Some(6);
    for step in 1..=3 {
        let now = 1 + step * 5;
        clock.advance_to(now);
        heartbeat(&mut ends[0], 0, now).await;
        issuer.service_one_event(&mut source, 0).await.unwrap();
    }
    clock.advance_to(21);
    ends[1]
        .send(&WorkerGroupCreditEvent::Connected {
            worker: worker_group_worker_id(1),
            worker_slots: 1,
            at: Tick(21),
        })
        .await
        .unwrap();
    // A queued return reconciles only with liveness proof: `Connected`
    // (re)registers but never refreshes the staleness baseline — only
    // heartbeat-family events do — so the return must carry one to survive
    // the confirmation sweep at the same tick.
    heartbeat(&mut ends[1], 1, 21).await;
    heartbeat(&mut ends[0], 0, 21).await;
    issuer.service_one_event(&mut source, 0).await.unwrap();
    assert!(notices.try_recv().is_err());
    assert!(issuer.dispatcher.router().is_registered(1));
    // A later genuine two-observation absence is terminal in this cohort.
    for step in 5..=9 {
        let now = 1 + step * 5;
        clock.advance_to(now);
        heartbeat(&mut ends[0], 0, now).await;
        issuer.service_one_event(&mut source, 0).await.unwrap();
    }
    assert_eq!(notices.try_recv().unwrap().worker_group_id, 1);
    assert_eq!(issuer.outcome.evicted_worker_groups, [1]);
}

#[tokio::test]
async fn warmup_enrollment_reconciles_old_idle_and_queued_return_without_run_wide_fencing() {
    use crate::distributed::phaser::Phaser;
    for returns in [false, true] {
        let (mut issuer, mut source, mut ends, clock, _, _) = rig(vec![]);
        issuer.graph_control = None;
        issuer.graph_run = false;
        for step in 1..=5 {
            let now = 1 + step * 5;
            clock.advance_to(now);
            issuer
                .apply_event(&WorkerGroupCreditFrame::new(
                    0,
                    step as u64 + 2,
                    WorkerGroupCreditEvent::Dispatchable {
                        worker: worker_group_worker_id(0),
                        dispatchable: true,
                        at: Tick(now as u64),
                    },
                ))
                .unwrap();
            issuer.sweep_stale_worker_groups(POLICY).unwrap();
        }
        assert_eq!(issuer.outcome.idle_evicted_worker_groups, [1]);
        let phaser = Phaser::with_planned_membership(2);
        let (tx, mut notices) = tokio::sync::mpsc::unbounded_channel();
        issuer = issuer
            .with_warmup_metrics_barrier(phaser.subscribe())
            .with_eviction_notifications(tx);
        if returns {
            ends[1]
                .send(&WorkerGroupCreditEvent::Connected {
                    worker: worker_group_worker_id(1),
                    worker_slots: 1,
                    at: Tick(clock.now_ns() as u64),
                })
                .await
                .unwrap();
        }
        let warmup = IssuerPhase {
            is_warmup: true,
            name: "typed-warmup".into(),
            ..Default::default()
        };
        issuer
            .enroll_warmup_metrics_cohort(&mut source, 0, &warmup)
            .unwrap();
        assert!(issuer.outcome.idle_evicted_worker_groups.is_empty());
        if returns {
            assert!(notices.try_recv().is_err());
            assert!(issuer.dispatcher.router().is_registered(1));
        } else {
            let notice = notices.try_recv().unwrap();
            assert_eq!(notice.worker_group_id, 1);
            assert!(!notice.is_idle);
            assert_eq!(issuer.outcome.evicted_worker_groups, [1]);
        }
        // A server-metrics subscription is not a run-wide fencing license.
        let profiling = IssuerPhase {
            is_warmup: false,
            ..Default::default()
        };
        issuer
            .enroll_warmup_metrics_cohort(&mut source, 1, &profiling)
            .unwrap();
        assert_eq!(issuer.warmup_metrics_cohort, None);
    }
}

struct OrdinaryRig<S: CreditCommandSink, E: CreditEventSource> {
    issuer: ControllerCreditIssuer<S, CorpusConversationCursor>,
    source: E,
    ends: Vec<LoopbackWorkerGroupCredits>,
    clock: Rc<SimClock>,
    delivered: Deliveries,
    dropped: Rc<Cell<usize>>,
    release: ReleaseGate,
}

async fn ordinary_park_scenario<S: CreditCommandSink, E: CreditEventSource>(
    mut rig: OrdinaryRig<S, E>,
    dead: u32,
    returns: bool,
    sustain: bool,
) {
    let live = 1 - dead;
    let mut boundary: Pin<Box<dyn Future<Output = Result<(), CreditIssuerError>> + '_>> = if sustain
    {
        Box::pin(rig.issuer.broadcast_adaptive_sustain(&mut rig.source, 0))
    } else {
        Box::pin(rig.issuer.complete_phase(&mut rig.source, 0))
    };
    assert!(futures::poll!(&mut boundary).is_pending());
    tokio::task::yield_now().await;
    assert!(futures::poll!(&mut boundary).is_pending());
    // Cancel the outer wait while both identities are live: its original
    // cursors, including the actual offered pump, must remain issuer-owned.
    drop(boundary);
    assert_eq!(rig.dropped.get(), 0);
    let mut boundary = Box::pin(rig.issuer.replay_missed_phase_boundaries(&mut rig.source));
    let mut finished = false;
    for step in 1..=6 {
        let now = 1 + 5 * step;
        rig.clock.advance_to(now);
        heartbeat(&mut rig.ends[live as usize], live, now).await;
        tokio::task::yield_now().await;
        if let std::task::Poll::Ready(result) = futures::poll!(&mut boundary) {
            result.unwrap();
            finished = true;
            break;
        }
    }
    assert!(finished, "silent peer cannot hold survivor phase progress");
    drop(boundary);
    assert_eq!(
        rig.dropped.get(),
        0,
        "recoverable parking is not cancellation"
    );
    assert_eq!(rig.issuer.outcome.idle_evicted_worker_groups, [dead]);
    assert!(rig.issuer.ordinary_controls.contains_key(&dead));
    assert!(
        rig.delivered
            .borrow()
            .iter()
            .any(|(group, command)| *group == live
                && if sustain {
                    matches!(
                        command,
                        ControllerCreditCommand::AdaptiveSustain { phase: 0 }
                    )
                } else {
                    matches!(command, ControllerCreditCommand::PhaseComplete { phase: 0 })
                })
    );
    // The survivor crosses another boundary while the original dead-peer
    // prefix remains owned. No new cursor is framed for the absent member.
    rig.issuer
        .complete_phase(&mut rig.source, u32::from(!sustain))
        .await
        .unwrap();
    if returns {
        rig.ends[dead as usize]
            .send(&WorkerGroupCreditEvent::Connected {
                worker: worker_group_worker_id(dead),
                worker_slots: 1,
                at: Tick(rig.clock.now_ns() as u64),
            })
            .await
            .unwrap();
        let mut catching_up = Box::pin(rig.issuer.replay_missed_phase_boundaries(&mut rig.source));
        assert!(futures::poll!(&mut catching_up).is_pending());
        let start = rig.clock.now_ns();
        let mut parked_again = false;
        for step in 1..=6 {
            let now = start + step * 5;
            rig.clock.advance_to(now);
            heartbeat(&mut rig.ends[live as usize], live, now).await;
            tokio::task::yield_now().await;
            if let std::task::Poll::Ready(result) = futures::poll!(&mut catching_up) {
                result.unwrap();
                parked_again = true;
                break;
            }
        }
        assert!(
            parked_again,
            "re-idle reparks the original prefix without trapping survivors"
        );
        drop(catching_up);
        assert_eq!(rig.dropped.get(), 0);
        rig.ends[dead as usize]
            .send(&WorkerGroupCreditEvent::Connected {
                worker: worker_group_worker_id(dead),
                worker_slots: 1,
                at: Tick(rig.clock.now_ns() as u64),
            })
            .await
            .unwrap();
        // This is the final queued-return race: finalization must observe the
        // already-ready Connected before deciding permanent idle exclusion.
        let mut finalizing = Box::pin(rig.issuer.finalize_ordinary_controls(&mut rig.source));
        assert!(futures::poll!(&mut finalizing).is_pending());
        assert_eq!(rig.dropped.get(), 0);
        rig.release.set(true);
        let mut done = false;
        for _ in 0..8 {
            tokio::task::yield_now().await;
            if let std::task::Poll::Ready(result) = futures::poll!(&mut finalizing) {
                result.unwrap();
                done = true;
                break;
            }
        }
        assert!(done);
        drop(finalizing);
        assert!(rig.issuer.outcome.idle_evicted_worker_groups.is_empty());
        assert!(rig.issuer.dispatcher.router().is_registered(dead));
        let phases: Vec<_> = rig
            .delivered
            .borrow()
            .iter()
            .filter_map(|(group, command)| {
                if *group == dead
                    && let ControllerCreditCommand::PhaseComplete { phase } = command
                {
                    Some(*phase)
                } else {
                    None
                }
            })
            .collect();
        assert_eq!(
            phases,
            if sustain {
                vec![0, 0]
            } else {
                vec![0, 0, 1, 0, 1]
            },
            "original FIFO prefix precedes duplicate-safe catch-up"
        );
        if sustain {
            assert!(matches!(
                rig.delivered
                    .borrow()
                    .iter()
                    .find(|(group, _)| *group == dead),
                Some((_, ControllerCreditCommand::AdaptiveSustain { phase: 0 }))
            ));
        }
        for (group, dispatchable) in [(live, false), (dead, true)] {
            rig.issuer
                .apply_event(&WorkerGroupCreditFrame::new(
                    group,
                    100,
                    WorkerGroupCreditEvent::Dispatchable {
                        worker: worker_group_worker_id(group),
                        dispatchable,
                        at: Tick(rig.clock.now_ns() as u64),
                    },
                ))
                .unwrap();
        }
        let planned = rig
            .issuer
            .cursor
            .next_credit(CursorAdmission::ANY)
            .unwrap()
            .unwrap();
        let issue = IssueCredit {
            cache_bust: planned.cache_bust,
            x_correlation_id: planned.x_correlation_id,
            parent_correlation_id: None,
            conversation_index: planned.conversation_index,
            turn_index: planned.turn_index,
            is_final_turn: planned.is_final_turn,
            has_forks: false,
            dispatch_ordinal: 0,
            phase_credit_index: 0,
            no_request: false,
            agentic: None,
            graph_loop: None,
        };
        let placement = rig.issuer.dispatcher.issue(&issue).await.unwrap().unwrap();
        assert_eq!(placement.worker_group_id, dead);
        // Offered credit acceptance precedes actual pump submission; let that
        // real owner run, then inspect the command after every original/replay.
        tokio::task::yield_now().await;
        assert!(
            matches!(rig.delivered.borrow().last(), Some((group, ControllerCreditCommand::Credit(_))) if *group == dead)
        );
    } else {
        rig.issuer
            .finalize_ordinary_controls(&mut rig.source)
            .await
            .unwrap();
        tokio::task::yield_now().await;
        assert_eq!(rig.dropped.get(), 1, "final fence reaches the actual owner");
        assert!(rig.issuer.ordinary_controls.is_empty());
        rig.issuer
            .apply_event(&WorkerGroupCreditFrame::new(
                dead,
                50,
                WorkerGroupCreditEvent::Connected {
                    worker: worker_group_worker_id(dead),
                    worker_slots: 1,
                    at: Tick(rig.clock.now_ns() as u64),
                },
            ))
            .unwrap();
        assert!(
            !rig.issuer.dispatcher.router().is_registered(dead),
            "post-fence return is refused"
        );
    }
}

/// recv stays ready forever, but the captured ingress frontier is finite.
struct ContinuousIngress {
    frames: Vec<WorkerGroupCreditFrame>,
    snapshots: usize,
    recv_polls: usize,
}

#[async_trait::async_trait(?Send)]
impl CreditEventSource for ContinuousIngress {
    fn take_ready_snapshot(&mut self) -> Vec<Result<WorkerGroupCreditFrame, CreditTransportError>> {
        self.snapshots += 1;
        std::mem::take(&mut self.frames)
            .into_iter()
            .map(Ok)
            .collect()
    }

    async fn recv(&mut self) -> Result<Option<WorkerGroupCreditFrame>, CreditTransportError> {
        self.recv_polls += 1;
        assert!(
            self.recv_polls < 1024,
            "reconciliation chased continuous ingress"
        );
        if !self.frames.is_empty() {
            return Ok(Some(self.frames.remove(0)));
        }
        Ok(Some(WorkerGroupCreditFrame::new(
            0,
            1000 + self.recv_polls as u64,
            WorkerGroupCreditEvent::Dispatchable {
                worker: worker_group_worker_id(0),
                dispatchable: true,
                at: Tick(1),
            },
        )))
    }
}

#[test]
fn one_finite_frontier_reconciles_registration_beyond_an_event_quantum_before_fencing() {
    let (mut issuer, _, _ends, _, _, _) = rig(vec![1]);
    issuer.graph_run = false;
    issuer.graph_control = None;
    issuer
        .dispatcher
        .router_mut()
        .replace_worker_group_incarnation(1)
        .unwrap();
    issuer.outcome.idle_evicted_worker_groups.push(1);
    let mut frames = (2..132)
        .map(|sequence| {
            WorkerGroupCreditFrame::new(
                0,
                sequence,
                WorkerGroupCreditEvent::Dispatchable {
                    worker: worker_group_worker_id(0),
                    dispatchable: true,
                    at: Tick(1),
                },
            )
        })
        .collect::<Vec<_>>();
    frames.push(WorkerGroupCreditFrame::new(
        1,
        0,
        WorkerGroupCreditEvent::Connected {
            worker: worker_group_worker_id(1),
            worker_slots: 1,
            at: Tick(1),
        },
    ));
    let mut source = ContinuousIngress {
        frames,
        snapshots: 0,
        recv_polls: 0,
    };
    issuer.drain_ready_credit_events(&mut source).unwrap();
    issuer.fence_absent_ordinary_controls().unwrap();
    assert_eq!(source.snapshots, 1);
    assert_eq!(source.recv_polls, 0);
    assert!(source.frames.is_empty());
    assert!(issuer.dispatcher.router().is_registered(1));
    assert!(issuer.outcome.idle_evicted_worker_groups.is_empty());
}

/// Like the native timer backends, dropping this sleep disarms its only wake.
struct DisarmingClock {
    inner: Rc<SimClock>,
    armed: RefCell<Option<(i64, std::task::Waker)>>,
}

struct ArmedSleep(Rc<DisarmingClock>);

impl Drop for ArmedSleep {
    fn drop(&mut self) {
        self.0.armed.borrow_mut().take();
    }
}

impl Clock for DisarmingClock {
    fn now_ns(&self) -> i64 {
        self.inner.now_ns()
    }

    fn sleep(self: Rc<Self>, duration_ns: i64) -> Pin<Box<dyn Future<Output = ()>>> {
        let deadline = self.now_ns().saturating_add(duration_ns);
        Box::pin(async move {
            let _armed = ArmedSleep(self.clone());
            std::future::poll_fn(|cx| {
                if self.now_ns() >= deadline {
                    std::task::Poll::Ready(())
                } else {
                    *self.armed.borrow_mut() = Some((deadline, cx.waker().clone()));
                    std::task::Poll::Pending
                }
            })
            .await;
        })
    }

    fn is_virtual(&self) -> bool {
        true
    }

    fn drive(
        self: Rc<Self>,
        body: Pin<Box<dyn Future<Output = ()> + '_>>,
    ) -> aiperf_core::clock::RunOutcome {
        aiperf_core::clock::drive_local(body)
    }
}

#[test]
fn ordinary_pending_controls_retain_the_only_sweep_wake_without_manual_repolls() {
    use futures::task::LocalSpawnExt;
    for sustain in [false, true] {
        let (mut issuer, mut source, ends, inner, _, _) = rig(vec![0]);
        issuer.graph_run = false;
        issuer.graph_control = None;
        let clock = Rc::new(DisarmingClock {
            inner,
            armed: RefCell::new(None),
        });
        issuer.clock = clock.clone();
        let done = Rc::new(Cell::new(false));
        let finished = done.clone();
        let mut executor = futures::executor::LocalPool::new();
        executor
            .spawner()
            .spawn_local(async move {
                // Keep the lane open, with no traffic or incidental wakes.
                let _ends = ends;
                if sustain {
                    issuer
                        .broadcast_adaptive_sustain(&mut source, 0)
                        .await
                        .unwrap();
                } else {
                    issuer.complete_phase(&mut source, 0).await.unwrap();
                }
                assert_eq!(issuer.outcome.idle_evicted_worker_groups, [0, 1]);
                assert!(issuer.ordinary_controls.contains_key(&0));
                finished.set(true);
            })
            .unwrap();
        executor.run_until_stalled();
        assert!(
            clock.armed.borrow().is_some(),
            "Pending must retain its timer"
        );
        for now in [6, 11, 16, 21, 26] {
            clock.inner.advance_to(now);
            let wake = clock.armed.borrow_mut().take();
            if let Some((deadline, wake)) = wake {
                assert!(now >= deadline);
                wake.wake();
            }
            // LocalPool polls only scheduled tasks, never the parked future.
            executor.run_until_stalled();
            if done.get() {
                break;
            }
        }
        assert!(
            done.get(),
            "timer wakes alone must finish the idle disposition"
        );
    }
}

struct SignalledFailure {
    signal: Rc<tokio::sync::Notify>,
    failed: Rc<Cell<bool>>,
}

#[async_trait::async_trait(?Send)]
impl CreditEventSource for SignalledFailure {
    fn take_ready_snapshot(&mut self) -> Vec<Result<WorkerGroupCreditFrame, CreditTransportError>> {
        if self.failed.get() {
            vec![Err(CreditTransportError::Io("signalled failure".into()))]
        } else {
            Vec::new()
        }
    }

    async fn recv(&mut self) -> Result<Option<WorkerGroupCreditFrame>, CreditTransportError> {
        let notified = self.signal.notified();
        if !self.failed.get() {
            notified.await;
        }
        Err(CreditTransportError::Io("signalled failure".into()))
    }
}

#[test]
fn snapshot_failure_aborts_final_disposition_before_the_absence_fence() {
    use futures::FutureExt;
    let (mut issuer, _, _ends, _, _, _) = rig(vec![1]);
    issuer.graph_run = false;
    issuer.graph_control = None;
    issuer
        .dispatcher
        .router_mut()
        .replace_worker_group_incarnation(1)
        .unwrap();
    issuer.outcome.idle_evicted_worker_groups.push(1);
    let mut source = SignalledFailure {
        signal: Rc::new(tokio::sync::Notify::new()),
        failed: Rc::new(Cell::new(true)),
    };
    let result = issuer
        .finalize_ordinary_controls(&mut source)
        .now_or_never()
        .expect("snapshot failure is synchronous");
    assert!(matches!(result, Err(CreditIssuerError::Transport(_))));
    issuer
        .apply_event(&WorkerGroupCreditFrame::new(
            1,
            0,
            WorkerGroupCreditEvent::Connected {
                worker: worker_group_worker_id(1),
                worker_slots: 1,
                at: Tick(1),
            },
        ))
        .unwrap();
    assert!(issuer.dispatcher.router().is_registered(1));
}

#[test]
fn ordinary_controls_and_retained_receive_each_wake_without_liveness_or_manual_repolls() {
    use futures::task::LocalSpawnExt;
    for event_wake in [false, true] {
        let (mut issuer, _, ends, _, _, _) = rig(vec![0]);
        issuer.graph_run = false;
        issuer.graph_control = None;
        issuer.liveness = None;
        let release = issuer.dispatcher.sink_mut().release.clone();
        let signal = Rc::new(tokio::sync::Notify::new());
        let failed = Rc::new(Cell::new(false));
        let mut source = SignalledFailure {
            signal: signal.clone(),
            failed: failed.clone(),
        };
        let done = Rc::new(Cell::new(None));
        let finished = done.clone();
        let mut executor = futures::executor::LocalPool::new();
        executor
            .spawner()
            .spawn_local(async move {
                let _ends = ends;
                let result = issuer.complete_phase(&mut source, 0).await;
                if event_wake {
                    assert!(matches!(
                        &result,
                        Err(CreditIssuerError::Transport(CreditTransportError::Io(message)))
                            if message == "signalled failure"
                    ));
                }
                finished.set(Some(result.is_err()));
            })
            .unwrap();
        executor.run_until_stalled();
        assert_eq!(done.get(), None);
        if event_wake {
            failed.set(true);
            // No stored permit: a dropped receive has lost this wake entirely.
            signal.notify_waiters();
        } else {
            release.set(true);
        }
        executor.run_until_stalled();
        assert_eq!(done.get(), Some(event_wake));
    }
}

#[tokio::test]
async fn ordinary_direct_controls_park_silent_peers_and_reconcile_final_queued_returns() {
    for dead in 0..2 {
        for returns in [false, true] {
            for sustain in [false, true] {
                let (mut issuer, source, ends, clock, delivered, dropped) = rig(vec![dead]);
                issuer.graph_run = false;
                issuer.graph_control = None;
                let release = issuer.dispatcher.sink_mut().release.clone();
                ordinary_park_scenario(
                    OrdinaryRig {
                        issuer,
                        source,
                        ends,
                        clock,
                        delivered,
                        dropped,
                        release,
                    },
                    dead,
                    returns,
                    sustain,
                )
                .await;
            }
        }
    }
}

#[tokio::test]
async fn ordinary_offered_controls_park_the_actual_pump_and_preserve_original_fifo() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for dead in 0..2 {
                for returns in [false, true] {
                    for sustain in [false, true] {
                        let (mut original, source, ends, clock, delivered, dropped) =
                            rig(vec![dead]);
                        let raw = original.dispatcher.sink_mut().clone();
                        let release = raw.release.clone();
                        drop(original);
                        let (sink, source) = super::super::transport::offered::lane(raw, source, 2);
                        let dispatcher = ControllerCreditDispatcher::new(
                            ControllerCreditRouter::new(2, clock.clone()),
                            sink,
                        );
                        let mut issuer = ControllerCreditIssuer::new(
                            dispatcher,
                            CorpusConversationCursor::uniform(8, 1),
                            clock.clone(),
                        )
                        .with_liveness(POLICY);
                        for group in 0..2 {
                            issuer
                                .apply_event(&WorkerGroupCreditFrame::new(
                                    group,
                                    0,
                                    WorkerGroupCreditEvent::Connected {
                                        worker: worker_group_worker_id(group),
                                        worker_slots: 1,
                                        at: Tick(1),
                                    },
                                ))
                                .unwrap();
                        }
                        ordinary_park_scenario(
                            OrdinaryRig {
                                issuer,
                                source,
                                ends,
                                clock,
                                delivered,
                                dropped,
                                release,
                            },
                            dead,
                            returns,
                            sustain,
                        )
                        .await;
                    }
                }
            }
        })
        .await;
}

#[tokio::test]
async fn recoverable_ordinary_idle_eviction_never_publishes_absorbing_exclusion() {
    let outcome = ordinary_idle_rejoin_outcome().await;
    assert!(outcome.idle_evicted_worker_groups.is_empty());
    assert_eq!(outcome.placements.get(&1), Some(&1));
}
