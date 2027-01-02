// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Task-owner teardown through the production virtual-clock pump.

use super::*;
use crate::timing::{
    DISABLED_PROGRESS_INTERVAL_NS, GracePeriod, NoopPhaseObserver, PhaseCompletionReason,
    PhaseContext, PhaseEventKind, PhaseExecution, PhaseExecutionError, PhaseReturn, PhaseSend,
    RecordingPhaseObserver, StopConfig,
};
use aiperf_core::clock::SimClock;

#[derive(Clone, Copy)]
enum Behavior {
    Complete,
    Fail,
    ParkSending,
    ParkSendingWithInflight,
    ParkReturning,
    DelayedReturn,
}

struct ExecutionFactory {
    behavior: Behavior,
    drops: Rc<Cell<usize>>,
    cancellations: Rc<Cell<usize>>,
}

impl PhaseExecutionFactory for ExecutionFactory {
    fn create(&self, _config: &PhaseConfig, context: PhaseContext) -> Rc<dyn PhaseExecution> {
        Rc::new(Execution {
            behavior: self.behavior,
            context,
            drops: self.drops.clone(),
            cancellations: self.cancellations.clone(),
        })
    }
}

struct Execution {
    behavior: Behavior,
    context: PhaseContext,
    drops: Rc<Cell<usize>>,
    cancellations: Rc<Cell<usize>>,
}

impl Drop for Execution {
    fn drop(&mut self) {
        self.drops.set(self.drops.get() + 1);
    }
}

impl PhaseExecution for Execution {
    fn execute(&self) -> LocalPhaseFuture<Result<(), PhaseExecutionError>> {
        let context = self.context.clone();
        let behavior = self.behavior;
        Box::pin(async move {
            match behavior {
                Behavior::Complete => Ok(()),
                Behavior::Fail => Err(PhaseExecutionError::new("lifecycle fixture failure")),
                Behavior::ParkSending => std::future::pending().await,
                Behavior::ParkSendingWithInflight => {
                    context
                        .record_sent(PhaseSend::single_turn_session())
                        .map_err(|error| PhaseExecutionError::new(error.to_string()))?;
                    std::future::pending().await
                }
                Behavior::ParkReturning | Behavior::DelayedReturn => {
                    context
                        .record_sent(PhaseSend::single_turn_session())
                        .map_err(|error| PhaseExecutionError::new(error.to_string()))?;
                    if matches!(behavior, Behavior::DelayedReturn) {
                        tokio::task::spawn_local(async move {
                            context.clock().sleep(10).await;
                            context.record_returned(PhaseReturn {
                                completes_session: true,
                                ..PhaseReturn::default()
                            });
                        });
                    }
                    Ok(())
                }
            }
        })
    }

    fn cancel_inflight(&self) -> LocalPhaseFuture<Result<(), PhaseExecutionError>> {
        self.cancellations.set(self.cancellations.get() + 1);
        Box::pin(async { Ok(()) })
    }
}

fn config(name: &str, kind: PhaseKind) -> PhaseConfig {
    PhaseConfig::new(name, kind, StopConfig::default())
        .with_runtime_intervals(DISABLED_PROGRESS_INTERVAL_NS, 100)
}

fn orchestrator(
    clock: Rc<SimClock>,
    configs: Vec<PhaseConfig>,
    behavior: Behavior,
    drops: Rc<Cell<usize>>,
    cancellations: Rc<Cell<usize>>,
) -> ClockPhaseOrchestrator {
    let observer: Rc<dyn PhaseObserver> = Rc::new(NoopPhaseObserver);
    let factory = Rc::new(ClockPhaseRunnerFactory::new(
        clock,
        observer.clone(),
        Rc::new(ExecutionFactory {
            behavior,
            drops,
            cancellations,
        }),
    ));
    ClockPhaseOrchestrator::new(configs, factory, observer).unwrap()
}

#[test]
fn sim_drive_releases_progress_owner_without_cancel_listener() {
    let clock = Rc::new(SimClock::new());
    let drops = Rc::new(Cell::new(0));
    let orchestrator = orchestrator(
        clock.clone(),
        vec![config("profiling", PhaseKind::Profiling)],
        Behavior::Complete,
        drops.clone(),
        Rc::new(Cell::new(0)),
    );
    let weak = Rc::downgrade(&orchestrator.inner);
    let checked = Rc::new(Cell::new(false));
    let checked_in_body = checked.clone();
    let outcome = clock.clone().drive(Box::pin(async move {
        let stats = drive_phases(orchestrator, true).await.unwrap();
        assert_eq!(stats.len(), 1);
        assert_eq!(
            drops.get(),
            1,
            "progress task must release execution before return"
        );
        assert!(weak.upgrade().is_none(), "driver releases its orchestrator");
        checked_in_body.set(true);
    }));
    assert!(!outcome.deadlocked);
    assert!(checked.get());
    assert_eq!(clock.now_ns(), 0);
    assert_eq!(
        clock.scheduled_count(),
        0,
        "teardown must need no clock event"
    );
}

#[test]
fn sim_drive_joins_armed_listener_on_success_and_error() {
    for behavior in [Behavior::Complete, Behavior::Fail] {
        let clock = Rc::new(SimClock::new());
        let drops = Rc::new(Cell::new(0));
        let orchestrator = orchestrator(
            clock.clone(),
            vec![config("profiling", PhaseKind::Profiling)],
            behavior,
            drops.clone(),
            Rc::new(Cell::new(0)),
        );
        let weak = Rc::downgrade(&orchestrator.inner);
        let checked = Rc::new(Cell::new(false));
        let checked_in_body = checked.clone();
        let outcome = clock.clone().drive(Box::pin(async move {
            let result =
                drive_phases_with_cancellation(orchestrator, true, Some(RunCancellation::new()))
                    .await;
            if matches!(behavior, Behavior::Fail) {
                let error = result.unwrap_err();
                assert!(error.to_string().contains("lifecycle fixture failure"));
            } else {
                assert_eq!(result.unwrap().len(), 1);
            }
            assert_eq!(drops.get(), 1);
            assert!(
                weak.upgrade().is_none(),
                "listener must release before driver returns"
            );
            checked_in_body.set(true);
        }));
        assert!(!outcome.deadlocked);
        assert!(checked.get());
        assert_eq!(clock.now_ns(), 0);
        assert_eq!(clock.scheduled_count(), 0);
    }
}

#[test]
fn sim_drive_external_cancel_preserves_finalization_and_releases_owners() {
    let clock = Rc::new(SimClock::new());
    let source = RunCancellation::new();
    let drops = Rc::new(Cell::new(0));
    let cancellations = Rc::new(Cell::new(0));
    let orchestrator = orchestrator(
        clock.clone(),
        vec![config("profiling", PhaseKind::Profiling)],
        Behavior::ParkSending,
        drops.clone(),
        cancellations.clone(),
    );
    let weak = Rc::downgrade(&orchestrator.inner);
    let clock_in_body = clock.clone();
    let checked = Rc::new(Cell::new(false));
    let checked_in_body = checked.clone();
    let outcome = clock.clone().drive(Box::pin(async move {
        let trigger = source.clone();
        let cancel_task = tokio::task::spawn_local(async move {
            clock_in_body.sleep(7).await;
            trigger.cancel();
        });
        let stats = drive_phases_with_cancellation(orchestrator, true, Some(source))
            .await
            .unwrap();
        // Inspect before joining the trigger: an extra scheduling turn must not
        // be the reason teardown appears complete.
        assert_eq!(drops.get(), 1);
        assert!(weak.upgrade().is_none());
        assert_eq!(cancellations.get(), 1);
        assert!(stats[0].was_cancelled);
        assert_eq!(
            stats[0].completion_reason,
            Some(PhaseCompletionReason::Cancelled)
        );
        assert_eq!(stats[0].requests_end_ns, Some(7));
        checked_in_body.set(true);
        cancel_task.await.unwrap();
    }));
    assert!(!outcome.deadlocked);
    assert!(checked.get());
    assert_eq!(clock.now_ns(), 7);
}

#[test]
fn sim_drive_duration_stop_then_external_cancel_does_not_invent_grace_expiry() {
    for grace in [GracePeriod::Finite(1_000), GracePeriod::Infinite] {
        let clock = Rc::new(SimClock::new());
        let source = RunCancellation::new();
        let observer = Rc::new(RecordingPhaseObserver::default());
        let cancellations = Rc::new(Cell::new(0));
        let mut phase = config("profiling", PhaseKind::Profiling)
            .with_grace_period(grace)
            .with_runtime_intervals(DISABLED_PROGRESS_INTERVAL_NS, 5);
        phase.stop.expected_duration_ns = Some(100);
        let factory = Rc::new(ClockPhaseRunnerFactory::new(
            clock.clone(),
            observer.clone(),
            Rc::new(ExecutionFactory {
                behavior: Behavior::ParkSendingWithInflight,
                drops: Rc::new(Cell::new(0)),
                cancellations: cancellations.clone(),
            }),
        ));
        let orchestrator =
            ClockPhaseOrchestrator::new(vec![phase], factory, observer.clone()).unwrap();
        let clock_in_body = clock.clone();
        let observer_in_body = observer.clone();
        let checked = Rc::new(Cell::new(false));
        let checked_in_body = checked.clone();
        let outcome = clock.clone().drive(Box::pin(async move {
            let trigger = source.clone();
            let observer_at_cancel = observer_in_body.clone();
            let cancellations_at_cancel = cancellations.clone();
            let cancel_task = tokio::task::spawn_local(async move {
                clock_in_body.sleep(110).await;
                let events = observer_at_cancel.events();
                let transitions = events
                    .iter()
                    .filter(|event| event.kind != PhaseEventKind::Progress)
                    .collect::<Vec<_>>();
                assert_eq!(
                    transitions.iter().map(|event| event.kind).collect::<Vec<_>>(),
                    vec![PhaseEventKind::Start, PhaseEventKind::SendingComplete],
                    "the request must still be in the return wait before external cancellation"
                );
                let sending = &transitions[1].stats;
                assert_eq!(sending.start_ns, Some(0));
                assert_eq!(sending.sent_end_ns, Some(100));
                assert_eq!(sending.requests_end_ns, None);
                assert_eq!(sending.final_requests_sent, Some(1));
                assert_eq!(sending.in_flight_requests, 1);
                assert!(sending.timeout_triggered);
                assert!(!sending.grace_period_timeout_triggered);
                assert!(!sending.was_cancelled);
                assert_eq!(cancellations_at_cancel.get(), 0);
                trigger.cancel();
            });
            // Exercise the real listener, orchestrator, runner return wait and
            // five-nanosecond drain timeout; do not mutate lifecycle state.
            let stats = drive_phases_with_cancellation(orchestrator, true, Some(source))
                .await
                .unwrap();
            assert_eq!(stats.len(), 1);
            let terminal = &stats[0];
            assert_eq!(terminal.grace_period, grace);
            assert_eq!(terminal.sent_end_ns, Some(100));
            assert_eq!(terminal.requests_end_ns, Some(115));
            assert!(terminal.timeout_triggered);
            assert!(terminal.was_cancelled);
            assert!(terminal.cancel_drain_timeout_triggered);
            assert!(terminal.forced_completion);
            assert!(
                !terminal.grace_period_timeout_triggered,
                "sending expiry and forced cleanup precede return deadline 1100 (or infinite grace): {terminal:?}"
            );
            assert_eq!(
                terminal.completion_reason,
                Some(PhaseCompletionReason::ForceCompleted)
            );
            assert_eq!(cancellations.get(), 1);

            let events = observer_in_body.events();
            let transitions = events
                .iter()
                .filter(|event| event.kind != PhaseEventKind::Progress)
                .collect::<Vec<_>>();
            assert_eq!(
                transitions.iter().map(|event| event.kind).collect::<Vec<_>>(),
                vec![
                    PhaseEventKind::Start,
                    PhaseEventKind::SendingComplete,
                    PhaseEventKind::Complete,
                ]
            );
            assert_eq!(&transitions[2].stats, terminal);
            let final_progress = events
                .iter()
                .rfind(|event| event.kind == PhaseEventKind::Progress)
                .unwrap();
            assert_eq!(&final_progress.stats, terminal);
            assert!(
                events
                    .iter()
                    .all(|event| !event.stats.grace_period_timeout_triggered)
            );
            assert_eq!(observer_in_body.completed_runs(), vec![stats]);
            checked_in_body.set(true);
            cancel_task.await.unwrap();
        }));
        assert!(!outcome.deadlocked, "{grace:?}");
        assert!(checked.get(), "{grace:?}");
        assert_eq!(clock.now_ns(), 115, "{grace:?}");
    }
}

#[test]
fn sim_drive_forced_listener_can_finish_before_phase_teardown() {
    let clock = Rc::new(SimClock::new());
    let source = RunCancellation::new();
    let drops = Rc::new(Cell::new(0));
    let cancellations = Rc::new(Cell::new(0));
    let orchestrator = orchestrator(
        clock.clone(),
        vec![config("profiling", PhaseKind::Profiling).with_grace_period(GracePeriod::Infinite)],
        Behavior::ParkReturning,
        drops.clone(),
        cancellations,
    );
    let weak = Rc::downgrade(&orchestrator.inner);
    let clock_in_body = clock.clone();
    let checked = Rc::new(Cell::new(false));
    let checked_in_body = checked.clone();
    let outcome = clock.clone().drive(Box::pin(async move {
        let trigger = source.clone();
        let cancel_task = tokio::task::spawn_local(async move {
            clock_in_body.clone().sleep(7).await;
            trigger.cancel();
            clock_in_body.sleep(2).await;
            trigger.force();
        });
        let stats = drive_phases_with_cancellation(orchestrator, true, Some(source))
            .await
            .unwrap();
        assert_eq!(drops.get(), 1);
        assert!(weak.upgrade().is_none());
        assert!(stats[0].was_cancelled);
        assert!(stats[0].forced_completion);
        assert_eq!(
            stats[0].completion_reason,
            Some(PhaseCompletionReason::ForceCompleted)
        );
        assert_eq!(stats[0].requests_end_ns, Some(9));
        checked_in_body.set(true);
        cancel_task.await.unwrap();
    }));
    assert!(!outcome.deadlocked);
    assert!(checked.get());
    assert_eq!(
        clock.now_ns(),
        9,
        "teardown must not consume the 100ns drain timeout"
    );
}

#[test]
fn sim_drive_seamless_completion_waiters_release_every_execution() {
    let clock = Rc::new(SimClock::new());
    let drops = Rc::new(Cell::new(0));
    let orchestrator = orchestrator(
        clock.clone(),
        vec![
            config("prefill", PhaseKind::Profiling).with_seamless(true),
            config("profiling", PhaseKind::Profiling).with_phase_index(1),
        ],
        Behavior::DelayedReturn,
        drops.clone(),
        Rc::new(Cell::new(0)),
    );
    let weak = Rc::downgrade(&orchestrator.inner);
    let checked = Rc::new(Cell::new(false));
    let checked_in_body = checked.clone();
    let outcome = clock.clone().drive(Box::pin(async move {
        let stats = drive_phases(orchestrator, true).await.unwrap();
        assert_eq!(stats.len(), 2);
        assert_eq!(stats[0].requests_end_ns, Some(10));
        assert_eq!(
            stats[1].requests_end_ns,
            Some(10),
            "the detached successor starts immediately and shares the return deadline"
        );
        assert_eq!(
            drops.get(),
            2,
            "seamless watcher and return task must release both runners"
        );
        assert!(weak.upgrade().is_none());
        checked_in_body.set(true);
    }));
    assert!(!outcome.deadlocked);
    assert!(checked.get());
    assert_eq!(clock.now_ns(), 10);
}

#[test]
fn sim_drive_warmup_timeout_releases_progress_before_next_phase() {
    let clock = Rc::new(SimClock::new());
    let drops = Rc::new(Cell::new(0));
    let mut warmup = config("warmup", PhaseKind::Warmup);
    warmup.stop.expected_duration_ns = Some(3);
    warmup.grace_period = GracePeriod::Disabled;
    let mut profiling = config("profiling", PhaseKind::Profiling);
    profiling.stop.expected_duration_ns = Some(2);
    let orchestrator = orchestrator(
        clock.clone(),
        vec![warmup, profiling],
        Behavior::ParkSending,
        drops.clone(),
        Rc::new(Cell::new(0)),
    );
    let checked = Rc::new(Cell::new(false));
    let checked_in_body = checked.clone();
    let outcome = clock.clone().drive(Box::pin(async move {
        let stats = drive_phases(orchestrator, true).await.unwrap();
        assert_eq!(stats.len(), 2);
        assert_eq!(stats[0].requests_end_ns, Some(3));
        assert_eq!(stats[1].start_ns, Some(3));
        assert_eq!(stats[1].requests_end_ns, Some(5));
        assert!(stats.iter().all(|stats| stats.timeout_triggered));
        assert_eq!(
            drops.get(),
            2,
            "both terminal progress tasks must release executions"
        );
        checked_in_body.set(true);
    }));
    assert!(!outcome.deadlocked);
    assert!(checked.get());
    assert_eq!(clock.now_ns(), 5);
}

#[test]
fn sim_drive_listener_abort_joins_unpolled_and_parked_tasks() {
    for park_listener in [false, true] {
        let clock = Rc::new(SimClock::new());
        let orchestrator = orchestrator(
            clock.clone(),
            vec![config("profiling", PhaseKind::Profiling)],
            Behavior::Complete,
            Rc::new(Cell::new(0)),
            Rc::new(Cell::new(0)),
        );
        let weak = Rc::downgrade(&orchestrator.inner);
        let clock_in_body = clock.clone();
        let checked = Rc::new(Cell::new(false));
        let checked_in_body = checked.clone();
        let outcome = clock.clone().drive(Box::pin(async move {
            let guard = spawn_cancel_listener(orchestrator, false, Some(RunCancellation::new()));
            if park_listener {
                // A real simulated event lets the listener park; no yield loop
                // or out-of-pump scheduler is involved.
                clock_in_body.sleep(1).await;
            }
            guard.shutdown().await;
            assert!(
                weak.upgrade().is_none(),
                "abort join must destroy the listener future"
            );
            checked_in_body.set(true);
        }));
        assert!(!outcome.deadlocked);
        assert!(checked.get());
        assert_eq!(clock.now_ns(), i64::from(park_listener));
    }
}

#[test]
fn successor_phase_waits_for_predecessor_acknowledgement() {
    let clock = Rc::new(SimClock::new());
    let observer = Rc::new(RecordingPhaseObserver::default());
    let factory = Rc::new(ClockPhaseRunnerFactory::new(
        clock.clone(),
        observer.clone(),
        Rc::new(ExecutionFactory {
            behavior: Behavior::Complete,
            drops: Rc::new(Cell::new(0)),
            cancellations: Rc::new(Cell::new(0)),
        }),
    ));
    let (acknowledge, acknowledged) = tokio::sync::watch::channel(None);
    let orchestrator = ClockPhaseOrchestrator::new(
        vec![
            config("warmup", PhaseKind::Warmup),
            config("profiling", PhaseKind::Profiling).with_phase_index(1),
        ],
        factory,
        observer.clone(),
    )
    .unwrap()
    .with_phase_acknowledged(acknowledged);
    let checked = Rc::new(Cell::new(false));
    let checked_in_body = checked.clone();
    let observer_in_body = observer.clone();
    let outcome = clock.clone().drive(Box::pin(async move {
        let run = tokio::task::spawn_local(drive_phases(orchestrator, true));
        for _ in 0..4 {
            tokio::task::yield_now().await;
        }
        assert!(
            observer_in_body
                .events()
                .into_iter()
                .any(|event| event.kind == PhaseEventKind::Complete
                    && event.stats.phase_index == 0),
            "warmup must finish before the gate assertion is meaningful"
        );
        for _ in 0..4 {
            tokio::task::yield_now().await;
            assert!(!run.is_finished());
            let starts = observer_in_body
                .events()
                .into_iter()
                .filter(|event| event.kind == PhaseEventKind::Start)
                .map(|event| event.stats.phase_index)
                .collect::<Vec<_>>();
            assert_eq!(starts, vec![0], "the successor must wait for its ack");
        }
        acknowledge.send_replace(Some(0));
        let stats = run.await.unwrap().unwrap();
        assert_eq!(stats.len(), 2);
        let starts = observer_in_body
            .events()
            .into_iter()
            .filter(|event| event.kind == PhaseEventKind::Start)
            .map(|event| event.stats.phase_index)
            .collect::<Vec<_>>();
        assert_eq!(starts, vec![0, 1], "the real lowered indices survive");
        checked_in_body.set(true);
    }));
    assert!(!outcome.deadlocked);
    assert!(checked.get());
}

#[test]
fn closed_acknowledgement_channel_is_an_error() {
    let clock = Rc::new(SimClock::new());
    let observer = Rc::new(RecordingPhaseObserver::default());
    let factory = Rc::new(ClockPhaseRunnerFactory::new(
        clock.clone(),
        observer.clone(),
        Rc::new(ExecutionFactory {
            behavior: Behavior::Complete,
            drops: Rc::new(Cell::new(0)),
            cancellations: Rc::new(Cell::new(0)),
        }),
    ));
    let (acknowledge, acknowledged) = tokio::sync::watch::channel(None);
    let orchestrator = ClockPhaseOrchestrator::new(
        vec![
            config("warmup", PhaseKind::Warmup),
            config("profiling", PhaseKind::Profiling).with_phase_index(1),
        ],
        factory,
        observer.clone(),
    )
    .unwrap()
    .with_phase_acknowledged(acknowledged);
    let observer_in_body = observer.clone();
    let outcome = clock.clone().drive(Box::pin(async move {
        let run = tokio::task::spawn_local(drive_phases(orchestrator, true));
        for _ in 0..4 {
            tokio::task::yield_now().await;
        }
        assert!(observer_in_body.events().into_iter().any(|event| {
            event.kind == PhaseEventKind::Complete && event.stats.phase_index == 0
        }));
        drop(acknowledge);
        let error = run.await.unwrap().unwrap_err();
        assert!(
            error
                .to_string()
                .contains("issuer acknowledgement channel closed before phase 0 was acknowledged"),
            "{error}"
        );
    }));
    assert!(!outcome.deadlocked);
}

#[test]
fn acknowledgement_wait_rechecks_cancellation_before_successor() {
    let clock = Rc::new(SimClock::new());
    let observer = Rc::new(RecordingPhaseObserver::default());
    let factory = Rc::new(ClockPhaseRunnerFactory::new(
        clock.clone(),
        observer.clone(),
        Rc::new(ExecutionFactory {
            behavior: Behavior::Complete,
            drops: Rc::new(Cell::new(0)),
            cancellations: Rc::new(Cell::new(0)),
        }),
    ));
    let (acknowledge, acknowledged) = tokio::sync::watch::channel(None);
    let orchestrator = ClockPhaseOrchestrator::new(
        vec![
            config("warmup", PhaseKind::Warmup),
            config("profiling", PhaseKind::Profiling).with_phase_index(1),
        ],
        factory,
        observer.clone(),
    )
    .unwrap()
    .with_phase_acknowledged(acknowledged);
    let cancellation_view = orchestrator.clone();
    let observer_in_body = observer.clone();
    let outcome = clock.clone().drive(Box::pin(async move {
        let run = tokio::task::spawn_local(drive_phases(orchestrator, true));
        for _ in 0..4 {
            tokio::task::yield_now().await;
        }
        assert!(observer_in_body.events().into_iter().any(|event| {
            event.kind == PhaseEventKind::Complete && event.stats.phase_index == 0
        }));
        cancellation_view.inner.cancelled.set(true);
        acknowledge.send_replace(Some(0));
        let stats = run.await.unwrap().unwrap();
        assert_eq!(stats.len(), 1, "the successor must not start");
        assert!(stats[0].was_cancelled);
        let starts = observer_in_body
            .events()
            .into_iter()
            .filter(|event| event.kind == PhaseEventKind::Start)
            .map(|event| event.stats.phase_index)
            .collect::<Vec<_>>();
        assert_eq!(starts, vec![0]);
    }));
    assert!(!outcome.deadlocked);
}

/// Per-phase scripted executions: which phase misbehaves is decided by name, so
/// one fixture can drive a failing detached predecessor, a long overlapping
/// phase and a never-to-be-started successor.
struct ScriptedExecutionFactory {
    created: Rc<RefCell<Vec<String>>>,
}

impl PhaseExecutionFactory for ScriptedExecutionFactory {
    fn create(&self, config: &PhaseConfig, context: PhaseContext) -> Rc<dyn PhaseExecution> {
        self.created.borrow_mut().push(config.id.clone());
        Rc::new(ScriptedExecution {
            name: config.id.clone(),
            context,
        })
    }
}

struct ScriptedExecution {
    name: String,
    context: PhaseContext,
}

impl PhaseExecution for ScriptedExecution {
    fn execute(&self) -> LocalPhaseFuture<Result<(), PhaseExecutionError>> {
        let context = self.context.clone();
        let name = self.name.clone();
        Box::pin(async move {
            match name.as_str() {
                // Sends one request that returns at t=10; its finalize fails.
                "prefill" => {
                    context
                        .record_sent(PhaseSend::single_turn_session())
                        .map_err(|error| PhaseExecutionError::new(error.to_string()))?;
                    tokio::task::spawn_local(async move {
                        context.clock().sleep(10).await;
                        context.record_returned(PhaseReturn {
                            completes_session: true,
                            ..PhaseReturn::default()
                        });
                    });
                    Ok(())
                }
                // Overlaps the detached predecessor and outlives its failure.
                "middle" => {
                    context.clock().sleep(1_000).await;
                    Ok(())
                }
                "second" => Err(PhaseExecutionError::new("scripted later-phase failure")),
                _ => Ok(()),
            }
        })
    }

    fn finalize(
        &self,
        _phase_succeeded: bool,
    ) -> LocalPhaseFuture<Result<(), PhaseExecutionError>> {
        let fails = self.name == "prefill";
        Box::pin(async move {
            if fails {
                Err(PhaseExecutionError::new(
                    "detached prefill finalize failure",
                ))
            } else {
                Ok(())
            }
        })
    }
}

fn scripted_orchestrator(
    clock: Rc<SimClock>,
    configs: Vec<PhaseConfig>,
    created: Rc<RefCell<Vec<String>>>,
) -> Result<(ClockPhaseOrchestrator, Rc<RecordingPhaseObserver>), PhaseOrchestratorError> {
    let recording = Rc::new(RecordingPhaseObserver::default());
    let observer: Rc<dyn PhaseObserver> = recording.clone();
    let factory = Rc::new(ClockPhaseRunnerFactory::new(
        clock,
        observer.clone(),
        Rc::new(ScriptedExecutionFactory { created }),
    ));
    ClockPhaseOrchestrator::new(configs, factory, observer)
        .map(|orchestrator| (orchestrator, recording))
}

/// Intended failure propagation for a detached seamless phase. The Python
/// oracle only cancels after its phase loop, so a failure in A while B runs can
/// still let C start and emit measurements. Native checks for a detached
/// failure before creating every successor and races it against every running
/// phase, so the failure cancels B immediately and C is never created: a run
/// with a failed predecessor must not produce further measured traffic.
#[test]
fn a_detached_seamless_failure_cancels_the_overlapping_phase_and_never_starts_the_successor() {
    let clock = Rc::new(SimClock::new());
    let created = Rc::new(RefCell::new(Vec::new()));
    let (orchestrator, _observer) = scripted_orchestrator(
        clock.clone(),
        vec![
            config("prefill", PhaseKind::Profiling).with_seamless(true),
            config("middle", PhaseKind::Profiling).with_phase_index(1),
            config("last", PhaseKind::Profiling).with_phase_index(2),
        ],
        created.clone(),
    )
    .expect("the scripted phases validate");
    let checked = Rc::new(Cell::new(false));
    let checked_in_body = checked.clone();
    let outcome = clock.clone().drive(Box::pin(async move {
        let error = drive_phases(orchestrator, true)
            .await
            .expect_err("a detached phase failure fails the run");
        assert!(
            matches!(&error, PhaseOrchestratorError::Runner { phase_id, .. } if phase_id == "prefill"),
            "the failure is attributed to the detached phase: {error:?}"
        );
        checked_in_body.set(true);
    }));
    assert!(!outcome.deadlocked);
    assert!(checked.get());
    assert_eq!(
        *created.borrow(),
        vec!["prefill".to_owned(), "middle".to_owned()],
        "the successor of the overlapping phase must never be created"
    );
}

/// Later-phase validation is eager: a configuration the orchestrator refuses is
/// refused before ANY phase's workload is created, so a run with an invalid
/// later phase produces no traffic and no partial results at all. The Python
/// oracle validates a later phase when it reaches it, after earlier phases have
/// already measured. Native's fail-closed contract is pinned here; partial
/// results from a phase that fails at RUN time are pinned separately below.
#[test]
fn an_invalid_later_phase_is_refused_before_any_workload_is_created() {
    let clock = Rc::new(SimClock::new());
    let created = Rc::new(RefCell::new(Vec::new()));
    let error = match scripted_orchestrator(
        clock,
        vec![
            config("first", PhaseKind::Profiling),
            config("first", PhaseKind::Profiling).with_phase_index(1),
        ],
        created.clone(),
    ) {
        Err(error) => error,
        Ok(_) => panic!("a duplicate later phase id must be refused at construction"),
    };
    assert_eq!(
        error,
        PhaseOrchestratorError::DuplicatePhaseId("first".to_owned())
    );
    assert!(
        created.borrow().is_empty(),
        "no phase workload may be created for a refused configuration"
    );
}

/// Partial results survive a later phase that fails at run time: the earlier
/// phase's completion is delivered to the observer before the failure surfaces,
/// and the run still fails with the failing phase named, never reporting a
/// complete benchmark.
#[test]
fn a_later_phase_runtime_failure_preserves_the_earlier_phase_completion() {
    let clock = Rc::new(SimClock::new());
    let created = Rc::new(RefCell::new(Vec::new()));
    let (orchestrator, observer) = scripted_orchestrator(
        clock.clone(),
        vec![
            config("first", PhaseKind::Profiling),
            config("second", PhaseKind::Profiling).with_phase_index(1),
        ],
        created.clone(),
    )
    .expect("the scripted phases validate");
    let checked = Rc::new(Cell::new(false));
    let checked_in_body = checked.clone();
    let observed = observer.clone();
    let outcome = clock.clone().drive(Box::pin(async move {
        let error = drive_phases(orchestrator, true)
            .await
            .expect_err("a later-phase execution failure fails the run");
        assert!(
            matches!(&error, PhaseOrchestratorError::Runner { phase_id, .. } if phase_id == "second"),
            "{error:?}"
        );
        let completed: Vec<String> = observed
            .events()
            .into_iter()
            .filter(|event| event.kind == PhaseEventKind::Complete)
            .map(|event| event.stats.phase_id)
            .collect();
        assert!(
            completed.contains(&"first".to_owned()),
            "the earlier phase's completed results were observed: {completed:?}"
        );
        checked_in_body.set(true);
    }));
    assert!(!outcome.deadlocked);
    assert!(checked.get());
    assert_eq!(
        *created.borrow(),
        vec!["first".to_owned(), "second".to_owned()]
    );
}
