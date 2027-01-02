// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Seeded overdue loop-top rate-update draw-order discriminator.

use std::cell::{Cell, RefCell};
use std::future::Future;
use std::pin::Pin;
use std::rc::Rc;

use aiperf_core::clock::Clock;
use aiperf_core::clock::SimClock;
use aiperf_core::clock::drive_sim;
use aiperf_core::dispatch::turn::TurnToSend;
use aiperf_core::model::exchange::credit::IssuedCredit;
use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
use aiperf_core::model::exchange::dispatch::RequestObserver;
use aiperf_core::model::exchange::measure::ModelResponseMetadata;
use aiperf_core::model::exchange::measure::RequestTrace;
use aiperf_core::model::exchange::measure::TurnDispatchOutcome;
use aiperf_core::protocol::protocol_dto::ArrivalPattern;
use aiperf_core::rng::RngRoot;
use aiperf_workloads::adaptive::intervals::{
    IntervalError, IntervalGenerator, make_interval_generator,
};
use aiperf_workloads::scheduling::request_rate::RequestRateWorkload;
use aiperf_workloads::scheduling::scheduled::{TurnDispatcher, TurnLifecycleObserver, Workload};
use aiperf_workloads::timing::StopConfig;
use async_trait::async_trait;
use tokio::sync::watch;
use uuid::Uuid;

use crate::phase_integration::common;

type Intervals = Rc<RefCell<Box<dyn IntervalGenerator>>>;

struct CountedIntervals {
    inner: Box<dyn IntervalGenerator>,
    draws: Rc<RefCell<Vec<(f64, i64)>>>,
    armed: Rc<Cell<bool>>,
}

impl IntervalGenerator for CountedIntervals {
    fn next_interval_ns(&mut self) -> i64 {
        let interval = self.inner.next_interval_ns();
        let mut draws = self.draws.borrow_mut();
        draws.push((self.inner.rate(), interval));
        if draws.len() == 1 {
            self.armed.set(true);
        }
        interval
    }

    fn set_rate(&mut self, rate: f64) -> Result<(), IntervalError> {
        self.inner.set_rate(rate)
    }

    fn rate(&self) -> f64 {
        self.inner.rate()
    }

    fn rate_changes(&self) -> Option<watch::Receiver<()>> {
        self.inner.rate_changes()
    }
}

struct OverdueClock {
    inner: Rc<SimClock>,
    intervals: Intervals,
    armed: Rc<Cell<bool>>,
    injected: Cell<bool>,
    jump_ns: i64,
    update_at_loop_top: bool,
    yield_update: Rc<tokio::sync::Notify>,
}

impl Clock for OverdueClock {
    fn now_ns(&self) -> i64 {
        // The initial interval arms the next issuer clock observation. No arrival
        // sleep has been registered: this is loop-top overdue, not timer wake.
        if self.armed.replace(false) {
            self.inner.advance_to(self.jump_ns);
            if self.update_at_loop_top {
                self.intervals.borrow_mut().set_rate(20.0).unwrap();
            } else {
                self.yield_update.notify_one();
            }
            self.injected.set(true);
        }
        self.inner.now_ns()
    }

    fn sleep(self: Rc<Self>, duration_ns: i64) -> Pin<Box<dyn Future<Output = ()>>> {
        self.inner.clone().sleep(duration_ns)
    }

    fn is_virtual(&self) -> bool {
        true
    }

    fn drive(
        self: std::rc::Rc<Self>,
        body: std::pin::Pin<Box<dyn std::future::Future<Output = ()> + '_>>,
    ) -> aiperf_core::clock::RunOutcome {
        aiperf_core::clock::drive_local(body)
    }
}

struct RecordingIssuance {
    sim: Rc<SimClock>,
    draws: Rc<RefCell<Vec<(f64, i64)>>>,
    issues: RefCell<Vec<(i64, usize)>>,
}

impl TurnLifecycleObserver for RecordingIssuance {
    fn on_issue(&self, _turn: &TurnToSend) -> bool {
        self.issues
            .borrow_mut()
            .push((self.sim.now_ns(), self.draws.borrow().len()));
        true
    }

    fn on_first_token(&self, _uuid: Uuid) {}

    fn on_terminal(&self, _credit: &IssuedCredit, _outcome: &TurnDispatchOutcome) {}
}

struct RecordingDispatcher {
    clock: Rc<OverdueClock>,
    draws: Rc<RefCell<Vec<(f64, i64)>>>,
    admissions: RefCell<Vec<(i64, usize)>>,
}

#[async_trait(?Send)]
impl TurnDispatcher for RecordingDispatcher {
    async fn dispatch_turn(
        &self,
        turn: TurnToSend,
        observer: &dyn RequestObserver,
        _on_first_token: &dyn Fn(i64),
    ) -> anyhow::Result<TurnDispatchOutcome> {
        let now = self.clock.now_ns();
        self.admissions
            .borrow_mut()
            .push((now, self.draws.borrow().len()));
        observer.on_admit(turn.uuid, now, 0);
        observer.on_terminal(turn.uuid, ReplayTerminalStatus::Completed);
        Ok(TurnDispatchOutcome {
            completion_error:
                aiperf_core::model::exchange::measure::observe::CompletionError::Unknown,
            chat_capture: None,
            start_ns: now,
            end_ns: now,
            last_content_ns: Some(now),
            terminal: ReplayTerminalStatus::Completed,
            response_text: "reply".to_owned(),
            model_response: ModelResponseMetadata::default(),
            prompt_tokens: None,
            completion_tokens: Some(1),
            http: RequestTrace::default(),
        })
    }
}

#[test]
fn overdue_update_consumes_reschedule_draw_before_following_tick() {
    for pattern in [ArrivalPattern::Poisson, ArrivalPattern::Gamma] {
        for seed in [7, 19] {
            for (overdue_ns, update_at_loop_top) in
                [(0, true), (1, true), (10_000_000_001, true), (1, false)]
            {
                let mut reference = make_interval_generator(
                    pattern,
                    Some(10.0),
                    Some(2.0),
                    RngRoot::new(Some(seed)),
                )
                .unwrap();
                let first = reference.next_interval_ns();
                reference.set_rate(20.0).unwrap();
                let replacement = reference.next_interval_ns();
                let following = reference.next_interval_ns();
                assert_ne!(
                    replacement, following,
                    "fixture must discriminate shifted draws"
                );
                let jump_ns = first + overdue_ns;
                let armed = Rc::new(Cell::new(false));
                let draws = Rc::new(RefCell::new(Vec::new()));
                let intervals: Intervals = Rc::new(RefCell::new(Box::new(CountedIntervals {
                    inner: make_interval_generator(
                        pattern,
                        Some(10.0),
                        Some(2.0),
                        RngRoot::new(Some(seed)),
                    )
                    .unwrap(),
                    draws: draws.clone(),
                    armed: armed.clone(),
                })));
                let source = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .unwrap()
                    .block_on(common::synthetic_prepared_source(1, 2, 1, None, "model"));
                let workload = Rc::new(
                    RequestRateWorkload::with_components(source, intervals.clone(), None, None)
                        .unwrap(),
                );
                let sim = Rc::new(SimClock::new());
                let yield_update = Rc::new(tokio::sync::Notify::new());
                let clock = Rc::new(OverdueClock {
                    inner: sim.clone(),
                    intervals: intervals.clone(),
                    armed,
                    injected: Cell::new(false),
                    jump_ns,
                    update_at_loop_top,
                    yield_update: yield_update.clone(),
                });
                let dispatcher = Rc::new(RecordingDispatcher {
                    clock: clock.clone(),
                    draws: draws.clone(),
                    admissions: RefCell::new(Vec::new()),
                });
                let issuance = Rc::new(RecordingIssuance {
                    sim: sim.clone(),
                    draws: draws.clone(),
                    issues: RefCell::new(Vec::new()),
                });
                let body_issuance = issuance.clone();
                let body_clock = clock.clone();
                let body_dispatcher = dispatcher.clone();
                let update_draws = draws.clone();
                let outcome = drive_sim(sim, move |handle| async move {
                    if !update_at_loop_top {
                        handle.spawn(async move {
                            yield_update.notified().await;
                            assert_eq!(
                                update_draws.borrow().len(),
                                1,
                                "update must land inside overdue yield before following draw"
                            );
                            intervals.borrow_mut().set_rate(20.0).unwrap();
                        });
                    }
                    let runtime =
                        aiperf_engine::kernel::native_measurement::native_scheduled_runtime(
                            body_clock,
                            0,
                            body_dispatcher,
                            StopConfig {
                                total_expected_requests: Some(2),
                                ..StopConfig::default()
                            },
                            true,
                            aiperf_workloads::timing::cancellation::Phase::Profiling,
                        );
                    runtime.set_turn_lifecycle_observer(body_issuance);
                    workload.execute(runtime.clone()).await.unwrap();
                    let report = runtime.finish(workload.name(), None);
                    assert_eq!(report.turns.len(), 2);
                });
                assert!(!outcome.deadlocked);
                assert!(clock.injected.get());
                println!(
                    "pattern={pattern:?} seed={seed} overdue_ns={overdue_ns} loop_top={update_at_loop_top} draws={:?} issues={:?} admissions={:?}",
                    draws.borrow(),
                    issuance.issues.borrow(),
                    dispatcher.admissions.borrow()
                );
                assert_eq!(
                    &draws.borrow()[..3],
                    &[(10.0, first), (20.0, replacement), (20.0, following)]
                );
                assert_eq!(
                    issuance.issues.borrow()[0],
                    (jump_ns, if update_at_loop_top { 3 } else { 2 }),
                    "replacement draw must precede synchronous issuance: {pattern:?} seed={seed}"
                );
                let anchor = if overdue_ns > 10_000_000_000 {
                    jump_ns
                } else {
                    first
                };
                let second = if update_at_loop_top {
                    anchor + following
                } else {
                    (first + replacement).min(jump_ns + following)
                };
                assert_eq!(dispatcher.admissions.borrow()[1].0, second);
            }
        }
    }
}

#[test]
fn overdue_independent_update_preserves_the_peer_exclusion() {
    for participants in [1, 2] {
        let armed = Rc::new(Cell::new(false));
        let draws = Rc::new(RefCell::new(Vec::new()));
        let intervals: Intervals = Rc::new(RefCell::new(Box::new(CountedIntervals {
            inner: make_interval_generator(
                ArrivalPattern::Poisson,
                Some(10.0),
                None,
                RngRoot::new(Some(7)),
            )
            .unwrap(),
            draws: draws.clone(),
            armed: armed.clone(),
        })));
        let source = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(common::synthetic_prepared_source(1, 2, 1, None, "model"));
        // Two participants model an independent shard with sliced peers: the
        // peer exclusion skips the replacement draw.
        let workload = Rc::new(
            RequestRateWorkload::with_components(source, intervals.clone(), None, None)
                .unwrap()
                .with_independent_peers(participants == 2),
        );
        let sim = Rc::new(SimClock::new());
        let clock = Rc::new(OverdueClock {
            inner: sim.clone(),
            intervals,
            armed,
            injected: Cell::new(false),
            jump_ns: 11_000_000_000,
            update_at_loop_top: true,
            yield_update: Rc::new(tokio::sync::Notify::new()),
        });
        let dispatcher = Rc::new(RecordingDispatcher {
            clock: clock.clone(),
            draws: draws.clone(),
            admissions: RefCell::new(Vec::new()),
        });
        let issuance = Rc::new(RecordingIssuance {
            sim: sim.clone(),
            draws: draws.clone(),
            issues: RefCell::new(Vec::new()),
        });
        let body_issuance = issuance.clone();
        let outcome = drive_sim(sim, move |_handle| async move {
            let runtime = aiperf_engine::kernel::native_measurement::native_scheduled_runtime(
                clock,
                0,
                dispatcher,
                StopConfig {
                    total_expected_requests: Some(1),
                    ..StopConfig::default()
                },
                true,
                aiperf_workloads::timing::cancellation::Phase::Profiling,
            );
            runtime.set_turn_lifecycle_observer(body_issuance);
            workload.execute(runtime.clone()).await.unwrap();
            assert_eq!(runtime.finish(workload.name(), None).turns.len(), 1);
        });
        assert!(!outcome.deadlocked);
        println!(
            "participants={participants} draws={:?} issues={:?}",
            draws.borrow(),
            issuance.issues.borrow()
        );
        assert_eq!(
            issuance.issues.borrow()[0],
            (11_000_000_000, if participants == 1 { 3 } else { 2 })
        );
    }
}
