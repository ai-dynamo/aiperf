// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Deterministic request-rate multi-turn policy coverage over `SimClock`.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use aiperf_core::clock::Clock;
use aiperf_core::clock::SimClock;
use aiperf_core::clock::drive_sim;
use aiperf_core::dispatch::turn::TurnToSend;
use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
use aiperf_core::model::exchange::dispatch::RequestObserver;
use aiperf_core::model::exchange::measure::ModelResponseMetadata;
use aiperf_core::model::exchange::measure::RequestTrace;
use aiperf_core::model::exchange::measure::TurnDispatchOutcome;
use aiperf_core::protocol::protocol_dto::ArrivalPattern;
use aiperf_engine::phase::phase_runtime::run_scheduled_workload;
use aiperf_workloads::multiturn::ConversationSource;
use aiperf_workloads::scheduling::request_rate::{RequestRateConfig, RequestRateWorkload};
use aiperf_workloads::scheduling::scheduled::{ScheduledRunReport, TurnDispatcher, Workload};
use aiperf_workloads::timing::StopConfig;
use async_trait::async_trait;

use crate::phase_integration::common;

#[derive(Clone, Debug, PartialEq, Eq)]
struct SeenTurn {
    conversation_id: String,
    turn_index: usize,
    roles: Vec<String>,
    issued_ns: i64,
}

struct SimDispatcher {
    clock: Rc<dyn Clock>,
    origin_ns: i64,
    ttft_ns: Option<i64>,
    decode_ns: i64,
    active: Cell<usize>,
    max_active: Cell<usize>,
    seen: RefCell<Vec<SeenTurn>>,
}

struct FailingDispatcher {
    clock: Rc<dyn Clock>,
    delay_ns: i64,
}

impl SimDispatcher {
    fn new(clock: Rc<dyn Clock>, ttft_ns: Option<i64>, decode_ns: i64) -> Rc<Self> {
        Rc::new(Self {
            origin_ns: clock.now_ns(),
            clock,
            ttft_ns,
            decode_ns,
            active: Cell::new(0),
            max_active: Cell::new(0),
            seen: RefCell::new(Vec::new()),
        })
    }
}

#[async_trait(?Send)]
impl TurnDispatcher for SimDispatcher {
    async fn dispatch_turn(
        &self,
        turn: TurnToSend,
        observer: &dyn RequestObserver,
        on_first_token: &dyn Fn(i64),
    ) -> anyhow::Result<TurnDispatchOutcome> {
        let start_ns = self.clock.now_ns();
        let active = self.active.get() + 1;
        self.active.set(active);
        self.max_active.set(self.max_active.get().max(active));
        self.seen.borrow_mut().push(SeenTurn {
            conversation_id: turn.conversation_id.clone(),
            turn_index: turn.turn_index,
            roles: turn
                .request_body
                .as_ref()
                .and_then(|body| body.to_wire().ok())
                .and_then(|body| serde_json::from_slice::<serde_json::Value>(&body).ok())
                .and_then(|body| {
                    body.get("messages").and_then(|messages| {
                        messages.as_array().map(|messages| {
                            messages
                                .iter()
                                .filter_map(|message| {
                                    message
                                        .get("role")
                                        .and_then(|role| role.as_str())
                                        .map(String::from)
                                })
                                .collect::<Vec<_>>()
                        })
                    })
                })
                .unwrap_or_default(),
            issued_ns: start_ns,
        });
        observer.on_admit(turn.uuid, start_ns - self.origin_ns, 0);
        if let Some(ttft_ns) = self.ttft_ns {
            self.clock.clone().sleep(ttft_ns).await;
            on_first_token(ttft_ns);
            observer.on_token(turn.uuid, self.clock.now_ns() - self.origin_ns);
        }
        self.clock.clone().sleep(self.decode_ns).await;
        observer.on_terminal(turn.uuid, ReplayTerminalStatus::Completed);
        let end_ns = self.clock.now_ns();
        self.active.set(self.active.get() - 1);
        Ok(TurnDispatchOutcome {
            completion_error:
                aiperf_core::model::exchange::measure::observe::CompletionError::Unknown,
            chat_capture: None,
            start_ns,
            end_ns,
            // This simulated dispatcher has no transport frames: the decode
            // completion at `end_ns` is the only content signal.
            last_content_ns: Some(end_ns),
            terminal: ReplayTerminalStatus::Completed,
            response_text: format!("reply-{}-{}", turn.conversation_id, turn.turn_index),
            model_response: ModelResponseMetadata::default(),
            prompt_tokens: None,
            completion_tokens: Some(1),
            http: RequestTrace::default(),
        })
    }
}

#[async_trait(?Send)]
impl TurnDispatcher for FailingDispatcher {
    async fn dispatch_turn(
        &self,
        _turn: TurnToSend,
        _observer: &dyn RequestObserver,
        _on_first_token: &dyn Fn(i64),
    ) -> anyhow::Result<TurnDispatchOutcome> {
        self.clock.clone().sleep(self.delay_ns).await;
        anyhow::bail!("injected pre-token dispatch failure")
    }
}

fn rate_config(
    session_concurrency: Option<usize>,
    prefill_concurrency: Option<usize>,
) -> RequestRateConfig {
    RequestRateConfig {
        arrival_pattern: ArrivalPattern::Constant,
        request_rate: Some(10.0),
        arrival_smoothness: None,
        session_concurrency,
        prefill_concurrency,
        seed: 7,
    }
}

fn synthetic(turns: usize, think_time_ms: Option<u64>) -> Box<dyn ConversationSource> {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(common::synthetic_prepared_source(
            turns,
            2,
            1,
            think_time_ms,
            "model",
        ))
}

fn run_sim(
    clock: Rc<SimClock>,
    workload: Rc<RequestRateWorkload>,
    dispatcher: Rc<dyn TurnDispatcher>,
    stop: StopConfig,
) -> ScheduledRunReport {
    run_sim_with_rate_updates(clock, workload, dispatcher, stop, Vec::new())
}

fn run_sim_with_rate_updates(
    clock: Rc<SimClock>,
    workload: Rc<RequestRateWorkload>,
    dispatcher: Rc<dyn TurnDispatcher>,
    stop: StopConfig,
    updates: Vec<(i64, Vec<f64>)>,
) -> ScheduledRunReport {
    let report = Rc::new(RefCell::new(None));
    let output = report.clone();
    let clock_for_body = clock.clone();
    let clock_for_updates: Rc<dyn Clock> = clock.clone();
    let intervals = workload.intervals();
    let workload: Rc<dyn Workload> = workload;
    let outcome = drive_sim(clock, move |handle| async move {
        if !updates.is_empty() {
            handle.spawn(async move {
                for (at_ns, rates) in updates {
                    clock_for_updates
                        .clone()
                        .sleep(at_ns.saturating_sub(clock_for_updates.now_ns()))
                        .await;
                    for rate in rates {
                        let result = intervals.borrow_mut().set_rate(rate);
                        assert_eq!(result.is_ok(), rate.is_finite() && rate > 0.0);
                    }
                }
            });
        }
        let clock: Rc<dyn Clock> = clock_for_body;
        let result = run_scheduled_workload(workload, clock, 0, dispatcher, stop, true)
            .await
            .unwrap();
        *output.borrow_mut() = Some(result);
    });
    assert!(!outcome.deadlocked, "request-rate workload must drain");
    Rc::try_unwrap(report).ok().unwrap().into_inner().unwrap()
}

fn rate_update_offsets(initial_rate: f64, updates: Vec<(i64, Vec<f64>)>) -> Vec<i64> {
    let mut config = rate_config(None, None);
    config.request_rate = Some(initial_rate);
    let workload = Rc::new(RequestRateWorkload::new(config, synthetic(1, None)).unwrap());
    let clock = Rc::new(SimClock::new());
    let dispatcher = SimDispatcher::new(clock.clone(), None, 0);
    let report = run_sim_with_rate_updates(
        clock,
        workload,
        dispatcher,
        StopConfig {
            total_expected_requests: Some(2),
            ..StopConfig::default()
        },
        updates,
    );
    assert_eq!(report.turns.len(), 2);
    assert!(
        report
            .turns
            .iter()
            .all(|turn| turn.terminal_status == Some(ReplayTerminalStatus::Completed))
    );
    report
        .turns
        .iter()
        .map(|turn| turn.issued_offset_ns)
        .collect()
}

#[test]
fn rate_update_increase_interrupts_a_pending_old_rate_target() {
    assert_eq!(
        rate_update_offsets(0.1, vec![(100_000_000, vec![100.0])]),
        vec![110_000_000, 120_000_000]
    );
}

#[test]
fn rate_update_decrease_retains_the_promised_arrival() {
    assert_eq!(
        rate_update_offsets(100.0, vec![(5_000_000, vec![1.0])]),
        vec![10_000_000, 1_010_000_000]
    );
}

#[test]
fn rate_update_coalesced_changes_use_the_latest_successful_rate() {
    assert_eq!(
        rate_update_offsets(0.1, vec![(100_000_000, vec![10.0, 100.0])]),
        vec![110_000_000, 120_000_000]
    );
}

#[test]
fn rate_update_at_the_pending_deadline_updates_following_pacing() {
    assert_eq!(
        rate_update_offsets(10.0, vec![(100_000_000, vec![100.0])]),
        vec![100_000_000, 110_000_000]
    );
}

#[test]
fn rate_update_equal_and_invalid_updates_preserve_seeded_draws() {
    for pattern in [
        ArrivalPattern::Constant,
        ArrivalPattern::Poisson,
        ArrivalPattern::Gamma,
    ] {
        let offsets = |updates| {
            let mut config = rate_config(None, None);
            config.arrival_pattern = pattern;
            let workload = Rc::new(RequestRateWorkload::new(config, synthetic(1, None)).unwrap());
            let clock = Rc::new(SimClock::new());
            let dispatcher = SimDispatcher::new(clock.clone(), None, 0);
            run_sim_with_rate_updates(
                clock,
                workload,
                dispatcher,
                StopConfig {
                    total_expected_requests: Some(3),
                    ..StopConfig::default()
                },
                updates,
            )
            .turns
            .iter()
            .map(|turn| turn.issued_offset_ns)
            .collect::<Vec<_>>()
        };
        assert_eq!(
            offsets(vec![(1, vec![10.0, 0.0, -1.0, f64::NAN, f64::INFINITY])]),
            offsets(Vec::new()),
            "{pattern:?}"
        );
    }
}

#[test]
fn rate_update_zero_time_update_is_not_lost_at_wait_registration() {
    assert_eq!(
        rate_update_offsets(0.1, vec![(0, vec![100.0])]),
        vec![10_000_000, 20_000_000]
    );
}

#[test]
fn rate_update_coalesced_return_to_original_rate_still_redraws() {
    let mut reference = aiperf_workloads::adaptive::intervals::make_interval_generator(
        ArrivalPattern::Poisson,
        Some(10.0),
        None,
        aiperf_core::rng::RngRoot::new(Some(7)),
    )
    .unwrap();
    let old_target = reference.next_interval_ns();
    let retarget = old_target.min(1_i64.saturating_add(reference.next_interval_ns()));
    let expected = vec![
        retarget,
        retarget.saturating_add(reference.next_interval_ns()),
    ];
    let mut config = rate_config(None, None);
    config.arrival_pattern = ArrivalPattern::Poisson;
    let workload = Rc::new(RequestRateWorkload::new(config, synthetic(1, None)).unwrap());
    let clock = Rc::new(SimClock::new());
    let dispatcher = SimDispatcher::new(clock.clone(), None, 0);
    let report = run_sim_with_rate_updates(
        clock,
        workload,
        dispatcher,
        StopConfig {
            total_expected_requests: Some(2),
            ..StopConfig::default()
        },
        vec![(1, vec![5.0, 10.0])],
    );
    assert_eq!(
        report
            .turns
            .iter()
            .map(|turn| turn.issued_offset_ns)
            .collect::<Vec<_>>(),
        expected
    );
}

#[test]
fn rate_update_at_duration_stop_never_issues_a_turn() {
    let mut config = rate_config(None, None);
    config.request_rate = Some(0.1);
    let workload = Rc::new(RequestRateWorkload::new(config, synthetic(1, None)).unwrap());
    let clock = Rc::new(SimClock::new());
    let dispatcher = SimDispatcher::new(clock.clone(), None, 0);
    let report = run_sim_with_rate_updates(
        clock,
        workload,
        dispatcher,
        StopConfig {
            expected_duration_ns: Some(100_000_000),
            ..StopConfig::default()
        },
        vec![(100_000_000, vec![100.0])],
    );
    assert!(report.turns.is_empty());
}

#[test]
fn rate_update_preserves_pending_think_time_and_duration_stop() {
    let workload = Rc::new(
        RequestRateWorkload::new(rate_config(Some(1), None), synthetic(2, Some(500))).unwrap(),
    );
    let clock = Rc::new(SimClock::new());
    let dispatcher = SimDispatcher::new(clock.clone(), None, 0);
    let report = run_sim_with_rate_updates(
        clock,
        workload,
        dispatcher,
        StopConfig {
            expected_duration_ns: Some(550_000_000),
            ..StopConfig::default()
        },
        vec![(150_000_000, vec![100.0])],
    );
    assert_eq!(report.turns.len(), 1);
    assert_eq!(report.turns[0].turn_index, 0);
    assert_eq!(report.turns[0].issued_offset_ns, 100_000_000);
}

fn rate_consumer_offsets<F, Fut>(control: F) -> Vec<i64>
where
    F: FnOnce(
            Rc<dyn Clock>,
            Rc<RefCell<Box<dyn aiperf_workloads::adaptive::IntervalGenerator>>>,
        ) -> Fut
        + 'static,
    Fut: std::future::Future<Output = ()> + 'static,
{
    pattern_consumer_offsets(ArrivalPattern::Constant, control)
}

fn pattern_consumer_offsets<F, Fut>(pattern: ArrivalPattern, control: F) -> Vec<i64>
where
    F: FnOnce(
            Rc<dyn Clock>,
            Rc<RefCell<Box<dyn aiperf_workloads::adaptive::IntervalGenerator>>>,
        ) -> Fut
        + 'static,
    Fut: std::future::Future<Output = ()> + 'static,
{
    let mut config = rate_config(None, None);
    config.arrival_pattern = pattern;
    config.request_rate = Some(0.1);
    let workload = Rc::new(RequestRateWorkload::new(config, synthetic(1, None)).unwrap());
    let clock = Rc::new(SimClock::new());
    let dispatcher = SimDispatcher::new(clock.clone(), None, 0);
    let report = Rc::new(RefCell::new(None));
    let output = report.clone();
    let clock_for_body = clock.clone();
    let outcome = drive_sim(clock, move |handle| async move {
        let clock: Rc<dyn Clock> = clock_for_body;
        handle.spawn(control(clock.clone(), workload.intervals()));
        let workload: Rc<dyn Workload> = workload;
        let result = run_scheduled_workload(
            workload,
            clock,
            0,
            dispatcher,
            StopConfig {
                total_expected_requests: Some(2),
                ..StopConfig::default()
            },
            true,
        )
        .await
        .unwrap();
        *output.borrow_mut() = Some(result);
    });
    assert!(!outcome.deadlocked, "rate consumer must drain");
    let report = Rc::try_unwrap(report).ok().unwrap().into_inner().unwrap();
    assert_eq!(report.turns.len(), 2);
    assert!(
        report
            .turns
            .iter()
            .all(|turn| turn.terminal_status.is_some())
    );
    report
        .turns
        .iter()
        .map(|turn| turn.issued_offset_ns)
        .collect()
}

fn independent_rate_consumer_offsets(workers: usize, ramp: bool) -> Vec<i64> {
    let workloads: Vec<_> = (0..workers)
        .map(|_| {
            let mut config = rate_config(None, None);
            config.request_rate = Some(0.1);
            Rc::new(
                RequestRateWorkload::new(config, synthetic(1, None))
                    .unwrap()
                    .with_independent_peers(true),
            )
        })
        .collect();
    let clock = Rc::new(SimClock::new());
    let reports = Rc::new(RefCell::new(Vec::new()));
    let output = reports.clone();
    let body_clock = clock.clone();
    let outcome = drive_sim(clock, move |handle| async move {
        for workload in workloads {
            let intervals = workload.intervals();
            let driver_clock: Rc<dyn Clock> = body_clock.clone();
            handle.spawn(async move {
                if ramp {
                    let config = aiperf_workloads::timing::ramping::RamperConfig::new(
                        0.1,
                        100.0,
                        100_000_000,
                    )
                    .unwrap()
                    .with_update_interval_ns(100_000_000)
                    .unwrap();
                    let strategy =
                        Box::new(aiperf_workloads::timing::ramping::LinearRamp::new(config));
                    aiperf_workloads::timing::ramping::RampDriver::new_checked(
                        driver_clock,
                        strategy,
                        move |rate| {
                            intervals.borrow_mut().set_rate(rate)?;
                            Ok(())
                        },
                    )
                    .run()
                    .await
                    .unwrap();
                } else {
                    let series = aiperf_workloads::timing::rate_series::RateSeriesSchedule::new([
                        (0.0, 0.1),
                        (0.1, 100.0),
                    ])
                    .unwrap();
                    aiperf_workloads::timing::rate_series::RateSeriesDriver::new(
                        driver_clock,
                        series,
                        intervals,
                        0,
                    )
                    .spawn_local()
                    .unwrap()
                    .await
                    .unwrap()
                    .unwrap();
                }
            });
            let task_clock: Rc<dyn Clock> = body_clock.clone();
            let dispatcher = SimDispatcher::new(task_clock.clone(), None, 0);
            let output = output.clone();
            handle.spawn(async move {
                let workload: Rc<dyn Workload> = workload;
                let report = run_scheduled_workload(
                    workload,
                    task_clock,
                    0,
                    dispatcher,
                    StopConfig {
                        total_expected_requests: Some(2),
                        ..StopConfig::default()
                    },
                    true,
                )
                .await
                .unwrap();
                output.borrow_mut().push(report);
            });
        }
        handle.wait_idle().await;
    });
    assert!(
        !outcome.deadlocked,
        "independent rate change must drain all workers"
    );
    let reports = Rc::try_unwrap(reports).ok().unwrap().into_inner();
    assert_eq!(reports.len(), workers);
    let mut offsets: Vec<_> = reports
        .into_iter()
        .flat_map(|report| {
            assert_eq!(report.turns.len(), 2);
            report.turns.into_iter().map(|turn| {
                assert_eq!(turn.terminal_status, Some(ReplayTerminalStatus::Completed));
                turn.issued_offset_ns
            })
        })
        .collect();
    offsets.sort_unstable();
    offsets
}

fn assert_independent_rate_update_sleeps_through(workers: usize, ramp: bool) {
    // Each independent shard has sliced peers, so a rate change retains its
    // pending 0.1 QPS target at 10s rather than converging every shard at
    // 110ms (identical local retargets would fire as one W-wide burst); the
    // following interval is then drawn at the updated 100 QPS. This
    // deliberately pins the sleep-through behavior, not wake parity.
    let mut expected = (0..workers)
        .flat_map(|_| [10_000_000_000, 10_010_000_000])
        .collect::<Vec<i64>>();
    expected.sort_unstable();
    assert_eq!(independent_rate_consumer_offsets(workers, ramp), expected);
}

#[test]
fn rate_update_independent_two_workers_ramp_retains_pending_targets() {
    assert_independent_rate_update_sleeps_through(2, true);
}

#[test]
fn rate_update_independent_four_workers_ramp_retains_pending_targets() {
    assert_independent_rate_update_sleeps_through(4, true);
}

#[test]
fn rate_update_independent_two_workers_series_retains_pending_targets() {
    assert_independent_rate_update_sleeps_through(2, false);
}

#[test]
fn rate_update_independent_four_workers_series_retains_pending_targets() {
    assert_independent_rate_update_sleeps_through(4, false);
}

#[test]
fn rate_update_real_ramp_driver_interrupts_pending_arrival() {
    let offsets = rate_consumer_offsets(|clock, intervals| async move {
        let config = aiperf_workloads::timing::ramping::RamperConfig::new(0.1, 100.0, 100_000_000)
            .unwrap()
            .with_update_interval_ns(100_000_000)
            .unwrap();
        let strategy = Box::new(aiperf_workloads::timing::ramping::LinearRamp::new(config));
        aiperf_workloads::timing::ramping::RampDriver::new_checked(clock, strategy, move |rate| {
            intervals.borrow_mut().set_rate(rate)?;
            Ok(())
        })
        .run()
        .await
        .unwrap();
    });
    assert_eq!(offsets, vec![110_000_000, 120_000_000]);
}

#[test]
fn rate_update_real_series_driver_interrupts_pending_arrival() {
    let offsets = rate_consumer_offsets(|clock, intervals| async move {
        let series = aiperf_workloads::timing::rate_series::RateSeriesSchedule::new([
            (0.0, 0.1),
            (0.1, 100.0),
        ])
        .unwrap();
        aiperf_workloads::timing::rate_series::RateSeriesDriver::new(clock, series, intervals, 0)
            .spawn_local()
            .unwrap()
            .await
            .unwrap()
            .unwrap();
    });
    assert_eq!(offsets, vec![110_000_000, 120_000_000]);
}

#[test]
fn rate_update_real_adaptive_actuator_interrupts_pending_arrival() {
    let offsets = rate_consumer_offsets(|clock, intervals| async move {
        let actuator =
            aiperf_workloads::adaptive::actuator::RequestRateActuator::new(intervals, 0.1, 100.0)
                .unwrap();
        clock.sleep(100_000_000).await;
        assert_eq!(
            aiperf_workloads::adaptive::actuator::ControlActuator::set(&actuator, 100.0).unwrap(),
            100.0
        );
    });
    assert_eq!(offsets, vec![110_000_000, 120_000_000]);
}

#[test]
fn clustered_adaptive_rate_actuator_retargets_actual_pending_arrivals() {
    use aiperf_workloads::adaptive::actuator::{ControlActuator, RequestRateActuator};
    use aiperf_workloads::adaptive::make_interval_generator;
    for pattern in [
        ArrivalPattern::NeymanScott {
            cluster_size: 3.5,
            cluster_span: 0.2,
        },
        ArrivalPattern::BartlettLewis {
            cluster_size: 4.5,
            cluster_span: 0.2,
        },
        ArrivalPattern::Cox {
            intensity_shape: 0.7,
            intensity_interval: 0.2,
        },
    ] {
        let mut reference = make_interval_generator(
            pattern,
            Some(0.1),
            None,
            aiperf_core::rng::RngRoot::new(Some(7)),
        )
        .unwrap();
        let original_target = reference.next_interval_ns();
        assert!(
            original_target > 1,
            "fixture update must land before first target"
        );
        reference.set_rate(100.0).unwrap();
        let replacement = 1_i64.saturating_add(reference.next_interval_ns());
        assert!(
            replacement < original_target,
            "{pattern:?}: fixture must witness interruption"
        );
        let first = original_target.min(replacement);
        let expected = vec![first, first.saturating_add(reference.next_interval_ns())];
        let offsets = pattern_consumer_offsets(pattern, |clock, intervals| async move {
            let actuator = RequestRateActuator::new(intervals.clone(), 0.1, 100.0).unwrap();
            let changes = intervals.borrow().rate_changes().unwrap();
            clock.sleep(1).await;
            assert_eq!(actuator.set(100.0).unwrap(), 100.0);
            assert_eq!(intervals.borrow().rate(), 100.0);
            assert!(changes.has_changed().unwrap());
        });
        assert_eq!(
            offsets, expected,
            "{pattern:?}: real actuator updates sampled pacer"
        );
    }
}

struct TestRateSignal {
    intervals: aiperf_workloads::adaptive::intervals::Constant,
    changes: Option<tokio::sync::watch::Receiver<()>>,
}

impl aiperf_workloads::adaptive::IntervalGenerator for TestRateSignal {
    fn next_interval_ns(&mut self) -> i64 {
        self.intervals.next_interval_ns()
    }

    fn set_rate(
        &mut self,
        rate: f64,
    ) -> Result<(), aiperf_workloads::adaptive::intervals::IntervalError> {
        self.intervals.set_rate(rate)
    }

    fn rate(&self) -> f64 {
        self.intervals.rate()
    }

    fn rate_changes(&self) -> Option<tokio::sync::watch::Receiver<()>> {
        self.changes.as_ref().cloned()
    }
}

#[test]
fn rate_update_missing_signal_rejects_before_any_session_is_issued() {
    let intervals: Box<dyn aiperf_workloads::adaptive::IntervalGenerator> =
        Box::new(TestRateSignal {
            intervals: aiperf_workloads::adaptive::intervals::Constant::new(10.0).unwrap(),
            changes: None,
        });
    let slots = Rc::new(aiperf_workloads::adaptive::SlotPool::new(1));
    let observed_slots = slots.clone();
    let error = RequestRateWorkload::with_components(
        synthetic(1, None),
        Rc::new(RefCell::new(intervals)),
        Some(slots),
        None,
    )
    .err()
    .expect("missing signal must fail during construction");
    assert!(error.to_string().contains("requires a rate-change signal"));
    assert_eq!(observed_slots.effective_slots(), 1);
}

#[test]
fn rate_update_closed_signal_drains_inflight_and_releases_session_slots() {
    let (sender, receiver) = tokio::sync::watch::channel(());
    let intervals: Box<dyn aiperf_workloads::adaptive::IntervalGenerator> =
        Box::new(TestRateSignal {
            intervals: aiperf_workloads::adaptive::intervals::Constant::new(10.0).unwrap(),
            changes: Some(receiver),
        });
    let slots = Rc::new(aiperf_workloads::adaptive::SlotPool::new(1));
    let observed_slots = slots.clone();
    let workload = Rc::new(
        RequestRateWorkload::with_components(
            synthetic(2, None),
            Rc::new(RefCell::new(intervals)),
            Some(slots),
            None,
        )
        .unwrap(),
    );
    let clock = Rc::new(SimClock::new());
    let dispatcher = SimDispatcher::new(clock.clone(), None, 250_000_000);
    let observed_dispatcher = dispatcher.clone();
    let clock_for_body = clock.clone();
    let clock_for_close = clock.clone();
    let outcome = drive_sim(clock.clone(), move |handle| async move {
        handle.spawn(async move {
            clock_for_close.sleep(150_000_000).await;
            drop(sender);
        });
        let error = run_scheduled_workload(
            workload,
            clock_for_body,
            0,
            dispatcher,
            StopConfig::default(),
            true,
        )
        .await
        .expect_err("closed signal must fail");
        assert!(error.to_string().contains("signal closed while pacing"));
    });
    assert!(!outcome.deadlocked);
    assert_eq!(observed_dispatcher.seen.borrow().len(), 1);
    assert_eq!(observed_slots.effective_slots(), 1);
    assert_eq!(clock.now_ns(), 350_000_000);
}

#[test]
fn ready_continuations_win_each_rate_tick_and_materialize_live_replies() {
    let source = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(common::prepared_source_from_conversations(
            serde_json::json!([
                {"session_id":"a","turns":[
                    {"text":"a0","output_length":1},
                    {"text":"a1","output_length":1},
                    {"text":"a2","output_length":1}
                ]},
                {"session_id":"b","turns":[
                    {"text":"b0","output_length":1},
                    {"text":"b1","output_length":1},
                    {"text":"b2","output_length":1}
                ]},
                {"session_id":"c","turns":[
                    {"text":"c0","output_length":1},
                    {"text":"c1","output_length":1},
                    {"text":"c2","output_length":1}
                ]}
            ]),
            "model",
            1,
        ));
    let workload = Rc::new(RequestRateWorkload::new(rate_config(Some(3), None), source).unwrap());
    let slots = workload.session_slots().unwrap();
    let clock = Rc::new(SimClock::new());
    let dispatcher = SimDispatcher::new(clock.clone(), Some(150_000_000), 0);
    let report = run_sim(
        clock,
        workload,
        dispatcher.clone(),
        StopConfig {
            total_expected_requests: Some(7),
            ..StopConfig::default()
        },
    );

    assert_eq!(
        report
            .turns
            .iter()
            .map(|turn| (turn.conversation_id.as_deref(), turn.turn_index))
            .collect::<Vec<_>>(),
        vec![
            (Some("a"), 0),
            (Some("b"), 0),
            (Some("a"), 1),
            (Some("b"), 1),
            (Some("a"), 2),
            (Some("b"), 2),
            (Some("c"), 0),
        ]
    );
    assert_eq!(
        report
            .turns
            .iter()
            .map(|turn| turn.issued_offset_ns / 1_000_000)
            .collect::<Vec<_>>(),
        vec![100, 200, 300, 400, 500, 600, 700]
    );
    let a2 = dispatcher
        .seen
        .borrow()
        .iter()
        .find(|turn| turn.conversation_id == "a" && turn.turn_index == 2)
        .cloned()
        .unwrap();
    assert_eq!(
        a2.roles,
        vec!["user", "assistant", "user", "assistant", "user"]
    );
    assert_eq!(slots.stats().acquire_count, 3);
    assert_eq!(slots.stats().release_count, 3);
}

#[test]
fn prefill_guard_releases_at_ttft_while_decode_remains_in_flight() {
    let workload = Rc::new(
        RequestRateWorkload::new(rate_config(Some(2), Some(1)), synthetic(1, None)).unwrap(),
    );
    let prefill = workload.prefill_slots().unwrap();
    let clock = Rc::new(SimClock::new());
    let dispatcher = SimDispatcher::new(clock.clone(), Some(50_000_000), 300_000_000);
    let report = run_sim(
        clock,
        workload,
        dispatcher.clone(),
        StopConfig {
            total_expected_requests: Some(2),
            ..StopConfig::default()
        },
    );

    assert_eq!(
        report
            .turns
            .iter()
            .map(|turn| turn.issued_offset_ns / 1_000_000)
            .collect::<Vec<_>>(),
        vec![100, 200]
    );
    assert_eq!(dispatcher.max_active.get(), 2);
    assert_eq!(prefill.stats().acquire_count, 2);
    assert_eq!(prefill.stats().release_count, 2);
}

#[test]
fn terminal_without_a_token_releases_prefill_and_prevents_deadlock() {
    let workload = Rc::new(
        RequestRateWorkload::new(rate_config(Some(2), Some(1)), synthetic(1, None)).unwrap(),
    );
    let prefill = workload.prefill_slots().unwrap();
    let clock = Rc::new(SimClock::new());
    let dispatcher = SimDispatcher::new(clock.clone(), None, 250_000_000);
    let report = run_sim(
        clock,
        workload,
        dispatcher,
        StopConfig {
            total_expected_requests: Some(2),
            ..StopConfig::default()
        },
    );

    assert_eq!(
        report
            .turns
            .iter()
            .map(|turn| turn.issued_offset_ns / 1_000_000)
            .collect::<Vec<_>>(),
        vec![100, 400]
    );
    assert_eq!(prefill.stats().acquire_count, 2);
    assert_eq!(prefill.stats().release_count, 2);
}

#[test]
fn dispatch_error_before_ttft_uses_the_same_terminal_prefill_fallback() {
    let workload = Rc::new(
        RequestRateWorkload::new(rate_config(Some(2), Some(1)), synthetic(1, None)).unwrap(),
    );
    let prefill = workload.prefill_slots().unwrap();
    let clock = Rc::new(SimClock::new());
    let dispatcher: Rc<dyn TurnDispatcher> = Rc::new(FailingDispatcher {
        clock: clock.clone(),
        delay_ns: 250_000_000,
    });
    let report = run_sim(
        clock,
        workload,
        dispatcher,
        StopConfig {
            total_expected_requests: Some(2),
            ..StopConfig::default()
        },
    );

    assert_eq!(
        report
            .turns
            .iter()
            .map(|turn| turn.issued_offset_ns / 1_000_000)
            .collect::<Vec<_>>(),
        vec![100, 400]
    );
    assert_eq!(report.performance.request_counts.completed_requests, 0);
    assert_eq!(prefill.stats().acquire_count, 2);
    assert_eq!(prefill.stats().release_count, 2);
}

#[test]
fn think_time_defers_queue_insertion_and_session_stop_drains_the_chain() {
    let workload = Rc::new(
        RequestRateWorkload::new(rate_config(Some(1), None), synthetic(2, Some(250))).unwrap(),
    );
    let sessions = workload.session_slots().unwrap();
    let clock = Rc::new(SimClock::new());
    let dispatcher = SimDispatcher::new(clock.clone(), Some(10_000_000), 0);
    let report = run_sim(
        clock,
        workload,
        dispatcher,
        StopConfig {
            expected_num_sessions: Some(1),
            ..StopConfig::default()
        },
    );

    assert_eq!(
        report
            .turns
            .iter()
            .map(|turn| turn.issued_offset_ns / 1_000_000)
            .collect::<Vec<_>>(),
        vec![100, 400]
    );
    assert_eq!(report.performance.request_counts.num_requests, 2);
    assert_eq!(sessions.stats().acquire_count, 1);
    assert_eq!(sessions.stats().release_count, 1);
}

#[test]
fn skipped_session_ticks_retry_the_cached_sampler_draw() {
    let source = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(common::prepared_source_from_conversations(
            serde_json::json!([
                {"session_id":"a","turns":[{"text":"a0","output_length":1}]},
                {"session_id":"b","turns":[{"text":"b0","output_length":1}]},
                {"session_id":"c","turns":[{"text":"c0","output_length":1}]}
            ]),
            "model",
            1,
        ));
    let workload = Rc::new(RequestRateWorkload::new(rate_config(Some(1), None), source).unwrap());
    let clock = Rc::new(SimClock::new());
    let dispatcher = SimDispatcher::new(clock.clone(), Some(250_000_000), 0);
    let report = run_sim(
        clock,
        workload,
        dispatcher,
        StopConfig {
            total_expected_requests: Some(2),
            ..StopConfig::default()
        },
    );

    assert_eq!(
        report
            .turns
            .iter()
            .map(|turn| (
                turn.conversation_id.as_deref(),
                turn.issued_offset_ns / 1_000_000
            ))
            .collect::<Vec<_>>(),
        vec![(Some("a"), 100), (Some("b"), 400)]
    );
}

#[test]
fn duration_bound_stops_at_the_clock_boundary_and_drains_inflight_turns() {
    let workload =
        Rc::new(RequestRateWorkload::new(rate_config(None, None), synthetic(1, None)).unwrap());
    let clock = Rc::new(SimClock::new());
    let dispatcher = SimDispatcher::new(clock.clone(), Some(75_000_000), 100_000_000);
    let report = run_sim(
        clock,
        workload,
        dispatcher,
        StopConfig {
            expected_duration_ns: Some(250_000_000),
            ..StopConfig::default()
        },
    );

    assert_eq!(
        report
            .turns
            .iter()
            .map(|turn| turn.issued_offset_ns / 1_000_000)
            .collect::<Vec<_>>(),
        vec![100, 200]
    );
    assert_eq!(report.performance.request_counts.completed_requests, 2);
    assert_eq!(report.performance.throughput.wall_time_ms, 375.0);
}
