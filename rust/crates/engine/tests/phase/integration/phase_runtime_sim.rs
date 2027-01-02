// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! End-to-end phased scheduled-runtime coverage over virtual time.

use std::cell::{Cell, RefCell};
use std::future::Future;
use std::pin::pin;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::task::{Context, Poll, Wake, Waker};

use aiperf_core::clock::Clock;
use aiperf_core::clock::SimClock;
use aiperf_core::dispatch::turn::TurnToSend;
use aiperf_core::model::exchange::credit::IssuedCredit;
use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
use aiperf_core::model::exchange::dispatch::RequestObserver;
use aiperf_core::model::exchange::dispatch::TurnRecordProcessor;
use aiperf_core::model::exchange::measure::ModelResponseMetadata;
use aiperf_core::model::exchange::measure::RequestTrace;
use aiperf_core::model::exchange::measure::TurnDispatchOutcome;
use aiperf_core::model::report::metric_tag::MetricTagId;
use aiperf_core::protocol::protocol_dto::ArrivalPattern;
use aiperf_core::protocol::runner_v2::FailureStageV2;
use aiperf_core::request_execution::credit::{CreditCancellation, CreditResponses};
use aiperf_workloads::adaptive::SlotPool;
use aiperf_workloads::adaptive::intervals::make_interval_generator;
use aiperf_workloads::multiturn::ConversationSource;
use aiperf_workloads::prepared_run::PreparedRunFailure;
use aiperf_workloads::scheduling::phase_sidecar::ScheduledPhaseSidecar;
use aiperf_workloads::scheduling::request_rate::RequestRateWorkload;
use aiperf_workloads::scheduling::scheduled::{
    ScheduledAncillaryPolicies, ScheduledRuntime, SingleTurnDatasetWorkload, TurnCreditReport,
    TurnCreditReportKind, TurnCreditTransport, TurnDispatcher, Workload,
};
use aiperf_workloads::timing::{
    DISABLED_PROGRESS_INTERVAL_NS, GracePeriod, LinearRamp, PhaseBranchStats, PhaseConfig,
    PhaseKind, PhaseObserver, PhaseStats, RampDriver, RamperConfig, ScheduledPhaseController,
    StopConfig,
};
use async_trait::async_trait;
use tokio::task::LocalSet;
use {
    aiperf_workloads::scheduled_phase::RampScheduledPhaseController,
    aiperf_workloads::scheduled_phase::ScheduledPhaseResources,
    aiperf_workloads::scheduled_phase::SlotPoolPhaseResources,
    aiperf_workloads::scheduled_phase::runtime::ScheduledPhasePlan,
    aiperf_workloads::scheduled_phase::runtime::run_scheduled_phases,
};

use crate::phase_integration::common;

#[derive(Clone, Debug, PartialEq, Eq)]
enum PhaseEvent {
    Start(String, i64),
    Complete(String, i64),
}

struct TimelineObserver {
    clock: Rc<SimClock>,
    events: RefCell<Vec<PhaseEvent>>,
}

impl PhaseObserver for TimelineObserver {
    fn on_phase_start(&self, _config: &PhaseConfig, stats: PhaseStats) {
        self.events
            .borrow_mut()
            .push(PhaseEvent::Start(stats.phase_id, self.clock.now_ns()));
    }

    fn on_progress(&self, _stats: PhaseStats) {}

    fn on_sending_complete(&self, _stats: PhaseStats) {}

    fn on_phase_complete(&self, stats: PhaseStats, _branch_stats: Option<PhaseBranchStats>) {
        self.events
            .borrow_mut()
            .push(PhaseEvent::Complete(stats.phase_id, self.clock.now_ns()));
    }
}

struct DelayedDispatcher {
    clock: Rc<SimClock>,
    dispatched: Cell<usize>,
    first_delay_ns: i64,
}

#[async_trait(?Send)]
impl TurnDispatcher for DelayedDispatcher {
    async fn dispatch_turn(
        &self,
        turn: TurnToSend,
        observer: &dyn RequestObserver,
        on_first_token: &dyn Fn(i64),
    ) -> anyhow::Result<TurnDispatchOutcome> {
        let index = self.dispatched.get();
        self.dispatched.set(index + 1);
        let delay_ns = if index == 0 { self.first_delay_ns } else { 5 };
        let start_ns = self.clock.now_ns();
        observer.on_admit(turn.uuid, start_ns, 0);
        self.clock.clone().sleep(delay_ns).await;
        on_first_token(delay_ns);
        observer.on_token(turn.uuid, self.clock.now_ns());
        observer.on_terminal(turn.uuid, ReplayTerminalStatus::Completed);
        Ok(TurnDispatchOutcome {
            completion_error:
                aiperf_core::model::exchange::measure::observe::CompletionError::Unknown,
            start_ns,
            end_ns: self.clock.now_ns(),
            // This simulated dispatcher has no transport frames: the
            // completion event is the only content signal.
            last_content_ns: Some(self.clock.now_ns()),
            terminal: ReplayTerminalStatus::Completed,
            response_text: "ok".into(),
            model_response: ModelResponseMetadata::default(),
            prompt_tokens: Some(turn.input_length as u64),
            completion_tokens: Some(1),
            http: RequestTrace::default(),
            chat_capture: None,
        })
    }
}

#[test]
fn scenario_duration_grace_completes_request_in_flight_at_deadline() {
    const SECOND_NS: i64 = 1_000_000_000;
    let clock = Rc::new(SimClock::new());
    let dispatcher: Rc<dyn TurnDispatcher> = Rc::new(DelayedDispatcher {
        clock: clock.clone(),
        dispatched: Cell::new(0),
        first_delay_ns: 1820 * SECOND_NS,
    });
    let config = PhaseConfig::new(
        "profiling",
        PhaseKind::Profiling,
        StopConfig {
            expected_duration_ns: Some(1800 * SECOND_NS),
            ..StopConfig::default()
        },
    )
    .with_grace_period(GracePeriod::Finite(30 * SECOND_NS))
    .with_runtime_intervals(DISABLED_PROGRESS_INTERVAL_NS, 10 * SECOND_NS);
    let plans = vec![ScheduledPhasePlan::new(
        config,
        one_request_workload(),
        ScheduledAncillaryPolicies::default(),
    )];
    let clock_dyn: Rc<dyn Clock> = clock.clone();
    let observer: Rc<dyn PhaseObserver> = Rc::new(TimelineObserver {
        clock: clock.clone(),
        events: RefCell::new(Vec::new()),
    });
    let report = drive_sim(clock.clone(), async move {
        run_scheduled_phases(
            plans,
            clock_dyn,
            dispatcher,
            observer,
            aiperf_results::metrics::native_report_observer_factory(),
        )
        .await
    })
    .expect("scenario grace lets the in-flight request finish");
    let stats = &report.phases[0];
    assert_eq!(stats.grace_period, GracePeriod::Finite(30 * SECOND_NS));
    assert_eq!(stats.final_requests_sent, Some(1));
    assert_eq!(stats.final_requests_completed, Some(1));
    assert_eq!(stats.final_request_errors, Some(0));
    assert_eq!(stats.final_requests_cancelled, Some(0));
    assert!(!stats.was_cancelled);
    assert!(!stats.grace_period_timeout_triggered);
    assert_eq!(stats.requests_end_ns, Some(1820 * SECOND_NS));
    assert_eq!(clock.now_ns(), 1820 * SECOND_NS);
}

#[test]
fn s2_production_adapter_uses_the_absolute_grace_deadline_and_settles_cancellation() {
    for (return_at, expected_end, expected_cancelled) in [(110, 110, 0), (130, 120, 1)] {
        let clock = Rc::new(SimClock::new());
        let dispatcher: Rc<dyn TurnDispatcher> = Rc::new(DelayedDispatcher {
            clock: clock.clone(),
            dispatched: Cell::new(0),
            first_delay_ns: return_at,
        });
        let capture = Rc::new(TerminalCapture::default());
        let observer = Rc::new(TimelineObserver {
            clock: clock.clone(),
            events: RefCell::new(Vec::new()),
        });
        let phase_observer: Rc<dyn PhaseObserver> = observer.clone();
        let config = PhaseConfig::new(
            "profiling",
            PhaseKind::Profiling,
            StopConfig {
                total_expected_requests: Some(1),
                expected_duration_ns: Some(100),
                ..StopConfig::default()
            },
        )
        .with_grace_period(GracePeriod::Finite(20))
        .with_runtime_intervals(DISABLED_PROGRESS_INTERVAL_NS, 30);
        let plan = ScheduledPhasePlan::new(
            config,
            one_request_workload(),
            ScheduledAncillaryPolicies::default(),
        )
        .with_record_processors(vec![capture.clone()]);
        let clock_dyn: Rc<dyn Clock> = clock.clone();

        let report = drive_sim(clock.clone(), async move {
            run_scheduled_phases(
                vec![plan],
                clock_dyn,
                dispatcher,
                phase_observer,
                aiperf_results::metrics::native_report_observer_factory(),
            )
            .await
        })
        .expect("production finalization settles the cancelled dispatch");

        let stats = &report.phases[0];
        assert_eq!(clock.now_ns(), expected_end, "return_at={return_at}");
        assert_eq!(stats.final_requests_sent, Some(1), "return_at={return_at}");
        assert_eq!(
            stats.final_requests_cancelled,
            Some(expected_cancelled),
            "return_at={return_at}"
        );
        assert_eq!(stats.in_flight_requests, 0);
        assert!(!stats.timeout_triggered, "the count bound closed issuance");
        assert_eq!(
            stats.grace_period_timeout_triggered,
            expected_cancelled == 1
        );
        assert!(!stats.cancel_drain_timeout_triggered);
        assert!(!stats.forced_completion);
        assert_eq!(
            stats.completion_reason,
            Some(if expected_cancelled == 1 {
                aiperf_workloads::timing::PhaseCompletionReason::GraceTimeout
            } else {
                aiperf_workloads::timing::PhaseCompletionReason::Completed
            })
        );
        assert_eq!(report.reports.len(), 1);
        assert_eq!(
            observer
                .events
                .borrow()
                .iter()
                .filter(|event| matches!(event, PhaseEvent::Complete(_, _)))
                .count(),
            1
        );
        // Phase-wide cancellation aborts dispatch before it yields an outcome.
        // The oracle likewise returns the cancelled credit without a record.
        assert_eq!(
            capture.terminals.borrow().as_slice(),
            if expected_cancelled == 1 {
                &[]
            } else {
                &[ReplayTerminalStatus::Completed][..]
            }
        );
    }
}

#[test]
fn scheduled_runtime_uses_real_phase_handoff_and_finalizes_reports_after_returns() {
    let clock = Rc::new(SimClock::new());
    let observer = Rc::new(TimelineObserver {
        clock: clock.clone(),
        events: RefCell::new(Vec::new()),
    });
    let dispatcher: Rc<dyn TurnDispatcher> = Rc::new(DelayedDispatcher {
        clock: clock.clone(),
        dispatched: Cell::new(0),
        first_delay_ns: 20,
    });
    let clock_dyn: Rc<dyn Clock> = clock.clone();
    let phase_observer: Rc<dyn PhaseObserver> = observer.clone();
    let plans = vec![
        ScheduledPhasePlan::new(
            phase_config("predecessor", PhaseKind::Profiling, true),
            one_request_workload(),
            ScheduledAncillaryPolicies::default(),
        ),
        ScheduledPhasePlan::new(
            phase_config("profiling", PhaseKind::Profiling, false),
            one_request_workload(),
            ScheduledAncillaryPolicies::default(),
        ),
    ];

    let report = drive_sim(clock.clone(), async move {
        run_scheduled_phases(
            plans,
            clock_dyn,
            dispatcher,
            phase_observer,
            aiperf_results::metrics::native_report_observer_factory(),
        )
        .await
    })
    .unwrap();

    assert_eq!(clock.now_ns(), 20);
    assert_eq!(report.phases.len(), 2);
    assert_eq!(report.phases[0].final_requests_completed, Some(1));
    assert_eq!(report.phases[1].final_requests_completed, Some(1));
    assert_eq!(report.reports.len(), 2);
    assert_eq!(report.reports[0].phase_id, "predecessor");
    assert_eq!(report.reports[1].phase_id, "profiling");
    assert_eq!(
        report.reports[0]
            .report
            .performance
            .request_counts
            .completed_requests,
        1
    );
    assert_eq!(
        report.reports[1]
            .report
            .performance
            .request_counts
            .completed_requests,
        1
    );
    let events = observer.events.borrow();
    assert!(events.contains(&PhaseEvent::Start("predecessor".into(), 0)));
    assert!(events.contains(&PhaseEvent::Start("profiling".into(), 0)));
    assert!(events.contains(&PhaseEvent::Complete("profiling".into(), 5)));
    assert!(events.contains(&PhaseEvent::Complete("predecessor".into(), 20)));
}

/// A dispatcher whose every turn terminates as [`ReplayTerminalStatus::Failed`],
/// so the run trips `--failed-request-threshold`.
struct FailingDispatcher {
    clock: Rc<SimClock>,
    dispatched: Cell<usize>,
}

#[async_trait(?Send)]
impl TurnDispatcher for FailingDispatcher {
    async fn dispatch_turn(
        &self,
        turn: TurnToSend,
        observer: &dyn RequestObserver,
        _on_first_token: &dyn Fn(i64),
    ) -> anyhow::Result<TurnDispatchOutcome> {
        self.dispatched.set(self.dispatched.get() + 1);
        let start_ns = self.clock.now_ns();
        observer.on_admit(turn.uuid, start_ns, 0);
        self.clock.clone().sleep(1).await;
        observer.on_terminal(turn.uuid, ReplayTerminalStatus::Failed);
        Ok(TurnDispatchOutcome {
            completion_error:
                aiperf_core::model::exchange::measure::observe::CompletionError::Unknown,
            start_ns,
            end_ns: self.clock.now_ns(),
            // This simulated dispatcher has no transport frames: the
            // completion event is the only content signal.
            last_content_ns: Some(self.clock.now_ns()),
            terminal: ReplayTerminalStatus::Failed,
            response_text: String::new(),
            model_response: ModelResponseMetadata::default(),
            prompt_tokens: Some(turn.input_length as u64),
            completion_tokens: None,
            http: RequestTrace::default(),
            chat_capture: None,
        })
    }
}

/// Build a source of `count` independent single-turn sessions so a workload
/// can issue `count` distinct requests (unlike [`one_request_workload`],
/// whose single session only supports one).
async fn multi_request_source_with_prefix(
    count: usize,
    model: &str,
    session_prefix: &str,
) -> Box<dyn ConversationSource> {
    let sessions: Vec<serde_json::Value> = (0..count)
        .map(|index| {
            serde_json::json!({
                "session_id": format!("{session_prefix}-{index}"),
                "turns": [{"text": "hello", "output_length": 1}],
            })
        })
        .collect();
    common::prepared_source_from_conversations(serde_json::json!(sessions), model, 1).await
}

async fn multi_request_source(count: usize, model: &str) -> Box<dyn ConversationSource> {
    let sessions: Vec<serde_json::Value> = (0..count)
        .map(|index| {
            serde_json::json!({
                "session_id": format!("session-{index}"),
                "turns": [{"text": "hello", "output_length": 1}],
            })
        })
        .collect();
    common::prepared_source_from_conversations(serde_json::json!(sessions), model, 1).await
}

fn failing_workload(count: usize) -> Rc<dyn Workload> {
    let source = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(multi_request_source(count, "model"));
    Rc::new(SingleTurnDatasetWorkload::new(source, count).unwrap())
}

/// A dispatcher whose FIRST turn fails with a transport-style `Err` — no
/// terminal observation, no outcome — and whose remaining turns complete. The
/// `Err` arm of `ScheduledRuntime::issue_turn_internal` must synthesize the
/// `Failed` terminal and outcome itself
/// (`aiperf_workloads::scheduling::scheduled`).
struct FirstTurnErrorDispatcher {
    clock: Rc<SimClock>,
    dispatched: Cell<usize>,
}

#[async_trait(?Send)]
impl TurnDispatcher for FirstTurnErrorDispatcher {
    async fn dispatch_turn(
        &self,
        turn: TurnToSend,
        observer: &dyn RequestObserver,
        _on_first_token: &dyn Fn(i64),
    ) -> anyhow::Result<TurnDispatchOutcome> {
        let index = self.dispatched.get();
        self.dispatched.set(index + 1);
        let start_ns = self.clock.now_ns();
        observer.on_admit(turn.uuid, start_ns, 0);
        self.clock.clone().sleep(1).await;
        if index == 0 {
            // The dispatch itself failed before any terminal observation — the
            // native analogue of the oracle credit whose processing throws
            // mid-path.
            return Err(anyhow::anyhow!("injected dispatch failure"));
        }
        observer.on_terminal(turn.uuid, ReplayTerminalStatus::Completed);
        Ok(TurnDispatchOutcome {
            completion_error:
                aiperf_core::model::exchange::measure::observe::CompletionError::Unknown,
            start_ns,
            end_ns: self.clock.now_ns(),
            // This simulated dispatcher has no transport frames: the
            // completion event is the only content signal.
            last_content_ns: Some(self.clock.now_ns()),
            terminal: ReplayTerminalStatus::Completed,
            response_text: "ok".into(),
            model_response: ModelResponseMetadata::default(),
            prompt_tokens: Some(turn.input_length as u64),
            completion_tokens: Some(1),
            http: RequestTrace::default(),
            chat_capture: None,
        })
    }
}

/// Captures every terminal outcome the record path receives.
#[derive(Default)]
struct TerminalCapture {
    terminals: RefCell<Vec<ReplayTerminalStatus>>,
}

#[async_trait(?Send)]
impl TurnRecordProcessor for TerminalCapture {
    async fn process(
        &self,
        _credit: &IssuedCredit,
        outcome: &TurnDispatchOutcome,
    ) -> anyhow::Result<()> {
        self.terminals.borrow_mut().push(outcome.terminal);
        Ok(())
    }
}

/// Upstream ai-dynamo/aiperf#1273: the pinned Python oracle gates
/// phase completion on a record-count barrier (`success + error >=
/// final_requests_completed`; pinned aiperf @ 62510dc2b) with no timeout, so a
/// credit counted complete without emitting a record hangs the run. Native has
/// no record-count barrier: phase completion is return-count-based
/// (the workloads timing phase progress accounting), and the terminal return
/// and the record are settled from the same outcome in the same call
/// (`ScheduledRuntime::settle_turn`, `aiperf_workloads::scheduling::scheduled`).
/// This pins that accounting shape end to end: a request-count-based profiling
/// phase whose first request fails at dispatch must COMPLETE — the errored
/// terminal closes the accounting and reaches the record path — with no
/// deadline, grace, drain, or force rung of the escalation ladder firing.
///
/// The phase's periodic progress loop is disabled so a regression that leaves
/// the barrier open has no clock events left to service and fails here as a
/// deterministic `drive_sim` deadlock panic instead of spinning forever.
#[test]
fn errored_credit_closes_completion_accounting_and_reaches_the_record_path() {
    let clock = Rc::new(SimClock::new());
    let dispatcher: Rc<dyn TurnDispatcher> = Rc::new(FirstTurnErrorDispatcher {
        clock: clock.clone(),
        dispatched: Cell::new(0),
    });
    let capture = Rc::new(TerminalCapture::default());
    let capture_dyn: Rc<dyn TurnRecordProcessor> = capture.clone();
    let observer: Rc<dyn PhaseObserver> = Rc::new(TimelineObserver {
        clock: clock.clone(),
        events: RefCell::new(Vec::new()),
    });
    let plans = vec![
        ScheduledPhasePlan::new(
            phase_config_with_count("profiling", PhaseKind::Profiling, false, 3)
                .with_runtime_intervals(DISABLED_PROGRESS_INTERVAL_NS, 50),
            failing_workload(3),
            ScheduledAncillaryPolicies::default(),
        )
        .with_record_processors(vec![capture_dyn]),
    ];
    let clock_dyn: Rc<dyn Clock> = clock.clone();

    let report = drive_sim(clock, async move {
        run_scheduled_phases(
            plans,
            clock_dyn,
            dispatcher,
            observer,
            aiperf_results::metrics::native_report_observer_factory(),
        )
        .await
    })
    .expect("a failed request degrades to a completed phase, never a hang");

    let stats = &report.phases[0];
    assert_eq!(
        stats.completion_reason,
        Some(aiperf_workloads::timing::PhaseCompletionReason::Completed),
        "the phase completes on the merits: every sent credit reached a terminal"
    );
    assert_eq!(stats.final_requests_sent, Some(3));
    assert_eq!(
        stats.final_requests_completed,
        Some(3),
        "the errored credit counts toward completion (successes + errors)"
    );
    assert_eq!(stats.final_request_errors, Some(1));
    assert!(
        !stats.timeout_triggered
            && !stats.grace_period_timeout_triggered
            && !stats.cancel_drain_timeout_triggered
            && !stats.forced_completion
            && !stats.was_cancelled,
        "no escalation-ladder rung fired: {stats:?}"
    );
    let terminals = capture.terminals.borrow();
    assert_eq!(
        terminals.len(),
        3,
        "every settled credit reached the record path"
    );
    assert_eq!(
        terminals
            .iter()
            .filter(|terminal| **terminal == ReplayTerminalStatus::Failed)
            .count(),
        1,
        "the dispatch-failed credit's synthesized Failed outcome was processed: {terminals:?}"
    );
    assert_eq!(
        terminals
            .iter()
            .filter(|terminal| **terminal == ReplayTerminalStatus::Completed)
            .count(),
        2
    );
}

/// Python's `failed_request_threshold` aborts the *entire run* once tripped:
/// later phases must never start. This mirrors that by giving phase one an
/// all-failing workload large enough to clear the abort gate's grace floor
/// (`max(concurrency, 10)` returns) and a threshold low enough to trip on the
/// resulting 100% failure rate, then asserting phase two's dispatcher never
/// saw a single request.
#[test]
fn failed_request_threshold_aborts_whole_run() {
    let clock = Rc::new(SimClock::new());
    let dispatcher = Rc::new(FailingDispatcher {
        clock: clock.clone(),
        dispatched: Cell::new(0),
    });
    let dispatcher_dyn: Rc<dyn TurnDispatcher> = dispatcher.clone();
    let observer: Rc<dyn PhaseObserver> = Rc::new(TimelineObserver {
        clock: clock.clone(),
        events: RefCell::new(Vec::new()),
    });
    let plans = vec![
        ScheduledPhasePlan::new(
            phase_config_with_count("phase-one", PhaseKind::Profiling, false, 10)
                .with_failed_request_threshold(Some(0.5)),
            failing_workload(10),
            ScheduledAncillaryPolicies::default(),
        ),
        ScheduledPhasePlan::new(
            phase_config("phase-two", PhaseKind::Profiling, false),
            failing_workload(1),
            ScheduledAncillaryPolicies::default(),
        ),
    ];
    let clock_dyn: Rc<dyn Clock> = clock.clone();

    let result = drive_sim(clock, async move {
        run_scheduled_phases(
            plans,
            clock_dyn,
            dispatcher_dyn,
            observer,
            aiperf_results::metrics::native_report_observer_factory(),
        )
        .await
    });

    let error = result.expect_err("failed_request_threshold must abort the whole run");
    assert_threshold_abort_envelope(&error);
    // Only phase one's 10 requests were ever dispatched; phase two never ran.
    assert_eq!(dispatcher.dispatched.get(), 10);
}

/// The same abort must survive a *seamless* non-final phase, whose drain
/// window closes after `run()` returns: the gate trips while the orchestrator
/// has already moved on, so the reason has to be re-published from the
/// background cleanup rather than read once inline. Without that, the run
/// completes successfully and the threshold is silently ignored.
#[test]
fn failed_request_threshold_aborts_whole_run_from_seamless_phase() {
    let clock = Rc::new(SimClock::new());
    let dispatcher = Rc::new(FailingDispatcher {
        clock: clock.clone(),
        dispatched: Cell::new(0),
    });
    let dispatcher_dyn: Rc<dyn TurnDispatcher> = dispatcher.clone();
    let observer: Rc<dyn PhaseObserver> = Rc::new(TimelineObserver {
        clock: clock.clone(),
        events: RefCell::new(Vec::new()),
    });
    let plans = vec![
        ScheduledPhasePlan::new(
            phase_config_with_count("phase-one", PhaseKind::Profiling, true, 10)
                .with_failed_request_threshold(Some(0.5)),
            failing_workload(10),
            ScheduledAncillaryPolicies::default(),
        ),
        ScheduledPhasePlan::new(
            phase_config_with_count("phase-two", PhaseKind::Profiling, false, 5),
            failing_workload(5),
            ScheduledAncillaryPolicies::default(),
        ),
    ];
    let clock_dyn: Rc<dyn Clock> = clock.clone();

    let result = drive_sim(clock, async move {
        run_scheduled_phases(
            plans,
            clock_dyn,
            dispatcher_dyn,
            observer,
            aiperf_results::metrics::native_report_observer_factory(),
        )
        .await
    });

    // A seamless phase overlaps its successor by construction, so the
    // contract here is not "phase two never issued" but "the run fails".
    let error = result.expect_err("failed_request_threshold must abort the whole run");
    assert_threshold_abort_envelope(&error);
}

/// Both the scheduled and the graph execution paths build this envelope from
/// the one shared `profile_cancel_abort_error` helper, so a breach
/// carries the same stage and code whichever path ran, and the runner-built
/// reason is the message verbatim — not re-prefixed with the condition it
/// already names.
fn assert_threshold_abort_envelope(error: &anyhow::Error) {
    let failure = error
        .downcast_ref::<PreparedRunFailure>()
        .unwrap_or_else(|| panic!("structured threshold failure, got: {error:#}"));
    assert_eq!(failure.stage, FailureStageV2::Execution);
    assert_eq!(failure.code, "failed_request_threshold");
    assert_eq!(
        failure.message,
        "10/10 profiling requests failed (100.0%), exceeding the --failed-request-threshold limit of 50.0%. Check inference server logs."
    );
    let abort = error
        .downcast_ref::<aiperf_workloads::scheduled_phase::runtime::ProfileCancelAbort>()
        .expect("oracle ProfileCancelAbort type is retained under the envelope");
    assert_eq!(abort.reason, "failed_request_threshold");
    assert_eq!(abort.reason_detail, failure.message);
    assert_eq!(abort.to_string(), failure.message);
}

#[test]
fn production_adapter_debt_drains_shared_capacity_during_seamless_handoff() {
    let clock = Rc::new(SimClock::new());
    let starts = Rc::new(RefCell::new(Vec::new()));
    let dispatcher: Rc<dyn TurnDispatcher> = Rc::new(DebtDispatcher {
        clock: clock.clone(),
        starts: starts.clone(),
        dispatched: Cell::new(0),
    });
    let observer = Rc::new(TimelineObserver {
        clock: clock.clone(),
        events: RefCell::new(Vec::new()),
    });
    let pool = Rc::new(SlotPool::new(0));
    let resources: Rc<dyn ScheduledPhaseResources> =
        Rc::new(SlotPoolPhaseResources::new(Some(pool.clone()), None));
    let plans = vec![
        ScheduledPhasePlan::new(
            phase_config_with_count("predecessor", PhaseKind::Profiling, true, 4)
                .with_concurrency(Some(4), None),
            shared_slot_workload(4, pool.clone()),
            ScheduledAncillaryPolicies::default(),
        )
        .with_resources(resources.clone()),
        ScheduledPhasePlan::new(
            phase_config("profiling", PhaseKind::Profiling, false).with_concurrency(Some(3), None),
            shared_slot_workload(1, pool.clone()),
            ScheduledAncillaryPolicies::default(),
        )
        .with_resources(resources),
    ];
    let clock_dyn: Rc<dyn Clock> = clock.clone();
    let phase_observer: Rc<dyn PhaseObserver> = observer.clone();

    let report = drive_sim(clock.clone(), async move {
        run_scheduled_phases(
            plans,
            clock_dyn,
            dispatcher,
            phase_observer,
            aiperf_results::metrics::native_report_observer_factory(),
        )
        .await
    })
    .unwrap();

    assert_eq!(report.phases[0].final_requests_completed, Some(4));
    assert_eq!(report.phases[1].final_requests_completed, Some(1));
    assert_eq!(starts.borrow().as_slice(), &[0, 0, 0, 0, 5]);
    assert_eq!(pool.current_limit(), 3);
    assert_eq!(pool.debt(), 0);
    assert_eq!(clock.now_ns(), 20);
    let events = observer.events.borrow();
    assert!(events.contains(&PhaseEvent::Start("profiling".into(), 0)));
    assert!(events.contains(&PhaseEvent::Complete("predecessor".into(), 20)));
}

/// Regression coverage: a `type: concurrency` phase lowers to a
/// `RequestRateWorkload` paced by `ConcurrencyBurst` (every tick immediately due)
/// over the run-wide shared session pool. A seamless receiver starts at its
/// predecessor's sending-complete, while the predecessor's in-flight sessions
/// still hold every slot, so the receiver's first issuance finds no slot and
/// parks. That park must also wake on the predecessor's pool releases: waiting
/// only on the receiver phase's own progress signal, which a phase that has
/// issued nothing never fires, sends zero requests and deadlocks the run (here
/// `drive_sim` panics on the eventless pend).
#[test]
fn seamless_concurrency_receiver_issues_while_predecessor_drains() {
    let clock = Rc::new(SimClock::new());
    let starts = Rc::new(RefCell::new(Vec::new()));
    let dispatcher: Rc<dyn TurnDispatcher> = Rc::new(DebtDispatcher {
        clock: clock.clone(),
        starts: starts.clone(),
        dispatched: Cell::new(0),
    });
    let observer = Rc::new(TimelineObserver {
        clock: clock.clone(),
        events: RefCell::new(Vec::new()),
    });
    // One session pool shared by every phase and resized in place at each
    // boundary — exactly what `native_scheduled_resources` builds on the lowered
    // full-engine path so a seamless handoff keeps the predecessor's guards live.
    let pool = Rc::new(SlotPool::new(1));
    let resources: Rc<dyn ScheduledPhaseResources> =
        Rc::new(SlotPoolPhaseResources::new(Some(pool.clone()), None));
    // Periodic progress reporting would keep scheduling clock events for a parked
    // receiver, hiding the deadlock from `drive_sim`'s eventless-pend panic; the
    // offline single engine disables it for the same class of reason.
    let plans = vec![
        ScheduledPhasePlan::new(
            phase_config_with_count("predecessor", PhaseKind::Profiling, true, 4)
                .with_concurrency(Some(2), None)
                .with_runtime_intervals(DISABLED_PROGRESS_INTERVAL_NS, 50),
            concurrency_burst_workload(4, pool.clone(), "predecessor"),
            ScheduledAncillaryPolicies::default(),
        )
        .with_resources(resources.clone()),
        ScheduledPhasePlan::new(
            phase_config_with_count("profiling", PhaseKind::Profiling, false, 2)
                .with_concurrency(Some(2), None)
                .with_runtime_intervals(DISABLED_PROGRESS_INTERVAL_NS, 50),
            concurrency_burst_workload(2, pool.clone(), "profiling"),
            ScheduledAncillaryPolicies::default(),
        )
        .with_resources(resources),
    ];
    let clock_dyn: Rc<dyn Clock> = clock.clone();
    let phase_observer: Rc<dyn PhaseObserver> = observer.clone();

    let report = drive_sim(clock.clone(), async move {
        run_scheduled_phases(
            plans,
            clock_dyn,
            dispatcher,
            phase_observer,
            aiperf_results::metrics::native_report_observer_factory(),
        )
        .await
    })
    .unwrap();

    assert_eq!(report.phases[0].final_requests_completed, Some(4));
    assert_eq!(report.phases[1].final_requests_completed, Some(2));

    // Genuine overlap: the receiver's first dispatch lands while the predecessor
    // is still draining (before `predecessor` completes), not after a full drain.
    let events = observer.events.borrow();
    let predecessor_complete_ns = events
        .iter()
        .find_map(|event| match event {
            PhaseEvent::Complete(id, at_ns) if id == "predecessor" => Some(*at_ns),
            _ => None,
        })
        .expect("predecessor completed");
    let starts = starts.borrow();
    assert_eq!(
        starts.len(),
        6,
        "predecessor's 4 plus profiling's 2 dispatches"
    );
    assert!(
        starts[4] < predecessor_complete_ns,
        "profiling's first dispatch at {} must precede predecessor's completion at {predecessor_complete_ns}",
        starts[4],
    );
}

/// A seamless successor starts routing credits while its predecessor's are
/// still outstanding, and both phases' credits return on the dispatcher's one
/// return stream. Every return must settle in the phase that routed it, so the
/// run owns a single return reader: a per-phase reader on that shared stream
/// receives the other phase's returns, finds no outstanding entry for them, and
/// drops them, leaving the predecessor undrained and the run deadlocked (here
/// `drive_sim` panics on the eventless pend). The native
/// `profile --dry-run --dry-run-clock sim` path reaches the same hang with a
/// concurrency predecessor followed by a seamless rate phase.
#[test]
fn seamless_credit_dispatch_settles_each_return_in_its_routing_phase() {
    let clock = Rc::new(SimClock::new());
    let dispatcher = Rc::new(SimCreditDispatcher::new(clock.clone(), 20));
    let observer = Rc::new(TimelineObserver {
        clock: clock.clone(),
        events: RefCell::new(Vec::new()),
    });
    // Periodic progress reporting would keep scheduling clock events for a
    // stuck phase, hiding the deadlock from `drive_sim`'s eventless-pend panic.
    let plans = vec![
        ScheduledPhasePlan::new(
            phase_config_with_count("predecessor", PhaseKind::Profiling, true, 2)
                .with_concurrency(Some(2), None)
                .with_runtime_intervals(DISABLED_PROGRESS_INTERVAL_NS, 50),
            concurrency_burst_workload(2, Rc::new(SlotPool::new(2)), "predecessor"),
            ScheduledAncillaryPolicies::default(),
        )
        .with_credit_dispatch(true),
        ScheduledPhasePlan::new(
            phase_config_with_count("profiling", PhaseKind::Profiling, false, 2)
                .with_concurrency(Some(2), None)
                .with_runtime_intervals(DISABLED_PROGRESS_INTERVAL_NS, 50),
            concurrency_burst_workload(2, Rc::new(SlotPool::new(2)), "profiling"),
            ScheduledAncillaryPolicies::default(),
        )
        .with_credit_dispatch(true),
    ];
    let clock_dyn: Rc<dyn Clock> = clock.clone();
    let dispatcher_dyn: Rc<dyn TurnDispatcher> = dispatcher.clone();
    let phase_observer: Rc<dyn PhaseObserver> = observer.clone();

    let report = drive_sim(clock, async move {
        run_scheduled_phases(
            plans,
            clock_dyn,
            dispatcher_dyn,
            phase_observer,
            aiperf_results::metrics::native_report_observer_factory(),
        )
        .await
    })
    .unwrap();

    assert_eq!(report.phases[0].final_requests_completed, Some(2));
    assert_eq!(report.phases[1].final_requests_completed, Some(2));
    // Every routed credit returned, and each phase completed only its own.
    assert_eq!(dispatcher.routed.get(), 4);

    // Genuine overlap: the successor started before the predecessor's slow
    // credit returned, so both phases' returns were interleaved on one stream.
    let events = observer.events.borrow();
    let profiling_start_ns = events
        .iter()
        .find_map(|event| match event {
            PhaseEvent::Start(id, at_ns) if id == "profiling" => Some(*at_ns),
            _ => None,
        })
        .expect("profiling started");
    let predecessor_complete_ns = events
        .iter()
        .find_map(|event| match event {
            PhaseEvent::Complete(id, at_ns) if id == "predecessor" => Some(*at_ns),
            _ => None,
        })
        .expect("predecessor completed");
    assert!(
        profiling_start_ns < 20 && predecessor_complete_ns >= 20,
        "profiling must start before the predecessor's slow credit returns: {events:?}"
    );
}

/// A centralized (credit) dispatcher over virtual time: each routed credit
/// returns out of band after a fixed delay on one shared, interleaved return
/// stream, the shape of a placement-owned credit transport.
struct SimCreditDispatcher {
    clock: Rc<SimClock>,
    first_delay_ns: i64,
    routed: Cell<usize>,
    reports_tx: tokio::sync::mpsc::UnboundedSender<TurnCreditReport>,
    reports_rx: RefCell<tokio::sync::mpsc::UnboundedReceiver<TurnCreditReport>>,
}

impl SimCreditDispatcher {
    fn new(clock: Rc<SimClock>, first_delay_ns: i64) -> Self {
        let (reports_tx, reports_rx) = tokio::sync::mpsc::unbounded_channel();
        Self {
            clock,
            first_delay_ns,
            routed: Cell::new(0),
            reports_tx,
            reports_rx: RefCell::new(reports_rx),
        }
    }
}

#[async_trait(?Send)]
impl TurnDispatcher for SimCreditDispatcher {
    async fn dispatch_turn(
        &self,
        _turn: TurnToSend,
        _observer: &dyn RequestObserver,
        _on_first_token: &dyn Fn(i64),
    ) -> anyhow::Result<TurnDispatchOutcome> {
        anyhow::bail!("credit-dispatch phases route every turn as a credit")
    }

    fn credit_transport(&self) -> Option<&dyn TurnCreditTransport> {
        Some(self)
    }
}

#[async_trait(?Send)]
impl TurnCreditTransport for SimCreditDispatcher {
    fn send_credit(
        &self,
        turn: TurnToSend,
        _cancellation: CreditCancellation,
        _responses: CreditResponses,
    ) -> anyhow::Result<()> {
        let index = self.routed.get();
        self.routed.set(index + 1);
        let delay_ns = if index == 0 { self.first_delay_ns } else { 5 };
        let clock = self.clock.clone();
        let reports = self.reports_tx.clone();
        tokio::task::spawn_local(async move {
            let start_ns = clock.now_ns();
            clock.clone().sleep(delay_ns).await;
            let outcome = TurnDispatchOutcome {
                completion_error:
                    aiperf_core::model::exchange::measure::observe::CompletionError::Unknown,
                start_ns,
                end_ns: clock.now_ns(),
                last_content_ns: Some(clock.now_ns()),
                terminal: ReplayTerminalStatus::Completed,
                response_text: "ok".into(),
                model_response: ModelResponseMetadata::default(),
                prompt_tokens: Some(turn.input_length as u64),
                completion_tokens: Some(1),
                http: RequestTrace::default(),
                chat_capture: None,
            };
            let _ = reports.send(TurnCreditReport {
                origin: aiperf_core::request_execution::dispatch::CreditReportOrigin::Worker,
                uuid: turn.uuid,
                kind: TurnCreditReportKind::CreditReturn(Box::new(Ok(outcome))),
            });
        });
        Ok(())
    }

    async fn next_credit_report(&self) -> Option<TurnCreditReport> {
        std::future::poll_fn(|context| self.reports_rx.borrow_mut().poll_recv(context)).await
    }

    fn cancel_credits(&self) {}

    fn local_worker_losses(&self) -> u64 {
        0
    }
}

/// The lowered shape of a `type: concurrency` phase: a request-rate workload
/// paced by `ConcurrencyBurst` (zero intervals — every tick is immediately due),
/// admitting through the run-wide shared session pool.
fn concurrency_burst_workload(
    count: usize,
    slots: Rc<SlotPool>,
    session_prefix: &str,
) -> Rc<dyn Workload> {
    let source = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(multi_request_source_with_prefix(
            count,
            "model",
            session_prefix,
        ));
    let intervals = Rc::new(RefCell::new(
        make_interval_generator(
            ArrivalPattern::ConcurrencyBurst,
            None,
            None,
            aiperf_core::rng::RngRoot::new(Some(0)),
        )
        .expect("concurrency-burst interval generator"),
    ));
    Rc::new(
        RequestRateWorkload::with_components(source, intervals, Some(slots), None)
            .expect("concurrency-burst workload"),
    )
}

#[test]
fn seamless_handoff_finishes_each_phase_sidecar_after_its_return_drain() {
    let clock = Rc::new(SimClock::new());
    let sidecar_events = Rc::new(RefCell::new(Vec::new()));
    let dispatcher: Rc<dyn TurnDispatcher> = Rc::new(DelayedDispatcher {
        clock: clock.clone(),
        dispatched: Cell::new(0),
        first_delay_ns: 20,
    });
    let observer: Rc<dyn PhaseObserver> = Rc::new(TimelineObserver {
        clock: clock.clone(),
        events: RefCell::new(Vec::new()),
    });
    let plans = vec![
        ScheduledPhasePlan::new(
            phase_config("first", PhaseKind::Profiling, true),
            one_request_workload(),
            ScheduledAncillaryPolicies::default(),
        )
        .with_sidecars(vec![Rc::new(RecordingSidecar::new(
            "first",
            clock.clone(),
            sidecar_events.clone(),
        ))]),
        ScheduledPhasePlan::new(
            phase_config("second", PhaseKind::Profiling, false),
            one_request_workload(),
            ScheduledAncillaryPolicies::default(),
        )
        .with_sidecars(vec![Rc::new(RecordingSidecar::new(
            "second",
            clock.clone(),
            sidecar_events.clone(),
        ))]),
    ];
    let clock_dyn: Rc<dyn Clock> = clock.clone();

    drive_sim(clock, async move {
        run_scheduled_phases(
            plans,
            clock_dyn,
            dispatcher,
            observer,
            aiperf_results::metrics::native_report_observer_factory(),
        )
        .await
    })
    .unwrap();

    assert_eq!(
        sidecar_events.borrow().as_slice(),
        &[
            ("first", "start", 0),
            ("second", "start", 0),
            ("second", "finish", 5),
            ("first", "finish", 20),
        ]
    );
}

#[test]
fn phased_api_joins_terminal_processors_after_the_phase_window_closes() {
    let clock = Rc::new(SimClock::new());
    let observer = Rc::new(TimelineObserver {
        clock: clock.clone(),
        events: RefCell::new(Vec::new()),
    });
    let dispatcher: Rc<dyn TurnDispatcher> = Rc::new(DelayedDispatcher {
        clock: clock.clone(),
        dispatched: Cell::new(1),
        first_delay_ns: 20,
    });
    let processor = Rc::new(DelayedProcessor {
        clock: clock.clone(),
        completed_at: Cell::new(None),
    });
    let processors: Vec<Rc<dyn TurnRecordProcessor>> = vec![processor.clone()];
    let plans = vec![
        ScheduledPhasePlan::new(
            phase_config("profiling", PhaseKind::Profiling, false),
            one_request_workload(),
            ScheduledAncillaryPolicies::default(),
        )
        .with_record_processors(processors),
    ];
    let clock_dyn: Rc<dyn Clock> = clock.clone();
    let phase_observer: Rc<dyn PhaseObserver> = observer.clone();

    let report = drive_sim(clock.clone(), async move {
        run_scheduled_phases(
            plans,
            clock_dyn,
            dispatcher,
            phase_observer,
            aiperf_results::metrics::native_report_observer_factory(),
        )
        .await
    })
    .unwrap();

    assert_eq!(report.phases[0].requests_end_ns, Some(5));
    assert_eq!(processor.completed_at.get(), Some(12));
    assert_eq!(clock.now_ns(), 12);
    assert!(
        observer
            .events
            .borrow()
            .contains(&PhaseEvent::Complete("profiling".into(), 5))
    );
}

#[test]
fn prepared_ramps_apply_before_issuance_and_stop_after_phase_returns() {
    let clock = Rc::new(SimClock::new());
    let pool = Rc::new(SlotPool::new(0));
    let pool_for_driver = pool.clone();
    let clock_dyn: Rc<dyn Clock> = clock.clone();
    let driver = RampDriver::new(
        clock_dyn.clone(),
        Box::new(LinearRamp::new(RamperConfig::new(1.0, 4.0, 100).unwrap())),
        move |value| pool_for_driver.set_limit(value as usize),
    );
    let controller: Rc<dyn ScheduledPhaseController> =
        Rc::new(RampScheduledPhaseController::new(vec![driver]));
    let resources: Rc<dyn ScheduledPhaseResources> =
        Rc::new(SlotPoolPhaseResources::new(Some(pool.clone()), None));
    let dispatcher: Rc<dyn TurnDispatcher> = Rc::new(DelayedDispatcher {
        clock: clock.clone(),
        dispatched: Cell::new(0),
        first_delay_ns: 20,
    });
    let observer: Rc<dyn PhaseObserver> = Rc::new(TimelineObserver {
        clock: clock.clone(),
        events: RefCell::new(Vec::new()),
    });
    let plan = ScheduledPhasePlan::new(
        phase_config("profiling", PhaseKind::Profiling, false).with_concurrency(Some(4), None),
        shared_slot_workload(1, pool.clone()),
        ScheduledAncillaryPolicies::default(),
    )
    .with_resources(resources)
    .with_controller(controller);

    let report = drive_sim(clock.clone(), async move {
        run_scheduled_phases(
            vec![plan],
            clock_dyn,
            dispatcher,
            observer,
            aiperf_results::metrics::native_report_observer_factory(),
        )
        .await
    })
    .unwrap();

    assert_eq!(report.phases[0].final_requests_completed, Some(1));
    assert_eq!(clock.now_ns(), 20);
    drive_sim(clock.clone(), clock.sleep(200));
    assert_eq!(pool.current_limit(), 1);
}

#[test]
fn seamless_handoff_stops_old_ramps_and_starts_fresh_phase_actuators() {
    let clock = Rc::new(SimClock::new());
    let pool = Rc::new(SlotPool::new(0));
    let applications = Rc::new(RefCell::new(Vec::new()));
    let make_controller = |phase: &'static str, target| {
        let captured = applications.clone();
        let slots = pool.clone();
        let setter_clock = clock.clone();
        let clock_dyn: Rc<dyn Clock> = clock.clone();
        let driver = RampDriver::new(
            clock_dyn,
            Box::new(LinearRamp::new(
                RamperConfig::new(1.0, target, 100).unwrap(),
            )),
            move |value| {
                captured
                    .borrow_mut()
                    .push((phase, setter_clock.now_ns(), value));
                slots.set_limit(value as usize);
            },
        );
        Rc::new(RampScheduledPhaseController::new(vec![driver])) as Rc<dyn ScheduledPhaseController>
    };
    let resources: Rc<dyn ScheduledPhaseResources> =
        Rc::new(SlotPoolPhaseResources::new(Some(pool.clone()), None));
    let plans = vec![
        ScheduledPhasePlan::new(
            phase_config_with_count("predecessor", PhaseKind::Profiling, true, 2)
                .with_concurrency(Some(4), None),
            shared_slot_workload(2, pool.clone()),
            ScheduledAncillaryPolicies::default(),
        )
        .with_resources(resources.clone())
        .with_controller(make_controller("predecessor", 4.0)),
        ScheduledPhasePlan::new(
            phase_config("profiling", PhaseKind::Profiling, false).with_concurrency(Some(3), None),
            shared_slot_workload(1, pool.clone()),
            ScheduledAncillaryPolicies::default(),
        )
        .with_resources(resources)
        .with_controller(make_controller("profiling", 3.0)),
    ];
    let dispatcher: Rc<dyn TurnDispatcher> = Rc::new(DelayedDispatcher {
        clock: clock.clone(),
        dispatched: Cell::new(0),
        first_delay_ns: 60,
    });
    let observer = Rc::new(TimelineObserver {
        clock: clock.clone(),
        events: RefCell::new(Vec::new()),
    });
    let phase_observer: Rc<dyn PhaseObserver> = observer.clone();
    let clock_dyn: Rc<dyn Clock> = clock.clone();
    let report = drive_sim(clock.clone(), async move {
        run_scheduled_phases(
            plans,
            clock_dyn,
            dispatcher,
            phase_observer,
            aiperf_results::metrics::native_report_observer_factory(),
        )
        .await
    })
    .unwrap();
    assert_eq!(report.phases[0].final_requests_completed, Some(2));
    assert_eq!(report.phases[1].final_requests_completed, Some(1));
    assert_eq!(clock.now_ns(), 65);
    assert!(
        observer
            .events
            .borrow()
            .contains(&PhaseEvent::Start("profiling".into(), 33))
    );
    assert_eq!(
        *applications.borrow(),
        vec![
            ("predecessor", 0, 1.0),
            ("predecessor", 33, 2.0),
            ("profiling", 33, 1.0)
        ]
    );
    let frozen = applications.borrow().clone();
    drive_sim(clock.clone(), clock.sleep(200));
    assert_eq!(*applications.borrow(), frozen);
    assert_eq!(pool.current_limit(), 1);
}

#[test]
fn phase_policy_discarded_local_measurement_preserves_timing_without_phase_metrics() {
    let run = |discard_local_measurement| {
        let clock = Rc::new(SimClock::new());
        let dispatcher: Rc<dyn TurnDispatcher> = Rc::new(DelayedDispatcher {
            clock: clock.clone(),
            dispatched: Cell::new(1),
            first_delay_ns: 20,
        });
        let observer: Rc<dyn PhaseObserver> = Rc::new(TimelineObserver {
            clock: clock.clone(),
            events: RefCell::new(Vec::new()),
        });
        let plan = ScheduledPhasePlan::new(
            phase_config("profiling", PhaseKind::Profiling, false),
            one_request_workload(),
            ScheduledAncillaryPolicies::default(),
        )
        .with_discarded_local_measurement(discard_local_measurement);
        let clock_dyn: Rc<dyn Clock> = clock.clone();

        drive_sim(clock, async move {
            run_scheduled_phases(
                vec![plan],
                clock_dyn,
                dispatcher,
                observer,
                aiperf_results::metrics::native_report_observer_factory(),
            )
            .await
        })
        .unwrap()
    };

    let measured = run(false);
    let discarded = run(true);
    let measured_report = &measured.reports[0].report;
    let discarded_report = &discarded.reports[0].report;

    assert_eq!(
        measured_report
            .performance
            .request_counts
            .completed_requests,
        1
    );
    assert_eq!(
        measured_report
            .native_metrics
            .finite_value(MetricTagId::RequestCount),
        Some(1.0)
    );
    assert_eq!(
        discarded_report
            .performance
            .request_counts
            .completed_requests,
        0
    );
    assert_eq!(
        discarded_report
            .native_metrics
            .finite_value(MetricTagId::RequestCount),
        None
    );
    assert_eq!(discarded_report.turns.len(), 1);
    assert_eq!(discarded_report.schedule_timing.issued_turns, 1);
}

fn one_request_workload() -> Rc<dyn Workload> {
    let source = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(common::synthetic_prepared_source(1, 4, 1, None, "model"));
    Rc::new(SingleTurnDatasetWorkload::new(source, 1).unwrap())
}

struct SharedSlotWorkload {
    conversations: RefCell<Box<dyn ConversationSource>>,
    count: usize,
    slots: Rc<SlotPool>,
}

#[async_trait(?Send)]
impl Workload for SharedSlotWorkload {
    fn name(&self) -> &'static str {
        "shared_slot_test"
    }

    async fn execute(&self, runtime: Rc<ScheduledRuntime>) -> anyhow::Result<()> {
        for _ in 0..self.count {
            let guard = self.slots.acquire().await;
            let turn = self
                .conversations
                .borrow_mut()
                .next(None)?
                .build_first_turn(Some(1), Default::default())?;
            if !runtime.issue_turn(
                turn,
                runtime.now_ns(),
                None,
                Box::new(move |_credit, _outcome| Box::pin(async move { drop(guard) })),
            ) {
                break;
            }
        }
        Ok(())
    }
}

fn shared_slot_workload(count: usize, slots: Rc<SlotPool>) -> Rc<dyn Workload> {
    let source = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(common::synthetic_prepared_source(1, 4, 1, None, "model"));
    Rc::new(SharedSlotWorkload {
        conversations: RefCell::new(source),
        count,
        slots,
    })
}

struct DebtDispatcher {
    clock: Rc<SimClock>,
    starts: Rc<RefCell<Vec<i64>>>,
    dispatched: Cell<usize>,
}

#[async_trait(?Send)]
impl TurnDispatcher for DebtDispatcher {
    async fn dispatch_turn(
        &self,
        turn: TurnToSend,
        observer: &dyn RequestObserver,
        on_first_token: &dyn Fn(i64),
    ) -> anyhow::Result<TurnDispatchOutcome> {
        let index = self.dispatched.get();
        self.dispatched.set(index + 1);
        let start_ns = self.clock.now_ns();
        self.starts.borrow_mut().push(start_ns);
        let delay_ns = if index == 0 { 20 } else { 5 };
        observer.on_admit(turn.uuid, start_ns, 0);
        self.clock.clone().sleep(delay_ns).await;
        on_first_token(delay_ns);
        observer.on_token(turn.uuid, self.clock.now_ns());
        observer.on_terminal(turn.uuid, ReplayTerminalStatus::Completed);
        Ok(TurnDispatchOutcome {
            completion_error:
                aiperf_core::model::exchange::measure::observe::CompletionError::Unknown,
            start_ns,
            end_ns: self.clock.now_ns(),
            // This simulated dispatcher has no transport frames: the
            // completion event is the only content signal.
            last_content_ns: Some(self.clock.now_ns()),
            terminal: ReplayTerminalStatus::Completed,
            response_text: "ok".into(),
            model_response: ModelResponseMetadata::default(),
            prompt_tokens: Some(turn.input_length as u64),
            completion_tokens: Some(1),
            http: RequestTrace::default(),
            chat_capture: None,
        })
    }
}

struct DelayedProcessor {
    clock: Rc<SimClock>,
    completed_at: Cell<Option<i64>>,
}

struct RecordingSidecar {
    phase: &'static str,
    clock: Rc<SimClock>,
    events: SidecarEvents,
}

type SidecarEvent = (&'static str, &'static str, i64);
type SidecarEvents = Rc<RefCell<Vec<SidecarEvent>>>;

impl RecordingSidecar {
    fn new(phase: &'static str, clock: Rc<SimClock>, events: SidecarEvents) -> Self {
        Self {
            phase,
            clock,
            events,
        }
    }
}

impl ScheduledPhaseSidecar for RecordingSidecar {
    fn start(&self) -> aiperf_workloads::timing::LocalPhaseFuture<anyhow::Result<()>> {
        self.events
            .borrow_mut()
            .push((self.phase, "start", self.clock.now_ns()));
        Box::pin(async { Ok(()) })
    }

    fn finish(&self) -> aiperf_workloads::timing::LocalPhaseFuture<anyhow::Result<()>> {
        self.events
            .borrow_mut()
            .push((self.phase, "finish", self.clock.now_ns()));
        Box::pin(async { Ok(()) })
    }
}

#[async_trait(?Send)]
impl TurnRecordProcessor for DelayedProcessor {
    async fn process(
        &self,
        _credit: &IssuedCredit,
        _outcome: &TurnDispatchOutcome,
    ) -> anyhow::Result<()> {
        self.clock.clone().sleep(7).await;
        self.completed_at.set(Some(self.clock.now_ns()));
        Ok(())
    }
}

fn phase_config(id: &str, kind: PhaseKind, seamless: bool) -> PhaseConfig {
    phase_config_with_count(id, kind, seamless, 1)
}

fn phase_config_with_count(id: &str, kind: PhaseKind, seamless: bool, count: u64) -> PhaseConfig {
    PhaseConfig::new(
        id,
        kind,
        StopConfig {
            total_expected_requests: Some(count),
            ..StopConfig::default()
        },
    )
    .with_grace_period(if kind == PhaseKind::Warmup {
        GracePeriod::Infinite
    } else {
        GracePeriod::Disabled
    })
    .with_seamless(seamless)
    .with_runtime_intervals(100, 50)
}

fn drive_sim<F, T>(clock: Rc<SimClock>, body: F) -> T
where
    F: Future<Output = T>,
{
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("current-thread runtime");
    let _guard = runtime.enter();
    let local = LocalSet::new();
    let future = local.run_until(body);
    let mut future = pin!(future);
    let flag = Arc::new(AtomicBool::new(true));
    let waker = Waker::from(Arc::new(FlagWaker(flag.clone())));
    let mut context = Context::from_waker(&waker);

    loop {
        flag.store(false, Ordering::SeqCst);
        match future.as_mut().poll(&mut context) {
            Poll::Ready(output) => return output,
            Poll::Pending if flag.load(Ordering::SeqCst) => {}
            Poll::Pending => match clock.next_event_time() {
                Some(at_ns) => clock.advance_to(at_ns),
                None => panic!("phased scheduled runtime deadlocked"),
            },
        }
    }
}

struct FlagWaker(Arc<AtomicBool>);

impl Wake for FlagWaker {
    fn wake(self: Arc<Self>) {
        self.0.store(true, Ordering::SeqCst);
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.0.store(true, Ordering::SeqCst);
    }
}
