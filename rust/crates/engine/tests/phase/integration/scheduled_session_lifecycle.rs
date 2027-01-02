// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Behaviour tests for the request-plane session lifecycle: `open_session`,
//! `SessionGuard`, `issue_turn_and_wait`, retirement, and the one
//! cancellation input. One test per distinct session end,
//! stated in request-plane terms: this slice has no agent layer.
//!
//! Conventions: phase-level tests run `run_scheduled_phases` under the
//! SimClock idle pump; the scripted dispatcher completes turns after a fixed
//! virtual delay, or parks on `std::future::pending` for the abort tests (a
//! parked task never matures a clock timer, so the pump cannot settle it —
//! only the grace escalation can). Session scripts run in a spawned,
//! scheduler-tracked session task that the workload's `execute` awaits: the
//! phase runner aborts `execute` itself once sending completes, so the
//! session's closes live in the session task — exactly the shape the agent
//! workload's per-session tasks will take.

use std::cell::{Cell, RefCell};
use std::num::NonZeroU32;
use std::rc::Rc;

use aiperf_core::clock::Clock;
use aiperf_core::clock::SimClock;
use aiperf_core::clock::drive_sim;
use aiperf_core::dispatch::turn::TurnToSend;
use aiperf_core::model::exchange::credit::IssuedCredit;
use aiperf_core::model::exchange::credit::PreparedEndpointReference;
use aiperf_core::model::exchange::credit::TurnEndpoint;
use aiperf_core::model::exchange::credit::TurnIssueRefusal;
use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
use aiperf_core::model::exchange::dispatch::RequestObserver;
use aiperf_core::model::exchange::endpoint_models::EndpointKey;
use aiperf_core::model::exchange::measure::ModelResponseMetadata;
use aiperf_core::model::exchange::measure::RequestTrace;
use aiperf_core::model::exchange::measure::TurnDispatchOutcome;
use aiperf_core::registry::registry_id::RegistryId as EndpointId;
use aiperf_workloads::multiturn::AuthoredTurn;
use aiperf_workloads::scheduling::phase_report::PhasedScheduledRunReport;
use aiperf_workloads::scheduling::scheduled::{
    ScheduledRuntime, TurnDispatcher, TurnLifecycleObserver, Workload,
};
use aiperf_workloads::scheduling::session::{SessionGuard, TurnWaitError};
use aiperf_workloads::timing::phase::SessionEnd;
use aiperf_workloads::timing::scheduler::LocalTaskScheduler;
use aiperf_workloads::timing::{
    PhaseBranchStats, PhaseConfig, PhaseKind, PhaseObserver, PhaseStats, StopConfig,
};
use async_trait::async_trait;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;
use {
    aiperf_workloads::scheduled_phase::runtime::ScheduledPhasePlan,
    aiperf_workloads::scheduled_phase::runtime::run_scheduled_phases,
};

/// The fixed virtual delay a settled turn takes in the scripted dispatcher.
const SETTLE_NS: i64 = 40;
/// The stand-in tool-call sleep: a session holds open after its last request
/// returned, past the phase stop, so the phase cannot freeze until the close.
const STAND_IN_NS: i64 = 5_000;

/// What the scripted dispatcher observed about one dispatch.
#[derive(Clone, Debug)]
struct DispatchRecord {
    session: String,
    turn_index: usize,
    num_turns: usize,
    /// Which dispatch entry point the issue path selected.
    via_cancellable: bool,
}

/// Scripted dispatcher: fixed-delay completions or a park-forever mode, plus a
/// record of which dispatch entry point each turn took.
struct SessionScriptDispatcher {
    clock: Rc<dyn Clock>,
    park: bool,
    /// When set, a settling dispatch parks on this gate after entering, so a
    /// test can land a cancellation deterministically mid-dispatch.
    gate: Option<Rc<tokio::sync::Notify>>,
    records: RefCell<Vec<DispatchRecord>>,
    /// Fired when a dispatch is entered, so the test can sequence cancellation
    /// or the abort after the dispatch task is genuinely in flight.
    entered: Rc<tokio::sync::Notify>,
}

impl SessionScriptDispatcher {
    fn settling(clock: Rc<dyn Clock>) -> Self {
        Self {
            clock,
            park: false,
            gate: None,
            records: RefCell::new(Vec::new()),
            entered: Rc::new(tokio::sync::Notify::new()),
        }
    }

    fn parking(clock: Rc<dyn Clock>) -> Self {
        Self {
            park: true,
            ..Self::settling(clock)
        }
    }

    fn settling_gated(clock: Rc<dyn Clock>) -> (Self, Rc<tokio::sync::Notify>) {
        let gate = Rc::new(tokio::sync::Notify::new());
        (
            Self {
                gate: Some(gate.clone()),
                ..Self::settling(clock)
            },
            gate,
        )
    }

    fn record(&self, turn: &TurnToSend, via_cancellable: bool) {
        self.records.borrow_mut().push(DispatchRecord {
            session: turn.x_correlation_id.clone(),
            turn_index: turn.turn_index,
            num_turns: turn.num_turns,
            via_cancellable,
        });
    }

    /// The shared turn body: a fixed delay on the injected clock, then a
    /// Completed terminal.
    async fn settle(
        &self,
        turn: TurnToSend,
        observer: &dyn RequestObserver,
        on_first_token: &dyn Fn(i64),
    ) -> anyhow::Result<TurnDispatchOutcome> {
        let start_ns = self.clock.now_ns();
        observer.on_admit(turn.uuid, start_ns, 0);
        self.entered.notify_waiters();
        if let Some(gate) = &self.gate {
            gate.notified().await;
        }
        self.clock.clone().sleep(SETTLE_NS).await;
        on_first_token(SETTLE_NS);
        observer.on_token(turn.uuid, self.clock.now_ns());
        observer.on_terminal(turn.uuid, ReplayTerminalStatus::Completed);
        Ok(TurnDispatchOutcome {
            completion_error:
                aiperf_core::model::exchange::measure::observe::CompletionError::Unknown,
            chat_capture: None,
            start_ns,
            end_ns: self.clock.now_ns(),
            last_content_ns: Some(self.clock.now_ns()),
            terminal: ReplayTerminalStatus::Completed,
            response_text: String::new(),
            model_response: ModelResponseMetadata::default(),
            prompt_tokens: None,
            completion_tokens: None,
            http: RequestTrace::default(),
        })
    }
}

#[async_trait(?Send)]
impl TurnDispatcher for SessionScriptDispatcher {
    async fn dispatch_turn(
        &self,
        turn: TurnToSend,
        observer: &dyn RequestObserver,
        on_first_token: &dyn Fn(i64),
    ) -> anyhow::Result<TurnDispatchOutcome> {
        self.record(&turn, false);
        self.settle(turn, observer, on_first_token).await
    }

    async fn dispatch_turn_cancellable(
        &self,
        turn: TurnToSend,
        observer: &dyn RequestObserver,
        on_first_token: &dyn Fn(i64),
        cancellation: CancellationToken,
    ) -> anyhow::Result<Option<TurnDispatchOutcome>> {
        self.record(&turn, true);
        if self.park {
            observer.on_admit(turn.uuid, self.clock.now_ns(), 0);
            self.entered.notify_waiters();
            tokio::select! {
                () = std::future::pending() => {
                    unreachable!("a pending park never resolves")
                }
                () = cancellation.cancelled() => Ok(None),
            }
        } else {
            let settle = self.settle(turn, observer, on_first_token);
            tokio::pin!(settle);
            tokio::select! {
                biased;
                result = &mut settle => result.map(Some),
                () = cancellation.cancelled() => Ok(None),
            }
        }
    }
}

/// The authored turn content every test session issues. The endpoint reference
/// is never resolved by the scripted dispatcher; the session identity is what
/// the assertions key on.
fn test_turn() -> AuthoredTurn {
    AuthoredTurn {
        endpoint: TurnEndpoint::Prepared(PreparedEndpointReference {
            key: EndpointKey::from_index(0),
            endpoint_id: EndpointId::new("chat").expect("chat endpoint id"),
        }),
        request_body: None,
        request_headers: aiperf_core::model::exchange::headers::HeaderList::new(),
        effective_model: None,
        input_length: 4,
        max_output_tokens: 8,
        is_streaming: true,
        response_capture: aiperf_core::model::exchange::transport::ResponseCapture::Auto,
    }
}

/// What one session run reports back to the test body.
#[derive(Clone, Debug, PartialEq, Eq)]
enum SessionEvent {
    Settled(usize, ReplayTerminalStatus),
    Refused(usize, TurnIssueRefusal),
    CloseOutcome(bool),
    HeldOpenAt(i64),
    ClosedAt(i64),
}

/// Shared observation channels between a session workload and the test body.
#[derive(Default)]
struct SessionProbe {
    events: RefCell<Vec<SessionEvent>>,
    /// Set by the phase observer when the phase completes.
    phase_completed: Cell<bool>,
    /// The pending-branch-work series published at the phase's progress
    /// points; `Some(1)` entries after a turn's return and before the close
    /// are the held-open bracket.
    pending_branch_work: RefCell<Vec<u64>>,
}

impl SessionProbe {
    fn new() -> Rc<Self> {
        Rc::new(Self::default())
    }

    fn events(&self) -> std::cell::Ref<'_, Vec<SessionEvent>> {
        self.events.borrow()
    }
}

/// Records phase progress/completion and the live `pending_branch_work`.
struct SessionPhaseObserver {
    probe: Rc<SessionProbe>,
}

impl PhaseObserver for SessionPhaseObserver {
    fn on_phase_start(&self, _config: &PhaseConfig, _stats: PhaseStats) {}

    fn on_progress(&self, stats: PhaseStats) {
        self.probe
            .pending_branch_work
            .borrow_mut()
            .push(stats.pending_branch_work);
    }

    fn on_sending_complete(&self, stats: PhaseStats) {
        self.probe
            .pending_branch_work
            .borrow_mut()
            .push(stats.pending_branch_work);
    }

    fn on_phase_complete(&self, stats: PhaseStats, _branch_stats: Option<PhaseBranchStats>) {
        self.probe
            .pending_branch_work
            .borrow_mut()
            .push(stats.pending_branch_work);
        self.probe.phase_completed.set(true);
    }
}

/// The scripted session body every phase test drives.
enum SessionScript {
    /// Issue every planned turn, then close `Finished`.
    FullLength { planned: u32 },
    /// Issue `settled_turns` of `planned`, then close early with `end`.
    EarlyClose {
        planned: u32,
        settled_turns: u32,
        end: SessionEnd,
    },
    /// Session A issues its full plan (the bound fires at its final turn's
    /// issue) and stays live but unclosed; session B's turn 0 is then refused
    /// by the phase's lifecycle observer and its retirement is a no-op; A
    /// closes last. The driving test asserts the refusal's identity from the
    /// recorded events.
    RefusalProbe,
    /// Soft stop: settle one turn, hold the session open past the phase stop
    /// (a tool-call stand-in sleeping on the SimClock), probe the refused
    /// continuation, then close `Cancelled`.
    HoldOpenPastStop { planned: u32 },
    /// Abort: issue one turn of `planned` against the parking dispatcher; the
    /// grace escalation aborts the session task and its dispatch task.
    AbortInFlight { planned: u32 },
}

/// Drive the script as one session task, recording into `probe`.
async fn run_session_script(
    runtime: Rc<ScheduledRuntime>,
    script: SessionScript,
    probe: Rc<SessionProbe>,
) {
    match script {
        SessionScript::FullLength { planned } => {
            let guard = runtime
                .open_session(NonZeroU32::new(planned).unwrap())
                .unwrap();
            for _ in 0..planned {
                issue_and_record(&runtime, &guard, &probe).await;
            }
            let outcome = guard
                .close(SessionEnd::Finished)
                .await
                .expect("a full-length close retires cleanly");
            probe
                .events
                .borrow_mut()
                .push(SessionEvent::CloseOutcome(outcome.is_sending_complete));
        }
        SessionScript::EarlyClose {
            planned,
            settled_turns,
            end,
        } => {
            let guard = runtime
                .open_session(NonZeroU32::new(planned).unwrap())
                .unwrap();
            for _ in 0..settled_turns {
                issue_and_record(&runtime, &guard, &probe).await;
            }
            let outcome = guard
                .close(end)
                .await
                .expect("an early close retires cleanly");
            probe
                .events
                .borrow_mut()
                .push(SessionEvent::CloseOutcome(outcome.is_sending_complete));
        }
        SessionScript::RefusalProbe => {
            // Session A issues its full plan and stays live but unclosed.
            let guard_a = runtime.open_session(NonZeroU32::new(2).unwrap()).unwrap();
            issue_and_record(&runtime, &guard_a, &probe).await;
            issue_and_record(&runtime, &guard_a, &probe).await;
            // Session B's turn 0 is refused: the phase's lifecycle observer
            // rejects it because the bound is already met.
            let guard_b = runtime.open_session(NonZeroU32::new(4).unwrap()).unwrap();
            issue_and_record(&runtime, &guard_b, &probe).await;
            let outcome_b = guard_b
                .close(SessionEnd::Cancelled)
                .await
                .expect("a turn-0 refusal retires cleanly");
            // Recorded, not asserted here: assertions inside this spawned
            // session task are swallowed (spawn_tracked drops the JoinHandle),
            // so the outer test asserts these from the recorded events.
            probe
                .events
                .borrow_mut()
                .push(SessionEvent::CloseOutcome(outcome_b.is_sending_complete));
            guard_a
                .close(SessionEnd::Finished)
                .await
                .expect("session A retires full length");
        }
        SessionScript::HoldOpenPastStop { planned } => {
            let clock = runtime.clock();
            let guard = runtime
                .open_session(NonZeroU32::new(planned).unwrap())
                .unwrap();
            issue_and_record(&runtime, &guard, &probe).await;
            // Hold the session open after its last request returned: a
            // tool-call stand-in sleeping on the SimClock, past the phase stop
            // the issue's final credit fired.
            clock.clone().sleep(STAND_IN_NS).await;
            probe
                .events
                .borrow_mut()
                .push(SessionEvent::HeldOpenAt(clock.now_ns()));
            assert!(
                !probe.phase_completed.get(),
                "the phase must not complete while a session is held open"
            );
            // A continuation issued after the phase stop is refused by the
            // lifecycle observer.
            issue_and_record(&runtime, &guard, &probe).await;
            let outcome = guard
                .close(SessionEnd::Cancelled)
                .await
                .expect("a soft-stopped close retires cleanly");
            probe
                .events
                .borrow_mut()
                .push(SessionEvent::CloseOutcome(outcome.is_sending_complete));
            probe
                .events
                .borrow_mut()
                .push(SessionEvent::ClosedAt(clock.now_ns()));
        }
        SessionScript::AbortInFlight { planned } => {
            let guard = runtime
                .open_session(NonZeroU32::new(planned).unwrap())
                .unwrap();
            // The parked dispatch never settles; the grace escalation aborts
            // this task (and the dispatch task) mid-await, and the drops
            // retire the session.
            let _ = runtime
                .issue_turn_and_wait(
                    &guard,
                    test_turn(),
                    &CancellationToken::new(),
                    Box::new(|_| {}),
                )
                .await;
        }
    }
}

/// A workload that spawns the scripted session task and awaits its
/// completion, so issuance is driven to completion like every scheduled
/// workload (an early `execute` return would freeze the sent counts).
struct SessionScriptWorkload {
    script: RefCell<Option<SessionScript>>,
    probe: Rc<SessionProbe>,
}

impl SessionScriptWorkload {
    fn new(script: SessionScript, probe: Rc<SessionProbe>) -> Rc<Self> {
        Rc::new(Self {
            script: RefCell::new(Some(script)),
            probe,
        })
    }
}

#[async_trait(?Send)]
impl Workload for SessionScriptWorkload {
    fn name(&self) -> &'static str {
        "session_script"
    }

    async fn execute(&self, runtime: Rc<ScheduledRuntime>) -> anyhow::Result<()> {
        let script = self
            .script
            .borrow_mut()
            .take()
            .expect("a phase runs its workload once");
        let probe = self.probe.clone();
        let done = Rc::new(tokio::sync::Notify::new());
        let done_in_task = done.clone();
        runtime.scheduler().execute_async(Box::pin(async move {
            run_session_script(runtime, script, probe).await;
            done_in_task.notify_waiters();
        }));
        // Await the session task. If the phase bound fired mid-script, the
        // runner aborts this `execute` future instead — the session task runs
        // on and the phase drains on its retirement.
        let notified = done.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
        notified.await;
        Ok(())
    }
}

/// Issue one turn of `guard`'s session and record the outcome class.
async fn issue_and_record(
    runtime: &Rc<ScheduledRuntime>,
    guard: &SessionGuard,
    probe: &Rc<SessionProbe>,
) {
    let result = runtime
        .issue_turn_and_wait(
            guard,
            test_turn(),
            &CancellationToken::new(),
            Box::new(|_| {}),
        )
        .await;
    let event = match result {
        Ok((_credit, outcome)) => {
            SessionEvent::Settled(guard.issued() as usize - 1, outcome.terminal)
        }
        Err(TurnWaitError::Refused(refusal)) => {
            SessionEvent::Refused(guard.issued() as usize, refusal)
        }
        Err(other) => panic!("unexpected turn wait error: {other}"),
    };
    probe.events.borrow_mut().push(event);
}

/// Run one phase over the scripted dispatcher and return the report.
fn run_session_phase(
    clock: Rc<SimClock>,
    stop: StopConfig,
    enforce_stop: bool,
    script: SessionScript,
    dispatcher: Rc<SessionScriptDispatcher>,
    probe: Rc<SessionProbe>,
) -> PhasedScheduledRunReport {
    let workload: Rc<dyn Workload> = SessionScriptWorkload::new(script, probe.clone());
    let observer: Rc<dyn PhaseObserver> = Rc::new(SessionPhaseObserver {
        probe: probe.clone(),
    });
    let plan = ScheduledPhasePlan::new(
        PhaseConfig::new("lifecycle", PhaseKind::Profiling, stop),
        workload,
        Default::default(),
    )
    .with_enforce_stop(enforce_stop);
    let clock_dyn: Rc<dyn Clock> = clock.clone();
    let dispatcher_dyn: Rc<dyn TurnDispatcher> = dispatcher;
    let report = Rc::new(RefCell::new(None));
    let sink = report.clone();
    let outcome = drive_sim(clock, move |_handle| async move {
        let result = run_scheduled_phases(
            vec![plan],
            clock_dyn,
            dispatcher_dyn,
            observer,
            aiperf_results::metrics::native_report_observer_factory(),
        )
        .await
        .expect("the phase run must not fail");
        *sink.borrow_mut() = Some(result);
    });
    assert!(!outcome.deadlocked, "the session phase must drain");
    let report = Rc::try_unwrap(report)
        .map(RefCell::into_inner)
        .unwrap_or_else(|rc| rc.borrow_mut().take());
    report.expect("the phase run produced a report")
}

// ---------------------------------------------------------------------------
// Full length — a session that issues all planned turns is counted
// completed exactly once, and close is a no-op.
// ---------------------------------------------------------------------------
#[test]
fn full_length_session_counts_completed_once_and_close_is_a_noop() {
    let clock = Rc::new(SimClock::new());
    let dispatcher = Rc::new(SessionScriptDispatcher::settling(clock.clone()));
    let probe = SessionProbe::new();
    let report = run_session_phase(
        clock,
        StopConfig {
            expected_num_sessions: Some(1),
            ..StopConfig::default()
        },
        true,
        SessionScript::FullLength { planned: 2 },
        dispatcher.clone(),
        probe.clone(),
    );

    let stats = &report.phases[0];
    assert_eq!(stats.requests_sent, 2);
    assert_eq!(stats.final_requests_completed, Some(2));
    assert_eq!(stats.final_completed_sessions, Some(1));
    assert_eq!(stats.final_cancelled_sessions, Some(0));
    assert_eq!(stats.in_flight_sessions, 0);
    // Close retired nothing: the session bound completed at the final turn's
    // issue, not at retirement.
    assert!(probe.events().contains(&SessionEvent::CloseOutcome(false)));
    assert_eq!(report.reports[0].report.session_retire_errors, 0);
    // The dispatch records show the guard's stamps: session id, position, plan.
    let records = dispatcher.records.borrow();
    assert_eq!(records.len(), 2);
    assert_eq!(records[0].turn_index, 0);
    assert_eq!(records[1].turn_index, 1);
    assert!(records.iter().all(|record| record.num_turns == 2));
    assert!(
        records
            .iter()
            .all(|record| record.session == records[0].session)
    );
    assert!(records.iter().all(|record| record.via_cancellable));
}

// ---------------------------------------------------------------------------
// Early close, SessionCount half: the close completes the phase through the
// retirement's stop_reached notification.
// ---------------------------------------------------------------------------
#[test]
fn early_close_completes_session_count_phase_via_retirement() {
    let clock = Rc::new(SimClock::new());
    let dispatcher = Rc::new(SessionScriptDispatcher::settling(clock.clone()));
    let probe = SessionProbe::new();
    let report = run_session_phase(
        clock,
        StopConfig {
            expected_num_sessions: Some(1),
            ..StopConfig::default()
        },
        true,
        SessionScript::EarlyClose {
            planned: 3,
            settled_turns: 1,
            end: SessionEnd::Finished,
        },
        dispatcher,
        probe.clone(),
    );

    let stats = &report.phases[0];
    assert_eq!(stats.requests_sent, 1);
    assert_eq!(stats.final_requests_completed, Some(1));
    assert_eq!(stats.final_completed_sessions, Some(1));
    assert_eq!(stats.final_cancelled_sessions, Some(0));
    assert_eq!(stats.in_flight_sessions, 0);
    // The retirement itself completed the session bound: without it the phase
    // would hang waiting for turns that will never issue.
    assert!(probe.events().contains(&SessionEvent::CloseOutcome(true)));
    assert_eq!(report.reports[0].report.session_retire_errors, 0);
}

// ---------------------------------------------------------------------------
// Early close, RequestCount half: agent admission reserves owed root turns;
// dataset admission counts wires only. Early close retires either plan cleanly.
// ---------------------------------------------------------------------------
#[test]
fn early_close_releases_request_count_reservation_and_empties_maps() {
    assert_request_count_session_retirement(true, [false, true]);
}

#[test]
fn dataset_request_count_admission_does_not_reserve_owed_turns() {
    assert_request_count_session_retirement(false, [true, true]);
}

fn assert_request_count_session_retirement(
    needs_agent_reservation: bool,
    expected_admission: [bool; 2],
) {
    let clock = Rc::new(SimClock::new());
    let dispatcher = Rc::new(SessionScriptDispatcher::settling(clock.clone()));
    let probe = SessionProbe::new();
    let checks: Rc<RefCell<Vec<bool>>> = Rc::new(RefCell::new(Vec::new()));
    let maps: Rc<RefCell<Option<(usize, usize)>>> = Rc::new(RefCell::new(None));

    // At a two-wire cap, A's three-turn plan blocks another agent root but not
    // another dataset root. Retirement frees the unsent tail in either mode;
    // B's second wire completes the phase.
    struct ReservationScript {
        probe: Rc<SessionProbe>,
        checks: Rc<RefCell<Vec<bool>>>,
        maps: Rc<RefCell<Option<(usize, usize)>>>,
    }

    impl ReservationScript {
        async fn run(self, runtime: Rc<ScheduledRuntime>) {
            let guard_a = runtime.open_session(NonZeroU32::new(3).unwrap()).unwrap();
            issue_and_record(&runtime, &guard_a, &self.probe).await;
            self.checks.borrow_mut().push(runtime.can_issue(true));
            let outcome_a = guard_a
                .close(SessionEnd::Finished)
                .await
                .expect("session A's early close retires cleanly");
            self.probe
                .events
                .borrow_mut()
                .push(SessionEvent::CloseOutcome(outcome_a.is_sending_complete));
            self.checks.borrow_mut().push(runtime.can_issue(true));

            let guard_b = runtime.open_session(NonZeroU32::MIN).unwrap();
            issue_and_record(&runtime, &guard_b, &self.probe).await;
            guard_b
                .close(SessionEnd::Finished)
                .await
                .expect("session B retires cleanly");
            *self.maps.borrow_mut() = Some((
                runtime.active_session_count(),
                runtime.active_url_index_count(),
            ));
        }
    }

    struct ReservationWorkload {
        probe: Rc<SessionProbe>,
        checks: Rc<RefCell<Vec<bool>>>,
        maps: Rc<RefCell<Option<(usize, usize)>>>,
        spawned: Cell<bool>,
    }

    #[async_trait(?Send)]
    impl Workload for ReservationWorkload {
        fn name(&self) -> &'static str {
            "reservation_probe"
        }

        async fn execute(&self, runtime: Rc<ScheduledRuntime>) -> anyhow::Result<()> {
            assert!(
                !self.spawned.replace(true),
                "a phase runs its workload once"
            );
            let script = ReservationScript {
                probe: self.probe.clone(),
                checks: self.checks.clone(),
                maps: self.maps.clone(),
            };
            let done = Rc::new(tokio::sync::Notify::new());
            let done_in_task = done.clone();
            runtime.scheduler().execute_async(Box::pin(async move {
                script.run(runtime).await;
                done_in_task.notify_waiters();
            }));
            let notified = done.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            notified.await;
            Ok(())
        }
    }

    let workload: Rc<dyn Workload> = Rc::new(ReservationWorkload {
        probe: probe.clone(),
        checks: checks.clone(),
        maps: maps.clone(),
        spawned: Cell::new(false),
    });
    let observer: Rc<dyn PhaseObserver> = Rc::new(SessionPhaseObserver {
        probe: probe.clone(),
    });
    let plan = ScheduledPhasePlan::new(
        PhaseConfig::new(
            "lifecycle",
            PhaseKind::Profiling,
            StopConfig {
                total_expected_requests: Some(2),
                ..StopConfig::default()
            },
        ),
        workload,
        Default::default(),
    );
    let plan = if needs_agent_reservation {
        plan.with_agent_request_reservation()
    } else {
        plan
    };
    let clock_dyn: Rc<dyn Clock> = clock.clone();
    let outcome = drive_sim(clock, move |_handle| async move {
        run_scheduled_phases(
            vec![plan],
            clock_dyn,
            dispatcher,
            observer,
            aiperf_results::metrics::native_report_observer_factory(),
        )
        .await
        .expect("the phase run must not fail");
    });
    assert!(!outcome.deadlocked, "the session phase must drain");

    assert_eq!(*checks.borrow(), expected_admission);
    // Both sessions' runtime maps are empty after their closes.
    assert_eq!(*maps.borrow(), Some((0, 0)));
    let events = probe.events();
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(
                event,
                SessionEvent::Settled(_, ReplayTerminalStatus::Completed)
            ))
            .count(),
        2,
        "both sessions settled their issued turns: {events:?}"
    );
    // A's early close did not complete the request bound (its retirement left
    // requests_sent below the cap); B's issue then completed the phase.
    assert_eq!(
        events
            .iter()
            .find(|event| matches!(event, SessionEvent::CloseOutcome(_))),
        Some(&SessionEvent::CloseOutcome(false))
    );
}

// ---------------------------------------------------------------------------
// Turn-0 refusal — Err(Refused(_)); counter and tracker retirement
// is a no-op; a live session's reservation is unchanged.
// ---------------------------------------------------------------------------
#[test]
fn turn_zero_refusal_retires_as_a_noop() {
    let clock = Rc::new(SimClock::new());
    let dispatcher = Rc::new(SessionScriptDispatcher::settling(clock.clone()));
    let probe = SessionProbe::new();
    let expected = TurnIssueRefusal::LifecycleRejected;
    let report = run_session_phase(
        clock,
        StopConfig {
            total_expected_requests: Some(2),
            ..StopConfig::default()
        },
        // The runtime's own stop enforcement is off so the refusal comes from
        // the phase's lifecycle observer (its `can_send_any` is false once the
        // bound is met), naming `LifecycleRejected`.
        false,
        SessionScript::RefusalProbe,
        dispatcher.clone(),
        probe.clone(),
    );

    let stats = &report.phases[0];
    // Session A alone counted: the refused session added and retired nothing.
    assert_eq!(stats.requests_sent, 2);
    assert_eq!(stats.final_requests_completed, Some(2));
    assert_eq!(stats.final_completed_sessions, Some(1));
    assert_eq!(stats.final_cancelled_sessions, Some(0));
    assert_eq!(stats.final_sent_sessions, Some(1));
    // A's live reservation was untouched by B's refused turn and no-op
    // retirement: the planned turns on record are A's, exactly.
    assert_eq!(stats.total_session_turns, 2);
    assert_eq!(report.reports[0].report.session_retire_errors, 0);
    // The refused turn never dispatched; A's two turns did.
    assert_eq!(dispatcher.records.borrow().len(), 2);
    // Outer backstops for the session task's recorded observations (in-task
    // asserts would be swallowed by the dropped JoinHandle): B's turn 0 was
    // refused with the phase's LifecycleRejected, and its no-op retirement
    // never completed sending.
    assert!(
        probe
            .events()
            .iter()
            .any(|event| matches!(event, SessionEvent::Refused(0, found) if found == &expected)),
        "session B's turn 0 must be refused as {expected:?}"
    );
    assert!(
        probe
            .events()
            .iter()
            .any(|event| matches!(event, SessionEvent::CloseOutcome(false))),
        "session B's no-op retirement never completes sending"
    );
}

/// A lifecycle observer that refuses turn 0 of one named session.
struct RefuseOneSession {
    refused_id: RefCell<Option<String>>,
}

impl TurnLifecycleObserver for RefuseOneSession {
    fn on_issue(&self, turn: &TurnToSend) -> bool {
        let refused = self.refused_id.borrow();
        refused.as_deref() != Some(turn.x_correlation_id.as_str())
    }

    fn on_first_token(&self, _uuid: Uuid) {}

    fn on_terminal(&self, _credit: &IssuedCredit, _outcome: &TurnDispatchOutcome) {}
}

/// The map half of the turn-0 refusal on a bare runtime with a URL selector
/// installed: the refused turn 0's `session_url_indices` entry is removed, and the other
/// live session's counters and reservation are untouched.
#[test]
fn turn_zero_lifecycle_rejection_removes_the_url_index_only() {
    let sim = Rc::new(SimClock::new());
    let outcome = drive_sim(sim.clone(), move |_handle| async move {
        let clock: Rc<dyn Clock> = sim;
        let runtime = aiperf_engine::kernel::native_measurement::native_scheduled_runtime(
            clock.clone(),
            0,
            Rc::new(SessionScriptDispatcher::settling(clock)),
            StopConfig {
                total_expected_requests: Some(3),
                ..StopConfig::default()
            },
            true,
            aiperf_workloads::timing::cancellation::Phase::Profiling,
        );
        runtime.configure_ancillary(
            None,
            Some(Box::new(
                aiperf_workloads::timing::RoundRobinUrlSelector::new(vec![
                    "http://a".to_string(),
                    "http://b".to_string(),
                ])
                .unwrap(),
            )),
        );
        let refuser = Rc::new(RefuseOneSession {
            refused_id: RefCell::new(None),
        });
        runtime.set_turn_lifecycle_observer(refuser.clone());

        // Session A lives across the refusal: planned 2, turn 0 settles.
        let guard_a = runtime.open_session(NonZeroU32::new(2).unwrap()).unwrap();
        let (_credit, outcome) = runtime
            .issue_turn_and_wait(
                &guard_a,
                test_turn(),
                &CancellationToken::new(),
                Box::new(|_| {}),
            )
            .await
            .expect("session A's turn 0 settles");
        assert_eq!(outcome.terminal, ReplayTerminalStatus::Completed);
        assert_eq!(runtime.active_url_index_count(), 1);
        let reservation_before = runtime.total_session_turns();

        // Session B's turn 0 is refused by the observer: its pinned URL
        // index is handed back and nothing else moves.
        let guard_b = runtime.open_session(NonZeroU32::new(4).unwrap()).unwrap();
        *refuser.refused_id.borrow_mut() = Some(guard_b.id().to_string());
        let refused = runtime
            .issue_turn_and_wait(
                &guard_b,
                test_turn(),
                &CancellationToken::new(),
                Box::new(|_| {}),
            )
            .await;
        assert_eq!(
            refused.err(),
            Some(TurnWaitError::Refused(TurnIssueRefusal::LifecycleRejected))
        );
        assert_eq!(
            runtime.active_url_index_count(),
            1,
            "the refused turn 0's pinned index was removed; A's entry stays"
        );
        guard_b
            .close(SessionEnd::Cancelled)
            .await
            .expect("a turn-0 refusal retires cleanly");
        assert_eq!(
            runtime.total_session_turns(),
            reservation_before,
            "the refused session's retirement is a no-op at the counter"
        );

        // Session A's reservation is unchanged: its continuation still
        // issues and settles.
        let (_credit, outcome) = runtime
            .issue_turn_and_wait(
                &guard_a,
                test_turn(),
                &CancellationToken::new(),
                Box::new(|_| {}),
            )
            .await
            .expect("session A's continuation settles");
        assert_eq!(outcome.terminal, ReplayTerminalStatus::Completed);
        guard_a
            .close(SessionEnd::Finished)
            .await
            .expect("session A retires full length");
        assert_eq!(runtime.active_session_count(), 0);
        assert_eq!(runtime.active_url_index_count(), 0);
        assert_eq!(runtime.session_retire_errors(), 0);
    });
    assert!(!outcome.deadlocked, "the session lifecycle must drain");
}

fn clock_sim() -> Rc<dyn Clock> {
    Rc::new(SimClock::new())
}

// ---------------------------------------------------------------------------
// Phase-end soft stop — the in-flight turn settles and is recorded;
// a continuation after the stop is Refused(LifecycleRejected); the close with
// SessionEnd::Cancelled counts cancelled_sessions +1 and nothing else; the
// phase does not freeze until the close.
// ---------------------------------------------------------------------------
#[test]
fn phase_soft_stop_holds_the_session_until_retirement() {
    let clock = Rc::new(SimClock::new());
    let dispatcher = Rc::new(SessionScriptDispatcher::settling(clock.clone()));
    let probe = SessionProbe::new();
    let report = run_session_phase(
        clock.clone(),
        StopConfig {
            total_expected_requests: Some(1),
            ..StopConfig::default()
        },
        // Runtime stop enforcement off: the phase lifecycle owns the stop, so
        // the continuation's refusal is the observer's LifecycleRejected.
        false,
        SessionScript::HoldOpenPastStop { planned: 2 },
        dispatcher.clone(),
        probe.clone(),
    );

    let stats = &report.phases[0];
    // A soft stop, not an escalation: the phase completes Completed (the
    // session's close, not a cancel/timeout, resolved it).
    assert_eq!(
        stats.completion_reason,
        Some(aiperf_workloads::timing::PhaseCompletionReason::Completed)
    );
    assert!(!stats.forced_completion);
    // The in-flight turn settled and is recorded; nothing else was issued.
    assert_eq!(stats.requests_sent, 1);
    assert_eq!(stats.final_requests_completed, Some(1));
    assert_eq!(stats.final_cancelled_sessions, Some(1));
    assert_eq!(stats.final_completed_sessions, Some(0));
    assert_eq!(report.reports[0].report.session_retire_errors, 0);

    let events = probe.events();
    // The continuation issued after the phase stop was refused by the
    // lifecycle observer.
    assert!(
        events.iter().any(|event| matches!(
            event,
            SessionEvent::Refused(1, TurnIssueRefusal::LifecycleRejected)
        )),
        "the post-stop continuation must be Refused(LifecycleRejected): {events:?}"
    );
    // The session was held open after its last request returned: the stand-in
    // sleep matured strictly after the turn's virtual settle.
    let held = events
        .iter()
        .find_map(|event| match event {
            SessionEvent::HeldOpenAt(at) => Some(*at),
            _ => None,
        })
        .expect("the session was held open");
    assert!(
        held >= SETTLE_NS,
        "the hold matured after the turn settled: {events:?}"
    );
    // The phase's pending branch work read 1 while the session was held and 0
    // at completion: the freeze waited for the retirement.
    let bracket = probe.pending_branch_work.borrow();
    assert!(
        bracket
            .iter()
            .take(bracket.len() - 1)
            .any(|&pending| pending == 1),
        "pending_branch_work must read 1 while the session is held: {bracket:?}"
    );
    assert_eq!(bracket.last(), Some(&0));
}

// ---------------------------------------------------------------------------
// cancel_all abort — the session task and its dispatch task are
// aborted, retirement runs exactly once, the drain observes
// pending_branch_work == 0 only after it, and the phase completes
// GraceTimeout (not ForceCompleted).
// ---------------------------------------------------------------------------
#[test]
fn cancel_all_aborts_and_retires_exactly_once() {
    let clock = Rc::new(SimClock::new());
    let dispatcher = Rc::new(SessionScriptDispatcher::parking(clock.clone()));
    let probe = SessionProbe::new();
    let report = run_session_phase(
        clock,
        StopConfig {
            total_expected_requests: Some(1),
            expected_duration_ns: Some(2_000),
            ..StopConfig::default()
        },
        false,
        SessionScript::AbortInFlight { planned: 2 },
        dispatcher.clone(),
        probe.clone(),
    );

    let stats = &report.phases[0];
    // The grace escalation ran: the parked turn never returned on its own.
    assert_eq!(
        stats.completion_reason,
        Some(aiperf_workloads::timing::PhaseCompletionReason::GraceTimeout)
    );
    assert_ne!(
        stats.completion_reason,
        Some(aiperf_workloads::timing::PhaseCompletionReason::ForceCompleted),
        "the drain must observe the retirement, not force past it"
    );
    assert!(!stats.forced_completion);
    // The in-flight turn was counted cancelled (the tracker's cancel sweep);
    // the session retired exactly once as cancelled (issued 1 of 2).
    assert_eq!(stats.requests_cancelled, 1);
    assert_eq!(stats.final_cancelled_sessions, Some(1));
    assert_eq!(stats.final_completed_sessions, Some(0));
    // No retirement fault, no panic, no assert: the run drained.
    assert_eq!(report.reports[0].report.session_retire_errors, 0);
    // The dispatch genuinely parked before the abort.
    assert_eq!(dispatcher.records.borrow().len(), 1);
    assert!(dispatcher.records.borrow()[0].via_cancellable);
}

// ---------------------------------------------------------------------------
// Dropped completion sender. With cancel_all the waiter gets
// Err(Aborted) whether it is polled before or after the dispatch task's drop;
// a sender dropped without cancel_all (a genuine dispatch-task fault) gets
// Err(SettlementLost). The abort-epoch comparison, not the scheduler's poll
// order, decides.
//
// The waiter here is deliberately NOT a scheduler-tracked task: a tracked
// waiter's own fate under cancel_all is task abortion (the cancel_all abort case), and
// spawn_tracked's unbiased select does not guarantee an aborted task its final
// poll. The surviving-waiter contract is what the epoch comparison pins.
// ---------------------------------------------------------------------------

/// Run a body on a current-thread runtime + LocalSet (no clock pump; these
/// scenarios never park on the virtual clock — the parking dispatcher parks on
/// `std::future::pending`).
fn drive_local<T>(body: impl Future<Output = T>) -> T {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("current-thread runtime");
    tokio::task::LocalSet::new().block_on(&runtime, body)
}

/// Run one dropped-sender scenario on a bare runtime over the parking
/// dispatcher and return the waiter's error. `re_poll_waiter_before_abort`
/// drives the other poll order: the waiter is polled once more between the
/// parked dispatch and the abort.
fn drive_dropped_sender(re_poll_waiter_before_abort: bool) -> TurnWaitError {
    let reported: Rc<RefCell<Option<TurnWaitError>>> = Rc::new(RefCell::new(None));
    let reported_in_body = reported.clone();
    drive_local(async move {
        let dispatcher = Rc::new(SessionScriptDispatcher::parking(clock_sim()));
        let entered = dispatcher.entered.clone();
        let dispatcher_dyn: Rc<dyn TurnDispatcher> = dispatcher;
        let runtime = aiperf_engine::kernel::native_measurement::native_scheduled_runtime(
            clock_sim(),
            0,
            dispatcher_dyn,
            StopConfig::default(),
            false,
            aiperf_workloads::timing::cancellation::Phase::Profiling,
        );
        let waiter_runtime = runtime.clone();
        let probe = Rc::new(tokio::sync::Notify::new());
        let probe_in_waiter = probe.clone();
        let reported_in_waiter = reported_in_body.clone();
        // The waiter is an ordinary (untracked) local task so it survives the
        // abort and reports the error its await produced.
        tokio::task::spawn_local(async move {
            let guard = waiter_runtime.open_session(NonZeroU32::MIN).unwrap();
            let cancel = CancellationToken::new();
            let result = {
                let wait = waiter_runtime.issue_turn_and_wait(
                    &guard,
                    test_turn(),
                    &cancel,
                    Box::new(|_| {}),
                );
                tokio::pin!(wait);
                if re_poll_waiter_before_abort {
                    // Drive the waiter once while the dispatch is parked: the
                    // probe arm wins the select, then the wait re-parks. This is
                    // the "waiter polled before the dispatch task's drop" order.
                    tokio::select! {
                        biased;
                        result = &mut wait => {
                            panic!("the parked dispatch never settles: {result:?}");
                        }
                        () = probe_in_waiter.notified() => {}
                    }
                }
                wait.await.expect_err("the dispatch task never settles")
                // `wait`'s borrow of the guard ends with the block.
            };
            *reported_in_waiter.borrow_mut() = Some(result);
            // The guard drop backstop records Aborted after the epoch moved.
            drop(guard);
        });
        // The dispatch task is genuinely in flight before the abort.
        entered.notified().await;
        if re_poll_waiter_before_abort {
            probe.notify_waiters();
            // Let the waiter take its probe turn before the abort.
            tokio::task::yield_now().await;
            tokio::task::yield_now().await;
        }
        runtime.scheduler().cancel_all();
        // Pump until the waiter reports: the dispatch task's abort drops the
        // completion sender, and the waiter's await resolves from that drop.
        for _ in 0..16 {
            if reported_in_body.borrow().is_some() {
                return;
            }
            tokio::task::yield_now().await;
        }
        panic!("the waiter never reported after cancel_all");
    });
    reported
        .borrow()
        .as_ref()
        .copied()
        .expect("the waiter reported")
}

#[test]
fn dropped_sender_after_cancel_all_is_aborted_whichever_task_polls_first() {
    // The dispatch task's drop lands before any further waiter poll.
    assert_eq!(drive_dropped_sender(false), TurnWaitError::Aborted);
    // The waiter is polled once more between the parked dispatch and the abort.
    assert_eq!(drive_dropped_sender(true), TurnWaitError::Aborted);
}

/// A dispatcher whose dispatch panics with a unique marker: the dispatch
/// task's unwind drops the completion sender without any abort epoch move — a
/// genuine settlement fault.
struct PanickingDispatcher;

#[async_trait(?Send)]
impl TurnDispatcher for PanickingDispatcher {
    async fn dispatch_turn(
        &self,
        _turn: TurnToSend,
        _observer: &dyn RequestObserver,
        _on_first_token: &dyn Fn(i64),
    ) -> anyhow::Result<TurnDispatchOutcome> {
        unreachable!("the panicking dispatcher only runs the cancellable path")
    }

    async fn dispatch_turn_cancellable(
        &self,
        _turn: TurnToSend,
        _observer: &dyn RequestObserver,
        _on_first_token: &dyn Fn(i64),
        _cancellation: CancellationToken,
    ) -> anyhow::Result<Option<TurnDispatchOutcome>> {
        std::panic::panic_any(SETTLEMENT_FAULT_MARKER)
    }
}

/// Panic payload marker for the settlement-fault test, so the scoped hook can
/// swallow only this test's expected panic.
const SETTLEMENT_FAULT_MARKER: &str = "test: deliberate settlement fault";

#[test]
fn dropped_sender_without_an_abort_is_settlement_lost() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::dropped_sender_without_an_abort_is_settlement_lost"
        ),
        &[],
    ) {
        return;
    }
    let reported: Rc<RefCell<Option<TurnWaitError>>> = Rc::new(RefCell::new(None));
    let reported_in_body = reported.clone();

    // Swallow only this test's deliberate panic payload; anything else is
    // printed like the default hook, and the original hook is restored after
    // the drive.
    let previous_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|info| {
        let is_expected = info
            .payload()
            .downcast_ref::<&str>()
            .is_some_and(|payload| *payload == SETTLEMENT_FAULT_MARKER);
        if !is_expected {
            eprintln!("{info}");
        }
    }));

    drive_local(async move {
        let runtime = aiperf_engine::kernel::native_measurement::native_scheduled_runtime(
            clock_sim(),
            0,
            Rc::new(PanickingDispatcher),
            StopConfig::default(),
            false,
            aiperf_workloads::timing::cancellation::Phase::Profiling,
        );
        let waiter_runtime = runtime.clone();
        let reported_in_waiter = reported_in_body.clone();
        tokio::task::spawn_local(async move {
            let guard = waiter_runtime.open_session(NonZeroU32::MIN).unwrap();
            let result = waiter_runtime
                .issue_turn_and_wait(
                    &guard,
                    test_turn(),
                    &CancellationToken::new(),
                    Box::new(|_| {}),
                )
                .await;
            *reported_in_waiter.borrow_mut() =
                Some(result.expect_err("the dispatch task never settles"));
        });
        for _ in 0..16 {
            if reported_in_body.borrow().is_some() {
                return;
            }
            tokio::task::yield_now().await;
        }
        panic!("the waiter never reported after the dispatch fault");
    });

    // Restore the hook that was installed before this test.
    let scoped = std::panic::take_hook();
    drop(scoped);
    std::panic::set_hook(previous_hook);
    assert_eq!(
        *reported.borrow(),
        Some(TurnWaitError::SettlementLost),
        "a sender dropped without an abort-epoch move is a settlement fault"
    );
}

// ---------------------------------------------------------------------------
// One cancellation input, no bridge. An issue_turn_and_wait turn and
// a controller-credit turn both ride the native token straight into
// dispatch_turn_cancellable; a token-carrying turn never takes the
// credit-dispatch fast path. (The credit-cancellation behaviour tests in
// credit_work.rs pass with unchanged assertions; the structural no-bridge
// proof is the structural no-bridge sweep.)
// ---------------------------------------------------------------------------

#[test]
fn agent_turn_cancellation_flows_through_dispatch_turn_cancellable() {
    let (gated, _gate) = SessionScriptDispatcher::settling_gated(clock_sim());
    let dispatcher = Rc::new(gated);
    let entered = dispatcher.entered.clone();
    let outside = dispatcher.clone();
    let cancelled: Result<(IssuedCredit, TurnDispatchOutcome), TurnWaitError> =
        drive_local(async move {
            let runtime = aiperf_engine::kernel::native_measurement::native_scheduled_runtime(
                clock_sim(),
                0,
                dispatcher,
                StopConfig::default(),
                false,
                aiperf_workloads::timing::cancellation::Phase::Profiling,
            );
            let guard = runtime.open_session(NonZeroU32::MIN).unwrap();
            let token = CancellationToken::new();
            let waiter_runtime = runtime.clone();
            let waiter_token = token.clone();
            let waiter = tokio::task::spawn_local(async move {
                waiter_runtime
                    .issue_turn_and_wait(&guard, test_turn(), &waiter_token, Box::new(|_| {}))
                    .await
            });
            // The turn is genuinely in flight before the cancel.
            entered.notified().await;
            token.cancel();
            waiter.await.expect("the waiter task never panics")
        });
    let (_credit, outcome) = cancelled.expect("a cancelled turn settles, it never errors");
    assert_eq!(outcome.terminal, ReplayTerminalStatus::Canceled);
    let records = outside.records.borrow();
    assert_eq!(records.len(), 1);
    assert!(
        records[0].via_cancellable,
        "the token went straight into dispatch_turn_cancellable"
    );
}

// ---------------------------------------------------------------------------
// A mock-server agent session — the session lifecycle over the real
// record-collecting HTTP path (TransportSink + the workspace mock server),
// with ChatMessage capture on every turn.
// ---------------------------------------------------------------------------

/// The workspace `aiperf-mock-server` process, spawned on an ephemeral port.
struct RealMock {
    child: std::process::Child,
    base_url: String,
}

impl RealMock {
    /// Locate the mock-server binary: the explicit env var, then this test
    /// binary's own profile directory, then the workspace target dir's
    /// debug/release profiles (the sibling resolver pattern from
    /// `scheduled_real_mock.rs`). Returns None when no candidate exists.
    fn mock_binary() -> Option<std::path::PathBuf> {
        if let Some(path) = std::env::var_os("AIPERF_MOCK_RS_BIN") {
            return Some(path.into());
        }
        let binary_name = format!("aiperf-mock-server{}", std::env::consts::EXE_SUFFIX);
        if let Ok(current_exe) = std::env::current_exe()
            && let Some(profile_dir) = current_exe.parent().and_then(|deps_dir| deps_dir.parent())
        {
            let candidate = profile_dir.join(&binary_name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
        let target_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target");
        ["debug", "release"]
            .iter()
            .map(|profile| target_dir.join(profile).join(&binary_name))
            .find(|candidate| candidate.is_file())
    }

    fn spawn() -> Option<Self> {
        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .ok()?
            .local_addr()
            .ok()?
            .port();
        let binary = Self::mock_binary()?;
        let child = match std::process::Command::new(&binary)
            .arg("--host")
            .arg("127.0.0.1")
            .arg("--port")
            .arg(port.to_string())
            .arg("--no-tokenizer")
            .arg("--ttft")
            .arg("4")
            .arg("--itl")
            .arg("1")
            .arg("--disable-prefix-cache")
            .arg("--random-seed")
            .arg("7")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
        {
            Ok(child) => child,
            Err(error) => {
                eprintln!(
                    "SKIP: cannot launch {}: {error} (set AIPERF_MOCK_RS_BIN)",
                    binary.display()
                );
                return None;
            }
        };
        for _ in 0..250 {
            if std::net::TcpStream::connect(("127.0.0.1", port)).is_ok() {
                return Some(Self {
                    child,
                    base_url: format!("http://127.0.0.1:{port}"),
                });
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        let mut child = child;
        let _ = child.kill();
        eprintln!("SKIP: aiperf-mock-server did not become ready");
        None
    }
}

impl Drop for RealMock {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// One streamed chat wire body for the mock agent session.
fn mock_chat_body() -> aiperf_core::segment_store::body_plan::RequestBody {
    aiperf_core::segment_store::body_plan::RequestBody::Wire(bytes::Bytes::from(
        serde_json::to_vec(&serde_json::json!({
            "model": "m", "stream": true, "stream_options": {"include_usage": true},
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 16,
        }))
        .unwrap(),
    ))
}

#[test]
fn mock_server_agent_session_full_length_and_early_close() {
    let Some(mock) = RealMock::spawn() else {
        eprintln!("SKIP: aiperf-mock-server unavailable; set AIPERF_MOCK_RS_BIN");
        return;
    };
    drive_local(async move {
        // The actual HTTP transport retains its live clock; scripted peers above
        // use SimClock, including the cancellation-only parked dispatches.
        let clock = aiperf_core::clock::RealClock::new();
        let endpoint = aiperf_core::endpoints::EndpointRegistry::builtin()
            .expect("builtin endpoint registry")
            .prepare(
                &EndpointId::new("chat").expect("chat endpoint id"),
                aiperf_core::endpoints::RawEndpointConfig {
                    streaming: true,
                    ..aiperf_core::endpoints::RawEndpointConfig::default()
                },
            )
            .expect("prepare chat endpoint");
        let mut table = aiperf_core::endpoints::PreparedEndpointTable::new();
        let key = table.push(endpoint).expect("one binding fits");
        let origin_ns = clock.now_ns();
        let sink = aiperf_engine::transports::http::sink::TransportSink::new(
            clock.clone(),
            origin_ns,
            &mock.base_url,
            "m",
            false,
        )
        .with_prepared_endpoints(Rc::new(table));
        let dispatcher = Rc::new(
            crate::phase_integration::common::FixtureHttpDispatcher::new(
                sink,
                clock.clone(),
                origin_ns,
                "m".into(),
            ),
        );
        let runtime = aiperf_engine::kernel::native_measurement::native_scheduled_runtime(
            clock,
            origin_ns,
            dispatcher,
            StopConfig::default(),
            false,
            aiperf_workloads::timing::cancellation::Phase::Profiling,
        );

        let capture = aiperf_core::model::exchange::transport::ResponseCapture::chat_message(
            NonZeroU32::new(1 << 20).unwrap(),
            NonZeroU32::new(1 << 20).unwrap(),
            None,
        );
        let endpoint_ref = || {
            TurnEndpoint::Prepared(PreparedEndpointReference {
                key,
                endpoint_id: EndpointId::new("chat").expect("chat endpoint id"),
            })
        };
        let agent_turn = || AuthoredTurn {
            endpoint: endpoint_ref(),
            request_body: Some(mock_chat_body()),
            request_headers: aiperf_core::model::exchange::headers::HeaderList::new(),
            effective_model: None,
            input_length: 2,
            max_output_tokens: 16,
            is_streaming: true,
            response_capture: capture,
        };

        // Full-length session: two turns, then a Finished close.
        let guard = runtime.open_session(NonZeroU32::new(2).unwrap()).unwrap();
        for expected_index in 0..2 {
            let (credit, outcome) = runtime
                .issue_turn_and_wait(
                    &guard,
                    agent_turn(),
                    &CancellationToken::new(),
                    Box::new(|_| {}),
                )
                .await
                .expect("the mock session's turn settles");
            assert_eq!(credit.turn_index, expected_index);
            assert_eq!(outcome.terminal, ReplayTerminalStatus::Completed);
            let capture = outcome
                .chat_capture
                .expect("ChatMessage turns settle with a capture");
            assert_eq!(
                capture.failure, None,
                "capture failed: {:?}",
                capture.failure
            );
            let message = capture.message.expect("a completed capture message");
            assert!(
                message
                    .content
                    .as_deref()
                    .is_some_and(|content| !content.is_empty()),
                "the mock's reply assembled into the capture"
            );
        }
        guard
            .close(SessionEnd::Finished)
            .await
            .expect("a full-length close retires cleanly");

        // Early close: planned 3, one turn issued, then Finished.
        let early = runtime.open_session(NonZeroU32::new(3).unwrap()).unwrap();
        let (_credit, outcome) = runtime
            .issue_turn_and_wait(
                &early,
                agent_turn(),
                &CancellationToken::new(),
                Box::new(|_| {}),
            )
            .await
            .expect("the early session's turn settles");
        assert_eq!(outcome.terminal, ReplayTerminalStatus::Completed);
        early
            .close(SessionEnd::Finished)
            .await
            .expect("an early close retires cleanly");

        let report = runtime.finish("session_lifecycle_e2e", None);
        assert_eq!(report.session_retire_errors, 0);
        assert_eq!(runtime.active_session_count(), 0);
        assert_eq!(runtime.active_url_index_count(), 0);
    });
}
