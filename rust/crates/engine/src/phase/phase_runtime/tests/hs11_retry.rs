// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Phase runtime unit controls.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::num::NonZeroU32;
use std::rc::Rc;

use crate::kernel::agent::history::ChatHistory;
use aiperf_core::clock::Clock;
use aiperf_core::model::agent::trajectory::ModelCallIndex;
use aiperf_core::model::exchange::credit::PreparedEndpointReference;
use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
use aiperf_core::model::exchange::dispatch::RequestObserver;
use aiperf_core::model::exchange::endpoint_models::EndpointKey;
use aiperf_core::model::exchange::measure::ChatCapture;
use aiperf_core::model::exchange::measure::DispatchFailure;
use aiperf_core::model::exchange::measure::ErrorKind;
use aiperf_core::model::exchange::measure::FinishReason;
use aiperf_core::model::exchange::measure::ModelResponseMetadata;
use aiperf_core::model::exchange::measure::RequestTrace;
use aiperf_core::model::exchange::measure::TurnDispatchOutcome;
use aiperf_core::model::exchange::wire::ChatMessage;
use aiperf_core::model::exchange::wire::ChatRole;
use aiperf_core::model::exchange::wire::ToolCallFunction;
use aiperf_core::model::exchange::wire::ToolCallId;
use aiperf_core::model::exchange::wire::ToolCallKind;
use aiperf_core::model::exchange::wire::ToolCallWire;
use aiperf_core::registry::registry_id::RegistryId;
use aiperf_workloads::agent::action::ModelCall;
use aiperf_workloads::agent::api::cancel::CancelLatch;
use aiperf_workloads::agent::cancel::SessionCancel;
use aiperf_workloads::timing::StopConfig;
use aiperf_workloads::timing::phase::SessionEnd;
use async_trait::async_trait;
use bytes::Bytes;
use tokio_util::sync::CancellationToken;
use {crate::kernel::agent::model::ModelCallOutcome, crate::kernel::agent::model::ModelClient};

use aiperf_core::dispatch::turn::TurnToSend;
use aiperf_workloads::scheduling::scheduled::TurnDispatcher;
use {
    crate::phase::agent::client::ModelCallTarget, crate::phase::agent::client::ScheduledModelClient,
};
use {
    crate::phase::phase_runtime::tests::PhaseDispatchTracker,
    crate::phase::phase_runtime::tests::captured_context,
};

#[derive(Clone, Copy, Debug)]
enum Script {
    Fail429,
    Freeze429,
    RefuseRetry429,
    Complete,
}

struct ProbeDispatcher {
    clock: Rc<dyn Clock>,
    script: RefCell<VecDeque<Script>>,
    phase_context: Option<aiperf_workloads::timing::phase::PhaseContext>,
    /// `(turn_index, num_turns)` of every dispatched wire try.
    dispatched: RefCell<Vec<(usize, usize)>>,
}

#[async_trait(?Send)]
impl TurnDispatcher for ProbeDispatcher {
    async fn dispatch_turn(
        &self,
        _turn: TurnToSend,
        _observer: &dyn RequestObserver,
        _on_first_token: &dyn Fn(i64),
    ) -> anyhow::Result<TurnDispatchOutcome> {
        panic!("agent turns take the cancellable path")
    }

    async fn dispatch_turn_cancellable(
        &self,
        turn: TurnToSend,
        _observer: &dyn RequestObserver,
        _on_first_token: &dyn Fn(i64),
        _cancellation: CancellationToken,
    ) -> anyhow::Result<Option<TurnDispatchOutcome>> {
        self.dispatched
            .borrow_mut()
            .push((turn.turn_index, turn.num_turns));
        let scripted = self
            .script
            .borrow_mut()
            .pop_front()
            .expect("every dispatched try is scripted");
        if matches!(scripted, Script::Freeze429) {
            self.phase_context.as_ref().unwrap().mark_all_sent();
        }
        let capture = match scripted {
            Script::Fail429 | Script::Freeze429 | Script::RefuseRetry429 => ChatCapture {
                failure: Some(DispatchFailure::Transport {
                    kind: ErrorKind::Http,
                    status: Some(429),
                }),
                ..ChatCapture::default()
            },
            Script::Complete => ChatCapture {
                message: Some(ChatMessage {
                    role: ChatRole::Assistant,
                    content: None,
                    tool_calls: vec![ToolCallWire {
                        id: ToolCallId::new("call-1").unwrap(),
                        kind: ToolCallKind::Function,
                        function: ToolCallFunction {
                            name: "echo".into(),
                            arguments: "{}".into(),
                        },
                    }],
                    tool_call_id: None,
                    reasoning: None,
                }),
                finish: Some(FinishReason::ToolCalls),
                history_content_bytes: 2,
                ..ChatCapture::default()
            },
        };
        let now = self.clock.now_ns();
        Ok(Some(TurnDispatchOutcome {
            completion_error:
                aiperf_core::model::exchange::measure::observe::CompletionError::Unknown,
            start_ns: now,
            end_ns: now,
            last_content_ns: None,
            terminal: ReplayTerminalStatus::Completed,
            response_text: String::new(),
            model_response: ModelResponseMetadata::default(),
            chat_capture: Some(Box::new(capture)),
            prompt_tokens: Some(1),
            completion_tokens: Some(1),
            http: RequestTrace::default(),
        }))
    }
}

struct ProbeTracker {
    inner: PhaseDispatchTracker,
    refuses_retry: bool,
}

impl aiperf_workloads::scheduling::scheduled::TurnLifecycleObserver for ProbeTracker {
    fn on_issue(&self, turn: &TurnToSend) -> bool {
        !(self.refuses_retry && turn.turn_index > 0) && self.inner.on_issue(turn)
    }
    fn on_first_token(&self, uuid: uuid::Uuid) {
        self.inner.on_first_token(uuid);
    }
    fn on_terminal(
        &self,
        credit: &aiperf_core::model::exchange::credit::IssuedCredit,
        outcome: &TurnDispatchOutcome,
    ) {
        self.inner.on_terminal(credit, outcome);
    }
    fn has_phase_ended(&self) -> bool {
        self.inner.has_phase_ended()
    }
    fn on_session_opened(&self) {
        self.inner.on_session_opened();
    }
    fn on_owner_session_opened(
        &self,
    ) -> Result<(), aiperf_workloads::timing::phase::PhaseProgressError> {
        self.inner.on_owner_session_opened()
    }
    fn on_retry_reserved(&self) -> Result<(), aiperf_workloads::timing::phase::PhaseProgressError> {
        self.inner.on_retry_reserved()
    }
    fn on_retry_released(&self) -> Result<(), aiperf_workloads::timing::phase::PhaseProgressError> {
        self.inner.on_retry_released()
    }
    fn on_owner_session_retired(
        &self,
        retirement: &aiperf_workloads::timing::phase::SessionRetirement<'_>,
    ) -> Result<
        aiperf_workloads::timing::phase::RetireOutcome,
        aiperf_workloads::timing::phase::RetireError,
    > {
        self.inner.on_owner_session_retired(retirement)
    }
    fn on_session_retired(
        &self,
        retirement: &aiperf_workloads::timing::phase::SessionRetirement<'_>,
    ) -> Result<
        aiperf_workloads::timing::phase::RetireOutcome,
        aiperf_workloads::timing::phase::RetireError,
    > {
        self.inner.on_session_retired(retirement)
    }
}

fn target() -> Rc<ModelCallTarget> {
    Rc::new(ModelCallTarget {
        streaming: true,
        uses_codex_instructions: false,
        secret_values: Default::default(),
        endpoint: PreparedEndpointReference {
            key: EndpointKey::from_index(0),
            endpoint_id: RegistryId::new("chat").unwrap(),
        },
        request_headers: aiperf_core::model::exchange::headers::HeaderList::new(),
        override_inner: Bytes::from_static(br#""model":"mock","stream":true"#),
    })
}

fn history() -> ChatHistory {
    let mut history = ChatHistory::default();
    for (role, text) in [(ChatRole::System, "system"), (ChatRole::User, "task")] {
        history
            .append(
                &ChatMessage {
                    role,
                    content: Some(text.to_owned()),
                    tool_calls: vec![],
                    tool_call_id: None,
                    reasoning: None,
                },
                Some(8 * 1024 * 1024),
            )
            .unwrap();
    }
    history
}

#[derive(Debug)]
struct ProbeRun {
    outcomes: Vec<String>,
    dispatched: Vec<(usize, usize)>,
    /// Worker-local admission of a NEW session after the calls.
    new_session_admitted: bool,
    worker_counters: (u64, u64, u64, u64),
    /// Phase counters `(requests, root, sessions, total_turns)` after calls.
    phase_counters: Option<(u64, u64, u64, u64)>,
    phase_all_sent_before_close: Option<bool>,
    phase_closed: Option<(u64, u64, u64, bool)>,
    worker_closed_owner_count: u64,
    retire_errors: u64,
}

/// One root agent session planning `model_calls` logical calls issues
/// `calls` logical calls through the real client over `script`.
fn drive(
    stop: StopConfig,
    with_phase_tracker: bool,
    model_calls: u32,
    calls: u32,
    script: Vec<Script>,
) -> ProbeRun {
    drive_seeded(
        stop,
        with_phase_tracker,
        model_calls,
        calls,
        script,
        7,
        Rc::new(RetryClock::default()),
    )
}

fn drive_seeded(
    stop: StopConfig,
    with_phase_tracker: bool,
    model_calls: u32,
    calls: u32,
    script: Vec<Script>,
    seed: u64,
    clock: Rc<dyn Clock>,
) -> ProbeRun {
    let refuses_retry = script
        .iter()
        .any(|item| matches!(item, Script::RefuseRetry429));
    let context = with_phase_tracker.then(|| captured_context(stop));
    let dispatcher = Rc::new(ProbeDispatcher {
        clock: clock.clone(),
        script: RefCell::new(script.into()),
        phase_context: context.clone(),
        dispatched: RefCell::new(Vec::new()),
    });
    let runtime = crate::kernel::native_measurement::native_scheduled_runtime(
        clock.clone(),
        clock.now_ns(),
        dispatcher.clone(),
        stop,
        true,
        aiperf_workloads::timing::cancellation::Phase::Profiling,
    );
    runtime.set_agent_request_reservation(true);
    if let Some(context) = &context {
        runtime.set_turn_lifecycle_observer(Rc::new(ProbeTracker {
            inner: PhaseDispatchTracker::new(context.clone()),
            refuses_retry,
        }));
    }
    tokio::task::LocalSet::new().block_on(
        &tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap(),
        async {
            let guard = runtime
                .open_session(NonZeroU32::new(model_calls).unwrap())
                .unwrap();
            let phase = CancelLatch::new();
            let cancel = SessionCancel::profile(&phase);
            let mut outcomes = Vec::new();
            {
                let client = ScheduledModelClient::new(
                    runtime.clone(),
                    &guard,
                    cancel.clone(),
                    target(),
                    NonZeroU32::new(1 << 20).unwrap(),
                    NonZeroU32::new(8 * 1024 * 1024).unwrap(),
                    NonZeroU32::new(32),
                );
                client.set_retry_policy(aiperf_core::model::agent::spec::ModelRetryPolicy {
                    max_attempts: NonZeroU32::new(3).unwrap(),
                    seed,
                });
                client.set_deadline(Some(aiperf_core::clock::ClockDeadline::start(
                    clock.clone(),
                    120_000_000_000,
                )));
                for index in 0..calls {
                    let outcome = client
                        .call(
                            &ModelCall {
                                call: ModelCallIndex::new(index),
                                max_output_tokens: Some(64),
                            },
                            &history(),
                        )
                        .await;
                    let completed = matches!(outcome, ModelCallOutcome::Completed { .. });
                    outcomes.push(format!("{outcome:?}"));
                    if !completed {
                        break;
                    }
                }
            }
            let new_session_admitted = runtime.can_issue(true);
            let worker = runtime.admission_state();
            let worker_counters = (
                worker.requests_sent,
                worker.root_requests_sent,
                worker.sent_sessions,
                worker.total_session_turns,
            );
            let phase_counters = context.as_ref().map(|context| {
                let snapshot = context.progress().snapshot();
                (
                    snapshot.requests_sent,
                    snapshot.root_requests_sent,
                    snapshot.sent_sessions,
                    snapshot.total_session_turns,
                )
            });
            let phase_all_sent_before_close = context
                .as_ref()
                .map(|context| context.progress().all_sent());
            guard.close(SessionEnd::Finished).await.unwrap();
            let phase_closed = context.as_ref().map(|context| {
                let snapshot = context.progress().snapshot();
                (
                    snapshot.open_owner_sessions,
                    snapshot.completed_sessions,
                    snapshot.cancelled_sessions,
                    context.progress().all_sent(),
                )
            });
            ProbeRun {
                outcomes,
                dispatched: dispatcher.dispatched.borrow().clone(),
                new_session_admitted,
                worker_counters,
                phase_counters,
                phase_all_sent_before_close,
                phase_closed,
                worker_closed_owner_count: runtime.admission_state().open_owner_sessions,
                retire_errors: runtime.session_retire_errors(),
            }
        },
    )
}

#[derive(Default)]
struct RetryClock {
    now: std::cell::Cell<i64>,
    sleeps: RefCell<Vec<i64>>,
}

impl Clock for RetryClock {
    fn now_ns(&self) -> i64 {
        self.now.get()
    }

    fn sleep(
        self: Rc<Self>,
        duration_ns: i64,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = ()>>> {
        Box::pin(async move {
            self.sleeps.borrow_mut().push(duration_ns);
            self.now.set(self.now.get() + duration_ns);
        })
    }

    fn drive(
        self: std::rc::Rc<Self>,
        body: std::pin::Pin<Box<dyn std::future::Future<Output = ()> + '_>>,
    ) -> aiperf_core::clock::RunOutcome {
        aiperf_core::clock::drive_local(body)
    }
}

#[test]
fn phase_tracker_refusal_names_phase_end_without_an_observed_latch() {
    let run = drive_seeded(
        session_count_one(),
        true,
        1,
        1,
        vec![Script::Freeze429],
        7,
        Rc::new(RetryClock::default()),
    );
    assert!(
        run.outcomes[0].starts_with("Cancelled { source: PhaseEnd"),
        "{run:#?}"
    );
    assert_eq!(run.dispatched.len(), 1, "{run:#?}");
    assert_eq!(run.worker_counters, (1, 1, 1, 1));
    assert_eq!(run.phase_counters, Some((1, 1, 1, 1)));
    assert_eq!(run.retire_errors, 0, "{run:#?}");
}

#[test]
fn phase_and_worker_refused_retry_roll_back_both_reservations() {
    let run = drive_seeded(
        session_count_one(),
        true,
        1,
        1,
        vec![Script::RefuseRetry429],
        7,
        Rc::new(RetryClock::default()),
    );
    assert!(
        run.outcomes[0].starts_with("Failed { class: RateLimitExhausted"),
        "{run:#?}"
    );
    assert_eq!(run.dispatched, vec![(0, 1)]);
    assert_eq!(run.worker_counters, (1, 1, 1, 1));
    assert_eq!(run.phase_counters, Some((1, 1, 1, 1)));
    assert_eq!(run.retire_errors, 0);
}

#[test]
fn p2_no_retry_admission_sequences_match_main_counter() {
    for budget in 2..=5 {
        let stop = StopConfig {
            total_expected_requests: Some(budget),
            ..StopConfig::default()
        };
        let checker = aiperf_workloads::timing::StopChecker::new(&stop);
        let mut baseline = aiperf_workloads::multiturn::CreditCounter::default();
        for prefix in 0..=3 {
            if prefix > 0 && checker.can_send_any(&baseline.run_state(0, false), 0) {
                let turn = aiperf_workloads::multiturn::authored_turn(
                    aiperf_workloads::multiturn::AuthoredTurnStamp {
                        session_id: "baseline".into(),
                        correlation_id: "baseline".into(),
                        turn_index: prefix as usize - 1,
                        planned_turns: 3,
                        is_owner_managed: false,
                    },
                    aiperf_workloads::multiturn::AuthoredTurn {
                        endpoint: aiperf_core::model::exchange::credit::TurnEndpoint::Prepared(
                            target().endpoint.clone(),
                        ),
                        request_body: None,
                        request_headers: Default::default(),
                        effective_model: None,
                        input_length: 1,
                        max_output_tokens: 1,
                        is_streaming: false,
                        response_capture:
                            aiperf_core::model::exchange::transport::ResponseCapture::Auto,
                    },
                    aiperf_core::model::exchange::credit::CreditPhase::Profiling,
                    uuid::Uuid::from_u128(prefix as u128),
                );
                baseline.increment_sent(&turn, &stop);
            }
            let state = baseline.run_state(0, false);
            let run = drive_seeded(
                stop,
                true,
                3,
                prefix,
                vec![Script::Complete; prefix as usize],
                7,
                Rc::new(RetryClock::default()),
            );
            // The native-agent policy adds this root-only predicate
            // to the generic request-count wire cap.
            let owed = state
                .total_session_turns
                .saturating_sub(state.root_requests_sent);
            let main_agent_admission = checker.can_start_new_session(&state, 0)
                && owed < budget.saturating_sub(state.requests_sent);
            assert_eq!(
                run.new_session_admitted, main_agent_admission,
                "budget={budget}, prefix={prefix}, {run:#?}"
            );
            assert_eq!(
                run.worker_counters,
                (
                    state.requests_sent,
                    state.root_requests_sent,
                    state.sent_sessions,
                    state.total_session_turns
                ),
                "budget={budget}, prefix={prefix}"
            );
            assert_eq!(run.phase_counters, Some(run.worker_counters));
            assert_eq!(run.retire_errors, 0);
        }
    }
}

#[test]
fn p2_native_agent_admission_refuses_a_fully_owed_request_budget() {
    let run = drive(
        StopConfig {
            total_expected_requests: Some(3),
            ..StopConfig::default()
        },
        true,
        3,
        1,
        vec![Script::Complete],
    );
    assert_eq!(run.worker_counters, (1, 1, 1, 3));
    assert_eq!(run.phase_counters, Some(run.worker_counters));
    assert!(
        !run.new_session_admitted,
        "native agent reservation must reject sent1 + owed2 == budget3: {run:#?}"
    );
}

#[test]
fn finite_model_call_attempt_bound_stops_transient_failures() {
    let run = drive_seeded(
        session_count_one(),
        true,
        1,
        1,
        vec![Script::Fail429; 10],
        7,
        Rc::new(RetryClock::default()),
    );
    assert!(
        run.outcomes[0].starts_with("Failed { class: RateLimitExhausted"),
        "{run:#?}"
    );
    assert_eq!(run.dispatched.len(), 3);
    assert_eq!(run.worker_counters, (3, 3, 1, 3));
    assert_eq!(run.phase_counters, Some((3, 3, 1, 3)));
    assert_eq!(run.phase_closed, Some((0, 1, 0, true)));
    assert_eq!(run.worker_closed_owner_count, 0);
}

#[test]
fn seeded_client_jitter_repeats_independently_of_request_uuids() {
    let sample = |seed| {
        let clock = Rc::new(RetryClock::default());
        let run = drive_seeded(
            session_count_one(),
            true,
            1,
            1,
            vec![Script::Fail429, Script::Fail429, Script::Complete],
            seed,
            clock.clone(),
        );
        assert!(run.outcomes[0].starts_with("Completed"), "{run:#?}");
        assert_eq!(run.dispatched.len(), 3);
        let waits = clock.sleeps.borrow().clone();
        assert_eq!(waits.len(), 2, "actual client retries sleep twice");
        waits
    };
    let first = sample(7);
    assert_eq!(first, sample(7));
    assert_ne!(first, sample(8));
}

fn session_count_one() -> StopConfig {
    StopConfig {
        expected_num_sessions: Some(1),
        ..StopConfig::default()
    }
}

/// Control: the worker-local gate alone (no phase tracker) retries twice.
#[test]
fn p1_control_worker_local_gate_retries_twice() {
    let run = drive(
        session_count_one(),
        false,
        1,
        1,
        vec![Script::Fail429, Script::Fail429, Script::Complete],
    );
    eprintln!("P1-control {run:#?}");
    assert!(run.outcomes[0].starts_with("Completed"), "{run:#?}");
    assert_eq!(run.dispatched.len(), 3, "{run:#?}");
}

/// Native profile shape: the phase tracker is installed exactly as
/// `build_phase_runtime` installs it. Same script, same stop.
#[test]
fn p1_native_profile_phase_tracker_retries_twice() {
    let run = drive(
        session_count_one(),
        true,
        1,
        1,
        vec![Script::Fail429, Script::Fail429, Script::Complete],
    );
    eprintln!("P1-phase {run:#?}");
    assert!(run.outcomes[0].starts_with("Completed"), "{run:#?}");
    assert_eq!(run.dispatched, vec![(0, 1), (1, 2), (2, 3)]);
    assert_eq!(run.worker_counters, (3, 3, 1, 3));
    assert_eq!(run.phase_counters, Some((3, 3, 1, 3)));
    assert_eq!(run.phase_all_sent_before_close, Some(false));
    assert_eq!(run.phase_closed, Some((0, 1, 0, true)));
    assert_eq!(run.worker_closed_owner_count, 0);
    assert_eq!(run.retire_errors, 0);
}

/// Retries consume the phase session-turn budget: with model_calls=3
/// one retry on call 0 and one on call 1 must still leave call 2.
#[test]
fn p1b_native_profile_retries_do_not_starve_later_logical_calls() {
    let run = drive(
        session_count_one(),
        true,
        3,
        3,
        vec![
            Script::Fail429,
            Script::Complete,
            Script::Fail429,
            Script::Complete,
            Script::Complete,
        ],
    );
    eprintln!("P1b-phase {run:#?}");
    assert_eq!(run.outcomes.len(), 3, "{run:#?}");
    assert!(
        run.outcomes
            .iter()
            .all(|outcome| outcome.starts_with("Completed")),
        "{run:#?}"
    );
    assert_eq!(run.dispatched.len(), 5, "{run:#?}");
    assert_eq!(run.worker_counters, (5, 5, 1, 5));
    assert_eq!(run.phase_counters, Some((5, 5, 1, 5)));
    assert_eq!(run.phase_all_sent_before_close, Some(false));
    assert_eq!(run.retire_errors, 0);
}

/// The agent-profile admission arithmetic, with no retries:
/// `requests: 4`, `model_calls: 3`; after session A's two calls,
/// session B is admitted at `sent + owed = 2 + 1 < 4`.
#[test]
fn p2_request_count_admission_matches_documented_arithmetic() {
    let run = drive(
        StopConfig {
            total_expected_requests: Some(4),
            ..StopConfig::default()
        },
        true,
        3,
        2,
        vec![Script::Complete, Script::Complete],
    );
    eprintln!("P2 {run:#?}");
    assert_eq!(run.dispatched.len(), 2, "{run:#?}");
    assert!(
        run.new_session_admitted,
        "session B must be admitted at sent + owed = 2 + 1 < 4: {run:#?}"
    );
}
