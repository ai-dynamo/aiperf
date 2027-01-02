// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tests for the parent module.

//! The `TurnIssueRefusal` producing-site map: one test per refusal arm of
//! `issue_turn_internal`, each also pinning that `stop_reached` is
//! notified on every refusal arm.

use super::*;
use aiperf_core::clock::SimClock;
use aiperf_core::model::exchange::endpoint_models::EndpointKey;
use aiperf_core::model::exchange::transport::ResponseCapture;

/// A dispatcher whose dispatch must never run: every test in this module
/// either refuses before dispatch or drives the no-op success arm.
struct NoopDispatcher;

#[async_trait(?Send)]
impl TurnDispatcher for NoopDispatcher {
    async fn dispatch_turn(
        &self,
        _turn: TurnToSend,
        _observer: &dyn RequestObserver,
        _on_first_token: &dyn Fn(i64),
    ) -> Result<TurnDispatchOutcome> {
        panic!("a refused turn never dispatches")
    }
}

#[tokio::test(flavor = "current_thread")]
async fn direct_runtime_preserves_local_phase_identity_bytes() {
    use aiperf_core::dispatch::identity::{IdentityCoordinates, IdentityKind, derive_uuid};

    for (phase, expected_phase) in [(Phase::Warmup, "Warmup"), (Phase::Profiling, "Profiling")] {
        let runtime = crate::scheduling::test_util::scheduled_runtime(
            Rc::new(SimClock::new()),
            0,
            Rc::new(NoopDispatcher),
            StopConfig::default(),
            true,
            phase,
        );
        assert_eq!(
            runtime.identity_basis(),
            crate::multiturn::IdentityBasis::LocalDeclared
        );
        assert_eq!(
            runtime.identity_scope.borrow().phase.as_bytes(),
            expected_phase.as_bytes()
        );
        // Pin the pre-existing local coordinate bytes independently of Debug
        // and of the constructor's scope/coordinate helpers.
        let expected_coordinate = IdentityCoordinates {
            seed: 0,
            phase: expected_phase,
            template: "agent-root",
            lane: 0,
            lane_generation: 0,
            occurrence: 0,
            session_position: 0,
            attempt: 0,
        };
        let session = runtime.open_session(NonZeroU32::MIN).unwrap();
        assert_eq!(
            session.id(),
            derive_uuid(IdentityKind::Session, expected_coordinate).to_string()
        );
        assert_eq!(
            runtime.mint_owner_request(&session.state).unwrap(),
            derive_uuid(IdentityKind::Request, expected_coordinate)
        );
        assert_eq!(runtime.identity_mint().borrow().len(), 2);
    }
}

#[tokio::test(flavor = "current_thread")]
async fn repeated_runtime_inputs_repeat_owner_session_ids() {
    let sequence = || {
        let runtime = runtime_with_gate(None);
        let a = runtime.open_session(NonZeroU32::MIN).unwrap();
        let b = runtime.open_session(NonZeroU32::MIN).unwrap();
        let ids = [a.id().to_owned(), b.id().to_owned()];
        assert_ne!(ids[0], ids[1]);
        ids
    };
    assert_eq!(sequence(), sequence());
}

#[tokio::test(flavor = "current_thread")]
async fn repeated_runtime_inputs_repeat_distinct_child_session_ids() {
    let sequence = || {
        let runtime = runtime_with_gate(None);
        let lineage = crate::scheduling::session::SessionLineage {
            parent_correlation_id: "parent".into(),
            root_correlation_id: "root".into(),
            agent_depth: 1,
        };
        let a = runtime
            .open_child_session(NonZeroU32::MIN, lineage.clone())
            .unwrap();
        let b = runtime
            .open_child_session(NonZeroU32::MIN, lineage)
            .unwrap();
        let ids = [a.id().to_owned(), b.id().to_owned()];
        assert_ne!(ids[0], ids[1]);
        ids
    };
    assert_eq!(sequence(), sequence());
}

#[test]
fn duration_wait_respects_late_phase_origin() {
    use aiperf_core::clock::SimClock;
    use aiperf_core::clock::drive_sim;

    // s17's pending38th seeded arrival is past run-origin+2s but still
    // before phase-origin+2s. Pacing and policy must share that deadline.
    const PHASE_START: i64 = 141_265_377;
    const TARGET: i64 = 2_015_713_717;
    let clock = Rc::new(SimClock::new());
    let runtime_clock: Rc<dyn Clock> = clock.clone();
    let outcome = drive_sim(clock, move |_handle| async move {
        runtime_clock.clone().sleep(PHASE_START).await;
        let runtime = crate::scheduling::test_util::scheduled_runtime(
            runtime_clock.clone(),
            0,
            Rc::new(NoopDispatcher),
            StopConfig {
                expected_duration_ns: Some(2_000_000_000),
                ..StopConfig::default()
            },
            true,
            crate::timing::cancellation::Phase::Profiling,
        );
        runtime.set_phase_start_ns(PHASE_START);
        let due = runtime.wait_until_or_stop(TARGET).await;
        assert!(
            due,
            "pending38 woke at{}ns for target{TARGET}ns while policy allows={}",
            runtime_clock.now_ns(),
            runtime.can_issue(false)
        );
        assert_eq!(runtime_clock.now_ns(), TARGET);
        assert!(
            !runtime
                .wait_until_or_stop(PHASE_START + 2_000_000_001)
                .await
        );
        assert_eq!(runtime_clock.now_ns(), PHASE_START + 2_000_000_000);
    });
    assert!(!outcome.deadlocked);
}

#[test]
fn no_duration_wait_tracks_targets_across_phase_origins() {
    use aiperf_core::clock::SimClock;
    use aiperf_core::clock::drive_sim;

    // A warmup at run origin and later profiling phases use the same
    // transport origin; without a duration, no hidden cutoff is introduced.
    for phase_start in [0, 141_265_377, 3_000_000_000] {
        let clock = Rc::new(SimClock::new());
        let runtime_clock: Rc<dyn Clock> = clock.clone();
        let outcome = drive_sim(clock, move |_handle| async move {
            runtime_clock.clone().sleep(phase_start).await;
            let runtime = crate::scheduling::test_util::scheduled_runtime(
                runtime_clock.clone(),
                0,
                Rc::new(NoopDispatcher),
                StopConfig::default(),
                true,
                crate::timing::cancellation::Phase::Profiling,
            );
            runtime.set_phase_start_ns(phase_start);
            let target = phase_start + 500_000_000;
            assert!(runtime.wait_until_or_stop(target).await);
            assert_eq!(runtime_clock.now_ns(), target);
            let explicit_deadline = target + 100_000_000;
            assert!(
                !runtime
                    .wait_until_or_stop_before(target + 200_000_000, Some(explicit_deadline))
                    .await
            );
            assert_eq!(runtime_clock.now_ns(), explicit_deadline);
        });
        assert!(!outcome.deadlocked);
    }
}

#[test]
fn agent_reservation_is_root_only_and_uses_existing_wire_and_plan_counts() {
    for (needs_reservation, budget, enforced, expected_root) in [
        (false, Some(6), true, true),
        (true, Some(6), true, false),
        (true, None, true, true),
        (true, Some(6), false, true),
    ] {
        let runtime = crate::scheduling::test_util::scheduled_runtime(
            Rc::new(SimClock::new()),
            0,
            Rc::new(NoopDispatcher),
            StopConfig {
                total_expected_requests: budget,
                ..StopConfig::default()
            },
            enforced,
            crate::timing::cancellation::Phase::Profiling,
        );
        runtime.set_agent_request_reservation(needs_reservation);
        let mut first = turn();
        first.num_turns = 20;
        runtime
            .counter
            .borrow_mut()
            .increment_sent(&first, &runtime.stop);
        assert_eq!(runtime.can_issue(true), expected_root);
        assert!(
            runtime.can_issue(false),
            "owed continuations retain the wire cap"
        );
        assert_eq!(runtime.refusal(true, TurnAccounting::DagChild), None);
    }

    let runtime = crate::scheduling::test_util::scheduled_runtime(
        Rc::new(SimClock::new()),
        0,
        Rc::new(NoopDispatcher),
        StopConfig {
            total_expected_requests: Some(4),
            ..StopConfig::default()
        },
        true,
        crate::timing::cancellation::Phase::Profiling,
    );
    runtime.set_agent_request_reservation(true);
    let mut first = turn();
    first.num_turns = 3;
    runtime
        .counter
        .borrow_mut()
        .increment_sent(&first, &runtime.stop);
    first.turn_index = 1;
    runtime
        .counter
        .borrow_mut()
        .increment_sent(&first, &runtime.stop);
    assert!(
        runtime.can_issue(true),
        "sent 2 + owed 1 < cap 4; no padding"
    );
    runtime
        .counter
        .borrow_mut()
        .increment_sent_dag_child(&runtime.stop);
    assert!(
        !runtime.can_issue(true),
        "child consumes a wire, not an owed root turn"
    );
    runtime
        .counter
        .borrow_mut()
        .retire_session(3, 2, &runtime.stop)
        .unwrap();
    assert!(
        runtime.can_issue(true),
        "retirement releases the unsent root turn"
    );
    runtime
        .counter
        .borrow_mut()
        .increment_sent_dag_child(&runtime.stop);
    assert!(!runtime.can_issue(true));
    assert!(!runtime.can_issue(false));
    assert_eq!(
        runtime.refusal(false, TurnAccounting::DagChild),
        Some(TurnIssueRefusal::StopCondition)
    );
}

struct RefusingGate;

impl IssuanceGate for RefusingGate {
    fn can_issue(&self) -> bool {
        false
    }
}

struct RefusingLifecycleObserver;

impl TurnLifecycleObserver for RefusingLifecycleObserver {
    fn on_issue(&self, _turn: &TurnToSend) -> bool {
        false
    }

    fn on_first_token(&self, _uuid: Uuid) {}

    fn on_terminal(&self, _credit: &IssuedCredit, _outcome: &TurnDispatchOutcome) {}
}

/// A lifecycle observer whose retirement always faults.
struct ErroringRetireObserver;

impl TurnLifecycleObserver for ErroringRetireObserver {
    fn on_issue(&self, _turn: &TurnToSend) -> bool {
        true
    }

    fn on_first_token(&self, _uuid: Uuid) {}

    fn on_terminal(&self, _credit: &IssuedCredit, _outcome: &TurnDispatchOutcome) {}

    fn on_session_retired(
        &self,
        _retirement: &SessionRetirement<'_>,
    ) -> Result<RetireOutcome, RetireError> {
        Err(RetireError::AfterCompletion)
    }
}

/// A retirement fault on the close path is counted once in
/// `session_retire_errors` AND returned to the closer — the counter is the
/// run-level tripwire even when the caller swallows the returned error.
#[tokio::test(flavor = "current_thread")]
async fn session_retire_errors_counts_a_close_path_fault_once() {
    let runtime = runtime_with_gate(None);
    runtime.set_turn_lifecycle_observer(Rc::new(ErroringRetireObserver));
    let guard = runtime.open_session(NonZeroU32::new(2).unwrap()).unwrap();
    let result = guard.close(SessionEnd::Finished).await;
    assert_eq!(result, Err(RetireError::AfterCompletion));
    assert_eq!(runtime.session_retire_errors(), 1);
}

fn turn() -> TurnToSend {
    TurnToSend {
        cache_bust: None,
        is_spawn: false,
        credit_phase: aiperf_core::model::exchange::credit::CreditPhase::Profiling,
        uuid: Uuid::from_u128(0xA1),
        effective_model: None,
        conversation_id: "conversation".to_string(),
        x_correlation_id: "session".to_string(),
        request_correlation_id: "session".to_string(),
        turn_index: 0,
        num_turns: 1,
        input_length: 4,
        input_tokens: Some(4),
        max_output_tokens: 2,
        max_output_tokens_authored: true,
        messages: Vec::new(),
        request_body: None,
        request_headers: aiperf_core::model::exchange::headers::HeaderList::new(),
        request_parameters: aiperf_core::model::exchange::query::QueryParams::new(),
        endpoint_path: None,
        endpoint: aiperf_core::model::exchange::credit::TurnEndpoint::Prepared(
            aiperf_core::model::exchange::credit::PreparedEndpointReference {
                key: EndpointKey::from_index(0),
                endpoint_id: aiperf_core::registry::EndpointId::new("chat").unwrap(),
            },
        ),
        streaming: false,
        audio_duration_seconds: None,
        image_count: None,
        num_choices: None,
        timestamp_ms: None,
        delay_ms: None,
        trace_hash_ids: None,
        raw_token_ids: None,
        data_policy: aiperf_core::model::exchange::credit::TurnDataPolicy::ordinary(),
        response_capture: ResponseCapture::Auto,
        cancel_after_ns: None,
        url_index: None,
        deferred_body: false,
        session: aiperf_core::dispatch::turn::SampledSession {
            conversation_id: "conversation".to_string(),
            x_correlation_id: "session".to_string(),
            backend: Rc::new(crate::multiturn::AuthoredTurnBackend {
                planned_turns: 1,
                is_owner_managed: false,
            }),
        },
        generate: None,
        source_kind: None,
        replay_source: None,
        agent_depth: 0,
        parent_correlation_id: None,
        root_correlation_id: None,
        accounting: TurnAccounting::Session,
        cache_bust_marker: None,
        cache_bust_target: None,
        outside_slice: false,
        slice_lane: None,
        output_token_limit_override: None,
        current_turn_boundary: None,
    }
}

fn runtime_with_gate(gate: Option<Rc<dyn IssuanceGate>>) -> Rc<ScheduledRuntime> {
    crate::scheduling::test_util::scheduled_runtime_with_gate(
        Rc::new(SimClock::new()),
        0,
        Rc::new(NoopDispatcher),
        StopConfig::default(),
        true,
        gate,
        crate::timing::cancellation::Phase::Profiling,
    )
}

/// Assert `stop_reached` fired during `issue`: the `Notified` future is
/// created and enabled before the call, so a `notify_waiters` on the
/// refusal arm cannot be missed; the biased select falls through to
/// `yield_now` only when no notification landed.
async fn assert_stop_notified(
    runtime: &Rc<ScheduledRuntime>,
    issue: impl FnOnce() -> Result<(), TurnIssueRefusal>,
    expected: TurnIssueRefusal,
) {
    let notified = runtime.stop_reached.notified();
    tokio::pin!(notified);
    notified.as_mut().enable();
    let result = issue();
    assert_eq!(result, Err(expected));
    tokio::select! {
        biased;
        _ = &mut notified => {}
        _ = tokio::task::yield_now() => panic!("stop_reached was not notified on refusal"),
    }
}

#[tokio::test(flavor = "current_thread")]
async fn an_installed_gate_refusal_names_issuance_gate() {
    let runtime = runtime_with_gate(Some(Rc::new(RefusingGate)));
    assert!(!runtime.can_issue(true));
    assert_eq!(
        runtime.refusal(true, TurnAccounting::Session),
        Some(TurnIssueRefusal::IssuanceGate)
    );
    assert_stop_notified(
        &runtime,
        || {
            runtime.issue_turn_internal(
                turn(),
                0,
                None,
                Box::new(|_| {}),
                Box::new(|_, _| Box::pin(async {})),
                None,
                None,
                None,
                None,
            )
        },
        TurnIssueRefusal::IssuanceGate,
    )
    .await;
    // The public surface maps the refusal to `false`.
    assert!(!runtime.issue_turn(turn(), 0, None, Box::new(|_, _| Box::pin(async {}))));
}

#[tokio::test(flavor = "current_thread")]
async fn a_stop_condition_refusal_names_stop_condition() {
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let runtime = crate::scheduling::test_util::scheduled_runtime(
        clock,
        0,
        Rc::new(NoopDispatcher),
        StopConfig {
            total_expected_requests: Some(0),
            ..StopConfig::default()
        },
        true,
        crate::timing::cancellation::Phase::Profiling,
    );
    assert!(!runtime.can_issue(false));
    assert_eq!(
        runtime.refusal(false, TurnAccounting::Session),
        Some(TurnIssueRefusal::StopCondition)
    );
    assert_stop_notified(
        &runtime,
        || {
            runtime.issue_turn_internal(
                turn(),
                0,
                None,
                Box::new(|_| {}),
                Box::new(|_, _| Box::pin(async {})),
                None,
                None,
                None,
                None,
            )
        },
        TurnIssueRefusal::StopCondition,
    )
    .await;
    assert!(!runtime.issue_turn(turn(), 0, None, Box::new(|_, _| Box::pin(async {}))));
}

/// The production issue path admits a DAG child while the session cap
/// refuses a new root session: `refusal` routes the child through the
/// child gate, which skips SessionCount (pinned ai-dynamo/aiperf @ 30e1005d6).
#[tokio::test(flavor = "current_thread")]
async fn a_dag_child_turn_bypasses_the_session_cap_at_the_issue_gate() {
    // An admitted turn spawns its dispatch with `spawn_local`, hence the
    // LocalSet; the body never yields, so those tasks are dropped unpolled
    // and `NoopDispatcher` never runs.
    tokio::task::LocalSet::new()
        .run_until(async {
            let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
            let runtime = crate::scheduling::test_util::scheduled_runtime(
                clock,
                0,
                Rc::new(NoopDispatcher),
                StopConfig {
                    expected_num_sessions: Some(1),
                    ..StopConfig::default()
                },
                true,
                crate::timing::cancellation::Phase::Profiling,
            );
            let issue = |turn: TurnToSend| {
                runtime.issue_turn_internal(
                    turn,
                    0,
                    None,
                    Box::new(|_| {}),
                    Box::new(|_, _| Box::pin(async {})),
                    None,
                    None,
                    None,
                    None,
                )
            };

            assert!(issue(turn()).is_ok(), "the first root session is admitted");
            assert_eq!(
                issue(turn()),
                Err(TurnIssueRefusal::StopCondition),
                "SessionCount refuses a second root session"
            );
            let mut child = turn();
            child.uuid = Uuid::from_u128(0xA2);
            child.accounting = TurnAccounting::DagChild;
            assert!(
                issue(child).is_ok(),
                "the child gate skips SessionCount and admits the child"
            );

            // The child ticked the wire counter through
            // `increment_sent_dag_child`: no second session started and the
            // root-only counter is untouched.
            let state = runtime.counter.borrow().run_state(0, false);
            assert_eq!(state.requests_sent, 2);
            assert_eq!(state.root_requests_sent, 1);
            assert_eq!(state.sent_sessions, 1);
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn a_lifecycle_rejection_names_lifecycle_rejected() {
    let runtime = runtime_with_gate(None);
    runtime.set_turn_lifecycle_observer(Rc::new(RefusingLifecycleObserver));
    // The observer alone rejects: admission policy itself still permits.
    assert!(runtime.can_issue(true));
    assert_eq!(runtime.refusal(true, TurnAccounting::Session), None);
    assert_stop_notified(
        &runtime,
        || {
            runtime.issue_turn_internal(
                turn(),
                0,
                None,
                Box::new(|_| {}),
                Box::new(|_, _| Box::pin(async {})),
                None,
                None,
                None,
                None,
            )
        },
        TurnIssueRefusal::LifecycleRejected,
    )
    .await;
    assert!(!runtime.issue_turn(turn(), 0, None, Box::new(|_, _| Box::pin(async {}))));
}

struct RejectFirstLifecycleObserver {
    calls: Cell<usize>,
}

impl TurnLifecycleObserver for RejectFirstLifecycleObserver {
    fn on_issue(&self, _turn: &TurnToSend) -> bool {
        let call = self.calls.get();
        self.calls.set(call + 1);
        call != 0
    }

    fn on_first_token(&self, _uuid: Uuid) {}

    fn on_terminal(&self, _credit: &IssuedCredit, _outcome: &TurnDispatchOutcome) {}
}

struct OrderedCancellationDelays {
    calls: Rc<Cell<usize>>,
}

impl CancellationPolicy for OrderedCancellationDelays {
    fn next_cancel_delay_ns(&mut self, phase: Phase) -> Option<i64> {
        assert_eq!(phase, Phase::Profiling);
        let call = self.calls.get();
        self.calls.set(call + 1);
        Some([11, 22][call])
    }
}

struct CancellationDelayRecorder {
    delays: Rc<RefCell<Vec<Option<i64>>>>,
}

#[async_trait(?Send)]
impl TurnRecordProcessor for CancellationDelayRecorder {
    fn on_issue(&self, credit: &IssuedCredit) {
        self.delays.borrow_mut().push(credit.cancel_after_ns);
    }

    async fn process(&self, _credit: &IssuedCredit, _outcome: &TurnDispatchOutcome) -> Result<()> {
        Ok(())
    }
}

/// Python admits a turn before drawing its cancellation decision. A rejected
/// turn must not shift the delays observed by every subsequently admitted turn.
#[tokio::test(flavor = "current_thread")]
async fn rejected_turn_does_not_consume_cancellation_draw_order() {
    // The admitted turn spawns dispatch, but this body never yields, so the
    // no-op dispatcher remains unpolled while issuance is observed synchronously.
    tokio::task::LocalSet::new()
        .run_until(async {
            let runtime = runtime_with_gate(None);
            let policy_calls = Rc::new(Cell::new(0));
            runtime.configure_ancillary(
                Some(Box::new(OrderedCancellationDelays {
                    calls: policy_calls.clone(),
                })),
                None,
            );
            runtime.set_turn_lifecycle_observer(Rc::new(RejectFirstLifecycleObserver {
                calls: Cell::new(0),
            }));
            let admitted_delays = Rc::new(RefCell::new(Vec::new()));
            runtime.add_record_processor(Rc::new(CancellationDelayRecorder {
                delays: admitted_delays.clone(),
            }));
            let issue = |turn: TurnToSend| {
                runtime.issue_turn_internal(
                    turn,
                    0,
                    None,
                    Box::new(|_| {}),
                    Box::new(|_, _| Box::pin(async {})),
                    None,
                    None,
                    None,
                    None,
                )
            };

            assert_eq!(issue(turn()), Err(TurnIssueRefusal::LifecycleRejected));
            assert!(issue(turn()).is_ok());
            assert_eq!(policy_calls.get(), 1, "only the admitted turn may draw");
            assert_eq!(
                admitted_delays.borrow().as_slice(),
                &[Some(11)],
                "the first admitted turn must receive the first scripted delay"
            );
        })
        .await;
}

struct CountingUrlSelector {
    calls: Rc<Cell<usize>>,
}

impl UrlSelector for CountingUrlSelector {
    fn next_index(&mut self) -> usize {
        let calls = self.calls.get();
        self.calls.set(calls + 1);
        calls
    }

    fn len(&self) -> usize {
        4
    }
}

type IssueMetadata = (Option<i64>, Option<u32>);

struct IssueMetadataRecorder {
    values: Rc<RefCell<Vec<IssueMetadata>>>,
}

#[async_trait(?Send)]
impl TurnRecordProcessor for IssueMetadataRecorder {
    fn on_issue(&self, credit: &IssuedCredit) {
        self.values
            .borrow_mut()
            .push((credit.cancel_after_ns, credit.url_index));
    }

    async fn process(&self, _credit: &IssuedCredit, _outcome: &TurnDispatchOutcome) -> Result<()> {
        Ok(())
    }
}

#[tokio::test(flavor = "current_thread")]
async fn controller_values_survive_issue_without_local_policy_draws() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let runtime = runtime_with_gate(None);
            let cancellation_calls = Rc::new(Cell::new(0));
            let url_calls = Rc::new(Cell::new(0));
            runtime.configure_ancillary(
                Some(Box::new(OrderedCancellationDelays {
                    calls: cancellation_calls.clone(),
                })),
                Some(Box::new(CountingUrlSelector {
                    calls: url_calls.clone(),
                })),
            );
            let values = Rc::new(RefCell::new(Vec::new()));
            runtime.add_record_processor(Rc::new(IssueMetadataRecorder {
                values: values.clone(),
            }));
            let mut turn = turn();
            turn.cancel_after_ns = Some(55);
            turn.url_index = Some(3);
            runtime
                .issue_turn_internal_with_owner(
                    turn,
                    0,
                    None,
                    Box::new(|_| {}),
                    Box::new(|_, _| Box::pin(async {})),
                    None,
                    None,
                    None,
                    None,
                    None,
                )
                .expect("controller values are authoritative");
            assert_eq!(cancellation_calls.get(), 0, "no local cancellation draw");
            assert_eq!(url_calls.get(), 0, "no local URL selector draw");
            assert_eq!(values.borrow().as_slice(), &[(Some(55), Some(3))]);
        })
        .await;
}

/// A credit-dispatch-capable dispatcher recording which path each turn
/// took and the capabilities each routed credit carried.
struct PathRecordingDispatcher {
    credits_routed: Cell<usize>,
    credits_with_cancellation: Cell<usize>,
    credits_with_responses: Cell<usize>,
    cancellable_dispatches: Cell<usize>,
    plain_dispatches: Cell<usize>,
    cancelled: tokio::sync::mpsc::UnboundedSender<Uuid>,
    cancelled_rx: RefCell<Option<tokio::sync::mpsc::UnboundedReceiver<Uuid>>>,
    discarded: RefCell<Vec<Uuid>>,
    returned_outcomes: RefCell<FxHashMap<Uuid, TurnDispatchOutcome>>,
    response_streams: RefCell<FxHashMap<Uuid, CreditResponses>>,
    /// Credits whose next report is a `FirstToken` rather than a return.
    first_tokens: RefCell<Vec<Uuid>>,
    /// Transport-wide `cancel_credits` calls.
    transport_cancels: Cell<usize>,
    /// Reports the reader has taken off the stream.
    reports_read: Cell<usize>,
}

impl Default for PathRecordingDispatcher {
    fn default() -> Self {
        let (cancelled, cancelled_rx) = tokio::sync::mpsc::unbounded_channel();
        Self {
            credits_routed: Cell::default(),
            credits_with_cancellation: Cell::default(),
            credits_with_responses: Cell::default(),
            cancellable_dispatches: Cell::default(),
            plain_dispatches: Cell::default(),
            cancelled,
            cancelled_rx: RefCell::new(Some(cancelled_rx)),
            discarded: RefCell::default(),
            returned_outcomes: RefCell::default(),
            response_streams: RefCell::default(),
            first_tokens: RefCell::default(),
            transport_cancels: Cell::default(),
            reports_read: Cell::default(),
        }
    }
}

#[async_trait(?Send)]
impl TurnDispatcher for PathRecordingDispatcher {
    fn discard_turn(&self, turn_uuid: Uuid) {
        self.discarded.borrow_mut().push(turn_uuid);
    }

    async fn dispatch_turn(
        &self,
        _turn: TurnToSend,
        _observer: &dyn RequestObserver,
        _on_first_token: &dyn Fn(i64),
    ) -> Result<TurnDispatchOutcome> {
        self.plain_dispatches.set(self.plain_dispatches.get() + 1);
        Ok(Self::outcome())
    }

    async fn dispatch_turn_cancellable(
        &self,
        _turn: TurnToSend,
        _observer: &dyn RequestObserver,
        _on_first_token: &dyn Fn(i64),
        _cancellation: CancellationToken,
    ) -> Result<Option<TurnDispatchOutcome>> {
        self.cancellable_dispatches
            .set(self.cancellable_dispatches.get() + 1);
        Ok(Some(Self::outcome()))
    }

    fn credit_transport(&self) -> Option<&dyn TurnCreditTransport> {
        Some(self)
    }
}

#[async_trait(?Send)]
impl TurnCreditTransport for PathRecordingDispatcher {
    fn send_credit(
        &self,
        turn: TurnToSend,
        cancellation: CreditCancellation,
        responses: CreditResponses,
    ) -> Result<()> {
        self.credits_routed.set(self.credits_routed.get() + 1);
        if responses.is_requested() {
            self.credits_with_responses
                .set(self.credits_with_responses.get() + 1);
            self.response_streams
                .borrow_mut()
                .insert(turn.uuid, responses);
        }
        if cancellation.is_cancellable() {
            self.credits_with_cancellation
                .set(self.credits_with_cancellation.get() + 1);
            // Stand in for the owning worker: abandon the credit once its
            // workload cancels it, and return it cancelled.
            let uuid = turn.uuid;
            let cancelled = self.cancelled.clone();
            tokio::task::spawn_local(async move {
                cancellation.cancelled().await;
                let _ = cancelled.send(uuid);
            });
        }
        Ok(())
    }

    async fn next_credit_report(&self) -> Option<TurnCreditReport> {
        // One drain loop per test; the receiver moves into it.
        let mut receiver = self.cancelled_rx.borrow_mut().take()?;
        let uuid = receiver.recv().await;
        *self.cancelled_rx.borrow_mut() = Some(receiver);
        let uuid = uuid?;
        self.reports_read.set(self.reports_read.get() + 1);
        {
            let mut first_tokens = self.first_tokens.borrow_mut();
            if let Some(position) = first_tokens.iter().position(|pending| *pending == uuid) {
                first_tokens.remove(position);
                return Some(TurnCreditReport {
                    uuid,
                    kind: TurnCreditReportKind::FirstToken(7),
                    origin: CreditReportOrigin::Worker,
                });
            }
        }
        let kind = self
            .returned_outcomes
            .borrow_mut()
            .remove(&uuid)
            .map_or(TurnCreditReportKind::Cancelled, |outcome| {
                TurnCreditReportKind::CreditReturn(Box::new(Ok(outcome)))
            });
        Some(TurnCreditReport {
            uuid,
            kind,
            origin: CreditReportOrigin::Worker,
        })
    }

    fn cancel_credits(&self) {
        self.transport_cancels.set(self.transport_cancels.get() + 1);
    }

    fn local_worker_losses(&self) -> u64 {
        0
    }
}

impl PathRecordingDispatcher {
    fn outcome() -> TurnDispatchOutcome {
        TurnDispatchOutcome {
            completion_error:
                aiperf_core::model::exchange::measure::observe::CompletionError::Unknown,
            chat_capture: None,
            start_ns: 0,
            end_ns: 0,
            last_content_ns: None,
            terminal: aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed,
            response_text: String::new(),
            model_response: aiperf_core::model::exchange::measure::ModelResponseMetadata::default(),
            prompt_tokens: None,
            completion_tokens: None,
            http: aiperf_core::model::exchange::measure::RequestTrace::default(),
        }
    }
}

/// Under credit dispatch every turn routes as a credit: a token-carrying
/// turn routes its cancellation with the credit rather than falling back to
/// an in-process future, and the worker's `Cancelled` return settles it with
/// the workload's cancelled terminal.
#[tokio::test(flavor = "current_thread")]
async fn a_token_carrying_turn_routes_its_cancellation_with_the_credit() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let dispatcher = Rc::new(PathRecordingDispatcher::default());
            let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
            let runtime = crate::scheduling::test_util::scheduled_runtime(
                clock,
                0,
                dispatcher.clone(),
                StopConfig::default(),
                true,
                crate::timing::cancellation::Phase::Profiling,
            );
            runtime
                .enable_credit_dispatch()
                .expect("the credit-capable dispatcher enables credit dispatch");
            let returns = CreditReturnDemux::new(dispatcher.clone());
            returns.attach(runtime.clone());

            let (settled_tx, settled_rx) = tokio::sync::oneshot::channel();
            let mut token_turn = turn();
            token_turn.uuid = Uuid::new_v4();
            let token = CancellationToken::new();
            assert!(runtime.issue_turn_with_hooks_and_cancellation(
                token_turn,
                0,
                None,
                Box::new(|_| {}),
                Box::new(move |_, outcome| {
                    Box::pin(async move {
                        let _ = settled_tx.send(outcome.terminal);
                    })
                }),
                Some(token.clone()),
            ));
            // The routing decision is synchronous at issue.
            assert_eq!(dispatcher.credits_routed.get(), 1);
            assert_eq!(dispatcher.credits_with_cancellation.get(), 1);

            // A turn without a workload token still routes its own token,
            // the handle phase-wide cancellation uses for this credit alone.
            assert!(runtime.issue_turn(turn(), 0, None, Box::new(|_, _| Box::pin(async {}))));
            assert_eq!(dispatcher.credits_routed.get(), 2);
            assert_eq!(dispatcher.credits_with_cancellation.get(), 2);
            assert_eq!(dispatcher.credits_with_responses.get(), 0);

            // The workload cancels; the owning worker returns it cancelled.
            token.cancel();
            assert_eq!(
                settled_rx.await.unwrap(),
                aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Canceled
            );
            assert_eq!(dispatcher.cancellable_dispatches.get(), 0);
            assert_eq!(dispatcher.plain_dispatches.get(), 0);
            // A workload's own cancellation is a recorded request.
            assert!(dispatcher.discarded.borrow().is_empty());
            returns.detach(&runtime);
        })
        .await;
}

/// A credit the phase cancels (no workload token: grace expiry or run
/// cancellation) settles its accounting but is discarded at the dispatcher,
/// so no backend retains a record for it.
#[tokio::test(flavor = "current_thread")]
async fn a_phase_cancelled_credit_is_discarded_not_recorded() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let dispatcher = Rc::new(PathRecordingDispatcher::default());
            let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
            let runtime = crate::scheduling::test_util::scheduled_runtime(
                clock,
                0,
                dispatcher.clone(),
                StopConfig::default(),
                true,
                crate::timing::cancellation::Phase::Profiling,
            );
            runtime.enable_credit_dispatch().unwrap();
            let returns = CreditReturnDemux::new(dispatcher.clone());
            returns.attach(runtime.clone());
            let (settled_tx, settled_rx) = tokio::sync::oneshot::channel();
            let mut phase_turn = turn();
            phase_turn.uuid = Uuid::new_v4();
            let uuid = phase_turn.uuid;
            assert!(runtime.issue_turn(
                phase_turn,
                0,
                None,
                Box::new(move |_, outcome| {
                    Box::pin(async move {
                        let _ = settled_tx.send(outcome.terminal);
                    })
                }),
            ));
            // The owning worker returns it cancelled by the phase.
            dispatcher.cancelled.send(uuid).unwrap();
            assert_eq!(
                settled_rx.await.unwrap(),
                aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Canceled
            );
            assert_eq!(*dispatcher.discarded.borrow(), vec![uuid]);
            returns.detach(&runtime);
        })
        .await;
}

/// Native gRPC keeps the raw measured return after Abort. Phase abandonment
/// must still discard it, whereas a workload cancellation remains recorded.
#[tokio::test(flavor = "current_thread")]
async fn measured_cancelled_credit_discards_only_phase_abandonment() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for phase_cancelled in [false, true] {
                let dispatcher = Rc::new(PathRecordingDispatcher::default());
                let runtime = crate::scheduling::test_util::scheduled_runtime(
                    Rc::new(SimClock::new()),
                    0,
                    dispatcher.clone(),
                    StopConfig::default(),
                    true,
                    crate::timing::cancellation::Phase::Profiling,
                );
                runtime.enable_credit_dispatch().unwrap();
                let returns = CreditReturnDemux::new(dispatcher.clone());
                returns.attach(runtime.clone());
                let (settled_tx, settled_rx) = tokio::sync::oneshot::channel();
                let request = turn();
                let uuid = request.uuid;
                assert!(runtime.issue_turn(
                    request,
                    0,
                    None,
                    Box::new(move |_, outcome| {
                        let outcome = outcome.clone();
                        Box::pin(async move {
                            let _ = settled_tx.send(outcome);
                        })
                    }),
                ));
                let mut outcome = PathRecordingDispatcher::outcome();
                outcome.terminal = ReplayTerminalStatus::Canceled;
                outcome.response_text = "partial provider evidence".to_string();
                dispatcher
                    .returned_outcomes
                    .borrow_mut()
                    .insert(uuid, outcome);
                if phase_cancelled {
                    runtime.cancel_outstanding_credits();
                }
                dispatcher.cancelled.send(uuid).unwrap();
                let outcome = settled_rx.await.unwrap();
                assert_eq!(outcome.terminal, ReplayTerminalStatus::Canceled);
                assert_eq!(outcome.response_text, "partial provider evidence");
                assert_eq!(
                    dispatcher.discarded.borrow().contains(&uuid),
                    phase_cancelled
                );
                assert!(runtime.outstanding_credits.borrow().is_empty());
                returns.detach(&runtime);
            }
        })
        .await;
}

struct RefusingResponseObserver {
    refuse_readiness: bool,
}

impl TurnResponseObserver for RefusingResponseObserver {
    fn poll_ready(&self, _context: &mut std::task::Context<'_>) -> std::task::Poll<Result<()>> {
        std::task::Poll::Ready(if self.refuse_readiness {
            Err(anyhow!("observer readiness refused"))
        } else {
            Ok(())
        })
    }

    fn start_send(
        &self,
        _response: aiperf_core::model::exchange::endpoint_models::ParsedResponse,
    ) -> Result<()> {
        Err(anyhow!("observer final frame refused"))
    }
}

#[tokio::test(flavor = "current_thread")]
async fn returned_credit_aborted_while_relay_is_blocked_is_discarded() {
    struct BlockedObserver(Rc<tokio::sync::Notify>);
    impl TurnResponseObserver for BlockedObserver {
        fn poll_ready(&self, _: &mut std::task::Context<'_>) -> std::task::Poll<Result<()>> {
            self.0.notify_one();
            std::task::Poll::Pending
        }
        fn start_send(
            &self,
            _: aiperf_core::model::exchange::endpoint_models::ParsedResponse,
        ) -> Result<()> {
            panic!("blocked observer must not receive a frame")
        }
    }
    tokio::task::LocalSet::new()
        .run_until(async {
            let dispatcher = Rc::new(PathRecordingDispatcher::default());
            let runtime = crate::scheduling::test_util::scheduled_runtime(
                Rc::new(SimClock::new()),
                0,
                dispatcher.clone(),
                StopConfig::default(),
                true,
                crate::timing::cancellation::Phase::Profiling,
            );
            runtime.enable_credit_dispatch().unwrap();
            let returns = CreditReturnDemux::new(dispatcher.clone());
            returns.attach(runtime.clone());
            let entered = Rc::new(tokio::sync::Notify::new());
            let (settled_tx, settled_rx) = tokio::sync::oneshot::channel();
            let request = turn();
            let uuid = request.uuid;
            runtime
                .issue_turn_internal(
                    request,
                    0,
                    None,
                    Box::new(|_| {}),
                    Box::new(move |_, _| {
                        Box::pin(async move {
                            let _ = settled_tx.send(());
                        })
                    }),
                    None,
                    Some(Rc::new(BlockedObserver(entered.clone()))),
                    None,
                    None,
                )
                .unwrap();
            let forwarder = dispatcher
                .response_streams
                .borrow_mut()
                .remove(&uuid)
                .unwrap()
                .into_observer()
                .unwrap();
            std::future::poll_fn(|cx| forwarder.poll_ready(cx))
                .await
                .unwrap();
            forwarder
                .start_send(
                    aiperf_core::model::exchange::endpoint_models::ParsedResponse::default(),
                )
                .unwrap();
            entered.notified().await;
            dispatcher
                .returned_outcomes
                .borrow_mut()
                .insert(uuid, PathRecordingDispatcher::outcome());
            dispatcher.cancelled.send(uuid).unwrap();
            while runtime.owns_credit(uuid) {
                tokio::task::yield_now().await;
            }
            // A ready marker queued after report routing runs after the
            // settlement's first poll, while its relay remains blocked.
            let (polled_tx, polled_rx) = tokio::sync::oneshot::channel();
            runtime.scheduler().execute_async(Box::pin(async move {
                let _ = polled_tx.send(());
            }));
            polled_rx.await.unwrap();
            assert!(!dispatcher.discarded.borrow().contains(&uuid));
            // Relay, settlement and the whole credit's external enrolment.
            assert_eq!(runtime.scheduler().task_count(), 3);
            runtime.scheduler().cancel_all();
            runtime.scheduler().wait_idle().await;
            assert!(
                settled_rx.await.is_err(),
                "completion must not run during relay abort"
            );
            assert_eq!(&*dispatcher.discarded.borrow(), &[uuid]);
            assert_eq!(runtime.scheduler().task_count(), 0);
            assert_eq!(runtime.admission_state().open_owner_sessions, 0);
            assert_eq!(runtime.session_retire_errors(), 0);
            drop(forwarder);
            returns.detach(&runtime);
        })
        .await;
}

/// A worker may queue its final frame and return success before the relay
/// observes refusal. Both observer entry points must fail that completion
/// with the original cause, not a successful or generic channel terminal.
#[tokio::test(flavor = "current_thread")]
async fn credit_relay_final_frame_refusal_fails_the_returned_turn() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for refuse_readiness in [false, true] {
                let dispatcher = Rc::new(PathRecordingDispatcher::default());
                let runtime = crate::scheduling::test_util::scheduled_runtime(
                    Rc::new(SimClock::new()),
                    0,
                    dispatcher.clone(),
                    StopConfig::default(),
                    true,
                    crate::timing::cancellation::Phase::Profiling,
                );
                runtime.enable_credit_dispatch().unwrap();
                let returns = CreditReturnDemux::new(dispatcher.clone());
                returns.attach(runtime.clone());
                let (settled_tx, settled_rx) = tokio::sync::oneshot::channel();
                let request = turn();
                let uuid = request.uuid;
                runtime
                    .issue_turn_internal(
                        request,
                        0,
                        None,
                        Box::new(|_| {}),
                        Box::new(move |_, outcome| {
                            let outcome = outcome.clone();
                            Box::pin(async move {
                                let _ = settled_tx.send(outcome);
                            })
                        }),
                        None,
                        Some(Rc::new(RefusingResponseObserver { refuse_readiness })),
                        None,
                        None,
                    )
                    .unwrap();
                let forwarder = dispatcher
                    .response_streams
                    .borrow_mut()
                    .remove(&uuid)
                    .unwrap()
                    .into_observer()
                    .unwrap();
                std::future::poll_fn(|context| forwarder.poll_ready(context))
                    .await
                    .unwrap();
                forwarder
                    .start_send(
                        aiperf_core::model::exchange::endpoint_models::ParsedResponse::default(),
                    )
                    .unwrap();
                drop(forwarder);
                dispatcher
                    .returned_outcomes
                    .borrow_mut()
                    .insert(uuid, PathRecordingDispatcher::outcome());
                dispatcher.cancelled.send(uuid).unwrap();
                let outcome = settled_rx.await.unwrap();
                assert_eq!(outcome.terminal, ReplayTerminalStatus::Failed);
                assert_eq!(
                    outcome.model_response.error_kind.as_deref(),
                    Some("turn_dispatch_error")
                );
                assert_eq!(
                    outcome.model_response.error_message.as_deref(),
                    Some(if refuse_readiness {
                        "observer readiness refused"
                    } else {
                        "observer final frame refused"
                    })
                );
                assert!(runtime.outstanding_credits.borrow().is_empty());
                returns.detach(&runtime);
            }
        })
        .await;
}

/// Overlapping phases share one dispatcher return stream. The run's single
/// reader routes each report, first token and return alike, to the phase
/// that routed the credit, whichever phase's report arrives first, and
/// keeps routing after one phase detaches.
#[tokio::test(flavor = "current_thread")]
async fn one_reader_routes_interleaved_returns_to_their_owning_phase() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let dispatcher = Rc::new(PathRecordingDispatcher::default());
            let phase = || {
                let runtime = crate::scheduling::test_util::scheduled_runtime(
                    Rc::new(SimClock::new()),
                    0,
                    dispatcher.clone(),
                    StopConfig::default(),
                    true,
                    crate::timing::cancellation::Phase::Profiling,
                );
                runtime.enable_credit_dispatch().unwrap();
                runtime
            };
            let predecessor = phase();
            let successor = phase();
            let returns = CreditReturnDemux::new(dispatcher.clone());
            returns.attach(predecessor.clone());
            returns.attach(successor.clone());
            // Attaching twice is idempotent.
            returns.attach(successor.clone());
            assert_eq!(returns.phases.borrow().len(), 2);

            // Each phase's first-token callback records which credit fired it.
            let first_tokens: Rc<RefCell<Vec<(&'static str, Uuid)>>> = Rc::default();
            let issue = |runtime: &Rc<ScheduledRuntime>, phase: &'static str| {
                let (settled_tx, settled_rx) = tokio::sync::oneshot::channel();
                let mut request = turn();
                request.uuid = Uuid::new_v4();
                let uuid = request.uuid;
                let first_tokens = first_tokens.clone();
                assert!(runtime.issue_turn_with_hooks_and_cancellation(
                    request,
                    0,
                    None,
                    Box::new(move |_| first_tokens.borrow_mut().push((phase, uuid))),
                    Box::new(move |_, outcome| Box::pin(async move {
                        let _ = settled_tx.send(outcome.terminal);
                    })),
                    None,
                ));
                dispatcher
                    .returned_outcomes
                    .borrow_mut()
                    .insert(uuid, PathRecordingDispatcher::outcome());
                (uuid, settled_rx)
            };
            let (early, early_settled) = issue(&predecessor, "predecessor");
            let (late, late_settled) = issue(&successor, "successor");
            // First tokens interleave across phases, then the successor's
            // credit returns before the predecessor's: each report must
            // reach the phase that routed its credit.
            dispatcher.first_tokens.borrow_mut().extend([early, late]);
            dispatcher.cancelled.send(late).unwrap();
            dispatcher.cancelled.send(early).unwrap();
            dispatcher.cancelled.send(late).unwrap();
            dispatcher.cancelled.send(early).unwrap();
            assert_eq!(late_settled.await.unwrap(), ReplayTerminalStatus::Completed);
            assert_eq!(
                early_settled.await.unwrap(),
                ReplayTerminalStatus::Completed
            );
            assert_eq!(
                *first_tokens.borrow(),
                vec![("successor", late), ("predecessor", early)]
            );
            assert!(predecessor.outstanding_credits.borrow().is_empty());
            assert!(successor.outstanding_credits.borrow().is_empty());

            // The predecessor detaches after its drain; the same reader
            // keeps serving the successor.
            returns.detach(&predecessor);
            assert!(returns.reader.borrow().is_some());
            let (next, next_settled) = issue(&successor, "successor");
            dispatcher.cancelled.send(next).unwrap();
            assert_eq!(next_settled.await.unwrap(), ReplayTerminalStatus::Completed);

            // A report for a credit no attached phase routed is read and
            // dropped without disturbing any phase, and the reader goes on.
            let read_before = dispatcher.reports_read.get();
            let stray = Uuid::new_v4();
            dispatcher.cancelled.send(stray).unwrap();
            for _ in 0..16 {
                if dispatcher.reports_read.get() > read_before {
                    break;
                }
                tokio::task::yield_now().await;
            }
            assert_eq!(dispatcher.reports_read.get(), read_before + 1);
            assert!(successor.outstanding_credits.borrow().is_empty());
            let (after_stray, after_stray_settled) = issue(&successor, "successor");
            dispatcher.cancelled.send(after_stray).unwrap();
            assert_eq!(
                after_stray_settled.await.unwrap(),
                ReplayTerminalStatus::Completed
            );

            // The last detach stops the reader.
            returns.detach(&successor);
            assert!(returns.reader.borrow().is_none());
        })
        .await;
}

/// A reader that finished on its own is restarted by the next attach, so
/// a later phase is never left without one.
#[tokio::test(flavor = "current_thread")]
async fn attach_restarts_a_finished_reader() {
    tokio::task::LocalSet::new()
        .run_until(async {
            // No credit transport: the reader's stream ends at once.
            let dispatcher = Rc::new(PendingDispatcher {
                discarded: RefCell::default(),
            });
            let phase = || {
                crate::scheduling::test_util::scheduled_runtime(
                    Rc::new(SimClock::new()),
                    0,
                    dispatcher.clone(),
                    StopConfig::default(),
                    true,
                    crate::timing::cancellation::Phase::Profiling,
                )
            };
            let first = phase();
            let returns = CreditReturnDemux::new(dispatcher.clone());
            returns.attach(first.clone());
            for _ in 0..16 {
                if returns.reader.borrow().as_ref().unwrap().is_finished() {
                    break;
                }
                tokio::task::yield_now().await;
            }
            assert!(returns.reader.borrow().as_ref().unwrap().is_finished());

            let second = phase();
            returns.attach(second.clone());
            assert!(!returns.reader.borrow().as_ref().unwrap().is_finished());
            returns.detach(&first);
            returns.detach(&second);
            assert!(returns.reader.borrow().is_none());
        })
        .await;
}

/// One phase's grace escalation cancels only that phase's credits. The
/// credit transport is shared by every phase of the run, so cancelling it
/// would also abandon an overlapping (seamless) successor's credits and,
/// through a transport's run-wide latch, every credit routed afterwards.
#[tokio::test(flavor = "current_thread")]
async fn phase_credit_cancellation_spares_an_overlapping_phase() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let dispatcher = Rc::new(PathRecordingDispatcher::default());
            let phase = || {
                let runtime = crate::scheduling::test_util::scheduled_runtime(
                    Rc::new(SimClock::new()),
                    0,
                    dispatcher.clone(),
                    StopConfig::default(),
                    true,
                    crate::timing::cancellation::Phase::Profiling,
                );
                runtime.enable_credit_dispatch().unwrap();
                runtime
            };
            let predecessor = phase();
            let successor = phase();
            let returns = CreditReturnDemux::new(dispatcher.clone());
            returns.attach(predecessor.clone());
            returns.attach(successor.clone());
            let issue = |runtime: &Rc<ScheduledRuntime>| {
                let (settled_tx, settled_rx) = tokio::sync::oneshot::channel();
                let mut request = turn();
                request.uuid = Uuid::new_v4();
                let uuid = request.uuid;
                assert!(runtime.issue_turn(
                    request,
                    0,
                    None,
                    Box::new(move |_, outcome| Box::pin(async move {
                        let _ = settled_tx.send(outcome.terminal);
                    })),
                ));
                (uuid, settled_rx)
            };
            let (abandoned, abandoned_settled) = issue(&predecessor);
            let (spared, spared_settled) = issue(&successor);

            predecessor.cancel_outstanding_credits();
            // The predecessor's worker abandons its credit and returns it
            // cancelled; the phase discards it.
            assert_eq!(
                abandoned_settled.await.unwrap(),
                ReplayTerminalStatus::Canceled
            );
            assert_eq!(*dispatcher.discarded.borrow(), vec![abandoned]);
            // A credit the cancelled phase routes later is cancelled at issue.
            let (late, late_settled) = issue(&predecessor);
            assert_eq!(late_settled.await.unwrap(), ReplayTerminalStatus::Canceled);
            assert_eq!(*dispatcher.discarded.borrow(), vec![abandoned, late]);

            // The successor's credit, in flight across the cancellation,
            // was never cancelled, and neither is one it routes afterwards.
            assert_eq!(dispatcher.transport_cancels.get(), 0);
            assert!(
                !successor.outstanding_credits.borrow()[&spared]
                    .routed_cancellation
                    .is_cancelled()
            );
            let (next, next_settled) = issue(&successor);
            for uuid in [spared, next] {
                dispatcher
                    .returned_outcomes
                    .borrow_mut()
                    .insert(uuid, PathRecordingDispatcher::outcome());
                dispatcher.cancelled.send(uuid).unwrap();
            }
            assert_eq!(
                spared_settled.await.unwrap(),
                ReplayTerminalStatus::Completed
            );
            assert_eq!(next_settled.await.unwrap(), ReplayTerminalStatus::Completed);
            assert_eq!(dispatcher.discarded.borrow().len(), 2);
            returns.detach(&predecessor);
            returns.detach(&successor);
        })
        .await;
}

/// Never resolves a dispatch, so only the phase can end the turn.
struct PendingDispatcher {
    discarded: RefCell<Vec<Uuid>>,
}

#[async_trait(?Send)]
impl TurnDispatcher for PendingDispatcher {
    fn discard_turn(&self, turn_uuid: Uuid) {
        self.discarded.borrow_mut().push(turn_uuid);
    }

    async fn dispatch_turn(
        &self,
        _turn: TurnToSend,
        _observer: &dyn RequestObserver,
        _on_first_token: &dyn Fn(i64),
    ) -> Result<TurnDispatchOutcome> {
        std::future::pending().await
    }
}

#[tokio::test(flavor = "current_thread")]
async fn awaited_turn_aborted_before_first_poll_is_discarded() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let dispatcher = Rc::new(PendingDispatcher {
                discarded: RefCell::default(),
            });
            let runtime = crate::scheduling::test_util::scheduled_runtime(
                Rc::new(SimClock::new()),
                0,
                dispatcher.clone(),
                StopConfig::default(),
                true,
                crate::timing::cancellation::Phase::Profiling,
            );
            let request = turn();
            let uuid = request.uuid;
            let (settled_tx, settled_rx) = tokio::sync::oneshot::channel();
            assert!(runtime.issue_turn(
                request,
                0,
                None,
                Box::new(move |_, _| Box::pin(async move {
                    let _ = settled_tx.send(());
                })),
            ));
            assert!(
                dispatcher.discarded.borrow().is_empty(),
                "enqueue must retain the witness"
            );
            // No yield: the dispatch future has never polled.
            runtime.scheduler().cancel_all();
            runtime.scheduler().wait_idle().await;
            assert!(settled_rx.await.is_err());
            assert_eq!(&*dispatcher.discarded.borrow(), &[uuid]);
            assert_eq!(runtime.scheduler().task_count(), 0);
        })
        .await;
}

/// An awaited turn the phase abandons (its task dropped by `cancel_all`)
/// never settles; dropping it reports the discard, the awaited counterpart
/// of a phase-cancelled credit.
#[tokio::test(flavor = "current_thread")]
async fn an_abandoned_awaited_turn_is_discarded_not_recorded() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let dispatcher = Rc::new(PendingDispatcher {
                discarded: RefCell::default(),
            });
            let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
            let runtime = crate::scheduling::test_util::scheduled_runtime(
                clock,
                0,
                dispatcher.clone(),
                StopConfig::default(),
                true,
                crate::timing::cancellation::Phase::Profiling,
            );
            let mut pending_turn = turn();
            pending_turn.uuid = Uuid::new_v4();
            let uuid = pending_turn.uuid;
            let settled = Rc::new(Cell::new(false));
            let settled_flag = settled.clone();
            assert!(runtime.issue_turn(
                pending_turn,
                0,
                None,
                Box::new(move |_, _| {
                    Box::pin(async move {
                        settled_flag.set(true);
                    })
                }),
            ));
            for _ in 0..4 {
                tokio::task::yield_now().await;
            }
            assert!(dispatcher.discarded.borrow().is_empty());
            runtime.scheduler.cancel_all();
            for _ in 0..8 {
                tokio::task::yield_now().await;
            }
            assert_eq!(*dispatcher.discarded.borrow(), vec![uuid]);
            assert!(!settled.get());
        })
        .await;
}

/// A turn its workload cancelled before issuance settles cancelled without
/// reaching a worker, as the awaited path never dispatches it.
#[tokio::test(flavor = "current_thread")]
async fn a_pre_cancelled_turn_settles_without_routing_a_credit() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let dispatcher = Rc::new(PathRecordingDispatcher::default());
            let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
            let runtime = crate::scheduling::test_util::scheduled_runtime(
                clock,
                0,
                dispatcher.clone(),
                StopConfig::default(),
                true,
                crate::timing::cancellation::Phase::Profiling,
            );
            runtime.enable_credit_dispatch().unwrap();
            let token = CancellationToken::new();
            token.cancel();
            let (settled_tx, settled_rx) = tokio::sync::oneshot::channel();
            assert!(runtime.issue_turn_with_hooks_and_cancellation(
                turn(),
                0,
                None,
                Box::new(|_| {}),
                Box::new(move |_, outcome| {
                    Box::pin(async move {
                        let _ = settled_tx.send((outcome.terminal, outcome.completion_error));
                    })
                }),
                Some(token),
            ));
            assert_eq!(
                settled_rx.await.unwrap(),
                (
                    aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Canceled,
                    aiperf_core::model::exchange::measure::observe::CompletionError::Absent
                )
            );
            assert_eq!(dispatcher.credits_routed.get(), 0);
        })
        .await;
}

/// A settled turn runs the workload's completion callback — the credit
/// return that releases admission — before the terminal record processors,
/// and the processors still see the settled credit and outcome.
///
/// The processors borrow the values the runtime kept, so this pins both
/// halves of that contract: the ordering the callback's placement exists
/// to preserve, and the fact that lending the values did not take them
/// away from the processors.
#[tokio::test(flavor = "current_thread")]
async fn record_processors_run_after_the_completion_callback_and_still_see_the_turn() {
    struct OrderingProcessor {
        order: Rc<RefCell<Vec<&'static str>>>,
    }

    #[async_trait(?Send)]
    impl TurnRecordProcessor for OrderingProcessor {
        async fn process(
            &self,
            credit: &IssuedCredit,
            outcome: &TurnDispatchOutcome,
        ) -> Result<()> {
            assert_eq!(credit.conversation_id, "conversation");
            assert_eq!(outcome.terminal, ReplayTerminalStatus::Completed);
            self.order.borrow_mut().push("processor");
            Ok(())
        }
    }

    tokio::task::LocalSet::new()
        .run_until(async {
            let dispatcher = Rc::new(PathRecordingDispatcher::default());
            // Ordering-only test: no elapsed-time assertion needs a
            // wall-clock anchor, so it runs on the injected virtual clock.
            let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
            let runtime = crate::scheduling::test_util::scheduled_runtime(
                clock,
                0,
                dispatcher.clone(),
                StopConfig::default(),
                true,
                crate::timing::cancellation::Phase::Profiling,
            );
            let order = Rc::new(RefCell::new(Vec::new()));
            runtime.add_record_processor(Rc::new(OrderingProcessor {
                order: order.clone(),
            }));
            let completion_order = order.clone();
            assert!(runtime.issue_turn(
                turn(),
                0,
                None,
                Box::new(move |_credit, _outcome| {
                    Box::pin(async move {
                        completion_order.borrow_mut().push("completion");
                    })
                }),
            ));
            runtime.scheduler().wait_idle().await;
            runtime.finalize_terminal_processing().await;
            assert_eq!(*order.borrow(), vec!["completion", "processor"]);
        })
        .await;
}

/// `report_transport_start` forwards the captured HTTP start to the workload's
/// installed callback exactly once.
#[test]
fn report_transport_start_forwards_to_the_installed_observer() {
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let runtime = crate::scheduling::test_util::scheduled_runtime(
        clock,
        0,
        Rc::new(NoopDispatcher),
        StopConfig::default(),
        false,
        Phase::Profiling,
    );
    let seen = Rc::new(RefCell::new(Vec::new()));
    let seen_for = seen.clone();
    runtime.set_transport_start_observer(Rc::new(move |uuid, start_ns| {
        seen_for.borrow_mut().push((uuid, start_ns));
    }));
    let uuid = Uuid::new_v4();
    runtime.report_transport_start(uuid, 42);
    assert_eq!(*seen.borrow(), vec![(uuid, 42)]);
}

/// Minimal observer for the settled-response cancellation boundary. Only the
/// settlement witness matters here; terminal delivery belongs to the dispatch
/// producer. `queries` makes the settled-branch observation explicit, so a
/// mutation that skips the branch cannot pass.
struct SettledResponseObserver {
    settled: Rc<Cell<bool>>,
    queries: Rc<Cell<usize>>,
}

impl RequestObserver for SettledResponseObserver {
    fn on_arrival(
        &self,
        _uuid: Uuid,
        _arrival_ns: i64,
        _input_length: usize,
        _requested_output_length: usize,
    ) {
    }

    fn on_admit(&self, _uuid: Uuid, _admit_ns: i64, _reused_input_tokens: usize) {}

    fn on_token(&self, _uuid: Uuid, _at_ns: i64) {}

    fn on_terminal(&self, _uuid: Uuid, _status: ReplayTerminalStatus) {}

    fn is_response_settled(&self, _uuid: Uuid) -> bool {
        self.queries.set(self.queries.get() + 1);
        self.settled.get()
    }
}

/// Boundary, positive arm: once response accounting has settled, a
/// cancellation must retain the genuine dispatch terminal instead of replacing
/// it with `Canceled`. Exercises the actual producer helper
/// [`retain_settled_dispatch`], not a test-only surrogate.
///
/// Mutation sensitivity: the token is cancelled before the join and the join
/// is biased to poll the retention future first, so the dispatch branch cannot
/// win by poll rotation. An unconditional `Ok(None)` in the settled branch
/// fails the result assertion, and skipping the branch fails the query-count
/// assertion.
#[tokio::test(flavor = "current_thread")]
async fn settled_response_is_retained_when_cancellation_fires() {
    let uuid = Uuid::from_u128(0x5e77_1ed0);
    let queries = Rc::new(Cell::new(0));
    let observer = SettledResponseObserver {
        settled: Rc::new(Cell::new(true)),
        queries: queries.clone(),
    };
    let cancellation = CancellationToken::new();
    // Cancel before the join: the dispatch is still pending, so the retention
    // select must consult is_response_settled and take the settled branch.
    cancellation.cancel();
    let (release, released) = tokio::sync::oneshot::channel::<()>();
    let canceller = async move {
        release.send(()).expect("dispatch still retained");
    };
    let retained = retain_settled_dispatch(
        async move {
            released.await.expect("release");
            Ok(ReplayTerminalStatus::Completed)
        },
        uuid,
        &observer,
        cancellation,
    );
    let (result, ()) = tokio::join!(biased; retained, canceller);
    assert_eq!(
        result.expect("retention must not fail"),
        Some(ReplayTerminalStatus::Completed),
        "a settled response must survive an abort"
    );
    assert_eq!(
        queries.get(),
        1,
        "the settled branch must query is_response_settled exactly once"
    );
}

/// Boundary, negative arm: before response accounting settles, the same
/// cancellation abandons the dispatch instead of claiming a completed record.
#[tokio::test(flavor = "current_thread")]
async fn unsettled_response_is_abandoned_on_cancellation() {
    let uuid = Uuid::from_u128(0x5e77_1ed1);
    let queries = Rc::new(Cell::new(0));
    let observer = SettledResponseObserver {
        settled: Rc::new(Cell::new(false)),
        queries: queries.clone(),
    };
    let cancellation = CancellationToken::new();
    cancellation.cancel();
    let (_release, released) = tokio::sync::oneshot::channel::<()>();
    let retained = retain_settled_dispatch(
        async move {
            released.await.expect("never released");
            Ok(ReplayTerminalStatus::Completed)
        },
        uuid,
        &observer,
        cancellation,
    );
    let result = retained.await;
    assert_eq!(
        result.expect("abandonment must not fail"),
        None,
        "an unsettled dispatch must not claim completion"
    );
    assert_eq!(
        queries.get(),
        1,
        "the unsettled branch must query is_response_settled exactly once"
    );
}

fn private_ledger_fixture() -> (
    Rc<crate::scheduling::test_util::RecordingLedgerSink>,
    Rc<dyn crate::scheduling::ledger_facts::LedgerSink>,
) {
    let ledger = Rc::new(crate::scheduling::test_util::RecordingLedgerSink::default());
    let producer: Rc<dyn crate::scheduling::ledger_facts::LedgerSink> = ledger.clone();
    (ledger, producer)
}

fn close_ledger(
    ledger: &crate::scheduling::test_util::RecordingLedgerSink,
) -> Vec<serde_json::Value> {
    ledger.rows()
}

/// Every returned credit leaves one accepted row and exactly one
/// disposition row with its actual origin, written before the discard
/// releases capture state. A late duplicate report adds nothing.
#[tokio::test(flavor = "current_thread")]
async fn private_ledger_joins_accepted_credit_scope_and_actual_return_policy() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for origin in [
                CreditReportOrigin::Worker,
                CreditReportOrigin::SyntheticRecovery,
            ] {
                for terminal in [
                    ReplayTerminalStatus::Completed,
                    ReplayTerminalStatus::Canceled,
                ] {
                    let (ledger, producer) = private_ledger_fixture();
                    let dispatcher = Rc::new(PathRecordingDispatcher::default());
                    let runtime = crate::scheduling::test_util::scheduled_runtime(
                        Rc::new(SimClock::new()),
                        10,
                        dispatcher.clone(),
                        StopConfig::default(),
                        true,
                        crate::timing::cancellation::Phase::Profiling,
                    );
                    runtime.enable_credit_dispatch().unwrap();
                    runtime
                        .attach_capture_ledger(7, "profiling", "profiling", producer.clone())
                        .unwrap();
                    let request = turn();
                    let uuid = request.uuid;
                    assert!(runtime.issue_turn(
                        request,
                        0,
                        None,
                        Box::new(|_, _| Box::pin(async {}))
                    ));
                    // Attachment is once and before issuance only.
                    assert!(
                        runtime
                            .attach_capture_ledger(8, "late", "profiling", producer.clone())
                            .is_err()
                    );
                    drop(producer);
                    runtime.record_cancellation_intent(CancellationScope::Phase);
                    runtime.cancel_outstanding_credits();
                    let mut outcome = PathRecordingDispatcher::outcome();
                    outcome.terminal = terminal;
                    runtime.handle_credit_report(TurnCreditReport {
                        uuid,
                        kind: TurnCreditReportKind::CreditReturn(Box::new(Ok(outcome))),
                        origin,
                    });
                    runtime.handle_credit_report(TurnCreditReport {
                        uuid,
                        kind: TurnCreditReportKind::Cancelled,
                        origin: CreditReportOrigin::Worker,
                    });
                    runtime.scheduler().wait_idle().await;
                    let is_discarded = terminal == ReplayTerminalStatus::Canceled;
                    assert_eq!(dispatcher.discarded.borrow().contains(&uuid), is_discarded);
                    assert_eq!(runtime.counter.borrow().requests_sent(), 1);
                    runtime.release_capture_ledger();
                    let rows = close_ledger(&ledger);
                    let kinds: Vec<_> = rows.iter().map(|row| row["kind"].clone()).collect();
                    assert_eq!(
                        kinds,
                        [
                            "header",
                            "phase_attached",
                            "accepted",
                            "cancellation_intent",
                            "disposition",
                            "footer"
                        ]
                    );
                    assert_eq!(rows[1]["phase_index"], 7);
                    assert_eq!(rows[2]["uuid"], uuid.to_string());
                    assert_eq!(rows[2]["phase_index"], 7);
                    assert_eq!(rows[2]["issuer_origin_clock_ns"], 10);
                    assert_eq!(rows[3]["scope"], "phase");
                    assert_eq!(rows[4]["uuid"], rows[2]["uuid"]);
                    assert_eq!(rows[4]["terminal"], serde_json::to_value(terminal).unwrap());
                    assert_eq!(
                        rows[4]["disposition"],
                        if is_discarded {
                            "discarded"
                        } else {
                            "recorded"
                        }
                    );
                    assert_eq!(
                        rows[4]["origin"],
                        match origin {
                            CreditReportOrigin::Worker => "returned_credit",
                            CreditReportOrigin::SyntheticRecovery => "synthetic_recovery",
                        }
                    );
                    assert_eq!(rows[5]["delivery"]["accepted"], 1);
                    assert_eq!(rows[5]["delivery"]["dispositions"], 1);
                }
            }
        })
        .await;
}

/// An awaited turn aborted before its first poll keeps custody: the
/// disposition is discarded with no fabricated terminal.
#[tokio::test(flavor = "current_thread")]
async fn private_ledger_retains_awaited_discard_before_first_poll_without_terminal() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let (ledger, producer) = private_ledger_fixture();
            let dispatcher = Rc::new(PathRecordingDispatcher::default());
            let runtime = crate::scheduling::test_util::scheduled_runtime(
                Rc::new(SimClock::new()),
                0,
                dispatcher.clone(),
                StopConfig::default(),
                true,
                crate::timing::cancellation::Phase::Profiling,
            );
            runtime
                .attach_capture_ledger(3, "warmup", "warmup", producer)
                .unwrap();
            let request = turn();
            let uuid = request.uuid;
            assert!(runtime.issue_turn(request, 0, None, Box::new(|_, _| Box::pin(async {}))));
            runtime.record_cancellation_intent(CancellationScope::Run);
            runtime.scheduler.cancel_all();
            runtime.scheduler().wait_idle().await;
            assert_eq!(*dispatcher.discarded.borrow(), vec![uuid]);
            assert_eq!(dispatcher.plain_dispatches.get(), 0);
            runtime.release_capture_ledger();
            let rows = close_ledger(&ledger);
            assert_eq!(rows[1]["phase_kind"], "warmup");
            assert_eq!(rows[2]["uuid"], uuid.to_string());
            assert_eq!(rows[3]["scope"], "run");
            assert_eq!(rows[4]["uuid"], rows[2]["uuid"]);
            assert_eq!(rows[4]["origin"], "dropped_awaited_dispatch");
            assert_eq!(rows[4]["disposition"], "discarded");
            assert!(rows[4]["terminal"].is_null());
        })
        .await;
}

/// An ordinary awaited dispatch is recorded with its genuine terminal, and
/// a runtime without an attached ledger constructs no fact at all.
#[tokio::test(flavor = "current_thread")]
async fn private_ledger_records_awaited_completion_and_ignores_unattached_runtimes() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let (ledger, producer) = private_ledger_fixture();
            let make_runtime = |dispatcher: Rc<PathRecordingDispatcher>| {
                crate::scheduling::test_util::scheduled_runtime(
                    Rc::new(SimClock::new()),
                    0,
                    dispatcher,
                    StopConfig::default(),
                    true,
                    crate::timing::cancellation::Phase::Profiling,
                )
            };
            let unattached = make_runtime(Rc::new(PathRecordingDispatcher::default()));
            let attached = make_runtime(Rc::new(PathRecordingDispatcher::default()));
            attached
                .attach_capture_ledger(0, "profiling", "profiling", producer)
                .unwrap();
            assert!(unattached.issue_turn(turn(), 0, None, Box::new(|_, _| Box::pin(async {}))));
            unattached.record_cancellation_intent(CancellationScope::Run);
            let request = turn();
            let uuid = request.uuid;
            assert!(attached.issue_turn(request, 0, None, Box::new(|_, _| Box::pin(async {}))));
            unattached.scheduler().wait_idle().await;
            attached.scheduler().wait_idle().await;
            attached.release_capture_ledger();
            let rows = close_ledger(&ledger);
            assert_eq!(rows.len(), 5, "{rows:?}");
            assert_eq!(rows[2]["uuid"], uuid.to_string());
            assert_eq!(rows[3]["kind"], "disposition");
            assert_eq!(rows[3]["origin"], "awaited_dispatch");
            assert_eq!(rows[3]["disposition"], "recorded");
            assert_eq!(rows[3]["terminal"], "completed");
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn duplicate_owner_coordinate_refuses_before_guard_or_observer() {
    let runtime = runtime_with_gate(None);
    let scope = runtime.identity_scope.borrow().clone();
    let coordinate = scope.coordinate("agent-root", 0, 0, 0, 0);
    let id = aiperf_core::dispatch::identity::derive_uuid(
        aiperf_core::dispatch::identity::IdentityKind::Session,
        coordinate,
    );
    scope
        .mint
        .borrow_mut()
        .admit_existing(
            id,
            aiperf_core::dispatch::identity::IdentityKind::Session,
            coordinate,
        )
        .unwrap();
    match runtime.open_session(NonZeroU32::MIN) {
        Ok(_) => panic!("duplicate coordinate must not create a guard"),
        Err(crate::scheduling::session::SessionIdentityError::Duplicate(error)) => {
            assert_eq!(error.id, id);
            assert!(error.coordinate.contains(&format!("{coordinate:?}")));
        }
        Err(error) => panic!("wrong refusal: {error}"),
    }
    assert_eq!(runtime.next_owner_identity.get(), 0);
    assert_eq!(runtime.session_retire_errors(), 0);
}

#[tokio::test(flavor = "current_thread")]
async fn child_identity_sequences_are_parent_local_not_interleaving_local() {
    let run = |order: &[&str]| {
        let runtime = runtime_with_gate(None);
        let mut result = std::collections::BTreeMap::<String, Vec<String>>::new();
        for &parent in order {
            let guard = runtime
                .open_child_session(
                    NonZeroU32::MIN,
                    crate::scheduling::session::SessionLineage {
                        parent_correlation_id: parent.into(),
                        root_correlation_id: "root".into(),
                        agent_depth: 1,
                    },
                )
                .unwrap();
            result
                .entry(parent.into())
                .or_default()
                .push(guard.id().to_owned());
        }
        result
    };
    assert_eq!(run(&["a", "b", "a", "b"]), run(&["b", "a", "b", "a"]));
}

/// Counts `on_issuance_finished` notifications.
#[derive(Default)]
struct IssuanceFinishObserver {
    finished: Cell<u32>,
}

impl TurnLifecycleObserver for IssuanceFinishObserver {
    fn on_issue(&self, _turn: &TurnToSend) -> bool {
        true
    }

    fn on_first_token(&self, _uuid: Uuid) {}

    fn on_terminal(&self, _credit: &IssuedCredit, _outcome: &TurnDispatchOutcome) {}

    fn on_issuance_finished(&self) {
        self.finished.set(self.finished.get() + 1);
    }
}

#[test]
fn finish_issuance_refuses_every_accounting_class_and_notifies_once() {
    // An unenforced runtime still honors the workload's own end of issuance.
    let runtime = crate::scheduling::test_util::scheduled_runtime(
        Rc::new(SimClock::new()),
        0,
        Rc::new(NoopDispatcher),
        StopConfig::default(),
        false,
        crate::timing::cancellation::Phase::Profiling,
    );
    let observer = Rc::new(IssuanceFinishObserver::default());
    runtime.set_turn_lifecycle_observer(observer.clone());
    assert!(runtime.can_issue(true) && runtime.can_send_child_turn());
    assert!(!runtime.is_issuance_finished());

    runtime.finish_issuance();
    runtime.finish_issuance();

    assert!(runtime.is_issuance_finished());
    assert_eq!(observer.finished.get(), 1);
    assert!(!runtime.can_send_child_turn());
    for (new_session, accounting) in [
        (true, TurnAccounting::Session),
        (false, TurnAccounting::Session),
        (false, TurnAccounting::OwnedRoot),
        (false, TurnAccounting::DagChild),
    ] {
        assert_eq!(
            runtime.refusal(new_session, accounting),
            Some(TurnIssueRefusal::StopCondition)
        );
    }
}

/// A credit transport whose sends can be refused and whose report stream ends
/// on demand, standing in for a worker pool that has gone away.
#[derive(Default)]
struct StrandingDispatcher {
    refuses_sends: Cell<bool>,
    credits_routed: Cell<usize>,
    reports_ended: Notify,
    discarded: RefCell<Vec<Uuid>>,
}

#[async_trait(?Send)]
impl TurnDispatcher for StrandingDispatcher {
    fn discard_turn(&self, turn_uuid: Uuid) {
        self.discarded.borrow_mut().push(turn_uuid);
    }

    async fn dispatch_turn(
        &self,
        _turn: TurnToSend,
        _observer: &dyn RequestObserver,
        _on_first_token: &dyn Fn(i64),
    ) -> Result<TurnDispatchOutcome> {
        panic!("credit placement never awaits a dispatch")
    }

    fn credit_transport(&self) -> Option<&dyn TurnCreditTransport> {
        Some(self)
    }
}

#[async_trait(?Send)]
impl TurnCreditTransport for StrandingDispatcher {
    fn send_credit(
        &self,
        _turn: TurnToSend,
        _cancellation: CreditCancellation,
        _responses: CreditResponses,
    ) -> Result<()> {
        if self.refuses_sends.get() {
            return Err(anyhow!("selected execution worker has stopped"));
        }
        self.credits_routed.set(self.credits_routed.get() + 1);
        Ok(())
    }

    async fn next_credit_report(&self) -> Option<TurnCreditReport> {
        // Hold every routed credit, then end the stream without reporting it.
        self.reports_ended.notified().await;
        None
    }

    fn cancel_credits(&self) {}

    fn local_worker_losses(&self) -> u64 {
        0
    }
}

/// Yield until the scheduler's drain accounting is empty, bounded so a
/// stranded enrolment fails the assertion instead of hanging the test.
async fn drains_within_bound(runtime: &ScheduledRuntime) -> bool {
    for _ in 0..64 {
        if runtime.scheduler().task_count() == 0 {
            return true;
        }
        tokio::task::yield_now().await;
    }
    runtime.scheduler().task_count() == 0
}

fn credit_runtime(dispatcher: Rc<StrandingDispatcher>) -> Rc<ScheduledRuntime> {
    let runtime = crate::scheduling::test_util::scheduled_runtime(
        Rc::new(SimClock::new()),
        0,
        dispatcher,
        StopConfig::default(),
        true,
        crate::timing::cancellation::Phase::Profiling,
    );
    runtime.enable_credit_dispatch().unwrap();
    runtime
}

fn dispositions(rows: &[serde_json::Value]) -> Vec<&serde_json::Value> {
    rows.iter()
        .filter(|row| row["kind"] == "disposition")
        .collect()
}

/// The report stream ending while a routed credit is outstanding settles that
/// credit locally, releases its drain enrolment so `wait_idle` can resolve,
/// and fails the phase. A credit routed afterwards is refused, not stranded.
#[tokio::test(flavor = "current_thread")]
async fn credit_report_eof_settles_outstanding_credits_and_fails_the_phase() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let (ledger, producer) = private_ledger_fixture();
            let dispatcher = Rc::new(StrandingDispatcher::default());
            let runtime = credit_runtime(dispatcher.clone());
            runtime
                .attach_capture_ledger(0, "profiling", "profiling", producer)
                .unwrap();
            let returns = CreditReturnDemux::new(dispatcher.clone());
            returns.attach(runtime.clone());

            let (settled_tx, settled_rx) = tokio::sync::oneshot::channel();
            let request = turn();
            let uuid = request.uuid;
            assert!(runtime.issue_turn(
                request,
                0,
                None,
                Box::new(move |_, outcome| Box::pin(async move {
                    let _ = settled_tx.send(outcome.terminal);
                })),
            ));
            assert_eq!(dispatcher.credits_routed.get(), 1);
            assert!(runtime.owns_credit(uuid));
            // Let the reader park on the stream, then end it.
            tokio::task::yield_now().await;
            dispatcher.reports_ended.notify_one();

            assert!(
                drains_within_bound(&runtime).await,
                "the stranded credit's enrolment must be released"
            );
            assert!(!runtime.owns_credit(uuid));
            assert_eq!(settled_rx.await.unwrap(), ReplayTerminalStatus::Canceled);
            assert_eq!(*dispatcher.discarded.borrow(), vec![uuid]);
            let fatal = runtime.take_fatal_error().expect("EOF must fail the phase");
            assert!(
                fatal.to_string().contains("1 outstanding credit"),
                "{fatal:#}"
            );

            // The stream is gone: a later credit is refused before routing and
            // settles at once instead of waiting for a report that cannot come.
            let late = turn();
            let late_uuid = late.uuid;
            assert!(runtime.issue_turn(late, 0, None, Box::new(|_, _| Box::pin(async {}))));
            assert_eq!(dispatcher.credits_routed.get(), 1);
            assert!(drains_within_bound(&runtime).await);
            assert!(runtime.has_fatal_error());

            runtime.release_capture_ledger();
            let rows = close_ledger(&ledger);
            let intents: Vec<_> = rows
                .iter()
                .filter(|row| row["kind"] == "cancellation_intent")
                .collect();
            assert_eq!(intents.len(), 1, "{rows:?}");
            assert_eq!(intents[0]["scope"], "execution_delivery_failure");
            let dispositions = dispositions(&rows);
            assert_eq!(dispositions.len(), 2, "{rows:?}");
            assert_eq!(dispositions[0]["uuid"], uuid.to_string());
            assert_eq!(dispositions[0]["origin"], "execution_delivery_failure");
            assert_eq!(dispositions[0]["disposition"], "discarded");
            assert_eq!(dispositions[1]["uuid"], late_uuid.to_string());
            assert_eq!(dispositions[1]["origin"], "route_failure");
            returns.detach(&runtime);
        })
        .await;
}

/// A credit the transport refuses synchronously leaves the outstanding map at
/// once, and its settlement task carries an abort witness: `cancel_all`
/// winning the first poll still releases the drain enrolment and records the
/// accepted UUID's single disposition.
#[tokio::test(flavor = "current_thread")]
async fn route_failure_settles_exactly_once_even_when_aborted_before_first_poll() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for is_aborted in [false, true] {
                let (ledger, producer) = private_ledger_fixture();
                let dispatcher = Rc::new(StrandingDispatcher::default());
                dispatcher.refuses_sends.set(true);
                let runtime = credit_runtime(dispatcher.clone());
                runtime
                    .attach_capture_ledger(0, "profiling", "profiling", producer)
                    .unwrap();
                let (settled_tx, settled_rx) = tokio::sync::oneshot::channel();
                let request = turn();
                let uuid = request.uuid;
                assert!(runtime.issue_turn(
                    request,
                    0,
                    None,
                    Box::new(move |_, outcome| Box::pin(async move {
                        let _ = settled_tx.send(outcome.terminal);
                    })),
                ));
                // No worker took it, so no report could ever remove it.
                assert!(!runtime.owns_credit(uuid));
                if is_aborted {
                    // No yield: the settlement task has never polled.
                    runtime.scheduler().cancel_all();
                }
                assert!(
                    drains_within_bound(&runtime).await,
                    "aborted={is_aborted}: the refused credit's enrolment must be released"
                );
                runtime.release_capture_ledger();
                let rows = close_ledger(&ledger);
                let dispositions = dispositions(&rows);
                assert_eq!(dispositions.len(), 1, "aborted={is_aborted}: {rows:?}");
                assert_eq!(dispositions[0]["uuid"], uuid.to_string());
                if is_aborted {
                    assert!(settled_rx.await.is_err());
                    assert_eq!(dispositions[0]["origin"], "dropped_credit_settlement");
                    assert_eq!(dispositions[0]["disposition"], "discarded");
                    assert!(dispositions[0]["terminal"].is_null());
                    assert_eq!(*dispatcher.discarded.borrow(), vec![uuid]);
                } else {
                    assert_eq!(settled_rx.await.unwrap(), ReplayTerminalStatus::Failed);
                    assert_eq!(dispositions[0]["origin"], "route_failure");
                    assert_eq!(dispositions[0]["disposition"], "recorded");
                    assert!(dispatcher.discarded.borrow().is_empty());
                }
            }
        })
        .await;
}

/// An already-cancelled issuance has emitted `accepted` before placement; its
/// settlement task carries an abort witness, so `cancel_all` winning the first
/// poll still gives that UUID exactly one disposition.
#[tokio::test(flavor = "current_thread")]
async fn pre_cancelled_credit_settles_exactly_once_even_when_aborted_before_first_poll() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for is_aborted in [false, true] {
                let (ledger, producer) = private_ledger_fixture();
                let dispatcher = Rc::new(StrandingDispatcher::default());
                let runtime = credit_runtime(dispatcher.clone());
                runtime
                    .attach_capture_ledger(0, "profiling", "profiling", producer)
                    .unwrap();
                let token = CancellationToken::new();
                token.cancel();
                let request = turn();
                let uuid = request.uuid;
                assert!(runtime.issue_turn_with_hooks_and_cancellation(
                    request,
                    0,
                    None,
                    Box::new(|_| {}),
                    Box::new(|_, _| Box::pin(async {})),
                    Some(token),
                ));
                assert_eq!(dispatcher.credits_routed.get(), 0);
                if is_aborted {
                    runtime.scheduler().cancel_all();
                }
                assert!(drains_within_bound(&runtime).await);
                runtime.release_capture_ledger();
                let rows = close_ledger(&ledger);
                assert_eq!(
                    rows.iter().filter(|row| row["kind"] == "accepted").count(),
                    1
                );
                let dispositions = dispositions(&rows);
                assert_eq!(dispositions.len(), 1, "aborted={is_aborted}: {rows:?}");
                assert_eq!(dispositions[0]["uuid"], uuid.to_string());
                if is_aborted {
                    assert_eq!(dispositions[0]["origin"], "dropped_credit_settlement");
                    assert_eq!(dispositions[0]["disposition"], "discarded");
                    assert_eq!(*dispatcher.discarded.borrow(), vec![uuid]);
                } else {
                    assert_eq!(dispositions[0]["origin"], "pre_cancelled_placement");
                    assert_eq!(dispositions[0]["disposition"], "recorded");
                    assert!(dispatcher.discarded.borrow().is_empty());
                }
            }
        })
        .await;
}

/// The locally settled credit paths whose settlement can be aborted.
#[derive(Clone, Copy, Debug)]
enum LocalSettlement {
    RouteFailure,
    PreCancelled,
    ReportEof,
}

/// `cancel_all` landing while a recorded turn's completion callback is suspended
/// precedes the recording decision and record-processing handoff. Its witness
/// must emit one dropped, discarded disposition rather than claiming a record
/// it discarded; an already-discarded EOF settlement keeps its original origin.
#[tokio::test(flavor = "current_thread")]
async fn an_abort_mid_settlement_keeps_exactly_one_disposition() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for path in [
                LocalSettlement::RouteFailure,
                LocalSettlement::PreCancelled,
                LocalSettlement::ReportEof,
            ] {
                let (ledger, producer) = private_ledger_fixture();
                let dispatcher = Rc::new(StrandingDispatcher::default());
                dispatcher
                    .refuses_sends
                    .set(matches!(path, LocalSettlement::RouteFailure));
                let runtime = credit_runtime(dispatcher.clone());
                runtime
                    .attach_capture_ledger(0, "profiling", "profiling", producer)
                    .unwrap();
                let returns = CreditReturnDemux::new(dispatcher.clone());
                returns.attach(runtime.clone());
                let is_completing = Rc::new(Cell::new(false));
                let on_complete: CompletionHandler = {
                    let is_completing = is_completing.clone();
                    Box::new(move |_, _| {
                        Box::pin(async move {
                            is_completing.set(true);
                            std::future::pending::<()>().await;
                        })
                    })
                };
                let token = matches!(path, LocalSettlement::PreCancelled).then(|| {
                    let token = CancellationToken::new();
                    token.cancel();
                    token
                });
                let request = turn();
                let uuid = request.uuid;
                assert!(runtime.issue_turn_with_hooks_and_cancellation(
                    request,
                    0,
                    None,
                    Box::new(|_| {}),
                    on_complete,
                    token,
                ));
                if matches!(path, LocalSettlement::ReportEof) {
                    tokio::task::yield_now().await;
                    dispatcher.reports_ended.notify_one();
                }
                for _ in 0..64 {
                    if is_completing.get() {
                        break;
                    }
                    tokio::task::yield_now().await;
                }
                assert!(
                    is_completing.get(),
                    "{path:?}: settlement reached the callback"
                );
                runtime.scheduler().cancel_all();
                assert!(drains_within_bound(&runtime).await, "{path:?}");
                runtime.release_capture_ledger();
                let rows = close_ledger(&ledger);
                let dispositions = dispositions(&rows);
                assert_eq!(dispositions.len(), 1, "{path:?}: {rows:?}");
                assert_eq!(dispositions[0]["uuid"], uuid.to_string());
                assert_eq!(
                    dispositions[0]["origin"],
                    match path {
                        LocalSettlement::RouteFailure | LocalSettlement::PreCancelled =>
                            "dropped_credit_settlement",
                        LocalSettlement::ReportEof => "execution_delivery_failure",
                    },
                    "{path:?}: the ledger must retain the final settlement origin"
                );
                assert_eq!(
                    dispositions[0]["disposition"], "discarded",
                    "{path:?}: the ledger must match capture"
                );
                assert!(
                    dispositions[0]["terminal"].is_string(),
                    "{path:?}: the known terminal survives a mid-callback abort"
                );
                assert_eq!(
                    *dispatcher.discarded.borrow(),
                    vec![uuid],
                    "{path:?}: discarded exactly once"
                );
                returns.detach(&runtime);
            }
        })
        .await;
}

/// Once settlement emits `recorded`, its processor belongs to the detached
/// terminal-processing drain rather than the cancellable scheduling task.
#[tokio::test(flavor = "current_thread")]
async fn recorded_credit_processing_survives_scheduler_abortion() {
    struct PendingProcessor {
        entered: Rc<Cell<bool>>,
        release: Rc<Notify>,
        processed: Rc<Cell<usize>>,
    }

    #[async_trait(?Send)]
    impl TurnRecordProcessor for PendingProcessor {
        async fn process(
            &self,
            _credit: &IssuedCredit,
            _outcome: &TurnDispatchOutcome,
        ) -> Result<()> {
            self.entered.set(true);
            self.release.notified().await;
            self.processed.set(self.processed.get() + 1);
            Ok(())
        }
    }

    tokio::task::LocalSet::new()
        .run_until(async {
            let (ledger, producer) = private_ledger_fixture();
            let dispatcher = Rc::new(StrandingDispatcher::default());
            dispatcher.refuses_sends.set(true);
            let runtime = credit_runtime(dispatcher.clone());
            runtime
                .attach_capture_ledger(0, "profiling", "profiling", producer)
                .unwrap();
            let entered = Rc::new(Cell::new(false));
            let release = Rc::new(Notify::new());
            let processed = Rc::new(Cell::new(0));
            runtime.add_record_processor(Rc::new(PendingProcessor {
                entered: entered.clone(),
                release: release.clone(),
                processed: processed.clone(),
            }));
            let request = turn();
            let uuid = request.uuid;
            assert!(runtime.issue_turn(request, 0, None, Box::new(|_, _| Box::pin(async {})),));
            for _ in 0..64 {
                if entered.get() {
                    break;
                }
                tokio::task::yield_now().await;
            }
            assert!(entered.get(), "settlement handed off record processing");
            assert!(
                runtime.record_processor_tasks.borrow().is_empty(),
                "credit processing retains no per-request JoinHandle"
            );
            assert_eq!(runtime.credit_record_processing_active.get(), 1);

            runtime.scheduler().cancel_all();
            assert!(drains_within_bound(&runtime).await);
            assert!(dispatcher.discarded.borrow().is_empty());
            release.notify_one();
            runtime.finalize_terminal_processing().await;
            assert_eq!(processed.get(), 1);

            runtime.release_capture_ledger();
            let rows = close_ledger(&ledger);
            let dispositions = dispositions(&rows);
            assert_eq!(dispositions.len(), 1, "{rows:?}");
            assert_eq!(dispositions[0]["uuid"], uuid.to_string());
            assert_eq!(dispositions[0]["origin"], "route_failure");
            assert_eq!(dispositions[0]["disposition"], "recorded");
        })
        .await;
}
