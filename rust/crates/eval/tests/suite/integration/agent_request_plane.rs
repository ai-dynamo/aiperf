// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Behavior proofs over the agent request plane:
//!
//! - the refusal/settlement mapping, row by row: the runner
//!   half driven through `ScriptedModelClient`, the request-plane half through
//!   a scripted `TurnDispatcher` (the fake request plane);
//! - the typed failure table end to end (claim 3): scripted loopback HTTP
//!   statuses and a scripted context-length 400 through the real
//!   [`TrialRequestPlane`], a wall-limit stop under SimClock, and the
//!   33-tool-call format error;
//! - the request-envelope proof (claim 2) at the client's body assembly;
//! - the joined context-recovery witness: a scripted context-length 400
//!   recovers through three-call summarization over the real request
//!   plane, with the physical record lineage and the durable
//!   `context_compaction` trajectory event.

use aiperf_core::dispatch::turn::TurnToSend;
use aiperf_core::endpoints::profile_validation::PreparedEndpointProfile;
use std::cell::RefCell;
use std::collections::VecDeque;
use std::io::{Read as _, Write as _};
use std::net::TcpListener;
use std::num::{NonZeroU32, NonZeroU64};
use std::rc::Rc;
use std::sync::Arc;
use std::thread;

use anyhow::Result;
use async_trait::async_trait;
use bytes::Bytes;
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use aiperf_core::clock::Clock;
use aiperf_core::clock::ClockDeadline;
use aiperf_core::clock::RealClock;
use aiperf_core::clock::SimClock;
use aiperf_core::clock::drive_sim;
use aiperf_core::clock::pump::drive_sim_body;
use aiperf_core::dispatch::identity::{IdentityScope, absolute_lane};
use aiperf_core::model::agent::cancel::CancelSource;
use aiperf_core::model::agent::limits::AgentLimitKind;
use aiperf_core::model::agent::spec::{AgentSpec, TrajectoryMode};
use aiperf_core::model::agent::stop::AgentStopReason;
use aiperf_core::model::agent::stop::HarnessFaultCode;
use aiperf_core::model::agent::stop::ProviderFailureClass;
use aiperf_core::model::agent::trajectory::AgentHeader;
use aiperf_core::model::agent::trajectory::AgentOutcome;
use aiperf_core::model::agent::trajectory::AgentPath;
use aiperf_core::model::agent::trajectory::ModelCallIndex;
use aiperf_core::model::agent::trajectory::Usage;
use aiperf_core::model::exchange::credit::IssuedCredit;
use aiperf_core::model::exchange::credit::PreparedEndpointReference;
use aiperf_core::model::exchange::credit::TurnIssueRefusal;
use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
use aiperf_core::model::exchange::dispatch::RequestObserver;
use aiperf_core::model::exchange::endpoint_models::EndpointKey;
use aiperf_core::model::exchange::measure::CaptureOverflowKind;
use aiperf_core::model::exchange::measure::ChatCapture;
use aiperf_core::model::exchange::measure::DispatchFailure;
use aiperf_core::model::exchange::measure::ErrorKind;
use aiperf_core::model::exchange::measure::FinishReason;
use aiperf_core::model::exchange::measure::ModelResponseMetadata;
use aiperf_core::model::exchange::measure::RequestTrace;
use aiperf_core::model::exchange::measure::TurnDispatchOutcome;
use aiperf_core::model::exchange::wire::ChatMessage;
use aiperf_core::model::exchange::wire::ChatRole;
use aiperf_core::registry::registry_id::RegistryId as EndpointId;
use aiperf_engine::kernel::agent::history::ChatHistory;
use aiperf_engine::kernel::agent::model::{ModelCallOutcome, ModelClient, ScriptedModelClient};
use aiperf_engine::kernel::agent::runner::{AgentRunResult, AgentRunner};
use aiperf_engine::kernel::agent::trajectory::TrajectoryStore;
use aiperf_workloads::agent::action::ModelCall;
use aiperf_workloads::agent::api::cancel::CancelLatch;
use aiperf_workloads::agent::cancel::SessionCancel;
use aiperf_workloads::agent::presets;
use aiperf_workloads::agent::state::AgentStateMachine;
use aiperf_workloads::agent::trajectory::TrajectorySink;
use aiperf_workloads::scheduling::scheduled::{
    ScheduledRuntime, TurnDispatcher, TurnLifecycleObserver,
};
use aiperf_workloads::timing::StopConfig;
use aiperf_workloads::timing::phase::SessionEnd;
use aiperf_workloads::timing::scheduler::LocalTaskScheduler;
use {
    aiperf_engine::phase::agent::client::ModelCallTarget,
    aiperf_engine::phase::agent::client::ScheduledModelClient,
    aiperf_engine::phase::agent::plane::TrialRequestPlane,
    aiperf_engine::phase::agent::session_runner::AgentSessionRequest,
    aiperf_engine::phase::agent::session_runner::AgentSessionRunner,
    aiperf_engine::phase::agent::session_runner::AgentTask,
    aiperf_engine::phase::agent::session_runner::SessionEnvelope,
};

// --------------------------------------------------------------------------
// Shared fixtures
// --------------------------------------------------------------------------

/// The test's prepared chat endpoint reference (key 0 in every table here).
fn endpoint() -> PreparedEndpointReference {
    PreparedEndpointReference {
        key: EndpointKey::from_index(0),
        endpoint_id: EndpointId::new("chat").expect("chat endpoint id"),
    }
}

fn identity_scope() -> IdentityScope {
    IdentityScope {
        seed: 5,
        phase: "eval".to_owned(),
        lane: absolute_lane(0, 0),
        mint: Default::default(),
    }
}

/// A minimal per-session override tail (model + stream only).
fn override_inner() -> Bytes {
    Bytes::from_static(br#""model":"mock","stream":true"#)
}

/// The test session's call target: the fixture endpoint, no headers, and the
/// minimal override tail.
fn target() -> Rc<ModelCallTarget> {
    Rc::new(ModelCallTarget {
        streaming: true,
        endpoint: endpoint(),
        request_headers: aiperf_core::model::exchange::headers::HeaderList::new(),
        uses_codex_instructions: false,
        secret_values: Default::default(),
        override_inner: override_inner(),
    })
}

/// A two-message history (system + user), the runner's opening shape.
fn history() -> ChatHistory {
    let mut history = ChatHistory::default();
    for (role, text) in [
        (ChatRole::System, "system".to_owned()),
        (ChatRole::User, "task".to_owned()),
    ] {
        history
            .append(
                &ChatMessage {
                    role,
                    content: Some(text),
                    tool_calls: vec![],
                    tool_call_id: None,
                    reasoning: None,
                },
                Some(8 * 1024 * 1024),
            )
            .expect("small history fits");
    }
    history
}

/// One model call at the given dense index.
fn call(index: u32) -> ModelCall {
    ModelCall {
        call: ModelCallIndex::new(index),
        max_output_tokens: Some(64),
    }
}

/// A completed outcome carrying one tool call (the loop-continuing shape).
fn completed_tool_call(name: &str) -> ModelCallOutcome {
    ModelCallOutcome::Completed {
        message: ChatMessage {
            role: ChatRole::Assistant,
            content: None,
            tool_calls: vec![aiperf_core::model::exchange::wire::ToolCallWire {
                id: aiperf_core::model::exchange::wire::ToolCallId::new("call-1")
                    .expect("bounded id"),
                kind: aiperf_core::model::exchange::wire::ToolCallKind::Function,
                function: aiperf_core::model::exchange::wire::ToolCallFunction {
                    name: name.into(),
                    arguments: "{}".into(),
                },
            }],
            tool_call_id: None,
            reasoning: None,
        },
        finish: FinishReason::ToolCalls,
        usage: Usage::default(),
        record_uuid: Uuid::from_u64_pair(0, 1),
        start_ns: 0,
        first_token_ns: None,
        end_ns: 0,
    }
}

/// Open a machine over the echo preset.
fn open_machine(spec: Arc<AgentSpec>) -> AgentStateMachine {
    AgentStateMachine::open(
        spec.clone(),
        AgentHeader {
            session_id: "test-session".into(),
            path: AgentPath::root(),
            started_at_ns: 0,
            definition_digest: spec.definition_digest.clone(),
            parent_call: None,
        },
    )
    .0
}

/// Drive the runner to its terminal outcome over the memory sink, with the
/// echo preset's tool dispatcher. The runner spawns nothing on these paths
/// (the scripted client is in-memory), so a bare current-thread block_on
/// suffices.
fn drive_runner(
    spec: Arc<AgentSpec>,
    model: &dyn ModelClient,
    cancel: SessionCancel,
) -> AgentRunResult {
    let tools = presets::EchoToolDispatcher::new(Bytes::from_static(b"{}"));
    drive_runner_with_tools(spec, model, cancel, TrajectorySink::memory(), &tools)
}

/// Drive the runner with an explicit sink and dispatcher.
fn drive_runner_with_tools(
    spec: Arc<AgentSpec>,
    model: &dyn ModelClient,
    cancel: SessionCancel,
    sink: Rc<TrajectorySink>,
    tools: &dyn aiperf_workloads::agent::api::tool::ToolDispatcher,
) -> AgentRunResult {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("test runtime")
        .block_on(
            AgentRunner::new(Rc::new(SimClock::new()), model, Some(tools), sink, cancel)
                .run(open_machine(spec)),
        )
}

/// The terminal stop of a runner result expected to have been admitted.
fn stopped(result: AgentRunResult) -> AgentOutcome {
    match result {
        AgentRunResult::Stopped(outcome) => outcome,
        other => panic!("expected a stopped outcome, got {other:?}"),
    }
}

// --------------------------------------------------------------------------
// Runner half: each ModelCallOutcome maps to its AgentStopReason
// (the settlement table's rows), driven through ScriptedModelClient.
// --------------------------------------------------------------------------

/// One runner-mapping case: the scripted outcomes and the expected stop.
fn runner_stop(outcomes: Vec<ModelCallOutcome>) -> AgentStopReason {
    let spec = presets::echo_spec(4, "task").expect("echo spec");
    let model = ScriptedModelClient::new(outcomes);
    stopped(drive_runner(spec, &model, SessionCancel::eval())).stop
}

#[test]
fn refused_stop_condition_continuation_is_cancelled_stop_condition() {
    let stop = runner_stop(vec![
        completed_tool_call("echo"),
        ModelCallOutcome::Refused {
            reason: TurnIssueRefusal::StopCondition,
        },
    ]);
    assert_eq!(
        stop,
        AgentStopReason::Cancelled {
            source: CancelSource::StopCondition
        }
    );
}

#[test]
fn refused_lifecycle_rejected_continuation_is_cancelled_phase_end() {
    let stop = runner_stop(vec![
        completed_tool_call("echo"),
        ModelCallOutcome::Refused {
            reason: TurnIssueRefusal::LifecycleRejected,
        },
    ]);
    assert_eq!(
        stop,
        AgentStopReason::Cancelled {
            source: CancelSource::PhaseEnd
        }
    );
}

#[test]
fn refused_issuance_gate_continuation_is_cancelled_phase_end() {
    let stop = runner_stop(vec![
        completed_tool_call("echo"),
        ModelCallOutcome::Refused {
            reason: TurnIssueRefusal::IssuanceGate,
        },
    ]);
    assert_eq!(
        stop,
        AgentStopReason::Cancelled {
            source: CancelSource::PhaseEnd
        }
    );
}

#[test]
fn turn_zero_refusals_under_eval_are_unexpected_refusal_faults() {
    // Eval has no stop limits, no issuance gate and no phase observer, so a
    // turn-0 refusal is a harness fault. (Turn-0 IssuanceGate is the profile
    // path's transient admission; eval never reaches it — the session runner
    // maps a not-started result to the same fault.)
    for reason in [
        TurnIssueRefusal::StopCondition,
        TurnIssueRefusal::LifecycleRejected,
    ] {
        let stop = runner_stop(vec![ModelCallOutcome::Refused { reason }]);
        assert_eq!(
            stop,
            AgentStopReason::HarnessFault {
                code: HarnessFaultCode::UnexpectedRefusal
            },
            "turn-0 {reason:?}"
        );
    }
}

#[test]
fn turn_zero_issuance_gate_is_not_started_transient_admission() {
    let spec = presets::echo_spec(4, "task").expect("echo spec");
    let model = ScriptedModelClient::new([ModelCallOutcome::Refused {
        reason: TurnIssueRefusal::IssuanceGate,
    }]);
    let result = drive_runner(spec, &model, SessionCancel::eval());
    assert!(matches!(
        result,
        AgentRunResult::NotStarted {
            refusal: TurnIssueRefusal::IssuanceGate
        }
    ));
}

#[test]
fn aborted_settlement_stops_cancelled_phase_end_without_another_action() {
    let stop = runner_stop(vec![completed_tool_call("echo"), ModelCallOutcome::Aborted]);
    assert_eq!(
        stop,
        AgentStopReason::Cancelled {
            source: CancelSource::PhaseEnd
        }
    );
}

#[test]
fn settlement_lost_is_a_harness_fault() {
    let stop = runner_stop(vec![ModelCallOutcome::SettlementLost]);
    assert_eq!(
        stop,
        AgentStopReason::HarnessFault {
            code: HarnessFaultCode::SettlementLost
        }
    );
}

#[test]
fn settlement_lost_on_a_continuation_is_a_harness_fault() {
    let stop = runner_stop(vec![
        completed_tool_call("echo"),
        ModelCallOutcome::SettlementLost,
    ]);
    assert_eq!(
        stop,
        AgentStopReason::HarnessFault {
            code: HarnessFaultCode::SettlementLost
        }
    );
}

#[test]
fn settled_after_abort_fired_names_the_latch_source() {
    for (source, expected) in [
        (
            CancelSource::WallTime,
            AgentStopReason::Limit {
                limit: AgentLimitKind::WallTime,
            },
        ),
        (
            CancelSource::Operator,
            AgentStopReason::Cancelled {
                source: CancelSource::Operator,
            },
        ),
        (
            CancelSource::PhaseEnd,
            AgentStopReason::Cancelled {
                source: CancelSource::PhaseEnd,
            },
        ),
    ] {
        let stop = runner_stop(vec![ModelCallOutcome::Cancelled { source }]);
        assert_eq!(stop, expected, "abort source {source:?}");
    }
}

/// The continuation cell of the same row (the turn-0 cell is "—"),
/// including the Parent source the turn-0 sweep omits.
#[test]
fn settled_after_abort_fired_on_a_continuation_names_the_latch_source() {
    for (source, expected) in [
        (
            CancelSource::WallTime,
            AgentStopReason::Limit {
                limit: AgentLimitKind::WallTime,
            },
        ),
        (
            CancelSource::Operator,
            AgentStopReason::Cancelled {
                source: CancelSource::Operator,
            },
        ),
        (
            CancelSource::PhaseEnd,
            AgentStopReason::Cancelled {
                source: CancelSource::PhaseEnd,
            },
        ),
        (
            CancelSource::Parent,
            AgentStopReason::Cancelled {
                source: CancelSource::Parent,
            },
        ),
    ] {
        let stop = runner_stop(vec![
            completed_tool_call("echo"),
            ModelCallOutcome::Cancelled { source },
        ]);
        assert_eq!(stop, expected, "continuation abort source {source:?}");
    }
}

/// A model client that fires the session's soft-stop latch inside the first
/// call, then settles it — the phase-end soft-stop shape: the in-flight call
/// is recorded, then the runner stops before the next action.
struct StopOnFirstCall {
    stop: CancelLatch,
}
#[async_trait(?Send)]
impl ModelClient for StopOnFirstCall {
    async fn call(&self, _call: &ModelCall, _history: &ChatHistory) -> ModelCallOutcome {
        self.stop.fire(CancelSource::Parent);
        completed_tool_call("echo")
    }
}

#[test]
fn stop_only_settlement_records_then_cancels_phase_end() {
    let spec = presets::echo_spec(4, "task").expect("echo spec");
    let cancel = SessionCancel::eval();
    let model = StopOnFirstCall {
        stop: cancel.stop.clone(),
    };
    let sink = TrajectorySink::memory();
    let tools = presets::EchoToolDispatcher::new(Bytes::from_static(b"{}"));
    let result = drive_runner_with_tools(spec, &model, cancel, sink.clone(), &tools);
    let outcome = stopped(result);
    assert_eq!(
        outcome.stop,
        AgentStopReason::Cancelled {
            source: CancelSource::PhaseEnd
        },
        "the stop-only Parent stamp is the phase parent's soft stop"
    );
    let records = match &*sink {
        TrajectorySink::Memory(memory) => memory.records(),
        _ => panic!("memory sink"),
    };
    assert!(
        records
            .iter()
            .any(|record| record.event.kind_name() == "model_call_completed"),
        "the settled call is recorded before the stop"
    );
}

#[test]
fn history_budget_overflow_is_limit_history_bytes() {
    let stop = runner_stop(vec![ModelCallOutcome::Overflow {
        kind: CaptureOverflowKind::HistoryBudget,
    }]);
    assert_eq!(
        stop,
        AgentStopReason::Limit {
            limit: AgentLimitKind::HistoryBytes
        }
    );
}

#[test]
fn raw_capture_overflow_is_provider_malformed() {
    for kind in [
        CaptureOverflowKind::ResponseBytes,
        CaptureOverflowKind::Frames,
    ] {
        let stop = runner_stop(vec![ModelCallOutcome::Overflow { kind }]);
        assert_eq!(
            stop,
            AgentStopReason::ProviderFailed {
                class: ProviderFailureClass::Malformed
            },
            "raw safety-cap {kind:?}"
        );
    }
}

#[test]
fn content_filter_finish_is_provider_refused() {
    let mut outcome = completed_tool_call("echo");
    if let ModelCallOutcome::Completed {
        ref mut finish,
        ref mut message,
        ..
    } = outcome
    {
        *finish = FinishReason::ContentFilter;
        message.content = Some("filtered".to_owned());
    }
    let stop = runner_stop(vec![outcome]);
    assert_eq!(
        stop,
        AgentStopReason::ProviderFailed {
            class: ProviderFailureClass::Refused
        }
    );
}

#[test]
fn provider_failure_classes_stop_as_provider_failed() {
    for class in [
        ProviderFailureClass::Auth,
        ProviderFailureClass::ModelNotFound,
        ProviderFailureClass::RateLimitExhausted,
        ProviderFailureClass::Unavailable,
        ProviderFailureClass::RequestRejected,
        ProviderFailureClass::Malformed,
    ] {
        let stop = runner_stop(vec![ModelCallOutcome::Failed { class }]);
        assert_eq!(stop, AgentStopReason::ProviderFailed { class });
    }
}

// --------------------------------------------------------------------------
// Claim 4, request-plane half: the client's issue_turn_and_wait result maps
// to its ModelCallOutcome, over a scripted dispatcher (the fake plane).
// --------------------------------------------------------------------------

/// One scripted turn of the fake request plane.
enum PlaneScript {
    /// Settle Completed with this capture and usage.
    Settle {
        capture: Box<ChatCapture>,
        prompt_tokens: u64,
        cached_prompt_tokens: Option<u64>,
        completion_tokens: u64,
    },
    /// A typed transport failure with either independently observed content witness.
    PartialFailure {
        first_token: bool,
        last_content: bool,
    },
    /// A typed capture failure (for example a clean-EOF provider stream
    /// truncation) with independently controlled paid-prefix evidence:
    /// timing witnesses, canonical captured output, and reported output usage.
    CaptureFailure {
        failure: DispatchFailure,
        first_token: bool,
        last_content: bool,
        canonical_output_observed: bool,
        completion_tokens: Option<u64>,
    },
    /// Park until the turn's cancellation token fires, then settle Canceled.
    ParkUntilCancelled,
}

/// The fake request plane: a scripted `TurnDispatcher` recording each turn's
/// request envelope. `entered` fires once per dispatch so a test can land a
/// cancellation deterministically mid-dispatch.
struct ScriptedPlaneDispatcher {
    clock: Rc<dyn Clock>,
    script: RefCell<VecDeque<PlaneScript>>,
    /// The request envelope JSON of every received turn.
    bodies: RefCell<Vec<Value>>,
    /// The transport response-framing mode of every received turn.
    streaming_modes: RefCell<Vec<bool>>,
    /// The issued record UUID of every received physical turn.
    uuids: RefCell<Vec<Uuid>>,
    /// `(uuid, retry_of)` links the runtime recorded for physical retries.
    retry_links: RefCell<Vec<(Uuid, Uuid)>>,
    /// Accounting cap and authored flag of every received turn.
    output_caps: RefCell<Vec<(usize, bool)>>,
    /// Effective endpoint pin carried by each physical turn.
    url_indices: RefCell<Vec<Option<u32>>>,
    /// Fired when a dispatch is entered.
    entered: Rc<tokio::sync::Notify>,
}

impl ScriptedPlaneDispatcher {
    fn new(clock: Rc<dyn Clock>, script: Vec<PlaneScript>) -> Rc<Self> {
        Rc::new(Self {
            clock,
            script: RefCell::new(script.into()),
            bodies: RefCell::new(Vec::new()),
            streaming_modes: RefCell::new(Vec::new()),
            uuids: RefCell::new(Vec::new()),
            retry_links: RefCell::new(Vec::new()),
            output_caps: RefCell::new(Vec::new()),
            url_indices: RefCell::new(Vec::new()),
            entered: Rc::new(tokio::sync::Notify::new()),
        })
    }
}

#[async_trait(?Send)]
impl TurnDispatcher for ScriptedPlaneDispatcher {
    async fn dispatch_turn(
        &self,
        _turn: TurnToSend,
        _observer: &dyn RequestObserver,
        _on_first_token: &dyn Fn(i64),
    ) -> Result<TurnDispatchOutcome> {
        unreachable!("agent turns carry a token and take the cancellable path")
    }

    /// Record the physical retry lineage the runtime mints at issuance.
    fn record_retry_link(&self, uuid: Uuid, retry_of: Uuid) {
        self.retry_links.borrow_mut().push((uuid, retry_of));
    }

    async fn dispatch_turn_cancellable(
        &self,
        turn: TurnToSend,
        _observer: &dyn RequestObserver,
        on_first_token: &dyn Fn(i64),
        cancellation: CancellationToken,
    ) -> Result<Option<TurnDispatchOutcome>> {
        if let Some(aiperf_core::segment_store::body_plan::RequestBody::Wire(body)) =
            &turn.request_body
        {
            self.bodies
                .borrow_mut()
                .push(serde_json::from_slice(body).expect("the agent body is JSON"));
        }
        self.streaming_modes.borrow_mut().push(turn.streaming);
        self.uuids.borrow_mut().push(turn.uuid);
        self.output_caps
            .borrow_mut()
            .push((turn.max_output_tokens, turn.max_output_tokens_authored));
        self.url_indices.borrow_mut().push(turn.url_index);
        self.entered.notify_one();
        // Bind the pop ahead of the match so the `RefMut` drops before the
        // `ParkUntilCancelled` arm awaits.
        let scripted = self
            .script
            .borrow_mut()
            .pop_front()
            .expect("every dispatched turn is scripted");
        match scripted {
            PlaneScript::Settle {
                capture,
                prompt_tokens,
                cached_prompt_tokens,
                completion_tokens,
            } => Ok(Some(TurnDispatchOutcome {
                completion_error:
                    aiperf_core::model::exchange::measure::observe::CompletionError::Unknown,
                start_ns: self.clock.now_ns(),
                end_ns: self.clock.now_ns(),
                last_content_ns: None,
                terminal: ReplayTerminalStatus::Completed,
                response_text: String::new(),
                model_response: ModelResponseMetadata {
                    cached_prompt_tokens,
                    ..ModelResponseMetadata::default()
                },
                chat_capture: Some(capture),
                prompt_tokens: Some(prompt_tokens),
                completion_tokens: Some(completion_tokens),
                http: RequestTrace::default(),
            })),
            PlaneScript::PartialFailure {
                first_token,
                last_content,
            } => {
                if first_token {
                    on_first_token(0);
                }
                Ok(Some(TurnDispatchOutcome {
                    completion_error:
                        aiperf_core::model::exchange::measure::observe::CompletionError::Unknown,
                    start_ns: self.clock.now_ns(),
                    end_ns: self.clock.now_ns(),
                    last_content_ns: last_content.then(|| self.clock.now_ns()),
                    terminal: ReplayTerminalStatus::Failed,
                    response_text: String::new(),
                    model_response: Default::default(),
                    chat_capture: Some(Box::new(ChatCapture {
                        failure: Some(DispatchFailure::Transport {
                            kind: ErrorKind::Other,
                            status: None,
                        }),
                        ..Default::default()
                    })),
                    prompt_tokens: None,
                    completion_tokens: None,
                    http: Default::default(),
                }))
            }
            PlaneScript::CaptureFailure {
                failure,
                first_token,
                last_content,
                canonical_output_observed,
                completion_tokens,
            } => {
                if first_token {
                    on_first_token(0);
                }
                Ok(Some(TurnDispatchOutcome {
                    completion_error:
                        aiperf_core::model::exchange::measure::observe::CompletionError::Unknown,
                    start_ns: self.clock.now_ns(),
                    end_ns: self.clock.now_ns(),
                    last_content_ns: last_content.then(|| self.clock.now_ns()),
                    terminal: ReplayTerminalStatus::Failed,
                    response_text: String::new(),
                    model_response: Default::default(),
                    chat_capture: Some(Box::new(ChatCapture {
                        failure: Some(failure),
                        canonical_output_observed,
                        ..Default::default()
                    })),
                    prompt_tokens: None,
                    completion_tokens,
                    http: Default::default(),
                }))
            }
            PlaneScript::ParkUntilCancelled => {
                cancellation.cancelled().await;
                Ok(None)
            }
        }
    }
}

/// Build the bare runtime over the fake plane's dispatcher.
fn fake_runtime(
    dispatcher: Rc<ScriptedPlaneDispatcher>,
    clock: Rc<dyn Clock>,
) -> Rc<ScheduledRuntime> {
    aiperf_engine::kernel::native_measurement::native_scheduled_runtime(
        clock.clone(),
        clock.now_ns(),
        dispatcher,
        StopConfig::default(),
        false,
        aiperf_workloads::timing::cancellation::Phase::Profiling,
    )
}

/// A settled Completed capture with one echo tool call.
fn settled_capture() -> Box<ChatCapture> {
    Box::new(ChatCapture {
        message: Some(ChatMessage {
            role: ChatRole::Assistant,
            content: None,
            tool_calls: vec![aiperf_core::model::exchange::wire::ToolCallWire {
                id: aiperf_core::model::exchange::wire::ToolCallId::new("call-1")
                    .expect("bounded id"),
                kind: aiperf_core::model::exchange::wire::ToolCallKind::Function,
                function: aiperf_core::model::exchange::wire::ToolCallFunction {
                    name: "echo".into(),
                    arguments: "{}".into(),
                },
            }],
            tool_call_id: None,
            reasoning: None,
        }),
        finish: Some(FinishReason::ToolCalls),
        history_content_bytes: 2,
        failure: None,
        retry_after: None,
        canonical_output_observed: true,
        positive_output_usage_observed: true,
    })
}

/// A settled Completed capture whose one call is the built-in submit, under
/// its own wire id (a session's fold rejects a call id planned twice).
fn submit_capture() -> Box<ChatCapture> {
    let mut capture = settled_capture();
    if let Some(message) = capture.message.as_mut() {
        message.tool_calls[0].id =
            aiperf_core::model::exchange::wire::ToolCallId::new("call-submit").expect("id");
        message.tool_calls[0].function.name = "submit".into();
    }
    capture
}

/// Drive one client call over the fake plane on a current-thread LocalSet and
/// return its outcome. `prepare` may install observers before the session
/// opens; `fire` runs mid-flight for the cancellation rows.
fn drive_client_call(
    clock: Rc<SimClock>,
    script: Vec<PlaneScript>,
    prepare: impl FnOnce(&Rc<ScheduledRuntime>),
    fire: impl FnOnce(&ScriptedPlaneDispatcher, &SessionCancel),
) -> (ModelCallOutcome, Rc<ScriptedPlaneDispatcher>) {
    drive_client_call_for_model(clock, script, prepare, fire, call(0))
}

fn drive_client_call_for_model(
    clock: Rc<SimClock>,
    script: Vec<PlaneScript>,
    prepare: impl FnOnce(&Rc<ScheduledRuntime>),
    fire: impl FnOnce(&ScriptedPlaneDispatcher, &SessionCancel),
    call_fixture: ModelCall,
) -> (ModelCallOutcome, Rc<ScriptedPlaneDispatcher>) {
    let dispatcher = ScriptedPlaneDispatcher::new(clock.clone(), script);
    let runtime = fake_runtime(dispatcher.clone(), clock.clone());
    prepare(&runtime);
    let outcome = drive_sim_body(clock, async {
        let guard = runtime.open_session(NonZeroU32::new(4).unwrap()).unwrap();
        let cancel = SessionCancel::eval();
        let outcome = {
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
                seed: 7,
            });
            let history_fixture = history();
            let caller = client.call(&call_fixture, &history_fixture);
            tokio::pin!(caller);
            // Poll the call and observe dispatcher entry before a mid-flight
            // fire. Yielding an unpolled future cannot start its dispatch.
            let early = tokio::select! {
                biased;
                outcome = &mut caller => Some(outcome),
                () = dispatcher.entered.notified() => None,
            };
            fire(&dispatcher, &cancel);
            match early {
                Some(outcome) => outcome,
                None => caller.await,
            }
        };
        let _ = guard.close(SessionEnd::Finished).await;
        outcome
    });
    (outcome, dispatcher)
}

struct AdmissionPauses(std::sync::atomic::AtomicI64);
impl aiperf_core::clock::budget::BudgetPauseSource for AdmissionPauses {
    fn excluded_ns(&self) -> i64 {
        self.0.load(std::sync::atomic::Ordering::SeqCst)
    }
}

struct PausedAdmissionDispatcher {
    inner: Rc<ScriptedPlaneDispatcher>,
    real: Rc<SimClock>,
    pauses: Arc<AdmissionPauses>,
}
#[async_trait(?Send)]
impl TurnDispatcher for PausedAdmissionDispatcher {
    async fn dispatch_turn(
        &self,
        _: TurnToSend,
        _: &dyn RequestObserver,
        _: &dyn Fn(i64),
    ) -> Result<TurnDispatchOutcome> {
        unreachable!("the agent uses cancellable dispatch")
    }
    async fn dispatch_turn_cancellable(
        &self,
        turn: TurnToSend,
        observer: &dyn RequestObserver,
        first: &dyn Fn(i64),
        cancellation: CancellationToken,
    ) -> Result<Option<TurnDispatchOutcome>> {
        self.real.advance_to(100);
        self.pauses.0.store(80, std::sync::atomic::Ordering::SeqCst);
        observer.on_admit(turn.uuid, 100, 0);
        self.inner
            .dispatch_turn_cancellable(turn, observer, first, cancellation)
            .await
    }
}

#[test]
fn native_client_pairs_allowance_at_backend_admission_not_scheduler_issue() {
    let real = Rc::new(SimClock::new());
    let pauses = Arc::new(AdmissionPauses(std::sync::atomic::AtomicI64::new(0)));
    let logical = aiperf_core::clock::budget::BudgetClock::new(real.clone(), pauses.clone());
    let inner = ScriptedPlaneDispatcher::new(
        real.clone(),
        vec![PlaneScript::Settle {
            capture: settled_capture(),
            prompt_tokens: 0,
            cached_prompt_tokens: None,
            completion_tokens: 0,
        }],
    );
    let dispatcher = Rc::new(PausedAdmissionDispatcher {
        inner,
        real: real.clone(),
        pauses,
    });
    let runtime = aiperf_engine::kernel::native_measurement::native_scheduled_runtime(
        real,
        0,
        dispatcher,
        StopConfig::default(),
        false,
        aiperf_workloads::timing::cancellation::Phase::Profiling,
    );
    tokio::task::LocalSet::new().block_on(
        &tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap(),
        async {
            let guard = runtime.open_session(NonZeroU32::new(1).unwrap()).unwrap();
            let client = ScheduledModelClient::new(
                runtime.clone(),
                &guard,
                SessionCancel::eval(),
                target(),
                NonZeroU32::new(1 << 20).unwrap(),
                NonZeroU32::new(1 << 20).unwrap(),
                NonZeroU32::new(32),
            );
            client.set_allowance_clock(logical);
            let outcome = client.call(&call(0), &history()).await;
            assert!(matches!(
                outcome,
                ModelCallOutcome::Completed { start_ns: 100, .. }
            ));
            assert_eq!(client.allowance_admitted_ns(), Some(20));
            drop(client);
            guard.close(SessionEnd::Finished).await.unwrap();
        },
    );
}

#[test]
fn refused_at_issue_maps_to_refused() {
    // A lifecycle observer refusing the first issue drives the Refused row.
    struct RefuseAll;
    impl TurnLifecycleObserver for RefuseAll {
        fn on_issue(&self, _turn: &TurnToSend) -> bool {
            false
        }
        fn on_first_token(&self, _uuid: Uuid) {}
        fn on_terminal(&self, _credit: &IssuedCredit, _outcome: &TurnDispatchOutcome) {}
    }
    let (outcome, _) = drive_client_call(
        Rc::new(SimClock::new()),
        Vec::new(),
        |runtime| runtime.set_turn_lifecycle_observer(Rc::new(RefuseAll)),
        |_, _| {},
    );
    assert!(matches!(
        outcome,
        ModelCallOutcome::Refused {
            reason: TurnIssueRefusal::LifecycleRejected
        }
    ));
}

#[test]
fn each_dispatch_content_witness_independently_prevents_retry() {
    for (first_token, last_content) in [(true, false), (false, true), (true, true)] {
        let (outcome, dispatcher) = drive_client_call(
            Rc::new(SimClock::new()),
            vec![PlaneScript::PartialFailure {
                first_token,
                last_content,
            }],
            |_| {},
            |_, _| {},
        );
        assert!(matches!(
            outcome,
            ModelCallOutcome::Failed {
                class: ProviderFailureClass::Unavailable
            }
        ));
        assert_eq!(dispatcher.bodies.borrow().len(), 1);
    }
}

/// A clean-EOF provider-stream truncation before any content witness retries
/// inside the logical call (the full-corpus recovery semantics): nothing
/// billable was observed and the partial stream never became a message, so no
/// tool effect can replay. The retried physical try re-issues the identical
/// body, and the settled usage is the successful try's own — never fabricated
/// from the failed one.
#[test]
fn truncated_stream_without_content_retries_within_the_logical_call() {
    let clock = Rc::new(SimClock::new());
    let dispatcher = ScriptedPlaneDispatcher::new(
        clock.clone(),
        vec![
            PlaneScript::CaptureFailure {
                failure: DispatchFailure::StreamTruncated,
                first_token: false,
                last_content: false,
                canonical_output_observed: false,
                completion_tokens: None,
            },
            PlaneScript::Settle {
                capture: settled_capture(),
                prompt_tokens: 3,
                cached_prompt_tokens: None,
                completion_tokens: 2,
            },
        ],
    );
    let runtime = fake_runtime(dispatcher.clone(), clock.clone());
    let outcome = drive_sim(clock, move |_| {
        let runtime = runtime.clone();
        async move {
            let guard = runtime.open_session(NonZeroU32::new(4).unwrap()).unwrap();
            let cancel = SessionCancel::eval();
            let outcome = {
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
                    seed: 7,
                });
                client.call(&call(0), &history()).await
            };
            let _ = guard.close(SessionEnd::Finished).await;
            let ModelCallOutcome::Completed { message, usage, .. } = outcome else {
                panic!("a pre-content truncation retries to completion: {outcome:?}");
            };
            assert_eq!(message.tool_calls[0].function.name, "echo");
            assert_eq!(usage.prompt_tokens, 3);
            assert_eq!(usage.completion_tokens, 2);
        }
    });
    assert!(!outcome.deadlocked, "the retry drive must not deadlock");
    let bodies = dispatcher.bodies.borrow();
    assert_eq!(bodies.len(), 2, "exactly one physical retry was issued");
    assert_eq!(
        bodies[0], bodies[1],
        "the retry re-issues the identical body"
    );
    // Every physical try keeps its own request UUID, and the retry carries
    // the lineage link minted at issuance.
    let uuids = dispatcher.uuids.borrow();
    assert_eq!(uuids.len(), 2);
    assert_ne!(uuids[0], uuids[1], "each physical try has its own UUID");
    assert_eq!(
        dispatcher.retry_links.borrow().as_slice(),
        &[(uuids[1], uuids[0])],
        "the retry names the failed physical request it supersedes"
    );
}

/// Once any content witness exists, a truncated stream is never retried: the
/// paid-prefix and measurement-honesty principles hold, the partial content
/// stays a failed physical request, and no tool from it can execute. This is
/// the shape seen in full-corpus runs (content flowed, then a clean EOF), and
/// it must keep failing without a retry.
#[test]
fn truncated_stream_with_observed_content_never_retries() {
    for (first_token, last_content) in [(true, false), (false, true), (true, true)] {
        let (outcome, dispatcher) = drive_client_call(
            Rc::new(SimClock::new()),
            vec![PlaneScript::CaptureFailure {
                failure: DispatchFailure::StreamTruncated,
                first_token,
                last_content,
                canonical_output_observed: false,
                completion_tokens: None,
            }],
            |_| {},
            |_, _| {},
        );
        assert!(
            matches!(
                outcome,
                ModelCallOutcome::Failed {
                    class: ProviderFailureClass::Malformed
                }
            ),
            "content-observed truncation stays provider-failed malformed: {outcome:?}"
        );
        assert_eq!(dispatcher.bodies.borrow().len(), 1, "no retry was issued");
    }
}

/// The paid-prefix gate without any timing witness: canonical output captured
/// per frame (a tool-only reply produces no text timing) or positive
/// provider-reported output usage (billed generation can be real with no
/// canonical emission) each independently block the retry.
#[test]
fn truncated_stream_with_paid_prefix_evidence_never_retries() {
    for (canonical_output_observed, completion_tokens) in
        [(true, None), (false, Some(5)), (true, Some(2))]
    {
        let (outcome, dispatcher) = drive_client_call(
            Rc::new(SimClock::new()),
            vec![PlaneScript::CaptureFailure {
                failure: DispatchFailure::StreamTruncated,
                first_token: false,
                last_content: false,
                canonical_output_observed,
                completion_tokens,
            }],
            |_| {},
            |_, _| {},
        );
        assert!(
            matches!(
                outcome,
                ModelCallOutcome::Failed {
                    class: ProviderFailureClass::Malformed
                }
            ),
            "paid-prefix evidence blocks the retry: {outcome:?}"
        );
        assert_eq!(dispatcher.bodies.borrow().len(), 1, "no retry was issued");
    }
    // Zero reported output usage is not paid-prefix evidence: a start-only
    // truncation may still retry (the positive control above covers the full
    // retry path; here the gate must not block).
    let clock = Rc::new(SimClock::new());
    let dispatcher = ScriptedPlaneDispatcher::new(
        clock.clone(),
        vec![
            PlaneScript::CaptureFailure {
                failure: DispatchFailure::StreamTruncated,
                first_token: false,
                last_content: false,
                canonical_output_observed: false,
                completion_tokens: Some(0),
            },
            PlaneScript::Settle {
                capture: settled_capture(),
                prompt_tokens: 3,
                cached_prompt_tokens: None,
                completion_tokens: 2,
            },
        ],
    );
    let runtime = fake_runtime(dispatcher, clock.clone());
    let outcome = drive_sim(clock, move |_| {
        let runtime = runtime.clone();
        async move {
            let guard = runtime.open_session(NonZeroU32::new(4).unwrap()).unwrap();
            let cancel = SessionCancel::eval();
            let outcome = {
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
                    seed: 7,
                });
                client.call(&call(0), &history()).await
            };
            let _ = guard.close(SessionEnd::Finished).await;
            assert!(
                matches!(outcome, ModelCallOutcome::Completed { .. }),
                "zero reported output usage does not block the retry: {outcome:?}"
            );
        }
    });
    assert!(!outcome.deadlocked, "the retry drive must not deadlock");
}

/// A frame-level lifecycle/decoding violation is deterministic: retrying
/// would reproduce it, so it stays non-transient even with no content.
#[test]
fn malformed_capture_failure_never_retries_even_without_content() {
    let (outcome, dispatcher) = drive_client_call(
        Rc::new(SimClock::new()),
        vec![PlaneScript::CaptureFailure {
            failure: DispatchFailure::MalformedStream,
            first_token: false,
            last_content: false,
            canonical_output_observed: false,
            completion_tokens: None,
        }],
        |_| {},
        |_, _| {},
    );
    assert!(matches!(
        outcome,
        ModelCallOutcome::Failed {
            class: ProviderFailureClass::Malformed
        }
    ));
    assert_eq!(dispatcher.bodies.borrow().len(), 1, "no retry was issued");
}

/// Serve one scripted `text/event-stream` body per connection on an ephemeral
/// loopback port. Returns the base URL and the server thread.
fn spawn_sse_script_server(bodies: Vec<String>) -> (String, thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind SSE server");
    let address = listener.local_addr().expect("SSE server address");
    let server = thread::spawn(move || {
        for body in bodies {
            let (mut stream, _) = listener.accept().expect("accept SSE request");
            let _ = read_http_request(&mut stream);
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            stream
                .write_all(response.as_bytes())
                .expect("write SSE response");
        }
    });
    (format!("http://{address}"), server)
}

/// Frame Messages dialect events as an SSE wire body.
fn messages_sse(frames: &[Value]) -> String {
    frames
        .iter()
        .map(|frame| {
            format!(
                "event: {}\r\ndata: {frame}\r\n\r\n",
                frame["type"].as_str().unwrap()
            )
        })
        .collect()
}

/// A completed-record sink writing each published suite row through the
/// existing public artifact export, so the test inspects the real serialized
/// retry lineage without any new public test API.
struct ArtifactRecordSink {
    artifact: Rc<aiperf_results::records::record_lane::EvalNodeRecordArtifact>,
}

struct ArtifactRecordPermit(Rc<aiperf_results::records::record_lane::EvalNodeRecordArtifact>);

impl aiperf_results::records::writers::CompletedRecordPermit for ArtifactRecordPermit {
    fn publish(self: Box<Self>, row: aiperf_results::records::writers::CompletionRecord) {
        let row = row.expect("the suite row projection succeeds");
        self.0.append_row(&row).expect("the row append succeeds");
    }
}

impl aiperf_results::records::writers::CompletedRecordSink for ArtifactRecordSink {
    fn reserve(&self) -> aiperf_results::records::writers::RecordReservation<'_> {
        let artifact = self.artifact.clone();
        Box::pin(async move {
            Ok(Box::new(ArtifactRecordPermit(artifact))
                as Box<
                    dyn aiperf_results::records::writers::CompletedRecordPermit,
                >)
        })
    }
}

/// An owned, cancellable, bounded loopback SSE server: nonblocking accept
/// with a stop flag and a join on drop, bounded socket reads/writes, and at
/// most `max_requests` served connections. A correct run issues exactly one
/// request; a regression that retries gets its second response and fails the
/// row-count assertion — the accept loop never hangs the test and the thread
/// never leaks past the guard.
struct RepeatSseServer {
    stop: Arc<std::sync::atomic::AtomicBool>,
    address: String,
    thread: Option<thread::JoinHandle<()>>,
}

impl RepeatSseServer {
    fn start(body: String, max_requests: usize) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind SSE server");
        listener
            .set_nonblocking(true)
            .expect("nonblocking listener");
        let address = listener.local_addr().expect("SSE server address");
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stop_in_thread = stop.clone();
        let thread = thread::spawn(move || {
            let mut served = 0;
            while served < max_requests
                && !stop_in_thread.load(std::sync::atomic::Ordering::Relaxed)
            {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        // Bound the per-connection IO so a half-written
                        // request can never park the guard's join.
                        stream
                            .set_read_timeout(Some(std::time::Duration::from_secs(10)))
                            .expect("read timeout");
                        stream
                            .set_write_timeout(Some(std::time::Duration::from_secs(10)))
                            .expect("write timeout");
                        let _ = read_http_request(&mut stream);
                        let response = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            body.len(),
                            body
                        );
                        stream
                            .write_all(response.as_bytes())
                            .expect("write SSE response");
                        served += 1;
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(std::time::Duration::from_millis(1));
                    }
                    Err(error) => panic!("accept SSE request: {error}"),
                }
            }
        });
        Self {
            stop,
            address: format!("http://{address}"),
            thread: Some(thread),
        }
    }

    fn url(&self) -> &str {
        &self.address
    }
}

impl Drop for RepeatSseServer {
    fn drop(&mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::Relaxed);
        if let Some(thread) = self.thread.take() {
            thread.join().expect("the bounded server thread exits");
        }
    }
}

/// Drive one messages-dialect agent session over the real wire against a
/// scripted loopback SSE server with the given in-call retry bound, returning
/// the exported completion rows and the stopped outcome.
fn drive_messages_wire(base: &str, max_attempts: u32) -> (Vec<Value>, AgentOutcome) {
    tokio::task::LocalSet::new().block_on(
        &tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap(),
        async {
            let profile = prepared_profile_typed(
                "messages",
                json!({"urls":[format!("{base}/v1")],"streaming":true}),
            );
            let clock = RealClock::new();
            let dir = tempfile::tempdir().unwrap();
            let records_path = dir.path().join("records.jsonl");
            let artifact = Rc::new(
                aiperf_results::records::record_lane::EvalNodeRecordArtifact::open(&records_path)
                    .expect("open the node-record artifact"),
            );
            let plane = TrialRequestPlane::open(
                &profile,
                clock.clone(),
                false,
                Some(Rc::new(ArtifactRecordSink {
                    artifact: artifact.clone(),
                })),
                identity_scope(),
            )
            .unwrap();
            let runner = plane.session_runner(Rc::new(TrajectoryStore::new()));
            let task = AgentTask {
                task_id: "messages-retry".into(),
                instruction: "task".into(),
                endpoint: plane.endpoint().clone(),
            };
            let mut spec = presets::echo_spec(4, "task").unwrap();
            Arc::make_mut(&mut spec).model_retry.max_attempts =
                NonZeroU32::new(max_attempts).unwrap();
            let outcome = runner
                .run(
                    AgentSessionRequest {
                        trajectory_metadata: None,
                        spec,
                        task: &task,
                        tools: Some(Rc::new(presets::EchoToolDispatcher::new(
                            Bytes::from_static(b"{}"),
                        ))),
                        cancel: SessionCancel::eval(),
                        allowance: None,
                    },
                    dir.path(),
                )
                .await;
            let outcome = stopped(outcome);
            artifact.finish().expect("flush the exported rows");
            let rows: Vec<Value> = std::fs::read_to_string(&records_path)
                .expect("read the exported rows")
                .lines()
                .filter(|line| !line.trim().is_empty())
                .map(|line| serde_json::from_str(line).expect("each exported row is JSON"))
                .collect();
            (rows, outcome)
        },
    )
}

/// End-to-end over the real wire through `TrialRequestPlane`: a Messages
/// stream that clean-EOFs after `message_start` (no content, zero reported
/// output usage — the observed OpenRouter/Kimi start-of-stream shape) retries
/// inside the logical call. The exported completion rows prove the physical
/// lineage (each try's own request UUID, the retry's `retry_of` naming the
/// failed try, the failed try's own error evidence); the settled usage counts
/// only the successful tries; the tool effect executes exactly once per
/// logical call.
#[test]
fn messages_wire_truncation_before_content_retries_with_honest_evidence() {
    let truncated = messages_sse(&[
        json!({"type":"message_start","message":{"id":"m1","type":"message","role":"assistant","usage":{"input_tokens":25,"output_tokens":0}}}),
    ]);
    let tool_stream = |id: &str, name: &str| {
        messages_sse(&[
            json!({"type":"message_start","message":{"id":id,"type":"message","role":"assistant","usage":{"input_tokens":25,"output_tokens":0}}}),
            json!({"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":format!("call-{name}"),"name":name,"input":{}}}),
            json!({"type":"content_block_stop","index":0}),
            json!({"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":2}}),
            json!({"type":"message_stop"}),
        ])
    };
    let (base, server) = spawn_sse_script_server(vec![
        truncated,
        tool_stream("m2", "echo"),
        tool_stream("m3", "submit"),
    ]);
    let (rows, outcome) = drive_messages_wire(&base, 3);
    assert_eq!(
        outcome.stop,
        AgentStopReason::Submitted,
        "the pre-content truncation retried to completion"
    );
    assert_eq!(
        rows.len(),
        3,
        "every physical try exports its own row: {rows:?}"
    );
    let request_ids: Vec<&str> = rows
        .iter()
        .map(|row| {
            row["metadata"]["x_request_id"]
                .as_str()
                .expect("each row carries its physical request UUID")
        })
        .collect();
    assert_ne!(request_ids[0], request_ids[1]);
    assert_ne!(request_ids[1], request_ids[2]);
    assert_ne!(request_ids[0], request_ids[2]);
    // The retry's row names the failed physical request it supersedes;
    // the first try and the next logical call carry no lineage link.
    assert!(rows[0].get("retry_of").is_none());
    assert_eq!(rows[1]["retry_of"].as_str(), Some(request_ids[0]));
    assert!(rows[2].get("retry_of").is_none());
    // The truncated try keeps its own typed error evidence on its own
    // row; the retried and final tries completed cleanly.
    assert!(
        rows[0].get("error").is_some(),
        "the truncated try's row retains its error"
    );
    assert!(rows[1].get("error").is_none());
    assert!(rows[2].get("error").is_none());
    // Settled usage counts the two successful tries only: the failed
    // try's reported usage is never charged to the call.
    assert_eq!(outcome.counters.output_tokens, 4);
    assert_eq!(outcome.counters.uncached_input_tokens, 50);
    // Each tool executed exactly once: the truncated try's partial
    // stream never became a message and cannot replay an effect.
    assert_eq!(outcome.counters.tool_calls, 2);
    assert_eq!(outcome.counters.model_calls, 2);
    server.join().unwrap();
}

/// The shared paid-prefix negative-control assertion: a truncated stream that
/// reported billable output must never retry, so exactly one physical request
/// and one exported row may exist, the row keeps its own typed error evidence
/// and no lineage link, and the logical call stays provider-failed.
fn assert_single_paid_prefix_try(rows: &[Value], outcome: &AgentOutcome) {
    assert_eq!(
        rows.len(),
        1,
        "a paid prefix must never retry — exactly one physical request: {rows:?}"
    );
    assert!(
        rows[0].get("error").is_some(),
        "the truncated try's row retains its error evidence"
    );
    assert!(
        rows[0].get("retry_of").is_none(),
        "a single try has no lineage link"
    );
    assert_eq!(
        outcome.stop,
        AgentStopReason::ProviderFailed {
            class: ProviderFailureClass::Malformed
        },
        "the truncated stream stays provider-failed"
    );
}

/// Positive provider-reported output usage above the u32 metric narrowing
/// (the agent outcome saturates token counts at `u32::MAX`) must still latch
/// the paid-prefix witness, which reads the pre-narrowing count. The stream
/// clean-EOFs without `message_stop`; `max_attempts = 2` makes a wrongful
/// retry observable as a second row.
#[test]
fn messages_wire_truncation_never_retries_output_usage_above_u32_narrowing() {
    let server = RepeatSseServer::start(
        messages_sse(&[
            json!({"type":"message_start","message":{"id":"m1","type":"message","role":"assistant","usage":{"input_tokens":25,"output_tokens":0}}}),
            json!({"type":"message_delta","delta":{},"usage":{"output_tokens":4294967296_u64}}),
        ]),
        2,
    );
    let (rows, outcome) = drive_messages_wire(server.url(), 2);
    assert_single_paid_prefix_try(&rows, &outcome);
}

/// A later accepted usage frame reporting zero must not erase the positive
/// output usage an earlier frame reported (the metric fold is last-wins for
/// present keys). The stream clean-EOFs without `message_stop`; the paid
/// prefix blocks any retry.
#[test]
fn messages_wire_truncation_never_retries_when_zero_overwrites_positive_usage() {
    let server = RepeatSseServer::start(
        messages_sse(&[
            json!({"type":"message_start","message":{"id":"m1","type":"message","role":"assistant","usage":{"input_tokens":25,"output_tokens":0}}}),
            json!({"type":"message_delta","delta":{},"usage":{"output_tokens":5}}),
            json!({"type":"message_delta","delta":{},"usage":{"output_tokens":0}}),
        ]),
        2,
    );
    let (rows, outcome) = drive_messages_wire(server.url(), 2);
    assert_single_paid_prefix_try(&rows, &outcome);
}

/// A sparse final usage frame folds the EARLIEST value for omitted keys, so
/// the start-of-stream zero would hide the intermediate positive five from a
/// gate reading only settled usage. The per-frame sticky witness must still
/// block the retry when the stream clean-EOFs without `message_stop`.
#[test]
fn messages_wire_truncation_never_retries_when_sparse_final_usage_folds_to_zero() {
    let server = RepeatSseServer::start(
        messages_sse(&[
            json!({"type":"message_start","message":{"id":"m1","type":"message","role":"assistant","usage":{"input_tokens":25,"output_tokens":0}}}),
            json!({"type":"message_delta","delta":{},"usage":{"output_tokens":5}}),
            json!({"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"input_tokens":25}}),
        ]),
        2,
    );
    let (rows, outcome) = drive_messages_wire(server.url(), 2);
    assert_single_paid_prefix_try(&rows, &outcome);
}

/// Read one complete HTTP request (headers plus the `Content-Length` body)
/// and return the whole wire text, so a test can assert what a request
/// actually carried.
fn read_full_http_request(stream: &mut std::net::TcpStream) -> String {
    let mut request = Vec::new();
    let mut chunk = [0_u8; 8192];
    let header_end = loop {
        if let Some(end) = request.windows(4).position(|window| window == b"\r\n\r\n") {
            break end;
        }
        let read = stream.read(&mut chunk).expect("read the request headers");
        assert!(read > 0, "the request closed before its headers ended");
        request.extend_from_slice(&chunk[..read]);
    };
    let body_len = String::from_utf8_lossy(&request[..header_end])
        .lines()
        .filter_map(|line| line.split_once(':'))
        .find(|(name, _)| name.trim().eq_ignore_ascii_case("content-length"))
        .map_or(0, |(_, value)| {
            value.trim().parse::<usize>().expect("a numeric length")
        });
    while request.len() < header_end + 4 + body_len {
        let read = stream.read(&mut chunk).expect("read the request body");
        assert!(read > 0, "the request closed before its body ended");
        request.extend_from_slice(&chunk[..read]);
    }
    String::from_utf8_lossy(&request).into_owned()
}

/// A bounded, guarded loopback server serving a scripted sequence of
/// (status, content-type, body) replies in request order and capturing each
/// request's full wire text, so the recovery witness can assert what the
/// post-compaction call carried. Same lifecycle contract as
/// [`RepeatSseServer`]: nonblocking accept with a stop flag, bounded
/// per-connection IO, a join on drop, and at most `script.len()` served
/// connections.
struct ScriptedSequenceServer {
    stop: Arc<std::sync::atomic::AtomicBool>,
    address: String,
    requests: Arc<std::sync::Mutex<Vec<String>>>,
    thread: Option<thread::JoinHandle<()>>,
}

impl ScriptedSequenceServer {
    fn start(script: Vec<(u16, &'static str, String)>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind sequence server");
        listener
            .set_nonblocking(true)
            .expect("nonblocking listener");
        let address = listener.local_addr().expect("sequence server address");
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stop_in_thread = stop.clone();
        let requests = Arc::new(std::sync::Mutex::new(Vec::new()));
        let requests_in_thread = requests.clone();
        let thread = thread::spawn(move || {
            let mut served = 0;
            while served < script.len()
                && !stop_in_thread.load(std::sync::atomic::Ordering::Relaxed)
            {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        stream
                            .set_read_timeout(Some(std::time::Duration::from_secs(10)))
                            .expect("read timeout");
                        stream
                            .set_write_timeout(Some(std::time::Duration::from_secs(10)))
                            .expect("write timeout");
                        let request = read_full_http_request(&mut stream);
                        requests_in_thread
                            .lock()
                            .expect("requests lock")
                            .push(request);
                        let (status, content_type, body) = &script[served];
                        let reason = if *status == 200 { "OK" } else { "Bad Request" };
                        let response = format!(
                            "HTTP/1.1 {status} {reason}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                            body.len()
                        );
                        stream
                            .write_all(response.as_bytes())
                            .expect("write scripted response");
                        served += 1;
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(std::time::Duration::from_millis(1));
                    }
                    Err(error) => panic!("accept scripted request: {error}"),
                }
            }
        });
        Self {
            stop,
            address: format!("http://{address}"),
            requests,
            thread: Some(thread),
        }
    }

    fn url(&self) -> &str {
        &self.address
    }

    fn requests(&self) -> Vec<String> {
        self.requests.lock().expect("requests lock").clone()
    }
}

impl Drop for ScriptedSequenceServer {
    fn drop(&mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::Relaxed);
        if let Some(thread) = self.thread.take() {
            thread.join().expect("the bounded server thread exits");
        }
    }
}

/// The joined context-recovery witness over the real wire (Harbor terminus_2
/// recovery): the first Messages request draws a scripted
/// context-length 400, which the record pipeline's existing classifier types
/// as a context overflow (verified, never retried); the runner's three-step
/// summarization runs as REAL sub-calls through the same request plane; and
/// the session continues with the compacted history to a submit. The
/// exported rows prove the physical lineage (five distinct request UUIDs, no
/// retry links, the overflowed request's own error evidence, honest usage on
/// every try); the durable trajectory records exactly one
/// `context_compaction` event — trigger, tier, window arithmetic and the
/// sub-calls' combined usage — before any request carries the new history;
/// the submit tool's effect executes exactly once.
#[test]
fn messages_wire_provider_overflow_recovers_through_summarization_with_honest_lineage() {
    let text_stream = |id: &str, text: &str, input: u32, output: u32| {
        messages_sse(&[
            json!({"type":"message_start","message":{"id":id,"type":"message","role":"assistant","usage":{"input_tokens":input,"output_tokens":0}}}),
            json!({"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}),
            json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":text}}),
            json!({"type":"content_block_stop","index":0}),
            json!({"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":output}}),
            json!({"type":"message_stop"}),
        ])
    };
    let submit_stream = messages_sse(&[
        json!({"type":"message_start","message":{"id":"m5","type":"message","role":"assistant","usage":{"input_tokens":30,"output_tokens":0}}}),
        json!({"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"call-submit","name":"submit","input":{}}}),
        json!({"type":"content_block_stop","index":0}),
        json!({"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":3}}),
        json!({"type":"message_stop"}),
    ]);
    let server = ScriptedSequenceServer::start(vec![
        (
            400,
            "application/json",
            r#"{"type":"error","error":{"type":"invalid_request_error","message":"prompt is too long: 200001 tokens > 200000 maximum context length"}}"#.to_owned(),
        ),
        (200, "text/event-stream", text_stream("m2", "SUMMARY", 100, 10)),
        (200, "text/event-stream", text_stream("m3", "QUESTIONS", 50, 5)),
        (200, "text/event-stream", text_stream("m4", "ANSWERS", 200, 20)),
        (200, "text/event-stream", submit_stream),
    ]);
    let profile = prepared_profile_typed(
        "messages",
        json!({"urls":[format!("{}/v1", server.url())],"streaming":true}),
    );
    let (rows, outcome, trajectory) = tokio::task::LocalSet::new().block_on(
        &tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap(),
        async {
            let clock = RealClock::new();
            let dir = tempfile::tempdir().unwrap();
            let records_path = dir.path().join("records.jsonl");
            let artifact = Rc::new(
                aiperf_results::records::record_lane::EvalNodeRecordArtifact::open(&records_path)
                    .expect("open the node-record artifact"),
            );
            let plane = TrialRequestPlane::open(
                &profile,
                clock.clone(),
                false,
                Some(Rc::new(ArtifactRecordSink {
                    artifact: artifact.clone(),
                })),
                identity_scope(),
            )
            .unwrap();
            let runner = plane.session_runner(Rc::new(TrajectoryStore::new()));
            let task = AgentTask {
                task_id: "messages-recovery".into(),
                instruction: "task".into(),
                endpoint: plane.endpoint().clone(),
            };
            // The echo preset is the harness's own loop (no summarization
            // policy); enable the oracle's recovery with an authored context
            // window large enough that the unwind keeps the whole history.
            let mut spec = (*presets::echo_spec(4, "task").expect("echo spec")).clone();
            spec.limits.enable_summarize = true;
            spec.limits.context_tokens = NonZeroU32::new(100_000);
            let outcome = runner
                .run(
                    AgentSessionRequest {
                        trajectory_metadata: None,
                        spec: Arc::new(spec),
                        task: &task,
                        tools: Some(Rc::new(presets::EchoToolDispatcher::new(
                            Bytes::from_static(b"{}"),
                        ))),
                        cancel: SessionCancel::eval(),
                        allowance: None,
                    },
                    dir.path(),
                )
                .await;
            let outcome = stopped(outcome);
            artifact.finish().expect("flush the exported rows");
            let rows: Vec<Value> = std::fs::read_to_string(&records_path)
                .expect("read the exported rows")
                .lines()
                .filter(|line| !line.trim().is_empty())
                .map(|line| serde_json::from_str(line).expect("each exported row is JSON"))
                .collect();
            let trajectory = std::fs::read_to_string(dir.path().join("trajectory.jsonl"))
                .expect("the durable trajectory log");
            (rows, outcome, trajectory)
        },
    );
    // The session recovered and submitted: a provider context-length
    // rejection never terminates the trial when summarization is enabled.
    assert_eq!(
        outcome.stop,
        AgentStopReason::Submitted,
        "the typed overflow recovered through summarization"
    );
    // Two planned calls — the overflowed one (settled by the compaction
    // record, never completed) and the post-recovery submit; the three
    // summarization sub-calls are not session model calls.
    assert_eq!(outcome.counters.model_calls, 2);
    assert_eq!(
        outcome.counters.tool_calls, 1,
        "the submit effect executes exactly once across the recovery"
    );
    // The sub-calls' provider-reported usage folds into the session
    // counters: input 100+50+200+30, output 10+5+20+3.
    assert_eq!(outcome.counters.uncached_input_tokens, 380);
    assert_eq!(outcome.counters.output_tokens, 38);
    // Every physical request exports its own row: the overflowed try, the
    // three sub-calls and the continued call.
    assert_eq!(
        rows.len(),
        5,
        "the overflowed try, three sub-calls and the continued call: {rows:?}"
    );
    let request_ids: Vec<&str> = rows
        .iter()
        .map(|row| {
            row["metadata"]["x_request_id"]
                .as_str()
                .expect("each row carries its physical request UUID")
        })
        .collect();
    for (i, first) in request_ids.iter().enumerate() {
        for second in &request_ids[i + 1..] {
            assert_ne!(first, second, "each physical request has its own UUID");
        }
    }
    // The typed overflow is not transient and the sub-calls are new logical
    // work: no row carries a retry lineage link.
    for row in &rows {
        assert!(
            row.get("retry_of").is_none(),
            "no physical request is a retry: {row:?}"
        );
    }
    assert!(
        rows[0].get("error").is_some(),
        "the overflowed request keeps its own error evidence"
    );
    for row in &rows[1..] {
        assert!(
            row.get("error").is_none(),
            "the recovery and continued calls completed cleanly: {row:?}"
        );
    }
    // The durable trajectory: exactly one context_compaction event, landing
    // after the overflowed call's plan and before the continued call's plan.
    let events: Vec<Value> = trajectory
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| serde_json::from_str(line).expect("each trajectory record is JSON"))
        .collect();
    let kinds: Vec<&str> = events
        .iter()
        .map(|event| {
            event["event"]
                .as_object()
                .expect("a tagged event")
                .keys()
                .next()
                .expect("an event kind")
                .as_str()
        })
        .collect();
    let compaction_at: Vec<usize> = kinds
        .iter()
        .enumerate()
        .filter(|(_, kind)| **kind == "context_compaction")
        .map(|(index, _)| index)
        .collect();
    assert_eq!(
        compaction_at.len(),
        1,
        "exactly one compaction event: {kinds:?}"
    );
    let at = compaction_at[0];
    assert_eq!(kinds[at - 1], "model_call_planned");
    assert_eq!(
        kinds[at + 1],
        "model_call_planned",
        "the compaction record lands before any request carries the new history"
    );
    let compaction = &events[at]["event"]["context_compaction"];
    assert_eq!(
        compaction["call"], 0,
        "the fold settled the overflowed call"
    );
    assert_eq!(compaction["trigger"], "provider_overflow");
    assert_eq!(compaction["tier"], "summarized");
    assert_eq!(compaction["retained"], 1);
    assert_eq!(compaction["dropped"], 1);
    assert_eq!(
        compaction["usage"],
        json!({"prompt_tokens":350,"cached_prompt_tokens":0,"completion_tokens":35}),
        "the sub-calls' combined provider-reported usage"
    );
    // The overflowed call was settled by the compaction, never completed;
    // the continued call completed once.
    let completed_calls: Vec<u64> = events
        .iter()
        .filter_map(|event| event["event"]["model_call_completed"]["call"].as_u64())
        .collect();
    assert_eq!(
        completed_calls,
        [1],
        "no completion for the overflowed call"
    );
    // What actually went on the wire: the summary sub-call carries the
    // oracle's summary prompt; the continued call carries the handoff, not
    // the dropped pre-compaction exchange.
    let requests = server.requests();
    assert_eq!(requests.len(), 5, "the server saw every physical request");
    assert!(
        requests[1].contains("You are about to hand off your work to another AI agent."),
        "the summary sub-call carries the oracle's summary prompt"
    );
    assert!(
        requests[4].contains("Here are the answers the other agent provided."),
        "the continued call carries the compacted handoff"
    );
    assert!(
        requests[4].contains("ANSWERS"),
        "the continued call carries the recovery's answers"
    );
}

#[test]
fn root_and_child_model_clients_receive_the_exact_machine_wall() {
    struct DeadlineModel(RefCell<Option<ClockDeadline>>);
    #[async_trait(?Send)]
    impl ModelClient for DeadlineModel {
        fn set_deadline(&self, deadline: Option<ClockDeadline>) {
            *self.0.borrow_mut() = deadline;
        }
        async fn call(&self, _: &ModelCall, _: &ChatHistory) -> ModelCallOutcome {
            completed_tool_call("submit")
        }
    }
    use aiperf_engine::kernel::agent::delegation::{
        ChildSession, ChildSessions, run_child_session,
    };
    struct NoChildren;
    #[async_trait(?Send)]
    impl ChildSessions for NoChildren {
        async fn run_child(&self, _: ChildSession) -> AgentOutcome {
            panic!("no nested delegation in this fixture")
        }
    }
    let mut spec = presets::echo_spec(1, "task").unwrap();
    Arc::make_mut(&mut spec).limits.wall_time_ns = NonZeroU64::new(1000);
    let root_model = DeadlineModel(RefCell::new(None));
    assert_eq!(
        stopped(drive_runner(
            spec.clone(),
            &root_model,
            SessionCancel::eval()
        ))
        .stop,
        AgentStopReason::Submitted
    );
    assert_eq!(
        root_model.0.borrow().as_ref().unwrap().remaining_ns(),
        Some(1000)
    );
    let child_model = DeadlineModel(RefCell::new(None));
    let child = ChildSession {
        spec,
        path: AgentPath::root().child(0),
        parent_call: aiperf_core::model::exchange::wire::ToolCallId::new("parent-call").unwrap(),
        parent_session_id: "root".into(),
        cancel: SessionCancel::eval(),
        allowance: aiperf_workloads::agent::allowance::SessionAllowance::start(Rc::new(
            SimClock::new(),
        )),
    };
    let tools = presets::EchoToolDispatcher::new(Bytes::from_static(b"{}"));
    let outcome = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(run_child_session(
            Rc::new(SimClock::new()),
            &child_model,
            Some(&tools),
            TrajectorySink::memory(),
            &NoChildren,
            child,
            "child".into(),
            None,
            None,
        ));
    assert_eq!(outcome.stop, AgentStopReason::Submitted);
    assert_eq!(
        child_model.0.borrow().as_ref().unwrap().remaining_ns(),
        Some(1000)
    );
}

#[test]
fn retried_tries_preserve_nullable_and_authored_output_cap_accounting() {
    for (cap, expected) in [(None, (0, false)), (Some(17), (17, true))] {
        let failed = || PlaneScript::Settle {
            capture: Box::new(ChatCapture {
                failure: Some(DispatchFailure::Transport {
                    kind: ErrorKind::Http,
                    status: Some(429),
                }),
                ..Default::default()
            }),
            prompt_tokens: 1,
            cached_prompt_tokens: None,
            completion_tokens: 1,
        };
        let (outcome, dispatcher) = drive_client_call_for_model(
            Rc::new(SimClock::new()),
            vec![
                failed(),
                failed(),
                PlaneScript::Settle {
                    capture: settled_capture(),
                    prompt_tokens: 1,
                    cached_prompt_tokens: None,
                    completion_tokens: 1,
                },
            ],
            |_| {},
            |_, _| {},
            ModelCall {
                call: ModelCallIndex::new(0),
                max_output_tokens: cap,
            },
        );
        assert!(matches!(outcome, ModelCallOutcome::Completed { .. }));
        assert_eq!(
            *dispatcher.output_caps.borrow(),
            vec![expected; 3],
            "every physical try carries the same accounting cap/authored pair"
        );
        let bodies = dispatcher.bodies.borrow();
        assert_eq!(bodies.len(), 3);
        assert!(bodies.iter().all(|body| body == &bodies[0]));
    }
}

#[test]
fn phase_soft_stop_interrupts_retry_after_backoff_and_names_phase_end() {
    let clock = Rc::new(SimClock::new());
    let dispatcher = ScriptedPlaneDispatcher::new(
        clock.clone(),
        vec![PlaneScript::Settle {
            capture: Box::new(ChatCapture {
                failure: Some(DispatchFailure::Transport {
                    kind: ErrorKind::Http,
                    status: Some(429),
                }),
                retry_after: Some("60".into()),
                ..Default::default()
            }),
            prompt_tokens: 1,
            cached_prompt_tokens: None,
            completion_tokens: 1,
        }],
    );
    let runtime = fake_runtime(dispatcher.clone(), clock.clone());
    let outcome = drive_sim_body(clock.clone(), async {
        let guard = runtime.open_session(NonZeroU32::new(1).unwrap()).unwrap();
        let phase = CancelLatch::new();
        let cancel = SessionCancel::profile(&phase);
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
            seed: 7,
        });
        let call_fixture = call(0);
        let history_fixture = history();
        let stop = async {
            dispatcher.entered.notified().await;
            // Wait for the physical failure to arm Retry-After, not just
            // enter the dispatcher. Cancellation must interrupt this sleep.
            clock.clone().sleep(1).await;
            assert_eq!(clock.next_event_time(), Some(60_000_000_000));
            phase.fire(CancelSource::PhaseEnd);
        };
        let (_, outcome) = tokio::join!(stop, client.call(&call_fixture, &history_fixture));
        assert_eq!(clock.now_ns(), 1, "soft stop must not pay Retry-After");
        drop(client);
        guard.close(SessionEnd::Cancelled).await.unwrap();
        outcome
    });
    assert!(matches!(
        outcome,
        ModelCallOutcome::Cancelled {
            source: CancelSource::PhaseEnd
        }
    ));
    assert_eq!(dispatcher.bodies.borrow().len(), 1, "no post-stop request");
}

#[test]
fn refused_retry_keeps_paid_turn_zero_failure_for_profile_admission() {
    struct RefuseRetry(std::cell::Cell<usize>);
    impl TurnLifecycleObserver for RefuseRetry {
        fn on_issue(&self, _: &TurnToSend) -> bool {
            let prior = self.0.get();
            self.0.set(prior + 1);
            prior == 0
        }
        fn on_first_token(&self, _: Uuid) {}
        fn on_terminal(&self, _: &IssuedCredit, _: &TurnDispatchOutcome) {}
    }
    let (outcome, dispatcher) = drive_client_call(
        Rc::new(SimClock::new()),
        vec![PlaneScript::Settle {
            capture: Box::new(ChatCapture {
                failure: Some(DispatchFailure::Transport {
                    kind: ErrorKind::Http,
                    status: Some(429),
                }),
                ..Default::default()
            }),
            prompt_tokens: 1,
            cached_prompt_tokens: None,
            completion_tokens: 1,
        }],
        |runtime| {
            runtime.set_turn_lifecycle_observer(Rc::new(RefuseRetry(std::cell::Cell::new(0))))
        },
        |_, _| {},
    );
    assert!(matches!(
        outcome,
        ModelCallOutcome::Failed {
            class: ProviderFailureClass::RateLimitExhausted
        }
    ));
    assert_eq!(
        dispatcher.bodies.borrow().len(),
        1,
        "one physical request preceded the refused retry"
    );
    let model = ScriptedModelClient::new([outcome]);
    let result = drive_runner(
        presets::echo_spec(1, "task").unwrap(),
        &model,
        SessionCancel::profile(&CancelLatch::new()),
    );
    assert_eq!(
        stopped(result).stop,
        AgentStopReason::ProviderFailed {
            class: ProviderFailureClass::RateLimitExhausted
        }
    );
}

struct ProfileRetryCounterResult {
    outcome: ModelCallOutcome,
    dispatched: usize,
    planned: u32,
    retired: bool,
    retire_errors: u64,
    can_continue_after_retirement: bool,
    url_indices: Vec<Option<u32>>,
    session_numbers: Vec<u64>,
}

fn drive_profile_retry_counter(refuse_retry: bool) -> ProfileRetryCounterResult {
    drive_profile_retry_counter_with_child(refuse_retry, false)
}

fn drive_profile_retry_counter_with_child(
    refuse_retry: bool,
    has_child: bool,
) -> ProfileRetryCounterResult {
    struct RefuseRetry(std::cell::Cell<usize>);
    impl TurnLifecycleObserver for RefuseRetry {
        fn on_issue(&self, _: &TurnToSend) -> bool {
            let prior = self.0.get();
            self.0.set(prior + 1);
            prior == 0
        }
        fn on_first_token(&self, _: Uuid) {}
        fn on_terminal(&self, _: &IssuedCredit, _: &TurnDispatchOutcome) {}
    }
    let failed = || PlaneScript::Settle {
        capture: Box::new(ChatCapture {
            failure: Some(DispatchFailure::Transport {
                kind: ErrorKind::Http,
                status: Some(429),
            }),
            ..Default::default()
        }),
        prompt_tokens: 1,
        cached_prompt_tokens: None,
        completion_tokens: 1,
    };
    let mut script = if refuse_retry {
        vec![failed()]
    } else {
        vec![
            failed(),
            failed(),
            PlaneScript::Settle {
                capture: settled_capture(),
                prompt_tokens: 1,
                cached_prompt_tokens: None,
                completion_tokens: 1,
            },
        ]
    };
    if has_child {
        assert!(!refuse_retry);
        script.insert(
            0,
            PlaneScript::Settle {
                capture: settled_capture(),
                prompt_tokens: 1,
                cached_prompt_tokens: None,
                completion_tokens: 1,
            },
        );
    }
    let clock = Rc::new(SimClock::new());
    let dispatcher = ScriptedPlaneDispatcher::new(clock.clone(), script);
    let runtime = aiperf_engine::kernel::native_measurement::native_scheduled_runtime(
        clock.clone(),
        clock.now_ns(),
        dispatcher.clone(),
        StopConfig {
            expected_num_sessions: Some(1),
            ..Default::default()
        },
        true,
        aiperf_workloads::timing::cancellation::Phase::Profiling,
    );
    let session_numbers = Rc::new(RefCell::new(Vec::new()));
    if has_child {
        struct SessionNumbers {
            runtime: std::rc::Weak<ScheduledRuntime>,
            numbers: Rc<RefCell<Vec<u64>>>,
        }
        impl TurnLifecycleObserver for SessionNumbers {
            fn on_issue(&self, _: &TurnToSend) -> bool {
                true
            }
            fn on_first_token(&self, _: Uuid) {}
            fn on_terminal(&self, _: &IssuedCredit, _: &TurnDispatchOutcome) {
                self.numbers.borrow_mut().push(
                    self.runtime
                        .upgrade()
                        .unwrap()
                        .last_session_number()
                        .unwrap(),
                );
            }
        }
        runtime.set_turn_lifecycle_observer(Rc::new(SessionNumbers {
            runtime: Rc::downgrade(&runtime),
            numbers: session_numbers.clone(),
        }));
        runtime.configure_ancillary(
            None,
            Some(Box::new(
                aiperf_workloads::timing::RoundRobinUrlSelector::new(vec![
                    "first".into(),
                    "second".into(),
                ])
                .unwrap(),
            )),
        );
    } else if refuse_retry {
        runtime.set_turn_lifecycle_observer(Rc::new(RefuseRetry(std::cell::Cell::new(0))));
    }
    drive_sim_body(clock.clone(), async {
        // One logical call, matching the native profile model_calls=1 plan.
        let root_guard = runtime.open_session(NonZeroU32::new(1).unwrap()).unwrap();
        let phase = CancelLatch::new();
        let cancel = SessionCancel::profile(&phase);
        let child_guard = if has_child {
            let client = ScheduledModelClient::new(
                runtime.clone(),
                &root_guard,
                cancel.clone(),
                target(),
                NonZeroU32::new(1 << 20).unwrap(),
                NonZeroU32::new(8 * 1024 * 1024).unwrap(),
                NonZeroU32::new(32),
            );
            client.set_retry_policy(aiperf_core::model::agent::spec::ModelRetryPolicy {
                max_attempts: NonZeroU32::new(3).unwrap(),
                seed: 7,
            });
            assert!(matches!(
                client.call(&call(0), &history()).await,
                ModelCallOutcome::Completed { .. }
            ));
            Some(
                runtime
                    .open_child_session(
                        NonZeroU32::new(1).unwrap(),
                        aiperf_workloads::scheduling::session::SessionLineage {
                            parent_correlation_id: root_guard.id().to_owned(),
                            root_correlation_id: root_guard.id().to_owned(),
                            agent_depth: 1,
                        },
                    )
                    .unwrap(),
            )
        } else {
            None
        };
        let guard = child_guard.as_ref().unwrap_or(&root_guard);
        let outcome = {
            let client = ScheduledModelClient::new(
                runtime.clone(),
                guard,
                cancel.clone(),
                target(),
                NonZeroU32::new(1 << 20).unwrap(),
                NonZeroU32::new(8 * 1024 * 1024).unwrap(),
                NonZeroU32::new(32),
            );
            client.set_retry_policy(aiperf_core::model::agent::spec::ModelRetryPolicy {
                max_attempts: NonZeroU32::new(3).unwrap(),
                seed: 7,
            });
            client.set_deadline(Some(ClockDeadline::start(clock.clone(), 30_000_000_000)));
            client.call(&call(0), &history()).await
        };
        let planned = guard.planned().get();
        let child_retired = if let Some(child) = child_guard {
            child.close(SessionEnd::Finished).await.is_ok()
        } else {
            true
        };
        let retired = root_guard.close(SessionEnd::Finished).await.is_ok() && child_retired;
        ProfileRetryCounterResult {
            outcome,
            planned,
            retired,
            dispatched: dispatcher.bodies.borrow().len(),
            retire_errors: runtime.session_retire_errors(),
            can_continue_after_retirement: runtime.can_issue(false),
            url_indices: dispatcher.url_indices.borrow().clone(),
            session_numbers: session_numbers.borrow().clone(),
        }
    })
}

#[test]
fn profile_session_count_retry_past_initial_reservation_keeps_one_logical_call() {
    let result = drive_profile_retry_counter(false);
    assert!(matches!(result.outcome, ModelCallOutcome::Completed { .. }));
    assert_eq!(result.dispatched, 3);
    assert_eq!(
        result.planned, 3,
        "only the two physical retries extend the plan"
    );
    assert!(result.retired);
    assert_eq!(result.retire_errors, 0);
    assert!(
        !result.can_continue_after_retirement,
        "the completed root owes no reserved turns"
    );
}

#[test]
fn profile_session_count_refused_retry_rolls_back_unissued_padding() {
    let result = drive_profile_retry_counter(true);
    assert!(matches!(
        result.outcome,
        ModelCallOutcome::Failed {
            class: ProviderFailureClass::RateLimitExhausted,
        }
    ));
    assert_eq!(result.dispatched, 1);
    assert_eq!(
        result.planned, 1,
        "a refused try reserves no extra wire slot"
    );
    assert!(result.retired);
    assert_eq!(result.retire_errors, 0);
    assert!(
        !result.can_continue_after_retirement,
        "refusal must release its global reservation"
    );
}

#[test]
fn profile_session_count_child_retries_do_not_extend_root_reservations() {
    let result = drive_profile_retry_counter_with_child(false, true);
    assert!(matches!(result.outcome, ModelCallOutcome::Completed { .. }));
    assert_eq!(
        result.dispatched, 4,
        "one root request and three child tries"
    );
    assert_eq!(
        result.planned, 3,
        "only the two physical retries extend the plan"
    );
    assert!(result.retired);
    assert_eq!(result.retire_errors, 0);
    assert!(
        !result.can_continue_after_retirement,
        "children must not leave root reservations"
    );
}

#[test]
fn child_retry_keeps_the_selected_endpoint_until_guard_retirement() {
    let result = drive_profile_retry_counter_with_child(false, true);
    assert!(matches!(result.outcome, ModelCallOutcome::Completed { .. }));
    assert_eq!(result.url_indices, vec![Some(0), Some(1), Some(1), Some(1)]);
    assert!(result.retired);
    assert!(!result.can_continue_after_retirement);
}

#[test]
fn child_retry_keeps_one_session_number_for_every_physical_try() {
    let result = drive_profile_retry_counter_with_child(false, true);
    assert_eq!(result.session_numbers.len(), 4);
    assert_ne!(result.session_numbers[0], result.session_numbers[1]);
    assert_eq!(result.session_numbers[1], result.session_numbers[2]);
    assert_eq!(result.session_numbers[2], result.session_numbers[3]);
    assert!(result.retired);
    assert!(!result.can_continue_after_retirement);
}

#[test]
fn settled_with_capture_failure_maps_typed_failure() {
    let (outcome, _) = drive_client_call(
        Rc::new(SimClock::new()),
        vec![PlaneScript::Settle {
            capture: Box::new(ChatCapture {
                failure: Some(DispatchFailure::Transport {
                    kind: ErrorKind::Http,
                    status: Some(404),
                }),
                ..ChatCapture::default()
            }),
            prompt_tokens: 1,
            cached_prompt_tokens: None,
            completion_tokens: 1,
        }],
        |_| {},
        |_, _| {},
    );
    assert!(matches!(
        outcome,
        ModelCallOutcome::Failed {
            class: ProviderFailureClass::ModelNotFound
        }
    ));
}

#[test]
fn settled_completed_carries_usage_and_record_linkage() {
    let (outcome, dispatcher) = drive_client_call(
        Rc::new(SimClock::new()),
        vec![PlaneScript::Settle {
            capture: settled_capture(),
            prompt_tokens: 11,
            cached_prompt_tokens: None,
            completion_tokens: 7,
        }],
        |_| {},
        |_, _| {},
    );
    match outcome {
        ModelCallOutcome::Completed {
            usage,
            record_uuid,
            message,
            finish,
            ..
        } => {
            assert_eq!(usage.prompt_tokens, 11);
            assert_eq!(usage.cached_prompt_tokens, 0);
            assert_eq!(usage.uncached_prompt_tokens(), 11);
            assert_eq!(usage.completion_tokens, 7);
            assert_ne!(record_uuid, Uuid::nil(), "the record uuid is linked");
            assert_eq!(finish, FinishReason::ToolCalls);
            assert_eq!(message.tool_calls.len(), 1);
        }
        other => panic!("expected Completed, got {other:?}"),
    }
    // The envelope the plane received carries model and stream (claim 2's
    // client-side half; the wire-level equality proof is the eval e2e).
    let bodies = dispatcher.bodies.borrow();
    assert_eq!(bodies.len(), 1);
    assert_eq!(bodies[0]["model"], json!("mock"));
    assert_eq!(bodies[0]["stream"], json!(true));
}

#[test]
fn merged_stream_override_aligns_agent_body_and_dispatch_framing() {
    for (configured, authored, expected) in [
        (true, Some(false), false),
        (false, Some(true), true),
        (true, None, true),
        (false, None, false),
    ] {
        let case = format!("configured={configured}, authored={authored:?}");
        let clock = Rc::new(SimClock::new());
        let dispatcher = ScriptedPlaneDispatcher::new(
            clock.clone(),
            vec![
                PlaneScript::Settle {
                    capture: settled_capture(),
                    prompt_tokens: 1,
                    cached_prompt_tokens: None,
                    completion_tokens: 1,
                },
                PlaneScript::Settle {
                    capture: submit_capture(),
                    prompt_tokens: 1,
                    cached_prompt_tokens: None,
                    completion_tokens: 1,
                },
            ],
        );
        let runtime = fake_runtime(dispatcher.clone(), clock.clone());
        let extra = authored
            .map(|stream| serde_json::Map::from_iter([("stream".to_owned(), Value::Bool(stream))]));
        let runner = AgentSessionRunner::over_phase_runtime(
            runtime,
            Rc::new(TrajectoryStore::in_memory_off()),
            SessionEnvelope {
                streaming: configured,
                uses_codex_instructions: false,
                secret_values: Default::default(),
                request_headers: aiperf_core::model::exchange::headers::HeaderList::new(),
                model: "mock".into(),
                use_legacy_max_tokens: false,
                continuous_usage: false,
                extra,
            },
        );
        let run_case = case.clone();
        let driven = drive_sim(clock, move |_| async move {
            let task = AgentTask {
                task_id: "stream-framing".into(),
                instruction: "task".into(),
                endpoint: endpoint(),
            };
            let trial_dir = tempfile::tempdir().expect("attempt dir");
            let mut spec = presets::echo_spec(4, "task").expect("echo spec");
            Arc::make_mut(&mut spec).trajectory = TrajectoryMode::Off;
            let result = runner
                .run(
                    AgentSessionRequest {
                        trajectory_metadata: None,
                        spec,
                        task: &task,
                        tools: Some(Rc::new(presets::EchoToolDispatcher::new(
                            Bytes::from_static(b"{}"),
                        ))),
                        cancel: SessionCancel::eval(),
                        allowance: None,
                    },
                    trial_dir.path(),
                )
                .await;
            assert!(
                matches!(stopped(result).stop, AgentStopReason::Submitted),
                "{run_case}"
            );
        });
        assert!(!driven.deadlocked, "{case}");

        let bodies = dispatcher.bodies.borrow();
        let streaming_modes = dispatcher.streaming_modes.borrow();
        assert_eq!(bodies.len(), 2, "{case}");
        assert_eq!(streaming_modes.len(), 2, "{case}");
        for (body, streaming) in bodies.iter().zip(streaming_modes.iter()) {
            assert_eq!(body["stream"], Value::Bool(expected), "{case}");
            assert_eq!(*streaming, expected, "{case}");
            assert_eq!(body.get("stream_options").is_some(), expected, "{case}");
        }
    }
}

#[test]
fn settled_completed_preserves_present_absent_and_saturated_cached_usage() {
    for (prompt, cached, expected_cached) in [
        (11, None, 0),
        (11, Some(0), 0),
        (11, Some(6), 6),
        (
            u64::from(u32::MAX) + 2,
            Some(u64::from(u32::MAX) + 1),
            u32::MAX,
        ),
    ] {
        let (outcome, _) = drive_client_call(
            Rc::new(SimClock::new()),
            vec![PlaneScript::Settle {
                capture: settled_capture(),
                prompt_tokens: prompt,
                cached_prompt_tokens: cached,
                completion_tokens: 0,
            }],
            |_| {},
            |_, _| {},
        );
        let ModelCallOutcome::Completed { usage, .. } = outcome else {
            panic!("expected completed cache-usage fixture");
        };
        let expected_prompt = u32::try_from(prompt).unwrap_or(u32::MAX);
        assert_eq!(usage.prompt_tokens, expected_prompt);
        assert_eq!(usage.cached_prompt_tokens, expected_cached);
        assert_eq!(
            usage.uncached_prompt_tokens(),
            expected_prompt.saturating_sub(expected_cached)
        );
    }
}

/// The cancelled-dispatch row: the abort token fired mid-dispatch settles the
/// turn Canceled, and the client names the latch's source.
#[test]
fn cancelled_dispatch_names_the_abort_source() {
    let (outcome, _) = drive_client_call(
        Rc::new(SimClock::new()),
        vec![PlaneScript::ParkUntilCancelled],
        |_| {},
        |dispatcher, cancel| {
            // Entry is acknowledged before the token fires: this covers an
            // in-flight dispatch, not a call refused by pre-cancellation.
            assert_eq!(dispatcher.bodies.borrow().len(), 1);
            assert!(dispatcher.script.borrow().is_empty());
            cancel.abort.fire(CancelSource::Operator);
        },
    );
    assert!(matches!(
        outcome,
        ModelCallOutcome::Cancelled {
            source: CancelSource::Operator
        }
    ));
}

// --------------------------------------------------------------------------
// Claim 3: the wall-limit stop on the fake plane under SimClock.
// --------------------------------------------------------------------------

#[test]
fn wall_limit_stop_is_limit_wall_time() {
    let clock = Rc::new(SimClock::new());
    let dispatcher =
        ScriptedPlaneDispatcher::new(clock.clone(), vec![PlaneScript::ParkUntilCancelled]);
    let runtime = fake_runtime(dispatcher, clock.clone());
    let mut spec = (*presets::echo_spec(4, "task").expect("echo spec")).clone();
    spec.limits.wall_time_ns = NonZeroU64::new(1_000_000_000);
    let outcome = drive_sim(clock, move |_| {
        let runtime = runtime.clone();
        async move {
            let guard = runtime.open_session(NonZeroU32::new(4).unwrap()).unwrap();
            let cancel = SessionCancel::eval();
            let outcome = {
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
                    seed: 7,
                });
                let tools = presets::EchoToolDispatcher::new(Bytes::from_static(b"{}"));
                let runner = AgentRunner::new(
                    runtime.clock().clone(),
                    &client,
                    Some(&tools),
                    TrajectorySink::memory(),
                    cancel,
                );
                runner.run(open_machine(Arc::new(spec))).await
            };
            let _ = guard.close(SessionEnd::Cancelled).await;
            let outcome = stopped(outcome);
            assert_eq!(
                outcome.stop,
                AgentStopReason::Limit {
                    limit: AgentLimitKind::WallTime
                },
                "the wall deadline fires abort and the settled cancellation is the wall limit"
            );
        }
    });
    assert!(!outcome.deadlocked, "the drive must not deadlock");
}

// --------------------------------------------------------------------------
// Claim 3: the typed failure table end to end through the real
// TrialRequestPlane over a scripted loopback HTTP server.
// --------------------------------------------------------------------------

/// Serve `count` requests on an ephemeral loopback port, answering each with
/// the scripted status and body. Returns the base URL and the server thread.
fn spawn_status_server(
    status: u16,
    body: &'static [u8],
    count: usize,
) -> (String, thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind status server");
    let address = listener.local_addr().expect("status server address");
    let reason = match status {
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        429 => "Too Many Requests",
        _ => "Internal Server Error",
    };
    let server = thread::spawn(move || {
        for _ in 0..count {
            let (mut stream, _) = listener.accept().expect("accept status request");
            let _ = read_http_request(&mut stream);
            let response = format!(
                // These are terminal failure-table fixtures, not retry-loop
                // scripts: malformed Retry-After explicitly refuses retry.
                "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nRetry-After: unparseable\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            stream
                .write_all(response.as_bytes())
                .expect("write status response headers");
            stream.write_all(body).expect("write status response body");
        }
    });
    (format!("http://{address}"), server)
}

/// Read one complete HTTP request, draining its `Content-Length` body so the
/// reply never races unread bytes (an early close would reset the
/// connection), and return its header block.
fn read_http_request(stream: &mut std::net::TcpStream) -> String {
    let mut request = Vec::new();
    let mut chunk = [0_u8; 8192];
    let header_end = loop {
        if let Some(end) = request.windows(4).position(|window| window == b"\r\n\r\n") {
            break end;
        }
        let read = stream.read(&mut chunk).expect("read the request headers");
        assert!(read > 0, "the request closed before its headers ended");
        request.extend_from_slice(&chunk[..read]);
    };
    let headers = String::from_utf8_lossy(&request[..header_end]).into_owned();
    let body_len = headers
        .lines()
        .filter_map(|line| line.split_once(':'))
        .find(|(name, _)| name.trim().eq_ignore_ascii_case("content-length"))
        .map_or(0, |(_, value)| {
            value.trim().parse::<usize>().expect("a numeric length")
        });
    while request.len() < header_end + 4 + body_len {
        let read = stream.read(&mut chunk).expect("read the request body");
        assert!(read > 0, "the request closed before its body ended");
        request.extend_from_slice(&chunk[..read]);
    }
    headers
}

/// Harbor c3cc0d2 consumes normalized completion messages.
/// Exercise that shape through the real native tool loop and raw capture owner.
#[test]
fn nonstreaming_native_tool_loop_preserves_model_usage_and_exact_raw_json() {
    assert_nonstreaming_native_capture(true, None, false, JsonFixturePadding::None);
}

#[test]
fn nonstreaming_model_processing_is_independent_of_raw_capture_retention() {
    for raw_capture in [false, true] {
        assert_nonstreaming_native_capture(raw_capture, None, false, JsonFixturePadding::None);
    }
}

#[test]
fn nonstreaming_explicit_response_allocation_override_reaches_the_actual_consumer() {
    for raw_capture in [false, true] {
        assert_nonstreaming_native_capture(
            raw_capture,
            NonZeroU32::new(128),
            false,
            JsonFixturePadding::None,
        );
        assert_nonstreaming_native_capture(
            raw_capture,
            NonZeroU32::new(4096),
            false,
            JsonFixturePadding::None,
        );
    }
}

#[test]
fn nonstreaming_native_defaults_and_authored_stream_options_follow_the_json_contract() {
    for raw_capture in [false, true] {
        assert_nonstreaming_native_capture(raw_capture, None, true, JsonFixturePadding::None);
    }
}

#[test]
fn nonstreaming_metadata_exceeds_raw_budget_without_changing_the_native_tool_loop() {
    for raw_capture in [false, true] {
        assert_nonstreaming_native_capture(
            raw_capture,
            NonZeroU32::new(4096),
            true,
            JsonFixturePadding::Metadata,
        );
    }
}

#[test]
fn nonstreaming_modeled_content_still_enforces_the_authored_semantic_budget() {
    for raw_capture in [false, true] {
        assert_nonstreaming_native_capture(
            raw_capture,
            NonZeroU32::new(4096),
            false,
            JsonFixturePadding::Content,
        );
    }
}

#[test]
fn nonstreaming_malformed_ignored_metadata_is_a_model_format_failure() {
    for raw_capture in [false, true] {
        assert_nonstreaming_native_capture(
            raw_capture,
            NonZeroU32::new(4096),
            false,
            JsonFixturePadding::MalformedMetadata,
        );
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum JsonFixturePadding {
    None,
    Metadata,
    Content,
    MalformedMetadata,
}

fn assert_nonstreaming_native_capture(
    raw_capture: bool,
    allocation_bytes: Option<NonZeroU32>,
    defaulted_fields: bool,
    padding: JsonFixturePadding,
) {
    let padded_metadata = padding == JsonFixturePadding::Metadata;
    let mut bodies: Vec<Vec<u8>> = ["echo", "submit"].into_iter().map(|tool| {
        serde_json::to_vec(&json!({
            "id":format!("response-{tool}"), "object":"chat.completion", "model":"actual-provider-model",
            "choices":[{"index":0,"message":{"role":"assistant","content":null,
                "tool_calls":[{"id":format!("call-{tool}"),"type":"function",
                    "function":{"name":tool,"arguments":"{}"}}]},"finish_reason":"tool_calls"}],
            "usage":{"prompt_tokens":2,"completion_tokens":3,"total_tokens":5}
        })).unwrap()
    }).collect();
    if defaulted_fields {
        for body in &mut bodies {
            let mut value: Value = serde_json::from_slice(body).unwrap();
            value["object"] = json!({"provider":"ignored discriminator"});
            value["choices"][0]["index"] = json!(1);
            if value["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "echo" {
                value["choices"][0]
                    .as_object_mut()
                    .unwrap()
                    .remove("finish_reason");
            } else {
                value["choices"][0]["finish_reason"] = Value::Null;
            }
            value["choices"].as_array_mut().unwrap().push(json!({
                "index":9,"message":{"role":"assistant","content":"unused choice"},"finish_reason":"stop"
            }));
            value["choices"][0]["message"]
                .as_object_mut()
                .unwrap()
                .remove("role");
            *body = serde_json::to_vec(&value).unwrap();
        }
    }
    if padded_metadata {
        for body in &mut bodies {
            let mut value: Value = serde_json::from_slice(body).unwrap();
            value["provider_metadata"] = json!({"unused":[{"nested":"metadata".repeat(4096)}]});
            value
                .as_object_mut()
                .unwrap()
                .insert("unknown".repeat(1024), json!("ignored"));
            *body = serde_json::to_vec(&value).unwrap();
            assert!(body.len() > 4096);
        }
    }
    if padding == JsonFixturePadding::Content {
        for body in &mut bodies {
            let mut value: Value = serde_json::from_slice(body).unwrap();
            value["choices"][0]["message"]["content"] = json!("x".repeat(8192));
            *body = serde_json::to_vec(&value).unwrap();
        }
    }
    if padding == JsonFixturePadding::MalformedMetadata {
        for body in &mut bodies {
            assert_eq!(body.pop(), Some(b'}'));
            body.extend_from_slice(b",\"unused\":[0,]}");
        }
    }
    // Select deliberate insufficient/sufficient semantic envelopes, independently
    // of metadata wire length. Modeled oversized content and invalid grammar fail.
    let fits = !matches!(
        padding,
        JsonFixturePadding::Content | JsonFixturePadding::MalformedMetadata
    ) && allocation_bytes.is_none_or(|limit| limit.get() >= 4096);
    let sent_bodies = if fits {
        bodies.clone()
    } else {
        vec![bodies[0].clone()]
    };
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let server = thread::spawn(move || {
        for body in sent_bodies {
            let (mut stream, _) = listener.accept().unwrap();
            read_http_request(&mut stream);
            if padded_metadata {
                write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n").unwrap();
                for chunk in body.chunks(37) {
                    write!(stream, "{:x}\r\n", chunk.len()).unwrap();
                    stream.write_all(chunk).unwrap();
                    stream.write_all(b"\r\n").unwrap();
                }
                stream.write_all(b"0\r\n\r\n").unwrap();
            } else {
                write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len()).unwrap();
                let sent = stream.write_all(&body);
                if fits {
                    sent.unwrap();
                }
            }
        }
    });
    tokio::task::LocalSet::new().block_on(
        &tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap(),
        async {
            let mut profile = prepared_profile(
                json!({"urls":[format!("http://{address}/v1")],"streaming":false}),
            );
            profile.model = "provider/org/verbatim".into();
            if defaulted_fields {
                profile.profile.config.extra.get_or_insert_default().insert(
                    "stream_options".into(),
                    json!({"include_usage":true,"continuous_usage_stats":true}),
                );
            }
            let clock = RealClock::new();
            let (metadata, playback) =
                aiperf_engine::phase::agent::playback::capture_native_playback(clock.now_ns());
            let plane = TrialRequestPlane::open(
                &profile,
                clock.clone(),
                raw_capture,
                None,
                identity_scope(),
            )
            .unwrap();
            let runner = plane.session_runner(Rc::new(TrajectoryStore::new()));
            let task = AgentTask {
                task_id: "json".into(),
                instruction: "task".into(),
                endpoint: plane.endpoint().clone(),
            };
            let dir = tempfile::tempdir().unwrap();
            let mut spec = presets::echo_spec(4, "task").unwrap();
            let spec_mut = Arc::make_mut(&mut spec);
            if let Some(bytes) = allocation_bytes {
                spec_mut.limits.max_response_bytes = bytes;
            }
            spec_mut.model_retry.max_attempts = NonZeroU32::MIN;
            let outcome = runner
                .run(
                    AgentSessionRequest {
                        trajectory_metadata: Some(metadata),
                        spec,
                        task: &task,
                        tools: Some(Rc::new(presets::EchoToolDispatcher::new(
                            Bytes::from_static(b"{}"),
                        ))),
                        cancel: SessionCancel::eval(),
                        allowance: None,
                    },
                    dir.path(),
                )
                .await;
            let outcome = stopped(outcome);
            let native_capture = playback.close(outcome.trajectory.as_ref()).await.unwrap();
            let native_capture = native_capture
                .finalize(
                    clock.now_ns(),
                    aiperf_results::playback::bundle::PlaybackOutcomeAxes {
                        result_state: if fits { "completed" } else { "failed" }.to_owned(),
                        integrity_state: "pending".to_owned(),
                        comparability: false,
                    },
                    "session_settled",
                )
                .unwrap();
            let native_rows = native_capture.events();
            use aiperf_results::playback::bundle::EventDetail;
            assert_eq!(
                native_rows
                    .iter()
                    .filter(|row| matches!(row.detail, EventDetail::ModelCallTerminal(_)))
                    .count(),
                if fits {
                    2
                } else if padding == JsonFixturePadding::MalformedMetadata {
                    1
                } else {
                    // Response-budget overflow stops the native agent without
                    // emitting a model terminal; playback must not invent one.
                    0
                }
            );
            if fits {
                assert!(
                    native_rows
                        .iter()
                        .any(|row| matches!(row.detail, EventDetail::ToolTerminal(_)))
                );
            }
            assert!(!native_rows.iter().any(|row| matches!(
                row.detail,
                EventDetail::VerifierTerminal(_)
                    | EventDetail::ScoreSelected(_)
                    | EventDetail::ToolStarted(_)
            )));
            for row in native_rows {
                if let EventDetail::ModelCallTerminal(detail) = &row.detail {
                    assert_eq!(
                        (detail.input_tokens, detail.output_tokens, detail.elapsed_ns),
                        (None, None, None)
                    );
                }
            }
            if fits {
                assert_eq!(outcome.counters.uncached_input_tokens, 4);
                assert_eq!(outcome.counters.cached_input_tokens, 0);
                assert_eq!(outcome.counters.output_tokens, 6);
                assert_eq!(outcome.counters.total_tokens(), 10);
            }
            let stop = outcome.stop;
            assert_eq!(
                stop,
                if fits {
                    AgentStopReason::Submitted
                } else {
                    AgentStopReason::ProviderFailed {
                        class: ProviderFailureClass::Malformed,
                    }
                }
            );
            let finished = plane.finish("eval").await.unwrap();
            assert_eq!(finished.records.len(), if fits { 2 } else { 1 });
            for record in &finished.records {
                assert_eq!(record.ingest.first_token_ns, None);
                assert_eq!(record.ingest.second_token_ns, None);
                assert!(record.ingest.gaps_ns.is_empty());
            }
            if !raw_capture {
                assert!(finished.records.iter().all(|record| record.raw.is_none()));
                return;
            }
            if padding == JsonFixturePadding::MalformedMetadata {
                let raw = finished.records[0].raw.as_ref().unwrap();
                let [aiperf_core::model::exchange::measure::Response::Text(response)] =
                    raw.record.responses.as_slice()
                else {
                    panic!("malformed observed wire bytes must remain raw evidence")
                };
                assert_eq!(response.body.as_ref(), bodies[0].as_slice());
                return;
            }
            if !fits {
                assert!(
                    finished.records[0]
                        .raw
                        .as_ref()
                        .unwrap()
                        .record
                        .responses
                        .is_empty()
                );
                return;
            }
            if padded_metadata {
                for record in &finished.records {
                    let raw = record.raw.as_ref().expect("raw capture remains enabled");
                    assert!(raw.request_payload.is_empty());
                    assert!(raw.record.raw_omitted_due_to_resource_limit);
                    assert!(
                        raw.record.responses.is_empty(),
                        "neither partial wire bytes nor semantic replacement is raw evidence"
                    );
                }
                let directory = tempfile::tempdir().unwrap();
                let path = directory.path().join("raw.jsonl");
                aiperf_results::records::writers::write_raw_records_jsonl(
                    &path,
                    &finished.records,
                    aiperf_core::model::report::profile_contract::ProfileArtifactContract::Native,
                    &aiperf_results::records::OutputsWallClock::Virtual,
                )
                .unwrap();
                let text = std::fs::read_to_string(path).unwrap();
                let rows: Vec<Value> = text
                    .lines()
                    .map(|line| serde_json::from_str(line).unwrap())
                    .collect();
                assert_eq!(rows.len(), finished.records.len());
                for row in rows {
                    assert_eq!(
                        row["payload_omission_reason"],
                        "raw_capture_resource_exhausted"
                    );
                    assert!(row.get("payload").is_none());
                    assert_eq!(row["responses"], json!([]));
                }
                return;
            }
            for (record, expected) in finished.records.iter().zip(&bodies) {
                let raw = record
                    .raw
                    .as_ref()
                    .expect("raw capture remains enabled for JSON");
                let request: Value = serde_json::from_slice(&raw.request_payload).unwrap();
                assert_eq!(request["stream"], false);
                assert_eq!(request["model"], "provider/org/verbatim");
                // A non-streaming request omits `stream_options` even when the
                // profile authors one (the agent-workload design).
                assert!(request.get("stream_options").is_none());
                let [aiperf_core::model::exchange::measure::Response::Text(response)] =
                    raw.record.responses.as_slice()
                else {
                    panic!("ordinary JSON response retained")
                };
                assert_eq!(response.body.as_ref(), expected.as_slice());
            }
            let second: Value =
                serde_json::from_slice(&finished.records[1].raw.as_ref().unwrap().request_payload)
                    .unwrap();
            assert!(
                second["messages"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|message| message["role"] == "tool"
                        && message["tool_call_id"] == "call-echo")
            );
        },
    );
    server.join().unwrap();
}

/// Run one agent session over the real HTTP request plane against the
/// scripted server and return the terminal stop plus the trial's record
/// count.
fn run_agent_over_http(
    base_url: &str,
    patch: impl FnOnce(&mut AgentSpec),
) -> (AgentStopReason, usize) {
    run_agent_with_profile(prepared_http_profile(base_url), patch)
}

/// Run one agent session over the real HTTP request plane bound to `profile`
/// and return the terminal stop plus the trial's record count.
fn run_agent_with_profile(
    profile: PreparedEndpointProfile,
    patch: impl FnOnce(&mut AgentSpec),
) -> (AgentStopReason, usize) {
    tokio::task::LocalSet::new().block_on(
        &tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("test runtime"),
        async {
            let clock: Rc<dyn Clock> = RealClock::new();
            // These behavior proofs never enable the raw-capture lane; the
            // lane's own proof lives in `agent::plane`'s tests.
            let plane = TrialRequestPlane::open(&profile, clock, false, None, identity_scope())
                .expect("open the plane");
            let trajectories = Rc::new(TrajectoryStore::new());
            let runner = plane.session_runner(trajectories);
            let mut spec = (*presets::echo_spec(4, "task").expect("echo spec")).clone();
            patch(&mut spec);
            let task = AgentTask {
                task_id: "instruction".to_owned(),
                instruction: "task".to_owned(),
                endpoint: plane.endpoint().clone(),
            };
            let trial_dir = tempfile::tempdir().expect("attempt dir");
            let outcome = runner
                .run(
                    AgentSessionRequest {
                        trajectory_metadata: None,
                        spec: Arc::new(spec),
                        task: &task,
                        tools: Some(Rc::new(presets::EchoToolDispatcher::new(
                            Bytes::from_static(b"{}"),
                        ))),
                        cancel: SessionCancel::eval(),
                        allowance: None,
                    },
                    trial_dir.path(),
                )
                .await;
            let finished = plane.finish("eval").await.expect("finish the plane");
            // Eval sessions never surface the profile-only transient arm.
            (stopped(outcome).stop, finished.records.len())
        },
    )
}

/// The prepared HTTP chat profile for the loopback server.
fn prepared_http_profile(base_url: &str) -> PreparedEndpointProfile {
    prepared_profile(json!({
        "type": "chat",
        "urls": [format!("{base_url}/v1")],
        "streaming": true,
    }))
}

/// Validate and prepare one authored endpoint object as the eval worker does.
fn prepared_profile(endpoint: Value) -> PreparedEndpointProfile {
    prepared_profile_typed("chat", endpoint)
}

fn prepared_profile_typed(endpoint_type: &str, endpoint: Value) -> PreparedEndpointProfile {
    // The strict endpoint wire requires every materialized member; fixtures
    // author a partial object over the endpoint owner's declared defaults.
    let mut endpoint_value = serde_json::to_value(
        aiperf_core::config::model::endpoint::Endpoint::materialized(endpoint_type, Vec::new()),
    )
    .expect("the materialized endpoint encodes");
    endpoint_value
        .as_object_mut()
        .expect("endpoint object")
        .extend(endpoint.as_object().expect("endpoint object").clone());
    let run = aiperf_core::config::model::BenchmarkRun {
        benchmark_id: "test".to_owned(),
        artifact_dir: std::path::PathBuf::new(),
        cfg: aiperf_core::config::model::BenchmarkConfig {
            endpoint: Some(
                serde_json::from_value(endpoint_value).expect("the endpoint profile decodes"),
            ),
            ..Default::default()
        },
        cli_command: None,
        label: "test".to_owned(),
        random_seed: None,
        planned_replay_traces: Default::default(),
        authored_corpus_bounds: None,
        sweep_id: None,
        trial: 0,
        variation: None,
        variables: Default::default(),
    };
    let endpoints = aiperf_core::endpoints::EndpointRegistry::builtin().expect("builtin registry");
    let validated =
        aiperf_core::endpoints::profile_validation::validate_endpoint_profiles_v2(&run, &endpoints)
            .expect("the loopback profile validates")
            .into_iter()
            .next()
            .expect("one validated profile");
    PreparedEndpointProfile {
        profile: validated,
        model: "mock".to_owned(),
    }
}

/// Serve one request on an ephemeral loopback port, hand its raw header block
/// to the test, and answer 401 (the gateway's reply to a request without a
/// credential). Returns the base URL, the header receiver and the thread.
fn spawn_header_capture_server() -> (
    String,
    std::sync::mpsc::Receiver<String>,
    thread::JoinHandle<()>,
) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind capture server");
    let address = listener.local_addr().expect("capture server address");
    let (sender, receiver) = std::sync::mpsc::channel();
    let server = thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept the model call");
        sender
            .send(read_http_request(&mut stream))
            .expect("hand the header block to the test");
        let body = br#"{"error":"no credential"}"#;
        let response = format!(
            "HTTP/1.1 401 Unauthorized\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        );
        stream
            .write_all(response.as_bytes())
            .expect("write capture response headers");
        stream.write_all(body).expect("write capture response body");
    });
    (format!("http://{address}"), receiver, server)
}

/// An agent model call carries its prepared endpoint's own headers: the
/// `api_key`-derived bearer credential and the profile's authored headers,
/// exactly as a materialized dataset request on the same profile does
/// (authored turns were sent with an empty header map).
#[test]
fn agent_model_call_sends_the_prepared_endpoint_headers() {
    let (url, headers, server) = spawn_header_capture_server();
    let profile = prepared_profile(json!({
        "type": "chat",
        "urls": [format!("{url}/v1")],
        "streaming": true,
        "api_key": "sk-request-plane-probe",
        "headers": {"X-Authored-Header": "authored-value"},
    }));
    let expected = profile
        .profile
        .resolve_endpoint_headers(&aiperf_core::endpoints::EndpointRegistry::builtin().unwrap())
        .expect("the profile's prepared headers");
    assert_eq!(
        expected.get("Authorization").map(String::as_str),
        Some("Bearer sk-request-plane-probe"),
        "the prepared endpoint derives the bearer credential: {:?}",
        expected.keys().collect::<Vec<_>>()
    );
    let (stop, records) = run_agent_with_profile(profile, |_| {});
    let sent = headers.recv().expect("the model call reached the server");
    server.join().expect("the server served the model call");
    let sent: std::collections::BTreeMap<String, String> = sent
        .lines()
        .skip(1)
        .filter_map(|line| line.split_once(':'))
        .map(|(name, value)| (name.trim().to_ascii_lowercase(), value.trim().to_owned()))
        .collect();
    assert_eq!(
        sent.get("x-authored-header").map(String::as_str),
        Some("authored-value"),
        "the profile's authored header reaches the wire"
    );
    for (name, value) in &expected {
        assert_eq!(
            sent.get(&name.to_ascii_lowercase()),
            Some(value),
            "the model call carries the prepared endpoint header {name:?}; sent names: {:?}",
            sent.keys().collect::<Vec<_>>()
        );
    }
    assert_eq!(
        stop,
        AgentStopReason::ProviderFailed {
            class: ProviderFailureClass::Auth
        },
        "the scripted 401 still maps to the auth class"
    );
    assert_eq!(records, 1, "the one model call is recorded");
}

/// The scripted terminal statuses map to their provider classes, and the
/// errored request is recorded (counted in the trial's records).
#[test]
fn http_status_failures_map_to_provider_classes() {
    for (status, class) in [
        (401u16, ProviderFailureClass::Auth),
        (404, ProviderFailureClass::ModelNotFound),
        (429, ProviderFailureClass::RateLimitExhausted),
        (500, ProviderFailureClass::Unavailable),
    ] {
        let (url, server) = spawn_status_server(status, br#"{"error":"scripted"}"#, 1);
        let (stop, records) = run_agent_over_http(&url, |_| {});
        assert_eq!(
            stop,
            AgentStopReason::ProviderFailed { class },
            "status {status}"
        );
        assert_eq!(records, 1, "the errored request is recorded");
        server.join().expect("the server served its request");
    }
}

/// A context-length 400, flagged by the record's existing classifier, yields
/// ContextOverflow — verified and in the denominator.
#[test]
fn context_length_400_is_context_overflow_verified_and_recorded() {
    let (url, server) = spawn_status_server(
        400,
        br#"{"error":{"message":"Error: This model's maximum context length is 4096 tokens. Please reduce your prompt."}}"#,
        1,
    );
    let (stop, records) = run_agent_over_http(&url, |_| {});
    assert_eq!(stop, AgentStopReason::ContextOverflow);
    assert!(
        stop.needs_verification(),
        "context overflow is verified and scored"
    );
    assert_eq!(
        records, 1,
        "the context-overflow request stays in the records"
    );
    server.join().expect("the server served its request");
}

/// The pre-issue projection row, on the fake plane: a settled first call
/// whose reported usage overruns the context cap stops the second call
/// without issuing it.
#[test]
fn context_projection_stops_before_issuing() {
    assert_context_projection(true);
}

#[test]
fn context_projection_does_not_invent_a_server_default_cap() {
    assert_context_projection(false);
}

fn assert_context_projection(has_cap: bool) {
    // Turn 0 settles Completed reporting 100 + 20 = 120 tokens; the cap is
    // 128 and the next call's cap is 64, so 120 + 64 > 128 stops turn 1.
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let dispatcher = ScriptedPlaneDispatcher::new(
        clock.clone(),
        (0..2)
            .map(|index| {
                let mut capture = settled_capture();
                capture.message.as_mut().unwrap().tool_calls[0].id =
                    aiperf_core::model::exchange::wire::ToolCallId::new(format!("call-{index}"))
                        .unwrap();
                PlaneScript::Settle {
                    capture,
                    prompt_tokens: 100,
                    cached_prompt_tokens: None,
                    completion_tokens: 20,
                }
            })
            .collect(),
    );
    let runtime = fake_runtime(dispatcher.clone(), clock);
    let mut spec = (*presets::echo_spec(2, "task").expect("echo spec")).clone();
    spec.limits.context_tokens = NonZeroU32::new(128);
    spec.sampling.max_output_tokens = has_cap.then_some(64);
    let outcome = tokio::task::LocalSet::new().block_on(
        &tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("test runtime"),
        async move {
            let guard = runtime.open_session(NonZeroU32::new(4).unwrap()).unwrap();
            let cancel = SessionCancel::eval();
            let outcome = {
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
                    seed: 7,
                });
                let tools = presets::EchoToolDispatcher::new(Bytes::from_static(b"{}"));
                let runner = AgentRunner::new(
                    runtime.clock().clone(),
                    &client,
                    Some(&tools),
                    TrajectorySink::memory(),
                    cancel,
                );
                runner.run(open_machine(Arc::new(spec))).await
            };
            let _ = guard.close(SessionEnd::Finished).await;
            stopped(outcome)
        },
    );
    if has_cap {
        assert_eq!(outcome.stop, AgentStopReason::ContextOverflow);
        assert_eq!(
            dispatcher.bodies.borrow().len(),
            1,
            "the projection stops the second call"
        );
    } else {
        assert_eq!(
            outcome.stop,
            AgentStopReason::Limit {
                limit: AgentLimitKind::ModelCalls
            }
        );
        assert_eq!(
            dispatcher.bodies.borrow().len(),
            2,
            "without an output cap the provider decides overflow"
        );
    }
    let expected = if has_cap { (64, true) } else { (0, false) };
    assert_eq!(
        *dispatcher.output_caps.borrow(),
        vec![expected; if has_cap { 1 } else { 2 }],
        "each call must preserve authored versus server-default accounting"
    );
    assert!(outcome.stop.needs_verification());
}

/// Serve SSE streams of `count` responses, each carrying a 33-tool-call chunk.
fn spawn_many_tool_calls_server(count: usize) -> (String, thread::JoinHandle<()>) {
    let mut chunk_calls = Vec::new();
    for index in 0..33 {
        chunk_calls.push(json!({
            "index": index,
            "id": format!("call_{index}"),
            "type": "function",
            "function": {"name": "echo", "arguments": "{}"},
        }));
    }
    let chunk = json!({
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": {"tool_calls": chunk_calls}, "finish_reason": "tool_calls"}],
    });
    let mut body = String::new();
    body.push_str("data: ");
    body.push_str(
        &json!({"object":"chat.completion.chunk","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}).to_string(),
    );
    body.push_str("\n\ndata: ");
    body.push_str(&chunk.to_string());
    body.push_str("\n\ndata: [DONE]\n\n");
    let body = body.into_bytes();
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind many-calls server");
    let address = listener.local_addr().expect("many-calls server address");
    let server = thread::spawn(move || {
        for _ in 0..count {
            let (mut stream, _) = listener.accept().expect("accept many-calls request");
            read_http_request(&mut stream);
            let headers = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            stream
                .write_all(headers.as_bytes())
                .expect("write many-calls headers");
            stream.write_all(&body).expect("write many-calls body");
        }
    });
    (format!("http://{address}"), server)
}

/// A 33-tool-call turn is a format error that counts toward
/// consecutive_format_errors, never an infrastructure retry.
#[test]
fn thirty_three_tool_calls_are_a_format_error_never_retried() {
    let (url, server) = spawn_many_tool_calls_server(3);
    let (stop, _) = run_agent_over_http(&url, |_| {});
    assert_eq!(
        stop,
        AgentStopReason::FormatErrors { consecutive: 3 },
        "three consecutive over-cap turns stop the session on the format budget"
    );
    server.join().expect("the server served three requests");
}

// --------------------------------------------------------------------------
// Native-persistence provenance over the real plane: the dispatcher's
// retain path registers the parent's cut, the real ChildSessionPlane marks a
// delegated child dependent before issuance, the client binds every issued
// request's UUID at issuance, and the shared writer elides exactly the
// cut-affected records at their final trial-wide sequences.
// --------------------------------------------------------------------------

/// One scripted SSE chat completion: a role chunk, then one chunk carrying the
/// given tool calls, then DONE — the shape the chat endpoint assembles.
fn sse_tool_calls_body(calls: &[(&str, &str, &str)]) -> String {
    let chunk_calls: Vec<Value> = calls
        .iter()
        .enumerate()
        .map(|(index, (id, name, arguments))| {
            json!({
                "index": index,
                "id": id,
                "type": "function",
                "function": {"name": name, "arguments": arguments},
            })
        })
        .collect();
    let role = json!({"object":"chat.completion.chunk","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]});
    let chunk = json!({
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": {"tool_calls": chunk_calls}, "finish_reason": "tool_calls"}],
    });
    format!("data: {role}\n\ndata: {chunk}\n\ndata: [DONE]\n\n")
}

/// Serve one scripted SSE completion per request, in order, and capture each
/// complete request (headers and body) for wire-contract assertions.
fn spawn_scripted_completions_server(
    bodies: Vec<String>,
) -> (
    String,
    std::sync::mpsc::Receiver<String>,
    thread::JoinHandle<()>,
) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind scripted server");
    let address = listener.local_addr().expect("scripted server address");
    let (request_sender, request_receiver) = std::sync::mpsc::channel();
    let server = thread::spawn(move || {
        for body in bodies {
            let (mut stream, _) = listener.accept().expect("accept scripted request");
            let request = read_full_http_request(&mut stream);
            request_sender
                .send(request)
                .expect("capture scripted request");
            let headers = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            stream.write_all(headers.as_bytes()).expect("write headers");
            stream.write_all(body.as_bytes()).expect("write body");
        }
    });
    (format!("http://{address}"), request_receiver, server)
}

/// An authored streaming override on a non-streaming typed profile must carry
/// the same effective framing through the prepared request and typed capture:
/// the server sees `stream: true`, and both real SSE tool calls settle.
#[test]
fn authored_stream_override_consumes_sse_with_nonstreaming_profile() {
    let (url, requests, server) = spawn_scripted_completions_server(vec![
        sse_tool_calls_body(&[("call-echo", "echo", "{}")]),
        sse_tool_calls_body(&[("call-submit", "submit", "{}")]),
    ]);
    let mut profile = prepared_profile(json!({
        "urls": [format!("{url}/v1")],
        "streaming": false,
    }));
    profile
        .profile
        .config
        .extra
        .get_or_insert_default()
        .insert("stream".into(), json!(true));
    let (stop, records) = run_agent_with_profile(profile, |_| {});
    assert_eq!(stop, AgentStopReason::Submitted);
    assert_eq!(records, 2, "both real SSE model calls complete");
    server.join().expect("the server served both SSE calls");

    let requests: Vec<String> = requests.into_iter().collect();
    assert_eq!(requests.len(), 2);
    for request in requests {
        assert!(
            request
                .to_ascii_lowercase()
                .contains("\r\naccept: text/event-stream\r\n"),
            "the prepared request selects SSE transport headers: {request}"
        );
        let (_, body) = request
            .split_once("\r\n\r\n")
            .expect("the request has a body");
        let body: Value = serde_json::from_str(body).expect("the agent body is JSON");
        assert_eq!(body["stream"], json!(true));
        assert_eq!(body["stream_options"]["include_usage"], json!(true));
    }
}

/// A tool dispatcher that runs the production retain path: it registers a
/// genuine observation cut against the producer-stamped call identity through
/// the trial's persistence scope.
struct CuttingTools {
    scope: aiperf_core::model::exchange::redact::PersistenceSecrets,
}

#[async_trait(?Send)]
impl aiperf_workloads::agent::api::tool::ToolDispatcher for CuttingTools {
    fn supports(&self, tool: &str) -> bool {
        tool == "echo"
    }

    async fn dispatch(
        &self,
        call: &aiperf_core::model::agent::tool::ToolCall,
        cx: &aiperf_workloads::agent::api::tool::ToolCallContext<'_>,
    ) -> aiperf_core::model::agent::tool::ToolOutcome {
        let output = b"safe secret payload";
        self.scope
            .retain_tool_output(
                cx.planned_seq,
                call.call_id.as_str(),
                call.call_id.as_str(),
                output,
                &[8],
            )
            .expect("the producer identity was registered before dispatch");
        aiperf_core::model::agent::tool::ToolOutcome {
            call_id: call.call_id.clone(),
            termination: aiperf_core::model::agent::tool::ToolTermination::Exited { code: 0 },
            output: Bytes::from_static(output),
            raw_output_bytes: output.len() as u64,
            duration_ns: 1,
        }
    }
}

/// Every line of the trial's persisted trajectory log.
fn read_trajectory_log(dir: &std::path::Path) -> Vec<Value> {
    std::fs::read(dir.join("trajectory.jsonl"))
        .expect("the trajectory log exists")
        .split(|byte| *byte == b'\n')
        .filter(|line| !line.is_empty())
        .map(|line| serde_json::from_slice(line).expect("a record parses"))
        .collect()
}

fn record_path(record: &Value) -> Vec<u64> {
    record["path"]
        .as_array()
        .expect("path is an array")
        .iter()
        .map(|segment| segment.as_u64().expect("path segment"))
        .collect()
}

fn is_elided(reference: &Value) -> bool {
    reference.get("elided").is_some()
}

#[test]
fn dependent_child_provenance_flows_through_the_real_plane() {
    let scope = aiperf_core::model::exchange::redact::PersistenceSecrets::new(
        aiperf_core::model::exchange::redact::SecretValues::new(["secret".into()]),
    );
    let (url, _requests, server) = spawn_scripted_completions_server(vec![
        // The parent's first call observes the cut; its second delegates two
        // children (both dependent); each child submits; the parent submits.
        sse_tool_calls_body(&[("c1", "echo", "{}")]),
        sse_tool_calls_body(&[
            ("d0", "delegate", "{\"instruction\":\"child a\"}"),
            ("d1", "delegate", "{\"instruction\":\"child b\"}"),
        ]),
        sse_tool_calls_body(&[("cs", "submit", "{}")]),
        sse_tool_calls_body(&[("cs", "submit", "{}")]),
        sse_tool_calls_body(&[("s", "submit", "{}")]),
    ]);
    let scope_for_run = scope.clone();
    tokio::task::LocalSet::new().block_on(
        &tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("test runtime"),
        async move {
            let scope = scope_for_run;
            let clock: Rc<dyn Clock> = RealClock::new();
            let profile = prepared_http_profile(&url);
            // Raw capture stays ON: the protect/publication leg below runs the
            // production bridge against the rows this plane actually retained.
            let plane = TrialRequestPlane::open(&profile, clock, true, None, identity_scope())
                .expect("open the plane");
            let trajectories =
                Rc::new(TrajectoryStore::new().with_persistence_secrets(scope.clone()));
            let runner = plane.session_runner(trajectories);
            let mut spec = (*presets::resolve(
                aiperf_core::model::agent::spec::AgentPresetId::Echo,
                6,
                "root task",
                true,
            )
            .expect("the delegating echo program resolves"))
            .clone();
            spec.limits.children = aiperf_core::model::agent::limits::ChildLimits {
                max_live: 2,
                max_total: 2,
                max_depth: 1,
            };
            let aiperf_core::model::agent::spec::AgentProgram::ToolLoop(program) =
                &mut spec.program;
            // Each child asks for two calls; the parent's six-call budget
            // covers its own three calls plus both granted children, so both
            // children reach their submit (no reservation starves the second).
            let mut child_limits = spec.limits.clone();
            child_limits.model_calls = NonZeroU32::new(2).expect("nonzero");
            program
                .delegation
                .as_mut()
                .expect("delegation enabled")
                .child_limits = child_limits;
            spec.trajectory = aiperf_core::model::agent::spec::TrajectoryMode::Full;
            let task = AgentTask {
                task_id: "instruction".to_owned(),
                instruction: "root task".to_owned(),
                endpoint: plane.endpoint().clone(),
            };
            let trial_dir = tempfile::tempdir().expect("attempt dir");
            let outcome = runner
                .run(
                    AgentSessionRequest {
                        trajectory_metadata: None,
                        spec: Arc::new(spec),
                        task: &task,
                        tools: Some(Rc::new(CuttingTools {
                            scope: scope.clone(),
                        })),
                        cancel: SessionCancel::eval(),
                        allowance: None,
                    },
                    trial_dir.path(),
                )
                .await;
            assert_eq!(
                stopped(outcome).stop,
                AgentStopReason::Submitted,
                "the delegating run submits"
            );
            let finished = plane.finish("eval").await.expect("finish the plane");

            let records = read_trajectory_log(trial_dir.path());
            let session_of = |path: &[u64]| {
                records
                    .iter()
                    .find(|record| {
                        record_path(record) == path && record["event"].get("started").is_some()
                    })
                    .and_then(|record| {
                        record["event"]["started"]["session_id"]
                            .as_str()
                            .map(str::to_owned)
                    })
                    .expect("the session's started record carries its identity")
            };
            let root_session = session_of(&[]);
            let child_a = session_of(&[0]);
            let child_b = session_of(&[1]);

            // The real ChildSessionPlane marked both children dependent before
            // any of their requests were issued.
            assert!(scope.session_withheld(&child_a).expect("scope readable"));
            assert!(scope.session_withheld(&child_b).expect("scope readable"));
            // The pre-cut call stays clean; every post-cut call of the parent
            // and every dependent-child call is withheld from native raw rows.
            assert_eq!(scope.model_privacy(&root_session, 0).unwrap(), Some(false));
            assert_eq!(scope.model_privacy(&root_session, 1).unwrap(), Some(true));
            assert_eq!(scope.model_privacy(&root_session, 2).unwrap(), Some(true));
            assert_eq!(scope.model_privacy(&child_a, 0).unwrap(), Some(true));
            assert_eq!(scope.model_privacy(&child_b, 0).unwrap(), Some(true));
            // The issuance-time UUID bridge covers every request the plane
            // actually served, including the dependent children's.
            let bound = scope.model_records().expect("the bridge snapshot");
            assert_eq!(
                finished.records.len(),
                5,
                "three parent turns and one turn per child"
            );
            assert!(
                finished
                    .records
                    .iter()
                    .all(|record| bound.contains_key(&record.uuid)),
                "every issued request row has its proven producer association"
            );
            assert_eq!(bound.len(), 5, "exactly the issued turns were bound");
            // Both children really ran to their submit: each one's only call
            // is bound to its own dependent session identity.
            for child in [&child_a, &child_b] {
                assert!(
                    bound
                        .values()
                        .any(|(session, call)| session == child && *call == 0),
                    "child {child} issued its submit through the real plane"
                );
            }
            // The persisted trajectory elides exactly the cut-affected records
            // at their final trial-wide sequences, while the interleaved
            // children's unrelated observations persist intact.
            let parent_cut = records
                .iter()
                .find(|record| {
                    record["event"]
                        .get("tool_call_completed")
                        .is_some_and(|event| event["call_id"] == "c1")
                })
                .expect("the parent's cut tool call completed");
            assert!(
                is_elided(&parent_cut["event"]["tool_call_completed"]["output"]),
                "the cut observation's own record is elided"
            );
            let parent_post_cut_plan = records
                .iter()
                .find(|record| {
                    record_path(record).is_empty()
                        && record["event"]
                            .get("model_call_planned")
                            .is_some_and(|event| event["call"] == 1)
                })
                .expect("the parent's post-cut call was planned");
            assert!(
                parent_post_cut_plan["event"]["model_call_planned"]["appended"]
                    .as_array()
                    .expect("appended is an array")
                    .iter()
                    .all(is_elided),
                "the history window carrying the cut observation is elided"
            );
            for index in 0..2u64 {
                let child_plan = records
                    .iter()
                    .find(|record| {
                        record_path(record) == vec![index]
                            && record["event"].get("model_call_planned").is_some()
                    })
                    .expect("the child's first call was planned");
                assert!(
                    child_plan["event"]["model_call_planned"]["appended"]
                        .as_array()
                        .expect("appended is an array")
                        .iter()
                        .all(is_elided),
                    "a dependent child's seeding history never persists"
                );
                let child_completed = records
                    .iter()
                    .find(|record| {
                        record_path(record) == vec![index]
                            && record["event"].get("tool_call_completed").is_some()
                    })
                    .expect("the child's submit completed");
                assert!(
                    !is_elided(&child_completed["event"]["tool_call_completed"]["output"]),
                    "an unrelated observation in a dependent session persists"
                );
            }
            // The parent's delegate completions persist whole: their outputs
            // are the children's own result summaries, not the cut record.
            for delegate in ["d0", "d1"] {
                let completed = records
                    .iter()
                    .find(|record| {
                        record_path(record).is_empty()
                            && record["event"]
                                .get("tool_call_completed")
                                .is_some_and(|event| event["call_id"] == delegate)
                    })
                    .expect("the parent's delegate call completed");
                assert!(
                    !is_elided(&completed["event"]["tool_call_completed"]["output"]),
                    "a complete unrelated body is never withheld by the cut"
                );
            }

            // The production protect/publication leg over this plane's actual
            // retained rows, keyed by the scope's own issuance-time bridge —
            // no test-side association. Only the parent's clean pre-cut call
            // publishes; the cut call's follow-ons and both dependent
            // children withhold their payloads (identity and timing retained).
            let mut captured = finished.records;
            crate::capture::raw_capture::protect_native_persistence(
                &mut captured,
                &scope,
                Some(&bound),
            );
            let pre_cut_uuid = bound
                .iter()
                .find(|(_, (session, call))| session == &root_session && *call == 0)
                .map(|(uuid, _)| *uuid)
                .expect("the pre-cut call was bound at issuance");
            for record in &captured {
                let (session, call) = bound.get(&record.uuid).expect("bound above");
                let raw = record.raw.as_ref().expect("raw capture was retained");
                if session == &root_session && *call == 0 {
                    assert!(
                        !raw.request_payload.is_empty(),
                        "the clean pre-cut row keeps its payload"
                    );
                } else {
                    assert!(
                        raw.request_payload.is_empty(),
                        "the withheld row keeps identity and timing, not its payload"
                    );
                }
            }
            let label =
                crate::capture::raw_capture::write_trial_raw_records(trial_dir.path(), &captured);
            assert_eq!(
                label.status,
                crate::capture::raw_capture::RawArtifactStatus::Partial
            );
            assert_eq!(
                label.partial_reasons,
                vec![crate::capture::raw_capture::RawPartialReason::PayloadMissing]
            );
            assert_eq!(label.rows, 1, "only the pre-cut row publishes");
            assert_eq!(label.rows_skipped, 4);
            let published = std::fs::read(trial_dir.path().join("raw.jsonl"))
                .expect("the raw capture published");
            let row: Value =
                serde_json::from_slice(published.split(|b| *b == b'\n').next().expect("a row"))
                    .expect("the published row parses");
            assert_eq!(
                row["metadata"]["x_request_id"],
                pre_cut_uuid.to_string(),
                "the one published row is the parent's intact pre-cut request"
            );
            assert!(
                !row["payload"]["messages"]
                    .as_array()
                    .expect("messages publish")
                    .is_empty(),
                "the published pre-cut body is intact"
            );
        },
    );
    server
        .join()
        .expect("the server served the scripted requests");
}

/// Open a machine whose trajectory identity is the guard's session id — the
/// same identity the session runner binds, so the producer-side logical-call
/// registration and the issuance-time UUID binding name one session.
fn open_machine_for(spec: Arc<AgentSpec>, session_id: &str) -> AgentStateMachine {
    AgentStateMachine::open(
        spec.clone(),
        AgentHeader {
            session_id: session_id.into(),
            path: AgentPath::root(),
            started_at_ns: 0,
            definition_digest: spec.definition_digest.clone(),
            parent_call: None,
        },
    )
    .0
}

#[test]
fn retried_logical_call_binds_every_issued_uuid_at_issuance() {
    let clock = Rc::new(SimClock::new());
    let dispatcher = ScriptedPlaneDispatcher::new(
        clock.clone(),
        vec![
            // Trial one settles with a transient HTTP 500; the retry issues
            // a second physical request that settles the echo, and the
            // session's final call submits.
            PlaneScript::Settle {
                capture: Box::new(ChatCapture {
                    failure: Some(DispatchFailure::Transport {
                        kind: ErrorKind::Http,
                        status: Some(500),
                    }),
                    ..Default::default()
                }),
                prompt_tokens: 0,
                cached_prompt_tokens: None,
                completion_tokens: 0,
            },
            PlaneScript::Settle {
                capture: settled_capture(),
                prompt_tokens: 1,
                cached_prompt_tokens: None,
                completion_tokens: 1,
            },
            PlaneScript::Settle {
                capture: submit_capture(),
                prompt_tokens: 1,
                cached_prompt_tokens: None,
                completion_tokens: 1,
            },
        ],
    );
    let runtime = fake_runtime(dispatcher.clone(), clock.clone());
    let scope = aiperf_core::model::exchange::redact::PersistenceSecrets::default();
    let mut spec = (*presets::echo_spec(4, "task").expect("echo spec")).clone();
    spec.model_retry = aiperf_core::model::agent::spec::ModelRetryPolicy {
        max_attempts: NonZeroU32::new(2).expect("nonzero"),
        seed: 7,
    };
    let driven = drive_sim(clock, move |_| {
        let runtime = runtime.clone();
        let scope = scope.clone();
        async move {
            let guard = runtime.open_session(NonZeroU32::new(4).unwrap()).unwrap();
            let session_id = guard.id().to_owned();
            let outcome = {
                let cancel = SessionCancel::eval();
                let client = ScheduledModelClient::new(
                    runtime.clone(),
                    &guard,
                    cancel.clone(),
                    target(),
                    NonZeroU32::new(1 << 20).unwrap(),
                    NonZeroU32::new(8 * 1024 * 1024).unwrap(),
                    NonZeroU32::new(32),
                )
                .with_persistence_scope(Some(scope.clone()));
                let tools = presets::EchoToolDispatcher::new(Bytes::from_static(b"{}"));
                let runner = AgentRunner::new(
                    runtime.clock().clone(),
                    &client,
                    Some(&tools),
                    TrajectorySink::memory(),
                    cancel,
                )
                .with_persistence_scope(Some(scope.clone()));
                stopped(
                    runner
                        .run(open_machine_for(Arc::new(spec), &session_id))
                        .await,
                )
            };
            assert_eq!(outcome.stop, AgentStopReason::Submitted);
            let bound = scope.model_records().expect("the bridge snapshot");
            assert_eq!(
                bound.len(),
                3,
                "both physical tries of the retried call and the submit issued"
            );
            let first_call: Vec<&uuid::Uuid> = bound
                .iter()
                .filter(|(_, (session, call))| session == &session_id && *call == 0)
                .map(|(uuid, _)| uuid)
                .collect();
            assert_eq!(
                first_call.len(),
                2,
                "the superseded first try was bound at issuance, before its \
                 failed settlement"
            );
            assert_ne!(first_call[0], first_call[1], "each try mints its own UUID");
            assert!(
                bound
                    .values()
                    .any(|owner| owner.0 == session_id && owner.1 == 1),
                "the submit call issued and bound"
            );
            guard
                .close(SessionEnd::Finished)
                .await
                .expect("the guard closes");
        }
    });
    assert!(!driven.deadlocked, "the drive must not deadlock");
}

#[test]
fn an_issued_request_is_bound_while_its_dispatch_is_still_parked() {
    let clock = Rc::new(SimClock::new());
    let dispatcher =
        ScriptedPlaneDispatcher::new(clock.clone(), vec![PlaneScript::ParkUntilCancelled]);
    let runtime = fake_runtime(dispatcher.clone(), clock.clone());
    let scope = aiperf_core::model::exchange::redact::PersistenceSecrets::default();
    let spec = presets::echo_spec(4, "task").expect("echo spec");
    let driven = drive_sim(clock, move |_| {
        let runtime = runtime.clone();
        let scope = scope.clone();
        async move {
            let guard = runtime.open_session(NonZeroU32::new(4).unwrap()).unwrap();
            let session_id = guard.id().to_owned();
            let outcome = {
                let cancel = SessionCancel::eval();
                let client = ScheduledModelClient::new(
                    runtime.clone(),
                    &guard,
                    cancel.clone(),
                    target(),
                    NonZeroU32::new(1 << 20).unwrap(),
                    NonZeroU32::new(8 * 1024 * 1024).unwrap(),
                    NonZeroU32::new(32),
                )
                .with_persistence_scope(Some(scope.clone()));
                let tools = presets::EchoToolDispatcher::new(Bytes::from_static(b"{}"));
                let runner = AgentRunner::new(
                    runtime.clock().clone(),
                    &client,
                    Some(&tools),
                    TrajectorySink::memory(),
                    cancel.clone(),
                )
                .with_persistence_scope(Some(scope.clone()));
                // While the call is parked mid-dispatch — before any
                // settlement — its UUID must already be bound to the
                // registered logical call.
                let abort = async {
                    dispatcher.entered.notified().await;
                    let bound = scope.model_records().expect("the bridge snapshot");
                    assert_eq!(
                        bound.len(),
                        1,
                        "the binding lands at issuance, while the request is parked"
                    );
                    assert_eq!(
                        bound.values().next().map(|(s, c)| (s.as_str(), *c)),
                        Some((session_id.as_str(), 0)),
                        "the parked request is bound to its registered logical call"
                    );
                    cancel.abort.fire(CancelSource::Operator);
                };
                let (result, ()) =
                    tokio::join!(runner.run(open_machine_for(spec, &session_id)), abort);
                stopped(result)
            };
            assert!(
                matches!(outcome.stop, AgentStopReason::Cancelled { .. }),
                "the aborted call stops the session as cancelled: {:?}",
                outcome.stop
            );
            assert_eq!(dispatcher.bodies.borrow().len(), 1);
            guard
                .close(SessionEnd::Cancelled)
                .await
                .expect("the guard closes");
        }
    });
    assert!(!driven.deadlocked, "the drive must not deadlock");
}

#[test]
fn a_missing_producer_registration_fails_closed_before_any_issuance() {
    let clock = Rc::new(SimClock::new());
    let dispatcher =
        ScriptedPlaneDispatcher::new(clock.clone(), vec![PlaneScript::ParkUntilCancelled]);
    let runtime = fake_runtime(dispatcher.clone(), clock.clone());
    let scope = aiperf_core::model::exchange::redact::PersistenceSecrets::default();
    let spec = presets::echo_spec(4, "task").expect("echo spec");
    let driven = drive_sim(clock, move |_| {
        let runtime = runtime.clone();
        async move {
            let guard = runtime.open_session(NonZeroU32::new(4).unwrap()).unwrap();
            let session_id = guard.id().to_owned();
            let outcome = {
                let cancel = SessionCancel::eval();
                // The wiring fault under test: the client carries the scope
                // but the runner does not, so the logical call is never
                // registered.
                let client = ScheduledModelClient::new(
                    runtime.clone(),
                    &guard,
                    cancel.clone(),
                    target(),
                    NonZeroU32::new(1 << 20).unwrap(),
                    NonZeroU32::new(8 * 1024 * 1024).unwrap(),
                    NonZeroU32::new(32),
                )
                .with_persistence_scope(Some(scope.clone()));
                let tools = presets::EchoToolDispatcher::new(Bytes::from_static(b"{}"));
                let runner = AgentRunner::new(
                    runtime.clock().clone(),
                    &client,
                    Some(&tools),
                    TrajectorySink::memory(),
                    cancel,
                );
                stopped(runner.run(open_machine_for(spec, &session_id)).await)
            };
            assert_eq!(
                outcome.stop,
                AgentStopReason::HarnessFault {
                    code: HarnessFaultCode::SettlementLost
                },
                "an unprovable call fails closed"
            );
            assert!(
                dispatcher.bodies.borrow().is_empty(),
                "nothing was issued for an unregistered logical call"
            );
            assert_eq!(
                guard.issued(),
                0,
                "the fail-closed refusal ran before any issuance bookkeeping"
            );
            assert!(
                scope
                    .model_records()
                    .expect("the bridge snapshot")
                    .is_empty(),
                "no request was bound"
            );
            guard
                .close(SessionEnd::Finished)
                .await
                .expect("the guard closes with nothing in flight");
        }
    });
    assert!(!driven.deadlocked, "the drive must not deadlock");
}

#[test]
fn an_issued_request_stays_bound_through_a_hard_abort_sender_loss() {
    let clock = Rc::new(SimClock::new());
    let dispatcher =
        ScriptedPlaneDispatcher::new(clock.clone(), vec![PlaneScript::ParkUntilCancelled]);
    let runtime = fake_runtime(dispatcher.clone(), clock.clone());
    let scope = aiperf_core::model::exchange::redact::PersistenceSecrets::default();
    let spec = presets::echo_spec(4, "task").expect("echo spec");
    let driven = drive_sim(clock, move |_| {
        let runtime = runtime.clone();
        let scope = scope.clone();
        async move {
            let guard = runtime.open_session(NonZeroU32::new(4).unwrap()).unwrap();
            let session_id = guard.id().to_owned();
            let outcome = {
                let cancel = SessionCancel::eval();
                let client = ScheduledModelClient::new(
                    runtime.clone(),
                    &guard,
                    cancel.clone(),
                    target(),
                    NonZeroU32::new(1 << 20).unwrap(),
                    NonZeroU32::new(8 * 1024 * 1024).unwrap(),
                    NonZeroU32::new(32),
                )
                .with_persistence_scope(Some(scope.clone()));
                let tools = presets::EchoToolDispatcher::new(Bytes::from_static(b"{}"));
                let runner = AgentRunner::new(
                    runtime.clock().clone(),
                    &client,
                    Some(&tools),
                    TrajectorySink::memory(),
                    cancel,
                )
                .with_persistence_scope(Some(scope.clone()));
                // Hard-abort the run while the call is parked mid-dispatch: the
                // scheduler drops the dispatch task, so no settlement is ever
                // sent (the grace-escalation sender-loss path, not a
                // cooperative cancel).
                let abort = async {
                    dispatcher.entered.notified().await;
                    let bound = scope.model_records().expect("the bridge snapshot");
                    assert_eq!(
                        bound.len(),
                        1,
                        "the binding landed at issuance, before the abort"
                    );
                    assert_eq!(
                        bound.values().next().map(|(s, c)| (s.as_str(), *c)),
                        Some((session_id.as_str(), 0)),
                        "the parked request is bound to its registered logical call"
                    );
                    runtime.scheduler().cancel_all();
                };
                let (result, ()) =
                    tokio::join!(runner.run(open_machine_for(spec, &session_id)), abort);
                stopped(result)
            };
            assert!(
                matches!(
                    outcome.stop,
                    AgentStopReason::Cancelled {
                        source: CancelSource::PhaseEnd
                    }
                ),
                "the dropped settlement surfaces as the abort-epoch cancel: {:?}",
                outcome.stop
            );
            // The binding outlived the lost settlement: the issued row stays
            // proven, and retirement completes with nothing left in flight.
            let bound = scope.model_records().expect("the bridge snapshot");
            assert_eq!(bound.len(), 1);
            assert_eq!(dispatcher.bodies.borrow().len(), 1);
            guard
                .close(SessionEnd::Cancelled)
                .await
                .expect("the guard closes after the aborted dispatch retired");
        }
    });
    assert!(!driven.deadlocked, "the drive must not deadlock");
}
