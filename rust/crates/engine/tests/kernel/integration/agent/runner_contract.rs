// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Deterministic runner contract, including the SimClock echo persistence path.

use aiperf_core::clock::SimClock;
use aiperf_core::model::agent::cancel::CancelSource;
use aiperf_core::model::agent::limits::AgentLimitKind;
use aiperf_core::model::agent::spec::AgentPresetId;
use aiperf_core::model::agent::spec::AgentProgram;
use aiperf_core::model::agent::spec::AgentSpec;
use aiperf_core::model::agent::spec::ToolCatalog;
use aiperf_core::model::agent::spec::ToolConcurrency;
use aiperf_core::model::agent::spec::ToolSpec;
use aiperf_core::model::agent::spec::TrajectoryMode;
use aiperf_core::model::agent::stop::AgentStopReason;
use aiperf_core::model::agent::stop::HarnessFaultCode;
use aiperf_core::model::agent::tool::ToolCall;
use aiperf_core::model::agent::tool::ToolOutcome;
use aiperf_core::model::agent::tool::ToolTermination;
use aiperf_core::model::agent::trajectory::AgentHeader;
use aiperf_core::model::agent::trajectory::AgentPath;
use aiperf_core::model::agent::trajectory::TrajectoryEvent;
use aiperf_core::model::agent::trajectory::TrajectoryRecord;
use aiperf_core::model::agent::trajectory::Usage;
use aiperf_core::model::agent::trajectory::WaitKind;
use aiperf_core::model::exchange::measure::FinishReason;
use aiperf_core::model::exchange::redact::PersistenceSecrets;
use aiperf_core::model::exchange::wire::ChatMessage;
use aiperf_core::model::exchange::wire::ChatRole;
use aiperf_core::model::exchange::wire::ToolCallFunction;
use aiperf_core::model::exchange::wire::ToolCallId;
use aiperf_core::model::exchange::wire::ToolCallKind;
use aiperf_core::model::exchange::wire::ToolCallWire;
use aiperf_engine::kernel::agent::history::ChatHistory;
use aiperf_engine::kernel::agent::model::{ModelCallOutcome, ModelClient, ScriptedModelClient};
use aiperf_engine::kernel::agent::runner::{AgentRunResult, AgentRunner};
use aiperf_engine::kernel::agent::trajectory::TrajectoryStore;
use aiperf_workloads::agent::api::cancel::CancelLatch;
use aiperf_workloads::agent::api::tool::ToolCallContext;
use aiperf_workloads::agent::api::tool::ToolDispatcher;
use aiperf_workloads::agent::cancel::{SessionCancel, SessionMode};
use aiperf_workloads::agent::presets::{EchoToolDispatcher, echo_spec};
use aiperf_workloads::agent::state::AgentStateMachine;
use aiperf_workloads::agent::trajectory::TrajectorySink;
use async_trait::async_trait;
use bytes::Bytes;
use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::num::{NonZeroU32, NonZeroU64};
use std::rc::Rc;
use std::sync::Arc;
use uuid::Uuid;

fn terminal(result: AgentRunResult) -> aiperf_core::model::agent::trajectory::AgentOutcome {
    match result {
        AgentRunResult::Stopped(outcome) => outcome,
        other => panic!("fixture should be admitted: {other:?}"),
    }
}

fn open(spec: Arc<AgentSpec>) -> AgentStateMachine {
    AgentStateMachine::open(
        spec.clone(),
        AgentHeader {
            session_id: "echo-proof".into(),
            path: AgentPath::root(),
            started_at_ns: 0,
            definition_digest: spec.definition_digest.clone(),
            parent_call: None,
        },
    )
    .0
}
fn response(calls: &[(&str, &str)], usage: Usage) -> ModelCallOutcome {
    ModelCallOutcome::Completed {
        message: ChatMessage {
            role: ChatRole::Assistant,
            content: None,
            tool_calls: calls
                .iter()
                .map(|(id, name)| ToolCallWire {
                    id: ToolCallId::new(*id).unwrap(),
                    kind: ToolCallKind::Function,
                    function: ToolCallFunction {
                        name: (*name).into(),
                        arguments: "{}".into(),
                    },
                })
                .collect(),
            tool_call_id: None,
            reasoning: None,
        },
        finish: FinishReason::ToolCalls,
        usage,
        record_uuid: Uuid::nil(),
        start_ns: 0,
        first_token_ns: None,
        end_ns: 0,
    }
}
fn records(sink: &TrajectorySink) -> Vec<TrajectoryRecord> {
    match sink {
        TrajectorySink::Memory(s) => s.records(),
        _ => panic!("memory fixture"),
    }
}

struct ConfirmedPauses(std::sync::atomic::AtomicI64);
impl aiperf_core::clock::budget::BudgetPauseSource for ConfirmedPauses {
    fn excluded_ns(&self) -> i64 {
        self.0.load(std::sync::atomic::Ordering::SeqCst)
    }
}

struct PausedQueueModel {
    real: Rc<SimClock>,
    pauses: Arc<ConfirmedPauses>,
    allowance: RefCell<Option<Rc<dyn aiperf_core::clock::Clock>>>,
    admitted: Cell<Option<i64>>,
}

#[async_trait(?Send)]
impl ModelClient for PausedQueueModel {
    fn set_allowance_clock(&self, clock: Rc<dyn aiperf_core::clock::Clock>) {
        *self.allowance.borrow_mut() = Some(clock);
    }
    fn allowance_admitted_ns(&self) -> Option<i64> {
        self.admitted.get()
    }
    async fn call(
        &self,
        _: &aiperf_workloads::agent::action::ModelCall,
        _: &ChatHistory,
    ) -> ModelCallOutcome {
        self.real.advance_to(90);
        self.pauses.0.store(80, std::sync::atomic::Ordering::SeqCst);
        self.admitted
            .set(Some(self.allowance.borrow().as_ref().unwrap().now_ns()));
        self.real.advance_to(100);
        let mut outcome = response(&[("echo", "echo")], Usage::default());
        if let ModelCallOutcome::Completed {
            start_ns, end_ns, ..
        } = &mut outcome
        {
            *start_ns = 90;
            *end_ns = 100;
        }
        outcome
    }
}

#[tokio::test(flavor = "current_thread")]
async fn suspension_adjusted_working_limits_subtract_only_logical_queue_stalls() {
    for wall in [None, NonZeroU64::new(50)] {
        let real = Rc::new(SimClock::new());
        let pauses = Arc::new(ConfirmedPauses(std::sync::atomic::AtomicI64::new(0)));
        let logical = aiperf_core::clock::budget::BudgetClock::new(real.clone(), pauses.clone());
        let model = PausedQueueModel {
            real: real.clone(),
            pauses,
            allowance: RefCell::new(None),
            admitted: Cell::new(None),
        };
        let mut spec = (*echo_spec(2, "task").unwrap()).clone();
        spec.limits.wall_time_ns = wall;
        spec.limits.working_time_ns = NonZeroU64::new(5);
        let tools = EchoToolDispatcher::new(Bytes::new());
        let sink = TrajectorySink::memory();
        let outcome = terminal(
            AgentRunner::new(
                real,
                &model,
                Some(&tools),
                sink.clone(),
                SessionCancel::eval(),
            )
            .with_allowance(aiperf_workloads::agent::allowance::SessionAllowance::start(
                logical,
            ))
            .run(open(Arc::new(spec)))
            .await,
        );
        assert_eq!(
            outcome.stop,
            AgentStopReason::Limit {
                limit: AgentLimitKind::WorkingTime
            }
        );
        assert_eq!(outcome.ledger.wall_time_ns, 100);
        assert_eq!(outcome.ledger.queue_ns, 90);
        assert!(records(&sink).iter().any(|record| record.at_ns == 100));
    }
}

#[tokio::test(flavor = "current_thread")]
async fn zero_output_cap_is_an_open_time_refusal() {
    let mut spec = (*echo_spec(1, "task").unwrap()).clone();
    spec.sampling.max_output_tokens = Some(0);
    let model = ScriptedModelClient::new([response(&[("done", "submit")], Usage::default())]);
    let tools = EchoToolDispatcher::new(Bytes::new());
    let sink = TrajectorySink::memory();
    let outcome = terminal(
        AgentRunner::new(
            Rc::new(SimClock::new()),
            &model,
            Some(&tools),
            sink.clone(),
            SessionCancel::eval(),
        )
        .run(open(Arc::new(spec)))
        .await,
    );
    assert_eq!(
        outcome.stop,
        AgentStopReason::HarnessFault {
            code: HarnessFaultCode::UnsupportedTool
        },
        "an authored zero cap must be refused, not treated as server default"
    );
    assert_eq!(outcome.counters.model_calls, 0);
    assert!(
        records(&sink)
            .iter()
            .all(|record| !matches!(&record.event, TrajectoryEvent::ModelCallPlanned(_)))
    );
}

#[tokio::test(flavor = "current_thread")]
async fn limits_stop_at_exactly_n_model_and_tool_calls() {
    for n in [1, 2, 7] {
        let spec = echo_spec(n, "task").unwrap();
        let sink = TrajectorySink::memory();
        let model = ScriptedModelClient::echo_turns(10);
        let tools = EchoToolDispatcher::new(Bytes::from_static(b"ok"));
        let outcome = terminal(
            AgentRunner::new(
                Rc::new(SimClock::new()),
                &model,
                Some(&tools),
                sink,
                SessionCancel::eval(),
            )
            .run(open(spec))
            .await,
        );
        assert_eq!(
            outcome.stop,
            AgentStopReason::Limit {
                limit: AgentLimitKind::ModelCalls
            }
        );
        assert_eq!(outcome.counters.model_calls, n);
        assert_eq!(outcome.counters.tool_calls, n);
    }
    let mut spec = (*echo_spec(10, "task").unwrap()).clone();
    spec.limits.tool_calls = NonZeroU32::new(2);
    let model = ScriptedModelClient::new([response(
        &[("a", "echo"), ("b", "echo"), ("c", "echo")],
        Usage::default(),
    )]);
    let tools = EchoToolDispatcher::new(Bytes::new());
    let outcome = terminal(
        AgentRunner::new(
            Rc::new(SimClock::new()),
            &model,
            Some(&tools),
            TrajectorySink::memory(),
            SessionCancel::eval(),
        )
        .run(open(Arc::new(spec)))
        .await,
    );
    assert_eq!(
        outcome.stop,
        AgentStopReason::Limit {
            limit: AgentLimitKind::ToolCalls
        }
    );
    assert_eq!(outcome.counters.tool_calls, 2);
}

#[tokio::test(flavor = "current_thread")]
async fn harbor_default_trial_budget_runs_past_100_calls() {
    // Harbor bf991e49. The eval resolver supplies this
    // numeric ceiling and the task's wall budget; no synthetic unlimited
    // value enters the trajectory or request plane.
    let mut spec = (*echo_spec(1_000_000, "task").unwrap()).clone();
    spec.limits.wall_time_ns = NonZeroU64::new(3_000_000_000_000);
    let model = ScriptedModelClient::new(
        (0..101)
            .map(|turn| response(&[(&format!("echo-{turn}"), "echo")], Usage::default()))
            .chain(std::iter::once(response(
                &[("done", "submit")],
                Usage::default(),
            ))),
    );
    let sink = TrajectorySink::memory();
    let tools = EchoToolDispatcher::new(Bytes::from_static(b"ok"));
    let outcome = terminal(
        AgentRunner::new(
            Rc::new(SimClock::new()),
            &model,
            Some(&tools),
            sink.clone(),
            SessionCancel::eval(),
        )
        .run(open(Arc::new(spec)))
        .await,
    );
    assert_eq!(outcome.stop, AgentStopReason::Submitted);
    assert!(outcome.counters.model_calls > 100);
    assert!(records(&sink).iter().any(|record| matches!(
        &record.event,
        TrajectoryEvent::Started(started) if started.limits.model_calls.get() == 1_000_000
    )));
}

/// A scripted model that snapshots each call's request-history wire messages.
struct HistoryProbeModel {
    outcomes: RefCell<VecDeque<ModelCallOutcome>>,
    seen: RefCell<Vec<Vec<Bytes>>>,
}
impl HistoryProbeModel {
    fn new(outcomes: impl IntoIterator<Item = ModelCallOutcome>) -> Self {
        Self {
            outcomes: RefCell::new(outcomes.into_iter().collect()),
            seen: RefCell::new(Vec::new()),
        }
    }
}
#[async_trait(?Send)]
impl ModelClient for HistoryProbeModel {
    async fn call(
        &self,
        _: &aiperf_workloads::agent::action::ModelCall,
        history: &ChatHistory,
    ) -> ModelCallOutcome {
        self.seen.borrow_mut().push(history.messages().to_vec());
        self.outcomes
            .borrow_mut()
            .pop_front()
            .unwrap_or(ModelCallOutcome::SettlementLost)
    }
}

/// The last request-wire message of one probed call, parsed.
fn last_wire_message(messages: &[Bytes]) -> serde_json::Value {
    serde_json::from_slice(messages.last().expect("a probed call has messages"))
        .expect("the request-wire message is JSON")
}

#[tokio::test(flavor = "current_thread")]
async fn format_error_feedback_enters_the_next_calls_history() {
    // Harbor bf991e49: a format-rejected
    // call returns feedback to the model as the next observation instead of
    // re-issuing an unchanged prompt. One malformed turn of each kind, then a
    // valid submit; the aiperf-shell policy (no error-streak terminal) is set
    // explicitly so all three malformed turns re-call the model.
    let text_reply = |content: &str, finish: FinishReason| ModelCallOutcome::Completed {
        message: ChatMessage {
            role: ChatRole::Assistant,
            content: Some(content.into()),
            tool_calls: vec![],
            tool_call_id: None,
            reasoning: None,
        },
        finish,
        usage: Usage::default(),
        record_uuid: Uuid::nil(),
        start_ns: 0,
        first_token_ns: None,
        end_ns: 0,
    };
    let model = HistoryProbeModel::new([
        text_reply("let me think out loud", FinishReason::Stop),
        text_reply("partial", FinishReason::Length),
        ModelCallOutcome::ModelOutputRejected {
            kind: aiperf_core::model::agent::trajectory::FormatErrorKind::TooManyToolCalls,
            record_uuid: Uuid::nil(),
        },
        response(&[("done", "submit")], Usage::default()),
    ]);
    let sink = TrajectorySink::memory();
    let tools = EchoToolDispatcher::new(Bytes::new());
    let mut spec = (*echo_spec(9, "task").unwrap()).clone();
    spec.limits.consecutive_format_errors = None;
    let outcome = terminal(
        AgentRunner::new(
            Rc::new(SimClock::new()),
            &model,
            Some(&tools),
            sink.clone(),
            SessionCancel::eval(),
        )
        .run(open(Arc::new(spec)))
        .await,
    );
    assert_eq!(outcome.stop, AgentStopReason::Submitted);
    assert_eq!(outcome.counters.format_errors, 3);
    assert_eq!(outcome.counters.model_calls, 4);
    let seen = model.seen.borrow();
    assert_eq!(seen.len(), 4);
    // The first call's history is the system and task messages only.
    assert_eq!(seen[0].len(), 2);
    // Each rejected turn appends exactly one message — the feedback
    // observation; the rejected assembly itself never enters history (its
    // bytes stay on the format_error record).
    assert_eq!(seen[1].len(), 3);
    assert_eq!(seen[2].len(), 4);
    assert_eq!(seen[3].len(), 5);
    // The no-tool-call feedback names the failure and the catalog's tools.
    let feedback = last_wire_message(&seen[1]);
    assert_eq!(feedback["role"], "user");
    let content = feedback["content"].as_str().expect("feedback content");
    assert!(content.contains("no valid tool call"), "{content}");
    assert!(content.contains("echo"), "{content}");
    assert!(content.contains("submit"), "{content}");
    // The length feedback is the oracle's re-issue-in-chunks message
    // with the session's configured output cap.
    let feedback = last_wire_message(&seen[2]);
    assert_eq!(feedback["role"], "user");
    let content = feedback["content"].as_str().expect("feedback content");
    assert!(content.contains("NONE of the actions"), "{content}");
    assert!(content.contains("4096 tokens"), "{content}");
    // The plan-level rejection carries no assembly, so no call count.
    let feedback = last_wire_message(&seen[3]);
    assert_eq!(feedback["role"], "user");
    let content = feedback["content"].as_str().expect("feedback content");
    assert!(
        content.contains("more tool calls than the per-response limit"),
        "{content}"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn unbounded_format_feedback_recovers_after_more_than_three_bad_turns() {
    let mut spec = (*echo_spec(10, "task").unwrap()).clone();
    spec.limits.consecutive_format_errors = None;
    let model = ScriptedModelClient::new((0..4).map(|_| response(&[], Usage::default())).chain(
        std::iter::once(response(&[("done", "submit")], Usage::default())),
    ));
    let sink = TrajectorySink::memory();
    let tools = EchoToolDispatcher::new(Bytes::new());
    let outcome = terminal(
        AgentRunner::new(
            Rc::new(SimClock::new()),
            &model,
            Some(&tools),
            sink.clone(),
            SessionCancel::eval(),
        )
        .run(open(Arc::new(spec)))
        .await,
    );
    assert_eq!(outcome.stop, AgentStopReason::Submitted);
    assert_eq!(outcome.counters.format_errors, 4);
    assert_eq!(outcome.counters.model_calls, 5);
    let started = records(&sink)
        .into_iter()
        .find_map(|record| match record.event {
            TrajectoryEvent::Started(started) => Some(started),
            _ => None,
        })
        .unwrap();
    let wire = serde_json::to_value(started.limits).unwrap();
    assert!(
        wire.get("consecutive_format_errors").is_none(),
        "absence must disclose unbounded feedback, not a fabricated cap"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn unbounded_tool_burst_executes_more_than_32_valid_calls() {
    let mut spec = (*echo_spec(2, "task").unwrap()).clone();
    spec.limits.max_tool_calls_per_turn = None;
    let ids: Vec<_> = (0..64).map(|n| format!("echo-{n}")).collect();
    let calls: Vec<_> = ids.iter().map(|id| (id.as_str(), "echo")).collect();
    let model = ScriptedModelClient::new([
        response(&calls, Usage::default()),
        response(&[("done", "submit")], Usage::default()),
    ]);
    let tools = EchoToolDispatcher::new(Bytes::from_static(b"ok"));
    let outcome = terminal(
        AgentRunner::new(
            Rc::new(SimClock::new()),
            &model,
            Some(&tools),
            TrajectorySink::memory(),
            SessionCancel::eval(),
        )
        .run(open(Arc::new(spec)))
        .await,
    );
    assert_eq!(outcome.stop, AgentStopReason::Submitted);
    assert_eq!(outcome.counters.format_errors, 0);
    assert_eq!(outcome.counters.tool_calls, 65);
}

#[test]
fn history_keeps_all_content_when_no_cap_is_authored() {
    let mut history = ChatHistory::default();
    let message = ChatMessage {
        role: ChatRole::User,
        content: Some("x".repeat(9 * 1024 * 1024)),
        tool_calls: vec![],
        tool_call_id: None,
        reasoning: None,
    };
    history.append(&message, None).unwrap();
    assert_eq!(history.content_bytes(), 9 * 1024 * 1024);
    assert!(history.messages()[0].len() > 8 * 1024 * 1024);
}

struct CancellingTools {
    started: RefCell<Vec<String>>,
    settled: RefCell<Vec<String>>,
    stop: CancelLatch,
}
#[async_trait(?Send)]
impl ToolDispatcher for CancellingTools {
    fn supports(&self, name: &str) -> bool {
        name == "echo"
    }
    async fn dispatch(&self, call: &ToolCall, cx: &ToolCallContext<'_>) -> ToolOutcome {
        self.started.borrow_mut().push(call.call_id.as_str().into());
        assert_eq!(cx.timeout_ns, Some(60_000_000_000));
        if call.call_id.as_str() == "b" {
            self.stop.fire(CancelSource::Operator);
        }
        cx.stop.cancelled().await;
        self.settled.borrow_mut().push(call.call_id.as_str().into());
        ToolOutcome {
            call_id: call.call_id.clone(),
            termination: ToolTermination::Interrupted,
            output: Bytes::new(),
            raw_output_bytes: 0,
            duration_ns: 0,
        }
    }
}
#[tokio::test(flavor = "current_thread")]
async fn cancellation_mid_batch_drains_started_calls_and_records_one_result_each() {
    let cancel = SessionCancel::eval();
    let tools = CancellingTools {
        started: RefCell::new(vec![]),
        settled: RefCell::new(vec![]),
        stop: cancel.stop.clone(),
    };
    let model = ScriptedModelClient::new([response(
        &[("a", "echo"), ("b", "echo"), ("c", "echo")],
        Usage::default(),
    )]);
    let sink = TrajectorySink::memory();
    // The proof needs three Shared calls in one batch, so it authors a
    // concurrency policy: the preset default is serial.
    let mut spec = (*echo_spec(9, "task").unwrap()).clone();
    spec.limits.max_parallel_tool_calls =
        std::num::NonZeroU8::new(aiperf_core::model::agent::spec::MAX_PARALLEL_TOOL_CALLS as u8)
            .expect("the ceiling is positive");
    let outcome = terminal(
        AgentRunner::new(
            Rc::new(SimClock::new()),
            &model,
            Some(&tools),
            sink.clone(),
            cancel,
        )
        .run(open(Arc::new(spec)))
        .await,
    );
    assert_eq!(
        outcome.stop,
        AgentStopReason::Cancelled {
            source: CancelSource::Operator
        }
    );
    assert_eq!(*tools.started.borrow(), ["a", "b"]);
    assert_eq!(tools.settled.borrow().len(), 2);
    let completed: Vec<_> = records(&sink)
        .into_iter()
        .filter_map(|r| match r.event {
            TrajectoryEvent::ToolCallCompleted(e) => Some(e.call_id.as_str().to_owned()),
            _ => None,
        })
        .collect();
    assert_eq!(completed, ["a", "b", "c"]);
}

#[tokio::test(flavor = "current_thread")]
async fn unknown_barrier_and_after_submit_observations_are_ordered() {
    let tools = EchoToolDispatcher::new(Bytes::from_static(b"ok"));
    let model = ScriptedModelClient::new([response(
        &[
            ("a", "echo"),
            ("b", "mystery"),
            ("s", "submit"),
            ("d", "echo"),
        ],
        Usage::default(),
    )]);
    let sink = TrajectorySink::memory();
    let outcome = terminal(
        AgentRunner::new(
            Rc::new(SimClock::new()),
            &model,
            Some(&tools),
            sink.clone(),
            SessionCancel::eval(),
        )
        .run(open(echo_spec(9, "task").unwrap()))
        .await,
    );
    assert_eq!(outcome.stop, AgentStopReason::Submitted);
    assert_eq!(outcome.counters.tool_calls, 4);
    let results: Vec<_> = records(&sink)
        .into_iter()
        .filter_map(|r| match r.event {
            TrajectoryEvent::ToolCallCompleted(e) => Some(e),
            _ => None,
        })
        .collect();
    assert_eq!(results[1].termination, ToolTermination::Exited { code: 2 });
    assert_eq!(
        results[3].termination,
        ToolTermination::Denied {
            reason: aiperf_core::model::agent::tool::DenyReason::AfterSubmit
        }
    );
}

/// The resolved `aiperf-shell-v1` preset spec (the runner gates the Harbor
/// wait-turn and submit double-confirm policies on the preset id).
fn shell_preset_spec(model_calls: u32) -> Arc<AgentSpec> {
    aiperf_workloads::agent::presets::resolve(
        AgentPresetId::AiperfShellV1,
        model_calls,
        "Fix the bug.",
        false,
    )
    .expect("the shell preset resolves")
}

/// A completed call with no tool calls: the terminus `"commands": []` analog.
fn empty_completion(content: Option<&str>) -> ModelCallOutcome {
    ModelCallOutcome::Completed {
        message: ChatMessage {
            role: ChatRole::Assistant,
            content: content.map(str::to_owned),
            tool_calls: vec![],
            tool_call_id: None,
            reasoning: None,
        },
        finish: FinishReason::Stop,
        usage: Usage::default(),
        record_uuid: Uuid::nil(),
        start_ns: 0,
        first_token_ns: None,
        end_ns: 0,
    }
}

/// A dispatcher for the shell preset's catalog that records dispatched names.
struct ShellSpyDispatcher {
    seen: RefCell<Vec<String>>,
}
#[async_trait(?Send)]
impl ToolDispatcher for ShellSpyDispatcher {
    fn supports(&self, tool: &str) -> bool {
        matches!(tool, "bash" | "bash_poll")
    }
    async fn dispatch(&self, call: &ToolCall, _: &ToolCallContext<'_>) -> ToolOutcome {
        self.seen.borrow_mut().push(call.name.clone());
        ToolOutcome {
            call_id: call.call_id.clone(),
            termination: ToolTermination::Exited { code: 0 },
            output: Bytes::from_static(b"ok"),
            raw_output_bytes: 2,
            duration_ns: 0,
        }
    }
}

/// The recorded tool outcomes of one run, in record order.
fn tool_outcomes(sink: &TrajectorySink) -> Vec<(String, ToolTermination, Bytes)> {
    records(sink)
        .into_iter()
        .filter_map(|record| match record.event {
            TrajectoryEvent::ToolCallCompleted(event) => Some((
                event.call_id.as_str().to_owned(),
                event.termination,
                event.output.payload().cloned().unwrap_or_default(),
            )),
            _ => None,
        })
        .collect()
}

#[tokio::test(flavor = "current_thread")]
async fn shell_preset_empty_commands_turn_is_a_legal_wait_not_a_format_error() {
    // Harbor bf991e49 terminus-json-plain: a parsed `"commands": []` is a
    // legal no-op wait (templates/terminus-json-plain.txt:48), so it must not burn
    // the format-error budget. Both the absent-content and whitespace-only
    // shapes are the dialect's empty batch.
    let model = HistoryProbeModel::new([
        empty_completion(None),
        empty_completion(Some("  \n  ")),
        response(&[("s1", "submit")], Usage::default()),
        response(&[("s2", "submit")], Usage::default()),
    ]);
    let tools = ShellSpyDispatcher {
        seen: RefCell::new(Vec::new()),
    };
    let sink = TrajectorySink::memory();
    let outcome = terminal(
        AgentRunner::new(
            Rc::new(SimClock::new()),
            &model,
            Some(&tools),
            sink.clone(),
            SessionCancel::eval(),
        )
        .run(open(shell_preset_spec(9)))
        .await,
    );
    assert_eq!(outcome.stop, AgentStopReason::Submitted);
    assert_eq!(
        outcome.counters.format_errors, 0,
        "a wait turn is not a format error"
    );
    // The wait turns are ordinary settled completions and still charge the
    // model-call budget: two waits plus the double-confirmed submit pair.
    assert_eq!(outcome.counters.model_calls, 4);
    assert!(
        records(&sink)
            .iter()
            .all(|record| !matches!(&record.event, TrajectoryEvent::FormatError(_))),
        "no format_error record is written for a wait turn"
    );
    // The wait is answered with an observation, so the next call's prompt
    // cannot be the byte-identical one that would deterministically repeat
    // the empty reply at the preset's temperature 0.
    let seen = model.seen.borrow();
    let observation = last_wire_message(&seen[1]);
    assert_eq!(observation["role"], "user");
    let content = observation["content"].as_str().expect("wait observation");
    assert!(content.contains("no-op wait"), "{content}");
    assert!(content.contains("bash_poll"), "{content}");
    // The empty assistant assembly itself never enters history: strict chat
    // dialects reject an assistant message with neither content nor calls.
    let assistant_messages = seen[1]
        .iter()
        .map(|message| serde_json::from_slice::<serde_json::Value>(message).unwrap())
        .filter(|message| message["role"] == "assistant")
        .count();
    assert_eq!(
        assistant_messages, 0,
        "no empty assistant assembly: {seen:?}"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn shell_preset_prose_only_reply_stays_a_no_tool_call_format_error() {
    // The dialect cannot distinguish prose-without-a-call from a malformed
    // reply: only the empty batch is the legal wait.
    let model = ScriptedModelClient::new([
        empty_completion(Some("let me think out loud")),
        response(&[("s1", "submit")], Usage::default()),
        response(&[("s2", "submit")], Usage::default()),
    ]);
    let tools = ShellSpyDispatcher {
        seen: RefCell::new(Vec::new()),
    };
    let sink = TrajectorySink::memory();
    let outcome = terminal(
        AgentRunner::new(
            Rc::new(SimClock::new()),
            &model,
            Some(&tools),
            sink.clone(),
            SessionCancel::eval(),
        )
        .run(open(shell_preset_spec(9)))
        .await,
    );
    assert_eq!(outcome.stop, AgentStopReason::Submitted);
    assert_eq!(outcome.counters.format_errors, 1);
    assert!(records(&sink).iter().any(|record| matches!(
        &record.event,
        TrajectoryEvent::FormatError(event)
            if event.kind == aiperf_core::model::agent::trajectory::FormatErrorKind::NoToolCall
    )));
}

#[tokio::test(flavor = "current_thread")]
async fn shell_preset_submit_double_confirm_executes_trailing_calls_first() {
    // Harbor bf991e49: the first submit's
    // completion still executes its commands, the submit is answered with
    // the confirmation observation, and only the next turn's submit settles.
    let model = ScriptedModelClient::new([
        response_args(
            &[
                ("b1", "bash", "{\"command\":\"ls\"}"),
                ("s1", "submit", "{}"),
            ],
            Usage::default(),
        ),
        response_args(
            &[
                ("s2", "submit", "{}"),
                ("b2", "bash", "{\"command\":\"ls\"}"),
            ],
            Usage::default(),
        ),
    ]);
    let tools = ShellSpyDispatcher {
        seen: RefCell::new(Vec::new()),
    };
    let sink = TrajectorySink::memory();
    let outcome = terminal(
        AgentRunner::new(
            Rc::new(SimClock::new()),
            &model,
            Some(&tools),
            sink.clone(),
            SessionCancel::eval(),
        )
        .run(open(shell_preset_spec(9)))
        .await,
    );
    assert_eq!(outcome.stop, AgentStopReason::Submitted);
    // The confirming (second turn's) submit is the recorded submit call.
    assert_eq!(
        outcome.submit_call,
        Some(aiperf_core::model::agent::trajectory::ModelCallIndex::new(
            1
        ))
    );
    let outcomes = tool_outcomes(&sink);
    // The first turn's bash ran before its submit's confirmation answer.
    assert_eq!(outcomes[0].0, "b1");
    assert_eq!(outcomes[0].1, ToolTermination::Exited { code: 0 });
    assert_eq!(outcomes[1].0, "s1");
    // The confirmation answer records its own termination, never an exit:
    // the record distinguishes it from the settling submit so replay/import
    // does not complete the trace at it.
    assert_eq!(outcomes[1].1, ToolTermination::ConfirmationAnswered);
    assert!(
        String::from_utf8_lossy(&outcomes[1].2).contains("Are you sure"),
        "the first submit is answered with the confirmation: {:?}",
        outcomes[1].2
    );
    // The confirming submit settles; its trailing call keeps the
    // Denied{AfterSubmit} answer.
    assert_eq!(outcomes[2].0, "s2");
    assert_eq!(outcomes[2].1, ToolTermination::Exited { code: 0 });
    assert_eq!(outcomes[3].0, "b2");
    assert_eq!(
        outcomes[3].1,
        ToolTermination::Denied {
            reason: aiperf_core::model::agent::tool::DenyReason::AfterSubmit
        }
    );
    // Only the first turn's bash ever dispatched.
    assert_eq!(*tools.seen.borrow(), vec!["bash".to_owned()]);
    assert_eq!(outcome.counters.format_errors, 0);
}

#[tokio::test(flavor = "current_thread")]
async fn a_reused_tool_call_id_is_a_format_error_not_a_trajectory_fault() {
    // The shell presets' double-confirm asks the model to submit twice; a
    // provider (or scripted/replay model) that recycles the tool-call id
    // answers with a completion the fold can never accept — declared ids are
    // session-unique, or the pending scan could read the new declaration as
    // answered by the old settlement. The runner settles that reply as the
    // model's format error (charged, recorded, answered with feedback), never
    // HarnessFault{TrajectoryWrite}: an ambiguous provider reply implicates
    // no storage.
    let rejected_usage = Usage {
        prompt_tokens: 10,
        cached_prompt_tokens: 4,
        completion_tokens: 5,
    };
    let model = HistoryProbeModel::new([
        response(&[("s1", "submit")], Usage::default()),
        response(&[("s1", "submit")], rejected_usage),
        response(&[("s2", "submit")], Usage::default()),
    ]);
    let tools = ShellSpyDispatcher {
        seen: RefCell::new(Vec::new()),
    };
    let sink = TrajectorySink::memory();
    let outcome = terminal(
        AgentRunner::new(
            Rc::new(SimClock::new()),
            &model,
            Some(&tools),
            sink.clone(),
            SessionCancel::eval(),
        )
        .run(open(shell_preset_spec(9)))
        .await,
    );
    // The streak survives the rejected middle turn (the format-rejected path
    // does not reset it), so the fresh-id third submit settles the session.
    assert_eq!(outcome.stop, AgentStopReason::Submitted);
    assert_eq!(
        outcome.submit_call,
        Some(aiperf_core::model::agent::trajectory::ModelCallIndex::new(
            2
        ))
    );
    assert_eq!(outcome.counters.format_errors, 1);
    assert_eq!(outcome.counters.model_calls, 3);
    // The rejected output consumed its reported tokens: the fold charges the
    // format error exactly like a completion (the two settled calls report no
    // usage, so the session counters are the rejected call's).
    assert_eq!(outcome.counters.uncached_input_tokens, 6);
    assert_eq!(outcome.counters.cached_input_tokens, 4);
    assert_eq!(outcome.counters.output_tokens, 5);
    let outcomes = tool_outcomes(&sink);
    // The first submit was answered with the confirmation; the recycled-id
    // completion never reached a tool batch; the confirming submit settled.
    assert_eq!(
        outcomes
            .iter()
            .map(|(id, ..)| id.as_str())
            .collect::<Vec<_>>(),
        vec!["s1", "s2"]
    );
    assert_eq!(outcomes[0].1, ToolTermination::ConfirmationAnswered);
    assert_eq!(outcomes[1].1, ToolTermination::Exited { code: 0 });
    // The rejected middle completion is the format-error record, never a
    // model_call_completed the fold must refuse. Its refused assembly and its
    // declared-call headers are retained losslessly, and its usage rides the
    // record verbatim.
    let format_error = records(&sink)
        .iter()
        .find_map(|record| match &record.event {
            TrajectoryEvent::FormatError(event) => Some(event.clone()),
            _ => None,
        })
        .expect("the recycled-id completion's format_error record");
    assert_eq!(
        format_error.kind,
        aiperf_core::model::agent::trajectory::FormatErrorKind::DuplicateToolCallId
    );
    assert_eq!(format_error.usage, rejected_usage);
    let refused: ChatMessage = serde_json::from_slice(
        format_error
            .message
            .as_ref()
            .and_then(|blob| blob.payload().cloned())
            .expect("the refused assembly is retained")
            .as_ref(),
    )
    .expect("the retained assembly is the rejected reply");
    assert_eq!(
        refused.tool_calls[0].id.as_str(),
        "s1",
        "the refused assembly declares the recycled id"
    );
    assert_eq!(
        format_error.tool_calls[0].call_id.as_str(),
        "s1",
        "the declared-call headers are retained with the record"
    );
    let completed_calls: Vec<u32> = records(&sink)
        .iter()
        .filter_map(|record| match &record.event {
            TrajectoryEvent::ModelCallCompleted(event) => Some(event.call.get()),
            _ => None,
        })
        .collect();
    assert_eq!(
        completed_calls,
        vec![0, 2],
        "the recycled-id completion settles as the format error, not a completion"
    );
    // The model reads the rejection: the confirming call's history ends with
    // the feedback observation naming the reused id.
    let feedback = last_wire_message(model.seen.borrow()[2].as_slice());
    assert!(
        feedback["content"]
            .as_str()
            .expect("the feedback carries text")
            .contains("reused a tool call id"),
        "the next request carries the DuplicateToolCallId feedback: {feedback}"
    );
    // The trajectory closes clean: no write path was ever at fault.
    let record_count = records(&sink).len() as u64;
    assert_eq!(
        sink.close().await.map(|reference| reference.records),
        Ok(record_count)
    );
}

#[tokio::test(flavor = "current_thread")]
async fn a_content_filtered_reuse_is_still_the_duplicate_id_format_error() {
    // The content-filter bypass must not smuggle a redeclared id into
    // ModelCompleted: the fold would refuse it there and the emit failure
    // would misreport as HarnessFault{TrajectoryWrite}. The duplicate-id
    // classification takes precedence; the refusal survives on the
    // format-error record's `finish` field.
    let mut filtered = response(&[("s1", "submit")], Usage::default());
    if let ModelCallOutcome::Completed { finish, .. } = &mut filtered {
        *finish = FinishReason::ContentFilter;
    }
    let model = ScriptedModelClient::new([
        response(&[("s1", "submit")], Usage::default()),
        filtered,
        response(&[("s2", "submit")], Usage::default()),
    ]);
    let tools = ShellSpyDispatcher {
        seen: RefCell::new(Vec::new()),
    };
    let sink = TrajectorySink::memory();
    let outcome = terminal(
        AgentRunner::new(
            Rc::new(SimClock::new()),
            &model,
            Some(&tools),
            sink.clone(),
            SessionCancel::eval(),
        )
        .run(open(shell_preset_spec(9)))
        .await,
    );
    assert_eq!(outcome.stop, AgentStopReason::Submitted);
    assert_eq!(outcome.counters.format_errors, 1);
    let format_error = records(&sink)
        .iter()
        .find_map(|record| match &record.event {
            TrajectoryEvent::FormatError(event) => Some(event.clone()),
            _ => None,
        })
        .expect("the filtered redeclaration's format_error record");
    assert_eq!(
        format_error.kind,
        aiperf_core::model::agent::trajectory::FormatErrorKind::DuplicateToolCallId
    );
    assert_eq!(format_error.finish, Some(FinishReason::ContentFilter));
    let completed_calls: Vec<u32> = records(&sink)
        .iter()
        .filter_map(|record| match &record.event {
            TrajectoryEvent::ModelCallCompleted(event) => Some(event.call.get()),
            _ => None,
        })
        .collect();
    assert_eq!(
        completed_calls,
        vec![0, 2],
        "the filtered redeclaration never became a completion"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn shell_preset_non_submit_turn_resets_the_confirmation_streak() {
    // Harbor bf991e49: a settled turn without
    // task_complete clears _pending_completion, so the confirmation is
    // re-asked when the model submits again later.
    let model = ScriptedModelClient::new([
        response(&[("s1", "submit")], Usage::default()),
        response_args(&[("b1", "bash", "{\"command\":\"ls\"}")], Usage::default()),
        response(&[("s3", "submit")], Usage::default()),
        response(&[("s4", "submit")], Usage::default()),
    ]);
    let tools = ShellSpyDispatcher {
        seen: RefCell::new(Vec::new()),
    };
    let sink = TrajectorySink::memory();
    let outcome = terminal(
        AgentRunner::new(
            Rc::new(SimClock::new()),
            &model,
            Some(&tools),
            sink.clone(),
            SessionCancel::eval(),
        )
        .run(open(shell_preset_spec(9)))
        .await,
    );
    assert_eq!(outcome.stop, AgentStopReason::Submitted);
    assert_eq!(outcome.counters.model_calls, 4);
    assert_eq!(
        outcome.submit_call,
        Some(aiperf_core::model::agent::trajectory::ModelCallIndex::new(
            3
        ))
    );
    let outcomes = tool_outcomes(&sink);
    // Both interrupted submit trials were answered with the confirmation,
    // and only the consecutive second one settled the session.
    assert_eq!(outcomes[0].1, ToolTermination::ConfirmationAnswered);
    assert!(
        String::from_utf8_lossy(&outcomes[0].2).contains("Are you sure"),
        "first submit asks: {:?}",
        outcomes[0].2
    );
    assert_eq!(outcomes[1].0, "b1");
    assert_eq!(outcomes[2].1, ToolTermination::ConfirmationAnswered);
    assert!(
        String::from_utf8_lossy(&outcomes[2].2).contains("Are you sure"),
        "the interrupted streak re-asks: {:?}",
        outcomes[2].2
    );
    assert_eq!(outcomes[3].1, ToolTermination::Exited { code: 0 });
    assert_eq!(String::from_utf8_lossy(&outcomes[3].2), "submitted");
}

#[tokio::test(flavor = "current_thread")]
async fn echo_preset_empty_reply_and_single_submit_are_unchanged() {
    // The wait-turn allowance and double-confirm are scoped to the shell
    // presets: echo keeps NoToolCall for an empty reply and settles on the
    // first submit.
    let model = ScriptedModelClient::new([
        response(&[], Usage::default()),
        response(&[("done", "submit")], Usage::default()),
    ]);
    let tools = EchoToolDispatcher::new(Bytes::new());
    let outcome = terminal(
        AgentRunner::new(
            Rc::new(SimClock::new()),
            &model,
            Some(&tools),
            TrajectorySink::memory(),
            SessionCancel::eval(),
        )
        .run(open(echo_spec(9, "task").unwrap()))
        .await,
    );
    assert_eq!(outcome.stop, AgentStopReason::Submitted);
    assert_eq!(outcome.counters.format_errors, 1);
    assert_eq!(outcome.counters.model_calls, 2);
    assert_eq!(
        outcome.submit_call,
        Some(aiperf_core::model::agent::trajectory::ModelCallIndex::new(
            1
        ))
    );
}

#[tokio::test(flavor = "current_thread")]
async fn all_unknown_turns_are_format_errors_but_mixed_turns_are_not() {
    let model = ScriptedModelClient::new(
        (0..3).map(|i| response(&[(&format!("x{i}"), "unknown")], Usage::default())),
    );
    let tools = EchoToolDispatcher::new(Bytes::new());
    let outcome = terminal(
        AgentRunner::new(
            Rc::new(SimClock::new()),
            &model,
            Some(&tools),
            TrajectorySink::memory(),
            SessionCancel::eval(),
        )
        .run(open(echo_spec(9, "task").unwrap()))
        .await,
    );
    assert_eq!(
        outcome.stop,
        AgentStopReason::FormatErrors { consecutive: 3 }
    );
    assert_eq!(outcome.counters.format_errors, 3);
    assert_eq!(outcome.counters.tool_calls, 0);
}

struct SettledCancelModel {
    abort: CancelLatch,
    completed: Cell<bool>,
}
#[async_trait(?Send)]
impl ModelClient for SettledCancelModel {
    async fn call(
        &self,
        _: &aiperf_workloads::agent::action::ModelCall,
        _: &ChatHistory,
    ) -> ModelCallOutcome {
        self.abort.cancelled().await;
        self.completed.set(true);
        ModelCallOutcome::Cancelled {
            source: self.abort.source().unwrap(),
        }
    }
}
#[test]
fn wall_deadline_fires_abort_but_does_not_drop_model_future() {
    let clock = Rc::new(SimClock::new());
    let model = Rc::new(SettledCancelModel {
        abort: CancelLatch::new(),
        completed: Cell::new(false),
    });
    let model_for_run = model.clone();
    let test_clock = clock.clone();
    let result = aiperf_core::clock::driver::drive_sim(clock, move |_| async move {
        let mut spec = (*echo_spec(2, "task").unwrap()).clone();
        spec.limits.wall_time_ns = NonZeroU64::new(100);
        let cancel = SessionCancel {
            stop: model_for_run.abort.child(),
            abort: model_for_run.abort.clone(),
            mode: SessionMode::Eval,
        };
        let tools = EchoToolDispatcher::new(Bytes::new());
        let outcome = terminal(
            AgentRunner::new(
                test_clock,
                &*model_for_run,
                Some(&tools),
                TrajectorySink::memory(),
                cancel,
            )
            .run(open(Arc::new(spec)))
            .await,
        );
        assert_eq!(
            outcome.stop,
            AgentStopReason::Limit {
                limit: AgentLimitKind::WallTime
            }
        );
        assert_eq!(outcome.ledger.wall_time_ns, 100);
    });
    assert!(!result.deadlocked);
    assert!(model.completed.get());
}

#[tokio::test(flavor = "current_thread")]
async fn usage_limits_and_context_projection_are_charged_exactly() {
    for (kind, cap) in [
        (AgentLimitKind::OutputTokens, 5),
        (AgentLimitKind::CachedInputTokens, 4),
        (AgentLimitKind::UncachedInputTokens, 6),
        (AgentLimitKind::TotalTokens, 15),
    ] {
        let mut spec = (*echo_spec(8, "task").unwrap()).clone();
        match kind {
            AgentLimitKind::OutputTokens => spec.limits.tokens.output = Some(cap),
            AgentLimitKind::CachedInputTokens => spec.limits.tokens.cached_input = Some(cap),
            AgentLimitKind::UncachedInputTokens => spec.limits.tokens.uncached_input = Some(cap),
            _ => spec.limits.tokens.total = Some(cap),
        }
        let model = ScriptedModelClient::new([response(
            &[("a", "echo")],
            Usage {
                prompt_tokens: 10,
                cached_prompt_tokens: 4,
                completion_tokens: 5,
            },
        )]);
        let tools = EchoToolDispatcher::new(Bytes::new());
        let outcome = terminal(
            AgentRunner::new(
                Rc::new(SimClock::new()),
                &model,
                Some(&tools),
                TrajectorySink::memory(),
                SessionCancel::eval(),
            )
            .run(open(Arc::new(spec)))
            .await,
        );
        assert_eq!(outcome.stop, AgentStopReason::Limit { limit: kind });
        assert_eq!(outcome.counters.model_calls, 1);
    }
    let mut spec = (*echo_spec(8, "task").unwrap()).clone();
    spec.limits.context_tokens = NonZeroU32::new(10);
    let model = ScriptedModelClient::new([]);
    let tools = EchoToolDispatcher::new(Bytes::new());
    let outcome = terminal(
        AgentRunner::new(
            Rc::new(SimClock::new()),
            &model,
            Some(&tools),
            TrajectorySink::memory(),
            SessionCancel::eval(),
        )
        .run(open(Arc::new(spec)))
        .await,
    );
    assert_eq!(outcome.stop, AgentStopReason::ContextOverflow);
    assert_eq!(outcome.counters.model_calls, 0);
}

#[tokio::test(flavor = "current_thread")]
async fn simclock_echo_channel_roundtrip_and_golden_capture() {
    // This fixture owns the complete generated bytes: attest that output,
    // rather than treating a raw/final length comparison as provenance.
    struct CheckedEcho {
        inner: EchoToolDispatcher,
        scope: PersistenceSecrets,
    }
    #[async_trait(?Send)]
    impl ToolDispatcher for CheckedEcho {
        fn supports(&self, tool: &str) -> bool {
            self.inner.supports(tool)
        }
        async fn dispatch(&self, call: &ToolCall, cx: &ToolCallContext<'_>) -> ToolOutcome {
            let outcome = self.inner.dispatch(call, cx).await;
            self.scope
                .retain_tool_output(
                    cx.planned_seq,
                    call.call_id.as_str(),
                    "generated-echo",
                    &outcome.output,
                    &[],
                )
                .unwrap();
            outcome
        }
    }
    let directory = tempfile::tempdir().unwrap();
    let scope = PersistenceSecrets::default();
    let store = TrajectoryStore::new().with_persistence_secrets(scope.clone());
    let sink = store
        .open(
            directory.path(),
            TrajectoryMode::Full,
            Default::default(),
            None,
        )
        .await
        .unwrap();
    let spec = echo_spec(4, "task").unwrap();
    let model = ScriptedModelClient::new([
        response(&[("e", "echo")], Usage::default()),
        response(&[("s", "submit")], Usage::default()),
    ]);
    let tools = CheckedEcho {
        inner: EchoToolDispatcher::new(Bytes::from_static(b"echo observation")),
        scope: scope.clone(),
    };
    let outcome = terminal(
        AgentRunner::new(
            Rc::new(SimClock::new()),
            &model,
            Some(&tools),
            sink.clone(),
            SessionCancel::eval(),
        )
        .with_persistence_scope(Some(scope.clone()))
        .run(open(spec.clone()))
        .await,
    );
    assert_eq!(outcome.stop, AgentStopReason::Submitted);
    assert!(!scope.session_withheld("echo-proof").unwrap());
    let ack = sink.close().await.unwrap();
    let trajectory = std::fs::read(directory.path().join("trajectory.jsonl")).unwrap();
    let index = std::fs::read(directory.path().join("blobs.idx")).unwrap();
    assert_eq!(
        trajectory.as_slice(),
        include_bytes!("../../gold/agent/echo.trajectory.jsonl.golden")
    );
    assert_eq!(
        index.as_slice(),
        include_bytes!("../../gold/agent/echo.blobs.idx")
    );
    use sha2::{Digest, Sha256};
    assert_eq!(ack.sha256, format!("{:x}", Sha256::digest(&trajectory)));
    let log: Vec<TrajectoryRecord> = std::str::from_utf8(&trajectory)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(ack.records, log.len() as u64);
    let resolver =
        aiperf_workloads::agent::blobs::FileBlobResolver::open(directory.path()).unwrap();
    let replay = AgentStateMachine::replay(spec, log.into_iter(), &resolver).unwrap();
    assert_eq!(replay.state().stop().unwrap().stop, outcome.stop);
    assert_eq!(*replay.state().counters(), outcome.counters);
    if std::env::var_os("AIPERF_CAPTURE_S2").is_some() {
        println!(
            "S2_TRAJECTORY_BEGIN\n{}S2_TRAJECTORY_END",
            String::from_utf8(trajectory).unwrap()
        );
        println!(
            "S2_INDEX_BEGIN\n{}S2_INDEX_END",
            String::from_utf8(index).unwrap()
        );
    }
}

#[tokio::test(flavor = "current_thread")]
async fn writer_enospc_surfaces_on_next_submit_or_close_not_as_success_ack() {
    let directory = tempfile::tempdir().unwrap();
    let store = TrajectoryStore::with_write_limit(0);
    let sink = store
        .open(
            directory.path(),
            TrajectoryMode::Full,
            Default::default(),
            None,
        )
        .await
        .unwrap();
    let tools = EchoToolDispatcher::new(Bytes::new());
    let model = ScriptedModelClient::echo_turns(1);
    let outcome = terminal(
        AgentRunner::new(
            Rc::new(SimClock::new()),
            &model,
            Some(&tools),
            sink.clone(),
            SessionCancel::eval(),
        )
        .run(open(echo_spec(1, "task").unwrap()))
        .await,
    );
    let close = sink.clone().close().await;
    assert_eq!(
        close,
        Err(aiperf_core::model::agent::trajectory::TrajectoryError::Io(
            std::io::ErrorKind::StorageFull
        ))
    );
    // The latched writer error is read before the closed flag, so the
    // post-close submit deterministically observes the latched kind.
    assert_eq!(
        sink.submit(
            AgentStateMachine::open(
                echo_spec(1, "task").unwrap(),
                AgentHeader {
                    session_id: "x".into(),
                    path: AgentPath::root(),
                    started_at_ns: 0,
                    definition_digest: echo_spec(1, "task").unwrap().definition_digest.clone(),
                    parent_call: None
                }
            )
            .1
        )
        .await,
        Err(aiperf_core::model::agent::trajectory::TrajectoryError::Io(
            std::io::ErrorKind::StorageFull
        ))
    );
    assert!(matches!(
        outcome.stop,
        AgentStopReason::Limit { .. }
            | AgentStopReason::HarnessFault {
                code: HarnessFaultCode::TrajectoryWrite
            }
    ));
}

#[tokio::test(flavor = "current_thread")]
async fn off_mode_close_acks_empty_checksum_and_creates_no_files() {
    let directory = tempfile::tempdir().unwrap();
    let store = TrajectoryStore::new();
    let sink = store
        .open(
            directory.path(),
            TrajectoryMode::Off,
            Default::default(),
            None,
        )
        .await
        .unwrap();
    let spec = echo_spec(1, "task").unwrap();
    sink.submit(
        AgentStateMachine::open(
            spec.clone(),
            AgentHeader {
                session_id: "x".into(),
                path: AgentPath::root(),
                started_at_ns: 0,
                definition_digest: spec.definition_digest.clone(),
                parent_call: None,
            },
        )
        .1,
    )
    .await
    .unwrap();
    let ack = sink.close().await.unwrap();
    assert!(ack.sha256.is_empty(), "Off makes no durable hash claim");
    assert_eq!(ack.records, 1);
    assert!(
        std::fs::read_dir(directory.path())
            .unwrap()
            .next()
            .is_none(),
        "Off creates no files"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn nofollow_create_new_rejects_preexisting_and_symlink_paths() {
    let directory = tempfile::tempdir().unwrap();
    std::fs::write(directory.path().join("trajectory.jsonl"), b"sentinel").unwrap();
    let store = TrajectoryStore::new();
    assert!(
        store
            .open(
                directory.path(),
                TrajectoryMode::Full,
                Default::default(),
                None
            )
            .await
            .is_err()
    );
    assert_eq!(
        std::fs::read(directory.path().join("trajectory.jsonl")).unwrap(),
        b"sentinel"
    );
    #[cfg(unix)]
    {
        let link_root = tempfile::tempdir().unwrap();
        std::os::unix::fs::symlink(directory.path(), link_root.path().join("link")).unwrap();
        assert!(
            store
                .open(
                    &link_root.path().join("link"),
                    TrajectoryMode::Full,
                    Default::default(),
                    None
                )
                .await
                .is_err()
        );
    }
}

#[test]
fn history_charges_content_not_identifiers_or_nonreplayed_reasoning() {
    let mut history = ChatHistory::default();
    let message = ChatMessage {
        role: ChatRole::Assistant,
        content: Some("é".into()),
        tool_calls: vec![],
        tool_call_id: None,
        reasoning: Some("uncharged".into()),
    };
    history.append(&message, Some(2)).unwrap();
    assert_eq!(history.content_bytes(), 2);
    assert!(history.append(&message, Some(3)).is_err());
    assert_eq!(history.messages().len(), 1);
    assert!(!String::from_utf8_lossy(&history.messages()[0]).contains("reasoning"));
}

#[tokio::test(flavor = "current_thread")]
async fn content_refusal_is_not_reclassified_as_zero_call_format_error() {
    let mut rejected = response(&[], Usage::default());
    if let ModelCallOutcome::Completed { finish, .. } = &mut rejected {
        *finish = FinishReason::ContentFilter;
    }
    let model = ScriptedModelClient::new([rejected]);
    let tools = EchoToolDispatcher::new(Bytes::new());
    let sink = TrajectorySink::memory();
    let outcome = terminal(
        AgentRunner::new(
            Rc::new(SimClock::new()),
            &model,
            Some(&tools),
            sink.clone(),
            SessionCancel::eval(),
        )
        .run(open(echo_spec(9, "task").unwrap()))
        .await,
    );
    assert_eq!(
        outcome.stop,
        AgentStopReason::ProviderFailed {
            class: aiperf_core::model::agent::stop::ProviderFailureClass::Refused
        }
    );
    assert_eq!(outcome.counters.format_errors, 0);
    assert!(
        records(&sink)
            .iter()
            .any(|r| matches!(r.event, TrajectoryEvent::ModelCallCompleted(_)))
    );
}

struct QueueModel {
    clock: Rc<SimClock>,
}
#[async_trait(?Send)]
impl ModelClient for QueueModel {
    async fn call(
        &self,
        _: &aiperf_workloads::agent::action::ModelCall,
        _: &ChatHistory,
    ) -> ModelCallOutcome {
        self.clock.advance_to(self.clock.now_ns() + 100);
        let mut result = response(&[("q", "submit")], Usage::default());
        if let ModelCallOutcome::Completed {
            start_ns, end_ns, ..
        } = &mut result
        {
            *start_ns = self.clock.now_ns();
            *end_ns = self.clock.now_ns();
        }
        result
    }
}
#[tokio::test(flavor = "current_thread")]
async fn queue_time_is_folded_and_subtracted_from_working_time() {
    let clock = Rc::new(SimClock::new());
    let model = QueueModel {
        clock: clock.clone(),
    };
    let tools = EchoToolDispatcher::new(Bytes::new());
    let mut spec = (*echo_spec(9, "task").unwrap()).clone();
    spec.limits.working_time_ns = NonZeroU64::new(1);
    let outcome = terminal(
        AgentRunner::new(
            clock,
            &model,
            Some(&tools),
            TrajectorySink::memory(),
            SessionCancel::eval(),
        )
        .run(open(Arc::new(spec)))
        .await,
    );
    assert_eq!(outcome.stop, AgentStopReason::Submitted);
    assert_eq!(outcome.ledger.wall_time_ns, 100);
    assert_eq!(outcome.ledger.queue_ns, 100);
    assert_eq!(outcome.ledger.working_time_ns(), 0);
}

struct LostTools {
    started: RefCell<Vec<String>>,
    drained: Cell<bool>,
}
#[async_trait(?Send)]
impl ToolDispatcher for LostTools {
    fn supports(&self, name: &str) -> bool {
        name == "echo"
    }
    async fn dispatch(&self, call: &ToolCall, cx: &ToolCallContext<'_>) -> ToolOutcome {
        self.started
            .borrow_mut()
            .push(call.call_id.as_str().to_owned());
        let termination = if call.call_id.as_str() == "b" {
            ToolTermination::SandboxLost
        } else {
            cx.stop.cancelled().await;
            self.drained.set(true);
            ToolTermination::Interrupted
        };
        ToolOutcome {
            call_id: call.call_id.clone(),
            termination,
            output: Bytes::new(),
            raw_output_bytes: 0,
            duration_ns: 0,
        }
    }
}
#[tokio::test(flavor = "current_thread")]
async fn sandbox_loss_drains_started_shared_calls_without_starting_later_ones() {
    let tools = LostTools {
        started: RefCell::new(vec![]),
        drained: Cell::new(false),
    };
    let model = ScriptedModelClient::new([response(
        &[("a", "echo"), ("b", "echo"), ("c", "echo")],
        Usage::default(),
    )]);
    let sink = TrajectorySink::memory();
    // Three Shared calls must be in flight together for this proof, so the test
    // authors a concurrency policy: the preset default is serial.
    let mut spec = (*echo_spec(9, "task").unwrap()).clone();
    spec.limits.max_parallel_tool_calls =
        std::num::NonZeroU8::new(aiperf_core::model::agent::spec::MAX_PARALLEL_TOOL_CALLS as u8)
            .expect("the ceiling is positive");
    let outcome = terminal(
        AgentRunner::new(
            Rc::new(SimClock::new()),
            &model,
            Some(&tools),
            sink.clone(),
            SessionCancel::eval(),
        )
        .run(open(Arc::new(spec)))
        .await,
    );
    assert_eq!(outcome.stop, AgentStopReason::SandboxLost);
    assert_eq!(*tools.started.borrow(), ["a", "b"]);
    assert!(tools.drained.get());
    assert_eq!(
        records(&sink)
            .iter()
            .filter(|r| matches!(r.event, TrajectoryEvent::ToolCallCompleted(_)))
            .count(),
        3
    );
}

#[test]
fn observation_utf8_head_tail_never_exceeds_bound() {
    let renderer = aiperf_workloads::agent::observation::ObservationRenderer(
        aiperf_core::model::agent::spec::ObservationSpec {
            max_bytes: 20,
            head_bytes: 10,
            tail_bytes: 10,
            format: aiperf_core::model::agent::spec::ObservationFormat::Plain,
        },
    );
    let result = ToolOutcome {
        call_id: ToolCallId::new("u").unwrap(),
        termination: ToolTermination::Exited { code: 0 },
        output: Bytes::from("é".repeat(30)),
        raw_output_bytes: 60,
        duration_ns: 0,
    };
    let content = renderer.render(&result).content.unwrap();
    assert!(content.len() <= 20);
    assert!(content.contains("[truncated]"));
}

#[tokio::test(flavor = "current_thread")]
async fn advancing_clock_echo_retains_realistic_observations() {
    let directory = tempfile::tempdir().unwrap();
    let store = TrajectoryStore::new();
    let sink = store
        .open(
            directory.path(),
            TrajectoryMode::Full,
            Default::default(),
            None,
        )
        .await
        .unwrap();
    let spec = echo_spec(500, "task").unwrap();
    let model = ScriptedModelClient::echo_turns(500);
    let tools = EchoToolDispatcher::new(Bytes::from(vec![b'x'; 10_000]));
    let clock = aiperf_core::clock::RealClock::new();
    let machine = AgentStateMachine::open(
        spec.clone(),
        AgentHeader {
            session_id: "advancing-clock".into(),
            path: AgentPath::root(),
            started_at_ns: aiperf_core::clock::Clock::now_ns(&*clock),
            definition_digest: spec.definition_digest.clone(),
            parent_call: None,
        },
    )
    .0;
    let outcome = terminal(
        AgentRunner::new(
            clock,
            &model,
            Some(&tools),
            sink.clone(),
            SessionCancel::eval(),
        )
        .run(machine)
        .await,
    );
    let ack = sink.close().await;
    assert_eq!(
        outcome.counters.model_calls, 500,
        "outcome={outcome:?}; ack={ack:?}"
    );
    assert_eq!(
        outcome.counters.tool_calls, 500,
        "outcome={outcome:?}; ack={ack:?}"
    );
    assert!(ack.is_ok());
}

#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn close_revalidates_every_deferred_blob_before_ack() {
    use aiperf_workloads::agent::action::AgentActionResult;
    #[derive(Clone, Copy, Debug)]
    enum Replacement {
        Symlink,
        SameLengthRegularFile,
    }
    for replacement in [Replacement::Symlink, Replacement::SameLengthRegularFile] {
        let root = tempfile::tempdir().unwrap();
        let fence_root = tempfile::tempdir().unwrap();
        let store = TrajectoryStore::new();
        let sink = store
            .open(root.path(), TrajectoryMode::Full, Default::default(), None)
            .await
            .unwrap();
        let spec = echo_spec(1, "task").unwrap();
        let (machine, started) = AgentStateMachine::open(
            spec.clone(),
            AgentHeader {
                session_id: "deferred".into(),
                path: AgentPath::root(),
                started_at_ns: 0,
                definition_digest: spec.definition_digest.clone(),
                parent_call: None,
            },
        );
        sink.submit(started).await.unwrap();
        let payload = Bytes::from_static(b"{}");
        let blob = sink.blob(payload).unwrap();
        let planned = machine
            .record(
                0,
                AgentActionResult::ModelPlanned {
                    call: aiperf_core::model::agent::trajectory::ModelCallIndex::new(0),
                    appended: vec![blob.clone()],
                    policy_records: Vec::new(),
                    tools: None,
                    sampling: blob,
                    max_output_tokens: Some(1),
                },
            )
            .pop()
            .unwrap();
        sink.submit(planned).await.unwrap();
        // The same writer's next Open ack is a FIFO fence for the prior writes.
        let fence = store
            .open(
                fence_root.path(),
                TrajectoryMode::Full,
                Default::default(),
                None,
            )
            .await
            .unwrap();
        let files: Vec<_> = std::fs::read_dir(root.path().join("blobs"))
            .unwrap()
            .map(|e| e.unwrap().path())
            .collect();
        assert_eq!(files.len(), 1, "same payload is physically stored once");
        let foreign = fence_root.path().join("untouched");
        std::fs::write(&foreign, b"{}").unwrap();
        std::fs::remove_file(&files[0]).unwrap();
        match replacement {
            Replacement::Symlink => {
                std::os::unix::fs::symlink(&foreign, &files[0]).unwrap();
            }
            Replacement::SameLengthRegularFile => {
                std::fs::write(&files[0], b"xx").unwrap();
            }
        }
        assert!(
            sink.close().await.is_err(),
            "no success checksum over {replacement:?} deferred blob replacement"
        );
        assert_eq!(std::fs::read(&foreign).unwrap(), b"{}");
        fence.close().await.unwrap();
    }
}

struct ProfileFormatModel {
    phase: CancelLatch,
    abort: CancelLatch,
    calls: Cell<u32>,
}
#[async_trait(?Send)]
impl ModelClient for ProfileFormatModel {
    async fn call(
        &self,
        _: &aiperf_workloads::agent::action::ModelCall,
        _: &ChatHistory,
    ) -> ModelCallOutcome {
        let n = self.calls.get() + 1;
        self.calls.set(n);
        if n == 3 {
            self.phase.fire(CancelSource::PhaseEnd);
        }
        assert!(
            !self.abort.token().is_cancelled(),
            "soft stop must not cancel the model call"
        );
        ModelCallOutcome::ModelOutputRejected {
            kind: aiperf_core::model::agent::trajectory::FormatErrorKind::NoToolCall,
            record_uuid: Uuid::nil(),
        }
    }
}
#[tokio::test(flavor = "current_thread")]
async fn real_profile_soft_stop_is_recorded_before_format_limit_and_named_phase_end() {
    // Settlement table: "The call's result is recorded as
    // usual; then the runner stops Cancelled{PhaseEnd} before the next action."
    let phase = CancelLatch::new();
    let cancel = SessionCancel::profile(&phase);
    let abort = cancel.abort.clone();
    let stop = cancel.stop.clone();
    let model = ProfileFormatModel {
        phase: phase.clone(),
        abort: abort.clone(),
        calls: Cell::new(0),
    };
    let sink = TrajectorySink::memory();
    let tools = EchoToolDispatcher::new(Bytes::new());
    let outcome = terminal(
        AgentRunner::new(
            Rc::new(SimClock::new()),
            &model,
            Some(&tools),
            sink.clone(),
            cancel,
        )
        .run(open(echo_spec(9, "task").unwrap()))
        .await,
    );
    assert_eq!(
        outcome.stop,
        AgentStopReason::Cancelled {
            source: CancelSource::PhaseEnd
        }
    );
    assert_eq!(outcome.counters.format_errors, 3);
    assert_eq!(model.calls.get(), 3);
    assert_eq!(abort.source(), None);
    assert_eq!(
        stop.source(),
        Some(CancelSource::Parent),
        "real phase child keeps its latch stamp"
    );
    let log = records(&sink);
    assert!(matches!(
        log[log.len() - 2].event,
        TrajectoryEvent::FormatError(_)
    ));
    assert!(matches!(
        log.last().unwrap().event,
        TrajectoryEvent::Stopped(_)
    ));
}

struct AbortParentModel {
    abort: CancelLatch,
}
#[async_trait(?Send)]
impl ModelClient for AbortParentModel {
    async fn call(
        &self,
        _: &aiperf_workloads::agent::action::ModelCall,
        _: &ChatHistory,
    ) -> ModelCallOutcome {
        self.abort.fire(CancelSource::Parent);
        response(&[("hard", "echo")], Usage::default())
    }
}
#[tokio::test(flavor = "current_thread")]
async fn real_profile_abort_parent_keeps_parent_not_phase_end() {
    // Settlement table: "Cancelled{source} for Operator, Parent, PhaseEnd".
    let phase = CancelLatch::new();
    let cancel = SessionCancel::profile(&phase);
    let model = AbortParentModel {
        abort: cancel.abort.clone(),
    };
    let sink = TrajectorySink::memory();
    let tools = EchoToolDispatcher::new(Bytes::new());
    let outcome = terminal(
        AgentRunner::new(
            Rc::new(SimClock::new()),
            &model,
            Some(&tools),
            sink.clone(),
            cancel,
        )
        .run(open(echo_spec(9, "task").unwrap()))
        .await,
    );
    assert_eq!(
        outcome.stop,
        AgentStopReason::Cancelled {
            source: CancelSource::Parent
        }
    );
    assert_eq!(outcome.counters.tool_calls, 0);
    assert!(
        records(&sink)
            .iter()
            .any(|r| matches!(r.event, TrajectoryEvent::ModelCallCompleted(_)))
    );
    assert_eq!(phase.source(), None);
}

struct AdmissionRefusal {
    calls: Cell<u32>,
    reason: aiperf_core::model::exchange::credit::TurnIssueRefusal,
}
#[async_trait(?Send)]
impl ModelClient for AdmissionRefusal {
    async fn call(
        &self,
        _: &aiperf_workloads::agent::action::ModelCall,
        _: &ChatHistory,
    ) -> ModelCallOutcome {
        self.calls.set(self.calls.get() + 1);
        ModelCallOutcome::Refused {
            reason: self.reason,
        }
    }
}
#[tokio::test(flavor = "current_thread")]
async fn real_profile_turn_zero_gate_is_not_started_once_without_cancel_or_stop_record() {
    // Settlement table, turn zero: "No session; transient as above" (release
    // slot/recheck admission). Never a PhaseEnd stop, fault, or runner retry.
    let phase = CancelLatch::new();
    let cancel = SessionCancel::profile(&phase);
    let handles = cancel.clone();
    let model = AdmissionRefusal {
        calls: Cell::new(0),
        reason: aiperf_core::model::exchange::credit::TurnIssueRefusal::IssuanceGate,
    };
    let sink = TrajectorySink::memory();
    let tools = EchoToolDispatcher::new(Bytes::new());
    let result = AgentRunner::new(
        Rc::new(SimClock::new()),
        &model,
        Some(&tools),
        sink.clone(),
        cancel,
    )
    .run(open(echo_spec(9, "task").unwrap()))
    .await;
    assert_eq!(
        result,
        AgentRunResult::NotStarted {
            refusal: aiperf_core::model::exchange::credit::TurnIssueRefusal::IssuanceGate
        }
    );
    assert_eq!(model.calls.get(), 1);
    assert_eq!(handles.abort.source(), None);
    assert_eq!(handles.stop.source(), None);
    assert_eq!(phase.source(), None);
    assert!(
        !records(&sink)
            .iter()
            .any(|r| matches!(r.event, TrajectoryEvent::Stopped(_)))
    );
}

#[tokio::test(flavor = "current_thread")]
async fn real_profile_continuation_gate_stops_phase_end() {
    // Settlement table, continuation: "Cancelled{PhaseEnd} (adaptive-scale
    // terminal gate)" — not the transient turn-zero row.
    let phase = CancelLatch::new();
    let cancel = SessionCancel::profile(&phase);
    let handles = cancel.clone();
    let model = ScriptedModelClient::new([
        response(&[("a", "echo")], Usage::default()),
        ModelCallOutcome::Refused {
            reason: aiperf_core::model::exchange::credit::TurnIssueRefusal::IssuanceGate,
        },
    ]);
    let tools = EchoToolDispatcher::new(Bytes::new());
    let outcome = terminal(
        AgentRunner::new(
            Rc::new(SimClock::new()),
            &model,
            Some(&tools),
            TrajectorySink::memory(),
            cancel,
        )
        .run(open(echo_spec(9, "task").unwrap()))
        .await,
    );
    assert_eq!(
        outcome.stop,
        AgentStopReason::Cancelled {
            source: CancelSource::PhaseEnd
        }
    );
    assert_eq!(outcome.counters.model_calls, 2);
    assert_eq!(handles.abort.source(), None);
    assert_eq!(handles.stop.source(), None);
}

#[tokio::test(flavor = "current_thread")]
async fn eval_turn_zero_stop_and_lifecycle_refusals_remain_unexpected() {
    // Settlement table: "Eval: impossible ... HarnessFault{UnexpectedRefusal}".
    for reason in [
        aiperf_core::model::exchange::credit::TurnIssueRefusal::StopCondition,
        aiperf_core::model::exchange::credit::TurnIssueRefusal::LifecycleRejected,
    ] {
        let model = AdmissionRefusal {
            calls: Cell::new(0),
            reason,
        };
        let tools = EchoToolDispatcher::new(Bytes::new());
        let outcome = terminal(
            AgentRunner::new(
                Rc::new(SimClock::new()),
                &model,
                Some(&tools),
                TrajectorySink::memory(),
                SessionCancel::eval(),
            )
            .run(open(echo_spec(9, "task").unwrap()))
            .await,
        );
        assert_eq!(
            outcome.stop,
            AgentStopReason::HarnessFault {
                code: HarnessFaultCode::UnexpectedRefusal
            }
        );
        assert_eq!(model.calls.get(), 1);
    }
}

/// A completed call with explicit argument text (the `response` helper's
/// arguments are always `{}`).
fn response_args(calls: &[(&str, &str, &str)], usage: Usage) -> ModelCallOutcome {
    ModelCallOutcome::Completed {
        message: ChatMessage {
            role: ChatRole::Assistant,
            content: None,
            tool_calls: calls
                .iter()
                .map(|(id, name, args)| ToolCallWire {
                    id: ToolCallId::new(*id).unwrap(),
                    kind: ToolCallKind::Function,
                    function: ToolCallFunction {
                        name: (*name).into(),
                        arguments: (*args).into(),
                    },
                })
                .collect(),
            tool_call_id: None,
            reasoning: None,
        },
        finish: FinishReason::ToolCalls,
        usage,
        record_uuid: Uuid::nil(),
        start_ns: 0,
        first_token_ns: None,
        end_ns: 0,
    }
}

/// A dispatcher that records the calls it actually receives.
struct SpyDispatcher {
    seen: RefCell<Vec<(String, String)>>,
}
#[async_trait(?Send)]
impl ToolDispatcher for SpyDispatcher {
    fn supports(&self, tool: &str) -> bool {
        tool == "bash"
    }
    async fn dispatch(&self, call: &ToolCall, _: &ToolCallContext<'_>) -> ToolOutcome {
        self.seen.borrow_mut().push((
            call.name.clone(),
            String::from_utf8_lossy(&call.args).into_owned(),
        ));
        ToolOutcome {
            call_id: call.call_id.clone(),
            termination: ToolTermination::Exited { code: 0 },
            output: Bytes::from_static(b"ok"),
            raw_output_bytes: 2,
            duration_ns: 0,
        }
    }
}

/// A catalog declaring bash{command: string} plus the built-in submit.
fn bash_spec(model_calls: u32) -> Arc<AgentSpec> {
    let mut spec = (*echo_spec(model_calls, "task").unwrap()).clone();
    let AgentProgram::ToolLoop(program) = &mut spec.program;
    program.tools = ToolCatalog::new(vec![
        ToolSpec {
            name: "bash".into(),
            description: None,
            parameters: Bytes::from_static(
                br#"{"type":"object","properties":{"command":{"type":"string"}},"required":["command"]}"#,
            ),
            concurrency: ToolConcurrency::Shared,
        },
        ToolSpec {
            name: "submit".into(),
            description: None,
            parameters: Bytes::from_static(br#"{"type":"object"}"#),
            concurrency: ToolConcurrency::Exclusive,
        },
    ])
    .unwrap();
    Arc::new(spec)
}

fn bash_utf8_spec(ceiling: Option<serde_json::Value>) -> Arc<AgentSpec> {
    let mut spec = bash_spec(9);
    let AgentProgram::ToolLoop(program) = &mut Arc::make_mut(&mut spec).program;
    let mut tools = program.tools.entries().to_vec();
    let mut schema = serde_json::json!({
        "type":"object", "required":["command"],
        "properties":{"command":{"type":"string","maxLength":3}}
    });
    if let Some(ceiling) = ceiling {
        schema["properties"]["command"]["x-aiperf-max-utf8-bytes"] = ceiling;
    }
    tools[0].parameters = serde_json::to_vec(&schema).unwrap().into();
    program.tools = ToolCatalog::new(tools).unwrap();
    spec
}

#[tokio::test(flavor = "current_thread")]
async fn utf8_byte_ceiling_rejects_multibyte_calls_before_dispatch() {
    let spy = SpyDispatcher {
        seen: RefCell::new(Vec::new()),
    };
    // All commands fit maxLength=3. Only the byte ceiling can refuse these
    // decoded strings; JSON escape/envelope bytes are not command authority.
    let model = ScriptedModelClient::new([
        response_args(
            &[("over", "bash", "{\"command\":\"ééé\"}")],
            Usage::default(),
        ),
        response_args(
            &[
                ("exact", "bash", "{\"command\":\"éé\"}"),
                ("mixed-over", "bash", "{\"command\":\"界é\"}"),
            ],
            Usage::default(),
        ),
        response(&[("done", "submit")], Usage::default()),
    ]);
    let sink = TrajectorySink::memory();
    let outcome = terminal(
        AgentRunner::new(
            Rc::new(SimClock::new()),
            &model,
            Some(&spy),
            sink.clone(),
            SessionCancel::eval(),
        )
        .run(open(bash_utf8_spec(Some(serde_json::json!(4)))))
        .await,
    );
    assert_eq!(outcome.stop, AgentStopReason::Submitted);
    assert_eq!(outcome.counters.format_errors, 1);
    assert_eq!(
        *spy.seen.borrow(),
        vec![("bash".to_owned(), "{\"command\":\"éé\"}".to_owned())]
    );
    let log = records(&sink);
    let invalid = log
        .iter()
        .find_map(|record| match &record.event {
            TrajectoryEvent::ToolCallCompleted(event) if event.call_id.as_str() == "mixed-over" => {
                Some(event)
            }
            _ => None,
        })
        .expect("invalid mixed-batch call is settled");
    assert_eq!(invalid.termination, ToolTermination::Exited { code: 2 });
    assert!(log.iter().all(|record| !matches!(&record.event,
        TrajectoryEvent::ToolCallCompleted(event) if event.call_id.as_str() == "over")));
}

#[tokio::test(flavor = "current_thread")]
async fn utf8_byte_ceiling_absence_preserves_character_only_catalog_behavior() {
    let spy = SpyDispatcher {
        seen: RefCell::new(Vec::new()),
    };
    let model = ScriptedModelClient::new([
        response_args(
            &[("unicode", "bash", "{\"command\":\"ééé\"}")],
            Usage::default(),
        ),
        response(&[("done", "submit")], Usage::default()),
    ]);
    let outcome = terminal(
        AgentRunner::new(
            Rc::new(SimClock::new()),
            &model,
            Some(&spy),
            TrajectorySink::memory(),
            SessionCancel::eval(),
        )
        .run(open(bash_utf8_spec(None)))
        .await,
    );
    assert_eq!(outcome.stop, AgentStopReason::Submitted);
    assert_eq!(outcome.counters.format_errors, 0);
    assert_eq!(spy.seen.borrow().len(), 1);
}

#[tokio::test(flavor = "current_thread")]
async fn utf8_byte_ceiling_malformed_catalog_refuses_before_model_or_dispatch() {
    for malformed in [
        serde_json::json!(0),
        serde_json::json!(-1),
        serde_json::json!(1.5),
        serde_json::json!("4"),
        serde_json::json!(true),
        serde_json::Value::Null,
    ] {
        let spy = SpyDispatcher {
            seen: RefCell::new(Vec::new()),
        };
        let model = ScriptedModelClient::new([response(&[("done", "submit")], Usage::default())]);
        let outcome = terminal(
            AgentRunner::new(
                Rc::new(SimClock::new()),
                &model,
                Some(&spy),
                TrajectorySink::memory(),
                SessionCancel::eval(),
            )
            .run(open(bash_utf8_spec(Some(malformed))))
            .await,
        );
        assert_eq!(
            outcome.stop,
            AgentStopReason::HarnessFault {
                code: HarnessFaultCode::UnsupportedTool
            }
        );
        assert_eq!(outcome.counters.model_calls, 0);
        assert!(spy.seen.borrow().is_empty());
    }
}

#[tokio::test(flavor = "current_thread")]
async fn schema_invalid_arguments_never_dispatch_and_count_as_format_errors() {
    // The AW runner-validation obligation: a call whose arguments violate the
    // tool's JSON Schema is the model's format error, settled on its own
    // call_id through the invalid-call observation — never the dispatcher,
    // where it would surface as an infrastructure fault (SandboxLost).
    let spy = SpyDispatcher {
        seen: RefCell::new(Vec::new()),
    };
    let model = ScriptedModelClient::new([
        // Turn 1: the only call is schema-invalid (command must be a string).
        response_args(&[("t0", "bash", "{\"command\":42}")], Usage::default()),
        // Turn 2: one valid and one schema-invalid call in the same batch.
        response_args(
            &[
                ("t1", "bash", "{\"command\":\"ls\"}"),
                ("t2", "bash", "{\"command\":7}"),
            ],
            Usage::default(),
        ),
        response(&[("t3", "submit")], Usage::default()),
    ]);
    let sink = TrajectorySink::memory();
    let outcome = terminal(
        AgentRunner::new(
            Rc::new(SimClock::new()),
            &model,
            Some(&spy),
            sink.clone(),
            SessionCancel::eval(),
        )
        .run(open(bash_spec(9)))
        .await,
    );
    assert_eq!(outcome.stop, AgentStopReason::Submitted);
    // Only the schema-valid call ever reached the dispatcher.
    assert_eq!(
        *spy.seen.borrow(),
        vec![("bash".to_string(), "{\"command\":\"ls\"}".to_string())]
    );
    // The all-invalid turn counted once toward the format-error budget; the
    // mixed turn is not a format error.
    assert_eq!(outcome.counters.format_errors, 1);
    let log = records(&sink);
    // The invalid batch member settled on its own call_id with the
    // invalid-call observation; the valid member exited 0.
    let completed: Vec<_> = log
        .iter()
        .filter_map(|r| match &r.event {
            TrajectoryEvent::ToolCallCompleted(e) => Some(e),
            _ => None,
        })
        .collect();
    let invalid = completed
        .iter()
        .find(|e| e.call_id.as_str() == "t2")
        .expect("the invalid call settles on its own call_id");
    assert_eq!(invalid.termination, ToolTermination::Exited { code: 2 });
    let valid = completed
        .iter()
        .find(|e| e.call_id.as_str() == "t1")
        .expect("the valid call completed");
    assert_eq!(valid.termination, ToolTermination::Exited { code: 0 });
    // The all-invalid turn planned no tools at all.
    assert!(
        completed.iter().all(|e| e.call_id.as_str() != "t0"),
        "a format-error turn never plans its calls"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn profile_turn_zero_refusals_are_transient_not_started() {
    // Settlement table: under profile a turn-zero refusal is a transient
    // no-session admission, never a harness fault; no latch fires and no
    // Stopped record is emitted. Eval keeps HarnessFault{UnexpectedRefusal}
    // (covered by eval_turn_zero_stop_and_lifecycle_refusals_remain_unexpected).
    for reason in [
        aiperf_core::model::exchange::credit::TurnIssueRefusal::StopCondition,
        aiperf_core::model::exchange::credit::TurnIssueRefusal::LifecycleRejected,
        aiperf_core::model::exchange::credit::TurnIssueRefusal::IssuanceGate,
    ] {
        let phase = CancelLatch::new();
        let cancel = SessionCancel::profile(&phase);
        let model = AdmissionRefusal {
            calls: Cell::new(0),
            reason,
        };
        let sink = TrajectorySink::memory();
        let tools = EchoToolDispatcher::new(Bytes::new());
        let result = AgentRunner::new(
            Rc::new(SimClock::new()),
            &model,
            Some(&tools),
            sink.clone(),
            cancel.clone(),
        )
        .run(open(echo_spec(9, "task").unwrap()))
        .await;
        assert_eq!(result, AgentRunResult::NotStarted { refusal: reason });
        assert_eq!(
            phase.source(),
            None,
            "no latch fires on a transient refusal"
        );
        assert_eq!(cancel.abort.source(), None);
        assert!(
            records(&sink)
                .iter()
                .all(|r| !matches!(r.event, TrajectoryEvent::Stopped(_))),
            "a transient admission emits no Stopped record"
        );
    }
}

#[tokio::test(flavor = "current_thread")]
async fn format_error_turns_charge_reported_usage() {
    // A Completed reclassified as a format error still consumed the tokens the
    // provider reported: the fold charges them to the token counters.
    let usage = Usage {
        prompt_tokens: 100,
        cached_prompt_tokens: 30,
        completion_tokens: 20,
    };
    let model = ScriptedModelClient::new([
        response(&[("x0", "unknown")], usage),
        response(&[("s", "submit")], Usage::default()),
    ]);
    let sink = TrajectorySink::memory();
    let tools = EchoToolDispatcher::new(Bytes::new());
    let outcome = terminal(
        AgentRunner::new(
            Rc::new(SimClock::new()),
            &model,
            Some(&tools),
            sink.clone(),
            SessionCancel::eval(),
        )
        .run(open(echo_spec(9, "task").unwrap()))
        .await,
    );
    assert_eq!(outcome.stop, AgentStopReason::Submitted);
    assert_eq!(outcome.counters.format_errors, 1);
    assert_eq!(outcome.counters.uncached_input_tokens, 70);
    assert_eq!(outcome.counters.cached_input_tokens, 30);
    assert_eq!(outcome.counters.output_tokens, 20);
    let charged = records(&sink).iter().any(|r| {
        matches!(
            &r.event,
            TrajectoryEvent::FormatError(e)
                if e.usage.prompt_tokens == 100
                    && e.usage.cached_prompt_tokens == 30
                    && e.usage.completion_tokens == 20
        )
    });
    assert!(
        charged,
        "the format_error record carries the reported usage"
    );
}

/// The exact assistant message a scripted call settled with, for byte-exact
/// retention assertions against the record's payloads.
fn rejected_message(content: Option<&str>, calls: &[(&str, &str, &str)]) -> ChatMessage {
    ChatMessage {
        role: ChatRole::Assistant,
        content: content.map(str::to_owned),
        tool_calls: calls
            .iter()
            .map(|(id, name, args)| ToolCallWire {
                id: ToolCallId::new(*id).unwrap(),
                kind: ToolCallKind::Function,
                function: ToolCallFunction {
                    name: (*name).into(),
                    arguments: (*args).into(),
                },
            })
            .collect(),
        tool_call_id: None,
        reasoning: None,
    }
}

fn rejected_call(message: ChatMessage, finish: FinishReason, usage: Usage) -> ModelCallOutcome {
    ModelCallOutcome::Completed {
        message,
        finish,
        usage,
        record_uuid: Uuid::nil(),
        start_ns: 0,
        first_token_ns: None,
        end_ns: 0,
    }
}

/// Find the one format_error record for `call` in the memory sink's log.
fn format_error_record(
    records: &[TrajectoryRecord],
    call: u32,
) -> aiperf_core::model::agent::trajectory::FormatErrorEvent {
    records
        .iter()
        .find_map(|record| match &record.event {
            TrajectoryEvent::FormatError(event) if event.call.get() == call => Some(event.clone()),
            _ => None,
        })
        .unwrap_or_else(|| panic!("a format_error record for call {call}: {records:?}"))
}

#[tokio::test(flavor = "current_thread")]
async fn a_rejected_call_retains_the_assembled_output_and_declared_call_bytes() {
    // The no-valid-tool-call class. The record carries the assembled
    // message and tool-call argument blobs, honestly labeled by the
    // format_error kind.
    let rejected = rejected_message(Some("I cannot decide"), &[("x0", "unknown", "{\"q\":1}")]);
    let expected_message = Bytes::from(serde_json::to_vec(&rejected).unwrap());
    let usage = Usage {
        prompt_tokens: 100,
        cached_prompt_tokens: 30,
        completion_tokens: 20,
    };
    let model = ScriptedModelClient::new([
        rejected_call(rejected, FinishReason::ToolCalls, usage),
        response(&[("s", "submit")], Usage::default()),
    ]);
    let tools = EchoToolDispatcher::new(Bytes::new());
    let sink = TrajectorySink::memory();
    let outcome = terminal(
        AgentRunner::new(
            Rc::new(SimClock::new()),
            &model,
            Some(&tools),
            sink.clone(),
            SessionCancel::eval(),
        )
        .run(open(echo_spec(9, "task").unwrap()))
        .await,
    );
    assert_eq!(outcome.stop, AgentStopReason::Submitted);
    assert_eq!(outcome.counters.format_errors, 1);
    let event = format_error_record(&records(&sink), 0);
    assert_eq!(
        event.kind,
        aiperf_core::model::agent::trajectory::FormatErrorKind::NoToolCall
    );
    assert_eq!(event.usage, usage, "the rejected call's usage is unchanged");
    assert_eq!(
        event.finish,
        Some(FinishReason::ToolCalls),
        "the record carries the provider finish exactly as a completion would"
    );
    assert_eq!(
        event.record_uuid,
        Some(Uuid::nil()),
        "the record keeps the join key to the request plane's raw capture"
    );
    let message = event
        .message
        .as_ref()
        .expect("the rejected assembled message is retained");
    assert_eq!(
        message.payload().map(Bytes::as_ref),
        Some(expected_message.as_ref()),
        "the retained payload is the exact native assembled message"
    );
    let [header] = &event.tool_calls[..] else {
        panic!("the rejected message's one declared call is retained: {event:?}");
    };
    assert_eq!(header.call_id.as_str(), "x0");
    assert_eq!(header.name, "unknown");
    assert_eq!(
        header.args.payload().map(Bytes::as_ref),
        Some(b"{\"q\":1}".as_slice()),
        "the declared call's raw argument bytes are retained verbatim"
    );
    assert_eq!(
        records(&sink)[2].blobs().len(),
        2,
        "the record's blob walk covers the message and the argument payload"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn a_length_finish_retains_the_partial_assembly_verbatim() {
    // The length class. The declared call's arguments are a
    // truncated JSON fragment — retention is verbatim, never revalidated.
    // Note: production can never emit this exact shape — the endpoint's
    // terminal assembly validates argument JSON (openai/chat.rs's
    // finish_typed_message) and would fail the stream MalformedStream
    // instead — so the fragment deliberately exercises the verbatim path
    // rather than a reachable production byte pattern.
    let rejected = rejected_message(None, &[("t", "echo", "{\"cmd\":\"wip")]);
    let expected_message = Bytes::from(serde_json::to_vec(&rejected).unwrap());
    let model = ScriptedModelClient::new([
        rejected_call(rejected, FinishReason::Length, Usage::default()),
        response(&[("s", "submit")], Usage::default()),
    ]);
    let tools = EchoToolDispatcher::new(Bytes::new());
    let sink = TrajectorySink::memory();
    let outcome = terminal(
        AgentRunner::new(
            Rc::new(SimClock::new()),
            &model,
            Some(&tools),
            sink.clone(),
            SessionCancel::eval(),
        )
        .run(open(echo_spec(9, "task").unwrap()))
        .await,
    );
    assert_eq!(outcome.stop, AgentStopReason::Submitted);
    assert_eq!(outcome.counters.format_errors, 1);
    let event = format_error_record(&records(&sink), 0);
    assert_eq!(
        event.kind,
        aiperf_core::model::agent::trajectory::FormatErrorKind::Length,
        "the length finish classifies ahead of call validity"
    );
    assert_eq!(event.finish, Some(FinishReason::Length));
    assert_eq!(event.record_uuid, Some(Uuid::nil()));
    let message = event
        .message
        .as_ref()
        .expect("the partial assembly is retained on the length finish");
    assert_eq!(
        message.payload().map(Bytes::as_ref),
        Some(expected_message.as_ref())
    );
    let [header] = &event.tool_calls[..] else {
        panic!("the truncated call is retained: {event:?}");
    };
    assert_eq!(
        header.args.payload().map(Bytes::as_ref),
        Some(b"{\"cmd\":\"wip".as_slice()),
        "the truncated argument bytes survive unmodified"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn an_over_authored_cap_reply_retains_every_declared_call() {
    // The runner-side per-turn cap class (an authored cap below the
    // provider's 32). Every declared call's bytes are retained, in order.
    let mut spec = (*echo_spec(9, "task").unwrap()).clone();
    spec.limits.max_tool_calls_per_turn = Some(std::num::NonZeroU32::new(1).unwrap());
    let rejected = rejected_message(
        None,
        &[("a", "echo", "{\"n\":1}"), ("b", "echo", "{\"n\":2}")],
    );
    let expected_message = Bytes::from(serde_json::to_vec(&rejected).unwrap());
    let model = ScriptedModelClient::new([
        rejected_call(rejected, FinishReason::ToolCalls, Usage::default()),
        response(&[("s", "submit")], Usage::default()),
    ]);
    let tools = EchoToolDispatcher::new(Bytes::new());
    let sink = TrajectorySink::memory();
    let outcome = terminal(
        AgentRunner::new(
            Rc::new(SimClock::new()),
            &model,
            Some(&tools),
            sink.clone(),
            SessionCancel::eval(),
        )
        .run(open(Arc::new(spec)))
        .await,
    );
    assert_eq!(outcome.stop, AgentStopReason::Submitted);
    assert_eq!(outcome.counters.format_errors, 1);
    let event = format_error_record(&records(&sink), 0);
    assert_eq!(
        event.kind,
        aiperf_core::model::agent::trajectory::FormatErrorKind::TooManyToolCalls
    );
    assert_eq!(
        event
            .message
            .and_then(|message| message.payload().cloned())
            .as_deref(),
        Some(expected_message.as_ref())
    );
    let names: Vec<&str> = event
        .tool_calls
        .iter()
        .map(|header| header.name.as_str())
        .collect();
    assert_eq!(names, ["echo", "echo"]);
    let args: Vec<&[u8]> = event
        .tool_calls
        .iter()
        .filter_map(|header| header.args.payload().map(Bytes::as_ref))
        .collect();
    assert_eq!(args, [b"{\"n\":1}".as_slice(), b"{\"n\":2}".as_slice()]);
}

#[tokio::test(flavor = "current_thread")]
async fn a_plan_level_rejection_keeps_the_assembly_absent() {
    // The endpoint refuses the stream before a finish frame on a plan-level
    // rejection, so no native assembly exists to retain: the record's payload
    // fields stay absent (never null) — the raw capture lane's bytes remain the
    // lossless record of that output. The issued request's record UUID is
    // present: it joins the rejected call to that raw capture.
    let model = ScriptedModelClient::new([
        ModelCallOutcome::ModelOutputRejected {
            kind: aiperf_core::model::agent::trajectory::FormatErrorKind::TooManyToolCalls,
            record_uuid: Uuid::nil(),
        },
        response(&[("s", "submit")], Usage::default()),
    ]);
    let tools = EchoToolDispatcher::new(Bytes::new());
    let sink = TrajectorySink::memory();
    let outcome = terminal(
        AgentRunner::new(
            Rc::new(SimClock::new()),
            &model,
            Some(&tools),
            sink.clone(),
            SessionCancel::eval(),
        )
        .run(open(echo_spec(9, "task").unwrap()))
        .await,
    );
    assert_eq!(outcome.stop, AgentStopReason::Submitted);
    assert_eq!(outcome.counters.format_errors, 1);
    let log = records(&sink);
    let event = format_error_record(&log, 0);
    assert_eq!(event.message, None);
    assert!(event.tool_calls.is_empty());
    assert_eq!(event.finish, None);
    assert_eq!(
        event.record_uuid,
        Some(Uuid::nil()),
        "the issued request's linkage is present on the plan-level record"
    );
    let record = log
        .iter()
        .find(|record| matches!(&record.event, TrajectoryEvent::FormatError(_)))
        .expect("the format_error record");
    let json = serde_json::to_string(record).expect("the record serializes");
    for field in ["message", "tool_calls", "finish"] {
        assert!(
            !json.contains(format!("\"{field}\"").as_str()),
            "absent fields never serialize, not even as null ({field}): {json}"
        );
    }
    assert!(
        json.contains("\"record_uuid\":\"00000000-0000-0000-0000-000000000000\""),
        "the plan-level record serializes its request linkage: {json}"
    );
    assert!(
        record.blobs().is_empty(),
        "a plan-level rejection's record references no payloads"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn format_error_retention_golden_capture() {
    // The on-disk artifact proof: a length-terminated call's rejected assembly
    // is written, indexed, hashed and replayable exactly like a completion's.
    let directory = tempfile::tempdir().unwrap();
    let store = TrajectoryStore::new();
    let sink = store
        .open(
            directory.path(),
            TrajectoryMode::Full,
            Default::default(),
            None,
        )
        .await
        .unwrap();
    let spec = echo_spec(4, "task").unwrap();
    // The truncated argument fragment is not a production-reachable shape
    // (the endpoint's terminal assembly validates argument JSON); it pins
    // verbatim, never-revalidated retention on disk.
    let rejected = rejected_message(Some("trunc"), &[("t", "echo", "{\"cmd\":\"wip")]);
    let expected_message = Bytes::from(serde_json::to_vec(&rejected).unwrap());
    let model = ScriptedModelClient::new([
        rejected_call(
            rejected,
            FinishReason::Length,
            Usage {
                prompt_tokens: 11,
                cached_prompt_tokens: 3,
                completion_tokens: 7,
            },
        ),
        response(&[("s", "submit")], Usage::default()),
    ]);
    let tools = EchoToolDispatcher::new(Bytes::from_static(b"echo observation"));
    let outcome = terminal(
        AgentRunner::new(
            Rc::new(SimClock::new()),
            &model,
            Some(&tools),
            sink.clone(),
            SessionCancel::eval(),
        )
        .run(open(spec.clone()))
        .await,
    );
    assert_eq!(outcome.stop, AgentStopReason::Submitted);
    assert_eq!(outcome.counters.format_errors, 1);
    let ack = sink.close().await.unwrap();
    let trajectory = std::fs::read(directory.path().join("trajectory.jsonl")).unwrap();
    let index = std::fs::read(directory.path().join("blobs.idx")).unwrap();
    assert_eq!(
        trajectory.as_slice(),
        include_bytes!("../../gold/agent/format_error.trajectory.jsonl.golden")
    );
    assert_eq!(
        index.as_slice(),
        include_bytes!("../../gold/agent/format_error.blobs.idx")
    );
    use sha2::{Digest, Sha256};
    assert_eq!(ack.sha256, format!("{:x}", Sha256::digest(&trajectory)));
    let log: Vec<TrajectoryRecord> = std::str::from_utf8(&trajectory)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(ack.records, log.len() as u64);
    use aiperf_workloads::agent::blobs::BlobResolver;
    let resolver =
        aiperf_workloads::agent::blobs::FileBlobResolver::open(directory.path()).unwrap();
    let event = format_error_record(&log, 0);
    assert_eq!(
        event.kind,
        aiperf_core::model::agent::trajectory::FormatErrorKind::Length
    );
    assert_eq!(event.finish, Some(FinishReason::Length));
    assert_eq!(event.record_uuid, Some(Uuid::nil()));
    // The native assembled readback is present on disk for the rejected call:
    // the stored reference resolves to the exact assembled bytes.
    let message = event
        .message
        .as_ref()
        .expect("the record references the assembly");
    let resolved = resolver.resolve(&message.reference()).unwrap();
    assert_eq!(resolved, expected_message);
    let [header] = &event.tool_calls[..] else {
        panic!("the record references the declared call: {event:?}");
    };
    let resolved_args = resolver.resolve(&header.args.reference()).unwrap();
    assert_eq!(
        resolved_args.as_ref(),
        b"{\"cmd\":\"wip".as_slice(),
        "the truncated call's raw bytes resolve from the blob store"
    );
    let replay = AgentStateMachine::replay(spec, log.into_iter(), &resolver).unwrap();
    assert_eq!(replay.state().stop().unwrap().stop, outcome.stop);
    assert_eq!(*replay.state().counters(), outcome.counters);
    if std::env::var_os("AIPERF_CAPTURE_S2").is_some() {
        println!(
            "S2_TRAJECTORY_BEGIN\n{}S2_TRAJECTORY_END",
            String::from_utf8(trajectory).unwrap()
        );
        println!(
            "S2_INDEX_BEGIN\n{}S2_INDEX_END",
            String::from_utf8(index).unwrap()
        );
    }
}

#[tokio::test(flavor = "current_thread")]
async fn summary_mode_writes_only_the_log() {
    let directory = tempfile::tempdir().unwrap();
    let store = TrajectoryStore::new();
    let sink = store
        .open(
            directory.path(),
            TrajectoryMode::Summary,
            Default::default(),
            None,
        )
        .await
        .unwrap();
    let spec = echo_spec(1, "task").unwrap();
    sink.submit(
        AgentStateMachine::open(
            spec.clone(),
            AgentHeader {
                session_id: "x".into(),
                path: AgentPath::root(),
                started_at_ns: 0,
                definition_digest: spec.definition_digest.clone(),
                parent_call: None,
            },
        )
        .1,
    )
    .await
    .unwrap();
    let ack = sink.close().await.unwrap();
    assert!(!ack.sha256.is_empty(), "Summary writes and hashes its log");
    assert_eq!(ack.records, 1);
    assert!(directory.path().join("trajectory.jsonl").exists());
    assert!(
        !directory.path().join("blobs").exists(),
        "Summary retains references only: no blob store"
    );
    assert!(
        !directory.path().join("blobs.idx").exists(),
        "Summary writes no blob index"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn an_uncompilable_catalog_is_an_open_time_unsupported_tool_refusal() {
    // Schema text that does not parse as JSON or does not compile as a JSON
    // Schema makes the catalog unexecutable as authored: the run is refused at
    // session open, before any model call.
    for parameters in [
        &b"{\"type\":\"not-a-type\"}"[..], // parses, fails schema compilation
        &b"{not json"[..],                 // does not even parse
        // An external reference: the deny-all retriever refuses it at compile
        // time regardless of feature unification.
        &b"{\"$ref\":\"https://example.com/schema.json\"}"[..],
    ] {
        let mut spec = (*echo_spec(1, "task").unwrap()).clone();
        let AgentProgram::ToolLoop(program) = &mut spec.program;
        program.tools = ToolCatalog::new(vec![
            ToolSpec {
                name: "bash".into(),
                description: None,
                parameters: Bytes::copy_from_slice(parameters),
                concurrency: ToolConcurrency::Shared,
            },
            ToolSpec {
                name: "submit".into(),
                description: None,
                parameters: Bytes::from_static(br#"{"type":"object"}"#),
                concurrency: ToolConcurrency::Exclusive,
            },
        ])
        .unwrap();
        let spy = SpyDispatcher {
            seen: RefCell::new(Vec::new()),
        };
        let model = ScriptedModelClient::echo_turns(1);
        let outcome = terminal(
            AgentRunner::new(
                Rc::new(SimClock::new()),
                &model,
                Some(&spy),
                TrajectorySink::memory(),
                SessionCancel::eval(),
            )
            .run(open(Arc::new(spec)))
            .await,
        );
        assert_eq!(
            outcome.stop,
            AgentStopReason::HarnessFault {
                code: HarnessFaultCode::UnsupportedTool
            }
        );
        assert_eq!(outcome.counters.model_calls, 0, "refused before issue");
        assert!(spy.seen.borrow().is_empty());
    }
}

/// One scripted call on a coherent timeline: the transport stamps start,
/// first-token and end instants on the run's clock as the call progresses.
struct TimelineCall {
    start_ns: i64,
    first_token_ns: Option<i64>,
    end_ns: i64,
    finish: FinishReason,
    calls: &'static [(&'static str, &'static str)],
}

/// A model client whose calls settle on their scripted timeline: the sim
/// clock advances to the scripted end instant as each call returns, so the
/// runner's emission-time clock reads sit after the scripted start and
/// first-token instants exactly as a live transport's would.
struct TimelineModel {
    clock: Rc<SimClock>,
    calls: RefCell<VecDeque<TimelineCall>>,
}
#[async_trait(?Send)]
impl ModelClient for TimelineModel {
    async fn call(
        &self,
        _: &aiperf_workloads::agent::action::ModelCall,
        _: &ChatHistory,
    ) -> ModelCallOutcome {
        let Some(scripted) = self.calls.borrow_mut().pop_front() else {
            return ModelCallOutcome::SettlementLost;
        };
        self.clock.advance_to(scripted.end_ns);
        let mut result = response(scripted.calls, Usage::default());
        if let ModelCallOutcome::Completed {
            start_ns,
            first_token_ns,
            end_ns,
            finish,
            ..
        } = &mut result
        {
            *start_ns = scripted.start_ns;
            *first_token_ns = scripted.first_token_ns;
            *end_ns = scripted.end_ns;
            *finish = scripted.finish;
        }
        result
    }
}

/// The kind string of one record's event, for order assertions.
fn kind_of(record: &TrajectoryRecord) -> &'static str {
    match &record.event {
        TrajectoryEvent::Started(_) => "started",
        TrajectoryEvent::ModelCallPlanned(_) => "model_call_planned",
        TrajectoryEvent::ModelCallFirstToken(_) => "model_call_first_token",
        TrajectoryEvent::ModelCallCompleted(_) => "model_call_completed",
        TrajectoryEvent::ModelCallFailed(_) => "model_call_failed",
        TrajectoryEvent::FormatError(_) => "format_error",
        TrajectoryEvent::BudgetRefused(_) => "budget_refused",
        TrajectoryEvent::ContextCompaction(_) => "context_compaction",
        TrajectoryEvent::ToolCallPlanned(_) => "tool_call_planned",
        TrajectoryEvent::ToolCallCompleted(_) => "tool_call_completed",
        TrajectoryEvent::Waited(_) => "waited",
        TrajectoryEvent::ChildStarted(_) => "child_started",
        TrajectoryEvent::ChildStopped(_) => "child_stopped",
        TrajectoryEvent::Stopped(_) => "stopped",
    }
}

#[tokio::test(flavor = "current_thread")]
async fn first_token_record_is_stamped_at_the_client_observed_instant() {
    let clock = Rc::new(SimClock::new());
    let model = TimelineModel {
        clock: clock.clone(),
        calls: RefCell::new(VecDeque::from([TimelineCall {
            start_ns: 10,
            first_token_ns: Some(40),
            end_ns: 100,
            finish: FinishReason::ToolCalls,
            calls: &[("s", "submit")],
        }])),
    };
    let tools = EchoToolDispatcher::new(Bytes::new());
    let sink = TrajectorySink::memory();
    let outcome = terminal(
        AgentRunner::new(
            clock,
            &model,
            Some(&tools),
            sink.clone(),
            SessionCancel::eval(),
        )
        .run(open(echo_spec(4, "task").unwrap()))
        .await,
    );
    assert_eq!(outcome.stop, AgentStopReason::Submitted);
    let records = records(&sink);
    // The runner's real order: the marker is still written at settlement,
    // immediately before the completion, and the deferred queue-wait
    // accounting follows it.
    let kinds: Vec<&str> = records.iter().map(kind_of).collect();
    assert_eq!(
        kinds,
        [
            "started",
            "model_call_planned",
            "model_call_first_token",
            "model_call_completed",
            "waited",
            "tool_call_planned",
            "tool_call_completed",
            "stopped",
        ]
    );
    let first_token = &records[2];
    assert_eq!(
        first_token.at_ns, 40,
        "stamped at the client's observed instant, not the settlement-time write"
    );
    let TrajectoryEvent::ModelCallFirstToken(event) = &first_token.event else {
        panic!("record 2 is the first-token marker: {records:?}");
    };
    assert_eq!(event.call.get(), 0);
    assert_eq!(
        records[3].at_ns, 100,
        "the completion keeps its emission-time stamp"
    );
    let TrajectoryEvent::Waited(waited) = &records[4].event else {
        panic!("record 4 is the deferred queue-wait accounting: {records:?}");
    };
    assert_eq!(waited.kind, WaitKind::Queue);
    assert_eq!(waited.ns, 10, "the admission-to-dispatch wait is unchanged");
    assert!(
        records[4].at_ns >= records[3].at_ns,
        "the deferred queue-wait record keeps a processing-time stamp"
    );
    assert_eq!(
        outcome.ledger.queue_ns, 10,
        "the folded queue wait is unchanged by the deferral"
    );
    assert!(
        records
            .windows(2)
            .all(|pair| pair[0].at_ns <= pair[1].at_ns),
        "the fold's non-decreasing at_ns invariant holds: {records:?}"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn first_token_record_keeps_its_format_error_gate() {
    let clock = Rc::new(SimClock::new());
    let model = TimelineModel {
        clock: clock.clone(),
        calls: RefCell::new(VecDeque::from([
            TimelineCall {
                start_ns: 10,
                first_token_ns: Some(40),
                end_ns: 100,
                finish: FinishReason::Length,
                calls: &[("t", "echo")],
            },
            TimelineCall {
                start_ns: 120,
                first_token_ns: Some(150),
                end_ns: 200,
                finish: FinishReason::ToolCalls,
                calls: &[("s", "submit")],
            },
        ])),
    };
    let tools = EchoToolDispatcher::new(Bytes::new());
    let sink = TrajectorySink::memory();
    let outcome = terminal(
        AgentRunner::new(
            clock,
            &model,
            Some(&tools),
            sink.clone(),
            SessionCancel::eval(),
        )
        .run(open(echo_spec(4, "task").unwrap()))
        .await,
    );
    assert_eq!(outcome.stop, AgentStopReason::Submitted);
    let records = records(&sink);
    let first_tokens: Vec<&TrajectoryRecord> = records
        .iter()
        .filter(|record| kind_of(record) == "model_call_first_token")
        .collect();
    assert_eq!(
        first_tokens.len(),
        1,
        "a format-error call observed a first token but records no marker: {records:?}"
    );
    assert_eq!(
        first_tokens[0].at_ns, 150,
        "the valid call's marker carries its own observed instant"
    );
    let TrajectoryEvent::ModelCallFirstToken(event) = &first_tokens[0].event else {
        unreachable!("filtered above");
    };
    assert_eq!(event.call.get(), 1, "the marker names the valid call");
    assert!(
        records
            .iter()
            .any(|record| matches!(&record.event, TrajectoryEvent::FormatError(error) if error.call.get() == 0)),
        "the rejected call settles as a format error: {records:?}"
    );
}
