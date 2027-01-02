// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The delegation loop's contract: carved and
//! capped child limits whose charges propagate, the parent-to-child cancel
//! cascade, and one dense deterministic `seq` across parent and children.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::num::{NonZeroU32, NonZeroU64};
use std::rc::Rc;
use std::sync::Arc;

use async_trait::async_trait;
use bytes::Bytes;
use uuid::Uuid;

use aiperf_core::clock::Clock;
use aiperf_core::clock::SimClock;
use aiperf_core::model::agent::cancel::CancelSource;
use aiperf_core::model::agent::limits::AgentCounters;
use aiperf_core::model::agent::limits::AgentLimitKind;
use aiperf_core::model::agent::limits::AgentTimeLedger;
use aiperf_core::model::agent::limits::ChildLimits;
use aiperf_core::model::agent::spec::AgentPresetId;
use aiperf_core::model::agent::spec::AgentProgram;
use aiperf_core::model::agent::spec::AgentSpec;
use aiperf_core::model::agent::spec::ToolConcurrency;
use aiperf_core::model::agent::stop::AgentStopReason;
use aiperf_core::model::agent::stop::ChildFault;
use aiperf_core::model::agent::stop::HarnessFaultCode;
use aiperf_core::model::agent::stop::ProviderFailureClass;
use aiperf_core::model::agent::tool::DenyReason;
use aiperf_core::model::agent::tool::ToolTermination;
use aiperf_core::model::agent::trajectory::AgentHeader;
use aiperf_core::model::agent::trajectory::AgentOutcome;
use aiperf_core::model::agent::trajectory::AgentPath;
use aiperf_core::model::agent::trajectory::TrajectoryEvent;
use aiperf_core::model::agent::trajectory::TrajectoryRecord;
use aiperf_core::model::agent::trajectory::Usage;
use aiperf_core::model::exchange::credit::TurnIssueRefusal;
use aiperf_core::model::exchange::measure::FinishReason;
use aiperf_core::model::exchange::wire::ChatMessage;
use aiperf_core::model::exchange::wire::ChatRole;
use aiperf_core::model::exchange::wire::ToolCallFunction;
use aiperf_core::model::exchange::wire::ToolCallId;
use aiperf_core::model::exchange::wire::ToolCallKind;
use aiperf_core::model::exchange::wire::ToolCallWire;
use aiperf_engine::kernel::agent::delegation::{
    ChildSession, ChildSessions, Reserved, carve, child_observation, run_child_session,
};
use aiperf_engine::kernel::agent::history::ChatHistory;
use aiperf_engine::kernel::agent::model::{ModelCallOutcome, ModelClient, ScriptedModelClient};
use aiperf_engine::kernel::agent::runner::{AgentRunResult, AgentRunner};
use aiperf_workloads::agent::action::AgentAction;
use aiperf_workloads::agent::api::cancel::CancelLatch;
use aiperf_workloads::agent::cancel::{SessionCancel, SessionMode};
use aiperf_workloads::agent::presets::{self, EchoToolDispatcher};
use aiperf_workloads::agent::state::AgentStateMachine;
use aiperf_workloads::agent::trajectory::TrajectorySink;

use crate::kernel_integration::fixtures::MapResolver;

/// One assistant turn declaring `calls` as `(id, name, arguments)`.
fn turn(calls: &[(&str, &str, &str)], completion_tokens: u32) -> ModelCallOutcome {
    ModelCallOutcome::Completed {
        message: ChatMessage {
            role: ChatRole::Assistant,
            content: None,
            tool_calls: calls
                .iter()
                .map(|(id, name, arguments)| ToolCallWire {
                    id: ToolCallId::new(*id).unwrap(),
                    kind: ToolCallKind::Function,
                    function: ToolCallFunction {
                        name: (*name).into(),
                        arguments: (*arguments).into(),
                    },
                })
                .collect(),
            tool_call_id: None,
            reasoning: None,
        },
        finish: FinishReason::ToolCalls,
        usage: Usage {
            prompt_tokens: 10,
            cached_prompt_tokens: 0,
            completion_tokens,
        },
        record_uuid: Uuid::nil(),
        start_ns: 0,
        first_token_ns: None,
        end_ns: 0,
    }
}

#[test]
fn format_feedback_grants_preserve_any_explicit_parent_or_child_cap() {
    for (parent_cap, child_cap, expected) in [
        (None, None, None),
        (Some(3u8), None, Some(3)),
        (None, Some(5), Some(5)),
        (Some(3), Some(5), Some(3)),
        (Some(5), Some(3), Some(3)),
    ] {
        let mut parent = presets::echo_spec(10, "task").unwrap().limits.clone();
        parent.children.max_depth = 2;
        parent.consecutive_format_errors = parent_cap.and_then(std::num::NonZeroU8::new);
        let mut request = parent.clone();
        request.consecutive_format_errors = child_cap.and_then(std::num::NonZeroU8::new);
        let grant = carve(
            &parent,
            &AgentCounters::default(),
            &AgentTimeLedger::default(),
            &Reserved::default(),
            &request,
        )
        .unwrap();
        assert_eq!(
            grant
                .consecutive_format_errors
                .map(std::num::NonZeroU8::get),
            expected
        );
    }
}

fn delegate(id: &str, instruction: &str) -> (String, &'static str, String) {
    (
        id.to_owned(),
        "delegate",
        serde_json::json!({ "instruction": instruction }).to_string(),
    )
}

fn turn_owned(calls: &[(String, &'static str, String)]) -> ModelCallOutcome {
    let borrowed: Vec<(&str, &str, &str)> = calls
        .iter()
        .map(|(id, name, args)| (id.as_str(), *name, args.as_str()))
        .collect();
    turn(&borrowed, 1)
}

/// The delegating echo program with `model_calls` and the given child bounds;
/// each child requests `child_model_calls`.
fn delegating_spec(
    model_calls: u32,
    children: ChildLimits,
    child_model_calls: u32,
    concurrency: ToolConcurrency,
) -> Arc<AgentSpec> {
    let mut spec = (*presets::resolve(AgentPresetId::Echo, model_calls, "root task", true)
        .expect("the delegating echo program resolves"))
    .clone();
    spec.limits.children = children;
    let AgentProgram::ToolLoop(program) = &mut spec.program;
    if concurrency == ToolConcurrency::Exclusive {
        let entries = program
            .tools
            .entries()
            .iter()
            .cloned()
            .map(|mut entry| {
                if entry.name == "delegate" {
                    entry.concurrency = ToolConcurrency::Exclusive;
                }
                entry
            })
            .collect();
        program.tools = aiperf_core::model::agent::spec::ToolCatalog::new(entries).unwrap();
    }
    let delegation = program.delegation.as_mut().expect("delegation enabled");
    delegation.child_limits = spec.limits.clone();
    delegation.child_limits.model_calls = NonZeroU32::new(child_model_calls).unwrap();
    Arc::new(spec)
}

fn open_root(spec: &Arc<AgentSpec>) -> AgentStateMachine {
    AgentStateMachine::open(
        spec.clone(),
        AgentHeader {
            session_id: "root".into(),
            path: AgentPath::root(),
            started_at_ns: 0,
            definition_digest: spec.definition_digest.clone(),
            parent_call: None,
        },
    )
    .0
}

fn records(sink: &TrajectorySink) -> Vec<TrajectoryRecord> {
    match sink {
        TrajectorySink::Memory(s) => s.records(),
        _ => panic!("memory fixture"),
    }
}

fn stopped(result: AgentRunResult) -> AgentOutcome {
    match result {
        AgentRunResult::Stopped(outcome) => outcome,
        other => panic!("the root is admitted: {other:?}"),
    }
}

/// What a child model does once its first call arrives.
#[derive(Clone)]
enum ChildScript {
    /// Settle these outcomes in order.
    Scripted(Vec<ModelCallOutcome>),
    /// Fire `latch` with `source`, then await the child's own abort token and
    /// settle `Cancelled` with the child's abort source (the request plane's
    /// cancellation path).
    FireThenAwaitAbort {
        latch: CancelLatch,
        source: CancelSource,
    },
    /// Fire `latch` with `source` as the first call arrives, then settle these
    /// outcomes in order (a soft stop lets the in-flight call complete).
    FireThenScripted {
        latch: CancelLatch,
        source: CancelSource,
        outcomes: Vec<ModelCallOutcome>,
    },
}

/// A model client that settles a cancelled call only after the session's
/// abort token fires, as the request plane does.
struct AbortAwareModel {
    abort: CancelLatch,
    fire: Option<(CancelLatch, CancelSource)>,
}

#[async_trait(?Send)]
impl ModelClient for AbortAwareModel {
    async fn call(
        &self,
        _call: &aiperf_workloads::agent::action::ModelCall,
        _history: &ChatHistory,
    ) -> ModelCallOutcome {
        if let Some((latch, source)) = &self.fire {
            latch.fire(*source);
        }
        self.abort.token().cancelled().await;
        ModelCallOutcome::Cancelled {
            source: self.abort.source().unwrap_or(CancelSource::Operator),
        }
    }
}

/// A scripted model that fires `latch` with `source` as its first call
/// arrives, then settles the script.
struct FiringModel {
    inner: ScriptedModelClient,
    fire: RefCell<Option<(CancelLatch, CancelSource)>>,
}

#[async_trait(?Send)]
impl ModelClient for FiringModel {
    async fn call(
        &self,
        call: &aiperf_workloads::agent::action::ModelCall,
        history: &ChatHistory,
    ) -> ModelCallOutcome {
        let fire = self.fire.borrow_mut().take();
        if let Some((latch, source)) = fire {
            latch.fire(source);
        }
        self.inner.call(call, history).await
    }
}

/// The test-side child runner: each child path runs its script over the
/// trial's shared sink, recursing through itself.
struct ScriptedChildren {
    clock: Rc<dyn Clock>,
    sink: Rc<TrajectorySink>,
    tools: EchoToolDispatcher,
    scripts: BTreeMap<Vec<u32>, ChildScript>,
    seen: RefCell<Vec<(AgentPath, ToolCallId, String, NonZeroU32)>>,
}

impl ScriptedChildren {
    fn new(clock: Rc<dyn Clock>, sink: Rc<TrajectorySink>) -> Self {
        Self {
            clock,
            sink,
            tools: EchoToolDispatcher::new(Bytes::from_static(b"ok")),
            scripts: BTreeMap::new(),
            seen: RefCell::new(Vec::new()),
        }
    }

    fn script(mut self, path: &[u32], script: ChildScript) -> Self {
        self.scripts.insert(path.to_vec(), script);
        self
    }
}

#[async_trait(?Send)]
impl ChildSessions for ScriptedChildren {
    async fn run_child(&self, child: ChildSession) -> AgentOutcome {
        let AgentProgram::ToolLoop(program) = &child.spec.program;
        self.seen.borrow_mut().push((
            child.path.clone(),
            child.parent_call.clone(),
            program.prompt.task.clone(),
            child.spec.limits.model_calls,
        ));
        let session_id = format!("child-{}", child.path);
        let script = self
            .scripts
            .get(child.path.segments())
            .cloned()
            .unwrap_or(ChildScript::Scripted(Vec::new()));
        match script {
            ChildScript::Scripted(outcomes) => {
                let model = ScriptedModelClient::new(outcomes);
                run_child_session(
                    self.clock.clone(),
                    &model,
                    Some(&self.tools),
                    self.sink.clone(),
                    self,
                    child,
                    session_id,
                    None,
                    None,
                )
                .await
            }
            ChildScript::FireThenScripted {
                latch,
                source,
                outcomes,
            } => {
                let model = FiringModel {
                    inner: ScriptedModelClient::new(outcomes),
                    fire: RefCell::new(Some((latch, source))),
                };
                run_child_session(
                    self.clock.clone(),
                    &model,
                    Some(&self.tools),
                    self.sink.clone(),
                    self,
                    child,
                    session_id,
                    None,
                    None,
                )
                .await
            }
            ChildScript::FireThenAwaitAbort { latch, source } => {
                let model = AbortAwareModel {
                    abort: child.cancel.abort.clone(),
                    fire: Some((latch, source)),
                };
                run_child_session(
                    self.clock.clone(),
                    &model,
                    Some(&self.tools),
                    self.sink.clone(),
                    self,
                    child,
                    session_id,
                    None,
                    None,
                )
                .await
            }
        }
    }
}

/// A child that echoes once and submits: two model calls, two tool calls.
fn echo_then_submit(prefix: &str) -> ChildScript {
    ChildScript::Scripted(vec![
        turn(&[(&format!("{prefix}-echo"), "echo", "{}")], 2),
        turn(&[(&format!("{prefix}-submit"), "submit", "{}")], 3),
    ])
}

fn bounds(max_live: u32, max_total: u32, max_depth: u32) -> ChildLimits {
    ChildLimits {
        max_live,
        max_total,
        max_depth,
    }
}

// ---------------------------------------------------------------- claim 1

fn base_limits() -> aiperf_core::model::agent::limits::AgentLimits {
    delegating_spec(10, bounds(2, 4, 2), 10, ToolConcurrency::Shared)
        .limits
        .clone()
}

#[test]
fn carve_grants_the_minimum_of_request_and_remaining() {
    let parent = base_limits();
    let mut request = parent.clone();
    request.model_calls = NonZeroU32::new(4).unwrap();
    let charged = AgentCounters {
        model_calls: 7,
        ..AgentCounters::default()
    };
    let granted = carve(
        &parent,
        &charged,
        &AgentTimeLedger::default(),
        &Reserved::default(),
        &request,
    )
    .expect("a grant");
    assert_eq!(granted.model_calls.get(), 3, "min(4, 10 - 7)");
    request.model_calls = NonZeroU32::new(2).unwrap();
    let granted = carve(
        &parent,
        &charged,
        &AgentTimeLedger::default(),
        &Reserved::default(),
        &request,
    )
    .unwrap();
    assert_eq!(granted.model_calls.get(), 2, "min(2, 3)");
    assert_eq!(
        granted.children.max_depth, 1,
        "a child has one less delegation depth"
    );
}

#[test]
fn carve_reserves_live_siblings_and_refuses_an_exhausted_budget() {
    let mut parent = base_limits();
    parent.tool_calls = NonZeroU32::new(6);
    parent.tokens.output = Some(100);
    parent.wall_time_ns = NonZeroU64::new(1_000);
    let mut request = parent.clone();
    request.model_calls = NonZeroU32::new(4).unwrap();
    request.tool_calls = NonZeroU32::new(4);
    request.tokens.output = Some(60);
    request.wall_time_ns = None;
    let charged = AgentCounters {
        model_calls: 1,
        tool_calls: 1,
        output_tokens: 10,
        ..AgentCounters::default()
    };
    let elapsed = AgentTimeLedger {
        wall_time_ns: 400,
        ..AgentTimeLedger::default()
    };
    let mut reserved = Reserved::default();
    let first = carve(&parent, &charged, &elapsed, &reserved, &request).unwrap();
    assert_eq!(first.model_calls.get(), 4);
    assert_eq!(first.tool_calls.map(NonZeroU32::get), Some(4));
    assert_eq!(first.tokens.output, Some(60));
    assert_eq!(
        first.wall_time_ns.map(NonZeroU64::get),
        Some(600),
        "time is the parent's remaining wall"
    );
    reserved.add(&first);
    let second = carve(&parent, &charged, &elapsed, &reserved, &request).unwrap();
    assert_eq!(second.model_calls.get(), 4, "10 - 1 - 4 = 5 remain");
    assert_eq!(
        second.tool_calls.map(NonZeroU32::get),
        Some(1),
        "6 - 1 - 4 = 1 remains"
    );
    assert_eq!(second.tokens.output, Some(30), "100 - 10 - 60 = 30 remain");
    assert_eq!(
        second.wall_time_ns.map(NonZeroU64::get),
        Some(600),
        "time is shared, never reserved"
    );
    reserved.add(&second);
    assert_eq!(
        carve(&parent, &charged, &elapsed, &reserved, &request),
        Err(DenyReason::ChildBudget),
        "the tool-call budget is exhausted by the live siblings"
    );
}

#[test]
fn carve_takes_per_session_caps_as_minimums_and_refuses_at_depth_zero() {
    let parent = base_limits();
    let mut request = parent.clone();
    request.history_bytes = NonZeroU32::new(1024);
    request.context_tokens = NonZeroU32::new(2048);
    request.children = bounds(8, 8, 8);
    let granted = carve(
        &parent,
        &AgentCounters::default(),
        &AgentTimeLedger::default(),
        &Reserved::default(),
        &request,
    )
    .unwrap();
    assert_eq!(granted.history_bytes.map(NonZeroU32::get), Some(1024));
    assert_eq!(granted.context_tokens.map(NonZeroU32::get), Some(2048));
    assert_eq!(granted.children, bounds(2, 4, 1));
    let mut leaf = parent.clone();
    leaf.children.max_depth = 0;
    assert_eq!(
        carve(
            &leaf,
            &AgentCounters::default(),
            &AgentTimeLedger::default(),
            &Reserved::default(),
            &request
        ),
        Err(DenyReason::ChildDepth)
    );
}

/// The child's granted limits are recorded and its charges fold into the
/// parent's counters, so the parent's model-call budget bounds the child's
/// calls too.
#[tokio::test(flavor = "current_thread")]
async fn a_child_is_capped_by_the_parent_remaining_and_its_charges_propagate() {
    // The root may make 4 calls; the child requests 10. After the root's
    // delegating call, 3 remain: the child gets min(10, 3) = 3 and uses 2.
    let spec = delegating_spec(4, bounds(1, 1, 1), 10, ToolConcurrency::Shared);
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let sink = TrajectorySink::memory();
    let children =
        ScriptedChildren::new(clock.clone(), sink.clone()).script(&[0], echo_then_submit("c0"));
    let model = ScriptedModelClient::new([
        turn_owned(&[delegate("d0", "subtask")]),
        turn(&[("s", "submit", "{}")], 4),
    ]);
    let tools = EchoToolDispatcher::new(Bytes::from_static(b"ok"));
    let outcome = stopped(
        AgentRunner::new(
            clock,
            &model,
            Some(&tools),
            sink.clone(),
            SessionCancel::eval(),
        )
        .with_children(&children)
        .run(open_root(&spec))
        .await,
    );
    assert_eq!(outcome.stop, AgentStopReason::Submitted);
    let seen = children.seen.borrow();
    assert_eq!(seen.len(), 1);
    assert_eq!(seen[0].0, AgentPath::root().child(0));
    assert_eq!(seen[0].1.as_str(), "d0");
    assert_eq!(seen[0].2, "subtask", "the instruction is the child's task");
    assert_eq!(seen[0].3.get(), 3, "min(10 requested, 3 remaining)");
    // Root: 2 own calls + child's 2; tool calls: delegate + submit + child's 2.
    assert_eq!(outcome.counters.model_calls, 4);
    assert_eq!(outcome.counters.tool_calls, 4);
    assert_eq!(outcome.counters.output_tokens, 1 + 4 + 2 + 3);
    let all = records(&sink);
    let started = all
        .iter()
        .find_map(|record| match &record.event {
            TrajectoryEvent::ChildStarted(event) => Some(event.clone()),
            _ => None,
        })
        .expect("child_started");
    assert_eq!(started.limits.model_calls.get(), 3);
    assert_eq!(started.program, spec.definition_digest);
    let child_stopped = all
        .iter()
        .find_map(|record| match &record.event {
            TrajectoryEvent::ChildStopped(event) => Some(event.clone()),
            _ => None,
        })
        .expect("child_stopped");
    assert_eq!(child_stopped.stop, AgentStopReason::Submitted);
    assert_eq!(child_stopped.counters.model_calls, 2);
    assert_eq!(child_stopped.counters.tool_calls, 2);
    assert_eq!(
        outcome.child_fault, None,
        "a child that finished carries no fault (control)"
    );
}

/// A child that exhausts the remaining budget leaves the parent at its limit.
#[tokio::test(flavor = "current_thread")]
async fn a_child_that_spends_the_remaining_budget_stops_the_parent_at_its_limit() {
    let spec = delegating_spec(3, bounds(1, 1, 1), 10, ToolConcurrency::Shared);
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let sink = TrajectorySink::memory();
    // The child is granted 2 calls and echoes twice without submitting.
    let children = ScriptedChildren::new(clock.clone(), sink.clone()).script(
        &[0],
        ChildScript::Scripted(vec![
            turn(&[("e1", "echo", "{}")], 1),
            turn(&[("e2", "echo", "{}")], 1),
        ]),
    );
    let model = ScriptedModelClient::new([turn_owned(&[delegate("d0", "subtask")])]);
    let tools = EchoToolDispatcher::new(Bytes::from_static(b"ok"));
    let outcome = stopped(
        AgentRunner::new(
            clock,
            &model,
            Some(&tools),
            sink.clone(),
            SessionCancel::eval(),
        )
        .with_children(&children)
        .run(open_root(&spec))
        .await,
    );
    assert_eq!(children.seen.borrow()[0].3.get(), 2);
    assert_eq!(
        outcome.stop,
        AgentStopReason::Limit {
            limit: AgentLimitKind::ModelCalls
        },
        "the child's two calls charged the root's third and last"
    );
    assert_eq!(outcome.counters.model_calls, 3);
}

// ---------------------------------------------------------------- claim 2

#[tokio::test(flavor = "current_thread")]
async fn cancelling_the_parent_cancels_its_child_with_parent_source() {
    let spec = delegating_spec(4, bounds(1, 1, 1), 2, ToolConcurrency::Shared);
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let sink = TrajectorySink::memory();
    let cancel = SessionCancel::eval();
    // The child's first call aborts the PARENT (as an operator would) and
    // then waits for the cascade to reach its own abort token.
    let children = ScriptedChildren::new(clock.clone(), sink.clone()).script(
        &[0],
        ChildScript::FireThenAwaitAbort {
            latch: cancel.abort.clone(),
            source: CancelSource::Operator,
        },
    );
    let model = ScriptedModelClient::new([turn_owned(&[delegate("d0", "subtask")])]);
    let tools = EchoToolDispatcher::new(Bytes::from_static(b"ok"));
    let outcome = stopped(
        AgentRunner::new(clock, &model, Some(&tools), sink.clone(), cancel)
            .with_children(&children)
            .run(open_root(&spec))
            .await,
    );
    assert_eq!(
        outcome.stop,
        AgentStopReason::Cancelled {
            source: CancelSource::Operator
        }
    );
    let all = records(&sink);
    let child_stop = all
        .iter()
        .find_map(|record| match &record.event {
            TrajectoryEvent::ChildStopped(event) => Some(event.stop),
            _ => None,
        })
        .expect("the child settles and is recorded");
    assert_eq!(
        child_stop,
        AgentStopReason::Cancelled {
            source: CancelSource::Parent
        }
    );
    let delegate_termination = all
        .iter()
        .find_map(|record| match &record.event {
            TrajectoryEvent::ToolCallCompleted(event) if event.call_id.as_str() == "d0" => {
                Some(event.termination)
            }
            _ => None,
        })
        .expect("the delegate call completes");
    assert_eq!(delegate_termination, ToolTermination::Interrupted);
}

#[tokio::test(flavor = "current_thread")]
async fn a_childs_cancel_never_reaches_the_parent() {
    let spec = delegating_spec(4, bounds(1, 1, 1), 2, ToolConcurrency::Shared);
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let sink = TrajectorySink::memory();
    let cancel = SessionCancel::eval();
    let parent_abort = cancel.abort.clone();
    let parent_stop = cancel.stop.clone();
    // The child aborts ITSELF: the model fires the child's own abort latch.
    struct SelfAbortingChildren(ScriptedChildren);
    #[async_trait(?Send)]
    impl ChildSessions for SelfAbortingChildren {
        async fn run_child(&self, child: ChildSession) -> AgentOutcome {
            let model = AbortAwareModel {
                abort: child.cancel.abort.clone(),
                fire: Some((child.cancel.abort.clone(), CancelSource::Operator)),
            };
            run_child_session(
                self.0.clock.clone(),
                &model,
                Some(&self.0.tools),
                self.0.sink.clone(),
                self,
                child,
                "child".into(),
                None,
                None,
            )
            .await
        }
    }
    let children = SelfAbortingChildren(ScriptedChildren::new(clock.clone(), sink.clone()));
    let model = ScriptedModelClient::new([
        turn_owned(&[delegate("d0", "subtask")]),
        turn(&[("s", "submit", "{}")], 1),
    ]);
    let tools = EchoToolDispatcher::new(Bytes::from_static(b"ok"));
    let outcome = stopped(
        AgentRunner::new(clock, &model, Some(&tools), sink.clone(), cancel)
            .with_children(&children)
            .run(open_root(&spec))
            .await,
    );
    assert_eq!(
        outcome.stop,
        AgentStopReason::Submitted,
        "the parent continues past its child's cancellation"
    );
    assert_eq!(parent_abort.source(), None);
    assert_eq!(parent_stop.source(), None);
    let child_stop = records(&sink)
        .iter()
        .find_map(|record| match &record.event {
            TrajectoryEvent::ChildStopped(event) => Some(event.stop),
            _ => None,
        })
        .unwrap();
    assert_eq!(
        child_stop,
        AgentStopReason::Cancelled {
            source: CancelSource::Operator
        }
    );
}

/// The stop-only cascade end to end: the parent's soft stop fires while its
/// child's call is in flight; the call completes (a soft stop never aborts),
/// and the child then stops `Cancelled{PhaseEnd}` by the stop-only `Parent`
/// row, never `Cancelled{Parent}`.
#[tokio::test(flavor = "current_thread")]
async fn a_parent_soft_stop_stops_a_live_child_at_phase_end() {
    let spec = delegating_spec(4, bounds(1, 1, 1), 3, ToolConcurrency::Shared);
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let sink = TrajectorySink::memory();
    let cancel = SessionCancel::eval();
    let parent_abort = cancel.abort.clone();
    let children = ScriptedChildren::new(clock.clone(), sink.clone()).script(
        &[0],
        ChildScript::FireThenScripted {
            latch: cancel.stop.clone(),
            source: CancelSource::PhaseEnd,
            outcomes: vec![
                turn(&[("c-echo", "echo", "{}")], 2),
                turn(&[("c-submit", "submit", "{}")], 3),
            ],
        },
    );
    let model = ScriptedModelClient::new([turn_owned(&[delegate("d0", "subtask")])]);
    let tools = EchoToolDispatcher::new(Bytes::from_static(b"ok"));
    let outcome = stopped(
        AgentRunner::new(clock, &model, Some(&tools), sink.clone(), cancel)
            .with_children(&children)
            .run(open_root(&spec))
            .await,
    );
    assert_eq!(
        outcome.stop,
        AgentStopReason::Cancelled {
            source: CancelSource::PhaseEnd
        }
    );
    assert_eq!(parent_abort.source(), None, "a soft stop is not an abort");
    let all = records(&sink);
    let child_completed_calls = all
        .iter()
        .filter(|record| {
            record.path.segments() == [0]
                && matches!(record.event, TrajectoryEvent::ModelCallCompleted(_))
        })
        .count();
    assert_eq!(
        child_completed_calls, 1,
        "the in-flight child call completes; no further call is issued"
    );
    let child_stop = all
        .iter()
        .find_map(|record| match &record.event {
            TrajectoryEvent::ChildStopped(event) => Some(event.stop),
            _ => None,
        })
        .expect("the child settles and is recorded");
    assert_eq!(
        child_stop,
        AgentStopReason::Cancelled {
            source: CancelSource::PhaseEnd
        }
    );
    let delegate_termination = all
        .iter()
        .find_map(|record| match &record.event {
            TrajectoryEvent::ToolCallCompleted(event) if event.call_id.as_str() == "d0" => {
                Some(event.termination)
            }
            _ => None,
        })
        .expect("the delegate call completes");
    assert_eq!(delegate_termination, ToolTermination::Interrupted);
}

/// A delegated child's turn zero is never a transient admission: a refusal
/// there settles as a continuation's, never `NotStarted` and never the eval
/// root's turn-zero `UnexpectedRefusal`.
#[tokio::test(flavor = "current_thread")]
async fn a_childs_turn_zero_refusal_settles_as_a_continuation() {
    for (mode, reason, expected) in [
        (
            SessionMode::Eval,
            TurnIssueRefusal::StopCondition,
            CancelSource::StopCondition,
        ),
        (
            SessionMode::Eval,
            TurnIssueRefusal::IssuanceGate,
            CancelSource::PhaseEnd,
        ),
        (
            SessionMode::Eval,
            TurnIssueRefusal::LifecycleRejected,
            CancelSource::PhaseEnd,
        ),
        (
            SessionMode::Profile,
            TurnIssueRefusal::IssuanceGate,
            CancelSource::PhaseEnd,
        ),
    ] {
        let spec = delegating_spec(4, bounds(1, 1, 1), 2, ToolConcurrency::Shared);
        let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
        let sink = TrajectorySink::memory();
        let cancel = match mode {
            SessionMode::Eval => SessionCancel::eval(),
            SessionMode::Profile => SessionCancel::profile(&CancelLatch::new()),
        };
        let children = ScriptedChildren::new(clock.clone(), sink.clone()).script(
            &[0],
            ChildScript::Scripted(vec![ModelCallOutcome::Refused { reason }]),
        );
        let model = ScriptedModelClient::new([
            turn_owned(&[delegate("d0", "subtask")]),
            turn(&[("s", "submit", "{}")], 1),
        ]);
        let tools = EchoToolDispatcher::new(Bytes::from_static(b"ok"));
        let outcome = stopped(
            AgentRunner::new(clock, &model, Some(&tools), sink.clone(), cancel)
                .with_children(&children)
                .run(open_root(&spec))
                .await,
        );
        assert_eq!(
            outcome.stop,
            AgentStopReason::Submitted,
            "{mode:?} {reason:?}: the parent continues"
        );
        let child_stop = records(&sink)
            .iter()
            .find_map(|record| match &record.event {
                TrajectoryEvent::ChildStopped(event) => Some(event.stop),
                _ => None,
            })
            .expect("the child settles and is recorded");
        assert_eq!(
            child_stop,
            AgentStopReason::Cancelled { source: expected },
            "{mode:?} {reason:?}"
        );
    }
}

#[test]
fn the_child_cancel_pair_cascades_down_only() {
    for parent in [
        SessionCancel::eval(),
        SessionCancel::profile(&CancelLatch::new()),
    ] {
        let child = parent.child();
        assert_eq!(child.mode, parent.mode);
        child.abort.fire(CancelSource::Operator);
        assert!(child.stop.token().is_cancelled(), "abort stops softly too");
        assert_eq!(parent.abort.source(), None);
        assert_eq!(parent.stop.source(), None);
        let child = parent.child();
        parent.stop.fire(CancelSource::PhaseEnd);
        assert_eq!(child.stop.source(), Some(CancelSource::Parent));
        assert_eq!(child.abort.source(), None, "a soft stop is not an abort");
        let child = parent.child();
        parent.abort.fire(CancelSource::Operator);
        assert_eq!(child.abort.source(), Some(CancelSource::Parent));
        assert!(child.abort.token().is_cancelled());
    }
}

// ---------------------------------------------------------------- claim 3

/// Two live siblings and one nested grandchild: the parent's records are in
/// call order, child paths are dense in call order, and every record across
/// the trial carries one dense `seq`.
async fn run_tree() -> (AgentOutcome, Vec<TrajectoryRecord>) {
    let spec = delegating_spec(20, bounds(2, 2, 2), 6, ToolConcurrency::Shared);
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let sink = TrajectorySink::memory();
    let children = ScriptedChildren::new(clock.clone(), sink.clone())
        .script(
            &[0],
            ChildScript::Scripted(vec![
                turn_owned(&[delegate("g0", "grandchild task")]),
                turn(&[("c0-submit", "submit", "{}")], 1),
            ]),
        )
        .script(&[1], echo_then_submit("c1"))
        .script(&[0, 0], echo_then_submit("g"));
    let model = ScriptedModelClient::new([
        turn_owned(&[delegate("d0", "first"), delegate("d1", "second")]),
        turn(&[("s", "submit", "{}")], 1),
    ]);
    let tools = EchoToolDispatcher::new(Bytes::from_static(b"ok"));
    let outcome = stopped(
        AgentRunner::new(
            clock,
            &model,
            Some(&tools),
            sink.clone(),
            SessionCancel::eval(),
        )
        .with_children(&children)
        .run(open_root(&spec))
        .await,
    );
    (outcome, records(&sink))
}

#[tokio::test(flavor = "current_thread")]
async fn one_dense_seq_and_deterministic_child_order_across_the_tree() {
    let (outcome, all) = run_tree().await;
    assert_eq!(outcome.stop, AgentStopReason::Submitted);
    for (index, record) in all.iter().enumerate() {
        assert_eq!(record.seq, index as u64, "one dense attempt-wide seq");
    }
    let mut last: BTreeMap<Vec<u32>, u64> = BTreeMap::new();
    for record in &all {
        if let Some(previous) = last.insert(record.path.segments().to_vec(), record.seq) {
            assert!(record.seq > previous, "each session's records increase");
        }
    }
    let sessions: Vec<Vec<u32>> = last.keys().cloned().collect();
    assert_eq!(sessions, vec![vec![], vec![0], vec![0, 0], vec![1]]);
    // The root's child records are in call order with dense paths.
    let root_children: Vec<(&'static str, AgentPath)> = all
        .iter()
        .filter(|record| record.path.is_root())
        .filter_map(|record| match &record.event {
            TrajectoryEvent::ChildStarted(event) => Some(("started", event.child.clone())),
            TrajectoryEvent::ChildStopped(event) => Some(("stopped", event.child.clone())),
            _ => None,
        })
        .collect();
    assert_eq!(
        root_children,
        vec![
            ("started", AgentPath::root().child(0)),
            ("started", AgentPath::root().child(1)),
            ("stopped", AgentPath::root().child(0)),
            ("stopped", AgentPath::root().child(1)),
        ]
    );
    // Each child's started record names the delegate call it answers.
    let parent_calls: BTreeMap<Vec<u32>, String> = all
        .iter()
        .filter_map(|record| match &record.event {
            TrajectoryEvent::Started(event) => event
                .parent_call
                .as_ref()
                .map(|call| (record.path.segments().to_vec(), call.as_str().to_owned())),
            _ => None,
        })
        .collect();
    assert_eq!(parent_calls[&vec![0]], "d0");
    assert_eq!(parent_calls[&vec![1]], "d1");
    assert_eq!(parent_calls[&vec![0, 0]], "g0");
    // The whole tree's charges reach the root: root 2 + [0] 2 + [0,0] 2 + [1] 2.
    assert_eq!(outcome.counters.model_calls, 8);
    // A second run is byte-identical: the order is deterministic.
    let (_, again) = run_tree().await;
    assert_eq!(
        serde_json::to_string(&all).unwrap(),
        serde_json::to_string(&again).unwrap()
    );
}

/// Every session's slice of the shared log replays to the live terminal
/// state (the parent's fold includes its children's charges through
/// `child_stopped`, and a child's mid-trial `started` folds).
#[tokio::test(flavor = "current_thread")]
async fn each_sessions_slice_of_the_shared_log_replays() {
    let (outcome, all) = run_tree().await;
    let spec = delegating_spec(20, bounds(2, 2, 2), 6, ToolConcurrency::Shared);
    let root: Vec<TrajectoryRecord> = all
        .iter()
        .filter(|record| record.path.is_root())
        .cloned()
        .collect();
    let replayed =
        AgentStateMachine::replay(spec.clone(), root.into_iter(), &MapResolver::default())
            .expect("the root's slice replays");
    assert_eq!(
        replayed.state().stop().map(|stop| stop.counters),
        Some(outcome.counters)
    );
    let child: Vec<TrajectoryRecord> = all
        .iter()
        .filter(|record| record.path == AgentPath::root().child(1))
        .cloned()
        .collect();
    let first_seq = child[0].seq;
    assert!(first_seq > 0, "a child's started record lands mid-attempt");
    AgentStateMachine::replay(spec, child.into_iter(), &MapResolver::default())
        .expect("a child's slice replays from its mid-attempt started record");
}

// ---------------------------------------------------------------- bounds

#[tokio::test(flavor = "current_thread")]
async fn max_live_batches_children_and_max_total_and_depth_deny_with_observations() {
    // max_live 1: two delegate calls run one after the other; max_total 1:
    // the second is denied; the child's own delegate is denied at depth 0.
    let spec = delegating_spec(10, bounds(1, 1, 1), 3, ToolConcurrency::Shared);
    let machine = open_root(&spec);
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let sink = TrajectorySink::memory();
    let children = ScriptedChildren::new(clock.clone(), sink.clone()).script(
        &[0],
        ChildScript::Scripted(vec![
            turn_owned(&[delegate("nested", "too deep")]),
            turn(&[("c-submit", "submit", "{}")], 1),
        ]),
    );
    let model = ScriptedModelClient::new([
        turn_owned(&[delegate("d0", "first"), delegate("d1", "second")]),
        turn(&[("s", "submit", "{}")], 1),
    ]);
    let tools = EchoToolDispatcher::new(Bytes::from_static(b"ok"));
    let outcome = stopped(
        AgentRunner::new(
            clock,
            &model,
            Some(&tools),
            sink.clone(),
            SessionCancel::eval(),
        )
        .with_children(&children)
        .run(machine)
        .await,
    );
    assert_eq!(outcome.stop, AgentStopReason::Submitted);
    let terminations: BTreeMap<String, ToolTermination> = records(&sink)
        .iter()
        .filter_map(|record| match &record.event {
            TrajectoryEvent::ToolCallCompleted(event) => {
                Some((event.call_id.as_str().to_owned(), event.termination))
            }
            _ => None,
        })
        .collect();
    assert_eq!(terminations["d0"], ToolTermination::Exited { code: 0 });
    assert_eq!(
        terminations["d1"],
        ToolTermination::Denied {
            reason: DenyReason::ChildTotal
        }
    );
    assert_eq!(
        terminations["nested"],
        ToolTermination::Denied {
            reason: DenyReason::ChildDepth
        }
    );
    assert_eq!(children.seen.borrow().len(), 1);
}

/// A root machine whose latest completed model call left three pending
/// `delegate` calls (`a`, `b`, `c`) and one `echo` (`d`).
fn machine_with_pending_delegates(spec: &Arc<AgentSpec>) -> AgentStateMachine {
    use aiperf_workloads::agent::action::AgentActionResult;
    let mut machine = open_root(spec);
    let mut resolver = MapResolver::default();
    for record in machine.record(
        1,
        AgentActionResult::ModelPlanned {
            call: aiperf_core::model::agent::trajectory::ModelCallIndex::new(0),
            appended: vec![],
            policy_records: Vec::new(),
            tools: None,
            sampling: resolver.store(Bytes::from_static(b"{}")),
            max_output_tokens: Some(1),
        },
    ) {
        machine.apply(&record).unwrap();
    }
    let header = |id: &str, name: &str, resolver: &mut MapResolver| {
        aiperf_core::model::agent::trajectory::ToolCallHeader {
            call_id: ToolCallId::new(id).unwrap(),
            name: name.into(),
            args: resolver.store(Bytes::from_static(br#"{"instruction":"x"}"#)),
        }
    };
    let calls = vec![
        header("a", "delegate", &mut resolver),
        header("b", "delegate", &mut resolver),
        header("c", "delegate", &mut resolver),
        header("d", "echo", &mut resolver),
    ];
    for record in machine.record(
        2,
        AgentActionResult::ModelCompleted {
            call: aiperf_core::model::agent::trajectory::ModelCallIndex::new(0),
            message: resolver.store(Bytes::from_static(b"{}")),
            tool_calls: calls,
            finish: FinishReason::ToolCalls,
            usage: Usage::default(),
            record_uuid: Uuid::nil(),
        },
    ) {
        machine.apply(&record).unwrap();
    }
    machine
}

fn delegate_batch_ids(machine: &AgentStateMachine) -> Vec<String> {
    let AgentAction::Delegate(batch) = machine.decide() else {
        panic!("a delegate batch first");
    };
    batch
        .iter()
        .map(|child| child.call.call_id.as_str().to_owned())
        .collect()
}

#[test]
fn decide_batches_delegate_calls_apart_and_up_to_max_live() {
    let spec = delegating_spec(10, bounds(2, 8, 1), 2, ToolConcurrency::Shared);
    let machine = machine_with_pending_delegates(&spec);
    assert_eq!(
        delegate_batch_ids(&machine),
        vec!["a", "b"],
        "at most max_live, in declared order"
    );
    let AgentAction::Delegate(batch) = machine.decide() else {
        unreachable!()
    };
    assert_eq!(batch[0].requested_limits.model_calls.get(), 2);
}

#[test]
fn decide_caps_a_delegate_batch_at_one_when_exclusive_or_max_live_is_zero() {
    let exclusive = delegating_spec(10, bounds(2, 8, 1), 2, ToolConcurrency::Exclusive);
    assert_eq!(
        delegate_batch_ids(&machine_with_pending_delegates(&exclusive)),
        vec!["a"],
        "an exclusive delegate is a batch of one"
    );
    let zero_live = delegating_spec(10, bounds(0, 8, 1), 2, ToolConcurrency::Shared);
    assert_eq!(
        delegate_batch_ids(&machine_with_pending_delegates(&zero_live)),
        vec!["a"],
        "a zero max_live still surfaces one call for the runner to deny"
    );
}

/// Refusals the runner decides before any child starts are observations on
/// the call's own id: `max_live` zero is `Denied{ChildLive}`, and a delegate
/// call trailing `submit` in the same turn is `Denied{AfterSubmit}` before
/// the session ends `Submitted` with no further model call.
#[tokio::test(flavor = "current_thread")]
async fn delegate_refusals_answer_on_their_own_call_ids() {
    let tools = EchoToolDispatcher::new(Bytes::from_static(b"ok"));
    let completed_terminations = |sink: &TrajectorySink| -> BTreeMap<String, ToolTermination> {
        records(sink)
            .iter()
            .filter_map(|record| match &record.event {
                TrajectoryEvent::ToolCallCompleted(event) => {
                    Some((event.call_id.as_str().to_owned(), event.termination))
                }
                _ => None,
            })
            .collect()
    };

    let spec = delegating_spec(4, bounds(0, 4, 1), 2, ToolConcurrency::Shared);
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let sink = TrajectorySink::memory();
    let children = ScriptedChildren::new(clock.clone(), sink.clone());
    let model = ScriptedModelClient::new([
        turn_owned(&[delegate("d0", "no room")]),
        turn(&[("s", "submit", "{}")], 1),
    ]);
    let outcome = stopped(
        AgentRunner::new(
            clock,
            &model,
            Some(&tools),
            sink.clone(),
            SessionCancel::eval(),
        )
        .with_children(&children)
        .run(open_root(&spec))
        .await,
    );
    assert_eq!(outcome.stop, AgentStopReason::Submitted);
    assert_eq!(
        completed_terminations(&sink)["d0"],
        ToolTermination::Denied {
            reason: DenyReason::ChildLive
        }
    );
    assert!(children.seen.borrow().is_empty(), "no child starts");

    let spec = delegating_spec(4, bounds(1, 4, 1), 2, ToolConcurrency::Shared);
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let sink = TrajectorySink::memory();
    let children = ScriptedChildren::new(clock.clone(), sink.clone());
    let model = ScriptedModelClient::new([turn_owned(&[
        ("s".to_owned(), "submit", "{}".to_owned()),
        delegate("d0", "too late"),
    ])]);
    let outcome = stopped(
        AgentRunner::new(
            clock,
            &model,
            Some(&tools),
            sink.clone(),
            SessionCancel::eval(),
        )
        .with_children(&children)
        .run(open_root(&spec))
        .await,
    );
    assert_eq!(outcome.stop, AgentStopReason::Submitted);
    assert_eq!(
        completed_terminations(&sink)["d0"],
        ToolTermination::Denied {
            reason: DenyReason::AfterSubmit
        }
    );
    assert!(children.seen.borrow().is_empty(), "no child starts");
    let model_calls = records(&sink)
        .iter()
        .filter(|record| matches!(record.event, TrajectoryEvent::ModelCallPlanned(_)))
        .count();
    assert_eq!(
        model_calls, 1,
        "the session ends without another model call"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn delegation_is_refused_at_open_when_it_cannot_execute() {
    let tools = EchoToolDispatcher::new(Bytes::from_static(b"ok"));
    // Enabled without a child runner.
    let spec = delegating_spec(4, bounds(1, 1, 1), 2, ToolConcurrency::Shared);
    let model = ScriptedModelClient::new([]);
    let outcome = stopped(
        AgentRunner::new(
            Rc::new(SimClock::new()),
            &model,
            Some(&tools),
            TrajectorySink::memory(),
            SessionCancel::eval(),
        )
        .run(open_root(&spec))
        .await,
    );
    assert_eq!(
        outcome.stop,
        AgentStopReason::HarnessFault {
            code: HarnessFaultCode::UnsupportedTool
        }
    );
    // A catalog naming `delegate` with delegation disabled.
    let mut disabled = (*spec).clone();
    let AgentProgram::ToolLoop(program) = &mut disabled.program;
    program.delegation = None;
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let sink = TrajectorySink::memory();
    let children = ScriptedChildren::new(clock.clone(), sink.clone());
    let outcome = stopped(
        AgentRunner::new(clock, &model, Some(&tools), sink, SessionCancel::eval())
            .with_children(&children)
            .run(open_root(&Arc::new(disabled)))
            .await,
    );
    assert_eq!(
        outcome.stop,
        AgentStopReason::HarnessFault {
            code: HarnessFaultCode::UnsupportedTool
        }
    );
    // Delegation enabled and a child runner attached, but the catalog omits
    // `delegate`: the model could never call the built-in.
    let mut omitted = (*spec).clone();
    let AgentProgram::ToolLoop(program) = &mut omitted.program;
    let entries = program
        .tools
        .entries()
        .iter()
        .filter(|entry| entry.name != "delegate")
        .cloned()
        .collect();
    program.tools = aiperf_core::model::agent::spec::ToolCatalog::new(entries).unwrap();
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let sink = TrajectorySink::memory();
    let children = ScriptedChildren::new(clock.clone(), sink.clone());
    let outcome = stopped(
        AgentRunner::new(clock, &model, Some(&tools), sink, SessionCancel::eval())
            .with_children(&children)
            .run(open_root(&Arc::new(omitted)))
            .await,
    );
    assert_eq!(
        outcome.stop,
        AgentStopReason::HarnessFault {
            code: HarnessFaultCode::UnsupportedTool
        }
    );
}

#[test]
fn child_observation_maps_the_stop_to_a_termination() {
    let path = AgentPath::root().child(2);
    let (termination, output) = child_observation(&path, &AgentStopReason::Submitted);
    assert_eq!(termination, ToolTermination::Exited { code: 0 });
    assert_eq!(output.as_ref(), br#"{"child":[2],"stop":"submitted"}"#);
    let cancelled = AgentStopReason::Cancelled {
        source: CancelSource::Parent,
    };
    assert_eq!(
        child_observation(&path, &cancelled).0,
        ToolTermination::Interrupted
    );
    assert_eq!(
        child_observation(&path, &AgentStopReason::SandboxLost).0,
        ToolTermination::SandboxLost
    );
    assert_eq!(
        child_observation(
            &path,
            &AgentStopReason::Limit {
                limit: AgentLimitKind::ModelCalls
            }
        )
        .0,
        ToolTermination::Exited { code: 1 }
    );
}

/// A delegate call is a tool call: the batch is cut at the remaining
/// tool-call budget, a child carved to zero tool calls is refused, and the
/// session then stops at its tool-call cap.
/// Limits settle before the submit barrier for delegate calls as for tools:
/// a `submit` that exhausts the tool-call budget ends the session
/// `Limit{ToolCalls}`, and a `delegate` call trailing it in the same turn is
/// left unanswered (no child, no `Denied{AfterSubmit}`).
#[tokio::test(flavor = "current_thread")]
async fn a_trailing_delegate_after_a_limit_exhausting_submit_stays_unanswered() {
    let mut spec = (*delegating_spec(10, bounds(1, 4, 1), 2, ToolConcurrency::Shared)).clone();
    spec.limits.tool_calls = NonZeroU32::new(1);
    let spec = Arc::new(spec);
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let sink = TrajectorySink::memory();
    let children = ScriptedChildren::new(clock.clone(), sink.clone());
    let model = ScriptedModelClient::new([turn_owned(&[
        ("s".to_owned(), "submit", "{}".to_owned()),
        delegate("d0", "too late"),
    ])]);
    let tools = EchoToolDispatcher::new(Bytes::from_static(b"ok"));
    let outcome = stopped(
        AgentRunner::new(
            clock,
            &model,
            Some(&tools),
            sink.clone(),
            SessionCancel::eval(),
        )
        .with_children(&children)
        .run(open_root(&spec))
        .await,
    );
    assert_eq!(
        outcome.stop,
        AgentStopReason::Limit {
            limit: AgentLimitKind::ToolCalls
        }
    );
    let answered: Vec<String> = records(&sink)
        .iter()
        .filter_map(|record| match &record.event {
            TrajectoryEvent::ToolCallCompleted(event) => Some(event.call_id.as_str().to_owned()),
            _ => None,
        })
        .collect();
    assert_eq!(
        answered,
        vec!["s".to_owned()],
        "the trailing delegate is unanswered"
    );
    assert!(children.seen.borrow().is_empty(), "no child starts");
}

#[tokio::test(flavor = "current_thread")]
async fn the_tool_call_budget_bounds_delegate_batches() {
    let mut spec = (*delegating_spec(10, bounds(2, 2, 1), 2, ToolConcurrency::Shared)).clone();
    spec.limits.tool_calls = NonZeroU32::new(1);
    let spec = Arc::new(spec);
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let sink = TrajectorySink::memory();
    let children = ScriptedChildren::new(clock.clone(), sink.clone());
    let model = ScriptedModelClient::new([turn_owned(&[
        delegate("d0", "first"),
        delegate("d1", "second"),
    ])]);
    let tools = EchoToolDispatcher::new(Bytes::from_static(b"ok"));
    let outcome = stopped(
        AgentRunner::new(
            clock,
            &model,
            Some(&tools),
            sink.clone(),
            SessionCancel::eval(),
        )
        .with_children(&children)
        .run(open_root(&spec))
        .await,
    );
    assert_eq!(
        outcome.stop,
        AgentStopReason::Limit {
            limit: AgentLimitKind::ToolCalls
        }
    );
    let planned: Vec<String> = records(&sink)
        .iter()
        .filter_map(|record| match &record.event {
            TrajectoryEvent::ToolCallPlanned(event) => Some(event.call_id.as_str().to_owned()),
            _ => None,
        })
        .collect();
    assert_eq!(
        planned,
        vec!["d0".to_owned()],
        "the batch is cut at the budget"
    );
    let d0 = records(&sink)
        .iter()
        .find_map(|record| match &record.event {
            TrajectoryEvent::ToolCallCompleted(event) => Some(event.termination),
            _ => None,
        })
        .unwrap();
    assert_eq!(
        d0,
        ToolTermination::Denied {
            reason: DenyReason::ChildBudget
        },
        "the delegate call spent the last tool call, leaving the child none"
    );
    assert!(children.seen.borrow().is_empty());
}

// ----------------------------------------------------------------

/// A child's provider death still answers its `delegate` call
/// `Exited{1}` and the parent still continues to its own `Submitted` — the
/// delegation contract is unchanged — but the root outcome carries the
/// typed fault, so trial classification can see the infrastructure death.
#[tokio::test(flavor = "current_thread")]
async fn a_childs_provider_death_reaches_the_root_outcome_as_a_typed_fault() {
    let spec = delegating_spec(4, bounds(1, 1, 1), 4, ToolConcurrency::Shared);
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let sink = TrajectorySink::memory();
    let children = ScriptedChildren::new(clock.clone(), sink.clone()).script(
        &[0],
        ChildScript::Scripted(vec![ModelCallOutcome::Failed {
            class: ProviderFailureClass::Unavailable,
        }]),
    );
    let model = ScriptedModelClient::new([
        turn_owned(&[delegate("d0", "subtask")]),
        turn(&[("s", "submit", "{}")], 1),
    ]);
    let tools = EchoToolDispatcher::new(Bytes::from_static(b"ok"));
    let outcome = stopped(
        AgentRunner::new(
            clock,
            &model,
            Some(&tools),
            sink.clone(),
            SessionCancel::eval(),
        )
        .with_children(&children)
        .run(open_root(&spec))
        .await,
    );
    assert_eq!(
        outcome.stop,
        AgentStopReason::Submitted,
        "the parent still recovers and submits"
    );
    assert_eq!(
        outcome.child_fault,
        Some(ChildFault::ProviderFailed {
            class: ProviderFailureClass::Unavailable
        }),
        "the child's infrastructure death rides the outcome to the classifier"
    );
    let all = records(&sink);
    // The observation contract is byte-unchanged: the delegate call is
    // answered Exited{1}, and the child_stopped record keeps the exact stop.
    let completed = all
        .iter()
        .find_map(|record| match &record.event {
            TrajectoryEvent::ToolCallCompleted(event) if event.call_id.as_str() == "d0" => {
                Some(event)
            }
            _ => None,
        })
        .expect("the delegate call completed");
    assert_eq!(completed.termination, ToolTermination::Exited { code: 1 });
    let child_stopped = all
        .iter()
        .find_map(|record| match &record.event {
            TrajectoryEvent::ChildStopped(event) => Some(event.clone()),
            _ => None,
        })
        .expect("child_stopped");
    assert_eq!(
        child_stopped.stop,
        AgentStopReason::ProviderFailed {
            class: ProviderFailureClass::Unavailable
        }
    );
}

/// A child's harness fault propagates the same way: the parent finishes
/// ordinarily, and the outcome names the invariant break.
#[tokio::test(flavor = "current_thread")]
async fn a_childs_harness_fault_reaches_the_root_outcome() {
    let spec = delegating_spec(4, bounds(1, 1, 1), 4, ToolConcurrency::Shared);
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let sink = TrajectorySink::memory();
    let children = ScriptedChildren::new(clock.clone(), sink.clone()).script(
        &[0],
        ChildScript::Scripted(vec![ModelCallOutcome::SettlementLost]),
    );
    let model = ScriptedModelClient::new([
        turn_owned(&[delegate("d0", "subtask")]),
        turn(&[("s", "submit", "{}")], 1),
    ]);
    let tools = EchoToolDispatcher::new(Bytes::from_static(b"ok"));
    let outcome = stopped(
        AgentRunner::new(
            clock,
            &model,
            Some(&tools),
            sink.clone(),
            SessionCancel::eval(),
        )
        .with_children(&children)
        .run(open_root(&spec))
        .await,
    );
    assert_eq!(outcome.stop, AgentStopReason::Submitted);
    assert_eq!(
        outcome.child_fault,
        Some(ChildFault::HarnessFault {
            code: HarnessFaultCode::SettlementLost
        }),
    );
}

/// Transitivity: a grandchild's infra death reaches the ROOT's outcome
/// through the child's carried fault, even though the child itself stops
/// `Submitted` (its own stop carries no fault).
#[tokio::test(flavor = "current_thread")]
async fn a_grandchilds_fault_propagates_through_the_childs_outcome() {
    let spec = delegating_spec(20, bounds(2, 2, 2), 6, ToolConcurrency::Shared);
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let sink = TrajectorySink::memory();
    let children = ScriptedChildren::new(clock.clone(), sink.clone())
        .script(
            &[0],
            ChildScript::Scripted(vec![
                turn_owned(&[delegate("g0", "grandchild task")]),
                turn(&[("c0-submit", "submit", "{}")], 1),
            ]),
        )
        .script(
            &[0, 0],
            ChildScript::Scripted(vec![ModelCallOutcome::Failed {
                class: ProviderFailureClass::Malformed,
            }]),
        );
    let model = ScriptedModelClient::new([
        turn_owned(&[delegate("d0", "first")]),
        turn(&[("s", "submit", "{}")], 1),
    ]);
    let tools = EchoToolDispatcher::new(Bytes::from_static(b"ok"));
    let outcome = stopped(
        AgentRunner::new(
            clock,
            &model,
            Some(&tools),
            sink.clone(),
            SessionCancel::eval(),
        )
        .with_children(&children)
        .run(open_root(&spec))
        .await,
    );
    assert_eq!(outcome.stop, AgentStopReason::Submitted);
    assert_eq!(
        outcome.child_fault,
        Some(ChildFault::ProviderFailed {
            class: ProviderFailureClass::Malformed
        }),
        "the grandchild's death, not the child's Submitted, reaches the root"
    );
}

/// The tally is per-SESSION, not per-batch: a fault a child earns in an
/// earlier batch still reaches the root outcome when a later batch's child
/// finishes clean (kills the per-batch-reset mutant).
#[tokio::test(flavor = "current_thread")]
async fn a_fault_in_an_earlier_batch_survives_a_clean_later_batch() {
    let spec = delegating_spec(8, bounds(2, 2, 1), 4, ToolConcurrency::Shared);
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let sink = TrajectorySink::memory();
    let children = ScriptedChildren::new(clock.clone(), sink.clone())
        .script(
            &[0],
            ChildScript::Scripted(vec![ModelCallOutcome::Failed {
                class: ProviderFailureClass::Unavailable,
            }]),
        )
        .script(
            &[1],
            ChildScript::Scripted(vec![turn(&[("c1-submit", "submit", "{}")], 1)]),
        );
    let model = ScriptedModelClient::new([
        turn_owned(&[delegate("d0", "batch one")]),
        turn_owned(&[delegate("d1", "batch two")]),
        turn(&[("s", "submit", "{}")], 1),
    ]);
    let tools = EchoToolDispatcher::new(Bytes::from_static(b"ok"));
    let outcome = stopped(
        AgentRunner::new(
            clock,
            &model,
            Some(&tools),
            sink.clone(),
            SessionCancel::eval(),
        )
        .with_children(&children)
        .run(open_root(&spec))
        .await,
    );
    assert_eq!(outcome.stop, AgentStopReason::Submitted);
    assert_eq!(
        outcome.child_fault,
        Some(ChildFault::ProviderFailed {
            class: ProviderFailureClass::Unavailable
        }),
        "batch 1's fault survives batch 2's clean finish"
    );
}

/// A child's carried subtree fault precedes its own terminal stop: when a
/// child both carries a grandchild's death and dies differently itself, the
/// tally keeps the deeper, temporally earlier fault (kills
/// the own-stop-first mutant).
#[tokio::test(flavor = "current_thread")]
async fn a_childs_carried_fault_precedes_its_own_terminal_fault() {
    let spec = delegating_spec(20, bounds(2, 2, 2), 6, ToolConcurrency::Shared);
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let sink = TrajectorySink::memory();
    let children = ScriptedChildren::new(clock.clone(), sink.clone())
        .script(
            &[0],
            ChildScript::Scripted(vec![
                turn_owned(&[delegate("g0", "grandchild task")]),
                ModelCallOutcome::Failed {
                    class: ProviderFailureClass::RateLimitExhausted,
                },
            ]),
        )
        .script(
            &[0, 0],
            ChildScript::Scripted(vec![ModelCallOutcome::Failed {
                class: ProviderFailureClass::Malformed,
            }]),
        );
    let model = ScriptedModelClient::new([
        turn_owned(&[delegate("d0", "first")]),
        turn(&[("s", "submit", "{}")], 1),
    ]);
    let tools = EchoToolDispatcher::new(Bytes::from_static(b"ok"));
    let outcome = stopped(
        AgentRunner::new(
            clock,
            &model,
            Some(&tools),
            sink.clone(),
            SessionCancel::eval(),
        )
        .with_children(&children)
        .run(open_root(&spec))
        .await,
    );
    assert_eq!(outcome.stop, AgentStopReason::Submitted);
    // Non-vacuity: the child really did die of its own different fault.
    let child_stopped = records(&sink)
        .iter()
        .find_map(|record| match &record.event {
            TrajectoryEvent::ChildStopped(event) if event.child.segments() == [0] => {
                Some(event.stop)
            }
            _ => None,
        })
        .expect("child [0] settled");
    assert_eq!(
        child_stopped,
        AgentStopReason::ProviderFailed {
            class: ProviderFailureClass::RateLimitExhausted
        },
        "the child's own terminal fault differs from the fault it carried"
    );
    assert_eq!(
        outcome.child_fault,
        Some(ChildFault::ProviderFailed {
            class: ProviderFailureClass::Malformed
        }),
        "the grandchild's earlier fault wins over the child's own terminal death"
    );
}

/// The tally is deterministic: the earliest fault in settlement (call) order
/// wins when several children of one batch die.
#[tokio::test(flavor = "current_thread")]
async fn the_first_child_fault_in_call_order_wins() {
    let spec = delegating_spec(6, bounds(2, 2, 1), 2, ToolConcurrency::Shared);
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let sink = TrajectorySink::memory();
    let children = ScriptedChildren::new(clock.clone(), sink.clone())
        .script(
            &[0],
            ChildScript::Scripted(vec![ModelCallOutcome::Failed {
                class: ProviderFailureClass::Unavailable,
            }]),
        )
        .script(
            &[1],
            ChildScript::Scripted(vec![ModelCallOutcome::Failed {
                class: ProviderFailureClass::Auth,
            }]),
        );
    let model = ScriptedModelClient::new([
        turn_owned(&[delegate("d0", "first"), delegate("d1", "second")]),
        turn(&[("s", "submit", "{}")], 1),
    ]);
    let tools = EchoToolDispatcher::new(Bytes::from_static(b"ok"));
    let outcome = stopped(
        AgentRunner::new(
            clock,
            &model,
            Some(&tools),
            sink.clone(),
            SessionCancel::eval(),
        )
        .with_children(&children)
        .run(open_root(&spec))
        .await,
    );
    assert_eq!(outcome.stop, AgentStopReason::Submitted);
    assert_eq!(
        outcome.child_fault,
        Some(ChildFault::ProviderFailed {
            class: ProviderFailureClass::Unavailable
        }),
        "child [0]'s fault settled first in call order"
    );
}
