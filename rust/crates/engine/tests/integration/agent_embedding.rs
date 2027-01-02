// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Consumer contracts for host-owned conversational execution and persistence.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::rc::Rc;
use std::sync::Arc;

use aiperf_core::clock::SimClock;
use aiperf_core::model::agent::spec::{
    AgentPresetId, AgentProgram, AgentSpec, CompletionPolicy, ToolCatalog, ToolConcurrency,
    ToolSpec, TrajectoryMode,
};
use aiperf_core::model::agent::stop::{AgentStopReason, HarnessFaultCode};
use aiperf_core::model::agent::tool::{ToolCall, ToolOutcome, ToolTermination};
use aiperf_core::model::agent::trajectory::{
    AgentHeader, AgentPath, BlobRef, TrajectoryEvent, TrajectoryRecord, Usage,
};
use aiperf_core::model::exchange::credit::TurnIssueRefusal;
use aiperf_core::model::exchange::measure::FinishReason;
use aiperf_core::model::exchange::redact::{PersistenceSecrets, SecretValues};
use aiperf_core::model::exchange::wire::{
    ChatMessage, ChatRole, ToolCallFunction, ToolCallId, ToolCallKind, ToolCallWire,
};
use aiperf_engine::kernel::agent::history::ChatHistory;
use aiperf_engine::kernel::agent::model::{ModelCallOutcome, ModelClient};
use aiperf_engine::kernel::agent::runner::{AgentRunResult, AgentRunner};
use aiperf_engine::kernel::agent::trajectory::TrajectoryStore;
use aiperf_workloads::agent::action::ModelCall;
use aiperf_workloads::agent::api::tool::{ToolCallContext, ToolDispatcher};
use aiperf_workloads::agent::cancel::SessionCancel;
use aiperf_workloads::agent::presets::echo_spec;
use aiperf_workloads::agent::state::AgentStateMachine;
use aiperf_workloads::agent::trajectory::TrajectorySink;
use async_trait::async_trait;
use bytes::Bytes;
use uuid::Uuid;

fn spec(task: &str, names: &[&str]) -> Arc<AgentSpec> {
    let mut spec = (*echo_spec(8, task).unwrap()).clone();
    let AgentProgram::ToolLoop(program) = &mut spec.program;
    program.preset = AgentPresetId::HostDefined;
    program.completion = CompletionPolicy::AssistantText;
    program.prompt.system = "host system".into();
    program.tools = ToolCatalog::new(
        names
            .iter()
            .map(|name| ToolSpec {
                name: (*name).into(),
                description: None,
                parameters: Bytes::from_static(br#"{"type":"object"}"#),
                concurrency: ToolConcurrency::Exclusive,
            })
            .collect(),
    )
    .unwrap();
    Arc::new(spec)
}

fn open(spec: Arc<AgentSpec>, session: &str) -> AgentStateMachine {
    AgentStateMachine::open(
        spec.clone(),
        AgentHeader {
            session_id: session.into(),
            path: AgentPath::root(),
            started_at_ns: 0,
            definition_digest: spec.definition_digest.clone(),
            parent_call: None,
        },
    )
    .0
}

fn message(role: ChatRole, content: &str) -> ChatMessage {
    ChatMessage {
        role,
        content: Some(content.into()),
        tool_calls: Vec::new(),
        tool_call_id: None,
        reasoning: None,
    }
}

fn calls(names: &[&str]) -> ChatMessage {
    ChatMessage {
        role: ChatRole::Assistant,
        content: None,
        tool_calls: names
            .iter()
            .enumerate()
            .map(|(index, name)| ToolCallWire {
                id: ToolCallId::new(format!("call-{index}")).unwrap(),
                kind: ToolCallKind::Function,
                function: ToolCallFunction {
                    name: (*name).into(),
                    arguments: "{}".into(),
                },
            })
            .collect(),
        tool_call_id: None,
        reasoning: None,
    }
}

fn reply(message: ChatMessage, id: u64) -> ModelCallOutcome {
    ModelCallOutcome::Completed {
        finish: if message.tool_calls.is_empty() {
            FinishReason::Stop
        } else {
            FinishReason::ToolCalls
        },
        message,
        usage: Usage::default(),
        record_uuid: Uuid::from_u64_pair(0, id),
        start_ns: 0,
        first_token_ns: None,
        end_ns: 0,
    }
}

struct CapturingModel {
    replies: RefCell<VecDeque<ModelCallOutcome>>,
    requests: RefCell<Vec<Vec<Bytes>>>,
}

impl CapturingModel {
    fn new(replies: impl IntoIterator<Item = ModelCallOutcome>) -> Self {
        Self {
            replies: RefCell::new(replies.into_iter().collect()),
            requests: RefCell::new(Vec::new()),
        }
    }
}

#[async_trait(?Send)]
impl ModelClient for CapturingModel {
    async fn call(&self, _: &ModelCall, history: &ChatHistory) -> ModelCallOutcome {
        self.requests.borrow_mut().push(history.messages().to_vec());
        self.replies
            .borrow_mut()
            .pop_front()
            .expect("scripted reply")
    }
}

struct HostTools {
    seen: RefCell<Vec<String>>,
    output: Bytes,
}

#[async_trait(?Send)]
impl ToolDispatcher for HostTools {
    fn supports(&self, _: &str) -> bool {
        true
    }

    async fn dispatch(&self, call: &ToolCall, _: &ToolCallContext<'_>) -> ToolOutcome {
        self.seen.borrow_mut().push(call.name.clone());
        ToolOutcome {
            call_id: call.call_id.clone(),
            termination: ToolTermination::Exited { code: 0 },
            output: self.output.clone(),
            raw_output_bytes: self.output.len() as u64,
            duration_ns: 0,
        }
    }
}

fn assert_submitted(result: AgentRunResult) {
    match result {
        AgentRunResult::Stopped(outcome) => assert_eq!(outcome.stop, AgentStopReason::Submitted),
        other => panic!("expected completion: {other:?}"),
    }
}

fn contents(request: &[Bytes]) -> Vec<String> {
    request
        .iter()
        .map(|wire| {
            serde_json::from_slice::<ChatMessage>(wire)
                .unwrap()
                .content
                .unwrap_or_default()
        })
        .collect()
}

#[tokio::test(flavor = "current_thread")]
async fn imported_prefix_and_final_answer_survive_two_fresh_turns() {
    let prefix = [
        message(ChatRole::System, "host system"),
        message(ChatRole::User, "old question"),
        message(ChatRole::Assistant, "old answer"),
    ];
    let mut history = ChatHistory::from_messages(&prefix, None).unwrap();
    for (session, task, answer) in [("one", "next", "answer one"), ("two", "last", "answer two")] {
        let seed = history.messages().to_vec();
        let model = CapturingModel::new([reply(message(ChatRole::Assistant, answer), 1)]);
        let sink = TrajectorySink::memory();
        assert_submitted(
            AgentRunner::new(
                Rc::new(SimClock::new()),
                &model,
                None,
                sink.clone(),
                SessionCancel::eval(),
            )
            .run_with_history(open(spec(task, &[]), session), &mut history)
            .await,
        );
        let requests = model.requests.borrow();
        assert_eq!(requests.len(), 1);
        assert_eq!(&requests[0][..seed.len()], seed.as_slice());
        assert_eq!(contents(&requests[0]).last().unwrap(), task);
        assert_eq!(
            history
                .message(history.len() - 1)
                .unwrap()
                .content
                .as_deref(),
            Some(answer)
        );
        history.validate_complete("host system").unwrap();
        let TrajectorySink::Memory(memory) = sink.as_ref() else {
            panic!("memory sink")
        };
        let planned = memory
            .records()
            .into_iter()
            .find_map(|record| match record.event {
                TrajectoryEvent::ModelCallPlanned(event) => Some(event),
                _ => None,
            })
            .unwrap();
        assert_eq!(planned.appended.len(), requests[0].len());
    }
    assert_eq!(history.len(), 7);
}

#[tokio::test(flavor = "current_thread")]
async fn conversational_feedback_names_only_host_tools_and_accepts_text() {
    for names in [vec![], vec!["lookup"]] {
        let model = CapturingModel::new([
            reply(message(ChatRole::Assistant, "  "), 1),
            reply(message(ChatRole::Assistant, "done"), 2),
        ]);
        let tools = HostTools {
            seen: RefCell::new(Vec::new()),
            output: Bytes::new(),
        };
        assert_submitted(
            AgentRunner::new(
                Rc::new(SimClock::new()),
                &model,
                Some(&tools),
                TrajectorySink::memory(),
                SessionCancel::eval(),
            )
            .run_with_history(
                open(spec("task", &names), "feedback"),
                &mut ChatHistory::default(),
            )
            .await,
        );
        let requests = model.requests.borrow();
        assert_eq!(requests.len(), 2);
        let expected = if names.is_empty() {
            "Previous response had format errors:\nProvide a nonempty ordinary final answer without tool calls. No tools are available."
        } else {
            "Previous response had format errors:\nProvide a nonempty ordinary final answer without tool calls. Alternatively, call an available tool (lookup) with JSON object arguments valid against its schema."
        };
        assert_eq!(contents(&requests[1]).last().unwrap(), expected);
        assert!(tools.seen.borrow().is_empty());
    }
}

#[tokio::test(flavor = "current_thread")]
async fn conversational_submit_and_delegate_are_dispatched_by_the_host() {
    let model = CapturingModel::new([
        reply(calls(&["submit", "delegate"]), 1),
        reply(message(ChatRole::Assistant, "done"), 2),
    ]);
    let tools = HostTools {
        seen: RefCell::new(Vec::new()),
        output: Bytes::from_static(b"host result"),
    };
    let mut history = ChatHistory::default();
    assert_submitted(
        AgentRunner::new(
            Rc::new(SimClock::new()),
            &model,
            Some(&tools),
            TrajectorySink::memory(),
            SessionCancel::eval(),
        )
        .run_with_history(
            open(spec("task", &["submit", "delegate"]), "host-tools"),
            &mut history,
        )
        .await,
    );
    assert_eq!(*tools.seen.borrow(), ["submit", "delegate"]);
    let requests = model.requests.borrow();
    assert_eq!(requests.len(), 2);
    assert_eq!(
        contents(&requests[1]),
        ["host system", "task", "", "host result", "host result"]
    );
    history.validate_complete("host system").unwrap();
}

#[tokio::test(flavor = "current_thread")]
async fn incomplete_prefix_never_issues_or_replays_its_pending_tool() {
    let mut history = ChatHistory::from_messages(
        &[message(ChatRole::System, "host system"), calls(&["lookup"])],
        None,
    )
    .unwrap();
    let before = history.messages().to_vec();
    let model = CapturingModel::new([]);
    let tools = HostTools {
        seen: RefCell::new(Vec::new()),
        output: Bytes::new(),
    };
    let result = AgentRunner::new(
        Rc::new(SimClock::new()),
        &model,
        Some(&tools),
        TrajectorySink::memory(),
        SessionCancel::eval(),
    )
    .run_with_history(open(spec("task", &["lookup"]), "incomplete"), &mut history)
    .await;
    let AgentRunResult::Stopped(outcome) = result else {
        panic!("expected refusal")
    };
    assert_eq!(
        outcome.stop,
        AgentStopReason::HarnessFault {
            code: HarnessFaultCode::SettlementLost
        }
    );
    assert_eq!(history.messages(), before);
    assert!(model.requests.borrow().is_empty());
    assert!(tools.seen.borrow().is_empty());
}

#[tokio::test(flavor = "current_thread")]
async fn unstarted_attempt_restores_checkpoint_before_a_fresh_retry() {
    for seeded in [false, true] {
        let mut history = if seeded {
            ChatHistory::from_messages(
                &[
                    message(ChatRole::System, "host system"),
                    message(ChatRole::User, "old"),
                    message(ChatRole::Assistant, "answer"),
                ],
                None,
            )
            .unwrap()
        } else {
            ChatHistory::default()
        };
        let before = history.messages().to_vec();
        let charge = history.content_bytes();
        for attempt in 0..2 {
            let model = CapturingModel::new([ModelCallOutcome::Refused {
                reason: TurnIssueRefusal::IssuanceGate,
            }]);
            let result = AgentRunner::new(
                Rc::new(SimClock::new()),
                &model,
                None,
                TrajectorySink::memory(),
                SessionCancel::eval(),
            )
            .run_with_history(
                open(spec("next", &[]), &format!("refused-{attempt}")),
                &mut history,
            )
            .await;
            assert!(matches!(result, AgentRunResult::NotStarted { .. }));
            assert_eq!(history.messages(), before);
            assert_eq!(history.content_bytes(), charge);
        }
        let model = CapturingModel::new([reply(message(ChatRole::Assistant, "done"), 1)]);
        assert_submitted(
            AgentRunner::new(
                Rc::new(SimClock::new()),
                &model,
                None,
                TrajectorySink::memory(),
                SessionCancel::eval(),
            )
            .run_with_history(open(spec("next", &[]), "admitted"), &mut history)
            .await,
        );
        assert_eq!(
            contents(&model.requests.borrow()[0])
                .iter()
                .filter(|value| value.as_str() == "next")
                .count(),
            1
        );
    }
}

#[tokio::test(flavor = "current_thread")]
async fn cut_history_stays_withheld_in_a_fresh_runner_scope_and_file_sink() {
    for (scoped_origin, scoped_runner, scoped_writer) in [
        (false, false, false),
        (false, false, true),
        (false, true, false),
        (false, true, true),
        (true, false, false),
        (true, false, true),
        (true, true, false),
        (true, true, true),
    ] {
        let mut output = vec![b'x'; 4996];
        output.extend_from_slice(b"ab-private");
        output.extend_from_slice(&vec![b'y'; 5000]);
        let tools = HostTools {
            seen: RefCell::new(Vec::new()),
            output: Bytes::from(output),
        };
        let model = CapturingModel::new([
            reply(calls(&["lookup"]), 1),
            reply(message(ChatRole::Assistant, "first answer"), 2),
        ]);
        let mut history = ChatHistory::default();
        let origin_scope = scoped_origin
            .then(|| PersistenceSecrets::new(SecretValues::new(["ab-private".into()])));
        assert_submitted(
            AgentRunner::new(
                Rc::new(SimClock::new()),
                &model,
                Some(&tools),
                TrajectorySink::memory(),
                SessionCancel::eval(),
            )
            .with_persistence_scope(origin_scope)
            .run_with_history(open(spec("first", &["lookup"]), "origin"), &mut history)
            .await,
        );
        assert!(
            history
                .last_tool_content()
                .unwrap()
                .contains("ab-p\n[truncated]")
        );
        // A fork must carry the same posture, even across unrelated scopes.
        let mut history = history.fork();
        let directory = tempfile::tempdir().unwrap();
        let scope = PersistenceSecrets::new(SecretValues::new(["ab-private".into()]));
        let store = if scoped_writer {
            TrajectoryStore::new().with_persistence_secrets(scope.clone())
        } else {
            TrajectoryStore::new()
        };
        let sink = store
            .open(
                directory.path(),
                TrajectoryMode::Full,
                SecretValues::new(["ab-private".into()]),
                None,
            )
            .await
            .unwrap();
        let model = CapturingModel::new([reply(message(ChatRole::Assistant, "second answer"), 3)]);
        assert_submitted(
            AgentRunner::new(
                Rc::new(SimClock::new()),
                &model,
                None,
                sink.clone(),
                SessionCancel::eval(),
            )
            .with_persistence_scope(scoped_runner.then(|| scope.clone()))
            .run_with_history(open(spec("second", &[]), "continuation"), &mut history)
            .await,
        );
        if scoped_runner {
            assert!(scope.session_withheld("continuation").unwrap());
            assert_eq!(scope.model_privacy("continuation", 0).unwrap(), Some(true));
        }
        assert!(
            contents(&model.requests.borrow()[0])
                .iter()
                .any(|text| text.contains("ab-p\n[truncated]"))
        );
        sink.close().await.unwrap();
        let raw = std::fs::read_to_string(directory.path().join("trajectory.jsonl")).unwrap();
        let records: Vec<TrajectoryRecord> = raw
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        let planned = records
            .iter()
            .find_map(|record| match &record.event {
                TrajectoryEvent::ModelCallPlanned(event) => Some(event),
                _ => None,
            })
            .unwrap();
        assert!(!planned.appended.is_empty());
        assert!(
            planned
                .appended
                .iter()
                .all(|blob| matches!(blob.reference(), BlobRef::Elided { .. }))
        );
        if let Ok(entries) = std::fs::read_dir(directory.path().join("blobs")) {
            for entry in entries {
                let bytes = std::fs::read(entry.unwrap().path()).unwrap();
                assert!(!bytes.windows(4).any(|window| window == b"ab-p"));
            }
        }
    }
}

struct PreboundedTool {
    scope: Option<PersistenceSecrets>,
    output: Bytes,
}

#[async_trait(?Send)]
impl ToolDispatcher for PreboundedTool {
    fn supports(&self, name: &str) -> bool {
        name == "lookup"
    }

    async fn dispatch(&self, call: &ToolCall, cx: &ToolCallContext<'_>) -> ToolOutcome {
        if let Some(scope) = &self.scope {
            // A native producer checked these actual clean cuts. Merely
            // registering an owner does not establish this evidence.
            scope
                .retain_tool_output(
                    cx.planned_seq,
                    call.call_id.as_str(),
                    "clean-command",
                    b"safe discarded",
                    &[4],
                )
                .unwrap();
        }
        ToolOutcome {
            call_id: call.call_id.clone(),
            termination: ToolTermination::Exited { code: 0 },
            output: self.output.clone(),
            raw_output_bytes: 14,
            duration_ns: 0,
        }
    }
}

fn persisted_records(directory: &std::path::Path) -> Vec<TrajectoryRecord> {
    std::fs::read_to_string(directory.join("trajectory.jsonl"))
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

#[tokio::test(flavor = "current_thread")]
async fn native_submit_persists_and_replays_without_a_host_scope() {
    let mut definition = (*spec("task", &[])).clone();
    let AgentProgram::ToolLoop(program) = &mut definition.program;
    program.completion = CompletionPolicy::SubmitTool;
    let definition = Arc::new(definition);
    let directory = tempfile::tempdir().unwrap();
    let store = TrajectoryStore::new();
    let sink = store
        .open(
            directory.path(),
            TrajectoryMode::Full,
            SecretValues::default(),
            None,
        )
        .await
        .unwrap();
    let model = CapturingModel::new([reply(calls(&["submit"]), 1)]);
    assert_submitted(
        AgentRunner::new(
            Rc::new(SimClock::new()),
            &model,
            None,
            sink.clone(),
            SessionCancel::eval(),
        )
        .run(open(definition.clone(), "native"))
        .await,
    );
    sink.close().await.unwrap();
    let records = persisted_records(directory.path());
    assert!(records.iter().all(|record| record.persistence.is_none()));
    let output = records
        .iter()
        .find_map(|record| match &record.event {
            TrajectoryEvent::ToolCallCompleted(event) => Some(&event.output),
            _ => None,
        })
        .unwrap();
    assert!(matches!(output.reference(), BlobRef::Stored { .. }));
    let resolver =
        aiperf_workloads::agent::blobs::FileBlobResolver::open(directory.path()).unwrap();
    let replay = AgentStateMachine::replay(definition, records.into_iter(), &resolver).unwrap();
    assert_eq!(
        replay.state().stop().unwrap().stop,
        AgentStopReason::Submitted
    );
}

#[tokio::test(flavor = "current_thread")]
async fn host_output_provenance_cannot_be_inferred_from_payload_length() {
    for (scoped_origin, proven_clean, output) in [
        (false, false, &b"ab-p"[..]),
        (false, false, &b"ab-p\n[truncated]\n"[..]),
        (false, false, &b"ab-p[cut here]"[..]),
        (false, false, &b"ordinary text!"[..]),
        (true, false, &b"ab-p"[..]),
        (true, false, &b"ab-p\n[truncated]\n"[..]),
        (true, false, &b"ab-p[cut here]"[..]),
        (true, false, &b"ordinary text!"[..]),
        (true, true, &b"safe"[..]),
    ] {
        let scope = PersistenceSecrets::new(SecretValues::new(["ab-private".into()]));
        let expected = std::str::from_utf8(output).unwrap();
        let tools = PreboundedTool {
            scope: proven_clean.then(|| scope.clone()),
            output: Bytes::copy_from_slice(output),
        };
        let directory = tempfile::tempdir().unwrap();
        let store = TrajectoryStore::new().with_persistence_secrets(scope.clone());
        let sink = store
            .open(
                directory.path(),
                TrajectoryMode::Full,
                SecretValues::default(),
                None,
            )
            .await
            .unwrap();
        let model = CapturingModel::new([
            reply(calls(&["lookup"]), 1),
            reply(message(ChatRole::Assistant, "answer"), 2),
        ]);
        let mut history = ChatHistory::default();
        assert_submitted(
            AgentRunner::new(
                Rc::new(SimClock::new()),
                &model,
                Some(&tools),
                sink.clone(),
                SessionCancel::eval(),
            )
            .with_persistence_scope(scoped_origin.then(|| scope.clone()))
            .run_with_history(open(spec("task", &["lookup"]), "bounded"), &mut history)
            .await,
        );
        if scoped_origin {
            assert_eq!(scope.session_withheld("bounded").unwrap(), !proven_clean);
            assert_eq!(
                scope.model_privacy("bounded", 1).unwrap(),
                Some(!proven_clean)
            );
        }
        assert_eq!(history.last_tool_content().unwrap(), expected);
        sink.close().await.unwrap();
        let records = persisted_records(directory.path());
        let output = records
            .iter()
            .find_map(|record| match &record.event {
                TrajectoryEvent::ToolCallCompleted(event) => Some(&event.output),
                _ => None,
            })
            .unwrap();
        assert_eq!(
            matches!(output.reference(), BlobRef::Elided { .. }),
            !proven_clean
        );
        let next_plan = records
            .iter()
            .find_map(|record| match &record.event {
                TrajectoryEvent::ModelCallPlanned(event) if event.call.get() == 1 => Some(event),
                _ => None,
            })
            .unwrap();
        assert!(!next_plan.appended.is_empty());
        assert!(
            next_plan
                .appended
                .iter()
                .all(|blob| matches!(blob.reference(), BlobRef::Elided { .. }) != proven_clean)
        );

        // The posture must also survive a fresh scope-free file destination.
        let continuation = tempfile::tempdir().unwrap();
        let store = TrajectoryStore::new();
        let sink = store
            .open(
                continuation.path(),
                TrajectoryMode::Full,
                SecretValues::new(["ab-private".into()]),
                None,
            )
            .await
            .unwrap();
        let model = CapturingModel::new([reply(message(ChatRole::Assistant, "next answer"), 3)]);
        assert_submitted(
            AgentRunner::new(
                Rc::new(SimClock::new()),
                &model,
                None,
                sink.clone(),
                SessionCancel::eval(),
            )
            .run_with_history(open(spec("next", &[]), "fresh"), &mut history)
            .await,
        );
        sink.close().await.unwrap();
        let records = persisted_records(continuation.path());
        let planned = records
            .iter()
            .find_map(|record| match &record.event {
                TrajectoryEvent::ModelCallPlanned(event) => Some(event),
                _ => None,
            })
            .unwrap();
        assert!(
            planned
                .appended
                .iter()
                .all(|blob| { matches!(blob.reference(), BlobRef::Elided { .. }) != proven_clean })
        );
        assert!(
            contents(&model.requests.borrow()[0])
                .iter()
                .any(|value| value == expected)
        );
        if !proven_clean {
            for entry in std::fs::read_dir(continuation.path().join("blobs"))
                .into_iter()
                .flatten()
            {
                let bytes = std::fs::read(entry.unwrap().path()).unwrap();
                assert!(!bytes.windows(4).any(|window| window == b"ab-p"));
            }
        }
    }
}
