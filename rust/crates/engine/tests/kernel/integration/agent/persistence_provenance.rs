// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native-persistence producer controls: the runner binds each tool call's
//! actual planned-record sequence at dispatch, registers the producer/session/
//! call posture the raw-capture bridge consumes, and marks record dispositions
//! in the same synchronous step that assigns the record's final trial-wide
//! sequence. The render-boundary control proves a truncation the dispatcher
//! never saw still registers against the owning call before persistence
//! decisions read it.

use std::cell::{Cell, RefCell};
use std::sync::Arc;

use async_trait::async_trait;
use bytes::Bytes;
use uuid::Uuid;

use aiperf_core::clock::SimClock;
use aiperf_core::model::agent::spec::AgentSpec;
use aiperf_core::model::agent::stop::AgentStopReason;
use aiperf_core::model::agent::tool::ToolCall;
use aiperf_core::model::agent::tool::ToolOutcome;
use aiperf_core::model::agent::tool::ToolTermination;
use aiperf_core::model::agent::trajectory::AgentHeader;
use aiperf_core::model::agent::trajectory::AgentOutcome;
use aiperf_core::model::agent::trajectory::AgentPath;
use aiperf_core::model::agent::trajectory::TrajectoryEvent;
use aiperf_core::model::agent::trajectory::Usage;
use aiperf_core::model::exchange::measure::FinishReason;
use aiperf_core::model::exchange::redact::PersistenceDisposition;
use aiperf_core::model::exchange::redact::PersistenceSecrets;
use aiperf_core::model::exchange::redact::SecretValues;
use aiperf_core::model::exchange::wire::ChatMessage;
use aiperf_core::model::exchange::wire::ChatRole;
use aiperf_core::model::exchange::wire::ToolCallFunction;
use aiperf_core::model::exchange::wire::ToolCallId;
use aiperf_core::model::exchange::wire::ToolCallKind;
use aiperf_core::model::exchange::wire::ToolCallWire;
use aiperf_engine::kernel::agent::model::{ModelCallOutcome, ScriptedModelClient};
use aiperf_engine::kernel::agent::runner::{AgentRunResult, AgentRunner};
use aiperf_workloads::agent::api::tool::ToolCallContext;
use aiperf_workloads::agent::api::tool::ToolDispatcher;
use aiperf_workloads::agent::cancel::SessionCancel;
use aiperf_workloads::agent::presets;
use aiperf_workloads::agent::state::AgentStateMachine;
use aiperf_workloads::agent::trajectory::TrajectorySink;

fn turn_with_uuid(
    calls: &[(&str, &str, &str)],
    completion_tokens: u32,
    uuid: u64,
) -> ModelCallOutcome {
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
        record_uuid: Uuid::from_u64_pair(uuid, uuid),
        start_ns: 0,
        first_token_ns: None,
        end_ns: 0,
    }
}

fn open(spec: &Arc<AgentSpec>, session_id: &str) -> AgentStateMachine {
    open_at(spec, session_id, AgentPath::root())
}

fn open_at(spec: &Arc<AgentSpec>, session_id: &str, path: AgentPath) -> AgentStateMachine {
    AgentStateMachine::open(
        spec.clone(),
        AgentHeader {
            session_id: session_id.into(),
            path,
            started_at_ns: 0,
            definition_digest: spec.definition_digest.clone(),
            parent_call: None,
        },
    )
    .0
}

fn stopped(result: AgentRunResult) -> AgentOutcome {
    match result {
        AgentRunResult::Stopped(outcome) => outcome,
        other => panic!("the root is admitted: {other:?}"),
    }
}

fn records(sink: &TrajectorySink) -> Vec<aiperf_core::model::agent::trajectory::TrajectoryRecord> {
    match sink {
        TrajectorySink::Memory(s) => s.records(),
        _ => panic!("memory fixture"),
    }
}

fn seq_of_tool_event(
    records: &[aiperf_core::model::agent::trajectory::TrajectoryRecord],
    call_id: &str,
    completed: bool,
) -> u64 {
    records
        .iter()
        .find(|record| {
            if completed {
                matches!(&record.event, TrajectoryEvent::ToolCallCompleted(event)
                    if event.call_id.as_str() == call_id)
            } else {
                matches!(&record.event, TrajectoryEvent::ToolCallPlanned(event)
                    if event.call_id.as_str() == call_id)
            }
        })
        .expect("the tool call was recorded")
        .seq
}

fn seq_of_planned_model(
    records: &[aiperf_core::model::agent::trajectory::TrajectoryRecord],
    call: u32,
) -> u64 {
    records
        .iter()
        .find(|record| {
            matches!(&record.event, TrajectoryEvent::ModelCallPlanned(event)
                if event.call.get() == call)
        })
        .expect("the model call was planned")
        .seq
}

/// A dispatcher that proves the producer stamp it receives and, while armed,
/// registers a genuine observation cut against it through the scope — the
/// same two calls the task runtime's retain path makes.
struct CuttingDispatcher {
    scope: PersistenceSecrets,
    seen: RefCell<Vec<Option<u64>>>,
    armed: Cell<bool>,
}

impl CuttingDispatcher {
    fn new(scope: PersistenceSecrets) -> Self {
        Self {
            scope,
            seen: RefCell::new(Vec::new()),
            armed: Cell::new(true),
        }
    }
}

#[async_trait(?Send)]
impl ToolDispatcher for CuttingDispatcher {
    fn supports(&self, tool: &str) -> bool {
        tool == "echo"
    }

    async fn dispatch(&self, call: &ToolCall, cx: &ToolCallContext<'_>) -> ToolOutcome {
        self.seen.borrow_mut().push(cx.planned_seq);
        if self.armed.replace(false) {
            let output = b"safe secret payload";
            self.scope
                .retain_tool_output(cx.planned_seq, call.call_id.as_str(), "cmd", output, &[8])
                .expect("the producer identity registered before dispatch");
            return ToolOutcome {
                call_id: call.call_id.clone(),
                termination: ToolTermination::Exited { code: 0 },
                output: Bytes::from_static(output),
                raw_output_bytes: output.len() as u64,
                duration_ns: 1,
            };
        }
        ToolOutcome {
            call_id: call.call_id.clone(),
            termination: ToolTermination::Exited { code: 0 },
            output: Bytes::from_static(b"ok"),
            raw_output_bytes: 2,
            duration_ns: 1,
        }
    }
}

#[tokio::test(flavor = "current_thread")]
async fn producer_marks_only_the_cut_call_and_the_following_planned_history() {
    let scope = PersistenceSecrets::new(SecretValues::new(["secret".into()]));
    let dispatcher = CuttingDispatcher::new(scope.clone());
    let model = ScriptedModelClient::new([
        turn_with_uuid(&[("c1", "echo", "{}")], 1, 1),
        turn_with_uuid(&[("s", "submit", "{}")], 1, 2),
    ]);
    let spec = presets::echo_spec(4, "task").expect("echo spec");
    let machine = open(&spec, "root");
    let sink = TrajectorySink::memory();
    let runner = AgentRunner::new(
        std::rc::Rc::new(SimClock::new()),
        &model,
        Some(&dispatcher),
        sink.clone(),
        SessionCancel::eval(),
    )
    .with_persistence_scope(Some(scope.clone()));
    let outcome = stopped(runner.run(machine).await);
    assert_eq!(outcome.stop, AgentStopReason::Submitted);

    let records = records(&sink);
    let planned = seq_of_tool_event(&records, "c1", false);
    // The dispatcher observed the actual planned-record sequence; the built-in
    // submit never reaches the dispatcher.
    assert_eq!(*dispatcher.seen.borrow(), vec![Some(planned)]);
    let completed = seq_of_tool_event(&records, "c1", true);
    assert_eq!(
        scope.record_privacy(completed).unwrap(),
        PersistenceDisposition::ToolOutput,
        "only the cut observation's own record is elided"
    );
    assert!(scope.withholds_tool(planned, "root").unwrap());
    assert!(!scope.withholds_tool(planned, "other-session").unwrap());
    // Pre-cut stability: the first call's plan is untouched; the next call's
    // appended window carries the cut observation and is elided.
    assert_eq!(
        scope
            .record_privacy(seq_of_planned_model(&records, 0))
            .unwrap(),
        PersistenceDisposition::Unchanged
    );
    assert_eq!(
        scope
            .record_privacy(seq_of_planned_model(&records, 1))
            .unwrap(),
        PersistenceDisposition::History
    );
    assert_eq!(scope.model_privacy("root", 0).unwrap(), Some(false));
    assert_eq!(scope.model_privacy("root", 1).unwrap(), Some(true));
    // The runtime-only stamp is never serialized into the trajectory.
    for record in &records {
        let json = serde_json::to_string(record).expect("record serializes");
        assert!(!json.contains("planned_seq"), "stamp leaked: {json}");
        assert!(!json.contains("\"generation\""), "cut stamp leaked: {json}");
    }
}

/// A dispatcher returning a complete generated output with checked provenance:
/// the render boundary is the only truncation surface in play.
struct FixedOutputDispatcher {
    output: Vec<u8>,
    scope: PersistenceSecrets,
}

#[async_trait(?Send)]
impl ToolDispatcher for FixedOutputDispatcher {
    fn supports(&self, tool: &str) -> bool {
        tool == "echo"
    }

    async fn dispatch(&self, call: &ToolCall, cx: &ToolCallContext<'_>) -> ToolOutcome {
        self.scope
            .retain_tool_output(
                cx.planned_seq,
                call.call_id.as_str(),
                "fixed-generated-output",
                &self.output,
                &[],
            )
            .unwrap();
        ToolOutcome {
            call_id: call.call_id.clone(),
            termination: ToolTermination::Exited { code: 0 },
            output: Bytes::from(self.output.clone()),
            raw_output_bytes: self.output.len() as u64,
            duration_ns: 1,
        }
    }
}

#[tokio::test(flavor = "current_thread")]
async fn render_boundary_cut_registers_against_the_owning_record() {
    let scope = PersistenceSecrets::new(SecretValues::new(["ab-private".into()]));
    // The lossy render expansion is the hazard: each invalid byte widens to a
    // 3-byte replacement, so an output the dispatcher's merge kept whole
    // crosses the render cap only after expansion (echo layout: 10_000-byte
    // cap, 5_000-byte head). 1666 invalid bytes expand to 4998, so the head
    // boundary lands at 4998 + "ab" — splitting the private value at a cut
    // the dispatch path never observed.
    let mut output = vec![0xFF; 1666];
    output.extend_from_slice(b"ab-private");
    output.extend_from_slice(&b"y".repeat(5000));
    assert!(
        output.len() < 10_000,
        "the dispatcher's merge keeps this output whole"
    );
    assert!(
        String::from_utf8_lossy(&output).len() > 10_000,
        "the lossy expansion crosses the render cap"
    );
    let dispatcher = FixedOutputDispatcher {
        output,
        scope: scope.clone(),
    };
    let model = ScriptedModelClient::new([
        turn_with_uuid(&[("c1", "echo", "{}")], 1, 1),
        turn_with_uuid(&[("s", "submit", "{}")], 1, 2),
    ]);
    let spec = presets::echo_spec(4, "task").expect("echo spec");
    let machine = open(&spec, "root");
    let sink = TrajectorySink::memory();
    let runner = AgentRunner::new(
        std::rc::Rc::new(SimClock::new()),
        &model,
        Some(&dispatcher),
        sink.clone(),
        SessionCancel::eval(),
    )
    .with_persistence_scope(Some(scope.clone()));
    let outcome = stopped(runner.run(machine).await);
    assert_eq!(outcome.stop, AgentStopReason::Submitted);

    let records = records(&sink);
    let planned = seq_of_tool_event(&records, "c1", false);
    let completed = seq_of_tool_event(&records, "c1", true);
    assert!(
        scope.withholds_tool(planned, "root").unwrap(),
        "the render cut registered against the actual planned record"
    );
    assert!(!scope.withholds_tool(planned, "other-session").unwrap());
    assert_eq!(
        scope.record_privacy(completed).unwrap(),
        PersistenceDisposition::ToolOutput
    );
    assert_eq!(
        scope
            .record_privacy(seq_of_planned_model(&records, 1))
            .unwrap(),
        PersistenceDisposition::History
    );
    assert_eq!(scope.model_privacy("root", 0).unwrap(), Some(false));
    assert_eq!(scope.model_privacy("root", 1).unwrap(), Some(true));
}

/// The render cut is keyed by the owning planned record, never by a reusable
/// wire id: a clean session whose call shares the cut call's id and whose own
/// output still truncates at render keeps every record.
#[tokio::test(flavor = "current_thread")]
async fn render_cut_does_not_follow_a_shared_wire_id_across_sessions() {
    let scope = PersistenceSecrets::new(SecretValues::new(["ab-private".into()]));
    let spec = presets::echo_spec(4, "task").expect("echo spec");
    let sink = TrajectorySink::memory();

    // Session A's render boundary splits the private value.
    let mut cut_output = b"x".repeat(4996);
    cut_output.extend_from_slice(b"ab-private");
    cut_output.extend_from_slice(&b"y".repeat(5000));
    let dispatcher_a = FixedOutputDispatcher {
        output: cut_output,
        scope: scope.clone(),
    };
    let model_a = ScriptedModelClient::new([
        turn_with_uuid(&[("c1", "echo", "{}")], 1, 1),
        turn_with_uuid(&[("s", "submit", "{}")], 1, 2),
    ]);
    let runner_a = AgentRunner::new(
        std::rc::Rc::new(SimClock::new()),
        &model_a,
        Some(&dispatcher_a),
        sink.clone(),
        SessionCancel::eval(),
    )
    .with_persistence_scope(Some(scope.clone()));
    assert_eq!(
        stopped(runner_a.run(open(&spec, "root-a")).await).stop,
        AgentStopReason::Submitted
    );
    let split = records(&sink).len();

    // Session B reuses the wire id "c1" with a clean output the render still
    // truncates (12_000 bytes over the 10_000 cap). One trial-wide sink
    // orders both sessions' records, so B opens on a child path (a second
    // root's started must keep seq zero); its session identity and its
    // non-dependent posture are unaffected by the trajectory addressing.
    let dispatcher_b = FixedOutputDispatcher {
        output: b"z".repeat(12_000),
        scope: scope.clone(),
    };
    let model_b = ScriptedModelClient::new([
        turn_with_uuid(&[("c1", "echo", "{}")], 1, 3),
        turn_with_uuid(&[("s", "submit", "{}")], 1, 4),
    ]);
    let runner_b = AgentRunner::new(
        std::rc::Rc::new(SimClock::new()),
        &model_b,
        Some(&dispatcher_b),
        sink.clone(),
        SessionCancel::eval(),
    )
    .with_persistence_scope(Some(scope.clone()));
    assert_eq!(
        stopped(
            runner_b
                .run(open_at(&spec, "root-b", AgentPath::root().child(0)))
                .await
        )
        .stop,
        AgentStopReason::Submitted
    );

    let records = records(&sink);
    let planned_a = seq_of_tool_event(&records[..split], "c1", false);
    assert!(
        scope.withholds_tool(planned_a, "root-a").unwrap(),
        "session A's render cut registered"
    );
    let planned_b = seq_of_tool_event(&records[split..], "c1", false);
    let completed_b = seq_of_tool_event(&records[split..], "c1", true);
    assert!(
        !scope.withholds_tool(planned_b, "root-b").unwrap(),
        "a shared wire id never inherits another session's cut"
    );
    assert!(!scope.session_withheld("root-b").unwrap());
    assert_eq!(
        scope.record_privacy(completed_b).unwrap(),
        PersistenceDisposition::Unchanged
    );
    assert_eq!(
        scope
            .record_privacy(seq_of_planned_model(&records[split..], 1))
            .unwrap(),
        PersistenceDisposition::Unchanged,
        "the clean session's post-observation history persists whole"
    );
    assert_eq!(scope.model_privacy("root-b", 0).unwrap(), Some(false));
    assert_eq!(scope.model_privacy("root-b", 1).unwrap(), Some(false));
}
