// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The record tap's integration contract (producer lane): the
//! observer sees every record with its final trial-wide `seq` — including
//! each session's `Started` (which bypasses `emit_at`) and every delegated
//! child's records — the trajectory is byte-identical with and without the
//! observer attached, and a panicking observer never fails the run.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::num::NonZeroU32;
use std::rc::Rc;
use std::sync::Arc;

use async_trait::async_trait;
use bytes::Bytes;
use uuid::Uuid;

use aiperf_core::clock::Clock;
use aiperf_core::clock::SimClock;
use aiperf_core::model::agent::limits::ChildLimits;
use aiperf_core::model::agent::spec::AgentPresetId;
use aiperf_core::model::agent::spec::AgentProgram;
use aiperf_core::model::agent::spec::AgentSpec;
use aiperf_core::model::agent::stop::AgentStopReason;
use aiperf_core::model::agent::trajectory::AgentHeader;
use aiperf_core::model::agent::trajectory::AgentOutcome;
use aiperf_core::model::agent::trajectory::AgentPath;
use aiperf_core::model::agent::trajectory::BlobRef;
use aiperf_core::model::agent::trajectory::TrajectoryRecord;
use aiperf_core::model::agent::trajectory::Usage;
use aiperf_core::model::exchange::measure::FinishReason;
use aiperf_core::model::exchange::wire::ChatMessage;
use aiperf_core::model::exchange::wire::ChatRole;
use aiperf_core::model::exchange::wire::ToolCallFunction;
use aiperf_core::model::exchange::wire::ToolCallId;
use aiperf_core::model::exchange::wire::ToolCallKind;
use aiperf_core::model::exchange::wire::ToolCallWire;
use aiperf_engine::kernel::agent::delegation::{ChildSession, ChildSessions, run_child_session};
use aiperf_engine::kernel::agent::model::{ModelCallOutcome, ScriptedModelClient};
use aiperf_engine::kernel::agent::runner::{AgentRunResult, AgentRunner};
use aiperf_results::agent::observe::{ObservedEvent, RecordObservation, TrajectoryRecordObserver};
use aiperf_workloads::agent::cancel::SessionCancel;
use aiperf_workloads::agent::presets::{self, EchoToolDispatcher};
use aiperf_workloads::agent::state::AgentStateMachine;
use aiperf_workloads::agent::trajectory::TrajectorySink;

use crate::kernel_integration::fixtures::{MapResolver, all_variant_records};

/// One assistant turn declaring `calls` as `(id, name, arguments)`, with the
/// client's first-token observation at `first_token_ns` when present.
fn turn_at(
    calls: &[(&str, &str, &str)],
    completion_tokens: u32,
    first_token_ns: Option<i64>,
) -> ModelCallOutcome {
    ModelCallOutcome::Completed {
        message: ChatMessage {
            role: ChatRole::Assistant,
            content: None,
            tool_calls: calls
                .iter()
                .map(|(id, name, arguments)| ToolCallWire {
                    id: ToolCallId::new(*id).expect("fixture id"),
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
        first_token_ns,
        end_ns: 0,
    }
}

fn turn(calls: &[(&str, &str, &str)], completion_tokens: u32) -> ModelCallOutcome {
    turn_at(calls, completion_tokens, None)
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

/// The child's script: one echo call (with a first-token observation, so the
/// restamped `ModelCallFirstToken` record is exercised) and a submit.
fn echo_then_submit(prefix: &str) -> Vec<ModelCallOutcome> {
    vec![
        turn_at(&[(&format!("{prefix}-echo"), "echo", "{}")], 2, Some(0)),
        turn(&[(&format!("{prefix}-submit"), "submit", "{}")], 3),
    ]
}

/// The delegating echo program: 8 root calls, one live child of one level.
fn delegating_spec() -> Arc<AgentSpec> {
    let mut spec = (*presets::resolve(AgentPresetId::Echo, 8, "root task", true)
        .expect("the delegating echo program resolves"))
    .clone();
    spec.limits.children = ChildLimits {
        max_live: 1,
        max_total: 1,
        max_depth: 1,
    };
    let AgentProgram::ToolLoop(program) = &mut spec.program;
    program
        .delegation
        .as_mut()
        .expect("delegation enabled")
        .child_limits
        .model_calls = NonZeroU32::new(4).expect("nonzero");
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

/// Runs scripted children over the shared sink, threading the record
/// observer into each child's runner exactly as the runtime's child plane
/// does.
struct ObservingChildren {
    clock: Rc<dyn Clock>,
    sink: Rc<TrajectorySink>,
    tools: EchoToolDispatcher,
    scripts: BTreeMap<Vec<u32>, Vec<ModelCallOutcome>>,
    observer: Option<TrajectoryRecordObserver>,
}

#[async_trait(?Send)]
impl ChildSessions for ObservingChildren {
    async fn run_child(&self, child: ChildSession) -> AgentOutcome {
        let outcomes = self
            .scripts
            .get(child.path.segments())
            .cloned()
            .unwrap_or_default();
        let model = ScriptedModelClient::new(outcomes);
        let session_id = format!("child-{}", child.path);
        run_child_session(
            self.clock.clone(),
            &model,
            Some(&self.tools),
            self.sink.clone(),
            self,
            child,
            session_id,
            None,
            self.observer.clone(),
        )
        .await
    }
}

/// Run the scripted delegating session: the root delegates once, the child
/// echoes and submits, the root submits. Returns the outcome, the sink's
/// records, and every projection the observer produced (empty when no
/// observer was attached).
async fn run_delegating(
    with_observer: bool,
) -> (AgentOutcome, Vec<TrajectoryRecord>, Vec<RecordObservation>) {
    let spec = delegating_spec();
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let sink = TrajectorySink::memory();
    let observed = Rc::new(RefCell::new(Vec::new()));
    let observer: Option<TrajectoryRecordObserver> = with_observer.then(|| {
        let observed = observed.clone();
        Rc::new(move |record: &TrajectoryRecord| {
            observed
                .borrow_mut()
                .push(RecordObservation::from_record(record));
        }) as TrajectoryRecordObserver
    });
    let children = ObservingChildren {
        clock: clock.clone(),
        sink: sink.clone(),
        tools: EchoToolDispatcher::new(Bytes::from_static(b"ok")),
        scripts: BTreeMap::from([(vec![0], echo_then_submit("c0"))]),
        observer: observer.clone(),
    };
    let model = ScriptedModelClient::new([
        turn_owned(&[delegate("d0", "subtask")]),
        turn(&[("s", "submit", "{}")], 4),
    ]);
    let tools = EchoToolDispatcher::new(Bytes::from_static(b"ok"));
    let runner = AgentRunner::new(
        clock,
        &model,
        Some(&tools),
        sink.clone(),
        SessionCancel::eval(),
    )
    .with_children(&children)
    .with_record_observer(observer);
    let outcome = stopped(runner.run(open_root(&spec)).await);
    let observed = observed.borrow().clone();
    (outcome, records(&sink), observed)
}

/// The projected event's kind, spelled as the record's `kind_name`.
fn observed_kind_name(event: &ObservedEvent) -> &'static str {
    match event {
        ObservedEvent::Started(_) => "started",
        ObservedEvent::ModelCallPlanned { .. } => "model_call_planned",
        ObservedEvent::ModelCallFirstToken(_) => "model_call_first_token",
        ObservedEvent::ModelCallCompleted { .. } => "model_call_completed",
        ObservedEvent::ModelCallFailed(_) => "model_call_failed",
        ObservedEvent::FormatError { .. } => "format_error",
        ObservedEvent::BudgetRefused(_) => "budget_refused",
        ObservedEvent::ContextCompaction { .. } => "context_compaction",
        ObservedEvent::ToolCallPlanned { .. } => "tool_call_planned",
        ObservedEvent::ToolCallCompleted { .. } => "tool_call_completed",
        ObservedEvent::Waited(_) => "waited",
        ObservedEvent::ChildStarted(_) => "child_started",
        ObservedEvent::ChildStopped(_) => "child_stopped",
        ObservedEvent::Stopped(_) => "stopped",
    }
}

/// The tap sees every record the sink accepted, in submission order, each
/// with its final trial-wide `seq` — including the root's and the child's
/// `Started` records, which bypass `emit_at`.
#[tokio::test(flavor = "current_thread")]
async fn observer_sees_every_record_with_final_seq_including_started_and_children() {
    let (outcome, records, observed) = run_delegating(true).await;
    assert_eq!(outcome.stop, AgentStopReason::Submitted);
    assert_eq!(
        observed.len(),
        records.len(),
        "every submitted record is observed exactly once"
    );
    assert!(observed.len() >= 10, "the delegated session emits records");
    for (index, (observation, record)) in observed.iter().zip(&records).enumerate() {
        assert_eq!(observation.seq, index as u64, "dense attempt-wide seq");
        assert_eq!(observation.seq, record.seq);
        assert_eq!(observation.path, record.path);
        assert_eq!(observation.at_ns, record.at_ns);
        assert_eq!(
            observed_kind_name(&observation.event),
            record.event.kind_name()
        );
        let declared: Vec<u64> = record
            .blobs()
            .iter()
            .map(|blob| match blob.reference() {
                BlobRef::Stored { len, .. } | BlobRef::Elided { len } => len,
            })
            .collect();
        assert_eq!(observation.blob_lens, declared);
    }
    // The child's Started lands mid-trial with its parent edge.
    let child_path = AgentPath::root().child(0);
    let child_started = observed
        .iter()
        .find(|observation| {
            matches!(&observation.event, ObservedEvent::Started(_))
                && observation.path == child_path
        })
        .expect("the child's Started is observed");
    assert!(child_started.seq > 0, "a child's Started lands mid-attempt");
    let ObservedEvent::Started(event) = &child_started.event else {
        unreachable!();
    };
    assert_eq!(
        event.parent_call,
        Some(ToolCallId::new("d0").expect("fixture id")),
        "the parent edge is the delegating call"
    );
    // The child's restamped first-token record is observed between its
    // call's planned and completed records.
    assert!(
        observed.iter().any(|observation| {
            matches!(&observation.event, ObservedEvent::ModelCallFirstToken(_))
                && observation.path == child_path
        }),
        "the child's first-token record is observed"
    );
    // Both sessions' terminals are observed; the root stops last.
    for path in [AgentPath::root(), child_path] {
        assert!(
            observed.iter().any(|observation| {
                matches!(&observation.event, ObservedEvent::Stopped(_)) && observation.path == path
            }),
            "session {path} terminal is observed"
        );
    }
    let last = observed.last().expect("nonempty");
    assert!(
        matches!(&last.event, ObservedEvent::Stopped(_)) && last.path == AgentPath::root(),
        "the root's Stopped is the final observation"
    );
}

/// Attaching the tap changes nothing the sink writes: with and without the
/// observer (projecting every record), the scripted session's trajectory
/// records — and their serialized bytes — are identical.
#[tokio::test(flavor = "current_thread")]
async fn trajectory_is_byte_identical_with_and_without_the_observer() {
    let (outcome_with, records_with, observed) = run_delegating(true).await;
    let (outcome_without, records_without, _) = run_delegating(false).await;
    assert_eq!(outcome_with, outcome_without);
    assert_eq!(records_with, records_without);
    assert_eq!(observed.len(), records_with.len());
    for (with, without) in records_with.iter().zip(&records_without) {
        assert_eq!(
            serde_json::to_string(with).expect("records serialize"),
            serde_json::to_string(without).expect("records serialize"),
            "the trajectory bytes are identical with the tap attached"
        );
    }
}

/// A panicking observer is contained: the run completes and the trajectory
/// is exactly the no-observer run's.
#[tokio::test(flavor = "current_thread")]
async fn a_panicking_observer_never_fails_the_run() {
    async fn run_plain(
        observer: Option<TrajectoryRecordObserver>,
    ) -> (AgentOutcome, Vec<TrajectoryRecord>) {
        let spec = presets::echo_spec(4, "task").expect("the echo spec resolves");
        let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
        let sink = TrajectorySink::memory();
        let model = ScriptedModelClient::new([turn(&[("s", "submit", "{}")], 1)]);
        let tools = EchoToolDispatcher::new(Bytes::from_static(b"ok"));
        let runner = AgentRunner::new(
            clock,
            &model,
            Some(&tools),
            sink.clone(),
            SessionCancel::eval(),
        )
        .with_record_observer(observer);
        let outcome = stopped(runner.run(open_root(&spec)).await);
        (outcome, records(&sink))
    }
    let panicking: TrajectoryRecordObserver =
        Rc::new(|_: &TrajectoryRecord| panic!("observer defect"));
    let (outcome_with, records_with) = run_plain(Some(panicking)).await;
    let (outcome_without, records_without) = run_plain(None).await;
    assert_eq!(outcome_with.stop, AgentStopReason::Submitted);
    assert_eq!(outcome_with, outcome_without);
    assert_eq!(records_with, records_without);
    assert!(
        matches!(
            records_with.last().map(|record| &record.event),
            Some(aiperf_core::model::agent::trajectory::TrajectoryEvent::Stopped(_))
        ),
        "the terminal record was still submitted"
    );
}

/// Over one representative record per event variant, the projection carries
/// every payload's declared length and none of its bytes.
#[test]
fn projection_of_every_fixture_variant_drops_payload_bytes() {
    let mut resolver = MapResolver::default();
    let records = all_variant_records(&mut resolver);
    assert_eq!(records.len(), 18, "the fixture covers every variant");
    let payloads: Vec<&str> = resolver
        .payloads
        .values()
        .filter_map(|payload| std::str::from_utf8(payload).ok())
        // Sub-4-byte payloads ("{}", "[]") cannot be distinguished from
        // structural Debug punctuation; the type-level property (no Bytes or
        // Blob field exists on the projection) covers them.
        .filter(|payload| payload.len() >= 4)
        .collect();
    assert!(!payloads.is_empty());
    for record in &records {
        let observation = RecordObservation::from_record(record);
        let declared: Vec<u64> = record
            .blobs()
            .iter()
            .map(|blob| match blob.reference() {
                BlobRef::Stored { len, .. } | BlobRef::Elided { len } => len,
            })
            .collect();
        assert_eq!(
            observation.blob_lens,
            declared,
            "payload lengths survive for {:?}",
            record.event.kind_name()
        );
        let rendered = format!("{observation:?}");
        for payload in &payloads {
            assert!(
                !rendered.contains(payload),
                "the projection of {:?} leaked payload {payload:?}",
                record.event.kind_name()
            );
        }
    }
}
