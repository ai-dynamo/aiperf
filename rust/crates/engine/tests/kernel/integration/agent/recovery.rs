// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Harbor terminus_2 context-overflow recovery contracts (oracle bfc6c005):
//! a provider rejection summarizes and continues instead of terminating, the
//! proactive free-token threshold compacts before the next call, the
//! fallback chain degrades exactly like the oracle's, and the
//! `context_compaction` record carries the complete post-compaction history.

use aiperf_core::clock::SimClock;
use aiperf_core::model::agent::limits::AgentLimitKind;
use aiperf_core::model::agent::spec::TrajectoryMode;
use aiperf_core::model::agent::stop::AgentStopReason;
use aiperf_core::model::agent::stop::ProviderFailureClass;
use aiperf_core::model::agent::trajectory::AgentHeader;
use aiperf_core::model::agent::trajectory::AgentPath;
use aiperf_core::model::agent::trajectory::BlobRef;
use aiperf_core::model::agent::trajectory::CompactionTier;
use aiperf_core::model::agent::trajectory::CompactionTrigger;
use aiperf_core::model::agent::trajectory::ContextCompactionEvent;
use aiperf_core::model::agent::trajectory::TrajectoryEvent;
use aiperf_core::model::agent::trajectory::TrajectoryRecord;
use aiperf_core::model::agent::trajectory::Usage;
use aiperf_core::model::exchange::measure::FinishReason;
use aiperf_core::model::exchange::wire::ChatMessage;
use aiperf_core::model::exchange::wire::ChatRole;
use aiperf_core::model::exchange::wire::ToolCallFunction;
use aiperf_core::model::exchange::wire::ToolCallId;
use aiperf_core::model::exchange::wire::ToolCallKind;
use aiperf_core::model::exchange::wire::ToolCallWire;
use aiperf_engine::kernel::agent::history::{
    ChatHistory, ContextCompaction, ContextCompactionPolicy, ContextCompactionRefused,
};
use aiperf_engine::kernel::agent::model::{ModelCallOutcome, ModelClient};
use aiperf_engine::kernel::agent::runner::{AgentRunResult, AgentRunner};
use aiperf_engine::kernel::agent::trajectory::TrajectoryStore;
use aiperf_workloads::agent::cancel::SessionCancel;
use aiperf_workloads::agent::presets::{EchoToolDispatcher, echo_spec};
use aiperf_workloads::agent::state::AgentStateMachine;
use aiperf_workloads::agent::trajectory::TrajectorySink;
use async_trait::async_trait;
use bytes::Bytes;
use std::cell::RefCell;
use std::collections::VecDeque;
use std::num::NonZeroU32;
use std::rc::Rc;
use std::sync::Arc;
use uuid::Uuid;

fn terminal(result: AgentRunResult) -> aiperf_core::model::agent::trajectory::AgentOutcome {
    match result {
        AgentRunResult::Stopped(outcome) => outcome,
        other => panic!("fixture should be admitted: {other:?}"),
    }
}

fn open(spec: Arc<aiperf_core::model::agent::spec::AgentSpec>) -> AgentStateMachine {
    AgentStateMachine::open(
        spec.clone(),
        AgentHeader {
            session_id: "recovery-proof".into(),
            path: AgentPath::root(),
            started_at_ns: 0,
            definition_digest: spec.definition_digest.clone(),
            parent_call: None,
        },
    )
    .0
}

/// A scripted model that snapshots each call's request-history wire messages
/// (the runner's sub-calls and the post-compaction call are all visible).
struct HistoryProbeModel {
    outcomes: RefCell<VecDeque<ModelCallOutcome>>,
    seen: RefCell<Vec<Vec<Bytes>>>,
    seen_records: RefCell<Vec<Vec<Bytes>>>,
}
impl HistoryProbeModel {
    fn new(outcomes: impl IntoIterator<Item = ModelCallOutcome>) -> Self {
        Self {
            outcomes: RefCell::new(outcomes.into_iter().collect()),
            seen: RefCell::new(Vec::new()),
            seen_records: RefCell::new(Vec::new()),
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
        self.seen_records
            .borrow_mut()
            .push(history.compaction_records().to_vec());
        self.outcomes
            .borrow_mut()
            .pop_front()
            .unwrap_or(ModelCallOutcome::SettlementLost)
    }
}

type CompactionInput = (Vec<ChatMessage>, Vec<Bytes>, u64, Option<u64>);

struct TestCompactionPolicy {
    retained: Vec<usize>,
    appended: Vec<ChatMessage>,
    records: Vec<Bytes>,
    refuse: bool,
    seen: RefCell<Vec<CompactionInput>>,
}

impl TestCompactionPolicy {
    fn new(retained: Vec<usize>, appended: Vec<ChatMessage>, records: Vec<Bytes>) -> Self {
        Self {
            retained,
            appended,
            records,
            refuse: false,
            seen: RefCell::new(Vec::new()),
        }
    }

    fn refusing() -> Self {
        Self {
            retained: Vec::new(),
            appended: Vec::new(),
            records: Vec::new(),
            refuse: true,
            seen: RefCell::new(Vec::new()),
        }
    }
}

impl ContextCompactionPolicy for TestCompactionPolicy {
    fn compact(
        &self,
        messages: &[ChatMessage],
        records: &[Bytes],
        context_tokens: u64,
        history_bytes: Option<u64>,
    ) -> Result<ContextCompaction, ContextCompactionRefused> {
        self.seen.borrow_mut().push((
            messages.to_vec(),
            records.to_vec(),
            context_tokens,
            history_bytes,
        ));
        if self.refuse {
            return Err(ContextCompactionRefused);
        }
        Ok(ContextCompaction {
            retained: self.retained.clone(),
            appended: self.appended.clone(),
            records: self.records.clone(),
        })
    }
}

fn user_message(content: &str) -> ChatMessage {
    ChatMessage {
        role: ChatRole::User,
        content: Some(content.into()),
        tool_calls: vec![],
        tool_call_id: None,
        reasoning: None,
    }
}

/// A text-bearing completion (a sub-call's summary/questions/answers, or a
/// text reply).
fn text_reply(content: &str, usage: Usage) -> ModelCallOutcome {
    ModelCallOutcome::Completed {
        message: ChatMessage {
            role: ChatRole::Assistant,
            content: Some(content.into()),
            tool_calls: vec![],
            tool_call_id: None,
            reasoning: None,
        },
        finish: FinishReason::Stop,
        usage,
        record_uuid: Uuid::nil(),
        start_ns: 0,
        first_token_ns: None,
        end_ns: 0,
    }
}

/// A tool-calling completion with the given argument payload.
fn tool_call_reply(id: &str, name: &str, arguments: &str, usage: Usage) -> ModelCallOutcome {
    ModelCallOutcome::Completed {
        message: ChatMessage {
            role: ChatRole::Assistant,
            content: None,
            tool_calls: vec![ToolCallWire {
                id: ToolCallId::new(id).unwrap(),
                kind: ToolCallKind::Function,
                function: ToolCallFunction {
                    name: name.into(),
                    arguments: arguments.into(),
                },
            }],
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

async fn full_file_sink(directory: &std::path::Path) -> Rc<TrajectorySink> {
    TrajectoryStore::new()
        .open(directory, TrajectoryMode::Full, Default::default(), None)
        .await
        .expect("open full trajectory sink")
}

fn kind_of(record: &TrajectoryRecord) -> &'static str {
    record.event.kind_name()
}

/// The one context_compaction record in the log, with its blob payloads
/// resolved.
fn compaction_record(records: &[TrajectoryRecord]) -> (ContextCompactionEvent, Vec<ChatMessage>) {
    let mut found = None;
    for record in records {
        if let TrajectoryEvent::ContextCompaction(event) = &record.event {
            assert!(found.is_none(), "at most one compaction per fixture");
            let history = event
                .history
                .iter()
                .map(|blob| {
                    let payload = blob.payload().expect("memory sink keeps payloads");
                    serde_json::from_slice(payload).expect("history blob is a chat message")
                })
                .collect();
            found = Some((event.clone(), history));
        }
    }
    found.expect("the recovery was recorded")
}

/// The recovery-enabled echo spec: the preset's summarization policy is off
/// (it is the harness's own loop, not a Harbor surface), so the fixtures
/// enable it explicitly with the authored context window.
fn recovery_spec(
    model_calls: u32,
    context_tokens: u32,
    threshold: Option<u32>,
) -> Arc<aiperf_core::model::agent::spec::AgentSpec> {
    recovery_spec_opt(model_calls, Some(context_tokens), threshold)
}

/// The recovery-enabled echo spec with an optional authored context window
/// (absent exercises the oracle's 1,000,000-token litellm fallback limit).
fn recovery_spec_opt(
    model_calls: u32,
    context_tokens: Option<u32>,
    threshold: Option<u32>,
) -> Arc<aiperf_core::model::agent::spec::AgentSpec> {
    let mut spec = (*echo_spec(model_calls, "task").unwrap()).clone();
    spec.limits.enable_summarize = true;
    spec.limits.context_tokens = context_tokens.and_then(NonZeroU32::new);
    spec.limits.proactive_summarization_threshold = threshold.and_then(NonZeroU32::new);
    Arc::new(spec)
}

#[tokio::test(flavor = "current_thread")]
async fn provider_overflow_summarizes_and_continues() {
    // Harbor bfc6c005: the provider rejects
    // call 0 for context length; with summarization enabled the runner
    // unwinds (nothing to drop here), runs the three-step summarization, and
    // continues with the handoff — never terminating for the overflow.
    let sub_usage = |prompt: u32, completion: u32| Usage {
        prompt_tokens: prompt,
        cached_prompt_tokens: 0,
        completion_tokens: completion,
    };
    let model = HistoryProbeModel::new([
        ModelCallOutcome::ContextOverflow,
        text_reply("SUMMARY", sub_usage(100, 10)),
        text_reply("QUESTIONS", sub_usage(50, 5)),
        text_reply("ANSWERS", sub_usage(200, 20)),
        tool_call_reply("s", "submit", "{}", sub_usage(30, 3)),
    ]);
    let sink = TrajectorySink::memory();
    let tools = EchoToolDispatcher::new(Bytes::new());
    // A large context window: the unwind's 4000-free-token target is already
    // met, so the full tier runs over the whole (two-message) history.
    let spec = recovery_spec(8, 100_000, None);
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
    // Two planned calls: the overflowed one (settled by the compaction) and
    // the post-recovery submit. The sub-calls are not session model calls.
    assert_eq!(outcome.counters.model_calls, 2);
    // The sub-calls' usage folds into the session counters (the oracle's
    // SubagentMetrics fold): prompt 100+50+200+30,
    // completion 10+5+20+3.
    assert_eq!(outcome.counters.uncached_input_tokens, 380);
    assert_eq!(outcome.counters.output_tokens, 38);
    let records = records(&sink);
    let kinds: Vec<&str> = records.iter().map(kind_of).collect();
    assert_eq!(
        kinds,
        [
            "started",
            "model_call_planned",
            "context_compaction",
            "model_call_planned",
            "model_call_completed",
            "tool_call_planned",
            "tool_call_completed",
            "stopped",
        ],
        "{kinds:?}"
    );
    let (event, history) = compaction_record(&records);
    assert_eq!(
        event.call,
        Some(aiperf_core::model::agent::trajectory::ModelCallIndex::new(
            0
        ))
    );
    assert_eq!(event.trigger, CompactionTrigger::ProviderOverflow);
    assert_eq!(event.tier, CompactionTier::Summarized);
    assert_eq!(event.retained, 1);
    assert_eq!(event.dropped, 1);
    assert_eq!(event.usage, sub_usage(350, 35));
    // The complete post-compaction history: the
    // system message, the question exchange, and the handoff.
    assert_eq!(history.len(), 4);
    assert_eq!(history[0].role, ChatRole::System);
    assert_eq!(history[1].role, ChatRole::User);
    assert_eq!(history[2].role, ChatRole::Assistant);
    assert_eq!(history[3].role, ChatRole::User);
    let question_prompt = history[1].content.as_deref().unwrap();
    assert!(
        question_prompt.contains("**Original Task:** task"),
        "{question_prompt}"
    );
    assert!(question_prompt.contains("SUMMARY"), "{question_prompt}");
    assert_eq!(history[2].content.as_deref(), Some("QUESTIONS"));
    assert_eq!(
        history[3].content.as_deref(),
        Some(
            "Here are the answers the other agent provided.\n\nANSWERS\n\nContinue working on this task from where the previous agent left off. You can no longer ask questions. Please follow the spec to interact with the terminal."
        )
    );
    // The sub-calls saw the oracle's histories: the summary over the full
    // history plus its prompt; the questions with an empty history; the
    // answers over the history plus the summary exchange.
    let seen = model.seen.borrow();
    assert_eq!(seen.len(), 5);
    let summary_history = &seen[1];
    assert_eq!(summary_history.len(), 3); // system, task, summary prompt
    let questions_history = &seen[2];
    assert_eq!(questions_history.len(), 1); // the question prompt alone
    let answers_history = &seen[3];
    assert_eq!(answers_history.len(), 5); // + summary prompt, summary, answer request
    // The post-compaction call was issued against exactly the recorded
    // history (its planned record's appended window is empty).
    let post = &seen[4];
    assert_eq!(post.len(), 4);
    for (wire, message) in post.iter().zip(&history) {
        let parsed: ChatMessage = serde_json::from_slice(wire).unwrap();
        assert_eq!(&parsed, message);
    }
    let second_plan = records
        .iter()
        .find_map(|record| match &record.event {
            TrajectoryEvent::ModelCallPlanned(event) if event.call.get() == 1 => Some(event),
            _ => None,
        })
        .expect("the second plan");
    assert!(second_plan.appended.is_empty());
}

#[tokio::test(flavor = "current_thread")]
async fn proactive_threshold_compacts_before_the_next_call() {
    // Harbor bfc6c005: at the playback top,
    // below the proactive free-token threshold, the oracle summarizes and the
    // handoff replaces the pending prompt. Call 0 completes normally; its
    // large tool-call arguments push the estimated context use within the
    // threshold, so call 1 is preceded by a compaction (never issued against
    // the grown history).
    // A valid JSON object for the echo schema, large enough to charge the
    // history estimate past the proactive threshold.
    let big_args = format!(r#"{{"k":"{}"}}"#, "x".repeat(40_000));
    let model = HistoryProbeModel::new([
        tool_call_reply("e", "echo", &big_args, Usage::default()),
        text_reply("SUMMARY", Usage::default()),
        text_reply("QUESTIONS", Usage::default()),
        text_reply("ANSWERS", Usage::default()),
        tool_call_reply("s", "submit", "{}", Usage::default()),
    ]);
    let sink = TrajectorySink::memory();
    let tools = EchoToolDispatcher::new(Bytes::from_static(b"obs"));
    // est(system+task) is small (~20 tokens): at call 0 the free estimate is
    // over the 8000 threshold; after the 40 KB argument charge (~10,000
    // tokens) it is below.
    let spec = recovery_spec(8, 8_100, Some(8_000));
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
    assert_eq!(outcome.counters.model_calls, 2);
    let records = records(&sink);
    let kinds: Vec<&str> = records.iter().map(kind_of).collect();
    assert_eq!(
        kinds,
        [
            "started",
            "model_call_planned",
            "model_call_completed",
            "tool_call_planned",
            "tool_call_completed",
            // The compaction precedes the next plan: the trigger is the
            // proactive threshold, and no issued call is settled by it.
            "context_compaction",
            "model_call_planned",
            "model_call_completed",
            "tool_call_planned",
            "tool_call_completed",
            "stopped",
        ],
        "{kinds:?}"
    );
    let (event, history) = compaction_record(&records);
    assert_eq!(event.call, None);
    assert_eq!(event.trigger, CompactionTrigger::ProactiveThreshold);
    assert_eq!(event.tier, CompactionTier::Summarized);
    // The proactive path never unwinds (the oracle calls the
    // summarizer directly); the full tier keeps the system message and
    // replaces the rest.
    assert_eq!(event.retained, 1);
    assert_eq!(event.dropped, 3);
    assert_eq!(history.len(), 4);
    // The questions prompt carried the current screen (the newest tool
    // observation).
    let question_prompt = history[1].content.as_deref().unwrap();
    assert!(
        question_prompt.contains("**Current Terminal Screen:**\nobs"),
        "{question_prompt}"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn provider_overflow_with_summarize_disabled_still_stops() {
    // With enable_summarize off the oracle
    // reraises; the session stops ContextOverflow as before. (The echo
    // preset's policy is off; nothing overrides it here.)
    let model = HistoryProbeModel::new([ModelCallOutcome::ContextOverflow]);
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
        .run(open(echo_spec(8, "task").unwrap()))
        .await,
    );
    assert_eq!(outcome.stop, AgentStopReason::ContextOverflow);
    assert_eq!(outcome.counters.model_calls, 1);
    assert_eq!(model.seen.borrow().len(), 1);
    assert!(
        records(&sink)
            .iter()
            .all(|record| !matches!(record.event, TrajectoryEvent::ContextCompaction(_)))
    );
}

#[tokio::test(flavor = "current_thread")]
async fn host_policy_elides_an_interior_group_and_records_the_replacement() {
    let model = HistoryProbeModel::new([
        tool_call_reply("e1", "echo", r#"{"old":true}"#, Usage::default()),
        tool_call_reply("e2", "echo", r#"{"new":true}"#, Usage::default()),
        ModelCallOutcome::ContextOverflow,
        tool_call_reply("s", "submit", "{}", Usage::default()),
    ]);
    let record = Bytes::from_static(br#"{"schema":"drax.conversation-elision/1","from":2,"to":3}"#);
    let policy = TestCompactionPolicy::new(
        vec![0, 1, 4, 5],
        vec![user_message("compacted")],
        vec![record.clone()],
    );
    let sink = TrajectorySink::memory();
    let tools = EchoToolDispatcher::new(Bytes::from_static(b"obs"));
    let mut spec = (*echo_spec(8, "task").unwrap()).clone();
    spec.limits.context_tokens = NonZeroU32::new(12_000);
    // The installed policy, not enable_summarize, enables this recovery.
    assert!(!spec.limits.enable_summarize);
    let mut history = ChatHistory::default();
    let outcome = terminal(
        AgentRunner::new(
            Rc::new(SimClock::new()),
            &model,
            Some(&tools),
            sink.clone(),
            SessionCancel::eval(),
        )
        .with_context_compaction_policy(&policy)
        .run_with_history(open(Arc::new(spec)), &mut history)
        .await,
    );
    assert_eq!(outcome.stop, AgentStopReason::Submitted);
    assert_eq!(outcome.counters.model_calls, 4);
    // Two echoes, the triggering overflow and the post-compaction submit: no
    // summarization sub-call was inserted between them.
    assert_eq!(model.seen.borrow().len(), 4);
    {
        let seen = policy.seen.borrow();
        assert_eq!(seen.len(), 1);
        assert_eq!(seen[0].0.len(), 6);
        assert!(seen[0].1.is_empty());
        assert_eq!(seen[0].2, 12_000);
        assert_eq!(seen[0].3, Some(8 * 1024 * 1024));
        // Native optional content and complete tool calls reach the policy.
        assert_eq!(seen[0].0[2].content, None);
        assert_eq!(seen[0].0[2].tool_calls.len(), 1);
    }
    let (event, compacted) = compaction_record(&records(&sink));
    assert_eq!(event.tier, CompactionTier::ScreenOnly);
    assert_eq!(event.retained, 4);
    assert_eq!(event.dropped, 2);
    assert_eq!(event.usage, Usage::default());
    assert_eq!(compacted.len(), 5);
    assert_eq!(compacted[2].role, ChatRole::Assistant);
    assert_eq!(compacted[2].tool_calls[0].id.as_str(), "e2");
    assert_eq!(compacted[3].role, ChatRole::Tool);
    assert_eq!(compacted[4].content.as_deref(), Some("compacted"));
    assert_eq!(event.policy_records.len(), 1);
    assert_eq!(event.policy_records[0].payload(), Some(&record));
    // The next request and the retained live history see exactly the recorded
    // native replacement and the host's opaque elision record.
    {
        let seen = model.seen.borrow();
        for (wire, message) in seen[3].iter().zip(&compacted) {
            let parsed: ChatMessage = serde_json::from_slice(wire).unwrap();
            assert_eq!(&parsed, message);
        }
    }
    assert_eq!(model.seen_records.borrow()[3], vec![record.clone()]);
    assert_eq!(history.compaction_records(), std::slice::from_ref(&record));
}

#[tokio::test(flavor = "current_thread")]
async fn a_fresh_turn_seeds_inherited_sidecars_into_its_standalone_artifact() {
    let root = tempfile::tempdir().unwrap();
    let first_directory = root.path().join("first");
    let second_directory = root.path().join("second");
    std::fs::create_dir(&first_directory).unwrap();
    std::fs::create_dir(&second_directory).unwrap();
    let record = Bytes::from_static(br#"{"schema":"drax.conversation-elision/1","from":2}"#);

    // Turn A compacts proactively before call zero, then submits. Its file
    // sink is closed before the fresh turn starts.
    let first_sink = full_file_sink(&first_directory).await;
    let first_model = HistoryProbeModel::new([tool_call_reply(
        "a-submit",
        "submit",
        "{}",
        Usage::default(),
    )]);
    let tools = EchoToolDispatcher::new(Bytes::from_static(b"obs"));
    let policy = TestCompactionPolicy::new(vec![0, 1], vec![], vec![record.clone()]);
    let first_spec = recovery_spec(4, 4_000, Some(8_000));
    let mut history = ChatHistory::default();
    let outcome = terminal(
        AgentRunner::new(
            Rc::new(SimClock::new()),
            &first_model,
            Some(&tools),
            first_sink.clone(),
            SessionCancel::eval(),
        )
        .with_context_compaction_policy(&policy)
        .run_with_history(open(first_spec), &mut history)
        .await,
    );
    assert_eq!(outcome.stop, AgentStopReason::Submitted);
    first_sink.close().await.unwrap();

    // Turn B has a fresh model, runner, sink and blob namespace. It never
    // installs a compaction policy and makes two calls, proving the complete
    // snapshot is recorded on its first plan only.
    let second_sink = full_file_sink(&second_directory).await;
    let second_model = HistoryProbeModel::new([
        tool_call_reply("b-echo", "echo", "{}", Usage::default()),
        tool_call_reply("b-submit", "submit", "{}", Usage::default()),
    ]);
    let outcome = terminal(
        AgentRunner::new(
            Rc::new(SimClock::new()),
            &second_model,
            Some(&tools),
            second_sink.clone(),
            SessionCancel::eval(),
        )
        .run_with_history(open(echo_spec(4, "task").unwrap()), &mut history)
        .await,
    );
    assert_eq!(outcome.stop, AgentStopReason::Submitted);
    second_sink.close().await.unwrap();

    let first = aiperf_engine::kernel::agent::read::read_trajectory(&first_directory)
        .expect("turn A artifact reads independently");
    assert_eq!(
        first
            .records
            .iter()
            .filter(|record| matches!(record.event, TrajectoryEvent::ContextCompaction(_)))
            .count(),
        1
    );

    // Inspect the raw second-turn JSON, then resolve its sidecar using only
    // the second turn's own index and blob store.
    let raw = std::fs::read_to_string(second_directory.join("trajectory.jsonl")).unwrap();
    assert!(!raw.contains("context_compaction"));
    let raw_records: Vec<serde_json::Value> = raw
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    let first_plan = raw_records
        .iter()
        .find_map(|record| record["event"].get("model_call_planned"))
        .expect("turn B records a first plan");
    assert_eq!(
        first_plan["policy_records"].as_array().map(Vec::len),
        Some(1),
        "raw first plan carries the inherited sidecar: {raw}"
    );

    let second = aiperf_engine::kernel::agent::read::read_trajectory(&second_directory)
        .expect("turn B sidecar resolves without turn A's store");
    assert!(
        second
            .records
            .iter()
            .all(|record| !matches!(record.event, TrajectoryEvent::ContextCompaction(_)))
    );
    let plans: Vec<_> = second
        .records
        .iter()
        .filter_map(|record| match &record.event {
            TrajectoryEvent::ModelCallPlanned(event) => Some(event),
            _ => None,
        })
        .collect();
    assert_eq!(plans.len(), 2);
    assert_eq!(plans[0].policy_records.len(), 1);
    assert_eq!(plans[0].policy_records[0].payload(), Some(&record));
    assert!(plans[1].policy_records.is_empty());
}

#[tokio::test(flavor = "current_thread")]
async fn scope_free_recovery_still_withholds_the_first_plan_sidecar_seed() {
    // Imported history is monotonically persistence-withheld. Proactive host
    // recovery consumes pending_cut before call zero; cut_in_history must still
    // elide the complete sidecar snapshot on both records without any scope.
    let system = ChatMessage {
        role: ChatRole::System,
        content: Some("Use echo to inspect observations; call submit when done.".into()),
        tool_calls: vec![],
        tool_call_id: None,
        reasoning: None,
    };
    let mut history = ChatHistory::from_messages(&[system, user_message("before")], None).unwrap();
    let record = Bytes::from_static(br#"{"elided":"ab-private"}"#);
    let policy = TestCompactionPolicy::new(vec![0, 1, 2], vec![], vec![record]);
    let directory = tempfile::tempdir().unwrap();
    let sink = full_file_sink(directory.path()).await;
    let model = HistoryProbeModel::new([tool_call_reply(
        "submit-now",
        "submit",
        "{}",
        Usage::default(),
    )]);
    let tools = EchoToolDispatcher::new(Bytes::new());
    let outcome = terminal(
        AgentRunner::new(
            Rc::new(SimClock::new()),
            &model,
            Some(&tools),
            sink.clone(),
            SessionCancel::eval(),
        )
        .with_context_compaction_policy(&policy)
        .run_with_history(open(recovery_spec(4, 4_000, Some(8_000))), &mut history)
        .await,
    );
    assert_eq!(outcome.stop, AgentStopReason::Submitted);
    sink.close().await.unwrap();

    let raw = std::fs::read_to_string(directory.path().join("trajectory.jsonl")).unwrap();
    assert!(!raw.contains("ab-private"));
    let records: Vec<TrajectoryRecord> = raw
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    let sidecars: Vec<_> = records
        .iter()
        .filter_map(|record| match &record.event {
            TrajectoryEvent::ContextCompaction(event) => Some(event.policy_records.as_slice()),
            TrajectoryEvent::ModelCallPlanned(event) => Some(event.policy_records.as_slice()),
            _ => None,
        })
        .collect();
    assert_eq!(sidecars.len(), 2, "compaction and first plan both seed");
    for event in sidecars {
        assert_eq!(event.len(), 1);
        assert!(matches!(event[0].reference(), BlobRef::Elided { .. }));
    }
    let canary = b"ab-private";
    for entry in std::fs::read_dir(directory.path().join("blobs")).unwrap() {
        let bytes = std::fs::read(entry.unwrap().path()).unwrap();
        assert!(!bytes.windows(canary.len()).any(|window| window == canary));
    }
}

#[tokio::test(flavor = "current_thread")]
async fn host_policy_refusal_stops_with_context_overflow_without_subcalls() {
    let model = HistoryProbeModel::new([ModelCallOutcome::ContextOverflow]);
    let policy = TestCompactionPolicy::refusing();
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
        .with_context_compaction_policy(&policy)
        .run(open(echo_spec(8, "task").unwrap()))
        .await,
    );
    assert_eq!(outcome.stop, AgentStopReason::ContextOverflow);
    assert_eq!(outcome.counters.model_calls, 1);
    assert_eq!(model.seen.borrow().len(), 1);
    assert_eq!(policy.seen.borrow().len(), 1);
    let records = records(&sink);
    let kinds: Vec<&str> = records.iter().map(kind_of).collect();
    assert_eq!(kinds, ["started", "model_call_planned", "stopped"]);
}

#[tokio::test(flavor = "current_thread")]
async fn host_policy_budget_rejection_is_atomic_and_unrecorded() {
    let model = HistoryProbeModel::new([ModelCallOutcome::ContextOverflow]);
    let record = Bytes::from_static(b"elision");
    let policy = TestCompactionPolicy::new(
        vec![0, 1],
        vec![user_message(&"x".repeat(128))],
        vec![record],
    );
    let sink = TrajectorySink::memory();
    let tools = EchoToolDispatcher::new(Bytes::new());
    let mut spec = (*echo_spec(8, "task").unwrap()).clone();
    spec.limits.history_bytes = NonZeroU32::new(64);
    let mut history = ChatHistory::default();
    let outcome = terminal(
        AgentRunner::new(
            Rc::new(SimClock::new()),
            &model,
            Some(&tools),
            sink.clone(),
            SessionCancel::eval(),
        )
        .with_context_compaction_policy(&policy)
        .run_with_history(open(Arc::new(spec)), &mut history)
        .await,
    );
    assert_eq!(
        outcome.stop,
        AgentStopReason::Limit {
            limit: AgentLimitKind::HistoryBytes
        }
    );
    assert_eq!(model.seen.borrow().len(), 1);
    let before = model.seen.borrow()[0].clone();
    assert_eq!(history.messages(), before.as_slice());
    assert!(history.compaction_records().is_empty());
    assert!(
        records(&sink)
            .iter()
            .all(|record| !matches!(record.event, TrajectoryEvent::ContextCompaction(_)))
    );
}

#[tokio::test(flavor = "current_thread")]
async fn short_summary_fallback_when_the_full_chain_fails() {
    // The full summarization's first sub-call
    // fails, so the chain falls to the short summary (no history; the task
    // plus the last 1000 screen characters), keeping the unwound history.
    let model = HistoryProbeModel::new([
        ModelCallOutcome::ContextOverflow,
        ModelCallOutcome::Failed {
            class: ProviderFailureClass::Unavailable,
        },
        text_reply(
            "SHORT",
            Usage {
                prompt_tokens: 12,
                cached_prompt_tokens: 0,
                completion_tokens: 4,
            },
        ),
        tool_call_reply("s", "submit", "{}", Usage::default()),
    ]);
    let sink = TrajectorySink::memory();
    let tools = EchoToolDispatcher::new(Bytes::new());
    let spec = recovery_spec(8, 100_000, None);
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
    let records = records(&sink);
    let (event, history) = compaction_record(&records);
    assert_eq!(
        event.call,
        Some(aiperf_core::model::agent::trajectory::ModelCallIndex::new(
            0
        ))
    );
    assert_eq!(event.trigger, CompactionTrigger::ProviderOverflow);
    assert_eq!(event.tier, CompactionTier::ShortSummary);
    // The whole (unwound) history is kept; the handoff is appended.
    assert_eq!(event.retained, 2);
    assert_eq!(event.dropped, 0);
    assert_eq!(history.len(), 3);
    assert_eq!(history[2].role, ChatRole::User);
    assert_eq!(
        history[2].content.as_deref(),
        Some("task\n\nSummary: SHORT")
    );
    // Only the short-summary sub-call's usage is recorded.
    assert_eq!(
        event.usage,
        Usage {
            prompt_tokens: 12,
            cached_prompt_tokens: 0,
            completion_tokens: 4,
        }
    );
    // The short-summary sub-call went out with an empty history.
    let seen = model.seen.borrow();
    assert_eq!(seen.len(), 4);
    assert_eq!(seen[2].len(), 1);
}

#[tokio::test(flavor = "current_thread")]
async fn screen_only_fallback_unwinds_and_needs_no_model_call() {
    // The unwind drops the newest turn
    // until 4000 estimated free tokens remain, both summarization tiers fail
    // (here: their sub-calls fail), and the no-model fallback hands off the
    // task plus the last 1000 screen characters. Call 0's large tool-call
    // arguments push the estimate over the small authored window, so the
    // unwind drops the assistant/observation turn — and the screen keeps the
    // observation, since the oracle's live capture_pane (which the newest
    // observation mirrors) is unaffected by the history unwind.
    let big_args = format!(r#"{{"k":"{}"}}"#, "x".repeat(40_000));
    let model = HistoryProbeModel::new([
        tool_call_reply("e", "echo", &big_args, Usage::default()),
        ModelCallOutcome::ContextOverflow,
        ModelCallOutcome::Failed {
            class: ProviderFailureClass::Unavailable,
        },
        ModelCallOutcome::Failed {
            class: ProviderFailureClass::Unavailable,
        },
        tool_call_reply("s", "submit", "{}", Usage::default()),
    ]);
    let sink = TrajectorySink::memory();
    let tools = EchoToolDispatcher::new(Bytes::from_static(b"obs"));
    let spec = recovery_spec(8, 12_000, None);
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
    let records = records(&sink);
    let (event, history) = compaction_record(&records);
    assert_eq!(event.trigger, CompactionTrigger::ProviderOverflow);
    assert_eq!(event.tier, CompactionTier::ScreenOnly);
    // Four messages before the recovery (system, task, assistant, observation);
    // the unwind dropped the newest pair and the tier keeps the rest.
    assert_eq!(event.retained, 2);
    assert_eq!(event.dropped, 2);
    assert_eq!(event.usage, Usage::default());
    assert_eq!(history.len(), 3);
    assert_eq!(
        history[2].content.as_deref(),
        Some("task\n\nCurrent state: obs")
    );
    // The projection never fired: the server-reported usage base (0) plus
    // the output cap stays under the authored window.
    assert_eq!(outcome.counters.model_calls, 3);
}

#[tokio::test(flavor = "current_thread")]
async fn recovery_trajectory_golden_capture() {
    let directory = tempfile::tempdir().unwrap();
    let store = aiperf_engine::kernel::agent::trajectory::TrajectoryStore::new();
    let sink = store
        .open(
            directory.path(),
            aiperf_core::model::agent::spec::TrajectoryMode::Full,
            Default::default(),
            None,
        )
        .await
        .unwrap();
    let model = HistoryProbeModel::new([
        ModelCallOutcome::ContextOverflow,
        text_reply("SUMMARY", Usage::default()),
        text_reply("QUESTIONS", Usage::default()),
        text_reply("ANSWERS", Usage::default()),
        tool_call_reply("s", "submit", "{}", Usage::default()),
    ]);
    let tools = EchoToolDispatcher::new(Bytes::new());
    let spec = recovery_spec(4, 100_000, None);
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
    let ack = sink.close().await.unwrap();
    let trajectory = std::fs::read(directory.path().join("trajectory.jsonl")).unwrap();
    let index = std::fs::read(directory.path().join("blobs.idx")).unwrap();
    // Regenerate the goldens with AIPERF_CAPTURE_S2=1 (the dump precedes the
    // assertions so a regeneration run prints despite them).
    if std::env::var_os("AIPERF_CAPTURE_S2").is_some() {
        println!(
            "S2_TRAJECTORY_BEGIN\n{}S2_TRAJECTORY_END",
            std::str::from_utf8(&trajectory).unwrap()
        );
        println!(
            "S2_INDEX_BEGIN\n{}S2_INDEX_END",
            std::str::from_utf8(&index).unwrap()
        );
    }
    assert_eq!(
        trajectory.as_slice(),
        include_bytes!("../../gold/agent/recovery.trajectory.jsonl.golden")
    );
    assert_eq!(
        index.as_slice(),
        include_bytes!("../../gold/agent/recovery.blobs.idx")
    );
    use sha2::Digest;
    assert_eq!(
        ack.sha256,
        format!("{:x}", sha2::Sha256::digest(&trajectory))
    );
}

#[tokio::test(flavor = "current_thread")]
async fn projected_overflow_recovers_before_issuing() {
    // The native strengthening (no Harbor trigger — the oracle reaches this
    // state only reactively): the server-reported usage of call 0 plus the
    // output cap exceeds the authored window, so call 1 is never issued
    // against the doomed prompt; the same recovery chain runs with
    // trigger=projected_overflow and no settled call.
    let sub = |content: &str| text_reply(content, Usage::default());
    let model = HistoryProbeModel::new([
        tool_call_reply(
            "e",
            "echo",
            "{}",
            Usage {
                prompt_tokens: 8_000,
                cached_prompt_tokens: 0,
                completion_tokens: 1_000,
            },
        ),
        sub("SUMMARY"),
        sub("QUESTIONS"),
        sub("ANSWERS"),
        tool_call_reply("s", "submit", "{}", Usage::default()),
    ]);
    let sink = TrajectorySink::memory();
    let tools = EchoToolDispatcher::new(Bytes::from_static(b"obs"));
    // 9,000 reported + the 4,096 output cap exceeds the 10,000 window; the
    // proactive threshold is disabled so only the projection fires.
    let spec = recovery_spec(8, 10_000, None);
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
    assert_eq!(outcome.counters.model_calls, 2);
    let records = records(&sink);
    let (event, _) = compaction_record(&records);
    assert_eq!(event.trigger, CompactionTrigger::ProjectedOverflow);
    assert_eq!(event.call, None);
    let kinds: Vec<&str> = records.iter().map(kind_of).collect();
    assert_eq!(
        kinds,
        [
            "started",
            "model_call_planned",
            "model_call_completed",
            "tool_call_planned",
            "tool_call_completed",
            "context_compaction",
            "model_call_planned",
            "model_call_completed",
            "tool_call_planned",
            "tool_call_completed",
            "stopped",
        ],
        "{kinds:?}"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn repeated_overflow_recovers_each_time() {
    // Two provider rejections in a row: each settles through its own
    // compaction record and the session continues (the model_calls budget is
    // what bounds repetition).
    let sub = |content: &str| text_reply(content, Usage::default());
    let model = HistoryProbeModel::new([
        ModelCallOutcome::ContextOverflow,
        sub("SUMMARY-1"),
        sub("QUESTIONS-1"),
        sub("ANSWERS-1"),
        ModelCallOutcome::ContextOverflow,
        sub("SUMMARY-2"),
        sub("QUESTIONS-2"),
        sub("ANSWERS-2"),
        tool_call_reply("s", "submit", "{}", Usage::default()),
    ]);
    let sink = TrajectorySink::memory();
    let tools = EchoToolDispatcher::new(Bytes::new());
    let spec = recovery_spec(8, 100_000, None);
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
    assert_eq!(outcome.counters.model_calls, 3);
    let records = records(&sink);
    let compactions: Vec<&ContextCompactionEvent> = records
        .iter()
        .filter_map(|record| match &record.event {
            TrajectoryEvent::ContextCompaction(event) => Some(event),
            _ => None,
        })
        .collect();
    assert_eq!(compactions.len(), 2);
    assert_eq!(
        compactions[0].call,
        Some(aiperf_core::model::agent::trajectory::ModelCallIndex::new(
            0
        ))
    );
    assert_eq!(
        compactions[1].call,
        Some(aiperf_core::model::agent::trajectory::ModelCallIndex::new(
            1
        ))
    );
    assert_eq!(compactions[0].tier, CompactionTier::Summarized);
    assert_eq!(compactions[1].tier, CompactionTier::Summarized);
    // The second recovery's summary sub-call saw the first compaction's
    // post-history (system + question exchange + handoff), not the original.
    let seen = model.seen.borrow();
    let second_summary_history = &seen[5];
    assert_eq!(second_summary_history.len(), 5);
}

#[tokio::test(flavor = "current_thread")]
async fn proactive_and_projected_triggers_share_one_recovery() {
    // A proactive compaction whose compacted estimate plus the output cap
    // still exceeds the window must not trigger a second, projected recovery
    // before the same plan (the oracle recovers at most once per playback).
    let sub = |content: &str| text_reply(content, Usage::default());
    let model = HistoryProbeModel::new([
        sub("SUMMARY"),
        sub("QUESTIONS"),
        sub("ANSWERS"),
        tool_call_reply("s", "submit", "{}", Usage::default()),
    ]);
    let sink = TrajectorySink::memory();
    let tools = EchoToolDispatcher::new(Bytes::new());
    // est(system+task) is tiny; the 4,000 window is below the 8,000 proactive
    // threshold even at call 0, and the post-compaction estimate plus the
    // 4,096 output cap exceeds it — with a single recovery per call, no
    // projected compaction follows.
    let spec = recovery_spec(8, 4_000, Some(8_000));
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
    assert_eq!(outcome.counters.model_calls, 1);
    let records = records(&sink);
    let (event, _) = compaction_record(&records);
    assert_eq!(event.trigger, CompactionTrigger::ProactiveThreshold);
    assert_eq!(event.call, None);
}

#[tokio::test(flavor = "current_thread")]
async fn unwind_drops_a_multi_tool_turn_as_one_group() {
    // Call 0 declares two echo calls; both observations enter history. The
    // unwind must drop the assistant message together with its two tool
    // results — a surviving assistant with unanswered calls would be an
    // invalid request the provider rejects.
    let big_args = format!(r#"{{"k":"{}"}}"#, "x".repeat(40_000));
    let two_calls = ModelCallOutcome::Completed {
        message: ChatMessage {
            role: ChatRole::Assistant,
            content: None,
            tool_calls: vec![
                ToolCallWire {
                    id: ToolCallId::new("e-1").unwrap(),
                    kind: ToolCallKind::Function,
                    function: ToolCallFunction {
                        name: "echo".into(),
                        arguments: big_args.clone(),
                    },
                },
                ToolCallWire {
                    id: ToolCallId::new("e-2").unwrap(),
                    kind: ToolCallKind::Function,
                    function: ToolCallFunction {
                        name: "echo".into(),
                        arguments: big_args.clone(),
                    },
                },
            ],
            tool_call_id: None,
            reasoning: None,
        },
        finish: FinishReason::ToolCalls,
        usage: Usage::default(),
        record_uuid: Uuid::nil(),
        start_ns: 0,
        first_token_ns: None,
        end_ns: 0,
    };
    let model = HistoryProbeModel::new([
        two_calls,
        ModelCallOutcome::ContextOverflow,
        // The full tier's summary sub-call fails; the short tier keeps the
        // unwound history.
        ModelCallOutcome::Failed {
            class: ProviderFailureClass::Unavailable,
        },
        text_reply("SHORT", Usage::default()),
        tool_call_reply("s", "submit", "{}", Usage::default()),
    ]);
    let sink = TrajectorySink::memory();
    let tools = EchoToolDispatcher::new(Bytes::from_static(b"obs"));
    let spec = recovery_spec(8, 12_000, None);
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
    let records = records(&sink);
    let (event, history) = compaction_record(&records);
    assert_eq!(event.tier, CompactionTier::ShortSummary);
    // [system, task, assistant, tool, tool] unwinds the whole turn: the
    // retained prefix is [system, task], never a dangling assistant.
    assert_eq!(event.retained, 2);
    assert_eq!(event.dropped, 3);
    assert_eq!(history[1].role, ChatRole::User);
    // The next call's request carries no unanswered tool calls.
    let seen = model.seen.borrow();
    let post = seen.last().expect("the post-recovery call");
    for wire in post.iter() {
        let message: ChatMessage = serde_json::from_slice(wire).unwrap();
        assert!(message.tool_calls.is_empty(), "unanswered call retained");
    }
}

#[tokio::test(flavor = "current_thread")]
async fn truncated_or_tool_only_subcalls_fall_back() {
    // A length finish truncates the summary (the oracle raises
    // OutputLengthExceededError and falls through); a tool-only reply has no
    // summary text. Both fail the full tier's first sub-call, reaching the
    // short-summary tier.
    let truncated = ModelCallOutcome::Completed {
        message: ChatMessage {
            role: ChatRole::Assistant,
            content: Some("PART".into()),
            tool_calls: vec![],
            tool_call_id: None,
            reasoning: None,
        },
        finish: FinishReason::Length,
        usage: Usage::default(),
        record_uuid: Uuid::nil(),
        start_ns: 0,
        first_token_ns: None,
        end_ns: 0,
    };
    let model = HistoryProbeModel::new([
        ModelCallOutcome::ContextOverflow,
        truncated,
        text_reply("SHORT", Usage::default()),
        tool_call_reply("s", "submit", "{}", Usage::default()),
    ]);
    let sink = TrajectorySink::memory();
    let tools = EchoToolDispatcher::new(Bytes::new());
    let spec = recovery_spec(8, 100_000, None);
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
    let (event, history) = compaction_record(&records(&sink));
    assert_eq!(event.tier, CompactionTier::ShortSummary);
    assert_eq!(
        history.last().unwrap().content.as_deref(),
        Some("task\n\nSummary: SHORT")
    );

    // A tool-only reply (no text content) likewise fails the tier.
    let model = HistoryProbeModel::new([
        ModelCallOutcome::ContextOverflow,
        tool_call_reply("x", "echo", "{}", Usage::default()),
        text_reply("SHORT", Usage::default()),
        tool_call_reply("s", "submit", "{}", Usage::default()),
    ]);
    let sink = TrajectorySink::memory();
    let tools = EchoToolDispatcher::new(Bytes::new());
    let spec = recovery_spec(8, 100_000, None);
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
    let (event, _) = compaction_record(&records(&sink));
    assert_eq!(event.tier, CompactionTier::ShortSummary);
}

#[tokio::test(flavor = "current_thread")]
async fn budget_recheck_stops_after_recovery_subcalls() {
    // The recovery's sub-call usage charges the session's token budgets; a
    // budget the sub-calls exhausted stops the session before the next call
    // is planned.
    let usage = || Usage {
        prompt_tokens: 90,
        cached_prompt_tokens: 0,
        completion_tokens: 40,
    };
    let model = HistoryProbeModel::new([
        ModelCallOutcome::ContextOverflow,
        text_reply("SUMMARY", usage()),
        text_reply("QUESTIONS", usage()),
        text_reply("ANSWERS", usage()),
    ]);
    let sink = TrajectorySink::memory();
    let tools = EchoToolDispatcher::new(Bytes::new());
    let mut spec = (*echo_spec(8, "task").unwrap()).clone();
    spec.limits.enable_summarize = true;
    spec.limits.context_tokens = NonZeroU32::new(100_000);
    spec.limits.tokens.total = Some(100);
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
        AgentStopReason::Limit {
            limit: AgentLimitKind::TotalTokens
        }
    );
    let records = records(&sink);
    let kinds: Vec<&str> = records.iter().map(kind_of).collect();
    assert_eq!(
        kinds,
        [
            "started",
            "model_call_planned",
            "context_compaction",
            "stopped",
        ],
        "{kinds:?}"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn reactive_recovery_without_context_window_attempts_full_tier() {
    // The oracle's litellm fallback limit is 1,000,000 tokens,
    // so the reactive path with no authored window still
    // trials the full three-step summarization (the unwind no-ops at that
    // limit).
    let sub = |content: &str| text_reply(content, Usage::default());
    let model = HistoryProbeModel::new([
        ModelCallOutcome::ContextOverflow,
        sub("SUMMARY"),
        sub("QUESTIONS"),
        sub("ANSWERS"),
        tool_call_reply("s", "submit", "{}", Usage::default()),
    ]);
    let sink = TrajectorySink::memory();
    let tools = EchoToolDispatcher::new(Bytes::new());
    let spec = recovery_spec_opt(8, None, None);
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
    let records = records(&sink);
    let (event, history) = compaction_record(&records);
    assert_eq!(event.tier, CompactionTier::Summarized);
    assert_eq!(event.retained, 1);
    assert_eq!(event.dropped, 1);
    assert_eq!(history.len(), 4);
    // The summary sub-call saw the full (two-message) history plus the
    // summary prompt — the fallback limit did not skip the tier.
    let seen = model.seen.borrow();
    assert_eq!(seen[1].len(), 3);
}

#[tokio::test(flavor = "current_thread")]
async fn rejected_subcall_usage_is_still_charged() {
    // A truncated (Length) full-tier reply falls back, but its reported
    // usage is still charged to the session (the session spent those
    // tokens): the compaction record carries the rejected tier's usage plus
    // the short tier's.
    let truncated = |usage: Usage| ModelCallOutcome::Completed {
        message: ChatMessage {
            role: ChatRole::Assistant,
            content: Some("PART".into()),
            tool_calls: vec![],
            tool_call_id: None,
            reasoning: None,
        },
        finish: FinishReason::Length,
        usage,
        record_uuid: Uuid::nil(),
        start_ns: 0,
        first_token_ns: None,
        end_ns: 0,
    };
    let sub_usage = |prompt: u32, completion: u32| Usage {
        prompt_tokens: prompt,
        cached_prompt_tokens: 0,
        completion_tokens: completion,
    };
    let model = HistoryProbeModel::new([
        ModelCallOutcome::ContextOverflow,
        truncated(sub_usage(150, 100)),
        text_reply("SHORT", sub_usage(12, 4)),
        tool_call_reply("s", "submit", "{}", Usage::default()),
    ]);
    let sink = TrajectorySink::memory();
    let tools = EchoToolDispatcher::new(Bytes::new());
    let spec = recovery_spec(8, 100_000, None);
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
    let (event, _) = compaction_record(&records(&sink));
    assert_eq!(event.tier, CompactionTier::ShortSummary);
    // The rejected truncated reply's usage is charged too.
    assert_eq!(event.usage, sub_usage(162, 104));
    assert_eq!(outcome.counters.uncached_input_tokens, 162);
    assert_eq!(outcome.counters.output_tokens, 104);
}

#[tokio::test(flavor = "current_thread")]
async fn proactive_recovery_rechecks_budgets_before_planning() {
    // The in-arm budget re-check after a pre-issue recovery: the proactive
    // compaction's sub-call usage exhausts the token budget, so the session
    // stops without ever planning the next call.
    let sub = |content: &str| {
        text_reply(
            content,
            Usage {
                prompt_tokens: 90,
                cached_prompt_tokens: 0,
                completion_tokens: 40,
            },
        )
    };
    let model = HistoryProbeModel::new([
        tool_call_reply(
            "e",
            "echo",
            &format!(r#"{{"k":"{}"}}"#, "x".repeat(40_000)),
            Usage::default(),
        ),
        sub("SUMMARY"),
        sub("QUESTIONS"),
        sub("ANSWERS"),
    ]);
    let sink = TrajectorySink::memory();
    let tools = EchoToolDispatcher::new(Bytes::from_static(b"obs"));
    let mut spec = (*echo_spec(8, "task").unwrap()).clone();
    spec.limits.enable_summarize = true;
    spec.limits.context_tokens = NonZeroU32::new(8_100);
    spec.limits.proactive_summarization_threshold = NonZeroU32::new(8_000);
    // The three sub-calls charge 3 x 130 tokens, past this budget.
    spec.limits.tokens.total = Some(200);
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
        AgentStopReason::Limit {
            limit: AgentLimitKind::TotalTokens
        }
    );
    let records = records(&sink);
    let kinds: Vec<&str> = records.iter().map(kind_of).collect();
    assert_eq!(
        kinds,
        [
            "started",
            "model_call_planned",
            "model_call_completed",
            "tool_call_planned",
            "tool_call_completed",
            "context_compaction",
            "stopped",
        ],
        "{kinds:?}"
    );
}
