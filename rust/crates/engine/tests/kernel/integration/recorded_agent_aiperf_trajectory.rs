// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native trajectory import coverage across the workloads and engine owners.

use std::num::{NonZeroU8, NonZeroU32, NonZeroU64};
use std::path::{Path, PathBuf};

use bytes::Bytes;
use serde_json::Value;

use aiperf_core::model::exchange::wire::ToolCallId;
use aiperf_workloads::graph::recorded_agent::*;

use aiperf_core::model::agent::limits::AgentCounters;
use aiperf_core::model::agent::limits::AgentLimits;
use aiperf_core::model::agent::limits::AgentTimeLedger;
use aiperf_core::model::agent::limits::ChildLimits;
use aiperf_core::model::agent::limits::TokenLimits;
use aiperf_core::model::agent::spec::TrajectoryMode;
use aiperf_core::model::agent::stop::AgentStopReason;
use aiperf_core::model::agent::tool::ToolTermination;
use aiperf_core::model::agent::trajectory::AgentDefinitionDigest;
use aiperf_core::model::agent::trajectory::ChildStartedEvent;
use aiperf_core::model::agent::trajectory::FormatErrorEvent;
use aiperf_core::model::agent::trajectory::FormatErrorKind;
use aiperf_core::model::agent::trajectory::ModelCallCompletedEvent;
use aiperf_core::model::agent::trajectory::ModelCallIndex;
use aiperf_core::model::agent::trajectory::ModelCallPlannedEvent;
use aiperf_core::model::agent::trajectory::StartedEvent;
use aiperf_core::model::agent::trajectory::StoppedEvent;
use aiperf_core::model::agent::trajectory::ToolCallCompletedEvent;
use aiperf_core::model::agent::trajectory::ToolCallHeader;
use aiperf_core::model::agent::trajectory::ToolCallPlannedEvent;
use aiperf_core::model::agent::trajectory::Usage;
use aiperf_core::model::agent::trajectory::WaitKind;
use aiperf_core::model::agent::trajectory::WaitedEvent;
use aiperf_core::model::agent::trajectory::{
    AgentPath, MAX_INLINE_RECORD_BYTES, TrajectoryEvent, TrajectoryRecord,
};
use aiperf_core::model::exchange::measure::FinishReason;
use aiperf_engine::kernel::agent::trajectory::TrajectoryStore;
use aiperf_workloads::agent::trajectory::TrajectorySink;
use uuid::Uuid;

use aiperf_core::config::model::dataset::{AtifAggregatedStepPolicy, RecordedAgentSourceFormat};
use aiperf_workloads::graph::recorded_agent::{
    BuiltinReplayRequestProfileResolver, lower_imported_agent_sessions,
};
use aiperf_workloads::graph::recorded_agent::{
    ImportedAgentSelectionRequest, detect_imported_agent_source, discover_imported_agent_read_set,
    parse_imported_agent_sessions,
};

const SYSTEM_WIRE: &[u8] = br#"{"role":"system","content":"s"}"#;
const USER_WIRE: &[u8] = br#"{"role":"user","content":"u"}"#;
const ASSISTANT_WIRE: &[u8] = br#"{"role":"assistant","content":null,"tool_calls":[{"id":"c0.0","type":"function","function":{"name":"echo","arguments":"{\"text\":\"hi\"}"}}]}"#;
const TOOL_WIRE: &[u8] = br#"{"role":"tool","tool_call_id":"c0.0","content":"ok"}"#;
const FINAL_WIRE: &[u8] = br#"{"role":"assistant","content":"done"}"#;
const TOOLS_WIRE: &[u8] = br#"[{"function":{"description":"echo input","name":"echo","parameters":{"type":"object"}},"type":"function"}]"#;
const SAMPLING_WIRE: &[u8] = br#"{"max_tokens":4096,"temperature":0.7}"#;

fn limits() -> AgentLimits {
    AgentLimits {
        max_parallel_tool_calls: std::num::NonZeroU8::MIN,
        model_calls: NonZeroU32::new(8).expect("nonzero"),
        tool_calls: None,
        max_tool_calls_per_turn: Some(NonZeroU32::new(32).expect("nonzero")),
        command_timeout_ns: NonZeroU64::new(60_000_000_000).expect("nonzero"),
        tokens: TokenLimits::default(),
        context_tokens: None,
        enable_summarize: false,
        proactive_summarization_threshold: None,
        wall_time_ns: None,
        working_time_ns: None,
        history_bytes: Some(NonZeroU32::new(8 * 1024 * 1024).expect("nonzero")),
        max_response_bytes: NonZeroU32::new(8 * 1024 * 1024).expect("nonzero"),
        consecutive_format_errors: Some(NonZeroU8::new(3).expect("nonzero")),
        children: ChildLimits::default(),
    }
}

fn digest() -> AgentDefinitionDigest {
    AgentDefinitionDigest::new("a".repeat(64)).expect("valid digest shape")
}

fn started(seq: u64, path: AgentPath, at_ns: i64, session_id: &str) -> TrajectoryRecord {
    TrajectoryRecord {
        persistence: None,
        seq,
        path,
        at_ns,
        event: TrajectoryEvent::Started(Box::new(StartedEvent {
            program: digest(),
            limits: limits(),
            parent_call: None,
            session_id: session_id.to_owned(),
        })),
    }
}

fn planned(
    seq: u64,
    at_ns: i64,
    call: u32,
    sink: &TrajectorySink,
    appended: &[&[u8]],
) -> TrajectoryRecord {
    TrajectoryRecord {
        persistence: None,
        seq,
        path: AgentPath::root(),
        at_ns,
        event: TrajectoryEvent::ModelCallPlanned(ModelCallPlannedEvent {
            call: ModelCallIndex::new(call),
            appended: appended
                .iter()
                .map(|wire| sink.blob(Bytes::copy_from_slice(wire)).expect("blob"))
                .collect(),
            policy_records: Vec::new(),
            tools: Some(sink.blob(Bytes::from_static(TOOLS_WIRE)).expect("blob")),
            sampling: sink.blob(Bytes::from_static(SAMPLING_WIRE)).expect("blob"),
            max_output_tokens: Some(4096),
        }),
    }
}

fn completed(
    seq: u64,
    at_ns: i64,
    call: u32,
    sink: &TrajectorySink,
    message: &[u8],
    tool_calls: Vec<ToolCallHeader>,
    completion_tokens: u32,
) -> TrajectoryRecord {
    let finish = if tool_calls.is_empty() {
        FinishReason::Stop
    } else {
        FinishReason::ToolCalls
    };
    TrajectoryRecord {
        persistence: None,
        seq,
        path: AgentPath::root(),
        at_ns,
        event: TrajectoryEvent::ModelCallCompleted(ModelCallCompletedEvent {
            call: ModelCallIndex::new(call),
            message: sink.blob(Bytes::copy_from_slice(message)).expect("blob"),
            tool_calls,
            finish,
            usage: Usage {
                prompt_tokens: 7,
                cached_prompt_tokens: 0,
                completion_tokens,
            },
            record_uuid: Uuid::new_v4(),
        }),
    }
}

fn stopped(seq: u64, at_ns: i64) -> TrajectoryRecord {
    TrajectoryRecord {
        persistence: None,
        seq,
        path: AgentPath::root(),
        at_ns,
        event: TrajectoryEvent::Stopped(Box::new(StoppedEvent {
            stop: AgentStopReason::Submitted,
            ledger: AgentTimeLedger::default(),
            counters: AgentCounters::default(),
        })),
    }
}

fn acquire(path: &Path) -> Vec<ImportedAgentSession> {
    let selection = ImportedAgentSelectionRequest::new(
        path.to_path_buf(),
        None,
        RecordedAgentSourceFormat::AiperfTrajectory,
        None,
    )
    .expect("selection request")
    .acquire()
    .expect("acquire selection");
    parse_imported_agent_sessions(selection.read_set(), AtifAggregatedStepPolicy::Refuse)
        .expect("parse read set")
}

/// The canonical two-call echo trajectory: plan, complete with one tool
/// call, tool plan/complete, plan again (a one-second logged gap after the
/// first call's settlement), complete with the submit, stop.
fn echo_records(sink: &TrajectorySink) -> Vec<TrajectoryRecord> {
    let base = 1_000_000_000_i64;
    let tool_call_id = ToolCallId::new("c0.0").expect("valid call id");
    vec![
        started(0, AgentPath::root(), base, "session-1"),
        planned(1, base + 1_000, 0, sink, &[SYSTEM_WIRE, USER_WIRE]),
        completed(
            2,
            base + 2_000_000_000,
            0,
            sink,
            ASSISTANT_WIRE,
            vec![ToolCallHeader {
                call_id: tool_call_id.clone(),
                name: "echo".to_owned(),
                args: sink
                    .blob(Bytes::from_static(br#"{"text":"hi"}"#))
                    .expect("blob"),
            }],
            11,
        ),
        TrajectoryRecord {
            persistence: None,
            seq: 3,
            path: AgentPath::root(),
            at_ns: base + 2_000_100_000,
            event: TrajectoryEvent::ToolCallPlanned(ToolCallPlannedEvent {
                call_id: tool_call_id.clone(),
                tool: "echo".to_owned(),
                args: sink
                    .blob(Bytes::from_static(br#"{"text":"hi"}"#))
                    .expect("blob"),
            }),
        },
        TrajectoryRecord {
            persistence: None,
            seq: 4,
            path: AgentPath::root(),
            at_ns: base + 2_500_000_000,
            event: TrajectoryEvent::ToolCallCompleted(ToolCallCompletedEvent {
                call_id: tool_call_id,
                termination: ToolTermination::Exited { code: 0 },
                output: sink.blob(Bytes::from_static(b"ok")).expect("blob"),
                raw_output_bytes: 2,
                duration_ns: 400_000_000,
            }),
        },
        planned(
            5,
            base + 3_000_000_000,
            1,
            sink,
            &[ASSISTANT_WIRE, TOOL_WIRE],
        ),
        completed(6, base + 4_000_000_000, 1, sink, FINAL_WIRE, vec![], 5),
        stopped(7, base + 4_000_000_100),
    ]
}

#[tokio::test(flavor = "current_thread")]
async fn imports_a_full_trajectory_with_exact_wires_and_logged_gaps() {
    let root = tempfile::tempdir().expect("tempdir");
    // The sink assigns blob references as the records are built, so the
    // fixture drives the production writer end to end.
    let attempt = root.path().join("trial-0");
    std::fs::create_dir(&attempt).expect("create attempt dir");
    let store = TrajectoryStore::new();
    let sink = store
        .open(&attempt, TrajectoryMode::Full, Default::default(), None)
        .await
        .expect("open trajectory sink");
    for record in echo_records(&sink) {
        sink.submit(record).await.expect("submit record");
    }
    sink.close().await.expect("close trajectory sink");

    let sessions = acquire(&attempt);
    assert_eq!(sessions.len(), 1);
    let session = &sessions[0];
    assert_eq!(session.session_id, "session-1");
    assert_eq!(session.source, ImportedAgentSource::AiperfTrajectory);
    assert_eq!(session.calls.len(), 2);
    assert_eq!(session.calls[0].delay_after_previous_us, None);
    assert_eq!(
        session.calls[1].delay_after_previous_us,
        Some(1_000_000.0),
        "the gap is the logged plan-to-previous-settlement duration"
    );
    // Every call carries its exact recorded request-plane payloads.
    for call in &session.calls {
        let wire = call.wire.as_ref().expect("trajectory call wire");
        assert_eq!(
            wire.tools_wire.as_deref(),
            Some(TOOLS_WIRE),
            "the tools blob is retained verbatim"
        );
        assert_eq!(
            wire.additional_body_wire.as_deref(),
            Some(br#"{"temperature":0.7}"#.as_slice()),
            "the sampling blob projects to the temperature body"
        );
        assert_eq!(wire.max_output_tokens, Some(4096));
        assert!(call.tool_schema_available);
    }
    assert_eq!(session.calls[0].output_tokens, Some(11));
    assert_eq!(session.calls[1].output_tokens, Some(5));
    // Request prefixes are the exact recorded wires, in order.
    let roles = |index: usize| {
        session
            .request_messages(index)
            .expect("request history")
            .iter()
            .map(|message| message.role.as_str())
            .collect::<Vec<_>>()
    };
    assert_eq!(roles(0), ["system", "user"]);
    assert_eq!(roles(1), ["system", "user", "assistant", "tool"]);
    let second = session.request_messages(1).expect("request history");
    assert_eq!(second[2].wire.as_ref(), ASSISTANT_WIRE);
    assert_eq!(second[3].wire.as_ref(), TOOL_WIRE);
    assert!(session.tool_results_complete);
    assert_eq!(session.observed_tool_count, 1);
    assert_eq!(session.completed_tool_count, 1);
    // The source digest binds the exact log bytes.
    let log_bytes = std::fs::read(attempt.join("trajectory.jsonl")).expect("read log");
    assert_eq!(
        session.source_digest,
        blake3::hash(&log_bytes).to_hex().to_string()
    );
}

#[tokio::test(flavor = "current_thread")]
async fn compaction_replaces_the_window_for_later_calls() {
    // Harbor terminus_2 summarize-and-continue (oracle bfc6c005): the
    // provider rejects call 0 for context length, the compaction record
    // settles it and carries the complete post-compaction history, and
    // call 1 is issued against exactly that history. The pre-compaction
    // call's window stays resolvable.
    const QUESTION_WIRE: &[u8] = br#"{"role":"user","content":"q"}"#;
    const ANSWER_WIRE: &[u8] = br#"{"role":"assistant","content":"a"}"#;
    const HANDOFF_WIRE: &[u8] = br#"{"role":"user","content":"h"}"#;
    let root = tempfile::tempdir().expect("tempdir");
    let attempt = root.path().join("trial-0");
    std::fs::create_dir(&attempt).expect("create attempt dir");
    let store = TrajectoryStore::new();
    let sink = store
        .open(&attempt, TrajectoryMode::Full, Default::default(), None)
        .await
        .expect("open trajectory sink");
    let base = 1_000_000_000_i64;
    let records = vec![
        started(0, AgentPath::root(), base, "session-1"),
        planned(1, base + 1_000, 0, &sink, &[SYSTEM_WIRE, USER_WIRE]),
        TrajectoryRecord {
            persistence: None,
            seq: 2,
            path: AgentPath::root(),
            at_ns: base + 2_000,
            event: TrajectoryEvent::ContextCompaction(
                aiperf_core::model::agent::trajectory::ContextCompactionEvent {
                    call: Some(ModelCallIndex::new(0)),
                    trigger:
                        aiperf_core::model::agent::trajectory::CompactionTrigger::ProviderOverflow,
                    tier: aiperf_core::model::agent::trajectory::CompactionTier::Summarized,
                    retained: 1,
                    dropped: 1,
                    history: [SYSTEM_WIRE, QUESTION_WIRE, ANSWER_WIRE, HANDOFF_WIRE]
                        .iter()
                        .map(|wire| sink.blob(Bytes::from_static(wire)).expect("blob"))
                        .collect(),
                    policy_records: vec![],
                    usage: Usage::default(),
                },
            ),
        },
        planned(3, base + 3_000, 1, &sink, &[]),
        completed(4, base + 4_000, 1, &sink, FINAL_WIRE, vec![], 5),
        stopped(5, base + 4_100),
    ];
    for record in records {
        sink.submit(record).await.expect("submit record");
    }
    sink.close().await.expect("close trajectory sink");

    let sessions = acquire(&attempt);
    assert_eq!(sessions.len(), 1);
    let session = &sessions[0];
    assert_eq!(session.calls.len(), 2);
    let first = session.request_messages(0).expect("request history");
    assert_eq!(
        first
            .iter()
            .map(|m| m.wire.as_ref())
            .collect::<Vec<&[u8]>>(),
        [SYSTEM_WIRE, USER_WIRE]
    );
    let second = session.request_messages(1).expect("request history");
    assert_eq!(
        second
            .iter()
            .map(|m| m.wire.as_ref())
            .collect::<Vec<&[u8]>>(),
        [SYSTEM_WIRE, QUESTION_WIRE, ANSWER_WIRE, HANDOFF_WIRE]
    );
}

#[tokio::test(flavor = "current_thread")]
async fn compaction_with_an_impossible_retained_prefix_is_refused() {
    let root = tempfile::tempdir().expect("tempdir");
    let attempt = root.path().join("trial-0");
    std::fs::create_dir(&attempt).expect("create attempt dir");
    let store = TrajectoryStore::new();
    let sink = store
        .open(&attempt, TrajectoryMode::Full, Default::default(), None)
        .await
        .expect("open trajectory sink");
    let base = 1_000_000_000_i64;
    let records = vec![
        started(0, AgentPath::root(), base, "session-1"),
        planned(1, base + 1_000, 0, &sink, &[SYSTEM_WIRE, USER_WIRE]),
        TrajectoryRecord {
            persistence: None,
            seq: 2,
            path: AgentPath::root(),
            at_ns: base + 2_000,
            event: TrajectoryEvent::ContextCompaction(
                aiperf_core::model::agent::trajectory::ContextCompactionEvent {
                    call: Some(ModelCallIndex::new(0)),
                    trigger:
                        aiperf_core::model::agent::trajectory::CompactionTrigger::ProviderOverflow,
                    tier: aiperf_core::model::agent::trajectory::CompactionTier::Summarized,
                    // Longer than the recorded history itself: corrupt.
                    retained: 3,
                    dropped: 0,
                    history: vec![],
                    policy_records: vec![],
                    usage: Usage::default(),
                },
            ),
        },
    ];
    for record in records {
        sink.submit(record).await.expect("submit record");
    }
    sink.close().await.expect("close trajectory sink");
    let selection = ImportedAgentSelectionRequest::new(
        attempt.clone(),
        None,
        RecordedAgentSourceFormat::AiperfTrajectory,
        None,
    )
    .expect("selection request")
    .acquire()
    .expect("acquire selection");
    let error =
        parse_imported_agent_sessions(selection.read_set(), AtifAggregatedStepPolicy::Refuse)
            .expect_err("a retained prefix longer than the history is refused");
    let message = error.to_string();
    assert!(
        message.contains("retained count exceeds the recorded post-compaction history"),
        "the refusal names the invariant: {message}"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn imported_trajectory_lowers_to_a_gapped_tools_wired_chain() {
    assert_trajectory_lowering(false).await;
}

#[tokio::test(flavor = "current_thread")]
async fn imported_trajectory_preserves_server_default_sampling() {
    assert_trajectory_lowering(true).await;
}

async fn assert_trajectory_lowering(server_defaults: bool) {
    let root = tempfile::tempdir().expect("tempdir");
    let attempt = root.path().join("trial-0");
    std::fs::create_dir(&attempt).expect("create attempt dir");
    let store = TrajectoryStore::new();
    let sink = store
        .open(&attempt, TrajectoryMode::Full, Default::default(), None)
        .await
        .expect("open trajectory sink");
    for mut record in echo_records(&sink) {
        if server_defaults && let TrajectoryEvent::ModelCallPlanned(event) = &mut record.event {
            event.max_output_tokens = None;
            event.sampling = sink.blob(Bytes::from_static(b"{}")).expect("sampling blob");
        }
        sink.submit(record).await.expect("submit record");
    }
    sink.close().await.expect("close trajectory sink");
    let sessions = acquire(&attempt);
    if server_defaults {
        for call in &sessions[0].calls {
            let wire = call.wire.as_ref().expect("recorded wire");
            assert_eq!(wire.max_output_tokens, None);
            assert_eq!(wire.additional_body_wire.as_deref(), Some(b"{}".as_slice()));
        }
    }

    struct NoopTokenizer;
    impl aiperf_core::model::exchange::TextTokenizer for NoopTokenizer {
        fn encode(&self, text: &str) -> aiperf_core::model::exchange::TokenizerResult<Vec<u32>> {
            Ok(vec![0_u32; text.len().div_ceil(4)])
        }

        fn decode(
            &self,
            token_ids: &[u32],
        ) -> aiperf_core::model::exchange::TokenizerResult<String> {
            Ok(format!("{} tokens", token_ids.len()))
        }

        fn bos_token_id(&self) -> Option<u32> {
            None
        }

        fn eos_token_id(&self) -> Option<u32> {
            None
        }

        fn name(&self) -> &str {
            "noop"
        }
    }
    let mut store = aiperf_core::segment_store::LayeredSegmentBuilder::new();
    let bundle = aiperf_workloads::graph::recorded_agent::lower_imported_agent_sessions(
        &sessions,
        &aiperf_workloads::graph::recorded_agent::BuiltinReplayRequestProfileResolver::default(),
        &NoopTokenizer,
        &mut store,
    )
    .expect("lower trajectory sessions");
    assert_eq!(bundle.programs.len(), 1);
    let graph = &bundle.programs[0].profiling.graph;
    let mut node_ids = graph.nodes.keys().collect::<Vec<_>>();
    node_ids.sort();
    assert_eq!(node_ids, ["llm_0", "llm_1"]);
    let gap_edge = graph
        .edges
        .iter()
        .find(|edge| edge.source == "llm_0" && edge.target == "llm_1")
        .expect("chain edge");
    assert_eq!(gap_edge.delay_after_predecessor_us, Some(1_000_000.0));
    let replay = bundle.programs[0].replay.as_ref().expect("replay metadata");
    assert_eq!(replay.expected_llm_node_count, 2);
    assert_eq!(replay.target_output_tokens, vec![11, 5]);
    assert_eq!(replay.identity.adapter, "aiperf_trajectory");
    assert_eq!(
        replay.comparability_annotations["request_wire_exact"],
        Value::Bool(true)
    );
    for node_id in ["llm_0", "llm_1"] {
        let node = graph.nodes[node_id].as_llm().expect("llm node");
        assert_eq!(node.max_tokens, (!server_defaults).then_some(4096));
        let request = node.request.as_ref().expect("request spec");
        assert!(request.tools.is_some(), "the tools payload is interned");
        assert!(
            request.additional_body.is_some(),
            "the sampling body is interned"
        );
    }
}

#[tokio::test(flavor = "current_thread")]
async fn import_refuses_a_redacted_trajectory() {
    let root = tempfile::tempdir().expect("tempdir");
    let attempt = root.path().join("trial-0");
    std::fs::create_dir(&attempt).expect("create attempt dir");
    let store = TrajectoryStore::new();
    let sink = store
        .open(&attempt, TrajectoryMode::Full, Default::default(), None)
        .await
        .expect("open trajectory sink");
    for record in echo_records(&sink) {
        sink.submit(record).await.expect("submit record");
    }
    sink.close().await.expect("close trajectory sink");
    // Rewrite one planned record with an elided payload reference, the
    // shape a redacted export produces.
    let log_path = attempt.join("trajectory.jsonl");
    let log = std::fs::read_to_string(&log_path).expect("read log");
    let mut lines: Vec<String> = log.lines().map(str::to_owned).collect();
    let mut planned_line: Value = serde_json::from_str(&lines[1]).expect("parse planned record");
    planned_line["event"]["model_call_planned"]["appended"] =
        serde_json::json!([{"elided": {"len": 30}}]);
    lines[1] = serde_json::to_string(&planned_line).expect("serialize");
    std::fs::write(&log_path, lines.join("\n") + "\n").expect("rewrite log");

    let error = ImportedAgentSelectionRequest::new(
        attempt.clone(),
        None,
        RecordedAgentSourceFormat::AiperfTrajectory,
        None,
    )
    .expect("selection request")
    .acquire()
    .and_then(|selection| {
        parse_imported_agent_sessions(selection.read_set(), AtifAggregatedStepPolicy::Refuse)
    })
    .expect_err("a redacted trajectory is refused");
    assert!(
        error.to_string().contains("elided"),
        "the refusal names the elided payload: {error}"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn import_refuses_selective_persistence_as_original_conversation() {
    let root = tempfile::tempdir().expect("tempdir");
    let attempt = root.path().join("trial-0");
    std::fs::create_dir(&attempt).expect("create attempt dir");
    let store = TrajectoryStore::new();
    let sink = store
        .open(&attempt, TrajectoryMode::Full, Default::default(), None)
        .await
        .expect("open trajectory sink");
    for record in echo_records(&sink) {
        sink.submit(record).await.expect("submit record");
    }
    sink.close().await.expect("close trajectory sink");
    // Rewrite one planned record with an elided payload reference, the
    // shape a redacted export produces.
    let log_path = attempt.join("trajectory.jsonl");
    let log = std::fs::read_to_string(&log_path).expect("read log");
    let mut lines: Vec<String> = log.lines().map(str::to_owned).collect();
    let mut planned_line: Value = serde_json::from_str(&lines[1]).expect("parse planned record");
    planned_line["persistence"] = serde_json::json!("env_sourced_redacted");
    lines[1] = serde_json::to_string(&planned_line).expect("serialize");
    std::fs::write(&log_path, lines.join("\n") + "\n").expect("rewrite log");

    let error = ImportedAgentSelectionRequest::new(
        attempt.clone(),
        None,
        RecordedAgentSourceFormat::AiperfTrajectory,
        None,
    )
    .expect("selection request")
    .acquire()
    .and_then(|selection| {
        parse_imported_agent_sessions(selection.read_set(), AtifAggregatedStepPolicy::Refuse)
    })
    .expect_err("a redacted trajectory is refused");
    assert!(
        error.to_string().contains("non-byte-exact"),
        "the refusal names the non-byte-exact provenance: {error}"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn import_refuses_a_redacted_replay_header_by_name() {
    let root = tempfile::tempdir().expect("tempdir");
    let attempt = root.path().join("trial-0");
    std::fs::create_dir(&attempt).expect("create attempt dir");
    let store = TrajectoryStore::new();
    let sink = store
        .open(&attempt, TrajectoryMode::Full, Default::default(), None)
        .await
        .expect("open trajectory sink");
    for record in echo_records(&sink) {
        sink.submit(record).await.expect("submit record");
    }
    sink.close().await.expect("close trajectory sink");
    let log_path = attempt.join("trajectory.jsonl");
    let log = std::fs::read_to_string(&log_path).expect("read log");
    let mut lines: Vec<String> = log.lines().map(str::to_owned).collect();
    lines[0] = serde_json::to_string(&serde_json::json!({
        "seq": 0,
        "path": [],
        "at_ns": 1_000_000_000_i64,
        "event": {"replay_started": {"source": "codex", "recording_sha256": "a".repeat(64), "mode": "redacted"}}
    }))
    .expect("serialize header");
    std::fs::write(&log_path, lines.join("\n") + "\n").expect("rewrite log");

    let error = ImportedAgentSelectionRequest::new(
        attempt.clone(),
        None,
        RecordedAgentSourceFormat::AiperfTrajectory,
        None,
    )
    .expect("selection request")
    .acquire()
    .and_then(|selection| {
        parse_imported_agent_sessions(selection.read_set(), AtifAggregatedStepPolicy::Refuse)
    })
    .expect_err("a redacted replay header is refused");
    assert!(
        error.to_string().contains("redacted"),
        "the refusal names redaction: {error}"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn redacted_attempt_without_a_payload_store_is_named_redacted() {
    // The elision scan runs before the payload-store open: a redacted
    // trial missing blobs.idx is named redacted, not "payload store
    // missing".
    let root = tempfile::tempdir().expect("tempdir");
    let attempt = root.path().join("trial-0");
    std::fs::create_dir(&attempt).expect("create attempt dir");
    let store = TrajectoryStore::new();
    let sink = store
        .open(&attempt, TrajectoryMode::Full, Default::default(), None)
        .await
        .expect("open trajectory sink");
    for record in echo_records(&sink) {
        sink.submit(record).await.expect("submit record");
    }
    sink.close().await.expect("close trajectory sink");
    let log_path = attempt.join("trajectory.jsonl");
    let log = std::fs::read_to_string(&log_path).expect("read log");
    let mut lines: Vec<String> = log.lines().map(str::to_owned).collect();
    let mut planned_line: Value = serde_json::from_str(&lines[1]).expect("parse planned record");
    planned_line["event"]["model_call_planned"]["appended"] =
        serde_json::json!([{"elided": {"len": 30}}]);
    lines[1] = serde_json::to_string(&planned_line).expect("serialize");
    std::fs::write(&log_path, lines.join("\n") + "\n").expect("rewrite log");
    std::fs::remove_file(attempt.join("blobs.idx")).expect("remove the blob index");

    let error = ImportedAgentSelectionRequest::new(
        attempt.clone(),
        None,
        RecordedAgentSourceFormat::AiperfTrajectory,
        None,
    )
    .expect("selection request")
    .acquire()
    .and_then(|selection| {
        parse_imported_agent_sessions(selection.read_set(), AtifAggregatedStepPolicy::Refuse)
    })
    .expect_err("the redacted attempt is refused");
    let message = error.to_string();
    assert!(
        message.contains("elided") && !message.contains("payload store"),
        "the refusal names redaction, not the missing store: {message}"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn import_refuses_an_overbound_whitespace_line() {
    let root = tempfile::tempdir().expect("tempdir");
    let attempt = root.path().join("trial-0");
    std::fs::create_dir(&attempt).expect("create attempt dir");
    let store = TrajectoryStore::new();
    let sink = store
        .open(&attempt, TrajectoryMode::Full, Default::default(), None)
        .await
        .expect("open trajectory sink");
    for record in echo_records(&sink) {
        sink.submit(record).await.expect("submit record");
    }
    sink.close().await.expect("close trajectory sink");
    // A line of padding past the inline bound refuses like any other
    // over-bound line; it must not be chunk-skipped as blank space.
    let mut bytes = std::fs::read(attempt.join("trajectory.jsonl")).expect("read log");
    bytes.extend_from_slice(&vec![b' '; MAX_INLINE_RECORD_BYTES + 2]);
    bytes.push(b'\n');
    std::fs::write(attempt.join("trajectory.jsonl"), bytes).expect("append padding");
    let error = ImportedAgentSelectionRequest::new(
        attempt.clone(),
        None,
        RecordedAgentSourceFormat::AiperfTrajectory,
        None,
    )
    .expect("selection request")
    .acquire()
    .and_then(|selection| {
        parse_imported_agent_sessions(selection.read_set(), AtifAggregatedStepPolicy::Refuse)
    })
    .expect_err("an over-bound whitespace line is refused");
    assert!(
        error.to_string().contains("inline byte bound"),
        "the refusal names the byte bound: {error}"
    );
}

#[test]
fn import_refuses_a_trajectory_without_payloads() {
    // A Summary/Off-mode log has no blob store; it cannot replay.
    let root = tempfile::tempdir().expect("tempdir");
    let attempt = root.path().join("trial-0");
    std::fs::create_dir(&attempt).expect("create attempt dir");
    let record = started(0, AgentPath::root(), 1, "session-1");
    let mut line = serde_json::to_vec(&record).expect("serialize record");
    line.push(b'\n');
    std::fs::write(attempt.join("trajectory.jsonl"), line).expect("write log");
    let error = ImportedAgentSelectionRequest::new(
        attempt.clone(),
        None,
        RecordedAgentSourceFormat::AiperfTrajectory,
        None,
    )
    .expect("selection request")
    .acquire()
    .and_then(|selection| {
        parse_imported_agent_sessions(selection.read_set(), AtifAggregatedStepPolicy::Refuse)
    })
    .expect_err("a payload-free trajectory is refused");
    assert!(
        error.to_string().contains("payload store"),
        "the refusal names the missing payload store: {error}"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn import_refuses_non_dense_calls_and_accepts_truncation() {
    let root = tempfile::tempdir().expect("tempdir");
    // Truncated: no stopped record; the two planned calls replay.
    let attempt = root.path().join("trial-0");
    std::fs::create_dir(&attempt).expect("create attempt dir");
    let store = TrajectoryStore::new();
    let sink = store
        .open(&attempt, TrajectoryMode::Full, Default::default(), None)
        .await
        .expect("open trajectory sink");
    for record in echo_records(&sink)
        .into_iter()
        .filter(|record| !matches!(record.event, TrajectoryEvent::Stopped(_)))
        .collect::<Vec<_>>()
    {
        sink.submit(record).await.expect("submit record");
    }
    sink.close().await.expect("close trajectory sink");
    let sessions = acquire(&attempt);
    assert_eq!(sessions[0].calls.len(), 2);

    // Non-dense: call index 1 planned before call 0 settles.
    let attempt2 = root.path().join("attempt-1");
    std::fs::create_dir(&attempt2).expect("create attempt dir");
    let store2 = TrajectoryStore::new();
    let sink2 = store2
        .open(&attempt2, TrajectoryMode::Full, Default::default(), None)
        .await
        .expect("open trajectory sink");
    let base = 1_000_000_000_i64;
    for record in [
        started(0, AgentPath::root(), base, "session-2"),
        planned(1, base + 1_000, 0, &sink2, &[SYSTEM_WIRE]),
        planned(2, base + 2_000, 1, &sink2, &[USER_WIRE]),
    ] {
        sink2.submit(record).await.expect("submit record");
    }
    sink2.close().await.expect("close trajectory sink");
    let error = ImportedAgentSelectionRequest::new(
        attempt2.clone(),
        None,
        RecordedAgentSourceFormat::AiperfTrajectory,
        None,
    )
    .expect("selection request")
    .acquire()
    .and_then(|selection| {
        parse_imported_agent_sessions(selection.read_set(), AtifAggregatedStepPolicy::Refuse)
    })
    .expect_err("a call planned before its predecessor settled is refused");
    assert!(
        error.to_string().contains("predecessor"),
        "the refusal names the unsettled predecessor: {error}"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn import_refuses_a_sequence_gap() {
    let root = tempfile::tempdir().expect("tempdir");
    let attempt = root.path().join("trial-0");
    std::fs::create_dir(&attempt).expect("create attempt dir");
    let store = TrajectoryStore::new();
    let sink = store
        .open(&attempt, TrajectoryMode::Full, Default::default(), None)
        .await
        .expect("open trajectory sink");
    for record in echo_records(&sink) {
        sink.submit(record).await.expect("submit record");
    }
    sink.close().await.expect("close trajectory sink");
    // The writer never emits a gapped log (its append guard refuses one),
    // so a gap arrives only from a hand-edited or foreign file.
    let log_path = attempt.join("trajectory.jsonl");
    let log = std::fs::read_to_string(&log_path).expect("read trajectory log");
    let gapped = log.replacen("\"seq\":1,", "\"seq\":7,", 1);
    assert_ne!(log, gapped, "the edit introduces a sequence gap");
    std::fs::write(&log_path, gapped).expect("rewrite trajectory log");
    let error = ImportedAgentSelectionRequest::new(
        attempt.clone(),
        None,
        RecordedAgentSourceFormat::AiperfTrajectory,
        None,
    )
    .expect("selection request")
    .acquire()
    .and_then(|selection| {
        parse_imported_agent_sessions(selection.read_set(), AtifAggregatedStepPolicy::Refuse)
    })
    .expect_err("a gapped attempt sequence is refused");
    assert!(
        error.to_string().contains("not dense"),
        "the refusal names the sequence gap: {error}"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn import_refuses_a_timestamp_regression() {
    let root = tempfile::tempdir().expect("tempdir");
    let attempt = root.path().join("trial-0");
    std::fs::create_dir(&attempt).expect("create attempt dir");
    let store = TrajectoryStore::new();
    let sink = store
        .open(&attempt, TrajectoryMode::Full, Default::default(), None)
        .await
        .expect("open trajectory sink");
    for record in echo_records(&sink) {
        sink.submit(record).await.expect("submit record");
    }
    sink.close().await.expect("close trajectory sink");
    // The writer stamps monotonic timestamps, so a regression arrives only
    // from a hand-edited or foreign log: move the second call's plan
    // (seq 5, line 6) before the first call's settlement.
    let log_path = attempt.join("trajectory.jsonl");
    let log = std::fs::read_to_string(&log_path).expect("read trajectory log");
    let regressed = log.replacen("\"at_ns\":4000000000", "\"at_ns\":1500000000", 1);
    assert_ne!(log, regressed, "the edit moves the plan timestamp back");
    std::fs::write(&log_path, regressed).expect("rewrite trajectory log");
    let error = ImportedAgentSelectionRequest::new(
        attempt.clone(),
        None,
        RecordedAgentSourceFormat::AiperfTrajectory,
        None,
    )
    .expect("selection request")
    .acquire()
    .and_then(|selection| {
        parse_imported_agent_sessions(selection.read_set(), AtifAggregatedStepPolicy::Refuse)
    })
    .expect_err("a backwards plan timestamp is refused");
    let message = error.to_string();
    assert!(
        message.contains("non-monotonic trajectory timestamps"),
        "the refusal names the monotonicity break: {message}"
    );
    assert!(
        message.contains("line 6"),
        "the refusal carries the record's line: {message}"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn import_refuses_a_tampered_payload_blob() {
    let root = tempfile::tempdir().expect("tempdir");
    let attempt = root.path().join("trial-0");
    std::fs::create_dir(&attempt).expect("create attempt dir");
    let store = TrajectoryStore::new();
    let sink = store
        .open(&attempt, TrajectoryMode::Full, Default::default(), None)
        .await
        .expect("open trajectory sink");
    for record in echo_records(&sink) {
        sink.submit(record).await.expect("submit record");
    }
    sink.close().await.expect("close trajectory sink");
    let blobs_dir = attempt.join("blobs");
    let blob_path = std::fs::read_dir(&blobs_dir)
        .expect("read blobs dir")
        .next()
        .expect("a payload blob exists")
        .expect("blob entry")
        .path();
    let mut bytes = std::fs::read(&blob_path).expect("read blob");
    bytes[0] ^= 0xFF;
    std::fs::write(&blob_path, bytes).expect("tamper blob");
    let error = ImportedAgentSelectionRequest::new(
        attempt.clone(),
        None,
        RecordedAgentSourceFormat::AiperfTrajectory,
        None,
    )
    .expect("selection request")
    .acquire()
    .and_then(|selection| {
        parse_imported_agent_sessions(selection.read_set(), AtifAggregatedStepPolicy::Refuse)
    })
    .expect_err("a tampered payload refuses the import");
    let message = error.to_string();
    assert!(
        message.contains("integrity verification"),
        "the refusal names the integrity failure: {message}"
    );
    assert!(
        message.contains("blob_seq"),
        "the refusal names the payload sequence number: {message}"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn import_refuses_a_missing_payload_blob() {
    let root = tempfile::tempdir().expect("tempdir");
    let attempt = root.path().join("trial-0");
    std::fs::create_dir(&attempt).expect("create attempt dir");
    let store = TrajectoryStore::new();
    let sink = store
        .open(&attempt, TrajectoryMode::Full, Default::default(), None)
        .await
        .expect("open trajectory sink");
    for record in echo_records(&sink) {
        sink.submit(record).await.expect("submit record");
    }
    sink.close().await.expect("close trajectory sink");
    let blobs_dir = attempt.join("blobs");
    let blob_path = std::fs::read_dir(&blobs_dir)
        .expect("read blobs dir")
        .next()
        .expect("a payload blob exists")
        .expect("blob entry")
        .path();
    std::fs::remove_file(&blob_path).expect("remove blob");
    let error = ImportedAgentSelectionRequest::new(
        attempt.clone(),
        None,
        RecordedAgentSourceFormat::AiperfTrajectory,
        None,
    )
    .expect("selection request")
    .acquire()
    .and_then(|selection| {
        parse_imported_agent_sessions(selection.read_set(), AtifAggregatedStepPolicy::Refuse)
    })
    .expect_err("a missing payload refuses the import");
    let message = error.to_string();
    assert!(
        message.contains("integrity verification") && message.contains("blob_seq"),
        "the refusal locates the missing payload: {message}"
    );
}

/// The rejected assembly the format-error retention fixtures retain: the
/// assembled message wire and one declared call's argument payload.
const REJECTED_WIRE: &[u8] = br#"{"role":"assistant","content":"no call"}"#;
const REJECTED_ARGS_WIRE: &[u8] = br#"{"q":1}"#;

/// Write the standard format-error retention trial: the first call
/// settles as a format error retaining its assembled message and declared
/// tool-call argument payloads (the record lands on line 3), then a clean
/// retry completes.
async fn write_format_error_retention_attempt(attempt: &Path) {
    std::fs::create_dir(attempt).expect("create attempt dir");
    let store = TrajectoryStore::new();
    let sink = store
        .open(attempt, TrajectoryMode::Full, Default::default(), None)
        .await
        .expect("open trajectory sink");
    let base = 1_000_000_000_i64;
    let records = vec![
        started(0, AgentPath::root(), base, "session-1"),
        planned(1, base + 1_000, 0, &sink, &[SYSTEM_WIRE, USER_WIRE]),
        TrajectoryRecord {
            persistence: None,
            seq: 2,
            path: AgentPath::root(),
            at_ns: base + 2_000_000_000,
            event: TrajectoryEvent::FormatError(FormatErrorEvent {
                call: ModelCallIndex::new(0),
                kind: FormatErrorKind::NoToolCall,
                usage: Usage::default(),
                message: Some(sink.blob(Bytes::from_static(REJECTED_WIRE)).expect("blob")),
                tool_calls: vec![ToolCallHeader {
                    call_id: ToolCallId::new("bad.0").expect("valid call id"),
                    name: "mystery".to_owned(),
                    args: sink
                        .blob(Bytes::from_static(REJECTED_ARGS_WIRE))
                        .expect("blob"),
                }],
                finish: Some(FinishReason::ToolCalls),
                record_uuid: Some(Uuid::new_v4()),
            }),
        },
        planned(3, base + 3_000_000_000, 1, &sink, &[SYSTEM_WIRE, USER_WIRE]),
        completed(4, base + 4_000_000_000, 1, &sink, FINAL_WIRE, vec![], 5),
        stopped(5, base + 4_000_000_100),
    ];
    for record in records {
        sink.submit(record).await.expect("submit record");
    }
    sink.close().await.expect("close trajectory sink");
}

/// The path of the blob file holding `content` in the trial's store.
fn blob_path_with(attempt: &Path, content: &[u8]) -> std::path::PathBuf {
    for entry in std::fs::read_dir(attempt.join("blobs")).expect("read blobs dir") {
        let path = entry.expect("blob entry").path();
        if std::fs::read(&path).expect("read blob") == content {
            return path;
        }
    }
    panic!("no blob file holds the expected content");
}

#[tokio::test(flavor = "current_thread")]
async fn import_resolves_or_refuses_first_plan_policy_sidecars() {
    const POLICY_WIRE: &[u8] = br#"{"schema":"drax.conversation-elision/1"}"#;
    for behavior in ["valid", "missing", "corrupt", "elided"] {
        let root = tempfile::tempdir().expect("tempdir");
        let attempt = root.path().join("trial-0");
        std::fs::create_dir(&attempt).expect("create attempt dir");
        let store = TrajectoryStore::new();
        let sink = store
            .open(&attempt, TrajectoryMode::Full, Default::default(), None)
            .await
            .expect("open trajectory sink");
        let base = 1_000_000_000_i64;
        let mut plan = planned(1, base + 1_000, 0, &sink, &[SYSTEM_WIRE, USER_WIRE]);
        let TrajectoryEvent::ModelCallPlanned(event) = &mut plan.event else {
            panic!("planned record");
        };
        event.policy_records = vec![sink.blob(Bytes::from_static(POLICY_WIRE)).expect("blob")];
        for record in [
            started(0, AgentPath::root(), base, "session-1"),
            plan,
            completed(2, base + 2_000, 0, &sink, FINAL_WIRE, vec![], 5),
            stopped(3, base + 3_000),
        ] {
            sink.submit(record).await.expect("submit record");
        }
        sink.close().await.expect("close trajectory sink");

        if behavior == "valid" {
            let sessions = acquire(&attempt);
            assert_eq!(sessions.len(), 1);
            assert_eq!(sessions[0].request_messages(0).unwrap().len(), 2);
            continue;
        }
        match behavior {
            "missing" => {
                std::fs::remove_file(blob_path_with(&attempt, POLICY_WIRE))
                    .expect("remove policy sidecar");
            }
            "corrupt" => {
                let path = blob_path_with(&attempt, POLICY_WIRE);
                let mut bytes = std::fs::read(&path).expect("read policy sidecar");
                bytes[0] ^= 0xFF;
                std::fs::write(path, bytes).expect("corrupt policy sidecar");
            }
            "elided" => {
                let log_path = attempt.join("trajectory.jsonl");
                let log = std::fs::read_to_string(&log_path).expect("read log");
                let mut lines: Vec<String> = log.lines().map(str::to_owned).collect();
                let mut planned: Value =
                    serde_json::from_str(&lines[1]).expect("parse planned record");
                planned["event"]["model_call_planned"]["policy_records"] =
                    serde_json::json!([{"elided": {"len": POLICY_WIRE.len()}}]);
                lines[1] = serde_json::to_string(&planned).expect("serialize");
                std::fs::write(&log_path, lines.join("\n") + "\n").expect("rewrite log");
            }
            _ => unreachable!(),
        }
        let error = ImportedAgentSelectionRequest::new(
            attempt.clone(),
            None,
            RecordedAgentSourceFormat::AiperfTrajectory,
            None,
        )
        .expect("selection request")
        .acquire()
        .and_then(|selection| {
            parse_imported_agent_sessions(selection.read_set(), AtifAggregatedStepPolicy::Refuse)
        })
        .expect_err("an unresolvable policy sidecar refuses import");
        let message = error.to_string();
        if behavior == "elided" {
            assert!(message.contains("elided"), "{message}");
        } else {
            assert!(
                message.contains("integrity verification") && message.contains("blob_seq"),
                "{behavior}: {message}"
            );
        }
    }
}

/// A format_error record's retained rejected assembly: same payload
/// discipline as every other record — present and intact, the import
/// succeeds; a missing blob refuses the whole import, naming the record's
/// line and the payload's blob_seq.
#[tokio::test(flavor = "current_thread")]
async fn import_resolves_then_refuses_a_missing_format_error_payload() {
    let root = tempfile::tempdir().expect("tempdir");
    let attempt = root.path().join("trial-0");
    write_format_error_retention_attempt(&attempt).await;
    // Every payload present: the format-error arm resolves them without a
    // false positive.
    let sessions = acquire(&attempt);
    assert_eq!(sessions.len(), 1);
    assert_eq!(sessions[0].calls.len(), 2);
    // Remove the retained assembly's blob file: the import must refuse,
    // naming the record's line (3) and the payload's blob_seq.
    std::fs::remove_file(blob_path_with(&attempt, REJECTED_WIRE))
        .expect("remove the retained assembly blob");
    let error = ImportedAgentSelectionRequest::new(
        attempt.clone(),
        None,
        RecordedAgentSourceFormat::AiperfTrajectory,
        None,
    )
    .expect("selection request")
    .acquire()
    .and_then(|selection| {
        parse_imported_agent_sessions(selection.read_set(), AtifAggregatedStepPolicy::Refuse)
    })
    .expect_err("a missing retained assembly refuses the import");
    let message = error.to_string();
    assert!(
        message.contains("integrity verification") && message.contains("blob_seq"),
        "the refusal locates the missing retained assembly: {message}"
    );
    assert!(
        message.contains("line 3"),
        "the refusal names the format_error record's line: {message}"
    );
}

/// The same discipline binds the retained tool-call argument payloads:
/// deleting only the declared call's args blob refuses the whole import,
/// naming the record's line and the payload's blob_seq.
#[tokio::test(flavor = "current_thread")]
async fn import_refuses_a_missing_format_error_tool_args_payload() {
    let root = tempfile::tempdir().expect("tempdir");
    let attempt = root.path().join("trial-0");
    write_format_error_retention_attempt(&attempt).await;
    let sessions = acquire(&attempt);
    assert_eq!(sessions.len(), 1);
    assert_eq!(sessions[0].calls.len(), 2);
    std::fs::remove_file(blob_path_with(&attempt, REJECTED_ARGS_WIRE))
        .expect("remove the retained args blob");
    let error = ImportedAgentSelectionRequest::new(
        attempt.clone(),
        None,
        RecordedAgentSourceFormat::AiperfTrajectory,
        None,
    )
    .expect("selection request")
    .acquire()
    .and_then(|selection| {
        parse_imported_agent_sessions(selection.read_set(), AtifAggregatedStepPolicy::Refuse)
    })
    .expect_err("a missing retained args payload refuses the import");
    let message = error.to_string();
    assert!(
        message.contains("integrity verification") && message.contains("blob_seq"),
        "the refusal locates the missing retained args payload: {message}"
    );
    assert!(
        message.contains("line 3"),
        "the refusal names the format_error record's line: {message}"
    );
}

/// A tampered args payload (same length, digest mismatch) refuses the
/// import the same way.
#[tokio::test(flavor = "current_thread")]
async fn import_refuses_a_tampered_format_error_tool_args_payload() {
    let root = tempfile::tempdir().expect("tempdir");
    let attempt = root.path().join("trial-0");
    write_format_error_retention_attempt(&attempt).await;
    let sessions = acquire(&attempt);
    assert_eq!(sessions.len(), 1);
    assert_eq!(sessions[0].calls.len(), 2);
    let path = blob_path_with(&attempt, REJECTED_ARGS_WIRE);
    let mut bytes = std::fs::read(&path).expect("read the retained args blob");
    bytes[3] ^= 0x01;
    std::fs::write(&path, bytes).expect("tamper the retained args blob");
    let error = ImportedAgentSelectionRequest::new(
        attempt.clone(),
        None,
        RecordedAgentSourceFormat::AiperfTrajectory,
        None,
    )
    .expect("selection request")
    .acquire()
    .and_then(|selection| {
        parse_imported_agent_sessions(selection.read_set(), AtifAggregatedStepPolicy::Refuse)
    })
    .expect_err("a tampered retained args payload refuses the import");
    let message = error.to_string();
    assert!(
        message.contains("integrity verification") && message.contains("blob_seq"),
        "the refusal names the integrity failure: {message}"
    );
    assert!(
        message.contains("line 3"),
        "the refusal names the format_error record's line: {message}"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn import_refuses_a_waited_record_before_started() {
    let root = tempfile::tempdir().expect("tempdir");
    let attempt = root.path().join("trial-0");
    std::fs::create_dir(&attempt).expect("create attempt dir");
    let store = TrajectoryStore::new();
    let sink = store
        .open(&attempt, TrajectoryMode::Full, Default::default(), None)
        .await
        .expect("open trajectory sink");
    let base = 1_000_000_000_i64;
    sink.submit(TrajectoryRecord {
        persistence: None,
        seq: 0,
        path: AgentPath::root(),
        at_ns: base,
        event: TrajectoryEvent::Waited(WaitedEvent {
            kind: WaitKind::Queue,
            ns: 1_000,
        }),
    })
    .await
    .expect("submit record");
    for record in echo_records(&sink) {
        sink.submit(record).await.expect("submit record");
    }
    sink.close().await.expect("close trajectory sink");
    let error = ImportedAgentSelectionRequest::new(
        attempt.clone(),
        None,
        RecordedAgentSourceFormat::AiperfTrajectory,
        None,
    )
    .expect("selection request")
    .acquire()
    .and_then(|selection| {
        parse_imported_agent_sessions(selection.read_set(), AtifAggregatedStepPolicy::Refuse)
    })
    .expect_err("a waited record ahead of the session's started is refused");
    assert!(
        error
            .to_string()
            .contains("first record is not its started"),
        "the refusal names the missing started record: {error}"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn import_refuses_a_child_event_for_a_missing_session() {
    let root = tempfile::tempdir().expect("tempdir");
    let attempt = root.path().join("trial-0");
    std::fs::create_dir(&attempt).expect("create attempt dir");
    let store = TrajectoryStore::new();
    let sink = store
        .open(&attempt, TrajectoryMode::Full, Default::default(), None)
        .await
        .expect("open trajectory sink");
    let base = 1_000_000_000_i64;
    let orphan_child = AgentPath::root().child(9);
    sink.submit(started(0, AgentPath::root(), base, "session-1"))
        .await
        .expect("submit record");
    sink.submit(TrajectoryRecord {
        persistence: None,
        seq: 0,
        path: AgentPath::root(),
        at_ns: base + 500,
        event: TrajectoryEvent::ChildStarted(Box::new(ChildStartedEvent {
            child: orphan_child,
            program: digest(),
            limits: limits(),
        })),
    })
    .await
    .expect("submit record");
    for record in [
        planned(2, base + 1_000, 0, &sink, &[SYSTEM_WIRE, USER_WIRE]),
        completed(3, base + 2_000, 0, &sink, FINAL_WIRE, vec![], 5),
        stopped(4, base + 2_100),
    ] {
        sink.submit(record).await.expect("submit record");
    }
    sink.close().await.expect("close trajectory sink");
    let error = ImportedAgentSelectionRequest::new(
        attempt.clone(),
        None,
        RecordedAgentSourceFormat::AiperfTrajectory,
        None,
    )
    .expect("selection request")
    .acquire()
    .and_then(|selection| {
        parse_imported_agent_sessions(selection.read_set(), AtifAggregatedStepPolicy::Refuse)
    })
    .expect_err("a child event naming an unstarted path is refused");
    assert!(
        error.to_string().contains("missing from the trajectory"),
        "the refusal names the missing child session: {error}"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn import_refuses_a_tool_plan_that_disagrees_with_its_declaration() {
    let root = tempfile::tempdir().expect("tempdir");
    let attempt = root.path().join("trial-0");
    std::fs::create_dir(&attempt).expect("create attempt dir");
    let store = TrajectoryStore::new();
    let sink = store
        .open(&attempt, TrajectoryMode::Full, Default::default(), None)
        .await
        .expect("open trajectory sink");
    let base = 1_000_000_000_i64;
    let tool_call_id = ToolCallId::new("c0.0").expect("valid call id");
    for record in [
        started(0, AgentPath::root(), base, "session-1"),
        planned(1, base + 1_000, 0, &sink, &[SYSTEM_WIRE, USER_WIRE]),
        completed(
            2,
            base + 2_000,
            0,
            &sink,
            ASSISTANT_WIRE,
            vec![ToolCallHeader {
                call_id: tool_call_id.clone(),
                name: "echo".to_owned(),
                args: sink
                    .blob(Bytes::from_static(br#"{"text":"hi"}"#))
                    .expect("blob"),
            }],
            11,
        ),
        // The plan's argument bytes disagree with the declaration's.
        TrajectoryRecord {
            persistence: None,
            seq: 3,
            path: AgentPath::root(),
            at_ns: base + 2_100,
            event: TrajectoryEvent::ToolCallPlanned(ToolCallPlannedEvent {
                call_id: tool_call_id,
                tool: "echo".to_owned(),
                args: sink
                    .blob(Bytes::from_static(br#"{"text":"changed"}"#))
                    .expect("blob"),
            }),
        },
    ] {
        sink.submit(record).await.expect("submit record");
    }
    sink.close().await.expect("close trajectory sink");
    let error = ImportedAgentSelectionRequest::new(
        attempt.clone(),
        None,
        RecordedAgentSourceFormat::AiperfTrajectory,
        None,
    )
    .expect("selection request")
    .acquire()
    .and_then(|selection| {
        parse_imported_agent_sessions(selection.read_set(), AtifAggregatedStepPolicy::Refuse)
    })
    .expect_err("a plan disagreeing with its declaration is refused");
    assert!(
        error.to_string().contains("disagrees with its declaration"),
        "the refusal names the plan/declaration mismatch: {error}"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn import_refuses_a_child_session_whose_parent_call_is_not_a_parent_tool_call() {
    let root = tempfile::tempdir().expect("tempdir");
    let attempt = root.path().join("trial-0");
    std::fs::create_dir(&attempt).expect("create attempt dir");
    let store = TrajectoryStore::new();
    let sink = store
        .open(&attempt, TrajectoryMode::Full, Default::default(), None)
        .await
        .expect("open trajectory sink");
    let base = 1_000_000_000_i64;
    let child = AgentPath::root().child(0);
    let mut child_started = started(3, child.clone(), base + 3_000, "child-session-0");
    if let TrajectoryEvent::Started(event) = &mut child_started.event {
        // The parent never declares this tool call.
        event.parent_call = Some(ToolCallId::new("c9.9").expect("valid call id"));
    }
    let mut child_planned = planned(4, base + 4_000, 0, &sink, &[USER_WIRE]);
    child_planned.path = child.clone();
    let mut child_completed = completed(5, base + 5_000, 0, &sink, FINAL_WIRE, vec![], 3);
    child_completed.path = child.clone();
    for record in [
        started(0, AgentPath::root(), base, "session-1"),
        planned(1, base + 1_000, 0, &sink, &[SYSTEM_WIRE, USER_WIRE]),
        completed(2, base + 2_000, 0, &sink, FINAL_WIRE, vec![], 11),
        child_started,
        child_planned,
        child_completed,
    ] {
        sink.submit(record).await.expect("submit record");
    }
    sink.close().await.expect("close trajectory sink");
    let error = ImportedAgentSelectionRequest::new(
        attempt.clone(),
        None,
        RecordedAgentSourceFormat::AiperfTrajectory,
        None,
    )
    .expect("selection request")
    .acquire()
    .and_then(|selection| {
        parse_imported_agent_sessions(selection.read_set(), AtifAggregatedStepPolicy::Refuse)
    })
    .expect_err("a parent call the parent never declared is refused");
    assert!(
        error.to_string().contains("not a parent tool call"),
        "the refusal names the undeclared parent call: {error}"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn child_paths_link_as_subagent_sessions() {
    let root = tempfile::tempdir().expect("tempdir");
    let attempt = root.path().join("trial-0");
    std::fs::create_dir(&attempt).expect("create attempt dir");
    let store = TrajectoryStore::new();
    let sink = store
        .open(&attempt, TrajectoryMode::Full, Default::default(), None)
        .await
        .expect("open trajectory sink");
    let base = 1_000_000_000_i64;
    let child = AgentPath::root().child(0);
    let tool_call_id = ToolCallId::new("c0.0").expect("valid call id");
    let mut child_started = started(3, child.clone(), base + 3_000, "child-session-0");
    if let TrajectoryEvent::Started(event) = &mut child_started.event {
        event.parent_call = Some(tool_call_id.clone());
    }
    let mut child_planned = planned(4, base + 4_000, 0, &sink, &[USER_WIRE]);
    child_planned.path = child.clone();
    let mut child_completed = completed(5, base + 5_000, 0, &sink, FINAL_WIRE, vec![], 3);
    child_completed.path = child.clone();
    let mut child_stopped = stopped(6, base + 6_000);
    child_stopped.path = child.clone();
    let records = vec![
        started(0, AgentPath::root(), base, "session-1"),
        planned(1, base + 1_000, 0, &sink, &[SYSTEM_WIRE, USER_WIRE]),
        completed(
            2,
            base + 2_000,
            0,
            &sink,
            ASSISTANT_WIRE,
            vec![ToolCallHeader {
                call_id: tool_call_id,
                name: "delegate".to_owned(),
                args: sink
                    .blob(Bytes::from_static(br#"{"instruction":"go"}"#))
                    .expect("blob"),
            }],
            9,
        ),
        child_started,
        child_planned,
        child_completed,
        child_stopped,
        stopped(7, base + 7_000),
    ];
    for record in records {
        sink.submit(record).await.expect("submit record");
    }
    sink.close().await.expect("close trajectory sink");

    let sessions = acquire(&attempt);
    assert_eq!(sessions.len(), 2, "root plus child sessions");
    let child_session = sessions
        .iter()
        .find(|session| session.parent.is_some())
        .expect("a linked child session");
    let parent = child_session.parent.as_ref().expect("parent linkage");
    assert_eq!(parent.session_id, "session-1");
    assert_eq!(parent.tool_use_id, "c0.0");
    assert_eq!(child_session.session_id, "child-session-0");
    assert_eq!(child_session.calls.len(), 1);
}

#[test]
fn discovery_walks_a_tree_of_trial_directories() {
    let root = tempfile::tempdir().expect("tempdir");
    for name in ["a/trial-0", "b/rep-0/trial-1"] {
        let dir = root.path().join(name);
        std::fs::create_dir_all(&dir).expect("create attempt dir");
        let record = started(0, AgentPath::root(), 1, &format!("session-{name}"));
        let mut line = serde_json::to_vec(&record).expect("serialize record");
        line.push(b'\n');
        std::fs::write(dir.join("trajectory.jsonl"), line).expect("write log");
    }
    // Unrelated JSONL is not a trial.
    let other = root.path().join("notes");
    std::fs::create_dir(&other).expect("create other dir");
    std::fs::write(other.join("notes.jsonl"), b"{}\n").expect("write notes");

    let read_set = discover_imported_agent_read_set(
        root.path(),
        None,
        RecordedAgentSourceFormat::AiperfTrajectory,
        None,
    )
    .expect("discover the tree");
    assert_eq!(read_set.source, ImportedAgentSource::AiperfTrajectory);
    let logs = read_set
        .files
        .iter()
        .filter(|file| file.family == ImportedSessionFamily::Session)
        .count();
    assert_eq!(logs, 2, "both attempt logs selected: {read_set:?}");
}

#[test]
fn auto_detection_hint_names_the_trajectory_source_on_both_paths() {
    let root = tempfile::tempdir().expect("tempdir");
    let file = root.path().join("trajectory.jsonl");
    let record = started(0, AgentPath::root(), 1, "session-1");
    let mut line = serde_json::to_vec(&record).expect("serialize record");
    line.push(b'\n');
    std::fs::write(&file, line).expect("write log");

    let error = detect_imported_agent_source(&file)
        .expect_err("a trajectory is never auto-detected as another source");
    assert!(
        error
            .to_string()
            .contains("source_format: aiperf_trajectory"),
        "the detect refusal names the explicit route: {error}"
    );
    let error = ImportedAgentSelectionRequest::new(
        file.clone(),
        None,
        RecordedAgentSourceFormat::Auto,
        None,
    )
    .expect("selection request")
    .acquire()
    .err()
    .expect("the acquire path refuses with the same hint");
    assert!(
        error
            .to_string()
            .contains("source_format: aiperf_trajectory"),
        "the acquire refusal names the explicit route: {error}"
    );
}

#[test]
fn discovery_refuses_beyond_the_trial_count_cap() {
    let root = tempfile::tempdir().expect("tempdir");
    let record = started(0, AgentPath::root(), 1, "session-capped");
    let mut line = serde_json::to_vec(&record).expect("serialize record");
    line.push(b'\n');
    for index in 0..=4096 {
        let dir = root.path().join(format!("trial-{index:04}"));
        std::fs::create_dir(&dir).expect("create attempt dir");
        std::fs::write(dir.join("trajectory.jsonl"), &line).expect("write log");
    }
    let error = discover_imported_agent_read_set(
        root.path(),
        None,
        RecordedAgentSourceFormat::AiperfTrajectory,
        None,
    )
    .expect_err("the 4097th attempt refuses the selection");
    assert!(
        error.to_string().contains("attempt count budget"),
        "the refusal names the attempt budget: {error}"
    );
}

#[test]
fn discovery_stops_descending_below_the_walk_depth() {
    let root = tempfile::tempdir().expect("tempdir");
    let record = started(0, AgentPath::root(), 1, "session-deep");
    let mut line = serde_json::to_vec(&record).expect("serialize record");
    line.push(b'\n');
    // The boundary, pinned exactly: a trial directory at the depth
    // limit is selected; a directory at the limit is not descended into,
    // so a trial one level deeper is not (the ATIF walk's
    // silent-stop convention).
    let edge = root.path().join("d1/d2/d3/d4/d5/d6/d7/trial-edge");
    std::fs::create_dir_all(&edge).expect("create edge attempt");
    std::fs::write(edge.join("trajectory.jsonl"), &line).expect("write edge log");
    let deep = root.path().join("d1/d2/d3/d4/d5/d6/d7/d8/trial-deep");
    std::fs::create_dir_all(&deep).expect("create deep attempt");
    std::fs::write(deep.join("trajectory.jsonl"), &line).expect("write deep log");
    let shallow = root.path().join("attempt-shallow");
    std::fs::create_dir(&shallow).expect("create shallow attempt");
    std::fs::write(shallow.join("trajectory.jsonl"), &line).expect("write shallow log");

    let read_set = discover_imported_agent_read_set(
        root.path(),
        None,
        RecordedAgentSourceFormat::AiperfTrajectory,
        None,
    )
    .expect("discover the tree");
    let logs: Vec<_> = read_set
        .files
        .iter()
        .filter(|file| file.family == ImportedSessionFamily::Session)
        .collect();
    assert_eq!(
        logs.len(),
        2,
        "the shallow and depth-limit trials are selected: {read_set:?}"
    );
    assert!(
        logs.iter()
            .all(|file| !file.path.to_string_lossy().contains("attempt-deep")),
        "the attempt below the depth limit is not selected: {read_set:?}"
    );
}

#[test]
fn discovery_refuses_beyond_the_payload_member_cap() {
    let root = tempfile::tempdir().expect("tempdir");
    let attempt = root.path().join("trial-0");
    let blobs = attempt.join("blobs");
    std::fs::create_dir_all(&blobs).expect("create blob store");
    let record = started(0, AgentPath::root(), 1, "session-wide");
    let mut line = serde_json::to_vec(&record).expect("serialize record");
    line.push(b'\n');
    std::fs::write(attempt.join("trajectory.jsonl"), &line).expect("write log");
    std::fs::write(attempt.join("blobs.idx"), b"idx\n").expect("write index");
    for index in 0..=65_536 {
        std::fs::File::create(blobs.join(format!("blob-{index:05}"))).expect("create blob");
    }
    let error = ImportedAgentSelectionRequest::new(
        attempt.clone(),
        None,
        RecordedAgentSourceFormat::AiperfTrajectory,
        None,
    )
    .expect("selection request")
    .acquire()
    .err()
    .expect("the 65,537th blob refuses the selection");
    assert!(
        error.to_string().contains("payload file count budget"),
        "the refusal names the payload budget: {error}"
    );
}

#[test]
fn discovery_refuses_an_overbound_log_or_payload_at_copy() {
    // Sparse files: set_len extends with zeros, and the metadata
    // pre-check refuses before any bytes are copied.
    let root = tempfile::tempdir().expect("tempdir");
    let record = started(0, AgentPath::root(), 1, "session-big");
    let mut line = serde_json::to_vec(&record).expect("serialize record");
    line.push(b'\n');

    let attempt = root.path().join("attempt-big-log");
    std::fs::create_dir(&attempt).expect("create attempt dir");
    let log = attempt.join("trajectory.jsonl");
    std::fs::write(&log, &line).expect("write log");
    std::fs::OpenOptions::new()
        .write(true)
        .open(&log)
        .expect("open log")
        .set_len(1024 * 1024 * 1024 + 2)
        .expect("extend log sparsely");
    let error = ImportedAgentSelectionRequest::new(
        attempt.clone(),
        None,
        RecordedAgentSourceFormat::AiperfTrajectory,
        None,
    )
    .expect("selection request")
    .acquire()
    .err()
    .expect("an over-bound log refuses at the copy cap");
    assert!(
        error.to_string().contains("byte budget"),
        "the refusal names the byte budget: {error}"
    );

    let attempt = root.path().join("attempt-big-blob");
    let blobs = attempt.join("blobs");
    std::fs::create_dir_all(&blobs).expect("create blob store");
    std::fs::write(attempt.join("trajectory.jsonl"), &line).expect("write log");
    std::fs::write(attempt.join("blobs.idx"), b"idx\n").expect("write index");
    std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(blobs.join("wide"))
        .expect("create blob")
        .set_len(256 * 1024 * 1024 + 2)
        .expect("extend blob sparsely");
    let error = ImportedAgentSelectionRequest::new(
        attempt.clone(),
        None,
        RecordedAgentSourceFormat::AiperfTrajectory,
        None,
    )
    .expect("selection request")
    .acquire()
    .err()
    .expect("an over-bound payload member refuses at the copy cap");
    assert!(
        error.to_string().contains("byte budget"),
        "the refusal names the byte budget: {error}"
    );
}

#[test]
fn discovery_does_not_descend_into_an_attempt_directory() {
    let root = tempfile::tempdir().expect("tempdir");
    let attempt = root.path().join("trial-0");
    let nested = attempt.join("artifacts").join("nested");
    std::fs::create_dir_all(&nested).expect("create nested dir");
    let record = started(0, AgentPath::root(), 1, "session-outer");
    let mut line = serde_json::to_vec(&record).expect("serialize record");
    line.push(b'\n');
    std::fs::write(attempt.join("trajectory.jsonl"), &line).expect("write outer log");
    std::fs::write(nested.join("trajectory.jsonl"), &line).expect("write nested log");

    let read_set = discover_imported_agent_read_set(
        root.path(),
        None,
        RecordedAgentSourceFormat::AiperfTrajectory,
        None,
    )
    .expect("discover the tree");
    let logs = read_set
        .files
        .iter()
        .filter(|file| file.family == ImportedSessionFamily::Session)
        .count();
    assert_eq!(
        logs, 1,
        "an attempt's subtree is payload, not a nested attempt: {read_set:?}"
    );
}

#[test]
fn discovery_refuses_a_foreign_jsonl_for_the_trajectory_source() {
    let root = tempfile::tempdir().expect("tempdir");
    let codex_like = root.path().join("session.jsonl");
    std::fs::write(
        &codex_like,
        b"{\"type\":\"session_meta\",\"payload\":{\"id\":\"x\"}}\n",
    )
    .expect("write foreign source");
    let error = discover_imported_agent_read_set(
        &codex_like,
        None,
        RecordedAgentSourceFormat::AiperfTrajectory,
        None,
    )
    .expect_err("a Codex-shaped source is not a trajectory");
    assert!(
        error
            .to_string()
            .contains("source marker does not match selected source"),
        "the refusal names the format mismatch: {error}"
    );
}

/// Build one bash-shaped two-call trial with one shell command.
async fn write_bash_attempt(
    root: &Path,
    termination: ToolTermination,
    second_call: bool,
) -> PathBuf {
    let attempt = root.join("trial-0");
    std::fs::create_dir(&attempt).expect("create attempt dir");
    let store = TrajectoryStore::new();
    let sink = store
        .open(&attempt, TrajectoryMode::Full, Default::default(), None)
        .await
        .expect("open trajectory sink");
    let base = 1_000_000_000_i64;
    let call_id = ToolCallId::new("c0.0").expect("valid call id");
    let bash_args = sink
        .blob(Bytes::from_static(br#"{"command":"true"}"#))
        .expect("blob");
    let mut records = vec![
        started(0, AgentPath::root(), base, "session-1"),
        planned(1, base + 1_000, 0, &sink, &[SYSTEM_WIRE, USER_WIRE]),
        completed(
            2,
            base + 2_000_000_000,
            0,
            &sink,
            ASSISTANT_WIRE,
            vec![ToolCallHeader {
                call_id: call_id.clone(),
                name: "bash".to_owned(),
                args: bash_args.clone(),
            }],
            11,
        ),
        TrajectoryRecord {
            persistence: None,
            seq: 3,
            path: AgentPath::root(),
            at_ns: base + 2_000_100_000,
            event: TrajectoryEvent::ToolCallPlanned(ToolCallPlannedEvent {
                call_id: call_id.clone(),
                tool: "bash".to_owned(),
                args: bash_args,
            }),
        },
        TrajectoryRecord {
            persistence: None,
            seq: 4,
            path: AgentPath::root(),
            at_ns: base + 2_500_000_000,
            event: TrajectoryEvent::ToolCallCompleted(ToolCallCompletedEvent {
                call_id,
                termination,
                output: sink.blob(Bytes::from_static(b"out")).expect("blob"),
                raw_output_bytes: 3,
                duration_ns: 400_000_000,
            }),
        },
    ];
    if second_call {
        records.push(planned(
            5,
            base + 3_000_000_000,
            1,
            &sink,
            &[ASSISTANT_WIRE, TOOL_WIRE],
        ));
        records.push(completed(
            6,
            base + 4_000_000_000,
            1,
            &sink,
            FINAL_WIRE,
            vec![],
            5,
        ));
    }
    records.push(stopped(7, base + 4_000_000_100));
    for record in records {
        sink.submit(record).await.expect("submit record");
    }
    sink.close().await.expect("close trajectory sink");
    attempt
}

#[tokio::test(flavor = "current_thread")]
async fn a_bash_action_imports_with_its_full_lifecycle() {
    let root = tempfile::tempdir().expect("tempdir");
    let attempt = write_bash_attempt(root.path(), ToolTermination::Exited { code: 0 }, true).await;
    let sessions = acquire(&attempt);
    assert_eq!(sessions.len(), 1);
    let session = &sessions[0];
    let call = &session.calls[0];
    assert_eq!(
        (call.started_at_ns, call.settled_at_ns),
        (Some(1_000_001_000), Some(3_000_000_000))
    );
    assert_eq!(call.actions.len(), 1);
    let action = &call.actions[0];
    assert_eq!(action.tool, "bash");
    assert_eq!(action.command.as_deref(), Some("true"));
    assert_eq!(action.planned_at_ns, Some(3_000_100_000));
    assert_eq!(action.completed_at_ns, Some(3_500_000_000));
    assert_eq!(action.duration_ns, Some(400_000_000));
    assert_eq!(
        action.termination,
        Some(ImportedToolTermination::Exited { code: 0 })
    );
    assert_eq!(action.exit_code, Some(0));
    assert_eq!(
        action.output_blake3.as_deref(),
        Some(blake3::hash(b"out").to_hex().as_str())
    );
}

#[tokio::test(flavor = "current_thread")]
async fn tools_on_lowering_executes_the_command_and_retains_the_think_residual() {
    use aiperf_core::model::graph::model::{ExecutableGraphNode, ToolDisposition};
    use aiperf_core::tokenizers::TiktokenTokenizer;

    let root = tempfile::tempdir().expect("tempdir");
    let attempt = write_bash_attempt(root.path(), ToolTermination::Exited { code: 0 }, true).await;
    let sessions = acquire(&attempt);
    let resolver =
        BuiltinReplayRequestProfileResolver::new(true, 32_768, true, false, false, false)
            .expect("resolver");
    let mut store = aiperf_core::segment_store::LayeredSegmentBuilder::new();
    let bundle = lower_imported_agent_sessions(
        &sessions,
        &resolver,
        &TiktokenTokenizer::builtin(),
        &mut store,
    )
    .expect("tools-on lowering");
    let graph = &bundle.programs[0].profiling.graph;
    let tool = graph
        .nodes
        .values()
        .find_map(|node| match node {
            ExecutableGraphNode::Tool(node) => Some(node),
            _ => None,
        })
        .expect("one tool node");
    assert_eq!(tool.commands, ["true"]);
    assert_eq!(tool.tool_call_ids, ["c0.0"]);
    assert_eq!(tool.dispositions.len(), 1);
    assert_eq!(tool.dispositions[0].disposition, ToolDisposition::Execute);
    assert_eq!(tool.dispositions[0].exit_code, Some(0));
    // Gap: call 0 settles at 3.0s, call 1 starts at 4.0s (1s); the
    // recorded tool window [3.0001s, 3.5s] is replaced, so ~0.5001s of
    // think residual is retained.
    let residual = graph
        .edges
        .iter()
        .find(|edge| edge.source == "tool_1" && edge.target == "llm_1")
        .and_then(|edge| edge.delay_after_predecessor_us)
        .expect("think residual edge");
    assert!(
        (residual - 500_100.0).abs() < 1.0,
        "residual think time: {residual}"
    );
    assert!(
        !bundle.programs[0]
            .replay
            .as_ref()
            .unwrap()
            .comparability_annotations
            .contains_key("serialized_async"),
        "a completed command is not narrowed"
    );
}

/// Build one trial with a sequence of single-tool-call model calls,
/// each completed with its own termination and output, then a submitted
/// stop: the shape the live runner records for schema-rejected calls
/// (a synthetic `Exited{2}` refusal observation, and the session
/// continues) interleaved with clean calls.
async fn write_tool_sequence_attempt(
    root: &Path,
    calls: &[(&str, &str, ToolTermination, &[u8])],
) -> PathBuf {
    let attempt = root.join("trial-0");
    std::fs::create_dir(&attempt).expect("create attempt dir");
    let store = TrajectoryStore::new();
    let sink = store
        .open(&attempt, TrajectoryMode::Full, Default::default(), None)
        .await
        .expect("open trajectory sink");
    let base = 1_000_000_000_i64;
    let mut records = vec![started(0, AgentPath::root(), base, "session-1")];
    let mut seq = 1_u64;
    for (index, (tool, args, termination, output)) in calls.iter().enumerate() {
        let call = index as u32;
        let at = base + (index as i64) * 1_000_000_000;
        let call_id = ToolCallId::new(format!("c{index}.0")).expect("valid call id");
        let args = sink
            .blob(Bytes::copy_from_slice(args.as_bytes()))
            .expect("blob");
        records.push(planned(
            seq,
            at + 1_000,
            call,
            &sink,
            &[SYSTEM_WIRE, USER_WIRE],
        ));
        seq += 1;
        records.push(completed(
            seq,
            at + 2_000_000,
            call,
            &sink,
            ASSISTANT_WIRE,
            vec![ToolCallHeader {
                call_id: call_id.clone(),
                name: (*tool).to_owned(),
                args: args.clone(),
            }],
            11,
        ));
        seq += 1;
        records.push(TrajectoryRecord {
            persistence: None,
            seq,
            path: AgentPath::root(),
            at_ns: at + 2_100_000,
            event: TrajectoryEvent::ToolCallPlanned(ToolCallPlannedEvent {
                call_id: call_id.clone(),
                tool: (*tool).to_owned(),
                args,
            }),
        });
        seq += 1;
        records.push(TrajectoryRecord {
            persistence: None,
            seq,
            path: AgentPath::root(),
            at_ns: at + 3_000_000,
            event: TrajectoryEvent::ToolCallCompleted(ToolCallCompletedEvent {
                call_id,
                termination: *termination,
                output: sink.blob(Bytes::copy_from_slice(output)).expect("blob"),
                raw_output_bytes: output.len() as u64,
                duration_ns: 1_000_000,
            }),
        });
        seq += 1;
    }
    records.push(stopped(
        seq,
        base + (calls.len() as i64) * 1_000_000_000 + 100,
    ));
    for record in records {
        sink.submit(record).await.expect("submit record");
    }
    sink.close().await.expect("close trajectory sink");
    attempt
}

fn lowered_tool_nodes(attempt: &Path) -> Vec<aiperf_core::model::graph::model::ToolNode> {
    use aiperf_core::model::graph::model::ExecutableGraphNode;
    use aiperf_core::tokenizers::TiktokenTokenizer;

    let sessions = acquire(attempt);
    let resolver =
        BuiltinReplayRequestProfileResolver::new(true, 32_768, true, false, false, false)
            .expect("resolver");
    let mut store = aiperf_core::segment_store::LayeredSegmentBuilder::new();
    let bundle = lower_imported_agent_sessions(
        &sessions,
        &resolver,
        &TiktokenTokenizer::builtin(),
        &mut store,
    )
    .expect("tools-on lowering");
    bundle.programs[0]
        .profiling
        .graph
        .nodes
        .values()
        .filter_map(|node| match node {
            ExecutableGraphNode::Tool(node) => Some(node.clone()),
            _ => None,
        })
        .collect()
}

#[tokio::test(flavor = "current_thread")]
async fn a_schema_rejected_submit_lowers_as_recorded_denied_and_never_submits() {
    use aiperf_core::model::graph::model::ToolDisposition;

    let root = tempfile::tempdir().expect("tempdir");
    let attempt = write_tool_sequence_attempt(
        root.path(),
        &[
            // The live runner refuses a schema-invalid submit with a
            // synthetic exit-2 refusal observation and continues.
            (
                "submit",
                r#"{"summary":"done"}"#,
                ToolTermination::Exited { code: 2 },
                b"invalid or unknown tool call",
            ),
            // Only the clean exit-0 submit is a submission.
            (
                "submit",
                "{}",
                ToolTermination::Exited { code: 0 },
                b"submitted",
            ),
        ],
    )
    .await;

    let tools = lowered_tool_nodes(&attempt);
    assert_eq!(tools.len(), 2);
    assert_eq!(
        tools[0].dispositions[0].disposition,
        ToolDisposition::RecordedDenied,
        "a rejected submit never executed and never counts as a submission"
    );
    assert_eq!(tools[0].dispositions[0].exit_code, None);
    assert!(tools[0].dispositions[0].output_blake3.is_none());
    assert_eq!(
        tools[1].dispositions[0].disposition,
        ToolDisposition::Submit
    );
}

#[tokio::test(flavor = "current_thread")]
async fn a_confirmation_answered_submit_never_submits_and_the_trace_runs_on() {
    use aiperf_core::model::graph::model::ToolDisposition;

    // The shell presets' double-confirm: the first submit of a streak is
    // answered with the confirmation observation — recorded as
    // `confirmation_answered`, never an exit — and the playback continues;
    // only the later confirmed submit settles. The replay must run both
    // submits' turns and all trailing work, never stopping at the
    // confirmation answer.
    let root = tempfile::tempdir().expect("tempdir");
    let attempt = write_tool_sequence_attempt(
        root.path(),
        &[
            (
                "bash",
                r#"{"command":"ls"}"#,
                ToolTermination::Exited { code: 0 },
                b"out",
            ),
            (
                "submit",
                "{}",
                ToolTermination::ConfirmationAnswered,
                b"Are you sure you want to mark the task as complete? If so, call `submit` again.",
            ),
            (
                "bash",
                r#"{"command":"true"}"#,
                ToolTermination::Exited { code: 0 },
                b"out",
            ),
            (
                "submit",
                "{}",
                ToolTermination::Exited { code: 0 },
                b"submitted",
            ),
        ],
    )
    .await;

    let tools = lowered_tool_nodes(&attempt);
    assert_eq!(
        tools.len(),
        4,
        "both submits' turns and the trailing command all lower"
    );
    assert_eq!(
        tools[0].dispositions[0].disposition,
        ToolDisposition::Execute
    );
    assert_eq!(
        tools[1].dispositions[0].disposition,
        ToolDisposition::RecordedDenied,
        "the confirmation-answered submit never executed and never completes the trace"
    );
    assert_eq!(tools[1].dispositions[0].exit_code, None);
    assert_eq!(
        tools[2].dispositions[0].disposition,
        ToolDisposition::Execute,
        "the turn after the confirmation still replays its command"
    );
    assert_eq!(
        tools[3].dispositions[0].disposition,
        ToolDisposition::Submit,
        "only the settling submit completes the trace"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn a_schema_rejected_bash_lowers_as_recorded_denied_but_a_real_exit_2_executes() {
    use aiperf_core::model::graph::model::ToolDisposition;

    let root = tempfile::tempdir().expect("tempdir");
    let attempt = write_tool_sequence_attempt(
        root.path(),
        &[
            // Schema-invalid arguments (the bash schema allows only
            // `command`): the runner refused before any dispatch.
            (
                "bash",
                r#"{"command":"make","timeout":30}"#,
                ToolTermination::Exited { code: 2 },
                b"invalid or unknown tool call",
            ),
            // A real command that exits 2 with its own output is a
            // genuine execution, not a refusal.
            (
                "bash",
                r#"{"command":"grep -q needle haystack; exit 2"}"#,
                ToolTermination::Exited { code: 2 },
                b"grep: no match",
            ),
        ],
    )
    .await;

    let tools = lowered_tool_nodes(&attempt);
    assert_eq!(tools.len(), 2);
    assert_eq!(
        tools[0].dispositions[0].disposition,
        ToolDisposition::RecordedDenied,
        "a schema-rejected bash call never executes"
    );
    assert_eq!(tools[0].dispositions[0].exit_code, None);
    assert_eq!(
        tools[1].dispositions[0].disposition,
        ToolDisposition::Execute,
        "a real exit-2 command with its own output still executes"
    );
    assert_eq!(tools[1].dispositions[0].exit_code, Some(2));
    assert_eq!(
        tools[1].dispositions[0].output_blake3.as_deref(),
        Some(blake3::hash(b"grep: no match").to_hex().as_str())
    );
}

#[tokio::test(flavor = "current_thread")]
async fn an_unmapped_tool_refuses_naming_the_function() {
    use aiperf_core::tokenizers::TiktokenTokenizer;

    let root = tempfile::tempdir().expect("tempdir");
    let attempt = root.path().join("trial-0");
    std::fs::create_dir(&attempt).expect("create attempt dir");
    let store = TrajectoryStore::new();
    let sink = store
        .open(&attempt, TrajectoryMode::Full, Default::default(), None)
        .await
        .expect("open trajectory sink");
    for record in echo_records(&sink) {
        sink.submit(record).await.expect("submit record");
    }
    sink.close().await.expect("close trajectory sink");
    let sessions = acquire(&attempt);
    let resolver =
        BuiltinReplayRequestProfileResolver::new(true, 32_768, true, false, false, false)
            .expect("resolver");
    let mut store = aiperf_core::segment_store::LayeredSegmentBuilder::new();
    let error = lower_imported_agent_sessions(
        &sessions,
        &resolver,
        &TiktokenTokenizer::builtin(),
        &mut store,
    )
    .map(|bundle| bundle.programs.len())
    .expect_err("an unregistered tool refuses preparation");
    assert!(
        error
            .to_string()
            .contains("no registered implementation for tool \"echo\""),
        "the refusal names the function: {error}"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn a_still_running_command_narrows_to_serialized_async_with_poll_attribution() {
    use aiperf_core::model::graph::model::{ExecutableGraphNode, ToolDisposition};
    use aiperf_core::tokenizers::TiktokenTokenizer;

    let root = tempfile::tempdir().expect("tempdir");
    let attempt = root.path().join("trial-0");
    std::fs::create_dir(&attempt).expect("create attempt dir");
    let store = TrajectoryStore::new();
    let sink = store
        .open(&attempt, TrajectoryMode::Full, Default::default(), None)
        .await
        .expect("open trajectory sink");
    let base = 1_000_000_000_i64;
    let command = ToolCallId::new("c0.0").expect("valid call id");
    let poll = ToolCallId::new("c1.0").expect("valid call id");
    let bash_args = sink
        .blob(Bytes::from_static(br#"{"command":"make"}"#))
        .expect("blob");
    let poll_args = sink.blob(Bytes::from_static(b"{}")).expect("blob");
    let records = vec![
        started(0, AgentPath::root(), base, "session-1"),
        planned(1, base + 1_000, 0, &sink, &[SYSTEM_WIRE, USER_WIRE]),
        completed(
            2,
            base + 2_000_000_000,
            0,
            &sink,
            ASSISTANT_WIRE,
            vec![ToolCallHeader {
                call_id: command.clone(),
                name: "bash".to_owned(),
                args: bash_args.clone(),
            }],
            11,
        ),
        TrajectoryRecord {
            persistence: None,
            seq: 3,
            path: AgentPath::root(),
            at_ns: base + 2_000_100_000,
            event: TrajectoryEvent::ToolCallPlanned(ToolCallPlannedEvent {
                call_id: command.clone(),
                tool: "bash".to_owned(),
                args: bash_args,
            }),
        },
        // The command is still running after the first observation window.
        TrajectoryRecord {
            persistence: None,
            seq: 4,
            path: AgentPath::root(),
            at_ns: base + 2_500_000_000,
            event: TrajectoryEvent::ToolCallCompleted(ToolCallCompletedEvent {
                call_id: command.clone(),
                termination: ToolTermination::Running {
                    after_ns: 400_000_000,
                },
                output: sink.blob(Bytes::from_static(b"")).expect("blob"),
                raw_output_bytes: 0,
                duration_ns: 400_000_000,
            }),
        },
        // A later model call polls the same command.
        planned(
            5,
            base + 3_000_000_000,
            1,
            &sink,
            &[ASSISTANT_WIRE, TOOL_WIRE],
        ),
        completed(
            6,
            base + 4_000_000_000,
            1,
            &sink,
            ASSISTANT_WIRE,
            vec![ToolCallHeader {
                call_id: poll.clone(),
                name: "bash_poll".to_owned(),
                args: poll_args.clone(),
            }],
            9,
        ),
        TrajectoryRecord {
            persistence: None,
            seq: 7,
            path: AgentPath::root(),
            at_ns: base + 4_000_100_000,
            event: TrajectoryEvent::ToolCallPlanned(ToolCallPlannedEvent {
                call_id: poll.clone(),
                tool: "bash_poll".to_owned(),
                args: poll_args,
            }),
        },
        TrajectoryRecord {
            persistence: None,
            seq: 8,
            path: AgentPath::root(),
            at_ns: base + 4_600_000_000,
            event: TrajectoryEvent::ToolCallCompleted(ToolCallCompletedEvent {
                call_id: poll,
                termination: ToolTermination::Exited { code: 0 },
                output: sink.blob(Bytes::from_static(b"built")).expect("blob"),
                raw_output_bytes: 5,
                duration_ns: 500_000_000,
            }),
        },
        planned(
            9,
            base + 5_000_000_000,
            2,
            &sink,
            &[ASSISTANT_WIRE, TOOL_WIRE],
        ),
        completed(10, base + 6_000_000_000, 2, &sink, FINAL_WIRE, vec![], 5),
        stopped(11, base + 6_000_000_100),
    ];
    for record in records {
        sink.submit(record).await.expect("submit record");
    }
    sink.close().await.expect("close trajectory sink");
    let sessions = acquire(&attempt);
    let resolver =
        BuiltinReplayRequestProfileResolver::new(true, 32_768, true, false, false, false)
            .expect("resolver");
    let mut store = aiperf_core::segment_store::LayeredSegmentBuilder::new();
    let bundle = lower_imported_agent_sessions(
        &sessions,
        &resolver,
        &TiktokenTokenizer::builtin(),
        &mut store,
    )
    .expect("poll-shaped lowering");
    let program = &bundle.programs[0];
    let annotations = &program.replay.as_ref().unwrap().comparability_annotations;
    assert_eq!(
        annotations.get("serialized_async"),
        Some(&serde_json::Value::Bool(true))
    );
    let graph = &program.profiling.graph;
    // Gap 0 (call 0 settles at 2.0s, call 1 starts at 3.0s — a 1.0s
    // gap): only the command's replaced window [2.0001, 2.5] subtracts,
    // leaving a 0.5001s residual. The poll is attributed to gap 1 — the
    // gap it occurs in — so it plays no part in this residual.
    let tool1 = graph
        .nodes
        .values()
        .find_map(|node| match node {
            ExecutableGraphNode::Tool(node) if node.tool_call_ids == ["c0.0"] => Some(node),
            _ => None,
        })
        .expect("the command's tool node");
    assert_eq!(tool1.dispositions[0].disposition, ToolDisposition::Execute);
    let tool2 = graph
        .nodes
        .values()
        .find_map(|node| match node {
            ExecutableGraphNode::Tool(node) if node.tool_call_ids == ["c1.0"] => Some(node),
            _ => None,
        })
        .expect("the poll's tool node");
    assert_eq!(tool2.dispositions[0].disposition, ToolDisposition::Poll);
    // The poll never dispatches and its window never counts as think time.
    let residual0 = graph
        .edges
        .iter()
        .find(|edge| edge.source == "tool_1" && edge.target == "llm_1")
        .and_then(|edge| edge.delay_after_predecessor_us)
        .expect("gap 0 residual");
    assert!(
        (residual0 - 500_100.0).abs() < 1.0,
        "gap 0 residual: {residual0}"
    );
    // Gap 1 (call 1 settles at 4.0s, call 2 starts at 5.0s — a 1.0s
    // gap): the poll's observation window [4.0001, 4.6] subtracts
    // 0.5999s from the gap it occurs in, leaving a 0.4001s residual.
    // The poll waits on the still-running command, so its window is
    // command-lifetime evidence; retaining it as think time would count
    // the command's lifetime twice (the double-count finding).
    let residual1 = graph
        .edges
        .iter()
        .find(|edge| edge.source == "tool_2" && edge.target == "llm_2")
        .and_then(|edge| edge.delay_after_predecessor_us)
        .expect("gap 1 residual");
    assert!(
        (residual1 - 400_100.0).abs() < 1.0,
        "gap 1 residual: {residual1}"
    );
}
