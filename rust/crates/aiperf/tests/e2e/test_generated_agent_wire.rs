// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! What a `generated_agent` run puts on the wire and into its records, end to
//! end through `aiperf profile` against the in-process mock server.
//!
//! The other generated-agent suites read the exported records. This one reads
//! the raw HTTP requests the mock received and joins each to its record by the
//! `X-Request-ID` transport header, and each record to its planned node by
//! `(tree, lineage session, turn index)`. The plan side comes from the planner
//! crate in process; `graph export-plan`'s `trees.jsonl` is checked to be that
//! same plan, since the per-segment message boundaries this suite compares are
//! planner output the oracle's row schema does not carry.
//!
//! - **Harness headers.** Under `--agent-harness-headers claude-code` and
//!   `codex`, every request carries its dialect's headers, its wire session IDs
//!   are `stable_uuid(["{execution_nonce}:profiling", planned_session])` with
//!   the nonce read from the plan-context artifact, `x-dynamo-session-id` is
//!   never sent, AIPerf's transport headers and a user `--header` stay, and a
//!   user `--header` naming a managed header is refused before anything is
//!   sent.
//! - **Message shape.** One message per planned segment with the segment's
//!   role, no `tool` role, and consecutive `user` segments kept separate.
//! - **Record facts.** Each record's planned agent columns equal its node's
//!   plan, in the records JSONL, the raw JSONL and the per-record Parquet, and
//!   `predecessor_failed` is resolved against a request the mock failed.
//! - **Vendored profiles.** `profiles/agent/swe-bench.toml` and the documented
//!   `profiles/agent/claude-code.toml` journey run, bounded by
//!   `--request-count`, and every sent node starts no earlier than its planned
//!   delay after its dependencies finished; a stream slot's next tree starts no
//!   earlier than its planned restart delay after the previous tree ended.

use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};

use aiperf_core::model::exchange::redact::is_sensitive_header_name;
use aiperf_mock_server::request::capture::RequestCapture;
use aiperf_workloads::graph::generated_agent::{
    GeneratorConfig, PlannedTree, TreePlanner, stable_uuid,
};
use arrow::array::{Array, BooleanArray, Int64Array, StringArray};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use serde_json::Value;

use crate::common::*;

/// Six trees on three stream slots with nested subagents and tool calls, so
/// both dialects render root, subagent and nested-subagent identities.
///
/// Every token count is a whole number of 4-token blocks, so each planned
/// segment is at least one block and the per-segment comparison is exact.
const PROFILE: &str = r#"schema_version = 5
seed = 42
[load]
num_sessions = 6
concurrent_sessions = 3
restart_delay_ms = { kind = "fixed", value = 0 }
[trajectory]
turns = { kind = "fixed", value = 3 }
think_time_ms = { kind = "fixed", value = 0 }
output_tokens = { kind = "fixed", value = 8 }
[tokens]
block_size = 4
system_prefix_tokens = { kind = "fixed", value = 8 }
tool_catalog_tokens = { kind = "fixed", value = 8 }
repository_tokens = { kind = "fixed", value = 8 }
session_tokens = { kind = "fixed", value = 8 }
user_tokens = { kind = "fixed", value = 8 }
tool_result_tokens = { kind = "fixed", value = 8 }
context_window_tokens = 4096
[behavior]
tool_probability = 0.4
subagent_probability = 0.3
swarm_probability = 0.0
completion_probability = 0.0
[subagents]
max_depth = 2
turns = { kind = "fixed", value = 2 }
fanout = { kind = "fixed", value = 2 }
[[tools.classes]]
name = "read"
weight = 1.0
latency_ms = { kind = "fixed", value = 5 }
result_tokens = { kind = "fixed", value = 8 }
error_probability = 0.0
"#;

/// The checked-in profiles, relative to the workspace root.
fn vendored_profile(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../profiles/agent")
        .join(name)
}

fn write_profile(text: &str) -> (tempfile::TempDir, PathBuf) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("profile.toml");
    std::fs::write(&path, text).unwrap();
    (directory, path)
}

/// A capturing mock with fixed TTFT and ITL and no tokenizer download.
fn capturing_mock(capacity: usize) -> MockServerConfig {
    let mut config = tuned_mock_config(2.0, 0.1);
    config.workers = 8;
    // The run's server-metrics scrapes are captured too, so leave headroom
    // for them in the ring: an evicted chat request would read as unsent.
    config.request_capture_capacity = capacity + 4_096;
    config
}

/// The documented journey's flags with the offline builtin tokenizer, then
/// `extra`.
fn run(h: &AIPerfHarness, profile: &Path, extra: &str) -> RunResult {
    h.run_without_tokenizer(&format!(
        "--model generated-model --url {} --endpoint-type chat --streaming \
         --input-file {} --custom-dataset-type generated_agent --tokenizer builtin \
         --ui simple {extra}",
        h.mock.url,
        profile.display()
    ))
}

/// The profile's whole plan, from the same planner the run loads.
fn plan(text: &str) -> Vec<PlannedTree> {
    let config = GeneratorConfig::parse(text).unwrap().resolve().unwrap();
    let planner = TreePlanner::new(config).unwrap();
    let count = planner
        .tree_count()
        .expect("a bounded streams profile has a tree count");
    (0..count)
        .map(|index| planner.plan_tree(index).unwrap())
        .collect()
}

/// Each node's `(lineage session, turn index)`: the turn index is the node's
/// ordinal within its session, as the lowering numbers it.
fn node_keys(tree: &PlannedTree) -> Vec<(String, u64)> {
    let mut ordinals: HashMap<&str, u64> = HashMap::new();
    tree.nodes
        .iter()
        .map(|node| {
            let session = node
                .request
                .agent_context
                .as_ref()
                .expect("a planned node has an agent context")
                .session_id
                .as_str();
            let ordinal = ordinals.entry(session).or_default();
            let key = (session.to_owned(), *ordinal);
            *ordinal += 1;
            key
        })
        .collect()
}

/// One exported record, keyed by its plan position.
#[derive(Debug)]
struct Row {
    tree: usize,
    session: String,
    turn: u64,
    request_id: String,
    correlation: String,
    start_ns: i64,
    end_ns: i64,
    failed: bool,
    metadata: Value,
}

fn rows(records: &[Value]) -> Vec<Row> {
    records
        .iter()
        .map(|record| {
            let metadata = &record["metadata"];
            let correlation = metadata["x_correlation_id"]
                .as_str()
                .unwrap_or_else(|| panic!("a graph record carries its correlation: {record}"))
                .to_owned();
            let (_, tail) = correlation
                .split_once("generated-agent-tree-")
                .unwrap_or_else(|| panic!("a correlation names its tree: {correlation}"));
            let tree = tail[..8].parse().unwrap();
            // `{trace_id}:{lineage_session}`; lineage ids contain no `:`.
            let session = correlation.rsplit_once(':').unwrap().1.to_owned();
            Row {
                tree,
                session,
                turn: metadata["turn_index"].as_u64().unwrap(),
                request_id: metadata["x_request_id"].as_str().unwrap().to_owned(),
                correlation,
                start_ns: metadata["request_start_monotonic_ns"].as_i64().unwrap(),
                end_ns: metadata["request_end_monotonic_ns"].as_i64().unwrap(),
                failed: record.get("error").is_some_and(|error| !error.is_null()),
                metadata: metadata.clone(),
            }
        })
        .collect()
}

/// Every sent request succeeded; a failure names its record's error.
fn assert_no_failures(rows: &[Row], records: &[Value]) {
    if let Some(failed) = rows.iter().position(|row| row.failed) {
        panic!(
            "{} of {} requests failed; the first: {}",
            rows.iter().filter(|row| row.failed).count(),
            rows.len(),
            records[failed]
        );
    }
}

/// The sent records, indexed by plan position.
struct Sent<'a> {
    rows: &'a [Row],
    by_key: HashMap<(usize, String, u64), usize>,
    by_request: HashMap<String, usize>,
}

impl<'a> Sent<'a> {
    fn new(rows: &'a [Row]) -> Self {
        let mut by_key = HashMap::new();
        let mut by_request = HashMap::new();
        for (index, row) in rows.iter().enumerate() {
            assert!(
                by_key
                    .insert((row.tree, row.session.clone(), row.turn), index)
                    .is_none(),
                "each planned request is sent at most once: {row:?}"
            );
            assert!(
                by_request.insert(row.request_id.clone(), index).is_none(),
                "request ids are unique: {row:?}"
            );
        }
        Self {
            rows,
            by_key,
            by_request,
        }
    }

    /// The record of node `node` of `tree`, when it was sent.
    fn node(&self, tree: &PlannedTree, keys: &[(String, u64)], node: usize) -> Option<&'a Row> {
        let (session, turn) = &keys[node];
        self.by_key
            .get(&(tree.index, session.clone(), *turn))
            .map(|index| &self.rows[*index])
    }
}

/// The planned node a record names.
fn planned_node<'p>(
    trees: &'p [PlannedTree],
    keys: &[Vec<(String, u64)>],
    row: &Row,
) -> (
    &'p PlannedTree,
    usize,
    &'p aiperf_workloads::graph::generated_agent::GeneratedNode,
) {
    let tree = &trees[row.tree];
    let index = keys[row.tree]
        .iter()
        .position(|(session, turn)| *session == row.session && *turn == row.turn)
        .unwrap_or_else(|| panic!("a record names a planned node: {row:?}"));
    (tree, index, &tree.nodes[index])
}

fn header<'c>(capture: &'c RequestCapture, name: &str) -> Option<&'c str> {
    capture
        .header(name)
        .map(|value| std::str::from_utf8(value).expect("a UTF-8 header value"))
}

fn chat_captures(h: &AIPerfHarness) -> Vec<RequestCapture> {
    h.mock
        .state
        .request_captures()
        .into_iter()
        .filter(|capture| capture.route == "/v1/chat/completions")
        .collect()
}

/// The run's execution nonce, from the plan-context artifact.
fn execution_nonce(result: &RunResult) -> String {
    let context = result
        .artifacts
        .read_json_file("**/generated_agent_plan_context.json");
    let nonce = context["execution_nonce"]
        .as_str()
        .unwrap_or_else(|| panic!("the plan context records the nonce: {context}"))
        .to_owned();
    uuid::Uuid::parse_str(&nonce).expect("the nonce is a UUID");
    nonce
}

/// The planner's own request-class rule.
fn request_class(node: &aiperf_workloads::graph::generated_agent::GeneratedNode) -> &'static str {
    let context = node.request.agent_context.as_ref().unwrap();
    if context.compaction.is_some() {
        "compaction"
    } else if context.parent_session_id.is_some() {
        "subagent"
    } else {
        "main"
    }
}

/// A session's planned parent.
fn parent_of<'t>(tree: &'t PlannedTree, session: &str) -> Option<&'t str> {
    tree.sessions
        .iter()
        .find(|candidate| candidate.session_id == session)
        .unwrap_or_else(|| panic!("session {session} is planned in tree {}", tree.index))
        .parent_session_id
        .as_deref()
}

/// Shape facts a wire check found, so callers can refuse a vacuous pass.
#[derive(Default)]
struct WireFacts {
    subagent_requests: usize,
    nested_subagent_requests: usize,
    consecutive_user_messages: usize,
}

/// One message per non-empty planned segment, with the segment's role: `system` and
/// `assistant` as planned, every other role as `user`. No message is `tool`,
/// and consecutive same-role segments stay separate messages.
fn assert_message_shape(
    body: &Value,
    node: &aiperf_workloads::graph::generated_agent::GeneratedNode,
    facts: &mut WireFacts,
) {
    let messages = body["messages"]
        .as_array()
        .unwrap_or_else(|| panic!("a chat body carries messages: {body}"));
    // A zero-block segment (for example `repository_tokens = 0`) carries no
    // text and sends no message: the planner still lists it (its segment count
    // feeds the eager planning budget), and the lowering emits no block for it.
    let expected: Vec<&str> = node
        .segments
        .iter()
        .filter(|segment| !segment.blocks.is_empty())
        .map(|segment| match segment.role.as_str() {
            "system" => "system",
            "assistant" => "assistant",
            _ => "user",
        })
        .collect();
    let roles: Vec<&str> = messages
        .iter()
        .map(|message| message["role"].as_str().unwrap())
        .collect();
    assert_eq!(
        roles, expected,
        "node {}: one message per planned segment, in order",
        node.node_id
    );
    assert!(!roles.contains(&"tool"), "no tool role is sent: {roles:?}");
    for message in messages {
        assert!(
            message["content"]
                .as_str()
                .is_some_and(|content| !content.is_empty()),
            "every segment message carries text: {message}"
        );
    }
    facts.consecutive_user_messages += roles
        .windows(2)
        .filter(|pair| pair[0] == "user" && pair[1] == "user")
        .count();
    let budget = body
        .get("max_completion_tokens")
        .or_else(|| body.get("max_tokens"))
        .and_then(Value::as_u64);
    assert_eq!(
        budget,
        Some(u64::from(node.output_budget_tokens)),
        "the planned output budget is sent: {body}"
    );
}

/// AIPerf's own transport headers stay beside the harness headers.
fn assert_transport_headers(capture: &RequestCapture, row: &Row) {
    assert_eq!(
        header(capture, "x-request-id"),
        Some(row.request_id.as_str())
    );
    let correlation = header(capture, "x-correlation-id")
        .unwrap_or_else(|| panic!("the correlation header is sent: {:?}", capture.headers));
    assert!(
        row.correlation.starts_with(&format!("{correlation}:")),
        "the record's correlation {} is the wire trace {correlation} scoped by session",
        row.correlation
    );
    assert!(header(capture, "user-agent").is_some_and(|agent| !agent.is_empty()));
    assert!(header(capture, "accept").is_some());
    assert_eq!(header(capture, "content-type"), Some("application/json"));
    for dynamo in ["x-dynamo-session-id", "x-dynamo-parent-session-id"] {
        assert_eq!(
            header(capture, dynamo),
            None,
            "{dynamo} is never sent for this source"
        );
    }
}

/// Every name a dialect may render.
fn is_claude_header(name: &str) -> bool {
    name.starts_with("x-claude-code-")
}

fn is_codex_header(name: &str) -> bool {
    matches!(
        name,
        "originator"
            | "session-id"
            | "thread-id"
            | "x-client-request-id"
            | "x-codex-window-id"
            | "x-codex-turn-metadata"
            | "x-codex-parent-thread-id"
            | "x-openai-subagent"
    )
}

/// The dialect's headers for one request, from the planned lineage.
fn assert_dialect_headers(
    dialect: &str,
    capture: &RequestCapture,
    run_identity: &str,
    tree: &PlannedTree,
    row: &Row,
    node: &aiperf_workloads::graph::generated_agent::GeneratedNode,
    facts: &mut WireFacts,
) {
    let wire = |session: &str| stable_uuid(&[run_identity, session]);
    let root = tree.sessions[0].session_id.as_str();
    let parent = parent_of(tree, &row.session);
    if parent.is_some() {
        facts.subagent_requests += 1;
    }
    if parent.is_some_and(|parent| parent != root) {
        facts.nested_subagent_requests += 1;
    }
    let names: Vec<&str> = capture
        .headers
        .iter()
        .map(|(name, _)| name.as_str())
        .collect();
    match dialect {
        "claude-code" => {
            assert!(
                !names.iter().any(|name| is_codex_header(name)),
                "a Claude Code run sends no Codex header: {names:?}"
            );
            assert_eq!(
                header(capture, "x-claude-code-session-id"),
                Some(wire(root).as_str()),
                "the session id is the tree root's wire id under the run's nonce"
            );
            assert_eq!(
                header(capture, "x-claude-code-agent-id"),
                parent.map(|_| wire(&row.session)).as_deref(),
                "only a subagent turn names its agent"
            );
            assert_eq!(
                header(capture, "x-claude-code-parent-agent-id"),
                parent.filter(|parent| *parent != root).map(wire).as_deref(),
                "only a nested subagent names its parent agent"
            );
            assert_eq!(
                header(capture, "x-claude-code-request-class"),
                Some(request_class(node))
            );
            assert_eq!(
                header(capture, "x-claude-code-request-class"),
                row.metadata["agent_request_class"].as_str(),
                "the wire class is the record's class"
            );
            assert!(header(capture, "x-claude-code-prompt-id").is_some());
        }
        "codex" => {
            assert!(
                !names.iter().any(|name| is_claude_header(name)),
                "a Codex run sends no Claude Code header: {names:?}"
            );
            let thread = wire(&row.session);
            assert_eq!(header(capture, "originator"), Some("codex_cli_rs"));
            assert_eq!(
                header(capture, "session-id"),
                Some(wire(root).as_str()),
                "the session id is the tree root's wire id under the run's nonce"
            );
            assert_eq!(header(capture, "thread-id"), Some(thread.as_str()));
            assert_eq!(
                header(capture, "x-client-request-id"),
                Some(thread.as_str())
            );
            assert!(
                header(capture, "x-codex-window-id")
                    .is_some_and(|window| window.starts_with(&format!("{thread}:"))),
                "the window is `<thread>:<n>`"
            );
            assert_eq!(
                header(capture, "x-codex-parent-thread-id"),
                parent.map(wire).as_deref()
            );
            assert_eq!(
                header(capture, "x-openai-subagent"),
                parent.map(|_| "collab_spawn")
            );
            let metadata: Value =
                serde_json::from_str(header(capture, "x-codex-turn-metadata").unwrap()).unwrap();
            assert_eq!(metadata["session_id"], Value::String(wire(root)));
            assert_eq!(metadata["thread_id"], Value::String(thread));
        }
        "none" => assert!(
            !names
                .iter()
                .any(|name| is_claude_header(name) || is_codex_header(name)),
            "no dialect sends no harness header: {names:?}"
        ),
        other => panic!("unknown dialect {other}"),
    }
}

/// Every chat request the mock received is one sent record, joined by
/// `X-Request-ID`, and carries its plan's headers and messages.
fn assert_wire(
    dialect: &str,
    captures: &[RequestCapture],
    run_identity: &str,
    trees: &[PlannedTree],
    sent: &Sent<'_>,
) -> WireFacts {
    let keys: Vec<_> = trees.iter().map(node_keys).collect();
    let mut facts = WireFacts::default();
    assert_eq!(
        captures.len(),
        sent.rows.len(),
        "every request on the wire is one exported record"
    );
    for capture in captures {
        let request_id = header(capture, "x-request-id").expect("X-Request-ID is sent");
        let row = &sent.rows[*sent
            .by_request
            .get(request_id)
            .unwrap_or_else(|| panic!("request {request_id} has a record"))];
        let (tree, _, node) = planned_node(trees, &keys, row);
        let body: Value = serde_json::from_slice(&capture.body).unwrap();
        assert_transport_headers(capture, row);
        assert_message_shape(&body, node, &mut facts);
        assert_dialect_headers(dialect, capture, run_identity, tree, row, node, &mut facts);
    }
    facts
}

/// The plan's facts on each record. `failed` names the requests that failed,
/// so `predecessor_failed` is checked against the run's own outcomes.
fn assert_agent_records(trees: &[PlannedTree], sent: &Sent<'_>) -> usize {
    let keys: Vec<_> = trees.iter().map(node_keys).collect();
    let mut released = 0;
    for row in sent.rows {
        let (tree, _, node) = planned_node(trees, &keys, row);
        let context = node.request.agent_context.as_ref().unwrap();
        let metadata = &row.metadata;
        assert_eq!(
            metadata["agent_request_class"].as_str(),
            Some(request_class(node)),
            "{metadata}"
        );
        assert_eq!(
            metadata["planned_input_tokens"].as_u64(),
            Some(node.request.input_tokens as u64),
            "{metadata}"
        );
        assert_eq!(
            metadata.get("input_trigger").and_then(Value::as_str),
            context.input_trigger.as_deref(),
            "{metadata}"
        );
        let tool_classes: Option<Vec<&str>> = (!node.tool_events.is_empty()).then(|| {
            node.tool_events
                .iter()
                .map(|tool| tool.class.as_str())
                .collect()
        });
        assert_eq!(
            metadata.get("tool_classes").map(|classes| {
                classes
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|class| class.as_str().unwrap())
                    .collect::<Vec<_>>()
            }),
            tool_classes,
            "{metadata}"
        );
        let attempt = node.compaction_attempt.as_ref();
        assert_eq!(
            metadata
                .get("compaction_operation_id")
                .and_then(Value::as_str),
            attempt.map(|attempt| attempt.operation_id.as_str()),
            "{metadata}"
        );
        let planned_abort = attempt.is_some_and(|attempt| {
            attempt.expected_effect
                == aiperf_workloads::graph::generated_agent::CompactionExpectedEffect::NoMutationAborted
        });
        assert_eq!(
            metadata.get("cancelled_by_plan").is_some(),
            planned_abort,
            "cancelled_by_plan is present exactly on planned-abort rows: {metadata}"
        );
        let predecessor_failed = node.dependencies.iter().any(|dependency| {
            sent.node(tree, &keys[tree.index], *dependency)
                .unwrap_or_else(|| panic!("a sent node's dependency {dependency} was sent"))
                .failed
        });
        assert_eq!(
            metadata["predecessor_failed"].as_bool(),
            Some(predecessor_failed),
            "predecessor_failed is resolved against the dependencies' outcomes: {metadata}"
        );
        released += usize::from(predecessor_failed);
    }
    released
}

/// Each sent node starts no earlier than its planned delay after its latest
/// dependency finished, and a stream slot's next tree starts no earlier than
/// its planned restart delay after the previous tree's root session ended.
/// Returns the number of restarts observed.
fn assert_planned_delays(trees: &[PlannedTree], sent: &Sent<'_>) -> (usize, usize) {
    let keys: Vec<_> = trees.iter().map(node_keys).collect();
    let mut gated = 0;
    for tree in trees {
        for (index, node) in tree.nodes.iter().enumerate() {
            let Some(row) = sent.node(tree, &keys[tree.index], index) else {
                continue;
            };
            if node.dependencies.is_empty() {
                continue;
            }
            let released = node
                .dependencies
                .iter()
                .map(|dependency| {
                    sent.node(tree, &keys[tree.index], *dependency)
                        .unwrap_or_else(|| panic!("node {index}'s dependency was sent"))
                        .end_ns
                })
                .max()
                .unwrap();
            let delay = node.delay_after_dependencies_ms as i64 * 1_000_000;
            assert!(
                row.start_ns >= released + delay,
                "tree {} node {index} started {} ns after its dependencies finished, before \
                 its planned {delay} ns delay",
                tree.index,
                row.start_ns - released
            );
            gated += 1;
        }
    }
    let mut restarts = 0;
    let mut by_slot: HashMap<usize, Vec<&PlannedTree>> = HashMap::new();
    for tree in trees {
        by_slot
            .entry(tree.sessions[0].top_level_stream_slot)
            .or_default()
            .push(tree);
    }
    for chain in by_slot.values() {
        for pair in chain.windows(2) {
            let (previous, next) = (pair[0], pair[1]);
            let Some(started) = sent.node(next, &keys[next.index], 0) else {
                continue;
            };
            let ended = sent
                .node(previous, &keys[previous.index], previous.root_final)
                .unwrap_or_else(|| {
                    panic!(
                        "tree {} ended before tree {} started",
                        previous.index, next.index
                    )
                })
                .end_ns;
            let delay = next.restart_delay_ms as i64 * 1_000_000;
            assert!(
                started.start_ns >= ended + delay,
                "tree {} started {} ns after tree {} ended, before its planned {delay} ns \
                 restart delay",
                next.index,
                started.start_ns - ended,
                previous.index
            );
            restarts += 1;
        }
    }
    (gated, restarts)
}

/// `graph export-plan`'s trees are the planner's trees.
fn assert_export_plan_matches(h: &AIPerfHarness, profile: &Path, trees: &[PlannedTree]) {
    let output = tempfile::tempdir().unwrap();
    let directory = output.path().join("plan");
    let export = h.run_no_server(&format!(
        "graph export-plan {} --output {}",
        profile.display(),
        directory.display()
    ));
    assert!(export.success(), "{}", export.output());
    let text = std::fs::read_to_string(directory.join("trees.jsonl")).unwrap();
    let exported: Vec<Value> = text
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    let planned: Vec<Value> = trees
        .iter()
        .map(|tree| serde_json::to_value(tree).unwrap())
        .collect();
    assert_eq!(exported, planned, "export-plan writes the run's plan");
    for tree in trees {
        for node in &tree.nodes {
            let blocks: Vec<u64> = node
                .segments
                .iter()
                .flat_map(|segment| segment.blocks.iter().copied())
                .collect();
            assert_eq!(
                blocks, node.request.input_sequence_hashes,
                "the planned segments partition the exported input blocks"
            );
        }
    }
}

/// One dialect end to end: headers, messages and record facts.
async fn assert_dialect_run(dialect: &str) {
    let (_directory, profile) = write_profile(PROFILE);
    let trees = plan(PROFILE);
    let planned: usize = trees.iter().map(|tree| tree.nodes.len()).sum();
    let h = AIPerfHarness::new_with(capturing_mock(4 * planned)).await;
    assert_export_plan_matches(&h, &profile, &trees);
    let result = run(
        &h,
        &profile,
        &format!("--agent-harness-headers {dialect} --header 'X-Wire-Probe:kept'"),
    );
    assert!(result.success(), "{}", result.output());

    let records = result.artifacts.jsonl();
    let rows = rows(&records);
    assert_eq!(rows.len(), planned, "the whole plan is sent");
    assert_no_failures(&rows, &records);
    let sent = Sent::new(&rows);
    let captures = chat_captures(&h);
    for capture in &captures {
        assert_eq!(
            header(capture, "x-wire-probe"),
            Some("kept"),
            "a user header that is not managed is sent"
        );
    }
    let run_identity = format!("{}:profiling", execution_nonce(&result));
    let facts = assert_wire(dialect, &captures, &run_identity, &trees, &sent);
    assert!(
        facts.subagent_requests > 0 && facts.nested_subagent_requests > 0,
        "the profile must plan subagents and nested subagents or the lineage checks are vacuous"
    );
    assert!(
        facts.consecutive_user_messages > 0,
        "the profile must plan consecutive user segments or the no-merge check is vacuous"
    );
    assert_eq!(assert_agent_records(&trees, &sent), 0, "no request failed");
}

#[tokio::test]
async fn claude_code_headers_and_planned_messages_reach_the_wire() {
    assert_dialect_run("claude-code").await;
}

#[tokio::test]
async fn codex_headers_and_planned_messages_reach_the_wire() {
    assert_dialect_run("codex").await;
}

/// A user `--header` naming a managed header is refused before anything is
/// sent, whatever the dialect, including the Dynamo session headers.
#[tokio::test]
async fn a_managed_header_in_a_user_header_is_refused_before_sending() {
    let (_directory, profile) = write_profile(PROFILE);
    for (dialect, name) in [
        ("claude-code", "x-claude-code-session-id"),
        ("codex", "session-id"),
        ("none", "x-dynamo-session-id"),
    ] {
        let h = AIPerfHarness::new_with(capturing_mock(16)).await;
        let result = run(
            &h,
            &profile,
            &format!("--agent-harness-headers {dialect} --header '{name}:forged'"),
        );
        assert_ne!(result.exit_code, 0, "{}", result.output());
        assert!(
            result.output().contains("refuses the authored header"),
            "{name} is refused as a managed harness header: {}",
            result.output()
        );
        assert!(
            chat_captures(&h).is_empty(),
            "nothing is sent when {name} is refused"
        );
    }
}

/// The run's Config-v2 document with the records export in JSONL and Parquet
/// and the raw export on. A file dataset cannot author `options`, so the
/// dialect comes from the CLI overlay.
fn records_config(url: &str, profile: &Path) -> String {
    format!(
        "schemaVersion: \"2.0\"\n\
         benchmark:\n\
         \x20 model: generated-model\n\
         \x20 endpoint:\n\
         \x20   url: {url}\n\
         \x20   type: chat\n\
         \x20   streaming: true\n\
         \x20 dataset:\n\
         \x20   type: file\n\
         \x20   path: {profile}\n\
         \x20   format: generated_agent\n\
         \x20   sampling: sequential\n\
         \x20 phases: {{name: profiling, type: source_paced}}\n\
         \x20 artifacts:\n\
         \x20   records:\n\
         \x20     - jsonl\n\
         \x20     - parquet\n\
         \x20   raw: true\n\
         runtime:\n\
         \x20 ui: none\n",
        profile = profile.display(),
    )
}

/// Reads one row's cell of a Parquet column as its JSONL value.
type CellReader = Box<dyn Fn(usize) -> Value>;

/// The agent columns of `profile_export.parquet`, keyed by request id, in the
/// JSONL metadata's representation.
fn parquet_agent_columns(path: &Path) -> HashMap<String, serde_json::Map<String, Value>> {
    let file = std::fs::File::open(path).unwrap();
    let reader = ParquetRecordBatchReaderBuilder::try_new(file)
        .unwrap()
        .build()
        .unwrap();
    let mut rows = HashMap::new();
    for batch in reader {
        let batch = batch.unwrap();
        let column = |name: &str| batch.column(batch.schema().index_of(name).unwrap()).clone();
        let request_ids = column("x_request_id");
        let request_ids = request_ids.as_any().downcast_ref::<StringArray>().unwrap();
        let mut cells: Vec<(String, CellReader)> = Vec::new();
        for name in [
            "agent_request_class",
            "compaction_operation_id",
            "compaction_expected_effect",
            "input_trigger",
        ] {
            let array = column(name);
            cells.push((
                name.to_owned(),
                Box::new(move |row| {
                    let strings = array.as_any().downcast_ref::<StringArray>().unwrap();
                    if strings.is_null(row) {
                        Value::Null
                    } else {
                        Value::String(strings.value(row).to_owned())
                    }
                }),
            ));
        }
        // The Parquet cell is the JSON encoding of the class list.
        let tool_classes = column("tool_classes");
        cells.push((
            "tool_classes".to_owned(),
            Box::new(move |row| {
                let strings = tool_classes.as_any().downcast_ref::<StringArray>().unwrap();
                if strings.is_null(row) {
                    Value::Null
                } else {
                    serde_json::from_str(strings.value(row)).unwrap()
                }
            }),
        ));
        for name in ["planned_input_tokens", "compaction_attempt"] {
            let array = column(name);
            cells.push((
                name.to_owned(),
                Box::new(move |row| {
                    let ints = array.as_any().downcast_ref::<Int64Array>().unwrap();
                    if ints.is_null(row) {
                        Value::Null
                    } else {
                        Value::from(ints.value(row))
                    }
                }),
            ));
        }
        for name in ["predecessor_failed", "cancelled_by_plan"] {
            let array = column(name);
            cells.push((
                name.to_owned(),
                Box::new(move |row| {
                    let bools = array.as_any().downcast_ref::<BooleanArray>().unwrap();
                    if bools.is_null(row) {
                        Value::Null
                    } else {
                        Value::Bool(bools.value(row))
                    }
                }),
            ));
        }
        for row in 0..batch.num_rows() {
            let columns = cells
                .iter()
                .map(|(name, cell)| (name.clone(), cell(row)))
                .collect();
            rows.insert(request_ids.value(row).to_owned(), columns);
        }
    }
    rows
}

/// The same agent columns from a JSONL row's metadata, absent keys as null.
fn jsonl_agent_columns(metadata: &Value) -> serde_json::Map<String, Value> {
    [
        "agent_request_class",
        "compaction_operation_id",
        "compaction_expected_effect",
        "input_trigger",
        "tool_classes",
        "planned_input_tokens",
        "compaction_attempt",
        "predecessor_failed",
        "cancelled_by_plan",
    ]
    .into_iter()
    .map(|name| {
        (
            name.to_owned(),
            metadata.get(name).cloned().unwrap_or(Value::Null),
        )
    })
    .collect()
}

/// A request the mock fails releases its successors with
/// `predecessor_failed: true`, and the plan's facts agree across the records
/// JSONL, the raw JSONL and the per-record Parquet.
#[tokio::test]
async fn a_failed_request_marks_its_successors_in_every_record_export() {
    let (directory, profile) = write_profile(PROFILE);
    let trees = plan(PROFILE);
    let planned: usize = trees.iter().map(|tree| tree.nodes.len()).sum();
    // The first chat request is a tree root, and every root has a successor.
    let mut mock = capturing_mock(4 * planned);
    mock.fail_request = Some(1);
    let h = AIPerfHarness::new_with(mock).await;
    let config = directory.path().join("records.yaml");
    std::fs::write(&config, records_config(&h.mock.url, &profile)).unwrap();
    let result = h.run_without_tokenizer(&format!(
        "--config {} --tokenizer builtin --agent-harness-headers claude-code",
        config.display()
    ));
    assert_eq!(result.exit_code, 0, "{}", result.output());

    let records = result.artifacts.jsonl();
    let rows = rows(&records);
    assert_eq!(rows.len(), planned, "the failure releases every successor");
    assert_eq!(
        rows.iter().filter(|row| row.failed).count(),
        1,
        "exactly the injected request failed"
    );
    let sent = Sent::new(&rows);
    let released = assert_agent_records(&trees, &sent);
    assert!(
        released > 0,
        "a successor of the failed request carries predecessor_failed: true"
    );
    let captures = chat_captures(&h);
    let run_identity = format!("{}:profiling", execution_nonce(&result));
    assert_wire("claude-code", &captures, &run_identity, &trees, &sent);

    // `sessions_started` counts the sessions whose first request was sent,
    // including the failed root's.
    let native = result.artifacts.native_json();
    assert_eq!(
        native["run"]["graph"]["sessions_started"].as_u64(),
        Some(rows.iter().filter(|row| row.turn == 0).count() as u64),
        "{}",
        native["run"]["graph"]
    );

    // The raw row carries the same planned columns, and the request headers
    // it recorded are the ones the mock received.
    let raw = result.artifacts.raw_records();
    assert_eq!(raw.len(), rows.len());
    let by_request: HashMap<&str, &RequestCapture> = captures
        .iter()
        .map(|capture| (header(capture, "x-request-id").unwrap(), capture))
        .collect();
    for record in &raw {
        let metadata = &record["metadata"];
        let request_id = metadata["x_request_id"].as_str().unwrap();
        let row = &rows[sent.by_request[request_id]];
        assert_eq!(
            jsonl_agent_columns(metadata),
            jsonl_agent_columns(&row.metadata),
            "the raw row's agent columns are the record's"
        );
        let recorded = record["request_headers"]
            .as_object()
            .unwrap_or_else(|| panic!("the raw row records its request headers: {record}"));
        // The raw export applies the oracle's fail-safe header redaction, whose
        // `session` fragment covers `x-claude-code-session-id`: every other
        // harness header is recorded verbatim.
        let mut harness_headers = 0;
        for (name, value) in &by_request[request_id].headers {
            if !is_claude_header(name) {
                continue;
            }
            harness_headers += 1;
            let value = std::str::from_utf8(value).unwrap();
            let expected = if is_sensitive_header_name(name) {
                "<redacted>"
            } else {
                value
            };
            let kept = recorded
                .iter()
                .find(|(candidate, _)| candidate.eq_ignore_ascii_case(name))
                .and_then(|(_, value)| value.as_str());
            assert_eq!(kept, Some(expected), "the raw row records {name}");
        }
        assert!(harness_headers > 0, "the request carried harness headers");
    }

    let parquet = parquet_agent_columns(
        &result
            .artifacts
            .find_file("**/profile_export.parquet")
            .expect("the per-record Parquet is written"),
    );
    assert_eq!(
        parquet.keys().collect::<BTreeSet<_>>(),
        rows.iter()
            .map(|row| &row.request_id)
            .collect::<BTreeSet<_>>()
    );
    for row in &rows {
        assert_eq!(
            parquet[&row.request_id],
            jsonl_agent_columns(&row.metadata),
            "the Parquet agent columns are the record's"
        );
    }
}

/// The planned start of every node with zero service time: the earliest each
/// could be sent. A slot's first tree starts at its root's planned arrival,
/// and each later tree at its predecessor's root-session end plus its restart
/// delay.
fn planned_starts_ms(trees: &[PlannedTree]) -> Vec<Vec<u64>> {
    let mut slot_free: HashMap<usize, u64> = HashMap::new();
    trees
        .iter()
        .map(|tree| {
            let slot = tree.sessions[0].top_level_stream_slot;
            let first = tree.nodes[0].initial_arrival_ms.unwrap_or(0);
            let origin = slot_free
                .get(&slot)
                .map_or(first, |end| end + tree.restart_delay_ms);
            let mut starts = Vec::with_capacity(tree.nodes.len());
            for node in &tree.nodes {
                let start = node
                    .dependencies
                    .iter()
                    .map(|dependency| starts[*dependency] + node.delay_after_dependencies_ms)
                    .max()
                    .unwrap_or(origin);
                starts.push(start);
            }
            slot_free.insert(slot, starts[tree.root_final]);
            starts
        })
        .collect()
}

/// Requests planned to start by `horizon_ms`.
fn planned_by(starts: &[Vec<u64>], horizon_ms: u64) -> usize {
    starts
        .iter()
        .flatten()
        .filter(|start| **start <= horizon_ms)
        .count()
}

/// `swe-bench.toml` runs as checked in, with its uniform 1–5 s restart delays.
///
/// The request count is chosen from the plan so the run reaches the first
/// slot's restart: every request planned to start up to two seconds past it is
/// admitted, which absorbs the mock's per-request service time.
#[tokio::test]
async fn the_vendored_swe_bench_profile_keeps_its_planned_restart_delays() {
    let profile = vendored_profile("swe-bench.toml");
    let text = std::fs::read_to_string(&profile).unwrap();
    let trees = plan(&text);
    let starts = planned_starts_ms(&trees);
    let concurrent = trees
        .iter()
        .map(|tree| tree.sessions[0].top_level_stream_slot)
        .collect::<BTreeSet<_>>()
        .len();
    let first_restart = (concurrent..trees.len())
        .map(|index| starts[index][0])
        .min()
        .expect("the profile plans more trees than stream slots");
    assert!(
        first_restart < 120_000,
        "the first restart is planned at {first_restart} ms; the bound would not keep \
         this run short"
    );
    assert!(
        trees[concurrent..]
            .iter()
            .all(|tree| (1_000..=5_000).contains(&tree.restart_delay_ms)),
        "the profile's restart delays are its uniform 1-5 s"
    );
    let bound = planned_by(&starts, first_restart + 2_000);

    let h = AIPerfHarness::new_with(capturing_mock(bound + 64)).await;
    let result = run(&h, &profile, &format!("--request-count {bound}"));
    assert!(result.success(), "{}", result.output());
    let records = result.artifacts.jsonl();
    let rows = rows(&records);
    assert_eq!(rows.len(), bound, "the request count bounds the run");
    assert_no_failures(&rows, &records);
    let sent = Sent::new(&rows);
    let (gated, restarts) = assert_planned_delays(&trees, &sent);
    assert!(gated > 0, "dependency delays were checked");
    assert!(restarts > 0, "a stream slot restarted within the bound");
    assert_agent_records(&trees, &sent);
    // No dialect is selected, so no harness header is sent.
    let captures = chat_captures(&h);
    let run_identity = format!("{}:profiling", execution_nonce(&result));
    assert_wire("none", &captures, &run_identity, &trees, &sent);
}

/// The documented journey for `claude-code.toml`, bounded to the requests
/// planned in its first fifteen seconds. The tokenizer is the offline builtin
/// rather than the journey's Hugging Face model, so the suite needs no network.
#[tokio::test]
async fn the_documented_claude_code_journey_runs_with_its_headers() {
    let profile = vendored_profile("claude-code.toml");
    let text = std::fs::read_to_string(&profile).unwrap();
    let trees = plan(&text);
    let starts = planned_starts_ms(&trees);
    let bound = planned_by(&starts, 15_000);
    assert!(
        bound > trees.len().min(8),
        "the bound must reach past the first requests or no dependency is checked"
    );

    let h = AIPerfHarness::new_with(capturing_mock(bound + 64)).await;
    let result = run(
        &h,
        &profile,
        &format!("--agent-harness-headers claude-code --request-count {bound}"),
    );
    assert!(result.success(), "{}", result.output());
    let records = result.artifacts.jsonl();
    let rows = rows(&records);
    assert_eq!(rows.len(), bound, "the request count bounds the run");
    assert_no_failures(&rows, &records);
    let sent = Sent::new(&rows);
    let (gated, _) = assert_planned_delays(&trees, &sent);
    assert!(gated > 0, "dependency delays were checked");
    assert_agent_records(&trees, &sent);
    let captures = chat_captures(&h);
    let run_identity = format!("{}:profiling", execution_nonce(&result));
    assert_wire("claude-code", &captures, &run_identity, &trees, &sent);
}
