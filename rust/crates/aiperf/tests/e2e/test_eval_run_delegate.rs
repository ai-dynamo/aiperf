// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! The delegation journey: `aiperf eval run` with
//! `agent.delegation` against the mock's delegation script. The root calls
//! the built-in `delegate` once; the child echoes twice and submits; the
//! root then submits. The raw artifacts prove one dense `seq` across parent
//! and child, the deterministic child order, the carved and propagated
//! limits, and the child's DAG lineage on its standard records.

#![cfg(unix)]

use std::fs;
use std::path::Path;

use aiperf_mock_server::MockServerConfig;
use serde_json::{Value, json};

use crate::common::AIPerfHarness;

/// The mock's fixed child instruction (`--chat-delegate-script`).
const CHILD_INSTRUCTION: &str = "Call echo twice, then submit.";

fn write_eval_config(root: &Path, url: &str) -> std::path::PathBuf {
    write_eval_config_with(root, url, "")
}

/// The delegation config with `profile_tail` appended inside the endpoint
/// profile mapping (e.g. `, api_key_env: NAME`).
fn write_eval_config_with(root: &Path, url: &str, profile_tail: &str) -> std::path::PathBuf {
    let config = root.join("delegate.yaml");
    fs::write(
        &config,
        format!(
            r#"schema: aiperf.eval/1
dataset: {{ kind: instruction, instruction: "Delegate the echo task, then submit." }}
endpoint_profiles:
  delegate: {{ urls: ["{url}/v1"], model: "delegate-model", streaming: true{profile_tail} }}
agent:
  kind: native
  preset: echo
  limits: {{ model_calls: 8 }}
  sampling: {{ temperature: 0.0, max_output_tokens: 128 }}
  delegation: {{ max_depth: 1, max_live: 1, max_total: 2, child_model_calls: 4 }}
"#
        ),
    )
    .unwrap();
    config
}

fn read_jsonl(path: &Path) -> Vec<Value> {
    fs::read_to_string(path)
        .unwrap_or_else(|error| panic!("reading {}: {error}", path.display()))
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| serde_json::from_str(line).expect("a JSONL row parses"))
        .collect()
}

fn event_kind(record: &Value) -> &str {
    record["event"]
        .as_object()
        .expect("an event object")
        .keys()
        .next()
        .expect("one event key")
}

fn path_of(record: &Value) -> Vec<u64> {
    record["path"]
        .as_array()
        .expect("a path array")
        .iter()
        .map(|segment| segment.as_u64().expect("a u32 segment"))
        .collect()
}

#[tokio::test]
async fn eval_run_delegate_shares_one_dense_seq_and_dag_lineage() {
    let harness = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        workers: 2,
        no_tokenizer: true,
        chat_delegate_script: true,
        request_capture_capacity: 8,
        ..MockServerConfig::default()
    })
    .await;
    let root = tempfile::tempdir().unwrap();
    let config = write_eval_config(root.path(), &harness.mock.url);
    let run_dir = root.path().join("run");
    let result = harness.run_no_server_env(
        &format!("eval run '{}' -o '{}'", config.display(), run_dir.display()),
        &[],
    );
    assert!(result.success(), "eval run failed: {}", result.stderr);
    let summary: Value = serde_json::from_str(result.stdout.trim()).unwrap();
    assert_eq!(summary["stop"], json!("submitted"));
    // Root: delegate + submit; child: echo, echo, submit.
    assert_eq!(summary["records_written"], json!(5));
    assert_eq!(summary["session_retire_errors"], json!(0));

    let trial_dir = run_dir
        .join("trials")
        .join("delegate")
        .join("instruction")
        .join("rep-0")
        .join("trial-0");
    let trajectory = read_jsonl(&trial_dir.join("trajectory.jsonl"));

    // One dense trial-wide seq; each session's own records increase.
    for (index, record) in trajectory.iter().enumerate() {
        assert_eq!(record["seq"], json!(index), "dense seq at row {index}");
    }
    let root_rows: Vec<&Value> = trajectory
        .iter()
        .filter(|r| path_of(r).is_empty())
        .collect();
    let child_rows: Vec<&Value> = trajectory.iter().filter(|r| path_of(r) == [0]).collect();
    assert_eq!(
        root_rows.len() + child_rows.len(),
        trajectory.len(),
        "exactly two sessions: the root and child [0]"
    );

    // The root's records, in deterministic order: the delegate call brackets
    // the child (child_started before, child_stopped after its records).
    // First-token and queue-wait observations depend on network timing, so
    // the order is asserted over the structural events.
    let structural: Vec<&Value> = root_rows
        .iter()
        .copied()
        .filter(|r| !matches!(event_kind(r), "model_call_first_token" | "waited"))
        .collect();
    let root_kinds: Vec<&str> = structural.iter().map(|r| event_kind(r)).collect();
    assert_eq!(
        root_kinds,
        vec![
            "started",
            "model_call_planned",
            "model_call_completed",
            "tool_call_planned",
            "child_started",
            "child_stopped",
            "tool_call_completed",
            "model_call_planned",
            "model_call_completed",
            "tool_call_planned",
            "tool_call_completed",
            "stopped",
        ],
        "{root_kinds:?}"
    );
    let seq = |r: &Value| r["seq"].as_u64().unwrap();
    let child_started = structural[4];
    let child_stopped = structural[5];
    let child_first = seq(child_rows[0]);
    let child_last = seq(child_rows[child_rows.len() - 1]);
    assert!(
        seq(child_started) < child_first && child_last < seq(child_stopped),
        "the child's records interleave between child_started and child_stopped"
    );
    assert_eq!(child_started["event"]["child_started"]["child"], json!([0]));
    // Carve: the child requested 4 calls and 1 was spent, so min(4, 7) = 4;
    // its delegation depth is one less than the root's.
    let granted = &child_started["event"]["child_started"]["limits"];
    assert_eq!(granted["model_calls"], json!(4));
    assert_eq!(granted["children"]["max_depth"], json!(0));
    let root_started = &root_rows[0]["event"]["started"];
    assert_eq!(
        child_started["event"]["child_started"]["program"], root_started["program"],
        "the child runs the root's program definition"
    );

    // The child: started mid-trial, answering the root's delegate call.
    let child_kinds: Vec<&str> = child_rows.iter().map(|r| event_kind(r)).collect();
    assert_eq!(child_kinds.first(), Some(&"started"));
    assert_eq!(child_kinds.last(), Some(&"stopped"));
    let child_header = &child_rows[0]["event"]["started"];
    assert_eq!(child_header["parent_call"], json!("call_mock_delegate_1"));
    assert_ne!(child_header["session_id"], root_started["session_id"]);
    assert_eq!(
        child_rows.last().unwrap()["event"]["stopped"]["stop"],
        json!("submitted")
    );

    // Charges propagate: the child's counters fold into the root's.
    let child_counters = &child_stopped["event"]["child_stopped"]["counters"];
    assert_eq!(
        child_stopped["event"]["child_stopped"]["stop"],
        json!("submitted")
    );
    assert_eq!(child_counters["model_calls"], json!(3));
    assert_eq!(child_counters["tool_calls"], json!(3));
    let root_counters = &root_rows.last().unwrap()["event"]["stopped"]["counters"];
    assert_eq!(
        root_counters["model_calls"],
        json!(5),
        "2 own + 3 delegated"
    );
    assert_eq!(root_counters["tool_calls"], json!(5), "2 own + 3 delegated");
    let delegate_done = structural[6];
    assert_eq!(
        delegate_done["event"]["tool_call_completed"]["termination"],
        json!({"exited": {"code": 0}})
    );

    // Completed children add no `child_fault` member (never an explicit null).
    // Default-on raw capture contributes the independently owned capture label.
    let attempt_json: Value =
        serde_json::from_slice(&fs::read(trial_dir.join("trial.json")).expect("trial.json"))
            .unwrap();
    let mut keys: Vec<&str> = attempt_json
        .as_object()
        .expect("an attempt object")
        .keys()
        .map(String::as_str)
        .collect();
    keys.sort_unstable();
    assert_eq!(
        keys,
        vec![
            "client_capture",
            "clock",
            "completion",
            "counters",
            "ledger",
            "repetition_index",
            "stop",
            "task_id",
            "token_source",
            "trajectory",
            "trial_index",
        ],
        "the flat attempt key set includes default capture, not child faults"
    );
    assert_eq!(read_jsonl(&trial_dir.join("raw.jsonl")).len(), 5);

    // The standard records: the child's three calls carry its DAG lineage.
    let root_session = root_started["session_id"].as_str().unwrap();
    let child_session = child_header["session_id"].as_str().unwrap();
    let records = read_jsonl(&trial_dir.join("records.jsonl"));
    assert_eq!(records.len(), 5);
    let child_records: Vec<&Value> = records
        .iter()
        .filter(|row| row["metadata"]["x_correlation_id"] == json!(child_session))
        .collect();
    assert_eq!(child_records.len(), 3);
    for row in &child_records {
        assert_eq!(row["metadata"]["agent_depth"], json!(1));
        assert_eq!(
            row["metadata"]["parent_correlation_id"],
            json!(root_session)
        );
        assert_eq!(row["metadata"]["root_correlation_id"], json!(root_session));
    }
    for row in records
        .iter()
        .filter(|row| row["metadata"]["x_correlation_id"] == json!(root_session))
    {
        assert_eq!(row["metadata"]["agent_depth"], json!(0));
        assert!(row["metadata"].get("parent_correlation_id").is_none());
    }

    // The mock saw the child's task as its own conversation.
    let captured = harness.mock.state.request_captures();
    let child_bodies = captured
        .iter()
        .filter(|capture| capture.route == "/v1/chat/completions")
        .map(|capture| serde_json::from_slice::<Value>(&capture.body).unwrap())
        .filter(|body| body["messages"][1]["content"] == json!(CHILD_INSTRUCTION))
        .count();
    assert_eq!(child_bodies, 3, "the child's three calls carry its task");
}

/// Delegated child sessions call the root's endpoint with the root's headers:
/// on a keyed profile every child call carries the bearer credential, exactly
/// like the root's own calls.
#[tokio::test]
async fn eval_run_delegated_child_calls_carry_the_endpoint_credential() {
    const KEY: &str = "sk-eval-delegate-probe";
    let harness = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        workers: 2,
        no_tokenizer: true,
        chat_delegate_script: true,
        request_capture_capacity: 8,
        ..MockServerConfig::default()
    })
    .await;
    let root = tempfile::tempdir().unwrap();
    let config = write_eval_config_with(
        root.path(),
        &harness.mock.url,
        ", api_key_env: AIPERF_E2E_EVAL_KEY",
    );
    let run_dir = root.path().join("run");
    let result = harness.run_no_server_env(
        &format!("eval run '{}' -o '{}'", config.display(), run_dir.display()),
        &[("AIPERF_E2E_EVAL_KEY", KEY)],
    );
    assert!(result.success(), "eval run failed: {}", result.stderr);
    let summary: Value = serde_json::from_str(result.stdout.trim()).unwrap();
    assert_eq!(summary["stop"], json!("submitted"));
    assert_eq!(summary["records_written"], json!(5));

    let expected = format!("Bearer {KEY}");
    let captured = harness.mock.state.request_captures();
    let chat: Vec<_> = captured
        .iter()
        .filter(|capture| capture.route == "/v1/chat/completions")
        .collect();
    assert_eq!(
        chat.len(),
        5,
        "root (2) and child (3) calls reached the mock"
    );
    let mut child_calls = 0;
    for capture in &chat {
        let authorization = capture
            .headers
            .iter()
            .find(|(name, _)| name.eq_ignore_ascii_case("authorization"))
            .map(|(_, value)| String::from_utf8_lossy(value).into_owned());
        let body: Value = serde_json::from_slice(&capture.body).unwrap();
        let is_child = body["messages"][1]["content"] == json!(CHILD_INSTRUCTION);
        child_calls += usize::from(is_child);
        assert_eq!(
            authorization.as_deref(),
            Some(expected.as_str()),
            "every {} call carries the endpoint credential",
            if is_child { "child" } else { "root" }
        );
    }
    assert_eq!(child_calls, 3, "the child's three calls were checked");
}
