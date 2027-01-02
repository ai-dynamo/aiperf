// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Product proof for imported Codex, Claude Code, and Harbor ATIF sessions.

use crate::common;

use std::fs;
use std::path::{Path, PathBuf};

use aiperf_core::model::exchange::TextTokenizer;
use aiperf_core::tokenizers::TiktokenTokenizer;
use common::*;
use serde_json::{Value, json};

const FALLBACK_MAX_TOKENS: u64 = 32_768;
const OUTPUT_TOKENS: u64 = 4;
const TTFT_MS: f64 = 10.0;
const ITL_MS: f64 = 2.0;

fn fixture(path: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../workloads/tests/input/fixtures/recorded_agent_session_import")
        .join(path)
}

fn imported_session_mock() -> MockServerConfig {
    let mut config = tuned_mock_config(TTFT_MS, ITL_MS);
    config.fixed_output_tokens = Some(OUTPUT_TOKENS as usize);
    config.request_capture_capacity = 16;
    config.no_tokenizer = true;
    config
}

fn model_request_count(harness: &AIPerfHarness) -> usize {
    harness
        .mock
        .state
        .request_captures()
        .iter()
        .filter(|capture| capture.method == "POST" && capture.route.starts_with("/v1/"))
        .count()
}

fn write_config(
    directory: &Path,
    url: &str,
    source: &Path,
    source_format: &str,
    endpoint_type: &str,
    graph_extra: &str,
    scenario: Option<&str>,
) -> PathBuf {
    let scenario = scenario.map_or_else(String::new, |value| format!("\x20 scenario: {value}\n"));
    let config = format!(
        "schemaVersion: \"2.0\"\n\
         benchmark:\n\
        {scenario}\
        \x20 model: fixture-model\n\
        \x20 tokenizer:\n\
        \x20   name: openai/gpt-oss-120b\n\
        \x20 endpoint:\n\
        \x20   url: {url}\n\
        \x20   type: {endpoint_type}\n\
        \x20   streaming: true\n\
        \x20 dataset:\n\
        \x20   type: file\n\
        \x20   path: {source}\n\
        \x20   format: agent_recording\n\
        \x20   sampling: sequential\n\
        \x20   graph:\n\
        \x20     source_format: {source_format}\n\
        {graph_extra}\
        \x20 profiling:\n\
        \x20   type: concurrency\n\
        \x20   sessions: 1\n\
        \x20   concurrency: 1\n\
        \x20 artifacts:\n\
        \x20   records:\n\
        \x20     - jsonl\n\
        \x20   raw: true\n\
         runtime:\n\
        \x20 workers: 1\n\
        \x20 ui: none\n",
        source = source.display(),
    );
    let path = directory.join("recorded-agent-session-import.yaml");
    fs::write(&path, config).expect("write imported-session config");
    path
}

fn run_import(
    harness: &AIPerfHarness,
    source: &Path,
    source_format: &str,
    endpoint_type: &str,
    graph_extra: &str,
    scenario: Option<&str>,
) -> RunResult {
    let directory = tempfile::tempdir().expect("temporary imported-session config directory");
    let config = write_config(
        directory.path(),
        &harness.mock.url,
        source,
        source_format,
        endpoint_type,
        graph_extra,
        scenario,
    );
    harness.run(&format!(
        "--config {} --export-level raw --ui none",
        config.display()
    ))
}

fn expected_codex_call_0() -> Value {
    json!([
        {"role": "system", "content": "You are Codex…"},
        {"role": "user", "content": "Write fizzbuzz."},
    ])
}

fn expected_codex_call_1() -> Value {
    json!([
        {"role": "system", "content": "You are Codex…"},
        {"role": "user", "content": "Write fizzbuzz."},
        {"role": "assistant", "content": "Sure, here it is."},
        {"role": "user", "content": "Now in Go."},
    ])
}

fn expected_claude_call_0() -> Value {
    json!([{"role": "user", "content": "Read foo.txt and run ls."}])
}

fn expected_claude_call_1() -> Value {
    json!([
        {"role": "user", "content": "Read foo.txt and run ls."},
        {"role": "assistant", "content": [
            {"type": "tool_use", "id": "toolu_01", "name": "Read", "input": {"file_path": "foo.txt"}},
            {"type": "tool_use", "id": "toolu_02", "name": "Bash", "input": {"command": "ls -la"}},
        ]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "toolu_01", "content": "file body here"},
            {"type": "tool_result", "tool_use_id": "toolu_02", "content": "total 0"},
        ]},
    ])
}

fn response_text(record: &Value) -> String {
    record["responses"]
        .as_array()
        .expect("raw record responses must be an array")
        .iter()
        .flat_map(|response| {
            response["packets"]
                .as_array()
                .expect("raw response packets must be an array")
        })
        .filter(|packet| packet["name"] == "data")
        .filter_map(|packet| packet["value"].as_str())
        .filter_map(|chunk| serde_json::from_str::<Value>(chunk).ok())
        .filter_map(|chunk| {
            chunk
                .pointer("/choices/0/delta/content")
                .and_then(Value::as_str)
                .or_else(|| chunk.pointer("/delta/text").and_then(Value::as_str))
                .map(str::to_owned)
        })
        .collect()
}

fn input_token_count(tokenizer: &TiktokenTokenizer, messages: &Value) -> u64 {
    messages
        .as_array()
        .expect("raw request messages must be an array")
        .iter()
        .map(|message| serde_json::to_string(message).expect("serialize canonical message"))
        .map(|message| {
            tokenizer
                .count(&message)
                .expect("tokenize canonical message")
        })
        .map(|count| u64::try_from(count).expect("input token count fits u64"))
        .sum()
}

fn assert_successful_import(
    result: &RunResult,
    expected_trace_id: &str,
    source: &str,
    expected_responses: &[&str],
) {
    assert!(
        result.success(),
        "imported-session run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        result.exit_code,
        result.stdout,
        result.stderr
    );
    let raw_records = result.artifacts.raw_records();
    assert_eq!(raw_records.len(), 2, "raw records={raw_records:#?}");
    let expected_execution_trace_id = format!("phase-0::{expected_trace_id}::instance-0");
    assert!(
        raw_records
            .iter()
            .all(|record| record["status"] == 200 && record["error"].is_null()),
        "raw records={raw_records:#?}"
    );
    for (index, record) in raw_records.iter().enumerate() {
        let expected_node_correlation = format!("{expected_execution_trace_id}:llm_{index}");
        assert_eq!(
            record["metadata"]["x_correlation_id"], expected_node_correlation,
            "raw record {index} lost its graph node identity: {record:#?}"
        );
        assert_eq!(
            record["metadata"]["conversation_id"], expected_execution_trace_id,
            "raw record {index} lost its root execution identity: {record:#?}"
        );
        assert_eq!(
            record["request_headers"]["x-correlation-id"], expected_execution_trace_id,
            "raw record {index} sent a non-root scheduling identity: {record:#?}"
        );
    }
    assert_raw_records_timing_and_data(
        &raw_records,
        &TunedExpectations::new(TTFT_MS, ITL_MS, OUTPUT_TOKENS as usize).tol_ms(40.0, 2.0),
    );
    assert!(
        raw_records.iter().all(|record| {
            extract_timing(record)
                .ttft_ms
                .is_some_and(|ttft| ttft >= TTFT_MS / 2.0)
        }),
        "a raw record lost the configured first-token delay: {raw_records:#?}"
    );

    let records = result.artifacts.jsonl();
    assert_eq!(records.len(), 2, "record artifacts={records:#?}");
    let tokenizer = TiktokenTokenizer::builtin();
    for (index, record) in records.iter().enumerate() {
        let expected_isl =
            input_token_count(&tokenizer, &raw_records[index]["payload"]["messages"]);
        assert!(
            record["metrics"]["input_sequence_length"]["value"]
                .as_f64()
                .is_some_and(|value| value == expected_isl as f64),
            "record {index} ISL does not match its exact canonical request history: {record}"
        );
        assert_eq!(
            record["metrics"]["output_sequence_length"]["value"].as_f64(),
            Some(OUTPUT_TOKENS as f64),
            "record {index}: {record}"
        );
        assert_eq!(
            response_text(&raw_records[index]),
            expected_responses[index],
            "record {index} has unexpected deterministic response content: {}",
            raw_records[index]
        );
    }

    let provenance = result.artifacts.read_json_file("**/replay-provenance.json");
    let provenance_trace_id = format!("{source}:{expected_trace_id}");
    assert!(
        provenance["request_profile_digests"][&provenance_trace_id]
            .as_str()
            .is_some_and(|digest| digest.len() == 64),
        "provenance={provenance}"
    );
    let trace_summary = result
        .artifacts
        .read_json_file("**/profile_export_graph_trace_summary.json");
    assert_eq!(trace_summary["trace_count"], 1, "summary={trace_summary}");
    assert_eq!(
        trace_summary["aggregate"]["model_calls"], 2,
        "summary={trace_summary}"
    );
    assert_eq!(
        trace_summary["traces"][0]["trace_id"], expected_execution_trace_id,
        "summary={trace_summary}"
    );
    let tool_time = result
        .artifacts
        .find_file("**/profile_export_graph_tool_time.json")
        .map(|path| {
            serde_json::from_slice(&fs::read(path).expect("read graph tool time"))
                .expect("parse graph tool time")
        })
        .unwrap_or(Value::Null);
    assert!(
        tool_time.is_null()
            || (tool_time["command_count"] == 0
                && tool_time["durations_s"]
                    .as_array()
                    .is_none_or(Vec::is_empty)),
        "imported sessions must not execute tools: {tool_time}"
    );
}

fn assert_refused_before_traffic(result: &RunResult, required_error: &str) {
    assert!(
        !result.success(),
        "invalid imported session unexpectedly ran"
    );
    let output = format!("{}\n{}", result.stdout, result.stderr);
    assert!(
        output.contains(required_error),
        "expected {required_error:?} in subprocess failure:\n{output}"
    );
    assert!(
        result
            .artifacts
            .find_file("**/*profile_export_raw.jsonl")
            .is_none(),
        "preflight refusal must occur before benchmark traffic"
    );
}

#[tokio::test]
async fn codex_import_replays_canonical_chat_histories_without_tools() {
    let harness = AIPerfHarness::new_with(imported_session_mock()).await;
    let result = run_import(
        &harness,
        &fixture("codex/linear.jsonl"),
        "codex",
        "chat",
        "",
        None,
    );
    assert_successful_import(
        &result,
        "019d28a5-b4a1-7b33-ba0b-c1a7637337d9",
        "codex",
        &["Write fizzbuzz.", "Write fizzbuzz.\nNow "],
    );

    let raw_records = result.artifacts.raw_records();
    assert_eq!(
        raw_records[0]["payload"]["messages"],
        expected_codex_call_0()
    );
    assert_eq!(
        raw_records[1]["payload"]["messages"],
        expected_codex_call_1()
    );
    assert_eq!(
        raw_records[0]["payload"]["max_completion_tokens"],
        FALLBACK_MAX_TOKENS
    );
    assert!(
        raw_records.iter().all(|record| {
            record["payload"]["model"] == "fixture-model"
                && record["payload"]["stream"] == true
                && record["payload"].get("tools").is_none()
        }),
        "raw records={raw_records:#?}"
    );
}

#[tokio::test]
async fn claude_import_replays_canonical_messages_histories_without_tools() {
    let harness = AIPerfHarness::new_with(imported_session_mock()).await;
    let result = run_import(
        &harness,
        &fixture("claude_code/parallel_tools.jsonl"),
        "claude_code",
        "messages",
        "",
        None,
    );
    assert_successful_import(
        &result,
        "sess-cc-tools",
        "claude_code",
        &["Read foo.txt and", "Read foo.txt and"],
    );

    let raw_records = result.artifacts.raw_records();
    assert_eq!(
        raw_records[0]["payload"]["messages"],
        expected_claude_call_0()
    );
    assert_eq!(
        raw_records[1]["payload"]["messages"],
        expected_claude_call_1()
    );
    assert_eq!(
        raw_records[1]["payload"]["messages"][1]["content"][0]["type"],
        "tool_use"
    );
    assert_eq!(
        raw_records[1]["payload"]["messages"][2]["content"][0]["type"],
        "tool_result"
    );
    assert_eq!(raw_records[0]["payload"]["max_tokens"], FALLBACK_MAX_TOKENS);
    assert!(
        raw_records.iter().all(|record| {
            record["payload"]["model"] == "fixture-model"
                && record["payload"]["stream"] == true
                && record["payload"].get("tools").is_none()
        }),
        "raw records={raw_records:#?}"
    );
}

#[tokio::test]
async fn claude_import_rejects_chat_endpoint_before_benchmark_traffic() {
    let harness = AIPerfHarness::new_with(imported_session_mock()).await;

    let claude_chat = run_import(
        &harness,
        &fixture("claude_code/parallel_tools.jsonl"),
        "claude_code",
        "chat",
        "",
        None,
    );
    assert_refused_before_traffic(
        &claude_chat,
        "Claude Code imported session replay requires endpoint type messages",
    );
}

#[tokio::test]
async fn codex_import_rejects_tool_execution_before_benchmark_traffic() {
    let harness = AIPerfHarness::new_with(imported_session_mock()).await;

    let codex_tools = run_import(
        &harness,
        &fixture("codex/with_tools.jsonl"),
        "codex",
        "chat",
        "\x20     execute_tools: true\n",
        None,
    );
    assert_refused_before_traffic(
        &codex_tools,
        "imported session sources reject dataset.graph.execute_tools=true, recorded sampling, and standard scenario",
    );
}

#[tokio::test]
async fn imported_session_rejects_recorded_agent_default_before_benchmark_traffic() {
    let harness = AIPerfHarness::new_with(imported_session_mock()).await;

    let standard_scenario = run_import(
        &harness,
        &fixture("codex/linear.jsonl"),
        "codex",
        "chat",
        "",
        Some("recorded-agent-default"),
    );
    assert_refused_before_traffic(&standard_scenario, "recorded-agent-default");
}

#[tokio::test]
async fn harbor_atif_replays_tool_ids_and_raw_histories_without_executable_tools() {
    let harness = AIPerfHarness::new_with(imported_session_mock()).await;
    let result = run_import(
        &harness,
        &fixture("atif/v1.8-tools.json"),
        "harbor_atif",
        "chat",
        "",
        None,
    );
    assert!(
        result.success(),
        "ATIF replay failed: {}\n{}",
        result.stdout,
        result.stderr
    );
    let records = result.artifacts.raw_records();
    assert_eq!(
        records.len(),
        2,
        "ATIF must issue exactly two model requests: {records:#?}"
    );
    assert_eq!(
        records[0]["payload"]["messages"],
        json!([
            {"role": "system", "content": "Follow the task."},
            {"role": "user", "content": "Read a value."},
        ])
    );
    assert_eq!(
        records[1]["payload"]["messages"],
        json!([
            {"role": "system", "content": "Follow the task."},
            {"role": "user", "content": "Read a value."},
            {"role": "assistant", "content": "", "tool_calls": [{
                "id": "call_lookup_1", "type": "function",
                "function": {"name": "lookup", "arguments": "{\"key\":\"answer\"}"}
            }]},
            {"role": "tool", "tool_call_id": "call_lookup_1", "content": "42"},
            {"role": "assistant", "content": "Environment note"},
            {"role": "user", "content": "Use that value."},
        ])
    );
    assert_eq!(
        records[0]["payload"]["tools"][0]["function"]["name"],
        "lookup"
    );
    assert_eq!(
        records[1]["payload"]["tools"][0]["function"]["name"],
        "lookup"
    );
    assert!(records.iter().all(|record| record["status"] == 200));
    assert_eq!(model_request_count(&harness), 2);
}

#[tokio::test]
async fn harbor_atif_replays_real_shapes_with_fidelity_annotations() {
    let harness = AIPerfHarness::new_with(imported_session_mock()).await;
    let result = run_import(
        &harness,
        &fixture("atif/v1.8-real-shapes.json"),
        "harbor_atif",
        "chat",
        "",
        None,
    );
    assert!(
        result.success(),
        "real-shape ATIF replay failed: {}\n{}",
        result.stdout,
        result.stderr
    );
    let records = result.artifacts.raw_records();
    assert_eq!(records.len(), 2, "raw records={records:#?}");
    assert_eq!(
        records[0]["payload"]["messages"],
        json!([
            {"role": "user", "content": "Solve the task."},
            {"role": "assistant", "content": "I will inspect first.", "tool_calls": [{
                "id": "call_inspect_1", "type": "function",
                "function": {"name": "inspect", "arguments": "{\"path\":\"/app\"}"}
            }]},
            {"role": "tool", "tool_call_id": "call_inspect_1", "content": "listed"},
        ])
    );
    // The step-4 system step carries the pinned writer's replace boundary, so
    // the post-boundary call replays only the later turns: the pre-boundary
    // steps never reach the wire again.
    assert_eq!(
        records[1]["payload"]["messages"],
        json!([
            {"role": "user", "content": "Here are the answers the other agent provided.\n\nAnswer summary.\n\nContinue working on this task from where the previous agent left off."},
        ])
    );
    assert!(records.iter().all(|record| record["status"] == 200));
    assert!(
        records
            .iter()
            .all(|record| record["payload"].get("tools").is_none())
    );
    assert_eq!(model_request_count(&harness), 2);
    // The run-level reconstructed-step share is stated for ATIF runs,
    // including exact imports (0).
    let output = format!("{}\n{}", result.stdout, result.stderr);
    assert!(
        output.contains("agent_recording_atif_aggregated_step_share"),
        "run-level share fact missing from replay output:\n{output}"
    );
    assert!(
        output.contains("agent_recording_atif_context_boundaries_honored"),
        "run-level honored-boundary fact missing from replay output:\n{output}"
    );
}

#[tokio::test]
async fn harbor_atif_replays_across_a_replace_boundary_with_the_post_boundary_history_only() {
    // The RFC compaction example shape: the boundary step's observation
    // content replaces all prior context for the post-boundary call.
    let harness = AIPerfHarness::new_with(imported_session_mock()).await;
    let result = run_import(
        &harness,
        &fixture("atif/v1.8-context-boundary.json"),
        "harbor_atif",
        "chat",
        "",
        None,
    );
    assert!(
        result.success(),
        "boundary ATIF replay failed: {}\n{}",
        result.stdout,
        result.stderr
    );
    let records = result.artifacts.raw_records();
    assert_eq!(records.len(), 2, "raw records={records:#?}");
    assert_eq!(
        records[0]["payload"]["messages"],
        json!([
            {"role": "system", "content": "You are a helpful agent."},
            {"role": "user", "content": "Work through the task."},
        ])
    );
    assert_eq!(
        records[1]["payload"]["messages"],
        json!([
            {"role": "user", "content": "Summary: prior conversation covered topic X."},
            {"role": "user", "content": "Continue from the summary."},
        ])
    );
    assert!(records.iter().all(|record| record["status"] == 200));
    assert_eq!(model_request_count(&harness), 2);
}

#[tokio::test]
async fn harbor_atif_reconstructs_aggregated_steps_only_under_lossy_opt_in() {
    let harness = AIPerfHarness::new_with(imported_session_mock()).await;
    let directory = tempfile::tempdir().expect("temporary ATIF config directory");
    let source = fixture("atif/v1.8-aggregated.json");
    let config = write_config(
        directory.path(),
        &harness.mock.url,
        &source,
        "harbor_atif",
        "chat",
        "",
        None,
    );
    let result = harness.run(&format!(
        "--config {} --graph-atif-aggregated-steps reconstruct --export-level raw --ui none",
        config.display()
    ));
    assert!(
        result.success(),
        "lossy ATIF replay failed: {}\n{}",
        result.stdout,
        result.stderr
    );
    let records = result.artifacts.raw_records();
    assert_eq!(
        records.len(),
        2,
        "the aggregated step lowers to one reconstructed call: {records:#?}"
    );
    assert_eq!(
        records[0]["payload"]["messages"],
        json!([{"role": "user", "content": "Summarize then write."}])
    );
    assert_eq!(
        records[1]["payload"]["messages"],
        json!([
            {"role": "user", "content": "Summarize then write."},
            {"role": "assistant", "content": "Aggregated summary of several calls."},
            {"role": "user", "content": "Now write the file."},
        ])
    );
    assert_eq!(model_request_count(&harness), 2);
    let output = format!("{}\n{}", result.stdout, result.stderr);
    assert!(
        output.contains("agent_recording_atif_aggregated_step_share"),
        "lossy run must state its aggregated-step share:\n{output}"
    );
    assert!(
        output.contains("0.500000"),
        "lossy run must state the 1/2 reconstructed-step share:\n{output}"
    );
}

#[tokio::test]
async fn harbor_atif_refuses_whole_trajectory_before_any_traffic() {
    let harness = AIPerfHarness::new_with(imported_session_mock()).await;
    let scratch = tempfile::tempdir().expect("ATIF refusal fixtures");
    let mut value: Value =
        serde_json::from_slice(&fs::read(fixture("atif/v1.8-tools.json")).expect("read fixture"))
            .expect("fixture JSON");
    value["steps"][5]["llm_call_count"] = json!(2);
    let path = scratch.path().join("aggregated.json");
    fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
    let refused = run_import(&harness, &path, "harbor_atif", "chat", "", None);
    assert_refused_before_traffic(&refused, "step index 5, llm_call_count=2");
    assert!(
        model_request_count(&harness) == 0,
        "aggregated step sent traffic"
    );
    value["schema_version"] = json!("ATIF-v1.9");
    let path = scratch.path().join("unsupported.json");
    fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
    let refused = run_import(&harness, &path, "harbor_atif", "chat", "", None);
    assert_refused_before_traffic(&refused, "unsupported ATIF schema_version");
    assert!(
        model_request_count(&harness) == 0,
        "unsupported version sent traffic"
    );
    value["schema_version"] = json!("ATIF-v1.8");
    value["steps"][5]["llm_call_count"] = json!(1);
    value["agent"]["tool_definitions"] = json!(["not-an-object"]);
    let path = scratch.path().join("malformed-tool.json");
    fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
    let refused = run_import(&harness, &path, "harbor_atif", "chat", "", None);
    assert_refused_before_traffic(&refused, "ATIF tool definition is not an object");
    assert_eq!(model_request_count(&harness), 0);
    // A `truncate` context boundary is not recoverable from the trajectory:
    // the whole trajectory refuses before any traffic.
    let mut value: Value = serde_json::from_slice(
        &fs::read(fixture("atif/v1.8-context-boundary.json")).expect("read fixture"),
    )
    .expect("fixture JSON");
    value["steps"][4]["extra"]["context_management"]["boundary"] = json!("truncate");
    let path = scratch.path().join("truncate-boundary.json");
    fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
    let refused = run_import(&harness, &path, "harbor_atif", "chat", "", None);
    assert_refused_before_traffic(&refused, "ATIF truncate context boundaries are unsupported");
    assert_eq!(model_request_count(&harness), 0);
}

#[tokio::test]
async fn harbor_atif_projects_recorded_tool_definitions_verbatim() {
    let harness = AIPerfHarness::new_with(imported_session_mock()).await;
    let scratch = tempfile::tempdir().expect("ATIF tool fixtures");
    // Recorded definitions are forwarded unchanged: the agent's own framework
    // wrote them, and the same endpoint dialect accepted them when recorded.
    let recorded = json!([
        {"type":"function","function":{"name":"lookup","strict":true,"parameters":{"type":"object","properties":{"key":{"type":"string"}}}}},
        {"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{}}}},
        {"custom_dialect":{"name":"bespoke","schema":{"type":42}}}
    ]);
    let mut value: Value =
        serde_json::from_slice(&fs::read(fixture("atif/v1.8-tools.json")).expect("read fixture"))
            .expect("fixture JSON");
    value["agent"]["tool_definitions"] = recorded.clone();
    let path = scratch.path().join("verbatim-tools.json");
    fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
    let result = run_import(&harness, &path, "harbor_atif", "chat", "", None);
    assert!(
        result.success(),
        "verbatim recorded definitions must replay:\n{}\n{}",
        result.stdout,
        result.stderr
    );
    let records = result.artifacts.raw_records();
    assert_eq!(records.len(), 2);
    for record in &records {
        assert_eq!(
            record["payload"]["tools"], recorded,
            "recorded tool definitions must reach the wire verbatim: {record:#?}"
        );
    }
    assert_eq!(model_request_count(&harness), 2);
}

#[tokio::test]
async fn harbor_atif_refuses_non_chat_dialects_before_traffic() {
    let harness = AIPerfHarness::new_with(imported_session_mock()).await;
    for dialect in ["messages", "responses"] {
        let result = run_import(
            &harness,
            &fixture("atif/v1.8-tools.json"),
            "harbor_atif",
            dialect,
            "",
            None,
        );
        assert_refused_before_traffic(
            &result,
            "Harbor ATIF imported replay requires endpoint type chat",
        );
        assert!(
            model_request_count(&harness) == 0,
            "wrong dialect sent traffic"
        );
    }
}

#[cfg(unix)]
#[tokio::test]
async fn harbor_atif_cli_input_flag_does_not_resolve_symlinks() {
    use std::os::unix::fs::symlink;

    let harness = AIPerfHarness::new_with(imported_session_mock()).await;
    let scratch = tempfile::tempdir().expect("ATIF symlink test");
    let alias = scratch.path().join("alias.json");
    symlink(fixture("atif/v1.8-tools.json"), &alias).expect("link fixture");
    let config = write_config(
        scratch.path(),
        &harness.mock.url,
        &fixture("atif/v1.8-tools.json"),
        "harbor_atif",
        "chat",
        "",
        None,
    );
    let result = harness.run(&format!(
        "--config {} --input-file {} --graph-format agent_recording --graph-recording-source harbor_atif --export-level raw --ui none",
        config.display(), alias.display(),
    ));
    assert_refused_before_traffic(&result, "symlink source entries are forbidden");
    assert!(model_request_count(&harness) == 0);
}

#[tokio::test]
async fn harbor_atif_json_auto_sniffs_compact_and_pretty() {
    let document: Value = serde_json::from_slice(
        &fs::read(fixture("atif/v1.8-tools.json")).expect("read ATIF fixture"),
    )
    .expect("decode ATIF fixture");
    let expected_tools = document["agent"]["tool_definitions"].clone();
    for (name, bytes) in [
        ("compact.json", serde_json::to_vec(&document).unwrap()),
        ("pretty.json", serde_json::to_vec_pretty(&document).unwrap()),
    ] {
        let harness = AIPerfHarness::new_with(imported_session_mock()).await;
        let scratch = tempfile::tempdir().expect("temporary Auto ATIF source");
        let path = scratch.path().join(name);
        fs::write(&path, bytes).expect("write Auto ATIF source");
        let result = run_import(&harness, &path, "auto", "chat", "", None);
        assert!(
            result.success(),
            "Auto ATIF {name} replay failed: {}\n{}",
            result.stdout,
            result.stderr
        );
        let records = result.artifacts.raw_records();
        assert_eq!(records.len(), 2, "raw records={records:#?}");
        assert_eq!(
            records[0]["payload"]["messages"],
            json!([
                {"role": "system", "content": "Follow the task."},
                {"role": "user", "content": "Read a value."},
            ])
        );
        assert_eq!(
            records[1]["payload"]["messages"],
            json!([
                {"role": "system", "content": "Follow the task."},
                {"role": "user", "content": "Read a value."},
                {"role": "assistant", "content": "", "tool_calls": [{
                    "id": "call_lookup_1", "type": "function",
                    "function": {"name": "lookup", "arguments": "{\"key\":\"answer\"}"}
                }]},
                {"role": "tool", "tool_call_id": "call_lookup_1", "content": "42"},
                {"role": "assistant", "content": "Environment note"},
                {"role": "user", "content": "Use that value."},
            ])
        );
        assert!(records.iter().all(|record| record["status"] == 200));
        for record in &records {
            assert_eq!(
                record["payload"]["tools"], expected_tools,
                "Auto ATIF {name} changed the complete recorded tool schema"
            );
        }
        assert_eq!(model_request_count(&harness), 2);
    }
}

#[tokio::test]
async fn auto_json_refuses_non_atif_and_unsupported_atif_versions_before_traffic() {
    let harness = AIPerfHarness::new_with(imported_session_mock()).await;
    let scratch = tempfile::tempdir().expect("temporary Auto refusal sources");
    let mut unsupported_version: Value = serde_json::from_slice(
        &fs::read(fixture("atif/v1.8-tools.json")).expect("read ATIF fixture"),
    )
    .expect("decode ATIF fixture");
    unsupported_version["schema_version"] = json!("ATIF-v1.9");
    for (name, document) in [
        ("non-atif.json", json!({"kind": "unsupported", "items": []})),
        ("unsupported-version.json", unsupported_version),
    ] {
        let path = scratch.path().join(name);
        fs::write(&path, serde_json::to_vec(&document).unwrap()).expect("write refusal source");
        let result = run_import(&harness, &path, "auto", "chat", "", None);
        assert_refused_before_traffic(&result, "recorded-agent");
    }
    assert_eq!(model_request_count(&harness), 0);
}

#[tokio::test]
async fn imported_session_parse_errors_do_not_echo_private_source_content() {
    let harness = AIPerfHarness::new_with(imported_session_mock()).await;
    let source = tempfile::tempdir().expect("temporary source-qualified privacy fixture");
    let fixture_body =
        fs::read_to_string(fixture("adversarial/claude_code/six_sentinel_error.jsonl"))
            .expect("read privacy fixture");
    // `parentUuid` selects the Claude importer without changing parser semantics.
    let source_body =
        fixture_body.replacen("\"uuid\":\"u\"", "\"parentUuid\":null,\"uuid\":\"u\"", 1);
    let source_path = source.path().join("six-sentinel-error.jsonl");
    fs::write(&source_path, source_body).expect("write source-qualified privacy fixture");
    let result = run_import(&harness, &source_path, "claude_code", "messages", "", None);
    assert_refused_before_traffic(&result, "conflicting tool-use identifier reuse");
    let output = format!("{}\n{}", result.stdout, result.stderr);
    for private in [
        "PRIVATE_PROMPT",
        "PRIVATE_REASONING",
        "PRIVATE_CWD",
        "PRIVATE_BRANCH",
        "PRIVATE_ARGUMENT",
        "PRIVATE_RESULT",
    ] {
        assert!(
            !output.contains(private),
            "subprocess leaked {private}: {output}"
        );
    }
}
