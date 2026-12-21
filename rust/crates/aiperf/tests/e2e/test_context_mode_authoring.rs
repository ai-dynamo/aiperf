// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Row-authored `assistant_responses` decides what a later turn's request body
//! carries.
//!
//! A Mooncake `messages` session defaults to `recorded`, so each turn is
//! replayed verbatim. Marking every row `assistant_responses: "live"` stamps
//! the session `deltas_without_responses`, threading the reply the server
//! actually produced into the next request. An authored `--context-mode` must
//! agree with the row-derived mode; a conflict fails the run instead of
//! silently overriding the rows. Each arm asserts the raw per-record bodies,
//! because the whole observable effect of the mode is the shape of the second
//! request.

use crate::common;
use common::*;

use aiperf_mock_server::config::MockServerConfig;

/// Two turns of one Mooncake session, each authoring only its own message and
/// no `assistant_responses` key: the recorded default.
fn trace(path: &std::path::Path) -> String {
    write_jsonl(
        path,
        "mooncake_two_turn.jsonl",
        &[
            serde_json::json!({
                "session_id": "ctx",
                "messages": [{"role": "user", "content": "first question"}],
                "output_length": 4
            }),
            serde_json::json!({
                "session_id": "ctx",
                "messages": [{"role": "user", "content": "second question"}],
                "output_length": 4
            }),
        ],
    )
    .display()
    .to_string()
}

/// The same session with every row marked `assistant_responses: "live"`.
fn live_trace(path: &std::path::Path) -> String {
    write_jsonl(
        path,
        "mooncake_two_turn_live.jsonl",
        &[
            serde_json::json!({
                "session_id": "ctx",
                "assistant_responses": "live",
                "messages": [{"role": "user", "content": "first question"}],
                "output_length": 4
            }),
            serde_json::json!({
                "session_id": "ctx",
                "assistant_responses": "live",
                "messages": [{"role": "user", "content": "second question"}],
                "output_length": 4
            }),
        ],
    )
    .display()
    .to_string()
}

fn profile(h: &AIPerfHarness, input: &str, extra: &str, artifact_subdir: &str) -> RunResult {
    let artifact_dir = h.artifact_path().join(artifact_subdir);
    h.run_timeout_in_artifact_dir(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
             --input-file {input} --custom-dataset-type mooncake_trace \
             --concurrency 1 --request-count 2 --export-level raw \
             --ui simple --tokenizer builtin {extra}",
            h.mock.url
        ),
        300,
        &artifact_dir,
    )
}

fn run(
    h: &AIPerfHarness,
    input: &str,
    extra: &str,
    artifact_subdir: &str,
) -> Vec<serde_json::Value> {
    let result = profile(h, input, extra, artifact_subdir);
    assert!(
        result.success(),
        "profile failed ({extra}):\nstdout:\n{}\nstderr:\n{}",
        result.stdout,
        result.stderr
    );
    let mut records = result.artifacts.raw_records();
    records.sort_by_key(|record| {
        record["metadata"]["turn_index"]
            .as_u64()
            .unwrap_or_else(|| panic!("raw record carries no turn index: {record}"))
    });
    assert_eq!(records.len(), 2, "expected both turns ({extra})");
    records
}

/// The authored roles of a request body, in order.
fn roles(record: &serde_json::Value) -> Vec<String> {
    record["payload"]["messages"]
        .as_array()
        .expect("a chat body carries a messages array")
        .iter()
        .map(|message| message["role"].as_str().unwrap_or_default().to_string())
        .collect()
}

/// Assert the second request of a live session carries the first turn, the
/// reply the server actually produced, then the second turn.
fn assert_live_second_request(records: &[serde_json::Value]) {
    assert_eq!(roles(&records[1]), vec!["user", "assistant", "user"]);
    assert_eq!(
        records[1]["payload"]["messages"][0]["content"],
        serde_json::json!("first question")
    );
    assert_eq!(
        records[1]["payload"]["messages"][2]["content"],
        serde_json::json!("second question")
    );

    // The spliced assistant turn is the live response, not anything authored:
    // the trace carries no assistant content at all.
    let spliced = records[1]["payload"]["messages"][1]["content"]
        .as_str()
        .expect("the spliced assistant turn carries text");
    assert!(
        !spliced.is_empty(),
        "the spliced turn must carry the generated reply"
    );
}

#[tokio::test]
async fn responses_session_grouped_single_turn_rows_do_not_chain() {
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        request_capture_capacity: 8,
        ..MockServerConfig::default()
    })
    .await;
    let input = write_jsonl(
        h.artifact_path(),
        "responses_isolated.jsonl",
        &[
            serde_json::json!({"session_id": "isolated", "text": "first question"}),
            serde_json::json!({"session_id": "isolated", "text": "second question"}),
            serde_json::json!({"session_id": "isolated", "text": "third question"}),
        ],
    );
    let result = h.run(&format!(
        "--model isolation-test-model --url {} --endpoint-type responses \
         --input-file {} --custom-dataset-type single_turn --concurrency 1 \
         --request-count 3 --extra-inputs store:true --use-server-token-count \
         --osl 4 --export-level raw --ui none --tokenizer builtin",
        h.mock.url,
        input.display(),
    ));
    let mut records = result.artifacts.raw_records();
    records.sort_by_key(|record| record["metadata"]["turn_index"].as_u64());
    assert_eq!(records.len(), 3, "all three rows must be accounted for");
    let failures: Vec<_> = records
        .iter()
        .filter(|record| !record["error"].is_null())
        .collect();
    let captures: Vec<_> = h
        .mock
        .state
        .request_captures()
        .into_iter()
        .filter(|capture| capture.route == "/v1/responses")
        .collect();
    assert!(
        result.success() && failures.is_empty() && captures.len() == 3,
        "isolated rows must succeed independently: posts={}, failures={failures:?}, stdout={}, stderr={}",
        captures.len(),
        result.stdout,
        result.stderr,
    );
    for (index, capture) in captures.iter().enumerate() {
        let body: serde_json::Value = serde_json::from_slice(&capture.body).unwrap();
        assert!(body.get("previous_response_id").is_none(), "{body}");
        let input = body["input"].as_array().expect("Responses input array");
        assert_eq!(input.len(), 1, "no prior input or live assistant: {body}");
        assert_eq!(input[0]["role"], "user");
        assert_eq!(
            input[0]["content"],
            ["first question", "second question", "third question"][index]
        );
        assert_eq!(records[index]["payload"], body);
    }
}

#[tokio::test]
async fn responses_authored_context_controls_chaining_on_centralized_dispatch() {
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        request_capture_capacity: 16,
        ..MockServerConfig::default()
    })
    .await;
    let input = write_jsonl(
        h.artifact_path(),
        "responses_context_modes.jsonl",
        &[
            serde_json::json!({"session_id": "ctx", "text": "first question"}),
            serde_json::json!({"session_id": "ctx", "text": "second question"}),
        ],
    );
    // A plain model keeps the live-history control independent of the
    // separate reasoning-first/multi-item Responses capture defect.
    for mode in [
        "message_array_with_responses",
        "deltas_with_responses",
        "deltas_without_responses",
    ] {
        h.mock.state.clear_request_captures();
        let result = h.run_in(
            &format!(
                "--model isolation-test-model --url {} --endpoint-type responses \
                 --input-file {} --custom-dataset-type single_turn --context-mode {mode} \
                 --concurrency 1 --max-workers 2 --dispatch centralized --request-count 2 \
                 --extra-inputs store:true --use-server-token-count --osl 4 \
                 --export-level raw --ui none --tokenizer builtin",
                h.mock.url,
                input.display(),
            ),
            mode,
        );
        let records = result.artifacts.raw_records();
        assert!(result.success(), "{mode}: {}", result.stderr);
        assert_eq!(records.len(), 2);
        assert!(
            records.iter().all(|record| record["error"].is_null()),
            "{mode}: {records:?}"
        );
        let captures: Vec<_> = h
            .mock
            .state
            .request_captures()
            .into_iter()
            .filter(|capture| capture.route == "/v1/responses")
            .collect();
        assert_eq!(captures.len(), 2, "{mode}");
        let first: serde_json::Value = serde_json::from_slice(&captures[0].body).unwrap();
        let second: serde_json::Value = serde_json::from_slice(&captures[1].body).unwrap();
        assert!(first.get("previous_response_id").is_none());
        assert_eq!(
            second.get("previous_response_id").is_some(),
            mode == "deltas_without_responses",
            "{mode}: {second}"
        );
        let input = second["input"].as_array().unwrap();
        assert_eq!(
            input.len(),
            if mode == "deltas_with_responses" {
                2
            } else {
                1
            },
            "{mode}: {second}"
        );
        assert!(input.iter().all(|item| item["role"] == "user"));
    }
}

#[tokio::test]
async fn recorded_mooncake_rows_replay_verbatim_by_default() {
    let h = AIPerfHarness::new().await;
    let input = trace(h.artifact_path());

    // Rows without `assistant_responses` default to recorded: the second
    // request carries only its own authored message.
    let derived = run(&h, &input, "", "derived");
    assert_eq!(roles(&derived[1]), vec!["user"]);
    assert_eq!(
        derived[1]["payload"]["messages"][0]["content"],
        serde_json::json!("second question")
    );
}

#[tokio::test]
async fn live_assistant_responses_thread_replies_into_later_turns() {
    let h = AIPerfHarness::new().await;
    let input = live_trace(h.artifact_path());

    // Row-authored live mode stamps the session without any --context-mode.
    let row_authored = run(&h, &input, "", "row-authored");
    assert_live_second_request(&row_authored);

    // An authored --context-mode that matches the row intent stays legal.
    let matching = run(
        &h,
        &input,
        "--context-mode deltas_without_responses",
        "matching",
    );
    assert_live_second_request(&matching);
}

#[tokio::test]
async fn live_mooncake_tool_result_uses_captured_call_id_on_second_request() {
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        tool_call_rate: 1.0,
        random_seed: Some(7),
        request_capture_capacity: 8,
        ..MockServerConfig::default()
    })
    .await;
    let input = write_jsonl(
        h.artifact_path(),
        "mooncake_stale_tool_result.jsonl",
        &[
            serde_json::json!({
                "session_id": "ctx",
                "assistant_responses": "live",
                "messages": [{"role": "user", "content": "weather?"}],
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "schema".repeat(512),
                        "parameters": {"type": "object"}
                    }
                }],
                "output_length": 4
            }),
            serde_json::json!({
                "session_id": "ctx",
                "assistant_responses": "live",
                "messages": [{
                    "role": "tool",
                    "tool_call_id": "call_stale",
                    "content": "{\"temp\":72}"
                }],
                "output_length": 4
            }),
        ],
    );
    let result = profile(&h, &input.display().to_string(), "", "remapped-tool-result");
    assert!(
        result.success(),
        "live result remap failed:\nstdout:\n{}\nstderr:\n{}",
        result.stdout,
        result.stderr
    );
    let captures: Vec<_> = h
        .mock
        .state
        .request_captures()
        .into_iter()
        .filter(|capture| capture.route == "/v1/chat/completions")
        .collect();
    assert_eq!(
        captures.len(),
        2,
        "both requests must reach the mock: {captures:?}"
    );
    let records = result.artifacts.raw_records();
    let first = records
        .iter()
        .find(|record| record["metadata"]["turn_index"] == 0)
        .expect("first raw request and response");
    let live_id = first["responses"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|response| response["packets"].as_array().into_iter().flatten())
        .filter_map(|packet| packet["value"].as_str())
        .filter_map(|value| serde_json::from_str::<serde_json::Value>(value).ok())
        .find_map(|frame| {
            frame["choices"][0]["delta"]["tool_calls"][0]["id"]
                .as_str()
                .map(str::to_owned)
        })
        .expect("mock streamed a tool call ID");
    let sent: serde_json::Value = serde_json::from_slice(&captures[1].body).unwrap();
    assert_eq!(sent["messages"][1]["tool_calls"][0]["id"], live_id);
    assert_eq!(sent["messages"][2]["tool_call_id"], live_id);
    assert_eq!(sent["tools"][0]["function"]["name"], "get_weather");
    assert_eq!(
        sent["tools"][0]["function"]["description"]
            .as_str()
            .unwrap()
            .len(),
        3072
    );
    assert_ne!(live_id, "call_stale");
    let second = records
        .iter()
        .find(|record| record["metadata"]["turn_index"] == 1)
        .expect("second raw request");
    assert_eq!(second["payload"]["messages"][2]["tool_call_id"], live_id);
}

#[tokio::test]
async fn live_mooncake_first_system_merges_host_prompt_with_nonleading_role_key() {
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        tool_call_rate: 1.0,
        random_seed: Some(7),
        request_capture_capacity: 8,
        ..MockServerConfig::default()
    })
    .await;
    let authored_system = serde_json::json!({"content": "trace policy", "role": "system"});
    assert!(
        serde_json::to_string(&authored_system)
            .unwrap()
            .starts_with("{\"content\":")
    );
    let input = write_jsonl(
        h.artifact_path(),
        "mooncake_live_system_history.jsonl",
        &[
            serde_json::json!({
                "session_id": "ctx",
                "assistant_responses": "live",
                "messages": [
                    authored_system,
                    {"role": "user", "content": "weather?"}
                ],
                "output_length": 4
            }),
            serde_json::json!({
                "session_id": "ctx",
                "assistant_responses": "live",
                "messages": [{"role": "tool", "tool_call_id": "recorded", "content": "72"}],
                "output_length": 4
            }),
        ],
    );
    let result = profile(
        &h,
        &input.display().to_string(),
        "--system-prompt 'host policy'",
        "system-history",
    );
    assert!(
        result.success(),
        "system history run failed: {}",
        result.stderr
    );
    let captures: Vec<_> = h
        .mock
        .state
        .request_captures()
        .into_iter()
        .filter(|capture| capture.route == "/v1/chat/completions")
        .collect();
    assert_eq!(captures.len(), 2);
    for capture in &captures {
        let sent: serde_json::Value = serde_json::from_slice(&capture.body).unwrap();
        let messages = sent["messages"].as_array().unwrap();
        assert_eq!(
            messages
                .iter()
                .filter(|message| message["role"] == "system")
                .count(),
            1,
            "host and authored system prompts must merge: {sent}"
        );
        assert_eq!(messages[0]["content"], "host policy\n\ntrace policy");
    }
    let records = result.artifacts.raw_records();
    let second = records
        .iter()
        .find(|record| record["metadata"]["turn_index"] == 1)
        .expect("second raw request");
    assert_eq!(
        second["payload"]["messages"][0]["content"],
        "host policy\n\ntrace policy"
    );
}

#[tokio::test]
async fn live_mooncake_divergent_result_batch_stops_before_dispatch() {
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        tool_call_rate: 1.0,
        random_seed: Some(7),
        request_capture_capacity: 8,
        ..MockServerConfig::default()
    })
    .await;
    let input = write_jsonl(
        h.artifact_path(),
        "mooncake_divergent_tool_results.jsonl",
        &[
            serde_json::json!({
                "session_id": "ctx",
                "assistant_responses": "live",
                "messages": [{"role": "user", "content": "weather?"}],
                "output_length": 4
            }),
            serde_json::json!({
                "session_id": "ctx",
                "assistant_responses": "live",
                "messages": [
                    {"role": "tool", "tool_call_id": "recorded_a", "content": "one"},
                    {"role": "tool", "tool_call_id": "recorded_b", "content": "two"}
                ],
                "output_length": 4
            }),
        ],
    );
    let result = profile(
        &h,
        &input.display().to_string(),
        "",
        "divergent-tool-results",
    );
    assert!(!result.success(), "divergent batch unexpectedly succeeded");
    assert!(
        result.stdout.contains(
            "tool-call divergence at turn 1: authored result count differs from captured call count"
        ),
        "unexpected error: {}",
        result.stderr
    );
    let captures: Vec<_> = h
        .mock
        .state
        .request_captures()
        .into_iter()
        .filter(|capture| capture.route == "/v1/chat/completions")
        .collect();
    assert_eq!(
        captures.len(),
        1,
        "divergent result reached the wire: {captures:?}"
    );
    let records = result.artifacts.raw_records();
    assert!(
        records
            .iter()
            .all(|record| record["metadata"]["turn_index"] != 1),
        "rejected second request appeared in raw output: {records:?}"
    );
}

fn assert_live_responses_tool_refusal(stdout: &str, stderr: &str) {
    // Profile diagnostics belong to stdout; stderr is still checked for panics.
    assert!(
        stdout.contains(
            "tool-call divergence at turn 0: Mooncake live tool-call remap supports Chat only"
        ),
        "stdout: {stdout}\nstderr: {stderr}"
    );
    for stream in [stdout, stderr] {
        assert!(!stream.contains("panicked at"), "{stream}");
    }
}

#[test]
fn live_responses_tool_refusal_assertion_rejects_missing_or_wrong_stream_diagnostic() {
    let diagnostic =
        "tool-call divergence at turn 0: Mooncake live tool-call remap supports Chat only";
    assert_live_responses_tool_refusal(diagnostic, "Starting AIPerf System");
    for (stdout, stderr) in [("", ""), ("", diagnostic), ("unrelated error", "")] {
        assert!(
            std::panic::catch_unwind(|| assert_live_responses_tool_refusal(stdout, stderr))
                .is_err()
        );
    }
    for (stdout, stderr) in [
        (format!("{diagnostic}\npanicked at"), String::new()),
        (diagnostic.to_owned(), "panicked at".to_owned()),
    ] {
        assert!(
            std::panic::catch_unwind(|| assert_live_responses_tool_refusal(&stdout, &stderr))
                .is_err()
        );
    }
}

#[tokio::test]
async fn live_mooncake_extra_tools_responses_refuses_in_first_or_later_row() {
    for tool_row in [0, 1] {
        let h = AIPerfHarness::new_with(MockServerConfig {
            fast: true,
            no_tokenizer: true,
            request_capture_capacity: 8,
            ..MockServerConfig::default()
        })
        .await;
        let mut rows = [
            serde_json::json!({"session_id":"ctx", "assistant_responses":"live", "messages":[{"role":"user", "content":"first"}], "output_length":4}),
            serde_json::json!({"session_id":"ctx", "assistant_responses":"live", "messages":[{"role":"user", "content":"second"}], "output_length":4}),
        ];
        rows[tool_row]["extra"] = serde_json::json!({"tools":[{"type":"function", "name":"echo"}]});
        let input = write_jsonl(h.artifact_path(), "live_extra_tools.jsonl", &rows);
        let result = h.run_timeout_in_artifact_dir(
            &format!(
                "--model {DEFAULT_MODEL} --url {} --endpoint-type responses --streaming \
             --input-file {} --custom-dataset-type mooncake_trace \
             --concurrency 1 --request-count 2 --export-level raw --ui simple --tokenizer builtin",
                h.mock.url,
                input.display()
            ),
            60,
            &h.artifact_path().join("extra-tool-refusal"),
        );
        assert!(!result.success(), "tool_row={tool_row}");
        assert_live_responses_tool_refusal(&result.stdout, &result.stderr);
        assert!(
            h.mock
                .state
                .request_captures()
                .iter()
                .all(|capture| !capture.route.starts_with("/v1/")),
            "tool_row={tool_row}: refusal must precede all model traffic"
        );
        assert!(result.artifacts.raw_records().is_empty());
    }
}

#[tokio::test]
async fn live_mooncake_tool_bearing_responses_refuses_without_model_traffic() {
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        request_capture_capacity: 8,
        ..MockServerConfig::default()
    })
    .await;
    // A later row's tools must reject the whole session before the first call.
    let input = write_jsonl(h.artifact_path(), "live_with_tools.jsonl", &[
        serde_json::json!({"session_id":"ctx", "assistant_responses":"live", "messages":[{"role":"user", "content":"first"}], "output_length":4}),
        serde_json::json!({"session_id":"ctx", "assistant_responses":"live", "messages":[{"role":"user", "content":"second"}], "tools":[{"type":"function", "function":{"name":"echo", "parameters":{"type":"object"}}}], "output_length":4}),
    ]).display().to_string();
    let result = h.run_timeout_in_artifact_dir(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type responses --streaming \
             --input-file {input} --custom-dataset-type mooncake_trace \
             --concurrency 1 --request-count 2 --export-level raw \
             --ui simple --tokenizer builtin",
            h.mock.url
        ),
        300,
        &h.artifact_path().join("non-chat-refusal"),
    );
    assert!(
        !result.success(),
        "non-Chat live replay unexpectedly succeeded"
    );
    assert!(
        result.stdout.contains(
            "tool-call divergence at turn 0: Mooncake live tool-call remap supports Chat only"
        ),
        "unexpected error: {}",
        result.stderr
    );
    let captures: Vec<_> = h
        .mock
        .state
        .request_captures()
        .into_iter()
        .filter(|capture| capture.route.starts_with("/v1/"))
        .collect();
    assert!(
        captures.is_empty(),
        "refused endpoint received model traffic: {captures:?}"
    );
    assert!(
        result.artifacts.raw_records().is_empty(),
        "refused endpoint emitted raw model records"
    );
}

#[tokio::test]
async fn conflicting_context_mode_fails_the_run() {
    let h = AIPerfHarness::new().await;

    // Recorded rows derive message_array_with_responses; authoring the live
    // assembly mode over them is rejected instead of silently winning.
    let recorded = profile(
        &h,
        &trace(h.artifact_path()),
        "--context-mode deltas_without_responses",
        "conflict-recorded",
    );
    assert!(
        !recorded.success(),
        "a conflicting --context-mode must fail the run:\nstdout:\n{}\nstderr:\n{}",
        recorded.stdout,
        recorded.stderr
    );
    assert!(
        recorded.stdout.contains(
            "requires context mode message_array_with_responses, which conflicts with the authored context mode deltas_without_responses"
        ),
        "unexpected stdout:\n{}",
        recorded.stdout
    );

    // The inverse conflict is rejected too.
    let live = profile(
        &h,
        &live_trace(h.artifact_path()),
        "--context-mode message_array_with_responses",
        "conflict-live",
    );
    assert!(
        !live.success(),
        "a conflicting --context-mode must fail the run:\nstdout:\n{}\nstderr:\n{}",
        live.stdout,
        live.stderr
    );
    assert!(
        live.stdout.contains(
            "requires context mode deltas_without_responses, which conflicts with the authored context mode message_array_with_responses"
        ),
        "unexpected stdout:\n{}",
        live.stdout
    );
}

/// One simulated (`--dry-run`) graph run of `rows`, returning each request's
/// `(payload, input length, completion tokens)` in turn order.
fn graph_dry_run(
    h: &AIPerfHarness,
    name: &str,
    rows: &[serde_json::Value],
) -> Vec<(serde_json::Value, Option<i64>, i64)> {
    let input = write_jsonl(h.artifact_path(), &format!("{name}.dag.jsonl"), rows);
    let turns = rows[0]["turns"].as_array().unwrap().len();
    let result = h.run_timeout_in_artifact_dir(
        &format!(
            "--dry-run --replay-engine graph --model {DEFAULT_MODEL} --url {} \
             --endpoint-type chat --input-file {} --custom-dataset-type dag_jsonl \
             --request-count {turns} --concurrency 1 --tokenizer builtin \
             --export-level raw --ui none",
            h.mock.url,
            input.display()
        ),
        120,
        &h.artifact_path().join(name),
    );
    assert!(result.success(), "{name}: {}", result.output());
    let rows = result.artifacts.jsonl();
    let mut records = result
        .artifacts
        .raw_records()
        .into_iter()
        .map(|record| {
            let request = record["metadata"]["x_request_id"].clone();
            let row = rows
                .iter()
                .find(|row| row["metadata"]["x_request_id"] == request)
                .unwrap_or_else(|| panic!("{name}: no record row for {request}"));
            let input_length = row["metrics"]
                .get("input_sequence_length")
                .and_then(|metric| metric["value"].as_i64());
            let completion_tokens = row["metrics"]["usage_completion_tokens"]["value"]
                .as_i64()
                .unwrap_or_else(|| panic!("usage_completion_tokens in {row:#}"));
            (
                record["metadata"]["turn_index"].as_u64().unwrap(),
                (record["payload"].clone(), input_length, completion_tokens),
            )
        })
        .collect::<Vec<_>>();
    records.sort_by_key(|(turn, _)| *turn);
    assert_eq!(records.len(), turns, "{name}");
    records.into_iter().map(|(_, record)| record).collect()
}

/// The live-reply modes on the graph engine. `deltas_without_responses`
/// carries a turn-0 `tools` array to every later request (oracle
/// `BaseEndpoint._latest_turn_attr`), and a request's input length is its
/// whole prompt: authored history, tools and the captured token count of
/// every spliced live reply. `message_array_without_responses` snapshots of
/// the same history send the same bodies and lengths: each snapshot's
/// extension follows the previous turn's live reply.
#[tokio::test]
async fn graph_live_reply_modes_send_and_count_the_whole_prompt() {
    let h = AIPerfHarness::new().await;
    let user = |text: &str| serde_json::json!({"role": "user", "content": text});
    let tools = serde_json::json!([{"type": "function", "function": {
        "name": "lookup", "parameters": {"type": "object"}}}]);
    let live = graph_dry_run(
        &h,
        "live",
        &[serde_json::json!({"session_id": "live", "turns": [
            {"messages": [user("alpha question")], "tools": tools, "max_tokens": 6},
            {"messages": [user("beta follow-up")], "max_tokens": 6},
            {"messages": [user("gamma final turn")], "max_tokens": 6}
        ]})],
    );
    let snapshots = graph_dry_run(
        &h,
        "snapshots",
        &[serde_json::json!({"session_id": "live",
            "context_mode": "message_array_without_responses", "turns": [
            {"messages": [user("alpha question")], "tools": tools, "max_tokens": 6},
            {"messages": [user("alpha question"), user("beta follow-up")],
             "tools": tools, "max_tokens": 6},
            {"messages": [user("alpha question"), user("beta follow-up"),
                          user("gamma final turn")], "tools": tools, "max_tokens": 6}
        ]})],
    );
    let history = graph_dry_run(
        &h,
        "history",
        &[serde_json::json!({"session_id": "history", "turns": [
            {"messages": [user("alpha question"), user("beta follow-up")],
             "tools": tools, "max_tokens": 6}
        ]})],
    );
    for (turn, (payload, _, _)) in live.iter().enumerate() {
        assert_eq!(payload["tools"], tools, "turn {turn}: {payload:#}");
        let roles = payload["messages"]
            .as_array()
            .unwrap()
            .iter()
            .map(|message| message["role"].as_str().unwrap())
            .collect::<Vec<_>>();
        let expected = ["user", "assistant", "user", "assistant", "user"];
        assert_eq!(roles, expected[..2 * turn + 1], "turn {turn}: {payload:#}");
        let replies: Vec<&serde_json::Value> = payload["messages"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|message| message["role"] == "assistant")
            .collect();
        assert_eq!(replies.len(), turn, "turn {turn}: {payload:#}");
        assert!(
            replies.iter().all(|message| message["content"] == "xxxxxx"),
            "turn {turn} must splice the exact six-token dry-run reply: {payload:#}"
        );
    }
    // The snapshot conversation sends the delta conversation's bodies.
    for (turn, ((snapshot, snapshot_length, _), (delta, delta_length, _))) in
        snapshots.iter().zip(&live).enumerate()
    {
        assert_eq!(snapshot, delta, "turn {turn}");
        assert_eq!(snapshot_length, delta_length, "turn {turn}");
    }
    // Turn 1 sends turn 0's history and tools plus turn 0's live reply.
    let (_, history_length, _) = history[0];
    let history_length = history_length.expect("measurable authored history");
    let (_, _, reply_tokens) = live[0];
    assert!(reply_tokens > 0);
    assert_eq!(live[1].1, Some(history_length + reply_tokens));
    assert!(live[2].1 > live[1].1.map(|length| length + live[1].2));
}

/// Dry-run measurement preserves a textless turn's absent ISL through later
/// cumulative turns. Snapshot accounting is different: its complete current
/// array supplies the count, so a known current snapshot remains measurable
/// even when the previous snapshot was textless.
#[tokio::test]
async fn graph_textless_history_stays_absent_and_snapshots_use_current_counts() {
    let h = AIPerfHarness::new().await;
    let image = || {
        serde_json::json!({"role":"user","content":[{
            "type":"input_image","image_url":"https://example.invalid/image.png"
        }]})
    };
    let user = |text: &str| serde_json::json!({"role":"user","content":text});
    let unknown = graph_dry_run(
        &h,
        "textless-history",
        &[serde_json::json!({"session_id":"textless",
            "context_mode":"deltas_with_responses","turns":[
            {"messages":[image()]},
            {"messages":[user("known follow-up")]},
            {"messages":[image()]}
        ]})],
    );
    assert_eq!(unknown.len(), 3);
    assert!(
        unknown
            .iter()
            .all(|(_, input_length, _)| input_length.is_none()),
        "textless cumulative history became a zero or partial measurement: {unknown:#?}"
    );

    let second = vec![image(), user("known follow-up")];
    let snapshots = graph_dry_run(
        &h,
        "textless-snapshots",
        &[serde_json::json!({"session_id":"snapshots",
            "context_mode":"message_array_without_responses","turns":[
            {"messages":[image()]},
            {"messages":second.clone()}
        ]})],
    );
    let current = graph_dry_run(
        &h,
        "current-snapshot",
        &[serde_json::json!({"session_id":"current",
            "context_mode":"message_array_without_responses","turns":[
            {"messages":second}
        ]})],
    );
    assert_eq!(snapshots[0].1, None);
    assert!(current[0].1.is_some());
    // Runtime accounting adds the first turn's captured live reply to the
    // current snapshot's complete authored count.
    assert_eq!(snapshots[1].1, Some(current[0].1.unwrap() + snapshots[0].2));
}

/// Real graph CLI requests, not a simulated lowering sink: each
/// `message_array_with_responses` turn carries only its own array, tools and
/// system message. No generated reply or earlier turn leaks into the next body.
#[tokio::test]
async fn graph_message_array_requests_isolate_each_turns_array_tools_and_system() {
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        request_capture_capacity: 8,
        ..MockServerConfig::default()
    })
    .await;
    let system = |text: &str| serde_json::json!({"role":"system","content":text});
    let user = |text: &str| serde_json::json!({"role":"user","content":text});
    let assistant = |text: &str| serde_json::json!({"role":"assistant","content":text});
    let tools = |name: &str| {
        serde_json::json!([{"type":"function","function":{
            "name":name,"parameters":{"type":"object"}
        }}])
    };
    let input = write_jsonl(
        h.artifact_path(),
        "isolated-arrays.dag.jsonl",
        &[serde_json::json!({
            "session_id":"isolated",
            "context_mode":"message_array_with_responses",
            "turns":[
                {"messages":[system("first system"),user("first user")],"tools":tools("first_tool")},
                {"messages":[system("second system"),assistant("recorded answer"),user("second user")],
                 "tools":tools("second_tool")},
                {"messages":[user("fresh user")]}
            ]
        })],
    );
    let result = h.run_timeout(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming false \
             --input-file {} --custom-dataset-type dag_jsonl --num-conversations 1 \
             --concurrency 1 --workers-max 1 --tokenizer builtin \
             --export-level raw --ui none",
            h.mock.url,
            input.display()
        ),
        300,
    );
    assert!(result.success(), "{}", result.output());
    let captures = h.mock.state.request_captures();
    let bodies: Vec<serde_json::Value> = captures
        .iter()
        .filter(|capture| capture.route.ends_with("/chat/completions"))
        .map(|capture| serde_json::from_slice(&capture.body).unwrap())
        .collect();
    assert_eq!(bodies.len(), 3, "{bodies:#?}");
    let roles = |body: &serde_json::Value| {
        body["messages"]
            .as_array()
            .unwrap()
            .iter()
            .map(|message| message["role"].as_str().unwrap().to_owned())
            .collect::<Vec<String>>()
    };
    assert_eq!(roles(&bodies[0]), ["system", "user"]);
    assert_eq!(roles(&bodies[1]), ["system", "assistant", "user"]);
    assert_eq!(roles(&bodies[2]), ["user"]);
    assert_eq!(bodies[0]["tools"], tools("first_tool"));
    assert_eq!(bodies[1]["tools"], tools("second_tool"));
    assert!(bodies[2].get("tools").is_none(), "{}", bodies[2]);
    assert_eq!(bodies[0]["messages"][0]["content"], "first system");
    assert_eq!(bodies[1]["messages"][0]["content"], "second system");
    assert_eq!(bodies[1]["messages"][1]["content"], "recorded answer");
    assert_eq!(bodies[2]["messages"][0]["content"], "fresh user");
}
