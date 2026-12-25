// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `--end-conversation-on-truncation` end to end.
//!
//! A truncated turn ends the conversation, so the remaining authored turns are
//! never dispatched. The unit tests cover the decision function, the counters
//! and the config resolution separately; this pins the flag -> engine path: the
//! server sees exactly one request when the flag is on and every authored turn
//! when it is off. Without it, a run that silently ignored the flag would still
//! complete with unchanged metrics and benchmark the wrong prompts.

use crate::common;
use common::*;

use serde_json::{Value, json};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Authored turns per conversation.
const TURNS: usize = 4;

fn conversation() -> Value {
    let turns: Vec<Value> = (0..TURNS)
        .map(|turn| json!({"text": format!("authored question number {turn}")}))
        .collect();
    json!({"session_id": "truncating", "turns": turns})
}

fn speed_bench_conversation() -> Value {
    let messages: Vec<Value> = (0..TURNS)
        .map(|turn| json!({"role": "user", "content": format!("authored question number {turn}")}))
        .collect();
    json!({
        "question_id": "00000000000000000000000000000001",
        "category": "coding",
        "messages": messages,
    })
}

/// Run one conversation against a server that truncates every reply, returning
/// the number of requests the server saw, the run result, and the run log (read
/// here, while the harness still owns the artifact directory).
///
/// The fixture server is a task on the test's own runtime while
/// `run_timeout` blocks the test thread on the `aiperf` child, so callers must
/// use a multi-thread runtime; on the default current-thread runtime the server
/// task is never polled, the first request is never answered, and the run
/// hangs until the harness timeout.
async fn run_case(flag: &str) -> (usize, RunResult, String) {
    run_case_with_finish_reason(flag, "length").await
}

async fn run_case_with_finish_reason(
    flag: &str,
    finish_reason: &'static str,
) -> (usize, RunResult, String) {
    run_case_with_format(flag, finish_reason, "multi_turn").await
}

async fn run_case_with_format(
    flag: &str,
    finish_reason: &'static str,
    format: &str,
) -> (usize, RunResult, String) {
    run_case_with_options(flag, finish_reason, format, None, false).await
}

async fn run_case_with_options(
    flag: &str,
    finish_reason: &'static str,
    format: &str,
    worker_groups: Option<u32>,
    warmup: bool,
) -> (usize, RunResult, String) {
    let calls = Arc::new(AtomicUsize::new(0));
    let server_calls = Arc::clone(&calls);
    let router = axum::Router::new().route(
        "/v1/chat/completions",
        axum::routing::post(move || {
            let calls = Arc::clone(&server_calls);
            async move {
                calls.fetch_add(1, Ordering::SeqCst);
                axum::Json(json!({
                    "id": "truncated-response",
                    "object": "chat.completion",
                    "model": "mock-model",
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": "cut off"},
                        "finish_reason": finish_reason,
                    }],
                    "usage": {"prompt_tokens": 8, "completion_tokens": 1, "total_tokens": 9},
                }))
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });

    let h = AIPerfHarness::new().await;
    let conversation_count = worker_groups.unwrap_or(1);
    let documents = (0..conversation_count)
        .map(|index| {
            let mut document = if format == "speed_bench_qualitative" {
                speed_bench_conversation()
            } else {
                conversation()
            };
            if format == "speed_bench_qualitative" {
                document["question_id"] = format!("{:032x}", index + 1).into();
            } else {
                document["session_id"] = format!("truncating-{index}").into();
            }
            document
        })
        .collect::<Vec<_>>();
    let input = write_jsonl(h.artifact_path(), "truncating.jsonl", &documents);
    let worker_limit = worker_groups.unwrap_or(1);
    let topology =
        worker_groups.map_or_else(String::new, |groups| format!(" --worker-groups {groups}"));
    let warmup = if warmup {
        " --warmup-request-count 1"
    } else {
        ""
    };
    let r = h.run_timeout(
        &format!(
            "--model {DEFAULT_MODEL} --url http://{address} --endpoint-type chat \
             --input-file {} --custom-dataset-type {format} --num-conversations {conversation_count} \
             --concurrency 1 --workers-max {worker_limit} --random-seed 42 --output-tokens-mean 4 \
             --export-level raw --ui simple --tokenizer builtin{topology}{warmup} {flag}",
            input.display()
        ),
        300,
    );
    server.abort();
    let log = run_log(&r);
    (calls.load(Ordering::SeqCst), r, log)
}

/// The report's truncation counters, the first raw record, and the run log,
/// so a wrong request count shows whether the option reached the run and what
/// the client recorded for the truncated reply.
fn run_log(r: &RunResult) -> String {
    let read = |pattern: &str| {
        r.artifacts
            .find_file(pattern)
            .and_then(|path| std::fs::read_to_string(path).ok())
            .unwrap_or_default()
    };
    let report_path = r.artifacts.dir.join("profile_export_aiperf.json");
    let report = if report_path.exists() {
        r.artifacts.json()
    } else {
        serde_json::Value::Null
    };
    let raw = std::fs::read_to_string(r.artifacts.dir.join("profile_export_raw.jsonl"))
        .unwrap_or_default();
    let profiling_raw = raw
        .lines()
        .find(|line| line.contains("\"benchmark_phase\":\"profiling\""))
        .unwrap_or_default();
    // The helper's harness owns and removes the temporary artifact directory
    // when it returns, so inspect the controller sidecar while it still exists.
    let distributed_run = std::fs::read_to_string(r.artifacts.dir.join("distributed-run.json"))
        .ok()
        .and_then(|body| serde_json::from_str::<Value>(&body).ok())
        .unwrap_or(Value::Null);
    // Every artifact line that names the option or its counters, to show
    // where the setting stops travelling.
    let mut mentions = String::new();
    let mut artifact_paths = String::new();
    let mut stack = vec![r.artifacts.dir.clone()];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir).into_iter().flatten().flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
                continue;
            }
            artifact_paths.push_str(&format!("{}\n", path.display()));
            let Ok(text) = std::fs::read_to_string(&path) else {
                continue;
            };
            for line in text.lines().filter(|line| line.contains("on_truncation")) {
                let start = line.find("on_truncation").unwrap_or(0).saturating_sub(120);
                let snippet: String = line
                    .get(start..)
                    .unwrap_or(line)
                    .chars()
                    .take(240)
                    .collect();
                mentions.push_str(&format!("{}: {snippet}\n", path.display()));
            }
        }
    }
    format!(
        "conversations_ended_on_truncation={} turns_skipped_on_truncation={}\n\
         distributed run routing: {} outcome: {}\n\
         exit code: {}\nsummary path: {}\nartifact paths:\n{artifact_paths}artifact mentions:\n{mentions}first raw record: {}\nrun log:\n{}\n\
         child stdout:\n{}\nchild stderr:\n{}",
        report["conversations_ended_on_truncation"],
        report["turns_skipped_on_truncation"],
        distributed_run["routing"],
        distributed_run["outcome"],
        r.exit_code,
        report_path.display(),
        profiling_raw,
        read("**/aiperf.log"),
        r.stdout,
        r.stderr
    )
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_truncated_turn_ends_the_conversation() {
    let (calls, r, log) = run_case("--end-conversation-on-truncation").await;
    assert!(r.success(), "multi-turn run failed: {}", r.stderr);
    assert_eq!(
        calls, 1,
        "the truncated first turn must end the conversation, so the server sees one request\n{}",
        log
    );
    assert!(
        log.contains("first raw record: {"),
        "the truncated turn must remain in the raw measurement artifact:\n{log}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn custom_speed_bench_default_ends_the_conversation() {
    let (calls, r, log) = run_case_with_format("", "length", "speed_bench_qualitative").await;
    assert!(r.success(), "custom SPEED-Bench run failed: {}", r.stderr);
    assert_eq!(calls, 1, "the loader default must reach execution\n{log}");
    assert!(
        log.contains("conversations_ended_on_truncation=1 turns_skipped_on_truncation=3"),
        "wrong merged counters:\n{log}"
    );
    assert!(
        log.contains(
            "end_conversation_on_truncation enabled (default for speed_bench_qualitative)"
        ),
        "missing loader-default info line:\n{log}"
    );
}

/// Real worker outcomes must cross the v9 lane and retire on the controller.
/// Warmup also truncates, but only the profiling conversations enter counters.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn distributed_truncation_retires_and_counts_only_profiling() {
    let (calls, r, log) =
        run_case_with_options("", "length", "speed_bench_qualitative", Some(2), true).await;
    assert!(r.success(), "distributed run failed:\n{log}");
    assert_eq!(
        calls, 3,
        "one global warmup and one profiling request per worker group expected\n{log}"
    );
    assert!(
        log.contains("distributed run routing: \"controller_owned\" outcome: \"completed\""),
        "distributed-run.json must record the completed controller-owned run:\n{log}"
    );
    assert!(
        log.contains("conversations_ended_on_truncation=2 turns_skipped_on_truncation=6"),
        "warmup must not inflate the merged profiling counters:\n{log}"
    );
    assert!(
        log.contains("first raw record: {"),
        "the truncated turn must remain measured:\n{log}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn explicit_false_overrides_the_custom_speed_bench_default() {
    let (calls, r, log) = run_case_with_format(
        "--no-end-conversation-on-truncation",
        "length",
        "speed_bench_qualitative",
    )
    .await;
    assert!(r.success(), "custom SPEED-Bench run failed: {}", r.stderr);
    assert_eq!(
        calls, TURNS,
        "explicit false must stay authoritative\n{log}"
    );
}

/// Chat/completions recognize only the literal `length` finish reason. A
/// non-conformant `max_tokens` spelling is not the oracle's truncation signal.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn max_tokens_finish_reason_does_not_end_the_conversation() {
    let (calls, r, log) =
        run_case_with_finish_reason("--end-conversation-on-truncation", "max_tokens").await;
    assert!(r.success(), "multi-turn run failed: {}", r.stderr);
    assert_eq!(
        calls, TURNS,
        "finish_reason=max_tokens must not be normalized into the chat truncation signal\n{}",
        log
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn without_the_flag_every_authored_turn_is_sent() {
    let (calls, r, log) = run_case("--no-end-conversation-on-truncation").await;
    assert!(r.success(), "multi-turn run failed: {}", r.stderr);
    assert_eq!(
        calls, TURNS,
        "without the flag a truncated turn must not end the conversation\n{}",
        log
    );
}
