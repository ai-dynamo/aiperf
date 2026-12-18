// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use crate::common;
use common::*;

// A duration bound reached mid-trace truncates the remaining chain of an
// already-admitted DAG trace instead of letting it ride the root's batched
// budget to completion. The refusal is not a node failure: the graph path
// defaults to abort-on-failure, so a truncated chain must still drain and the
// run must still succeed.

use serde_json::{Value, json};

/// Authored inter-turn delay, in milliseconds, on each continuation turn. Each
/// hop therefore starts one full second after the previous one returns.
const TURN_DELAY_MS: f64 = 1000.0;

/// The chain, in issue order. Five hops one second apart span ~4s of wall time.
const TURN_CONTENTS: [&str; 5] = ["hop zero", "hop one", "hop two", "hop three", "hop four"];

/// Phase duration, in seconds. Hops start at roughly t=0s, 1s, 2s, 3s, 4s, so
/// the first three are inside the bound and the fourth is the first refused,
/// with half a second of margin on either side.
const BENCHMARK_DURATION_S: f64 = 2.5;

/// Hops expected to reach the server before the bound truncates the chain.
const EXPECTED_DISPATCHED_HOPS: usize = 3;

/// Long enough that the phase's post-deadline cancellation never preempts the
/// refused hop: the chain must truncate because the stop condition refused it,
/// not because the trace context was aborted out from under it.
const GRACE_PERIOD_S: f64 = 30.0;

fn turn(content: &str, delay_ms: Option<f64>) -> Value {
    let mut turn = json!({
        "model": DEFAULT_MODEL,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": 4,
    });
    if let Some(delay_ms) = delay_ms {
        turn["delay"] = json!(delay_ms);
    }
    turn
}

fn chained_trace(h: &AIPerfHarness) -> String {
    let turns: Vec<Value> = TURN_CONTENTS
        .iter()
        .enumerate()
        .map(|(index, content)| turn(content, (index > 0).then_some(TURN_DELAY_MS)))
        .collect();
    let session = json!({ "session_id": "chain", "turns": turns });
    write_jsonl(h.artifact_path(), "chain.dag.jsonl", &[session])
        .display()
        .to_string()
}

/// The user content of each raw record, in issue order.
fn dispatched_contents(r: &RunResult) -> Vec<String> {
    let mut records = r.artifacts.raw_records();
    records.sort_by_key(|record| {
        record["start_perf_ns"]
            .as_i64()
            .unwrap_or_else(|| panic!("record has no start_perf_ns: {record}"))
    });
    records
        .iter()
        .map(|record| {
            let messages = &record["payload"]["messages"];
            let last = messages
                .as_array()
                .and_then(|m| m.last())
                .unwrap_or_else(|| panic!("record has no messages: {record}"));
            last["content"]
                .as_str()
                .unwrap_or_else(|| panic!("record message has no content: {record}"))
                .to_string()
        })
        .collect()
}

#[tokio::test]
async fn request_count_truncates_a_dag_chain_at_the_wire_cap() {
    let h = AIPerfHarness::new().await;
    let trace = chained_trace(&h);
    let r = h.run_timeout(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
             --input-file {trace} --custom-dataset-type dag_jsonl \
             --request-count 3 --concurrency 1 \
             --export-level raw --ui none",
            h.mock.url
        ),
        120,
    );

    assert!(
        r.success(),
        "request-capped DAG chain failed the run (exit {}):\nstdout:\n{}\nstderr:\n{}",
        r.exit_code,
        r.stdout,
        r.stderr
    );
    assert_eq!(dispatched_contents(&r), TURN_CONTENTS[..3]);
    assert_eq!(r.artifacts.request_count(), 3.0);
}

#[tokio::test]
async fn duration_bound_truncates_a_dag_chain_without_failing_the_run() {
    let h = AIPerfHarness::new().await;
    let trace = chained_trace(&h);
    let r = h.run_timeout(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
             --input-file {trace} --custom-dataset-type dag_jsonl \
             --num-conversations 1 --concurrency 1 \
             --benchmark-duration {BENCHMARK_DURATION_S} \
             --benchmark-grace-period {GRACE_PERIOD_S} \
             --export-level raw --ui none",
            h.mock.url
        ),
        120,
    );

    // The refused hop is a budget outcome, not a failure: under the graph
    // default abort-on-failure policy, routing it through the failure path
    // would abort the trace and fail the whole run.
    assert!(
        r.success(),
        "truncated DAG chain failed the run (exit {}):\nstdout:\n{}\nstderr:\n{}",
        r.exit_code,
        r.stdout,
        r.stderr
    );

    let contents = dispatched_contents(&r);
    assert_eq!(
        contents,
        TURN_CONTENTS[..EXPECTED_DISPATCHED_HOPS],
        "expected the chain to truncate after {EXPECTED_DISPATCHED_HOPS} hops"
    );
}
