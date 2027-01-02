// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#![allow(clippy::await_holding_lock)]

use crate::common;
use common::*;

use std::sync::{Mutex, MutexGuard, OnceLock};

// Serial execution keeps wall-clock tolerances meaningful under CPU contention.
fn timing_guard() -> MutexGuard<'static, ()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

const TTFT_MS: f64 = 100.0;
const ITL_MS: f64 = 10.0;
const OSL: usize = 8;

#[tokio::test]
async fn tuned_scheduled_single_turn_raw_timing() {
    if cfg!(target_os = "macos") {
        return;
    }
    let _guard = timing_guard();
    let h = AIPerfHarness::new_with(tuned_mock_config(TTFT_MS, ITL_MS)).await;
    let r = h.run(&format!(
        "--model gpt-4 --url {} --endpoint-type chat --streaming \
         --concurrency 2 --request-count 6 \
         --synthetic-input-tokens-mean 64 --synthetic-input-tokens-stddev 0 \
         --output-tokens-mean {OSL} --output-tokens-stddev 0 \
         --export-level raw --ui simple",
        h.mock.url
    ));
    assert!(r.success(), "tuned scheduled run failed: {}", r.stderr);

    let records = r.artifacts.raw_records();
    assert_eq!(records.len(), 6, "expected 6 raw records");
    assert_raw_records_wire_consistent(&records, &r.artifacts.jsonl(), OSL, Some("gpt-4"));
    if !serial_timing_tier() {
        eprintln!("wire/self-consistency tier; strict TTFT/ITL: make test-e2e-rust-timing-serial");
        return;
    }
    assert!(
        !timing_fast_forwarded(&records, TTFT_MS),
        "strict timing tier requires real timers"
    );
    assert_raw_records_timing_and_data(
        &records,
        &TunedExpectations::new(TTFT_MS, ITL_MS, OSL).model("gpt-4"),
    );
}

#[tokio::test]
async fn tuned_distributed_raw_timing_survives_merge() {
    if cfg!(target_os = "macos") {
        return;
    }
    let _guard = timing_guard();
    let h = AIPerfHarness::new_with(tuned_mock_config(TTFT_MS, ITL_MS)).await;
    // One worker per in-flight request: leaving this unset builds a per-core
    // pool in each group, so host core count changes this six-credit fixture.
    let r = h.run(&format!(
        "--model gpt-4 --url {} --endpoint-type chat --streaming \
         --request-count 12 --concurrency 6 --worker-groups 3 --workers-max 6 --random-seed 42 \
         --synthetic-input-tokens-mean 64 --synthetic-input-tokens-stddev 0 \
         --output-tokens-mean {OSL} --output-tokens-stddev 0 \
         --export-level raw --ui simple",
        h.mock.url
    ));
    assert!(r.success(), "tuned distributed run failed: {}", r.stderr);

    assert!(
        r.artifacts
            .find_file("**/distributed-heartbeat.json")
            .is_some(),
        "distributed run must emit the controller's distributed-heartbeat.json sidecar"
    );

    let records = r.artifacts.raw_records();
    assert_eq!(
        records.len(),
        12,
        "merged distributed report must carry every worker group's raw records"
    );
    if timing_fast_forwarded(&records, TTFT_MS) {
        return;
    }
    assert_raw_records_timing_and_data(
        &records,
        &TunedExpectations::new(TTFT_MS, ITL_MS, OSL)
            .model("gpt-4")
            .tol_ms(12.0, 3.0),
    );
}

#[tokio::test]
async fn tuned_distributed_multi_turn_raw_timing() {
    if cfg!(target_os = "macos") {
        return;
    }
    let _guard = timing_guard();
    const SESSIONS: u32 = 6;
    const TURNS: u32 = 3;
    const WORKER_GROUPS: u32 = 3;

    let files = tempfile::TempDir::new().unwrap();
    let dataset = files.path().join("inputs_multi_turn.json");
    let sessions: Vec<serde_json::Value> = (0..SESSIONS)
        .map(|session| {
            let payloads: Vec<serde_json::Value> = (0..TURNS)
                .map(|turn| {
                    // Authored payloads must request streaming explicitly.
                    serde_json::json!({
                        "model": "gpt-4",
                        "stream": true,
                        "messages": [{
                            "role": "user",
                            "content": format!("session {session} turn {turn}: describe topic {session}-{turn}"),
                        }],
                        "max_tokens": 8,
                    })
                })
                .collect();
            serde_json::json!({"session_id": format!("s{session}"), "payloads": payloads})
        })
        .collect();
    std::fs::write(&dataset, serde_json::json!({"data": sessions}).to_string()).unwrap();

    let h = AIPerfHarness::new_with(tuned_mock_config(TTFT_MS, ITL_MS)).await;
    let cfg_body = format!(
        "schemaVersion: \"2.0\"\n\
         randomSeed: 20260715\n\
         \n\
         benchmark:\n\
        \x20 model: gpt-4\n\
        \x20 endpoint:\n\
        \x20   url: {url}/v1/chat/completions\n\
        \x20   type: chat\n\
        \x20   streaming: true\n\
        \x20 dataset:\n\
        \x20   type: file\n\
        \x20   format: inputs_json\n\
        \x20   path: {path}\n\
        \x20 profiling:\n\
        \x20   type: concurrency\n\
        \x20   sessions: {SESSIONS}\n\
        \x20   concurrency: 6\n\
        \x20 artifacts:\n\
        \x20   raw: true\n\
        \x20   records:\n\
        \x20     - jsonl\n\
         \n\
         runtime:\n\
        \x20 worker_groups: {WORKER_GROUPS}\n",
        url = h.mock.url,
        path = dataset.display(),
    );

    let cfg = files.path().join("multi_turn.yaml");
    std::fs::write(&cfg, cfg_body).unwrap();
    let r = h.run(&format!("--config {} --ui simple", cfg.display()));
    assert!(
        r.success(),
        "tuned multi-turn distributed run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        r.exit_code,
        r.stdout,
        r.stderr
    );
    assert!(
        r.artifacts
            .find_file("**/distributed-heartbeat.json")
            .is_some(),
        "multi-turn --worker-groups run must go through the controller (distributed-heartbeat.json sidecar)"
    );

    let records = r.artifacts.raw_records();
    assert_eq!(
        records.len(),
        (SESSIONS * TURNS) as usize,
        "merged multi-turn distributed report must carry one raw record per turn"
    );
    if timing_fast_forwarded(&records, TTFT_MS) {
        return;
    }
    assert_raw_records_timing_self_consistent_model(
        &records,
        TTFT_MS,
        ITL_MS,
        8.0,
        2.0,
        Some("gpt-4"),
    );
}

#[tokio::test]
async fn tuned_graph_distributed_raw_timing() {
    if cfg!(target_os = "macos") {
        return;
    }
    let _guard = timing_guard();
    const FIXTURE: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/dag/multi_root_single_turn.dag.jsonl"
    );

    let h = AIPerfHarness::new_with(tuned_mock_config(TTFT_MS, ITL_MS)).await;
    let r = h.run_timeout(
        &format!(
            "--model test-chat-model --url {} --endpoint-type chat --streaming \
             --input-file {FIXTURE} --custom-dataset-type dag_jsonl \
             --num-conversations 6 --concurrency 3 --worker-groups 3 --workers-max 3 --random-seed 7 \
             --export-level raw --ui simple",
            h.mock.url
        ),
        120,
    );
    assert!(
        r.success(),
        "tuned graph distributed run failed: {}",
        r.stderr
    );
    assert!(
        r.artifacts
            .find_file("**/distributed-heartbeat.json")
            .is_some(),
        "graph --worker-groups 3 must go through the controller (distributed-heartbeat.json sidecar)"
    );

    let records = r.artifacts.raw_records();
    assert!(
        !records.is_empty(),
        "graph distributed emitted no raw records"
    );
    if timing_fast_forwarded(&records, TTFT_MS) {
        return;
    }
    // Graph fan-out adds first-token scheduling jitter; ITL remains tightly paced.
    assert_raw_records_timing_self_consistent(&records, TTFT_MS, ITL_MS, 12.0, 3.0);
}

// Request and session bounds are separate obligations: the oracle drains
// admitted sessions, not the
// nominal users * authored turns. Do not let that bound mask 24 real credits.
#[tokio::test]
async fn user_centric_rate_completes_requested_credits() {
    let _guard = timing_guard();
    let h = AIPerfHarness::new().await;
    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
         --num-users 8 --request-count 24 --user-centric-rate 100 \
         --session-turns-mean 3 --session-turns-stddev 0 \
         --output-tokens-mean 4 --export-level raw --ui none",
        h.mock.url
    ));
    assert!(r.success(), "user-centric run failed: {}", r.stderr);
    assert_request_count(&r, 24, "user-centric terminal records").unwrap();
    assert_credits_balanced(&r).unwrap();
    assert_eq!(r.artifacts.raw_records().len(), 24);
}

#[tokio::test]
async fn user_centric_session_bound_drains_virtual_age_turn_distribution() {
    let _guard = timing_guard();
    let h = AIPerfHarness::new().await;
    // Oracle 62510dc2b:
    // lifetime=2; initial users have four one-turn and three two-turn sessions,
    // plus one fresh three-turn replacement. Native equivalents are
    // timing/src/user_centric.rs:103-157 and runtime/src/user_centric.rs:415-428.
    // One worker isolates that single initial population; this is not a claim
    // that sticky session routing balances per-worker request counts.
    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
         --num-users 8 --num-sessions 8 --user-centric-rate 100 --workers-max 1 \
         --session-turns-mean 3 --session-turns-stddev 0 \
         --output-tokens-mean 4 --export-level raw --ui none",
        h.mock.url
    ));
    assert!(r.success(), "user-centric session run failed: {}", r.stderr);
    assert_request_count(&r, 13, "virtual-age admitted session turns").unwrap();
    assert_credits_balanced(&r).unwrap();
    assert_turn_indices_sequential(&r).unwrap();
    let mut sessions = std::collections::BTreeMap::<String, usize>::new();
    for record in r.artifacts.jsonl() {
        let session = record["metadata"]["x_correlation_id"]
            .as_str()
            .expect("session correlation id");
        *sessions.entry(session.to_owned()).or_default() += 1;
    }
    assert_eq!(sessions.len(), 8, "all eight admitted sessions must drain");
    let mut turn_counts: Vec<_> = sessions.into_values().collect();
    turn_counts.sort_unstable();
    assert_eq!(turn_counts, vec![1, 1, 1, 1, 2, 2, 2, 3]);
    assert_eq!(r.artifacts.raw_records().len(), 13);
}

#[tokio::test]
async fn duration_cutoff_stops_admission_and_drains_slow_streams() {
    let _guard = timing_guard();
    let h = AIPerfHarness::new_with(tuned_mock_config(400.0, 200.0)).await;
    let r = h.run(&format!(
        "--model gpt-4 --url {} --endpoint-type chat --streaming \
         --num-sessions 30 --request-rate 5 --arrival-pattern constant --concurrency 8 \
         --benchmark-duration 1.0 --benchmark-grace-period 3.0 \
         --output-tokens-mean 4 --output-tokens-stddev 0 --export-level raw --ui none",
        h.mock.url
    ));
    assert!(r.success(), "duration run failed: {}", r.stderr);

    let records = r.artifacts.jsonl();
    assert!(
        !records.is_empty() && records.len() <= 6,
        "one second at 5 QPS must stop admission after at most six credits, got {}",
        records.len()
    );
    assert_credits_balanced(&r).unwrap();
    assert_eq!(r.artifacts.raw_records().len(), records.len());

    let first_issue = records
        .iter()
        .filter_map(|record| record["metadata"]["credit_issued_monotonic_ns"].as_i64())
        .min()
        .expect("credit issue timestamps");
    let final_completion = records
        .iter()
        .filter_map(|record| record["metadata"]["request_end_monotonic_ns"].as_i64())
        .max()
        .expect("terminal timestamps");
    assert!(
        final_completion - first_issue >= 1_100_000_000,
        "accepted slow streams must drain after the one-second admission window; elapsed={}ns",
        final_completion - first_issue
    );
}

#[tokio::test]
async fn fixed_turn_delay_preserves_session_order_while_sessions_interleave() {
    let _guard = timing_guard();
    let h = AIPerfHarness::new().await;
    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
         --num-sessions 8 --request-rate 200 --arrival-pattern constant \
         --session-turns-mean 3 --session-turns-stddev 0 \
         --session-turn-delay-mean 20 --session-turn-delay-stddev 0 \
         --output-tokens-mean 4 --export-level raw --ui none",
        h.mock.url
    ));
    assert!(r.success(), "session-delay run failed: {}", r.stderr);
    assert_request_count(&r, 24, "session-delay terminal records").unwrap();
    assert_credits_balanced(&r).unwrap();
    assert_session_credits_match(&r, 3).unwrap();
    assert_turn_indices_sequential(&r).unwrap();
    verify_no_interleaving_within_session(&r).unwrap();
    verify_sessions_can_interleave(&r).unwrap();
    assert_eq!(r.artifacts.raw_records().len(), 24);
}
