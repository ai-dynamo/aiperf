// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! AgentX replay-timing continuation geometry through the compiled binary,
//! on the native `--dry-run --dry-run-clock sim` path (the
//! canonical agentic driver over the virtual clock).
//!
//! The pinned oracle (ai-dynamo/aiperf @ 62510dc2b, identical in the
//! agentx-v1.0.12 harness @ e4bb2f83) computes each turn's
//! inter-turn delay as the recorded end-to-start gap
//! `max(0, t_k - t_{k-1} - api_{k-1})`
//! (`_end_to_start_delay_ms`) and dispatches the
//! continuation at the prior turn's ACTUAL return plus that delay
//! (`_dispatch_next_turn`). The exact
//! per-request dry-run duration (TTFT 10 ms + 3 x ITL 2 ms = 16 ms for the
//! four-output-token turns here) separates the two anchors: recorded-end
//! anchoring would place turn 1 at 2000 ms, actual-return anchoring at
//! 1516 ms.
//!
//! Turn 2's recorded start lands exactly at turn 1's recorded end (the zero
//! end-to-start delay case). A recorded OVERLAP is not expressible in one
//! chain: only a chain whose tail ended by the new request's `t` is
//! extended, so an overlapping request is classified as a concurrent
//! agent spawn. The negative-gap floor itself (`max(0, ...)`) is pinned at
//! the loader level by the golden parity suite and the inline zero-delay dispatch by
//! the SimClock drive controls.

use serde_json::{Value, json};

use crate::common;

/// One normal WEKA leaf at `t` seconds with an explicit recorded server
/// duration (`api_time`, seconds).
fn leaf(t: f64, api_time: f64, hashes: &[u64]) -> Value {
    json!({
        "t": t,
        "type": "n",
        "model": "m",
        "in": 16 * hashes.len() as u64,
        "out": 4,
        "hash_ids": hashes,
        "input_types": ["text"],
        "output_types": ["text"],
        "stop": "end_turn",
        "api_time": api_time,
        "think_time": 0.0,
    })
}

fn trace(id: &str, requests: Vec<Value>) -> Value {
    json!({
        "id": id,
        "models": ["m"],
        "block_size": 16,
        "hash_id_scope": "local",
        "tool_tokens": 0,
        "system_tokens": 0,
        "requests": requests,
    })
}

/// Sorted per-turn start timestamps (monotonic ns) from the raw export.
fn turn_starts_ns(run: &common::Run) -> Vec<i64> {
    let mut starts = run
        .artifacts
        .raw_jsonl()
        .iter()
        .map(|record| {
            assert!(record["error"].is_null(), "{record}");
            record["metadata"]["request_start_monotonic_ns"]
                .as_i64()
                .expect("raw start timestamp")
        })
        .collect::<Vec<_>>();
    starts.sort_unstable();
    starts
}

/// The canonical continuation geometry: each turn fires at its predecessor's
/// ACTUAL completion plus the recorded end-to-start delay, with a zero
/// recorded delay (turn 2 starts exactly at turn 1's recorded end) firing
/// inline at that completion.
#[test]
fn agentx_replay_continuation_geometry_matches_recorded_end_to_start() {
    let temporary = tempfile::tempdir().expect("corpus dir");
    let path = temporary.path().join("timing.jsonl");
    let corpus = [trace(
        "replay-timing",
        vec![
            leaf(0.0, 0.5, &[1]),
            leaf(2.0, 2.0, &[1, 2]),
            leaf(4.0, 0.25, &[1, 2, 3]),
            leaf(4.5, 0.1, &[1, 2, 3, 4]),
        ],
    )];
    let body = corpus
        .iter()
        .map(|t| serde_json::to_string(t).expect("serialize trace"))
        .collect::<Vec<_>>()
        .join("\n");
    std::fs::write(&path, format!("{body}\n")).expect("write corpus");

    let run = common::run_without_synthetic_input_tokens(&[
        "--input-file",
        path.to_str().expect("utf8 path"),
        "--custom-dataset-type",
        "weka_trace",
        "--replay-engine",
        "trajectory",
        "--dispatch",
        "centralized",
        "--trajectory-start-min-ratio",
        "0",
        "--trajectory-start-max-ratio",
        "0",
        "--num-conversations",
        "1",
        "--concurrency",
        "1",
        // The assertions read the raw per-record export for its monotonic
        // per-request start timestamps; the default export level does not
        // write `profile_export_raw.jsonl`.
        "--export-level",
        "raw",
    ]);
    run.assert_success();

    let starts = turn_starts_ns(&run);
    assert_eq!(starts.len(), 4, "one record per turn");
    // 16 ms deterministic dry-run service time per four-token turn.
    let service_ns = 16_000_000;
    let expected_gaps_ns = [
        1_500_000_000 + service_ns, // turn 1: end-to-start 1500 ms after turn 0's ACTUAL end
        service_ns,                 // turn 2: zero recorded delay fires inline at turn 1's end
        250_000_000 + service_ns,   // turn 3: 250 ms after turn 2's end
    ];
    for (k, want) in expected_gaps_ns.iter().enumerate() {
        let got = starts[k + 1] - starts[k];
        assert_eq!(
            got,
            *want,
            "turn {} -> {} gap: continuation must anchor on the actual prior end",
            k,
            k + 1,
        );
    }
}
