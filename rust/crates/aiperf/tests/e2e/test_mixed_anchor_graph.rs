// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use crate::common;
use common::*;

// End-to-end replay of a mixed-anchor conditional graph through the real
// `aiperf` binary: one target (`join`) has a completion-anchored in-edge from
// `fast` and a dispatch-anchored in-edge from `slow`. The assertions read the
// raw per-request monotonic bounds, so they prove the in-edge barrier from
// issued requests rather than from the executor's internals:
//
//   * `join` is released only after `slow` dispatched (the dispatch event is an
//     AND dependency, not just a scheduling trigger) and after `fast` completed,
//   * and no earlier than the authored dispatch delay after `slow` unless delays
//     are ignored.
//
// `--ignore-trace-delays` skips only the delay: the events are still awaited.
//
// Only ordering and generous lower bounds are asserted here. A host under load
// can only widen a gap, so a `>=` bound cannot flake, but an upper bound on a
// wall-clock gap or an assumption that a request finishes within some time can.
// The exact release instants, with delays honored and with delays ignored, are
// proven on the virtual clock by the graph executor's `SimClock` tests.

use serde_json::Value;

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/e2e/fixtures/conditional/mixed_anchor.yaml"
);

/// Authored `delay_after_predecessor_us` on `pre -> slow`, in milliseconds.
const PRE_TO_SLOW_MS: f64 = 400.0;
/// Authored `delay_after_predecessor_start_us` on `slow -> join`, in milliseconds.
const SLOW_TO_JOIN_MS: f64 = 300.0;
/// Honored delays must reach at least this much of the authored value. Starts
/// are measured on request issue, after the gate released, so the observed gap
/// is never below the authored delay; the slack covers monotonic-clock reads.
const HONORED_FLOOR_FACTOR: f64 = 0.9;

const NODE_KEYWORDS: &[(&str, &str)] = &[
    ("fast", "FASTNODE"),
    ("pre", "PRENODE"),
    ("slow", "SLOWNODE"),
    ("join", "JOINNODE"),
];

struct Bounds {
    start_ns: i64,
    end_ns: i64,
}

fn bounds(record: &Value) -> Bounds {
    let field = |name: &str| {
        record["metadata"][name]
            .as_i64()
            .unwrap_or_else(|| panic!("record missing integer metadata.{name}: {record:?}"))
    };
    Bounds {
        start_ns: field("request_start_monotonic_ns"),
        end_ns: field("request_end_monotonic_ns"),
    }
}

/// Successful raw records omit the top-level `error` field entirely; a real
/// error object fails the run's node and would end the trace early.
fn assert_record_succeeded(record: &Value) {
    assert!(
        record.get("error").is_none_or(Value::is_null),
        "record must carry no top-level error (absent on success): {record:?}"
    );
}

fn classify(record: &Value) -> &'static str {
    let text = record["payload"]["messages"].to_string();
    let matched: Vec<&str> = NODE_KEYWORDS
        .iter()
        .filter(|(_, keyword)| text.contains(keyword))
        .map(|(node, _)| *node)
        .collect();
    assert_eq!(matched.len(), 1, "record maps to one node: {text}");
    matched[0]
}

/// Run the fixture once and return `(fast, pre, slow, join)` request bounds.
async fn run(extra: &str) -> (Bounds, Bounds, Bounds, Bounds) {
    let harness = AIPerfHarness::new().await;
    let result = harness.run_timeout(
        &format!(
            "--model Qwen3-0.6B --url {} --endpoint-type chat --input-file {FIXTURE} \
             --custom-dataset-type conditional_graph --num-conversations 1 --concurrency 1 \
             --workers-max 2 --export-level raw {extra} --ui simple",
            harness.mock.url
        ),
        120,
    );
    assert!(
        result.success(),
        "mixed-anchor run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        result.exit_code,
        result.stdout,
        result.stderr
    );
    let raw = result.artifacts.raw_records();
    assert_eq!(raw.len(), 4, "one request per node, no abort: {raw:?}");
    for record in &raw {
        assert_record_succeeded(record);
    }
    let by = |node: &str| {
        let matching: Vec<&Value> = raw.iter().filter(|r| classify(r) == node).collect();
        assert_eq!(matching.len(), 1, "exactly one {node} request");
        bounds(matching[0])
    };
    (by("fast"), by("pre"), by("slow"), by("join"))
}

fn ms(from_ns: i64, to_ns: i64) -> f64 {
    (to_ns - from_ns) as f64 / 1e6
}

#[tokio::test]
async fn mixed_anchor_target_waits_for_the_dispatch_event_and_honours_its_delay() {
    let (fast, pre, slow, join) = run("").await;

    // Control: `slow` really sat behind `pre`'s completion delay, so the delays
    // reached the executor. Without this the join assertions below would also
    // pass on a run whose authored delays never applied.
    assert!(
        ms(pre.end_ns, slow.start_ns) >= PRE_TO_SLOW_MS * HONORED_FLOOR_FACTOR,
        "slow released {:.1} ms after pre completed, expected >= {PRE_TO_SLOW_MS} ms",
        ms(pre.end_ns, slow.start_ns)
    );

    // The barrier: join was scheduled when fast completed, but it released only
    // after slow's dispatch plus the authored dispatch delay.
    assert!(
        join.start_ns >= slow.start_ns,
        "join issued before slow dispatched: fast-completion scheduling released it early"
    );
    let dispatch_gap = ms(slow.start_ns, join.start_ns);
    assert!(
        dispatch_gap >= SLOW_TO_JOIN_MS * HONORED_FLOOR_FACTOR,
        "join released {dispatch_gap:.1} ms after slow dispatched, expected >= {SLOW_TO_JOIN_MS} ms"
    );
    assert!(
        join.start_ns >= fast.end_ns,
        "join must follow fast's completion"
    );
}

#[tokio::test]
async fn ignored_delays_still_await_every_in_edge_event() {
    let (fast, _pre, slow, join) = run("--ignore-trace-delays").await;

    // Ignored delays are not a license to skip the events: join still follows
    // both of its in-edge events, and `run` already required all four nodes to
    // issue a successful request, so no false-cycle abort cut the trace short.
    // (That the delay itself is skipped is proven on the virtual clock.)
    assert!(
        join.start_ns >= slow.start_ns,
        "ignoring delays must not discard the dispatch dependency"
    );
    assert!(
        join.start_ns >= fast.end_ns,
        "ignoring delays must not discard the completion dependency"
    );
}
