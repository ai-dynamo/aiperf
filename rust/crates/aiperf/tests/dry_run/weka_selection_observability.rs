// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Dry-run graph proof of WEKA selection and wrap-policy observability.
//!
//! The graph weka compiler logs one six-field selection summary per compile
//! on every selection outcome — success or all-rejected — modeled on the
//! pinned oracle's `log_selection_summary` (pinned ai-dynamo/aiperf @
//! 62510dc2b), and the phase
//! runtime records the wrap-policy facts it just enforced (distinct traces,
//! lanes, duplication factor, permission). These tests drive the native
//! `aiperf profile --dry-run` binary over authored corpora and read both
//! records out of the run diagnostic stream, so a regression in either surface
//! shows up as a missing or wrong line rather than a config-acceptance diff.

use crate::common;

use common::{assert_credits_balanced, assert_request_count, run_without_synthetic_input_tokens};
use serde_json::{Value, json};

/// Cache-block size authored into every fixture trace; `in` stays one block
/// per hash id so the loader's block accounting holds, and one leaf peaks at
/// `BLOCK * hashes + 4` context tokens.
const BLOCK: u64 = 16;

/// One normal WEKA leaf starting at `t` seconds over `hashes`.
fn leaf(t: f64, hashes: &[u64]) -> Value {
    json!({
        "t": t,
        "type": "n",
        "model": "m",
        "in": BLOCK * hashes.len() as u64,
        "out": 4,
        "hash_ids": hashes,
        "input_types": ["text"],
        "output_types": ["text"],
        "stop": "end_turn",
        "api_time": 0.05,
        "think_time": 0.0,
    })
}

/// One whole WEKA trace document with a single leaf over `hashes`.
fn trace(id: &str, hashes: &[u64]) -> Value {
    json!({
        "id": id,
        "models": ["m"],
        "block_size": BLOCK,
        "hash_id_scope": "local",
        "tool_tokens": 0,
        "system_tokens": 0,
        "requests": [leaf(0.0, hashes)],
    })
}

/// Write one `.jsonl` WEKA source holding `traces`, one document per line.
fn write_corpus(traces: &[Value]) -> (tempfile::TempDir, String) {
    let dir = tempfile::tempdir().expect("corpus tempdir");
    let path = dir.path().join("corpus.jsonl");
    let mut body = String::new();
    for trace in traces {
        body.push_str(&serde_json::to_string(trace).expect("serialize trace"));
        body.push('\n');
    }
    std::fs::write(&path, body).expect("write corpus");
    (dir, path.display().to_string())
}

/// Replay `corpus` under graph semantics through the sim-clock dry run.
fn replay(corpus: &[Value], extra: &[&str]) -> common::Run {
    let (_guard, path) = write_corpus(corpus);
    let mut args = vec![
        "--input-file",
        path.as_str(),
        "--custom-dataset-type",
        "weka_trace",
        "--replay-engine",
        "graph",
        "--num-conversations",
        "2",
        "--concurrency",
        "1",
    ];
    args.extend_from_slice(extra);
    // File/trace datasets reject the harness's default synthetic ISL flags.
    run_without_synthetic_input_tokens(&args)
}

/// The selection corpus: peaks 20, 68, 36, 20 across four traces, so a
/// `--max-context-length 50 --num-dataset-entries 2` scan keeps `a-small`,
/// rejects `b-huge`, keeps `c-medium`, and stops before decoding `d-small`.
fn selection_corpus() -> Vec<Value> {
    vec![
        trace("a-small", &[1]),
        trace("b-huge", &[1, 2, 3, 4]),
        trace("c-medium", &[1, 2]),
        trace("d-small", &[1]),
    ]
}

/// The exact success-path selection summary the scan above must log.
const SELECTION_SUMMARY: &str = "weka trace selection [WEKA source]: scanned 3, \
     rejected_by_maxctx 1 (--max-context-length=50), eligible 2, loaded 2 \
     (--num-dataset-entries=2), largest_observed_peak_context 68, \
     smallest_observed_peak_context 20";

/// The success path logs the full six-field selection summary and the
/// wrap-policy record, and executes exactly the selected corpus.
#[test]
fn selection_and_wrap_records_appear_on_the_success_path() {
    let run = replay(
        &selection_corpus(),
        &["--max-context-length", "50", "--num-dataset-entries", "2"],
    );
    run.assert_success();
    assert_request_count(&run, 2, "the two selected traces").expect("all requests execute");
    assert_credits_balanced(&run).expect("graph credits balance");
    let diagnostics = run.diagnostics();
    assert!(
        diagnostics.contains(SELECTION_SUMMARY),
        "missing selection summary:\n{diagnostics}"
    );
    assert!(
        diagnostics.contains("graph dataset wrap policy: 2 distinct loaded traces"),
        "missing wrap-policy record:\n{diagnostics}"
    );
    assert!(
        diagnostics.contains("lanes per trace"),
        "wrap-policy record must carry the duplication factor:\n{diagnostics}"
    );
    assert!(
        diagnostics.contains(
            "wrapping disabled (allow_dataset_wrap=false, cache_bust_enabled=false, \
             planned_on_demand=false)"
        ),
        "wrap-policy record must name the permission and its sources:\n{diagnostics}"
    );
}

#[test]
fn a_cap_covered_permuted_corpus_uses_parallel_selection_without_a_context_filter() {
    let corpus = vec![
        trace("middle", &[1, 2]),
        trace("small", &[1]),
        trace("huge", &[1, 2, 3, 4]),
    ];
    let mut scheduled: Vec<_> = corpus
        .iter()
        .enumerate()
        .map(|(index, document)| (index, serde_json::to_vec(document).unwrap().len()))
        .collect();
    scheduled.sort_by_key(|(_, size)| std::cmp::Reverse(*size));
    assert_ne!(
        scheduled
            .iter()
            .map(|(index, _)| *index)
            .collect::<Vec<_>>(),
        [0, 1, 2],
        "this native corpus must really be permuted by LPT"
    );
    let (_guard, path) = write_corpus(&corpus);
    let run = run_without_synthetic_input_tokens(&[
        "--input-file",
        &path,
        "--custom-dataset-type",
        "weka_trace",
        "--replay-engine",
        "graph",
        "--num-conversations",
        "3",
        "--num-dataset-entries",
        "3",
        "--concurrency",
        "1",
        "--log-level",
        "debug",
        "--export-level",
        "raw",
        "--use-legacy-max-tokens",
    ]);
    run.assert_success();
    assert_request_count(&run, 3, "every cap-covered source trace executes").unwrap();
    assert_credits_balanced(&run).unwrap();
    let diagnostics = run.diagnostics();
    assert!(
        diagnostics.contains("WEKA no-op selection uses parallel document parsing"),
        "the native route must not silently fall back to sequential:\n{diagnostics}"
    );
    assert!(
        diagnostics.contains(
            "weka trace selection [WEKA source]: scanned 3, rejected_by_maxctx 0 \
             (--max-context-length=None), eligible 3, loaded 3 (--num-dataset-entries=3), \
             largest_observed_peak_context 68, smallest_observed_peak_context 20"
        ),
        "{diagnostics}"
    );
    let raw = run.artifacts.raw_jsonl();
    assert_eq!(raw.len(), 3);
    for record in raw {
        assert_eq!(record["payload"]["max_tokens"], 4, "{record}");
    }
}

#[test]
fn noop_parallel_selection_failure_diagnostics_follow_the_documented_policy() {
    let mut first_invalid = trace("first", &[1]);
    first_invalid["hash_id_scope"] = json!("bogus");
    let mut later_invalid = trace("a-much-longer-later-failure", &[1]);
    later_invalid["hash_id_scope"] = json!("bogus");
    for (corpus, expected) in [
        (
            vec![
                trace("z", &[1]),
                trace("a-much-longer-id", &[1]),
                trace("z", &[1]),
                trace("a-much-longer-id", &[1]),
            ],
            "WEKA source contains duplicate trace id \"z\"",
        ),
        (
            vec![first_invalid, trace("valid", &[1]), later_invalid.clone()],
            "WEKA document 0:",
        ),
        (
            vec![
                trace("duplicate", &[1]),
                trace("duplicate", &[1]),
                later_invalid,
            ],
            "WEKA document 2:",
        ),
    ] {
        let cap = corpus.len().to_string();
        let run = replay(
            &corpus,
            &["--num-dataset-entries", &cap, "--log-level", "debug"],
        );
        assert!(!run.success(), "invalid corpus must still refuse");
        let diagnostics = run.diagnostics();
        assert!(diagnostics.contains(expected), "{diagnostics}");
        assert!(
            diagnostics.contains("WEKA no-op selection uses parallel document parsing"),
            "{diagnostics}"
        );
    }
}

/// An all-rejected scan still logs its full summary before the run fails with
/// the filter-then-cap diagnostic (the oracle's log-then-raise ordering), so
/// the rejection is observable with the same six fields as a success.
#[test]
fn the_all_rejected_scan_logs_its_summary_before_failing() {
    // Peaks: 7 blocks + 4 output = 116 and 2 blocks + 4 output = 36.
    let corpus = vec![
        trace("larger", &[1, 2, 3, 4, 5, 6, 7]),
        trace("smaller", &[1, 2]),
    ];
    let run = replay(&corpus, &["--max-context-length", "20"]);
    assert!(
        !run.success(),
        "every trace exceeds the context cap, so the run must fail"
    );
    let diagnostics = run.diagnostics();
    // The harness's base `--num-conversations 2` feeds the root cap, so both
    // the summary and the error render `--num-dataset-entries=2`; the `None`
    // rendering is covered at the unit level.
    let summary = "weka trace selection [WEKA source]: scanned 2, rejected_by_maxctx 2 \
         (--max-context-length=20), eligible 0, loaded 0 (--num-dataset-entries=2), \
         largest_observed_peak_context 116, smallest_observed_peak_context 36";
    // Presence on both sides of the failure: the all-rejected scan still logs
    // its full six-field summary, and the rejection surfaces as an ERROR.
    assert!(
        diagnostics
            .lines()
            .any(|line| line.contains("INFO") && line.contains(summary)),
        "missing all-rejected selection summary:\n{diagnostics}"
    );
    assert!(
        diagnostics.lines().any(|line| {
            line.contains("ERROR")
                && line.contains(
                    "No eligible traces in WEKA source after filter-then-cap (scanned 2, \
                     --max-context-length=20, --num-dataset-entries=2)",
                )
        }),
        "missing filter-then-cap rejection:\n{diagnostics}"
    );
    // The oracle's log-then-raise ORDERING contract is causal — the summary
    // event is logged before the selector returns the rejection
    // (aiperf_workloads::graph::weka_trace select_traces_sequential) — and is
    // proven at that synchronous boundary by the graph-weka-trace unit test
    // all_rejected_scan_logs_summary_before_returning_rejection (emission-order
    // capture, with the reversed-emission negative control
    // selection_ordering_witness_rejects_reversed_emission). It is deliberately
    // NOT asserted from this stream: the console layer captures an event's
    // timestamp at format time but writes under a shared lock afterward, so
    // under CPU preemption a later-created event's bytes can land in the
    // stream first (witness on pristine main: error timestamped
    // 21:43:59.356 printed before the summary timestamped 21:43:59.350),
    // diagnostics() concatenates stdout-then-stderr rather than merging
    // chronologically, and time-of-day strings compare wrong across midnight.
    assert!(
        diagnostics.contains(
            "Smallest trace requires 36 tokens; raise --max-context-length to at least that \
             (e.g. --max-context-length 36) to admit any trace."
        ),
        "the rejection must keep the smallest-peak remediation tail:\n{diagnostics}"
    );
}
