// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `--scenario agentperf-v2 --replay-engine graph` on a timestamped
//! `dag_jsonl` file runs the loop on the graph engine (the default trajectory
//! engine is covered by `test_dag_agentic_replay`): priming, lane placement, slice stamping, slice-only
//! metrics and the run ending on its own when every lane has passed its slice.
//!
//! The fixture's loop is 30 recorded minutes (1 800 000 ms) of two roots, so
//! the scenario's fixed rules (15-minute burn-in, 75-minute longest pass) give
//! two lanes 15-minute slices: lane 0 enters `beta` at 15:00 (burn-in wraps it
//! back from 0:00) with its root and spawned child mid-chain, lane 1 enters
//! `alpha` at 0:00. Recorded timestamps only place the lanes; replay pacing is
//! the authored `delay` (zero here) and `--burst-phase-starts` fires every
//! primer at once and anchors each lane's earliest profiling chain at zero,
//! so the run takes seconds.
//!
//! Expected slices (oracle `in_slice` / `past_slice` arithmetic):
//! - lane 0: fork-1 on lap 0 (the loop's end, 30:00, is the same place as its
//!   start and sits exactly `burn_in` into lane 0's progress), then alpha 0..2,
//!   beta-0 and sub-0 on lap 1; ends when lap-1 beta-1 returns;
//! - lane 1, lap 0: beta-1, sub-1, beta-2, fork-0; ends when fork-1 returns.

use std::collections::{BTreeMap, BTreeSet};

use crate::common;
use aiperf_core::model::exchange::TextTokenizer;
use common::*;
use serde_json::Value;

/// The repository's graph loop fixture.
fn fixture() -> String {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/dag/agentperf_v2_loop.dag.jsonl")
        .to_string_lossy()
        .into_owned()
}

/// Text shared by Chat, Anthropic and Responses message content shapes.
fn content_text(content: &Value) -> String {
    match content {
        Value::String(text) => text.clone(),
        Value::Array(parts) => parts
            .iter()
            .filter_map(|part| part["text"].as_str())
            .collect::<String>(),
        other => panic!("unexpected content {other}"),
    }
}

/// The authored turn a chat request replays: the text of its last user message.
fn turn_label(messages: &Value) -> String {
    let last = messages
        .as_array()
        .and_then(|messages| messages.iter().rev().find(|m| m["role"] == "user"))
        .unwrap_or_else(|| panic!("no user message in {messages}"));
    let text = content_text(&last["content"]);
    // The cache-bust marker is a `[rid:...]` line ahead of the first user turn.
    text.rsplit("\n\n").next().unwrap_or(&text).to_owned()
}

/// Text values of one field inside an exported response, including SSE data.
fn response_field_values(root: &Value, field: &str) -> Vec<String> {
    fn visit(value: &Value, field: &str, out: &mut Vec<String>) {
        match value {
            Value::String(text) => {
                if let Ok(decoded @ (Value::Array(_) | Value::Object(_))) =
                    serde_json::from_str::<Value>(text)
                {
                    visit(&decoded, field, out);
                } else {
                    for candidate in text.lines().filter_map(|line| line.strip_prefix("data: ")) {
                        if let Ok(decoded) = serde_json::from_str::<Value>(candidate) {
                            visit(&decoded, field, out);
                        }
                    }
                }
            }
            Value::Array(items) => {
                for item in items {
                    visit(item, field, out);
                }
            }
            Value::Object(fields) => {
                if let Some(text) = fields.get(field).and_then(Value::as_str) {
                    out.push(text.to_owned());
                }
                for nested in fields.values() {
                    visit(nested, field, out);
                }
            }
            _ => {}
        }
    }

    let mut out = Vec::new();
    visit(root, field, &mut out);
    out
}

/// The first-turn-prefix cache-bust marker of a request, if any.
fn marker(messages: &Value) -> Option<String> {
    messages.as_array()?.iter().find_map(|message| {
        let text = content_text(&message["content"]);
        text.starts_with("[rid:")
            .then(|| text.split("\n\n").next().unwrap_or(&text).to_owned())
    })
}

fn output_cap(body: &Value) -> Option<u64> {
    body.get("max_completion_tokens")
        .or_else(|| body.get("max_tokens"))
        .or_else(|| body.get("max_output_tokens"))
        .and_then(Value::as_u64)
}

fn is_non_primer_turn(record: &Value, turn: &str, messages: &str) -> bool {
    output_cap(&record["payload"]) != Some(1) && turn_label(&record["payload"][messages]) == turn
}

fn exactly_one<'a>(mut records: impl Iterator<Item = &'a Value>, description: &str) -> &'a Value {
    let record = records
        .next()
        .unwrap_or_else(|| panic!("missing {description}"));
    assert!(records.next().is_none(), "duplicate {description}");
    record
}

/// Ignore only the cache-bust prefix when comparing stable conversation history.
fn history_without_marker(messages: &Value) -> Vec<Value> {
    messages
        .as_array()
        .expect("messages is an array")
        .iter()
        .map(|message| {
            let mut normalized = message.clone();
            if let Some(text) = message["content"].as_str()
                && text.starts_with("[rid:")
            {
                normalized["content"] = text
                    .split_once("\n\n")
                    .map_or("", |(_, remainder)| remainder)
                    .into();
            }
            normalized
        })
        .collect()
}

/// The first replay after a primer carries its history but not its one-token reply.
fn continues_primer_history(primer: &Value, candidate: &Value, messages: &str) -> bool {
    let primer_history = history_without_marker(&primer["payload"][messages]);
    let candidate_history = history_without_marker(&candidate["payload"][messages]);
    candidate_history.len() == primer_history.len() + 1
        && candidate_history[..primer_history.len()] == primer_history[..]
}

/// Select lane 0's lap-1 beta replay through its measured beta-0. The exported
/// conversation id distinguishes it from later overrun instances.
fn expected_lane_0_lap_1<'a>(raw: &'a [Value], messages: &str) -> &'a Value {
    let beta_0 = exactly_one(
        raw.iter().filter(|record| {
            is_non_primer_turn(record, "beta-0", messages)
                && record["metadata"]["slice_lane"].as_u64() == Some(0)
        }),
        "lane 0 in-slice beta-0",
    );
    let instance = beta_0["metadata"]["conversation_id"]
        .as_str()
        .expect("in-slice beta-0 has an exported conversation id");
    exactly_one(
        raw.iter().filter(|record| {
            is_non_primer_turn(record, "beta-1", messages)
                && record["metadata"]["conversation_id"].as_str() == Some(instance)
        }),
        &format!("lane 0 beta-1 in conversation {instance}"),
    )
}

/// Assert primer continuity on the actual no-reply continuation, not on whichever
/// beta-1 arrived first or happened to receive the primer RID. Later legitimate
/// overrun beta-1 captures do not participate in these three expected instances.
fn assert_beta_primer_continuity(raw: &[Value]) {
    assert_beta_primer_continuity_in(raw, "messages");
}

/// [`assert_beta_primer_continuity`] for a payload whose turns live under
/// `messages` (`messages` for Chat and Anthropic Messages, `input` for
/// Responses).
fn assert_beta_primer_continuity_in(raw: &[Value], messages: &str) {
    let primer = exactly_one(
        raw.iter().filter(|record| {
            output_cap(&record["payload"]) == Some(1)
                && turn_label(&record["payload"][messages]) == "beta-0"
        }),
        "lane 0 beta primer",
    );
    let resumed = exactly_one(
        raw.iter().filter(|record| {
            is_non_primer_turn(record, "beta-1", messages)
                && record["metadata"]["outside_slice"] == true
                && continues_primer_history(primer, record, messages)
        }),
        "lane 0 no-reply primer continuation",
    );
    let lane_1 = exactly_one(
        raw.iter().filter(|record| {
            is_non_primer_turn(record, "beta-1", messages)
                && record["metadata"]["slice_lane"].as_u64() == Some(1)
        }),
        "lane 1 in-slice beta-1",
    );
    let lane_0_lap_1 = expected_lane_0_lap_1(raw, messages);
    assert_eq!(
        lane_0_lap_1["metadata"]["outside_slice"], true,
        "{lane_0_lap_1}"
    );

    let primer_marker = marker(&primer["payload"][messages]);
    let resumed_marker = marker(&resumed["payload"][messages]);
    assert_eq!(
        resumed_marker, primer_marker,
        "the actual no-reply continuation must carry its primer's RID"
    );
    let expected_markers = [resumed, lane_1, lane_0_lap_1].map(|record| {
        marker(&record["payload"][messages]).expect("expected beta replay has a RID")
    });
    assert_eq!(
        expected_markers.iter().collect::<BTreeSet<_>>().len(),
        3,
        "the three expected lane instances own distinct RIDs: {expected_markers:#?}"
    );
}

#[test]
fn beta_primer_continuity_ignores_capture_order() {
    let user = |rid: &str, turn: &str| serde_json::json!({"role": "user", "content": format!("[rid:{rid}]\n\n{turn}")});
    let assistant = |text: &str| serde_json::json!({"role": "assistant", "content": text});
    let record = |messages: Vec<Value>,
                  output_cap: u64,
                  instance: u64,
                  slice_lane: Option<u64>,
                  outside_slice: bool| {
        serde_json::json!({
            "payload": {"messages": messages, "max_tokens": output_cap},
            "metadata": {
                "conversation_id": format!("phase-1::beta::instance-{instance}"),
                "slice_lane": slice_lane,
                "outside_slice": outside_slice,
            },
        })
    };
    let primer = record(vec![user("primer", "beta-0")], 1, 0, None, false);
    let resumed = record(
        vec![user("primer", "beta-0"), user("primer", "beta-1")],
        4,
        2,
        None,
        true,
    );
    let lane_1_beta_0 = record(vec![user("lane-1", "beta-0")], 4, 3, None, true);
    let lane_1 = record(
        vec![
            user("lane-1", "beta-0"),
            assistant("lane 1 beta-0 reply"),
            user("lane-1", "beta-1"),
        ],
        4,
        3,
        Some(1),
        false,
    );
    let lane_0_lap_1_beta_0 = record(vec![user("lane-0-lap-1", "beta-0")], 4, 4, Some(0), false);
    let lane_0_lap_1 = record(
        vec![
            user("lane-0-lap-1", "beta-0"),
            assistant("lane 0 lap 1 beta-0 reply"),
            user("lane-0-lap-1", "beta-1"),
        ],
        4,
        4,
        None,
        true,
    );
    let extra_overrun = record(
        vec![
            user("extra-overrun", "beta-0"),
            assistant("extra overrun beta-0 reply"),
            user("extra-overrun", "beta-1"),
        ],
        4,
        5,
        None,
        true,
    );
    let in_order = vec![
        primer.clone(),
        resumed.clone(),
        lane_1_beta_0.clone(),
        lane_1.clone(),
        lane_0_lap_1_beta_0.clone(),
        lane_0_lap_1.clone(),
        extra_overrun.clone(),
    ];
    let reordered = vec![
        lane_1.clone(),
        extra_overrun,
        lane_0_lap_1.clone(),
        lane_1_beta_0,
        primer,
        lane_0_lap_1_beta_0,
        resumed,
    ];
    assert_beta_primer_continuity(&in_order);
    assert_beta_primer_continuity(&reordered);

    // A first-non-primer-beta-1 lookup fails this valid capture order.
    let old_selection = reordered
        .iter()
        .find(|record| is_non_primer_turn(record, "beta-1", "messages"))
        .and_then(|record| marker(&record["payload"]["messages"]));
    assert_ne!(old_selection.as_deref(), Some("[rid:primer]"));

    // Assigning the primer RID to lane 1 does not hide a fresh RID on the actual
    // no-reply continuation: history selects it independently of its marker.
    let wrong_resumed = record(
        vec![user("fresh", "beta-0"), user("fresh", "beta-1")],
        4,
        2,
        None,
        true,
    );
    let wrong_lane_1_beta_0 = record(vec![user("primer", "beta-0")], 4, 3, None, true);
    let wrong_lane_1 = record(
        vec![
            user("primer", "beta-0"),
            assistant("wrongly assigned primer reply"),
            user("primer", "beta-1"),
        ],
        4,
        3,
        Some(1),
        false,
    );
    let wrong_assignment = vec![
        in_order[0].clone(),
        wrong_resumed,
        wrong_lane_1_beta_0,
        wrong_lane_1,
        in_order[4].clone(),
        in_order[5].clone(),
    ];
    let wrong_markers = [
        &wrong_assignment[1],
        &wrong_assignment[3],
        &wrong_assignment[5],
    ]
    .map(|record| marker(&record["payload"]["messages"]).expect("wrong-assignment RID"));
    assert_eq!(wrong_markers.iter().collect::<BTreeSet<_>>().len(), 3);
    assert_eq!(
        wrong_markers
            .iter()
            .filter(|candidate| candidate.as_str() == "[rid:primer]")
            .count(),
        1,
        "a distinct-RIDs-plus-one-primer check would accept this wrong assignment"
    );
    assert!(
        std::panic::catch_unwind(|| assert_beta_primer_continuity(&wrong_assignment)).is_err(),
        "a wrong RID assignment must fail the direct continuation assertion"
    );
}

/// Run the fixture's loop on the graph engine with `topology` spelling the
/// process layout, returning the run and its wall time.
fn run_graph_loop(h: &AIPerfHarness, topology: &str) -> (RunResult, std::time::Duration) {
    run_graph_loop_endpoint(h, "chat", topology)
}

/// [`run_graph_loop`] through the selected HTTP endpoint dialect.
fn run_graph_loop_endpoint(
    h: &AIPerfHarness,
    endpoint: &str,
    topology: &str,
) -> (RunResult, std::time::Duration) {
    run_graph_loop_endpoint_with_phase_start(h, endpoint, topology, true)
}

/// Run with either burst or the oracle's spread primer ramp.
fn run_graph_loop_endpoint_with_phase_start(
    h: &AIPerfHarness,
    endpoint: &str,
    topology: &str,
    burst_phase_starts: bool,
) -> (RunResult, std::time::Duration) {
    let fixture = fixture();
    let phase_start = if burst_phase_starts {
        "--burst-phase-starts"
    } else {
        ""
    };
    let started = std::time::Instant::now();
    let r = h.run_timeout(
        &format!(
            "--scenario agentperf-v2 --replay-engine graph --model test-model --url {} \
             --endpoint-type {endpoint} --input-file {fixture} --custom-dataset-type dag_jsonl --concurrency 2 \
             {phase_start} --export-level raw --ui simple {topology}",
            h.mock.url
        ),
        300,
    );
    (r, started.elapsed())
}

/// The fixture's expected slices: lane index to the authored turns measured
/// in its slice.
fn expected_slices() -> BTreeMap<u64, Vec<String>> {
    BTreeMap::from([
        (
            0,
            ["alpha-0", "alpha-1", "alpha-2", "beta-0", "fork-1", "sub-0"]
                .map(str::to_owned)
                .to_vec(),
        ),
        (
            1,
            ["beta-1", "beta-2", "fork-0", "sub-1"]
                .map(str::to_owned)
                .to_vec(),
        ),
    ])
}

/// What the run's artifacts measured: slice turns by lane, the warmup
/// (primer) turns, and the count of load requests outside every slice.
fn measured_slices(r: &RunResult) -> (BTreeMap<u64, Vec<String>>, Vec<String>, usize) {
    let records = r.artifacts.jsonl();
    let mut slices: BTreeMap<u64, Vec<String>> = BTreeMap::new();
    let mut outside = 0_usize;
    let mut primed = Vec::new();
    let raw = r.artifacts.raw_records();
    let label_by_request: BTreeMap<String, String> = raw
        .iter()
        .filter_map(|record| {
            Some((
                record["metadata"]["x_request_id"].as_str()?.to_owned(),
                turn_label(&record["payload"]["messages"]),
            ))
        })
        .collect();
    for record in &records {
        let metadata = &record["metadata"];
        let request_id = metadata["x_request_id"].as_str().expect("x_request_id");
        let label = label_by_request
            .get(request_id)
            .unwrap_or_else(|| panic!("no raw record for {request_id}"))
            .clone();
        // Primers are exported in the warmup phase, outside every slice
        // accounting.
        if metadata["benchmark_phase"] == "warmup" {
            assert!(metadata.get("slice_lane").is_none(), "{metadata}");
            assert!(metadata.get("outside_slice").is_none(), "{metadata}");
            primed.push(label);
            continue;
        }
        match (metadata.get("slice_lane"), metadata.get("outside_slice")) {
            (Some(lane), None) => slices
                .entry(lane.as_u64().expect("slice_lane is a lane index"))
                .or_default()
                .push(label),
            (None, Some(Value::Bool(true))) => outside += 1,
            other => panic!("{label}: unexpected slice fields {other:?} in {metadata}"),
        }
    }
    primed.sort();
    for turns in slices.values_mut() {
        turns.sort();
    }
    (slices, primed, outside)
}

/// The loop's phase split as exported. Primers run in the synthesized WARMUP,
/// which has no authored origin, so their rows carry only `phase_kind`; every
/// replay runs in the one authored profiling phase (authored index 0). Every
/// primer settles before PROFILING issues, exported rows classify primers as
/// warmup and replays as profiling, and the lone authored phase writes no
/// phase manifest (no warmup artifact).
fn assert_loop_phase_split(r: &RunResult) {
    let raw = r.artifacts.raw_records();
    let mut primer_ids = BTreeSet::new();
    for record in &raw {
        let metadata = &record["metadata"];
        if output_cap(&record["payload"]) == Some(1) {
            primer_ids.insert(metadata["x_request_id"].as_str().expect("x_request_id"));
            assert_eq!(metadata["phase_kind"], "warmup", "{record}");
            assert!(
                metadata.get("phase_index").is_none()
                    && metadata.get("phase_name").is_none()
                    && metadata.get("profiling_index").is_none(),
                "the synthesized WARMUP carries no authored identity: {record}"
            );
        } else {
            assert_eq!(metadata["phase_kind"], "profiling", "{record}");
            assert_eq!(metadata["phase_index"], 0, "{record}");
            assert_eq!(metadata["phase_name"], "profiling", "{record}");
            assert_eq!(metadata["profiling_index"], 0, "{record}");
        }
    }
    let warmup_drained = raw
        .iter()
        .filter(|record| output_cap(&record["payload"]) == Some(1))
        .filter_map(|record| record["metadata"]["request_end_ns"].as_u64())
        .max();
    let profiling_issued = raw
        .iter()
        .filter(|record| output_cap(&record["payload"]) != Some(1))
        .filter_map(|record| record["metadata"]["credit_issued_ns"].as_u64())
        .min()
        .expect("profiling issue timestamp");
    if let Some(warmup_drained) = warmup_drained {
        assert!(
            profiling_issued >= warmup_drained,
            "every primer must settle in WARMUP before PROFILING issues: {raw:#?}"
        );
    }
    for row in r.artifacts.jsonl() {
        let metadata = &row["metadata"];
        let id = metadata["x_request_id"].as_str().expect("x_request_id");
        let expected = if primer_ids.contains(id) {
            "warmup"
        } else {
            "profiling"
        };
        assert_eq!(metadata["benchmark_phase"], expected, "{row}");
    }
    assert!(
        r.artifacts.find_file("**/phase_manifest.json").is_none(),
        "the synthesized WARMUP is not an authored phase, so a loop writes no phase manifest"
    );
}

#[tokio::test]
async fn agentperf_v2_loop_on_the_graph_engine_measures_slices_and_stops_itself() {
    let mut cfg = tuned_mock_config(5.0, 1.0);
    cfg.request_capture_capacity = 1024;
    let h = AIPerfHarness::new_with(cfg).await;
    let (r, elapsed) = run_graph_loop(&h, "");
    assert!(r.success(), "run failed: {}", r.output());
    let raw = r.artifacts.raw_records();
    let primers: Vec<&Value> = raw
        .iter()
        .filter(|record| output_cap(&record["payload"]) == Some(1))
        .collect();
    assert_eq!(
        primers.len(),
        2,
        "WARMUP actually sent its primers: {raw:#?}"
    );
    // Burst bypasses the primer ramp: the scenario's 300 s ramp would put the
    // second primer about 150 s after the first. Allow generous scheduling
    // slack, far below that.
    let primer_issues: Vec<u64> = primers
        .iter()
        .map(|record| {
            record["metadata"]["credit_issued_ns"]
                .as_u64()
                .expect("primer issue timestamp")
        })
        .collect();
    let spread = primer_issues.iter().max().unwrap() - primer_issues.iter().min().unwrap();
    assert!(
        spread < 30_000_000_000,
        "burst must issue every primer at once, not over the ramp ({spread} ns apart): {raw:#?}"
    );
    assert_loop_phase_split(&r);
    // The scenario's time limit is 12 hours; the run ended because every lane
    // finished its slice.
    assert!(
        elapsed < std::time::Duration::from_secs(240),
        "the loop did not stop on its own"
    );
    let log = r.output();
    assert!(log.contains("passed its slice, 0 left"), "{log}");
    // The loop finish ended issuance, so the duration expiring while the slow
    // request is still on the wire is not a sending timeout (the runner's
    // `timeout_triggered`, exported as `duration_expired`).
    assert!(
        log.contains("Waiting for event 'profiling phase sending'"),
        "{log}"
    );
    assert!(
        !log.contains("elapsed for event 'profiling phase sending'"),
        "the finished loop's sending wait timed out: {log}"
    );
    assert!(!log.contains("slices unfinished"), "{log}");
    // Graph execution keeps the generic default-on affinity derivation, so
    // the wire matches the AgentPerf v2 oracle fork's `X-Session-Affinity`.
    assert_chat_session_affinity_derived(&h.mock.state.request_captures());

    // Every request on the wire, labelled by the authored turn it replays.
    let wire: Vec<Value> = h
        .mock
        .state
        .request_captures()
        .iter()
        .filter(|capture| capture.route.ends_with("/chat/completions"))
        .map(|capture| serde_json::from_slice(&capture.body).expect("JSON request body"))
        .collect();
    // Priming: one one-token request per chain live at lane 0's entry — the
    // root and its spawned subagent — and nothing for lane 1, which enters at
    // its root's start. Each carries the chain's history up to its last
    // pre-entry turn.
    let primers: Vec<&Value> = wire
        .iter()
        .filter(|body| output_cap(body) == Some(1))
        .collect();
    let mut primer_turns: Vec<String> = primers
        .iter()
        .map(|body| turn_label(&body["messages"]))
        .collect();
    primer_turns.sort();
    assert_eq!(primer_turns, ["beta-0", "sub-0"], "{primers:#?}");
    // Network capture order is scheduling-dependent. The spread-mode e2e below
    // checks root-first issue ordering through credit timestamps instead.
    for body in &wire {
        if output_cap(body) != Some(1) {
            assert_eq!(output_cap(body), Some(4), "{body}");
        }
        // The scenario's first-turn-prefix cache bust marks every request.
        assert!(marker(&body["messages"]).is_some(), "{body}");
    }
    // Lane 0's resumed root continues under its primer's marker, so it
    // reaches the prefix the primer built.
    assert_beta_primer_continuity(&r.artifacts.raw_records());

    // profile_export.jsonl keeps every profiling request; slice requests carry
    // `slice_lane`, load requests `outside_slice: true`, never both.
    let (slices, primed, outside) = measured_slices(&r);
    let records = r.artifacts.jsonl();
    let raw = r.artifacts.raw_records();
    let initial_issue_ns = |label: &str| {
        raw.iter()
            .filter(|record| {
                raw_turn(record) == label && record["metadata"]["outside_slice"] == true
            })
            .filter_map(|record| record["metadata"]["credit_issued_ns"].as_u64())
            .min()
            .unwrap_or_else(|| panic!("no initial raw issue for {label}: {raw:#?}"))
    };
    let sub_issue = initial_issue_ns("sub-1");
    let beta_issue = initial_issue_ns("beta-1");
    // Recorded: sub-1 at 15:00.050, beta-1 at 15:00.100. Burst anchors only
    // the earliest chain, so beta-1 keeps its 50 ms lag; a collapsed anchor
    // would issue both at once. The bound keeps half the lag as margin for a
    // late sub-1 dispatch, which would shrink the observed gap.
    assert!(
        beta_issue >= sub_issue + 25_000_000,
        "burst must not collapse sub-1's recorded 50 ms lead over beta-1: {raw:#?}"
    );
    assert_eq!(primed, ["beta-0", "sub-0"]);
    assert_eq!(slices, expected_slices());
    assert!(
        outside > 0,
        "burn-in and overrun requests are exported: {} records, {} raw, {} on the wire",
        records.len(),
        raw.len(),
        wire.len()
    );

    // Latency and token figures count slice requests only.
    assert_eq!(r.artifacts.request_count(), 10.0);
}

#[tokio::test]
async fn agentperf_v2_graph_loop_spreads_primers_inside_warmup_before_profiling() {
    let mut cfg = tuned_mock_config(5.0, 1.0);
    cfg.request_capture_capacity = 1024;
    let h = AIPerfHarness::new_with(cfg).await;
    let (r, _) = run_graph_loop_endpoint_with_phase_start(&h, "chat", "", false);
    assert!(r.success(), "spread-mode run failed: {}", r.output());

    let raw = r.artifacts.raw_records();
    let mut primers: Vec<&Value> = raw
        .iter()
        .filter(|record| output_cap(&record["payload"]) == Some(1))
        .collect();
    assert_eq!(primers.len(), 2, "WARMUP sent both primers: {raw:#?}");
    primers.sort_by_key(|record| record["metadata"]["credit_issued_ns"].as_u64());
    let issued: Vec<u64> = primers
        .iter()
        .map(|record| {
            record["metadata"]["credit_issued_ns"]
                .as_u64()
                .expect("primer issue timestamp")
        })
        .collect();
    // The scenario's ramp spreads the second of two primers half a ramp after
    // the first; burst would issue both within milliseconds. Only a first
    // primer delayed by most of that half-ramp could shrink the gap below 1 s.
    assert!(
        issued[1] >= issued[0] + 1_000_000_000,
        "spread mode must exercise a real primer ramp, not burst or zero offsets: {raw:#?}"
    );
    let labels: Vec<String> = primers.iter().map(|record| raw_turn(record)).collect();
    assert_eq!(
        labels,
        ["beta-0", "sub-0"],
        "the root primer is issued before its child in spread mode"
    );

    // The ramp and every primer response belong to WARMUP, before PROFILING.
    assert_loop_phase_split(&r);
    assert_beta_primer_continuity(&raw);
}

#[tokio::test]
async fn graph_and_trajectory_loops_measure_the_same_authored_turns() {
    let mut cfg = tuned_mock_config(5.0, 1.0);
    cfg.request_capture_capacity = 1024;
    let h = AIPerfHarness::new_with(cfg).await;
    // The trajectory engine replays recorded history only, so give both
    // engines the same explicit recorded-response context rather than asking
    // it to accept the fixture's default live-response mode.
    let mut rows: Vec<Value> = std::fs::read_to_string(fixture())
        .expect("loop fixture")
        .lines()
        .map(|line| serde_json::from_str(line).expect("loop fixture JSON"))
        .collect();
    for row in &mut rows {
        row["context_mode"] = Value::String("deltas_with_responses".into());
    }
    let input = write_jsonl(h.artifact_path(), "recorded-loop.dag.jsonl", &rows);
    let run = |engine: &str| {
        h.run_timeout(
            &format!(
                "--scenario agentperf-v2 --replay-engine {engine} --model test-model --url {} \
                 --endpoint-type chat --input-file {input} --custom-dataset-type dag_jsonl \
                 --concurrency 2 --burst-phase-starts --export-level raw --ui simple",
                h.mock.url,
                input = input.display()
            ),
            300,
        )
    };
    let graph = run("graph");
    assert!(graph.success(), "graph failed: {}", graph.output());
    let trajectory = run("trajectory");
    assert!(
        trajectory.success(),
        "trajectory failed: {}",
        trajectory.output()
    );

    let (graph_slices, graph_primers, _) = measured_slices(&graph);
    let (trajectory_slices, trajectory_primers, _) = measured_slices(&trajectory);
    assert_eq!(graph_primers, trajectory_primers);
    assert_eq!(
        graph_slices, trajectory_slices,
        "the engines must measure the same per-(conversation, turn) set"
    );
}

/// Exercise the AgentPerf loop through one non-Chat HTTP dialect and inspect
/// its actual request bodies, rather than deriving them in process.
async fn assert_primers_on_live_http(endpoint: &str, route: &str, messages: &str) {
    let mut cfg = tuned_mock_config(5.0, 1.0);
    cfg.request_capture_capacity = 1024;
    let h = AIPerfHarness::new_with(cfg).await;
    let (r, _) = run_graph_loop_endpoint(&h, endpoint, "");
    assert!(r.success(), "{endpoint} run failed: {}", r.output());
    assert!(r.output().contains("passed its slice, 0 left"));
    assert_eq!(r.artifacts.request_count(), 10.0);

    let wire: Vec<Value> = h
        .mock
        .state
        .request_captures()
        .iter()
        .filter(|capture| capture.route.ends_with(route))
        .map(|capture| serde_json::from_slice(&capture.body).expect("JSON request body"))
        .collect();
    let primers: Vec<&Value> = wire
        .iter()
        .filter(|body| output_cap(body) == Some(1))
        .collect();
    let mut primer_turns: Vec<String> = primers
        .iter()
        .map(|body| turn_label(&body[messages]))
        .collect();
    primer_turns.sort();
    assert_eq!(primer_turns, ["beta-0", "sub-0"], "{primers:#?}");
    assert!(
        wire.iter()
            .take(primers.len())
            .all(|body| output_cap(body) == Some(1)),
        "{endpoint}: every primer precedes replay"
    );
    for body in &wire {
        if output_cap(body) != Some(1) {
            assert_eq!(output_cap(body), Some(4), "{endpoint}: {body}");
        }
        assert!(
            marker(&body[messages]).is_some(),
            "{endpoint}: missing first-turn marker: {body}"
        );
    }
    // Select lane 0's no-reply continuation independently of its RID (by
    // its history and its lane's conversation instance), then require the
    // primer's RID on it and distinct RIDs on the other beta chains.
    assert_beta_primer_continuity_in(&r.artifacts.raw_records(), messages);
}

#[tokio::test]
async fn agentperf_v2_graph_loop_primes_messages_on_live_http() {
    assert_primers_on_live_http("messages", "/messages", "messages").await;
}

#[tokio::test]
async fn agentperf_v2_graph_loop_primes_responses_on_live_http() {
    assert_primers_on_live_http("responses", "/responses", "input").await;
}

/// A two-turn live run joins the controlled plain-text reply to its raw body
/// by request ID. Whole-history encoding is the exported ISL oracle; the
/// segment-wise control must differ in both IDs and length, while the first
/// reply-free request remains exactly equal.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn agentperf_v2_live_reply_history_whole_encoding_matches_exported_isl() {
    let captures = std::sync::Arc::new(std::sync::Mutex::new(BTreeMap::new()));
    let seen = captures.clone();
    let app = axum::Router::new().route(
        "/v1/chat/completions",
        axum::routing::post(
            move |headers: axum::http::HeaderMap, body: axum::body::Bytes| {
                let seen = seen.clone();
                async move {
                    let id = headers
                        .get("x-request-id")
                        .and_then(|value| value.to_str().ok())
                        .expect("x-request-id")
                        .to_owned();
                    let body: Value = serde_json::from_slice(&body).unwrap();
                    eprintln!("controlled server received request {id}");
                    seen.lock().unwrap().insert(id, body);
                    let stream = concat!(
                        "data: {\"id\":\"chatcmpl-agentperf-bpe\",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":\"test-model\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"world\"},\"finish_reason\":null}]}\n\n",
                        "data: {\"id\":\"chatcmpl-agentperf-bpe\",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":\"test-model\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":1,\"total_tokens\":2}}\n\n",
                        "data: [DONE]\n\n"
                    );
                    (
                        [(axum::http::header::CONTENT_TYPE, "text/event-stream")],
                        stream,
                    )
                }
            },
        ),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let mut h = AIPerfHarness::new().await;
    h.mock.url = url;
    let rows = [serde_json::json!({"session_id":"root","turns":[
        {"messages":[{"role":"user","content":"hello"}],"max_tokens":4,"timestamp":0},
        {"messages":[{"role":"user","content":"next"}],"max_tokens":4,"timestamp":450000}
    ]})];
    let input = write_jsonl(h.artifact_path(), "bpe.dag.jsonl", &rows);
    let r = h.run_timeout(
        &format!(
            "--scenario agentperf-v2 --replay-engine graph --model test-model --url {} \
             --endpoint-type chat --input-file {} --custom-dataset-type dag_jsonl \
             --concurrency 1 --burst-phase-starts --export-level raw --ui none --log-level debug",
            h.mock.url,
            input.display()
        ),
        30,
    );
    assert!(r.success(), "run failed: {}", r.output());
    let raw = r.artifacts.raw_records();
    assert!(raw.len() >= 2 && raw.len() % 2 == 0, "{raw:#?}");
    assert!(raw[0]["responses"].to_string().contains("world"));
    assert!(
        raw.iter().any(|record| {
            record["payload"]["messages"]
                .as_array()
                .unwrap()
                .iter()
                .any(|message| message["role"] == "assistant" && message["content"] == "world")
        }),
        "a successor raw body must carry the actual reply: {raw:#?}"
    );
    let captures = captures.lock().unwrap();
    let metrics = r.artifacts.jsonl();
    assert_eq!(metrics.len(), raw.len(), "{metrics:#?}");
    let tokenizer = aiperf_core::tokenizers::TiktokenTokenizer::builtin();
    for (index, record) in raw.iter().enumerate() {
        let id = record["metadata"]["x_request_id"].as_str().unwrap();
        let body = captures
            .get(id)
            .unwrap_or_else(|| panic!("no capture for {id}"));
        assert_eq!(&record["payload"], body, "raw body mismatch for {id}");
        let first_user = body["messages"]
            .as_array()
            .unwrap()
            .iter()
            .find(|message| message["role"] == "user")
            .expect("first user message");
        let first_text = content_text(&first_user["content"]);
        assert!(
            first_text.starts_with("[rid:") && first_text.ends_with("hello"),
            "mandatory first-turn marker: {first_text:?}"
        );
        let history = body["messages"]
            .as_array()
            .unwrap()
            .iter()
            .map(|message| content_text(&message["content"]))
            .collect::<Vec<_>>()
            .join(" ");
        let ids = tokenizer.encode(&history).unwrap();
        let metric = metrics
            .iter()
            .find(|metric| metric["metadata"]["x_request_id"] == id)
            .unwrap_or_else(|| panic!("no metric record for {id}"));
        let exported = metric["metrics"]["input_sequence_length"]["value"]
            .as_u64()
            .expect("client input_sequence_length") as usize;
        assert_eq!(exported, ids.len(), "{index}: {history:?}");
        let last_text = body["messages"]
            .as_array()
            .unwrap()
            .iter()
            .rev()
            .find(|message| message["role"] == "user")
            .map(|message| content_text(&message["content"]))
            .expect("last user message");
        if last_text == first_text {
            assert_eq!(history, first_text);
        } else {
            assert_eq!(last_text, "next");
            assert_eq!(history, format!("{first_text} world next"));
            let segmented = [format!("{first_text} "), "world".into(), " next".into()]
                .into_iter()
                .flat_map(|text| tokenizer.encode(&text).unwrap())
                .collect::<Vec<_>>();
            assert_ne!(ids, segmented);
            assert_ne!(ids.len(), segmented.len());
        }
    }
    drop(captures);
    server.abort();
}

/// The same loop across two worker groups behind the controller: the
/// controller drives every lane, each worker group rebuilds and stamps the
/// lane instances it is handed, and the run measures exactly the
/// single-process slices, primes with one-token requests, and ends on its own
/// once every lane passed its slice. Both worker groups execute lane
/// instances, so the slice marks cross the wire to each of them.
#[tokio::test]
async fn agentperf_v2_graph_loop_runs_across_two_worker_groups() {
    let mut cfg = tuned_mock_config(5.0, 1.0);
    cfg.request_capture_capacity = 1024;
    let h = AIPerfHarness::new_with(cfg).await;
    let (r, elapsed) = run_graph_loop(&h, "--worker-groups 2");
    assert!(r.success(), "run failed: {}", r.output());
    // The controller drives the same WARMUP/PROFILING split: primers in the
    // synthesized WARMUP (no authored identity), replays in authored phase 0.
    assert_loop_phase_split(&r);
    assert!(
        r.artifacts
            .find_file("**/distributed-heartbeat.json")
            .is_some(),
        "two worker groups run behind the controller: {}",
        r.output()
    );
    assert!(
        elapsed < std::time::Duration::from_secs(240),
        "the loop did not stop on its own"
    );
    let log = r.output();
    assert!(log.contains("passed its slice, 0 left"), "{log}");
    assert!(!log.contains("slices unfinished"), "{log}");

    // Priming: the same one-token primers as one process, before any replay.
    let wire: Vec<Value> = h
        .mock
        .state
        .request_captures()
        .iter()
        .filter(|capture| capture.route.ends_with("/chat/completions"))
        .map(|capture| serde_json::from_slice(&capture.body).expect("JSON request body"))
        .collect();
    let mut primer_turns: Vec<String> = wire
        .iter()
        .filter(|body| output_cap(body) == Some(1))
        .map(|body| turn_label(&body["messages"]))
        .collect();
    primer_turns.sort();
    assert_eq!(primer_turns, ["beta-0", "sub-0"]);
    assert!(
        wire.iter()
            .take(primer_turns.len())
            .all(|body| output_cap(body) == Some(1)),
        "every primer is sent before any replay request"
    );
    for body in &wire {
        if output_cap(body) != Some(1) {
            assert_eq!(output_cap(body), Some(4), "{body}");
        }
        assert!(marker(&body["messages"]).is_some(), "{body}");
    }
    // Lane 0's resumed root continues under its primer's marker even when
    // the primer ran on the other worker group.
    assert_beta_primer_continuity(&r.artifacts.raw_records());

    // The single-process slices, primers and load split, merged across groups.
    let (slices, primed, outside) = measured_slices(&r);
    assert_eq!(primed, ["beta-0", "sub-0"]);
    assert_eq!(slices, expected_slices());
    assert!(outside > 0, "burn-in and overrun requests are exported");
    assert_eq!(r.artifacts.request_count(), 10.0);

    // Every lane instance was a controller-routed credit, and both worker
    // groups executed some: the controller's issuer reports its placements
    // per worker group id.
    let summary = log
        .lines()
        .find(|line| line.contains("controller-owned routing completed every phase"))
        .unwrap_or_else(|| panic!("no routing summary: {log}"));
    let placements = &summary[summary.find("placements={").expect(summary)..];
    for group in [0, 1] {
        assert!(
            placements.contains(&format!("{{{group}: "))
                || placements.contains(&format!(", {group}: ")),
            "worker group {group} executed no lane instance: {summary}"
        );
    }
    assert!(
        log.contains("the controller drives the agentperf-v2 graph loop's lanes"),
        "{log}"
    );
}

// ---------------------------------------------------------------------------
// A parent waiting at a SPAWN join at the lane entry.
//
// One 30-minute root, one lane: the fixed 15-minute burn-in puts the entry at
// 15:00. `parent-0` spawns `child`, joined at `parent-2`. At the entry
// `parent-1` and `child-0` are history (primed), `child-1` (15:00.050) is
// live and slow, and `parent-2` (15:00.100) waits at its join. The chop
// re-roots `parent-2` from START at its recorded deadline, which burst
// anchors 50 ms after `child-1`; the join it keeps must still hold it until
// `child-1` returns, seconds later (the oracle's `waiting_on_children`).
// ---------------------------------------------------------------------------

/// Output tokens of the live child turn: about two seconds at the mock's 1 ms
/// ITL, far past the parent's 50 ms join deadline.
const LIVE_CHILD_TOKENS: u64 = 2_000;

fn entry_join_rows() -> Vec<Value> {
    let turn = |content: &str, timestamp: u64| {
        serde_json::json!({
            "messages": [{"role": "user", "content": content}],
            "max_tokens": 4,
            "timestamp": timestamp
        })
    };
    let mut parent0 = turn("parent-0", 0);
    parent0["spawns"] = serde_json::json!([{"children": ["child"], "join_at": 2}]);
    let mut child1 = turn("child-1", 900_050);
    child1["max_tokens"] = serde_json::json!(LIVE_CHILD_TOKENS);
    child1["extra"] = serde_json::json!({"ignore_eos": true});
    vec![
        serde_json::json!({"session_id": "parent", "turns": [
            parent0,
            turn("parent-1", 600_000),
            turn("parent-2", 900_100),
            turn("parent-3", 1_800_000),
        ]}),
        serde_json::json!({"session_id": "child",
            "turns": [turn("child-0", 300_000), child1]}),
    ]
}

/// Run the entry-join loop under `topology` and require the lane's first
/// replay to hold `parent-2` until its live child `child-1` returned.
async fn assert_the_entry_join_waits_for_its_live_child(
    topology: &str,
) -> (AIPerfHarness, RunResult) {
    let mut cfg = tuned_mock_config(5.0, 1.0);
    cfg.request_capture_capacity = 1024;
    let h = AIPerfHarness::new_with(cfg).await;
    let input = write_jsonl(
        h.artifact_path(),
        "entry-join.dag.jsonl",
        &entry_join_rows(),
    );
    let r = h.run_timeout(
        &format!(
            "--scenario agentperf-v2 --replay-engine graph --model test-model --url {} \
             --endpoint-type chat --input-file {} --custom-dataset-type dag_jsonl \
             --concurrency 1 --burst-phase-starts --export-level raw --ui none --log-level info {topology}",
            h.mock.url,
            input.display()
        ),
        300,
    );
    assert!(r.success(), "run failed: {}", r.output());
    let raw = r.artifacts.raw_records();
    let mut primed: Vec<String> = raw
        .iter()
        .filter(|record| output_cap(&record["payload"]) == Some(1))
        .map(raw_turn)
        .collect();
    primed.sort();
    assert_eq!(primed, ["child-0", "parent-1"], "{raw:#?}");
    // The lane's first replay is the chopped instance, so the earliest
    // replay of each turn belongs to it; later laps replay the whole root.
    let first_replay = |label: &str| {
        raw.iter()
            .filter(|record| output_cap(&record["payload"]) != Some(1) && raw_turn(record) == label)
            .min_by_key(|record| record["metadata"]["credit_issued_ns"].as_u64())
            .unwrap_or_else(|| panic!("{label} was never replayed: {raw:#?}"))
    };
    let ns = |record: &Value, field: &str| {
        record["metadata"][field]
            .as_u64()
            .unwrap_or_else(|| panic!("{field} missing: {record:#}"))
    };
    let child = first_replay("child-1");
    let parent = first_replay("parent-2");
    assert!(
        ns(child, "request_end_ns") - ns(child, "credit_issued_ns") >= 1_000_000_000,
        "the live child must outlast the parent's 50 ms join deadline: {child:#}"
    );
    assert!(
        ns(parent, "credit_issued_ns") >= ns(child, "request_end_ns"),
        "the parent left its join before its live child returned: parent {parent:#} child {child:#}"
    );
    // Primers are the synthesized WARMUP and settle before PROFILING issues;
    // every replay is authored profiling phase 0.
    assert_loop_phase_split(&r);

    // The same order on the mock's own clock, independent of the client's
    // exported timestamps: both primers reach the server before any replay,
    // and the lane's first `parent-2` arrives only after its live child
    // `child-1` streamed its ~2 s reply (the 50 ms join deadline alone would
    // have released it within milliseconds of `child-1`'s arrival).
    struct WireRequest {
        turn: String,
        received_at: std::time::Instant,
        is_primer: bool,
        correlation: String,
    }
    let wire: Vec<WireRequest> = h
        .mock
        .state
        .request_captures()
        .iter()
        .filter(|capture| capture.route.ends_with("/chat/completions"))
        .map(|capture| {
            let body: Value = serde_json::from_slice(&capture.body).expect("JSON request body");
            WireRequest {
                turn: turn_label(&body["messages"]),
                received_at: capture.received_at,
                is_primer: output_cap(&body) == Some(1),
                correlation: capture
                    .header("x-correlation-id")
                    .map(|value| String::from_utf8_lossy(value).into_owned())
                    .expect("every chat request carries X-Correlation-ID"),
            }
        })
        .collect();
    let wire_summary: Vec<(&str, bool, &str)> = wire
        .iter()
        .map(|request| {
            (
                request.turn.as_str(),
                request.is_primer,
                request.correlation.as_str(),
            )
        })
        .collect();
    let mut wire_primers: Vec<&str> = wire
        .iter()
        .filter(|request| request.is_primer)
        .map(|request| request.turn.as_str())
        .collect();
    wire_primers.sort();
    assert_eq!(wire_primers, ["child-0", "parent-1"], "{wire_summary:#?}");
    assert!(
        wire.iter().take(2).all(|request| request.is_primer),
        "both primers reach the server before any replay: {wire_summary:#?}"
    );
    let first_on_wire = |label: &str| {
        wire.iter()
            .find(|request| !request.is_primer && request.turn == label)
            .unwrap_or_else(|| panic!("{label} never reached the server: {wire_summary:#?}"))
    };
    let child_on_wire = first_on_wire("child-1");
    let parent_on_wire = first_on_wire("parent-2");
    let held = parent_on_wire
        .received_at
        .saturating_duration_since(child_on_wire.received_at);
    assert!(
        held >= std::time::Duration::from_secs(1),
        "the parent reached the server {held:?} after its live child: it left the join early"
    );

    // Identity continuity, primer to first replay. On the wire the lane's
    // primer instance sends both chains under one `X-Correlation-ID`, and the
    // chopped first replay continues it: the held parent and its live child
    // both carry it.
    let primer_ids: BTreeSet<&str> = wire
        .iter()
        .filter(|request| request.is_primer)
        .map(|request| request.correlation.as_str())
        .collect();
    assert_eq!(primer_ids.len(), 1, "{wire_summary:#?}");
    let lane_identity = *primer_ids.first().expect("one primer identity");
    assert_eq!(
        child_on_wire.correlation, lane_identity,
        "{wire_summary:#?}"
    );
    assert_eq!(
        parent_on_wire.correlation, lane_identity,
        "{wire_summary:#?}"
    );
    // In the exported records each chain keeps its own lineage session
    // (`x_correlation_id` is `{instance}:{lineage_session}`) and the primer's
    // cache-bust marker: `child-1` resumes `child-0`'s session and `parent-2`
    // resumes `parent-1`'s.
    let lineage = |record: &Value| -> String {
        let id = record["metadata"]["x_correlation_id"]
            .as_str()
            .unwrap_or_else(|| panic!("record without x_correlation_id: {record:#}"));
        id.rsplit(':').next().expect("a lineage session").to_owned()
    };
    let primer = |label: &str| {
        exactly_one(
            raw.iter().filter(|record| {
                output_cap(&record["payload"]) == Some(1) && raw_turn(record) == label
            }),
            label,
        )
    };
    for (primed_turn, replay) in [("child-0", child), ("parent-1", parent)] {
        let primed = primer(primed_turn);
        assert_eq!(lineage(replay), lineage(primed), "{replay:#} {primed:#}");
        let primer_marker = marker(&primed["payload"]["messages"]).expect("primer marker");
        assert_eq!(
            marker(&replay["payload"]["messages"]),
            Some(primer_marker),
            "the first replay continues its primer's history: {replay:#}"
        );
    }
    assert_ne!(
        lineage(child),
        lineage(parent),
        "child and parent are distinct chains"
    );

    assert_loop_settled_cleanly(&r);

    let log = r.output();
    assert!(log.contains("passed its slice, 0 left"), "{log}");
    assert!(!log.contains("slices unfinished"), "{log}");
    // The harness owns the artifact directory: return it with the run so the
    // caller can still read the run's artifacts.
    (h, r)
}

/// Every request the loop issued settled cleanly and every measured turn was
/// counted: each raw record is a 200 with no error and no cancellation, each
/// exported row carries no error, the run reports no error request and was
/// not cancelled, and `request_count` is exactly the slice-measured turns.
fn assert_loop_settled_cleanly(r: &RunResult) {
    let raw = r.artifacts.raw_records();
    assert!(!raw.is_empty(), "the loop exported no raw record");
    for record in &raw {
        assert_eq!(record["status"], 200, "{record:#}");
        assert!(record.get("error").is_none_or(Value::is_null), "{record:#}");
        assert_ne!(
            record["metadata"]["was_cancelled"],
            Value::Bool(true),
            "{record:#}"
        );
    }
    let rows = r.artifacts.jsonl();
    assert_eq!(rows.len(), raw.len(), "one exported row per raw record");
    for row in &rows {
        assert!(row.get("error").is_none_or(Value::is_null), "{row:#}");
    }
    let summary = r.artifacts.json();
    let errors = summary
        .pointer("/error_request_count/avg")
        .and_then(Value::as_f64)
        .unwrap_or(0.0);
    assert_eq!(errors, 0.0, "the loop reported error requests: {summary:#}");
    assert!(!r.artifacts.was_cancelled(), "{summary:#}");
    let (slices, _, _) = measured_slices(r);
    let measured: usize = slices.values().map(Vec::len).sum();
    assert!(measured > 0, "no turn was measured");
    assert_eq!(
        r.artifacts.request_count(),
        measured as f64,
        "request_count is exactly the slice-measured turns: {slices:?}"
    );
}

/// The controller's routing ledger from its completion line: every issued
/// credit settled, and settled normally, on the worker groups it reports.
fn assert_full_normal_routing_ledger(log: &str) -> BTreeMap<u32, u64> {
    let summary = log
        .lines()
        .find(|line| line.contains("controller-owned routing completed every phase"))
        .unwrap_or_else(|| panic!("no routing summary: {log}"));
    let count = |field: &str| -> u64 {
        let start = summary
            .find(&format!(" {field}="))
            .unwrap_or_else(|| panic!("{field} missing: {summary}"))
            + field.len()
            + 2;
        summary[start..]
            .split(|c: char| !c.is_ascii_digit())
            .next()
            .and_then(|digits| digits.parse().ok())
            .unwrap_or_else(|| panic!("{field} is not a count: {summary}"))
    };
    let issued = count("issued");
    assert!(issued > 0, "{summary}");
    assert_eq!(count("settled"), issued, "{summary}");
    assert_eq!(count("normal"), issued, "{summary}");
    assert_eq!(count("failed"), 0, "{summary}");
    assert_eq!(count("worker_loss"), 0, "{summary}");
    assert!(summary.contains("evicted_worker_groups=[]"), "{summary}");
    let start = summary
        .find("placements={")
        .unwrap_or_else(|| panic!("no placements: {summary}"))
        + "placements={".len();
    let end = start + summary[start..].find('}').expect(summary);
    let placements: BTreeMap<u32, u64> = summary[start..end]
        .split(", ")
        .filter(|entry| !entry.is_empty())
        .map(|entry| {
            let (group, placed) = entry.split_once(": ").expect(summary);
            (
                group.parse().expect(summary),
                placed.parse().expect(summary),
            )
        })
        .collect();
    assert!(
        placements.keys().all(|group| *group < 2),
        "only worker groups 0 and 1 exist: {summary}"
    );
    assert_eq!(
        placements.values().sum::<u64>(),
        issued,
        "every issued credit has one placement: {summary}"
    );
    placements
}

#[tokio::test]
async fn agentperf_v2_graph_loop_entry_join_waits_for_its_live_child() {
    let (_h, _r) = assert_the_entry_join_waits_for_its_live_child("").await;
}

/// The same lane behind the controller: the worker group that runs the
/// chopped instance holds the parent at its join.
#[tokio::test]
async fn agentperf_v2_graph_loop_entry_join_waits_for_its_live_child_across_two_worker_groups() {
    let (_h, r) = assert_the_entry_join_waits_for_its_live_child("--worker-groups 2").await;
    assert!(
        r.artifacts
            .find_file("**/distributed-heartbeat.json")
            .is_some(),
        "two worker groups run behind the controller: {}",
        r.output()
    );
    let log = r.output();
    assert!(
        log.contains("the controller drives the agentperf-v2 graph loop's lanes"),
        "{log}"
    );
    // The single lane's instances run one at a time, so the placement policy
    // may keep them on one group; what matters is that each was placed once
    // and settled normally.
    assert_full_normal_routing_ledger(&log);
}

// ---------------------------------------------------------------------------
// A conversation SPAWNed by more than one branch (one conversation, two parents).
//
// One 30-minute root, two lanes, 15-minute burn-in: lane 0 enters at 15:00,
// lane 1 at 0:00 (its root's start, so it primes nothing). `r` spawns `x` at
// 0:00, `y` at 5:00 and `x` again at 10:00, all joined at its turn 3; every
// child chain straddles 15:00. The oracle's `_snapshot_for` primes one state
// per branch reference, so lane 0 primes `r`, `x`, `y` and `x` again: four
// one-token requests. On the wire they share the lane instance's
// `X-Correlation-ID`, which the lane's first replay continues; the exported
// records give each copy of `x` its own `x_correlation_id` (lineage session).
// Lane 0's chopped first replay re-roots each live chain at its recorded
// offset from the entry, so every post-entry head sits within 150 ms of 15:00
// and `r-4` carries the loop to 30:00.
// ---------------------------------------------------------------------------

fn repeated_spawn_rows() -> Vec<Value> {
    let turn = |text: &str, timestamp: u64| {
        serde_json::json!({"messages": [{"role": "user", "content": text}],
            "max_tokens": 4, "timestamp": timestamp})
    };
    let mut r0 = turn("r-0", 0);
    r0["spawns"] = serde_json::json!([{"children": ["x"], "join_at": 3}]);
    let mut r1 = turn("r-1", 300_000);
    r1["spawns"] = serde_json::json!([{"children": ["y"], "join_at": 3}]);
    let mut r2 = turn("r-2", 600_000);
    r2["spawns"] = serde_json::json!([{"children": ["x"], "join_at": 3}]);
    vec![
        serde_json::json!({"session_id": "r", "turns": [
            r0, r1, r2, turn("r-3", 900_150), turn("r-4", 1_800_000)]}),
        serde_json::json!({"session_id": "x", "turns": [
            turn("x-0", 700_000), turn("x-1", 900_050)]}),
        serde_json::json!({"session_id": "y", "turns": [
            turn("y-0", 750_000), turn("y-1", 900_100)]}),
    ]
}

/// Run the repeated-spawn loop under `topology` and check that every SPAWN
/// reference primed: on the wire, in the exported warmup rows, and as
/// distinct sessions in the raw records. Every request settles cleanly and
/// exactly the slice-measured turns are counted. The harness owns the
/// artifact directory, so it is returned with the run for the caller to read.
async fn assert_a_repeated_spawn_primes_every_reference(
    topology: &str,
) -> (AIPerfHarness, RunResult) {
    let mut cfg = tuned_mock_config(5.0, 1.0);
    cfg.request_capture_capacity = 1024;
    let h = AIPerfHarness::new_with(cfg).await;
    let input = write_jsonl(
        h.artifact_path(),
        "repeated-spawn.dag.jsonl",
        &repeated_spawn_rows(),
    );
    let r = h.run_timeout(
        &format!(
            "--scenario agentperf-v2 --replay-engine graph --model test-model --url {} \
             --endpoint-type chat --input-file {} --custom-dataset-type dag_jsonl \
             --concurrency 2 --burst-phase-starts --export-level raw --ui simple {topology}",
            h.mock.url,
            input.display()
        ),
        300,
    );
    assert!(r.success(), "run failed: {}", r.output());
    let log = r.output();
    assert!(log.contains("passed its slice, 0 left"), "{log}");
    assert!(!log.contains("slices unfinished"), "{log}");
    assert_loop_phase_split(&r);

    // The wire: one one-token primer per SPAWN reference, `x` twice.
    let wire: Vec<Value> = h
        .mock
        .state
        .request_captures()
        .iter()
        .filter(|capture| capture.route.ends_with("/chat/completions"))
        .map(|capture| serde_json::from_slice(&capture.body).expect("JSON request body"))
        .collect();
    let mut primer_turns: Vec<String> = wire
        .iter()
        .filter(|body| output_cap(body) == Some(1))
        .map(|body| turn_label(&body["messages"]))
        .collect();
    primer_turns.sort();
    assert_eq!(primer_turns, ["r-2", "x-0", "x-0", "y-0"]);

    // The raw records: the four primers are the warmup phase, and each is
    // its own exported session, so the two copies of `x` are distinct streams.
    let raw = r.artifacts.raw_records();
    let primers: Vec<&Value> = raw
        .iter()
        .filter(|record| output_cap(&record["payload"]) == Some(1))
        .collect();
    let mut raw_turns: Vec<String> = primers
        .iter()
        .map(|record| turn_label(&record["payload"]["messages"]))
        .collect();
    raw_turns.sort();
    assert_eq!(raw_turns, ["r-2", "x-0", "x-0", "y-0"], "{raw:#?}");
    let correlation_ids: BTreeSet<&str> = primers
        .iter()
        .map(|record| {
            record["metadata"]["x_correlation_id"]
                .as_str()
                .unwrap_or_else(|| panic!("primer without x_correlation_id: {record}"))
        })
        .collect();
    assert_eq!(
        correlation_ids.len(),
        4,
        "each SPAWN reference primes its own session: {correlation_ids:?}"
    );
    let (_, primed, _) = measured_slices(&r);
    assert_eq!(primed, ["r-2", "x-0", "x-0", "y-0"]);

    // The wire identity is the lane instance's, not the chain's: every primer
    // request carries one `X-Correlation-ID`, and the lane's first replay
    // continues it with exactly the four chains' remainders, both copies of
    // `x` included (a later replay is a fresh instance with its own identity).
    let wire_ids: Vec<(String, Value)> = h
        .mock
        .state
        .request_captures()
        .iter()
        .filter(|capture| capture.route.ends_with("/chat/completions"))
        .map(|capture| {
            let correlation = capture
                .header("x-correlation-id")
                .map(|value| String::from_utf8_lossy(value).into_owned())
                .expect("every chat request carries X-Correlation-ID");
            let body = serde_json::from_slice(&capture.body).expect("JSON request body");
            (correlation, body)
        })
        .collect();
    let primer_ids: BTreeSet<&str> = wire_ids
        .iter()
        .filter(|(_, body)| output_cap(body) == Some(1))
        .map(|(id, _)| id.as_str())
        .collect();
    assert_eq!(
        primer_ids.len(),
        1,
        "lane 0's primer instance sends every chain under one wire identity: {primer_ids:?}"
    );
    let lane_identity = primer_ids.first().expect("one primer identity");
    let mut continued: Vec<String> = wire_ids
        .iter()
        .filter(|(id, body)| id.as_str() == *lane_identity && output_cap(body) != Some(1))
        .map(|(_, body)| turn_label(&body["messages"]))
        .collect();
    continued.sort();
    assert_eq!(continued, ["r-3", "r-4", "x-1", "x-1", "y-1"]);

    // The exported records tell the copies apart: `x_correlation_id` is
    // `{instance}:{lineage_session}`, and the first replay (the requests that
    // carry the primer's cache-bust marker) resumes each primed copy of `x`
    // under the same lineage session it primed.
    let session = |record: &Value| -> String {
        let id = record["metadata"]["x_correlation_id"]
            .as_str()
            .unwrap_or_else(|| panic!("record without x_correlation_id: {record}"));
        id.rsplit(':').next().expect("a lineage session").to_owned()
    };
    let primer_markers: BTreeSet<String> = primers
        .iter()
        .map(|record| marker(&record["payload"]["messages"]).expect("primer marker"))
        .collect();
    assert_eq!(primer_markers.len(), 1, "{primer_markers:?}");
    let mut primed_x: Vec<String> = primers
        .iter()
        .copied()
        .filter(|record| turn_label(&record["payload"]["messages"]) == "x-0")
        .map(session)
        .collect();
    primed_x.sort();
    assert_eq!(primed_x.len(), 2);
    assert_ne!(primed_x[0], primed_x[1]);
    let mut resumed_x: Vec<String> = raw
        .iter()
        .filter(|record| is_non_primer_turn(record, "x-1", "messages"))
        .filter(|record| {
            marker(&record["payload"]["messages"])
                .is_some_and(|marker| primer_markers.contains(&marker))
        })
        .map(session)
        .collect();
    resumed_x.sort();
    assert_eq!(
        resumed_x, primed_x,
        "each primed copy of x resumes under its own lineage session"
    );

    assert_loop_settled_cleanly(&r);
    (h, r)
}

#[tokio::test]
async fn agentperf_v2_graph_loop_primes_every_repeated_spawn_reference() {
    let (_h, _r) = assert_a_repeated_spawn_primes_every_reference("").await;
}

/// The same repeated-spawn loop behind the controller: each worker group
/// rebuilds lane 0's primer from its own lowering, so the copies prime alike.
#[tokio::test]
async fn agentperf_v2_graph_loop_primes_every_repeated_spawn_reference_across_two_worker_groups() {
    let (_h, r) = assert_a_repeated_spawn_primes_every_reference("--worker-groups 2").await;
    assert!(
        r.artifacts
            .find_file("**/distributed-heartbeat.json")
            .is_some(),
        "two worker groups run behind the controller: {}",
        r.output()
    );
    let log = r.output();
    assert!(
        log.contains("the controller drives the agentperf-v2 graph loop's lanes"),
        "{log}"
    );
    // Lane 0's primer is one controller-routed credit carrying all four
    // chains. The controller's ledger: every issued credit, primer included,
    // settled normally, none failed or was lost, no group was evicted, and
    // both worker groups, and only they, executed lane instances. The
    // controller's router places each new lane-instance session on the least
    // loaded group, and the loop's two lanes open PROFILING in one burst, so
    // the second lane's instance lands on the group the first did not take.
    let placements = assert_full_normal_routing_ledger(&log);
    assert_eq!(
        placements.keys().copied().collect::<Vec<_>>(),
        [0, 1],
        "both worker groups, and only they, executed lane instances: {log}"
    );
    assert!(placements.values().all(|placed| *placed > 0), "{log}");
}

// ---------------------------------------------------------------------------
// A loop with nothing to prime.
//
// The same 30-minute, two-lane shape as the repository fixture, but each lane
// enters exactly where a root starts: lane 0 enters `beta` at 15:00 and lane 1
// enters `alpha` at 0:00. No chain has a turn before its lane's entry, so no
// lane primes: WARMUP is empty and ends at once, and PROFILING opens both
// lanes with no continued primer identity.
//
// Expected slices (15-minute burn-in and slices):
// - lane 0: `beta-2` (30:00, exactly `burn_in` into its progress) on lap 0,
//   then `alpha-0..2` on lap 1; ends when lap-1 `beta-0` returns;
// - lane 1: `beta-0`, `beta-1` on lap 0; ends when `beta-2` returns.
// ---------------------------------------------------------------------------

fn unprimed_rows() -> Vec<Value> {
    let turn = |text: &str, timestamp: u64| {
        serde_json::json!({"messages": [{"role": "user", "content": text}],
            "max_tokens": 4, "timestamp": timestamp})
    };
    vec![
        serde_json::json!({"session_id": "alpha", "turns": [
            turn("alpha-0", 0), turn("alpha-1", 300_000), turn("alpha-2", 600_000)]}),
        serde_json::json!({"session_id": "beta", "turns": [
            turn("beta-0", 900_000), turn("beta-1", 1_200_000), turn("beta-2", 1_800_000)]}),
    ]
}

/// Run the all-unprimed two-lane loop under `topology` and check it end to
/// end: no primer on the wire or in the warmup phase, both lanes replayed
/// and measured their slices, and the run ended on its own.
async fn assert_an_all_unprimed_loop_runs_both_lanes(topology: &str) -> (AIPerfHarness, RunResult) {
    let mut cfg = tuned_mock_config(5.0, 1.0);
    cfg.request_capture_capacity = 1024;
    let h = AIPerfHarness::new_with(cfg).await;
    let input = write_jsonl(h.artifact_path(), "unprimed.dag.jsonl", &unprimed_rows());
    let r = h.run_timeout(
        &format!(
            "--scenario agentperf-v2 --replay-engine graph --model test-model --url {} \
             --endpoint-type chat --input-file {} --custom-dataset-type dag_jsonl \
             --concurrency 2 --burst-phase-starts --export-level raw --ui simple {topology}",
            h.mock.url,
            input.display()
        ),
        300,
    );
    assert!(r.success(), "run failed: {}", r.output());
    let log = r.output();
    assert!(log.contains("passed its slice, 0 left"), "{log}");
    assert!(!log.contains("slices unfinished"), "{log}");

    let wire: Vec<Value> = h
        .mock
        .state
        .request_captures()
        .iter()
        .filter(|capture| capture.route.ends_with("/chat/completions"))
        .map(|capture| serde_json::from_slice(&capture.body).expect("JSON request body"))
        .collect();
    assert!(!wire.is_empty(), "nothing reached the wire: {log}");
    for body in &wire {
        assert_eq!(output_cap(body), Some(4), "no lane primes: {body}");
        assert!(marker(&body["messages"]).is_some(), "{body}");
    }
    let raw = r.artifacts.raw_records();
    assert!(
        raw.iter()
            .all(|record| record["metadata"]["phase_kind"] == "profiling"),
        "an empty WARMUP issues nothing: {raw:#?}"
    );
    assert_loop_phase_split(&r);
    // Both lanes replayed and measured their own slice.
    let (slices, primed, outside) = measured_slices(&r);
    assert!(primed.is_empty(), "{primed:?}");
    assert_eq!(
        slices,
        BTreeMap::from([
            (
                0,
                ["alpha-0", "alpha-1", "alpha-2", "beta-2"]
                    .map(str::to_owned)
                    .to_vec(),
            ),
            (1, ["beta-0", "beta-1"].map(str::to_owned).to_vec()),
        ])
    );
    assert!(outside > 0, "burn-in and overrun requests are exported");
    assert_eq!(r.artifacts.request_count(), 6.0);
    // The harness owns the artifact directory: return it with the run so the
    // caller can still read the run's artifacts.
    (h, r)
}

#[tokio::test]
async fn agentperf_v2_graph_loop_without_primers_runs_both_lanes() {
    let (_h, r) = assert_an_all_unprimed_loop_runs_both_lanes("").await;
    // The empty WARMUP still runs ahead of PROFILING: profiling replays the
    // loop as execution phase 1.
    assert!(
        r.output()
            .contains("graph phase 1 replays the agentperf-v2 loop"),
        "{}",
        r.output()
    );
}

/// The same all-unprimed loop behind the controller: its WARMUP issues no
/// credit and PROFILING opens both lanes across the two worker groups.
#[tokio::test]
async fn agentperf_v2_graph_loop_without_primers_runs_across_two_worker_groups() {
    let (_h, r) = assert_an_all_unprimed_loop_runs_both_lanes("--worker-groups 2").await;
    assert!(
        r.artifacts
            .find_file("**/distributed-heartbeat.json")
            .is_some(),
        "two worker groups run behind the controller: {}",
        r.output()
    );
    assert!(
        r.output()
            .contains("the controller drives the agentperf-v2 graph loop's lanes"),
        "{}",
        r.output()
    );
}

// ---------------------------------------------------------------------------
// Loop finish drains without a grace deadline.
//
// A one-hour loop, two lanes, 30-minute slices: lane 0 enters at 45:00 (inside
// `gamma`, primed) and measures 0:00..30:00 of lap 1; lane 1 enters at 15:00
// (inside `beta`, primed, resuming at `beta-1`) and measures 30:00..60:00.
// `beta` straddles lane 0's slice end: `beta-0` (10:00) background-forks a slow
// child at 11:40 inside the slice, and `beta-1` (33:20) is past it. `beta-1` returns
// while the slow fork is still on the wire, which finishes lane 0 and, with
// lane 1 already done, the loop. The phase's duration+grace deadline falls
// before the slow fork returns.
// ---------------------------------------------------------------------------

/// Output tokens of the slow fork: at the mock's 1 ms ITL it streams for about
/// five seconds, past the `--benchmark-duration 2 --benchmark-grace-period 1`
/// deadline.
const SLOW_TOKENS: u64 = 5_000;

fn drain_rows() -> Vec<Value> {
    let turn = |content: &str, timestamp: u64| {
        serde_json::json!({
            "messages": [{"role": "user", "content": content}],
            "max_tokens": 4,
            "timestamp": timestamp
        })
    };
    let mut beta0 = turn("beta-0", 600_000);
    // A background fork: the parent continues to `beta-1` without waiting.
    beta0["forks"] = serde_json::json!([{"child": "slow", "background": true}]);
    let mut slow = turn("slow-0", 700_000);
    slow["max_tokens"] = serde_json::json!(SLOW_TOKENS);
    slow["extra"] = serde_json::json!({"ignore_eos": true});
    vec![
        serde_json::json!({"session_id": "alpha",
            "turns": [turn("alpha-0", 0), turn("alpha-1", 450_000)]}),
        serde_json::json!({"session_id": "beta",
            "turns": [beta0, turn("beta-1", 2_000_000)]}),
        serde_json::json!({"session_id": "slow", "turns": [slow]}),
        serde_json::json!({"session_id": "gamma",
            "turns": [turn("gamma-0", 2_500_000), turn("gamma-1", 3_600_000)]}),
    ]
}

fn raw_turn(record: &Value) -> String {
    turn_label(&record["payload"]["messages"])
}

#[tokio::test]
async fn agentperf_v2_graph_loop_finish_drains_a_slow_slice_request_past_the_deadline() {
    let h = AIPerfHarness::new_with(tuned_mock_config(5.0, 1.0)).await;
    let input = write_jsonl(h.artifact_path(), "drain.dag.jsonl", &drain_rows());
    let r = h.run_timeout(
        &format!(
            "--scenario agentperf-v2 --replay-engine graph --model test-model --url {} \
             --endpoint-type chat --input-file {} --custom-dataset-type dag_jsonl \
             --concurrency 2 --burst-phase-starts --benchmark-duration 2 \
             --benchmark-grace-period 1 --export-level raw --ui none --log-level info",
            h.mock.url,
            input.display()
        ),
        300,
    );
    assert!(r.success(), "run failed: {}", r.output());
    let log = r.output();
    assert!(log.contains("passed its slice, 0 left"), "{log}");
    // The loop finish ended issuance, so the duration expiring while the slow
    // request is still on the wire is not a sending timeout.
    assert!(!log.contains("timeout_triggered=True"), "{log}");

    let raw = r.artifacts.raw_records();
    assert!(
        raw.iter()
            .all(|record| record["status"] == 200 && record["metadata"]["was_cancelled"] == false),
        "the loop drain cancelled a request: {raw:#?}"
    );
    let slow = raw
        .iter()
        .find(|record| raw_turn(record) == "slow-0")
        .unwrap_or_else(|| panic!("the slow fork was never sent: {raw:#?}"));
    // Measured in lane 0's slice, and on the wire past duration + grace.
    assert_eq!(slow["metadata"]["slice_lane"], 0, "{slow:#}");
    let ns = |field: &str| slow["metadata"][field].as_u64().unwrap();
    assert!(
        ns("request_end_ns") - ns("credit_issued_ns") >= 3_000_000_000,
        "the slow fork returned before the duration+grace deadline: {slow:#}"
    );
    let rows = r.artifacts.jsonl();
    assert!(
        rows.iter().any(|row| {
            row["metadata"]["slice_lane"] == 0
                && row["metadata"]["x_request_id"] == slow["metadata"]["x_request_id"]
        }),
        "the slow fork is exported as a measured slice request"
    );
}

/// The control: the same dataset on an ordinary duration-bounded graph run
/// still cancels the slow request at the duration+grace deadline.
#[tokio::test]
async fn an_ordinary_graph_run_still_grace_times_out_the_slow_request() {
    let h = AIPerfHarness::new_with(tuned_mock_config(5.0, 1.0)).await;
    let input = write_jsonl(h.artifact_path(), "drain.dag.jsonl", &drain_rows());
    let r = h.run_timeout(
        &format!(
            "--model test-model --url {} --endpoint-type chat --input-file {} \
             --custom-dataset-type dag_jsonl --concurrency 2 --benchmark-duration 2 \
             --benchmark-grace-period 1 --export-level raw --ui none --log-level info",
            h.mock.url,
            input.display()
        ),
        300,
    );
    assert!(r.success(), "run failed: {}", r.output());
    assert!(
        r.output()
            .contains("elapsed for event 'profiling phase sending'"),
        "an ordinary duration run times out its sending wait: {}",
        r.output()
    );
    let raw = r.artifacts.raw_records();
    let slow: Vec<&Value> = raw
        .iter()
        .filter(|record| raw_turn(record) == "slow-0")
        .collect();
    assert!(!slow.is_empty(), "the slow fork was never sent: {raw:#?}");
    assert!(
        slow.iter()
            .all(|record| record["metadata"]["was_cancelled"] == true),
        "the grace deadline must cancel the slow request: {slow:#?}"
    );
}

/// A dataset cache archive holds only the graph bundle, never the loop plan,
/// so `aiperf cache create` refuses the graph loop instead of writing an
/// archive whose restore would replay an ordinary graph run labelled
/// AgentPerf v2. The restore side (an archive written before this refusal)
/// fails closed in `bind_restored_graph_dataset`, covered by the runtime test
/// `graph_loop_refuses_every_route_that_drops_its_loop_plan`.
#[tokio::test]
async fn agentperf_v2_graph_loop_refuses_the_dataset_cache_archive() {
    let fixture = fixture();
    let h = AIPerfHarness::new().await;
    let dir = tempfile::tempdir().unwrap();
    let looped = dir.path().join("benchmark.yaml");
    std::fs::write(
        &looped,
        format!(
            "schemaVersion: \"2.0\"\nbenchmark:\n  replay_engine: graph\n  scenario: agentperf-v2\n  \
             model: test-model\n  tokenizer: {{name: builtin}}\n  \
             endpoint: {{url: {}, type: chat, streaming: true}}\n  \
             dataset: {{type: file, path: '{fixture}', format: dag_jsonl}}\n  \
             phases: {{type: concurrency, concurrency: 2, duration: 60}}\n",
            h.mock.url,
        ),
    )
    .unwrap();
    let archive = dir.path().join("prepared.tar.zst");
    let created = std::process::Command::new(exec_binary())
        .args(["cache", "create", "--config"])
        .arg(&looped)
        .arg("--output")
        .arg(&archive)
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&created.stderr);
    assert!(
        !created.status.success(),
        "cache create succeeded: {stderr}"
    );
    assert!(
        stderr
            .contains("does not support a materialized prepared-input cache (aiperf cache create)"),
        "{stderr}"
    );
    assert!(!archive.exists(), "a refused cache create wrote an archive");
}

/// A snapshot-mode lane entering mid-chain primes its boundary and then runs
/// the chopped remainder. Replies whose producers were chopped away are absent
/// by construction, not failed/cancelled replies subject to the snapshot
/// missing-reply refusal; the later full replay still captures live replies.
#[tokio::test]
async fn agentperf_v2_snapshot_loop_primes_then_replays_the_chopped_remainder() {
    let mut cfg = tuned_mock_config(5.0, 1.0);
    cfg.request_capture_capacity = 64;
    let h = AIPerfHarness::new_with(cfg).await;
    let user = |text: &str| serde_json::json!({"role":"user","content":text});
    let users = ["snapshot-0", "snapshot-1", "snapshot-2", "snapshot-3"];
    let turns: Vec<Value> = users
        .iter()
        .enumerate()
        .map(|(index, _)| {
            let messages: Vec<Value> = users[..=index].iter().map(|text| user(text)).collect();
            serde_json::json!({
                "messages":messages,
                "max_tokens":4,
                "timestamp":index * 450_000
            })
        })
        .collect();
    let input = write_jsonl(
        h.artifact_path(),
        "snapshot-loop.dag.jsonl",
        &[serde_json::json!({
            "session_id":"snapshot-loop",
            "context_mode":"message_array_without_responses",
            "turns":turns
        })],
    );
    let result = h.run_timeout(
        &format!(
            "--scenario agentperf-v2 --replay-engine graph --model test-model --url {} \
             --endpoint-type chat --input-file {} --custom-dataset-type dag_jsonl \
             --concurrency 1 --burst-phase-starts --export-level raw --ui none",
            h.mock.url,
            input.display()
        ),
        300,
    );
    assert!(
        result.success(),
        "snapshot loop failed: {}",
        result.output()
    );
    let raw = result.artifacts.raw_records();
    assert!(
        raw.iter().all(|record| record["error"].is_null()),
        "a chopped snapshot reply was treated as a failed reply: {raw:#?}"
    );
    let captures = h.mock.state.request_captures();
    let bodies: Vec<Value> = captures
        .iter()
        .filter(|capture| capture.route.ends_with("/chat/completions"))
        .map(|capture| serde_json::from_slice(&capture.body).unwrap())
        .collect();
    assert!(bodies.len() >= 2, "{bodies:#?}");
    assert_eq!(output_cap(&bodies[0]), Some(1), "missing boundary primer");
    assert_eq!(turn_label(&bodies[0]["messages"]), "snapshot-0");
    assert_eq!(output_cap(&bodies[1]), Some(4));
    assert_eq!(turn_label(&bodies[1]["messages"]), "snapshot-1");
    let roles: Vec<&str> = bodies[1]["messages"]
        .as_array()
        .unwrap()
        .iter()
        .map(|message| message["role"].as_str().unwrap())
        .collect();
    assert_eq!(
        roles,
        ["user", "user"],
        "the chopped first replay must omit unavailable pre-frontier replies: {}",
        bodies[1]
    );

    let expected_live = raw
        .iter()
        .find(|record| {
            record["metadata"]["turn_index"] == 0 && output_cap(&record["payload"]) == Some(4)
        })
        .map(|record| response_field_values(&record["responses"], "content").concat())
        .expect("the full replay must produce a non-primer snapshot-0 reply");
    assert!(!expected_live.is_empty(), "empty full-replay reply");
    let later = bodies
        .iter()
        .skip(2)
        .find(|body| turn_label(&body["messages"]) == "snapshot-1")
        .expect("a later full replay must request snapshot-1 after the chopped remainder");
    let messages = later["messages"].as_array().unwrap();
    let assistants: Vec<&Value> = messages
        .iter()
        .filter(|message| message["role"] == "assistant")
        .collect();
    assert_eq!(assistants.len(), 1, "{later}");
    assert_eq!(
        assistants[0]["content"].as_str(),
        Some(expected_live.as_str()),
        "the later full replay must splice the actual snapshot-0 response: {later}"
    );
}
