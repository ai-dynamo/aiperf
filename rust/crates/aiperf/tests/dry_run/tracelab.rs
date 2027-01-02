// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Native-binary integration coverage for TraceLab recorded graph input.

use crate::common;

use std::io::Write;

use common::{
    Artifacts, assert_credits_balanced, assert_request_count, run_without_synthetic_input_tokens,
};
use flate2::{Compression, write::GzEncoder};
use serde_json::json;

fn row(round: u32, second: u32, input: u64, prefix: u64, output: u64) -> serde_json::Value {
    json!({
        "session_id": "claude:native-binary",
        "round_index": round,
        "model": common::MODEL,
        "input_tokens_total": input,
        "prefix_tokens": prefix,
        "newly_append_tokens": input - prefix,
        "output_tokens": output,
        "timing_events": [
            {
                "event_type": if round == 0 { "user_message" } else { "tool_result" },
                "timestamp": format!("2026-08-25T00:00:{second:02}Z")
            },
            {
                "event_type": "text",
                "timestamp": format!("2026-08-25T00:00:{second:02}.010Z")
            }
        ]
    })
}

#[test]
fn native_binary_replays_a_real_gzip_tracelab_graph() {
    let files = tempfile::tempdir().expect("TraceLab fixture directory");
    let path = files.path().join("trace.jsonl.gz");
    let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
    for row in [row(0, 0, 64, 0, 4), row(1, 1, 128, 64, 5)] {
        writeln!(encoder, "{row}").expect("encode TraceLab row");
    }
    std::fs::write(&path, encoder.finish().expect("finish TraceLab gzip"))
        .expect("write TraceLab fixture");
    let path = path.to_str().expect("UTF-8 TraceLab path");

    // `run()` unconditionally adds synthetic-only ISL-shaping flags, which
    // Python's `_reject_file_dataset_incompatible` correctly rejects
    // alongside `--input-file` (see `run_without_synthetic_input_tokens`'s
    // doc comment in common.rs) -- this test authors a file/trace dataset,
    // so it needs that helper instead.
    let run = run_without_synthetic_input_tokens(&[
        "--custom-dataset-type",
        "tracelab",
        "--input-file",
        path,
        "--num-conversations",
        "1",
        "--concurrency",
        "1",
        "--isl-block-size",
        "64",
        "--ignore-trace-delays",
    ]);
    run.assert_success();
    assert_request_count(&run, 2, "TraceLab graph nodes").expect("both rounds execute");
    assert_credits_balanced(&run).expect("TraceLab graph credits balance");
    let output_lengths = run
        .artifacts
        .jsonl()
        .iter()
        .map(|record| Artifacts::metric(record, "output_sequence_length") as u64)
        .collect::<Vec<_>>();
    assert_eq!(output_lengths, [4, 5]);
}

/// Two-round TraceLab session as a JSONL body: round 1 submits 0.990 s after
/// round 0's last output event, so the recorded end-to-start gap is 0.990 s.
/// TraceLab derives think_time as exactly that gap and the unpromoted
/// continuation edge uses the same quantity, so both source-owned arms
/// schedule turn two at 0.990 s + 16 ms sim execution = 1_006_000_000 ns after
/// turn one's start (a start-to-start confusion would give 1_016_000_000 ns);
/// the ordinary-WEKA on/off cases in `weka_nested_timestamp_basis.rs` are the
/// discriminating controls for the flag's effect.
///
/// The first record's first `timing_events` entry is timestamped, so a
/// flags-only run auto-promotes to `fixed_schedule`. That schedule
/// fires turn two at its recorded submission, exactly 1 s after turn one's,
/// whatever the 16 ms response time: 1_000_000_000 ns.
fn two_round_body() -> String {
    [row(0, 0, 64, 0, 4), row(1, 1, 128, 64, 5)]
        .iter()
        .map(|row| row.to_string())
        .collect::<Vec<_>>()
        .join("\n")
        + "\n"
}

/// The two-round session as a plain JSONL corpus file.
fn two_round_corpus() -> (tempfile::TempDir, String) {
    let files = tempfile::tempdir().expect("TraceLab fixture directory");
    let path = files.path().join("trace.jsonl");
    std::fs::write(&path, two_round_body()).expect("write TraceLab fixture");
    (files, path.display().to_string())
}

/// Start-timestamp gap between the two turns in exported records.
fn start_gap_ns(records: &[serde_json::Value]) -> i64 {
    let mut starts = records
        .iter()
        .map(|record| {
            assert!(record["error"].is_null(), "{record}");
            record["metadata"]["request_start_monotonic_ns"]
                .as_i64()
                .expect("raw start timestamp")
        })
        .collect::<Vec<_>>();
    starts.sort_unstable();
    assert_eq!(starts.len(), 2, "one record per turn");
    starts[1] - starts[0]
}

/// The resolved profiling phase type echoed in the exported summary.
fn profiling_phase_type(run: &common::Run) -> String {
    let summary = run.artifacts.summary();
    let phases = summary["input_config"]["phases"]
        .as_array()
        .expect("resolved phases");
    let profiling = phases
        .iter()
        .find(|phase| phase["kind"] == "profiling")
        .unwrap_or_else(|| panic!("no profiling phase: {summary:#}"));
    profiling["type"]
        .as_str()
        .expect("profiling phase type")
        .to_owned()
}

/// File route: replay the two-round session with `extra` flags.
fn replay_two_round_session(extra: &[&str]) -> common::Run {
    let (_guard, path) = two_round_corpus();
    let mut args = vec![
        "--custom-dataset-type",
        "tracelab",
        "--input-file",
        path.as_str(),
        "--num-conversations",
        "1",
        "--concurrency",
        "1",
        "--isl-block-size",
        "64",
    ];
    args.extend_from_slice(extra);
    let run = run_without_synthetic_input_tokens(&args);
    run.assert_success();
    assert_request_count(&run, 2, "TraceLab graph nodes").expect("both rounds execute");
    assert_credits_balanced(&run).expect("TraceLab graph credits balance");
    run
}

/// The first record's `timing_events[0].timestamp` promotes a
/// flags-only TraceLab run to `fixed_schedule`, and the raw records show turn
/// two dispatched at its recorded submission instant, not at the recorded
/// end-to-start gap after turn one's response.
#[test]
fn tracelab_first_timing_event_promotes_the_recorded_fixed_schedule() {
    let run = replay_two_round_session(&[]);
    assert_eq!(profiling_phase_type(&run), "fixed_schedule");
    assert_eq!(
        start_gap_ns(&run.artifacts.jsonl()),
        1_000_000_000,
        "the promoted schedule fires turn two at its recorded submission, 1 s after turn one"
    );
}

#[test]
fn tracelab_think_time_only_replays_the_recorded_end_to_start_gap() {
    let run = replay_two_round_session(&["--use-think-time-only"]);
    assert_ne!(
        profiling_phase_type(&run),
        "fixed_schedule",
        "--use-think-time-only suppresses promotion so the flag takes effect"
    );
    assert_eq!(
        start_gap_ns(&run.artifacts.jsonl()),
        1_006_000_000,
        "think-time replay schedules turn two at the recorded end-to-start gap"
    );
}

#[test]
fn tracelab_unpromoted_replay_uses_the_same_recorded_end_to_start_gap() {
    let run = replay_two_round_session(&["--no-fixed-schedule"]);
    assert_ne!(profiling_phase_type(&run), "fixed_schedule");
    assert_eq!(
        start_gap_ns(&run.artifacts.jsonl()),
        1_006_000_000,
        "the unpromoted continuation delay is the recorded end-to-start gap"
    );
}

/// `--ignore-trace-delays` suppresses promotion: a fixed schedule would replay
/// the recorded starts and quietly ignore the flag. Without promotion the
/// graph arm drops the recorded gap, so turn two fires once turn one's
/// response completes — sooner than either recorded schedule.
#[test]
fn tracelab_ignore_trace_delays_suppresses_promotion_and_the_recorded_gap() {
    let run = replay_two_round_session(&["--ignore-trace-delays"]);
    assert_ne!(profiling_phase_type(&run), "fixed_schedule");
    let gap = start_gap_ns(&run.artifacts.jsonl());
    assert!(
        gap < 1_000_000_000,
        "ignored delays fire turn two before any recorded instant: {gap} ns"
    );
}

/// A strict native `RunRequestV2` carrying a public `tracelab` dataset whose
/// source is `source_url`, with `use_think_time_only` authored iff
/// `think_time_only`.
fn tracelab_public_request(
    source_url: &str,
    artifact_dir: &std::path::Path,
    think_time_only: bool,
) -> serde_json::Value {
    let mut dataset = json!({
        "type": "public",
        "name": "tracelab-public",
        "format": "tracelab",
        "sampling": "sequential",
        "options": {"block_size": 64},
        "source": {"type": "url", "url": source_url}
    });
    if think_time_only {
        dataset["synthesis"] = json!({
            "speedup_ratio": 1.0,
            "prefix_len_multiplier": 1.0,
            "prefix_root_multiplier": 1,
            "prompt_len_multiplier": 1.0,
            "output_len_multiplier": 1.0,
            "use_think_time_only": true
        });
    }
    let mut request = common::graph_request(dataset, artifact_dir, "tracelab-public");
    request["run"]["cfg"]["phases"][0]["requests"] = json!(2);
    // The exact 1_006_000_000 ns gap assertion states its timing model:
    // sim clock, 10 ms TTFT, 2 ms ITL, no jitter (the dry-run defaults, made
    // explicit so the proof does not silently depend on them).
    request["run"]["cfg"]["transport"] = json!({
        "type": "dry_run",
        "clock": "sim",
        "ttft_ms": 10.0,
        "itl_ms": 2.0,
        "ttft_jitter_cv": 0.0,
        "itl_jitter_cv": 0.0
    });
    // The per-record JSONL export is opt-in on the closed run; the timing
    // proof reads request_start_monotonic_ns from it.
    request["run"]["cfg"]["artifacts"] = json!({
        "trace": false,
        "inputs_path": "inputs.json",
        "records_path": "profile_export.jsonl"
    });
    request
}

/// The exported start gap from the artifact dir's `profile_export.jsonl`.
fn exported_start_gap_ns(artifact_dir: &std::path::Path) -> i64 {
    start_gap_ns(&common::artifact_json::read_jsonl_required(
        &artifact_dir.join("profile_export.jsonl"),
    ))
}

/// Strict-native public route: fetch the two-round body, run to terminal, and
/// return (second-turn start gap, fetch hits).
fn strict_native_public_gap(think_time_only: bool) -> (i64, usize) {
    let listener = common::LoopbackFetchCounter::start(&two_round_body());
    let scratch = tempfile::tempdir().expect("artifact tempdir");
    let request = tracelab_public_request(&listener.url, scratch.path(), think_time_only);
    let output = common::run_execute_v2(&request);
    assert!(
        output.status.success(),
        "the public tracelab run exits successfully: stdout={} stderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let terminal = common::terminal_envelope(&output);
    assert_eq!(
        terminal["success"], true,
        "the public tracelab run completes: {terminal}"
    );
    let gap = exported_start_gap_ns(scratch.path());
    (gap, listener.hits())
}

#[test]
fn strict_native_tracelab_public_think_time_only_replays_the_recorded_gap() {
    let (gap, hits) = strict_native_public_gap(true);
    assert!(hits >= 1, "the loopback source is actually fetched");
    assert_eq!(
        gap, 1_006_000_000,
        "think-time replay schedules turn two at the recorded end-to-start gap"
    );
}

#[test]
fn strict_native_tracelab_public_default_replay_uses_the_same_gap() {
    let (gap, hits) = strict_native_public_gap(false);
    assert!(hits >= 1, "the loopback source is actually fetched");
    assert_eq!(
        gap, 1_006_000_000,
        "the default continuation delay is already the recorded end-to-start gap"
    );
}

/// One TraceLab row for a named session, with the provider/project/user the
/// subagent join matches on and an optional tool-call list.
fn join_row(
    session: &str,
    provider: &str,
    project: &str,
    submitted: u32,
    tools: serde_json::Value,
) -> serde_json::Value {
    json!({
        "provider": provider,
        "project": project,
        "user": "user-a",
        "session_id": session,
        "round_index": 0,
        "model": common::MODEL,
        "input_tokens_total": 64,
        "prefix_tokens": 0,
        "newly_append_tokens": 64,
        "output_tokens": 4,
        "timing_events": [
            {
                "event_type": "user_message",
                "timestamp": format!("2026-08-25T00:00:{submitted:02}Z")
            },
            {
                "event_type": "text",
                "timestamp": format!("2026-08-25T00:00:{submitted:02}.010Z")
            }
        ],
        "tools": tools
    })
}

/// A corpus with one joinable Claude parent/child pair and one joinable Codex
/// parent/child pair. The Claude join needs a blocking `Agent` tool call of at
/// least `min_spawn_ms` (45 s here, above the 10 s default); the Codex join is
/// the coarse `spawn_agent`..`wait_agent` session window.
fn join_corpus() -> (tempfile::TempDir, String) {
    let files = tempfile::tempdir().expect("TraceLab join fixture directory");
    let path = files.path().join("join.jsonl");
    let rows = [
        join_row(
            "claude:root",
            "claude",
            "project-a",
            0,
            json!([{
                "tool_name": "Agent",
                "emitted_at": "2026-08-25T00:00:05Z",
                "result_at": "2026-08-25T00:00:50Z",
                "tool_wall_latency_ms": 45_000
            }]),
        ),
        join_row("claude:child", "claude", "project-a", 10, json!([])),
        join_row(
            "codex:root",
            "codex",
            "project-codex",
            0,
            json!([
                {"tool_name": "spawn_agent", "emitted_at": "2026-08-25T00:00:05Z"},
                {"tool_name": "wait_agent", "result_at": "2026-08-25T00:00:50Z"}
            ]),
        ),
        join_row("codex:child", "codex", "project-codex", 20, json!([])),
    ];
    let body = rows
        .iter()
        .map(serde_json::Value::to_string)
        .collect::<Vec<_>>()
        .join("\n")
        + "\n";
    std::fs::write(&path, body).expect("write TraceLab join fixture");
    (files, path.display().to_string())
}

/// Config-v2 YAML replaying `path` as a `tracelab` file dataset.
fn join_config(path: &str) -> String {
    format!(
        r#"schemaVersion: "2.0"
randomSeed: 42
benchmark:
  model: m
  tokenizer: {{name: cl100k_base}}
  endpoint:
    type: chat
    url: http://127.0.0.1:9
    streaming: true
  transport:
    type: dry_run
    clock: sim
    ttft_ms: 10
    itl_ms: 2
    ttft_jitter_cv: 0.0
    itl_jitter_cv: 0.0
  dataset:
    type: file
    path: {path}
    format: tracelab
    sampling: sequential
    randomSeed: 91
    synthesis:
      corpus: sonnet
      speedupRatio: 1.0
      prefixLenMultiplier: 1.0
      prefixRootMultiplier: 1
      promptLenMultiplier: 1.0
      outputLenMultiplier: 1.0
      idleGapCapSeconds: null
      maxOsl: null
  trajectoryStartMinRatio: 0.0
  trajectoryStartMaxRatio: 0.0
  phases:
    - name: profiling
      type: concurrency
      concurrency: 1
      requests: 4
  artifacts:
    dir: $ARTIFACT_DIR
    exportLevel: raw
    records: [jsonl]
"#
    )
}

/// `(conversation_id, agent id)` for every exported record.
///
/// A nested child turn keeps its parent's conversation and names itself in
/// `x_correlation_id` (`<trace>::instance-N:<agent>:<round>`), while a flat
/// trace gets a conversation of its own — so the pair is the flat-vs-nested
/// discriminator the oracle's switch documents.
fn placements(run: &common::Run) -> Vec<(String, String)> {
    run.artifacts
        .jsonl()
        .iter()
        .map(|record| {
            let metadata = &record["metadata"];
            let conversation = metadata["conversation_id"]
                .as_str()
                .unwrap_or_default()
                .to_owned();
            let correlation = metadata["x_correlation_id"].as_str().unwrap_or_default();
            let (_, rest) = correlation.split_once("::instance-").unwrap_or_else(|| {
                panic!(
                    "record carries an x_correlation_id of \
                     <trace>::instance-N:<agent>:<round>, got {correlation:?}"
                )
            });
            let (_, agent_round) = rest.split_once(':').unwrap_or_else(|| {
                panic!("x_correlation_id names an agent and a round, got {correlation:?}")
            });
            let agent = agent_round
                .rsplit_once(':')
                .map_or(agent_round, |(agent, _)| agent)
                .to_owned();
            (conversation, agent)
        })
        .collect()
}

/// The conversation a named agent's turn ran in.
fn conversation_of(placements: &[(String, String)], agent: &str) -> String {
    placements
        .iter()
        .find(|(_, recorded)| recorded == agent)
        .map(|(conversation, _)| conversation.clone())
        .unwrap_or_else(|| panic!("no exported record for agent {agent:?}: {placements:?}"))
}

fn replay_join_corpus(env: &[(&str, &str)]) -> common::Run {
    let (_guard, path) = join_corpus();
    let run = common::run_config_with_env(&join_config(&path), &[], env);
    run.assert_success();
    assert_eq!(
        run.artifacts.jsonl().len(),
        4,
        "every recorded turn executes in both shapes"
    );
    run
}

/// The pinned oracle's documented subagent-join switches
/// (`AIPERF_DATASET_TRACELAB_SUBAGENT_JOIN`,
/// `AIPERF_DATASET_TRACELAB_CODEX_SUBAGENT_JOIN`,
/// `AIPERF_DATASET_TRACELAB_MIN_SPAWN_MS`) drive the native loader: default
/// nests both children, each switch flattens exactly the shape it owns, and an
/// invalid value fails closed naming the variable.
#[test]
fn env_switches_control_the_tracelab_subagent_join() {
    let baseline = placements(&replay_join_corpus(&[]));
    assert!(
        conversation_of(&baseline, "claude_child").starts_with("phase-0::claude_root"),
        "the Claude child nests inside its parent by default: {baseline:?}"
    );
    assert!(
        conversation_of(&baseline, "codex_child").starts_with("phase-0::codex_root"),
        "the Codex child nests inside its parent by default: {baseline:?}"
    );

    let flat = placements(&replay_join_corpus(&[(
        "AIPERF_DATASET_TRACELAB_SUBAGENT_JOIN",
        "false",
    )]));
    assert!(
        conversation_of(&flat, "claude_child").starts_with("phase-0::claude_child"),
        "the parent switch emits every session as an independent flat trace: {flat:?}"
    );
    assert!(
        conversation_of(&flat, "codex_child").starts_with("phase-0::codex_child"),
        "the parent switch disables the Codex join too: {flat:?}"
    );

    let claude_only = placements(&replay_join_corpus(&[(
        "AIPERF_DATASET_TRACELAB_CODEX_SUBAGENT_JOIN",
        "false",
    )]));
    assert!(
        conversation_of(&claude_only, "claude_child").starts_with("phase-0::claude_root"),
        "the Codex switch leaves the blocking-tool-call join alone: {claude_only:?}"
    );
    assert!(
        conversation_of(&claude_only, "codex_child").starts_with("phase-0::codex_child"),
        "the Codex switch flattens the coarse-window join: {claude_only:?}"
    );

    let codex_only = placements(&replay_join_corpus(&[(
        "AIPERF_DATASET_TRACELAB_MIN_SPAWN_MS",
        "60000",
    )]));
    assert!(
        conversation_of(&codex_only, "claude_child").starts_with("phase-0::claude_child"),
        "a 60 s minimum rejects the 45 s Claude call: {codex_only:?}"
    );
    assert!(
        conversation_of(&codex_only, "codex_child").starts_with("phase-0::codex_root"),
        "the codex coarse window is not latency-gated: {codex_only:?}"
    );

    let (_guard, path) = join_corpus();
    let rejected = common::run_config_with_env(
        &join_config(&path),
        &[],
        &[("AIPERF_DATASET_TRACELAB_SUBAGENT_JOIN", "maybe")],
    );
    assert!(!rejected.output.status.success(), "invalid switch fails");
    let diagnostics = rejected.diagnostics();
    assert!(
        diagnostics.contains("AIPERF_DATASET_TRACELAB_SUBAGENT_JOIN"),
        "the refusal names the variable: {diagnostics}"
    );
}
