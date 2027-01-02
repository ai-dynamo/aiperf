// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Native `aiperf.trajectory/1` replay through `aiperf profile`.
//!
//! Claim 1: a live agent's trajectory replays request bodies byte-equal to the
//! requests rebuilt off-thread from the `model_call_planned` blobs, with gaps
//! equal to the logged durations (raw records inspected), and the replayed
//! message arrays equal the live run's captured ones. Claim 2: the run is
//! resolved by the native parent from Config v2 with
//! `dataset.graph.source_format: aiperf_trajectory` and crosses the
//! `--execute-v2` protocol-v2 boundary (`aiperf profile` has exactly one
//! execution path: the parent self-spawns the exact executable with
//! `--execute-v2`, so a successful profile run of this config IS the
//! producer→consumer crossing). Claim 4: under a poisson phase with a fixed
//! seed, replayed session start times equal the seeded interval generator's
//! sequence (raw records), with wrong-seed and wrong-phase negative controls.
//!
//! The wall-clock windows (gap slack, pacing slack) assume a test machine
//! that is not under extreme scheduler load; they are slack bounds around the
//! seeded or logged schedule, not precision timers.

#![cfg(unix)]

use std::fs;
use std::path::{Path, PathBuf};

use aiperf_core::model::agent::trajectory::TrajectoryEvent;
use aiperf_core::model::agent::trajectory::TrajectoryRecord;
use aiperf_mock_server::MockServerConfig;
use aiperf_workloads::adaptive::IntervalGenerator as _;
use aiperf_workloads::agent::blobs::{BlobResolver, FileBlobResolver};
use serde_json::{Value, json};

use crate::common::*;

/// The eval run's fixed identity layout (the single-trial instruction
/// dataset).
const EVAL_PROFILE: &str = "echo";
const EVAL_MODEL: &str = "echo-model";
const EVAL_TEMPERATURE: f64 = 0.7;
const EVAL_MAX_OUTPUT_TOKENS: u64 = 128;

/// One model call's replay-relevant trajectory content, resolved from the
/// trial's blob store.
struct RecordedCall {
    /// Exact request-message wires newly appended with this call's plan.
    appended: Vec<Vec<u8>>,
    /// The exact recorded tools array, when the call offered tools.
    tools: Option<Vec<u8>>,
    /// The recorded sampling's temperature.
    temperature: Option<f64>,
    /// The call's recorded output-token cap; absent is server default.
    max_output_tokens: Option<u64>,
    /// This call's plan timestamp.
    planned_at_ns: i64,
    /// The previous call's settlement timestamp (this call's gap anchor).
    gap_anchor_ns: Option<i64>,
}

/// Read one trial directory into per-call recorded content.
fn read_recorded_calls(trial_dir: &Path) -> Vec<RecordedCall> {
    let resolver = FileBlobResolver::open(trial_dir).expect("open the blob store");
    let log = fs::read(trial_dir.join("trajectory.jsonl")).expect("read the log");
    let mut calls: Vec<RecordedCall> = Vec::new();
    let mut last_settlement_ns = None;
    for line in log.split(|byte| *byte == b'\n') {
        if line.iter().all(u8::is_ascii_whitespace) {
            continue;
        }
        let record: TrajectoryRecord =
            serde_json::from_slice(line).expect("strict trajectory record");
        match record.event {
            TrajectoryEvent::ModelCallPlanned(event) => {
                let appended = event
                    .appended
                    .iter()
                    .map(|blob| {
                        resolver
                            .resolve(&blob.reference())
                            .expect("resolve appended blob")
                            .to_vec()
                    })
                    .collect();
                let tools = event.tools.as_ref().map(|blob| {
                    resolver
                        .resolve(&blob.reference())
                        .expect("resolve tools blob")
                        .to_vec()
                });
                let sampling: Value = serde_json::from_slice(
                    &resolver
                        .resolve(&event.sampling.reference())
                        .expect("resolve sampling blob"),
                )
                .expect("sampling blob parses");
                calls.push(RecordedCall {
                    appended,
                    tools,
                    temperature: sampling
                        .get("temperature")
                        .map(|value| value.as_f64().expect("temperature")),
                    max_output_tokens: event.max_output_tokens.map(u64::from),
                    planned_at_ns: record.at_ns,
                    gap_anchor_ns: last_settlement_ns,
                });
            }
            TrajectoryEvent::ModelCallCompleted(_)
            | TrajectoryEvent::ModelCallFailed(_)
            | TrajectoryEvent::FormatError(_) => {
                last_settlement_ns = Some(record.at_ns);
            }
            _ => {}
        }
    }
    calls
}

/// Rebuild the request body the replay must send for one call, off the
/// recording's blobs plus the replay profile's resolved envelope. The layout
/// mirrors the chat endpoint's field order: messages (the exact recorded wires
/// spliced verbatim), model, stream, tools (canonicalized through one
/// serde_json value round-trip, exactly as the graph materializer decodes the
/// interned payload), the per-call token cap, the recorded temperature, and
/// the streaming usage option.
fn expected_body(call: &RecordedCall, prefix: &[Vec<u8>], model: &str) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(b"{\"messages\":[");
    for (index, wire) in prefix.iter().enumerate() {
        if index > 0 {
            body.push(b',');
        }
        body.extend_from_slice(wire);
    }
    body.extend_from_slice(b"],\"model\":");
    body.extend_from_slice(
        &serde_json::to_vec(&Value::String(model.to_owned())).expect("model serializes"),
    );
    body.extend_from_slice(b",\"stream\":true");
    if let Some(tools) = &call.tools {
        let canonical: Value = serde_json::from_slice(tools).expect("tools blob parses");
        body.extend_from_slice(b",\"tools\":");
        body.extend_from_slice(&serde_json::to_vec(&canonical).expect("tools serialize"));
    }
    if let Some(cap) = call.max_output_tokens {
        body.extend_from_slice(b",\"max_completion_tokens\":");
        body.extend_from_slice(cap.to_string().as_bytes());
    }
    if let Some(temperature) = call.temperature {
        body.extend_from_slice(b",\"temperature\":");
        body.extend_from_slice(
            &serde_json::to_vec(&Value::from(temperature)).expect("temperature serializes"),
        );
    }
    body.extend_from_slice(b",\"stream_options\":{\"include_usage\":true}}");
    body
}

/// One raw record row: the exact request body plus its timing metadata.
#[derive(serde::Deserialize)]
struct RawRow {
    payload: Option<Box<serde_json::value::RawValue>>,
    metadata: Value,
}

/// Read a replay run's raw records: exact request bodies in dispatch order
/// plus per-request monotonic start/end.
fn read_raw_rows(result: &RunResult) -> Vec<RawRow> {
    let path = result
        .artifacts
        .find_file("**/*profile_export_raw.jsonl")
        .expect("raw records artifact");
    fs::read_to_string(&path)
        .expect("read raw records")
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| serde_json::from_str::<RawRow>(line).expect("raw record row parses"))
        .collect()
}

fn row_start_ns(row: &RawRow) -> i64 {
    row.metadata["request_start_monotonic_ns"]
        .as_i64()
        .expect("request start")
}

fn row_end_ns(row: &RawRow) -> i64 {
    row.metadata["request_end_monotonic_ns"]
        .as_i64()
        .expect("request end")
}

/// Write the echo eval config and run `aiperf eval run` against the harness
/// mock; return the live run directory (kept alive by the caller's tempdir).
fn eval_echo_run(harness: &AIPerfHarness, root: &Path) -> PathBuf {
    eval_echo_sampling(harness, root, false, false)
}

fn eval_echo_sampling(
    harness: &AIPerfHarness,
    root: &Path,
    server_defaults: bool,
    max_tokens_key: bool,
) -> PathBuf {
    let temperature = if server_defaults {
        "null".to_owned()
    } else {
        EVAL_TEMPERATURE.to_string()
    };
    let cap = if server_defaults {
        "null".to_owned()
    } else {
        EVAL_MAX_OUTPUT_TOKENS.to_string()
    };
    let config = root.join("echo.yaml");
    fs::write(
        &config,
        format!(
            r#"schema: aiperf.eval/1
dataset: {{ kind: instruction, instruction: "Call echo twice, then submit." }}
endpoint_profiles:
  {EVAL_PROFILE}: {{ urls: ["{}/v1"], model: "{EVAL_MODEL}", streaming: true, use_legacy_max_tokens: {max_tokens_key} }}
agent:
  kind: native
  preset: echo
  limits: {{ model_calls: 4 }}
  sampling: {{ temperature: {temperature}, max_output_tokens: {cap} }}
"#,
            harness.mock.url
        ),
    )
    .unwrap();
    let run_dir = root.join("run");
    let result = harness.run_no_server_env(
        &format!("eval run '{}' -o '{}'", config.display(), run_dir.display()),
        &[],
    );
    assert!(result.success(), "eval run failed: {}", result.stderr);
    run_dir
        .join("trials")
        .join(EVAL_PROFILE)
        .join("instruction")
        .join("rep-0")
        .join("trial-0")
}

/// A replay config over one trajectory source; the phase block is authored by
/// the caller (concurrency for the byte-gap proofs, poisson for claim 4).
fn write_replay_config(root: &Path, url: &str, source: &Path, phase: &str) -> PathBuf {
    let config = format!(
        "schemaVersion: \"2.0\"\n\
         benchmark:\n\
         \x20 model: {EVAL_MODEL}\n\
         \x20 endpoint:\n\
         \x20   url: {url}\n\
         \x20   type: chat\n\
         \x20   streaming: true\n\
         \x20 dataset:\n\
         \x20   type: file\n\
         \x20   path: {source}\n\
         \x20   format: agent_recording\n\
         \x20   sampling: sequential\n\
         \x20   graph:\n\
         \x20     source_format: aiperf_trajectory\n\
         {phase}\n\
         \x20 artifacts:\n\
         \x20   records:\n\
         \x20     - jsonl\n\
         \x20   raw: true\n\
         runtime:\n\
         \x20 workers: 1\n\
         \x20 ui: none\n",
        source = source.display(),
    );
    let path = root.join("replay.yaml");
    fs::write(&path, config).expect("write replay config");
    path
}

/// The harness mock with deterministic fast timing and no tokenizer download.
fn replay_mock() -> MockServerConfig {
    let mut config = tuned_mock_config(10.0, 2.0);
    config.no_tokenizer = true;
    config.chat_echo_script = true;
    config.request_capture_capacity = 32;
    config
}

/// Claims 1-2: the live echo trial's trajectory replays through
/// `aiperf profile` (native-parent resolution over `--execute-v2`) with
/// request bodies byte-equal to the from-blobs reconstruction and gaps equal
/// to the logged durations.
#[tokio::test]
async fn eval_trajectory_replays_byte_equal_with_logged_gaps() {
    assert_trajectory_replay(false, false).await;
}

#[tokio::test]
async fn eval_trajectory_replays_server_default_sampling() {
    assert_trajectory_replay(true, false).await;
}

#[tokio::test]
async fn eval_trajectory_max_tokens_key_is_endpoint_policy() {
    assert_trajectory_replay(false, true).await;
}

async fn assert_trajectory_replay(server_defaults: bool, max_tokens_key: bool) {
    let harness = AIPerfHarness::new_with(replay_mock()).await;
    let root = tempfile::tempdir().expect("tempdir");
    let trial_dir = eval_echo_sampling(&harness, root.path(), server_defaults, max_tokens_key);
    if max_tokens_key {
        for capture in harness
            .mock
            .state
            .request_captures()
            .iter()
            .filter(|capture| capture.route.ends_with("/chat/completions"))
        {
            let body: Value = serde_json::from_slice(&capture.body).unwrap();
            assert_eq!(body["max_tokens"], json!(EVAL_MAX_OUTPUT_TOKENS));
            assert!(body.get("max_completion_tokens").is_none());
            assert_eq!(body["temperature"], json!(EVAL_TEMPERATURE));
        }
    }
    if server_defaults {
        for capture in harness
            .mock
            .state
            .request_captures()
            .iter()
            .filter(|capture| capture.route.ends_with("/chat/completions"))
        {
            let body: Value = serde_json::from_slice(&capture.body).unwrap();
            for field in ["temperature", "max_completion_tokens", "max_tokens"] {
                assert!(
                    body.get(field).is_none(),
                    "server default must omit {field}"
                );
            }
        }
    }
    if server_defaults {
        let run = root.path().join("run");
        let inspected = harness.run_no_server_env(
            &format!("eval inspect '{}' --format json", run.display()),
            &[],
        );
        assert!(inspected.success(), "inspect: {}", inspected.stderr);
        assert!(
            inspected.stdout.contains("server default"),
            "inspect must label the absent cap"
        );
        let exported = harness.run_no_server_env(
            &format!("eval export '{}' --format atif", run.display()),
            &[],
        );
        assert!(exported.success(), "ATIF: {}", exported.stderr);
        let atif: Value =
            serde_json::from_slice(&fs::read(run.join("exports/atif.json")).unwrap()).unwrap();
        assert_eq!(
            atif["agent"]["extra"]["aiperf_sampling"],
            json!({"temperature": null, "max_output_tokens": null})
        );
    }
    let calls = read_recorded_calls(&trial_dir);
    assert!(
        calls.len() >= 2,
        "the echo loop records at least two calls: {}",
        calls.len()
    );
    // The live run's own captured chat requests: the recording's claim is
    // that its message wires ARE these messages.
    let live_chat_messages: Vec<Value> = harness
        .mock
        .state
        .request_captures()
        .iter()
        .filter(|capture| capture.route.ends_with("/chat/completions"))
        .map(|capture| {
            serde_json::from_slice::<Value>(&capture.body).expect("live chat body")["messages"]
                .clone()
        })
        .collect();
    assert_eq!(
        live_chat_messages.len(),
        calls.len(),
        "one live chat request per recorded call"
    );

    let config = write_replay_config(
        root.path(),
        &harness.mock.url,
        &trial_dir,
        "\x20 profiling:\n\x20   type: concurrency\n\x20   sessions: 1\n\x20   concurrency: 1\n",
    );
    let result = harness.run(&format!(
        "--config {} --tokenizer builtin --export-level raw --ui none",
        config.display()
    ));
    assert!(
        result.success(),
        "trajectory replay failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        result.exit_code,
        result.stdout,
        result.stderr
    );

    let rows = read_raw_rows(&result);
    assert_eq!(
        rows.len(),
        calls.len(),
        "one replayed request per recorded call: {} rows for {} calls",
        rows.len(),
        calls.len()
    );
    // Byte equality against the off-thread reconstruction.
    let mut prefix: Vec<Vec<u8>> = Vec::new();
    for (index, call) in calls.iter().enumerate() {
        prefix.extend(call.appended.iter().cloned());
        let expected = expected_body(call, &prefix, EVAL_MODEL);
        let actual = rows[index]
            .payload
            .as_ref()
            .expect("raw record payload")
            .get()
            .as_bytes()
            .to_vec();
        assert_eq!(
            actual,
            expected,
            "replayed request {index} must equal the from-blobs reconstruction\nactual:   {}\nexpected: {}",
            String::from_utf8_lossy(&actual),
            String::from_utf8_lossy(&expected)
        );
    }
    // The replayed message arrays equal the live run's captured ones: the
    // recording's message wires are the live request's messages, not only a
    // self-consistent rebuild.
    let replay_chat_messages: Vec<Value> = harness
        .mock
        .state
        .request_captures()
        .iter()
        .filter(|capture| capture.route.ends_with("/chat/completions"))
        .map(|capture| {
            serde_json::from_slice::<Value>(&capture.body).expect("replay chat body")["messages"]
                .clone()
        })
        .collect();
    assert_eq!(
        replay_chat_messages.len(),
        live_chat_messages.len() * 2,
        "the replay adds one chat request per recorded call"
    );
    for (index, live) in live_chat_messages.iter().enumerate() {
        assert_eq!(
            &replay_chat_messages[live_chat_messages.len() + index],
            live,
            "replayed request {index} carries the live request's messages"
        );
    }
    // Gaps: each call's edge delay is its logged plan-to-previous-settlement
    // duration, and the executor gates on finish + delay, so the measured
    // start-to-previous-end spacing is the logged gap plus bounded slack.
    for index in 1..calls.len() {
        let logged_ns =
            calls[index].planned_at_ns - calls[index].gap_anchor_ns.expect("gap anchor");
        let measured_ns = row_start_ns(&rows[index]) - row_end_ns(&rows[index - 1]);
        let slack_ms = 250.0;
        assert!(
            measured_ns >= logged_ns - 5_000_000,
            "call {index} fired {measured_ns}ns after its predecessor ended, ahead of the logged gap {logged_ns}ns"
        );
        assert!(
            measured_ns <= logged_ns + (slack_ms * 1e6) as i64,
            "call {index} fired {measured_ns}ns after its predecessor ended, beyond the logged gap {logged_ns}ns plus {slack_ms}ms slack"
        );
    }
}

/// Claim 1 (gap half, discriminative): with a known 400 ms duration injected
/// into the log, the replayed spacing matches it. The live trajectory's own
/// sub-millisecond echo gaps cannot discriminate an applied delay from a
/// missing one; the edit touches only `at_ns` (no payload bytes), so the blob
/// store stays valid.
#[tokio::test]
async fn replay_honors_an_injected_logged_gap() {
    let harness = AIPerfHarness::new_with(replay_mock()).await;
    let root = tempfile::tempdir().expect("tempdir");
    let trial_dir = eval_echo_run(&harness, root.path());

    // Shift every record at/after the second call's plan by a fixed delta so
    // the logged gap becomes exactly 400 ms and the log stays monotonic.
    let log_path = trial_dir.join("trajectory.jsonl");
    let mut planned_indices = 0_u32;
    let mut shift_ns = 0_i64;
    let mut rewritten = Vec::new();
    for line in fs::read_to_string(&log_path)
        .expect("read log")
        .lines()
        .filter(|line| !line.trim().is_empty())
    {
        let mut record: Value = serde_json::from_str(line).expect("record parses");
        let is_second_plan = record["event"]
            .get("model_call_planned")
            .is_some_and(|event| event["call"].as_u64() == Some(1));
        if is_second_plan {
            planned_indices += 1;
            let previous_settlement = rewritten
                .iter()
                .rev()
                .find_map(|prior: &Value| {
                    let event = &prior["event"];
                    event
                        .get("model_call_completed")
                        .or_else(|| event.get("model_call_failed"))
                        .or_else(|| event.get("format_error"))
                        .map(|_| prior["at_ns"].as_i64().expect("at_ns"))
                })
                .expect("a settled first call precedes the second plan");
            shift_ns = previous_settlement + 400_000_000 - record["at_ns"].as_i64().expect("at_ns");
        }
        if shift_ns != 0 {
            let at_ns = record["at_ns"].as_i64().expect("at_ns") + shift_ns;
            record["at_ns"] = json!(at_ns);
        }
        rewritten.push(record);
    }
    assert_eq!(planned_indices, 1, "one second-call plan found and shifted");
    let mut bytes = Vec::new();
    for record in &rewritten {
        bytes.extend_from_slice(&serde_json::to_vec(record).expect("record serializes"));
        bytes.push(b'\n');
    }
    fs::write(&log_path, bytes).expect("rewrite log");

    let config = write_replay_config(
        root.path(),
        &harness.mock.url,
        &trial_dir,
        "\x20 profiling:\n\x20   type: concurrency\n\x20   sessions: 1\n\x20   concurrency: 1\n",
    );
    let result = harness.run(&format!(
        "--config {} --tokenizer builtin --export-level raw --ui none",
        config.display()
    ));
    assert!(result.success(), "replay failed: {}", result.stderr);
    let rows = read_raw_rows(&result);
    assert!(
        rows.len() >= 2,
        "at least two replayed requests: {} rows",
        rows.len()
    );
    let measured_ms = (row_start_ns(&rows[1]) - row_end_ns(&rows[0])) as f64 / 1e6;
    assert!(
        (350.0..=700.0).contains(&measured_ms),
        "the replayed spacing {measured_ms}ms must track the injected 400ms gap"
    );
}

/// Claim 4: under a poisson phase with a fixed seed, the replayed sessions'
/// start times equal the seeded interval generator's sequence (raw records).
/// The intervals are wide (2/s) and the slack narrow relative to them, with
/// wrong-seed and wrong-phase negative controls, so the equality claim is
/// discriminating rather than merely "paced, not burst".
#[tokio::test]
async fn replay_paces_sessions_on_the_seeded_poisson_schedule() {
    const RATE: f64 = 2.0;
    const SESSIONS: u64 = 4;
    const SEED: u64 = 7;
    const SLACK_NS: i64 = 150_000_000;
    let harness = AIPerfHarness::new_with(replay_mock()).await;
    let root = tempfile::tempdir().expect("tempdir");
    let trial_dir = eval_echo_run(&harness, root.path());

    let config = write_replay_config(
        root.path(),
        &harness.mock.url,
        &trial_dir,
        &format!(
            "\x20 profiling:\n\x20   type: poisson\n\x20   rate: {RATE}\n\x20   sessions: {SESSIONS}\n"
        ),
    );
    let result = harness.run(&format!(
        "--config {} --tokenizer builtin --export-level raw --ui none --random-seed {SEED}",
        config.display()
    ));
    assert!(
        result.success(),
        "poisson replay failed: stdout:\n{}\nstderr:\n{}",
        result.stdout,
        result.stderr
    );

    // Reproduce the engine's arrival sequence: the graph phase derives its
    // generator seed from the run seed (rng/src/namespace.rs) and draws one
    // interval per session after the first (graph/src/workload.rs
    // IntervalGraphArrival).
    let expected_offsets_ns = |run_seed: u64, phase_index: u64| {
        let arrival_root = aiperf_core::rng::RngRoot::new(Some(run_seed))
            .derive_indexed_root(aiperf_core::rng::namespace::GRAPH_PHASE, phase_index)
            .derive_root(aiperf_core::rng::namespace::GRAPH_ARRIVAL);
        let mut generator = aiperf_workloads::adaptive::intervals::Poisson::new(RATE, arrival_root)
            .expect("poisson");
        let mut offsets = vec![0_i64];
        let mut cumulative = 0_i64;
        for _ in 1..SESSIONS {
            cumulative += generator.next_interval_ns();
            offsets.push(cumulative);
        }
        offsets
    };
    let seeded = expected_offsets_ns(SEED, 0);

    let rows = read_raw_rows(&result);
    // Group each session instance's first request by its conversation id.
    let mut session_starts: Vec<(String, i64)> = Vec::new();
    for row in &rows {
        let conversation = row.metadata["conversation_id"]
            .as_str()
            .expect("conversation id")
            .to_owned();
        let start = row_start_ns(row);
        match session_starts
            .iter_mut()
            .find(|(id, _)| *id == conversation)
        {
            Some((_, earliest)) => *earliest = (*earliest).min(start),
            None => session_starts.push((conversation, start)),
        }
    }
    session_starts.sort_by_key(|(_, start)| *start);
    assert_eq!(
        session_starts.len(),
        SESSIONS as usize,
        "one instance per session: {session_starts:?}"
    );
    // The seeded-schedule fit compares host-clock offsets within 150 ms, which a
    // loaded runner breaks; the explicit serial tier holds it.
    if !serial_timing_tier() {
        return;
    }
    let origin = session_starts[0].1;
    let measured: Vec<i64> = session_starts
        .iter()
        .map(|(_, start)| start - origin)
        .collect();
    for (index, measured) in measured.iter().enumerate() {
        let expected = seeded[index];
        assert!(
            (measured - expected).abs() <= SLACK_NS,
            "session {index} started {measured}ns after the first, expected the seeded schedule's {expected}ns"
        );
    }
    // Negative controls: the measured schedule must not also fit a different
    // seed's sequence or a different phase's derivation within the slack.
    for (label, wrong) in [
        ("wrong-seed", expected_offsets_ns(8, 0)),
        ("wrong-phase", expected_offsets_ns(SEED, 1)),
    ] {
        let fits = measured
            .iter()
            .enumerate()
            .all(|(index, measured)| (measured - wrong[index]).abs() <= SLACK_NS);
        assert!(
            !fits,
            "the measured schedule unexpectedly fits the {label} sequence within {SLACK_NS}ns"
        );
    }
}

/// A redacted trajectory (any elided payload) refuses before benchmark
/// traffic, never replaying as empty bodies.
#[tokio::test]
async fn redacted_trajectory_is_refused_before_traffic() {
    let harness = AIPerfHarness::new_with(replay_mock()).await;
    let root = tempfile::tempdir().expect("tempdir");
    let trial_dir = eval_echo_run(&harness, root.path());
    // Elide one planned call's appended payloads, the shape the redacted
    // export produces (its producer writes BlobRef::Elided placeholders
    // carrying only payload lengths).
    let log_path = trial_dir.join("trajectory.jsonl");
    let mut lines: Vec<String> = fs::read_to_string(&log_path)
        .expect("read log")
        .lines()
        .map(str::to_owned)
        .collect();
    let planned = lines
        .iter_mut()
        .find(|line| line.contains("model_call_planned"))
        .expect("a planned call");
    let mut record: Value = serde_json::from_str(planned).expect("record parses");
    record["event"]["model_call_planned"]["appended"] = json!([{"elided": {"len": 30}}]);
    *planned = serde_json::to_string(&record).expect("record serializes");
    fs::write(&log_path, lines.join("\n") + "\n").expect("rewrite log");

    // The live run's traffic is already captured; the refusing replay must
    // add none.
    let captures_before = harness.mock.state.request_captures().len();
    let config = write_replay_config(
        root.path(),
        &harness.mock.url,
        &trial_dir,
        "\x20 profiling:\n\x20   type: concurrency\n\x20   sessions: 1\n\x20   concurrency: 1\n",
    );
    let result = harness.run(&format!(
        "--config {} --tokenizer builtin --export-level raw --ui none",
        config.display()
    ));
    assert!(
        !result.success(),
        "a redacted trajectory unexpectedly replayed"
    );
    let output = format!("{}\n{}", result.stdout, result.stderr);
    assert!(
        output.contains("elided"),
        "the refusal names the elided payload:\n{output}"
    );
    assert!(
        result
            .artifacts
            .find_file("**/*profile_export_raw.jsonl")
            .is_none(),
        "the refusal precedes benchmark traffic"
    );
    assert_eq!(
        harness.mock.state.request_captures().len(),
        captures_before,
        "the refusing replay sent no requests"
    );
}

/// The trajectory's recorded wires are OpenAI chat dialect; a non-chat
/// endpoint refuses at plan time (mirrors the claude_code/messages rule).
/// The committed Full-mode trial suffices — the refusal needs no live
/// recording run.
#[tokio::test]
async fn trajectory_replay_requires_the_chat_endpoint_before_traffic() {
    let harness = AIPerfHarness::new_with(replay_mock()).await;
    let root = tempfile::tempdir().expect("tempdir");
    let trial_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join(
        "../workloads/tests/input/fixtures/recorded_agent_session_import/aiperf_trajectory/trial-0",
    );
    let config = write_replay_config(
        root.path(),
        &harness.mock.url,
        &trial_dir,
        "\x20 profiling:\n\x20   type: concurrency\n\x20   sessions: 1\n\x20   concurrency: 1\n",
    );
    let yaml = fs::read_to_string(&config)
        .expect("read config")
        .replace("type: chat", "type: messages");
    fs::write(&config, yaml).expect("rewrite config");
    let result = harness.run(&format!(
        "--config {} --tokenizer builtin --export-level raw --ui none",
        config.display()
    ));
    assert!(!result.success(), "a messages endpoint unexpectedly ran");
    let output = format!("{}\n{}", result.stdout, result.stderr);
    assert!(
        output.contains("endpoint type chat"),
        "the refusal names the required endpoint:\n{output}"
    );
    // The harness's own /health readiness poll is the only legitimate
    // capture; a leaked benchmark request to any route fails this.
    assert!(
        harness
            .mock
            .state
            .request_captures()
            .iter()
            .all(|capture| capture.route == "/health"),
        "the plan-time refusal sent no benchmark requests"
    );
}
