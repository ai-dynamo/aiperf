// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! `aiperf eval export --format atif` over a mock-backed echo run:
//!
//! 1. The written file validates against the DTOs (it replays
//!    through the public `harbor_atif` import path), carries the
//!    lossy-projection label in its raw bytes, and holds one step per model
//!    call with the provider `tool_call_id`s; the replayed request windows
//!    equal the native run's (the round-trip identity on RFC-defined
//!    fields). The echo run persists a real clock with a UTC anchor, so the
//!    gate opens: every step is stamped (RFC3339, non-decreasing),
//!    the per-call scalars join the trial's records.jsonl by record_uuid
//!    with absent measurements absent, and tool calls carry their measured
//!    durations.
//! 2. NEGATIVE: the trajectory and the report are byte-unchanged by export.
//! 3. Sensitive-by-default output: the default target is
//!    `DIR/exports/atif.json`, nothing is written to the cwd, the command
//!    prints the "Sensitive" label on stderr, and a second export to the
//!    same path or a symlinked `-o` target fails without writing.

#![cfg(unix)]

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use aiperf_core::model::agent::trajectory::{TrajectoryEvent, TrajectoryRecord};
use aiperf_mock_server::MockServerConfig;
use aiperf_workloads::agent::blobs::{BlobResolver, FileBlobResolver};
use serde_json::{Value, json};

use crate::common::AIPerfHarness;

/// Write the echo eval configuration and return its path (mirrors
/// `test_eval_run_echo.rs`).
fn write_eval_config(root: &Path, url: &str) -> PathBuf {
    let config = root.join("echo.yaml");
    fs::write(
        &config,
        format!(
            r#"schema: aiperf.eval/1
dataset: {{ kind: instruction, instruction: "Call echo twice, then submit." }}
endpoint_profiles:
  echo: {{ urls: ["{url}/v1"], model: "echo-model", streaming: true, extra: {{ custom_key: "custom_value" }} }}
agent:
  kind: native
  preset: echo
  limits: {{ model_calls: 4 }}
  sampling: {{ temperature: 0.7, max_output_tokens: 128 }}
"#
        ),
    )
    .unwrap();
    config
}

/// Run the mock-backed echo eval and return the run directory.
fn run_echo_eval(harness: &AIPerfHarness, root: &Path) -> PathBuf {
    let config = write_eval_config(root, &harness.mock.url);
    let run_dir = root.join("run");
    let result = harness.run_no_server_env(
        &format!("eval run '{}' -o '{}'", config.display(), run_dir.display()),
        &[],
    );
    assert!(result.success(), "eval run failed: {}", result.stderr);
    run_dir
}

/// Read a JSONL artifact's raw lines as values.
fn read_jsonl(path: &Path) -> Vec<Value> {
    fs::read_to_string(path)
        .unwrap_or_else(|error| panic!("reading {}: {error}", path.display()))
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| serde_json::from_str(line).expect("a JSONL row parses"))
        .collect()
}

/// Snapshot every regular file under `root` as relative-path -> bytes.
fn snapshot_tree(root: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    let mut snapshot = BTreeMap::new();
    let mut pending = vec![root.to_owned()];
    while let Some(directory) = pending.pop() {
        for entry in fs::read_dir(&directory).expect("read directory") {
            let entry = entry.expect("read directory entry");
            let path = entry.path();
            let file_type = entry.file_type().expect("entry type");
            if file_type.is_dir() {
                pending.push(path);
            } else {
                snapshot.insert(
                    path.strip_prefix(root).expect("relative path").to_owned(),
                    fs::read(&path).expect("read snapshot file"),
                );
            }
        }
    }
    snapshot
}

/// The chat request bodies a run left on the mock, in request order.
fn captured_chat_bodies(harness: &AIPerfHarness) -> Vec<Value> {
    harness
        .mock
        .state
        .request_captures()
        .iter()
        .filter(|capture| capture.route == "/v1/chat/completions")
        .map(|capture| serde_json::from_slice(&capture.body).expect("captured body parses"))
        .collect()
}

/// Normalize one wire message for the round-trip comparison: the RFC types
/// tool-call `arguments` as a JSON object, so the provider's argument text
/// and its ATIF round trip compare as parsed JSON, never as text (key order
/// and whitespace inside the object are not RFC-defined). ATIF also cannot
/// distinguish absent content from empty content (the step `message` is
/// required but may be ""), so an absent or null `content` normalizes to "".
fn normalize_messages(body: &Value) -> Vec<Value> {
    body["messages"]
        .as_array()
        .expect("messages array")
        .iter()
        .map(|message| {
            let mut message = message.clone();
            if message.get("content").is_none_or(Value::is_null) {
                message["content"] = json!("");
            }
            if let Some(calls) = message["tool_calls"].as_array_mut() {
                for call in calls {
                    if let Some(arguments) = call["function"]["arguments"].as_str() {
                        call["function"]["arguments"] =
                            serde_json::from_str(arguments).expect("arguments parse");
                    }
                }
            }
            message
        })
        .collect()
}

/// The eval run's trajectory: raw `trajectory.jsonl` rows of the one trial.
fn read_trajectory(run_dir: &Path) -> Vec<Value> {
    read_jsonl(
        &run_dir
            .join("trials")
            .join("echo")
            .join("instruction")
            .join("rep-0")
            .join("trial-0")
            .join("trajectory.jsonl"),
    )
}

/// Resolve every accepted model completion's canonical message blob.
fn read_completed_messages(trial_dir: &Path) -> Vec<Value> {
    let resolver = FileBlobResolver::open(trial_dir).expect("open the trajectory blob store");
    fs::read(trial_dir.join("trajectory.jsonl"))
        .expect("read trajectory")
        .split(|byte| *byte == b'\n')
        .filter(|line| !line.is_empty())
        .filter_map(|line| {
            let record: TrajectoryRecord =
                serde_json::from_slice(line).expect("strict trajectory record");
            let TrajectoryEvent::ModelCallCompleted(event) = record.event else {
                return None;
            };
            let payload = resolver
                .resolve(&event.message.reference())
                .expect("resolve canonical message blob");
            Some(serde_json::from_slice(&payload).expect("canonical message parses"))
        })
        .collect()
}

/// Decode the raw SSE data packets retained for one eval model call.
fn responses_wire_frames(raw: &Value) -> Vec<Value> {
    raw["responses"]
        .as_array()
        .expect("raw responses")
        .iter()
        .flat_map(|response| response["packets"].as_array().unwrap())
        .filter(|packet| packet["name"] == "data")
        .map(|packet| {
            serde_json::from_str(packet["value"].as_str().unwrap().trim())
                .expect("Responses SSE data parses")
        })
        .collect()
}

/// Write the replay configuration for the exported ATIF document (mirrors
/// `test_recorded_agent_session_import.rs`'s `run_import`).
fn write_replay_config(root: &Path, url: &str, source: &Path) -> PathBuf {
    let config = format!(
        "schemaVersion: \"2.0\"\n\
         benchmark:\n\
        \x20 model: echo-model\n\
        \x20 tokenizer:\n\
        \x20   name: openai/gpt-oss-120b\n\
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
        \x20     source_format: harbor_atif\n\
        \x20 profiling:\n\
        \x20   type: concurrency\n\
        \x20   sessions: 1\n\
        \x20   concurrency: 1\n\
        \x20 artifacts:\n\
        \x20   records:\n\
        \x20     - jsonl\n\
        \x20   raw: true\n\
         runtime:\n\
        \x20 workers: 1\n\
        \x20 ui: none\n",
        url = url,
        source = source.display(),
    );
    let path = root.join("replay.yaml");
    fs::write(&path, config).expect("write replay config");
    path
}

/// Claim 1: the export validates against the DTOs (it replays
/// through the public import path), carries the lossy label in its raw
/// bytes, holds one step per model call with provider `tool_call_id`s, and
/// round-trips: native request windows equal the replayed ones.
#[tokio::test]
async fn eval_export_atif_round_trips_the_echo_trajectory() {
    let harness = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        workers: 2,
        no_tokenizer: true,
        chat_echo_script: true,
        request_capture_capacity: 16,
        ..MockServerConfig::default()
    })
    .await;
    let root = tempfile::tempdir().unwrap();
    let run_dir = run_echo_eval(&harness, root.path());

    let export = harness.run_no_server_env(
        &format!("eval export '{}' --format atif", run_dir.display()),
        &[],
    );
    assert!(export.success(), "eval export failed: {}", export.stderr);
    assert!(
        export.stderr.contains("Sensitive"),
        "the Sensitive label prints on stderr: {}",
        export.stderr
    );
    let summary: Value = serde_json::from_str(export.stdout.trim()).unwrap();
    assert_eq!(summary["schema_version"], json!("aiperf.eval.export/1"));
    assert_eq!(summary["format"], json!("atif"));
    assert_eq!(summary["model_calls"], json!(3));
    assert_eq!(summary["steps"], json!(5));

    let output = run_dir.join("exports").join("atif.json");
    assert_eq!(
        summary["output"].as_str().unwrap(),
        output.to_str().unwrap(),
        "the default output is DIR/exports/atif.json"
    );
    let raw = fs::read(&output).expect("read the ATIF export");
    let raw_text = String::from_utf8(raw).expect("the export is UTF-8");
    assert!(
        raw_text.contains("\"projection\": \"lossy\""),
        "the raw bytes carry the lossy-projection label"
    );
    assert!(raw_text.contains("ATIF-v1.8"));

    // One step per model call: two seed steps, then three agent steps, each
    // with an explicit per-call count.
    let document: Value = serde_json::from_str(&raw_text).unwrap();
    let steps = document["steps"].as_array().unwrap();
    let sources: Vec<&str> = steps
        .iter()
        .map(|step| step["source"].as_str().unwrap())
        .collect();
    assert_eq!(sources, ["system", "user", "agent", "agent", "agent"]);
    let ids: Vec<u64> = steps
        .iter()
        .map(|step| step["step_id"].as_u64().unwrap())
        .collect();
    assert_eq!(ids, [1, 2, 3, 4, 5], "step ids are sequential from 1");
    for step in &steps[2..] {
        assert_eq!(step["llm_call_count"], json!(1), "one step per model call");
    }
    assert_eq!(
        document["agent"]["model_name"],
        json!("echo-model"),
        "the run plan's model names the agent"
    );

    // The run persisted its clock identity, and the export's gate
    // opened on it — every step carries an RFC3339 stamp, non-decreasing
    // across step ids, and the root label names the anchor and its
    // uncertainty.
    let attempt: Value = serde_json::from_slice(
        &fs::read(
            run_dir
                .join("trials")
                .join("echo")
                .join("instruction")
                .join("rep-0")
                .join("trial-0")
                .join("trial.json"),
        )
        .expect("read trial.json"),
    )
    .expect("trial.json parses");
    assert_eq!(attempt["clock"]["domain"], json!("real"));
    let anchor = &attempt["clock"]["utc_anchor"];
    assert!(anchor["utc_ns"].as_i64().unwrap() > 0);
    assert!(anchor["uncertainty_ns"].as_i64().unwrap() >= 0);

    let stamps: Vec<&str> = steps
        .iter()
        .map(|step| {
            step["timestamp"]
                .as_str()
                .expect("every step is stamped when the gate is open")
        })
        .collect();
    let parsed: Vec<_> = stamps
        .iter()
        .map(|stamp| {
            assert!(stamp.ends_with('Z'), "explicit UTC suffix: {stamp}");
            chrono::DateTime::parse_from_rfc3339(stamp).expect("RFC3339 stamp")
        })
        .collect();
    assert!(
        parsed.windows(2).all(|pair| pair[0] <= pair[1]),
        "stamps are non-decreasing across step ids: {stamps:?}"
    );
    let timing = &document["extra"]["aiperf_export"]["timing"];
    assert_eq!(timing["clock_domain"], json!("real"));
    assert_eq!(timing["step_timestamps"], json!("emitted"));
    assert_eq!(
        timing["anchor_source"],
        json!("trial.json clock.utc_anchor")
    );
    assert_eq!(
        timing["utc_anchor_uncertainty_ns"], anchor["uncertainty_ns"],
        "the label discloses the persisted anchor's uncertainty"
    );
    assert_eq!(timing["per_call_timing_authority"], json!("records.jsonl"));
    assert_eq!(
        timing["records_join"],
        json!("complete: every model call carries its records-plane timing"),
        "the echo run joins every call"
    );
    assert_eq!(
        document["extra"]["aiperf_export"]["emitted_timing"]
            .as_array()
            .unwrap()
            .len(),
        3
    );
    assert_eq!(
        document["extra"]["aiperf_export"]["omitted_timing"]
            .as_array()
            .unwrap()
            .len(),
        // The export carries exactly the registry the owning crate declares, so
        // this count tracks `OMITTED_TIMING` in the `aiperf-workloads`
        // recorded-agent ATIF export module
        // (12 facts). The crate's own export test derives the number from the
        // registry rather than pinning it; this suite cannot import it, so the
        // number is pinned here and must move with that array.
        12
    );

    // The records-plane join: each agent step's metrics.extra.aiperf_timing
    // carries exactly the per-call scalars the trial's records.jsonl row
    // measured for that call (joined record_uuid <-> x_request_id), never
    // zero-filled; every completed request has its request_latency.
    let records_rows = read_jsonl(
        &run_dir
            .join("trials")
            .join("echo")
            .join("instruction")
            .join("rep-0")
            .join("trial-0")
            .join("records.jsonl"),
    );
    let rows_by_id: std::collections::HashMap<&str, &Value> = records_rows
        .iter()
        .map(|row| (row["metadata"]["x_request_id"].as_str().unwrap(), row))
        .collect();
    let trajectory = read_trajectory(&run_dir);
    let record_uuids: Vec<&str> = trajectory
        .iter()
        .filter_map(|record| record["event"]["model_call_completed"].as_object())
        .map(|completed| completed["record_uuid"].as_str().unwrap())
        .collect();
    assert_eq!(record_uuids.len(), 3, "one completed call per agent step");
    for (index, record_uuid) in record_uuids.iter().enumerate() {
        let step = &steps[index + 2];
        let row = rows_by_id
            .get(record_uuid)
            .unwrap_or_else(|| panic!("a records.jsonl row joins call {record_uuid}"));
        let block = &step["metrics"]["extra"]["aiperf_timing"];
        assert_eq!(block["source"], json!("records.jsonl"));
        assert_eq!(block["clock"], json!("real"));
        for tag in [
            "time_to_first_token",
            "inter_token_latency",
            "request_latency",
        ] {
            match row["metrics"].get(tag) {
                Some(measured) => assert_eq!(
                    &block[tag],
                    measured,
                    "step {} carries the row's {tag} verbatim",
                    index + 3
                ),
                None => assert!(
                    block.get(tag).is_none(),
                    "an unmeasured {tag} stays absent, never zero-filled"
                ),
            }
        }
        // The measured per-call latency is present on every completed call.
        assert!(block["request_latency"]["value"].is_number());
        // Each declared tool carries its measured wall duration.
        for call in step["tool_calls"].as_array().unwrap() {
            assert!(
                call["extra"]["aiperf_duration_ms"].is_number(),
                "the tool duration is measured, never fabricated: {call}"
            );
        }
    }

    // The provider tool_call_ids thread from the trajectory through the
    // export: two echo calls with correlated observations, then submit.
    let native_ids: Vec<Vec<&str>> = trajectory
        .iter()
        .filter_map(|record| record["event"]["model_call_completed"].as_object())
        .map(|completed| {
            completed["tool_calls"]
                .as_array()
                .unwrap()
                .iter()
                .map(|header| header["call_id"].as_str().unwrap())
                .collect()
        })
        .collect();
    assert_eq!(
        native_ids,
        vec![
            vec!["call_mock_echo_1"],
            vec!["call_mock_echo_2"],
            vec!["call_mock_submit"],
        ]
    );
    let exported_ids: Vec<Vec<&str>> = steps[2..]
        .iter()
        .map(|step| {
            step["tool_calls"]
                .as_array()
                .unwrap()
                .iter()
                .map(|call| call["tool_call_id"].as_str().unwrap())
                .collect()
        })
        .collect();
    assert_eq!(
        exported_ids, native_ids,
        "provider tool_call_ids thread through"
    );
    for (index, step_ids) in exported_ids.iter().enumerate() {
        let results = steps[index + 2]["observation"]["results"]
            .as_array()
            .unwrap();
        let result_ids: Vec<&str> = results
            .iter()
            .map(|result| result["source_call_id"].as_str().unwrap())
            .collect();
        assert_eq!(&result_ids, step_ids, "each declared call has its result");
    }

    // The round trip through the public import path: replaying the exported
    // document resends the native run's exact request windows.
    let native: Vec<Vec<Value>> = captured_chat_bodies(&harness)
        .iter()
        .map(normalize_messages)
        .collect();
    assert_eq!(native.len(), 3, "the echo run sent three model calls");
    let replay_config = write_replay_config(root.path(), &harness.mock.url, &output);
    let replay = harness.run(&format!(
        "--config {} --export-level raw --ui none --tokenizer builtin",
        replay_config.display()
    ));
    assert!(
        replay.success(),
        "the exported document must import and replay: {}",
        replay.stderr
    );
    let replayed: Vec<Vec<Value>> = captured_chat_bodies(&harness)
        .iter()
        .skip(3)
        .map(normalize_messages)
        .collect();
    assert_eq!(
        replayed.len(),
        3,
        "the replay sent one request per ATIF model-call step"
    );
    assert_eq!(
        replayed, native,
        "export -> import reproduces the native request windows"
    );
}

/// Responses reasoning survives HTTP dispatch, canonical trajectory capture,
/// and ATIF export exactly once, alongside the visible answer and echo tools.
#[tokio::test]
async fn eval_responses_reasoning_reaches_canonical_trajectory_and_atif_exactly_once() {
    let harness = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        workers: 2,
        no_tokenizer: true,
        chat_echo_script: true,
        request_capture_capacity: 8,
        ..MockServerConfig::default()
    })
    .await;
    let root = tempfile::tempdir().unwrap();
    let config = root.path().join("responses-reasoning.yaml");
    fs::write(
        &config,
        format!(
            r#"schema: aiperf.eval/1
dataset: {{ kind: instruction, instruction: "Call echo twice, then submit." }}
endpoint_profiles:
  echo: {{ type: responses, urls: ["{}/v1"], model: "openai/gpt-oss-20b", streaming: true, extra: {{ reasoning_effort: minimal, max_output_tokens: 128 }} }}
agent:
  kind: native
  preset: echo
  limits: {{ model_calls: 4 }}
  sampling: {{ temperature: null, max_output_tokens: null }}
capture: {{ raw: true }}
"#,
            harness.mock.url
        ),
    )
    .unwrap();
    let run_dir = root.path().join("run");
    let result = harness.run_no_server_env(
        &format!("eval run '{}' -o '{}'", config.display(), run_dir.display()),
        &[],
    );
    assert!(
        result.success(),
        "Responses reasoning eval failed: {}",
        result.stderr
    );
    let summary: Value = serde_json::from_str(result.stdout.trim()).unwrap();
    assert_eq!(summary["stop"], json!("submitted"));
    assert_eq!(summary["records_written"], json!(3));

    let trial_dir = run_dir.join("trials/echo/instruction/rep-0/trial-0");
    let raw_rows = read_jsonl(&trial_dir.join("raw.jsonl"));
    let canonical = read_completed_messages(&trial_dir);
    assert_eq!(raw_rows.len(), 3, "one raw row per accepted model call");
    assert_eq!(canonical.len(), 3, "one canonical message per model call");

    let export = harness.run_no_server_env(
        &format!("eval export '{}' --format atif", run_dir.display()),
        &[],
    );
    assert!(export.success(), "ATIF export failed: {}", export.stderr);
    let atif_path = run_dir.join("exports/atif.json");
    let atif_raw = fs::read_to_string(&atif_path).expect("read raw ATIF");
    let atif: Value = serde_json::from_str(&atif_raw).expect("ATIF parses");
    let steps = atif["steps"].as_array().expect("ATIF steps");
    assert_eq!(steps.len(), 5, "two seed steps and three agent steps");

    for (index, expected_tool) in ["echo", "echo", "submit"].into_iter().enumerate() {
        let frames = responses_wire_frames(&raw_rows[index]);
        let streamed_reasoning = frames
            .iter()
            .filter(|frame| frame["type"] == "response.reasoning_text.delta")
            .map(|frame| frame["delta"].as_str().unwrap())
            .collect::<String>();
        let streamed_answer = frames
            .iter()
            .filter(|frame| frame["type"] == "response.output_text.delta")
            .map(|frame| frame["delta"].as_str().unwrap())
            .collect::<String>();
        assert!(!streamed_reasoning.is_empty());
        assert!(!streamed_answer.is_empty());
        let done_reasoning = frames
            .iter()
            .find(|frame| frame["type"] == "response.reasoning_text.done")
            .expect("reasoning done frame")["text"]
            .as_str()
            .unwrap();
        assert_eq!(done_reasoning, streamed_reasoning);

        // Equality with deltas, not the aggregate done frame, proves no
        // delta+done duplication in the raw final canonical message.
        assert_eq!(canonical[index]["content"], json!(streamed_answer.as_str()));
        assert_eq!(
            canonical[index]["reasoning"],
            json!(streamed_reasoning.as_str())
        );

        let step = &steps[index + 2];
        assert_eq!(step["source"], json!("agent"));
        assert_eq!(step["message"], json!(streamed_answer.as_str()));
        assert_eq!(
            step["reasoning_content"],
            json!(streamed_reasoning.as_str())
        );
        let tools = step["tool_calls"].as_array().expect("agent tool call");
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0]["function_name"], json!(expected_tool));
    }
    assert_eq!(
        atif_raw.matches("\"reasoning_content\"").count(),
        3,
        "each accepted agent step exports reasoning_content exactly once"
    );
}

/// Claim 2 (NEGATIVE): the trajectory and the report are byte-unchanged by
/// export; the only new paths are the exports directory and its document.
#[tokio::test]
async fn eval_export_atif_leaves_the_run_directory_byte_unchanged() {
    let harness = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        workers: 2,
        no_tokenizer: true,
        chat_echo_script: true,
        request_capture_capacity: 8,
        ..MockServerConfig::default()
    })
    .await;
    let root = tempfile::tempdir().unwrap();
    let run_dir = run_echo_eval(&harness, root.path());

    let before = snapshot_tree(&run_dir);
    for required in [
        "plan.json",
        "records/echo.jsonl",
        "trials/echo/instruction/rep-0/trial-0/trajectory.jsonl",
        "trials/echo/instruction/rep-0/trial-0/trial.json",
        "trials/echo/instruction/rep-0/trial-0/records.jsonl",
        "trials/echo/instruction/rep-0/trial-0/blobs.idx",
    ] {
        assert!(
            before.contains_key(Path::new(required)),
            "the snapshot covers {required}"
        );
    }

    let export = harness.run_no_server_env(
        &format!("eval export '{}' --format atif", run_dir.display()),
        &[],
    );
    assert!(export.success(), "eval export failed: {}", export.stderr);

    let after = snapshot_tree(&run_dir);
    for (path, bytes) in &before {
        assert_eq!(
            after.get(path),
            Some(bytes),
            "export rewrote {}",
            path.display()
        );
    }
    let added: Vec<&PathBuf> = after
        .keys()
        .filter(|path| !before.contains_key(*path))
        .collect();
    assert_eq!(
        added,
        [&PathBuf::from("exports").join("atif.json")],
        "the only new file is the export itself"
    );
}

/// Claim 3: Sensitive-by-default output. Without `-o` the file lands at
/// `DIR/exports/atif.json`, nothing is written to the command's working
/// directory, and the Sensitive label prints on stderr; a second export to
/// the same path and a symlinked `-o` target both fail without writing.
#[tokio::test]
async fn eval_export_atif_output_is_sensitive_create_new_no_follow() {
    use std::os::unix::fs::symlink;

    let harness = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        workers: 2,
        no_tokenizer: true,
        chat_echo_script: true,
        request_capture_capacity: 8,
        ..MockServerConfig::default()
    })
    .await;
    let root = tempfile::tempdir().unwrap();
    let run_dir = run_echo_eval(&harness, root.path());

    // The harness spawn chain never sets the child's cwd (it stays the test
    // process's), so a real cwd proof needs the explicit-cwd spawn: run the
    // export with a scratch directory as the child's cwd and snapshot THAT.
    // A regression writing ./atif.json (or anything else) to the true cwd
    // would show up here.
    let scratch_cwd = root.path().join("cwd");
    fs::create_dir(&scratch_cwd).unwrap();
    let cwd_before = snapshot_tree(&scratch_cwd);
    let export = harness.run_no_server_env_in_dir(
        &format!("eval export '{}' --format atif", run_dir.display()),
        &[],
        &scratch_cwd,
    );
    assert!(export.success(), "eval export failed: {}", export.stderr);
    assert!(export.stderr.contains("Sensitive"));
    let cwd_after = snapshot_tree(&scratch_cwd);
    assert_eq!(
        cwd_before, cwd_after,
        "a default export writes nothing to the cwd"
    );

    // A second export to the same path fails without writing.
    let output = run_dir.join("exports").join("atif.json");
    let first_bytes = fs::read(&output).expect("read the first export");
    let second = harness.run_no_server_env(
        &format!("eval export '{}' --format atif", run_dir.display()),
        &[],
    );
    assert!(!second.success(), "a second export to one path must fail");
    assert!(
        second.stderr.contains("create-new"),
        "the refusal names create-new: {}",
        second.stderr
    );
    assert_eq!(
        fs::read(&output).expect("re-read the first export"),
        first_bytes,
        "the refused export wrote nothing"
    );

    // A symlinked -o target fails without writing its target.
    let real = root.path().join("real.json");
    fs::write(&real, b"untouched").unwrap();
    let link = root.path().join("link.json");
    symlink(&real, &link).unwrap();
    let via_link = harness.run_no_server_env(
        &format!(
            "eval export '{}' --format atif -o '{}'",
            run_dir.display(),
            link.display()
        ),
        &[],
    );
    assert!(!via_link.success(), "a symlinked -o target must fail");
    assert!(
        via_link.stderr.contains("no-follow"),
        "the refusal names no-follow: {}",
        via_link.stderr
    );
    assert_eq!(
        fs::read(&real).expect("the symlink target"),
        b"untouched",
        "the refused export never followed the symlink"
    );

    // An explicit -o to a fresh path succeeds and is named in the summary.
    let explicit = root.path().join("explicit.json");
    let via_o = harness.run_no_server_env(
        &format!(
            "eval export '{}' --format atif -o '{}'",
            run_dir.display(),
            explicit.display()
        ),
        &[],
    );
    assert!(via_o.success(), "explicit -o failed: {}", via_o.stderr);
    assert!(via_o.stderr.contains("Sensitive"));
    let summary: Value = serde_json::from_str(via_o.stdout.trim()).unwrap();
    assert_eq!(
        summary["output"].as_str().unwrap(),
        explicit.to_str().unwrap()
    );
    assert!(explicit.is_file());
}
