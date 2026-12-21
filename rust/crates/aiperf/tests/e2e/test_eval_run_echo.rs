// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! The Docker-free eval journey: `aiperf eval run` with `dataset.kind:
//! instruction` and the echo preset against the in-repo mock server.

#![cfg(unix)]

use std::fs;
use std::path::Path;

use aiperf_mock_server::MockServerConfig;
use serde_json::{Value, json};

use crate::common::AIPerfHarness;

/// Asserts the raw body carries no duplicate object member at any depth.
/// Comparing parsed `Value`s is duplicate-key blind (a repeated member
/// silently last-wins), so claim 2's envelope equality is checked on the raw
/// bytes too — a body that repeated `tools` or an envelope key would pass the
/// parsed comparison while diverging on the wire.
fn assert_unique_json_members(body: &[u8]) {
    use serde::de::{MapAccess, SeqAccess, Visitor};

    struct Node;
    struct Checked;

    impl<'de> Visitor<'de> for Node {
        type Value = ();

        fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
            formatter.write_str("any JSON node")
        }

        fn visit_bool<E>(self, _: bool) -> Result<(), E> {
            Ok(())
        }
        fn visit_i64<E>(self, _: i64) -> Result<(), E> {
            Ok(())
        }
        fn visit_u64<E>(self, _: u64) -> Result<(), E> {
            Ok(())
        }
        fn visit_f64<E>(self, _: f64) -> Result<(), E> {
            Ok(())
        }
        fn visit_str<E>(self, _: &str) -> Result<(), E> {
            Ok(())
        }
        fn visit_string<E>(self, _: String) -> Result<(), E> {
            Ok(())
        }
        fn visit_none<E>(self) -> Result<(), E> {
            Ok(())
        }
        fn visit_unit<E>(self) -> Result<(), E> {
            Ok(())
        }

        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<(), A::Error> {
            while seq.next_element::<Checked>()?.is_some() {}
            Ok(())
        }

        fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
            let mut seen = std::collections::HashSet::new();
            while let Some(key) = map.next_key::<String>()? {
                assert!(
                    seen.insert(key.clone()),
                    "duplicate object member {key:?} in the raw body"
                );
                map.next_value::<Checked>()?;
            }
            Ok(())
        }
    }

    impl<'de> serde::Deserialize<'de> for Checked {
        fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            deserializer.deserialize_any(Node).map(|_| Checked)
        }
    }

    let _: Checked = serde_json::from_slice(body).expect("the raw body parses");
}

/// Write the echo eval configuration and return its path.
fn write_eval_config(root: &Path, url: &str) -> std::path::PathBuf {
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

/// Read a JSONL artifact's raw lines as values.
fn read_jsonl(path: &Path) -> Vec<Value> {
    fs::read_to_string(path)
        .unwrap_or_else(|error| panic!("reading {}: {error}", path.display()))
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| serde_json::from_str(line).expect("a JSONL row parses"))
        .collect()
}

/// The event kind of one trajectory record.
fn event_kind(record: &Value) -> &str {
    record["event"]
        .as_object()
        .expect("an event object")
        .keys()
        .next()
        .expect("one event key")
}

/// The eval run's three model calls all bind to one correlation id, each a
/// standard record whose uuid the trajectory's completed-call events link.
#[tokio::test]
async fn eval_run_echo_records_and_trajectory() {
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
    let config = write_eval_config(root.path(), &harness.mock.url);
    let run_dir = root.path().join("run");
    let result = harness.run_no_server_env(
        &format!("eval run '{}' -o '{}'", config.display(), run_dir.display()),
        &[],
    );
    assert!(result.success(), "eval run failed: {}", result.stderr);
    let summary: Value = serde_json::from_str(result.stdout.trim()).unwrap();
    assert_eq!(summary["schema_version"], "aiperf.eval.run-summary/1");
    assert_eq!(summary["scope"], "single_trial");
    assert_eq!(summary["stop"], json!("submitted"));
    assert_eq!(summary["records_written"], json!(3));
    assert_eq!(summary["session_retire_errors"], json!(0));
    // The single-task run writes its own log, ending with the file-only line.
    let log = fs::read_to_string(run_dir.join("logs/aiperf.log")).unwrap();
    for milestone in ["eval run starting", "eval run finished"] {
        assert!(log.contains(milestone), "missing {milestone:?} in:\n{log}");
    }
    assert!(!result.stderr.contains("eval run finished"));

    let trial_dir = run_dir
        .join("trials")
        .join("echo")
        .join("instruction")
        .join("rep-0")
        .join("trial-0");
    let trial: Value =
        serde_json::from_slice(&fs::read(trial_dir.join("trial.json")).unwrap()).unwrap();
    assert_eq!(
        trial["completion"],
        json!({
            "schema": "aiperf.eval.terminal-completion/1", "disposition": "completed"
        })
    );
    assert!(
        trial.get("verification").is_none(),
        "echo has no verifier terminal"
    );
    let report_result =
        harness.run_no_server_env(&format!("eval report '{}'", run_dir.display()), &[]);
    assert!(
        report_result.success(),
        "eval report failed: {}",
        report_result.stderr
    );
    let report: Value =
        serde_json::from_slice(&fs::read(run_dir.join("report.json")).unwrap()).unwrap();
    assert_eq!(report["profiles"]["echo"]["complete"], true);
    assert_eq!(report["profiles"]["echo"]["unscored"], 1);
    assert!(
        fs::read_to_string(run_dir.join("report.md"))
            .unwrap()
            .contains("complete: true")
    );

    // The trajectory records the full loop: started, three planned calls, two
    // echo tool completions, the submit, and the terminal stop.
    let trajectory = read_jsonl(&trial_dir.join("trajectory.jsonl"));
    let kinds: Vec<&str> = trajectory.iter().map(event_kind).collect();
    assert_eq!(kinds.first(), Some(&"started"));
    assert_eq!(kinds.last(), Some(&"stopped"));
    let completed: Vec<&Value> = trajectory
        .iter()
        .filter(|record| event_kind(record) == "model_call_completed")
        .collect();
    assert_eq!(completed.len(), 3, "three model calls completed: {kinds:?}");
    let session_ids: std::collections::BTreeSet<&str> = trajectory
        .iter()
        .filter_map(|record| record["event"]["started"]["session_id"].as_str())
        .collect();
    assert_eq!(session_ids.len(), 1, "one session id per agent");

    // The trial's records.jsonl: one standard record per model call, each
    // linked from the trajectory by record_uuid.
    let attempt_records = read_jsonl(&trial_dir.join("records.jsonl"));
    assert_eq!(attempt_records.len(), 3);
    let correlation_ids: std::collections::BTreeSet<&str> = attempt_records
        .iter()
        .map(|row| row["metadata"]["x_correlation_id"].as_str().unwrap())
        .collect();
    assert_eq!(
        correlation_ids.len(),
        1,
        "one x_correlation_id per agent: {correlation_ids:?}"
    );
    let record_uuids: std::collections::BTreeSet<&str> = attempt_records
        .iter()
        .map(|row| row["metadata"]["x_request_id"].as_str().unwrap())
        .collect();
    for call in &completed {
        let record_uuid = call["event"]["model_call_completed"]["record_uuid"]
            .as_str()
            .expect("a completed call carries its record uuid");
        assert!(
            record_uuids.contains(record_uuid),
            "record {record_uuid} linked from the trajectory exists in records.jsonl"
        );
    }

    // records/<profile>.jsonl: the same rows plus the run-directory fields.
    let profile_records = read_jsonl(&run_dir.join("records").join("echo.jsonl"));
    assert_eq!(profile_records.len(), 3);
    for row in &profile_records {
        assert_eq!(row["task_id"], json!("instruction"));
        assert_eq!(row["repetition_index"], json!(0));
        assert_eq!(row["trial_index"], json!(0));
        assert_eq!(
            row["agent_path"],
            json!(correlation_ids.iter().next().unwrap().to_string())
        );
    }

    // plan.json is the Protected plan: it names the profile, model and URLs.
    let plan: Value =
        serde_json::from_slice(&fs::read(run_dir.join("plan.json")).unwrap()).unwrap();
    assert_eq!(plan["schema"], json!("aiperf.eval/1"));
    assert_eq!(
        plan["endpoint_profiles"]["echo"]["model"],
        json!("echo-model")
    );
    assert!(plan.get("report_hash_key").is_some());

    // The mock saw the echo loop: three chat completions, the first two
    // answered with `echo` calls, the last with `submit`.
    let captured = harness.mock.state.request_captures();
    for capture in &captured {
        if capture.route == "/v1/chat/completions" {
            assert_unique_json_members(&capture.body);
        }
    }
    let bodies: Vec<Value> = captured
        .iter()
        .filter(|capture| capture.route == "/v1/chat/completions")
        .map(|capture| serde_json::from_slice(&capture.body).unwrap())
        .collect();
    assert_eq!(bodies.len(), 3, "three model calls reached the mock");
    for (index, body) in bodies.iter().enumerate() {
        let messages = body["messages"].as_array().unwrap();
        assert_eq!(messages[0]["role"], json!("system"));
        assert_eq!(messages[1]["role"], json!("user"));
        assert_eq!(body["model"], json!("echo-model"));
        assert_eq!(body["stream"], json!(true));
        assert_eq!(
            body["tools"][0]["function"]["name"],
            json!("echo"),
            "the echo preset's tool on request {index}"
        );
        if index > 0 {
            let previous = bodies[index - 1]["messages"].as_array().unwrap();
            assert_eq!(
                &messages[..previous.len()],
                previous.as_slice(),
                "history is append-only"
            );
        }
    }
}

/// The trajectory's `model_call_first_token` record is stamped at
/// the client-observed first-token instant — the same wire observation the
/// records plane carries as `first_token_monotonic_ns` (run-origin-relative).
/// Joined per call by the completed sibling's record_uuid, the trajectory's
/// raw-clock stamp minus the records-plane instant is one identical constant
/// (the run origin) across every call: the per-call proof that the restamped
/// record and the records plane sit on one clock timeline.
#[tokio::test]
async fn eval_run_echo_first_token_stamp_matches_the_records_plane() {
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
    let config = write_eval_config(root.path(), &harness.mock.url);
    let run_dir = root.path().join("run");
    let result = harness.run_no_server_env(
        &format!("eval run '{}' -o '{}'", config.display(), run_dir.display()),
        &[],
    );
    assert!(result.success(), "eval run failed: {}", result.stderr);

    let trial_dir = run_dir
        .join("trials")
        .join("echo")
        .join("instruction")
        .join("rep-0")
        .join("trial-0");
    let trajectory = read_jsonl(&trial_dir.join("trajectory.jsonl"));
    let attempt_records = read_jsonl(&trial_dir.join("records.jsonl"));

    let mut offsets = Vec::new();
    for (index, record) in trajectory.iter().enumerate() {
        if event_kind(record) != "model_call_first_token" {
            continue;
        }
        let call = record["event"]["model_call_first_token"]["call"]
            .as_u64()
            .expect("a call index");
        let marker_at_ns = record["at_ns"].as_i64().expect("the marker stamp");
        // The runner's real order: the marker is written at settlement,
        // immediately before its call's completion record.
        let completed = &trajectory[index + 1];
        assert_eq!(
            event_kind(completed),
            "model_call_completed",
            "the marker immediately precedes its completion: {trajectory:?}"
        );
        assert_eq!(
            completed["event"]["model_call_completed"]["call"].as_u64(),
            Some(call),
            "the marker and the completion name one call"
        );
        // The stamp sits inside its own call: at or after the plan's write,
        // strictly before the settlement-time completion stamp.
        let planned = trajectory
            .iter()
            .find(|candidate| {
                event_kind(candidate) == "model_call_planned"
                    && candidate["event"]["model_call_planned"]["call"].as_u64() == Some(call)
            })
            .unwrap_or_else(|| panic!("call {call} has a planned record"));
        let planned_at_ns = planned["at_ns"].as_i64().expect("the plan stamp");
        let completed_at_ns = completed["at_ns"].as_i64().expect("the completion stamp");
        assert!(
            planned_at_ns <= marker_at_ns && marker_at_ns < completed_at_ns,
            "call {call}: planned={planned_at_ns} marker={marker_at_ns} completed={completed_at_ns}"
        );
        let record_uuid = completed["event"]["model_call_completed"]["record_uuid"]
            .as_str()
            .expect("a completed call carries its record uuid");
        let row = attempt_records
            .iter()
            .find(|row| row["metadata"]["x_request_id"].as_str() == Some(record_uuid))
            .unwrap_or_else(|| panic!("record {record_uuid} exists in records.jsonl"));
        let meta = &row["metadata"];
        let start = meta["request_start_monotonic_ns"]
            .as_i64()
            .expect("request start");
        let first = meta["first_token_monotonic_ns"]
            .as_i64()
            .expect("the records-plane first-token instant");
        let end = meta["request_end_monotonic_ns"]
            .as_i64()
            .expect("request end");
        assert!(start <= first && first <= end, "records-plane order: {row}");
        offsets.push(marker_at_ns - first);
    }
    assert_eq!(
        offsets.len(),
        3,
        "every streamed call observed a first token: {offsets:?}"
    );
    let origin = offsets[0];
    assert!(
        offsets.iter().all(|offset| *offset == origin),
        "one shared run-origin offset proves one clock timeline: {offsets:?}"
    );
}

/// The agent request's envelope fields equal a dataset request's on the same
/// profile, except `messages` and the agent-owned `tools` (claim 2).
#[tokio::test]
async fn eval_run_envelope_matches_dataset_request() {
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

    // The dataset side: one synthetic chat request on the same endpoint
    // shape, with the sampling field carried as an endpoint extra.
    let profile = harness.run(&format!(
        "--model echo-model --url {}/v1 --endpoint-type chat --streaming \
         --request-count 1 --concurrency 1 --workers-max 1 --ui none --tokenizer builtin \
         --synthetic-input-tokens-mean 4 --output-tokens-mean 128 \
         --extra-inputs 'temperature:0.7' --extra-inputs 'custom_key:custom_value'",
        harness.mock.url
    ));
    assert!(profile.success(), "profile run failed: {}", profile.stderr);

    let config = write_eval_config(root.path(), &harness.mock.url);
    let run_dir = root.path().join("run");
    let eval = harness.run_no_server_env(
        &format!("eval run '{}' -o '{}'", config.display(), run_dir.display()),
        &[],
    );
    assert!(eval.success(), "eval run failed: {}", eval.stderr);

    let captured = harness.mock.state.request_captures();
    for capture in &captured {
        if capture.route == "/v1/chat/completions" {
            assert_unique_json_members(&capture.body);
        }
    }
    let bodies: Vec<Value> = captured
        .iter()
        .filter(|capture| capture.route == "/v1/chat/completions")
        .map(|capture| serde_json::from_slice(&capture.body).unwrap())
        .collect();
    let dataset = bodies
        .iter()
        .find(|body| body.get("tools").is_none())
        .expect("the dataset request carries no tools field");
    let agent = bodies
        .iter()
        .find(|body| body.get("tools").is_some())
        .expect("the agent request carries tools");
    assert_eq!(dataset["custom_key"], "custom_value");
    let mut dataset_envelope = dataset.clone();
    let mut agent_envelope = agent.clone();
    for body in [&mut dataset_envelope, &mut agent_envelope] {
        let object = body.as_object_mut().unwrap();
        object.remove("messages");
        object.remove("tools");
    }
    assert_eq!(
        agent_envelope, dataset_envelope,
        "envelope fields equal except messages and tools"
    );
}

/// The agent's model calls carry the endpoint credential exactly as a dataset
/// request on the same endpoint does. The profile names its key by
/// `api_key_env`; the value is read host-side from the eval process's
/// environment and must reach the wire as the bearer `Authorization` header.
/// Without it a keyed endpoint answers 401 (`provider_failed { class: auth }`).
#[tokio::test]
async fn eval_run_agent_calls_carry_the_endpoint_credential() {
    const KEY: &str = "sk-eval-echo-probe";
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

    // The dataset side: one synthetic chat request with the same key.
    let profile = harness.run(&format!(
        "--model echo-model --url {}/v1 --endpoint-type chat --streaming --api-key {KEY} \
         --request-count 1 --concurrency 1 --workers-max 1 --ui none --tokenizer builtin \
         --synthetic-input-tokens-mean 4 --output-tokens-mean 16",
        harness.mock.url
    ));
    assert!(profile.success(), "profile run failed: {}", profile.stderr);

    let config = root.path().join("keyed.yaml");
    fs::write(
        &config,
        format!(
            r#"schema: aiperf.eval/1
dataset: {{ kind: instruction, instruction: "Call echo twice, then submit." }}
endpoint_profiles:
  echo: {{ urls: ["{}/v1"], model: "echo-model", streaming: true, api_key_env: AIPERF_E2E_EVAL_KEY }}
agent:
  kind: native
  preset: echo
  limits: {{ model_calls: 4 }}
  sampling: {{ temperature: 0.7, max_output_tokens: 128 }}
"#,
            harness.mock.url
        ),
    )
    .unwrap();
    let run_dir = root.path().join("run");
    let eval = harness.run_no_server_env(
        &format!("eval run '{}' -o '{}'", config.display(), run_dir.display()),
        &[("AIPERF_E2E_EVAL_KEY", KEY)],
    );
    assert!(eval.success(), "eval run failed: {}", eval.stderr);
    let summary: Value = serde_json::from_str(eval.stdout.trim()).unwrap();
    assert_eq!(summary["stop"], json!("submitted"), "{summary}");

    let authorization = |capture: &aiperf_mock_server::RequestCapture| {
        capture
            .headers
            .iter()
            .find(|(name, _)| name.eq_ignore_ascii_case("authorization"))
            .map(|(_, value)| String::from_utf8_lossy(value).into_owned())
    };
    let chat: Vec<_> = harness
        .mock
        .state
        .request_captures()
        .into_iter()
        .filter(|capture| capture.route == "/v1/chat/completions")
        .collect();
    let (agent, dataset): (Vec<_>, Vec<_>) = chat.iter().partition(|capture| {
        serde_json::from_slice::<Value>(&capture.body).unwrap()["tools"].is_array()
    });
    assert!(!dataset.is_empty(), "the dataset request reached the mock");
    assert_eq!(agent.len(), 3, "three agent model calls reached the mock");
    let expected = format!("Bearer {KEY}");
    for capture in dataset.iter().chain(agent.iter()) {
        assert_eq!(
            authorization(capture).as_deref(),
            Some(expected.as_str()),
            "every chat request carries the endpoint credential"
        );
    }
    // The credential is host-side wire state only: the run directory never
    // records it. The walk must see the run's artifacts, or the scan is vacuous.
    let files = walk(&run_dir);
    for name in ["plan.json", "records.jsonl", "trajectory.jsonl"] {
        assert!(
            files
                .iter()
                .any(|path| path.file_name().is_some_and(|file| file == name)),
            "the no-leak walk covers {name}: {files:?}"
        );
    }
    for entry in files {
        let bytes = fs::read(&entry).unwrap();
        assert!(
            !bytes
                .windows(KEY.len())
                .any(|window| window == KEY.as_bytes()),
            "{} records the endpoint credential",
            entry.display()
        );
    }
}

fn validate_raw_identity_join(
    raw: &[(String, Vec<u8>)],
    wire: &[(String, Vec<u8>)],
    records: &[String],
    completed: &[String],
    expected: usize,
) -> Result<(), &'static str> {
    use std::collections::{BTreeMap, BTreeSet};
    if [raw.len(), wire.len(), records.len(), completed.len()]
        .iter()
        .any(|count| *count != expected)
    {
        return Err("row count mismatch");
    }
    let raw_map: BTreeMap<_, _> = raw
        .iter()
        .map(|(id, body)| (id.as_str(), body.as_slice()))
        .collect();
    let wire_map: BTreeMap<_, _> = wire
        .iter()
        .map(|(id, body)| (id.as_str(), body.as_slice()))
        .collect();
    let record_ids: BTreeSet<_> = records.iter().map(String::as_str).collect();
    let completed_ids: BTreeSet<_> = completed.iter().map(String::as_str).collect();
    if [
        raw_map.len(),
        wire_map.len(),
        record_ids.len(),
        completed_ids.len(),
    ]
    .iter()
    .any(|count| *count != expected)
    {
        return Err("duplicate identity");
    }
    if raw_map != wire_map {
        return Err("body-to-identity mismatch");
    }
    let raw_ids: BTreeSet<_> = raw_map.keys().copied().collect();
    if raw_ids != record_ids || raw_ids != completed_ids {
        return Err("missing identity");
    }
    Ok(())
}

/// Bind each raw payload to its own wire UUID, preserving multiplicity across
/// raw, records and trajectory. Shared by instruction and both Harbor routes.
pub(super) fn assert_client_raw_capture(
    attempt: &Path,
    captures: &[aiperf_mock_server::request::capture::RequestCapture],
    expected: usize,
) {
    #[derive(serde::Deserialize)]
    struct RawRow {
        metadata: Value,
        payload: Box<serde_json::value::RawValue>,
        request_headers: Value,
        // The oracle's raw writer suppresses response headers by construction;
        // the key must be absent, never redacted-in-place.
        #[serde(default)]
        response_headers: Option<Value>,
        responses: Vec<Value>,
    }
    let bytes = fs::read(attempt.join("raw.jsonl")).unwrap();
    let rows: Vec<RawRow> = bytes
        .split(|byte| *byte == b'\n')
        .filter(|line| !line.is_empty())
        .map(|line| serde_json::from_slice(line).unwrap())
        .collect();
    let raw: Vec<_> = rows
        .iter()
        .map(|row| {
            (
                row.metadata["x_request_id"].as_str().unwrap().to_owned(),
                row.payload.get().as_bytes().to_vec(),
            )
        })
        .collect();
    let wire: Vec<_> = captures
        .iter()
        .filter(|capture| capture.route == "/v1/chat/completions")
        .map(|capture| {
            (
                std::str::from_utf8(capture.header("x-request-id").unwrap())
                    .unwrap()
                    .to_owned(),
                capture.body.clone(),
            )
        })
        .collect();
    let records: Vec<_> = read_jsonl(&attempt.join("records.jsonl"))
        .iter()
        .map(|row| row["metadata"]["x_request_id"].as_str().unwrap().to_owned())
        .collect();
    let completed: Vec<_> = read_jsonl(&attempt.join("trajectory.jsonl"))
        .iter()
        .filter(|row| event_kind(row) == "model_call_completed")
        .map(|row| {
            row["event"]["model_call_completed"]["record_uuid"]
                .as_str()
                .unwrap()
                .to_owned()
        })
        .collect();
    validate_raw_identity_join(&raw, &wire, &records, &completed, expected).unwrap();
    for row in rows {
        assert!(!row.responses.is_empty());
        assert_eq!(row.request_headers["authorization"], "<redacted>");
        assert!(
            row.response_headers.is_none(),
            "raw.jsonl must not persist response headers"
        );
    }
    let document: Value =
        serde_json::from_slice(&fs::read(attempt.join("trial.json")).unwrap()).unwrap();
    let counters = document
        .get("counters")
        .filter(|value| !value.is_null())
        .unwrap_or(&document["agent"]["counters"]);
    assert_eq!(counters["model_calls"], json!(expected));
    let label = &document["client_capture"];
    assert_eq!(label["plane"], "client");
    assert_eq!(label["raw_bytes"], "absent");
    assert_eq!(label["raw"]["rows"], json!(expected));
    assert_eq!(label["raw"]["status"], "complete");
    assert_eq!(
        label["reconciliation"],
        json!({
            "status": "matched", "model_calls": expected, "records": expected,
            "raw_rows": expected, "rows_skipped": 0, "request_only_rows": 0,
            "completed_calls": expected,
        }),
        "production count/UUID/usage joins on every native writer"
    );
    assert!(matches!(
        label["in_container_model_calls"].as_str(),
        Some("impossible" | "not_observed")
    ));
    use sha2::Digest as _;
    assert_eq!(
        label["raw"]["digest"],
        format!("sha256:{:x}", sha2::Sha256::digest(bytes))
    );
    use std::os::unix::fs::PermissionsExt as _;
    assert_eq!(
        fs::metadata(attempt.join("raw.jsonl"))
            .unwrap()
            .permissions()
            .mode()
            & 0o777,
        0o600
    );
    assert!(fs::read_dir(attempt).unwrap().all(|entry| {
        !entry
            .unwrap()
            .file_name()
            .to_string_lossy()
            .starts_with(".aiperf-")
    }));
}

#[test]
fn raw_identity_join_rejects_swapped_duplicate_and_missing_identities() {
    let wire = vec![
        ("a".to_owned(), b"first".to_vec()),
        ("b".to_owned(), b"second".to_vec()),
    ];
    let ids = vec!["a".to_owned(), "b".to_owned()];
    assert!(validate_raw_identity_join(&wire, &wire, &ids, &ids, 2).is_ok());
    let swapped = vec![
        ("b".to_owned(), b"first".to_vec()),
        ("a".to_owned(), b"second".to_vec()),
    ];
    assert!(validate_raw_identity_join(&swapped, &wire, &ids, &ids, 2).is_err());
    let duplicate = vec![wire[0].clone(), wire[0].clone()];
    assert!(validate_raw_identity_join(&duplicate, &wire, &ids, &ids, 2).is_err());
    assert!(
        validate_raw_identity_join(&wire, &wire, &["a".to_owned(), "a".to_owned()], &ids, 2)
            .is_err()
    );
    assert!(validate_raw_identity_join(&wire, &wire, &ids, &ids[..1], 2).is_err());
}

/// Raw capture: with
/// `capture.raw` on, the trial's `raw.jsonl` (read raw, line by line) holds
/// one row per model call whose `payload` is byte-equal to the mock's own
/// captured request body; row count and the `x_request_id` join are exact
/// against the trajectory and `records.jsonl`; response credential headers
/// are redacted (request-side credential headers already were); and the
/// trial's `client_capture` label binds the artifact's digest, rows and
/// status. The label — never the score — would carry a writer fault; the
/// fault-injection half lives in the eval crate's suite fault matrix
/// (`a_failed_raw_write_keeps_the_score_and_labels_partial`).
#[tokio::test]
async fn eval_run_echo_raw_capture_lane() {
    const KEY: &str = "sk-eval-cookie-probe";
    let harness = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        workers: 2,
        no_tokenizer: true,
        chat_echo_script: true,
        request_capture_capacity: 8,
        chat_response_headers: vec![
            "set-cookie: session=cookie-secret".to_owned(),
            "x-test-marker: n1-control".to_owned(),
        ],
        ..MockServerConfig::default()
    })
    .await;
    let root = tempfile::tempdir().unwrap();
    let config = root.path().join("raw.yaml");
    fs::write(
        &config,
        format!(
            r#"schema: aiperf.eval/1
dataset: {{ kind: instruction, instruction: "Call echo twice, then submit." }}
endpoint_profiles:
  echo: {{ urls: ["{}/v1"], model: "echo-model", streaming: true, api_key_env: AIPERF_E2E_RAW_KEY }}
agent:
  kind: native
  preset: echo
  limits: {{ model_calls: 4 }}
  sampling: {{ temperature: 0.7, max_output_tokens: 128 }}
capture: {{ raw: true }}
"#,
            harness.mock.url
        ),
    )
    .unwrap();
    let run_dir = root.path().join("run");
    let result = harness.run_no_server_env(
        &format!("eval run '{}' -o '{}'", config.display(), run_dir.display()),
        &[("AIPERF_E2E_RAW_KEY", KEY)],
    );
    assert!(result.success(), "eval run failed: {}", result.stderr);
    let summary: Value = serde_json::from_str(result.stdout.trim()).unwrap();
    assert_eq!(summary["stop"], json!("submitted"));
    assert_eq!(summary["records_written"], json!(3));

    let trial_dir = run_dir
        .join("trials")
        .join("echo")
        .join("instruction")
        .join("rep-0")
        .join("trial-0");
    let raw_path = trial_dir.join("raw.jsonl");
    let raw_bytes = fs::read(&raw_path).expect("raw.jsonl exists beside records.jsonl");
    // Owner-only, a real file, never a symlink (the Sensitive artifact's
    // create-new, no-follow, 0600 contract).
    let metadata = fs::symlink_metadata(&raw_path).unwrap();
    assert!(metadata.file_type().is_file());
    {
        use std::os::unix::fs::PermissionsExt as _;
        assert_eq!(metadata.permissions().mode() & 0o777, 0o600);
    }

    /// One raw.jsonl row with the payload's exact source span (RawValue keeps
    /// the bytes verbatim, so byte-equality with the mock's captured body is
    /// checkable — a parsed-then-reserialized comparison would normalize).
    #[derive(serde::Deserialize)]
    struct RawLine {
        metadata: RawLineMetadata,
        payload: Box<serde_json::value::RawValue>,
        #[serde(default)]
        request_headers: std::collections::BTreeMap<String, String>,
        #[serde(default)]
        response_headers: Option<std::collections::BTreeMap<String, String>>,
        #[serde(default)]
        responses: Vec<Value>,
    }
    #[derive(serde::Deserialize)]
    struct RawLineMetadata {
        x_request_id: String,
    }
    let raw_lines: Vec<RawLine> = raw_bytes
        .split(|byte| *byte == b'\n')
        .filter(|line| !line.is_empty())
        .map(|line| serde_json::from_slice(line).expect("a raw.jsonl row parses"))
        .collect();
    assert_eq!(raw_lines.len(), 3, "one raw row per model call");

    // The mock's own witness: the chat completions it received, with exact
    // body bytes and the x-request-id the client put on the wire.
    let captured = harness.mock.state.request_captures();
    let chat: Vec<_> = captured
        .iter()
        .filter(|capture| capture.route == "/v1/chat/completions")
        .collect();
    assert_eq!(chat.len(), 3);

    // Each row's payload is byte-equal to exactly one captured request body.
    let mut unmatched: Vec<&[u8]> = chat.iter().map(|capture| capture.body.as_slice()).collect();
    for line in &raw_lines {
        let payload = line.payload.get().as_bytes();
        let position = unmatched
            .iter()
            .position(|body| *body == payload)
            .unwrap_or_else(|| panic!("no captured request body byte-equals the row payload"));
        unmatched.remove(position);
        // Both flags produce non-empty payloads AND responses.
        assert!(!payload.is_empty());
        assert!(
            !line.responses.is_empty(),
            "the streamed responses are retained"
        );
        // The request credential is redacted; response headers are omitted
        // entirely (the oracle's raw writer suppresses them by construction),
        // so the gateway `set-cookie` cannot land in the artifact.
        assert_eq!(
            line.request_headers
                .get("authorization")
                .map(String::as_str),
            Some("<redacted>"),
            "the request credential is redacted"
        );
        assert!(
            line.response_headers.is_none(),
            "raw.jsonl must not persist response headers"
        );
    }
    assert!(unmatched.is_empty(), "every captured body has its raw row");

    // The uuid join is exact across the wire, the trajectory, records.jsonl
    // and raw.jsonl.
    let trajectory = read_jsonl(&trial_dir.join("trajectory.jsonl"));
    let trajectory_uuids: std::collections::BTreeSet<&str> = trajectory
        .iter()
        .filter(|record| event_kind(record) == "model_call_completed")
        .map(|record| {
            record["event"]["model_call_completed"]["record_uuid"]
                .as_str()
                .expect("record_uuid")
        })
        .collect();
    let records = read_jsonl(&trial_dir.join("records.jsonl"));
    let record_uuids: std::collections::BTreeSet<&str> = records
        .iter()
        .map(|row| row["metadata"]["x_request_id"].as_str().unwrap())
        .collect();
    let raw_uuids: std::collections::BTreeSet<&str> = raw_lines
        .iter()
        .map(|line| line.metadata.x_request_id.as_str())
        .collect();
    let wire_uuids: std::collections::BTreeSet<&str> = chat
        .iter()
        .map(|capture| {
            std::str::from_utf8(
                capture
                    .header("x-request-id")
                    .expect("the client puts x-request-id on the wire"),
            )
            .unwrap()
        })
        .collect();
    assert_eq!(raw_uuids, record_uuids, "raw ≡ records");
    assert_eq!(raw_uuids, trajectory_uuids, "raw ≡ trajectory");
    assert_eq!(raw_uuids, wire_uuids, "raw ≡ the wire's x-request-id");
    assert_client_raw_capture(&trial_dir, &captured, 3);

    // The trial's client_capture label binds the artifact: digest of the
    // exact file bytes, row count, complete status, client plane.
    let attempt: Value =
        serde_json::from_slice(&fs::read(trial_dir.join("trial.json")).unwrap()).unwrap();
    let label = &attempt["client_capture"];
    use sha2::Digest as _;
    assert_eq!(label["plane"], json!("client"));
    assert_eq!(label["raw_bytes"], json!("absent"));
    assert_eq!(label["raw"]["path"], json!("raw.jsonl"));
    assert_eq!(label["raw"]["rows"], json!(3));
    assert_eq!(label["raw"]["status"], json!("complete"));
    assert_eq!(
        label["raw"]["digest"].as_str().unwrap(),
        format!("sha256:{:x}", sha2::Sha256::digest(&raw_bytes)),
        "the label's digest binds the published bytes"
    );

    // plan.json records the explicit capture selection.
    let plan: Value =
        serde_json::from_slice(&fs::read(run_dir.join("plan.json")).unwrap()).unwrap();
    assert_eq!(plan["capture"]["raw"], json!(true));

    // The inspect view renders the label (REQ-NE4).
    let inspected = harness.run_no_server(&format!(
        "eval inspect '{}' --format json",
        run_dir.display()
    ));
    assert!(inspected.success(), "inspect: {}", inspected.stderr);
    let view: Value = serde_json::from_str(&inspected.stdout).unwrap();
    assert_eq!(view["client_capture"]["plane"], json!("client"));
    assert_eq!(view["client_capture"]["raw"]["rows"], json!(3));
    assert_eq!(view["client_capture"]["raw"]["status"], json!("complete"));

    // The credentials never reach the run directory: neither the request
    // credential nor the response cookie secret appears in any artifact.
    // Response headers are unrepresentable in raw.jsonl (the oracle's raw
    // writer suppresses them by construction), so the control marker must
    // NOT survive either: its absence, alongside the retained non-header
    // rows asserted above, pins that the suppression is structural rather
    // than a redaction that could leave a non-sensitive header behind.
    let files = walk(&run_dir);
    assert!(
        files
            .iter()
            .any(|path| path.file_name().is_some_and(|f| f == "raw.jsonl")),
        "the no-leak walk covers raw.jsonl"
    );
    for entry in &files {
        let bytes = fs::read(entry).unwrap();
        for secret in [KEY.as_bytes(), b"cookie-secret"] {
            assert!(
                !bytes.windows(secret.len()).any(|window| window == secret),
                "{} records a credential",
                entry.display()
            );
        }
    }
    let raw_text = String::from_utf8(raw_bytes).unwrap();
    assert!(
        !raw_text.contains("n1-control"),
        "raw.jsonl persists no response header, sensitive or not"
    );
}

/// Reported cache reads must survive the wire, client completion and agent
/// fold. This forced mock hit-rate is a transport/accounting fixture, not cache
/// timing or real-model hit-rate evidence.
#[tokio::test]
async fn eval_run_cached_wire_usage_reaches_trajectory_and_attempt_counters() {
    let mut mock = full_capture_mock();
    mock.fast = false;
    mock.chat_echo_script = true;
    mock.prefix_cache_hit_rate = 0.5;
    let harness = AIPerfHarness::new_with(mock).await;
    let root = tempfile::tempdir().unwrap();
    let config = root.path().join("cache.yaml");
    fs::write(
        &config,
        format!(
            r#"schema: aiperf.eval/1
dataset: {{ kind: instruction, instruction: "Call echo twice, then submit." }}
endpoint_profiles:
  echo: {{ urls: ["{}/v1"], model: "echo-model", streaming: true }}
agent:
  kind: native
  preset: echo
  limits: {{ model_calls: 4 }}
  sampling: {{ temperature: 0.7, max_output_tokens: 128 }}
capture: {{ raw: true }}
"#,
            harness.mock.url
        ),
    )
    .unwrap();
    let run = root.path().join("run");
    let result = harness.run_no_server_env(
        &format!("eval run '{}' -o '{}'", config.display(), run.display()),
        &[],
    );
    assert!(
        result.success(),
        "cache-usage eval failed: {}",
        result.stderr
    );
    let attempt = run.join("trials/echo/instruction/rep-0/trial-0");
    let trajectory = read_jsonl(&attempt.join("trajectory.jsonl"));
    let completed: Vec<_> = trajectory
        .iter()
        .filter_map(|row| row["event"].get("model_call_completed"))
        .collect();
    let records = read_jsonl(&attempt.join("records.jsonl"));
    assert_eq!(completed.len(), 3);
    // The raw lane is the wire witness: one row per model call, each carrying
    // the response frames the client actually received.
    let wire = read_jsonl(&attempt.join("raw.jsonl"));
    assert_eq!(wire.len(), 3, "one raw row per model call");
    let mut prompt_total = 0_u64;
    let mut cached_total = 0_u64;
    for ((raw, completed), record) in wire.iter().zip(completed).zip(records) {
        let usages: Vec<Value> = raw["responses"]
            .as_array()
            .expect("raw responses")
            .iter()
            .flat_map(|response| response["packets"].as_array().unwrap())
            .filter(|packet| packet["name"] == "data")
            .filter_map(|packet| {
                serde_json::from_str::<Value>(packet["value"].as_str().unwrap().trim()).ok()
            })
            .filter_map(|frame| frame.get("usage").cloned())
            .collect();
        assert_eq!(usages.len(), 1, "one terminal usage observation");
        let usage = &usages[0];
        let prompt = usage["prompt_tokens"].as_u64().unwrap();
        let cached = usage["prompt_tokens_details"]["cached_tokens"]
            .as_u64()
            .unwrap();
        assert!(
            cached > 0 && cached < prompt,
            "bounded positive wire cache-read"
        );
        assert_eq!(completed["usage"]["prompt_tokens"], prompt);
        assert_eq!(completed["usage"]["cached_prompt_tokens"], cached);
        assert_eq!(
            record["metrics"]["usage_prompt_cache_read_tokens"]["value"].as_f64(),
            Some(cached as f64)
        );
        prompt_total += prompt;
        cached_total += cached;
    }
    let manifest: Value =
        serde_json::from_slice(&fs::read(attempt.join("trial.json")).unwrap()).unwrap();
    assert_eq!(manifest["counters"]["cached_input_tokens"], cached_total);
    assert_eq!(
        manifest["counters"]["uncached_input_tokens"],
        prompt_total - cached_total
    );
    let stopped = &trajectory.last().unwrap()["event"]["stopped"]["counters"];
    assert_eq!(stopped["cached_input_tokens"], cached_total);
    assert_eq!(
        stopped["uncached_input_tokens"],
        prompt_total - cached_total
    );
}

/// Jitter-free, short streams exercise timing without tokenizer or network IO.
pub(super) fn full_capture_mock() -> MockServerConfig {
    let mut mock = crate::common::tuned_mock_config(20.0, 3.0);
    mock.workers = 2;
    mock.fixed_output_tokens = Some(8);
    // The 120 ms tail remains a clear misattribution signal. Ordinary/CI
    // assertions retain the original 5 ms margin; shared-host diagnostics
    // may label scheduling noise only with explicit opt-in and evidence.
    mock.trailing_usage_delay_ms = 120.0;
    mock.random_seed = Some(7);
    mock.request_capture_capacity = 32;
    mock
}

/// Reconcile native timing with its own received frames, independent of the
/// listener plane's scheduling. Includes tool-call and reasoning output frames.
fn assert_native_client_frame_metrics(raw: &[Value], native: &[Value]) {
    let raw = crate::common::records_by_request_id(raw, "native raw");
    let native = crate::common::records_by_request_id(native, "native metric");
    assert!(!raw.is_empty());
    assert!(
        raw.keys().eq(native.keys()),
        "native raw/metric UUID sets differ"
    );
    for (id, raw) in raw {
        let row = native[id];
        assert!(row["error"].is_null() && raw.get("error").is_none_or(Value::is_null));
        assert_eq!(raw["status"], 200);
        let start = raw["start_perf_ns"].as_i64().unwrap();
        let meta = &row["metadata"];
        for field in [
            "request_start_monotonic_ns",
            "first_token_monotonic_ns",
            "request_end_monotonic_ns",
        ] {
            assert_eq!(raw["metadata"][field], meta[field]);
        }
        let duration = meta["request_end_monotonic_ns"].as_i64().unwrap()
            - meta["request_start_monotonic_ns"].as_i64().unwrap();
        let mut previous = start;
        let mut stamps = Vec::new();
        for response in raw["responses"].as_array().unwrap() {
            let perf = response["perf_ns"].as_i64().unwrap();
            assert!(previous <= perf && perf - start <= duration);
            previous = perf;
            for packet in response["packets"].as_array().unwrap() {
                if packet["name"] != "data" {
                    continue;
                }
                let text = packet["value"].as_str().unwrap().trim();
                if text == "[DONE]" {
                    continue;
                }
                let value: Value = serde_json::from_str(text).unwrap();
                if value["choices"].as_array().unwrap().iter().any(|choice| {
                    let delta = &choice["delta"];
                    ["content", "reasoning_content"]
                        .into_iter()
                        .any(|key| delta[key].as_str().is_some_and(|text| !text.is_empty()))
                        || delta["tool_calls"]
                            .as_array()
                            .is_some_and(|calls| !calls.is_empty())
                }) {
                    stamps.push(perf);
                }
            }
        }
        let first = *stamps.first().expect("native output frame");
        let last = *stamps.last().unwrap();
        assert_eq!(
            first - start,
            meta["first_token_monotonic_ns"].as_i64().unwrap()
                - meta["request_start_monotonic_ns"].as_i64().unwrap()
        );
        for (metric, expected) in [
            ("time_to_first_token", (first - start) as f64 / 1e6),
            ("request_latency", (last - start) as f64 / 1e6),
        ] {
            let actual = row["metrics"][metric]["value"].as_f64().unwrap();
            assert!(
                actual.is_finite() && (actual - expected).abs() < 0.01,
                "native {metric} disagrees with client output-frame anchors: {row}"
            );
        }
        let tokens = row["metrics"]["output_sequence_length"]["value"]
            .as_f64()
            .unwrap();
        if tokens > 1.0 {
            let actual = row["metrics"]["inter_token_latency"]["value"]
                .as_f64()
                .unwrap();
            let expected = (last - first) as f64 / 1e6 / (tokens - 1.0);
            assert!(
                actual.is_finite() && (actual - expected).abs() < 0.01,
                "native ITL disagrees with client output-frame anchors: {row}"
            );
        } else {
            assert!(row["metrics"]["inter_token_latency"].is_null());
        }
    }
}

fn native_frame_fixture() -> (Value, Value) {
    let metadata = json!({"x_request_id":"native-1", "request_start_monotonic_ns":0,
        "first_token_monotonic_ns":20_000_000, "request_end_monotonic_ns":161_000_000});
    let frames: Vec<_> = [
        (20_000_000, json!({"choices":[{"delta":{"content":"a"}}]})),
        (41_000_000, json!({"choices":[{"delta":{"content":"b"}}]})),
        (
            161_000_000,
            json!({"choices":[],"usage":{"completion_tokens":2}}),
        ),
    ]
    .into_iter()
    .map(|(perf, body)| {
        json!({"perf_ns":1_000_000_000 + perf,
            "packets":[{"name":"data","value":body.to_string()}]})
    })
    .collect();
    let raw = json!({"metadata":metadata, "start_perf_ns":1_000_000_000,
        "status":200,"responses":frames});
    let row = json!({"metadata":metadata,"error":null,"metrics":{
        "time_to_first_token":{"value":20.0}, "request_latency":{"value":41.0},
        "inter_token_latency":{"value":21.0}, "output_sequence_length":{"value":2.0}}});
    (raw, row)
}

#[test]
fn native_frame_reconciliation_excludes_the_usage_tail() {
    let (raw, row) = native_frame_fixture();
    assert_native_client_frame_metrics(&[raw], &[row]);
}

#[test]
#[should_panic(expected = "native request_latency")]
fn native_frame_reconciliation_rejects_terminal_latency() {
    let (raw, mut row) = native_frame_fixture();
    row["metrics"]["request_latency"]["value"] = json!(161.0);
    assert_native_client_frame_metrics(&[raw], &[row]);
}

#[test]
#[should_panic(expected = "native ITL")]
fn native_frame_reconciliation_rejects_wrong_itl() {
    let (raw, mut row) = native_frame_fixture();
    row["metrics"]["inter_token_latency"]["value"] = json!(30.0);
    assert_native_client_frame_metrics(&[raw], &[row]);
}

/// MOCK evidence preservation is opt-in, owner-private and create-new. It is
/// a test witness for the collector, not a real-model benchmark or response
/// playback claim.
#[cfg(all(target_os = "linux", feature = "fake-container-runtime"))]
pub(super) fn preserve_mock_proof(run: &Path) {
    use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
    let Some(destination) = std::env::var_os("AIPERF_TIMING_PROOF_MOCK_OUTPUT") else {
        return;
    };
    let destination = std::path::PathBuf::from(destination);
    fs::DirBuilder::new()
        .mode(0o700)
        .create(&destination)
        .expect("new private mock-proof directory");
    for path in walk(run) {
        let relative = path.strip_prefix(run).unwrap();
        let target = destination.join(relative);
        let parent = target.parent().unwrap();
        let mut builder = fs::DirBuilder::new();
        builder.recursive(true).mode(0o700).create(parent).unwrap();
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW)
            .open(target)
            .unwrap();
        std::io::Write::write_all(&mut file, &fs::read(path).unwrap()).unwrap();
    }
}

/// Same-turn Shared attribution is real, but EchoToolDispatcher deliberately
/// does no I/O and reports zero duration. This proves IDs/batching/anchors,
/// NOT positive-duration overlapping execution or a sum-as-wall measurement.
#[tokio::test]
async fn eval_run_parallel_echo_capture_attributes_shared_zero_duration_tools() {
    use aiperf_core::model::agent::spec::AgentProgram;
    use aiperf_core::model::agent::spec::ToolConcurrency;
    const TASK: &str = "Call both echo tools in one turn, then submit.";
    const IDS: [&str; 2] = ["call_mock_parallel_echo_1", "call_mock_parallel_echo_2"];
    let mut mock = full_capture_mock();
    mock.chat_parallel_echo_script = true;
    let harness = AIPerfHarness::new_with(mock).await;
    let root = tempfile::tempdir().unwrap();
    let config = root.path().join("parallel.yaml");
    fs::write(
        &config,
        format!(
            r#"schema: aiperf.eval/1
dataset: {{ kind: instruction, instruction: "{TASK}" }}
endpoint_profiles:
  echo: {{ urls: ["{}/v1"], model: "echo-model", streaming: true }}
agent:
  kind: native
  preset: echo
  limits: {{ model_calls: 4, max_parallel_tool_calls: 4 }}
  sampling: {{ temperature: 0.0, max_output_tokens: 8 }}
capture: {{ raw: true }}
"#,
            harness.mock.url
        ),
    )
    .unwrap();
    let run = root.path().join("run");
    let result = harness.run_no_server(&format!(
        "eval run '{}' -o '{}'",
        config.display(),
        run.display()
    ));
    assert!(
        result.success(),
        "same-turn echo capture: {}",
        result.stderr
    );
    let summary: Value = serde_json::from_str(result.stdout.trim()).unwrap();
    assert_eq!(summary["stop"], "submitted");
    let attempt = run.join("trials/echo/instruction/rep-0/trial-0");
    assert_native_client_frame_metrics(
        &read_jsonl(&attempt.join("raw.jsonl")),
        &read_jsonl(&attempt.join("records.jsonl")),
    );
    let rows = read_jsonl(&attempt.join("trajectory.jsonl"));
    let calls: Vec<_> = rows
        .iter()
        .filter_map(|row| row["event"].get("model_call_completed"))
        .collect();
    assert_eq!(calls.len(), 2);
    let declared: Vec<_> = calls[0]["tool_calls"]
        .as_array()
        .unwrap()
        .iter()
        .map(|call| call["call_id"].as_str().unwrap())
        .collect();
    assert_eq!(
        declared, IDS,
        "two distinct provider IDs belong to ONE model turn"
    );
    let spec = aiperf_workloads::agent::presets::echo_spec(4, TASK).unwrap();
    let AgentProgram::ToolLoop(program) = &spec.program;
    assert_eq!(
        program.tools.concurrency_of("echo"),
        ToolConcurrency::Shared
    );
    assert_eq!(
        program.tools.concurrency_of("submit"),
        ToolConcurrency::Exclusive
    );
    let mut last_plan_seq = 0;
    let mut first_completion_seq = u64::MAX;
    for id in IDS {
        let planned: Vec<_> = rows
            .iter()
            .filter(|row| row["event"]["tool_call_planned"]["call_id"] == id)
            .collect();
        let completed: Vec<_> = rows
            .iter()
            .filter(|row| row["event"]["tool_call_completed"]["call_id"] == id)
            .collect();
        assert_eq!(planned.len(), 1);
        assert_eq!(completed.len(), 1);
        let plan = planned[0];
        let end = completed[0];
        assert!(plan["at_ns"].as_i64().unwrap() <= end["at_ns"].as_i64().unwrap());
        assert_eq!(
            end["event"]["tool_call_completed"]["duration_ns"], 0,
            "actual no-I/O Echo fixture duration"
        );
        last_plan_seq = last_plan_seq.max(plan["seq"].as_u64().unwrap());
        first_completion_seq = first_completion_seq.min(end["seq"].as_u64().unwrap());
    }
    assert!(
        last_plan_seq < first_completion_seq,
        "both Shared intents were recorded before either completion"
    );
    // The same-turn attribution this test proves is already asserted from the
    // trajectory rows above: one plan and one completion per Shared call
    // (`declared`), each completion at or after its own plan, and the Echo
    // dispatcher's deliberate zero duration.
    // Unsupported non-streaming is refused explicitly, not silently converted
    // to the serial script. The request occurs AFTER captured-wire comparisons.
    let response = reqwest::Client::builder().no_proxy().build().unwrap()
        .post(format!("{}/v1/chat/completions", harness.mock.url))
        .json(&json!({"model":"echo-model", "stream":false, "messages":[{"role":"user","content":TASK}]}))
        .send().await.unwrap();
    assert_eq!(response.status(), reqwest::StatusCode::BAD_REQUEST);
    #[cfg(all(target_os = "linux", feature = "fake-container-runtime"))]
    preserve_mock_proof(&run);
}

/// Every regular file under `root`, without following symlinks.
#[test]
fn eval_messages_bearer_wire_and_persisted_artifacts() {
    use std::io::{Read, Write};
    const TOKEN: &str = "messages-env-provenance-canary";
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let wire = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        stream
            .set_read_timeout(Some(std::time::Duration::from_secs(30)))
            .unwrap();
        let mut request = Vec::new();
        let mut chunk = [0; 4096];
        loop {
            let count = stream.read(&mut chunk).unwrap();
            assert!(count > 0, "request ended before its body");
            request.extend_from_slice(&chunk[..count]);
            if let Some(end) = request.windows(4).position(|bytes| bytes == b"\r\n\r\n") {
                let headers = String::from_utf8_lossy(&request[..end]).to_ascii_lowercase();
                let length: usize = headers
                    .lines()
                    .find_map(|line| line.strip_prefix("content-length:"))
                    .unwrap()
                    .trim()
                    .parse()
                    .unwrap();
                if request.len() >= end + 4 + length {
                    break;
                }
            }
        }
        let header_end = request
            .windows(4)
            .position(|bytes| bytes == b"\r\n\r\n")
            .unwrap();
        let headers = String::from_utf8_lossy(&request[..header_end]).to_ascii_lowercase();
        assert!(headers.starts_with("post /v1/messages "));
        assert!(
            headers
                .lines()
                .any(|line| line == format!("authorization: Bearer {TOKEN}").to_ascii_lowercase())
        );
        assert!(!headers.lines().any(|line| line.starts_with("x-api-key:")));
        let frames = [
            json!({"type":"message_start","message":{"id":"msg-test","type":"message","role":"assistant","model":"test","content":[],"usage":{"input_tokens":7,"output_tokens":0}}}),
            json!({"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}),
            json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":TOKEN}}),
            json!({"type":"content_block_stop","index":0}),
            json!({"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"submit-call","name":"submit","input":{}}}),
            json!({"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{}"}}),
            json!({"type":"content_block_stop","index":1}),
            json!({"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":3}}),
            json!({"type":"message_stop"}),
        ];
        let body: String = frames
            .iter()
            .map(|frame| {
                format!(
                    "event: {}\ndata: {frame}\n\n",
                    frame["type"].as_str().unwrap()
                )
            })
            .collect();
        write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
        stream.flush().unwrap();
    });
    let root = tempfile::tempdir().unwrap();
    let config = root.path().join("bearer.yaml");
    fs::write(&config, serde_yaml::to_string(&json!({
        "schema":"aiperf.eval/1", "dataset":{"kind":"instruction","instruction":"Submit now."},
        "endpoint_profiles":{"echo":{"type":"messages","urls":[format!("http://{address}/v1")],"model":"test","streaming":true,"auth_type":"bearer","bearer_token_env":"AIPERF_E2E_MESSAGES_BEARER"}},
        "agent":{"kind":"native","preset":"echo","limits":{"model_calls":1,"wall_time_seconds":20},"sampling":{"temperature":null,"max_output_tokens":128}},
        "capture":{"raw":true}
    })).unwrap()).unwrap();
    let run = root.path().join("run");
    let output = std::process::Command::new(crate::common::exec_binary())
        .args(["eval", "run"])
        .arg(&config)
        .arg("-o")
        .arg(&run)
        .env("AIPERF_E2E_MESSAGES_BEARER", TOKEN)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    wire.join().unwrap();
    let summary: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(summary["stop"], "submitted");
    let attempt = run.join("trials/echo/instruction/rep-0/trial-0");
    for name in ["raw.jsonl", "records.jsonl", "trajectory.jsonl"] {
        let bytes = fs::read(attempt.join(name)).unwrap();
        assert!(
            !bytes.is_empty(),
            "{name} must contain actual persisted data"
        );
        assert!(
            !bytes
                .windows(TOKEN.len())
                .any(|window| window == TOKEN.as_bytes()),
            "{name} leaked the token"
        );
    }
    for path in walk(&run) {
        let bytes = fs::read(&path).unwrap();
        assert!(
            !bytes
                .windows(TOKEN.len())
                .any(|window| window == TOKEN.as_bytes()),
            "{} leaked the token",
            path.display()
        );
    }
    for diagnostic in [&output.stdout, &output.stderr] {
        assert!(
            !diagnostic
                .windows(TOKEN.len())
                .any(|window| window == TOKEN.as_bytes())
        );
    }
}

fn walk(root: &Path) -> Vec<std::path::PathBuf> {
    let mut files = Vec::new();
    let mut pending = vec![root.to_path_buf()];
    while let Some(directory) = pending.pop() {
        for entry in fs::read_dir(&directory).unwrap() {
            let entry = entry.unwrap();
            let kind = entry.file_type().unwrap();
            if kind.is_dir() {
                pending.push(entry.path());
            } else if kind.is_file() {
                files.push(entry.path());
            }
        }
    }
    files
}
