// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Product proof that controller/worker replay preserves a recorded trajectory.

use crate::common;

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use common::*;
use regex::Regex;
use serde_json::{Value, json};

const WORKER_GROUPS: u32 = 2;
const SESSIONS: u32 = 2;
const SOURCE_TRACES: u32 = 2;

fn fixture_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/recorded_agent_replay/pinch_task_pack")
}

fn canonical_fixture_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../workloads/tests/fixtures/recorded_agent_replay")
        .canonicalize()
        .expect("canonical recorded-agent fixture root")
}

fn canonical_replay_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../workloads/tests/input/fixtures/recorded_agent_replay")
        .canonicalize()
        .expect("canonical recorded-agent workspace root")
}

/// Keep a strict Mini-SWE recording under a misleading basename. This makes the
/// controller ship it and workers classify the landed source from decoded content.
///
/// Directory discovery inspects children in stable sorted order, so the renamed
/// `manifest.json` (`task_k8s_debugging_second`) is the corpus's first trace and
/// `recording.json.zst` (`task_k8s_debugging`) its second.
fn write_content_classified_recording(directory: &Path) -> PathBuf {
    copy_fixture_tree(&fixture_root(), directory);
    fs::remove_file(directory.join("expected_requests.json"))
        .expect("remove non-recording request capture from replay directory");
    fs::remove_file(directory.join("reference_capture.json"))
        .expect("remove non-recording reference capture from replay directory");
    let mut recording: Value = serde_json::from_slice(&crate::fixture_archive::decode(
        &fs::read(fixture_root().join("recording.json.zst")).expect("read source recording"),
    ))
    .expect("source recording is JSON");
    recording["metadata"]["task_id"] = Value::String("task_k8s_debugging_second".into());
    recording["metadata"]["pinchbench_manifest_entry"]["task_id"] =
        Value::String("task_k8s_debugging_second".into());
    fs::write(
        directory.join("manifest.json"),
        serde_json::to_vec_pretty(&recording).expect("encode renamed recording"),
    )
    .expect("write content-classified recording fixture");

    let manifest_path = directory.join("benchmark/pinchbench/manifest.json");
    let mut manifest: Value =
        serde_json::from_slice(&fs::read(&manifest_path).expect("read copied Pinch task manifest"))
            .expect("copied Pinch task manifest is JSON");
    manifest["tasks"]
        .as_array_mut()
        .expect("Pinch task list")
        .push(json!({
            "task_id": "task_k8s_debugging_second",
            "path": "tasks/task_k8s_debugging_second.md",
        }));
    fs::write(
        &manifest_path,
        serde_json::to_vec_pretty(&manifest).expect("encode Pinch task manifest"),
    )
    .expect("write copied Pinch task manifest");
    fs::copy(
        directory.join("benchmark/pinchbench/tasks/task_k8s_debugging.md"),
        directory.join("benchmark/pinchbench/tasks/task_k8s_debugging_second.md"),
    )
    .expect("copy second Pinch task");
    directory.to_path_buf()
}

fn copy_fixture_tree(source: &Path, destination: &Path) {
    fs::create_dir_all(destination).expect("create copied fixture directory");
    for entry in fs::read_dir(source).expect("read fixture directory") {
        let entry = entry.expect("read fixture directory entry");
        let destination_path = destination.join(entry.file_name());
        if entry.file_type().expect("inspect fixture entry").is_dir() {
            copy_fixture_tree(&entry.path(), &destination_path);
        } else {
            fs::copy(entry.path(), destination_path).expect("copy fixture file");
        }
    }
}

fn materialize_canonical_replay_root(directory: &Path) -> PathBuf {
    let root = directory.join("canonical-replay-root");
    copy_fixture_tree(&canonical_replay_root(), &root);
    copy_fixture_tree(
        &canonical_fixture_root().join("recordings"),
        &root.join("recordings"),
    );
    fs::copy(
        canonical_fixture_root().join("canonical_manifest.json"),
        root.join("canonical_manifest.json"),
    )
    .expect("copy canonical replay manifest inside replay root");
    root
}

fn write_config(
    directory: &Path,
    url: &str,
    recording: &Path,
    worker_groups: u32,
    concurrency: u32,
) -> PathBuf {
    let config = format!(
        "schemaVersion: \"2.0\"\n\
         benchmark:\n\
        \x20 model: openai/qwen3.6:35b-a3b\n\
        \x20 endpoint:\n\
        \x20   url: {url}\n\
        \x20   type: chat\n\
        \x20   streaming: true\n\
        \x20   use_server_token_count: true\n\
        \x20 dataset:\n\
        \x20   type: file\n\
        \x20   path: {}\n\
        \x20   format: agent_recording\n\
        \x20   sampling: sequential\n\
        \x20   graph:\n\
        \x20     replay_root: {}\n\
        \x20     execute_tools: true\n\
        \x20     allow_host_tools: true\n\
        \x20 profiling:\n\
        \x20   type: concurrency\n\
        \x20   sessions: {SESSIONS}\n\
        \x20   concurrency: {concurrency}\n\
        \x20 artifacts:\n\
        \x20   records:\n\
        \x20     - jsonl\n\
        \x20   raw: true\n\
         runtime:\n\
        \x20 workers: {worker_groups}\n\
        \x20 worker_groups: {worker_groups}\n\
        \x20 ui: none\n",
        recording.display(),
        directory.display(),
    );
    let path = directory.join(format!("recorded-agent-{worker_groups}-worker-groups.yaml"));
    fs::write(&path, config).expect("write recorded-agent distributed config");
    path
}

fn write_recorded_agent_default_config(
    directory: &Path,
    url: &str,
    recording: &Path,
    replay_root: &Path,
) -> PathBuf {
    write_recorded_agent_default_config_for_topology(
        directory,
        url,
        recording,
        replay_root,
        WORKER_GROUPS,
        WORKER_GROUPS,
        SESSIONS,
        "recorded-agent-default-distributed.yaml",
    )
}

#[allow(clippy::too_many_arguments)]
fn write_recorded_agent_default_config_for_topology(
    directory: &Path,
    url: &str,
    recording: &Path,
    replay_root: &Path,
    workers: u32,
    worker_groups: u32,
    sessions: u32,
    filename: &str,
) -> PathBuf {
    let config = format!(
        "schemaVersion: \"2.0\"\n\
         benchmark:\n\
        \x20 model: openai/qwen3.6:35b-a3b\n\
        \x20 endpoint:\n\
        \x20   url: {url}\n\
        \x20   type: chat\n\
        \x20   streaming: true\n\
        \x20   use_server_token_count: true\n\
        \x20 dataset:\n\
        \x20   type: file\n\
        \x20   path: {}\n\
        \x20   format: agent_recording\n\
        \x20   sampling: sequential\n\
        \x20   graph:\n\
        \x20     replay_root: {}\n\
        \x20     execute_tools: true\n\
        \x20     emit_warmup: true\n\
        \x20     pinch_image: aiperf-recorded-agent-pinchbench:v1\n\
        \x20 metadata:\n\
        \x20   hardware: unknown\n\
        \x20   endpoint_placement: remote\n\
        \x20 profiling:\n\
        \x20   type: concurrency\n\
        \x20   sessions: {sessions}\n\
        \x20   concurrency: {worker_groups}\n\
        \x20 artifacts:\n\
        \x20   records:\n\
        \x20     - jsonl\n\
        \x20   raw: true\n\
         runtime:\n\
        \x20 workers: {workers}\n\
        \x20 worker_groups: {worker_groups}\n\
        \x20 ui: none\n",
        recording.display(),
        replay_root.display(),
    );
    let path = directory.join(filename);
    fs::write(&path, config).expect("write recorded-agent-default distributed config");
    path
}

#[tokio::test]
async fn distributed_recorded_replay_rejects_dry_run_before_checkpoint_or_artifacts() {
    let temporary = tempfile::tempdir().expect("temporary dry-run replay source");
    let recording = write_content_classified_recording(temporary.path());
    let harness = AIPerfHarness::new().await;
    let config = write_config(
        temporary.path(),
        &harness.mock.url,
        &recording,
        WORKER_GROUPS,
        1,
    );
    let virtual_replay = fs::read_to_string(&config)
        .expect("read recorded replay config")
        .replace("execute_tools: true", "execute_tools: false")
        .replace("allow_host_tools: true", "allow_host_tools: false");
    fs::write(&config, virtual_replay).expect("write virtual recorded replay config");

    let result = harness.run_env(
        &format!(
            "--config {} --dry-run --tokenizer builtin",
            config.display()
        ),
        &[("AIPERF_DISTRIBUTED_SHARED_ORIGIN", "1")],
    );
    let output = result.output();
    assert!(
        !result.success(),
        "distributed dry-run recorded replay unexpectedly succeeded: {output}"
    );
    assert!(
        output.contains(
            "distributed is wired for transport.type=\"http\" or \"grpc\"; got \"dry_run\""
        ),
        "the controller must reject dry-run recorded replay before worker startup: {output}"
    );
    let unexpected = fs::read_dir(result.artifacts.dir.as_path())
        .expect("read distributed dry-run replay artifact root")
        .collect::<Result<Vec<_>, _>>()
        .expect("enumerate distributed dry-run replay artifacts")
        .into_iter()
        .filter(|entry| {
            let name = entry.file_name();
            name != "logs" && name != ".aiperf-run.lock"
        })
        .collect::<Vec<_>>();
    assert!(
        unexpected.is_empty(),
        "distributed dry-run refusal left checkpoints or benchmark artifacts {unexpected:?}: {output}"
    );
}

fn normalize_payload(mut payload: Value) -> Value {
    let object = payload
        .as_object_mut()
        .expect("recorded replay payload is a JSON object");
    if let Some(model) = object
        .get("model")
        .and_then(Value::as_str)
        .and_then(|model| model.strip_prefix("openai/"))
    {
        object.insert("model".into(), Value::String(model.into()));
    }
    if let Some(max_completion_tokens) = object.remove("max_completion_tokens") {
        assert!(
            !object.contains_key("max_tokens"),
            "payload has both max_tokens and max_completion_tokens: {payload}"
        );
        object.insert("max_tokens".into(), max_completion_tokens);
    }
    object.remove("drop_params");
    object.entry("stream").or_insert(Value::Bool(true));
    object
        .entry("stream_options")
        .or_insert_with(|| json!({"include_usage": true}));
    normalize_cache_namespace(&mut payload);
    payload
}

fn normalize_cache_namespace(payload: &mut Value) {
    static PREFIX: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    let prefix = PREFIX.get_or_init(|| {
        Regex::new(
            r"^\d(?: \d){31}\nPerformance replay cache namespace\. Ignore the digits above\.\n\n",
        )
        .expect("cache namespace expression compiles")
    });
    let Some(messages) = payload.get_mut("messages").and_then(Value::as_array_mut) else {
        return;
    };
    for message in messages {
        let Some(message) = message.as_object_mut() else {
            continue;
        };
        if message.get("role").and_then(Value::as_str) != Some("system") {
            continue;
        }
        let Some(Value::String(content)) = message.get_mut("content") else {
            continue;
        };
        *content = prefix.replace(content, "").into_owned();
        return;
    }
}

fn normalized_payloads(result: &RunResult) -> Vec<Value> {
    let mut payloads = result
        .artifacts
        .raw_records()
        .into_iter()
        .map(|record| {
            assert_eq!(record["status"], 200, "raw record={record}");
            assert!(record["error"].is_null(), "raw record={record}");
            normalize_payload(
                record
                    .get("payload")
                    .cloned()
                    .unwrap_or_else(|| panic!("raw record has no payload: {record}")),
            )
        })
        .collect::<Vec<_>>();
    payloads.sort_by_key(|payload| serde_json::to_string(payload).expect("serialize payload"));
    payloads
}

fn source_recording() -> Value {
    serde_json::from_slice(&crate::fixture_archive::decode(
        &fs::read(fixture_root().join("recording.json.zst")).expect("read recorded source fixture"),
    ))
    .expect("recorded source fixture is JSON")
}

fn source_response_contents(recording: &Value) -> Vec<String> {
    let events = recording["events"]
        .as_array()
        .expect("recorded source has events");
    events
        .iter()
        .enumerate()
        .filter(|(_, event)| event["type"] == "model_call")
        .filter(|(index, _)| {
            events[index + 1..]
                .iter()
                .any(|event| event["type"] == "model_call")
        })
        .filter_map(|(_, event)| {
            event
                .pointer("/response_message/content")
                .and_then(Value::as_str)
        })
        .filter(|content| !content.is_empty())
        .map(str::to_owned)
        .collect()
}

fn source_tool_evidence(recording: &Value) -> Vec<(String, String)> {
    recording["events"]
        .as_array()
        .expect("recorded source has events")
        .iter()
        .filter(|event| event["type"] == "tool_call")
        .map(|event| {
            let command = event
                .pointer("/action/command")
                .and_then(Value::as_str)
                .unwrap_or_else(|| panic!("tool event lacks command: {event}"))
                .to_owned();
            let output = event
                .pointer("/output/output")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned();
            (command, output)
        })
        .collect()
}

fn contains_text(value: &Value, expected: &str) -> bool {
    match value {
        Value::String(actual) => {
            actual.contains(expected)
                || serde_json::from_str::<Value>(actual)
                    .is_ok_and(|nested| contains_text(&nested, expected))
        }
        Value::Array(values) => values.iter().any(|value| contains_text(value, expected)),
        Value::Object(values) => values.values().any(|value| contains_text(value, expected)),
        _ => false,
    }
}

fn replay_timing_shape(result: &RunResult) -> Vec<Value> {
    let metrics = result.artifacts.read_json_file("**/metrics.json");
    let mut calls = metrics["traces"]
        .as_array()
        .expect("replay metrics has traces")
        .iter()
        .flat_map(|trace| {
            trace["calls"]
                .as_array()
                .expect("replay trace has calls")
                .iter()
        })
        .map(replay_call_shape)
        .collect::<Vec<_>>();
    calls.sort_by_key(|call| serde_json::to_string(call).expect("serialize timing shape"));
    calls
}

fn replay_call_shape(call: &Value) -> Value {
    use aiperf_workloads::graph::replay::ReplayCallMetrics;

    let metrics: ReplayCallMetrics =
        serde_json::from_value(call.clone()).expect("replay call metrics match their contract");
    for duration in [
        metrics.raw_end_to_end_ms,
        metrics.raw_inference_ms,
        metrics.raw_generation_ms,
    ] {
        assert!(
            duration.is_finite() && duration >= 0.0,
            "replay call has invalid raw duration: {call}"
        );
    }
    // These are separate live HTTP runs, not recorded or SimClock timings. The
    // unpaced mock can cross the generation-rate threshold as scheduling changes.
    // Compare token/wire diagnostics, not the timing-plausibility subset; retain
    // the finite, nonnegative raw-duration checks above for each run independently.
    let non_timing_reasons = metrics
        .anomaly_reasons
        .iter()
        .filter(|reason| {
            !metrics
                .timing_anomalies
                .iter()
                .any(|timing| timing.as_str() == reason.as_str())
        })
        .collect::<Vec<_>>();
    json!({
        "call_index": metrics.call_index,
        "observed_isl": metrics.observed_isl,
        "observed_osl": metrics.observed_osl,
        "target_osl": metrics.target_osl,
        "recorded_prompt_isl": metrics.recorded_prompt_isl,
        "anomaly_reasons": non_timing_reasons,
    })
}

#[test]
fn replay_call_shape_ignores_measured_rate_but_preserves_non_timing_diagnostics() {
    use aiperf_workloads::graph::replay::{
        ReplayMetricsPolicy, StockReplayMetricsPolicy, TimingAnomalyReason,
    };
    use aiperf_workloads::graph::supplement::TraceCallMeasurement;

    let mut measurement = TraceCallMeasurement::completed("trace", 3);
    let baseline = StockReplayMetricsPolicy.analyze_call(&measurement).unwrap();
    assert!(baseline.anomaly_reasons.is_empty());
    let baseline_shape = replay_call_shape(&serde_json::to_value(&baseline).unwrap());

    measurement.raw_generation_ms = 0.01;
    measurement.stream_total_ms = Some(measurement.ttft_ms.unwrap() + 0.01);
    let fast = StockReplayMetricsPolicy.analyze_call(&measurement).unwrap();
    assert_eq!(
        fast.timing_anomalies,
        vec![TimingAnomalyReason::ImpossibleGenerationRate]
    );
    assert_eq!(
        replay_call_shape(&serde_json::to_value(&fast).unwrap()),
        baseline_shape
    );

    measurement.has_done = false;
    let incomplete = StockReplayMetricsPolicy.analyze_call(&measurement).unwrap();
    let incomplete_shape = replay_call_shape(&serde_json::to_value(incomplete).unwrap());
    assert_eq!(incomplete_shape["anomaly_reasons"], json!(["missing_done"]));
    assert_ne!(incomplete_shape, baseline_shape);
}

fn source_trace_id(trace: &Value) -> &str {
    let trace_id = trace["trace_id"].as_str().expect("terminal trace id");
    aiperf_core::model::graph::model::graph_trace_instance_template_id(trace_id).unwrap_or(trace_id)
}

fn terminal_trace_outcomes(
    result: &RunResult,
    expected_traces: usize,
    expected_actions: usize,
) -> Vec<Value> {
    let summary = result
        .artifacts
        .read_json_file("**/profile_export_graph_trace_summary.json");
    let mut completed = summary["traces"]
        .as_array()
        .expect("replay summary has terminal traces")
        .iter()
        .map(|trace| {
            json!({
                "trace_id": trace["trace_id"],
                "terminal_reason": trace["terminal_reason"],
                "model_calls": trace["model_calls"],
                "tool_calls": trace["tool_calls"],
            })
        })
        .collect::<Vec<_>>();
    assert_eq!(
        completed.len(),
        expected_traces,
        "recorded terminal trace count differs from the controller plan: {summary}"
    );
    assert!(
        !completed.is_empty(),
        "recorded terminal trace output must not be empty: {summary}"
    );
    assert!(
        completed.iter().all(|trace| {
            trace["model_calls"] == expected_actions && trace["tool_calls"] == expected_actions
        }),
        "recorded terminal trace did not complete every source action: {summary}"
    );
    assert!(
        completed
            .iter()
            .all(|trace| trace["terminal_reason"] == "submitted"),
        "worker/controller output did not retain the actual Submitted terminal reason: {summary}"
    );
    completed.sort_by_key(|trace| trace.to_string());
    completed
}

fn aiperf_log(result: &RunResult) -> String {
    let path = result
        .artifacts
        .find_file("**/aiperf.log")
        .expect("distributed run writes logs/aiperf.log");
    fs::read_to_string(path).expect("read distributed run log")
}

fn source_ship_observables(result: &RunResult) -> Vec<String> {
    aiperf_log(result)
        .lines()
        .filter(|line| line.contains("served dataset source over TLS/authenticated transfer"))
        .map(str::to_owned)
        .collect()
}

fn source_ship_counts(observables: &[String]) -> BTreeMap<String, usize> {
    let mut counts = BTreeMap::new();
    for observable in observables {
        let dataset = observable
            .split_whitespace()
            .find_map(|field| field.strip_prefix("dataset="))
            .unwrap_or_else(|| panic!("source shipment omitted its dataset member: {observable}"));
        *counts.entry(dataset.to_owned()).or_default() += 1;
    }
    counts
}

fn expected_source_ship_counts() -> BTreeMap<String, usize> {
    [
        "benchmark/pinchbench/assets/broken_k8s_deployment.yml",
        "benchmark/pinchbench/assets/input.txt",
        "benchmark/pinchbench/manifest.json",
        "benchmark/pinchbench/tasks/task_k8s_debugging.md",
        "benchmark/pinchbench/tasks/task_k8s_debugging_second.md",
        "manifest.json",
        "recorded-agent-1-worker-groups.yaml",
        "recorded-agent-2-worker-groups.yaml",
        "recording.json.zst",
    ]
    .into_iter()
    .map(|member| (member.to_owned(), WORKER_GROUPS as usize))
    .collect()
}

fn expected_scenario_source_ship_counts() -> BTreeMap<String, usize> {
    [
        "benchmark/pinchbench/assets/broken_k8s_deployment.yml",
        "benchmark/pinchbench/assets/input.txt",
        "benchmark/pinchbench/manifest.json",
        "benchmark/pinchbench/tasks/task_k8s_debugging.md",
        "benchmark/pinchbench/tasks/task_k8s_debugging_second.md",
        "manifest.json",
        "recorded-agent-default-distributed.yaml",
        "recording.json.zst",
    ]
    .into_iter()
    .map(|member| (member.to_owned(), WORKER_GROUPS as usize))
    .collect()
}

/// The canonical one-worker scenario needs no override and must remain a
/// comparable, successful real-CLI replay with its authored bounds and wires.
/// Complete overridden controls isolate active-trace and generic timing locks.
#[tokio::test]
#[ignore = "requires Docker, the canonical PinchBench image, and the recorded SWE-bench images"]
async fn recorded_agent_default_canonical_corpus_is_comparable_without_override() {
    let root = canonical_fixture_root();
    let manifest: Value = serde_json::from_slice(
        &fs::read(root.join("canonical_manifest.json")).expect("read canonical manifest"),
    )
    .expect("canonical manifest is JSON");
    let model_calls = manifest["aggregate"]["model_calls"]
        .as_u64()
        .expect("canonical model-call count") as usize;
    let expected_trace_ids = manifest["tasks"]
        .as_array()
        .expect("canonical task list")
        .iter()
        .map(|task| {
            task["task_id"]
                .as_str()
                .expect("canonical task id")
                .to_owned()
        })
        .collect::<BTreeSet<_>>();

    let temporary = tempfile::tempdir().expect("temporary canonical scenario config");
    let replay_root = materialize_canonical_replay_root(temporary.path());
    let harness = AIPerfHarness::new().await;
    let config = write_recorded_agent_default_config_for_topology(
        temporary.path(),
        &harness.mock.url,
        &replay_root.join("canonical_manifest.json"),
        &replay_root,
        1,
        1,
        5,
        "recorded-agent-default-canonical.yaml",
    );
    let result = harness.run_in(
        &format!(
            "--config {} --scenario recorded-agent-default --export-level raw --ui none",
            config.display()
        ),
        "recorded-agent-default-canonical",
    );
    assert!(
        result.success(),
        "canonical recorded-agent-default run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        result.exit_code,
        result.stdout,
        result.stderr
    );
    assert!(
        result
            .artifacts
            .find_file("**/distributed-heartbeat.json")
            .is_none(),
        "the comparable one-worker journey must execute directly"
    );

    let trace_summary = result
        .artifacts
        .read_json_file("**/profile_export_graph_trace_summary.json");
    let failure_rows = fs::read_to_string(result.artifacts.dir.join("failures.tsv"))
        .expect("canonical failure artifact");
    let records = result.artifacts.raw_records();
    let replay_diagnostics = aiperf_log(&result)
        .lines()
        .filter(|line| {
            line.contains("sphinx") || line.contains("tool_environment") || line.contains("ERROR")
        })
        .collect::<Vec<_>>()
        .join("\n");
    assert_eq!(
        records.len(),
        model_calls,
        "canonical raw model calls differ: {trace_summary}; failures.tsv:\n{failure_rows}\nreplay diagnostics:\n{replay_diagnostics}"
    );
    assert!(
        records
            .iter()
            .all(|record| record["status"] == 200 && record["error"].is_null()),
        "canonical replay produced a failed request: {records:#?}"
    );
    let payloads = normalized_payloads(&result);
    assert_eq!(payloads.len(), model_calls, "canonical request wires");
    assert!(
        payloads.iter().all(|payload| {
            payload["model"] == "qwen3.6:35b-a3b"
                && payload["stream"] == true
                && payload["messages"].is_array()
        }),
        "scenario resolution changed the recorded request contract"
    );

    assert_eq!(trace_summary["trace_count"], expected_trace_ids.len());
    assert_eq!(trace_summary["aggregate"]["model_calls"], model_calls);
    assert_eq!(trace_summary["aggregate"]["tool_calls"], 120);
    let traces = trace_summary["traces"]
        .as_array()
        .expect("canonical terminal traces");
    assert_eq!(
        traces
            .iter()
            .map(|trace| source_trace_id(trace).to_owned())
            .collect::<BTreeSet<_>>(),
        expected_trace_ids
    );
    assert!(
        traces
            .iter()
            .all(|trace| trace["terminal_reason"] == "submitted"),
        "every canonical trace must submit: {trace_summary}"
    );
    assert_eq!(
        fs::read_to_string(result.artifacts.dir.join("failures.tsv"))
            .expect("canonical failure artifact"),
        "adapter\ttask_id\tclassification\tcause\n"
    );

    let provenance = result.artifacts.read_json_file("**/replay-provenance.json");
    assert_eq!(provenance["comparable"], true);
    assert_eq!(provenance["debug_overrides"], json!([]));
    let summary = result.artifacts.json();
    assert_eq!(summary["metadata"]["submission_valid"], true);
    assert_eq!(summary["runtime_submission_invalid_reasons"], json!([]));
    assert!(
        summary["metadata"]["submission_invalid_reasons"]
            .as_array()
            .is_none_or(Vec::is_empty),
        "a clean canonical run must have no invalidation: {summary}"
    );
    println!(
        "CANONICAL_ARTIFACT comparable={} debug_overrides={} submission_valid={} submission_invalid_reasons={} runtime_submission_invalid_reasons={} distributed_heartbeat={}",
        provenance["comparable"],
        provenance["debug_overrides"],
        summary["metadata"]["submission_valid"],
        summary["metadata"]["submission_invalid_reasons"],
        summary["runtime_submission_invalid_reasons"],
        result
            .artifacts
            .find_file("**/distributed-heartbeat.json")
            .is_some(),
    );

    // Keep the canonical corpus and one-worker topology unchanged: only the
    // authored active-trace limit differs, so admission must name that lock.
    let concurrent_config = temporary
        .path()
        .join("recorded-agent-default-canonical-concurrent.yaml");
    let authored = fs::read_to_string(&config).expect("read canonical scenario config");
    let concurrency = "    concurrency: 1\n";
    assert_eq!(
        authored.matches(concurrency).count(),
        1,
        "the control must change exactly the canonical profiling concurrency"
    );
    fs::write(
        &concurrent_config,
        authored.replacen(concurrency, "    concurrency: 2\n", 1),
    )
    .expect("write concurrent canonical scenario config");
    let refused = harness.run_in(
        &format!(
            "--config {} --scenario recorded-agent-default --export-level raw --ui none",
            concurrent_config.display()
        ),
        "recorded-agent-default-canonical-concurrency-refusal",
    );
    assert!(
        !refused.success(),
        "concurrency two ran without the explicit override"
    );
    let diagnostic = format!("{}\n{}", refused.stdout, refused.stderr);
    assert!(
        diagnostic.contains("runtime.active_traces"),
        "canonical concurrency refusal must name the active-trace lock: {diagnostic}"
    );
    for absent in [
        "runtime.workers",
        "runtime.worker_groups",
        "dataset.task_order",
    ] {
        assert!(
            !diagnostic.contains(absent),
            "canonical concurrency refusal must isolate active traces, not {absent}: {diagnostic}"
        );
    }
    assert!(
        refused
            .artifacts
            .find_file("**/profile_export_raw.jsonl")
            .is_none(),
        "scenario admission refusal must precede request export"
    );

    for (label, control_config, flags, reason) in [
        (
            "concurrency",
            &concurrent_config,
            "",
            "runtime.active_traces",
        ),
        (
            "ignore-trace-delays",
            &config,
            "--ignore-trace-delays",
            "ignore_trace_delays",
        ),
    ] {
        let control = harness.run_in(
            &format!(
                "--config {} --scenario recorded-agent-default --unsafe-override {flags} \
                 --export-level raw --ui none",
                control_config.display()
            ),
            &format!("recorded-agent-default-canonical-unsafe-{label}"),
        );
        assert!(
            control.success(),
            "canonical {label} override failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
            control.exit_code,
            control.stdout,
            control.stderr
        );
        assert!(
            control
                .artifacts
                .find_file("**/distributed-heartbeat.json")
                .is_none(),
            "canonical {label} control must retain the one-worker direct topology"
        );
        let records = control.artifacts.raw_records();
        assert_eq!(records.len(), model_calls, "{label} must replay all calls");
        assert!(
            records
                .iter()
                .all(|record| record["status"] == 200 && record["error"].is_null()),
            "canonical {label} override produced a failed request: {records:#?}"
        );
        let traces = control
            .artifacts
            .read_json_file("**/profile_export_graph_trace_summary.json");
        assert_eq!(traces["trace_count"], expected_trace_ids.len());
        assert_eq!(traces["aggregate"]["model_calls"], model_calls);
        assert_eq!(traces["aggregate"]["tool_calls"], 120);
        let terminals = traces["traces"]
            .as_array()
            .expect("canonical override terminal traces");
        assert_eq!(terminals.len(), expected_trace_ids.len());
        assert_eq!(
            terminals
                .iter()
                .map(|trace| source_trace_id(trace).to_owned())
                .collect::<BTreeSet<_>>(),
            expected_trace_ids,
            "{label} must retain every canonical task"
        );
        assert!(
            terminals
                .iter()
                .all(|trace| trace["terminal_reason"] == "submitted"),
            "canonical {label} override must complete every task: {traces}"
        );
        assert_eq!(
            fs::read_to_string(control.artifacts.dir.join("failures.tsv"))
                .expect("canonical override failures.tsv"),
            "adapter\ttask_id\tclassification\tcause\n",
            "{label} invalidation must not come from an incomplete corpus"
        );
        let summary = control.artifacts.json();
        assert_eq!(summary["metadata"]["submission_valid"], false);
        assert_eq!(summary["runtime_submission_invalid_reasons"], json!([]));
        let provenance = control
            .artifacts
            .read_json_file("**/replay-provenance.json");
        assert_eq!(provenance["comparable"], false);
        let expected_reasons = BTreeSet::from(["unsafe_override", "non_comparable", reason]);
        for (artifact, reasons) in [
            (
                "summary",
                &summary["metadata"]["submission_invalid_reasons"],
            ),
            ("provenance", &provenance["debug_overrides"]),
        ] {
            let actual = reasons
                .as_array()
                .expect("canonical override reasons")
                .iter()
                .map(|reason| reason.as_str().expect("string override reason"))
                .collect::<BTreeSet<_>>();
            assert_eq!(
                actual, expected_reasons,
                "canonical {label} {artifact} must preserve exactly the real override reasons"
            );
        }
        println!(
            "CANONICAL_OVERRIDE_ARTIFACT control={label} comparable={} debug_overrides={} submission_valid={} submission_invalid_reasons={} runtime_submission_invalid_reasons={}",
            provenance["comparable"],
            provenance["debug_overrides"],
            summary["metadata"]["submission_valid"],
            summary["metadata"]["submission_invalid_reasons"],
            summary["runtime_submission_invalid_reasons"],
        );
    }
}

/// The real CLI scenario stamps `timing_mode` before protocol-v2 execution.
/// The two-task corpus and two-worker topology both exceed the comparable
/// scenario lock, so the explicit override must admit the run and preserve the
/// complete non-comparable evidence in summary and replay provenance.
#[tokio::test]
#[ignore = "requires a running Docker daemon and aiperf-recorded-agent-pinchbench:v1"]
async fn recorded_agent_default_scenario_executes_across_the_distributed_boundary() {
    let source = source_recording();
    let source_responses = source_response_contents(&source);
    let source_tools = source_tool_evidence(&source);
    assert_eq!(source_responses.len(), 1);
    assert_eq!(source_tools.len(), 5);

    let temporary = tempfile::tempdir().expect("temporary recorded-agent-default config");
    let recording = write_content_classified_recording(temporary.path());
    let harness = AIPerfHarness::new().await;
    let config = write_recorded_agent_default_config(
        temporary.path(),
        &harness.mock.url,
        &recording,
        &recording,
    );
    let result = harness.run_env_in(
        &format!(
            "--config {} --scenario recorded-agent-default --unsafe-override \
             --export-level raw --ui none",
            config.display()
        ),
        "recorded-agent-default-distributed",
        &[
            (
                "AIPERF_LOG",
                "warn,aiperf=info,aiperf_distributed_artifact=debug",
            ),
            ("AIPERF_DISTRIBUTED_ARTIFACT_HTTP_FORCE", "1"),
        ],
    );
    assert!(
        result.success(),
        "recorded-agent-default distributed run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        result.exit_code,
        result.stdout,
        result.stderr
    );
    assert!(
        result
            .artifacts
            .find_file("**/distributed-heartbeat.json")
            .is_some(),
        "the scenario must execute through controller/worker groups"
    );
    let source_ship = source_ship_observables(&result);
    assert_eq!(
        source_ship_counts(&source_ship),
        expected_scenario_source_ship_counts(),
        "each worker group must receive every recorded dataset member exactly once"
    );

    let records = result.artifacts.raw_records();
    assert!(!records.is_empty(), "scenario emitted no raw requests");
    assert!(
        records
            .iter()
            .all(|record| record["status"] == 200 && record["error"].is_null()),
        "scenario replay produced a failed request: {records:#?}"
    );
    assert_eq!(
        records.len(),
        (SOURCE_TRACES * 5) as usize,
        "the distributed run must preserve every profiling call"
    );

    let payloads = normalized_payloads(&result);
    assert_eq!(payloads.len(), (SOURCE_TRACES * 5) as usize);
    for response in &source_responses {
        assert!(
            payloads
                .iter()
                .any(|payload| contains_text(payload, response)),
            "distributed replay did not preserve the recorded model response"
        );
    }
    for (command, output) in &source_tools {
        assert!(
            payloads
                .iter()
                .any(|payload| contains_text(payload, command)),
            "recorded tool command was absent from a successor request: {command:?}"
        );
        if !output.is_empty() {
            assert!(
                payloads
                    .iter()
                    .any(|payload| contains_text(payload, output)),
                "recorded tool output was absent from a successor request: {command:?}"
            );
        }
    }

    // Two selected ordinals use `ordinal % worker_group_count`, so they belong
    // to different groups. The controller's strict fold requires each group's
    // expected terminal evidence; both source completions below therefore
    // prove both groups executed, without misreading a group-local worker_id.
    let terminal_traces =
        terminal_trace_outcomes(&result, SOURCE_TRACES as usize, source_tools.len());
    let trace_ids = terminal_traces
        .iter()
        .map(|trace| source_trace_id(trace).to_owned())
        .collect::<BTreeSet<_>>();
    assert_eq!(
        trace_ids,
        BTreeSet::from([
            "task_k8s_debugging".to_owned(),
            "task_k8s_debugging_second".to_owned(),
        ]),
        "the two distinct source tasks must each complete exactly once"
    );
    assert_eq!(
        fs::read_to_string(result.artifacts.dir.join("failures.tsv"))
            .expect("root failure artifact"),
        "adapter\ttask_id\tclassification\tcause\n"
    );

    let provenance = result.artifacts.read_json_file("**/replay-provenance.json");
    assert_eq!(provenance["comparable"], false);
    let summary = result.artifacts.json();
    assert_eq!(summary["metadata"]["submission_valid"], false);
    assert_eq!(summary["runtime_submission_invalid_reasons"], json!([]));
    for reason in ["unsafe_override", "non_comparable", "runtime.worker_groups"] {
        assert!(
            summary["metadata"]["submission_invalid_reasons"]
                .as_array()
                .expect("submission invalid reasons")
                .contains(&json!(reason)),
            "override execution must preserve {reason}: {summary}"
        );
        assert!(
            provenance["debug_overrides"]
                .as_array()
                .expect("provenance debug overrides")
                .contains(&json!(reason)),
            "replay provenance must preserve {reason}: {provenance}"
        );
    }
    println!(
        "DISTRIBUTED_ARTIFACT comparable={} debug_overrides={} submission_valid={} submission_invalid_reasons={} runtime_submission_invalid_reasons={} distributed_heartbeat={}",
        provenance["comparable"],
        provenance["debug_overrides"],
        summary["metadata"]["submission_valid"],
        summary["metadata"]["submission_invalid_reasons"],
        summary["runtime_submission_invalid_reasons"],
        result
            .artifacts
            .find_file("**/distributed-heartbeat.json")
            .is_some(),
    );
}

/// Direct and controller-finalized incomplete scenario replays invalidate their
/// submissions, while the identical subsets without a scenario stay unlabelled.
#[tokio::test]
#[ignore = "requires a running Docker daemon and aiperf-recorded-agent-pinchbench:v1"]
async fn recorded_agent_default_incomplete_replay_scopes_runtime_invalidation_to_scenarios() {
    let temporary = tempfile::tempdir().expect("temporary incomplete scenario config");
    let recording = write_content_classified_recording(temporary.path());
    let harness = AIPerfHarness::new().await;
    for groups in [1, 2] {
        let config = write_recorded_agent_default_config_for_topology(
            temporary.path(),
            &harness.mock.url,
            &recording,
            &recording,
            groups,
            groups,
            1,
            &format!("recorded-agent-default-incomplete-{groups}.yaml"),
        );
        let scenario = harness.run_env_in(
            &format!(
                "--config {} --scenario recorded-agent-default --unsafe-override \
                 --export-level raw --ui none",
                config.display()
            ),
            &format!("recorded-agent-default-incomplete-scenario-{groups}"),
            &[("AIPERF_DISTRIBUTED_ARTIFACT_HTTP_FORCE", "1")],
        );
        assert!(
            scenario.success(),
            "incomplete scenario run failed (groups={groups}, exit {}):\nstdout:\n{}\nstderr:\n{}",
            scenario.exit_code,
            scenario.stdout,
            scenario.stderr
        );
        let summary = scenario.artifacts.json();
        assert_eq!(summary["metadata"]["submission_valid"], false);
        let reasons = summary["metadata"]["submission_invalid_reasons"]
            .as_array()
            .expect("incomplete scenario submission reasons");
        for reason in [
            "unsafe_override",
            "non_comparable",
            "dataset.manifest_digest",
            "dataset.recording_digests",
            "dataset.task_order",
            "incomplete_replay",
        ] {
            assert!(
                reasons.contains(&json!(reason)),
                "incomplete scenario omitted {reason} (groups={groups}): {summary}"
            );
        }
        if groups == 1 {
            assert!(
                reasons.iter().all(|reason| !reason
                    .as_str()
                    .is_some_and(|reason| reason.starts_with("runtime."))),
                "one worker and one group must isolate incomplete_replay: {summary}"
            );
        } else {
            for reason in ["runtime.workers", "runtime.worker_groups"] {
                assert!(
                    reasons.contains(&json!(reason)),
                    "controller finalization must retain the parent topology violation {reason}: {summary}"
                );
            }
        }
        assert_eq!(
            summary["runtime_submission_invalid_reasons"],
            json!(["incomplete_replay"])
        );
        let provenance = scenario
            .artifacts
            .read_json_file("**/replay-provenance.json");
        assert_eq!(provenance["comparable"], false);
        if groups == 2 {
            for reason in [
                "unsafe_override",
                "non_comparable",
                "runtime.workers",
                "runtime.worker_groups",
            ] {
                assert!(
                    provenance["debug_overrides"]
                        .as_array()
                        .expect("incomplete scenario provenance debug overrides")
                        .contains(&json!(reason)),
                    "folded replay provenance omitted {reason}: {provenance}"
                );
            }
        }
        let failures = fs::read_to_string(scenario.artifacts.dir.join("failures.tsv"))
            .expect("incomplete scenario failures.tsv");
        println!(
            "INCOMPLETE_SCENARIO_ARTIFACT groups={groups} comparable={} submission_valid={} submission_invalid_reasons={} runtime_submission_invalid_reasons={} failures={failures:?}",
            provenance["comparable"],
            summary["metadata"]["submission_valid"],
            summary["metadata"]["submission_invalid_reasons"],
            summary["runtime_submission_invalid_reasons"],
        );

        let plain = harness.run_env_in(
            &format!("--config {} --export-level raw --ui none", config.display()),
            &format!("recorded-agent-default-incomplete-no-scenario-{groups}"),
            &[("AIPERF_DISTRIBUTED_ARTIFACT_HTTP_FORCE", "1")],
        );
        assert!(
            plain.success(),
            "no-scenario subset run failed (groups={groups}, exit {}):\nstdout:\n{}\nstderr:\n{}",
            plain.exit_code,
            plain.stdout,
            plain.stderr
        );
        for (label, result) in [("scenario", &scenario), ("no-scenario", &plain)] {
            assert_eq!(
                result
                    .artifacts
                    .find_file("**/distributed-heartbeat.json")
                    .is_some(),
                groups == 2,
                "{label} groups={groups} must exercise the intended finalization path"
            );
            let records = result.artifacts.raw_records();
            assert_eq!(
                records.len(),
                5,
                "{label} groups={groups} must issue every call of exactly one selected task"
            );
            assert!(
                records
                    .iter()
                    .all(|record| record["status"] == 200 && record["error"].is_null()),
                "{label} groups={groups} produced a failed request: {records:#?}"
            );
            // One session over the sorted corpus selects its first trace, the
            // renamed `manifest.json` recording (see
            // `write_content_classified_recording`).
            let traces = terminal_trace_outcomes(result, 1, 5);
            assert_eq!(
                source_trace_id(&traces[0]),
                "task_k8s_debugging_second",
                "{label} groups={groups} must complete only the first admitted task"
            );
            assert_eq!(
                fs::read_to_string(result.artifacts.dir.join("failures.tsv"))
                    .expect("incomplete replay failures.tsv"),
                "adapter\ttask_id\tclassification\tcause\npinchbench\ttask_k8s_debugging\tFailed\t",
                "{label} groups={groups} must retain exactly the unselected admitted task as a failure"
            );
        }
        let plain_summary = plain.artifacts.json();
        assert_eq!(
            plain_summary["runtime_submission_invalid_reasons"],
            json!([])
        );
        assert_eq!(
            plain_summary["metadata"]["scenario"],
            Value::Null,
            "a no-scenario subset must not gain a scenario identity: {plain_summary}"
        );
        assert_eq!(
            plain_summary["metadata"]["submission_valid"],
            Value::Null,
            "a no-scenario subset must not gain a submission verdict: {plain_summary}"
        );
        println!(
            "INCOMPLETE_NO_SCENARIO_ARTIFACT groups={groups} runtime_submission_invalid_reasons={} scenario={} submission_valid={}",
            plain_summary["runtime_submission_invalid_reasons"],
            plain_summary["metadata"]["scenario"],
            plain_summary["metadata"]["submission_valid"],
        );

        // Compare consumes the untouched root summaries. Path-backed replay can
        // already withhold verdicts for unknown workload equivalence, so assert
        // its independent run-health disclosure, not just no better/worse label.
        for (label, left, has_invalidation) in [
            ("scenario", &scenario, true),
            ("no-scenario", &plain, false),
        ] {
            let compared = harness.run_no_server_env(
                &format!(
                    "compare '{}' '{}'",
                    left.artifacts.dir.display(),
                    plain.artifacts.dir.display(),
                ),
                &[("NO_COLOR", "1")],
            );
            assert!(
                compared.success(),
                "{label} groups={groups} compare failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
                compared.exit_code,
                compared.stdout,
                compared.stderr
            );
            assert!(
                compared.stdout.contains("Comparison (avg)")
                    && compared.stdout.contains("request_throughput"),
                "compare must render shared replay metrics: {}",
                compared.stdout
            );
            let status = compared
                .stdout
                .lines()
                .filter(|line| line.starts_with("Run status "))
                .collect::<Vec<_>>();
            let expected_status = if has_invalidation {
                vec!["Run status A: runtime_submission_invalid_reasons: incomplete_replay."]
            } else {
                vec![]
            };
            assert_eq!(
                status, expected_status,
                "{label} groups={groups} compare must scope incomplete-replay health to the scenario: {}",
                compared.stdout
            );
            assert_eq!(
                compared.stdout.contains("incomplete_replay"),
                has_invalidation,
                "{label} groups={groups} compare must consume the emitted runtime reason: {}",
                compared.stdout
            );
            println!("INCOMPLETE_REPLAY_COMPARE groups={groups} left={label} status={status:?}");
        }
    }
}

/// A canonical corpus with two worker groups isolates the topology violation:
/// without the explicit override, admission must fail closed and name that lock.
#[tokio::test]
#[ignore = "requires a running Docker daemon and aiperf-recorded-agent-pinchbench:v1"]
async fn recorded_agent_default_two_worker_groups_require_the_explicit_override() {
    let temporary = tempfile::tempdir().expect("temporary recorded-agent-default config");
    let recording = materialize_canonical_replay_root(temporary.path());
    let harness = AIPerfHarness::new().await;
    let config = write_recorded_agent_default_config_for_topology(
        temporary.path(),
        &harness.mock.url,
        &recording.join("canonical_manifest.json"),
        &recording,
        1,
        2,
        5,
        "recorded-agent-default-two-groups-without-override.yaml",
    );
    let result = harness.run_env_in(
        &format!(
            "--config {} --scenario recorded-agent-default --export-level raw --ui none",
            config.display()
        ),
        "recorded-agent-default-without-override",
        &[("AIPERF_DISTRIBUTED_ARTIFACT_HTTP_FORCE", "1")],
    );
    assert!(
        !result.success(),
        "two worker groups ran without the override"
    );
    let output = format!("{}{}", result.stdout, result.stderr);
    assert!(
        output.contains("runtime.worker_groups"),
        "refusal must name the worker-group lock: {output}"
    );
    assert!(
        !output.contains("runtime.workers"),
        "one worker must isolate the worker-group lock: {output}"
    );
    for line in output
        .lines()
        .filter(|line| line.contains("runtime.worker_groups"))
    {
        println!("NO_OVERRIDE_REFUSAL exit={} line={line}", result.exit_code);
    }
}

/// A regression in distributed replay can be invisible to controller counters:
/// a worker can reissue live responses, drop a tool result, or lose terminal
/// facts while returning the expected request count. The direct run is the
/// independently exercised baseline; both paths must retain source trajectory
/// and folded terminal evidence.
#[tokio::test]
async fn distributed_recorded_replay_matches_direct_execution_across_the_controller_boundary() {
    let source = source_recording();
    let source_responses = source_response_contents(&source);
    let source_tools = source_tool_evidence(&source);
    assert_eq!(
        source_responses.len(),
        1,
        "source responses={source_responses:#?}"
    );
    assert_eq!(source_tools.len(), 5, "source tools={source_tools:#?}");
    assert_eq!(
        source_tools.last().map(|(command, _)| command.as_str()),
        Some("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"),
        "fixture must end at its recorded submission action"
    );

    let temporary = tempfile::tempdir().expect("temporary recorded replay source");
    let recording = write_content_classified_recording(temporary.path());
    let harness = AIPerfHarness::new().await;
    let direct_config = write_config(temporary.path(), &harness.mock.url, &recording, 1, 1);
    let distributed_config = write_config(
        temporary.path(),
        &harness.mock.url,
        &recording,
        WORKER_GROUPS,
        WORKER_GROUPS,
    );

    let direct = harness.run_in(
        &format!(
            "--config {} --export-level raw --ui none",
            direct_config.display()
        ),
        "direct",
    );
    assert!(
        direct.success(),
        "direct recorded replay failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        direct.exit_code,
        direct.stdout,
        direct.stderr
    );

    let distributed = harness.run_env_in(
        &format!(
            "--config {} --export-level raw --ui none",
            distributed_config.display()
        ),
        "distributed",
        &[
            (
                "AIPERF_LOG",
                "warn,aiperf=info,aiperf_distributed_artifact=debug",
            ),
            ("AIPERF_DISTRIBUTED_ARTIFACT_HTTP_FORCE", "1"),
        ],
    );
    assert!(
        distributed.success(),
        "distributed recorded replay failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        distributed.exit_code,
        distributed.stdout,
        distributed.stderr
    );
    assert!(
        distributed
            .artifacts
            .find_file("**/distributed-heartbeat.json")
            .is_some(),
        "worker_groups={WORKER_GROUPS} must execute through the controller/worker product boundary"
    );
    let source_ship = source_ship_observables(&distributed);
    let source_ship_counts = source_ship_counts(&source_ship);
    assert_eq!(
        source_ship_counts,
        expected_source_ship_counts(),
        "each recorded dataset member must be served exactly once per worker group: {source_ship_counts:#?}"
    );
    assert!(
        source_ship.iter().all(|line| {
            line.contains("content_encoding=\"zstd\"") || line.contains("content_encoding=zstd")
        }),
        "recorded source shipment was not zstd encoded: {source_ship:#?}"
    );

    let direct_payloads = normalized_payloads(&direct);
    let distributed_payloads = normalized_payloads(&distributed);
    assert_eq!(direct_payloads.len(), (SOURCE_TRACES * 5) as usize);
    assert_eq!(distributed_payloads.len(), direct_payloads.len());
    assert_eq!(
        distributed_payloads, direct_payloads,
        "controller/worker replay changed normalized recorded requests"
    );

    for response in &source_responses {
        assert!(
            direct_payloads
                .iter()
                .any(|payload| contains_text(payload, response)),
            "direct replay did not substitute a recorded model response into a successor request: {response:?}"
        );
        assert!(
            distributed_payloads
                .iter()
                .any(|payload| contains_text(payload, response)),
            "distributed replay did not preserve a substituted recorded model response: {response:?}"
        );
    }
    for (command, output) in &source_tools {
        for payloads in [&direct_payloads, &distributed_payloads] {
            assert!(
                payloads
                    .iter()
                    .any(|payload| contains_text(payload, command)),
                "recorded tool command was absent from a replay successor request: {command:?}"
            );
            if !output.is_empty() {
                assert!(
                    payloads
                        .iter()
                        .any(|payload| contains_text(payload, output)),
                    "recorded tool output was absent from a replay successor request for {command:?}"
                );
            }
        }
    }

    let direct_timing = replay_timing_shape(&direct);
    let distributed_timing = replay_timing_shape(&distributed);
    assert_eq!(direct_timing.len(), direct_payloads.len());
    assert_eq!(
        distributed_timing, direct_timing,
        "folded replay timing shape changed"
    );

    let direct_tool_time = direct
        .artifacts
        .read_json_file("**/profile_export_graph_tool_time.json");
    let distributed_tool_time = distributed
        .artifacts
        .read_json_file("**/profile_export_graph_tool_time.json");
    for tool_time in [&direct_tool_time, &distributed_tool_time] {
        assert_eq!(
            tool_time["command_count"],
            (SOURCE_TRACES * 5) as u64,
            "tool_time={tool_time}"
        );
        assert_eq!(
            tool_time["trace_count"], SOURCE_TRACES as u64,
            "tool_time={tool_time}"
        );
        assert_eq!(tool_time["backend"], "local", "tool_time={tool_time}");
        let durations = tool_time["durations_s"]
            .as_array()
            .expect("tool timing supplement has duration samples");
        assert_eq!(
            durations.len(),
            (SOURCE_TRACES * 5) as usize,
            "each recorded tool command must produce one duration: {tool_time}"
        );
        assert!(
            durations.iter().all(|duration| duration
                .as_f64()
                .is_some_and(|value| value.is_finite() && value >= 0.0)),
            "tool timing supplement was not finite: {tool_time}"
        );
    }
    assert_eq!(
        distributed_tool_time["command_count"], direct_tool_time["command_count"],
        "controller folded a different tool supplement count"
    );

    assert_eq!(
        terminal_trace_outcomes(&distributed, SOURCE_TRACES as usize, source_tools.len()),
        terminal_trace_outcomes(&direct, SOURCE_TRACES as usize, source_tools.len()),
        "controller/worker replay changed the terminal Submitted trajectory"
    );
    for result in [&direct, &distributed] {
        assert_eq!(
            fs::read_to_string(result.artifacts.dir.join("failures.tsv"))
                .expect("root failure artifact"),
            "adapter\ttask_id\tclassification\tcause\n",
            "verified successful replay must write a header-only root TSV"
        );
    }
}

fn write_codex_recordings(source: &Path, count: usize) {
    fs::create_dir(source).unwrap();
    for index in 0..count {
        let id = format!("failure-proof-{index}");
        let records = [
            json!({"type": "session_meta", "payload": {"id": id}}),
            json!({"type": "response_item", "payload": {
                "type": "message", "role": "user",
                "content": [{"type": "input_text", "text": format!("request {index}")}],
            }}),
            json!({"type": "response_item", "payload": {
                "type": "message", "role": "assistant",
                "content": [{"type": "output_text", "text": "recorded response"}],
            }}),
        ];
        fs::write(
            source.join(format!("session-{index}.jsonl")),
            records
                .into_iter()
                .map(|record| record.to_string())
                .collect::<Vec<_>>()
                .join("\n")
                + "\n",
        )
        .unwrap();
    }
}

#[tokio::test]
async fn distributed_replay_failure_leaf_collision_refuses_before_inference() {
    let fixture = tempfile::tempdir().expect("imported replay fixture");
    let source = fixture.path().join("sessions");
    write_codex_recordings(&source, 2);
    for blocked in [true, false] {
        let mock = MockServerConfig {
            fast: true,
            no_tokenizer: true,
            request_capture_capacity: 32,
            ..Default::default()
        };
        let harness = AIPerfHarness::new_with(mock).await;
        let config = fixture.path().join("collision.yaml");
        fs::write(&config, format!(
            "schemaVersion: \"2.0\"\nbenchmark:\n  model: test-model\n  endpoint:\n    url: {}\n    type: chat\n    streaming: true\n  dataset:\n    type: file\n    path: {}\n    format: agent_recording\n    sampling: sequential\n    graph:\n      source_format: codex\n      replay_root: {}\n  profiling:\n    type: concurrency\n    sessions: 2\n    concurrency: 2\n  artifacts:\n    records: [jsonl]\n    raw: true\nruntime:\n  workers: 2\n  worker_groups: 2\n  ui: none\n",
            harness.mock.url, source.display(), fixture.path().display(),
        )).unwrap();
        let output = harness.artifact_dir.path().join("collision");
        fs::create_dir(&output).unwrap();
        let failures = output.join("failures.tsv");
        if blocked {
            // A failed local run can leave this file without the report that
            // would trigger public rerun rotation.
            fs::write(&failures, b"stale local TSV\n").unwrap();
        }
        let result = harness.run_env_in_artifact_dir(
            &format!("--config {} --export-level raw --ui none", config.display()),
            &[("AIPERF_DISTRIBUTED_ARTIFACT_HTTP_FORCE", "1")],
            &output,
        );
        let diagnostic = format!("{}\n{}", result.stdout, result.stderr);
        let requests = harness
            .mock
            .state
            .request_captures()
            .into_iter()
            .filter(|capture| capture.route == "/v1/chat/completions")
            .count();
        if blocked {
            assert!(!result.success(), "{diagnostic}");
            assert!(
                diagnostic.contains("preflight graph_replay_failures_path before worker launch"),
                "{diagnostic}"
            );
            assert_eq!(requests, 0, "preflight must precede inference");
            assert_eq!(fs::read(&failures).unwrap(), b"stale local TSV\n");
            for absent in [
                "aiperf-v2.json",
                ".aiperf_results_ready.json",
                "distributed-heartbeat.json",
            ] {
                assert!(!output.join(absent).exists(), "unexpected {absent}");
            }
            assert!(
                result
                    .artifacts
                    .find_file("**/profile_export*.jsonl")
                    .is_none()
            );
        } else {
            assert!(result.success(), "{diagnostic}");
            assert_eq!(requests, 2, "positive control must execute both traces");
            assert_eq!(
                fs::read(&failures).unwrap(),
                b"adapter\ttask_id\tclassification\tcause\n"
            );
            assert!(output.join("aiperf-v2.json").is_file());
            assert!(output.join(".aiperf_results_ready.json").is_file());
            assert_eq!(result.artifacts.raw_records().len(), 2);
        }
    }
}

/// Unselected admitted tasks remain failures even when every issued HTTP call succeeds.
#[tokio::test]
async fn distributed_replay_failures_preserve_unselected_admitted_tasks() {
    let fixture = tempfile::tempdir().expect("imported replay fixture");
    let source = fixture.path().join("sessions");
    write_codex_recordings(&source, 3);
    for sessions in [2, 3] {
        let harness = AIPerfHarness::new().await;
        let mut actual = Vec::new();
        for groups in [1, 2] {
            let config = fixture
                .path()
                .join(format!("replay-{sessions}-{groups}.yaml"));
            fs::write(&config, format!(
                "schemaVersion: \"2.0\"\nbenchmark:\n  model: test-model\n  endpoint:\n    url: {}\n    type: chat\n    streaming: true\n  dataset:\n    type: file\n    path: {}\n    format: agent_recording\n    sampling: sequential\n    graph:\n      source_format: codex\n      replay_root: {}\n  profiling:\n    type: concurrency\n    sessions: {sessions}\n    concurrency: 2\n  artifacts:\n    records: [jsonl]\n    raw: true\nruntime:\n  workers: 2\n  worker_groups: {groups}\n  ui: none\n",
                harness.mock.url, source.display(), fixture.path().display(),
            )).unwrap();
            let result = harness.run_env_in(
                &format!("--config {} --export-level raw --ui none", config.display()),
                &format!("tasks-{sessions}-groups-{groups}"),
                &[("AIPERF_DISTRIBUTED_ARTIFACT_HTTP_FORCE", "1")],
            );
            assert!(
                result.success(),
                "exit {}\nstdout:\n{}\nstderr:\n{}",
                result.exit_code,
                result.stdout,
                result.stderr
            );
            assert_eq!(result.artifacts.raw_records().len(), sessions as usize);
            assert!(
                result
                    .artifacts
                    .raw_records()
                    .iter()
                    .all(|row| row.get("error").is_none_or(Value::is_null))
            );
            assert_eq!(
                result
                    .artifacts
                    .find_file("**/distributed-heartbeat.json")
                    .is_some(),
                groups == 2
            );
            let tsv = fs::read_to_string(result.artifacts.dir.join("failures.tsv"))
                .expect("controller/direct root failures.tsv");
            let expected = if sessions == 2 {
                "adapter\ttask_id\tclassification\tcause\ncodex\tfailure-proof-2\tFailed\t"
            } else {
                "adapter\ttask_id\tclassification\tcause\n"
            };
            assert_eq!(tsv, expected, "sessions={sessions} groups={groups}");
            let summary = result.artifacts.json();
            assert_eq!(
                summary["runtime_submission_invalid_reasons"],
                json!([]),
                "no-scenario subset must not gain runtime invalidation: sessions={sessions} groups={groups}"
            );
            assert_eq!(
                summary["metadata"]["submission_valid"],
                Value::Null,
                "no-scenario subset must not gain a submission verdict: {summary}"
            );
            println!(
                "NO_SCENARIO_FAILURE_ARTIFACT sessions={sessions} groups={groups} runtime_submission_invalid_reasons={} submission_valid={}",
                summary["runtime_submission_invalid_reasons"],
                summary["metadata"]["submission_valid"],
            );
            actual.push(tsv);
        }
        assert_eq!(
            actual[0], actual[1],
            "direct and controller failure bytes differ"
        );
    }
}
