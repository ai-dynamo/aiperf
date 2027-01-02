// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native profile -> same executable engine -> selected artifact contracts.
//!
//! This suite intentionally requires completed guarded integration. It never
//! removes a selected preflight guard or skips an unsupported fixture to pass.
//! Raw synthetic provider facts, Native authoring controls and independently
//! held fixture values are the evidence, not the selected projection builder.

use crate::common::*;
use axum::{
    Json,
    body::Body,
    http::{StatusCode, header},
    routing::post,
};
use futures::StreamExt;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
use std::time::Duration;

const WIDE_INPUT: u64 = (1_u64 << 53) + 1;
const PROFILE_COMPLETION: u64 = 8;
const PROFILE_REASONING: u64 = 2;
const FLAT_TEXT: &str = "R1C1R2C2🙂\n\"\\é";
const OUTPUT_KEYS: [&str; 8] = [
    "session_num",
    "conversation_id",
    "turn_index",
    "x_request_id",
    "request_start_ns",
    "request_end_ns",
    "metrics",
    "response_text",
];

fn local_tokenizer() -> PathBuf {
    // Every ordinary local/CI invocation has a deterministic local fixture;
    // explicit overrides still pass the same guards and never fall back to Hub.
    let path = std::env::var_os("AIPERF_E2E_TOKENIZER")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("fixtures/random_range_tokenizer_zero_special")
        });
    assert!(
        path.is_absolute() && path.is_dir(),
        "local tokenizer must be an absolute directory"
    );
    assert!(
        path.join("tokenizer.json").is_file(),
        "local tokenizer has no tokenizer.json"
    );
    path
}

fn cap(payload: &Value) -> u64 {
    let a = payload.get("max_tokens");
    let b = payload.get("max_completion_tokens");
    if let (Some(a), Some(b)) = (a, b) {
        assert_eq!(a, b, "contradictory provider output caps");
    }
    a.or(b)
        .and_then(Value::as_u64)
        .expect("synthetic request output cap")
}

fn wire_harness(fail_one_profile: bool) -> AIPerfHarness {
    wire_harness_with_streaming(fail_one_profile, true, None, None)
}

fn wire_harness_with_streaming(
    fail_one_profile: bool,
    streaming: bool,
    readiness_hits: Option<Arc<AtomicUsize>>,
    profile_hits: Option<Arc<AtomicUsize>>,
) -> AIPerfHarness {
    // When readiness is instrumented the mock also answers the probe's own
    // non-streaming request, so the strict stream assertion only applies to
    // the uninstrumented harness the other suites use.
    let strict_stream = readiness_hits.is_none();
    let profiles = Arc::new(AtomicUsize::new(0));
    let mock = MockServer::start_with_router(
        MockServerConfig {
            no_tokenizer: true,
            workers: 2,
            ttft_jitter_cv: 0.0,
            itl_jitter_cv: 0.0,
            random_seed: Some(7),
            ..Default::default()
        },
        move |router, _| {
            router.route("/selected-artifacts", post(move |Json(payload): Json<Value>| {
            let profiles = profiles.clone();
            let readiness_counter = readiness_hits.clone();
            let profile_counter = profile_hits.clone();
            async move {
                // The chat readiness policy posts its own minimal inference body
                // (in `aiperf_core`'s OpenAI chat endpoint): one
                // "Lo" user message with max_tokens 1. Classify on that exact
                // shape so a malformed profile request can never be mistaken
                // for a probe and hide the production assertion.
                let is_readiness_probe = payload["max_tokens"] == json!(1)
                    && payload["messages"][0]["content"] == json!("Lo");
                if is_readiness_probe {
                    if let Some(counter) = &readiness_counter {
                        counter.fetch_add(1, Ordering::SeqCst);
                    }
                    // Controlled probe delay: if the execution clock included
                    // probe time, the emitted configuration window would be at
                    // least this long. It must not be.
                    tokio::time::sleep(Duration::from_secs(2)).await;
                    // NonServerError: any non-5xx response is readiness success.
                    return (
                        StatusCode::OK,
                        [(header::CONTENT_TYPE, "application/json")],
                        Body::from(
                            json!({
                                "id": "readiness-probe",
                                "object": "chat.completion",
                                "created": 1,
                                "model": "test-model",
                                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
                            })
                            .to_string(),
                        ),
                    );
                }
                if let Some(counter) = &profile_counter {
                    counter.fetch_add(1, Ordering::SeqCst);
                }
                if strict_stream {
                    assert_eq!(payload["stream"], streaming);
                }
                let primer = cap(&payload) == 1;
                if !primer && fail_one_profile && profiles.fetch_add(1, Ordering::SeqCst) == 0 {
                    return (StatusCode::INTERNAL_SERVER_ERROR, [(header::CONTENT_TYPE, "application/json")],
                        Body::from(r#"{"error":{"message":"synthetic selected failure","type":"server_error","code":"fixture"}}"#));
                }
                // Answer in the shape the REQUEST asked for: the readiness probe
                // posts a non-streaming minimal body to this same path.
                if payload["stream"] != json!(true) {
                    let response = json!({
                        "id":"selected-fixture-response", "object":"chat.completion", "created":1, "model":"test-model",
                        "choices":[{"index":0,"message":{"role":"assistant","content":if primer {"W"} else {FLAT_TEXT}},"finish_reason":"stop"}],
                        "usage":{"prompt_tokens":WIDE_INPUT,"completion_tokens":if primer {1} else {PROFILE_COMPLETION},"total_tokens":WIDE_INPUT + if primer {1} else {PROFILE_COMPLETION}}
                    });
                    return (StatusCode::OK, [(header::CONTENT_TYPE, "application/json")], Body::from(response.to_string()));
                }
                // Provider-reported wide counts are synthetic wire facts, not
                // a claim that this tiny request actually tokenized 2^53 tokens.
                let mut frames = if primer {
                    vec![json!({"choices":[{"index":0,"delta":{"content":"W"}}]})]
                } else {
                    vec![
                        json!({"choices":[{"index":0,"delta":{"reasoning_content":"R1"}}]}),
                        json!({"choices":[{"index":0,"delta":{"content":"C1"}}]}),
                        json!({"choices":[{"index":0,"delta":{"reasoning_content":"R2","content":"C2🙂\n\"\\é"}}]}),
                    ]
                };
                frames.push(json!({"choices":[],"usage":{
                    "prompt_tokens": WIDE_INPUT,
                    "completion_tokens": if primer {1} else {PROFILE_COMPLETION},
                    "total_tokens": WIDE_INPUT + if primer {1} else {PROFILE_COMPLETION},
                    "completion_tokens_details":{"reasoning_tokens":if primer {0} else {PROFILE_REASONING}}
                }}));
                for frame in &mut frames {
                    frame["id"] = json!("selected-fixture-response");
                    frame["object"] = json!("chat.completion.chunk");
                    frame["created"] = json!(1);
                    frame["model"] = json!("test-model");
                }
                let mut bytes: Vec<String> = frames.into_iter().map(|frame| format!("data: {frame}\n\n")).collect();
                bytes.push("data: [DONE]\n\n".to_owned());
                let usage_index = bytes.len() - 2;
                let body = futures::stream::iter(bytes.into_iter().enumerate()).then(move |(index, frame)| async move {
                    tokio::time::sleep(Duration::from_millis(if index == usage_index {80} else {5})).await;
                    Ok::<_, std::io::Error>(frame)
                });
                (StatusCode::OK, [(header::CONTENT_TYPE, "text/event-stream")], Body::from_stream(body))
            }
        }))
        },
    );
    AIPerfHarness {
        mock,
        artifact_dir: tempfile::tempdir().unwrap(),
    }
}

struct Fixture {
    _dir: tempfile::TempDir,
    config: PathBuf,
    authored: Value,
}

fn fixture(url: &str, workers: u32, records: bool, raw: bool, summary: bool) -> Fixture {
    let dir = tempfile::tempdir().unwrap();
    let traces = dir.path().join("traces");
    fs::create_dir(&traces).unwrap();
    for (index, id) in ["z-source", "a-source"].into_iter().enumerate() {
        let requests: Vec<_> = (0..5).map(|turn| json!({
            "t":turn as f64, "type":"n", "model":"test-model", "in":64*(turn+1), "out":8,
            "hash_ids": (0..=turn).map(|n| 1000*index+n+1).collect::<Vec<_>>(),
            "input_types":["text"], "output_types":["text"], "stop":"end_turn", "api_time":0.05, "think_time":0.0,
        })).collect();
        fs::write(
            traces.join(format!("trace-{index}.json")),
            serde_json::to_vec(&json!({
                "id":id, "models":["test-model"], "block_size":64, "hash_id_scope":"local",
                "tool_tokens":0, "system_tokens":0, "requests":requests,
            }))
            .unwrap(),
        )
        .unwrap();
    }
    // Exact owning recipe: synthetic WEKA FileDataset + mixed authored phases.
    // Canonical warmup deliberately omits kind/exclusion; never prune it when
    // pinned-consumer admission exposes a mapping defect.
    let authored = json!({
        "schemaVersion":"2.0", "randomSeed":7,
        "benchmark":{
            "model":"test-model",
            "endpoint":{"url":url,"type":"chat","path":"/selected-artifacts","streaming":true,"useServerTokenCount":true},
            "trajectoryStartMinRatio":0.5, "trajectoryStartMaxRatio":0.5,
            "dataset":{"type":"file","path":traces,"format":"weka_trace"},
            "phases":[
                {"name":"warmup","type":"concurrency","concurrency":2,"requests":1,"system_idle_gap_cap_seconds":0.0},
                {"name":"profiling","type":"concurrency","concurrency":2,"requests":2,"failed_request_threshold":1.0},
                {"name":"second-profile","kind":"profiling","type":"concurrency","concurrency":2,"requests":2,"failed_request_threshold":1.0}
            ],
            "runtime":{"workers":workers,"workerGroups":1},
            "artifacts":{"records":if records {json!(["jsonl"])} else {json!(false)},
                "raw":raw,"summary":if summary {json!(["json"])} else {json!(false)},"exportOutputsJson":true}
        }
    });
    let config = dir.path().join("config.json");
    fs::write(&config, serde_json::to_vec_pretty(&authored).unwrap()).unwrap();
    Fixture {
        _dir: dir,
        config,
        authored,
    }
}

fn run(
    h: &AIPerfHarness,
    fixture: &Fixture,
    label: &str,
    selection: Option<&str>,
    exact: bool,
) -> RunResult {
    run_with_cli_args(h, fixture, label, selection, exact, &[])
}

fn run_with_cli_args(
    h: &AIPerfHarness,
    fixture: &Fixture,
    label: &str,
    selection: Option<&str>,
    exact: bool,
    extra_args: &[&str],
) -> RunResult {
    let root = h.artifact_path().join(label);
    let mut args = vec![
        "profile".to_owned(),
        "--config".to_owned(),
        fixture.config.display().to_string(),
        "--artifact-dir".to_owned(),
        root.display().to_string(),
        "--tokenizer".to_owned(),
        local_tokenizer().display().to_string(),
        "--dispatch".to_owned(),
        "centralized".to_owned(),
        "--wait-for-model-timeout".to_owned(),
        "0".to_owned(),
        "--no-gpu-telemetry".to_owned(),
        "--no-server-metrics".to_owned(),
        "--ui".to_owned(),
        "none".to_owned(),
        "--log-level".to_owned(),
        "debug".to_owned(),
    ];
    if let Some(value) = selection {
        args.extend(["--profile-artifact-contract".to_owned(), value.to_owned()]);
    }
    args.extend(extra_args.iter().map(|arg| (*arg).to_owned()));
    crate::common::spawn_child_with_binary(
        Path::new(&exec_binary()),
        args,
        &[
            ("AIPERF_RUNTIME_EXACT_FOLD", if exact { "1" } else { "0" }),
            ("NO_PROXY", "127.0.0.1,localhost"),
            ("no_proxy", "127.0.0.1,localhost"),
        ],
        &["AIPERF_DRY_RUN", "AIPERF_METRICS_SKETCH"],
        120,
        &root,
        None,
    )
    .finish()
}

struct Image(PathBuf);
impl aiperf_results::report::io::distribution_identity::ExecutableImageSource for Image {
    fn open_image(&self) -> std::io::Result<fs::File> {
        fs::File::open(&self.0)
    }
}

fn assert_native_boundary(result: &RunResult, workers: u32, exact: bool) -> Value {
    let native = result.artifacts.native_json();
    assert_eq!(native["schema_version"], "2.0");
    let identity = aiperf_results::report::io::distribution_identity::distribution_id_from_source(
        &Image(PathBuf::from(exec_binary())),
    )
    .unwrap();
    assert_eq!(
        native["run"]["distribution_id"], identity,
        "engine did not report the invoked executable image"
    );
    assert_eq!(native["run"]["requested_workers"], workers);
    assert_eq!(
        native["run"]["executed_workers"], workers,
        "W2 must not silently run W1"
    );
    let marker: Vec<_> = result
        .output()
        .lines()
        .filter(|line| line.contains("record retention path selected"))
        .map(str::to_owned)
        .collect();
    assert!(
        !marker.is_empty(),
        "no actual retention-path evidence: {}",
        result.output()
    );
    assert!(
        marker
            .iter()
            .all(|line| line.contains(&format!("exact_fold={exact}"))),
        "{marker:?}"
    );
    assert_eq!(native["summary"]["was_cancelled"], false);
    native
}

fn profiling(raw: &[Value]) -> Vec<&Value> {
    raw.iter()
        .filter(|row| row["metadata"]["phase_kind"] == "profiling")
        .collect()
}

fn read_outputs(result: &RunResult) -> Value {
    result.artifacts.read_json_file("**/outputs.json")
}

/// The retained reply text of one `outputs.json` row, with presence required so
/// an absent or null value cannot pass as `None == None`.
fn output_text(row: &Value) -> &str {
    row.get("response_text")
        .and_then(Value::as_str)
        .expect("outputs.json rows must carry a non-null response_text")
}

/// One record's deterministic projection: benchmark phase, session number,
/// turn index, conversation id, and each compared metric's value as `f64` bits.
type RecordFacts = (String, u64, u64, Option<String>, Vec<(&'static str, u64)>);

/// Deterministic per-record facts compared between the two readiness arms.
///
/// Artifact record order is not part of the claim: two arms at concurrency
/// greater than one interleave their sessions differently. Callers therefore
/// sort these projections before comparing them. Presence guards stay per
/// record, because they are a structural contract that order cannot affect.
fn deterministic_record_facts(record: &Value) -> RecordFacts {
    let metadata = &record["metadata"];
    for field in ["session_num", "turn_index", "x_request_id"] {
        assert!(
            metadata.get(field).is_some(),
            "metadata.{field} must be present on every record"
        );
    }
    let metrics = [
        "input_sequence_length",
        "output_token_count",
        "output_sequence_length",
    ]
    .into_iter()
    .map(|metric| {
        let value = record["metrics"].get(metric);
        assert!(
            value.is_some(),
            "metric {metric} must be present on every record"
        );
        (
            metric,
            value.and_then(Value::as_f64).map_or(u64::MAX, f64::to_bits),
        )
    })
    .collect();
    (
        metadata["benchmark_phase"]
            .as_str()
            .unwrap_or_default()
            .to_owned(),
        metadata["session_num"]
            .as_u64()
            .expect("metadata.session_num must be an integer"),
        metadata["turn_index"]
            .as_u64()
            .expect("metadata.turn_index must be an integer"),
        metadata
            .get("conversation_id")
            .map(std::string::ToString::to_string),
        metrics,
    )
}

fn assert_selected_rows(result: &RunResult) {
    let raw = result.artifacts.raw_records();
    assert!(
        raw.iter()
            .any(|row| row["metadata"]["phase_kind"] == "warmup"),
        "warmup filter check must be nonvacuous"
    );
    let source = profiling(&raw);
    assert_eq!(source.len(), 4);
    let outputs = read_outputs(result);
    assert_eq!(
        outputs
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect::<Vec<_>>(),
        ["schema_version", "data"]
    );
    assert_eq!(outputs["schema_version"], "1.0");
    let rows = outputs["data"].as_array().unwrap();
    assert_eq!(rows.len(), source.len());
    let by_id: BTreeMap<_, _> = source
        .iter()
        .map(|row| (row["metadata"]["x_request_id"].as_str().unwrap(), *row))
        .collect();
    assert_eq!(by_id.len(), source.len());
    let metric_records = result.artifacts.jsonl();
    let metrics_by_id: BTreeMap<_, _> = metric_records
        .iter()
        .map(|row| (row["metadata"]["x_request_id"].as_str().unwrap(), row))
        .collect();
    assert_eq!(metrics_by_id.len(), metric_records.len());
    let mut seen = BTreeSet::new();
    let mut previous = None;
    for row in rows {
        assert_eq!(
            row.as_object()
                .unwrap()
                .keys()
                .map(String::as_str)
                .collect::<Vec<_>>(),
            OUTPUT_KEYS
        );
        let id = row["x_request_id"].as_str().unwrap();
        assert!(seen.insert(id));
        let raw = by_id
            .get(id)
            .expect("profiling row must join original raw identity");
        for key in [
            "session_num",
            "conversation_id",
            "turn_index",
            "x_request_id",
        ] {
            assert_eq!(row.get(key), raw["metadata"].get(key), "{key}: {row}");
        }
        let metric_record = metrics_by_id.get(id).expect("same-request metric record");
        // Standard record metadata carries UTC export instants; raw metadata
        // instead carries explicitly named run-monotonic terminal bounds.
        for key in ["request_start_ns", "request_end_ns"] {
            assert_eq!(
                row.get(key),
                metric_record["metadata"].get(key),
                "{key}: {row}"
            );
            assert!(row[key].as_i64().unwrap() > 0);
        }
        let coordinate = (
            row["session_num"].as_u64().unwrap(),
            row["turn_index"].as_u64().unwrap(),
        );
        assert!(previous.is_none_or(|value| value <= coordinate));
        previous = Some(coordinate);
        assert_eq!(row["response_text"], FLAT_TEXT);
        assert_eq!(
            row["metrics"]["input_sequence_length"].as_u64(),
            Some(WIDE_INPUT)
        );
        assert_eq!(
            row["metrics"]["output_token_count"].as_u64(),
            Some(PROFILE_COMPLETION - PROFILE_REASONING)
        );
        assert_eq!(
            row["metrics"]["output_sequence_length"].as_u64(),
            Some(PROFILE_COMPLETION)
        );
        let responses = raw["responses"].as_array().unwrap();
        let mut last_content = None;
        let mut last_message = None;
        for response in responses {
            for packet in response["packets"].as_array().unwrap() {
                if packet["name"] != "data" {
                    continue;
                }
                last_message = response["perf_ns"].as_i64();
                if let Ok(chunk) = serde_json::from_str::<Value>(packet["value"].as_str().unwrap())
                {
                    if chunk
                        .pointer("/choices/0/delta/content")
                        .is_some_and(Value::is_string)
                    {
                        last_content = response["perf_ns"].as_i64();
                    }
                    if let Some(usage) = chunk.get("usage") {
                        assert_eq!(usage["prompt_tokens"].as_u64(), Some(WIDE_INPUT));
                        assert_eq!(
                            usage["completion_tokens"].as_u64(),
                            Some(PROFILE_COMPLETION)
                        );
                    }
                }
            }
        }
        assert!(
            last_message.unwrap() > last_content.unwrap(),
            "trailing-message anchor must differ from content"
        );
        let export_span_ms = (row["request_end_ns"].as_i64().unwrap()
            - row["request_start_ns"].as_i64().unwrap()) as f64
            / 1_000_000.0;
        assert!(
            export_span_ms > row["metrics"]["request_latency"].as_f64().unwrap(),
            "epoch end must include trailing response messages, unlike content-bounded latency"
        );
    }
    assert_eq!(seen.len(), by_id.len());
}

fn remove_pointer(value: &mut Value, pointer: &str) {
    let (parent, leaf) = pointer.rsplit_once('/').unwrap();
    let leaf = leaf.replace("~1", "/").replace("~0", "~");
    assert!(
        value
            .pointer_mut(parent)
            .unwrap()
            .as_object_mut()
            .unwrap()
            .remove(&leaf)
            .is_some()
    );
}
fn put_pointer(value: &mut Value, pointer: &str, item: Value) {
    let (parent, leaf) = pointer.rsplit_once('/').unwrap();
    let leaf = leaf.replace("~1", "/").replace("~0", "~");
    assert!(
        value
            .pointer_mut(parent)
            .unwrap()
            .as_object_mut()
            .unwrap()
            .insert(leaf, item)
            .is_none()
    );
}
fn reconstruct(selected: &Value) -> Value {
    // Test-only inverse of emitted inert lineage; no production builder is called.
    let ns = &selected["metadata"]["aiperf_native"];
    let mut restored = selected["input_config"].clone();
    let mut removals = BTreeSet::new();
    for (source, targets) in ns["input_config_relocations"].as_object().unwrap() {
        let values: Vec<_> = targets
            .as_array()
            .unwrap()
            .iter()
            .map(|target| {
                let target = target
                    .as_str()
                    .unwrap()
                    .strip_prefix("/input_config")
                    .unwrap();
                removals.insert(target.to_owned());
                restored.pointer(target).unwrap().clone()
            })
            .collect();
        assert!(!values.is_empty() && values.iter().all(|v| v == &values[0]));
        put_pointer(&mut restored, source, values[0].clone());
    }
    for target in ns["input_config_derived"].as_object().unwrap().keys() {
        removals.insert(target.strip_prefix("/input_config").unwrap().to_owned());
    }
    for target in removals.iter().rev() {
        remove_pointer(&mut restored, target);
    }
    for (source, item) in ns["input_config_residual"].as_object().unwrap() {
        put_pointer(&mut restored, source, item.clone());
    }
    restored
}

fn assert_summary(result: &RunResult, native_control: &Value) -> (Value, Value) {
    let summary = result.artifacts.json();
    assert_eq!(summary["schema_version"], "1.4");
    assert_eq!(summary["aiperf_version"], env!("CARGO_PKG_VERSION"));
    let ns = &summary["metadata"]["aiperf_native"];
    assert_eq!(ns["profile_artifact_contract"], "agentx-1.0.12");
    assert_eq!(ns["is_complete"], true);
    assert_eq!(ns["runtime_submission_invalid_reasons"], json!([]));
    assert!(summary.get("is_complete").is_none());
    for phase in [&summary, &summary["warmup_metrics"]] {
        assert!(phase.get("request_count").is_some());
        assert!(phase.get("error_request_count").is_none());
        assert!(phase.get("completed_request_count").is_none());
        assert!(phase.get("request_error_rate").is_none());
        assert!(
            !phase
                .as_object()
                .unwrap()
                .keys()
                .any(|key| key.starts_with("adj_"))
        );
    }
    let restored = reconstruct(&summary);
    let mut expected = native_control["input_config"].clone();
    // Independent preceding Native run is an authoring-control surface. Only
    // these deliberately changed authored CLI values differ in the selected arm.
    expected["artifacts"]["dir"] = json!(result.artifacts.dir);
    expected["artifacts"]["profile_contract"] = json!("agentx-1.0.12");
    assert_eq!(
        restored, expected,
        "selected authoring did not reconstruct the independent Native control"
    );
    assert!(
        summary["input_config"]["phases"][0]["exclude_from_results"]
            .as_bool()
            .unwrap()
    );
    assert_eq!(summary["input_config"]["phases"][0]["kind"], "warmup");
    assert_eq!(summary["input_config"]["phases"][1]["kind"], "profiling");
    assert_eq!(
        summary["input_config"]["phases"][1]["trajectory_start_min_ratio"],
        0.5
    );
    assert!(
        summary["input_config"]["phases"][2]
            .get("trajectory_start_min_ratio")
            .is_none()
    );
    (summary, expected)
}

fn retain_for_consumer(
    result: &RunResult,
    native_control: &RunResult,
    expected_authoring: &Value,
    label: &str,
) {
    // New PRIVATE test evidence, never an exporter sidecar or public golden.
    let dir = tempfile::Builder::new()
        .prefix("aiperf-selected-cli-consumer-")
        .tempdir()
        .unwrap();
    let source = result.artifacts.dir.join("profile_export_aiperf.json");
    let bytes = fs::read(&source).unwrap();
    let summary_path = dir.path().join("emitted-selected-summary.private.json");
    fs::write(&summary_path, &bytes).unwrap();
    let native_bytes = fs::read(
        native_control
            .artifacts
            .dir
            .join("profile_export_aiperf.json"),
    )
    .unwrap();
    fs::write(
        dir.path().join("independent-native-summary.private.json"),
        &native_bytes,
    )
    .unwrap();
    let authoring_bytes = serde_json::to_vec_pretty(expected_authoring).unwrap();
    fs::write(
        dir.path().join("independent-native-authoring.private.json"),
        &authoring_bytes,
    )
    .unwrap();
    let output_bytes = fs::read(result.artifacts.dir.join("outputs.json")).unwrap();
    fs::write(
        dir.path().join("emitted-selected-outputs.private.json"),
        &output_bytes,
    )
    .unwrap();
    let receipt = json!({"scope":"ACTUAL CLI EMITTED INPUT FOR FUTURE PINNED CONSUMER ONLY; no oracle model run",
        "label":label,"source":source,"summary_path":summary_path,"summary_sha256":format!("{:x}",Sha256::digest(&bytes)),
        "native_control_sha256":format!("{:x}", Sha256::digest(&native_bytes)),
        "independent_expected_authoring_sha256":format!("{:x}", Sha256::digest(&authoring_bytes)),
        "selected_outputs_sha256":format!("{:x}", Sha256::digest(&output_bytes)),
        "expected_authoring_adjustments":["actual selected artifact directory", "explicitly authored artifacts.profile_contract=agentx-1.0.12"],
        "binary":exec_binary(),"binary_sha256":format!("{:x}",Sha256::digest(fs::read(exec_binary()).unwrap()))});
    fs::write(
        dir.path().join("receipt.private.json"),
        serde_json::to_vec_pretty(&receipt).unwrap(),
    )
    .unwrap();
    let retained = dir.keep();
    println!(
        "selected_cli_consumer_evidence={} {}",
        retained.display(),
        receipt
    );
}

#[tokio::test]
async fn selected_explicit_replay_engine_preserves_native_authoring() {
    let h = wire_harness(false);
    let f = fixture(&h.mock.url, 1, true, true, true);
    let native = run_with_cli_args(
        &h,
        &f,
        "weka-native",
        None,
        true,
        &["--replay-engine", "trajectory"],
    );
    assert!(native.success(), "{}", native.output());
    assert_native_boundary(&native, 1, true);
    let native_summary = native.artifacts.json();
    assert_eq!(
        native_summary["input_config"]["replay_engine"],
        "trajectory"
    );
    let selected = run_with_cli_args(
        &h,
        &f,
        "weka-selected",
        Some("agentx-1.0.12"),
        true,
        &["--replay-engine", "trajectory"],
    );
    assert!(selected.success(), "{}", selected.output());
    assert_native_boundary(&selected, 1, true);
    assert_selected_rows(&selected);
    let (summary, expected) = assert_summary(&selected, &native_summary);
    retain_for_consumer(&selected, &native, &expected, "explicit-weka-trajectory");
    assert!(summary["input_config"].get("replay_engine").is_none());
    assert_eq!(
        summary["metadata"]["aiperf_native"]["input_config_residual"]["/replay_engine"],
        "trajectory"
    );
}

#[tokio::test]
async fn selected_explicit_graph_engine_preserves_native_authoring() {
    let h = wire_harness_with_streaming(false, false, None, None);
    let mut f = fixture(&h.mock.url, 1, true, true, true);
    // Graph has no selected-summary relocation scope for trajectory root policies.
    let benchmark = f.authored["benchmark"].as_object_mut().unwrap();
    benchmark.remove("trajectoryStartMinRatio");
    benchmark.remove("trajectoryStartMaxRatio");
    benchmark.get_mut("phases").unwrap()[0]
        .as_object_mut()
        .unwrap()
        .remove("system_idle_gap_cap_seconds");
    fs::write(&f.config, serde_json::to_vec_pretty(&f.authored).unwrap()).unwrap();
    let native = run_with_cli_args(
        &h,
        &f,
        "graph-native",
        None,
        true,
        &["--replay-engine", "graph"],
    );
    assert!(native.success(), "{}", native.output());
    assert_native_boundary(&native, 1, true);
    let native_summary = native.artifacts.json();
    assert_eq!(native_summary["input_config"]["replay_engine"], "graph");
    let selected = run_with_cli_args(
        &h,
        &f,
        "graph-selected",
        Some("agentx-1.0.12"),
        true,
        &["--replay-engine", "graph"],
    );
    assert!(selected.success(), "{}", selected.output());
    assert_native_boundary(&selected, 1, true);
    let summary = selected.artifacts.json();
    assert_eq!(summary["schema_version"], "1.4");
    assert!(summary["input_config"].get("replay_engine").is_none());
    assert_eq!(
        summary["metadata"]["aiperf_native"]["input_config_residual"]["/replay_engine"],
        "graph"
    );
    let mut expected = native_summary["input_config"].clone();
    expected["artifacts"]["dir"] = json!(selected.artifacts.dir);
    expected["artifacts"]["profile_contract"] = json!("agentx-1.0.12");
    assert_eq!(reconstruct(&summary), expected);
    let raw = selected.artifacts.raw_records();
    let records = profiling(&raw);
    assert!(!records.is_empty());
    let outputs = read_outputs(&selected);
    assert_eq!(outputs["schema_version"], "1.0");
    let rows = outputs["data"].as_array().unwrap();
    assert_eq!(rows.len(), records.len());
    for record in records {
        let row = rows
            .iter()
            .find(|row| row["x_request_id"] == record["metadata"]["x_request_id"])
            .expect("completed graph profiling record must retain its selected output");
        assert_eq!(row["response_text"], FLAT_TEXT);
    }
    retain_for_consumer(&selected, &native, &expected, "explicit-weka-graph");
}

#[tokio::test]
async fn selected_real_cli_shards_and_retention_paths_preserve_contracts() {
    let h = wire_harness(false);
    for workers in [1, 2] {
        for exact in [true, false] {
            let f = fixture(&h.mock.url, workers, true, true, true);
            assert_eq!(f.authored["benchmark"]["phases"][0].get("kind"), None);
            let label = format!("w{workers}-fold{exact}");
            let native = run(&h, &f, &format!("{label}-native"), None, exact);
            assert!(native.success(), "{}", native.output());
            assert_native_boundary(&native, workers, exact);
            let native_summary = native.artifacts.json();
            assert_eq!(native_summary["schema_version"], "1.7");
            assert!(native_summary.pointer("/metadata/aiperf_native").is_none());
            let ordinary = read_outputs(&native);
            assert_eq!(ordinary["schema_version"], "1.1");
            assert!(ordinary.get("warmup").is_some());
            assert!(
                ordinary["data"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .all(|row| row["response_text"] == FLAT_TEXT)
            );
            let selected = run(
                &h,
                &f,
                &format!("{label}-selected"),
                Some("agentx-1.0.12"),
                exact,
            );
            assert!(selected.success(), "{}", selected.output());
            let native_v2 = assert_native_boundary(&selected, workers, exact);
            assert_selected_rows(&selected);
            let (summary, expected_authoring) = assert_summary(&selected, &native_summary);
            assert_eq!(
                summary["request_count"]["avg"],
                native_summary["request_count"]["avg"]
            );
            assert_eq!(native_v2["schema_version"], "2.0");
            assert_eq!(
                selected.artifacts.csv().lines().next(),
                native.artifacts.csv().lines().next()
            );
            assert!(!selected.artifacts.csv().contains("aiperf_native"));
            retain_for_consumer(&selected, &native, &expected_authoring, &label);
        }
    }
}

#[tokio::test]
async fn explicit_native_real_cli_keeps_independent_native_contract() {
    let h = wire_harness(false);
    let f = fixture(&h.mock.url, 1, true, true, true);
    let absent = run(&h, &f, "absent", None, true);
    let explicit = run(&h, &f, "explicit-native", Some("native"), true);
    assert!(
        absent.success() && explicit.success(),
        "{}\n{}",
        absent.output(),
        explicit.output()
    );
    for result in [&absent, &explicit] {
        assert_native_boundary(result, 1, true);
        let summary = result.artifacts.json();
        assert_eq!(summary["schema_version"], "1.7");
        assert!(summary.pointer("/metadata/aiperf_native").is_none());
        assert_eq!(read_outputs(result)["schema_version"], "1.1");
        assert!(result.artifacts.csv().starts_with("Metric,"));
    }
    assert_eq!(
        explicit.artifacts.json()["input_config"]["artifacts"]["profile_contract"],
        "native"
    );
    assert!(
        absent.artifacts.json()["input_config"]["artifacts"]
            .get("profile_contract")
            .is_none()
    );
    // Fresh UUIDs, real clocks and explicit authorship legitimately differ;
    // byte equality is owned by the same-input exporter golden controls.
}

#[tokio::test]
async fn selected_outputs_do_not_enable_raw_or_records_and_json_disable_has_no_sidecar() {
    let h = wire_harness(false);
    for summary_enabled in [true, false] {
        let f = fixture(&h.mock.url, 1, false, false, summary_enabled);
        let result = run(
            &h,
            &f,
            if summary_enabled {
                "no-capture"
            } else {
                "no-summary"
            },
            Some("agentx-1.0.12"),
            true,
        );
        assert!(result.success(), "{}", result.output());
        assert!(
            result
                .artifacts
                .find_file("**/*profile_export.jsonl")
                .is_none()
        );
        assert!(
            result
                .artifacts
                .find_file("**/*profile_export_raw.jsonl")
                .is_none()
        );
        assert!(
            result
                .artifacts
                .find_file("**/*profile_export_aiperf.csv")
                .is_some()
        );
        let outputs = read_outputs(&result);
        assert_eq!(outputs["schema_version"], "1.0");
        assert!(
            outputs["data"]
                .as_array()
                .unwrap()
                .iter()
                .all(|row| row["response_text"] == FLAT_TEXT)
        );
        assert_eq!(
            result
                .artifacts
                .find_file("**/*profile_export_aiperf.json")
                .is_some(),
            summary_enabled
        );
        if summary_enabled {
            let value = result.artifacts.json();
            assert_eq!(value["input_config"]["artifacts"]["records"], false);
            assert_eq!(value["input_config"]["artifacts"]["raw"], false);
        }
        for entry in fs::read_dir(&result.artifacts.dir).unwrap() {
            let name = entry.unwrap().file_name().to_string_lossy().into_owned();
            assert!(
                !name.contains("provenance"),
                "unexpected provenance sidecar {name}"
            );
        }
    }
}

#[tokio::test]
async fn selected_graph_phase_export_failure_keeps_outputs_before_failing() {
    let h = wire_harness_with_streaming(false, false, None, None);
    for exact in [false, true] {
        let mut f = fixture(&h.mock.url, 1, true, true, false);
        f.authored["benchmark"]["replayEngine"] = json!("graph");
        fs::write(&f.config, serde_json::to_vec_pretty(&f.authored).unwrap()).unwrap();
        let label = if exact {
            "graph-phase-fault-fold"
        } else {
            "graph-phase-fault-retain"
        };
        let root = h.artifact_path().join(label);
        let blocked = root.join("phases/warmup");
        fs::create_dir_all(blocked.parent().unwrap()).unwrap();
        fs::write(&blocked, "operator-owned phase directory blocker").unwrap();

        let result = run(&h, &f, label, Some("agentx-1.0.12"), exact);
        assert!(!result.success(), "{}", result.output());
        assert!(
            result.output().contains("deferring local failure"),
            "{}",
            result.output()
        );
        assert!(
            result.output().contains("execution_failed"),
            "{}",
            result.output()
        );
        let raw = result.artifacts.raw_records();
        let prof = profiling(&raw);
        assert!(!prof.is_empty());
        let outputs = read_outputs(&result);
        let rows = outputs["data"].as_array().unwrap();
        assert_eq!(rows.len(), prof.len());
        for record in prof {
            let row = rows
                .iter()
                .find(|row| row["x_request_id"] == record["metadata"]["x_request_id"])
                .expect("completed profiling record must retain its selected output");
            assert_eq!(row["response_text"], FLAT_TEXT);
        }
        assert_eq!(
            fs::read_to_string(blocked).unwrap(),
            "operator-owned phase directory blocker"
        );
        assert!(!root.join("aiperf-v2.json").exists());
        assert!(!root.join(".aiperf_results_ready.json").exists());
        assert!(
            result
                .artifacts
                .find_file("**/*profile_export_aiperf.json")
                .is_none()
        );
    }
}

#[tokio::test]
async fn non_2xx_body_retention_is_scoped_to_the_selected_artifact_contract() {
    for exact in [true, false] {
        for selection in [None, Some("agentx-1.0.12")] {
            let h = wire_harness(true);
            let f = fixture(&h.mock.url, 2, true, true, true);
            let result = run(&h, &f, "error-body", selection, exact);
            assert!(
                result.success(),
                "selection={selection:?}, exact={exact}: {}",
                result.output()
            );
            assert_native_boundary(&result, 2, exact);
            let raw = result.artifacts.raw_records();
            let prof = profiling(&raw);
            assert_eq!(prof.len(), 4);
            let failed: Vec<_> = prof.iter().filter(|row| row["status"] == 500).collect();
            assert_eq!(failed.len(), 1, "{prof:#?}");
            let failed = failed[0];
            let body = r#"{"error":{"message":"synthetic selected failure","type":"server_error","code":"fixture"}}"#;
            assert_eq!(failed["error"]["code"], 500);
            assert_eq!(failed["error"]["type"], "Internal Server Error");
            assert_eq!(failed["error"]["message"], body);
            let responses = failed["responses"].as_array().unwrap();
            if selection.is_some() {
                // The pinned oracle returns before
                // populating responses; omission belongs only to projection.
                assert!(responses.is_empty(), "{failed:#?}");
            } else {
                assert_eq!(responses.len(), 1, "{failed:#?}");
                assert_eq!(responses[0]["text"], body);
                assert_eq!(responses[0]["content_type"], "application/json");
            }
            let successful: Vec<_> = prof.iter().filter(|row| row["status"] == 200).collect();
            assert_eq!(successful.len(), 3);
            for row in successful {
                assert!(!row["responses"].as_array().unwrap().is_empty(), "{row:#?}");
            }
        }
    }
}

#[tokio::test]
async fn selected_partial_provider_failure_keeps_truthful_outcome_and_error_facts() {
    let h = wire_harness(true);
    let f = fixture(&h.mock.url, 1, true, true, true);
    let result = run(&h, &f, "one-failure", Some("agentx-1.0.12"), true);
    // The authored threshold tolerates this mixed-success population; request
    // errors remain authoritative artifacts rather than forcing a failed run.
    assert!(result.success(), "{}", result.output());
    let raw = result.artifacts.raw_records();
    let prof = profiling(&raw);
    assert_eq!(prof.len(), 4);
    assert_eq!(prof.iter().filter(|row| row["status"] == 500).count(), 1);
    assert_eq!(prof.iter().filter(|row| row["status"] == 200).count(), 3);
    let summary = result.artifacts.json();
    assert_eq!(summary["schema_version"], "1.4");
    assert_eq!(summary["was_cancelled"], false);
    assert!(summary["metadata"]["aiperf_native"]["is_complete"].is_boolean());
    assert!(!summary["error_summary"].as_array().unwrap().is_empty());
    assert_eq!(summary["request_count"]["avg"], 3.0);
    assert_eq!(summary["error_request_count"]["avg"], 1.0);
    assert_eq!(summary["completed_request_count"]["avg"], 4.0);
    assert_eq!(summary["request_error_rate"]["avg"], 25.0);
    // `request_throughput` is the oracle's valid-request rate
    // (`valid_request_count / observation duration`), so the errored record
    // must not add to it: the numerator is 3, not the 4 completed requests.
    // The published rate counts only valid requests, not dispatched ones.
    //
    // Rates exported with a phase context divide by the observation window,
    // not by the content-bounded `benchmark_duration`, so recover that shared
    // denominator from a sibling rate whose numerator is shipped: the output
    // token throughput and total output sequence length use the same window.
    let total_osl = summary["total_osl"]["avg"]
        .as_f64()
        .expect("total_osl present");
    let output_throughput = summary["output_token_throughput"]["avg"]
        .as_f64()
        .expect("output_token_throughput present");
    assert!(total_osl > 0.0 && output_throughput > 0.0);
    let observation_sec = total_osl / output_throughput;
    let throughput = summary["request_throughput"]["avg"]
        .as_f64()
        .expect("request_throughput present");
    let valid_rate = 3.0 / observation_sec;
    assert!(
        (throughput - valid_rate).abs() / valid_rate < 1e-9,
        "request_throughput {throughput} != valid requests 3 / window {observation_sec} = {valid_rate}"
    );
    let completed_rate = 4.0 / observation_sec;
    assert!(
        (throughput - completed_rate).abs() / completed_rate > 1e-3,
        "request_throughput {throughput} must not count the errored completion ({completed_rate})"
    );
    // Inspect the actual selected CLI artifact, not the projection helper.
    // Undefined adjusted std is absent; genuine infinite band values stay null.
    let adjusted = summary["adj_request_latency"].as_object().unwrap();
    assert!(adjusted.get("std").is_none());
    for key in ["avg", "max", "p99"] {
        assert_eq!(adjusted.get(key), Some(&Value::Null), "{key}: {adjusted:?}");
    }
    assert_eq!(adjusted["count"].as_u64(), Some(4));
    assert!(
        summary["request_latency"]["std"]
            .as_f64()
            .is_some_and(f64::is_finite)
    );
    let outputs = read_outputs(&result);
    assert_eq!(outputs["data"].as_array().unwrap().len(), 4);
    let failed_raw = prof.iter().find(|row| row["status"] == 500).unwrap();
    assert_eq!(failed_raw["responses"], serde_json::json!([]));
    let failed_id = failed_raw["metadata"]["x_request_id"].as_str().unwrap();
    let failed = outputs["data"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["x_request_id"] == failed_id)
        .unwrap();
    assert!(failed["response_text"].is_null());
    assert!(
        failed["metrics"].get("input_sequence_length").is_none(),
        "absent server count must not be fabricated"
    );
    // This is partial provider-failure proof, not cancellation, incomplete-run
    // coverage, transport parity, or a broad outcome acceptance claim.
}

/// Run the same profile with endpoint readiness ENABLED (non-zero
/// `--wait-for-model-timeout`) so the overlapped readiness probe actually runs
/// on its own thread while the dataset loads.
fn run_with_readiness(
    h: &AIPerfHarness,
    fixture: &Fixture,
    label: &str,
    timeout: &str,
) -> RunResult {
    let root = h.artifact_path().join(label);
    let args = vec![
        "profile".to_owned(),
        "--config".to_owned(),
        fixture.config.display().to_string(),
        "--artifact-dir".to_owned(),
        root.display().to_string(),
        "--tokenizer".to_owned(),
        local_tokenizer().display().to_string(),
        "--dispatch".to_owned(),
        "centralized".to_owned(),
        "--wait-for-model-timeout".to_owned(),
        timeout.to_owned(),
        "--no-gpu-telemetry".to_owned(),
        "--no-server-metrics".to_owned(),
        "--ui".to_owned(),
        "none".to_owned(),
        "--log-level".to_owned(),
        "debug".to_owned(),
    ];
    crate::common::spawn_child_with_binary(
        Path::new(&exec_binary()),
        args,
        &[
            ("AIPERF_RUNTIME_EXACT_FOLD", "1"),
            ("NO_PROXY", "127.0.0.1,localhost"),
            ("no_proxy", "127.0.0.1,localhost"),
        ],
        &["AIPERF_DRY_RUN", "AIPERF_METRICS_SKETCH"],
        120,
        &root,
        None,
    )
    .finish()
}

/// A mock that counts readiness hits, so a test can prove the probe actually
/// executed instead of passing vacuously on a disabled probe.
fn readiness_harness(hits: Arc<AtomicUsize>, profile_hits: Arc<AtomicUsize>) -> AIPerfHarness {
    // `fixture(...)` authors `stream: true`, so the mock must serve the
    // streaming shape the profile actually requests.
    wire_harness_with_streaming(false, true, Some(hits), Some(profile_hits))
}

/// Enabling the overlapped readiness probe must not change the
/// selected deterministic facts of the run's artifact.
///
/// This compares a NARROW selected set, not the whole artifact: record count,
/// and per record `metadata.session_num` and `metadata.turn_index` (presence
/// required, so an absent field cannot pass as `None == None`),
/// `metadata.x_request_id` (presence required on both runs but never compared:
/// it is a fresh per-request identifier), `metadata.conversation_id` (optional
/// in the projection, so its absence is compared as a value), `response_text`
/// from the `outputs.json` rows (the profile export projection does not carry
/// it), and the deterministic token metrics
/// `input_sequence_length`, `output_token_count`, `output_sequence_length`
/// (presence required), plus
/// `input_config` minus two explicit fields (`endpoint.wait_for_model_timeout`,
/// the knob under test, and `artifacts.dir`, the per-run output directory).
/// It is not byte-identical artifact parity, and latency/throughput metrics and
/// the per-request wall-clock instants are not compared because they cannot
/// match across two separate process runs.
///
/// Record ORDER is not part of the claim once concurrency exceeds one: the two
/// arms interleave their sessions differently, so index-paired rows compare
/// unrelated records. The comparison is over the sorted multiset of per-record
/// facts and of retained reply texts; do not reintroduce an order-dependent
/// assertion here.
///
/// The readiness counter proves the overlapped run actually probed, so the
/// comparison cannot pass vacuously on a disabled probe.
#[tokio::test]
async fn readiness_overlap_preserves_deterministic_artifact_facts() {
    let readiness_hits = Arc::new(AtomicUsize::new(0));
    let profile_hits = Arc::new(AtomicUsize::new(0));
    let h = readiness_harness(readiness_hits.clone(), profile_hits.clone());
    let f = fixture(&h.mock.url, 1, true, true, true);

    let baseline = run_with_cli_args(&h, &f, "overlap-off", None, true, &[]);
    assert!(baseline.success(), "{}", baseline.output());
    assert_eq!(
        readiness_hits.load(Ordering::SeqCst),
        0,
        "the readiness-disabled baseline must not probe"
    );
    let baseline_profile_requests = profile_hits.load(Ordering::SeqCst);
    assert!(
        baseline_profile_requests > 0,
        "the baseline must issue profile requests"
    );

    let overlapped = run_with_readiness(&h, &f, "overlap-on", "5.0");
    assert!(overlapped.success(), "{}", overlapped.output());
    assert!(
        readiness_hits.load(Ordering::SeqCst) > 0,
        "the overlapped run must actually execute the readiness probe"
    );
    // The execution-origin timing diagnostic is intentionally NOT asserted
    // here: a wall-clock bound is load-sensitive and would flake under CI
    // contention. It survives as the `#[ignore]`d manual diagnostic
    // `readiness_overlap_configuration_window_is_a_manual_diagnostic`.
    // Seeded output: both runs must issue the same number of profile requests.
    assert_eq!(
        profile_hits.load(Ordering::SeqCst) - baseline_profile_requests,
        baseline_profile_requests,
        "both runs must issue the same seeded profile request count"
    );

    let a = baseline.artifacts.jsonl();
    let b = overlapped.artifacts.jsonl();
    assert_eq!(
        a.len(),
        b.len(),
        "an overlapped run must emit the same number of records"
    );
    // Artifact record ORDER is not part of the determinism claim when the
    // concurrency exceeds one: the two arms interleave their sessions
    // differently, so zipping rows by index pairs unrelated records. Compare the
    // sorted multiset of deterministic per-record facts instead. The per-record
    // presence guards inside the projection are a structural contract that holds
    // regardless of order.
    let mut baseline_facts: Vec<_> = a.iter().map(deterministic_record_facts).collect();
    let mut overlapped_facts: Vec<_> = b.iter().map(deterministic_record_facts).collect();
    baseline_facts.sort();
    overlapped_facts.sort();
    assert_eq!(
        baseline_facts, overlapped_facts,
        "the overlapped run must preserve the same deterministic record facts, \
         irrespective of record order"
    );

    // `response_text` is not part of the `profile_export.jsonl` projection: it
    // is a field of the `outputs.json` row type (`OutputRow`). Compare it from
    // the artifact that actually carries it, with presence required so an
    // absent value cannot pass as `None == None`.
    let baseline_outputs = read_outputs(&baseline);
    let overlapped_outputs = read_outputs(&overlapped);
    let baseline_rows = baseline_outputs["data"]
        .as_array()
        .expect("outputs.json must carry data rows");
    let overlapped_rows = overlapped_outputs["data"]
        .as_array()
        .expect("outputs.json must carry data rows");
    assert_eq!(
        baseline_rows.len(),
        overlapped_rows.len(),
        "an overlapped run must emit the same number of output rows"
    );
    // Row order is not part of the claim for the same reason as the record
    // projection: compare the sorted multiset of retained reply texts.
    let mut baseline_texts: Vec<&str> = baseline_rows.iter().map(output_text).collect();
    let mut overlapped_texts: Vec<&str> = overlapped_rows.iter().map(output_text).collect();
    baseline_texts.sort_unstable();
    overlapped_texts.sort_unstable();
    assert_eq!(
        baseline_texts, overlapped_texts,
        "the overlapped run must retain the same reply texts, irrespective of row order"
    );

    // Compare the authored configuration with two stated exclusions:
    // `endpoint.wait_for_model_timeout` is the knob under test (0 disables
    // readiness, 5.0 enables it) and `artifacts.dir` is the per-run output
    // directory. Every other authored fact, including the seed, must match.
    let mut a_config = baseline.artifacts.json()["input_config"].clone();
    let mut b_config = overlapped.artifacts.json()["input_config"].clone();
    for config in [&mut a_config, &mut b_config] {
        if let Some(endpoint) = config
            .get_mut("endpoint")
            .and_then(|value| value.as_object_mut())
        {
            endpoint.remove("wait_for_model_timeout");
        }
        if let Some(artifacts) = config
            .get_mut("artifacts")
            .and_then(|value| value.as_object_mut())
        {
            artifacts.remove("dir");
        }
    }
    assert_eq!(
        a_config, b_config,
        "the overlapped run must preserve the authored configuration facts"
    );
}

/// MANUAL DIAGNOSTIC, not acceptance. Deliberately `#[ignore]`d: the emitted
/// `NativeResourcesConfigured.seconds` bound is a wall-clock size check, so an
/// ordinary host or CI load spike can exceed it for reasons unrelated to the
/// code under test. The deterministic ordering proof lives in the runtime unit
/// driver `production_execution_consumes_the_anchor_created_after_the_overlapped_probe_is_joined`
/// (in the `aiperf_engine` runtime execute entrypoint tests).
///
/// Run with:
/// `cargo test -p aiperf --test e2e readiness_overlap_configuration_window -- --ignored --nocapture`
///
/// The mock holds the readiness response for a controlled 2s. If the execution
/// anchor were captured before preparation returned, the emitted configuration
/// window would have to include that 2s probe.
#[tokio::test]
#[ignore = "wall-clock diagnostic; load-sensitive by design"]
async fn readiness_overlap_configuration_window_is_a_manual_diagnostic() {
    let readiness_hits = Arc::new(AtomicUsize::new(0));
    let profile_hits = Arc::new(AtomicUsize::new(0));
    let h = readiness_harness(readiness_hits.clone(), profile_hits);
    let f = fixture(&h.mock.url, 1, true, true, true);

    let overlapped = run_with_readiness(&h, &f, "overlap-diagnostic", "5.0");
    assert!(overlapped.success(), "{}", overlapped.output());
    assert!(
        readiness_hits.load(Ordering::SeqCst) > 0,
        "the diagnostic run must actually execute the readiness probe"
    );

    let configured_seconds = overlapped
        .output()
        .lines()
        .find_map(|line| {
            line.split("Native resources configured in ")
                .nth(1)
                .and_then(|rest| rest.split_whitespace().next())
                .and_then(|value| value.parse::<f64>().ok())
        })
        .expect("the run must emit the native resources configured window");
    assert!(
        configured_seconds < 2.0,
        "the execution configuration window ({configured_seconds}s) must not include the 2s probe delay"
    );
}
