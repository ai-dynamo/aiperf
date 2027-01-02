// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! External CPU benchmark proof for the native Rust vLLM gRPC frontend.
//!
//! The ignored test deliberately depends on a launcher-owned native `vllm-rs`
//! process and its paired `vllm-mock-engine`; the companion runner supplies
//! their provenance and retains their logs.  It never substitutes an in-repo
//! mock service or a reflection probe for that deployed frontend boundary.

use crate::common::{ArtifactReader, exec_binary};
use aiperf_core::rng::namespace::TIMING_REQUEST_CANCELLATION;
use aiperf_core::rng::{RngRoot, RustRandomGenerator};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::process::Command;

const GENERATED_TOKENS: u32 = 8;
const CANCELLED_OUTPUT_TOKENS: u32 = 100_000;

#[derive(Clone, Copy)]
enum ProfileExpectation {
    Success,
    AllRequestsCancelled,
}

#[test]
fn frontend_arguments_require_the_launcher_subcommand_and_named_model() {
    let args = vec![
        "vllm-rs".to_owned(),
        "serve".to_owned(),
        "/proof/tokenizer".to_owned(),
        "--served-model-name".to_owned(),
        "Qwen/Qwen3-0.6B".to_owned(),
        "--grpc-port".to_owned(),
        "50051".to_owned(),
    ];
    verify_frontend_arguments(&args, "50051");
}

#[test]
#[should_panic(expected = "must name the deterministic CPU mock model")]
fn frontend_arguments_reject_an_adjacent_subcommand_model_assumption() {
    let args = vec![
        "vllm-rs".to_owned(),
        "serve".to_owned(),
        "Qwen/Qwen3-0.6B".to_owned(),
        "--grpc-port".to_owned(),
        "50051".to_owned(),
    ];
    verify_frontend_arguments(&args, "50051");
}

#[test]
#[should_panic(expected = "serve subcommand")]
fn frontend_arguments_require_serve_as_the_positional_subcommand() {
    let args = vec![
        "vllm-rs".to_owned(),
        "--log-level".to_owned(),
        "serve".to_owned(),
        "--served-model-name".to_owned(),
        "Qwen/Qwen3-0.6B".to_owned(),
        "--grpc-port".to_owned(),
        "50051".to_owned(),
    ];
    verify_frontend_arguments(&args, "50051");
}

#[test]
#[cfg(target_os = "linux")]
fn listener_inode_uses_the_actual_proc_tcp_inode_field() {
    let table = "  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode\n   0: 00000000:C383 00000000:0000 0A 00000000:00000000 00:00000000 00000000 1000 0 424242 1 0000000000000000 100 0 0 10 0\n";
    assert_eq!(tcp_listener_inodes(table, 50051), vec!["424242"]);
}

#[test]
fn materialized_source_tree_rejects_an_unpinned_file() {
    let root = tempfile::tempdir().expect("create secure test source root");
    let expected = root.path().join("expected");
    let actual = root.path().join("actual");
    std::fs::create_dir_all(&expected).expect("create expected source");
    std::fs::create_dir_all(&actual).expect("create actual source");
    std::fs::write(expected.join("Cargo.toml"), "[workspace]\n").expect("write expected source");
    std::fs::write(actual.join("Cargo.toml"), "[workspace]\nmodified = true\n")
        .expect("write actual source");
    assert!(!materialized_source_tree_matches(&expected, &actual));
}

#[test]
fn native_raw_artifacts_expose_captured_text_and_tokens() {
    let dir = tempfile::tempdir().expect("create raw artifact directory");
    let artifact = dir.path().join("profile_export_raw.jsonl");
    std::fs::write(
        &artifact,
        r#"{"status":200,"metadata":{"turn_index":0},"payload":{"prompt":{"text":"first turn"}},"responses":[{"text":"{\"prompt_info\":{\"num_prompt_tokens\":2}}"},{"text":"{\"outputs\":{\"text\":\"captured assistant\",\"token_ids\":[1007]}}"}]}
"#,
    )
    .expect("write raw artifact");
    let records = native_raw_records(
        &ArtifactReader {
            dir: dir.path().to_owned(),
        },
        "typed raw artifact",
    );
    assert_eq!(records.len(), 1);
    assert_text_prompt(&records[0], "first turn", "typed raw artifact");
    let assistant = captured_assistant(&records[0], "typed raw artifact");
    assert_eq!(assistant.text, "captured assistant");
    assert_eq!(assistant.token_ids, vec![1007]);
}

#[test]
#[should_panic(expected = "dispatched a continuation after cancelled turn")]
fn raw_dispatch_metadata_rejects_a_continuation_after_the_cancelled_turn() {
    let records = serde_json::from_value::<Vec<NativeRawRecord>>(json!([
        {
            "metadata": {
                "turn_index": 0,
                "global_dispatch_index": 0
            },
            "payload": {"prompt": {"text": "first"}}
        },
        {
            "metadata": {
                "turn_index": 1,
                "global_dispatch_index": 1
            },
            "payload": {"prompt": {"text": "second"}}
        },
        {
            "metadata": {
                "turn_index": 2,
                "global_dispatch_index": 2,
                "was_cancelled": true
            },
            "payload": {"prompt": {"text": "cancelled"}}
        },
        {
            "metadata": {
                "turn_index": 3,
                "global_dispatch_index": 3
            },
            "payload": {"prompt": {"text": "continuation"}}
        }
    ]))
    .expect("synthetic raw dispatch records decode");

    assert_causal_dispatch_order(&records, "synthetic raw dispatch records");
}

#[test]
fn seeded_cancellation_selects_only_the_third_of_four_requests() {
    let (seed, rate) = cancellation_for_third_of_four_requests();
    let mut generator: RustRandomGenerator =
        RngRoot::new(Some(seed)).derive_generator(TIMING_REQUEST_CANCELLATION);
    let selected = std::array::from_fn(|_| generator.random() < rate / 100.0);
    assert_eq!(selected, [false, false, true, false]);
}

#[test]
fn abort_profile_config_delays_cancellation_until_after_submission() {
    let server = NativeVllmServer {
        source: PathBuf::from("/unused/source"),
        url: "grpc://127.0.0.1:50051".into(),
        model: "Qwen/Qwen3-0.6B".into(),
        mock_log: PathBuf::from("/unused/mock.log"),
    };
    let config = serde_yaml::from_str::<Value>(&profile_config(
        &server,
        json!({"raw_token_ids": [31, 37, 41], "output_length": CANCELLED_OUTPUT_TOKENS}),
        true,
    ))
    .expect("abort profile config must be valid YAML");
    let cancellation = &config["benchmark"]["phases"][0]["cancellation"];
    assert_eq!(cancellation["rate"], 100.0);
    assert!(
        cancellation["delay"]
            .as_f64()
            .is_some_and(|delay| delay > 0.0),
        "abort cancellation must wait for request submission: {cancellation:#}"
    );
}

#[test]
fn multi_turn_profile_config_nests_benchmark_contract() {
    let server = NativeVllmServer {
        source: PathBuf::from("/unused/source"),
        url: "grpc://127.0.0.1:50051".into(),
        model: "Qwen/Qwen3-0.6B".into(),
        mock_log: PathBuf::from("/unused/mock.log"),
    };
    let config = multi_turn_profile_config(
        &server,
        Path::new("/tmp/native-vllm-multi-turn.jsonl"),
        2,
        20260920,
        Some(12.5),
    );
    let parsed = serde_yaml::from_str::<NativeMultiTurnProfileShape>(&config)
        .expect("multi-turn profile config must be valid YAML with a benchmark mapping");
    assert_eq!(parsed.benchmark.models, vec![server.model]);
    assert_eq!(parsed.benchmark.endpoint.urls, vec![server.url]);
    assert_eq!(
        parsed.benchmark.endpoint.endpoint_type,
        "vllm_grpc_generate"
    );
    assert_eq!(parsed.benchmark.dataset.dataset_type, "file");
    assert_eq!(parsed.benchmark.dataset.format, "multi_turn");
    assert_eq!(parsed.benchmark.phases[0].requests, 2);
}

#[test]
fn failed_partial_profile_config_targets_a_four_request_phase_budget() {
    let server = NativeVllmServer {
        source: PathBuf::from("/unused/source"),
        url: "grpc://127.0.0.1:50051".into(),
        model: "Qwen/Qwen3-0.6B".into(),
        mock_log: PathBuf::from("/unused/mock.log"),
    };
    let config = multi_turn_profile_config(
        &server,
        Path::new("/tmp/native-vllm-failed-partial.jsonl"),
        4,
        20260920,
        Some(12.5),
    );
    let parsed = serde_yaml::from_str::<NativeMultiTurnProfileShape>(&config)
        .expect("failed-partial profile config must be valid YAML");
    assert_eq!(parsed.benchmark.phases[0].requests, 4);
}

struct NativeVllmServer {
    source: PathBuf,
    url: String,
    model: String,
    mock_log: PathBuf,
}

#[derive(Deserialize)]
struct NativeMultiTurnProfileShape {
    benchmark: NativeMultiTurnBenchmarkShape,
}

#[derive(Deserialize)]
struct NativeMultiTurnBenchmarkShape {
    models: Vec<String>,
    endpoint: NativeMultiTurnEndpointShape,
    dataset: NativeMultiTurnDatasetShape,
    phases: Vec<NativeMultiTurnPhaseShape>,
}

#[derive(Deserialize)]
struct NativeMultiTurnPhaseShape {
    requests: u32,
}

#[derive(Deserialize)]
struct NativeMultiTurnEndpointShape {
    urls: Vec<String>,
    #[serde(rename = "type")]
    endpoint_type: String,
}

#[derive(Deserialize)]
struct NativeMultiTurnDatasetShape {
    #[serde(rename = "type")]
    dataset_type: String,
    format: String,
}

impl NativeVllmServer {
    fn from_runner() -> Self {
        let source = canonical(required_env("AIPERF_VLLM_RUST_GRPC_CPU_SOURCE"));
        let url = required_env("AIPERF_VLLM_RUST_GRPC_CPU_URL");
        let model = required_env("AIPERF_VLLM_RUST_GRPC_CPU_MODEL");
        let frontend_pid = required_env("AIPERF_VLLM_RUST_GRPC_CPU_FRONTEND_PID")
            .parse()
            .expect("AIPERF_VLLM_RUST_GRPC_CPU_FRONTEND_PID must be an unsigned integer");
        let mock_pid = required_env("AIPERF_VLLM_RUST_GRPC_CPU_MOCK_PID")
            .parse()
            .expect("AIPERF_VLLM_RUST_GRPC_CPU_MOCK_PID must be an unsigned integer");
        let mock_log = canonical(required_env("AIPERF_VLLM_RUST_GRPC_CPU_MOCK_LOG"));
        let inputs_lock = canonical(required_env("AIPERF_VLLM_RUST_GRPC_CPU_INPUTS_LOCK"));
        let expected_source = canonical(required_env("AIPERF_VLLM_RUST_GRPC_CPU_EXPECTED_SOURCE"));
        let frontend_binary = canonical(required_env("AIPERF_VLLM_RUST_GRPC_CPU_FRONTEND_BINARY"));
        let mock_binary = canonical(required_env("AIPERF_VLLM_RUST_GRPC_CPU_MOCK_BINARY"));

        verify_pinned_source(&source, &inputs_lock, &expected_source);
        verify_native_schema(&source);
        verify_native_process(frontend_pid, &frontend_binary, &url, true);
        verify_native_process(mock_pid, &mock_binary, &url, false);

        Self {
            source,
            url,
            model,
            mock_log,
        }
    }
}

fn required_env(name: &str) -> String {
    std::env::var(name)
        .unwrap_or_else(|_| panic!("{name} is required; use tools/run-vllm-rust-grpc-cpu.sh"))
}

fn canonical(path: impl AsRef<Path>) -> PathBuf {
    std::fs::canonicalize(path.as_ref())
        .unwrap_or_else(|error| panic!("canonicalize {}: {error}", path.as_ref().display()))
}

fn verify_native_schema(source: &Path) {
    let inference = std::fs::read_to_string(source.join("proto/inference.proto"))
        .expect("read pinned native inference proto");
    let control = std::fs::read_to_string(source.join("proto/control.proto"))
        .expect("read pinned native control proto");
    for method in ["service Inference", "rpc GenerateStream"] {
        assert!(
            inference.contains(method),
            "native inference schema is missing {method:?}"
        );
    }
    for method in [
        "service Control",
        "rpc GetModelInfo",
        "rpc GetServerInfo",
        "rpc Abort",
    ] {
        assert!(
            control.contains(method),
            "native control schema is missing {method:?}"
        );
    }
    assert!(
        !inference.contains("VllmEngine") && !control.contains("VllmEngine"),
        "external CPU benchmark proof must not target the VllmEngine service"
    );
}

#[cfg(target_os = "linux")]
fn tcp_listener_inodes(table: &str, port: u16) -> Vec<String> {
    table
        .lines()
        .skip(1)
        .filter_map(|line| {
            let fields = line.split_whitespace().collect::<Vec<_>>();
            let (_, port_hex) = fields.get(1)?.rsplit_once(':')?;
            (fields.get(3) == Some(&"0A") && u16::from_str_radix(port_hex, 16).ok() == Some(port))
                .then(|| fields.get(9).map(|inode| (*inode).to_owned()))
                .flatten()
        })
        .collect()
}

fn verify_frontend_arguments(args: &[String], port: &str) {
    assert!(
        args.get(1).is_some_and(|arg| arg == "serve"),
        "native frontend command is missing serve subcommand at argv[1]: {args:?}"
    );
    assert!(
        args.windows(2)
            .any(|pair| pair == ["--served-model-name", "Qwen/Qwen3-0.6B"]),
        "native frontend must name the deterministic CPU mock model: {args:?}"
    );
    assert!(
        args.windows(2).any(|pair| pair == ["--grpc-port", port]),
        "native frontend is not configured for the declared gRPC port: {args:?}"
    );
}

fn sha256_file(path: &Path) -> String {
    let output = Command::new("sha256sum")
        .arg(path)
        .output()
        .unwrap_or_else(|error| panic!("hash {}: {error}", path.display()));
    assert!(
        output.status.success(),
        "hash {} failed: {}",
        path.display(),
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8_lossy(&output.stdout)
        .split_whitespace()
        .next()
        .expect("sha256sum emits a digest")
        .to_owned()
}

fn materialized_source_tree_matches(expected: &Path, actual: &Path) -> bool {
    Command::new("diff")
        .args(["-qr", "--exclude=.git"])
        .arg(expected)
        .arg(actual)
        .status()
        .is_ok_and(|status| status.success())
}

fn verify_pinned_source(source: &Path, inputs_lock: &Path, expected_source: &Path) {
    const PINNED_REVISION: &str = "e30bf70c5dfb90fd9b31a8f4692b49df9b223704";
    const PINNED_ARCHIVE_SHA256: &str =
        "6bf08ff596b4999692bd9fbb0843d2c19dfc8c0c409f18ebacb4898e780ce066";
    const PINNED_CARGO_LOCK_SHA256: &str =
        "3c8dc729b91e69b2eec65f12205d4dea7966402d27de1922b4d58fb8605b256e";
    const PINNED_MOCK_PATCH_SHA256: &str =
        "7b27d6b60acc8aac700dca7befb33515b70b110ef5c125f0c40313dbdee531fd";
    let lock: Value = serde_json::from_slice(
        &std::fs::read(inputs_lock)
            .unwrap_or_else(|error| panic!("read {}: {error}", inputs_lock.display())),
    )
    .expect("decode external CPU benchmark inputs lock");
    assert_eq!(lock["sources"]["vllm"]["repository"], "vllm-project/vllm");
    assert_eq!(lock["sources"]["vllm"]["revision"], PINNED_REVISION);
    assert_eq!(
        lock["sources"]["vllm"]["archive_sha256"],
        PINNED_ARCHIVE_SHA256
    );
    assert_eq!(
        lock["patches_and_locks"]["locks/vllm-Cargo.lock"],
        PINNED_CARGO_LOCK_SHA256
    );
    assert_eq!(
        lock["patches_and_locks"]["patches/vllm-mock.patch"],
        PINNED_MOCK_PATCH_SHA256
    );
    assert!(
        materialized_source_tree_matches(expected_source, source),
        "native Rust vLLM source differs from the runner materialized from the pinned archive, patch, and lock"
    );
    let root = inputs_lock.parent().expect("inputs lock has a parent");
    assert_eq!(
        sha256_file(&source.join("Cargo.lock")),
        PINNED_CARGO_LOCK_SHA256,
        "native source Cargo.lock does not match the pinned external CPU benchmark lock"
    );
    assert_eq!(
        sha256_file(&root.join("locks/vllm-Cargo.lock")),
        PINNED_CARGO_LOCK_SHA256,
        "external CPU benchmark vLLM lock hash drifted"
    );
    assert_eq!(
        sha256_file(&root.join("patches/vllm-mock.patch")),
        PINNED_MOCK_PATCH_SHA256,
        "external CPU benchmark mock patch hash drifted"
    );
}

#[cfg(target_os = "linux")]
fn pid_owns_tcp_listener(pid: u32, port: u16) -> bool {
    let mut inodes = Vec::new();
    for table in ["/proc/net/tcp", "/proc/net/tcp6"] {
        let Ok(contents) = std::fs::read_to_string(table) else {
            continue;
        };
        inodes.extend(tcp_listener_inodes(&contents, port));
    }
    std::fs::read_dir(format!("/proc/{pid}/fd"))
        .ok()
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|entry| std::fs::read_link(entry.path()).ok())
        .any(|target| {
            let target = target.to_string_lossy();
            inodes
                .iter()
                .any(|inode| target == format!("socket:[{inode}]"))
        })
}

#[cfg(target_os = "linux")]
fn verify_native_process(pid: u32, executable: &Path, url: &str, frontend: bool) {
    let proc_dir = PathBuf::from(format!("/proc/{pid}"));
    assert!(proc_dir.is_dir(), "native PID {pid} is not alive");
    assert_eq!(
        canonical(proc_dir.join("exe")),
        executable,
        "PID {pid} is not executing the proof-built binary {}",
        executable.display()
    );
    let cmdline = std::fs::read(proc_dir.join("cmdline"))
        .unwrap_or_else(|error| panic!("read command for PID {pid}: {error}"));
    let args = cmdline
        .split(|byte| *byte == 0)
        .filter(|arg| !arg.is_empty())
        .map(|arg| String::from_utf8_lossy(arg).into_owned())
        .collect::<Vec<_>>();
    if frontend {
        let port = url
            .strip_prefix("grpc://127.0.0.1:")
            .unwrap_or_else(|| panic!("runner must provide a loopback gRPC URL, got {url:?}"));
        verify_frontend_arguments(&args, port);
        let port = port.parse::<u16>().expect("gRPC port is a u16");
        assert!(
            pid_owns_tcp_listener(pid, port),
            "native frontend PID {pid} does not own the declared gRPC listener {port}"
        );
    }
}

#[cfg(not(target_os = "linux"))]
fn verify_native_process(_: u32, _: &Path, _: &str, _: bool) {
    panic!("external CPU benchmark native process provenance verification requires Linux /proc")
}

#[derive(Debug, Deserialize)]
struct NativeRawRecord {
    #[serde(default)]
    status: Option<u16>,
    metadata: NativeRawMetadata,
    payload: NativeRawPayload,
    #[serde(default)]
    responses: Vec<NativeRawResponse>,
}

#[derive(Debug, Deserialize)]
struct NativeRawMetadata {
    #[serde(default)]
    session_num: Option<u64>,
    #[serde(default)]
    x_request_id: Option<String>,
    #[serde(default)]
    x_correlation_id: Option<String>,
    #[serde(default)]
    conversation_id: Option<String>,
    #[serde(default)]
    global_dispatch_index: Option<usize>,
    turn_index: usize,
    #[serde(default)]
    was_cancelled: bool,
}

#[derive(Debug, Deserialize)]
struct NativeRawPayload {
    prompt: NativeRawPrompt,
}

#[derive(Debug, Deserialize)]
struct NativeRawPrompt {
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    token_ids: Option<Vec<u32>>,
}

#[derive(Debug, Deserialize)]
struct NativeRawResponse {
    text: String,
}

#[derive(Debug, Deserialize)]
struct NativeResponseFrame {
    #[serde(default)]
    outputs: Option<NativeSequenceOutput>,
}

#[derive(Debug, Deserialize)]
struct NativeSequenceOutput {
    #[serde(default)]
    text: String,
    #[serde(default)]
    token_ids: Vec<u32>,
}

#[derive(Debug)]
struct CapturedAssistant {
    text: String,
    token_ids: Vec<u32>,
}

#[derive(Serialize)]
struct NativeMultiTurnConversation {
    session_id: String,
    turns: Vec<NativeMultiTurnTurn>,
}

#[derive(Serialize)]
struct NativeMultiTurnTurn {
    #[serde(skip_serializing_if = "Option::is_none")]
    text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    raw_token_ids: Option<Vec<u32>>,
    output_length: u32,
}

fn text_turn(text: &str, output_length: u32) -> NativeMultiTurnTurn {
    NativeMultiTurnTurn {
        text: Some(text.to_owned()),
        raw_token_ids: None,
        output_length,
    }
}

fn token_turn(token_ids: &[u32], output_length: u32) -> NativeMultiTurnTurn {
    NativeMultiTurnTurn {
        text: None,
        raw_token_ids: Some(token_ids.to_vec()),
        output_length,
    }
}

fn native_raw_records(artifacts: &ArtifactReader, name: &str) -> Vec<NativeRawRecord> {
    let path = artifacts
        .find_file("**/*profile_export_raw.jsonl")
        .unwrap_or_else(|| panic!("{name}: missing profile_export_raw.jsonl"));
    let file = File::open(&path).unwrap_or_else(|error| panic!("open {}: {error}", path.display()));
    let mut records = serde_json::Deserializer::from_reader(file)
        .into_iter::<NativeRawRecord>()
        .enumerate()
        .map(|(index, record)| {
            record.unwrap_or_else(|error| {
                panic!(
                    "{name}: decode raw record {index} from {}: {error}",
                    path.display()
                )
            })
        })
        .collect::<Vec<_>>();
    records.sort_by_key(|record| record.metadata.turn_index);
    records
}

fn assert_causal_dispatch_order(records: &[NativeRawRecord], name: &str) {
    assert!(
        !records.is_empty(),
        "{name}: raw artifacts contain no dispatched turns"
    );
    for (expected_index, record) in records.iter().enumerate() {
        assert_eq!(
            record.metadata.turn_index, expected_index,
            "{name}: raw artifact turn indices are not contiguous from the first turn"
        );
        assert_eq!(
            record.metadata.global_dispatch_index,
            Some(expected_index),
            "{name}: global dispatch order does not match the causal turn order"
        );
    }
    let cancelled_index = records
        .iter()
        .position(|record| record.metadata.was_cancelled)
        .unwrap_or_else(|| panic!("{name}: no cancelled raw record"));
    assert!(
        cancelled_index + 1 == records.len(),
        "{name}: dispatched a continuation after cancelled turn {cancelled_index}",
    );
}

fn captured_assistant(record: &NativeRawRecord, name: &str) -> CapturedAssistant {
    let mut text = String::new();
    let mut token_ids = Vec::new();
    for response in &record.responses {
        let frame =
            serde_json::from_str::<NativeResponseFrame>(&response.text).unwrap_or_else(|error| {
                panic!(
                    "{name}: decode canonical native response {:?}: {error}",
                    response.text
                )
            });
        if let Some(output) = frame.outputs {
            text.push_str(&output.text);
            token_ids.extend(output.token_ids);
        }
    }
    assert!(
        !text.is_empty() || !token_ids.is_empty(),
        "{name}: stream did not expose an assistant response in raw artifacts"
    );
    CapturedAssistant { text, token_ids }
}

fn assert_completed(record: &NativeRawRecord, name: &str) {
    assert_eq!(record.status, Some(200), "{name}: request did not succeed");
    assert!(
        !record.metadata.was_cancelled,
        "{name}: successful request was marked cancelled"
    );
}

fn assert_text_prompt(record: &NativeRawRecord, expected: &str, name: &str) {
    assert_eq!(
        record.payload.prompt.text.as_deref(),
        Some(expected),
        "{name}: text prompt did not contain exactly the captured conversation"
    );
    assert!(
        record.payload.prompt.token_ids.is_none(),
        "{name}: text request was unexpectedly projected as tokens"
    );
}

fn assert_token_prompt(record: &NativeRawRecord, expected: &[u32], name: &str) {
    assert_eq!(
        record.payload.prompt.token_ids.as_deref(),
        Some(expected),
        "{name}: token prompt did not contain exactly the captured conversation"
    );
    assert!(
        record.payload.prompt.text.is_none(),
        "{name}: token request was unexpectedly projected as text"
    );
}

fn profile_config(server: &NativeVllmServer, record: Value, cancel: bool) -> String {
    let mut phase = json!({
        "name": "profiling",
        "type": "concurrency",
        "requests": 1,
        "concurrency": 1,
    });
    if cancel {
        phase["cancellation"] = json!({"rate": 100.0, "delay": 0.01});
    }
    serde_yaml::to_string(&json!({
        "schemaVersion": "2.0",
        "benchmark": {
            "models": [server.model],
            "endpoint": {
                "urls": [server.url],
                "type": "vllm_grpc_generate",
                "streaming": true,
                "waitForModelTimeout": 5.0,
                "waitForModelInterval": 0.1,
                "extra": {"sampling_params": {"temperature": 0.0, "seed": 0}},
            },
            "dataset": {
                "type": "file",
                "format": "single_turn",
                "sampling": "sequential",
                "records": [record],
            },
            "phases": [phase],
            "gpuTelemetry": {"enabled": false},
            "serverMetrics": {"enabled": false},
            "transport": {"type": "grpc"},
            "runtime": {"ui": "none"},
        },
    }))
    .expect("serialize native vLLM CPU profile config")
}

fn run_profile(
    server: &NativeVllmServer,
    name: &str,
    record: Value,
    cancel: bool,
    expectation: ProfileExpectation,
) -> ArtifactReader {
    let root = PathBuf::from(required_env("AIPERF_VLLM_RUST_GRPC_CPU_ARTIFACT_DIR"));
    let case = root.join(name);
    let config = case.join("profile.yaml");
    let artifacts = case.join("artifacts");
    std::fs::create_dir_all(&artifacts).expect("create native vLLM CPU artifact directory");
    std::fs::write(&config, profile_config(server, record, cancel))
        .expect("write native vLLM CPU profile config");
    let mock_log_before =
        matches!(expectation, ProfileExpectation::AllRequestsCancelled).then(|| {
            std::fs::read_to_string(&server.mock_log).unwrap_or_else(|error| {
                panic!(
                    "read {} before native vLLM CPU profile {name}: {error}",
                    server.mock_log.display()
                )
            })
        });
    let output = Command::new(exec_binary())
        .args([
            "profile",
            "--config",
            config.to_str().expect("config path is UTF-8"),
            "--artifact-dir",
            artifacts.to_str().expect("artifact path is UTF-8"),
            "--tokenizer",
            "builtin",
            "--export-level",
            "raw",
            "--ui",
            "none",
        ])
        .env("HF_HUB_OFFLINE", "1")
        .env("TRANSFORMERS_OFFLINE", "1")
        .output()
        .unwrap_or_else(|error| panic!("run native vLLM CPU profile {name}: {error}"));
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    match expectation {
        ProfileExpectation::Success => assert!(
            output.status.success(),
            "native vLLM CPU profile {name} failed ({}):\nstdout:\n{stdout}\nstderr:\n{stderr}",
            output.status,
        ),
        ProfileExpectation::AllRequestsCancelled => {
            assert!(
                !output.status.success(),
                "native vLLM CPU profile {name} unexpectedly succeeded:\nstdout:\n{stdout}\nstderr:\n{stderr}"
            );
            assert!(
                stderr.contains("all_requests_cancelled"),
                "native vLLM CPU profile {name} failed for an unexpected reason:\nstdout:\n{stdout}\nstderr:\n{stderr}"
            );
            let before = mock_log_before.expect("abort profile must capture mock log marker");
            let after = std::fs::read_to_string(&server.mock_log).unwrap_or_else(|error| {
                panic!(
                    "read {} after native vLLM CPU profile {name}: {error}",
                    server.mock_log.display()
                )
            });
            let appended = after.strip_prefix(&before).unwrap_or_else(|| {
                panic!(
                    "native vLLM mock log changed before abort profile {name}; cannot correlate Control.Abort to this request"
                )
            });
            assert!(
                appended.contains("mock request aborted"),
                "abort profile {name} did not append a Control.Abort observation:\n{appended}"
            );
        }
    }
    ArtifactReader { dir: artifacts }
}

fn multi_turn_profile_config(
    server: &NativeVllmServer,
    dataset: &Path,
    requests: u32,
    random_seed: u64,
    cancellation: Option<f64>,
) -> String {
    let model = serde_json::to_string(&server.model).expect("quote native model name");
    let url = serde_json::to_string(&server.url).expect("quote native gRPC URL");
    let path = serde_json::to_string(&dataset).expect("quote multi-turn dataset path");
    let cancellation = cancellation.map_or_else(String::new, |rate| {
        format!("      cancellation:\n        rate: {rate}\n        delay: 0.01\n")
    });
    format!(
        "schemaVersion: \"2.0\"\n\
         randomSeed: {random_seed}\n\
         benchmark:\n\
         \x20\x20models: [{model}]\n\
         \x20\x20endpoint:\n\
         \x20\x20\x20\x20urls: [{url}]\n\
         \x20\x20\x20\x20type: vllm_grpc_generate\n\
         \x20\x20\x20\x20streaming: true\n\
         \x20\x20\x20\x20waitForModelTimeout: 5.0\n\
         \x20\x20\x20\x20waitForModelInterval: 0.1\n\
         \x20\x20\x20\x20extra:\n\
         \x20\x20\x20\x20\x20\x20sampling_params:\n\
         \x20\x20\x20\x20\x20\x20\x20\x20temperature: 0.0\n\
         \x20\x20\x20\x20\x20\x20\x20\x20seed: 0\n\
         \x20\x20dataset:\n\
         \x20\x20\x20\x20type: file\n\
         \x20\x20\x20\x20format: multi_turn\n\
         \x20\x20\x20\x20sampling: sequential\n\
         \x20\x20\x20\x20path: {path}\n\
         \x20\x20phases:\n\
         \x20\x20\x20\x20- name: profiling\n\
         \x20\x20\x20\x20\x20\x20type: concurrency\n\
         \x20\x20\x20\x20\x20\x20requests: {requests}\n\
         \x20\x20\x20\x20\x20\x20concurrency: 1\n\
         {cancellation}\x20\x20gpuTelemetry:\n\
         \x20\x20\x20\x20enabled: false\n\
         \x20\x20serverMetrics:\n\
         \x20\x20\x20\x20enabled: false\n\
         \x20\x20transport:\n\
         \x20\x20\x20\x20type: grpc\n\
         \x20\x20runtime:\n\
         \x20\x20\x20\x20ui: none\n"
    )
}

fn run_multi_turn_profile(
    server: &NativeVllmServer,
    name: &str,
    turns: Vec<NativeMultiTurnTurn>,
    request_budget: Option<u32>,
    random_seed: u64,
    cancellation: Option<f64>,
) -> ArtifactReader {
    let root = PathBuf::from(required_env("AIPERF_VLLM_RUST_GRPC_CPU_ARTIFACT_DIR"));
    let case = root.join(name);
    let dataset = case.join("multi_turn.jsonl");
    let config = case.join("profile.yaml");
    let artifacts = case.join("artifacts");
    std::fs::create_dir_all(&artifacts).expect("create native vLLM multi-turn artifact directory");
    let conversation = NativeMultiTurnConversation {
        session_id: format!("native-vllm-{name}"),
        turns,
    };
    let dataset_line = serde_json::to_string(&conversation).expect("serialize multi-turn dataset");
    std::fs::write(&dataset, format!("{dataset_line}\n")).expect("write multi-turn dataset");
    std::fs::write(
        &config,
        multi_turn_profile_config(
            server,
            &dataset,
            request_budget.unwrap_or_else(|| {
                u32::try_from(conversation.turns.len()).expect("turn count fits u32")
            }),
            random_seed,
            cancellation,
        ),
    )
    .expect("write native vLLM multi-turn profile config");
    let output = Command::new(exec_binary())
        .args([
            "profile",
            "--config",
            config.to_str().expect("config path is UTF-8"),
            "--artifact-dir",
            artifacts.to_str().expect("artifact path is UTF-8"),
            "--tokenizer",
            "builtin",
            "--export-level",
            "raw",
            "--ui",
            "none",
        ])
        .env("AIPERF_RNG_BACKEND", "rust")
        .env("HF_HUB_OFFLINE", "1")
        .env("TRANSFORMERS_OFFLINE", "1")
        .output()
        .unwrap_or_else(|error| panic!("run native vLLM multi-turn profile {name}: {error}"));
    assert!(
        output.status.success(),
        "native vLLM multi-turn profile {name} failed ({}):\nstdout:\n{}\nstderr:\n{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    ArtifactReader { dir: artifacts }
}

fn cancellation_for_third_of_four_requests() -> (u64, f64) {
    for seed in 0..=10_000 {
        let mut generator: RustRandomGenerator =
            RngRoot::new(Some(seed)).derive_generator(TIMING_REQUEST_CANCELLATION);
        let draws: [f64; 4] = std::array::from_fn(|_| generator.random());
        let lowest_other = draws
            .iter()
            .enumerate()
            .filter_map(|(index, draw)| (index != 2).then_some(*draw))
            .fold(f64::INFINITY, f64::min);
        if draws[2] < lowest_other {
            return (seed, (draws[2] + lowest_other) * 50.0);
        }
    }
    panic!("unable to choose a deterministic cancellation sequence")
}

fn assert_text_history_continuation(server: &NativeVllmServer) {
    let first_user = "native text history turn one";
    let second_user = "native text history turn two";
    let artifacts = run_multi_turn_profile(
        server,
        "multi_turn_text_history",
        vec![
            text_turn(first_user, GENERATED_TOKENS),
            text_turn(second_user, GENERATED_TOKENS),
        ],
        None,
        20260920,
        None,
    );
    let records = native_raw_records(&artifacts, "multi-turn text history");
    assert_eq!(
        records.len(),
        2,
        "multi-turn text history: raw record count"
    );
    assert_completed(&records[0], "multi-turn text history turn zero");
    assert_completed(&records[1], "multi-turn text history turn one");
    assert_text_prompt(&records[0], first_user, "multi-turn text history turn zero");
    let assistant = captured_assistant(&records[0], "multi-turn text history turn zero");
    assert!(
        !assistant.text.is_empty(),
        "multi-turn text history: native stream did not capture assistant text"
    );
    assert_text_prompt(
        &records[1],
        &format!("{first_user}\n{}\n{second_user}", assistant.text),
        "multi-turn text history turn one",
    );
}

fn assert_token_history_continuation(server: &NativeVllmServer) {
    let first_user = [17, 23, 29];
    let second_user = [31, 37];
    let artifacts = run_multi_turn_profile(
        server,
        "multi_turn_token_history",
        vec![
            token_turn(&first_user, GENERATED_TOKENS),
            token_turn(&second_user, GENERATED_TOKENS),
        ],
        None,
        20260921,
        None,
    );
    let records = native_raw_records(&artifacts, "multi-turn token history");
    assert_eq!(
        records.len(),
        2,
        "multi-turn token history: raw record count"
    );
    assert_completed(&records[0], "multi-turn token history turn zero");
    assert_completed(&records[1], "multi-turn token history turn one");
    assert_token_prompt(
        &records[0],
        &first_user,
        "multi-turn token history turn zero",
    );
    let assistant = captured_assistant(&records[0], "multi-turn token history turn zero");
    assert!(
        !assistant.token_ids.is_empty(),
        "multi-turn token history: native stream did not capture assistant token IDs"
    );
    let expected = first_user
        .into_iter()
        .chain(assistant.token_ids)
        .chain(second_user)
        .collect::<Vec<_>>();
    assert_token_prompt(&records[1], &expected, "multi-turn token history turn one");
}

fn assert_cancelled_partial_is_not_replayed(server: &NativeVllmServer) {
    let first_user = "native failed-partial turn one";
    let second_user = "native failed-partial turn two";
    let cancelled_user = "native failed-partial cancellation turn";
    let undispatched_user = "native failed-partial turn after cancellation";
    let (seed, cancellation_rate) = cancellation_for_third_of_four_requests();
    let mock_log_before = std::fs::read_to_string(&server.mock_log).unwrap_or_else(|error| {
        panic!(
            "read {} before multi-turn failed partial profile: {error}",
            server.mock_log.display()
        )
    });
    let artifacts = run_multi_turn_profile(
        server,
        "multi_turn_failed_partial",
        vec![
            text_turn(first_user, GENERATED_TOKENS),
            text_turn(second_user, GENERATED_TOKENS),
            text_turn(cancelled_user, CANCELLED_OUTPUT_TOKENS),
            text_turn(undispatched_user, GENERATED_TOKENS),
        ],
        Some(4),
        seed,
        Some(cancellation_rate),
    );
    let records = native_raw_records(&artifacts, "multi-turn failed partial");
    assert_eq!(
        records.len(),
        3,
        "multi-turn failed partial: the four-request budget must not dispatch a turn after cancellation"
    );
    assert_eq!(
        records
            .iter()
            .map(|record| record.metadata.turn_index)
            .collect::<Vec<_>>(),
        vec![0, 1, 2],
        "multi-turn failed partial: raw artifacts must contain only the completed history and cancelled turn"
    );
    assert_causal_dispatch_order(&records, "multi-turn failed partial");
    let session_num = records[0]
        .metadata
        .session_num
        .expect("multi-turn failed partial: raw record must retain its session number");
    let correlation_id = records[0]
        .metadata
        .x_correlation_id
        .as_deref()
        .expect("multi-turn failed partial: raw record must retain its correlation ID");
    for record in &records {
        assert_eq!(
            record.metadata.session_num,
            Some(session_num),
            "multi-turn failed partial: turn {} escaped its session",
            record.metadata.turn_index
        );
        assert_eq!(
            record.metadata.conversation_id.as_deref(),
            Some("native-vllm-multi_turn_failed_partial"),
            "multi-turn failed partial: turn {} lost its authored conversation ID",
            record.metadata.turn_index
        );
        assert_eq!(
            record.metadata.x_correlation_id.as_deref(),
            Some(correlation_id),
            "multi-turn failed partial: turn {} changed its session correlation ID",
            record.metadata.turn_index
        );
    }
    assert_eq!(
        records
            .iter()
            .filter_map(|record| record.metadata.x_request_id.as_deref())
            .collect::<std::collections::BTreeSet<_>>()
            .len(),
        records.len(),
        "multi-turn failed partial: every raw turn must have one distinct request ID"
    );
    assert_completed(&records[0], "multi-turn failed partial turn zero");
    assert_completed(&records[1], "multi-turn failed partial turn one");
    assert_text_prompt(
        &records[0],
        first_user,
        "multi-turn failed partial turn zero",
    );
    let first_assistant = captured_assistant(&records[0], "multi-turn failed partial turn zero");
    assert_text_prompt(
        &records[1],
        &format!("{first_user}\n{}\n{second_user}", first_assistant.text),
        "multi-turn failed partial turn one",
    );
    let second_assistant = captured_assistant(&records[1], "multi-turn failed partial turn one");
    assert!(
        records[2].metadata.was_cancelled,
        "multi-turn failed partial: deterministic third request was not cancelled"
    );
    assert_eq!(
        records[2].status,
        Some(499),
        "multi-turn failed partial: canceled request must retain its 499 raw record"
    );
    assert_text_prompt(
        &records[2],
        &format!(
            "{first_user}\n{}\n{second_user}\n{}\n{cancelled_user}",
            first_assistant.text, second_assistant.text,
        ),
        "multi-turn failed partial cancelled turn",
    );
    let partial_assistant = captured_assistant(&records[2], "multi-turn failed partial turn two");
    assert!(
        !partial_assistant.text.is_empty() || !partial_assistant.token_ids.is_empty(),
        "multi-turn failed partial: cancelled stream emitted no captured assistant evidence"
    );
    assert!(
        records.iter().all(|record| record.metadata.turn_index != 3),
        "multi-turn failed partial: fourth authored turn was dispatched despite cancellation"
    );
    let mock_log_after = std::fs::read_to_string(&server.mock_log).unwrap_or_else(|error| {
        panic!(
            "read {} after multi-turn failed partial profile: {error}",
            server.mock_log.display()
        )
    });
    let appended_mock_log = mock_log_after.strip_prefix(&mock_log_before).unwrap_or_else(|| {
        panic!(
            "multi-turn failed partial: native vLLM mock log changed before this profile; cannot correlate Control.Abort"
        )
    });
    assert!(
        appended_mock_log.contains("mock request aborted"),
        "multi-turn failed partial: cancelled request did not append a native Control.Abort observation:\n{appended_mock_log}"
    );
}

fn assert_terminal_native_stream(name: &str, artifacts: &ArtifactReader, prompt: Value) {
    assert_eq!(
        artifacts.request_count(),
        1.0,
        "{name}: completed request count"
    );
    let raw = artifacts.raw_records();
    assert_eq!(raw.len(), 1, "{name}: expected one raw record");
    assert_eq!(
        raw[0]["status"], 200,
        "{name}: request did not succeed: {:#}",
        raw[0]
    );
    assert_eq!(
        raw[0]["payload"]["prompt"], prompt,
        "{name}: native prompt projection"
    );
    let responses = raw[0]["responses"]
        .as_array()
        .unwrap_or_else(|| panic!("{name}: raw record has no responses: {:#}", raw[0]));
    let frames = responses
        .iter()
        .map(|response| {
            let text = response["text"]
                .as_str()
                .unwrap_or_else(|| panic!("{name}: raw frame has no canonical text: {response:#}"));
            serde_json::from_str::<Value>(text)
                .unwrap_or_else(|error| panic!("{name}: decode raw frame {text:?}: {error}"))
        })
        .collect::<Vec<_>>();
    assert!(
        frames
            .iter()
            .any(|frame| frame.get("prompt_info").is_some()),
        "{name}: native stream omitted PromptInfo"
    );
    let terminal = frames
        .last()
        .unwrap_or_else(|| panic!("{name}: native stream emitted no frames"));
    assert_eq!(
        terminal["outputs"]["finish_info"]["finish_reason"], "LENGTH",
        "{name}: native stream must end with terminal native FinishInfo: {terminal:#}"
    );
    assert_eq!(
        terminal["outputs"]["finish_info"]["num_output_tokens"], GENERATED_TOKENS,
        "{name}: deterministic mock output length"
    );
    assert_eq!(
        terminal["outputs"]["token_ids"],
        json!([1007]),
        "{name}: deterministic CPU mock final token"
    );
}

#[test]
#[ignore = "requires external CPU benchmark native vLLM frontend; use tools/run-vllm-rust-grpc-cpu.sh"]
fn external_cpu_benchmark_vllm_rust_frontend_contract() {
    let server = NativeVllmServer::from_runner();
    assert!(
        server.source.ends_with("rust"),
        "native source must end in rust"
    );

    let text = json!({"text": "native Rust frontend text path", "output_length": GENERATED_TOKENS});
    let text_artifacts = run_profile(&server, "text", text, false, ProfileExpectation::Success);
    assert_terminal_native_stream(
        "text",
        &text_artifacts,
        json!({"text": "native Rust frontend text path"}),
    );

    let token_ids = json!({"raw_token_ids": [17, 23, 29], "output_length": GENERATED_TOKENS});
    let token_artifacts = run_profile(
        &server,
        "token_ids",
        token_ids,
        false,
        ProfileExpectation::Success,
    );
    assert_terminal_native_stream(
        "token_ids",
        &token_artifacts,
        json!({"token_ids": [17, 23, 29]}),
    );

    assert_text_history_continuation(&server);
    assert_token_history_continuation(&server);
    assert_cancelled_partial_is_not_replayed(&server);

    let cancelled = run_profile(
        &server,
        "abort",
        json!({"raw_token_ids": [31, 37, 41], "output_length": CANCELLED_OUTPUT_TOKENS}),
        true,
        ProfileExpectation::AllRequestsCancelled,
    );
    let cancelled_records = cancelled.raw_records();
    assert_eq!(cancelled_records.len(), 1, "abort: expected one raw record");
    assert_eq!(
        cancelled_records[0]["status"], 499,
        "abort: cancelled request must retain its raw 499 status: {:#}",
        cancelled_records[0]
    );
    assert_eq!(
        cancelled_records[0]["metadata"]["was_cancelled"], true,
        "abort: profile did not record a post-submission cancellation: {:#}",
        cancelled_records[0]
    );
}
