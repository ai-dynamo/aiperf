// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native agent lowering must preserve owed-turn admission without changing
//! dataset wire caps. Exercise native application lowering, transport, tool loop and
//! raw exports rather than installing the phase policy directly. The same
//! application harness also proves the per-model tokenizer gate above lowering.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use aiperf_engine::kernel::event_writer::Sequencer;
use aiperf_engine::runtime::application::{Application, EnvelopeV2, OperationV2};
use aiperf_engine::runtime::extensions::{
    AIPerfRegistry, AIPerfRegistryFactory, BuiltinAIPerfRegistryFactory, ExtensionError,
};
use aiperf_engine::runtime::online_execution::AgentWorkloadFactoryV2;
use aiperf_workloads::input::online_tokenizer::{
    NativeOnlineTokenizerSourceResolver, OnlineTokenizerSourceResolver, ResolvedTokenizerSource,
};
use serde_json::{Value, json};

/// The CLI installs this runtime-owned factory at its composition root because
/// its optional Docker environment belongs to eval. This test uses the same
/// native factory without that unused Docker collaborator, with the tokenizer
/// resolver injected so a test can observe which names lowering resolves.
struct NativeAgentRegistry(Arc<dyn OnlineTokenizerSourceResolver>);

impl Default for NativeAgentRegistry {
    fn default() -> Self {
        Self(Arc::new(NativeOnlineTokenizerSourceResolver::default()))
    }
}

impl AIPerfRegistryFactory for NativeAgentRegistry {
    fn build(&self) -> Result<AIPerfRegistry, ExtensionError> {
        let mut registry = BuiltinAIPerfRegistryFactory.build()?;
        registry
            .register_workload(Arc::new(AgentWorkloadFactoryV2::new(self.0.clone(), None)))
            .map_err(|error| ExtensionError::rejected(error.to_string()))?;
        Ok(registry)
    }
}

/// The authored per-model tokenizer: a Hub-shaped name the recording resolver
/// maps to an offline encoding, so a run that does resolve it still executes
/// without network access.
const SECONDARY_HUB_TOKENIZER: &str = "org/secondary-hub-model";

/// A distinct offline default, so the test proves the authored default is
/// resolved rather than replaced by the built-in placeholder.
const DEFAULT_TOKENIZER: &str = "o200k_base";

/// Records every name lowering asks it to resolve.
#[derive(Default)]
struct RecordingResolver(Mutex<Vec<String>>);

impl OnlineTokenizerSourceResolver for RecordingResolver {
    fn resolve_with_identity(
        &self,
        name: &str,
        _revision: &str,
        _trust_remote_code: bool,
    ) -> anyhow::Result<ResolvedTokenizerSource> {
        self.0.lock().unwrap().push(name.to_owned());
        Ok(ResolvedTokenizerSource::by_path(match name {
            SECONDARY_HUB_TOKENIZER => "cl100k_base".to_owned(),
            other => other.to_owned(),
        }))
    }
}

struct EchoServer {
    url: String,
    bodies: Arc<Mutex<Vec<Value>>>,
    stopped: Arc<AtomicBool>,
    thread: Option<thread::JoinHandle<()>>,
}

impl EchoServer {
    fn start() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let bodies = Arc::new(Mutex::new(Vec::new()));
        let stopped = Arc::new(AtomicBool::new(false));
        let captured = bodies.clone();
        let stop = stopped.clone();
        let thread = thread::spawn(move || {
            while !stop.load(Ordering::Acquire) {
                let (mut stream, _) = listener.accept().unwrap();
                if stop.load(Ordering::Acquire) {
                    break;
                }
                stream
                    .set_read_timeout(Some(Duration::from_secs(5)))
                    .unwrap();
                stream
                    .set_write_timeout(Some(Duration::from_secs(5)))
                    .unwrap();
                let body = read_body(&mut stream);
                let mut bodies = captured.lock().unwrap();
                let index = bodies.len();
                bodies.push(body);
                drop(bodies);
                // Never submit: early completion would release the reservation
                // and legitimately allow the second session to start.
                let chunk = json!({"id": format!("reply-{index}"), "choices": [{"index": 0,
                    "delta": {"role": "assistant", "tool_calls": [{"index": 0,
                        "id": format!("echo-{index}"), "type": "function",
                        "function": {"name": "echo", "arguments": "{\"text\":\"ok\"}"}}]},
                    "finish_reason": "tool_calls"}]});
                let usage = json!({"id": format!("reply-{index}"), "choices": [],
                    "usage": {"prompt_tokens": 8, "completion_tokens": 2, "total_tokens": 10}});
                let body = format!("data: {chunk}\n\ndata: {usage}\n\ndata: [DONE]\n\n");
                write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
            }
        });
        Self {
            url: format!("http://{address}"),
            bodies,
            stopped,
            thread: Some(thread),
        }
    }
}

impl Drop for EchoServer {
    fn drop(&mut self) {
        self.stopped.store(true, Ordering::Release);
        let _ = TcpStream::connect(self.url.trim_start_matches("http://"));
        if let Some(thread) = self.thread.take() {
            thread.join().unwrap();
        }
    }
}

fn read_body(stream: &mut TcpStream) -> Value {
    let mut request = Vec::new();
    let mut chunk = [0_u8; 8192];
    let header_end = loop {
        if let Some(end) = request.windows(4).position(|bytes| bytes == b"\r\n\r\n") {
            break end + 4;
        }
        let read = stream.read(&mut chunk).unwrap();
        assert!(read > 0, "request ended before headers");
        request.extend_from_slice(&chunk[..read]);
    };
    let headers = String::from_utf8_lossy(&request[..header_end]);
    assert!(
        headers.starts_with("POST /v1/chat/completions "),
        "{headers}"
    );
    let length: usize = headers
        .lines()
        .filter_map(|line| line.split_once(':'))
        .find(|(name, _)| name.eq_ignore_ascii_case("content-length"))
        .unwrap()
        .1
        .trim()
        .parse()
        .unwrap();
    while request.len() < header_end + length {
        let read = stream.read(&mut chunk).unwrap();
        assert!(read > 0, "request ended before body");
        request.extend_from_slice(&chunk[..read]);
    }
    serde_json::from_slice(&request[header_end..header_end + length]).unwrap()
}

fn rows(path: &std::path::Path) -> Vec<Value> {
    fs::read_to_string(path)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

#[test]
fn native_agent_two_sessions_six_requests_twenty_calls_admits_one_root() {
    let server = EchoServer::start();
    let dir = tempfile::tempdir().unwrap();
    let tasks = dir.path().join("tasks.jsonl");
    fs::write(&tasks, "{\"task_id\":\"a\",\"instruction\":\"TASK_A\"}\n{\"task_id\":\"b\",\"instruction\":\"TASK_B\"}\n").unwrap();
    let artifacts = dir.path().join("artifacts");
    let run = serde_json::from_value(json!({
        "benchmark_id": "native-agent-request-reservation",
        "artifact_dir": artifacts,
        "cli_command": null,
        "label": "native-agent-request-reservation",
        "random_seed": 17,
        "planned_replay_traces": [],
        "sweep_id": null,
        "trial": 0,
        "variation": null,
        "variables": {},
        "cfg": {
            "models": {"strategy": "round_robin", "items": [{"name": "mock"}]},
            "endpoint": {"type": "chat", "urls": [format!("{}/v1", server.url)],
                "url_strategy": "round_robin", "streaming": true,
                "use_legacy_max_tokens": false, "use_server_token_count": false,
                "per_chunk_usage": false,
                "timeout_seconds": 21600.0, "connection_reuse": "pooled", "ssl_verify": true,
                "connection_limit": 2500, "keepalive_timeout": 300.0,
                "download_video_content": false, "polling_interval_seconds": 0.1,
                "extra": {}, "headers": {}, "http2": false,
                "wait_for_model_timeout": 0.0, "wait_for_model_interval": 5.0,
                "wait_for_model_mode": "inference", "proxy_from_env": false},
            "tokenizer": {"name": "builtin", "revision": "main", "trust_remote_code": false, "apply_chat_template": false},
            "transport": {"type": "http"},
            "runtime": {"workers": 1, "workers_min": null, "worker_groups": 1, "ui": "none"},
            "agent": {"kind": "native", "preset": "echo", "limits": {"model_calls": 20},
                "sampling": {"temperature": 0.0, "max_output_tokens": 16},
                "environment": {"kind": "none", "allow_docker": false},
                "trajectory": "off", "delegation": null},
            "datasets": [{"type": "agent_tasks", "source": {"instructions": tasks}}],
            "phases": [{"exclude_from_results": false, "seamless": false, "type": "concurrency", "name": "profiling", "concurrency": 2,
                "requests": 6, "sessions": 2}],
            "artifacts": {"trace": false, "inputs_path": "inputs.json",
                "records_path": "records.jsonl", "raw_path": "raw.jsonl"}
        }
    }))
    .unwrap();
    let app = Application::new(
        format!("blake3:{}", "a".repeat(64)),
        &NativeAgentRegistry::default(),
        aiperf_engine::runtime::execution_factories::native_execution_factories(),
        Arc::new(
            aiperf_workloads::input::graph_input::BuiltinRunnerGraphInputAdapterResolver::new(),
        ),
        Arc::new(
            aiperf_workloads::input::dataset_input::BuiltinRunnerDatasetInputAdapterResolver::new(),
        ),
        Arc::new(
            aiperf_core::protocol::sidecar_input::BuiltinRunnerSidecarInputAdapterResolver::new(),
        ),
    )
    .unwrap();
    let result = app.handle_v2(
        EnvelopeV2 {
            protocol_version: 2,
            operation: OperationV2::Execute,
            run,
        },
        &Sequencer::new(),
        None,
    );
    assert_eq!(result.exit_code, 0, "{:?}", result.response);

    let records = rows(&artifacts.join("records.jsonl"));
    let raw = rows(&artifacts.join("raw.jsonl"));
    let mut sessions = BTreeMap::<String, usize>::new();
    let mut request_ids = BTreeSet::new();
    for row in &records {
        assert!(row["error"].is_null(), "{row}");
        let session = row["metadata"]["x_correlation_id"].as_str().unwrap();
        assert!(!session.is_empty());
        *sessions.entry(session.to_owned()).or_default() += 1;
        assert!(request_ids.insert(row["metadata"]["x_request_id"].as_str().unwrap().to_owned()));
    }
    assert_eq!(records.len(), 6, "{sessions:?}");
    assert_eq!(
        sessions.len(),
        1,
        "only one of two agent roots may start: {sessions:?}"
    );
    assert_eq!(sessions.values().copied().collect::<Vec<_>>(), vec![6]);
    assert_eq!(raw.len(), 6);
    assert_eq!(
        raw.iter()
            .map(|row| row["metadata"]["x_request_id"].as_str().unwrap().to_owned())
            .collect::<BTreeSet<_>>(),
        request_ids
    );
    for row in &raw {
        assert!(sessions.contains_key(row["metadata"]["x_correlation_id"].as_str().unwrap()));
    }
    let bodies = server.bodies.lock().unwrap();
    assert_eq!(bodies.len(), 6);
    let instructions: BTreeSet<_> = bodies
        .iter()
        .map(|body| body["messages"][1]["content"].as_str().unwrap())
        .collect();
    assert_eq!(
        instructions.len(),
        1,
        "one task, independent of sampler order"
    );
    assert!(
        instructions
            .iter()
            .all(|task| matches!(*task, "TASK_A" | "TASK_B"))
    );
    for body in bodies.iter() {
        assert_eq!(body["model"], "mock");
        assert_eq!(body["stream"], true);
        assert_eq!(body["tools"][0]["function"]["name"], "echo");
    }
}

/// Execute a native agent run whose tokenizer authors a per-model table entry
/// that differs from the run default, returning its records (or the failure)
/// and the names lowering resolved.
///
/// Agent runs serve exactly one wire model, so the table names that model; the
/// gate under test drops the table by mode, not by its size.
fn run_agent_with_per_model_table(
    use_server_token_count: bool,
) -> (Result<Vec<Value>, String>, Vec<String>) {
    let server = EchoServer::start();
    let dir = tempfile::tempdir().unwrap();
    let tasks = dir.path().join("tasks.jsonl");
    fs::write(&tasks, "{\"task_id\":\"a\",\"instruction\":\"TASK_A\"}\n").unwrap();
    let artifacts = dir.path().join("artifacts");
    let run = serde_json::from_value(json!({
        "benchmark_id": "native-agent-tokenizer-gate",
        "artifact_dir": artifacts,
        "cli_command": null,
        "label": "native-agent-tokenizer-gate",
        "random_seed": 17,
        "planned_replay_traces": [],
        "sweep_id": null,
        "trial": 0,
        "variation": null,
        "variables": {},
        "cfg": {
            "models": {"strategy": "round_robin", "items": [{"name": "mock"}]},
            "endpoint": {"type": "chat", "urls": [format!("{}/v1", server.url)],
                "url_strategy": "round_robin", "streaming": true,
                "use_legacy_max_tokens": false,
                "use_server_token_count": use_server_token_count,
                "per_chunk_usage": false,
                "timeout_seconds": 21600.0, "connection_reuse": "pooled", "ssl_verify": true,
                "connection_limit": 2500, "keepalive_timeout": 300.0,
                "download_video_content": false, "polling_interval_seconds": 0.1,
                "extra": {}, "headers": {}, "http2": false,
                "wait_for_model_timeout": 0.0, "wait_for_model_interval": 5.0,
                "wait_for_model_mode": "inference", "proxy_from_env": false},
            "tokenizer": {"name": DEFAULT_TOKENIZER, "revision": "main", "trust_remote_code": false,
                "apply_chat_template": false,
                "per_model": {"mock": SECONDARY_HUB_TOKENIZER}},
            "transport": {"type": "http"},
            "runtime": {"workers": 1, "workers_min": null, "worker_groups": 1, "ui": "none"},
            "agent": {"kind": "native", "preset": "echo", "limits": {"model_calls": 4},
                "sampling": {"temperature": 0.0, "max_output_tokens": 16},
                "environment": {"kind": "none", "allow_docker": false},
                "trajectory": "off", "delegation": null},
            "datasets": [{"type": "agent_tasks", "source": {"instructions": tasks}}],
            "phases": [{"exclude_from_results": false, "seamless": false, "type": "concurrency",
                "name": "profiling", "concurrency": 1, "requests": 2, "sessions": 1}],
            "artifacts": {"trace": false, "inputs_path": "inputs.json",
                "records_path": "records.jsonl", "raw_path": "raw.jsonl"}
        }
    }))
    .unwrap();
    let resolver = Arc::new(RecordingResolver::default());
    let app = Application::new(
        format!("blake3:{}", "a".repeat(64)),
        &NativeAgentRegistry(resolver.clone()),
        aiperf_engine::runtime::execution_factories::native_execution_factories(),
        Arc::new(
            aiperf_workloads::input::graph_input::BuiltinRunnerGraphInputAdapterResolver::new(),
        ),
        Arc::new(
            aiperf_workloads::input::dataset_input::BuiltinRunnerDatasetInputAdapterResolver::new(),
        ),
        Arc::new(
            aiperf_core::protocol::sidecar_input::BuiltinRunnerSidecarInputAdapterResolver::new(),
        ),
    )
    .unwrap();
    let result = app.handle_v2(
        EnvelopeV2 {
            protocol_version: 2,
            operation: OperationV2::Execute,
            run,
        },
        &Sequencer::new(),
        None,
    );
    let records = if result.exit_code == 0 {
        Ok(rows(&artifacts.join("records.jsonl")))
    } else {
        Err(format!("exit {}: {:?}", result.exit_code, result.response))
    };
    let resolved = resolver.0.lock().unwrap().clone();
    (records, resolved)
}

/// Above lowering, through the protocol-v2 application: a non-scheduled
/// (agent) workload applies the oracle's per-model tokenizer gate
/// (`tokenizer_validator.py`). With server token counts on a
/// non-synthetic default dataset only the run default is resolved, so the
/// per-model Hub name is never looked up; without server counts the table
/// resolves as authored. Both runs execute.
#[test]
fn native_agent_per_model_tokenizer_table_follows_the_server_count_gate() {
    let isl = |row: &Value| row["metrics"]["input_sequence_length"]["value"].as_f64();

    let (records, resolved) = run_agent_with_per_model_table(false);
    let records = records.expect("the client-count run executes");
    assert_eq!(records.len(), 2);
    assert_eq!(
        resolved,
        vec![
            DEFAULT_TOKENIZER.to_owned(),
            SECONDARY_HUB_TOKENIZER.to_owned()
        ],
        "client token counts resolve the per-model tokenizer"
    );

    let (records, resolved) = run_agent_with_per_model_table(true);
    let records = records.expect("the server-count run executes");
    assert_eq!(records.len(), 2);
    assert_eq!(
        resolved,
        vec![DEFAULT_TOKENIZER.to_owned()],
        "server token counts on non-synthetic data resolve only the run default"
    );
    // Dropping the table changes no reported count: server usage still
    // supplies every request's input length.
    for row in &records {
        assert!(row["error"].is_null(), "{row}");
        assert_eq!(isl(row), Some(8.0), "{row}");
    }
}
