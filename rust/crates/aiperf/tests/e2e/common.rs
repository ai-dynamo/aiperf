// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Full-stack integration-test harness for the native `aiperf` CLI.
//!
//! The harness runs an in-process mock server on loopback, invokes `aiperf`
//! as a subprocess, and reads its artifact tree as `serde_json::Value`.
//! Cargo builds this package's `aiperf` binary and exposes its exact path via
//! [`exec_binary`].

#![allow(dead_code, clippy::field_reassign_with_default)]

use crate::artifact_json;
#[path = "common/proof_capture.rs"]
mod proof_capture;
#[path = "common/raw_jsonl.rs"]
mod raw_jsonl;
use crate::timing_helpers;
#[allow(unused_imports)]
pub use raw_jsonl::{
    RawRecordTiming, TunedExpectations, assert_raw_records_timing_and_data,
    assert_raw_records_timing_self_consistent, assert_raw_records_timing_self_consistent_model,
    assert_raw_records_wire_consistent, extract_timing, itl_slack_ms, records_by_request_id,
    serial_timing_tier, timing_fast_forwarded, tuned_mock_config,
};
#[allow(unused_imports)]
pub use timing_helpers::{
    DEFAULT_RANDOM_SEED, ProfileExport, RealisticLatencyConfig, TimingCommandOptions,
    TimingTestConfig, assert_concurrency_limit_hit, assert_concurrency_limit_respected,
    assert_credits_balanced, assert_fair_load_distribution, assert_request_count,
    assert_session_credits_match, assert_test_will_hit_concurrency_limit,
    assert_test_will_hit_prefill_limit, assert_turn_indices_sequential, build_burst_command,
    build_timing_command, verify_no_interleaving_within_session, verify_sessions_can_interleave,
};

use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{TcpListener as StdTcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::time::{Duration, Instant};

pub(crate) use aiperf_mock_server::config::MockServerConfig;
use aiperf_mock_server::request::capture::RequestCapture;
use aiperf_mock_server::{AppState, build_router};

/// Offline tokenizer fixture used unless a test selects another tokenizer.
pub const DEFAULT_MODEL: &str = "openai/gpt-oss-120b";

/// Overrides [`DEFAULT_MODEL`] with a local tokenizer directory.
///
/// `DEFAULT_MODEL` is a repository id, and resolving one always calls the Hub's
/// model-info endpoint before consulting the cache
/// (`tokenizers/src/hf_hub.rs::download_blocking` runs `repo.info()` unconditionally),
/// so `HF_HUB_OFFLINE=1` and a warm cache do not make it offline. On a host that
/// can only egress through an authenticated forward proxy the Rust client
/// rejects, that call fails and every tokenizer-bearing test in this suite fails
/// with it — for a reason that has nothing to do with what the test asserts.
/// A path short-circuits in `resolve_builtin_or_local` before any IO, so this
/// variable pins a locally-materialized snapshot directory instead.
const TOKENIZER_ENV: &str = "AIPERF_E2E_TOKENIZER";

/// The tokenizer this suite passes when a test does not choose its own.
pub fn default_tokenizer() -> String {
    match std::env::var(TOKENIZER_ENV) {
        Ok(value) if !value.is_empty() => value,
        _ => DEFAULT_MODEL.to_string(),
    }
}
pub const DEFAULT_CONCURRENCY: u32 = 2;
pub const DEFAULT_REQUEST_COUNT: u32 = 10;

const DEFAULT_TIMEOUT_SECS: u64 = 300;

/// Failure-only readback for Linux Docker eval journeys, before their tempdir
/// disappears. Project scalar timing/state fields, never environment/configuration
/// or the whole trial; redact complete bounded streams before taking tails.
#[cfg(target_os = "linux")]
pub(crate) fn eval_failure_diagnostics(
    trial_dir: &Path,
    output: &std::process::Output,
    secrets: &[&str],
) -> String {
    let metadata = aiperf_eval::runs::scheduler::trial_worker::read_bounded(
        &trial_dir.join("trial.json"),
        1024 * 1024,
    )
    .ok()
    .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok())
    .map(|attempt| {
        serde_json::json!({
            "agent_wall_time_ns": attempt.pointer("/ledger/wall_time_ns").and_then(serde_json::Value::as_u64),
            "stop": attempt.pointer("/stop/limit/limit").or_else(|| attempt.get("stop")).and_then(serde_json::Value::as_str),
            "external_termination": attempt.pointer("/external_agent/termination/kind").and_then(serde_json::Value::as_str),
            "external_exit_code": attempt.pointer("/external_agent/termination/code").and_then(serde_json::Value::as_i64),
            "output_bytes": attempt.pointer("/external_agent/output_bytes").and_then(serde_json::Value::as_u64),
            "has_base_commit": attempt.get("base_commit").is_some_and(serde_json::Value::is_string),
            "has_base_tree": attempt.get("base_tree").is_some_and(serde_json::Value::is_string),
            "verification_kind": attempt.pointer("/verification/kind").and_then(serde_json::Value::as_str),
        })
        .to_string()
    })
    .unwrap_or_else(|| "unavailable (missing, refused, oversized or invalid trial.json)".to_owned());
    // The external-agent writer merges stdout/stderr at this fixed path; never
    // follow a path supplied by a trial document. Refuse oversized files in
    // full rather than redacting a prefix that could split a credential.
    let agent_output = aiperf_eval::runs::scheduler::trial_worker::read_bounded(
        &trial_dir.join("agent/stdout.txt"),
        2 * 1024 * 1024,
    )
    .map(|bytes| eval_diagnostic_tail(&bytes, secrets))
    .unwrap_or_else(|_| {
        "unavailable (empty, missing, refused or oversized agent output)".to_owned()
    });
    format!(
        "exit={:?}\nstdout={}\nstderr={}\nattempt_metadata={}\nagent_output={}",
        output.status.code(),
        eval_diagnostic_tail(&output.stdout, secrets),
        eval_diagnostic_tail(&output.stderr, secrets),
        eval_diagnostic_tail(metadata.as_bytes(), secrets),
        agent_output,
    )
}

#[cfg(target_os = "linux")]
fn eval_diagnostic_tail(bytes: &[u8], secrets: &[&str]) -> String {
    let mut text = String::from_utf8_lossy(bytes).into_owned();
    for secret in secrets.iter().filter(|secret| !secret.is_empty()) {
        text = text.replace(
            *secret,
            aiperf_core::model::exchange::redact::REDACTED_VALUE,
        );
    }
    let text = aiperf_core::model::exchange::redact::redact_diagnostic(text);
    let mut start = text.len().saturating_sub(4096);
    while !text.is_char_boundary(start) {
        start += 1;
    }
    text[start..].to_owned()
}

const MAX_CHILD_DIAGNOSTIC_BYTES: usize = 64 * 1024;

#[derive(Default)]
struct BoundedStream {
    bytes: Vec<u8>,
    overflowed: bool,
}

/// Continuously drained, bounded child output. Draining prevents a noisy child
/// from blocking on a full pipe. An overflowing stream is suppressed in full so
/// a retention boundary can never expose a split credential.
pub(crate) struct CapturedChildOutput {
    stdout: Option<std::thread::JoinHandle<BoundedStream>>,
    stderr: Option<std::thread::JoinHandle<BoundedStream>>,
}

/// Spawn with both output streams drained and bounded from the first byte.
pub(crate) fn spawn_with_bounded_output(
    command: &mut Command,
) -> std::io::Result<(std::process::Child, CapturedChildOutput)> {
    spawn_with_bounded_output_tapped(command, None)
}

/// [`spawn_with_bounded_output`], additionally sending each complete stdout
/// line to `stdout_lines` as it arrives, so a caller can react to output (for
/// example a bound-port announcement) while the child runs. The tap is
/// independent of the bounded retention.
pub(crate) fn spawn_with_bounded_output_tapped(
    command: &mut Command,
    stdout_lines: Option<std::sync::mpsc::Sender<String>>,
) -> std::io::Result<(std::process::Child, CapturedChildOutput)> {
    let mut child = command
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    let stdout = match child.stdout.take() {
        Some(pipe) => match drain_bounded(pipe, stdout_lines) {
            Ok(handle) => Some(handle),
            Err(error) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(error);
            }
        },
        None => None,
    };
    let stderr = match child.stderr.take() {
        Some(pipe) => match drain_bounded(pipe, None) {
            Ok(handle) => Some(handle),
            Err(error) => {
                let _ = child.kill();
                let _ = child.wait();
                if let Some(handle) = stdout {
                    let _ = handle.join();
                }
                return Err(error);
            }
        },
        None => None,
    };
    Ok((child, CapturedChildOutput { stdout, stderr }))
}

fn drain_bounded(
    mut reader: impl Read + Send + 'static,
    lines: Option<std::sync::mpsc::Sender<String>>,
) -> std::io::Result<std::thread::JoinHandle<BoundedStream>> {
    std::thread::Builder::new().spawn(move || {
        let mut retained = Vec::with_capacity(MAX_CHILD_DIAGNOSTIC_BYTES);
        let mut overflowed = false;
        let mut chunk = [0_u8; 8192];
        // A partial line is held for the tap only up to the retention cap.
        let mut pending = Vec::new();
        loop {
            let count = match reader.read(&mut chunk) {
                Ok(0) => break,
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => break,
                Ok(count) => count,
            };
            if let Some(tx) = &lines {
                pending.extend_from_slice(&chunk[..count]);
                while let Some(end) = pending.iter().position(|&byte| byte == b'\n') {
                    let line: Vec<u8> = pending.drain(..=end).collect();
                    let _ = tx.send(String::from_utf8_lossy(&line).into_owned());
                }
                if pending.len() > MAX_CHILD_DIAGNOSTIC_BYTES {
                    pending.clear();
                }
            }
            if overflowed {
                continue;
            }
            if retained.len() + count > MAX_CHILD_DIAGNOSTIC_BYTES {
                retained.clear();
                overflowed = true;
            } else {
                retained.extend_from_slice(&chunk[..count]);
            }
        }
        BoundedStream {
            bytes: retained,
            overflowed,
        }
    })
}

impl CapturedChildOutput {
    /// Join closed output streams and redact the complete bounded text before
    /// formatting it into a test failure.
    pub(crate) fn finish(self, secrets: &[&str]) -> String {
        fn render(stream: BoundedStream, secrets: &[&str]) -> String {
            if stream.overflowed {
                return format!(
                    "<output exceeded {MAX_CHILD_DIAGNOSTIC_BYTES} bytes; content suppressed>"
                );
            }
            let mut text = String::from_utf8_lossy(&stream.bytes).into_owned();
            for secret in secrets.iter().filter(|secret| !secret.is_empty()) {
                text = text.replace(
                    *secret,
                    aiperf_core::model::exchange::redact::REDACTED_VALUE,
                );
            }
            aiperf_core::model::exchange::redact::redact_diagnostic(text)
        }
        let stdout = self
            .stdout
            .map(|handle| handle.join().unwrap_or_default())
            .unwrap_or_default();
        let stderr = self
            .stderr
            .map(|handle| handle.join().unwrap_or_default())
            .unwrap_or_default();
        format!(
            "stdout:\n{}\nstderr:\n{}",
            render(stdout, secrets),
            render(stderr, secrets)
        )
    }
}

#[test]
fn captured_child_output_keeps_the_exact_cap() {
    let output = CapturedChildOutput {
        stdout: Some(
            drain_bounded(
                std::io::Cursor::new(vec![b'x'; MAX_CHILD_DIAGNOSTIC_BYTES]),
                None,
            )
            .expect("spawn stdout drain"),
        ),
        stderr: Some(
            drain_bounded(std::io::Cursor::new(Vec::new()), None).expect("spawn stderr drain"),
        ),
    };
    let rendered = output.finish(&[]);
    assert!(!rendered.contains("content suppressed"), "{rendered}");
    assert_eq!(rendered.matches('x').count(), MAX_CHILD_DIAGNOSTIC_BYTES);
}

#[test]
fn captured_child_output_is_bounded_and_redacted() {
    let mut noisy = b"secret-canary".to_vec();
    noisy.extend_from_slice(&vec![b'x'; MAX_CHILD_DIAGNOSTIC_BYTES]);
    let output = CapturedChildOutput {
        stdout: Some(drain_bounded(std::io::Cursor::new(noisy), None).expect("spawn stdout drain")),
        stderr: Some(
            drain_bounded(
                std::io::Cursor::new(b"--api-key secret-canary\n".to_vec()),
                None,
            )
            .expect("spawn stderr drain"),
        ),
    };
    let rendered = output.finish(&["secret-canary"]);
    assert!(rendered.len() <= MAX_CHILD_DIAGNOSTIC_BYTES + 1024);
    assert!(!rendered.contains("canary"), "{rendered}");
    assert!(rendered.contains("content suppressed"));
    assert!(rendered.contains(aiperf_core::model::exchange::redact::REDACTED_VALUE));
}

/// Whether the product's default worker count can shard on this host.
///
/// The default is `max(1, int(cpus * 0.75) - 1)` (capped by the run's
/// concurrency), so it is one worker below 4 CPUs: a 2 vCPU CI runner exercises
/// the single-worker topology, never default sharding.
pub(crate) fn default_workers_can_shard() -> bool {
    std::thread::available_parallelism().is_ok_and(|cpus| cpus.get() >= 4)
}

/// Returns true (after saying why) when a test that needs the default
/// multi-worker topology must be skipped on this host.
pub(crate) fn skip_unless_default_workers_shard(test: &str) -> bool {
    if default_workers_can_shard() {
        return false;
    }
    eprintln!("skipping {test}: the default worker count on this host resolves to one worker");
    true
}

/// An in-process `aiperf-mock-server` server bound to a random test port.
///
/// The Axum router runs on the `MockServer`'s own multi-threaded tokio runtime,
/// not the ambient `#[tokio::test]` runtime. That decoupling is deliberate: the
/// harness blocks the test thread on the `aiperf` subprocess, so a server that
/// depended on the ambient (typically `current_thread`) runtime being polled
/// would stall and never accept connections. The owned runtime's worker threads
/// drive the accept loop independently; dropping the `MockServer` shuts it down.
pub struct MockServer {
    /// Base URL, e.g. `http://127.0.0.1:<port>`.
    pub url: String,
    /// The bound test port.
    pub port: u16,
    /// KServe gRPC URL, e.g. `grpc://127.0.0.1:<grpc_port>`, when the server was
    /// started with the gRPC listener enabled ([`MockServer::start_with_grpc`]).
    pub grpc_url: Option<String>,
    /// The bound gRPC loopback port, when enabled.
    pub grpc_port: Option<u16>,
    /// Shared mock application state for control-route and metrics assertions.
    pub state: Arc<AppState>,
    // Owned runtime whose worker threads drive the accept loop. Dropping it
    // shuts the server down. Kept last so it drops after everything else.
    runtime: Option<tokio::runtime::Runtime>,
}

impl MockServer {
    /// Start a fast, tokenizer-free mock server on a random port.
    pub fn start() -> Self {
        let mut cfg = MockServerConfig::default();
        cfg.fast = true;
        cfg.workers = 8;
        cfg.no_tokenizer = true;
        Self::start_with(cfg)
    }

    /// Start a mock server from an explicit config. The `port`/`host` fields are
    /// overridden: the harness always binds `127.0.0.1:0` (random free port).
    pub fn start_with(cfg: MockServerConfig) -> Self {
        Self::start_inner(cfg, false, "127.0.0.1")
    }

    /// Start a mock that remains addressed by loopback from Rust but also
    /// accepts a Docker bridge control connection. This is test-only: callers
    /// must still assert that the workload itself has no network route.
    pub fn start_with_docker_reachable(cfg: MockServerConfig) -> Self {
        Self::start_inner(cfg, false, "0.0.0.0")
    }

    /// Like [`start_with`](Self::start_with) but additionally serves the KServe
    /// OIP v2 gRPC service on a second random loopback port, exposed as
    /// [`grpc_url`](Self::grpc_url). Both listeners share one `AppState`.
    pub fn start_with_grpc(cfg: MockServerConfig) -> Self {
        Self::start_inner(cfg, true, "127.0.0.1")
    }

    /// Extend the test router while preserving its dedicated mock runtime.
    pub fn start_with_router(
        cfg: MockServerConfig,
        decorate: impl FnOnce(axum::Router, Arc<AppState>) -> axum::Router,
    ) -> Self {
        Self::start_inner_with_router(cfg, false, "127.0.0.1", decorate)
    }

    fn start_inner(cfg: MockServerConfig, with_grpc: bool, bind_host: &str) -> Self {
        Self::start_inner_with_router(cfg, with_grpc, bind_host, |router, _| router)
    }

    fn start_inner_with_router(
        mut cfg: MockServerConfig,
        with_grpc: bool,
        bind_host: &str,
        decorate: impl FnOnce(axum::Router, Arc<AppState>) -> axum::Router,
    ) -> Self {
        cfg = cfg.apply_flags();

        // Bind synchronously before starting the runtime so the caller gets a
        // usable endpoint as soon as this constructor returns.
        let std_listener = StdTcpListener::bind((bind_host, 0)).expect("bind mock server");
        let port = std_listener.local_addr().expect("listener address").port();
        std_listener
            .set_nonblocking(true)
            .expect("set mock listener nonblocking");
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .expect("build mock server runtime");

        // `AppState::build` needs a runtime handle to start the batch scheduler.
        let state: Arc<AppState> = {
            let _guard = runtime.enter();
            AppState::build(cfg).expect("mock-server state builds")
        };

        // Optional KServe gRPC listener on its own port, sharing the same state.
        let (grpc_url, grpc_port) = if with_grpc {
            let grpc_std =
                StdTcpListener::bind("127.0.0.1:0").expect("bind mock server grpc listener");
            let grpc_port = grpc_std.local_addr().expect("grpc listener addr").port();
            grpc_std
                .set_nonblocking(true)
                .expect("set grpc listener nonblocking");
            let grpc_state = state.clone();
            // Hand the bound listener over instead of releasing and rebinding
            // its port, which a concurrently starting test could take.
            runtime.spawn(async move {
                let listener =
                    tokio::net::TcpListener::from_std(grpc_std).expect("convert grpc listener");
                let _ = aiperf_mock_server::grpc::serve_grpc(listener, grpc_state).await;
            });
            (
                Some(format!("grpc://127.0.0.1:{grpc_port}")),
                Some(grpc_port),
            )
        } else {
            (None, None)
        };

        let router = decorate(build_router(state.clone()), state.clone());
        runtime.spawn(async move {
            // A serve error only matters to a test that is watching the socket;
            // it will surface as a connection failure there.
            use axum::serve::ListenerExt;
            // Match the standalone mock: small SSE frames must not wait for
            // Nagle/ACK coalescing outside the configured token pacing.
            let listener = tokio::net::TcpListener::from_std(std_listener)
                .expect("convert mock server listener")
                .tap_io(|stream| {
                    let _ = stream.set_nodelay(true);
                });
            let _ = axum::serve(listener, router).await;
        });

        let url = format!("http://127.0.0.1:{port}");
        wait_for_health(port);
        if let Some(grpc_port) = grpc_port {
            wait_for_tcp(grpc_port);
        }
        Self {
            url,
            port,
            grpc_url,
            grpc_port,
            state,
            runtime: Some(runtime),
        }
    }

    /// DCGM metrics scrape URLs (`/dcgm1/metrics`, `/dcgm2/metrics`).
    pub fn dcgm_urls(&self) -> Vec<String> {
        vec![
            format!("{}/dcgm1/metrics", self.url),
            format!("{}/dcgm2/metrics", self.url),
        ]
    }

    /// Per-backend server-metrics scrape URLs, keyed by backend name.
    pub fn server_metrics_urls(&self) -> HashMap<String, String> {
        let u = &self.url;
        let mut m = HashMap::new();
        m.insert("aiperf".to_string(), format!("{u}/metrics"));
        m.insert("vllm".to_string(), format!("{u}/vllm/metrics"));
        m.insert("sglang".to_string(), format!("{u}/sglang/metrics"));
        m.insert("trtllm".to_string(), format!("{u}/trtllm/metrics"));
        m.insert(
            "dynamo_frontend".to_string(),
            format!("{u}/dynamo_frontend/metrics"),
        );
        m.insert(
            "dynamo_prefill".to_string(),
            format!("{u}/dynamo_component/prefill/metrics"),
        );
        m.insert(
            "dynamo_decode".to_string(),
            format!("{u}/dynamo_component/decode/metrics"),
        );
        m
    }
}

impl Drop for MockServer {
    fn drop(&mut self) {
        // Don't block the test thread waiting for in-flight tasks to unwind.
        if let Some(rt) = self.runtime.take() {
            rt.shutdown_background();
        }
    }
}

/// A loopback server that answers every `POST` to one path with a fixed JSON
/// body, and `GET /v1/models` with `mock-model`. It drives an endpoint's
/// response handling with a body the mock server does not emit. It runs on
/// its own runtime, so the blocking harness call cannot starve it.
pub struct FixedJsonServer {
    pub url: String,
    runtime: Option<tokio::runtime::Runtime>,
}

impl FixedJsonServer {
    pub fn start(path: &'static str, body: serde_json::Value) -> Self {
        let listener = StdTcpListener::bind("127.0.0.1:0").expect("bind fixed JSON fixture");
        let port = listener
            .local_addr()
            .expect("fixed JSON fixture address")
            .port();
        listener
            .set_nonblocking(true)
            .expect("set fixed JSON fixture nonblocking");
        let router = axum::Router::new()
            .route(
                path,
                axum::routing::post(move || {
                    let body = body.clone();
                    async move { axum::Json(body) }
                }),
            )
            .route(
                "/v1/models",
                axum::routing::get(|| async {
                    axum::Json(serde_json::json!({"data": [{"id": "mock-model"}]}))
                }),
            );
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .expect("start fixed JSON fixture runtime");
        runtime.spawn(async move {
            let listener = tokio::net::TcpListener::from_std(listener)
                .expect("adopt fixed JSON fixture listener");
            let _ = axum::serve(listener, router).await;
        });
        Self {
            url: format!("http://127.0.0.1:{port}"),
            runtime: Some(runtime),
        }
    }
}

impl Drop for FixedJsonServer {
    fn drop(&mut self) {
        if let Some(runtime) = self.runtime.take() {
            runtime.shutdown_background();
        }
    }
}

/// Poll `GET /health` up to 50 times (100ms apart) until it returns HTTP 200.
///
/// Uses a raw synchronous HTTP/1.0 request so this works from either a
/// `current_thread` or multi-thread tokio test runtime without needing to await.
fn wait_for_health(port: u16) {
    for _ in 0..50 {
        if health_ok(port) {
            return;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    panic!("mock server on port {port} never became healthy");
}

/// Poll a raw TCP connect up to 50 times (100ms apart) until the port accepts.
/// Used for the gRPC listener, which has no HTTP `/health` route.
fn wait_for_tcp(port: u16) {
    for _ in 0..50 {
        if TcpStream::connect(("127.0.0.1", port)).is_ok() {
            return;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    panic!("mock gRPC server on port {port} never became reachable");
}

fn health_ok(port: u16) -> bool {
    let Ok(mut stream) = TcpStream::connect(("127.0.0.1", port)) else {
        return false;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_millis(500)));
    let req = "GET /health HTTP/1.0\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
    if stream.write_all(req.as_bytes()).is_err() {
        return false;
    }
    let mut buf = Vec::new();
    if stream.read_to_end(&mut buf).is_err() {
        return false;
    }
    let head = String::from_utf8_lossy(&buf);
    head.starts_with("HTTP/1.") && head.contains(" 200 ")
}

/// A full-stack harness: an in-process mock server plus a fresh artifact dir.
pub struct AIPerfHarness {
    /// The in-process mock target.
    pub mock: MockServer,
    /// A fresh temp dir passed to `--artifact-dir`.
    pub artifact_dir: tempfile::TempDir,
}

impl AIPerfHarness {
    /// Start a default (fast, 8-worker, tokenizer-free) mock plus a temp dir.
    pub async fn new() -> Self {
        Self::from_mock(MockServer::start())
    }

    /// Start a mock from an explicit config plus a temp dir.
    pub async fn new_with(cfg: MockServerConfig) -> Self {
        Self::from_mock(MockServer::start_with(cfg))
    }

    /// Start a decorated mock router plus a temp dir.
    pub async fn new_with_router(
        cfg: MockServerConfig,
        decorate: impl FnOnce(axum::Router, Arc<AppState>) -> axum::Router,
    ) -> Self {
        Self::from_mock(MockServer::start_with_router(cfg, decorate))
    }

    /// Start a default mock with the KServe gRPC listener enabled, plus a temp
    /// dir. The gRPC target URL is `self.mock.grpc_url`.
    pub async fn new_with_grpc() -> Self {
        let mut cfg = MockServerConfig::default();
        cfg.fast = true;
        cfg.workers = 8;
        cfg.no_tokenizer = true;
        Self::from_mock(MockServer::start_with_grpc(cfg))
    }

    /// Start a mock from an explicit config with the gRPC listener enabled,
    /// plus a temp dir.
    pub async fn new_with_grpc_config(mut cfg: MockServerConfig) -> Self {
        cfg.fast = true;
        cfg.no_tokenizer = true;
        Self::from_mock(MockServer::start_with_grpc(cfg))
    }

    fn from_mock(mock: MockServer) -> Self {
        let artifact_dir = tempfile::TempDir::new().expect("create artifact tempdir");
        Self { mock, artifact_dir }
    }

    /// Path of the artifact directory.
    pub fn artifact_path(&self) -> &Path {
        self.artifact_dir.path()
    }

    /// Run `aiperf profile <args> --artifact-dir <dir> --tokenizer <model>`.
    pub fn run(&self, profile_args: &str) -> RunResult {
        self.run_in_artifact_dir(profile_args, self.artifact_path())
    }

    /// Run a non-text profile without injecting the harness's default tokenizer.
    pub fn run_without_tokenizer(&self, profile_args: &str) -> RunResult {
        self.run_in_artifact_dir_without_tokenizer(profile_args, self.artifact_path())
    }

    /// Run a profile into a named child of this harness's artifact directory.
    /// This keeps A/B outputs disjoint when both products target the same mock.
    pub fn run_in(&self, profile_args: &str, artifact_subdir: &str) -> RunResult {
        self.run_env_in(profile_args, artifact_subdir, &[])
    }

    /// Like [`run`](Self::run) but with an explicit timeout in seconds.
    pub fn run_timeout(&self, profile_args: &str, secs: u64) -> RunResult {
        self.run_timeout_in_artifact_dir(profile_args, secs, self.artifact_path())
    }

    /// Run a profile into an explicit artifact directory.
    ///
    /// Callers use a distinct directory when they need isolated artifact roots.
    pub fn run_in_artifact_dir(&self, profile_args: &str, artifact_dir: &Path) -> RunResult {
        self.run_timeout_in_artifact_dir(profile_args, DEFAULT_TIMEOUT_SECS, artifact_dir)
    }

    /// Like [`run_in_artifact_dir`](Self::run_in_artifact_dir) with an explicit timeout.
    pub fn run_timeout_in_artifact_dir(
        &self,
        profile_args: &str,
        secs: u64,
        artifact_dir: &Path,
    ) -> RunResult {
        self.run_profile(profile_args, secs, &[], artifact_dir, true)
    }

    /// Like [`run_in`](Self::run_in), without injecting a tokenizer.
    pub fn run_in_without_tokenizer(&self, profile_args: &str, artifact_subdir: &str) -> RunResult {
        self.run_env_in_without_tokenizer(profile_args, artifact_subdir, &[])
    }

    /// Like [`run_timeout`](Self::run_timeout), without injecting a tokenizer.
    pub fn run_timeout_without_tokenizer(&self, profile_args: &str, secs: u64) -> RunResult {
        self.run_timeout_in_artifact_dir_without_tokenizer(profile_args, secs, self.artifact_path())
    }

    /// Like [`run_in_artifact_dir`](Self::run_in_artifact_dir), without injecting a tokenizer.
    pub fn run_in_artifact_dir_without_tokenizer(
        &self,
        profile_args: &str,
        artifact_dir: &Path,
    ) -> RunResult {
        self.run_timeout_in_artifact_dir_without_tokenizer(
            profile_args,
            DEFAULT_TIMEOUT_SECS,
            artifact_dir,
        )
    }

    /// Like [`run_timeout_in_artifact_dir`](Self::run_timeout_in_artifact_dir), without injecting a tokenizer.
    pub fn run_timeout_in_artifact_dir_without_tokenizer(
        &self,
        profile_args: &str,
        secs: u64,
        artifact_dir: &Path,
    ) -> RunResult {
        self.run_profile(profile_args, secs, &[], artifact_dir, false)
    }

    fn profile_args(
        profile_args: &str,
        artifact_dir: &Path,
        inject_tokenizer: bool,
    ) -> Vec<String> {
        let mut args = vec!["profile".to_string()];
        args.extend(shell_split(profile_args));
        args.push("--artifact-dir".to_string());
        args.push(artifact_dir.display().to_string());
        // An authored tokenizer always takes precedence; opting out only suppresses the default.
        if inject_tokenizer && !args.iter().any(|arg| arg == "--tokenizer") {
            args.push("--tokenizer".to_string());
            args.push(default_tokenizer());
        }
        args
    }

    fn run_profile(
        &self,
        profile_args: &str,
        secs: u64,
        extra_env: &[(&str, &str)],
        artifact_dir: &Path,
        inject_tokenizer: bool,
    ) -> RunResult {
        let args = Self::profile_args(profile_args, artifact_dir, inject_tokenizer);
        self.exec_into_artifact_dir(args, secs, extra_env, artifact_dir)
    }

    /// Like [`run_timeout`](Self::run_timeout) but spawns an explicit `aiperf`
    /// binary instead of the Cargo-built one. Fixture tests copy the binary
    /// beside a fake sibling `python` so the installed planner helper resolves
    /// against the copy's directory; the copy is what must run.
    #[cfg(unix)]
    pub fn run_timeout_with_binary(
        &self,
        binary: &Path,
        profile_args: &str,
        secs: u64,
    ) -> RunResult {
        let artifact_dir = self.artifact_path();
        let args = Self::profile_args(profile_args, artifact_dir, true);
        spawn_child_with_binary(binary, args, &[], &[], secs, artifact_dir, None).finish()
    }

    /// Like [`run_timeout_with_binary`](Self::run_timeout_with_binary) with
    /// extra environment variables set on the profile subprocess.
    #[cfg(unix)]
    pub fn run_env_with_binary(
        &self,
        binary: &Path,
        profile_args: &str,
        extra_env: &[(&str, &str)],
        secs: u64,
    ) -> RunResult {
        let artifact_dir = self.artifact_path();
        let args = Self::profile_args(profile_args, artifact_dir, true);
        spawn_child_with_binary(binary, args, extra_env, &[], secs, artifact_dir, None).finish()
    }

    /// Like [`run`](Self::run) but with extra environment variables set on the
    /// `aiperf` subprocess. Applies [`run`](Self::run)'s tokenizer and artifact
    /// arguments.
    pub fn run_env(&self, profile_args: &str, extra_env: &[(&str, &str)]) -> RunResult {
        self.run_env_in_artifact_dir(profile_args, extra_env, self.artifact_path())
    }

    /// Like [`run_env_in_artifact_dir`](Self::run_env_in_artifact_dir) with an
    /// explicit timeout.
    pub fn run_env_timeout_in_artifact_dir(
        &self,
        profile_args: &str,
        extra_env: &[(&str, &str)],
        secs: u64,
        artifact_dir: &Path,
    ) -> RunResult {
        let args = Self::profile_args(profile_args, artifact_dir, true);
        self.exec_into_artifact_dir(args, secs, extra_env, artifact_dir)
    }

    /// Like [`run_env`](Self::run_env) but also removes the named variables
    /// from the spawned process's environment. The child inherits this test
    /// process's environment, so credential-resolution tests must strip
    /// ambient variables (e.g. `AWS_ACCESS_KEY_ID`) explicitly rather than
    /// assume they are unset.
    pub fn run_env_without(
        &self,
        profile_args: &str,
        extra_env: &[(&str, &str)],
        remove_env: &[&str],
    ) -> RunResult {
        let artifact_dir = self.artifact_path();
        let args = Self::profile_args(profile_args, artifact_dir, true);
        spawn_child_with_removal(
            args,
            extra_env,
            remove_env,
            DEFAULT_TIMEOUT_SECS,
            artifact_dir,
        )
        .finish()
    }

    /// Like [`run_in_artifact_dir`](Self::run_in_artifact_dir), with extra
    /// environment variables set on the profile subprocess.
    pub fn run_env_in_artifact_dir(
        &self,
        profile_args: &str,
        extra_env: &[(&str, &str)],
        artifact_dir: &Path,
    ) -> RunResult {
        let args = Self::profile_args(profile_args, artifact_dir, true);
        self.exec_into_artifact_dir(args, DEFAULT_TIMEOUT_SECS, extra_env, artifact_dir)
    }

    /// Like [`run_env_in_artifact_dir`](Self::run_env_in_artifact_dir), with an
    /// explicit timeout in seconds.
    pub fn run_timeout_env_in_artifact_dir(
        &self,
        profile_args: &str,
        secs: u64,
        extra_env: &[(&str, &str)],
        artifact_dir: &Path,
    ) -> RunResult {
        self.run_profile(profile_args, secs, extra_env, artifact_dir, true)
    }

    /// Like [`run_in`](Self::run_in) with extra subprocess environment values.
    pub fn run_env_in(
        &self,
        profile_args: &str,
        artifact_subdir: &str,
        extra_env: &[(&str, &str)],
    ) -> RunResult {
        self.run_env_in_with_tokenizer(profile_args, artifact_subdir, extra_env, true)
    }

    /// Like [`run_env_in`](Self::run_env_in), without injecting a tokenizer.
    pub fn run_env_in_without_tokenizer(
        &self,
        profile_args: &str,
        artifact_subdir: &str,
        extra_env: &[(&str, &str)],
    ) -> RunResult {
        self.run_env_in_with_tokenizer(profile_args, artifact_subdir, extra_env, false)
    }

    fn run_env_in_with_tokenizer(
        &self,
        profile_args: &str,
        artifact_subdir: &str,
        extra_env: &[(&str, &str)],
        inject_tokenizer: bool,
    ) -> RunResult {
        let artifact_dir = self.artifact_path().join(artifact_subdir);
        std::fs::create_dir_all(&artifact_dir).expect("create named artifact directory");
        self.run_profile(
            profile_args,
            DEFAULT_TIMEOUT_SECS,
            extra_env,
            &artifact_dir,
            inject_tokenizer,
        )
    }

    /// Run an arbitrary non-profile subcommand (e.g. `plot ...`). No
    /// `--artifact-dir`/`--tokenizer` are appended and no server is required.
    pub fn run_no_server(&self, args: &str) -> RunResult {
        self.exec(shell_split(args), DEFAULT_TIMEOUT_SECS)
    }

    /// Run a non-profile subcommand with environment scoped to the child process.
    pub fn run_no_server_env(&self, args: &str, extra_env: &[(&str, &str)]) -> RunResult {
        self.exec_env(shell_split(args), DEFAULT_TIMEOUT_SECS, extra_env)
    }

    /// Like [`run_no_server_env`](Self::run_no_server_env) but first removes
    /// the named variables from the child's inherited environment, so an
    /// unset-variable control cannot be defeated by ambient host state.
    pub fn run_no_server_env_without(
        &self,
        args: &str,
        extra_env: &[(&str, &str)],
        remove_env: &[&str],
    ) -> RunResult {
        spawn_child_with_removal(
            shell_split(args),
            extra_env,
            remove_env,
            DEFAULT_TIMEOUT_SECS,
            self.artifact_path(),
        )
        .finish()
    }

    /// Run a non-profile subcommand with an explicit child working directory.
    /// The default spawn chain never calls `Command::current_dir`, so the
    /// child's cwd is the test process's own; assertions about what a command
    /// writes to "the cwd" need this knob to be non-vacuous.
    pub fn run_no_server_env_in_dir(
        &self,
        args: &str,
        extra_env: &[(&str, &str)],
        cwd: &Path,
    ) -> RunResult {
        spawn_child_with_binary(
            Path::new(&exec_binary()),
            shell_split(args),
            extra_env,
            &[],
            DEFAULT_TIMEOUT_SECS,
            self.artifact_path(),
            Some(cwd),
        )
        .finish()
    }

    /// Run a non-profile subcommand with the child's stdout attached to
    /// `/dev/full`, so its first stdout write observes `ENOSPC` — a genuine
    /// write failure that `std` does not swallow, unlike the quiet `BrokenPipe`
    /// the command surface tolerates. stderr is piped and returned so the
    /// caller can assert the diagnostic. Returns (exit code, stderr text).
    ///
    /// This is the harness-side counterpart of the raw `/dev/full` helpers in
    /// the integration suites, for a command that needs the harness's mock
    /// server and environment.
    #[cfg(target_os = "linux")]
    pub fn run_no_server_env_with_full_stdout(
        &self,
        args: &str,
        extra_env: &[(&str, &str)],
    ) -> (Option<i32>, String) {
        let mut cmd = child_command(
            Path::new(&exec_binary()),
            shell_split(args),
            extra_env,
            &[],
            None,
        );
        cmd.stdout(Stdio::from(
            std::fs::File::create("/dev/full").expect("open /dev/full"),
        ));
        let output = spawn_retrying_etxtbsy(&mut cmd, "aiperf")
            .wait_with_output()
            .expect("wait for aiperf");
        (
            output.status.code(),
            String::from_utf8_lossy(&output.stderr).into_owned(),
        )
    }

    /// Spawn `aiperf profile <args> --artifact-dir <dir> --tokenizer <model>`
    /// without blocking, so the caller can poll [`RunningProfile::try_wait`]
    /// (e.g. to prove a side effect happened while the process is still
    /// running) before collecting output with [`RunningProfile::finish`].
    pub fn spawn(&self, profile_args: &str) -> RunningProfile {
        self.spawn_env(profile_args, &[])
    }

    /// Like [`spawn`](Self::spawn) but with extra subprocess environment
    /// values, mirroring [`run_env`](Self::run_env).
    pub fn spawn_env(&self, profile_args: &str, extra_env: &[(&str, &str)]) -> RunningProfile {
        let artifact_dir = self.artifact_path();
        let args = Self::profile_args(profile_args, artifact_dir, true);
        spawn_child(args, extra_env, DEFAULT_TIMEOUT_SECS, artifact_dir)
    }

    /// Like [`spawn_env`](Self::spawn_env), but first removes ambient variables
    /// whose absence is part of the scenario-default assertion.
    pub fn spawn_env_without(
        &self,
        profile_args: &str,
        extra_env: &[(&str, &str)],
        remove_env: &[&str],
    ) -> RunningProfile {
        let artifact_dir = self.artifact_path();
        let args = Self::profile_args(profile_args, artifact_dir, true);
        spawn_child_with_removal(
            args,
            extra_env,
            remove_env,
            DEFAULT_TIMEOUT_SECS,
            artifact_dir,
        )
    }

    fn exec(&self, args: Vec<String>, timeout_secs: u64) -> RunResult {
        self.exec_env(args, timeout_secs, &[])
    }

    fn exec_env(
        &self,
        args: Vec<String>,
        timeout_secs: u64,
        extra_env: &[(&str, &str)],
    ) -> RunResult {
        self.exec_into_artifact_dir(args, timeout_secs, extra_env, self.artifact_path())
    }

    fn exec_into_artifact_dir(
        &self,
        args: Vec<String>,
        timeout_secs: u64,
        extra_env: &[(&str, &str)],
        artifact_dir: &Path,
    ) -> RunResult {
        spawn_child(args, extra_env, timeout_secs, artifact_dir).finish()
    }
}

/// Spawn the native `aiperf` subprocess without blocking.
fn spawn_child(
    args: Vec<String>,
    extra_env: &[(&str, &str)],
    timeout_secs: u64,
    artifact_dir: &Path,
) -> RunningProfile {
    spawn_child_with_removal(args, extra_env, &[], timeout_secs, artifact_dir)
}

/// Run `aiperf` with complete, caller-built arguments (no harness defaults are
/// appended) after removing the named variables from the inherited
/// environment, so a test can prove the shipped default of an env-selected
/// behavior.
pub fn run_profile_args_without_env(
    args: Vec<String>,
    remove_env: &[&str],
    artifact_dir: &Path,
) -> RunResult {
    spawn_child_with_removal(args, &[], remove_env, DEFAULT_TIMEOUT_SECS, artifact_dir).finish()
}

/// Like [`spawn_child`] but removes the named variables from the child's
/// inherited environment before applying `extra_env`.
fn spawn_child_with_removal(
    args: Vec<String>,
    extra_env: &[(&str, &str)],
    remove_env: &[&str],
    timeout_secs: u64,
    artifact_dir: &Path,
) -> RunningProfile {
    let bin = exec_binary();
    spawn_child_with_binary(
        Path::new(&bin),
        args,
        extra_env,
        remove_env,
        timeout_secs,
        artifact_dir,
        None,
    )
}

/// Run one strict resolved request while retaining control stdin until exit.
/// Output draining and panic cleanup are established before a writer can block.
pub(crate) fn run_execute_v2_request(
    request: &aiperf_core::protocol::runner_v2::RunRequestV2,
    archive: Option<&Path>,
    extra_env: &[(&str, &str)],
    remove_env: &[&str],
    timeout_secs: u64,
) -> RunResult {
    let mut wire = serde_json::to_vec(request).expect("serialize resolved request");
    aiperf_core::protocol::runner_v2::decode_run_request_v2(&wire)
        .expect("resolved fixture satisfies the strict wire contract");
    wire.push(b'\n');
    let binary = exec_binary();
    let mut cmd = child_command(
        Path::new(&binary),
        vec!["--execute-v2".to_owned()],
        extra_env,
        remove_env,
        None,
    );
    if let Some(archive) = archive {
        cmd.arg("--dataset-cache-archive").arg(archive);
    }
    cmd.stdin(Stdio::piped());
    let mut profile = spawn_running_profile(cmd, timeout_secs, &request.run.artifact_dir);
    let mut stdin = profile.child.stdin.take().expect("resolved control stdin");
    let writer = std::thread::spawn(move || -> std::io::Result<_> {
        stdin.write_all(&wire)?;
        stdin.flush()?;
        // Returning the handle retains it in the thread result until join;
        // an earlier EOF would cancel an otherwise successful native run.
        Ok(stdin)
    });
    let result = profile.finish();
    let stdin = writer
        .join()
        .expect("resolved request writer did not panic")
        .unwrap_or_else(|error| {
            panic!(
                "resolved request write failed: {error}; {}",
                result.output()
            )
        });
    drop(stdin);
    result
}

/// Spawn an explicit `aiperf` binary without blocking. The installed planner
/// helper resolves against the running executable's directory, so fixture
/// tests spawn a copy sitting beside their fake sibling `python`.
pub(crate) fn spawn_child_with_binary(
    bin: &Path,
    args: Vec<String>,
    extra_env: &[(&str, &str)],
    remove_env: &[&str],
    timeout_secs: u64,
    artifact_dir: &Path,
    cwd: Option<&Path>,
) -> RunningProfile {
    let mut cmd = child_command(bin, args, extra_env, remove_env, cwd);
    cmd.stdin(Stdio::null());
    spawn_running_profile(cmd, timeout_secs, artifact_dir)
}

fn child_command(
    bin: &Path,
    args: Vec<String>,
    extra_env: &[(&str, &str)],
    remove_env: &[&str],
    cwd: Option<&Path>,
) -> Command {
    let mut cmd = Command::new(bin);
    cmd.args(&args);
    if let Some(cwd) = cwd {
        cmd.current_dir(cwd);
    }
    cmd.env("HF_HUB_OFFLINE", "1")
        .env("TRANSFORMERS_OFFLINE", "1")
        .env("PYTHONUNBUFFERED", "1")
        .env("MALLOC_ARENA_MAX", "2")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for key in remove_env {
        cmd.env_remove(key);
    }
    for (key, value) in extra_env {
        cmd.env(key, value);
    }
    cmd
}

/// Spawn a harness child, retrying a bounded number of times while the kernel
/// reports `ETXTBSY`. A test copies the freshly built `aiperf` binary into a
/// private tempdir and execs it immediately; the kernel can still account a
/// writer's open fd on that inode for a moment after `fs::copy` returns, so the
/// first exec intermittently fails with `Text file busy` (golang/go#22315
/// family). Only that error is retried, and only a bounded number of times, so
/// a genuine spawn failure still fails the test promptly.
fn spawn_retrying_etxtbsy(cmd: &mut Command, program: &str) -> std::process::Child {
    const ATTEMPTS: u32 = 20;
    const RETRY_DELAY: Duration = Duration::from_millis(25);
    for attempt in 0..ATTEMPTS {
        match cmd.spawn() {
            Ok(child) => return child,
            Err(error)
                if error.kind() == std::io::ErrorKind::ExecutableFileBusy
                    && attempt + 1 < ATTEMPTS =>
            {
                std::thread::sleep(RETRY_DELAY);
            }
            Err(error) => panic!("failed to spawn `{program}`: {error}"),
        }
    }
    unreachable!("the spawn loop returns a child or panics")
}

pub(crate) fn spawn_running_profile(
    mut cmd: Command,
    timeout_secs: u64,
    artifact_dir: &Path,
) -> RunningProfile {
    let deadline = profile_process_deadline(Instant::now(), timeout_secs);
    let program = cmd.get_program().to_string_lossy().into_owned();
    let mut child = spawn_retrying_etxtbsy(&mut cmd, &program);

    // Drain both pipes on dedicated threads so a full OS pipe buffer can
    // never deadlock the child while we poll for exit.
    let out_pipe = child.stdout.take().expect("child stdout");
    let err_pipe = child.stderr.take().expect("child stderr");
    let (phase_drain_tx, phase_drains) =
        tokio::sync::watch::channel(std::collections::BTreeSet::new());
    let (content_drain_tx, content_drains) =
        tokio::sync::watch::channel(std::collections::BTreeSet::new());
    let (lifecycle_tx, lifecycle_events) = tokio::sync::watch::channel(Vec::new());
    let stdout_observer = phase_drain_tx.clone();
    let stdout_content = content_drain_tx.clone();
    let stdout_lifecycle = lifecycle_tx.clone();
    let out_thread = std::thread::spawn(move || {
        capture_child_pipe(out_pipe, stdout_observer, stdout_content, stdout_lifecycle)
    });
    let err_thread = std::thread::spawn(move || {
        capture_child_pipe(err_pipe, phase_drain_tx, content_drain_tx, lifecycle_tx)
    });

    RunningProfile {
        child,
        out_thread: Some(out_thread),
        err_thread: Some(err_thread),
        phase_drains,
        content_drains,
        lifecycle_events,
        deadline,
        artifact_dir: artifact_dir.to_path_buf(),
    }
}

// The native parent forwards parsed child logs to stdout; diagnostics may also
// reach stderr directly. Observe both without losing their original bytes.
fn capture_child_pipe(
    pipe: impl Read,
    phase_drain_tx: tokio::sync::watch::Sender<std::collections::BTreeSet<u32>>,
    content_drain_tx: tokio::sync::watch::Sender<std::collections::BTreeSet<u32>>,
    lifecycle_tx: tokio::sync::watch::Sender<Vec<String>>,
) -> Vec<u8> {
    use std::io::BufRead;
    let mut reader = std::io::BufReader::new(pipe);
    let mut bytes = Vec::new();
    loop {
        let start = bytes.len();
        if reader
            .read_until(b'\n', &mut bytes)
            .expect("read child output")
            == 0
        {
            break;
        }
        let line = String::from_utf8_lossy(&bytes[start..]);
        if [
            "content-server gate Ready accounted",
            "content-server gate member excused",
            "content-server gate released",
            "evicting a worker group that stopped proving liveness on its credit lane",
        ]
        .iter()
        .any(|message| line.contains(message))
        {
            lifecycle_tx.send_modify(|events| events.push(line.to_string()));
        }
        let observer = if line.contains("worker cancel push latched; awaiting phase drain") {
            Some(&phase_drain_tx)
        } else if line.contains("content-server drain Ready accounted") {
            Some(&content_drain_tx)
        } else {
            None
        };
        if let Some(observer) = observer
            && let Some(id) = line
                .split("worker_group_id=")
                .nth(1)
                .map(|tail| {
                    tail.chars()
                        .take_while(char::is_ascii_digit)
                        .collect::<String>()
                })
                .and_then(|id| id.parse::<u32>().ok())
        {
            observer.send_modify(|groups| {
                groups.insert(id);
            });
        }
    }
    bytes
}

#[test]
fn capture_child_pipes_preserves_bytes_and_merges_distinct_group_events() {
    let (sender, receiver) = tokio::sync::watch::channel(std::collections::BTreeSet::new());
    let (content_sender, content_receiver) =
        tokio::sync::watch::channel(std::collections::BTreeSet::new());
    let (lifecycle_sender, lifecycle_receiver) = tokio::sync::watch::channel(Vec::new());
    let stdout = "worker cancel push latched; awaiting phase drain worker_group_id=0\n\
                  content-server drain Ready accounted worker_group_id=2\n\
                  content-server gate member excused worker_group_id=1\npartial stdout";
    let stderr = "worker cancel push latched; awaiting phase drain worker_group_id=1\n\
                  worker cancel push latched; awaiting phase drain worker_group_id=0\n\
                  content-server drain Ready accounted worker_group_id=0\n\
                  content-server drain Ready accounted worker_group_id=2\n\
                  content-server drain Ready pending worker_group_id=99\n";
    let other = sender.clone();
    let other_content = content_sender.clone();
    let other_lifecycle = lifecycle_sender.clone();
    let out = std::thread::spawn(move || {
        capture_child_pipe(
            std::io::Cursor::new(stdout),
            sender,
            content_sender,
            lifecycle_sender,
        )
    });
    let err = std::thread::spawn(move || {
        capture_child_pipe(
            std::io::Cursor::new(stderr),
            other,
            other_content,
            other_lifecycle,
        )
    });
    let out = out.join().unwrap();
    let err = err.join().unwrap();
    assert_eq!(String::from_utf8_lossy(&out), stdout);
    assert_eq!(String::from_utf8_lossy(&err), stderr);
    assert_eq!(out, stdout.as_bytes());
    assert_eq!(err, stderr.as_bytes());
    assert_eq!(*receiver.borrow(), [0, 1].into_iter().collect());
    assert_eq!(*content_receiver.borrow(), [0, 2].into_iter().collect());
    assert_eq!(lifecycle_receiver.borrow().len(), 1);
    assert!(lifecycle_receiver.borrow()[0].contains("member excused worker_group_id=1"));
}

#[test]
fn capture_child_pipe_retains_non_utf8_original_bytes() {
    let (phases, _) = tokio::sync::watch::channel(std::collections::BTreeSet::new());
    let (content, _) = tokio::sync::watch::channel(std::collections::BTreeSet::new());
    let (lifecycle, _) = tokio::sync::watch::channel(Vec::new());
    let original = b"stdout\0\xff\npartial\xfe";
    assert_eq!(
        capture_child_pipe(std::io::Cursor::new(original), phases, content, lifecycle),
        original,
    );
}

/// A non-blocking `aiperf` subprocess handle from [`AIPerfHarness::spawn`].
pub struct RunningProfile {
    child: std::process::Child,
    out_thread: Option<std::thread::JoinHandle<Vec<u8>>>,
    err_thread: Option<std::thread::JoinHandle<Vec<u8>>>,
    phase_drains: tokio::sync::watch::Receiver<std::collections::BTreeSet<u32>>,
    content_drains: tokio::sync::watch::Receiver<std::collections::BTreeSet<u32>>,
    lifecycle_events: tokio::sync::watch::Receiver<Vec<String>>,
    deadline: Instant,
    artifact_dir: PathBuf,
}

impl RunningProfile {
    /// Distinct groups whose real cancellation handler reached phase drain.
    pub fn phase_drain_observer(
        &self,
    ) -> tokio::sync::watch::Receiver<std::collections::BTreeSet<u32>> {
        self.phase_drains.clone()
    }

    /// Groups whose content-server execution drain was acknowledged by the controller.
    pub fn content_drain_observer(
        &self,
    ) -> tokio::sync::watch::Receiver<std::collections::BTreeSet<u32>> {
        self.content_drains.clone()
    }

    /// Controller-side content membership transitions and actual router evictions.
    pub fn content_lifecycle_observer(&self) -> tokio::sync::watch::Receiver<Vec<String>> {
        self.lifecycle_events.clone()
    }

    /// Non-blocking exit check, same contract as [`std::process::Child::try_wait`]:
    /// `Ok(None)` means still running.
    pub fn try_wait(&mut self) -> std::io::Result<Option<std::process::ExitStatus>> {
        self.child.try_wait()
    }

    /// The child's OS process id.
    pub fn id(&self) -> u32 {
        self.child.id()
    }

    /// Send SIGINT so the public parent can flush cancelled native artifacts,
    /// then collect the process result with the ordinary escalation deadline.
    pub fn interrupt(self) -> RunResult {
        cancel_child(&self.child);
        self.finish()
    }

    /// Block until the child exits (escalating SIGINT then SIGKILL past the
    /// harness timeout), then collect its output into a [`RunResult`].
    pub fn finish(mut self) -> RunResult {
        let mut harness_deadline_expired = false;
        let status = loop {
            match self.child.try_wait().expect("try_wait on aiperf child") {
                Some(status) => break status,
                None => {
                    if Instant::now() >= self.deadline {
                        harness_deadline_expired = true;
                        // Escalate: SIGINT, wait 10s, then SIGKILL.
                        cancel_child(&self.child);
                        let hard = Instant::now() + Duration::from_secs(10);
                        break loop {
                            if let Some(s) = self.child.try_wait().expect("try_wait after SIGINT") {
                                break s;
                            }
                            if Instant::now() >= hard {
                                let _ = self.child.kill();
                                break self.child.wait().expect("wait after SIGKILL");
                            }
                            std::thread::sleep(Duration::from_millis(100));
                        };
                    }
                    std::thread::sleep(Duration::from_millis(50));
                }
            }
        };

        let stdout_bytes = self
            .out_thread
            .take()
            .expect("child stdout reader")
            .join()
            .expect("read original child stdout");
        let stderr_bytes = self
            .err_thread
            .take()
            .expect("child stderr reader")
            .join()
            .expect("read original child stderr");
        let stdout = String::from_utf8_lossy(&stdout_bytes).into_owned();
        let mut stderr = String::from_utf8_lossy(&stderr_bytes).into_owned();
        if harness_deadline_expired {
            stderr.push_str(
                "\nAIPERF_E2E_HARNESS_TIMEOUT: whole-process deadline expired; harness deadline escalation started, with forced termination after 10s if still running\n",
            );
        }
        let exit_code = status.code().unwrap_or(-1);

        RunResult {
            exit_code,
            stdout,
            stderr,
            stdout_bytes: Some(stdout_bytes),
            stderr_bytes: Some(stderr_bytes),
            artifacts: ArtifactReader {
                dir: std::mem::take(&mut self.artifact_dir),
            },
        }
    }
}

impl Drop for RunningProfile {
    /// Reap a child the test never finished. `spawn` and `finish` are separate
    /// calls, so any assertion firing between them unwinds past the escalation
    /// in `finish` and would otherwise leave an aiperf process running.
    fn drop(&mut self) {
        if matches!(self.child.try_wait(), Ok(Some(_))) {
            return;
        }
        cancel_child(&self.child);
        let hard = Instant::now() + Duration::from_secs(10);
        loop {
            if matches!(self.child.try_wait(), Ok(Some(_))) {
                return;
            }
            if Instant::now() >= hard {
                let _ = self.child.kill();
                let _ = self.child.wait();
                return;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }
}

/// Send SIGINT to the child so aiperf's handler can flush partial artifacts.
#[cfg(unix)]
fn cancel_child(child: &std::process::Child) {
    use nix::sys::signal::{Signal, kill};
    use nix::unistd::Pid;
    let pid = Pid::from_raw(child.id() as i32);
    let _ = kill(pid, Signal::SIGINT);
}

/// Non-unix stub: no POSIX SIGINT, so the caller falls through to the hard
/// `child.kill()` escalation. Keeps the crate compiling on windows-msvc.
#[cfg(not(unix))]
fn cancel_child(_child: &std::process::Child) {}

/// Path to the native `aiperf` binary Cargo built for this integration test.
///
/// The harness spawns this binary directly as the entry point; it re-execs itself
/// (`current_exe()`) in the internal `--execute` mode.
///
pub fn exec_binary() -> String {
    crate::native_executable::binary(env!("CARGO_BIN_EXE_aiperf")).to_owned()
}

pub struct RunResult {
    /// Process exit code (`-1` if terminated by signal / unknown).
    pub exit_code: i32,
    pub stdout: String,
    pub stderr: String,
    /// Original child pipe bytes, without harness-added timeout diagnostics.
    /// `None` means a custom harness retained only display text.
    pub stdout_bytes: Option<Vec<u8>>,
    /// Original stderr bytes, before UTF-8 display conversion, when retained.
    pub stderr_bytes: Option<Vec<u8>>,
    pub artifacts: ArtifactReader,
}

impl RunResult {
    /// Retain synthetic artifacts/streams and a labelled provider diagnostic view.
    /// Call before temporary artifact/provider owners drop. Calling before
    /// assertions retains failure evidence; calling after them makes retention
    /// explicitly success-only.
    pub fn retain_proof(
        &self,
        selector: &str,
        arm: &str,
        dimensions: serde_json::Value,
        providers: &[(&str, Vec<RequestCapture>)],
    ) {
        proof_capture::retain(self, selector, arm, dimensions, providers)
            .expect("retain CLI proof");
    }

    /// Preserve original bytes and frozen timing before the shutdown-budget assertion.
    pub fn retain_shutdown_proof(
        &self,
        selector: &str,
        arm: &str,
        dimensions: serde_json::Value,
        providers: &[(&str, Vec<RequestCapture>)],
        shutdown: serde_json::Value,
        is_budget_exceeded: bool,
    ) {
        proof_capture::retain_shutdown(
            self,
            selector,
            arm,
            dimensions,
            providers,
            shutdown,
            is_budget_exceeded,
        )
        .expect("retain shutdown proof");
    }

    pub fn success(&self) -> bool {
        self.exit_code == 0
    }

    /// stdout then stderr. `aiperf profile` logs to stdout like the oracle's
    /// console handler (parent and forwarded child lines alike), while panics
    /// and main's error report stay on stderr: log-line assertions read both.
    pub fn output(&self) -> String {
        format!("{}\n{}", self.stdout, self.stderr)
    }
}

impl ProfileExport for RunResult {
    fn profile_export_records(&self) -> Vec<serde_json::Value> {
        self.artifacts.jsonl()
    }
}

/// Reads and parses artifacts under an artifact directory using glob patterns.
pub struct ArtifactReader {
    /// The artifact root directory.
    pub dir: PathBuf,
}

/// Relative-path inventory of a run artifact tree for failure diagnostics.
/// `.aiperf-history` is excluded: completed prior runs are not evidence for
/// the current one (mirroring `ArtifactReader::find_file`).
pub fn artifact_inventory(dir: &std::path::Path) -> String {
    fn walk(root: &std::path::Path, dir: &std::path::Path, entries: &mut Vec<String>) {
        let Ok(read_dir) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in read_dir.flatten() {
            let path = entry.path();
            if path.starts_with(root.join(".aiperf-history")) {
                continue;
            }
            if path.is_dir() {
                walk(root, &path, entries);
            } else {
                entries.push(
                    path.strip_prefix(root)
                        .unwrap_or(&path)
                        .display()
                        .to_string(),
                );
            }
        }
    }
    let mut entries = Vec::new();
    walk(dir, dir, &mut entries);
    entries.sort();
    entries.join(", ")
}

impl ArtifactReader {
    /// Load the authoritative report for a run that authored an export stem:
    /// `<stem>_aiperf-v2.json`, or the default name when no stem was authored.
    pub fn native_json_for_stem(&self, stem: Option<&str>) -> serde_json::Value {
        let name = aiperf_core::model::report::export_config::report_name(stem);
        artifact_json::read_json_required(&self.dir.join(name))
    }

    /// Load the authoritative native-v2 report.
    pub fn native_json(&self) -> serde_json::Value {
        self.native_json_for_stem(None)
    }

    /// Load the whole-run `profile_export_aiperf.json` as a `Value`. Panics if
    /// the file is absent or not valid JSON.
    pub fn json(&self) -> serde_json::Value {
        artifact_json::read_json_required(&self.dir.join("profile_export_aiperf.json"))
    }

    /// Load `profile_export.jsonl` as a stream of `Value`s. Panics if no file
    /// matches or it is not a valid JSON stream.
    pub fn jsonl(&self) -> Vec<serde_json::Value> {
        artifact_json::read_jsonl_required(&self.require_file("**/*profile_export.jsonl"))
    }

    /// Load `profile_export_raw.jsonl` as a stream of `Value`s. Panics if no
    /// file matches or it is not a valid JSON stream.
    pub fn raw_records(&self) -> Vec<serde_json::Value> {
        artifact_json::read_jsonl_required(&self.require_file("**/*profile_export_raw.jsonl"))
    }

    /// Load `inputs.json`; `Value::Null` when the file legitimately was not
    /// written for this run (e.g. the detected dataset is a trace or verbatim
    /// format). A file that exists but fails to parse
    /// still panics.
    pub fn inputs(&self) -> serde_json::Value {
        match self.find_file("**/inputs.json") {
            Some(p) => artifact_json::read_json_if_present(&p).unwrap_or(serde_json::Value::Null),
            None => serde_json::Value::Null,
        }
    }

    /// Load `*aiperf.csv` as text. Panics if no file matches.
    pub fn csv(&self) -> String {
        let path = self.require_file("**/*aiperf.csv");
        std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("read artifact {}: {e}", path.display()))
    }

    /// Load `*server_metrics_export.json`. Panics if no file matches or it is
    /// not valid JSON.
    pub fn server_metrics_json(&self) -> serde_json::Value {
        artifact_json::read_json_required(&self.require_file("**/*server_metrics_export.json"))
    }

    /// Load `*server_metrics_export.jsonl` as a stream of `Value`s. Panics if
    /// no file matches or it is not a valid JSON stream.
    pub fn server_metrics_jsonl(&self) -> Vec<serde_json::Value> {
        artifact_json::read_jsonl_required(&self.require_file("**/*server_metrics_export.jsonl"))
    }

    /// First current-run file matching a glob (relative to the artifact dir).
    /// Completed prior runs under `.aiperf-history` must never supply evidence
    /// for the current report, including when the current artifact is absent.
    pub fn find_file(&self, glob_pat: &str) -> Option<PathBuf> {
        let pattern = self.dir.join(glob_pat);
        let pattern = pattern.to_string_lossy();
        let history = self.dir.join(".aiperf-history");
        glob::glob(&pattern)
            .ok()?
            .filter_map(Result::ok)
            .find(|p| !p.starts_with(&history) && p.is_file())
    }

    /// Find a file by glob and parse it as JSON. Panics if no file matches or
    /// it is not valid JSON.
    pub fn read_json_file(&self, glob_pat: &str) -> serde_json::Value {
        artifact_json::read_json_required(&self.require_file(glob_pat))
    }

    /// `json()["request_count"]["avg"]` as f64.
    ///
    /// Panics naming the exact JSON path when it is absent or not a number: a
    /// schema change that silently yielded `0.0` here makes every one of the
    /// 141 call sites report "expected N, got 0", which reads as a workload
    /// bug rather than the artifact-schema break it actually is.
    pub fn request_count(&self) -> f64 {
        self.require_number(&["request_count", "avg"])
    }

    /// `json()["was_cancelled"]` as bool.
    ///
    /// Panics naming the JSON path when absent, for the same reason as
    /// [`Self::request_count`].
    pub fn was_cancelled(&self) -> bool {
        let json = self.json();
        json.get("was_cancelled")
            .unwrap_or_else(|| {
                panic!(
                    "summary artifact under {} has no `was_cancelled` field",
                    self.dir.display()
                )
            })
            .as_bool()
            .unwrap_or_else(|| {
                panic!(
                    "summary artifact under {} has non-boolean `was_cancelled`",
                    self.dir.display()
                )
            })
    }

    /// Read a numeric value at a JSON path, panicking with the full path when
    /// any segment is missing or the leaf is not a number.
    fn require_number(&self, path: &[&str]) -> f64 {
        let json = self.json();
        let mut cursor = &json;
        for (depth, segment) in path.iter().enumerate() {
            cursor = cursor.get(segment).unwrap_or_else(|| {
                panic!(
                    "summary artifact under {} has no `{}` (missing at {:?})",
                    self.dir.display(),
                    path.join("."),
                    &path[..=depth]
                )
            });
        }
        cursor.as_f64().unwrap_or_else(|| {
            panic!(
                "summary artifact under {} has non-numeric `{}`: {cursor}",
                self.dir.display(),
                path.join(".")
            )
        })
    }

    /// Like [`Self::find_file`], but panics naming the search pattern and
    /// artifact directory when nothing matches.
    fn require_file(&self, glob_pat: &str) -> PathBuf {
        self.find_file(glob_pat).unwrap_or_else(|| {
            panic!(
                "no artifact matching {glob_pat:?} under {}",
                self.dir.display()
            )
        })
    }
}

/// Write JSONL records to `dir/filename`, one JSON object per line.
pub fn write_jsonl(dir: &Path, filename: &str, records: &[serde_json::Value]) -> PathBuf {
    let path = dir.join(filename);
    let mut body = String::new();
    for r in records {
        body.push_str(&serde_json::to_string(r).expect("serialize jsonl record"));
        body.push('\n');
    }
    std::fs::write(&path, body).expect("write jsonl file");
    path
}

/// Write a simple CSV (comma-joined, no quoting) to `dir/filename`.
pub fn write_csv(dir: &Path, filename: &str, headers: &[&str], rows: &[Vec<String>]) -> PathBuf {
    let path = dir.join(filename);
    let mut body = String::new();
    body.push_str(&headers.join(","));
    body.push('\n');
    for row in rows {
        body.push_str(&row.join(","));
        body.push('\n');
    }
    std::fs::write(&path, body).expect("write csv file");
    path
}

/// `(x-correlation-id, x-session-affinity)` of every captured chat request,
/// read from the mock's wire capture (enable `request_capture_capacity`).
/// Values are lossy UTF-8; a missing header is `None`.
pub fn chat_session_affinity_on_wire(
    captures: &[RequestCapture],
) -> Vec<(Option<String>, Option<String>)> {
    let header = |capture: &RequestCapture, name: &str| {
        capture
            .header(name)
            .map(|value| String::from_utf8_lossy(value).into_owned())
    };
    captures
        .iter()
        .filter(|capture| capture.route.ends_with("/chat/completions"))
        .map(|capture| {
            (
                header(capture, "x-correlation-id"),
                header(capture, "x-session-affinity"),
            )
        })
        .collect()
}

/// Every captured chat request carries `X-Session-Affinity` equal to its
/// `X-Correlation-ID`.
pub fn assert_chat_session_affinity_derived(captures: &[RequestCapture]) {
    let wire = chat_session_affinity_on_wire(captures);
    assert!(!wire.is_empty(), "no chat request was captured");
    for (correlation, affinity) in &wire {
        assert!(correlation.is_some(), "{wire:?}");
        assert_eq!(affinity, correlation, "{wire:?}");
    }
}

/// Write raw text to `dir/filename`.
pub fn write_text(dir: &Path, filename: &str, content: &str) -> PathBuf {
    let path = dir.join(filename);
    std::fs::write(&path, content).expect("write text file");
    path
}

/// Minimal shell-style splitter: whitespace-delimited, honoring single and
/// double quotes (quotes are stripped). Backslash escaping is not interpreted,
/// matching the POSIX-path-friendly behavior the Python harness relies on.
pub fn shell_split(input: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_token = false;
    let mut quote: Option<char> = None;

    for ch in input.chars() {
        match quote {
            Some(q) => {
                if ch == q {
                    quote = None;
                } else {
                    cur.push(ch);
                }
            }
            None => {
                if ch == '\'' || ch == '"' {
                    quote = Some(ch);
                    in_token = true;
                } else if ch.is_whitespace() {
                    if in_token {
                        out.push(std::mem::take(&mut cur));
                        in_token = false;
                    }
                } else {
                    cur.push(ch);
                    in_token = true;
                }
            }
        }
    }
    if in_token {
        out.push(cur);
    }
    out
}

/// Metrics that describe incremental token arrival and are therefore only
/// meaningful on a streaming run.
///
/// The catalog declares this as each metric's `applies:`, and the metrics store
/// enforces it at its single write gate: on a non-streaming run the observer sets a first-token
/// timestamp on the single whole-response frame, so `time_to_first_token`
/// would otherwise report the full request latency under a name meaning
/// something else.
pub const STREAMING_ARRIVAL_METRICS: [&str; 5] = [
    "time_to_first_token",
    "time_to_second_token",
    "inter_token_latency",
    "inter_chunk_latency",
    "decode_duration",
];

/// Assert every streaming arrival metric is present with a finite, non-negative
/// average.
///
/// A bare `!is_null()` check would admit a metric whose average is NaN,
/// infinite, or a JSON string. Zero is admitted
/// deliberately: the default mock answers with no inter-token delay, so a
/// genuine `time_to_second_token` of 0 is what a correct run produces against
/// it. Analytic value pinning belongs in the timing suites, which configure the
/// mock with fixed TTFT and ITL.
pub fn assert_streaming_arrival_metrics_present(artifacts: &ArtifactReader) {
    let json = artifacts.json();
    for key in STREAMING_ARRIVAL_METRICS {
        let entry = json
            .get(key)
            .unwrap_or_else(|| panic!("streaming run is missing {key}\n{json:#}"));
        let avg = entry
            .get("avg")
            .and_then(serde_json::Value::as_f64)
            .unwrap_or_else(|| panic!("{key} has no numeric avg: {entry}"));
        assert!(
            avg.is_finite() && avg >= 0.0,
            "{key} avg is {avg}, expected a finite non-negative duration"
        );
    }
}

/// Assert every streaming arrival metric is absent from a non-streaming run.
///
/// Absence is field deletion, not a null: a present key with a null value means
/// a measured non-finite value, which is a different claim.
pub fn assert_streaming_arrival_metrics_absent(artifacts: &ArtifactReader) {
    let json = artifacts.json();
    for key in STREAMING_ARRIVAL_METRICS {
        assert!(
            json.get(key).is_none(),
            "non-streaming run emitted {key}: {}\nA metric describing incremental \
             token arrival cannot be measured when the whole response arrives at once.",
            json[key]
        );
    }
}

/// Spawn `aiperf <args>` with stderr's read end closed before spawn — the
/// child's stderr writes hit EPIPE from the first byte — while stdout is
/// captured for assertions. The pipe comes from `std::io::pipe`, CLOEXEC by
/// construction, so a sibling test's forked child can never inherit the
/// read end and mask the EPIPE (the pins prove exit
/// classifications survive the closed pipe).
///
/// The caller owns the wait/reap discipline and the assertions.
#[cfg(unix)]
pub fn spawn_with_closed_stderr(
    args: &[String],
) -> (
    std::process::Child,
    Arc<std::sync::Mutex<String>>,
    std::thread::JoinHandle<()>,
) {
    let bin = exec_binary();
    let mut cmd = Command::new(&bin);
    cmd.args(args)
        .env("HF_HUB_OFFLINE", "1")
        .env("TRANSFORMERS_OFFLINE", "1")
        .stdin(Stdio::null())
        .stdout(Stdio::piped());
    let (read_end, write_end) = std::io::pipe().expect("pipe");
    drop(read_end);
    cmd.stderr(Stdio::from(write_end));
    let mut child = cmd
        .spawn()
        .unwrap_or_else(|e| panic!("failed to spawn `{bin}`: {e}"));

    let out_buf = Arc::new(std::sync::Mutex::new(String::new()));
    let mut out_pipe = child.stdout.take().expect("child stdout");
    let out_buf_t = Arc::clone(&out_buf);
    let out_thread = std::thread::spawn(move || {
        let mut chunk = [0u8; 4096];
        loop {
            match out_pipe.read(&mut chunk) {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    out_buf_t
                        .lock()
                        .unwrap()
                        .push_str(&String::from_utf8_lossy(&chunk[..n]));
                }
            }
        }
    });
    (child, out_buf, out_thread)
}

/// The CI load multiplier, `AIPERF_E2E_DEADLINE_SCALE` (default 1). Wait caps use
/// [`scaled_deadline`]; count tolerances for shutdown cancellation under load may
/// scale with it directly.
///
/// Scaling a fixed "wait up to" cap:
///
/// The caps in the multi-process slurm and distributed fixtures were sized on a
/// quiet developer host; a 2 vCPU CI runner forks several debug aiperf
/// processes per case and needs a multiple. Only upper bounds on waiting go
/// through this; assertions about elapsed time never do.
pub fn deadline_scale() -> u32 {
    parse_deadline_scale(std::env::var("AIPERF_E2E_DEADLINE_SCALE"))
}

fn parse_deadline_scale(value: Result<String, std::env::VarError>) -> u32 {
    match value {
        Err(std::env::VarError::NotPresent) => 1,
        Ok(value) => match value.parse::<u32>() {
            Ok(scale) if scale >= 1 => scale,
            _ => panic!("invalid AIPERF_E2E_DEADLINE_SCALE: {value:?}"),
        },
        Err(error) => panic!("invalid AIPERF_E2E_DEADLINE_SCALE: {error}"),
    }
}

/// [`deadline_scale`] applied to a fixed wait cap.
pub fn scaled_deadline(base: Duration) -> Duration {
    scale_wait_cap(base, deadline_scale())
}

fn scale_wait_cap(base: Duration, scale: u32) -> Duration {
    assert!(scale >= 1, "invalid AIPERF_E2E_DEADLINE_SCALE: {scale}");
    base.checked_mul(scale).expect("scaled wait cap overflow")
}

/// The subprocess deadline from an unscaled caller cap; apply CI scale once.
pub(crate) fn profile_process_deadline(start: Instant, timeout_secs: u64) -> Instant {
    checked_profile_deadline(start, scaled_deadline(Duration::from_secs(timeout_secs)))
}

fn checked_profile_deadline(start: Instant, timeout: Duration) -> Instant {
    start
        .checked_add(timeout)
        .expect("profile deadline overflow")
}

#[cfg(test)]
mod tests {
    #[test]
    fn profile_tokenizer_injection_is_explicit_and_preserves_authored_values() {
        let dir = std::path::Path::new("artifacts with spaces");
        let plain = super::AIPerfHarness::profile_args("--model mock", dir, false);
        assert_eq!(
            plain,
            [
                "profile",
                "--model",
                "mock",
                "--artifact-dir",
                "artifacts with spaces"
            ]
        );
        let defaulted = super::AIPerfHarness::profile_args("--model mock", dir, true);
        assert_eq!(&defaulted[..plain.len()], plain);
        assert_eq!(
            &defaulted[plain.len()..],
            ["--tokenizer".to_owned(), super::default_tokenizer()]
        );
        for inject in [false, true] {
            let authored = super::AIPerfHarness::profile_args("--tokenizer builtin", dir, inject);
            assert_eq!(
                authored.iter().filter(|arg| *arg == "--tokenizer").count(),
                1
            );
            assert_eq!(authored[2], "builtin");
        }
    }

    use super::{
        ArtifactReader, checked_profile_deadline, parse_deadline_scale, scale_wait_cap, shell_split,
    };
    use std::time::{Duration, Instant};

    #[cfg(target_os = "linux")]
    fn failed_eval_output() -> std::process::Output {
        use std::os::unix::process::ExitStatusExt;
        std::process::Output {
            status: std::process::ExitStatus::from_raw(3 << 8),
            stdout: b"OPENAI_API_KEY=fixture-secret".to_vec(),
            stderr: b"Authorization: Bearer fixture-token".to_vec(),
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn eval_failure_diagnostics_projects_timing_and_redacts_complete_output() {
        let root = tempfile::tempdir().unwrap();
        std::fs::create_dir(root.path().join("agent")).unwrap();
        std::fs::write(root.path().join("trial.json"), serde_json::json!({
            "ledger": {"wall_time_ns": 12_345},
            "stop": {"limit": {"limit": "wall_time"}},
            "external_agent": {"termination": {"kind": "wall_time"}, "output_bytes": 99, "output": "../do-not-read"},
            "base_commit": "commit", "base_tree": "tree",
            "verification": {"kind": "failed"},
            "environment": {"DO_NOT_DUMP_ENV": "never-disclose"},
        }).to_string()).unwrap();
        std::fs::write(
            root.path().join("agent/stdout.txt"),
            b"retained fixture-secret\nAuthorization: Bearer fixture-token\n",
        )
        .unwrap();
        let diagnostic = super::eval_failure_diagnostics(
            root.path(),
            &failed_eval_output(),
            &["fixture-secret"],
        );
        for expected in ["12345", "wall_time", "99", "retained", "has_base_tree"] {
            assert!(diagnostic.contains(expected), "{diagnostic}");
        }
        for secret in [
            "fixture-secret",
            "fixture-token",
            "DO_NOT_DUMP_ENV",
            "never-disclose",
            "do-not-read",
        ] {
            assert!(!diagnostic.contains(secret), "{diagnostic}");
        }
        let secret = "x".repeat(6000);
        assert_eq!(
            super::eval_diagnostic_tail(format!("prefix {secret} suffix").as_bytes(), &[&secret]),
            "prefix <redacted> suffix",
        );
        let unicode = super::eval_diagnostic_tail("é".repeat(3000).as_bytes(), &[]);
        assert!(unicode.len() <= 4096);
        assert!(unicode.chars().all(|character| character == 'é'));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn eval_failure_diagnostics_refuses_symlinks_and_oversized_output() {
        use std::os::unix::fs::symlink;
        let root = tempfile::tempdir().unwrap();
        std::fs::create_dir(root.path().join("agent")).unwrap();
        std::fs::write(root.path().join("private"), b"PRIVATE_MUST_NOT_PRINT").unwrap();
        symlink(root.path().join("private"), root.path().join("trial.json")).unwrap();
        symlink(
            root.path().join("private"),
            root.path().join("agent/stdout.txt"),
        )
        .unwrap();
        let diagnostic = super::eval_failure_diagnostics(root.path(), &failed_eval_output(), &[]);
        assert!(diagnostic.contains("unavailable"));
        assert!(!diagnostic.contains("PRIVATE_MUST_NOT_PRINT"));
        std::fs::remove_file(root.path().join("agent/stdout.txt")).unwrap();
        std::fs::write(
            root.path().join("agent/stdout.txt"),
            vec![b'x'; 2 * 1024 * 1024 + 1],
        )
        .unwrap();
        let diagnostic = super::eval_failure_diagnostics(root.path(), &failed_eval_output(), &[]);
        assert!(diagnostic.contains("oversized agent output"));
        assert!(!diagnostic.contains(&"x".repeat(100)));
    }

    #[test]
    fn profile_deadline_applies_the_shared_ci_scale() {
        let start = Instant::now();
        for (seconds, scale, expected) in [(30, 1, 30), (30, 4, 120), (300, 4, 1200)] {
            let timeout = scale_wait_cap(Duration::from_secs(seconds), scale);
            let deadline = checked_profile_deadline(start, timeout);
            assert_eq!(
                deadline.duration_since(start),
                Duration::from_secs(expected)
            );
        }
        assert_eq!(scale_wait_cap(Duration::ZERO, u32::MAX), Duration::ZERO);
        assert_eq!(
            scale_wait_cap(Duration::from_nanos(1), u32::MAX),
            Duration::from_nanos(u64::from(u32::MAX))
        );
        assert!(std::panic::catch_unwind(|| scale_wait_cap(Duration::MAX, 2)).is_err());
        assert!(
            std::panic::catch_unwind(|| checked_profile_deadline(start, Duration::MAX)).is_err()
        );
    }

    #[test]
    fn deadline_scale_parsing_preserves_the_positive_u32_contract() {
        assert_eq!(parse_deadline_scale(Err(std::env::VarError::NotPresent)), 1);
        assert_eq!(parse_deadline_scale(Ok("4".into())), 4);
        assert_eq!(parse_deadline_scale(Ok(u32::MAX.to_string())), u32::MAX);
        for invalid in ["", "0", "-1", "1.5", "4294967296"] {
            assert!(std::panic::catch_unwind(|| parse_deadline_scale(Ok(invalid.into()))).is_err());
        }
        assert!(std::panic::catch_unwind(|| scale_wait_cap(Duration::from_secs(1), 0)).is_err());
        assert!(
            std::panic::catch_unwind(|| {
                parse_deadline_scale(Err(std::env::VarError::NotUnicode("invalid".into())))
            })
            .is_err()
        );
    }

    #[test]
    fn artifact_globs_exclude_prior_runs_even_when_current_artifact_is_absent() {
        let directory = tempfile::tempdir().expect("temporary artifact directory");
        let history = directory.path().join(".aiperf-history/run-0001");
        let current = directory.path().join("current");
        std::fs::create_dir_all(&history).unwrap();
        std::fs::create_dir(&current).unwrap();
        let reader = ArtifactReader {
            dir: directory.path().to_path_buf(),
        };
        for name in [
            "profile_export_raw.jsonl",
            "profile_export.jsonl",
            "phase_manifest.json",
            "inputs.json",
        ] {
            let old_file = history.join(name);
            let current_file = current.join(name);
            std::fs::write(&old_file, "{\"run\":\"old\"}\n").unwrap();
            std::fs::write(&current_file, "{\"run\":\"current\"}\n").unwrap();
            let pattern = format!("**/{name}");
            // Pin the original failure: an unfiltered recursive glob selects
            // the archived file before the current run's file.
            // Relies on glob's alphabetical traversal: .aiperf-history before current.
            assert_eq!(
                glob::glob(&directory.path().join(&pattern).to_string_lossy())
                    .unwrap()
                    .filter_map(Result::ok)
                    .find(|p| p.is_file()),
                Some(old_file)
            );
            assert_eq!(reader.find_file(&pattern), Some(current_file.clone()));
            assert_eq!(reader.read_json_file(&pattern)["run"], "current");
            std::fs::remove_file(current_file).unwrap();
            assert_eq!(reader.find_file(&pattern), None);
        }
    }

    #[test]
    fn raw_records_decode_payloads_with_preserved_multiline_json() {
        let directory = tempfile::tempdir().expect("temporary artifact directory");
        std::fs::write(
            directory.path().join("profile_export_raw.jsonl"),
            concat!(
                "{\"payload\":{\n  \"messages\": []\n},\"status\":200}\n",
                "{\"payload\":{\n  \"messages\": [{\"role\": \"user\"}]\n},\"status\":201}\n",
            ),
        )
        .expect("write multiline raw records");
        let reader = ArtifactReader {
            dir: directory.path().to_path_buf(),
        };

        let records = reader.raw_records();

        assert_eq!(records.len(), 2);
        assert_eq!(records[0]["status"], 200);
        assert_eq!(records[1]["payload"]["messages"][0]["role"], "user");
    }

    #[test]
    fn raw_records_reject_malformed_trailing_json() {
        let directory = tempfile::tempdir().expect("temporary artifact directory");
        std::fs::write(
            directory.path().join("profile_export_raw.jsonl"),
            "{\"status\":200}\n{not-json}\n",
        )
        .expect("write malformed raw records");
        let reader = ArtifactReader {
            dir: directory.path().to_path_buf(),
        };

        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = reader.raw_records();
        }));

        assert!(
            result.is_err(),
            "malformed raw artifact must not be ignored"
        );
    }

    #[test]
    fn splits_plain_args() {
        assert_eq!(
            shell_split("--model foo --concurrency 2"),
            vec!["--model", "foo", "--concurrency", "2"]
        );
    }

    #[test]
    fn honors_quotes() {
        assert_eq!(
            shell_split("--seq \"64|10,32|8\" --x 'a b'"),
            vec!["--seq", "64|10,32|8", "--x", "a b"]
        );
    }

    #[test]
    fn empty_is_empty() {
        assert!(shell_split("   ").is_empty());
    }
}
