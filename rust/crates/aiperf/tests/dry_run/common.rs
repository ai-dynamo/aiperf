// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Shared harness for native dry-run component tests.
// This module provides utilities not all test binaries consume — suppress
// dead_code for the whole module rather than annotating each item separately.
#![allow(dead_code)]

use std::io::{Read as _, Write as _};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

use wait_timeout::ChildExt as _;

use crate::timing_helpers;

pub(crate) use crate::artifact_json;

use crate::shared_request as shared;

#[allow(unused_imports)]
pub use timing_helpers::*;

pub const MODEL: &str = "openai/gpt-oss-120b";
pub const TOKENIZER: &str = "cl100k_base";
pub const TTFT_MS: f64 = 10.0;
pub const ITL_MS: f64 = 2.0;
pub const ISL: u32 = 20;
pub const OSL: u32 = 4;

/// Use the suite's explicit local tokenizer pin for default-tokenizer fixtures.
fn default_tokenizer() -> String {
    std::env::var("AIPERF_E2E_TOKENIZER")
        .ok()
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| TOKENIZER.into())
}

/// A completed native profile and its isolated artifact directory.
pub struct Run {
    pub output: Output,
    pub artifacts: Artifacts,
    _temporary_directory: tempfile::TempDir,
}

impl Run {
    /// Retain a completed native child's output and its owned artifact directory.
    pub fn from_output(output: Output, temporary_directory: tempfile::TempDir) -> Self {
        Self {
            output,
            artifacts: Artifacts {
                dir: temporary_directory.path().to_path_buf(),
            },
            _temporary_directory: temporary_directory,
        }
    }

    /// Whether the child exited successfully.
    pub fn success(&self) -> bool {
        self.output.status.success()
    }

    /// Combined stdout+stderr text, for diagnostic-message assertions.
    ///
    /// The native parent renders parsed child logs to stdout at the default
    /// log level, while the engine's own diagnostics and the top-level error
    /// report stay on stderr. A caller checking only one stream for a
    /// run-outcome message is checking an implementation detail of which
    /// side produced it, not the message itself; use this instead of
    /// `output.stderr` alone.
    pub fn diagnostics(&self) -> String {
        format!(
            "{}{}",
            String::from_utf8_lossy(&self.output.stdout),
            String::from_utf8_lossy(&self.output.stderr),
        )
    }

    /// Assert success with complete child diagnostics.
    pub fn assert_success(&self) {
        assert!(
            self.success(),
            "dry-run profile failed (status {}):\nstdout:\n{}\nstderr:\n{}",
            self.output.status,
            String::from_utf8_lossy(&self.output.stdout),
            String::from_utf8_lossy(&self.output.stderr),
        );
    }
}

impl ProfileExport for Run {
    fn profile_export_records(&self) -> Vec<serde_json::Value> {
        self.artifacts.jsonl()
    }
}

/// Artifact reader rooted at one profile's temporary output directory.
#[derive(Clone, Debug)]
pub struct Artifacts {
    pub dir: PathBuf,
}

impl Artifacts {
    pub fn jsonl(&self) -> Vec<serde_json::Value> {
        self.jsonl_file("profile_export.jsonl")
    }

    pub fn raw_jsonl(&self) -> Vec<serde_json::Value> {
        self.jsonl_file("profile_export_raw.jsonl")
    }

    pub fn summary(&self) -> serde_json::Value {
        self.json_file("profile_export_aiperf.json")
    }

    pub fn native_report(&self) -> serde_json::Value {
        self.json_file("aiperf-v2.json")
    }

    pub fn metric(record: &serde_json::Value, name: &str) -> f64 {
        record["metrics"][name]["value"]
            .as_f64()
            .unwrap_or_else(|| panic!("missing numeric metric {name}: {record}"))
    }

    fn json_file(&self, name: &str) -> serde_json::Value {
        artifact_json::read_json_required(&self.dir.join(name))
    }

    fn jsonl_file(&self, name: &str) -> Vec<serde_json::Value> {
        artifact_json::read_jsonl_required(&self.dir.join(name))
    }
}

/// Run the standard deterministic dry-run profile with caller-supplied flags.
pub fn run(extra: &[&str]) -> Run {
    run_with_base_args(true, extra)
}

/// Run the standard deterministic dry-run profile, omitting the default
/// `--synthetic-input-tokens-mean/--synthetic-input-tokens-stddev` pair.
///
/// Python's `_reject_file_dataset_incompatible`
/// correctly rejects synthetic-only ISL-shaping flags alongside a FILE/PUBLIC
/// dataset (`--input-file`, `--custom-dataset-type raw_payload`, ...) as a
/// genuine, already-reviewed validation rule -- these flags are meaningless
/// once the value source is a trace/file, so Python surfaces a clear
/// error instead. `run()`'s unconditional synthetic-token defaults trip that
/// rule for any test that also sets a file dataset. Use this helper instead
/// for those tests, rather than weakening Python's validation.
pub fn run_without_synthetic_input_tokens(extra: &[&str]) -> Run {
    run_with_base_args(false, extra)
}

fn run_with_base_args(include_synthetic_input_tokens: bool, extra: &[&str]) -> Run {
    let temporary_directory = tempfile::tempdir().expect("create artifact directory");
    let artifact_directory = temporary_directory
        .path()
        .to_str()
        .expect("artifact path is UTF-8");
    let tokenizer = default_tokenizer();
    let mut args = vec![
        "profile",
        "--model",
        MODEL,
        "--endpoint-type",
        "chat",
        "--streaming",
    ];
    if !extra
        .iter()
        .any(|arg| *arg == "--tokenizer" || arg.starts_with("--tokenizer="))
    {
        args.extend(["--tokenizer", tokenizer.as_str()]);
    }
    if include_synthetic_input_tokens {
        args.extend([
            "--synthetic-input-tokens-mean",
            "20",
            "--synthetic-input-tokens-stddev",
            "0",
        ]);
    }
    args.extend([
        "--output-tokens-mean",
        "4",
        "--output-tokens-stddev",
        "0",
        "--dry-run",
        "--dry-run-clock",
        "sim",
        "--dry-run-ttft-ms",
        "10",
        "--dry-run-itl-ms",
        "2",
        "--artifact-dir",
        artifact_directory,
    ]);
    args.extend(extra.iter().copied());
    execute(
        args.into_iter().map(str::to_owned).collect(),
        temporary_directory,
    )
}

/// Run a complete Config-v2 YAML document after substituting its artifact path.
pub fn run_config(yaml: &str) -> Run {
    run_config_with_args(yaml, &[])
}

/// Run Config-v2 YAML with public profile CLI overrides.
pub fn run_config_with_args(yaml: &str, extra: &[&str]) -> Run {
    run_config_with_env(yaml, extra, &[])
}

/// Run Config-v2 with CLI overrides and child-only fixture environment.
pub fn run_config_with_env(yaml: &str, extra: &[&str], env: &[(&str, &str)]) -> Run {
    let temporary_directory = tempfile::tempdir().expect("create artifact directory");
    let artifact_directory = temporary_directory
        .path()
        .to_str()
        .expect("artifact path is UTF-8");
    let config_path = temporary_directory.path().join("benchmark.yaml");
    std::fs::write(
        &config_path,
        yaml.replace("$ARTIFACT_DIR", artifact_directory),
    )
    .expect("write dry-run config");
    let mut args = vec![
        "profile".to_string(),
        "--config".to_string(),
        config_path.display().to_string(),
    ];
    args.extend(extra.iter().map(|arg| (*arg).to_owned()));
    execute_with_env(args, temporary_directory, env)
}

/// Run a timing command built by the shared timing helper under the deterministic
/// dry-run transport. The builder supplies benchmark options; this harness adds
/// the tokenizer, synthetic input shape, dry-run model, and artifact directory.
pub fn run_timing(config: &TimingTestConfig, options: TimingCommandOptions<'_>) -> Run {
    let command = build_timing_command(config, options);
    let temporary_directory = tempfile::tempdir().expect("create artifact directory");
    let artifact_directory = temporary_directory
        .path()
        .to_str()
        .expect("artifact path is UTF-8");
    let mut args = vec!["profile".to_string()];
    args.extend(command.split_whitespace().map(str::to_owned));
    if !args
        .iter()
        .any(|arg| arg == "--tokenizer" || arg.starts_with("--tokenizer="))
    {
        args.extend(["--tokenizer".to_string(), default_tokenizer()]);
    }
    args.extend([
        "--endpoint-type".to_string(),
        "chat".to_string(),
        "--synthetic-input-tokens-mean".to_string(),
        "20".to_string(),
        "--synthetic-input-tokens-stddev".to_string(),
        "0".to_string(),
        "--output-tokens-stddev".to_string(),
        "0".to_string(),
        "--dry-run".to_string(),
        "--dry-run-clock".to_string(),
        "sim".to_string(),
        "--dry-run-ttft-ms".to_string(),
        "10".to_string(),
        "--dry-run-itl-ms".to_string(),
        "2".to_string(),
        "--artifact-dir".to_string(),
        artifact_directory.to_string(),
    ]);
    execute(args, temporary_directory)
}

fn execute(args: Vec<String>, temporary_directory: tempfile::TempDir) -> Run {
    execute_with_env(args, temporary_directory, &[])
}

fn execute_with_env(
    args: Vec<String>,
    temporary_directory: tempfile::TempDir,
    env: &[(&str, &str)],
) -> Run {
    let output = Command::new(binary())
        .args(args)
        .env("HF_HUB_OFFLINE", "1")
        .env("TRANSFORMERS_OFFLINE", "1")
        .env("PYTHONUNBUFFERED", "1")
        .env("MALLOC_ARENA_MAX", "2")
        .envs(env.iter().copied())
        .output()
        .expect("spawn aiperf --dry-run");
    let artifacts = Artifacts {
        dir: temporary_directory.path().to_path_buf(),
    };
    Run {
        output,
        artifacts,
        _temporary_directory: temporary_directory,
    }
}

/// Path to this package's `aiperf` binary under test.
///
/// Cargo supplies the exact binary it built for this integration-test target.
/// This deliberately avoids searching `target/`, which could silently select a
/// stale artifact from a different profile.
pub fn binary() -> &'static str {
    crate::native_executable::binary(env!("CARGO_BIN_EXE_aiperf"))
}

/// Run one closed protocol-v2 request through the strict native execution
/// boundary (`--execute-v2`), holding stdin open until the child exits on
/// every shipped target — the duplex contract: the child reads
/// the newline-delimited request frame without waiting for EOF and keeps
/// stdin as the post-request control stream whose EOF latches cancellation
/// (`execute_mode.rs`). Both output pipes drain concurrently, and the reap
/// is bounded.
pub fn run_execute_v2(request: &serde_json::Value) -> Output {
    run_execute_v2_with_env(request, &[])
}

/// Run a strict native request with child-only fixture environment overrides.
pub fn run_execute_v2_with_env(request: &serde_json::Value, env: &[(&str, &str)]) -> Output {
    let mut child = Command::new(binary())
        .arg("--execute-v2")
        .env("HF_HUB_OFFLINE", "1")
        .env("TRANSFORMERS_OFFLINE", "1")
        .envs(env.iter().copied())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn direct engine");
    let mut stdin = child.stdin.take().expect("direct engine stdin");
    stdin
        .write_all(
            serde_json::to_string(request)
                .expect("serialize request")
                .as_bytes(),
        )
        .and_then(|()| stdin.write_all(b"\n"))
        .and_then(|()| stdin.flush())
        .expect("write direct request");
    let mut stdout_pipe = child.stdout.take().expect("direct engine stdout");
    let stdout = std::thread::spawn(move || {
        let mut bytes = Vec::new();
        stdout_pipe
            .read_to_end(&mut bytes)
            .expect("read direct engine stdout");
        bytes
    });
    let mut stderr_pipe = child.stderr.take().expect("direct engine stderr");
    let stderr = std::thread::spawn(move || {
        let mut bytes = Vec::new();
        stderr_pipe
            .read_to_end(&mut bytes)
            .expect("read direct engine stderr");
        bytes
    });
    let status = match child
        .wait_timeout(Duration::from_secs(30))
        .expect("wait on direct engine")
    {
        Some(status) => status,
        None => {
            child.kill().expect("kill hung direct engine");
            let _ = child.wait();
            panic!("direct engine did not drain and shut down within 30 seconds");
        }
    };
    // The duplex control stream stays open through the wait on every target;
    // closing it post-terminal is the frontend's responsibility
    // (`execute_mode.rs`).
    drop(stdin);
    Output {
        status,
        stdout: stdout.join().expect("stdout reader thread"),
        stderr: stderr.join().expect("stderr reader thread"),
    }
}

/// The single `run_terminal` envelope in a direct engine's stdout event
/// stream: every nonempty line must be a well-formed event and exactly one of
/// them the terminal, so a duplicated terminal or malformed trailing output
/// fails here rather than being skipped by a lazy first-match search.
pub fn terminal_envelope(output: &Output) -> serde_json::Value {
    let stdout = String::from_utf8_lossy(&output.stdout);
    let terminals: Vec<serde_json::Value> = stdout
        .lines()
        .filter(|line| !line.is_empty())
        .map(|line| serde_json::from_str::<serde_json::Value>(line).expect("event envelope JSON"))
        .filter(|event| event["event"] == "run_terminal")
        .collect();
    assert_eq!(terminals.len(), 1, "stdout={stdout}");
    terminals.into_iter().next().expect("one terminal envelope")
}

/// Read a socket until the HTTP request head (`\r\n\r\n`) arrives, bounded so
/// a stalled peer cannot pin the accept loop. Blocking-socket read of at most
/// the head; errors (including a peer that never sends) end the wait.
fn drain_request_head(mut stream: &std::net::TcpStream) {
    use std::io::Read as _;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let mut buf = [0u8; 4096];
    let mut filled = 0;
    loop {
        match stream.read(&mut buf[filled..]) {
            Ok(0) | Err(_) => return,
            Ok(n) => {
                filled += n;
                let head = &buf[..filled];
                if filled >= buf.len() || head.windows(4).any(|w| w == b"\r\n\r\n") {
                    return;
                }
            }
        }
    }
}

/// A loopback HTTP listener that counts accepted connections and answers each
/// with `body`, so a fetch that should not have happened is observed (the
/// counter) without hanging (the immediate answer).
pub struct LoopbackFetchCounter {
    hits: Arc<AtomicUsize>,
    stop: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
    pub url: String,
}

impl LoopbackFetchCounter {
    pub fn start(body: &str) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback listener");
        let url = format!(
            "http://{}/corpus.jsonl",
            listener.local_addr().expect("listener address")
        );
        listener
            .set_nonblocking(true)
            .expect("nonblocking listener");
        let hits = Arc::new(AtomicUsize::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let thread = std::thread::spawn({
            let hits = Arc::clone(&hits);
            let stop = Arc::clone(&stop);
            let body = body.to_owned();
            move || {
                while !stop.load(Ordering::Relaxed) {
                    match listener.accept() {
                        Ok((mut stream, _)) => {
                            hits.fetch_add(1, Ordering::Relaxed);
                            // Read the request head before answering: closing
                            // with the client's request still unread RSTs the
                            // connection and can destroy the response in flight
                            // (the load-shaped ServerDisconnectedError flake).
                            drain_request_head(&stream);
                            let response = format!(
                                "HTTP/1.1 200 OK\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                                body.len(),
                                body
                            );
                            let _ = stream.write_all(response.as_bytes());
                        }
                        Err(error)
                            if matches!(
                                error.kind(),
                                std::io::ErrorKind::WouldBlock
                                    | std::io::ErrorKind::Interrupted
                                    | std::io::ErrorKind::ConnectionAborted
                            ) =>
                        {
                            // Transient (empty backlog, signal, or a peer that
                            // RST before accept) — the listener stays up.
                            std::thread::sleep(Duration::from_millis(5));
                        }
                        Err(_) => break,
                    }
                }
            }
        });
        LoopbackFetchCounter {
            hits,
            stop,
            thread: Some(thread),
            url,
        }
    }

    pub fn hits(&self) -> usize {
        self.hits.load(Ordering::Relaxed)
    }
}

impl Drop for LoopbackFetchCounter {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// One closed strict native `RunRequestV2` carrying `dataset` under the
/// shared graph-proof run shape (builtin tokenizer, dry-run transport, one
/// concurrency worker).
pub fn graph_request(
    dataset: serde_json::Value,
    artifact_dir: &Path,
    benchmark_id: &str,
) -> serde_json::Value {
    shared::direct_request(serde_json::json!({
        "protocol_version": 2,
        "run": {
            "benchmark_id": benchmark_id,
            "artifact_dir": artifact_dir,
            "cfg": {
                "models": {"items": [{"name": "mock-model"}]},
                "tokenizer": {
                    "name": "builtin",
                    "revision": "main",
                    "trust_remote_code": false,
                    "apply_chat_template": false
                },
                "endpoint": {
                    "type": "chat",
                    "urls": ["http://127.0.0.1:9"],
                    "streaming": true
                },
                "datasets": [dataset],
                "phases": [{
                    "name": "profiling",
                    "type": "concurrency",
                    "concurrency": 1,
                    "requests": 1
                }],
                "transport": {"type": "dry_run"},
                "runtime": {"workers": 1}
            }
        }
    }))
}
