// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Opt-in interoperability coverage against upstream `sgl-project/sglang` `main`.
//!
//! This test is intentionally ignored. The companion
//! `run-sglang-runtime-v1-official.sh` runner resolves current upstream
//! `main` (or `AIPERF_SGLANG_RUNTIME_V1_REVISION`), verifies the runtime.v1 proto
//! digest, launches both server-wide output modes, and supplies the process
//! provenance independently checked here.

use crate::common;

use aiperf_core::grpc_protocols::sglang::UPSTREAM_PROTO_SHA256;
use common::{ArtifactReader, exec_binary};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::process::Command;

const SGLANG_ORIGIN_HTTPS: &str = "https://github.com/sgl-project/sglang.git";
const SGLANG_ORIGIN_SSH: &str = "git@github.com:sgl-project/sglang.git";
const SGLANG_PROTO_PATH: &str = "proto/sglang/runtime/v1/sglang.proto";
const GENERATED_TOKENS: i64 = 8;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum OutputMode {
    Cumulative,
    Incremental,
}

impl OutputMode {
    fn from_env() -> Self {
        match required_env("AIPERF_SGLANG_RUNTIME_V1_OUTPUT_MODE").as_str() {
            "cumulative" => Self::Cumulative,
            "incremental" => Self::Incremental,
            value => panic!(
                "AIPERF_SGLANG_RUNTIME_V1_OUTPUT_MODE must be cumulative or incremental, got {value:?}"
            ),
        }
    }

    const fn as_str(self) -> &'static str {
        match self {
            Self::Cumulative => "cumulative",
            Self::Incremental => "incremental",
        }
    }
}

struct OfficialServer {
    url: String,
    model: String,
    input_ids: Vec<u32>,
    mode: OutputMode,
}

impl OfficialServer {
    fn from_verified_process() -> Self {
        let source = canonical(required_env("AIPERF_SGLANG_RUNTIME_V1_SOURCE"));
        verify_checkout(&source);

        let pid = required_env("AIPERF_SGLANG_RUNTIME_V1_SERVER_PID")
            .parse::<u32>()
            .expect("AIPERF_SGLANG_RUNTIME_V1_SERVER_PID must be an unsigned integer");
        let url = required_env("AIPERF_SGLANG_RUNTIME_V1_URL");
        let model = required_env("AIPERF_SGLANG_RUNTIME_V1_MODEL");
        let mode = OutputMode::from_env();
        verify_server_process(pid, &source, &url, &model, mode);

        let input_ids = required_env("AIPERF_SGLANG_RUNTIME_V1_INPUT_IDS")
            .split(',')
            .map(|value| {
                value.trim().parse::<u32>().unwrap_or_else(|error| {
                    panic!(
                        "invalid token ID {value:?} in AIPERF_SGLANG_RUNTIME_V1_INPUT_IDS: {error}"
                    )
                })
            })
            .collect::<Vec<_>>();
        assert!(
            !input_ids.is_empty(),
            "AIPERF_SGLANG_RUNTIME_V1_INPUT_IDS must contain at least one token ID"
        );

        Self {
            url,
            model,
            input_ids,
            mode,
        }
    }
}

fn required_env(name: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| {
        panic!("{name} is required; use tools/run-sglang-runtime-v1-official.sh")
    })
}

fn canonical(path: impl AsRef<Path>) -> PathBuf {
    std::fs::canonicalize(path.as_ref())
        .unwrap_or_else(|error| panic!("canonicalize {}: {error}", path.as_ref().display()))
}

fn command_stdout(command: &mut Command, description: &str) -> String {
    let output = command
        .output()
        .unwrap_or_else(|error| panic!("run {description}: {error}"));
    assert!(
        output.status.success(),
        "{description} failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout)
        .unwrap_or_else(|error| panic!("{description} produced non-UTF-8 output: {error}"))
        .trim()
        .to_owned()
}

fn verify_checkout(source: &Path) {
    let revision = command_stdout(
        Command::new("git")
            .arg("-C")
            .arg(source)
            .args(["rev-parse", "HEAD"]),
        "git rev-parse HEAD",
    );
    assert_eq!(
        revision,
        required_env("AIPERF_SGLANG_RUNTIME_V1_REVISION"),
        "official integration server is not the revision the runner resolved"
    );

    let origin = command_stdout(
        Command::new("git")
            .arg("-C")
            .arg(source)
            .args(["remote", "get-url", "origin"]),
        "git remote get-url origin",
    );
    assert!(
        matches!(origin.as_str(), SGLANG_ORIGIN_HTTPS | SGLANG_ORIGIN_SSH),
        "SGLang source must use the upstream origin, got {origin:?}"
    );

    let status = command_stdout(
        Command::new("git").arg("-C").arg(source).args([
            "status",
            "--porcelain",
            "--untracked-files=all",
        ]),
        "git status --porcelain",
    );
    assert!(
        status.is_empty(),
        "SGLang checkout must be clean, got:\n{status}"
    );

    let proto = std::fs::read(source.join(SGLANG_PROTO_PATH)).unwrap_or_else(|error| {
        panic!(
            "read SGLang runtime.v1 proto {}: {error}",
            source.join(SGLANG_PROTO_PATH).display()
        )
    });
    let digest = format!("{:x}", Sha256::digest(&proto));
    assert_eq!(
        digest,
        required_env("AIPERF_SGLANG_RUNTIME_V1_PROTO_SHA256"),
        "runner-reported runtime.v1 proto digest does not match the checkout"
    );
    assert_eq!(
        digest, UPSTREAM_PROTO_SHA256,
        "upstream runtime.v1 proto changed; update the checked-in DTOs and pin together"
    );
}

#[cfg(target_os = "linux")]
fn verify_server_process(pid: u32, source: &Path, url: &str, model: &str, mode: OutputMode) {
    let proc_dir = PathBuf::from(format!("/proc/{pid}"));
    assert!(
        proc_dir.is_dir(),
        "official SGLang server PID {pid} is not alive"
    );
    assert_eq!(
        canonical(proc_dir.join("cwd")),
        source,
        "official SGLang server cwd"
    );

    let cmdline = std::fs::read(proc_dir.join("cmdline"))
        .unwrap_or_else(|error| panic!("read SGLang server cmdline for PID {pid}: {error}"));
    let args = cmdline
        .split(|byte| *byte == 0)
        .filter(|arg| !arg.is_empty())
        .map(|arg| String::from_utf8_lossy(arg).into_owned())
        .collect::<Vec<_>>();
    assert!(
        args.windows(2)
            .any(|pair| pair == ["-m", "sglang.launch_server"]),
        "PID {pid} is not `python -m sglang.launch_server`: {args:?}"
    );
    assert_argument_pair(&args, "--model-path", model);
    assert_argument_pair(&args, "--grpc-port", grpc_port(url));
    assert_argument_pair(&args, "--stream-interval", "1");
    assert_eq!(
        args.iter()
            .any(|arg| arg == "--incremental-streaming-output"),
        mode == OutputMode::Incremental,
        "server incremental-output flag does not match {} mode: {args:?}",
        mode.as_str()
    );
    let environ = std::fs::read(proc_dir.join("environ"))
        .unwrap_or_else(|error| panic!("read SGLang server environment for PID {pid}: {error}"));
    let python_path = environ
        .split(|byte| *byte == 0)
        .find_map(|entry| entry.strip_prefix(b"PYTHONPATH="))
        .map(|value| String::from_utf8_lossy(value).into_owned())
        .unwrap_or_else(|| panic!("PID {pid} has no PYTHONPATH provenance"));
    let expected_python = canonical(source.join("python"));
    assert!(
        python_path
            .split(':')
            .any(|entry| canonical(entry) == expected_python),
        "PID {pid} PYTHONPATH does not contain {}: {python_path:?}",
        expected_python.display()
    );
    // The runtime.v1 gRPC frontend is started by `--grpc-port` alone; the
    // runner must not set SGLANG_RUST_SERVER, which selects upstream's newer
    // `sglang.api.v1` Rust frontend and would fail every runtime.v1 method with
    // UNIMPLEMENTED (observed against the upstream nightly image). Upstream
    // treats `true`, `1`, `yes` and `y` as on, so any assignment is rejected.
    assert!(
        !environ
            .split(|byte| *byte == 0)
            .any(|entry| entry.starts_with(b"SGLANG_RUST_SERVER=")),
        "PID {pid} must not enable the `sglang.api.v1` Rust frontend"
    );
}

#[cfg(not(target_os = "linux"))]
fn verify_server_process(_: u32, _: &Path, _: &str, _: &str, _: OutputMode) {
    panic!("official SGLang process-provenance verification requires Linux /proc")
}

#[cfg(target_os = "linux")]
fn contains_argument_pair(args: &[String], flag: &str, expected: &str) -> bool {
    args.windows(2)
        .any(|pair| pair[0] == flag && pair[1] == expected)
}

#[cfg(target_os = "linux")]
fn assert_argument_pair(args: &[String], flag: &str, expected: impl AsRef<str>) {
    let expected = expected.as_ref();
    assert!(
        contains_argument_pair(args, flag, expected),
        "server command is missing {flag} {expected:?}: {args:?}"
    );
}

#[cfg(target_os = "linux")]
fn grpc_port(url: &str) -> &str {
    url.strip_prefix("grpc://127.0.0.1:")
        .unwrap_or_else(|| panic!("official runner must provide a loopback grpc URL, got {url:?}"))
}

// Wire behavior is covered only through the profile runs below, which exercise
// endpoint-owned byte lowering through the production sink.

fn native_profile_config(server: &OfficialServer, endpoint_id: &str) -> String {
    let record = match endpoint_id {
        "sglang_runtime_v1_generate" => json!({
            "raw_token_ids": server.input_ids,
            "output_length": GENERATED_TOKENS,
        }),
        "sglang_runtime_v1_text_generate" => json!({
            "text": "Write eight short words about GPU inference.",
            "output_length": GENERATED_TOKENS,
        }),
        unexpected => panic!("unexpected official SGLang endpoint {unexpected:?}"),
    };
    serde_yaml::to_string(&json!({
        "schemaVersion": "2.0",
        "benchmark": {
            "models": [server.model],
            "endpoint": {
                "urls": [server.url],
                "type": endpoint_id,
                "streaming": true,
                "waitForModelTimeout": 600.0,
                "waitForModelInterval": 0.1,
                "extra": {
                    "stream_output_mode": server.mode.as_str(),
                    "sampling_params": {
                        "temperature": 0.0,
                        "min_new_tokens": GENERATED_TOKENS,
                        "ignore_eos": true,
                        "seed": 1234,
                    },
                },
            },
            "dataset": {
                "type": "file",
                "format": "single_turn",
                "sampling": "sequential",
                "records": [record],
            },
            "phases": [{
                "name": "profiling",
                "type": "concurrency",
                "requests": 1,
                "concurrency": 1,
            }],
            "gpuTelemetry": {"enabled": false},
            "serverMetrics": {"enabled": false},
            "transport": {"type": "grpc"},
            "runtime": {"ui": "none"},
        },
    }))
    .expect("serialize native SGLang profile config")
}

fn assert_native_terminal_framing(endpoint_id: &str, record: &Value) {
    assert_eq!(
        record["status"], 200,
        "{endpoint_id}: native sink did not complete successfully: {record:#}"
    );
    assert!(
        record["error"].is_null(),
        "{endpoint_id}: native sink recorded an error: {record:#}"
    );
    let responses = record["responses"]
        .as_array()
        .unwrap_or_else(|| panic!("{endpoint_id}: raw record has no responses: {record:#}"));
    assert!(
        !responses.is_empty(),
        "{endpoint_id}: native sink retained no response frames"
    );
    let decoded = responses
        .iter()
        .map(|response| {
            let text = response["text"].as_str().unwrap_or_else(|| {
                panic!("{endpoint_id}: raw gRPC response is not JSON text: {response:#}")
            });
            serde_json::from_str::<Value>(text).unwrap_or_else(|error| {
                panic!("{endpoint_id}: decode raw gRPC response {text:?}: {error}")
            })
        })
        .collect::<Vec<_>>();
    let terminal_indices = decoded
        .iter()
        .enumerate()
        .filter_map(|(index, response)| {
            response["finished"]
                .as_bool()
                .is_some_and(|finished| finished)
                .then_some(index)
        })
        .collect::<Vec<_>>();
    assert_eq!(
        terminal_indices,
        vec![decoded.len() - 1],
        "{endpoint_id}: production sink raw record must retain exactly one final terminal frame: {decoded:#?}"
    );
}

fn exercise_native_profile(server: &OfficialServer, endpoint_id: &str) {
    let temporary = tempfile::tempdir().expect("create native-profile temporary directory");
    let config_path = temporary.path().join("sglang-runtime-v1.yaml");
    let artifact_dir = temporary.path().join("artifacts");
    std::fs::create_dir(&artifact_dir).expect("create native-profile artifact directory");
    std::fs::write(&config_path, native_profile_config(server, endpoint_id))
        .expect("write native SGLang profile config");

    let output = Command::new(exec_binary())
        .args([
            "profile",
            "--config",
            config_path
                .to_str()
                .expect("native-profile config path is UTF-8"),
            "--artifact-dir",
            artifact_dir
                .to_str()
                .expect("native-profile artifact path is UTF-8"),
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
        .unwrap_or_else(|error| panic!("run native profile for {endpoint_id}: {error}"));
    assert!(
        output.status.success(),
        "native profile for {endpoint_id} failed ({}):\nstdout:\n{}\nstderr:\n{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );

    let artifacts = ArtifactReader { dir: artifact_dir };
    assert_eq!(
        artifacts.request_count(),
        1.0,
        "{endpoint_id}: production runtime did not complete exactly one request"
    );
    let report = artifacts.json();
    for metric in ["time_to_first_token", "inter_token_latency"] {
        let average = report[metric]["avg"].as_f64().unwrap_or_else(|| {
            panic!("{endpoint_id}: production NativeMetricsObserver omitted {metric}: {report:#}")
        });
        assert!(
            average.is_finite() && average > 0.0,
            "{endpoint_id}: production {metric} must be finite and positive, got {average}"
        );
    }
    let raw = artifacts.raw_records();
    assert_eq!(
        raw.len(),
        1,
        "{endpoint_id}: production sink must emit one raw request record"
    );
    assert_native_terminal_framing(endpoint_id, &raw[0]);
}

#[tokio::test(flavor = "current_thread")]
#[ignore = "requires upstream SGLang main and runtime dependencies; use the companion runner"]
async fn official_sglang_runtime_v1_contract() {
    let server = OfficialServer::from_verified_process();
    // The production profile path exercises endpoint-owned byte lowering,
    // generic wire dispatch, sink reduction, NativeMetricsObserver, and raw
    // export against upstream SGLang main.
    exercise_native_profile(&server, "sglang_runtime_v1_generate");
    exercise_native_profile(&server, "sglang_runtime_v1_text_generate");
}
