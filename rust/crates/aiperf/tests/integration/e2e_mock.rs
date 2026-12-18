// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! End-to-end tests for the `aiperf` binary.
//!
//! The full run tests use the sibling `aiperf-mock-server` binary.

use crate::e2e_common as common;
use std::io::{Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

// The product executable is lease-routed; the independently Cargo-owned mock
// server is resolved from the producer profile, not the relocated snapshot.
const CARGO_AIPERF: &str = env!("CARGO_BIN_EXE_aiperf");

fn aiperf_bin() -> PathBuf {
    PathBuf::from(crate::native_executable::binary(CARGO_AIPERF))
}

fn sibling(name: &str) -> PathBuf {
    Path::new(CARGO_AIPERF).with_file_name(format!("{name}{}", std::env::consts::EXE_SUFFIX))
}

pub(crate) fn mock_server_bin() -> &'static PathBuf {
    static MOCK_SERVER: OnceLock<PathBuf> = OnceLock::new();
    MOCK_SERVER.get_or_init(|| {
        // An explicitly selected binary (the proof driver's owned, gated
        // build) always wins — it is validated and hash-pinned by its owner,
        // so no mutable sibling reuse or nested build may replace it.
        if let Some(path) = std::env::var_os("AIPERF_MOCK_RS_BIN") {
            let path = PathBuf::from(path);
            assert!(
                path.is_absolute() && path.is_file(),
                "AIPERF_MOCK_RS_BIN must name an existing absolute mock binary: {path:?}"
            );
            return path;
        }
        let mock = sibling("aiperf-mock-server");
        let target_dir = mock
            .parent()
            .and_then(Path::parent)
            .expect("Cargo target directory");
        let profile = mock
            .parent()
            .and_then(Path::file_name)
            .and_then(|name| name.to_str())
            .expect("Cargo profile directory");
        // A pre-existing sibling can be a seeded scaffold rather than this
        // source tree's server. Always let Cargo validate and rebuild it.
        let mut command = Command::new(env!("CARGO"));
        command
            .current_dir(env!("CARGO_MANIFEST_DIR"))
            .args(["build", "--locked", "-p", "aiperf-mock-server"])
            .env("CARGO_TARGET_DIR", target_dir);
        match profile {
            "debug" => {}
            "release" => {
                command.arg("--release");
            }
            profile => {
                command.args(["--profile", profile]);
            }
        }
        // Cargo injects package/manifest variables into test processes. Build
        // scripts (notably ring's) key rebuilds on their values, so the nested
        // invocation must see the same environment as its shell-launched peer.
        for (name, _) in std::env::vars_os() {
            if name.to_str().is_some_and(|name| {
                name.starts_with("CARGO_PKG_") || name.starts_with("CARGO_MANIFEST_")
            }) {
                command.env_remove(name);
            }
        }
        for name in [
            "CARGO_CRATE_NAME",
            "CARGO_BIN_NAME",
            "CARGO_PRIMARY_PACKAGE",
            "CARGO_TARGET_TMPDIR",
            "OUT_DIR",
        ] {
            command.env_remove(name);
        }
        let status = command.status().expect("build sibling aiperf-mock-server");
        assert!(
            status.success() && mock.exists(),
            "Cargo did not build sibling aiperf-mock-server at {mock:?}: {status}"
        );
        mock
    })
}

#[test]
fn unknown_subcommand_refuses_without_python_delegation() {
    // No `--help`: the oracle's cyclopts frontend recognizes `-h`/`--help`
    // anywhere ahead of the first `--` and prints the owning app's help with
    // exit 0 even for an unknown leading token
    // (`cli_help_surface::help_on_an_unknown_command_prints_root_help`). This
    // test owns the refusal arm, so it must present an unknown command with no
    // help request.
    let out = Command::new(aiperf_bin())
        .args(["definitely-not-native"])
        .env("AIPERF_PYTHON", "this-python-does-not-exist")
        .output()
        .expect("spawn aiperf");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(2));
    assert!(
        stderr.contains("unknown command `definitely-not-native`"),
        "expected an explicit refusal, got: {stderr}"
    );
    assert!(
        !stderr.contains("Python utilities"),
        "the refusal must not point at Python utilities: {stderr}"
    );
}

// Ensure assertion failures cannot leave a mock listening for later tests, and
// retain its startup output for the wait failure that otherwise hides the cause.
// Shared with the other suites of this test binary that need a live mock.
pub(crate) struct MockProcess {
    child: Child,
    output: Option<common::CapturedChildOutput>,
    /// Redacted from the retained output before it reaches a failure message.
    secrets: &'static [&'static str],
}

impl MockProcess {
    /// Spawn the mock on `127.0.0.1:0` and return the port from the
    /// announcement carrying this child's own pid. A port reserved here and
    /// released for the child to rebind could be taken in between, and then
    /// a readiness probe could reach another test's server.
    fn spawn_announced(command: &mut Command) -> (Self, u16) {
        Self::spawn_announced_redacting(command, &[])
    }

    /// [`Self::spawn_announced`], redacting `secrets` (for example the
    /// `--api-key` the mock was given) from any startup failure output.
    pub(crate) fn spawn_announced_redacting(
        command: &mut Command,
        secrets: &'static [&'static str],
    ) -> (Self, u16) {
        command.args(["--host", "127.0.0.1", "--port", "0"]);
        let (lines_tx, lines) = std::sync::mpsc::channel();
        let (child, output) =
            common::spawn_with_bounded_output_tapped(command, Some(lines_tx)).expect("spawn mock");
        let mut mock = Self {
            child,
            output: Some(output),
            secrets,
        };
        let port = mock.wait_for_announcement(&lines);
        (mock, port)
    }

    fn wait_for_announcement(&mut self, lines: &std::sync::mpsc::Receiver<String>) -> u16 {
        let pid = self.child.id();
        let deadline = Instant::now() + Duration::from_secs(30);
        loop {
            match lines.recv_timeout(Duration::from_millis(100)) {
                Ok(line) => {
                    if let Some(addr) =
                        aiperf_mock_server::listener::parse_listening_announcement(&line, pid)
                    {
                        return addr.port();
                    }
                }
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                // Stdout closed: the exit check below reports why.
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                    std::thread::sleep(Duration::from_millis(100));
                }
            }
            if let Ok(Some(status)) = self.child.try_wait() {
                panic!("mock server exited early with {status}\n{}", self.output());
            }
            if Instant::now() >= deadline {
                let _ = self.child.kill();
                let _ = self.child.wait();
                panic!(
                    "mock server did not announce a listening port in time\n{}",
                    self.output()
                );
            }
        }
    }

    fn output(&mut self) -> String {
        self.output
            .take()
            .expect("mock output is collected once")
            .finish(self.secrets)
    }
}

impl Drop for MockProcess {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// The raw stalled-profile fixture uses a hand-driven client, so it cannot use
/// `RunningProfile::finish`. Keep the same kill/reap guarantee on every unwind.
struct ProfileProcess(Child);

impl Drop for ProfileProcess {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn wait_for_profile_bounded(child: &mut Child, stderr_path: &Path) -> std::process::ExitStatus {
    let deadline = Instant::now() + common::scaled_deadline(Duration::from_secs(60));
    loop {
        if let Some(status) = child.try_wait().expect("try_wait on aiperf profile") {
            return status;
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let status = child.wait().expect("reap timed-out aiperf profile");
            panic!(
                "aiperf profile exceeded its bounded wait and was killed: {status}\n{}",
                std::fs::read_to_string(stderr_path).unwrap_or_default()
            );
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// Pins client payloads only: the mock does not persist Responses history.
#[test]
fn responses_stored_chain_failure_matrix_completes_live_chains() {
    for failed_call in [None, Some(1), Some(2), Some(3)] {
        let fixture = tempfile::tempdir().expect("fixture");
        let trace = fixture.path().join("trace.jsonl");
        let recording = fixture.path().join("requests.jsonl");
        let artifacts = fixture.path().join("artifacts");
        let rows = [
            serde_json::json!({"session_id":"s1", "assistant_responses":"live", "timestamp":0, "messages":[{"role":"user", "content":"FIRST"}], "output_length":2}),
            serde_json::json!({"session_id":"s1", "assistant_responses":"live", "delay":0, "messages":[{"role":"system", "content":"DATASET POLICY"}, {"role":"user", "content":"SECOND"}], "output_length":2}),
            serde_json::json!({"session_id":"s1", "assistant_responses":"live", "delay":0, "messages":[{"role":"user", "content":"THIRD"}], "output_length":2}),
        ];
        std::fs::write(&trace, rows.map(|row| format!("{row}\n")).concat()).unwrap();
        let mut command = Command::new(mock_server_bin());
        command.args([
            "--fast",
            "--record-requests",
            recording.to_str().unwrap(),
            "--record-request-bodies",
        ]);
        if let Some(call) = failed_call {
            command.args([
                "--fail-request",
                &call.to_string(),
                "--fail-endpoint",
                "/v1/responses",
            ]);
        }
        let (_mock, port) = MockProcess::spawn_announced(&mut command);
        let mut profile = Command::new(aiperf_bin());
        profile.args([
            "profile",
            "--model",
            "mock-model",
            "--url",
            &format!("http://127.0.0.1:{port}"),
            "--endpoint-type",
            "responses",
            "--extra-inputs",
            "store:true",
            "--use-server-token-count",
            "--system-prompt",
            "CLI POLICY",
            "--input-file",
            trace.to_str().unwrap(),
            "--custom-dataset-type",
            "mooncake_trace",
            "--request-count",
            "3",
            "--workers-max",
            "1",
            "--fixed-schedule",
            "--export-level",
            "raw",
            "--ui",
            "none",
            "--artifact-dir",
            artifacts.to_str().unwrap(),
        ]);
        let args = profile
            .get_args()
            .map(|arg| arg.to_str().unwrap().to_owned())
            .collect();
        // Standard harness supervision drains pipes and enforces a deadline,
        // then SIGINT/SIGKILL + reaping; MockProcess also cleans up on failure.
        let output =
            common::spawn_child_with_binary(&aiperf_bin(), args, &[], &[], 60, &artifacts, None)
                .finish();
        let stderr = &output.stderr;
        let read_rows = |path: &Path| -> Vec<serde_json::Value> {
            std::fs::read_to_string(path)
                .unwrap()
                .lines()
                .map(|line| serde_json::from_str(line).unwrap())
                .collect()
        };
        let bodies = read_rows(&fixture.path().join("requests.jsonl.bodies.jsonl"));
        let successes = read_rows(&recording);
        assert!(output.success(), "failure={failed_call:?}: {stderr}");
        assert!(!stderr.contains("assistant input item"), "{stderr}");
        assert_responses_chain_records(&output, failed_call);
        // Fixed-schedule replay sends exactly the three authored turns, with
        // no discarded request before FIRST.
        assert_eq!(bodies.len(), 3, "{bodies:?}");
        assert_eq!(successes.len(), if failed_call.is_some() { 2 } else { 3 });
        let mut successes = successes.iter();
        let response_ids: Vec<_> = bodies
            .iter()
            .enumerate()
            .map(|(index, row)| {
                let failed = failed_call == Some(index + 1);
                assert_eq!(row["status"], if failed { 400 } else { 200 });
                assert_eq!(row["request_body"]["store"], true);
                assert!(
                    row["request_body"]["input"]
                        .to_string()
                        .contains(["FIRST", "SECOND", "THIRD"][index])
                );
                (!failed).then(|| successes.next().unwrap()["request_id"].clone())
            })
            .collect();
        let first = &bodies[0]["request_body"];
        assert_eq!(
            first["input"],
            serde_json::json!([{"role":"user", "content":"FIRST"}])
        );
        assert!(first.get("previous_response_id").is_none());
        assert_eq!(first["instructions"], "CLI POLICY");
        let second = &bodies[1]["request_body"];
        if failed_call == Some(1) {
            assert!(second.get("previous_response_id").is_none());
            assert!(second["input"].to_string().contains("FIRST"), "{second}");
            // No chain to continue: the full history ships with `instructions`.
            assert_eq!(second["instructions"], "CLI POLICY");
        } else {
            assert_eq!(
                second["previous_response_id"],
                *response_ids[0].as_ref().unwrap()
            );
            assert!(!second["input"].to_string().contains("FIRST"), "{second}");
            // This turn's first authored item is a `system` message, so the
            // verbatim prompt merges into it instead of shipping as
            // `instructions` alongside it (two system prompts otherwise).
            assert!(second.get("instructions").is_none(), "{second}");
            assert_eq!(
                second["input"].as_array().unwrap().first(),
                Some(&serde_json::json!({
                    "role": "system",
                    "content": "CLI POLICY\n\nDATASET POLICY",
                })),
                "{second}"
            );
        }
        assert!(
            second["input"].to_string().contains("DATASET POLICY"),
            "{second}"
        );
        let third = &bodies[2]["request_body"];
        // A failed continuation retains the last good ID: when SECOND fails,
        // THIRD continues FIRST rather than resending locally retained history.
        let retained_head = if failed_call == Some(2) { 0 } else { 1 };
        assert_eq!(
            third["previous_response_id"],
            *response_ids[retained_head].as_ref().unwrap()
        );
        assert_eq!(
            third["input"],
            serde_json::json!([{"role":"user", "content":"THIRD"}])
        );
        if matches!(failed_call, Some(1 | 2)) {
            // FIRST's failure made SECOND ship full history, or SECOND's
            // failure left FIRST as the retained head. Neither stored the
            // merged system prompt in the retained chain's input items.
            assert_eq!(third["instructions"], "CLI POLICY");
        } else {
            // SECOND merged the prompt into its stored system item, so
            // resending `instructions` would duplicate it.
            assert!(third.get("instructions").is_none(), "{third}");
        }
    }
}

fn assert_responses_chain_records(output: &common::RunResult, failed_call: Option<usize>) {
    // Every physical call is an authored measured turn; call ordinals are 1-based.
    let failed_turn = failed_call.and_then(|call| call.checked_sub(1));
    let errors = usize::from(failed_turn.is_some());
    let successes = 3 - errors;
    let mut records = output.artifacts.raw_records();
    assert_eq!(
        records.len(),
        3,
        "each authored turn must have exactly one raw record: {records:?}"
    );
    records.sort_by_key(|record| record["metadata"]["turn_index"].as_u64().unwrap());
    for (index, record) in records.iter().enumerate() {
        assert_eq!(record["metadata"]["turn_index"], index, "{record}");
        assert_eq!(record["metadata"]["is_prewarm"], false, "{record}");
        assert_eq!(record["metadata"]["was_cancelled"], false, "{record}");
        if failed_turn == Some(index) {
            assert_eq!(record["status"], 400, "{record}");
            assert_eq!(record["error"]["code"], 400, "{record}");
            assert_eq!(record["error"]["type"], "Bad Request", "{record}");
            assert!(
                record["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains("Deterministic mock failure"),
                "{record}"
            );
        } else {
            assert_eq!(record["status"], 200, "{record}");
            assert!(record["error"].is_null(), "{record}");
        }
    }
    assert_eq!(
        records
            .iter()
            .filter(|record| record["error"].is_null())
            .count(),
        successes
    );
    let report = output.artifacts.json();
    assert_eq!(
        report["request_count"]["avg"].as_f64(),
        Some(successes as f64),
        "{report}"
    );
    if errors == 0 {
        assert!(
            report["error_request_count"].is_null()
                || report["error_request_count"]["avg"].as_f64() == Some(0.0),
            "{report}"
        );
    } else {
        assert_eq!(
            report["error_request_count"]["avg"].as_f64(),
            Some(1.0),
            "{report}"
        );
    }
    let native = output.artifacts.native_json();
    assert_eq!(
        native
            .pointer("/metrics/completed_request_count/series/0/stats/value")
            .and_then(serde_json::Value::as_f64),
        Some(3.0),
        "{native}"
    );
    assert_eq!(
        native
            .pointer("/metrics/request_count/series/0/stats/total")
            .and_then(serde_json::Value::as_f64),
        Some(successes as f64),
        "{native}"
    );
    let error_total = native.pointer("/metrics/error_request_count/series/0/stats/total");
    if errors == 0 {
        assert!(
            error_total.is_none() || error_total.and_then(serde_json::Value::as_f64) == Some(0.0),
            "{native}"
        );
    } else {
        assert_eq!(
            error_total.and_then(serde_json::Value::as_f64),
            Some(1.0),
            "{native}"
        );
    }
}

/// A concrete port for the run-owned content server. `aiperf profile` binds it
/// from configuration and has no bound-port announcement, so unlike the mock
/// server this stays a reserve-and-release port.
fn content_server_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral");
    listener.local_addr().expect("addr").port()
}

#[test]
fn mock_startup_failure_includes_real_child_stderr() {
    let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        MockProcess::spawn_announced(
            Command::new(mock_server_bin()).arg("--definitely-not-a-real-flag"),
        );
    }))
    .expect_err("an invalid mock flag must fail startup");
    let text = panic
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| panic.downcast_ref::<&str>().copied())
        .unwrap_or("<non-string panic>");
    assert!(text.contains("mock server exited early"), "{text}");
    assert!(text.contains("--definitely-not-a-real-flag"), "{text}");
    assert!(text.contains("unexpected argument"), "{text}");
}

#[test]
fn profile_single_run_against_mock_writes_native_report() {
    let mock = mock_server_bin();

    let out_dir = tempfile::tempdir().expect("tempdir");

    let (mut mock_child, port) =
        MockProcess::spawn_announced(Command::new(mock).args(["--fast", "--no-tokenizer"]));

    let status = Command::new(aiperf_bin())
        .args([
            "profile",
            "--model",
            "Qwen/Qwen3-0.6B",
            "--url",
            &format!("127.0.0.1:{port}"),
            "--endpoint-type",
            "chat",
            "--streaming",
            "--concurrency",
            "1",
            "--request-count",
            "5",
            "--artifact-dir",
            out_dir.path().to_str().unwrap(),
        ])
        .status()
        .expect("spawn aiperf profile");

    let _ = mock_child.child.kill();

    assert!(status.success(), "native profile run failed: {status}");
    let report = out_dir.path().join("aiperf-v2.json");
    assert!(report.exists(), "aiperf-v2.json not written at {report:?}");
    assert_report_has_records(&report);
}

#[test]
fn profile_yaml_config_against_mock_writes_native_report() {
    let mock = mock_server_bin();

    let out_dir = tempfile::tempdir().expect("tempdir");

    let (mut mock_child, port) =
        MockProcess::spawn_announced(Command::new(mock).args(["--fast", "--no-tokenizer"]));

    let config = out_dir.path().join("bench.yaml");
    std::fs::write(
        &config,
        format!(
            "schemaVersion: \"2.0\"\n\
             randomSeed: 7\n\
             benchmark:\n\
             \x20 model: Qwen/Qwen3-0.6B\n\
             \x20 endpoint:\n\
             \x20   type: chat\n\
             \x20   url: 127.0.0.1:{port}\n\
             \x20   streaming: true\n\
             \x20 dataset:\n\
             \x20   type: synthetic\n\
             \x20   prompts: {{isl: 128, osl: 32}}\n\
             \x20 gpu_telemetry: {{enabled: false}}\n\
             \x20 server_metrics: {{enabled: false}}\n\
             \x20 warmup:\n\
             \x20   type: concurrency\n\
             \x20   requests: 2\n\
             \x20   concurrency: 1\n\
             \x20 profiling:\n\
             \x20   type: concurrency\n\
             \x20   requests: 5\n\
             \x20   concurrency: 2\n\
             \x20 artifacts:\n\
             \x20   dir: {}\n",
            out_dir.path().to_str().unwrap(),
        ),
    )
    .expect("write config");

    let status = Command::new(aiperf_bin())
        .args(["profile", "--config", config.to_str().unwrap()])
        .status()
        .expect("spawn aiperf profile --config");

    let _ = mock_child.child.kill();

    assert!(status.success(), "native YAML profile run failed: {status}");
    let report = out_dir.path().join("aiperf-v2.json");
    assert!(report.exists(), "aiperf-v2.json not written at {report:?}");
    assert_report_has_records(&report);
}

#[test]
fn profile_content_server_publishes_media_and_records_fetches() {
    let mock = mock_server_bin();

    let out_dir = tempfile::tempdir().expect("tempdir");
    let content_port = content_server_port();

    let (mut mock_child, port) = MockProcess::spawn_announced(Command::new(mock).args([
        "--fast",
        "--no-tokenizer",
        "--fetch-content-urls",
    ]));

    let content_dir = out_dir.path().join("published");
    std::fs::create_dir(&content_dir).expect("create content directory");
    let config = out_dir.path().join("bench.yaml");
    std::fs::write(
        &config,
        format!(
            "schemaVersion: \"2.0\"\n\
             randomSeed: 7\n\
             benchmark:\n\
             \x20 model: Qwen/Qwen3-0.6B\n\
             \x20 endpoint:\n\
             \x20   type: chat\n\
             \x20   url: 127.0.0.1:{port}\n\
             \x20   streaming: true\n\
             \x20 dataset:\n\
             \x20   type: synthetic\n\
             \x20   prompts: {{isl: 128, osl: 32}}\n\
             \x20   images: {{batchSize: 1, width: 64, height: 64, format: png}}\n\
             \x20 gpu_telemetry: {{enabled: false}}\n\
             \x20 server_metrics: {{enabled: false}}\n\
             \x20 contentServer:\n\
             \x20   host: 127.0.0.1\n\
             \x20   port: {content_port}\n\
             \x20   contentDir: {}\n\
             \x20 profiling:\n\
             \x20   type: concurrency\n\
             \x20   requests: 3\n\
             \x20   concurrency: 1\n\
             \x20 artifacts:\n\
             \x20   dir: {}\n",
            content_dir.to_str().unwrap(),
            out_dir.path().to_str().unwrap(),
        ),
    )
    .expect("write config");

    let status = Command::new(aiperf_bin())
        .args(["profile", "--config", config.to_str().unwrap()])
        .status()
        .expect("spawn aiperf profile --config");

    let _ = mock_child.child.kill();

    assert!(
        status.success(),
        "native content-server profile run failed: {status}"
    );

    // Generated media was published to the configured content directory.
    let images = std::fs::read_dir(content_dir.join("images"))
        .expect("content server published an images directory")
        .collect::<Result<Vec<_>, _>>()
        .expect("list published images");
    assert!(
        !images.is_empty(),
        "content server published no image files"
    );

    // The mock server fetched the published URLs and the run recorded each
    // fetch joined to its originating request.
    let records_path = out_dir.path().join("media_records.jsonl");
    let records = std::fs::read_to_string(&records_path)
        .expect("media_records.jsonl written to the artifact directory");
    let mut fetched = 0usize;
    for line in records.lines() {
        let record: serde_json::Value = serde_json::from_str(line).expect("media record is JSON");
        assert!(
            record["rid"].as_str().is_some_and(|rid| !rid.is_empty()),
            "media record carries its originating request id: {line}"
        );
        assert_eq!(record["status"], 200, "media fetch succeeded: {line}");
        fetched += 1;
    }
    assert!(fetched > 0, "mock server fetched no content-server URLs");

    // The drain accounting is retained in the report: joined fetches match the
    // media_records lines, and no record was dropped or skew-clamped.
    let report_path = out_dir.path().join("aiperf-v2.json");
    let report: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(&report_path).expect("aiperf-v2.json written"),
    )
    .expect("aiperf-v2.json is JSON");
    assert_eq!(
        report["media_counters"],
        serde_json::json!({"total_fetches": fetched, "completed_fetches": fetched, "incomplete_fetches": 0, "unmatched": 0, "negative_ttmf": 0}),
        "report retains observed media-fetch drain counters"
    );
    assert!(
        report["media_metrics"]["media_fetch_count"].is_object(),
        "media-fetch distributions still present alongside the counters"
    );

    // The content-server listener is released when the run exits.
    let released = std::net::TcpListener::bind(("127.0.0.1", content_port))
        .expect("content-server listener is released when the run exits");
    drop(released);
}

/// Wait for the run-owned content server to bind, then open a tagged request
/// and read only its response head so the body transfer stays in flight. The
/// returned stream must stay alive until the profile exits: dropping it would
/// let the transfer end cleanly instead of being aborted by the drain bound.
fn open_stalled_content_request(
    content_port: u16,
    child: &mut Child,
    stderr_path: &Path,
) -> TcpStream {
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        if let Ok(Some(status)) = child.try_wait() {
            panic!(
                "aiperf profile exited before the content server bound: {status}\n{}",
                std::fs::read_to_string(stderr_path).unwrap_or_default()
            );
        }
        if TcpListener::bind(("127.0.0.1", content_port)).is_err() {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "the run-owned content server never bound port {content_port}"
        );
        std::thread::sleep(Duration::from_millis(25));
    }

    let stream =
        TcpStream::connect(("127.0.0.1", content_port)).expect("connect to the content server");
    stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .expect("set content read timeout");
    (&stream)
        .write_all(
            b"GET /content/stalled.bin?rid=stall-1&mi=0&td=0 HTTP/1.1\r\nHost: localhost\r\nConnection: keep-alive\r\n\r\n",
        )
        .expect("send the stalled content request");
    let mut response_head = Vec::new();
    let mut chunk = [0_u8; 4096];
    while !response_head.windows(4).any(|window| window == b"\r\n\r\n") {
        let read = (&stream)
            .read(&mut chunk)
            .expect("read the content response head");
        assert!(read > 0, "the content server closed before its headers");
        response_head.extend_from_slice(&chunk[..read]);
        assert!(
            response_head.len() <= 64 * 1024,
            "content response headers grew unbounded"
        );
    }
    assert!(
        response_head.starts_with(b"HTTP/1.1 200 OK"),
        "the content server must serve the stalled file: {}",
        String::from_utf8_lossy(&response_head)
    );
    stream
}

/// A stalled media fetch must not fail the profile, and its aborted transfer
/// must reach the committed evidence as an incomplete fetch: the per-fetch
/// artifact row names the terminal failure, the report carries matching
/// counters, and no completed-fetch distribution is synthesized for it.
///
/// This drives the whole production path — server ownership, sender closure,
/// finalization, artifact write, report mapping, and process exit — which a
/// test-local drain or a hand-built `RunOutcome` cannot prove.
#[test]
fn profile_content_server_stalled_media_fetch_exits_zero_with_incomplete_evidence() {
    let mock = mock_server_bin();

    let out_dir = tempfile::tempdir().expect("tempdir");
    let content_port = content_server_port();

    // A slow endpoint keeps the run alive long enough for the test to open its
    // stalled connection against the run-owned content server.
    let (_mock, port) =
        MockProcess::spawn_announced(Command::new(mock).args(["--no-tokenizer", "--ttft", "100"]));

    let content_dir = out_dir.path().join("published");
    std::fs::create_dir(&content_dir).expect("create content directory");
    // The content server serves whatever is under its root. A body far larger
    // than loopback socket buffers cannot be buffered, so the response stays
    // in flight until shutdown aborts it.
    const STALLED_BYTES: usize = 16 * 1024 * 1024;
    std::fs::write(content_dir.join("stalled.bin"), vec![0x5a; STALLED_BYTES])
        .expect("write stalled content file");

    let config = out_dir.path().join("bench.yaml");
    std::fs::write(
        &config,
        format!(
            "schemaVersion: \"2.0\"\n\
             randomSeed: 7\n\
             benchmark:\n\
             \x20 model: Qwen/Qwen3-0.6B\n\
             \x20 tokenizer: {{name: builtin}}\n\
             \x20 endpoint:\n\
             \x20   type: chat\n\
             \x20   url: 127.0.0.1:{port}\n\
             \x20   streaming: true\n\
             \x20 dataset:\n\
             \x20   type: synthetic\n\
             \x20   prompts: {{isl: 128, osl: 32}}\n\
             \x20   images: {{batchSize: 1, width: 64, height: 64, format: png}}\n\
             \x20 gpu_telemetry: {{enabled: false}}\n\
             \x20 server_metrics: {{enabled: false}}\n\
             \x20 contentServer:\n\
             \x20   host: 127.0.0.1\n\
             \x20   port: {content_port}\n\
             \x20   contentDir: {}\n\
             \x20 profiling:\n\
             \x20   type: concurrency\n\
             \x20   requests: 20\n\
             \x20   concurrency: 1\n\
             \x20 artifacts:\n\
             \x20   dir: {}\n",
            content_dir.to_str().unwrap(),
            out_dir.path().to_str().unwrap(),
        ),
    )
    .expect("write config");

    let stderr_path = out_dir.path().join("profile.stderr");
    let stderr_file = std::fs::File::create(&stderr_path).expect("create profile stderr");
    let mut profile = ProfileProcess(
        Command::new(aiperf_bin())
            .args(["profile", "--config", config.to_str().unwrap()])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::from(stderr_file))
            .spawn()
            .expect("spawn aiperf profile"),
    );

    // The stalled connection is opened as soon as the server binds and held
    // until the profile exits, so the shutdown drain has an active transfer to
    // abort.
    let stalled = open_stalled_content_request(content_port, &mut profile.0, &stderr_path);

    let status = wait_for_profile_bounded(&mut profile.0, &stderr_path);
    drop(stalled);

    assert!(
        status.success(),
        "a stalled media fetch is degraded, never a profile failure: {status}\n{}",
        std::fs::read_to_string(&stderr_path).unwrap_or_default()
    );

    // The aborted transfer is committed as an incomplete fetch, not silently
    // dropped and not indistinguishable from a completed one.
    let records_path = out_dir.path().join("media_records.jsonl");
    let records = std::fs::read_to_string(&records_path)
        .expect("media_records.jsonl written to the artifact directory");
    let rows: Vec<serde_json::Value> = records
        .lines()
        .map(|line| serde_json::from_str(line).expect("media record is JSON"))
        .collect();
    assert_eq!(rows.len(), 1, "the stalled transfer must persist its row");
    let row = &rows[0];
    assert_eq!(row["rid"], "stall-1");
    assert_eq!(row["mi"], 0);
    assert!(
        !row["completed"].as_bool().unwrap(),
        "the aborted transfer must be marked incomplete: {row}"
    );
    assert!(
        row["error"]
            .as_str()
            .is_some_and(|error| error.contains("dropped before completion")),
        "the row must name the terminal failure: {row}"
    );
    assert_eq!(row["expected_body_bytes"], STALLED_BYTES as u64);
    let bytes = row["bytes"].as_u64().unwrap();
    assert!(
        bytes < STALLED_BYTES as u64,
        "the aborted transfer records its actual partial bytes ({bytes})"
    );

    // The committed report carries the same accounting, and no completed-fetch
    // distribution is synthesized from an incomplete fetch.
    let report: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(out_dir.path().join("aiperf-v2.json"))
            .expect("aiperf-v2.json written"),
    )
    .expect("aiperf-v2.json is JSON");
    assert_eq!(
        report["media_counters"],
        serde_json::json!({
            "total_fetches": 1,
            "completed_fetches": 0,
            "incomplete_fetches": 1,
            "unmatched": 0,
            "negative_ttmf": 0,
        }),
        "the report retains the incomplete drain accounting"
    );
    assert!(
        report.get("media_metrics").is_none(),
        "an all-incomplete run commits no completed-fetch distributions: {report}"
    );

    // The content-server listener is released when the run exits.
    let released = std::net::TcpListener::bind(("127.0.0.1", content_port))
        .expect("content-server listener is released when the run exits");
    drop(released);
}

#[test]
fn profile_content_server_media_artifact_create_failure_fails_run() {
    let out_dir = tempfile::tempdir().expect("tempdir");
    let content_port = content_server_port();
    let (_mock, port) = MockProcess::spawn_announced(Command::new(mock_server_bin()).args([
        "--fast",
        "--no-tokenizer",
        "--fetch-content-urls",
    ]));

    let content_dir = out_dir.path().join("published");
    std::fs::create_dir(&content_dir).expect("create content directory");
    let blocked_records = out_dir.path().join("media_records.jsonl");
    std::fs::create_dir(&blocked_records)
        .expect("make the media artifact path uncreatable as a file");
    let config = out_dir.path().join("bench.yaml");
    std::fs::write(
        &config,
        format!(
            "schemaVersion: \"2.0\"\n\
             randomSeed: 7\n\
             benchmark:\n\
             \x20 model: Qwen/Qwen3-0.6B\n\
             \x20 endpoint:\n\
             \x20   type: chat\n\
             \x20   url: 127.0.0.1:{port}\n\
             \x20   streaming: true\n\
             \x20 dataset:\n\
             \x20   type: synthetic\n\
             \x20   prompts: {{isl: 128, osl: 32}}\n\
             \x20   images: {{batchSize: 1, width: 64, height: 64, format: png}}\n\
             \x20 gpu_telemetry: {{enabled: false}}\n\
             \x20 server_metrics: {{enabled: false}}\n\
             \x20 contentServer:\n\
             \x20   host: 127.0.0.1\n\
             \x20   port: {content_port}\n\
             \x20   contentDir: {}\n\
             \x20 profiling:\n\
             \x20   type: concurrency\n\
             \x20   requests: 1\n\
             \x20   concurrency: 1\n\
             \x20 artifacts:\n\
             \x20   dir: {}\n",
            content_dir.to_str().unwrap(),
            out_dir.path().to_str().unwrap(),
        ),
    )
    .expect("write config");

    let output = Command::new(aiperf_bin())
        .args(["profile", "--config", config.to_str().unwrap()])
        .output()
        .expect("run profile with an uncreatable media artifact");
    let diagnostics = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        !output.status.success(),
        "a run without complete media evidence must not report success: {diagnostics}"
    );
    assert!(
        diagnostics.contains("media_records.jsonl"),
        "failure must identify the incomplete media artifact: {diagnostics}"
    );
    assert!(
        !out_dir.path().join("aiperf-v2.json").exists(),
        "a failed media drain must not leave a successful run report"
    );
}

#[test]
fn profile_sweep_against_mock_writes_per_cell_reports() {
    let mock = mock_server_bin();

    let out_dir = tempfile::tempdir().expect("tempdir");
    let (mut mock_child, port) =
        MockProcess::spawn_announced(Command::new(mock).args(["--fast", "--no-tokenizer"]));

    let status = Command::new(aiperf_bin())
        .args([
            "profile",
            "--model",
            "Qwen/Qwen3-0.6B",
            "--url",
            &format!("127.0.0.1:{port}"),
            "--endpoint-type",
            "chat",
            "--streaming",
            "--concurrency",
            "2,4",
            "--request-count",
            "6",
            "--artifact-dir",
            out_dir.path().to_str().unwrap(),
        ])
        .status()
        .expect("spawn aiperf profile sweep");
    let _ = mock_child.child.kill();
    assert!(status.success(), "native sweep run failed: {status}");

    // Single-trial sweep cells land at `<artifact-dir>/<dir_name>/`; the
    // `profile_runs/trial_NNNN/` level exists only for multi-trial sweeps
    // (`--num-profile-runs` > 1), which these flags do not request.
    for dir in ["concurrency_2", "concurrency_4"] {
        let report = out_dir.path().join(dir).join("aiperf-v2.json");
        assert!(report.exists(), "missing per-cell report {report:?}");
        assert_report_has_records(&report);
    }
}

#[test]
fn profile_repeated_sweep_with_convergence_is_refused_before_dispatch() {
    // Oracle `BenchmarkPlan._check_repeated_incompatible_with_convergence`
    // refuses a repeated-order static sweep combined with adaptive trial
    // convergence at plan admission. The refusal must land before any
    // dispatch, so no mock server is needed and no artifact root is created.
    let out_dir = tempfile::tempdir().expect("tempdir");
    let artifact_dir = out_dir.path().join("artifacts");
    let output = Command::new(aiperf_bin())
        .args([
            "profile",
            "--model",
            "Qwen/Qwen3-0.6B",
            "--url",
            "127.0.0.1:1",
            "--endpoint-type",
            "chat",
            "--streaming",
            "--concurrency",
            "2,4",
            "--request-count",
            "6",
            "--num-profile-runs",
            "4",
            "--parameter-sweep-mode",
            "repeated",
            "--convergence-metric",
            "request_latency",
            "--convergence-mode",
            "cv",
            "--convergence-threshold",
            "0.9",
            "--artifact-dir",
            artifact_dir.to_str().unwrap(),
        ])
        .output()
        .expect("spawn aiperf profile repeated convergence sweep");
    assert!(
        !output.status.success(),
        "native repeated convergence sweep must be refused"
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains(
            "iteration_order='repeated' is incompatible with adaptive trial \
             convergence (multi_run.convergence). Use 'independent' instead."
        ),
        "the refusal must match the oracle verbatim: {stderr}"
    );
    assert!(
        !artifact_dir.exists(),
        "the refusal must land before any artifact side effect"
    );
}

fn assert_report_has_records(report: &Path) {
    let bytes = std::fs::read(report).expect("read report");
    let value: serde_json::Value = serde_json::from_slice(&bytes).expect("report is JSON");
    assert_eq!(value["schema_version"], serde_json::json!("2.0"));
    assert!(value.get("metrics").is_some(), "report missing metrics");
    assert!(value.get("summary").is_some(), "report missing summary");
}

#[test]
fn profile_multi_run_with_convergence_publishes_collated_aggregate() {
    let mock = mock_server_bin();

    let out_dir = tempfile::tempdir().expect("tempdir");
    // Pinned TTFT/ITL keep per-trial latency averages stable, so the two-trial
    // ceiling is reached without a load-sensitive convergence flip (see
    // `profile_repeated_sweep_with_convergence_stops_cells_early`).
    let (mut mock_child, port) = MockProcess::spawn_announced(Command::new(mock).args([
        "--no-tokenizer",
        "--ttft",
        "20",
        "--itl",
        "5",
    ]));

    let status = Command::new(aiperf_bin())
        .args([
            "profile",
            "--model",
            "Qwen/Qwen3-0.6B",
            "--url",
            &format!("127.0.0.1:{port}"),
            "--endpoint-type",
            "chat",
            "--streaming",
            "--concurrency",
            "1",
            "--request-count",
            "4",
            "--output-tokens-mean",
            "4",
            "--num-profile-runs",
            "2",
            "--convergence-metric",
            "request_latency",
            "--convergence-mode",
            "cv",
            "--convergence-threshold",
            "0.9",
            "--artifact-dir",
            out_dir.path().to_str().unwrap(),
        ])
        .status()
        .expect("spawn aiperf profile multi-run convergence");
    let _ = mock_child.child.kill();
    assert!(
        status.success(),
        "native multi-run convergence profile failed: {status}"
    );

    let aggregate_dir = out_dir.path().join("aggregate");
    assert!(
        aggregate_dir
            .join("profile_export_aiperf_aggregate.json")
            .is_file(),
        "the confidence pair is still published beside the collated artifact"
    );
    let collated: serde_json::Value = serde_json::from_slice(
        &std::fs::read(aggregate_dir.join("profile_export_aiperf_collated.json"))
            .expect("read collated aggregate"),
    )
    .expect("collated aggregate is JSON");

    assert_eq!(collated["schema_version"], "1.0.0");
    assert_eq!(collated["metadata"]["aggregation_type"], "detailed");
    assert_eq!(collated["metadata"]["num_profile_runs"], 2);
    assert_eq!(collated["metadata"]["num_successful_runs"], 2);
    assert_eq!(
        collated["metadata"]["run_labels"],
        serde_json::json!(["run_0001", "run_0002"])
    );
    let latency = &collated["metrics"]["request_latency"];
    let per_run = latency["per_run"].as_array().expect("per_run list");
    assert_eq!(per_run.len(), 2, "one contribution per successful trial");
    let pooled: u64 = per_run
        .iter()
        .map(|run| run["count"].as_u64().expect("per-run count"))
        .sum();
    assert!(pooled > 0, "the collated population must carry requests");
    assert_eq!(
        latency["combined"]["count"].as_u64(),
        Some(pooled),
        "combined count pools every per-run value"
    );
    assert!(
        latency["combined"]["p99"].as_f64().is_some(),
        "combined percentiles are finite numbers"
    );
}

/// Distinctive prefix of the cache-reporting hint. The byte-exact
/// constant is pinned by `aiperf_core::model::metrics::cache_hint` unit tests and the
/// console golden; these black-box runs assert on the stable prefix.
const CACHE_HINT_PREFIX: &str = "Token usage is reported but no prompt-cache read tokens were seen";

#[test]
fn profile_against_cache_reporting_mock_emits_no_hint() {
    // The mock always reports `usage.prompt_tokens_details.cached_tokens`
    // (the oracle's fabricated 30-60% hit share by default — see mock-server
    // tokens.rs `create_usage` parity), and a reported value counts as
    // reported under the cache-hint predicate regardless of its value. So a
    // default-mock run is the hint-NEGATIVE lock: neither the mid-run warning
    // nor the end-of-run console panel may appear. The hint-positive
    // direction needs a server that omits cache-read detail entirely
    // (the mock's `--cache-reporting off` expresses it, but this test pins
    // the default); `protocol_v2_duplex.rs`'s
    // `execute_warns_once_and_exports_panel_when_usage_omits_cache_reads`
    // covers it with an inline SSE stub.
    let mock = mock_server_bin();

    let out_dir = tempfile::tempdir().expect("tempdir");

    let (mut mock_child, port) =
        MockProcess::spawn_announced(Command::new(mock).args(["--fast", "--no-tokenizer"]));

    let out = Command::new(aiperf_bin())
        .args([
            "profile",
            "--model",
            "Qwen/Qwen3-0.6B",
            "--url",
            &format!("127.0.0.1:{port}"),
            "--endpoint-type",
            "chat",
            "--streaming",
            "--concurrency",
            "1",
            "--request-count",
            "3",
            "--artifact-dir",
            out_dir.path().to_str().unwrap(),
        ])
        .output()
        .expect("spawn aiperf profile");
    let _ = mock_child.child.kill();

    assert!(
        out.status.success(),
        "native profile run failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        !stderr.contains(CACHE_HINT_PREFIX),
        "a reported zero cache-read count must not trigger the mid-run hint: {stderr}"
    );
    let console = std::fs::read_to_string(out_dir.path().join("profile_export_console.txt"))
        .expect("console artifact written");
    assert!(
        !console.contains("Token usage is reported but no prompt-cache read tokens were seen"),
        "a reported zero cache-read count must not trigger the hint line: {console}"
    );
}

#[test]
fn profile_ui_none_keeps_plain_forwarding_and_console_echo() {
    // `--ui none` opts out of terminal rows only: child stderr is still
    // forwarded verbatim, the run succeeds and writes its report, and the
    // post-run console echo still prints (the oracle runs console exporters
    // under every ui_type).
    let mock = mock_server_bin();

    let out_dir = tempfile::tempdir().expect("tempdir");

    let (mut mock_child, port) =
        MockProcess::spawn_announced(Command::new(mock).args(["--fast", "--no-tokenizer"]));

    let out = Command::new(aiperf_bin())
        .args([
            "profile",
            "--model",
            "Qwen/Qwen3-0.6B",
            "--url",
            &format!("127.0.0.1:{port}"),
            "--endpoint-type",
            "chat",
            "--streaming",
            "--concurrency",
            "1",
            "--request-count",
            "3",
            "--ui",
            "none",
            "--artifact-dir",
            out_dir.path().to_str().unwrap(),
            "--log-level",
            "debug",
        ])
        .output()
        .expect("spawn aiperf profile --ui none");
    let _ = mock_child.child.kill();

    assert!(
        out.status.success(),
        "native profile --ui none run failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_report_has_records(&out_dir.path().join("aiperf-v2.json"));

    // The engine's debug planning marker must survive child-stdout forwarding.
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("record retention path selected"),
        "--ui none must keep child debug-log forwarding on stdout: {stdout}"
    );
    assert!(
        stdout.contains("CLI Command:") && stdout.contains("Log File:"),
        "--ui none must keep the post-run console summary: {stdout}"
    );
}

/// A listener that accepts the request, sends one streaming frame, and then
/// stops writing while keeping the connection open — the wedged-endpoint shape
/// the read-idle deadline exists for.
///
/// Every accepted connection is served the same way, so a retried request
/// cannot accidentally complete. The server is stopped on drop.
struct WedgedEndpoint {
    port: u16,
    stop: Arc<AtomicBool>,
    accept: Option<std::thread::JoinHandle<()>>,
}

impl WedgedEndpoint {
    fn start() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind wedged endpoint");
        listener
            .set_nonblocking(true)
            .expect("nonblocking wedged endpoint");
        let port = listener
            .local_addr()
            .expect("wedged endpoint address")
            .port();
        let stop = Arc::new(AtomicBool::new(false));
        let accept_stop = stop.clone();
        let accept = std::thread::spawn(move || {
            while !accept_stop.load(Ordering::SeqCst) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        let handler_stop = accept_stop.clone();
                        std::thread::spawn(move || serve_wedged(stream, &handler_stop));
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => return,
                }
            }
        });
        Self {
            port,
            stop,
            accept: Some(accept),
        }
    }
}

impl Drop for WedgedEndpoint {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(accept) = self.accept.take() {
            let _ = accept.join();
        }
    }
}

/// Read one request (headers plus its declared body), emit a single SSE frame,
/// then hold the connection open without writing another byte.
fn serve_wedged(mut stream: TcpStream, stop: &AtomicBool) {
    stream.set_nonblocking(false).ok();
    stream.set_read_timeout(Some(Duration::from_secs(5))).ok();
    let mut request = Vec::new();
    let mut scratch = [0_u8; 4096];
    let header_end = loop {
        match stream.read(&mut scratch) {
            Ok(0) | Err(_) => return,
            Ok(size) => request.extend_from_slice(&scratch[..size]),
        }
        if let Some(offset) = request.windows(4).position(|window| window == b"\r\n\r\n") {
            break offset + 4;
        }
    };
    // Drain the declared body so the client's write completes; only the
    // response is wedged.
    let headers = String::from_utf8_lossy(&request[..header_end]).into_owned();
    let body_len: usize = headers
        .lines()
        .find_map(|line| {
            let (name, value) = line.split_once(':')?;
            name.eq_ignore_ascii_case("content-length")
                .then(|| value.trim().parse().ok())?
        })
        .unwrap_or(0);
    while request.len() < header_end + body_len {
        match stream.read(&mut scratch) {
            Ok(0) | Err(_) => return,
            Ok(size) => request.extend_from_slice(&scratch[..size]),
        }
    }

    let frame = "data: {\"id\":\"wedged\",\"object\":\"chat.completion.chunk\",\
                 \"model\":\"mock-model\",\"choices\":[{\"index\":0,\
                 \"delta\":{\"content\":\"x\"}}]}\n\n";
    let mut reply = String::from(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\
         Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n",
    );
    reply.push_str(&format!("{:x}\r\n{frame}\r\n", frame.len()));
    if stream.write_all(reply.as_bytes()).is_err() || stream.flush().is_err() {
        return;
    }
    // The chunked body is never terminated: the server is wedged mid-stream.
    while !stop.load(Ordering::SeqCst) {
        std::thread::sleep(Duration::from_millis(5));
    }
    let _ = stream.shutdown(Shutdown::Both);
}

/// The headline acceptance claim for the read-idle deadline: a server that
/// accepts the request and then goes silent mid-stream must fail the run at the
/// authored bound with the named read-idle diagnostic and the documented
/// runtime-failure exit code (`docs/rust/reference/cli-exit-codes.md`: `1`) — not
/// hang, not wait out the six-hour total deadline, and not surface a generic
/// transport error.
///
/// `--read-idle-timeout-seconds 1` keeps the proof bounded; the default has no
/// read-idle deadline. The harness deadline is the "not a hang" bound: a run
/// that never returns is escalated and labelled with
/// `AIPERF_E2E_HARNESS_TIMEOUT`, which the assertions below reject.
#[test]
fn profile_against_wedged_stream_fails_with_the_read_idle_diagnostic() {
    let endpoint = WedgedEndpoint::start();
    let out_dir = tempfile::tempdir().expect("tempdir");
    let artifact_dir = out_dir.path().to_str().expect("UTF-8 artifact path");
    let url = format!("127.0.0.1:{}", endpoint.port);
    let args: Vec<String> = [
        "profile",
        "--model",
        "mock-model",
        "--tokenizer",
        "builtin",
        "--url",
        &url,
        "--endpoint-type",
        "chat",
        "--streaming",
        "--concurrency",
        "1",
        "--workers-max",
        "1",
        "--request-count",
        "1",
        "--read-idle-timeout-seconds",
        "1",
        "--wait-for-model-timeout",
        "0",
        "--no-server-metrics",
        "--no-gpu-telemetry",
        "--ui",
        "none",
        "--artifact-dir",
        artifact_dir,
    ]
    .map(str::to_owned)
    .to_vec();

    let output =
        common::spawn_child_with_binary(&aiperf_bin(), args, &[], &[], 30, out_dir.path(), None)
            .finish();
    drop(endpoint);

    let transcript = output.output();
    assert!(
        !transcript.contains("AIPERF_E2E_HARNESS_TIMEOUT"),
        "the run must terminate at the read-idle bound, not the harness deadline: {transcript}"
    );
    assert_eq!(
        output.exit_code, 1,
        "a failed profile run exits the documented runtime-failure code: {transcript}"
    );
    assert!(
        transcript.contains("All 1 inference request(s) failed"),
        "the run must fail as an outcome, not as a usage error: {transcript}"
    );

    let records = output.artifacts.jsonl();
    assert_eq!(
        records.len(),
        1,
        "one authored request must produce exactly one record: {records:?}"
    );
    let message = records[0]["error"]["message"].as_str().unwrap_or_else(|| {
        panic!(
            "the failed record must carry its diagnostic: {}",
            records[0]
        )
    });
    assert!(
        message.contains("response read idle timeout after 1 s"),
        "the diagnostic must name the authored bound in seconds: {message}"
    );
    assert!(
        message.contains("no bytes moved on the connection")
            && message.contains("--read-idle-timeout-seconds"),
        "the diagnostic must name the condition and the escape hatch: {message}"
    );
    assert!(
        !message.contains("request timeout after") && !message.contains("TimeoutError()"),
        "the read-idle failure must not be renamed to the total-deadline message: {message}"
    );

    // All-failed runs retain native diagnostics but skip the final summary.
    assert!(
        !output
            .artifacts
            .dir
            .join("profile_export_aiperf.json")
            .exists(),
        "an all-failed run must not publish a successful summary"
    );
    let report = output.artifacts.native_json();
    // A zero-count metric may be omitted; either way no success is counted.
    let requests = &report["metrics"]["request_count"];
    assert!(
        requests.is_null() || requests["series"][0]["stats"]["total"].as_f64() == Some(0.0),
        "no successful response may be counted: {report}"
    );
    assert_eq!(
        report["metrics"]["error_request_count"]["series"][0]["stats"]["total"].as_f64(),
        Some(1.0),
        "{report}"
    );
}
