// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Duplex protocol-v2 session contract tests: incremental multi-line stdout,
//! open stdin for `ControlV2` after the initial request, and terminal/exit
//! agreement.
//!
//! `spawn_engine_duplex`/`write_request_frame`/`write_control_frame`/
//! `read_all_stdout_lines_until_terminal` mirror `protocol_v2_stdio.rs`'s own
//! process-spawn helper (`Command::new(crate::native_executable::binary(env!("CARGO_BIN_EXE_aiperf")))`
//! piping stdin/stdout/stderr), extended for a session that stays open past
//! the first frame instead of closing stdin immediately.

#[cfg(feature = "distributed")]
use std::collections::BTreeSet;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;
#[cfg(all(feature = "distributed", debug_assertions))]
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
use std::time::Duration;
#[cfg(feature = "distributed")]
use std::time::Instant;

use serde_json::{Value, json};
use wait_timeout::ChildExt;

use crate::common;

// Real worker-group startup and deliberately stalled stdout both consume
// process/thread capacity; isolate their timing assertions within this target.
#[cfg(any(feature = "distributed", target_os = "linux"))]
static HEAVY_PROCESS_GATE: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Test-side budget for distributed-controller startup, event-stream, and
/// mock-server windows. The controller's own cancel path can legally stay
/// silent for its route deadline (10s) + ack deadline (12s) + process-shutdown
/// escalation (5s) + partial-report drain (15s) + the worker-group
/// finalization barrier (30s default) before the terminal envelope, and the
/// nightly runner stacks loaded debug-process startup on top — a test bound
/// below that sum can only false-fire on a healthy controller.
#[cfg(feature = "distributed")]
const CONTROLLER_EVENT_BUDGET: Duration = Duration::from_secs(90);

/// [`CONTROLLER_EVENT_BUDGET`] under the CI load multiplier,
/// `AIPERF_E2E_DEADLINE_SCALE` (default 1) — the e2e lane's shared contract,
/// parsed once by its owner. Only upper bounds on waiting go through it;
/// assertions about elapsed time never do.
#[cfg(feature = "distributed")]
fn controller_event_budget() -> Duration {
    crate::e2e_common::scaled_deadline(CONTROLLER_EVENT_BUDGET)
}

fn binary() -> &'static str {
    crate::native_executable::binary(env!("CARGO_BIN_EXE_aiperf"))
}

fn spawn_engine_duplex(args: &[&str]) -> Child {
    Command::new(binary())
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn aiperf")
}

/// Like [`spawn_engine_duplex`], but with extra environment variables set on
/// the child -- used by the stalled-writer test below to set the test-only
/// `AIPERF_TEST_EVENT_WRITE_DEADLINE_MS` override.
#[cfg(target_os = "linux")]
fn spawn_engine_duplex_with_env(args: &[&str], envs: &[(&str, &str)]) -> Child {
    let mut command = Command::new(binary());
    command.args(args);
    for (key, value) in envs {
        command.env(key, value);
    }
    command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn aiperf")
}

/// Shrinks the OS pipe buffer backing `child`'s stdout down to one page (the
/// kernel's minimum for an unprivileged `F_SETPIPE_SZ` caller), so the
/// stalled-writer test only needs a handful of unread frames -- not a full
/// default 64KB buffer's worth -- before a write genuinely blocks. A pipe's
/// buffer is one shared kernel object between both ends, so resizing it via
/// the parent's read-end fd also resizes it for the child's write end.
#[cfg(target_os = "linux")]
fn shrink_stdout_pipe_buffer(child: &Child) {
    use std::os::unix::io::AsRawFd;
    let fd = child
        .stdout
        .as_ref()
        .expect("child stdout is piped")
        .as_raw_fd();
    // SAFETY: `fd` is a valid, open file descriptor owned by `child.stdout`
    // for the duration of this call; `fcntl(F_SETPIPE_SZ)` only mutates the
    // kernel's buffer allocation for the underlying pipe object and takes no
    // pointer arguments that could be misused.
    let result = unsafe { libc::fcntl(fd, libc::F_SETPIPE_SZ, 4096) };
    assert!(
        result >= 0,
        "fcntl(F_SETPIPE_SZ) failed: {}",
        std::io::Error::last_os_error()
    );
}

/// Writes `count` redundant `cancel` control frames to `child`'s stdin in
/// one shot. Each one is independently valid and unconditionally queues its
/// own `control_result` reliable event in the real engine (see
/// `control_reader::run_control_loop`, which never deduplicates), so this is
/// a fast, purely wire-level way to produce many small stdout frames without
/// depending on the benchmark's own execution generating them.
#[cfg(target_os = "linux")]
fn write_many_control_frames(child: &mut Child, count: usize) {
    let mut buffer = String::new();
    for index in 0..count {
        let frame = json!({
            "protocol_version": 2,
            "command_id": format!("flood-{index}"),
            "command": {"type": "cancel"},
        });
        buffer.push_str(&serde_json::to_string(&frame).expect("serialize control frame"));
        buffer.push('\n');
    }
    child
        .stdin
        .as_mut()
        .expect("child stdin is piped")
        .write_all(buffer.as_bytes())
        .expect("write control frame flood");
}

fn write_request_frame(child: &mut Child, request: &Value) {
    let mut line = serde_json::to_string(request).expect("serialize request");
    line.push('\n');
    child
        .stdin
        .as_mut()
        .expect("child stdin is piped")
        .write_all(line.as_bytes())
        .expect("write request frame");
}

fn write_control_frame(child: &mut Child, command_id: &str, command_type: &str) {
    let frame = json!({
        "protocol_version": 2,
        "command_id": command_id,
        "command": {"type": command_type},
    });
    let mut line = serde_json::to_string(&frame).expect("serialize control frame");
    line.push('\n');
    child
        .stdin
        .as_mut()
        .expect("child stdin is piped")
        .write_all(line.as_bytes())
        .expect("write control frame");
}

/// Read stdout lines until one decodes as a `run_terminal` event (inclusive),
/// or the process closes stdout without ever emitting one.
fn read_all_stdout_lines_until_terminal(child: &mut Child) -> Vec<String> {
    let stdout = child.stdout.take().expect("child stdout is piped");
    let mut reader = BufReader::new(stdout);
    let mut lines = Vec::new();
    loop {
        let mut line = String::new();
        let read = reader.read_line(&mut line).expect("read stdout line");
        if read == 0 {
            break;
        }
        let trimmed = line.trim_end_matches('\n').to_string();
        if trimmed.is_empty() {
            continue;
        }
        let is_terminal = serde_json::from_str::<Value>(&trimmed)
            .ok()
            .is_some_and(|value| value["event"] == "run_terminal");
        lines.push(trimmed);
        if is_terminal {
            break;
        }
    }
    lines
}

/// Read every stdout line until the process closes stdout (normally at
/// exit), regardless of whether a `run_terminal` event ever appears. Used by
/// the malformed-control-frame test, where the engine is expected to fail
/// closed with no terminal event at all.
fn read_all_stdout_lines(child: &mut Child) -> Vec<String> {
    let stdout = child.stdout.take().expect("child stdout is piped");
    let mut reader = BufReader::new(stdout);
    let mut lines = Vec::new();
    loop {
        let mut line = String::new();
        let read = reader.read_line(&mut line).expect("read stdout line");
        if read == 0 {
            break;
        }
        let trimmed = line.trim_end_matches('\n').to_string();
        if !trimmed.is_empty() {
            lines.push(trimmed);
        }
    }
    lines
}

/// A minimal strict `RunRequestV2` whose HTTP endpoint targets `url`. The
/// benchmark id is unique per call so parallel test processes never collide
/// on the same artifact directory.
///
/// `runtime.workers` is authored as the run **total**, tiled across
/// `runtime.worker_groups`; a total below the group count is
/// refused at admission. A caller that raises `worker_groups` above 1 must
/// raise `workers` to at least the same value.
fn minimal_valid_run_request(
    artifact_dir: &Path,
    url: &str,
    requests: u64,
    concurrency: u64,
) -> Value {
    let unique = format!(
        "v2-duplex-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    );
    let request = json!({
        "protocol_version": 2,
        "run": {
            "benchmark_id": unique,
            "artifact_dir": artifact_dir,
            "cfg": {
                "models": {"strategy": "round_robin", "items": [{"name": "mock-model"}]},
                "endpoint": {
                    "type": "chat",
                    "urls": [url],
                    "streaming": true
                },
                "tokenizer": {
                    "name": "builtin",
                    "revision": "main",
                    "trust_remote_code": false,
                    "apply_chat_template": false
                },
                "datasets": [{"prompts": {"batch_size": 1, "isl": {"mean": 550.0, "stddev": 0.0}, "random_corpus_style": "vllm"}, "sampling": "sequential", "turn_delay_ratio": 1.0, "type": "synthetic", "entries": 1}],
                "phases": [{
                    "name": "profiling",
                    "type": "concurrency",
                    "exclude_from_results": false,
                    "concurrency": concurrency,
                    "requests": requests,
                    "cancellation": {"rate": 0.0, "delay": 0.001}
                }],
                "transport": {"type": "http"},
                "runtime": {"workers": 1}
            },
            "cli_command": null,
            "label": "",
            "random_seed": null,
            "planned_replay_traces": [],
            "sweep_id": null,
            "trial": 0,
            "variation": null,
            "variables": {}
        }
    });
    common::direct_request(request)
}

/// Exercise the public role's typed producer and sole execution-side readiness
/// owner for both the count-one local path and real two-group transport.
#[cfg(feature = "distributed")]
#[test]
fn public_controller_readiness_has_one_writer_and_preserves_authored_nulls() {
    const HEADER_CANARY: &str = "NATIVE_RESTORED_BENIGN_HEADER_CANARY";
    let _process_gate = HEAVY_PROCESS_GATE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for worker_groups in [1, 2] {
        for blocked_marker in [false, true] {
            let directory = tempfile::tempdir().unwrap();
            let artifact_dir = directory.path().join("artifacts");
            std::fs::create_dir(&artifact_dir).unwrap();
            let marker_path = artifact_dir.join(".aiperf_results_ready.json");
            if blocked_marker {
                // A non-regular user-owned blocker must not be adopted as an
                // existing successful decision, followed, or overwritten.
                std::fs::create_dir(&marker_path).unwrap();
                std::fs::write(marker_path.join("sentinel"), "user-owned").unwrap();
            }
            // Distributed issuance supports HTTP/gRPC, not the socket-free
            // dry-run leaf. Exercise the actual HTTP worker transport here.
            let (server, url) =
                spawn_concurrent_chat_server(2, Duration::from_millis(10), Some(HEADER_CANARY));
            let mut request = minimal_valid_run_request(&artifact_dir, &url, 2, worker_groups);
            request["run"]["cfg"]["runtime"]["worker_groups"] = json!(worker_groups);
            request["run"]["cfg"]["runtime"]["workers"] = json!(worker_groups);
            request["run"]["cfg"]["datasets"][0]["entries"] = json!(2);
            request["run"]["cfg"]["export"]["genai_perf"] =
                json!({"enabled": true, "json": true, "csv": true});
            request["run"]["cfg"]["artifacts"]["records_path"] = json!("profile_export.jsonl");
            request["run"]["cfg"]["artifacts"]["outputs_path"] = json!("credential_outputs.json");
            // The mounted run has no credential bytes. Native restoration must
            // carry its benign-header provenance through both the local and
            // two-group execution paths without publishing it in raw output.
            request["run"]["cfg"]["endpoint"]["headers"] = json!({"X-Benign": "<redacted>"});
            request["run"]["cfg"]["endpoint"]["path"] =
                json!("/v1/<redacted>?mode=profile&mode=exact");
            for field in ["burst_phase_starts", "system_idle_gap_cap_seconds"] {
                assert_eq!(request["run"]["cfg"][field], Value::Null);
            }
            let run_path = directory.path().join("benchmark-run.json");
            std::fs::write(&run_path, serde_json::to_vec(&request["run"]).unwrap()).unwrap();
            let stdout_path = directory.path().join("stdout");
            let stderr_path = directory.path().join("stderr");
            let mut child = Command::new(binary())
                .args(["controller", "--benchmark-run"])
                .arg(&run_path)
                .env(
                    "AIPERF_INJECTED_HEADERS",
                    json!({"X-Benign": HEADER_CANARY}).to_string(),
                )
                .env_remove("AIPERF_INJECTED_API_KEY")
                .env(
                    "AIPERF_INJECTED_SECRET_SLOTS",
                    json!({"/cfg/endpoint/path": format!("/v1/{HEADER_CANARY}?mode=profile&mode=exact")}).to_string(),
                )
                .env_remove("AIPERF_INJECTED_ENDPOINT_URLS")
                .env_remove("AIPERF_INJECTED_PROXY_URL")
                .env_remove("AIPERF_INJECTED_DATASET_URLS")
                .env_remove("OPENAI_API_KEY")
                .env_remove("AIPERF_WORKER_GROUP_ID")
                .env_remove("AIPERF_WORKER_GROUP_COUNT")
                .stdout(std::fs::File::create(&stdout_path).unwrap())
                .stderr(std::fs::File::create(&stderr_path).unwrap())
                .spawn()
                .unwrap();
            // The bounded completion budget is the suite's shared controller
            // budget: a 30s window was too tight for a loaded nightly host
            // (the four sub-cases each configure a tokenizer and run a full
            // native engine), and the deadline only bounds a genuine hang.
            let status = match child.wait_timeout(controller_event_budget()).unwrap() {
                Some(status) => status,
                None => {
                    let _ = child.kill();
                    let _ = child.wait();
                    panic!("public controller exceeded its bounded completion deadline");
                }
            };
            let stdout = std::fs::read_to_string(stdout_path).unwrap();
            let stderr = std::fs::read_to_string(stderr_path).unwrap();
            server
                .join()
                .unwrap_or_else(|_| panic!("public-role HTTP fixture failed: {stdout}\n{stderr}"));
            assert!(
                !stdout.contains(HEADER_CANARY),
                "controller stdout leaked the injected header"
            );
            assert!(
                !stderr.contains(HEADER_CANARY),
                "native stderr leaked the injected header"
            );
            for name in [
                "aiperf-v2.json",
                "profile_export_aiperf.json",
                "profile_export.jsonl",
            ] {
                let raw = std::fs::read_to_string(artifact_dir.join(name)).unwrap();
                assert!(
                    !raw.contains(HEADER_CANARY),
                    "{name} leaked the injected header"
                );
            }
            let raw_outputs =
                std::fs::read_to_string(artifact_dir.join("credential_outputs.json")).unwrap();
            assert!(!raw_outputs.contains(HEADER_CANARY));
            let outputs: Value =
                serde_json::from_str(&raw_outputs).expect("native outputs document");
            assert_eq!(outputs["schema_version"], "1.1");
            assert!(
                outputs["warmup"]
                    .as_array()
                    .expect("warmup rows")
                    .is_empty()
            );
            let rows = outputs["data"].as_array().expect("profiling response rows");
            assert_eq!(rows.len(), 2);
            assert!(
                rows.iter().all(|row| row["response_text"]
                    .as_str()
                    .is_some_and(|text| text.contains("REDACTED:env-sourced"))),
                "every captured response must contain the inventory redaction marker"
            );
            let events: Vec<Value> = stdout
                .lines()
                .map(|line| serde_json::from_str(line).expect("protocol event"))
                .collect();
            let terminal = events
                .last()
                .unwrap_or_else(|| panic!("no terminal: {stderr}"));
            assert_eq!(terminal["event"], "run_terminal", "{stdout}\n{stderr}");
            if worker_groups > 1 {
                // The controller publishes once more after the last partition,
                // so even a run shorter than its live cadence reports the
                // phase complete before the terminal.
                assert!(
                    events.iter().any(
                        |event| event["event"] == "phase_state" && event["state"] == "complete"
                    ),
                    "{stdout}"
                );
            }
            assert!(artifact_dir.join("aiperf-v2.json").is_file(), "{stderr}");
            let summary: Value = serde_json::from_slice(
                &std::fs::read(artifact_dir.join("profile_export_aiperf.json")).unwrap(),
            )
            .unwrap();
            assert_eq!(summary["request_count"]["avg"], 2.0);
            if blocked_marker {
                assert_eq!(status.code(), Some(1), "{stdout}\n{stderr}");
                assert_eq!(terminal["outcome"], "failed");
                assert_eq!(terminal["errors"][0]["code"], "results_ready_marker_failed");
                assert_eq!(
                    std::fs::read_to_string(marker_path.join("sentinel")).unwrap(),
                    "user-owned"
                );
            } else {
                assert_eq!(status.code(), Some(0), "{stdout}\n{stderr}");
                assert_eq!(terminal["outcome"], "succeeded");
                assert_eq!(terminal["run_metadata"]["clock"], "real", "{terminal}");
                let marker: Value =
                    serde_json::from_slice(&std::fs::read(marker_path).unwrap()).unwrap();
                assert_eq!(
                    marker,
                    // The marker omits `failed_exporters` when empty, matching
                    // the oracle's results-marker payload contract.
                    json!({
                        "ready": true, "partial": false,
                        "was_cancelled": false,
                        "terminal_phase": "Succeeded"
                    })
                );
                let records =
                    std::fs::read_to_string(artifact_dir.join("profile_export.jsonl")).unwrap();
                assert_eq!(records.lines().count(), 2);
            }
        }
    }
}

/// Shared scrape URLs are valid in the native controller's two-group topology,
/// including non-streaming inference. Inspect the final raw artifacts, not just
/// the request-complete progress event.
#[cfg(feature = "distributed")]
#[test]
fn distributed_nonstreaming_shared_server_metrics_finalize_once() {
    assert_distributed_shared_server_metrics_finalize_once(false, "json");
}

/// The same direct typed-run export lowering applies when inference uses SSE.
#[cfg(feature = "distributed")]
#[test]
fn distributed_streaming_shared_server_metrics_finalize_once() {
    assert_distributed_shared_server_metrics_finalize_once(true, "json");
}

/// Direct formats=["parquet"] enables the per-scrape sink instead of leaving
/// the worker-owned wire artifact without a final exporter.
#[cfg(feature = "distributed")]
#[test]
fn distributed_nonstreaming_shared_server_metrics_finalize_once_parquet() {
    assert_distributed_shared_server_metrics_finalize_once(false, "parquet");
}

#[cfg(feature = "distributed")]
fn assert_distributed_shared_server_metrics_finalize_once(streaming: bool, summary_format: &str) {
    let _process_gate = HEAVY_PROCESS_GATE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let directory = tempfile::tempdir().unwrap();
    let artifact_dir = directory.path().join("artifacts");
    std::fs::create_dir(&artifact_dir).unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    // Authored URLs are partitioned, but content negotiation makes group 0's
    // /metrics source converge on group 1's explicit /prometheus/metrics URL.
    let metrics_url = format!("{url}/prometheus/metrics");
    let is_parquet = summary_format == "parquet";
    let (stop_tx, stop_rx) = mpsc::channel::<()>();
    let server = std::thread::spawn(move || {
        let deadline = Instant::now() + controller_event_budget();
        let (mut inference, mut scrapes) = (0, 0);
        while Instant::now() < deadline && stop_rx.try_recv().is_err() {
            let (mut stream, _) = match listener.accept() {
                Ok(connection) => connection,
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(5));
                    continue;
                }
                Err(error) => panic!("accept shared metrics fixture: {error}"),
            };
            // BSD/macOS can inherit nonblocking mode from the listener.
            stream.set_nonblocking(false).unwrap();
            stream
                .set_read_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            let mut request = Vec::new();
            let mut buffer = [0u8; 4096];
            while !request.windows(4).any(|bytes| bytes == b"\r\n\r\n") {
                let count = stream.read(&mut buffer).unwrap();
                assert!(count > 0, "request headers completed");
                request.extend_from_slice(&buffer[..count]);
            }
            let header_end = request
                .windows(4)
                .position(|bytes| bytes == b"\r\n\r\n")
                .unwrap()
                + 4;
            let content_length = std::str::from_utf8(&request[..header_end])
                .unwrap()
                .lines()
                .filter_map(|line| line.split_once(':'))
                .find(|(key, _)| key.eq_ignore_ascii_case("content-length"))
                .map_or(0, |(_, value)| value.trim().parse::<usize>().unwrap());
            assert!(content_length < 64 * 1024, "bounded fixture body");
            // Drain the request before closing, so unread POST bytes cannot
            // reset the connection and discard the response on the client.
            while request.len() < header_end + content_length {
                let count = stream.read(&mut buffer).unwrap();
                assert!(count > 0, "complete request body");
                request.extend_from_slice(&buffer[..count]);
            }
            let (content_type, body) = if request.starts_with(b"GET /metrics ") {
                ("application/json", "{}")
            } else if request.starts_with(b"GET /prometheus/metrics ") {
                scrapes += 1;
                (
                    "text/plain; version=0.0.4",
                    "# TYPE shared_gauge gauge\nshared_gauge 7\n",
                )
            } else {
                inference += 1;
                // Parquet renders samples inside the request window rather than
                // its boundary snapshots. Keep this short run open past the
                // default 333ms cadence so it has a mid-window scrape.
                if is_parquet {
                    std::thread::sleep(Duration::from_millis(400));
                }
                if streaming {
                    (
                        "text/event-stream",
                        concat!(
                            "data: {\"id\":\"shared\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\n",
                            "data: [DONE]\n\n",
                        ),
                    )
                } else {
                    (
                        "application/json",
                        r#"{"id":"shared","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":16,"completion_tokens":1,"total_tokens":17}}"#,
                    )
                }
            };
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            stream.write_all(response.as_bytes()).unwrap();
        }
        (inference, scrapes)
    });
    let mut request = minimal_valid_run_request(&artifact_dir, &url, 4, 2);
    request["run"]["random_seed"] = json!(42);
    let cfg = &mut request["run"]["cfg"];
    cfg["datasets"][0]["entries"] = json!(2);
    cfg["runtime"]["worker_groups"] = json!(2);
    cfg["runtime"]["workers"] = json!(2);
    cfg["endpoint"]["streaming"] = json!(streaming);
    cfg["server_metrics"] = json!({"enabled":true,"formats":[summary_format],"urls":[metrics_url],"discovery":{"mode":"disabled","namespace":null,"label_selector":null}});
    cfg["export"]["genai_perf"] = json!({"enabled":true,"json":true,"csv":false});
    cfg["artifacts"]["records_path"] = json!("profile_export.jsonl");
    let run_path = directory.path().join("benchmark-run.json");
    std::fs::write(&run_path, serde_json::to_vec(&request["run"]).unwrap()).unwrap();
    let stdout_path = directory.path().join("stdout");
    let stderr_path = directory.path().join("stderr");
    let mut child = Command::new(binary())
        .args(["controller", "--benchmark-run"])
        .arg(&run_path)
        .env_remove("AIPERF_WORKER_GROUP_ID")
        .env_remove("AIPERF_WORKER_GROUP_COUNT")
        .stdout(std::fs::File::create(&stdout_path).unwrap())
        .stderr(std::fs::File::create(&stderr_path).unwrap())
        .spawn()
        .unwrap();
    let status = child.wait_timeout(controller_event_budget()).unwrap();
    if status.is_none() {
        let _ = child.kill();
        let _ = child.wait();
    }
    let _ = stop_tx.send(());
    let (inference, scrapes) = server.join().unwrap();
    let stdout = std::fs::read_to_string(stdout_path).unwrap();
    let stderr = std::fs::read_to_string(stderr_path).unwrap();
    assert!(status.is_some_and(|s| s.success()), "{stdout}\n{stderr}");
    assert_eq!(inference, 4, "{stdout}\n{stderr}");
    assert!(
        scrapes >= 8,
        "both groups collect shared endpoint boundaries: {scrapes}"
    );
    let terminal: Value = serde_json::from_str(stdout.lines().last().unwrap()).unwrap();
    assert_eq!(terminal["outcome"], "succeeded", "{stdout}\n{stderr}");
    let summary: Value = serde_json::from_slice(
        &std::fs::read(artifact_dir.join("profile_export_aiperf.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(summary["request_count"]["avg"], 4.0);
    if summary_format == "json" {
        let telemetry_path = artifact_dir.join("server_metrics_export.json");
        assert!(
            telemetry_path.is_file(),
            "missing {}: {stdout}\n{stderr}",
            telemetry_path.display()
        );
        let telemetry: Value =
            serde_json::from_slice(&std::fs::read(telemetry_path).unwrap()).unwrap();
        assert_eq!(
            telemetry["summary"]["endpoints_successful"],
            json!([metrics_url])
        );
        assert_eq!(
            telemetry["metrics"]["shared_gauge"]["series"]
                .as_array()
                .unwrap()
                .len(),
            1
        );
    } else {
        assert_eq!(summary_format, "parquet");
        let parquet = artifact_dir.join("server_metrics_export.parquet");
        assert!(parquet.is_file(), "{stdout}\n{stderr}");
        assert!(std::fs::metadata(parquet).unwrap().len() > 0);
        assert!(!artifact_dir.join("server_metrics_export.json").exists());
        assert!(!artifact_dir.join("server_metrics_export.csv").exists());
    }
    let records = std::fs::read_to_string(artifact_dir.join("profile_export.jsonl")).unwrap();
    assert_eq!(records.lines().count(), 4);
}

/// One tree, one turn: the smallest `generated_agent` profile that still
/// exercises the plan, the adapter and the request path.
#[cfg(feature = "distributed")]
const GENERATED_AGENT_PROFILE: &str = r#"schema_version = 5
seed = 42
[load]
num_sessions = 1
concurrent_sessions = 1
[trajectory]
turns = { kind = "fixed", value = 1 }
think_time_ms = { kind = "fixed", value = 0 }
output_tokens = { kind = "fixed", value = 8 }
[tokens]
block_size = 4
system_prefix_tokens = { kind = "fixed", value = 8 }
tool_catalog_tokens = { kind = "fixed", value = 8 }
repository_tokens = { kind = "fixed", value = 8 }
session_tokens = { kind = "fixed", value = 8 }
user_tokens = { kind = "fixed", value = 8 }
tool_result_tokens = { kind = "fixed", value = 8 }
context_window_tokens = 4096
"#;

/// The `aiperf controller` role is how a Kubernetes benchmark run executes,
/// and it is the parent that builds the outgoing execution request. A
/// `generated_agent` run must reach its adapter carrying an `execution_nonce`;
/// the adapter refuses the run without one, so the controller mints it before
/// the run reaches the adapter.
///
/// The mounted run is written without a nonce, exactly as the operator mounts
/// it, and the run must still succeed. The plan-context artifact the engine
/// writes then records the nonce the controller minted and its origin — the
/// same surface the local profile parent feeds.
#[cfg(feature = "distributed")]
#[test]
fn generated_agent_controller_mints_the_execution_nonce() {
    let _process_gate = HEAVY_PROCESS_GATE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let directory = tempfile::tempdir().unwrap();
    let artifact_dir = directory.path().join("artifacts");
    std::fs::create_dir(&artifact_dir).unwrap();
    let profile = directory.path().join("streams.toml");
    std::fs::write(&profile, GENERATED_AGENT_PROFILE).unwrap();
    let (server, url) = spawn_concurrent_chat_server(1, Duration::from_millis(10), None);

    let mut request = minimal_valid_run_request(&artifact_dir, &url, 1, 1);
    let cfg = &mut request["run"]["cfg"];
    // The mounted run carries no `execution_nonce`: the operator encodes the
    // authored document, and the role that builds the execution request mints.
    cfg["datasets"] = json!([{
        "type": "file",
        "format": "generated_agent",
        "path": profile,
        "sampling": "sequential",
        "options": {"salt": "run"}
    }]);
    // A `generated_agent` phase is `source_paced`: the profile's `[load]`
    // section sets the pace, and the source's own finite plan is the stop.
    cfg["phases"] = json!([{
        "name": "profiling",
        "type": "source_paced",
        "exclude_from_results": false,
        "seamless": false
    }]);
    cfg["runtime"]["ui"] = json!("none");
    let run_path = directory.path().join("benchmark-run.json");
    std::fs::write(&run_path, serde_json::to_vec(&request["run"]).unwrap()).unwrap();

    let stdout_path = directory.path().join("stdout");
    let stderr_path = directory.path().join("stderr");
    let mut child = Command::new(binary())
        .args(["controller", "--benchmark-run"])
        .arg(&run_path)
        .env_remove("AIPERF_WORKER_GROUP_ID")
        .env_remove("AIPERF_WORKER_GROUP_COUNT")
        .stdout(std::fs::File::create(&stdout_path).unwrap())
        .stderr(std::fs::File::create(&stderr_path).unwrap())
        .spawn()
        .unwrap();
    let status = match child.wait_timeout(controller_event_budget()).unwrap() {
        Some(status) => status,
        None => {
            let _ = child.kill();
            let _ = child.wait();
            panic!("the generated_agent controller exceeded its bounded deadline");
        }
    };
    let stdout = std::fs::read_to_string(stdout_path).unwrap();
    let stderr = std::fs::read_to_string(stderr_path).unwrap();
    server.join().unwrap_or_else(|_| {
        panic!("generated_agent controller fixture failed: {stdout}\n{stderr}")
    });
    assert_eq!(
        status.code(),
        Some(0),
        "the controller must mint the nonce the adapter requires: {stdout}\n{stderr}"
    );
    // The plan-context artifact is the surface that records the nonce and its
    // origin, and it is written by the engine the controller spawned.
    let context: Value = serde_json::from_slice(
        &std::fs::read(artifact_dir.join("generated_agent_plan_context.json"))
            .unwrap_or_else(|error| panic!("plan context: {error}\n{stdout}\n{stderr}")),
    )
    .unwrap();
    let nonce = context["execution_nonce"]
        .as_str()
        .unwrap_or_else(|| panic!("the plan context records the nonce: {context}"));
    uuid::Uuid::parse_str(nonce).expect("the controller minted a UUID nonce");
    assert_eq!(
        context["execution_nonce_origin"], "minted",
        "a minted nonce is not reported as an authored one: {context}"
    );
    assert!(context["replayed_identity"].is_null(), "{context}");
}

/// A distributed run (`runtime.worker_groups: 2`, four shard threads per
/// group) under `dispatch: independent` gives each group its `owned_slot_cap`
/// half of the authored 8-wide cap, and each shard stamps its own disjoint
/// per-thread slice of that half into its heartbeat. The controller's live
/// `metrics_snapshot` must report the authored cap exactly once: the
/// intra-group shard fold sums the disjoint thread slices and the controller
/// sums the disjoint group partitions — 8, never a per-shard multiple of it.
/// Pins the live `concurrency_limit` merge.
#[cfg(feature = "distributed")]
#[test]
fn distributed_independent_live_concurrency_limit_is_the_authored_cap() {
    let _process_gate = HEAVY_PROCESS_GATE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let directory = tempfile::tempdir().unwrap();
    let artifact_dir = directory.path().join("artifacts");
    std::fs::create_dir(&artifact_dir).unwrap();
    let (server, url) = spawn_concurrent_chat_server(64, Duration::from_millis(50), None);
    let mut request = minimal_valid_run_request(&artifact_dir, &url, 64, 8);
    let cfg = &mut request["run"]["cfg"];
    // Each worker group draws its own modulo partition of the corpus.
    cfg["datasets"][0]["entries"] = json!(64);
    cfg["runtime"]["worker_groups"] = json!(2);
    cfg["runtime"]["workers"] = json!(4);
    cfg["runtime"]["dispatch"] = json!("independent");
    cfg["runtime"]["stats_interval"] = json!(0.05);
    cfg["runtime"]["ui"] = json!("none");
    let mut child = spawn_engine_duplex(&["--execute-v2"]);
    write_request_frame(&mut child, &request);
    // Drain stderr in the background: the controller's run progress would
    // otherwise fill the pipe and block the child past its terminal event.
    let stderr = child.stderr.take().expect("child stderr is piped");
    let stderr_reader = std::thread::spawn(move || {
        let mut captured = String::new();
        let _ = std::io::Read::read_to_string(&mut std::io::BufReader::new(stderr), &mut captured);
        captured
    });
    let lines = read_all_stdout_lines_until_terminal(&mut child);
    server
        .join()
        .expect("response server thread does not panic");
    let events: Vec<Value> = lines
        .iter()
        .map(|line| serde_json::from_str(line).expect("stdout line is JSON"))
        .collect();
    let terminal = events.last().expect("events");
    assert_eq!(terminal["event"], "run_terminal");
    assert_eq!(terminal["outcome"], "succeeded", "{events:#?}");
    let limits: Vec<u64> = events
        .iter()
        .filter(|event| event["event"] == "metrics_snapshot")
        .filter_map(|event| event["metrics"]["concurrency_limit"].as_f64())
        .map(|limit| limit as u64)
        .collect();
    assert!(
        !limits.is_empty(),
        "the controller published live metrics_snapshots: {events:#?}"
    );
    assert_eq!(
        limits.iter().max(),
        Some(&8),
        "the live concurrency limit is the authored 8-wide cap once, not a per-shard multiple of it: {limits:?}"
    );
    let status = child
        .wait_timeout(controller_event_budget())
        .expect("wait for engine exit")
        .unwrap_or_else(|| panic!("engine did not exit after its terminal event"));
    assert_eq!(status.code(), Some(0));
    let _ = stderr_reader.join();
}

/// A bound-but-never-accepted TCP listener: the client's `connect()`
/// completes against the kernel backlog immediately, but no response is ever
/// sent, so every request hangs deterministically until cancelled -- exactly
/// what the cancellation/EOF tests need without depending on any external
/// network timeout.
fn blackhole_listener() -> (TcpListener, String) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind blackhole listener");
    let port = listener.local_addr().expect("listener local addr").port();
    (listener, format!("http://127.0.0.1:{port}"))
}

/// A minimal single-shot SSE chat-completions server: accepts exactly one
/// connection, discards the request, and writes back one valid
/// `chat.completion.chunk` frame plus the terminating `[DONE]` frame before
/// closing. No real inference server is required for a duplex-session test
/// that only needs the run to genuinely succeed end to end.
fn spawn_single_chat_response_server() -> (std::thread::JoinHandle<()>, String) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind chat response listener");
    let port = listener.local_addr().expect("listener local addr").port();
    let handle = std::thread::spawn(move || {
        let (mut stream, _addr) = listener.accept().expect("accept one connection");
        // Drain the request headers so the client's write completes cleanly;
        // the body content is irrelevant to this fixture.
        let mut buffer = [0u8; 4096];
        let mut read_total = 0;
        loop {
            let read = stream.read(&mut buffer[read_total..]).unwrap_or(0);
            if read == 0 {
                break;
            }
            read_total += read;
            if buffer[..read_total].windows(4).any(|w| w == b"\r\n\r\n") {
                break;
            }
        }
        let sse_body = concat!(
            "data: {\"id\":\"resp-1\",\"object\":\"chat.completion.chunk\",",
            "\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"},",
            "\"finish_reason\":\"stop\"}]}\n\n",
            "data: [DONE]\n\n",
        );
        let response = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n{sse_body}"
        );
        let _ = stream.write_all(response.as_bytes());
        let _ = stream.flush();
    });
    (handle, format!("http://127.0.0.1:{port}"))
}

/// Accepts `delays_ms.len()` sequential single-shot SSE connections (fresh
/// TCP connect per response, forced by `Connection: close`), holding each
/// open for its own real delay before responding, in order. Paired with
/// [`two_phase_valid_run_request`]: each delay corresponds to one phase's
/// sole request, so a completed earlier phase (and the `metrics_snapshot` its
/// `on_phase_complete` publishes) is guaranteed to have real wall-clock time
/// to actually reach the writer thread's stdout output *before* the run's
/// true terminal -- the later phase's own in-flight duration, not a sleep or
/// a timing assertion, is what removes the race between "snapshot published"
/// and "terminal handoff sent" that a single-phase, single-request fixture
/// cannot rule out (the writer discards any snapshot still unwritten at the
/// instant `finish()`'s terminal reaches its loop -- see
/// `event_writer.rs`'s `finish_discards_a_still_pending_snapshot...` test).
fn spawn_multi_response_server(delays_ms: &[u64]) -> (std::thread::JoinHandle<()>, String) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind multi response listener");
    let port = listener.local_addr().expect("listener local addr").port();
    let delays_ms = delays_ms.to_vec();
    let handle = std::thread::spawn(move || {
        for (index, delay_ms) in delays_ms.into_iter().enumerate() {
            let (mut stream, _addr) = listener
                .accept()
                .unwrap_or_else(|error| panic!("accept connection {index}: {error}"));
            let mut buffer = [0u8; 4096];
            let mut read_total = 0;
            loop {
                let read = stream.read(&mut buffer[read_total..]).unwrap_or(0);
                if read == 0 {
                    break;
                }
                read_total += read;
                if buffer[..read_total].windows(4).any(|w| w == b"\r\n\r\n") {
                    break;
                }
            }
            // A real, small sleep pacing this fixture thread's own response,
            // not a measurement or assertion: it exists only to keep this
            // one request genuinely in flight past the live-publisher's
            // cadence interval before the response completes.
            std::thread::sleep(std::time::Duration::from_millis(delay_ms));
            let sse_body = format!(
                "data: {{\"id\":\"resp-{index}\",\"object\":\"chat.completion.chunk\",\
                 \"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"ok\"}},\
                 \"finish_reason\":\"stop\"}}]}}\n\n\
                 data: [DONE]\n\n"
            );
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n{sse_body}"
            );
            let _ = stream.write_all(response.as_bytes());
            let _ = stream.flush();
        }
    });
    (handle, format!("http://127.0.0.1:{port}"))
}

/// Accepts `connections` sequential single-shot SSE chat connections whose
/// terminal usage chunk reports `prompt_tokens` but omits
/// `prompt_tokens_details` entirely -- the exact server-side condition the
/// cache-reporting hint exists for (token usage is reported; cache
/// read counts are not). Each connection gets one content chunk, then a
/// usage-only chunk with empty `choices` (the OpenAI `include_usage` shape),
/// then `[DONE]`. The sibling mock server cannot produce this condition -- it
/// always reports `cached_tokens`, zero included -- so the hint-positive path
/// serves this shape itself.
fn spawn_chat_server_without_cache_reporting(
    connections: usize,
) -> (std::thread::JoinHandle<()>, String) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind no-cache-reporting listener");
    let port = listener.local_addr().expect("listener local addr").port();
    let handle = std::thread::spawn(move || {
        for index in 0..connections {
            let (mut stream, _addr) = listener
                .accept()
                .unwrap_or_else(|error| panic!("accept connection {index}: {error}"));
            let mut buffer = [0u8; 4096];
            let mut read_total = 0;
            loop {
                let read = stream.read(&mut buffer[read_total..]).unwrap_or(0);
                if read == 0 {
                    break;
                }
                read_total += read;
                if buffer[..read_total].windows(4).any(|w| w == b"\r\n\r\n") {
                    break;
                }
            }
            let sse_body = format!(
                "data: {{\"id\":\"resp-{index}\",\"object\":\"chat.completion.chunk\",\
                 \"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"ok\"}},\
                 \"finish_reason\":\"stop\"}}]}}\n\n\
                 data: {{\"id\":\"resp-{index}\",\"object\":\"chat.completion.chunk\",\
                 \"choices\":[],\"usage\":{{\"prompt_tokens\":7,\
                 \"completion_tokens\":3,\"total_tokens\":10}}}}\n\n\
                 data: [DONE]\n\n"
            );
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n{sse_body}"
            );
            let _ = stream.write_all(response.as_bytes());
            let _ = stream.flush();
        }
    });
    (handle, format!("http://127.0.0.1:{port}"))
}

/// Serve all distributed worker-group requests concurrently, so a delayed
/// response keeps each group active without serializing arrivals at accept.
#[cfg(feature = "distributed")]
fn spawn_concurrent_chat_server(
    expected_requests: usize,
    delay: Duration,
    inventory_canary: Option<&'static str>,
) -> (std::thread::JoinHandle<()>, String) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind concurrent chat server");
    let port = listener.local_addr().expect("server address").port();
    listener.set_nonblocking(true).expect("nonblocking accept");
    let handle = std::thread::spawn(move || {
        let mut responses = Vec::new();
        let deadline = Instant::now() + controller_event_budget();
        while responses.len() < expected_requests && Instant::now() < deadline {
            let (mut stream, _) = match listener.accept() {
                Ok(connection) => connection,
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(10));
                    continue;
                }
                Err(error) => panic!("accept distributed request: {error}"),
            };
            responses.push(std::thread::spawn(move || {
                stream.set_read_timeout(Some(Duration::from_secs(10))).expect("request timeout");
                let mut request = Vec::new();
                let mut buffer = [0u8; 4096];
                while !request.windows(4).any(|bytes| bytes == b"\r\n\r\n") {
                    let count = stream.read(&mut buffer).expect("read request headers");
                    assert!(count > 0, "request closed before headers");
                    request.extend_from_slice(&buffer[..count]);
                }
                if let Some(canary) = inventory_canary {
                    let headers = String::from_utf8_lossy(&request);
                    assert_eq!(
                        headers.lines().next(),
                        Some(format!("POST /v1/{canary}?mode=profile&mode=exact HTTP/1.1").as_str()),
                        "the exact restored control path must reach every inference request"
                    );
                    assert!(headers.lines().filter_map(|line| line.split_once(':')).any(|(name, value)| {
                        name.eq_ignore_ascii_case("x-benign") && value.trim() == canary
                    }), "every inference request must carry the restored benign header");
                }
                std::thread::sleep(delay);
                let body = concat!(
                    "data: {\"id\":\"resp-1\",\"object\":\"chat.completion.chunk\",",
                    "\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"},",
                    "\"finish_reason\":\"stop\"}]}\n\n",
                    "data: [DONE]\n\n",
                );
                // Echo the inventoried value into measured response content,
                // so raw-record absence requires downstream scrubbing too.
                let body = inventory_canary.map_or_else(|| body.to_owned(), |canary| {
                    body.replace("\"ok\"", &serde_json::to_string(canary).unwrap())
                });
                let response = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n{body}"
                );
                stream.write_all(response.as_bytes()).expect("write SSE response");
            }));
        }
        assert_eq!(
            responses.len(),
            expected_requests,
            "distributed request count"
        );
        for response in responses {
            response.join().expect("serve distributed request");
        }
    });
    (handle, format!("http://127.0.0.1:{port}"))
}

/// A concurrent, bounded-lifetime fixture for cancellation after real work.
#[cfg(all(feature = "distributed", debug_assertions))]
struct CancelableChatServer {
    url: String,
    stop: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

#[cfg(all(feature = "distributed", debug_assertions))]
impl CancelableChatServer {
    fn start() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind cancelable mock");
        let url = format!("http://{}", listener.local_addr().expect("mock address"));
        listener
            .set_nonblocking(true)
            .expect("nonblocking mock accept");
        let stop = Arc::new(AtomicBool::new(false));
        let thread_stop = Arc::clone(&stop);
        let handle = std::thread::spawn(move || {
            let mut responses = Vec::new();
            while !thread_stop.load(Ordering::Relaxed) && responses.len() < 256 {
                let (mut stream, _) = match listener.accept() {
                    Ok(connection) => connection,
                    Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(10));
                        continue;
                    }
                    Err(error) => panic!("accept cancelable request: {error}"),
                };
                responses.push(std::thread::spawn(move || {
                    stream.set_read_timeout(Some(Duration::from_secs(5))).expect("request timeout");
                    let mut request = Vec::new();
                    let mut buffer = [0u8; 4096];
                    while !request.windows(4).any(|bytes| bytes == b"\r\n\r\n") {
                        let Ok(count) = stream.read(&mut buffer) else { return };
                        if count == 0 { return }
                        request.extend_from_slice(&buffer[..count]);
                    }
                    std::thread::sleep(Duration::from_millis(400));
                    let body = concat!(
                        "data: {\"id\":\"resp-1\",\"object\":\"chat.completion.chunk\",",
                        "\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"},",
                        "\"finish_reason\":\"stop\"}]}\n\n",
                        "data: [DONE]\n\n",
                    );
                    let response = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n{body}"
                    );
                    let _ = stream.write_all(response.as_bytes());
                }));
            }
            for response in responses {
                response.join().expect("mock response thread");
            }
        });
        Self {
            url,
            stop,
            handle: Some(handle),
        }
    }
}

#[cfg(all(feature = "distributed", debug_assertions))]
impl Drop for CancelableChatServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(handle) = self.handle.take() {
            handle.join().expect("cancelable mock server");
        }
    }
}

/// An actual processor writer failure must cross the worker process boundary.
#[cfg(all(unix, feature = "distributed", debug_assertions))]
#[test]
fn distributed_processor_writer_failure_reaches_controller() {
    const ROLE: &str = "AIPERF_TEST_PROCESSOR_BOUNDARY_ROLE";
    let qualified = concat!(
        module_path!(),
        "::distributed_processor_writer_failure_reaches_controller"
    );
    let name = qualified.split_once("::").unwrap().1;
    match std::env::var(ROLE).as_deref() {
        Ok("controller")
            if std::env::var_os(aiperf_core::model::distributed::WORKER_GROUP_ID_ENV).is_some() =>
        {
            aiperf::signals::block_shutdown_signals();
            if std::env::var(aiperf_core::model::distributed::WORKER_GROUP_ID_ENV).as_deref()
                == Ok("0")
            {
                aiperf_engine::capture::execute::capture_service::processors::with_record_processor_write_failure(
                    || aiperf::execute_mode::dispatch(&["--worker-group".into()]),
                );
            } else {
                aiperf::execute_mode::dispatch(&["--worker-group".into()]);
            }
        }
        Ok("controller") => {
            aiperf::signals::block_shutdown_signals();
            aiperf_engine::distributed::worker_group::launcher::with_worker_group_test_arguments(
                vec![
                    "--exact".into(),
                    name.into(),
                    "--nocapture".into(),
                    "--test-threads=1".into(),
                ],
                || aiperf::execute_mode::dispatch(&["--execute-v2".into()]),
            );
        }
        _ => {}
    }
    let _process_gate = HEAVY_PROCESS_GATE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let server = CancelableChatServer::start();
    let artifacts = tempfile::tempdir().unwrap();
    let mut request = minimal_valid_run_request(artifacts.path(), &server.url, 64, 4);
    request["run"]["cfg"]["runtime"]["workers"] = json!(4);
    request["run"]["cfg"]["runtime"]["worker_groups"] = json!(2);
    request["run"]["cfg"]["runtime"]["dispatch"] = json!("centralized");
    request["run"]["cfg"]["datasets"][0]["entries"] = json!(8);
    request["run"]["cfg"]["artifacts"]["records_path"] = json!("profile_export.jsonl");

    use std::os::unix::process::CommandExt;

    struct Reap(std::process::Child);
    impl Reap {
        fn kill_group(&mut self) {
            // The controller and launcher children inherit this test-owned group.
            let _ = nix::sys::signal::killpg(
                nix::unistd::Pid::from_raw(self.0.id() as i32),
                nix::sys::signal::Signal::SIGKILL,
            );
        }
    }
    impl Drop for Reap {
        fn drop(&mut self) {
            self.kill_group();
            let _ = self.0.wait();
        }
    }
    let mut child = Reap(
        std::process::Command::new(std::env::current_exe().unwrap())
            .process_group(0)
            .args(["--exact", name, "--nocapture", "--test-threads=1"])
            .env(ROLE, "controller")
            .env_remove(aiperf_core::model::distributed::WORKER_GROUP_ID_ENV)
            .env_remove(aiperf_core::model::distributed::WORKER_GROUP_COUNT_ENV)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap(),
    );
    let stdout = child.0.stdout.take().unwrap();
    let stderr = child.0.stderr.take().unwrap();
    let drain = |mut pipe: Box<dyn Read + Send>| {
        std::thread::spawn(move || {
            let mut bytes = Vec::new();
            pipe.read_to_end(&mut bytes).unwrap();
            String::from_utf8_lossy(&bytes).into_owned()
        })
    };
    let out = drain(Box::new(stdout));
    let err = drain(Box::new(stderr));
    write_request_frame(&mut child.0, &request);
    // wait_timeout closes Child::stdin; retain the duplex control pipe until exit.
    let _control_stdin = child.0.stdin.take().unwrap();
    let status =
        wait_timeout::ChildExt::wait_timeout(&mut child.0, controller_event_budget()).unwrap();
    if status.is_none() {
        child.kill_group();
        child.0.wait().unwrap();
    }
    let stdout = out.join().unwrap();
    let stderr = err.join().unwrap();
    assert!(status.is_some(), "controller timed out: {stdout}\n{stderr}");
    assert!(
        !status.unwrap().success(),
        "processor failure became success: {stdout}\n{stderr}"
    );
    let events: Vec<Value> = stdout
        .lines()
        .filter_map(|line| serde_json::from_str(line).ok())
        .collect();
    let terminal = events
        .iter()
        .find(|event| event["event"] == "run_terminal")
        .unwrap_or_else(|| panic!("missing controller terminal: {stdout}\n{stderr}"));
    assert_eq!(terminal["outcome"], "failed", "{stdout}\n{stderr}");
    let diagnostic = terminal.to_string();
    assert!(diagnostic.contains("worker group"), "{diagnostic}");
    assert!(diagnostic.contains("record processor"), "{diagnostic}");
    assert!(
        diagnostic.contains("injected output writer IO failure"),
        "{diagnostic}"
    );
}

/// Like [`two_phase_valid_run_request`], but with `runtime.workers` set above
/// one so the request dispatches through the thread-per-core sharded path
/// (`run_sharded_scheduled` in the engine's sharded scheduled phase) instead
/// of the single-thread `workers == 1` path. Omits `dispatch_mode`, so the
/// run uses whatever `DispatchMode` the config layer defaults to
/// (`Independent`, which slices `requests` `1/workers` per shard).
///
/// Two phases, each `concurrency`/`requests` == `workers` (one request per
/// shard per phase), the first `exclude_from_results` (a warmup-shaped
/// phase) -- the same "publish mid-run, not right before terminal" shape
/// [`two_phase_valid_run_request`]'s doc comment explains: `EventWriterHandle
/// ::finish` discards any still-pending coalesced snapshot, so a snapshot
/// published with no real time left before the run's true terminal can race
/// the writer thread's flush and never reach stdout. Held open by
/// [`spawn_multi_response_server`]'s per-connection delay so the coordinator's
/// live-snapshot cadence gate is genuinely due before each phase completes.
fn sharded_two_phase_valid_run_request(artifact_dir: &Path, url: &str, workers: u64) -> Value {
    let unique = format!(
        "v2-duplex-sharded-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    );
    let phase = |name: &str, exclude_from_results: bool| {
        json!({
            "name": name,
            "type": "concurrency",
            "exclude_from_results": exclude_from_results,
            "concurrency": workers,
            "requests": workers,
            "cancellation": {"rate": 0.0, "delay": 0.001}
        })
    };
    let request = json!({
        "protocol_version": 2,
        "run": {
            "benchmark_id": unique,
            "artifact_dir": artifact_dir,
            "cfg": {
                "models": {"strategy": "round_robin", "items": [{"name": "mock-model"}]},
                "endpoint": {
                    "type": "chat",
                    "urls": [url],
                    "streaming": true
                },
                "tokenizer": {
                    "name": "builtin",
                    "revision": "main",
                    "trust_remote_code": false,
                    "apply_chat_template": false
                },
                "datasets": [{"prompts": {"batch_size": 1, "isl": {"mean": 550.0, "stddev": 0.0}, "random_corpus_style": "vllm"}, "sampling": "sequential", "turn_delay_ratio": 1.0, "type": "synthetic", "entries": 1}],
                "phases": [phase("warmup", true), phase("profiling", false)],
                "transport": {"type": "http"},
                "runtime": {"workers": workers, "stats_interval": 0.25}
            },
            "cli_command": null,
            "label": "",
            "random_seed": null,
            "planned_replay_traces": [],
            "sweep_id": null,
            "trial": 0,
            "variation": null,
            "variables": {}
        }
    });
    common::direct_request(request)
}

/// Two sequential single-request concurrency phases against the same
/// endpoint, the first `exclude_from_results` (a warmup-shaped phase). Used
/// with [`spawn_multi_response_server`] so the first phase's completion (and
/// the `metrics_snapshot` its `on_phase_complete` publishes) happens with the
/// whole second phase's real duration still ahead of it, before the run's
/// true terminal.
fn two_phase_valid_run_request(artifact_dir: &Path, url: &str) -> Value {
    let unique = format!(
        "v2-duplex-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    );
    let phase = |name: &str, exclude_from_results: bool| {
        json!({
            "name": name,
            "type": "concurrency",
            "exclude_from_results": exclude_from_results,
            "concurrency": 1,
            "requests": 1,
            "cancellation": {"rate": 0.0, "delay": 0.001}
        })
    };
    let request = json!({
        "protocol_version": 2,
        "run": {
            "benchmark_id": unique,
            "artifact_dir": artifact_dir,
            "cfg": {
                "models": {"strategy": "round_robin", "items": [{"name": "mock-model"}]},
                "endpoint": {
                    "type": "chat",
                    "urls": [url],
                    "streaming": true
                },
                "tokenizer": {
                    "name": "builtin",
                    "revision": "main",
                    "trust_remote_code": false,
                    "apply_chat_template": false
                },
                "datasets": [{"prompts": {"batch_size": 1, "isl": {"mean": 550.0, "stddev": 0.0}, "random_corpus_style": "vllm"}, "sampling": "sequential", "turn_delay_ratio": 1.0, "type": "synthetic", "entries": 1}],
                "phases": [phase("warmup", true), phase("profiling", false)],
                "transport": {"type": "http"},
                "runtime": {"workers": 1, "stats_interval": 0.25}
            },
            "cli_command": null,
            "label": "",
            "random_seed": null,
            "planned_replay_traces": [],
            "sweep_id": null,
            "trial": 0,
            "variation": null,
            "variables": {}
        }
    });
    common::direct_request(request)
}

/// A real `--execute-v2` duplex run against a fixture that stays in flight
/// past its explicitly authored 250ms cadence interval must emit at least one
/// `metrics_snapshot` `RunEventV2` before its `run_terminal`:
/// `LiveFanout::new`'s `live_publisher`
/// slot is wired for the `workers == 1` execution path, so a
/// duplex session produces real live metrics instead of none.
#[test]
fn execute_emits_metrics_snapshot_before_terminal() {
    let artifact_dir = tempfile::tempdir().expect("artifact tempdir");
    // Two phases, each held open 300ms (past this fixture's 250ms cadence):
    // the warmup phase's completion publishes a `metrics_snapshot` with the
    // whole profiling phase's ~300ms still ahead of it before the run's true
    // terminal -- real in-flight time, not a sleep, is what makes this
    // deterministic rather than a race against the writer thread's 20ms
    // idle-poll cadence (see the fixture doc comments above).
    let (server, url) = spawn_multi_response_server(&[300, 300]);
    let mut child = spawn_engine_duplex(&["--execute-v2"]);
    write_request_frame(
        &mut child,
        &two_phase_valid_run_request(artifact_dir.path(), &url),
    );
    let lines = read_all_stdout_lines_until_terminal(&mut child);
    server
        .join()
        .expect("response server thread does not panic");
    let events: Vec<Value> = lines
        .iter()
        .map(|line| serde_json::from_str(line).expect("stdout line is JSON"))
        .collect();
    assert_eq!(events[0]["event"], "run_started");
    let terminal_index = events.len() - 1;
    assert_eq!(events[terminal_index]["event"], "run_terminal");
    let snapshot_index = events
        .iter()
        .position(|event| event["event"] == "metrics_snapshot");
    assert!(
        snapshot_index.is_some(),
        "expected at least one metrics_snapshot event; got {events:#?}"
    );
    let snapshot_index = snapshot_index.expect("checked above");
    assert!(
        snapshot_index > 0 && snapshot_index < terminal_index,
        "metrics_snapshot must land strictly between run_started and run_terminal; \
         snapshot_index={snapshot_index} terminal_index={terminal_index} events={events:#?}"
    );
    let snapshot = &events[snapshot_index];
    assert_eq!(snapshot["protocol_version"], 2);
    assert_eq!(snapshot["scope"], json!({"kind": "run"}));
    // Sequence numbers are shared with run_started/run_terminal on one
    // process-wide counter; the snapshot's sequence must fall strictly
    // between them, proving it drew from the same `Arc<Sequencer>`.
    let started_sequence = events[0]["sequence"]
        .as_u64()
        .expect("run_started sequence");
    let terminal_sequence = events[terminal_index]["sequence"]
        .as_u64()
        .expect("run_terminal sequence");
    let snapshot_sequence = snapshot["sequence"].as_u64().expect("snapshot sequence");
    assert!(
        snapshot_sequence > started_sequence && snapshot_sequence < terminal_sequence,
        "snapshot sequence {snapshot_sequence} must fall between run_started \
         ({started_sequence}) and run_terminal ({terminal_sequence})"
    );
    let status = child.wait().expect("wait for engine to exit");
    assert_eq!(
        status.code(),
        Some(0),
        "terminal={}",
        events[terminal_index]
    );
}

/// Hint-positive coverage at the duplex boundary: a server reporting
/// usage without any cache-read detail must produce exactly one mid-run hint
/// WARN on the engine's stderr across a multi-request run (the warn-once
/// latch on `RunCapture`), and the finalized `profile_export_console.txt`
/// must carry the titled panel. The hint-negative direction (a reported zero
/// counts as reported) is covered against the always-reporting mock server in
/// `e2e_mock.rs`.
#[test]
fn execute_warns_once_and_exports_panel_when_usage_omits_cache_reads() {
    let artifact_dir = tempfile::tempdir().expect("artifact tempdir");
    let (server, url) = spawn_chat_server_without_cache_reporting(2);
    let mut child = spawn_engine_duplex(&["--execute-v2"]);
    // Drain stderr concurrently: leaving it unread until after exit risks a
    // pipe-buffer deadlock if engine stderr ever grows mid-run.
    let mut stderr_pipe = child.stderr.take().expect("child stderr is piped");
    let stderr_reader = std::thread::spawn(move || {
        let mut buf = String::new();
        stderr_pipe.read_to_string(&mut buf).map(|_| buf)
    });
    let mut request = minimal_valid_run_request(artifact_dir.path(), &url, 2, 1);
    // Raw cfg leaves the console exporter disabled (the CLI parent's resolver
    // is what normally enables it); this test asserts on the artifact. Flip
    // only the flag — the wire `Export` struct requires its `genai_perf` and
    // `console_txt` fields, so replacing the whole section would fail the
    // strict decode and the engine would fail closed with no terminal event.
    request["run"]["cfg"]["export"]["console_txt"]["enabled"] = json!(true);
    write_request_frame(&mut child, &request);
    let lines = read_all_stdout_lines_until_terminal(&mut child);
    // Fail fast on a fail-closed engine (no terminal event) instead of
    // hanging in the server thread's next `accept`.
    let terminal = lines.last().expect("terminal line is last");
    assert!(
        serde_json::from_str::<Value>(terminal)
            .ok()
            .is_some_and(|event| event["event"] == "run_terminal"),
        "engine must reach run_terminal; got: {lines:?}"
    );
    server
        .join()
        .expect("response server thread does not panic");
    let status = child.wait().expect("wait for engine to exit");
    assert_eq!(status.code(), Some(0), "terminal={terminal}");
    // Two requests both meet the hint predicate; the latch warns exactly once.
    // The drain thread sees EOF once the engine exits and its stderr closes.
    let stderr = stderr_reader
        .join()
        .expect("stderr reader thread does not panic")
        .expect("read child stderr");
    let hits = stderr
        .matches("Token usage is reported but no prompt-cache read tokens were seen")
        .count();
    assert_eq!(hits, 1, "warn-once latch fires exactly once: {stderr}");
    let console = std::fs::read_to_string(artifact_dir.path().join("profile_export_console.txt"))
        .expect("console artifact written");
    assert!(
        console.contains("Token usage is reported but no prompt-cache read tokens were seen"),
        "console artifact carries the oracle's cache hint line: {console}"
    );
}

#[test]
fn stats_interval_changes_raw_duplex_snapshot_cadence() {
    for (name, interval, expect_snapshot) in [
        ("fast", Some(0.05), true),
        ("default", None, false),
        ("zero-dashboard-fallback", Some(0.0), false),
    ] {
        let artifact_dir = tempfile::tempdir().expect("artifact tempdir");
        let (server, url) = spawn_multi_response_server(&[300, 300]);
        let mut request = two_phase_valid_run_request(artifact_dir.path(), &url);
        if let Some(interval) = interval {
            request["run"]["cfg"]["runtime"]["stats_interval"] = json!(interval);
        } else {
            request["run"]["cfg"]["runtime"]
                .as_object_mut()
                .expect("runtime object")
                .remove("stats_interval");
        }
        if name == "zero-dashboard-fallback" {
            request["run"]["cfg"]["runtime"]["ui"] = json!("dashboard");
        }
        let mut child = spawn_engine_duplex(&["--execute-v2"]);
        write_request_frame(&mut child, &request);
        let lines = read_all_stdout_lines_until_terminal(&mut child);
        server
            .join()
            .expect("response server thread does not panic");
        let events: Vec<Value> = lines
            .iter()
            .map(|line| serde_json::from_str(line).expect("stdout line is JSON"))
            .collect();
        assert_eq!(events.last().unwrap()["event"], "run_terminal", "{name}");
        assert_eq!(
            events
                .iter()
                .any(|event| event["event"] == "metrics_snapshot"),
            expect_snapshot,
            "{name}: raw duplex events={events:#?}"
        );
        assert_eq!(child.wait().expect("engine exit").code(), Some(0), "{name}");
    }
}

/// The sharded (`workers > 1`) analogue of
/// `execute_emits_metrics_snapshot_before_terminal`: a real `--execute-v2`
/// run dispatched across two thread-per-core shards
/// (`run_sharded_scheduled` in the engine's sharded scheduled phase) must
/// still emit at least one `metrics_snapshot` `RunEventV2` before its
/// `run_terminal`, proving the coordinator's cross-shard heartbeat merge
/// (the engine's sharded live execution path) is genuinely wired end to
/// end, not just unit-tested in isolation.
///
/// This is real (not dry-run) execution against real TCP servers with real
/// wall-clock delays, so it asserts presence/shape rather than exact values:
/// sharded scheduling requires a real clock
/// (`sharded_scheduled.rs`'s `ensure!(!coordinator_clock.is_virtual(), ...)`)
/// and each shard's cadence gate is itself wall-clock-driven.
#[test]
fn execute_emits_metrics_snapshot_before_terminal_with_sharded_workers() {
    let artifact_dir = tempfile::tempdir().expect("artifact tempdir");
    // Two workers, two phases (warmup + profiling), one request per shard per
    // phase: `Independent` dispatch slices each phase's two requests one per
    // shard. Each response is held open past this fixture's 250ms cadence
    // interval before completing, so the warmup phase's completion publishes
    // a `metrics_snapshot` with the whole profiling phase's ~300ms still
    // ahead of it -- real in-flight time, not a sleep, is what keeps this
    // deterministic against `EventWriterHandle::finish`'s "discard any
    // pending coalesced snapshot" behavior.
    let (server, url) = spawn_multi_response_server(&[300, 300, 300, 300]);
    let mut child = spawn_engine_duplex(&["--execute-v2"]);
    let mut request = sharded_two_phase_valid_run_request(artifact_dir.path(), &url, 2);
    // The sharded presentation/metrics fold this test asserts only exists on
    // the sliced admission mode; an unauthored dispatch resolves to
    // `Centralized`, whose single issuer presents one shard for the whole
    // worker pool. Pin the mode the fixture was written for, and give the
    // corpus one conversation per worker so the corpus-size worker cap keeps
    // the grid at two.
    request["run"]["cfg"]["runtime"]["dispatch"] = json!("independent");
    request["run"]["cfg"]["datasets"][0]["entries"] = json!(2);
    write_request_frame(&mut child, &request);
    let lines = read_all_stdout_lines_until_terminal(&mut child);
    server
        .join()
        .expect("response server thread does not panic");
    let events: Vec<Value> = lines
        .iter()
        .map(|line| serde_json::from_str(line).expect("stdout line is JSON"))
        .collect();
    assert_eq!(events[0]["event"], "run_started");
    let terminal_index = events.len() - 1;
    assert_eq!(events[terminal_index]["event"], "run_terminal");
    let snapshot_index = events
        .iter()
        .position(|event| event["event"] == "metrics_snapshot");
    assert!(
        snapshot_index.is_some(),
        "expected at least one metrics_snapshot event from the sharded coordinator; \
         got {events:#?}"
    );
    let snapshot_index = snapshot_index.expect("checked above");
    assert!(
        snapshot_index > 0 && snapshot_index < terminal_index,
        "metrics_snapshot must land strictly between run_started and run_terminal; \
         snapshot_index={snapshot_index} terminal_index={terminal_index} events={events:#?}"
    );
    let snapshot = &events[snapshot_index];
    assert_eq!(snapshot["protocol_version"], 2);
    // Sharded local execution publishes `Run` scope only (see
    // `sharded_live.rs`'s module docs) -- unlike the single-thread path,
    // which also publishes per-phase scopes.
    assert_eq!(snapshot["scope"], json!({"kind": "run"}));
    // Single-process local sharding: coverage is trivially complete
    // regardless of shard count, distinct from the cross-process
    // `WorkerGroupLiveSnapshotV2` concept.
    assert_eq!(
        snapshot["coverage"],
        json!({
            "worker_groups_observed": 1,
            "worker_groups_expected": 1,
            "stale_worker_groups": []
        })
    );
    // The first cadence tick can fire before any response completes (the
    // 250ms interval vs this fixture's 300ms responses), so the earliest
    // snapshot may legitimately carry an empty fold; the populated one the
    // warmup phase's completion publishes must land before the terminal.
    let populated = events[..terminal_index]
        .iter()
        .filter(|event| event["event"] == "metrics_snapshot")
        .find(|event| {
            event["metrics"]
                .as_object()
                .is_some_and(|metrics| !metrics.is_empty())
        })
        .expect("a populated metrics_snapshot before the terminal");
    let metrics = populated["metrics"].as_object().unwrap();
    assert!(metrics.contains_key("request_count"));
    // Catalog-tag-named keys (matching the single-thread live_publisher.rs
    // path's own metrics_snapshot keys, see sharded_live.rs's
    // flatten_heartbeat_metrics) are deliberately NOT asserted present here:
    // this is a real-timing integration test, and by the first snapshot a
    // shard may genuinely have zero completed multi-token responses yet (no
    // inter_token_latency sample), which is not a bug -- see
    // sharded_live.rs's own deterministic unit test
    // (merge_and_snapshot_combines_every_reporting_shard_latest_only) for a
    // synchronous, non-flaky check that every catalog-tag key is populated
    // when the underlying sketches are non-empty.
    let status = child.wait().expect("wait for engine to exit");
    assert_eq!(
        status.code(),
        Some(0),
        "terminal={}",
        events[terminal_index]
    );
}

/// Every execution path's live presentation events: reliable
/// `phase_state` transitions in lifecycle order for both phases, coalesced
/// `phase_progress`, catalog-tagged `live_metrics` with full statistics, and
/// one `worker_status` row per execution unit, all strictly decodable and on
/// the shared sequence.
fn assert_live_presentation(events: &[Value], workers: usize) {
    use aiperf_core::protocol::runner_v2::event::{
        LiveMetricsV2, PhaseProgressV2, PhaseStateV2, WorkerStatusV2,
    };
    let of = |kind: &str| -> Vec<&Value> {
        events
            .iter()
            .filter(|event| event["event"] == kind)
            .collect()
    };
    let sequences: Vec<u64> = events
        .iter()
        .map(|event| event["sequence"].as_u64().expect("sequence"))
        .collect();
    assert!(
        sequences.windows(2).all(|pair| pair[0] < pair[1]),
        "{sequences:?}"
    );

    let states: Vec<PhaseStateV2> = of("phase_state")
        .into_iter()
        .map(|event| serde_json::from_value(event.clone()).expect("strict phase_state"))
        .collect();
    for phase in ["warmup", "profiling"] {
        let lifecycle: Vec<(String, u64)> = states
            .iter()
            .filter(|state| state.phase_name == phase)
            .map(|state| {
                (
                    serde_json::to_value(state.state)
                        .unwrap()
                        .as_str()
                        .unwrap()
                        .to_owned(),
                    state.revision,
                )
            })
            .collect();
        assert_eq!(
            lifecycle,
            [
                ("created".to_owned(), 0),
                ("started".to_owned(), 1),
                ("sending_complete".to_owned(), 2),
                ("complete".to_owned(), 3)
            ],
            "{phase}: {states:#?}"
        );
    }
    let completed = states
        .iter()
        .find(|state| state.phase_name == "profiling" && state.completion_reason.is_some())
        .expect("profiling completion");
    assert_eq!(
        serde_json::to_value(completed.completion_reason).unwrap(),
        "completed"
    );

    let progress: Vec<PhaseProgressV2> = of("phase_progress")
        .into_iter()
        .map(|event| serde_json::from_value(event.clone()).expect("strict phase_progress"))
        .collect();
    assert!(!progress.is_empty(), "no phase_progress: {events:#?}");
    for update in &progress {
        let stats = &update.stats;
        assert!(
            stats.requests_completed <= stats.requests_sent,
            "{update:#?}"
        );
        // Wall-clock Unix nanoseconds (after 2020-01-01).
        assert!(
            update.observed_at_ns > 1_577_836_800_000_000_000,
            "{update:#?}"
        );
        if let Some(start) = stats.start_ns {
            assert!(start > 1_577_836_800_000_000_000 && start <= update.observed_at_ns);
        }
    }

    let live: Vec<LiveMetricsV2> = of("live_metrics")
        .into_iter()
        .map(|event| serde_json::from_value(event.clone()).expect("strict live_metrics"))
        .collect();
    let latency = live
        .iter()
        .flat_map(|table| &table.metrics)
        .find(|metric| metric.tag == "request_latency" && metric.count.is_some())
        .unwrap_or_else(|| panic!("catalog request_latency in live_metrics: {live:#?}"));
    assert_eq!(latency.unit, "ms");
    assert!(latency.min.unwrap() <= latency.avg.unwrap());
    assert!(latency.avg.unwrap() <= latency.max.unwrap());
    assert!(latency.p50.is_some() && latency.p99.is_some());
    // The realtime block renders the oracle's p50/p75/p95/p99 latency
    // columns, so the producer must carry both extra percentiles.
    assert!(latency.p75.is_some(), "live_metrics p75: {latency:#?}");
    assert!(latency.p95.is_some(), "live_metrics p95: {latency:#?}");
    // The matching metrics_snapshot carries the same catalog-tag averages.
    assert!(
        of("metrics_snapshot")
            .iter()
            .any(|snapshot| snapshot["metrics"].get("request_latency").is_some()),
        "catalog tags in metrics_snapshot: {events:#?}"
    );

    let workers_tables: Vec<WorkerStatusV2> = of("worker_status")
        .into_iter()
        .map(|event| serde_json::from_value(event.clone()).expect("strict worker_status"))
        .collect();
    let last = workers_tables.last().expect("worker_status");
    let ids: Vec<&str> = last
        .workers
        .iter()
        .map(|worker| worker.worker_id.as_str())
        .collect();
    let expected: Vec<String> = (0..workers)
        .map(|index| format!("worker_{index}"))
        .collect();
    assert_eq!(ids, expected, "{workers_tables:#?}");
    for worker in &last.workers {
        assert!(worker.tasks_completed + worker.tasks_failed <= worker.tasks_total);
        // A shard's row exists before its first report (idle, unsampled);
        // the terminal may supersede the final table, so only sampled rows
        // are checked for health.
        if cfg!(target_os = "linux") && worker.read_chars.is_some() {
            assert!(worker.write_chars.is_some());
            // RSS is process-wide: present for the single engine, absent per shard.
            assert_eq!(worker.rss_bytes.is_some(), workers == 1, "{worker:#?}");
        }
    }
}

#[test]
fn execute_emits_live_presentation_events_single_thread() {
    let artifact_dir = tempfile::tempdir().expect("artifact tempdir");
    let (server, url) = spawn_multi_response_server(&[300, 300]);
    let mut child = spawn_engine_duplex(&["--execute-v2"]);
    write_request_frame(
        &mut child,
        &two_phase_valid_run_request(artifact_dir.path(), &url),
    );
    let lines = read_all_stdout_lines_until_terminal(&mut child);
    server.join().expect("response server");
    let events: Vec<Value> = lines
        .iter()
        .map(|line| serde_json::from_str(line).expect("stdout line is JSON"))
        .collect();
    assert_live_presentation(&events, 1);
    // The single-thread path's phase-scoped tables carry that phase's metrics.
    assert!(
        events.iter().any(|event| event["event"] == "live_metrics"
            && event["scope"]["kind"] == "phase"
            && event["metrics"]
                .as_array()
                .is_some_and(|metrics| !metrics.is_empty())),
        "non-empty phase-scoped live_metrics: {events:#?}"
    );
    assert_eq!(child.wait().expect("engine exit").code(), Some(0));
}

/// The sharded coordinator's metric tables: run-scoped tables over every
/// record, plus profiling phase-scoped tables over the profiling records only
/// — never a warmup-scoped table. The fixture runs `per_phase` requests in
/// each of its warmup and profiling phases, so a profiling table counting
/// more than `per_phase` requests would have folded warmup records in.
/// Terminal coalescing may supersede a final offer, so each scope is
/// required at least once and bounded on every table rather than pinned to
/// a final count.
fn assert_sharded_metric_scopes(events: &[Value], per_phase: u64) {
    let request_count = |event: &Value| -> Option<f64> {
        event["metrics"].as_array().and_then(|metrics| {
            metrics
                .iter()
                .find(|metric| metric["tag"] == "request_count")
                .and_then(|metric| metric["avg"].as_f64())
        })
    };
    let live: Vec<&Value> = events
        .iter()
        .filter(|event| event["event"] == "live_metrics")
        .collect();
    for table in &live {
        let scope = &table["scope"];
        assert!(
            scope["kind"] == "run"
                || (scope["kind"] == "phase" && scope["phase_name"] == "profiling"),
            "only run and profiling scopes are published: {table:#}"
        );
    }
    let run: Vec<&&Value> = live
        .iter()
        .filter(|table| table["scope"]["kind"] == "run")
        .collect();
    let profiling: Vec<&&Value> = live
        .iter()
        .filter(|table| table["scope"]["kind"] == "phase")
        .collect();
    assert!(!run.is_empty(), "run-scoped live_metrics: {events:#?}");
    assert!(
        !profiling.is_empty(),
        "profiling phase-scoped live_metrics: {events:#?}"
    );
    // A profiling table counting warmup records would exceed `per_phase` as
    // soon as any warmup record folded in beside a profiling one. Both scopes
    // of one tick share its `observed_at_ns`, so a surviving sibling pair is
    // also compared: the profiling slice never exceeds the run table, and
    // once the run table holds every record of both phases the profiling
    // slice holds exactly the profiling ones. Shard deltas (and a completed
    // phase's late tail) may fold in any order, so no tighter per-tick bound
    // holds; the deterministic separation proof is
    // `sharded_live::presentation_publishes_a_profiling_scope_that_excludes_warmup`.
    for table in &profiling {
        let count = request_count(table).unwrap_or(0.0);
        assert!(
            count <= per_phase as f64,
            "a profiling table must exclude warmup records: {table:#}"
        );
        if let Some(sibling) = run
            .iter()
            .find(|run| run["observed_at_ns"] == table["observed_at_ns"])
        {
            let run_count = request_count(sibling).unwrap_or(0.0);
            assert!(count <= run_count, "profiling {table:#} vs run {sibling:#}");
            if run_count == (2 * per_phase) as f64 {
                assert_eq!(
                    count, per_phase as f64,
                    "profiling {table:#} vs run {sibling:#}"
                );
            }
        }
    }
    // Revisions increase strictly within each scope.
    for scope in [&run, &profiling] {
        let revisions: Vec<u64> = scope
            .iter()
            .map(|table| table["revision"].as_u64().expect("revision"))
            .collect();
        assert!(
            revisions.windows(2).all(|pair| pair[0] < pair[1]),
            "{revisions:?}"
        );
    }
}

#[test]
fn execute_emits_live_presentation_events_with_sharded_workers() {
    let artifact_dir = tempfile::tempdir().expect("artifact tempdir");
    let (server, url) = spawn_multi_response_server(&[300, 300, 300, 300]);
    let mut request = sharded_two_phase_valid_run_request(artifact_dir.path(), &url, 2);
    request["run"]["cfg"]["runtime"]["stats_interval"] = json!(0.05);
    // The per-worker `worker_status` rows this test asserts exist only on the
    // sliced admission modes; an unauthored dispatch resolves to
    // `Centralized`, whose single issuer presents one shard for the whole
    // worker pool. Pin the mode the fixture was written for.
    request["run"]["cfg"]["runtime"]["dispatch"] = json!("independent");
    // A one-entry corpus clamps the run to one worker ("corpus_size"); give
    // each shard its own sampleable conversation so the run really shards.
    request["run"]["cfg"]["datasets"][0]["entries"] = json!(4);
    let mut child = spawn_engine_duplex(&["--execute-v2"]);
    write_request_frame(&mut child, &request);
    let lines = read_all_stdout_lines_until_terminal(&mut child);
    server.join().expect("response server");
    let events: Vec<Value> = lines
        .iter()
        .map(|line| serde_json::from_str(line).expect("stdout line is JSON"))
        .collect();
    assert_sharded_metric_scopes(&events, 2);
    assert_live_presentation(&events, 2);
    assert_eq!(child.wait().expect("engine exit").code(), Some(0));
}

#[test]
fn stats_interval_changes_sharded_duplex_snapshot_cadence() {
    for (interval, expects_periodic_snapshots) in [(Some(0.05), true), (None, false)] {
        let artifact_dir = tempfile::tempdir().expect("artifact tempdir");
        let (server, url) = spawn_multi_response_server(&[300, 300, 300, 300]);
        let mut request = sharded_two_phase_valid_run_request(artifact_dir.path(), &url, 2);
        if let Some(interval) = interval {
            request["run"]["cfg"]["runtime"]["stats_interval"] = json!(interval);
        } else {
            request["run"]["cfg"]["runtime"]
                .as_object_mut()
                .expect("runtime object")
                .remove("stats_interval");
        }
        let mut child = spawn_engine_duplex(&["--execute-v2"]);
        write_request_frame(&mut child, &request);
        let lines = read_all_stdout_lines_until_terminal(&mut child);
        server
            .join()
            .expect("response server thread does not panic");
        let events: Vec<Value> = lines
            .iter()
            .map(|line| serde_json::from_str(line).expect("stdout line is JSON"))
            .collect();
        assert_eq!(events.last().unwrap()["event"], "run_terminal");
        // Each scope is its own cadence; the run scope is the one this
        // assertion pins (the profiling scope rides the same ticks).
        let snapshots: Vec<&Value> = events
            .iter()
            .filter(|event| event["event"] == "metrics_snapshot" && event["scope"]["kind"] == "run")
            .collect();
        let phase_snapshots: Vec<&Value> = events
            .iter()
            .filter(|event| {
                event["event"] == "metrics_snapshot" && event["scope"]["kind"] == "phase"
            })
            .collect();
        if !expects_periodic_snapshots {
            assert!(
                phase_snapshots.len() <= 1,
                "default interval must not publish periodic phase snapshots: {events:#?}"
            );
            if let Some(snapshot) = phase_snapshots.first() {
                assert_eq!(snapshot["scope"]["phase_name"], "profiling");
                assert_eq!(
                    snapshot["metrics"]["request_count"],
                    json!(2.0),
                    "the final profiling offer holds the two profiling records only"
                );
            }
        }
        if expects_periodic_snapshots {
            // A lone final offer does not establish periodic publication.
            assert!(
                snapshots.len() >= 2,
                "interval={interval:?}: raw duplex events={events:#?}"
            );
        } else {
            // The short run is below the default display interval. Its final
            // full cumulative offer may reach stdout or be terminal-coalesced.
            assert!(
                snapshots.len() <= 1,
                "default interval must not publish periodic snapshots: {events:#?}"
            );
            if let Some(snapshot) = snapshots.first() {
                assert_eq!(
                    snapshot["metrics"]["request_count"],
                    json!(4.0),
                    "the permitted final offer must contain all four successful records"
                );
            }
        }
        assert_eq!(child.wait().expect("engine exit").code(), Some(0));
    }
}

#[test]
fn execute_emits_run_started_before_terminal() {
    let artifact_dir = tempfile::tempdir().expect("artifact tempdir");
    let (server, url) = spawn_single_chat_response_server();
    let mut child = spawn_engine_duplex(&["--execute-v2"]);
    write_request_frame(
        &mut child,
        &minimal_valid_run_request(artifact_dir.path(), &url, 1, 1),
    );
    let lines = read_all_stdout_lines_until_terminal(&mut child);
    server
        .join()
        .expect("response server thread does not panic");
    assert!(!lines.is_empty(), "expected at least a terminal line");
    let first: Value = serde_json::from_str(&lines[0]).expect("first line is JSON");
    assert_eq!(first["event"], "run_started");
    let last: Value = serde_json::from_str(lines.last().unwrap()).expect("last line is JSON");
    assert_eq!(last["event"], "run_terminal");
    let status = child.wait().expect("wait for engine to exit");
    assert_eq!(status.code(), Some(0), "terminal={last}");
}

/// Proves the engine process exits promptly on its own after writing its
/// terminal event, without needing to be signaled. The Python-side
/// terminate/kill/reap ladder (Task 24) sends SIGTERM only if the process is
/// still alive after its first stdin-close wait; this pins the engine half
/// of that contract: `run_v2_direct` joins both threads and calls
/// `std::process::exit` synchronously right after emitting `run_terminal`
/// (see Task 12), so no external signal should ever be required in the
/// common case.
#[test]
fn process_exits_promptly_after_terminal_event_without_being_signaled() {
    let artifact_dir = tempfile::tempdir().expect("artifact tempdir");
    let (server, url) = spawn_single_chat_response_server();
    let mut child = spawn_engine_duplex(&["--execute-v2"]);
    write_request_frame(
        &mut child,
        &minimal_valid_run_request(artifact_dir.path(), &url, 1, 1),
    );
    let _lines = read_all_stdout_lines_until_terminal(&mut child);
    server
        .join()
        .expect("response server thread does not panic");
    let status = child
        .wait_timeout(Duration::from_secs(2))
        .expect("wait_timeout")
        .expect("process exits within 2s of its own terminal event, unsignaled");
    assert!(status.success() || status.code() == Some(1));
}

/// A signal during export arrives after the immutable report cutoff. The
/// terminal must agree with native JSON and every successful exporter.
#[cfg(all(target_os = "linux", debug_assertions))]
#[test]
fn export_time_signal_preserves_committed_report_terminal_agreement() {
    for signal in [
        nix::sys::signal::Signal::SIGINT,
        nix::sys::signal::Signal::SIGTERM,
    ] {
        let artifact_dir = tempfile::tempdir().unwrap();
        let (server, url) = spawn_single_chat_response_server();
        let mut child = spawn_engine_duplex_with_env(
            &["--execute-v2"],
            &[("AIPERF_TEST_EXPORT_PAUSE_MS", "1000")],
        );
        let stderr = child.stderr.take().unwrap();
        let (gate_tx, gate_rx) = mpsc::channel();
        let stderr_reader = std::thread::spawn(move || {
            let mut transcript = String::new();
            for line in BufReader::new(stderr).lines() {
                let line = line.unwrap();
                if line.contains("trusted test export gate entered") {
                    let _ = gate_tx.send(());
                }
                transcript.push_str(&line);
                transcript.push('\n');
            }
            transcript
        });
        let mut request = minimal_valid_run_request(artifact_dir.path(), &url, 1, 1);
        // This is an export-cutoff proof, not a synthetic-corpus benchmark.
        // Literal input keeps corpus preparation out of the export-gate budget.
        request["run"]["cfg"]["datasets"] = json!([{
            "type": "file", "format": "single_turn", "sampling": "sequential",
            "options": {}, "records": [{"text": "hello"}]
        }]);
        request["run"]["cfg"]["export"]["genai_perf"]["enabled"] = json!(true);
        request["run"]["cfg"]["export"]["genai_perf"]["json"] = json!(true);
        write_request_frame(&mut child, &request);
        if let Err(error) = gate_rx.recv_timeout(Duration::from_secs(30)) {
            let _ = child.kill();
            let _ = child.wait();
            panic!(
                "export gate: {error}; stderr={}",
                stderr_reader.join().unwrap()
            );
        }
        nix::sys::signal::kill(nix::unistd::Pid::from_raw(child.id() as i32), signal).unwrap();
        let lines = read_all_stdout_lines_until_terminal(&mut child);
        let terminal: Value = serde_json::from_str(lines.last().unwrap()).unwrap();
        let status = child.wait_timeout(Duration::from_secs(5)).unwrap().unwrap();
        let stderr = stderr_reader.join().unwrap();
        server.join().unwrap();
        assert_eq!(terminal["outcome"], "succeeded", "{terminal}; {stderr}");
        assert_eq!(terminal["success"], true);
        assert!(terminal["summary_observation"].is_object());
        assert_eq!(status.code(), Some(0), "{stderr}");
        let native: Value = serde_json::from_slice(
            &std::fs::read(artifact_dir.path().join("aiperf-v2.json")).unwrap(),
        )
        .unwrap();
        let exported: Value = serde_json::from_slice(
            &std::fs::read(artifact_dir.path().join("profile_export_aiperf.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(native["summary"]["was_cancelled"], false);
        assert_eq!(exported["was_cancelled"], false);
    }
}

/// Exercise the select branch after execution has yielded with an already
/// committed merged report, not merely cancellation before select entry.
#[cfg(all(target_os = "linux", feature = "distributed", debug_assertions))]
#[test]
fn distributed_post_commit_signal_preserves_report_and_normal_finalization() {
    distributed_report_cutoff_signal(false);
}

/// Cancellation latches in the same synchronous execution poll immediately
/// before commitment, after select already polled cancellation pending.
#[cfg(all(target_os = "linux", feature = "distributed", debug_assertions))]
#[test]
fn distributed_pre_commit_signal_preserves_cancelled_report_and_normal_finalization() {
    distributed_report_cutoff_signal(true);
}

#[cfg(all(target_os = "linux", feature = "distributed", debug_assertions))]
fn distributed_report_cutoff_signal(was_cancelled: bool) {
    let gate_marker = if was_cancelled {
        "trusted test distributed pre-commit gate entered"
    } else {
        "trusted test distributed post-commit gate entered"
    };
    let _process_gate = HEAVY_PROCESS_GATE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for signal in [
        nix::sys::signal::Signal::SIGINT,
        nix::sys::signal::Signal::SIGTERM,
    ] {
        let artifact_dir = tempfile::tempdir().unwrap();
        let (server, url) = spawn_concurrent_chat_server(2, Duration::from_millis(50), None);
        let mut request = minimal_valid_run_request(artifact_dir.path(), &url, 2, 2);
        request["run"]["cfg"]["runtime"]["worker_groups"] = json!(2);
        request["run"]["cfg"]["runtime"]["workers"] = json!(2);
        request["run"]["cfg"]["datasets"][0]["entries"] = json!(2);
        request["run"]["cfg"]["export"]["genai_perf"]["enabled"] = json!(true);
        request["run"]["cfg"]["export"]["genai_perf"]["json"] = json!(true);
        request["run"]["cfg"]["artifacts"]["raw_path"] = json!("profile_export_raw.jsonl");
        request["run"]["cfg"]["artifacts"]["records_path"] = json!("profile_export.jsonl");
        let mut envs = vec![("AIPERF_TEST_DISTRIBUTED_POST_COMMIT_PAUSE_MS", "1000")];
        if was_cancelled {
            envs.push(("AIPERF_TEST_DISTRIBUTED_PRE_COMMIT_PAUSE_MS", "1000"));
        }
        let mut child = spawn_engine_duplex_with_env(&["--execute-v2"], &envs);
        let stderr = child.stderr.take().unwrap();
        let (gate_tx, gate_rx) = mpsc::channel();
        let stderr_reader = std::thread::spawn(move || {
            let mut transcript = String::new();
            for line in BufReader::new(stderr).lines() {
                let line = line.unwrap();
                if line.contains(gate_marker) {
                    let _ = gate_tx.send(());
                }
                transcript.push_str(&line);
                transcript.push('\n');
            }
            transcript
        });
        let stdout = child.stdout.take().unwrap();
        let (events_tx, events_rx) = mpsc::channel();
        let stdout_reader = std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                let line = line.unwrap();
                let _ = events_tx.send(serde_json::from_str::<Value>(&line).unwrap());
            }
        });
        write_request_frame(&mut child, &request);
        if let Err(error) = gate_rx.recv_timeout(Duration::from_secs(30)) {
            let _ = child.kill();
            let _ = child.wait();
            panic!(
                "distributed gate: {error}; stderr={}",
                stderr_reader.join().unwrap()
            );
        }
        nix::sys::signal::kill(nix::unistd::Pid::from_raw(child.id() as i32), signal).unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut events = Vec::new();
        loop {
            match events_rx.recv_timeout(deadline.saturating_duration_since(Instant::now())) {
                Ok(event) => {
                    let terminal = event["event"] == "run_terminal";
                    events.push(event);
                    if terminal {
                        break;
                    }
                }
                Err(error) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    panic!(
                        "distributed terminal: {error}; events={events:?}; stderr={}",
                        stderr_reader.join().unwrap()
                    );
                }
            }
        }
        let status = child.wait_timeout(Duration::from_secs(5)).unwrap().unwrap();
        let stderr = stderr_reader.join().unwrap();
        stdout_reader.join().unwrap();
        server.join().unwrap();
        let terminal = events.last().unwrap();
        assert!(
            stderr.contains("trusted test distributed post-commit cancellation branch entered"),
            "signal did not exercise the selected post-commit branch: {stderr}"
        );
        assert_eq!(
            terminal["outcome"],
            if was_cancelled {
                "cancelled"
            } else {
                "succeeded"
            },
            "{events:?}; {stderr}"
        );
        assert_eq!(terminal["success"], !was_cancelled);
        assert!(terminal["summary_observation"].is_object());
        let expected_exit = if !was_cancelled {
            0
        } else if signal == nix::sys::signal::Signal::SIGTERM {
            143
        } else {
            130
        };
        assert_eq!(status.code(), Some(expected_exit), "{stderr}");
        if was_cancelled {
            assert_eq!(terminal["stage"], "execution");
        }
        assert!(events_rx.try_recv().is_err(), "frames followed terminal");
        assert!(
            !stderr.contains("worker groups did not acknowledge cancel before escalation"),
            "{stderr}"
        );
        let native: Value = serde_json::from_slice(
            &std::fs::read(artifact_dir.path().join("aiperf-v2.json")).unwrap(),
        )
        .unwrap();
        let exported: Value = serde_json::from_slice(
            &std::fs::read(artifact_dir.path().join("profile_export_aiperf.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(native["summary"]["was_cancelled"], was_cancelled);
        assert_eq!(exported["was_cancelled"], was_cancelled);
        assert_eq!(
            terminal["report_path"],
            artifact_dir
                .path()
                .canonicalize()
                .unwrap()
                .join("aiperf-v2.json")
                .to_str()
                .unwrap()
        );
        let raw =
            std::fs::read_to_string(artifact_dir.path().join("profile_export_raw.jsonl")).unwrap();
        assert_eq!(raw.lines().count(), 2, "partial record artifacts were lost");
    }
}

#[test]
fn cancel_control_command_produces_accepted_control_result_and_cancelled_terminal() {
    let artifact_dir = tempfile::tempdir().expect("artifact tempdir");
    let (_listener, url) = blackhole_listener();
    let mut child = spawn_engine_duplex(&["--execute-v2"]);
    write_request_frame(
        &mut child,
        &minimal_valid_run_request(artifact_dir.path(), &url, 1000, 8),
    );
    write_control_frame(&mut child, "cmd-1", "cancel");
    let lines = read_all_stdout_lines_until_terminal(&mut child);
    let control_result = lines
        .iter()
        .map(|line| serde_json::from_str::<Value>(line).unwrap())
        .find(|value| value["event"] == "control_result")
        .expect("a control_result event was emitted");
    assert_eq!(control_result["command_id"], "cmd-1");
    assert_eq!(control_result["outcome"], "accepted");
    let terminal: Value = serde_json::from_str(lines.last().unwrap()).unwrap();
    assert_eq!(terminal["event"], "run_terminal");
    assert_eq!(terminal["outcome"], "cancelled");
    assert_eq!(terminal["success"], false);
    let status = child.wait().expect("wait for engine to exit");
    assert_eq!(status.code(), Some(130), "terminal={terminal}");
}

#[cfg(feature = "distributed")]
#[test]
fn distributed_execute_accepts_pipelined_cancel_after_run_started() {
    let _process_gate = HEAVY_PROCESS_GATE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let artifact_dir = tempfile::tempdir().expect("artifact tempdir");
    let (_listener, url) = blackhole_listener();
    let mut request = minimal_valid_run_request(artifact_dir.path(), &url, 1000, 8);
    request["run"]["cfg"]["runtime"]["worker_groups"] = json!(2);
    request["run"]["cfg"]["runtime"]["workers"] = json!(2);
    let benchmark_id = request["run"]["benchmark_id"].clone();
    let mut child = spawn_engine_duplex(&["--execute-v2"]);
    write_request_frame(&mut child, &request);
    write_control_frame(&mut child, "distributed-cancel", "cancel");
    let lines = read_all_stdout_lines_until_terminal(&mut child);
    let events: Vec<Value> = lines
        .iter()
        .map(|line| serde_json::from_str(line).expect("typed JSON event"))
        .collect();
    assert_eq!(events.first().expect("run_started")["event"], "run_started");
    assert!(
        events
            .iter()
            .all(|event| event["benchmark_id"] == benchmark_id)
    );
    let control = events
        .iter()
        .find(|event| event["event"] == "control_result")
        .expect("pipelined cancel received a control result");
    assert_eq!(control["command_id"], "distributed-cancel");
    assert_eq!(control["outcome"], "accepted");
    let terminal = events.last().expect("run_terminal");
    assert_eq!(terminal["event"], "run_terminal");
    assert_eq!(terminal["outcome"], "cancelled");
    assert_eq!(child.wait().expect("wait for controller").code(), Some(130));
}

/// Cancelling warmup leaves no profiling results, so the controller skips the
/// exporter plane. The merged private Parquet input must still be cleaned up.
#[cfg(feature = "distributed")]
#[test]
fn distributed_cancelled_warmup_removes_merged_server_metrics_parquet_wire() {
    let _process_gate = HEAVY_PROCESS_GATE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let artifact_dir = tempfile::tempdir().expect("artifact tempdir");
    let (_listener, url) = blackhole_listener();
    let mut request = minimal_valid_run_request(artifact_dir.path(), &url, 1000, 8);
    let cfg = &mut request["run"]["cfg"];
    cfg["runtime"]["worker_groups"] = json!(2);
    cfg["runtime"]["workers"] = json!(2);
    cfg["datasets"][0]["entries"] = json!(2);
    let profiling = cfg["phases"][0].clone();
    let mut warmup = profiling.clone();
    warmup["name"] = json!("warmup");
    warmup["exclude_from_results"] = json!(true);
    cfg["phases"] = json!([warmup, profiling]);
    cfg["server_metrics"] = json!({
        "enabled": true,
        "formats": ["parquet"],
        "urls": [format!("{url}/metrics")],
        "discovery": {"mode":"disabled","namespace":null,"label_selector":null}
    });

    let mut child = spawn_engine_duplex(&["--execute-v2"]);
    let stdout = child.stdout.take().expect("stdout pipe");
    let stderr = child.stderr.take().expect("stderr pipe");
    let (tx, rx) = mpsc::channel();
    let stdout_reader = std::thread::spawn(move || {
        for line in BufReader::new(stdout).lines() {
            if tx.send(line).is_err() {
                break;
            }
        }
    });
    let stderr_reader = std::thread::spawn(move || {
        let mut bytes = Vec::new();
        BufReader::new(stderr)
            .read_to_end(&mut bytes)
            .expect("drain stderr");
        bytes
    });
    write_request_frame(&mut child, &request);
    let deadline = Instant::now() + controller_event_budget();
    let mut events = Vec::new();
    let mut sent_cancel = false;
    loop {
        let line = match rx.recv_timeout(deadline.saturating_duration_since(Instant::now())) {
            Ok(line) => line.expect("complete stdout frame"),
            Err(error) => {
                let _ = child.kill();
                let _ = child.wait();
                stdout_reader.join().expect("join stdout reader");
                let stderr = stderr_reader.join().expect("join stderr reader");
                panic!(
                    "bounded controller event: {error}; events={events:?}; stderr={}",
                    String::from_utf8_lossy(&stderr)
                );
            }
        };
        let event: Value = serde_json::from_str(&line).expect("typed stdout event");
        if !sent_cancel
            && event["event"] == "phase_state"
            && event["phase_name"] == "warmup"
            && event["state"] == "started"
        {
            write_control_frame(&mut child, "cancel-warmup", "cancel");
            sent_cancel = true;
        }
        let terminal = event["event"] == "run_terminal";
        events.push(event);
        if terminal {
            break;
        }
    }
    let status = child.wait_timeout(Duration::from_secs(5)).unwrap();
    if status.is_none() {
        let _ = child.kill();
        let _ = child.wait();
    }
    stdout_reader.join().expect("join stdout reader");
    let stderr = stderr_reader.join().expect("join stderr reader");
    let stderr = String::from_utf8_lossy(&stderr);
    assert!(sent_cancel, "warmup did not start: {events:?}; {stderr}");
    let terminal = events.last().expect("terminal event");
    assert_eq!(terminal["outcome"], "cancelled", "{terminal}; {stderr}");
    assert_eq!(status.and_then(|status| status.code()), Some(130));
    let native: Value =
        serde_json::from_slice(&std::fs::read(artifact_dir.path().join("aiperf-v2.json")).unwrap())
            .unwrap();
    assert_eq!(native["summary"]["was_cancelled"], true);
    assert!(
        !artifact_dir
            .path()
            .join("profile_export_aiperf.json")
            .exists()
    );
    assert!(
        !artifact_dir
            .path()
            .join(".aiperf_results_ready.json")
            .exists()
    );
    assert!(
        !artifact_dir
            .path()
            .join(".aiperf-server-metrics-parquet-wire.jsonl")
            .exists(),
        "the no-results controller must not leave its merged private wire: {events:?}; {stderr}"
    );
}

/// A local cancelled warmup also skips every exporter. Use a reachable scrape
/// endpoint so finalization writes a nonempty private wire before that guard.
#[cfg(feature = "distributed")]
#[test]
fn single_process_cancelled_warmup_removes_nonempty_server_metrics_parquet_wire() {
    let _process_gate = HEAVY_PROCESS_GATE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let artifact_dir = tempfile::tempdir().expect("artifact tempdir");
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind metrics fixture");
    listener.set_nonblocking(true).unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let (stop_tx, stop_rx) = mpsc::channel();
    let server = std::thread::spawn(move || {
        let deadline = Instant::now() + controller_event_budget();
        let mut scrapes = 0;
        while Instant::now() < deadline && stop_rx.try_recv().is_err() {
            let (mut stream, _) = match listener.accept() {
                Ok(connection) => connection,
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(5));
                    continue;
                }
                Err(error) => panic!("accept local metrics fixture: {error}"),
            };
            stream.set_nonblocking(false).unwrap();
            stream
                .set_read_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            let mut request = Vec::new();
            let mut buffer = [0u8; 4096];
            while !request.windows(4).any(|bytes| bytes == b"\r\n\r\n") {
                let count = stream.read(&mut buffer).unwrap_or(0);
                if count == 0 {
                    break;
                }
                request.extend_from_slice(&buffer[..count]);
            }
            if !request.windows(4).any(|bytes| bytes == b"\r\n\r\n") {
                // Cancellation may close an in-flight inference request early.
                continue;
            }
            if request.starts_with(b"GET /metrics ") {
                scrapes += 1;
                let body = "# TYPE local_gauge gauge\nlocal_gauge 11\n";
                let response = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/plain; version=0.0.4\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                stream.write_all(response.as_bytes()).unwrap();
            } else {
                // Never respond to inference. Cancellation closes this socket.
                loop {
                    let count = stream.read(&mut buffer).unwrap_or(0);
                    if count == 0 {
                        break;
                    }
                }
            }
        }
        scrapes
    });

    let mut request = minimal_valid_run_request(artifact_dir.path(), &url, 1000, 1);
    let cfg = &mut request["run"]["cfg"];
    cfg["runtime"]["workers"] = json!(1);
    let profiling = cfg["phases"][0].clone();
    let mut warmup = profiling.clone();
    warmup["name"] = json!("warmup");
    warmup["exclude_from_results"] = json!(true);
    cfg["phases"] = json!([warmup, profiling]);
    cfg["server_metrics"] = json!({
        "enabled": true,
        "formats": ["parquet"],
        "urls": [format!("{url}/metrics")],
        "discovery": {"mode":"disabled","namespace":null,"label_selector":null}
    });

    let mut child = spawn_engine_duplex(&["--execute-v2"]);
    let stdout = child.stdout.take().expect("stdout pipe");
    let stderr = child.stderr.take().expect("stderr pipe");
    let (tx, rx) = mpsc::channel();
    let stdout_reader = std::thread::spawn(move || {
        for line in BufReader::new(stdout).lines() {
            if tx.send(line).is_err() {
                break;
            }
        }
    });
    let stderr_reader = std::thread::spawn(move || {
        let mut bytes = Vec::new();
        BufReader::new(stderr)
            .read_to_end(&mut bytes)
            .expect("drain stderr");
        bytes
    });
    write_request_frame(&mut child, &request);
    let deadline = Instant::now() + controller_event_budget();
    let mut events = Vec::new();
    let mut sent_cancel = false;
    loop {
        let line = match rx.recv_timeout(deadline.saturating_duration_since(Instant::now())) {
            Ok(line) => line.expect("complete stdout frame"),
            Err(error) => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = stop_tx.send(());
                let _ = server.join();
                stdout_reader.join().expect("join stdout reader");
                let stderr = stderr_reader.join().expect("join stderr reader");
                panic!(
                    "bounded local event: {error}; events={events:?}; stderr={}",
                    String::from_utf8_lossy(&stderr)
                );
            }
        };
        let event: Value = serde_json::from_str(&line).expect("typed stdout event");
        if !sent_cancel
            && event["event"] == "phase_state"
            && event["phase_name"] == "warmup"
            && event["state"] == "started"
        {
            write_control_frame(&mut child, "local-cancel-warmup", "cancel");
            sent_cancel = true;
        }
        let terminal = event["event"] == "run_terminal";
        events.push(event);
        if terminal {
            break;
        }
    }
    let status = child.wait_timeout(Duration::from_secs(5)).unwrap();
    if status.is_none() {
        let _ = child.kill();
        let _ = child.wait();
    }
    let _ = stop_tx.send(());
    let scrapes = server.join().expect("join metrics fixture");
    stdout_reader.join().expect("join stdout reader");
    let stderr = stderr_reader.join().expect("join stderr reader");
    let stderr = String::from_utf8_lossy(&stderr);
    assert!(sent_cancel, "warmup did not start: {events:?}; {stderr}");
    assert!(scrapes > 0, "the scrape endpoint must be reachable");
    let terminal = events.last().expect("terminal event");
    assert_eq!(terminal["outcome"], "cancelled", "{terminal}; {stderr}");
    assert_eq!(status.and_then(|status| status.code()), Some(130));
    let native: Value =
        serde_json::from_slice(&std::fs::read(artifact_dir.path().join("aiperf-v2.json")).unwrap())
            .unwrap();
    assert_eq!(native["summary"]["was_cancelled"], true);
    assert!(
        !artifact_dir
            .path()
            .join("profile_export_aiperf.json")
            .exists()
    );
    assert!(
        !artifact_dir
            .path()
            .join(".aiperf_results_ready.json")
            .exists()
    );
    let wire = artifact_dir
        .path()
        .join(".aiperf-server-metrics-parquet-wire.jsonl");
    let leaked_bytes = std::fs::metadata(&wire).map_or(0, |metadata| metadata.len());
    assert!(
        !wire.exists(),
        "local no-results cleanup left {leaked_bytes} private wire bytes after {scrapes} scrapes: {events:?}; {stderr}"
    );
}

#[cfg(all(target_os = "linux", feature = "distributed"))]
#[test]
fn distributed_cancel_after_start_acks_or_escalates_unready_groups() {
    let _process_gate = HEAVY_PROCESS_GATE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    struct ReapOnDrop(Child);
    impl Drop for ReapOnDrop {
        fn drop(&mut self) {
            if self.0.try_wait().ok().flatten().is_none() {
                let _ = self.0.kill();
            }
            let _ = self.0.wait();
        }
    }

    let artifact_dir = tempfile::tempdir().expect("artifact tempdir");
    let marker = artifact_dir.path().join("controller-start.events");
    let (_listener, url) = blackhole_listener();
    let mut request = minimal_valid_run_request(artifact_dir.path(), &url, 1000, 8);
    request["run"]["cfg"]["runtime"]["worker_groups"] = json!(2);
    request["run"]["cfg"]["runtime"]["workers"] = json!(2);
    request["run"]["cfg"]["datasets"][0]["entries"] = json!(2);
    let mut child = ReapOnDrop(spawn_engine_duplex_with_env(
        &["--execute-v2"],
        &[
            (
                "AIPERF_E2E_CONTROLLER_START_MARKER",
                marker.to_str().expect("marker path"),
            ),
            (
                "AIPERF_LOG",
                "warn,aiperf_engine::distributed=debug,aiperf_distributed_artifact=debug,aiperf_distributed_partition=debug",
            ),
        ],
    ));
    let stderr = child.0.stderr.take().expect("controller stderr");
    let stderr_reader = std::thread::spawn(move || {
        let mut bytes = Vec::new();
        BufReader::new(stderr)
            .read_to_end(&mut bytes)
            .expect("drain stderr");
        bytes
    });
    write_request_frame(&mut child.0, &request);
    let startup_deadline = Instant::now() + controller_event_budget();
    while !marker.exists() {
        assert!(
            child
                .0
                .try_wait()
                .expect("check controller startup")
                .is_none(),
            "controller exited before worker groups started"
        );
        assert!(
            Instant::now() < startup_deadline,
            "controller startup timed out"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    write_control_frame(&mut child.0, "after-start-cancel", "cancel");
    let status = child
        .0
        .wait_timeout(controller_event_budget())
        .expect("wait for controller")
        .expect("controller cancel/ack barrier and bounded cleanup finished within deadline");
    let lines = read_all_stdout_lines(&mut child.0);
    let stderr_reader = stderr_reader.join().expect("join stderr reader");
    let stderr = String::from_utf8_lossy(&stderr_reader);
    let events: Vec<Value> = lines
        .iter()
        .map(|line| serde_json::from_str(line).expect("typed event"))
        .collect();
    assert_eq!(events.first().expect("run_started")["event"], "run_started");
    let control = events
        .iter()
        .find(|event| event["event"] == "control_result")
        .expect("accepted cancel result");
    assert_eq!(control["command_id"], "after-start-cancel");
    assert_eq!(control["outcome"], "accepted");
    let terminal = events.last().expect("terminal");
    assert_eq!(terminal["event"], "run_terminal");
    assert_eq!(terminal["outcome"], "cancelled");
    assert!(terminal["sequence"].as_u64().unwrap() > control["sequence"].as_u64().unwrap());
    assert_eq!(status.code(), Some(130), "stderr={stderr}");
    assert!(
        stderr.contains("all worker groups acknowledged cancellation")
            || stderr.contains("worker groups did not acknowledge cancel before escalation"),
        "controller neither acknowledged nor escalated early cancellation: {stderr}"
    );
}

/// Every ack is suppressed while the controller holds a bounded post-START
/// gate: the fault hook in `broadcast_cancel_and_await_acks` sleeps out the
/// drain budget and returns BEFORE the cancel is ever sent, so the workers
/// never receive it — the finite independent-dispatch run simply completes
/// on its own while the controller keeps collecting through the ack drive.
/// Their terminal partitions land and the controller commits the
/// cancelled-flagged report during the ack window — before the escalation
/// publishes exclusions, which then name nothing new. The run must remain
/// ordinary cancellation for either Unix signal: escalated, never
/// reclassified as a failure.
#[cfg(all(target_os = "linux", feature = "distributed", debug_assertions))]
#[test]
fn distributed_cancel_escalates_every_group_without_reclassifying_as_failure() {
    let _process_gate = HEAVY_PROCESS_GATE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    struct ReapOnDrop(Child);
    impl Drop for ReapOnDrop {
        fn drop(&mut self) {
            if self.0.try_wait().ok().flatten().is_none() {
                let _ = self.0.kill();
            }
            let _ = self.0.wait();
        }
    }
    for (signal, exit_code) in [
        (nix::sys::signal::Signal::SIGINT, 130),
        (nix::sys::signal::Signal::SIGTERM, 143),
    ] {
        let artifact_dir = tempfile::tempdir().unwrap();
        let (server, url) = spawn_concurrent_chat_server(2, Duration::from_millis(50), None);
        let mut request = minimal_valid_run_request(artifact_dir.path(), &url, 2, 2);
        request["run"]["cfg"]["runtime"]["worker_groups"] = json!(2);
        request["run"]["cfg"]["runtime"]["workers"] = json!(2);
        // Autonomous per-group dispatch: the distributed default this
        // test was written for. Under the `Centralized` default the
        // controller's single issuer spawns only after the trusted post-start
        // gate, so the cancel below would land before any request is
        // dispatched and there would be no in-flight work to escalate.
        request["run"]["cfg"]["runtime"]["dispatch"] = json!("independent");
        // Both groups must finish their finite work during the suppressed-ack
        // window. Do not spend that window constructing a synthetic corpus on
        // each worker: on a two-CPU runner escalation can beat its first POST.
        request["run"]["cfg"]["datasets"] = json!([{
            "type": "file", "format": "single_turn", "sampling": "sequential",
            "options": {}, "records": [{"text": "first"}, {"text": "second"}]
        }]);
        let mut child = ReapOnDrop(spawn_engine_duplex_with_env(
            &["--execute-v2"],
            &[
                ("AIPERF_TEST_DISTRIBUTED_POST_START_PAUSE_MS", "1000"),
                ("AIPERF_E2E_FAULTS", "1"),
                ("AIPERF_E2E_SKIP_WORKER_CANCEL_ACK_ID", "all"),
                ("AIPERF_DISTRIBUTED_FINALIZE_TIMEOUT_SECS", "1"),
                (
                    "AIPERF_LOG",
                    "warn,aiperf_engine::distributed=debug,aiperf_distributed_artifact=debug,aiperf_distributed_partition=debug",
                ),
            ],
        ));
        let stderr = child.0.stderr.take().unwrap();
        let (gate_tx, gate_rx) = mpsc::channel();
        let stderr_reader = std::thread::spawn(move || {
            let mut transcript = String::new();
            for line in BufReader::new(stderr).lines() {
                let line = line.unwrap();
                if line.contains("trusted test distributed post-start gate entered") {
                    let _ = gate_tx.send(());
                }
                transcript.push_str(&line);
                transcript.push('\n');
            }
            transcript
        });
        let stdout = child.0.stdout.take().unwrap();
        let (events_tx, events_rx) = mpsc::channel();
        let stdout_reader = std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                let _ = events_tx.send(serde_json::from_str::<Value>(&line.unwrap()).unwrap());
            }
        });
        write_request_frame(&mut child.0, &request);
        gate_rx
            .recv_timeout(Duration::from_secs(30))
            .expect("post-START gate");
        nix::sys::signal::kill(nix::unistd::Pid::from_raw(child.0.id() as i32), signal).unwrap();
        let deadline = Instant::now() + Duration::from_secs(30);
        let terminal = loop {
            let event = events_rx
                .recv_timeout(deadline.saturating_duration_since(Instant::now()))
                .expect("bounded cancellation terminal");
            if event["event"] == "run_terminal" {
                break event;
            }
        };
        let status = child
            .0
            .wait_timeout(Duration::from_secs(5))
            .unwrap()
            .expect("terminal reap");
        stdout_reader.join().unwrap();
        let stderr = stderr_reader.join().unwrap();
        server
            .join()
            .unwrap_or_else(|_| panic!("distributed server failed; stderr={stderr}"));
        assert!(
            stderr.contains("worker groups did not acknowledge cancel before escalation"),
            "{stderr}"
        );
        assert!(
            stderr.contains("pending={0, 1}"),
            "not every group escalated: {stderr}"
        );
        // Absence guards must bind a string the code actually emits:
        // the retention path logs "retaining controller sources after
        // incomplete worker group teardown" (controller.rs). In this window
        // the escalated groups finalized before the cancel arm's broadcast
        // budgets lapsed, so excluded − finalized is empty and nothing is
        // retained; if a future change lets the escalation outrun
        // finalization (a group terminated before its finalize frame), the
        // retention path firing here is a behavior change this assert must
        // catch — not a vacuous pass.
        assert!(
            !stderr.contains("retaining controller sources after incomplete worker group teardown"),
            "nothing may be retained after a fully-finalized escalation: {stderr}"
        );
        assert!(
            !stderr.contains("partial report drain timed out"),
            "cancellation must come from the drained execution, not timeout: {stderr}"
        );
        // The pre-commit drain does not strand in this window: the
        // suppressed-ack fault returns before the cancel is sent, so the
        // finite groups finish naturally and their partitions are collected
        // — the cancelled report commits while the ack budget is still
        // lapsing (executed — the merged aiperf-v2.json lands in
        // the artifact dir ~1.2 s after the gate, ~10.8 s before the
        // escalation). The drain-error warn belongs to the genuinely
        // stranded window (execution still collecting when the exclusion
        // publish lands) and must NOT fire here.
        //
        // Coverage residual: the stranded window itself —
        // execution still mid-collection when exclusions publish, draining
        // to the nothing-to-merge error — is covered at unit level
        // (`cancelled_report_drain_disposition_is_commit_relative` in
        // controller.rs); no process-level e2e drives it today. The
        // neighboring post-drain test
        // (distributed_post_drain_cancel_excludes_terminated_groups_from_the_finalize_barrier)
        // exercises finalization exclusions, a different window.
        assert!(
            !stderr.contains("cancelled distributed pre-commit report drain failed"),
            "the drain completed from the finalized partitions, not the exclusion: {stderr}"
        );
        assert_eq!(
            terminal["outcome"], "cancelled",
            "terminal={terminal}; stderr={stderr}"
        );
        assert_eq!(terminal["success"], false);
        assert_eq!(terminal["stage"], "execution");
        // The cancelled run still commits its (fully collected) report: the
        // terminal names it and the report itself discloses the cancellation.
        let report_path = terminal["report_path"]
            .as_str()
            .expect("a cancelled run whose partitions all landed commits its report");
        let report: Value = serde_json::from_str(
            &std::fs::read_to_string(report_path).expect("committed report readable"),
        )
        .expect("committed report parses");
        assert_eq!(
            report["summary"]["was_cancelled"], true,
            "the committed report must disclose the cancellation: {report}"
        );
        assert_eq!(status.code(), Some(exit_code), "{stderr}");
        assert!(events_rx.try_recv().is_err(), "stdout after terminal");
    }
}

// With every group's cancel ack skipped and worker-group
// termination injected to fail, the cancel arm must conclude with the
// IncompleteControllerTeardown error and the CLI must map it to the
// "incomplete_teardown" terminal diagnostic (execute_mode.rs) — the first
// coverage of that mapping. A call site that discards the teardown result
// never forms the error and changes this
// terminal. Linux-only: spawns the linux-gated `spawn_engine_duplex_with_env`
// helper and signals the child with unix-only `nix::`.
#[cfg(all(target_os = "linux", feature = "distributed", debug_assertions))]
#[test]
fn distributed_cancel_escalation_failure_reports_incomplete_teardown() {
    let _process_gate = HEAVY_PROCESS_GATE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    struct ReapOnDrop(Child);
    impl Drop for ReapOnDrop {
        fn drop(&mut self) {
            if self.0.try_wait().ok().flatten().is_none() {
                let _ = self.0.kill();
            }
            let _ = self.0.wait();
        }
    }
    let artifact_dir = tempfile::tempdir().unwrap();
    let (server, url) = spawn_concurrent_chat_server(2, Duration::from_millis(50), None);
    let mut request = minimal_valid_run_request(artifact_dir.path(), &url, 2, 2);
    request["run"]["cfg"]["runtime"]["worker_groups"] = json!(2);
    request["run"]["cfg"]["runtime"]["workers"] = json!(2);
    // Autonomous per-group dispatch: the distributed default this
    // test was written for. Under the `Centralized` default the
    // controller's single issuer spawns only after the trusted post-start
    // gate, so the cancel below would land before any request is dispatched
    // and there would be no in-flight work to escalate.
    request["run"]["cfg"]["runtime"]["dispatch"] = json!("independent");
    request["run"]["cfg"]["datasets"][0]["entries"] = json!(2);
    let mut child = ReapOnDrop(spawn_engine_duplex_with_env(
        &["--execute-v2"],
        &[
            ("AIPERF_TEST_DISTRIBUTED_POST_START_PAUSE_MS", "1000"),
            ("AIPERF_E2E_FAULTS", "1"),
            ("AIPERF_E2E_SKIP_WORKER_CANCEL_ACK_ID", "all"),
            ("AIPERF_E2E_FAIL_TERMINATE_PENDING", "1"),
            (
                "AIPERF_LOG",
                "warn,aiperf_engine::distributed=debug,aiperf_distributed_artifact=debug,aiperf_distributed_partition=debug",
            ),
        ],
    ));
    let stderr = child.0.stderr.take().unwrap();
    let (gate_tx, gate_rx) = mpsc::channel();
    let stderr_reader = std::thread::spawn(move || {
        let mut transcript = String::new();
        for line in BufReader::new(stderr).lines() {
            let line = line.unwrap();
            if line.contains("trusted test distributed post-start gate entered") {
                let _ = gate_tx.send(());
            }
            transcript.push_str(&line);
            transcript.push('\n');
        }
        transcript
    });
    let stdout = child.0.stdout.take().unwrap();
    let (events_tx, events_rx) = mpsc::channel();
    let stdout_reader = std::thread::spawn(move || {
        for line in BufReader::new(stdout).lines() {
            let _ = events_tx.send(serde_json::from_str::<Value>(&line.unwrap()).unwrap());
        }
    });
    write_request_frame(&mut child.0, &request);
    gate_rx
        .recv_timeout(Duration::from_secs(30))
        .expect("post-START gate");
    nix::sys::signal::kill(
        nix::unistd::Pid::from_raw(child.0.id() as i32),
        nix::sys::signal::Signal::SIGINT,
    )
    .unwrap();
    let deadline = Instant::now() + Duration::from_secs(30);
    let terminal = loop {
        let event = events_rx
            .recv_timeout(deadline.saturating_duration_since(Instant::now()))
            .expect("bounded incomplete-teardown terminal");
        if event["event"] == "run_terminal" {
            break event;
        }
    };
    let status = child
        .0
        .wait_timeout(Duration::from_secs(10))
        .unwrap()
        .expect("terminal reap");
    stdout_reader.join().unwrap();
    let stderr = stderr_reader.join().unwrap();
    server.join().unwrap();
    assert!(
        stderr.contains("worker groups did not acknowledge cancel before escalation"),
        "{stderr}"
    );
    assert!(
        stderr.contains("injected test fault: worker group termination failed"),
        "the fault knob must be visible as an injected fault: {stderr}"
    );
    assert!(
        stderr.contains("incomplete teardown"),
        "the conclusion error must surface: {stderr}"
    );
    assert_eq!(
        terminal["outcome"], "failed",
        "terminal={terminal}; stderr={stderr}"
    );
    assert_eq!(terminal["success"], false);
    assert_eq!(
        terminal["errors"][0]["code"], "incomplete_teardown",
        "the CLI maps IncompleteControllerTeardown to this code: {terminal}"
    );
    // The companion property: an incomplete_teardown terminal carries
    // no authoritative report_path.
    assert!(terminal["report_path"].is_null(), "{terminal}");
    assert_eq!(status.code(), Some(1), "{stderr}");
    assert!(events_rx.try_recv().is_err(), "stdout after terminal");
}

// Consolidated onto the one post-drain controller test seam:
// in the post-drain, pre-commit window — the report drain has
// completed, the drain loop's re-insertion handler has exited, and the
// execution is held behind the controller's file gate
// (AIPERF_E2E_CONTROLLER_TERMINAL_OUTCOME=cancel arming
// wait_for_post_partition_test_gate) — a cancel's exclusion publish is the
// only write the excluded set receives. The workers are parked at their
// AIPERF_E2E_WORKER_TERMINAL_GATE (after their artifact writes, before their
// process-terminal finalize frames), so the escalation terminates them
// BEFORE they can finalize: correct code excuses the terminated groups at
// the finalize barrier and names them through the incomplete-teardown
// retention path; a call site concluding into a throwaway set instead burns the finalize timeout on groups that can
// never ship. The release ordering is held by construction, not timing:
// the controller gate is released only AFTER the cancel arm's own stderr
// line proves the arm was entered.
// Linux-only: spawns the linux-gated `spawn_engine_duplex_with_env` helper
// and signals the child with unix-only `nix::`.
#[cfg(all(target_os = "linux", feature = "distributed", debug_assertions))]
#[test]
fn distributed_post_drain_cancel_excludes_terminated_groups_from_the_finalize_barrier() {
    let _process_gate = HEAVY_PROCESS_GATE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    struct ReapOnDrop(Child);
    impl Drop for ReapOnDrop {
        fn drop(&mut self) {
            if self.0.try_wait().ok().flatten().is_none() {
                let _ = self.0.kill();
            }
            let _ = self.0.wait();
        }
    }
    let artifact_dir = tempfile::tempdir().unwrap();
    let gate = tempfile::tempdir().unwrap();
    let (server, url) = spawn_concurrent_chat_server(2, Duration::from_millis(50), None);
    let mut request = minimal_valid_run_request(artifact_dir.path(), &url, 2, 2);
    request["run"]["cfg"]["runtime"]["worker_groups"] = json!(2);
    request["run"]["cfg"]["runtime"]["workers"] = json!(2);
    request["run"]["cfg"]["datasets"][0]["entries"] = json!(2);
    request["run"]["cfg"]["export"]["genai_perf"]["enabled"] = json!(true);
    request["run"]["cfg"]["export"]["genai_perf"]["json"] = json!(true);
    request["run"]["cfg"]["artifacts"]["raw_path"] = json!("profile_export_raw.jsonl");
    request["run"]["cfg"]["artifacts"]["records_path"] = json!("profile_export.jsonl");
    let mut child = ReapOnDrop(spawn_engine_duplex_with_env(
        &["--execute-v2"],
        &[
            ("AIPERF_E2E_FAULTS", "1"),
            ("AIPERF_E2E_CONTROLLER_TERMINAL_OUTCOME", "cancel"),
            (
                "AIPERF_E2E_WORKER_TERMINAL_GATE",
                gate.path().to_str().unwrap(),
            ),
            ("AIPERF_E2E_SKIP_WORKER_CANCEL_ACK_ID", "all"),
            ("AIPERF_DISTRIBUTED_FINALIZE_TIMEOUT_SECS", "1"),
            (
                "AIPERF_LOG",
                "warn,aiperf_engine::distributed=debug,aiperf_distributed_artifact=debug,aiperf_distributed_partition=debug",
            ),
        ],
    ));
    let stderr = child.0.stderr.take().unwrap();
    let (escalation_tx, escalation_rx) = mpsc::channel();
    let stderr_reader = std::thread::spawn(move || {
        let mut transcript = String::new();
        for line in BufReader::new(stderr).lines() {
            let line = line.unwrap();
            if line.contains("worker groups did not acknowledge cancel before escalation") {
                let _ = escalation_tx.send(());
            }
            transcript.push_str(&line);
            transcript.push('\n');
        }
        transcript
    });
    let stdout = child.0.stdout.take().unwrap();
    let (events_tx, events_rx) = mpsc::channel();
    let stdout_reader = std::thread::spawn(move || {
        for line in BufReader::new(stdout).lines() {
            let _ = events_tx.send(serde_json::from_str::<Value>(&line.unwrap()).unwrap());
        }
    });
    write_request_frame(&mut child.0, &request);
    // Hold ALL THREE gates before signalling: the workers must be parked at
    // their terminal-write gate (so their process-terminal finalize frames
    // cannot land before the cancel escalates them) and the controller must
    // be parked in the post-drain, pre-commit window.
    let controller_ready = gate.path().join("controller-ready");
    let worker_ready_0 = gate.path().join("ready-0");
    let worker_ready_1 = gate.path().join("ready-1");
    let deadline = Instant::now() + Duration::from_secs(60);
    while !(controller_ready.is_file() && worker_ready_0.is_file() && worker_ready_1.is_file()) {
        assert!(
            Instant::now() < deadline,
            "gates never armed (controller: {}, workers: {}, {}); stderr unavailable until join",
            controller_ready.is_file(),
            worker_ready_0.is_file(),
            worker_ready_1.is_file(),
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    nix::sys::signal::kill(
        nix::unistd::Pid::from_raw(child.0.id() as i32),
        nix::sys::signal::Signal::SIGINT,
    )
    .unwrap();
    // The release ordering is held by construction: the cancel arm's own
    // stderr line proves the arm was entered (the escalation warn fires
    // inside the arm, while the execution is parked at the gate) BEFORE the
    // gate is released. Releasing without that evidence races the gate's
    // next 5 ms poll and can false-fail correct code.
    escalation_rx.recv_timeout(Duration::from_secs(30)).expect(
        "the cancel arm's escalation line never arrived; refusing to release the controller gate",
    );
    std::fs::write(gate.path().join("controller-release"), b"release").unwrap();
    let deadline = Instant::now() + Duration::from_secs(30);
    let terminal = loop {
        let event = events_rx
            .recv_timeout(deadline.saturating_duration_since(Instant::now()))
            .expect("bounded post-drain cancel terminal");
        if event["event"] == "run_terminal" {
            break event;
        }
    };
    let status = child
        .0
        .wait_timeout(Duration::from_secs(10))
        .unwrap()
        .expect("terminal reap");
    stdout_reader.join().unwrap();
    let stderr = stderr_reader.join().unwrap();
    server.join().unwrap();
    // The window evidence is the ready-file trio the test observed before
    // signalling (the consolidated seam logs no marker) plus the escalation
    // line the test waited on before releasing.
    assert!(
        stderr.contains("worker groups did not acknowledge cancel before escalation"),
        "{stderr}"
    );
    assert!(
        stderr.contains("excluded from finalization can never complete their teardown"),
        "the exclusion path must name the terminated groups: {stderr}"
    );
    assert!(
        !stderr.contains("finalize barrier timed out"),
        "correct exclusions never burn the finalize barrier: {stderr}"
    );
    assert!(
        stderr.contains("retaining controller sources after incomplete worker group teardown"),
        "the terminated groups' sources must be retained: {stderr}"
    );
    assert_eq!(terminal["success"], false, "{terminal}");
    assert!(status.code().is_some(), "{stderr}");
    assert!(events_rx.try_recv().is_err(), "stdout after terminal");
}

#[cfg(all(feature = "distributed", debug_assertions))]
#[test]
fn distributed_cancel_escalates_one_group_and_preserves_acked_partial_records() {
    distributed_productive_cancel_failure(DistributedCancelFault::SkipAck);
}

#[cfg(all(feature = "distributed", debug_assertions))]
#[test]
fn distributed_cancel_preserves_primary_exporter_failure() {
    distributed_productive_cancel_failure(DistributedCancelFault::PrimaryExporter);
}

#[cfg(all(feature = "distributed", debug_assertions))]
#[test]
fn distributed_productive_cancel_preserves_partial_report() {
    distributed_productive_cancel_failure(DistributedCancelFault::None);
}

#[cfg(all(feature = "distributed", debug_assertions))]
enum DistributedCancelFault {
    None,
    SkipAck,
    PrimaryExporter,
}

#[cfg(all(feature = "distributed", debug_assertions))]
fn distributed_productive_cancel_failure(fault: DistributedCancelFault) {
    let skip_ack = matches!(fault, DistributedCancelFault::SkipAck);
    let exporter_failure = matches!(fault, DistributedCancelFault::PrimaryExporter);
    let _process_gate = HEAVY_PROCESS_GATE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    struct ReapOnDrop(Child);
    impl Drop for ReapOnDrop {
        fn drop(&mut self) {
            if self.0.try_wait().ok().flatten().is_none() {
                let _ = self.0.kill();
            }
            let _ = self.0.wait();
        }
    }

    let artifact_dir = tempfile::tempdir().expect("artifact tempdir");
    let server = CancelableChatServer::start();
    let mut request = minimal_valid_run_request(artifact_dir.path(), &server.url, 1000, 4);
    request["run"]["cfg"]["runtime"]["worker_groups"] = json!(2);
    request["run"]["cfg"]["runtime"]["workers"] = json!(2);
    request["run"]["cfg"]["runtime"]["stats_interval"] = json!(0.25);
    request["run"]["cfg"]["datasets"][0]["entries"] = json!(2);
    request["run"]["cfg"]["artifacts"]["raw_path"] = json!("profile_export_raw.jsonl");
    request["run"]["cfg"]["artifacts"]["records_path"] = json!("profile_export.jsonl");
    let benchmark_id = request["run"]["benchmark_id"].clone();
    let mut command = Command::new(binary());
    command
        .arg("--execute-v2")
        .env("AIPERF_LOG", "warn,aiperf_engine::distributed=debug,aiperf_distributed_artifact=debug,aiperf_distributed_partition=debug")
        .env("AIPERF_E2E_FAULTS", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if skip_ack {
        // The deliberately terminated group cannot publish finalization. The
        // ownership failure must remain visible instead of becoming cancelled.
        command
            .env("AIPERF_E2E_SKIP_WORKER_CANCEL_ACK_ID", "1")
            .env("AIPERF_DISTRIBUTED_FINALIZE_TIMEOUT_SECS", "1");
    } else if exporter_failure {
        command.env("AIPERF_TEST_FAIL_PRIMARY_EXPORTER", "1");
    }
    let mut child = ReapOnDrop(command.spawn().expect("spawn distributed controller"));
    let stdout = child.0.stdout.take().expect("stdout pipe");
    let stderr = child.0.stderr.take().expect("stderr pipe");
    let (tx, rx) = mpsc::channel();
    let stdout_reader = std::thread::spawn(move || {
        for line in BufReader::new(stdout).lines() {
            if tx.send(line).is_err() {
                break;
            }
        }
    });
    let stderr_reader = std::thread::spawn(move || {
        let mut bytes = Vec::new();
        BufReader::new(stderr)
            .read_to_end(&mut bytes)
            .expect("drain stderr");
        bytes
    });
    write_request_frame(&mut child.0, &request);
    let deadline = Instant::now() + controller_event_budget();
    let mut events = Vec::new();
    let mut sent_cancel = false;
    loop {
        let line = match rx.recv_timeout(deadline.saturating_duration_since(Instant::now())) {
            Ok(line) => line.expect("complete stdout frame"),
            Err(error) => {
                let _ = child.0.kill();
                let _ = child.0.wait();
                stdout_reader
                    .join()
                    .expect("join stdout reader after timeout");
                let stderr = stderr_reader
                    .join()
                    .expect("join stderr reader after timeout");
                panic!(
                    "bounded controller event: {error}; events={events:?}; stderr={}",
                    String::from_utf8_lossy(&stderr)
                );
            }
        };
        let event: Value = serde_json::from_str(&line).expect("typed stdout event");
        assert_eq!(event["benchmark_id"], benchmark_id);
        if let Some(previous) = events.last() {
            let previous: &Value = previous;
            assert!(event["sequence"].as_u64().unwrap() > previous["sequence"].as_u64().unwrap());
        }
        if !sent_cancel
            && event["event"] == "metrics_snapshot"
            && event["scope"]["kind"] == "run"
            && event["coverage"]["worker_groups_observed"] == 2
            && event["coverage"]["worker_groups_expected"] == 2
            && event["metrics"]["requests_completed"]
                .as_f64()
                .is_some_and(|n| n >= 16.0)
        {
            assert!(child.0.try_wait().expect("controller live").is_none());
            write_control_frame(&mut child.0, "productive-cancel", "cancel");
            sent_cancel = true;
        }
        let terminal = event["event"] == "run_terminal";
        events.push(event);
        assert!(events.len() < 1024, "unbounded controller events");
        if terminal {
            break;
        }
    }
    let status = child
        .0
        .wait_timeout(Duration::from_secs(5))
        .expect("wait controller")
        .expect("controller exits after cancellation terminal");
    stdout_reader.join().expect("join stdout reader");
    let stderr_bytes = stderr_reader.join().expect("join stderr reader");
    let stderr = String::from_utf8_lossy(&stderr_bytes);
    assert_eq!(events[0]["event"], "run_started");
    assert!(
        sent_cancel,
        "terminal preceded productive full-coverage live state: {stderr}"
    );
    let controls: Vec<_> = events
        .iter()
        .filter(|event| event["event"] == "control_result")
        .collect();
    assert_eq!(controls.len(), 1);
    assert_eq!(controls[0]["command_id"], "productive-cancel");
    assert_eq!(controls[0]["outcome"], "accepted");
    let terminal = events.last().expect("terminal event");
    let failed = skip_ack;
    assert_eq!(
        terminal["outcome"],
        if failed { "failed" } else { "cancelled" },
        "terminal={terminal}; stderr={stderr}"
    );
    assert_eq!(terminal["success"], false);
    assert!(
        terminal["report_path"].is_string(),
        "committed partial report remains authoritative"
    );
    assert!(terminal["sequence"].as_u64().unwrap() > controls[0]["sequence"].as_u64().unwrap());
    assert_eq!(status.code(), Some(if failed { 1 } else { 130 }));
    if skip_ack {
        // The report committed before failure; controller terminal staging
        // therefore preserves its reporting-stage authoritative evidence.
        assert_eq!(
            terminal["stage"], "reporting",
            "terminal={terminal}; stderr={stderr}"
        );
        assert!(
            stderr.contains("worker groups did not acknowledge cancel before escalation"),
            "selective escalation barrier: {stderr}"
        );
        assert!(
            stderr.contains("retaining controller sources after incomplete worker group teardown"),
            "incomplete finalization must retain sources: {stderr}"
        );
    } else if exporter_failure {
        assert_eq!(terminal["stage"], "execution");
        assert_eq!(terminal["errors"][0]["code"], "cancelled");
        assert_eq!(terminal["errors"][1]["code"], "export_failed");
        assert!(
            terminal["errors"][1]["message"]
                .as_str()
                .unwrap()
                .contains("test_injected_primary_failure")
        );
        assert!(
            stderr.contains("all worker groups acknowledged cancellation"),
            "cancellation must select before report commitment: {stderr}"
        );
        let marker: Value = serde_json::from_slice(
            &std::fs::read(artifact_dir.path().join(".aiperf_results_ready.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(marker["was_cancelled"], true);
        assert_eq!(
            marker["failed_exporters"],
            json!(["test_injected_primary_failure"])
        );
    } else {
        assert_eq!(terminal["stage"], "execution");
        assert!(terminal["summary_observation"].is_object());
        assert!(
            stderr.contains("all worker groups acknowledged cancellation"),
            "{stderr}"
        );
        let marker: Value = serde_json::from_slice(
            &std::fs::read(artifact_dir.path().join(".aiperf_results_ready.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(marker["ready"], true);
        assert_eq!(marker["was_cancelled"], true);
        assert_eq!(marker["partial"], false);
        // A clean cancel has no failed exporters, so the marker omits the key
        // entirely rather than publishing an empty list.
        assert!(marker.get("failed_exporters").is_none());
    }
    let native: Value =
        serde_json::from_slice(&std::fs::read(artifact_dir.path().join("aiperf-v2.json")).unwrap())
            .unwrap();
    assert_eq!(native["summary"]["was_cancelled"], true);
    assert!(rx.try_recv().is_err(), "stdout after terminal");
    let raw = std::fs::read_to_string(artifact_dir.path().join("profile_export_raw.jsonl"))
        .unwrap_or_else(|error| panic!("partial raw artifact missing: {error}; stderr={stderr}"));
    let records: Vec<Value> = raw
        .lines()
        .map(|line| serde_json::from_str(line).expect("raw JSONL"))
        .collect();
    assert!(!records.is_empty() && records.len() <= 1000);
    // The committed partial report and raw measurements survive even when a
    // genuine exporter/ownership failure outranks cancellation.
    assert_eq!(
        terminal["report_path"],
        artifact_dir
            .path()
            .canonicalize()
            .unwrap()
            .join("aiperf-v2.json")
            .to_str()
            .unwrap()
    );
    if !failed {
        let artifacts = terminal["diagnostic_artifacts"].as_array().unwrap();
        assert_eq!(artifacts.len(), 1);
        assert_eq!(artifacts[0]["kind"], "partial_raw_records");
        assert_eq!(artifacts[0]["relative_path"], "profile_export_raw.jsonl");
        assert_eq!(
            artifacts[0]["content_hash"],
            format!("blake3:{}", blake3::hash(raw.as_bytes()).to_hex())
        );
    }
}

#[cfg(feature = "distributed")]
#[test]
fn distributed_execute_streams_full_coverage_live_before_terminal() {
    let _process_gate = HEAVY_PROCESS_GATE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    struct ReapOnDrop(Child);
    impl Drop for ReapOnDrop {
        fn drop(&mut self) {
            if self.0.try_wait().ok().flatten().is_none() {
                let _ = self.0.kill();
            }
            let _ = self.0.wait();
        }
    }

    let artifact_dir = tempfile::tempdir().expect("artifact tempdir");
    let (server, url) = spawn_concurrent_chat_server(4, Duration::from_millis(2_500), None);
    let mut request = sharded_two_phase_valid_run_request(artifact_dir.path(), &url, 2);
    request["run"]["cfg"]["runtime"]["workers"] = json!(2);
    request["run"]["cfg"]["runtime"]["worker_groups"] = json!(2);
    request["run"]["cfg"]["datasets"][0]["entries"] = json!(2);
    request["run"]["cfg"]["artifacts"]["raw_path"] = json!("profile_export_raw.jsonl");
    request["run"]["cfg"]["artifacts"]["records_path"] = json!("profile_export.jsonl");
    let benchmark_id = request["run"]["benchmark_id"].clone();
    let mut child = ReapOnDrop(spawn_engine_duplex(&["--execute-v2"]));
    let stdout = child.0.stdout.take().expect("controller stdout");
    let stderr = child.0.stderr.take().expect("controller stderr");
    let (tx, rx) = mpsc::channel();
    let stdout_reader = std::thread::spawn(move || {
        for line in BufReader::new(stdout).lines() {
            if tx.send(line).is_err() {
                break;
            }
        }
    });
    let stderr_reader = std::thread::spawn(move || {
        let mut bytes = Vec::new();
        BufReader::new(stderr)
            .read_to_end(&mut bytes)
            .expect("drain stderr");
        bytes
    });
    write_request_frame(&mut child.0, &request);
    let deadline = Instant::now() + controller_event_budget();
    let mut events = Vec::new();
    let mut saw_live = false;
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        let line = rx
            .recv_timeout(remaining)
            .expect("bounded distributed event receipt")
            .expect("read complete controller stdout frame");
        let event: Value = serde_json::from_str(&line).expect("typed controller event");
        assert_eq!(event["protocol_version"], 2);
        assert_eq!(event["benchmark_id"], benchmark_id);
        if let Some(previous) = events.last() {
            let previous: &Value = previous;
            assert!(event["sequence"].as_u64().unwrap() > previous["sequence"].as_u64().unwrap());
        }
        if event["event"] == "metrics_snapshot"
            && event["scope"]["kind"] == "run"
            && event["coverage"]["worker_groups_expected"] == 2
            && event["coverage"]["worker_groups_observed"] == 2
        {
            assert!(
                event["coverage"]["stale_worker_groups"]
                    .as_array()
                    .is_some_and(|groups| groups.iter().all(|id| id == 0 || id == 1))
            );
            assert!(event["metrics"]["requests_issued"].as_f64().is_some());
            assert!(event["metrics"]["requests_completed"].as_f64().is_some());
            assert!(child.0.try_wait().expect("check live controller").is_none());
            saw_live = true;
        }
        let terminal = event["event"] == "run_terminal";
        events.push(event);
        assert!(events.len() < 1024, "unexpectedly many controller events");
        if terminal {
            break;
        }
    }
    let status = child
        .0
        .wait_timeout(Duration::from_secs(5))
        .expect("wait for controller")
        .expect("controller exits after terminal");
    stdout_reader.join().expect("join stdout reader");
    let stderr = stderr_reader.join().expect("join stderr reader");
    server.join().expect("join concurrent mock server");
    assert_eq!(events[0]["event"], "run_started");
    assert!(
        saw_live,
        "no full-coverage live frame; events={events:?}; stderr={}",
        String::from_utf8_lossy(&stderr)
    );
    assert_eq!(
        events.last().unwrap()["outcome"],
        "succeeded",
        "stderr={}",
        String::from_utf8_lossy(&stderr)
    );
    assert!(
        rx.try_recv().is_err(),
        "stdout contained frames after terminal"
    );
    assert_eq!(status.code(), Some(0));
    let marker: Value = serde_json::from_slice(
        &std::fs::read(artifact_dir.path().join(".aiperf_results_ready.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(
        marker,
        json!({
            "ready": true, "partial": false,
            // `failed_exporters` is omitted when empty (oracle
            // results-marker payload contract).
            "was_cancelled": false,
            "terminal_phase": "Succeeded"
        })
    );
    let raw_path = artifact_dir.path().join("profile_export_raw.jsonl");
    let raw = std::fs::read_to_string(&raw_path).expect("merged raw record artifact");
    let records: Vec<Value> = raw
        .lines()
        .map(|line| serde_json::from_str(line).expect("raw JSONL record"))
        .collect();
    assert_eq!(
        records.len(),
        4,
        "each of the four authored requests completed"
    );
    let mut ordinals = BTreeSet::new();
    for record in &records {
        assert!(record["metadata"]["conversation_id"].as_str().is_some());
        assert!(record["metadata"]["x_request_id"].as_str().is_some());
        assert!(
            ordinals.insert(
                record["metadata"]["global_dispatch_index"]
                    .as_u64()
                    .expect("dispatch ordinal")
            )
        );
        assert!(record["payload"]["messages"].as_array().is_some());
        assert!(record["responses"].as_array().is_some());
    }
    let metrics = std::fs::read_to_string(artifact_dir.path().join("profile_export.jsonl"))
        .expect("merged per-record metrics artifact");
    let metric_records: Vec<Value> = metrics
        .lines()
        .map(|line| serde_json::from_str(line).expect("metrics JSONL record"))
        .collect();
    assert_eq!(metric_records.len(), records.len());
    for record in metric_records {
        assert!(
            record["metrics"]["input_sequence_length"]["value"]
                .as_f64()
                .is_some()
        );
        assert!(
            record["metrics"]["output_sequence_length"]["value"]
                .as_f64()
                .is_some()
        );
    }
}

/// Drive a real two-worker-group `--execute-v2` run whose controller-side
/// export plane records one synthetic failed primary-local exporter outcome
/// (via the test-only `AIPERF_TEST_FAIL_PRIMARY_EXPORTER` hook in
/// the engine's distributed controller), collecting the bounded event
/// stream, the process exit code, and the run's artifact directory.
///
/// The real binary's exporter registry is statically linked, so a test
/// process cannot register a genuinely failing exporter; the hook exists
/// because the terminal-failure contract it exercises is product behavior
/// (kube/SLURM controller ranks consume exactly this terminal), not test
/// scaffolding. `envs` selects which half of the contract runs: with only
/// `AIPERF_TEST_FAIL_PRIMARY_EXPORTER` the controller publishes the
/// partial-ready marker itself (the regression case: the CLI must still fail
/// the run); adding `AIPERF_TEST_SKIP_PARTIAL_READY_MARKER` leaves marker
/// publication to the parent CLI's fallback branch.
#[cfg(all(target_os = "linux", feature = "distributed"))]
fn run_distributed_with_injected_primary_exporter_failure(
    envs: &[(&str, &str)],
) -> (Vec<Value>, i32, tempfile::TempDir) {
    let _process_gate = HEAVY_PROCESS_GATE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    struct ReapOnDrop(Child);
    impl Drop for ReapOnDrop {
        fn drop(&mut self) {
            if self.0.try_wait().ok().flatten().is_none() {
                let _ = self.0.kill();
            }
            let _ = self.0.wait();
        }
    }

    let artifact_dir = tempfile::tempdir().expect("artifact tempdir");
    // One phase of two requests across two worker groups: one request per
    // group, two concurrent connections in total. Distributed validation
    // requires the phase concurrency cap to be >= the worker-group count so
    // it splits evenly, hence concurrency 2 here (one per group).
    let (server, url) = spawn_concurrent_chat_server(2, Duration::from_millis(50), None);
    let mut request = minimal_valid_run_request(artifact_dir.path(), &url, 2, 2);
    request["run"]["cfg"]["runtime"]["worker_groups"] = json!(2);
    request["run"]["cfg"]["runtime"]["workers"] = json!(2);
    request["run"]["cfg"]["datasets"][0]["entries"] = json!(2);
    let benchmark_id = request["run"]["benchmark_id"].clone();
    let mut child = ReapOnDrop(spawn_engine_duplex_with_env(&["--execute-v2"], envs));
    let stdout = child.0.stdout.take().expect("controller stdout");
    let stderr = child.0.stderr.take().expect("controller stderr");
    let (tx, rx) = mpsc::channel();
    let stdout_reader = std::thread::spawn(move || {
        for line in BufReader::new(stdout).lines() {
            if tx.send(line).is_err() {
                break;
            }
        }
    });
    let stderr_reader = std::thread::spawn(move || {
        let mut bytes = Vec::new();
        BufReader::new(stderr)
            .read_to_end(&mut bytes)
            .expect("drain stderr");
        bytes
    });
    write_request_frame(&mut child.0, &request);
    let deadline = Instant::now() + controller_event_budget();
    let mut events = Vec::new();
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        let line = rx
            .recv_timeout(remaining)
            .expect("bounded distributed event receipt")
            .expect("read complete controller stdout frame");
        let event: Value = serde_json::from_str(&line).expect("typed controller event");
        assert_eq!(event["protocol_version"], 2);
        assert_eq!(event["benchmark_id"], benchmark_id);
        if let Some(previous) = events.last() {
            let previous: &Value = previous;
            assert!(event["sequence"].as_u64().unwrap() > previous["sequence"].as_u64().unwrap());
        }
        let terminal = event["event"] == "run_terminal";
        events.push(event);
        assert!(events.len() < 1024, "unexpectedly many controller events");
        if terminal {
            break;
        }
    }
    let status = child
        .0
        .wait_timeout(Duration::from_secs(5))
        .expect("wait for controller")
        .expect("controller exits promptly after its failed terminal");
    stdout_reader.join().expect("join stdout reader");
    let stderr = stderr_reader.join().expect("join stderr reader");
    if let Err(payload) = server.join() {
        panic!(
            "join concurrent mock server: {payload:?}; events={events:?}; stderr={}",
            String::from_utf8_lossy(&stderr)
        );
    }
    assert!(
        rx.try_recv().is_err(),
        "stdout contained frames after terminal; stderr={}",
        String::from_utf8_lossy(&stderr)
    );
    (
        events,
        status.code().expect("controller exit code"),
        artifact_dir,
    )
}

/// The shared terminal-failure contract for an injected primary exporter
/// failure: exactly one `run_terminal`, failed at the reporting stage with
/// the exporter diagnostic retained, the committed native report path still
/// handed to the parent, a nonzero exit, and a partial-ready marker naming
/// the failed exporter.
#[cfg(all(target_os = "linux", feature = "distributed"))]
fn assert_failed_export_terminal(events: &[Value], exit_code: i32, artifact_dir: &Path) {
    let terminals: Vec<&Value> = events
        .iter()
        .filter(|event| event["event"] == "run_terminal")
        .collect();
    assert_eq!(terminals.len(), 1, "exactly one terminal event: {events:?}");
    let terminal = terminals[0];
    assert_eq!(
        events.last().expect("terminal is last")["sequence"],
        terminal["sequence"]
    );
    assert_eq!(terminal["outcome"], "failed");
    assert_eq!(terminal["success"], false);
    assert_eq!(terminal["stage"], "reporting");
    let errors = terminal["errors"].as_array().expect("typed errors");
    assert_eq!(errors.len(), 1, "terminal errors: {errors:?}");
    assert_eq!(errors[0]["code"], "export_failed");
    assert!(
        errors[0]["message"]
            .as_str()
            .expect("typed error message")
            .contains("test_injected_primary_failure"),
        "exporter diagnostic must survive terminal serialization: {errors:?}"
    );
    let report_path = artifact_dir.canonicalize().unwrap().join("aiperf-v2.json");
    assert_eq!(
        terminal["report_path"],
        json!(report_path.to_str().expect("utf-8 artifact path")),
        "the committed report path stays on the failed terminal"
    );
    let report: Value = serde_json::from_str(
        &std::fs::read_to_string(&report_path).expect("committed native report exists"),
    )
    .expect("native report parses");
    assert!(report.is_object());
    assert_eq!(exit_code, 1, "failed export plane exits nonzero");
    let marker: Value = serde_json::from_str(
        &std::fs::read_to_string(artifact_dir.join(".aiperf_results_ready.json"))
            .expect("partial results-ready marker exists"),
    )
    .expect("marker parses");
    assert_eq!(marker["ready"], true);
    assert_eq!(marker["partial"], true);
    assert_eq!(marker["was_cancelled"], false);
    assert_eq!(
        marker["failed_exporters"],
        json!(["test_injected_primary_failure"])
    );
}

/// Regression coverage: when the controller already published
/// the partial-ready marker for a failed primary exporter (the normal failure
/// state), the CLI must still terminate the run FAILED with the exporter
/// diagnostic retained, exit nonzero, and must not claim success.
#[cfg(all(target_os = "linux", feature = "distributed"))]
#[test]
fn distributed_primary_exporter_failure_with_published_marker_fails_the_run() {
    let (events, exit_code, artifact_dir) = run_distributed_with_injected_primary_exporter_failure(
        &[("AIPERF_TEST_FAIL_PRIMARY_EXPORTER", "1")],
    );
    assert_failed_export_terminal(&events, exit_code, artifact_dir.path());
}

/// The publication-pending half of the same contract: with the controller's
/// own marker publication withheld, the parent CLI's fallback publishes the
/// partial-ready marker before failing the run with the same terminal shape.
#[cfg(all(target_os = "linux", feature = "distributed"))]
#[test]
fn distributed_primary_exporter_failure_with_pending_marker_fails_the_run() {
    let (events, exit_code, artifact_dir) =
        run_distributed_with_injected_primary_exporter_failure(&[
            ("AIPERF_TEST_FAIL_PRIMARY_EXPORTER", "1"),
            ("AIPERF_TEST_SKIP_PARTIAL_READY_MARKER", "1"),
        ]);
    assert_failed_export_terminal(&events, exit_code, artifact_dir.path());
}

#[test]
fn stdin_eof_without_terminal_latches_graceful_cancellation() {
    let artifact_dir = tempfile::tempdir().expect("artifact tempdir");
    let (_listener, url) = blackhole_listener();
    let mut child = spawn_engine_duplex(&["--execute-v2"]);
    write_request_frame(
        &mut child,
        &minimal_valid_run_request(artifact_dir.path(), &url, 1000, 8),
    );
    drop(child.stdin.take()); // close stdin without a control frame
    let lines = read_all_stdout_lines_until_terminal(&mut child);
    let terminal: Value = serde_json::from_str(lines.last().unwrap()).unwrap();
    assert_eq!(terminal["event"], "run_terminal");
    assert_eq!(terminal["outcome"], "cancelled");
    let status = child.wait().expect("wait for engine to exit");
    assert_eq!(status.code(), Some(130), "terminal={terminal}");
}

/// A genuinely stalled stdout pipe -- one nobody ever reads from -- must
/// eventually block the writer thread's I/O actor mid-write. Proves
/// `EVENT_WRITE_DEADLINE` (here shortened via the test-only
/// `AIPERF_TEST_EVENT_WRITE_DEADLINE_MS` override) actually trips against
/// real OS backpressure, not just the in-process `GatedBuffer` fixture
/// `event_writer.rs`'s own unit tests use, and that the engine fails closed
/// (exit 2) rather than attempting a terminal write once the stream has
/// demonstrated it cannot be trusted.
///
/// Two real-OS mechanisms make this deterministic without any sleep or
/// timing assertion:
///   - `shrink_stdout_pipe_buffer` shrinks the child's stdout pipe to one
///     page (4096 bytes) so only a handful of frames -- not a full default
///     64KB buffer's worth -- are needed to genuinely fill it.
///   - `write_many_control_frames` floods 200 redundant `cancel` frames on
///     stdin in one shot, each of which unconditionally queues its own
///     `control_result` event (see `control_reader::run_control_loop`),
///     comfortably exceeding the shrunk buffer's capacity almost
///     immediately -- so the writer thread is reliably already blocked on a
///     real `write_all` well before the benchmark's own cancellation
///     converges and `events.finish` hands off the terminal frame.
///
/// The 3s write-deadline override (vs. the real 5s constant) is
/// deliberately generous, not just "shorter than production": if the
/// writer thread's deadline trips and it exits *before* `finish()` hands
/// off the terminal, `EventWriterHandle::finish`'s already-disconnected
/// branch (bridged by `event_writer.rs`'s own short
/// `FINAL_TERMINAL_DRAIN_WINDOW` grace period, which only covers a
/// `finish()` call landing within tens of milliseconds of that exit) can
/// otherwise report a spuriously successful `Completed` outcome, and this
/// test would then observe the plain-cancellation exit code (1) instead of
/// the deadline's (2) -- flaky, not wrong, since the underlying benchmark
/// really did also get cancelled. A shorter override (e.g. 200ms) measurably
/// reproduces exactly that flake whenever this process's own real-world
/// cancellation convergence (tearing down the blackhole-bound HTTP
/// connections) takes longer than the deadline plus that grace window,
/// which is common under load. 3s leaves ample headroom for convergence to
/// finish first even under a busy CI host, while still resolving well
/// inside this test's own 15s hard ceiling and still proving the override
/// -- not the real 5s `EVENT_WRITE_DEADLINE` -- governed this run.
#[test]
#[cfg(target_os = "linux")]
fn stalled_stdout_reader_hits_write_deadline_and_exits_2_without_terminal() {
    let _process_gate = HEAVY_PROCESS_GATE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let artifact_dir = tempfile::tempdir().expect("artifact tempdir");
    let (_listener, url) = blackhole_listener();
    let mut child = spawn_engine_duplex_with_env(
        &["--execute-v2"],
        &[("AIPERF_TEST_EVENT_WRITE_DEADLINE_MS", "3000")],
    );
    shrink_stdout_pipe_buffer(&child);
    write_request_frame(
        &mut child,
        &minimal_valid_run_request(artifact_dir.path(), &url, 1000, 8),
    );
    // Never read stdout at all: with the pipe's buffer shrunk to one page,
    // this flood alone is enough to genuinely stall the writer thread's I/O
    // actor well past the shortened deadline above.
    write_many_control_frames(&mut child, 200);
    let status = child
        .wait_timeout(Duration::from_secs(15))
        .expect("wait_timeout")
        .expect("process exits before the test's own hard timeout");
    assert_eq!(status.code(), Some(2));
}

/// Refuse malformed/unknown/oversized controls without bypassing execution
/// teardown or losing the typed protocol failure terminal.
#[test]
fn malformed_control_frame_flushes_and_emits_protocol_terminal() {
    for control in [
        b"not json\n".to_vec(),
        b"{\"protocol_version\":2,\"command_id\":\"bad\",\"command\":{\"type\":\"unknown\"}}\n".to_vec(),
        b"{\"protocol_version\":2,\"command_id\":\"bad\",\"command\":{\"type\":\"cancel\"},\"unknown\":true}\n".to_vec(),
        [vec![b'x'; 65537], vec![b'\n']].concat(),
    ] {
    let artifact_dir = tempfile::tempdir().expect("artifact tempdir");
    let (_listener, url) = blackhole_listener();
    let mut child = spawn_engine_duplex(&["--execute-v2"]);
    write_request_frame(
        &mut child,
        &minimal_valid_run_request(artifact_dir.path(), &url, 1000, 8),
    );
    child
        .stdin
        .as_mut()
        .expect("child stdin is piped")
        .write_all(&control)
        .expect("write malformed control frame");
    // Read to stdout close (i.e. process exit) before reaping the exit
    // status, mirroring `Child::wait_with_output`'s ordering so a still-open
    // stdout pipe can never deadlock this test.
    let lines = read_all_stdout_lines(&mut child);
    let status = child.wait().expect("wait for engine to exit");
    assert_eq!(status.code(), Some(2), "stdout lines={lines:?}");
    let events: Vec<Value> = lines.iter().map(|line| serde_json::from_str(line).unwrap()).collect();
    let terminal = events.last().unwrap();
    assert_eq!(terminal["event"], "run_terminal");
    assert_eq!(terminal["outcome"], "failed");
    assert_eq!(terminal["stage"], "protocol");
    assert!(terminal["errors"].as_array().unwrap().iter().any(|e| e["code"] == "invalid_control"));
    assert_eq!(events.iter().filter(|e| e["event"] == "run_terminal").count(), 1);
    assert!(!events.iter().any(|e| e["event"] == "control_result"));
    }
}

#[test]
fn malformed_control_preserves_completed_raw_records() {
    let artifact_dir = tempfile::tempdir().unwrap();
    let (server, url) = spawn_single_chat_response_server();
    let mut request = minimal_valid_run_request(artifact_dir.path(), &url, 100000, 1);
    request["run"]["cfg"]["artifacts"]["records_path"] = json!("records.jsonl");
    let mut child = spawn_engine_duplex(&["--execute-v2"]);
    write_request_frame(&mut child, &request);
    let mut stdout = BufReader::new(child.stdout.take().unwrap());
    let mut line = String::new();
    loop {
        line.clear();
        assert!(
            stdout.read_line(&mut line).unwrap() > 0,
            "no completed request observation"
        );
        let event: Value = serde_json::from_str(&line).unwrap();
        if event["event"] == "phase_progress"
            && event["stats"]["requests_completed"].as_u64().unwrap_or(0) > 0
        {
            break;
        }
    }
    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(b"not json\n")
        .unwrap();
    let mut rest = String::new();
    stdout.read_to_string(&mut rest).unwrap();
    assert_eq!(child.wait().unwrap().code(), Some(2));
    server.join().unwrap();
    let terminal: Value = serde_json::from_str(rest.lines().last().unwrap()).unwrap();
    assert_eq!(terminal["stage"], "protocol");
    let records = std::fs::read_to_string(artifact_dir.path().join("records.jsonl")).unwrap();
    assert!(
        !records.trim().is_empty(),
        "completed records were not flushed"
    );
    for record in records.lines() {
        serde_json::from_str::<Value>(record).expect("complete raw record JSON");
    }
}

#[test]
fn initial_request_unknown_field_remains_rejected() {
    let artifact_dir = tempfile::tempdir().unwrap();
    let (_listener, url) = blackhole_listener();
    let mut request = minimal_valid_run_request(artifact_dir.path(), &url, 1, 1);
    request["unknown"] = json!(true);
    let mut child = spawn_engine_duplex(&["--execute-v2"]);
    write_request_frame(&mut child, &request);
    let lines = read_all_stdout_lines(&mut child);
    assert_eq!(child.wait().unwrap().code(), Some(2));
    let terminal: Value = serde_json::from_str(lines.last().unwrap()).unwrap();
    assert_eq!(terminal["stage"], "protocol");
    assert!(
        !lines
            .iter()
            .any(|line| serde_json::from_str::<Value>(line).unwrap()["event"] == "run_started")
    );
}

/// An in-process `aiperf-mock-server` (chat + DCGM exporter routes) on a
/// random loopback port, driven by its own runtime so the test thread can
/// block on the engine subprocess.
#[cfg(all(target_os = "linux", feature = "distributed"))]
struct InProcessMock {
    url: String,
    state: std::sync::Arc<aiperf_mock_server::AppState>,
    _runtime: tokio::runtime::Runtime,
}

#[cfg(all(target_os = "linux", feature = "distributed"))]
impl InProcessMock {
    fn start() -> Self {
        Self::start_with_config(aiperf_mock_server::MockServerConfig {
            no_tokenizer: true,
            workers: 4,
            ..Default::default()
        })
    }

    fn start_with_config(cfg: aiperf_mock_server::MockServerConfig) -> Self {
        let cfg = cfg.apply_flags();
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock server");
        let port = listener.local_addr().expect("mock addr").port();
        listener
            .set_nonblocking(true)
            .expect("nonblocking mock listener");
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .expect("mock runtime");
        let state = {
            let _guard = runtime.enter();
            aiperf_mock_server::AppState::build(cfg).expect("mock-server state builds")
        };
        let router = aiperf_mock_server::build_router(state.clone());
        runtime.spawn(async move {
            let listener = tokio::net::TcpListener::from_std(listener).expect("mock listener");
            let _ = axum::serve(listener, router).await;
        });
        let deadline = Instant::now() + Duration::from_secs(10);
        while std::net::TcpStream::connect(("127.0.0.1", port)).is_err() {
            assert!(Instant::now() < deadline, "mock server did not start");
            std::thread::sleep(Duration::from_millis(20));
        }
        Self {
            url: format!("http://127.0.0.1:{port}"),
            state,
            _runtime: runtime,
        }
    }
}

/// A complete typed initial request carries literal record newlines through
/// native stdin without the controller/private-projection path or a Value writer.
#[cfg(all(target_os = "linux", feature = "distributed"))]
#[test]
fn execute_accepts_typed_initial_request_with_literal_multiline_records() {
    use aiperf_core::config::model::dataset::Dataset;
    use aiperf_core::protocol::runner_v2::decode_run_request_v2;
    use aiperf_core::protocol::runner_v2::event::RunEventKindV2;
    use serde::Deserialize;
    use serde_json::value::RawValue;

    struct ReapOnDrop(Child);
    impl Drop for ReapOnDrop {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }

    let _process_gate = HEAVY_PROCESS_GATE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mock = InProcessMock::start_with_config(aiperf_mock_server::MockServerConfig {
        fast: true,
        no_tokenizer: true,
        workers: 1,
        request_capture_capacity: 16,
        random_seed: Some(42),
        ..Default::default()
    });
    let directory = tempfile::tempdir().expect("owned fixture directory");
    let artifact_dir = directory.path().join("artifacts");
    let mut seed = minimal_valid_run_request(&artifact_dir, &mock.url, 1, 1);
    seed["run"]["random_seed"] = json!(42);
    seed["run"]["cfg"]["runtime"]["worker_groups"] = json!(1);
    seed["run"]["cfg"]["endpoint"]["timeout_seconds"] = json!(5.0);
    seed["run"]["cfg"]["datasets"] = json!([{
        "type": "file", "format": "raw_payload", "sampling": "sequential",
        "options": {}, "records": []
    }]);
    seed["run"]["cfg"]["artifacts"]["raw_path"] = json!("profile_export_raw.jsonl");
    let mut request = decode_run_request_v2(&serde_json::to_vec(&seed).unwrap())
        .expect("complete seed passes the actual strict request decoder");
    let payload = r#"{"model":"mock-model","messages":[{"role":"user","content":"framing } ] { [ \" \\ a"}],"max_tokens":4,"stream":true,"wire_marker":"first","wire_marker":"second"}"#;
    let records = format!("[\n{payload}\n]");
    let Dataset::File(file) = &mut request.run.cfg.datasets.as_mut().unwrap()[0] else {
        panic!("fixture must retain typed FileDataset records");
    };
    file.records = Some(RawValue::from_string(records.clone()).expect("valid raw records JSON"));
    // No Value writer after RawValue installation: the actual typed producer
    // emits the retained bytes, including both literal LF bytes.
    let wire = serde_json::to_vec(&request).expect("typed RunRequestV2 serialization");
    assert!(
        wire.windows(records.len())
            .any(|bytes| bytes == records.as_bytes())
    );
    assert_eq!(wire.iter().filter(|byte| **byte == b'\n').count(), 2);
    let decoded = decode_run_request_v2(&wire)
        .expect("the complete multiline wire passes strict decode before spawning the reader");
    let Dataset::File(file) = &decoded.run.cfg.datasets.as_ref().unwrap()[0] else {
        panic!("strict decode must retain FileDataset");
    };
    assert_eq!(file.records.as_ref().unwrap().get(), records);
    assert_eq!(
        decoded
            .run
            .cfg
            .runtime
            .as_ref()
            .expect("fixture supplies runtime")
            .worker_groups,
        1
    );
    eprintln!(
        "initial-frame fixture: complete strict decode passed; records retain two literal LF bytes; worker_groups=1"
    );
    let mut wire = wire;
    wire.push(b'\n');

    // Regular output files cannot fill a pipe. The sole input writer is scoped;
    // on every timeout/error the owned process is killed and reaped before join.
    let stdout_path = directory.path().join("stdout.jsonl");
    let stderr_path = directory.path().join("stderr.log");
    let mut child = ReapOnDrop(
        Command::new(binary())
            .arg("--execute-v2")
            .env_clear()
            .env("NO_PROXY", "127.0.0.1,localhost")
            .env("no_proxy", "127.0.0.1,localhost")
            .stdin(Stdio::piped())
            .stdout(std::fs::File::create(&stdout_path).unwrap())
            .stderr(std::fs::File::create(&stderr_path).unwrap())
            .spawn()
            .expect("spawn native initial-frame consumer"),
    );
    let mut stdin = child.0.stdin.take().expect("piped stdin");
    let status = std::thread::scope(|scope| {
        let writer = scope.spawn(move || {
            let result = stdin.write_all(&wire).and_then(|()| stdin.flush());
            (result, stdin)
        });
        let status = match child.0.wait_timeout(Duration::from_secs(60)) {
            Ok(Some(status)) => status,
            other => {
                let _ = child.0.kill();
                let _ = child.0.wait();
                panic!("native initial-frame process did not exit within 60s: {other:?}");
            }
        };
        // Keep stdin open through engine exit, not just through the initial
        // write: EOF before terminal would legitimately cancel a duplex run.
        let (written, stdin) = writer.join().expect("owned input writer joined");
        drop(stdin);
        // A truncating reader may close stdin during this write. Preserve its
        // stdout diagnosis below instead of mistaking BrokenPipe for the bug.
        (status, written)
    });
    let read_bounded = |path: &Path| {
        let mut bytes = Vec::new();
        std::fs::File::open(path)
            .unwrap()
            .take(8 * 1024 * 1024 + 1)
            .read_to_end(&mut bytes)
            .unwrap();
        assert!(bytes.len() <= 8 * 1024 * 1024, "bounded fixture output");
        String::from_utf8(bytes).expect("UTF-8 fixture output")
    };
    let stdout = read_bounded(&stdout_path);
    let stderr = read_bounded(&stderr_path);
    let mut events: Vec<Value> = Vec::new();
    for line in stdout.lines() {
        assert!(line.len() < 1024 * 1024, "bounded protocol event");
        let event: Value = serde_json::from_str(line).expect("stdout JSON event");
        serde_json::from_value::<RunEventKindV2>(event["event"].clone())
            .expect("known protocol event discriminator");
        assert_eq!(event["protocol_version"], 2);
        assert!(event["sequence"].as_u64().is_some());
        if let Some(previous) = events.last() {
            assert!(previous["sequence"].as_u64() < event["sequence"].as_u64());
        }
        events.push(event);
    }
    assert!(!events.is_empty(), "no events: {stderr}");
    assert_eq!(
        events
            .iter()
            .filter(|event| event["event"] == "run_terminal")
            .count(),
        1,
        "{stdout}\n{stderr}"
    );
    let terminal = events.last().unwrap();
    assert_eq!(terminal["event"], "run_terminal", "{stdout}\n{stderr}");
    assert_eq!(terminal["outcome"], "succeeded", "{stdout}\n{stderr}");
    assert_eq!(status.0.code(), Some(0), "{stdout}\n{stderr}");
    status.1.expect("the complete initial request was written");

    #[derive(Deserialize)]
    struct RawRow {
        payload: Box<RawValue>,
        status: u16,
        responses: Vec<Value>,
        #[serde(default)]
        error: Option<Value>,
    }
    let raw = read_bounded(&artifact_dir.join("profile_export_raw.jsonl"));
    let rows: Vec<RawRow> = raw
        .lines()
        .map(|line| serde_json::from_str(line).expect("raw request artifact row"))
        .collect();
    assert_eq!(
        rows.len(),
        1,
        "nonempty successful inference artifact: {raw}"
    );
    assert_eq!(rows[0].status, 200, "{raw}");
    assert!(rows[0].error.is_none(), "{raw}");
    assert!(!rows[0].responses.is_empty(), "{raw}");
    assert_eq!(rows[0].payload.get(), payload);
    let captures = mock.state.request_captures();
    assert!(
        captures.len() < 16,
        "capture capacity must not hide requests"
    );
    let inference: Vec<_> = captures
        .iter()
        .filter(|capture| capture.route == "/v1/chat/completions")
        .collect();
    assert_eq!(inference.len(), 1, "one real local inference request");
    assert_eq!(inference[0].body.as_slice(), payload.as_bytes());

    drop(child);
    drop(mock);
    let owned_root = directory.path().to_owned();
    directory
        .close()
        .expect("remove owned logs and artifacts after process cleanup");
    assert!(!owned_root.exists());
}

/// Preload a complete typed multiline request and its following cancel frame
/// before child startup, so control handoff cannot depend on frontend timing.
#[cfg(all(target_os = "linux", feature = "distributed"))]
#[test]
fn execute_accepts_pipelined_cancel_after_typed_multiline_initial_request() {
    use aiperf_core::config::model::dataset::Dataset;
    use aiperf_core::protocol::runner_v2::event::{ControlResultV2, RunEventKindV2};
    use aiperf_core::protocol::runner_v2::{
        ControlCommandV2, ControlOutcomeV2, ControlV2, decode_run_request_v2,
    };
    use serde_json::value::RawValue;
    use std::os::fd::{AsRawFd, FromRawFd};

    struct ReapOnDrop(Child);
    impl Drop for ReapOnDrop {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }

    let _process_gate = HEAVY_PROCESS_GATE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let directory = tempfile::tempdir().expect("owned pipelined-control fixture");
    let artifact_dir = directory.path().join("artifacts");
    // A passive loopback listener cannot complete the benchmark before cancel;
    // no live inference service or ambient network endpoint is involved.
    let (_listener, url) = blackhole_listener();
    let mut seed = minimal_valid_run_request(&artifact_dir, &url, 1000, 1);
    seed["run"]["random_seed"] = json!(42);
    seed["run"]["cfg"]["runtime"]["worker_groups"] = json!(1);
    seed["run"]["cfg"]["endpoint"]["timeout_seconds"] = json!(30.0);
    seed["run"]["cfg"]["datasets"] = json!([{
        "type": "file", "format": "raw_payload", "sampling": "sequential",
        "options": {}, "records": []
    }]);
    let mut request = decode_run_request_v2(&serde_json::to_vec(&seed).unwrap())
        .expect("complete strict seed before raw records installation");
    let payload = r#"{"model":"mock-model","messages":[{"role":"user","content":"framing } ] { [ \" \\ a"}],"max_tokens":4,"stream":true}"#;
    let records = format!("[\n{payload}\n]");
    let Dataset::File(file) = &mut request.run.cfg.datasets.as_mut().unwrap()[0] else {
        panic!("fixture requires typed FileDataset records");
    };
    file.records = Some(RawValue::from_string(records.clone()).expect("valid raw records"));
    let wire = serde_json::to_vec(&request).expect("typed request writer after RawValue install");
    assert_eq!(wire.iter().filter(|byte| **byte == b'\n').count(), 2);
    assert!(
        wire.windows(records.len())
            .any(|bytes| bytes == records.as_bytes())
    );
    let decoded = decode_run_request_v2(&wire).expect("complete multiline strict fixture");
    let Dataset::File(file) = &decoded.run.cfg.datasets.as_ref().unwrap()[0] else {
        panic!("complete wire must retain FileDataset records");
    };
    assert_eq!(file.records.as_ref().unwrap().get(), records);
    let row_payloads: Vec<Box<RawValue>> = serde_json::from_str(&records).unwrap();
    assert_eq!(row_payloads.len(), 1);
    assert_eq!(row_payloads[0].get(), payload);
    assert_eq!(
        decoded
            .run
            .cfg
            .runtime
            .as_ref()
            .expect("fixture supplies runtime")
            .worker_groups,
        1
    );
    let benchmark_id = decoded.run.benchmark_id;
    let control = ControlV2 {
        protocol_version: 2,
        command_id: r#"after-multiline-{}[]-"\-control"#.to_owned(),
        command: ControlCommandV2::Cancel,
    };
    let mut control_wire = serde_json::to_vec(&control).expect("typed cancel frame");
    assert!(!control_wire.contains(&b'\n'));
    assert_eq!(
        serde_json::from_slice::<ControlV2>(&control_wire).unwrap(),
        control
    );
    control_wire.push(b'\n');
    let mut packet = wire.clone();
    packet.push(b'\n');
    packet.extend_from_slice(&control_wire);
    assert_eq!(&packet[..wire.len()], wire.as_slice());
    assert_eq!(packet[wire.len()], b'\n');
    assert_eq!(&packet[wire.len() + 1..], control_wire.as_slice());
    assert_eq!(packet.iter().filter(|byte| **byte == b'\n').count(), 4);
    assert!(packet.len() <= 8 * 1024, "one bounded initial-reader chunk");

    // Populate an empty owned pipe before spawning the reader. The complete
    // following control is already available in the same <=8 KiB packet, not
    // raced against the child's initial framing. Keep the write end open until
    // exit so cancellation cannot accidentally be attributed to frontend EOF.
    let mut fds = [-1; 2];
    // SAFETY: fds is writable for two descriptors; successful pipe2 gives this
    // test exclusive ownership of both CLOEXEC descriptors.
    assert_eq!(unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC) }, 0);
    // SAFETY: pipe2 succeeded; each descriptor is transferred to one File once.
    let reader = unsafe { std::fs::File::from_raw_fd(fds[0]) };
    // SAFETY: the distinct write descriptor is also transferred exactly once.
    let mut producer = unsafe { std::fs::File::from_raw_fd(fds[1]) };
    // SAFETY: producer owns a valid pipe fd; F_GETPIPE_SZ takes no pointer.
    let capacity = unsafe { libc::fcntl(producer.as_raw_fd(), libc::F_GETPIPE_SZ) };
    assert!(
        capacity > 0 && packet.len() <= capacity as usize,
        "bounded preloaded pipe"
    );
    assert_eq!(
        producer
            .write(&packet)
            .expect("preload one complete packet"),
        packet.len()
    );
    let mut queued: libc::c_int = 0;
    // SAFETY: reader owns a valid pipe fd and queued is writable for c_int.
    assert_eq!(
        unsafe { libc::ioctl(reader.as_raw_fd(), libc::FIONREAD, &mut queued) },
        0
    );
    assert_eq!(
        queued as usize,
        packet.len(),
        "all request and exact control bytes precede startup"
    );
    eprintln!(
        "multiline-control fixture: complete strict request plus exact typed cancel preloaded; stdin remains open"
    );

    let stdout_path = directory.path().join("stdout.jsonl");
    let stderr_path = directory.path().join("stderr.log");
    let mut child = ReapOnDrop(
        Command::new(binary())
            .arg("--execute-v2")
            .env_clear()
            .env("NO_PROXY", "127.0.0.1,localhost")
            .env("no_proxy", "127.0.0.1,localhost")
            .stdin(Stdio::from(reader))
            .stdout(std::fs::File::create(&stdout_path).unwrap())
            .stderr(std::fs::File::create(&stderr_path).unwrap())
            .spawn()
            .expect("spawn actual native duplex consumer"),
    );
    let status = match child.0.wait_timeout(Duration::from_secs(60)) {
        Ok(Some(status)) => status,
        other => {
            let _ = child.0.kill();
            let _ = child.0.wait();
            panic!("pipelined multiline control exceeded bounded exit: {other:?}");
        }
    };
    let read_bounded = |path: &Path| {
        let mut bytes = Vec::new();
        std::fs::File::open(path)
            .unwrap()
            .take(8 * 1024 * 1024 + 1)
            .read_to_end(&mut bytes)
            .unwrap();
        assert!(bytes.len() <= 8 * 1024 * 1024, "bounded native output");
        String::from_utf8(bytes).expect("UTF-8 native output")
    };
    let stdout = read_bounded(&stdout_path);
    let stderr = read_bounded(&stderr_path);
    let mut events: Vec<Value> = Vec::new();
    for line in stdout.lines() {
        assert!(line.len() < 1024 * 1024, "bounded event frame");
        let event: Value = serde_json::from_str(line).expect("physical JSONL event");
        serde_json::from_value::<RunEventKindV2>(event["event"].clone()).expect("known event tag");
        assert_eq!(event["protocol_version"], 2);
        assert_eq!(event["benchmark_id"], benchmark_id);
        let sequence = event["sequence"].as_u64().expect("event sequence");
        if let Some(previous) = events.last() {
            assert!(previous["sequence"].as_u64().unwrap() < sequence);
        }
        events.push(event);
    }
    assert_eq!(
        events.first().expect("run_started")["event"],
        "run_started",
        "{stdout}\n{stderr}"
    );
    assert_eq!(events[0]["sequence"], 0);
    let controls: Vec<_> = events
        .iter()
        .enumerate()
        .filter(|(_, event)| event["event"] == "control_result")
        .collect();
    assert_eq!(
        controls.len(),
        1,
        "one exact following control: {stdout}\n{stderr}"
    );
    let (control_index, reply) = controls[0];
    let reply: ControlResultV2 =
        serde_json::from_value(reply.clone()).expect("strict control result");
    assert_eq!(reply.command_id, control.command_id);
    assert_eq!(reply.command, ControlCommandV2::Cancel);
    assert_eq!(
        reply.outcome,
        ControlOutcomeV2::Accepted,
        "{stdout}\n{stderr}"
    );
    assert_eq!(reply.reason, None);
    assert!(
        control_index > 0 && control_index < events.len() - 1,
        "start < accepted cancel < terminal"
    );
    assert_eq!(
        events
            .iter()
            .filter(|event| event["event"] == "run_terminal")
            .count(),
        1
    );
    let terminal = events.last().unwrap();
    assert_eq!(terminal["event"], "run_terminal");
    assert_eq!(terminal["outcome"], "cancelled", "{stdout}\n{stderr}");
    assert_eq!(terminal["success"], false);
    assert_eq!(status.code(), Some(130), "{stdout}\n{stderr}");

    // This companion pins cancellation/leftover carriage, not completed HTTP
    // inference; the unchanged successful multiline test owns that byte proof.
    drop(child);
    drop(producer);
    let owned_root = directory.path().to_owned();
    directory
        .close()
        .expect("clean owned control fixture after reap");
    assert!(!owned_root.exists());
}

/// A real distributed (`worker_groups: 2`) `--execute-v2` controller session
/// against the mock server publishes the dashboard's live presentation:
/// per-phase `phase_progress` merged across groups, one
/// `worker_status` row per group carrying that group process's `/proc`
/// health, and live `gpu_telemetry` merged from the groups' DCGM sources.
#[cfg(all(target_os = "linux", feature = "distributed"))]
#[test]
fn distributed_execute_publishes_progress_group_health_and_live_gpu() {
    use aiperf_core::protocol::runner_v2::event::{
        GpuTelemetryV2, PhaseProgressV2, WorkerStatusV2,
    };
    let _process_gate = HEAVY_PROCESS_GATE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mock = InProcessMock::start();
    let artifact_dir = tempfile::tempdir().expect("artifact tempdir");
    let mut request = minimal_valid_run_request(artifact_dir.path(), &mock.url, 160, 8);
    let cfg = &mut request["run"]["cfg"];
    cfg["runtime"]["worker_groups"] = json!(2);
    cfg["runtime"]["workers"] = json!(2);
    cfg["runtime"]["stats_interval"] = json!(0.25);
    cfg["datasets"][0]["entries"] = json!(16);
    cfg["gpu_telemetry"] = json!({
        "enabled": true,
        "collector": "dcgm",
        "mode": "realtime_dashboard",
        "metrics_file": null,
        "urls": [
            format!("{}/dcgm1/metrics", mock.url),
            format!("{}/dcgm2/metrics", mock.url)
        ]
    });
    // The controller and its worker groups share this stderr; drain it to a
    // file so diagnostics can never fill an unread pipe and stall the run.
    let stderr_path = artifact_dir.path().join("engine-stderr.log");
    let mut child = Command::new(binary())
        .arg("--execute-v2")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(std::fs::File::create(&stderr_path).expect("stderr log"))
        .spawn()
        .expect("spawn aiperf");
    write_request_frame(&mut child, &request);
    let lines = read_all_stdout_lines_until_terminal(&mut child);
    let stderr = std::fs::read_to_string(&stderr_path).unwrap_or_default();
    let events: Vec<Value> = lines
        .iter()
        .map(|line| serde_json::from_str(line).expect("typed JSON event"))
        .collect();
    let terminal = events.last().expect("run_terminal");
    assert_eq!(terminal["event"], "run_terminal");
    assert_eq!(
        terminal["outcome"], "succeeded",
        "{terminal}\nstderr:\n{stderr}"
    );
    let live_send_failures = stderr
        .matches("failed to send worker-group live snapshot")
        .count();
    assert_eq!(live_send_failures, 0, "stderr:\n{stderr}");
    let of = |kind: &str| -> Vec<&Value> {
        events
            .iter()
            .filter(|event| event["event"] == kind)
            .collect()
    };

    let progress: Vec<PhaseProgressV2> = of("phase_progress")
        .into_iter()
        .map(|event| serde_json::from_value(event.clone()).expect("strict phase_progress"))
        .collect();
    let profiling = progress
        .iter()
        .rfind(|update| update.phase_name == "profiling")
        .unwrap_or_else(|| panic!("controller phase_progress: {events:#?}"));
    let stats = &profiling.stats;
    assert_eq!(stats.total_expected_requests, Some(160));
    assert!(stats.requests_completed > 0, "{stats:#?}");
    assert!(stats.requests_completed <= stats.requests_sent);
    // In flight never exceeds the run's concurrency cap.
    for update in &progress {
        let stats = &update.stats;
        let in_flight = stats.requests_sent - stats.requests_completed - stats.requests_cancelled;
        assert!(in_flight <= 8, "{update:#?}");
    }
    assert!(profiling.observed_at_ns > 1_577_836_800_000_000_000);

    let tables: Vec<WorkerStatusV2> = of("worker_status")
        .into_iter()
        .map(|event| serde_json::from_value(event.clone()).expect("strict worker_status"))
        .collect();
    let rows: Vec<&str> = tables
        .last()
        .unwrap_or_else(|| panic!("worker_status: {events:#?}"))
        .workers
        .iter()
        .map(|worker| worker.worker_id.as_str())
        .collect();
    assert_eq!(rows, ["worker_group_0", "worker_group_1"]);
    // Each group process ships its own /proc health.
    for group in ["worker_group_0", "worker_group_1"] {
        assert!(
            tables
                .iter()
                .flat_map(|table| &table.workers)
                .any(|worker| {
                    worker.worker_id == group
                        && worker.rss_bytes.is_some_and(|rss| rss > 0)
                        && worker.read_chars.is_some()
                }),
            "{group} health: {tables:#?}"
        );
    }

    let gpus: Vec<GpuTelemetryV2> = of("gpu_telemetry")
        .into_iter()
        .map(|event| serde_json::from_value(event.clone()).expect("strict gpu_telemetry"))
        .collect();
    let last = gpus
        .last()
        .unwrap_or_else(|| panic!("distributed live gpu_telemetry: {events:#?}"));
    assert!(!last.gpus.is_empty());
    assert!(last.gpus.iter().all(|gpu| !gpu.metrics.is_empty()));
    assert_eq!(child.wait().expect("wait for controller").code(), Some(0));
}

#[cfg(all(target_os = "linux", feature = "distributed"))]
mod exact_projection {
    use std::collections::{BTreeMap, BTreeSet};
    use std::path::PathBuf;

    use aiperf_core::config::model::dataset::Dataset;
    use aiperf_core::protocol::runner_v2::RunRequestV2;
    use serde::Deserialize;
    use serde_json::value::RawValue;
    use sha2::{Digest, Sha256};

    use super::*;

    const CAPACITY: usize = 64;
    const FAKE_KEY: &str = "s1-native-only-fake-endpoint-key";
    const WIDE_A: &str = "18446744073709551616";
    const WIDE_B: &str = "18446744073709551617";

    // Write to the actual stderr handle: successful libtest capture must not
    // discard the only retained byte/hash evidence when temporary files drop.
    macro_rules! evidence {
        ($($args:tt)*) => {
            writeln!(std::io::stderr().lock(), $($args)*)
                .expect("retain native proof evidence")
        };
    }

    fn mock() -> InProcessMock {
        InProcessMock::start_with_config(aiperf_mock_server::MockServerConfig {
            no_tokenizer: true,
            workers: 4,
            ttft: 250.0,
            itl: 1.0,
            request_capture_capacity: CAPACITY,
            ..Default::default()
        })
    }

    fn request(
        directory: &Path,
        url: &str,
        format: &str,
        records: &str,
        count: u64,
        groups: u32,
    ) -> RunRequestV2 {
        let mut seed = minimal_valid_run_request(directory, url, count, 2);
        let cfg = &mut seed["run"]["cfg"];
        cfg["runtime"]["worker_groups"] = json!(groups);
        cfg["runtime"]["workers"] = json!(groups);
        cfg["runtime"]["stats_interval"] = json!(0.05);
        cfg["runtime"]["ui"] = json!("none");
        cfg["artifacts"]["raw_path"] = json!("profile_export_raw.jsonl");
        cfg["artifacts"]["records_path"] = json!("profile_export.jsonl");
        cfg["trajectory_start_min_ratio"] = json!(0.0);
        cfg["trajectory_start_max_ratio"] = json!(0.0);
        if format == "weka_trace" {
            // This fixture's wide-hash projection runs on the graph engine;
            // select it explicitly.
            cfg["replay_engine"] = json!("graph");
        }
        // Graph-trace phases partition by session space across worker groups: a
        // static requests budget is refused at admission
        // (validate_graph_distributed_phases). Only the graph formats convert;
        // the same four trace instances still issue the same four requests per
        // arm (2 sessions per group at 2 groups), preserving cardinality,
        // ordinals and every AA/AB local/two-WG oracle.
        if matches!(format, "weka_trace" | "dag_jsonl") {
            let phase = &mut cfg["phases"][0];
            phase.as_object_mut().unwrap().remove("requests");
            phase["sessions"] = json!(count);
        }
        cfg["datasets"] = json!([{
            "type": "file", "format": format, "sampling": "sequential",
            "entries": count, "random_seed": 42, "options": {}
        }]);
        seed["run"]["random_seed"] = json!(42);
        // Complete ordinary fields before installing the one exact raw owner.
        let mut request: RunRequestV2 = serde_json::from_value(seed).expect("typed run seed");
        let Dataset::File(file) = &mut request.run.cfg.datasets.as_mut().unwrap()[0] else {
            panic!("file dataset");
        };
        file.records = Some(RawValue::from_string(records.to_owned()).expect("records JSON"));
        request.run.cfg.endpoint.as_mut().unwrap().api_key = Some(FAKE_KEY.to_owned());
        request
    }

    fn compact(text: &str) -> String {
        let mut output = String::new();
        let (mut quoted, mut escaped) = (false, false);
        for ch in text.chars() {
            if quoted {
                output.push(ch);
                if escaped {
                    escaped = false;
                } else if ch == '\\' {
                    escaped = true;
                } else if ch == '"' {
                    quoted = false;
                }
            } else if ch == '"' {
                quoted = true;
                output.push(ch);
            } else if !matches!(ch, ' ' | '\t' | '\r' | '\n') {
                output.push(ch);
            }
        }
        output
    }

    fn sha(bytes: &[u8]) -> String {
        format!("{:x}", Sha256::digest(bytes))
    }

    struct OwnedChild(Child);

    impl Drop for OwnedChild {
        fn drop(&mut self) {
            if self.0.try_wait().ok().flatten().is_none() {
                let _ = self.0.kill();
            }
            let _ = self.0.wait();
        }
    }

    // Observe only this controller's children, not unrelated processes or environments.
    fn worker_processes(controller: u32) -> BTreeSet<(u32, u64)> {
        let mut found = BTreeSet::new();
        let Ok(tasks) = std::fs::read_dir(format!("/proc/{controller}/task")) else {
            return found;
        };
        for task in tasks.flatten() {
            let children =
                std::fs::read_to_string(task.path().join("children")).unwrap_or_default();
            for pid in children
                .split_whitespace()
                .filter_map(|pid| pid.parse::<u32>().ok())
            {
                let root = PathBuf::from(format!("/proc/{pid}"));
                let Ok(command) = std::fs::read(root.join("cmdline")) else {
                    continue;
                };
                if !command
                    .split(|byte| *byte == 0)
                    .any(|arg| arg == b"--worker-group")
                {
                    continue;
                }
                let Ok(stat) = std::fs::read_to_string(root.join("stat")) else {
                    continue;
                };
                let fields: Vec<_> = stat
                    .rsplit_once(')')
                    .expect("process stat")
                    .1
                    .split_whitespace()
                    .collect();
                if fields[1].parse::<u32>().ok() == Some(controller) {
                    let Ok(executable) = std::fs::read_link(root.join("exe")) else {
                        continue;
                    };
                    // /proc resolves symlinks; compare against the canonical
                    // form of the pinned expected executable.
                    assert_eq!(
                        executable,
                        std::fs::canonicalize(binary()).expect("pinned expected executable")
                    );
                    found.insert((pid, fields[19].parse().expect("process start ticks")));
                }
            }
        }
        found
    }

    struct ArmEvidence<'a> {
        directory: Option<tempfile::TempDir>,
        mock: &'a InProcessMock,
        label: &'a str,
    }

    impl ArmEvidence<'_> {
        fn path(&self) -> &Path {
            self.directory.as_ref().unwrap().path()
        }
    }

    impl Drop for ArmEvidence<'_> {
        fn drop(&mut self) {
            if std::thread::panicking() {
                for capture in self.mock.state.request_captures() {
                    evidence!(
                        "S1_NATIVE_FAILURE_WIRE {}",
                        json!({
                            "arm":self.label,"route":capture.route,"sha256":sha(&capture.body),
                            "body":String::from_utf8_lossy(&capture.body)
                        })
                    );
                }
                let retained = self.directory.take().unwrap().keep();
                evidence!(
                    "S1_NATIVE_FAILURE_ARTIFACTS {}",
                    json!({"arm":self.label,"directory":retained})
                );
            }
        }
    }

    #[derive(Deserialize)]
    struct RawRecord {
        metadata: Value,
        payload: Box<RawValue>,
        status: u16,
        error: Option<Value>,
    }

    fn run(
        mock: &InProcessMock,
        label: &str,
        format: &str,
        records: &str,
        count: u64,
        groups: u32,
    ) -> BTreeMap<u64, Vec<u8>> {
        let directory = ArmEvidence {
            directory: Some(tempfile::tempdir().expect("distinct arm artifacts")),
            mock,
            label,
        };
        let request = request(directory.path(), &mock.url, format, records, count, groups);
        let mut wire = serde_json::to_vec(&request).expect("typed exact request encode");
        assert!(
            String::from_utf8_lossy(&wire).contains(records),
            "typed records must reach stdin verbatim"
        );
        wire.push(b'\n');
        mock.state.clear_request_captures();
        let stderr_path = directory.path().join("engine-stderr.log");
        let mut command = Command::new(binary());
        // The native process needs no host credentials, launcher state, proxy,
        // test fault overrides, or tokenizer cache. Keep only dynamic-linker
        // setup and the parent's explicitly short temporary root.
        command.arg("--execute-v2").env_clear();
        if let Some(path) = std::env::var_os("LD_LIBRARY_PATH") {
            command.env("LD_LIBRARY_PATH", path);
        }
        command
            .env("TMPDIR", std::env::temp_dir())
            .env("HOME", directory.path())
            .env("AIPERF_DISTRIBUTED_LAUNCHER", "local")
            .env(
                aiperf_core::protocol::controller::join::DISTRIBUTED_TRUST_ENV,
                "token",
            )
            .env("AIPERF_RNG_BACKEND", "python")
            .env("HF_HUB_OFFLINE", "1")
            .env("TRANSFORMERS_OFFLINE", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(std::fs::File::create(&stderr_path).expect("bounded process stderr file"));
        let mut child = OwnedChild(command.spawn().expect("spawn exact native run"));
        let stdout = child.0.stdout.take().unwrap();
        let stdout_path = directory.path().join("engine-stdout.jsonl");
        let (tx, rx) = mpsc::sync_channel(32);
        let reader = std::thread::spawn(move || {
            let mut retained = std::fs::File::create(stdout_path).expect("retain native events");
            let mut reader = BufReader::new(stdout);
            let mut total = 0;
            loop {
                let mut line = String::new();
                let read = (&mut reader).take(1024 * 1024 + 1).read_line(&mut line);
                let stop = !matches!(read, Ok(size) if size > 0 && size <= 1024 * 1024);
                if stop {
                    if !matches!(read, Ok(0)) {
                        let _ = tx.send(Err("invalid or oversized stdout event".to_owned()));
                    }
                    break;
                }
                total += line.len();
                if total > 8 * 1024 * 1024 {
                    let _ = tx.send(Err("stdout exceeded the complete-event budget".to_owned()));
                    break;
                }
                retained
                    .write_all(line.as_bytes())
                    .expect("retain complete native event");
                let terminal = serde_json::from_str::<Value>(&line)
                    .is_ok_and(|event| event["event"] == "run_terminal");
                if tx.send(Ok(line)).is_err() || terminal {
                    break;
                }
            }
        });
        child
            .0
            .stdin
            .as_mut()
            .unwrap()
            .write_all(&wire)
            .expect("typed request frame");
        let deadline = Instant::now() + controller_event_budget();
        let mut events = Vec::<Value>::new();
        let mut processes = BTreeSet::new();
        loop {
            if groups == 2 && child.0.try_wait().expect("controller live check").is_none() {
                processes.extend(worker_processes(child.0.id()));
            }
            assert!(
                Instant::now() < deadline,
                "{label}: native deadline; stderr={}",
                std::fs::read_to_string(&stderr_path).unwrap_or_default()
            );
            let line = match rx.recv_timeout(Duration::from_millis(20)) {
                Ok(line) => line.expect("bounded stdout event"),
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(error) => panic!(
                    "{label}: stdout ended before terminal: {error}; stderr={}",
                    std::fs::read_to_string(&stderr_path).unwrap_or_default()
                ),
            };
            let event: Value = serde_json::from_str(&line).expect("native event JSON");
            assert_eq!(event["benchmark_id"], request.run.benchmark_id);
            if let Some(previous) = events.last() {
                assert!(
                    event["sequence"].as_u64().unwrap() > previous["sequence"].as_u64().unwrap()
                );
            }
            let terminal = event["event"] == "run_terminal";
            events.push(event);
            assert!(events.len() < 1024, "bounded event count");
            if terminal {
                break;
            }
        }
        let status = child
            .0
            .wait_timeout(Duration::from_secs(10))
            .unwrap()
            .expect("exit after terminal");
        reader.join().expect("join stdout reader");
        let captures = mock.state.request_captures();
        assert!(
            captures.len() < CAPACITY,
            "capture eviction would invalidate evidence"
        );
        let bodies: Vec<_> = captures
            .iter()
            .filter(|capture| capture.route.ends_with("/chat/completions"))
            .map(|capture| capture.body.clone())
            .collect();
        let stderr = std::fs::read_to_string(&stderr_path).expect("native stderr");
        evidence!(
            "S1_NATIVE_PROCESS {}",
            json!({"arm":label,"groups":groups,"request_sha256":sha(&wire),"records":records,"worker_processes":processes,"events":events,"stderr":stderr})
        );
        for (index, body) in bodies.iter().enumerate() {
            evidence!(
                "S1_NATIVE_WIRE {}",
                json!({"arm":label,"capture":index,"sha256":sha(body),"body":std::str::from_utf8(body).unwrap()})
            );
        }
        assert!(status.success(), "{label}: {status}; {stderr}");
        assert_eq!(events.first().unwrap()["event"], "run_started");
        assert_eq!(
            events.last().unwrap()["outcome"],
            "succeeded",
            "{label}: {events:?}"
        );
        assert_eq!(
            bodies.len() as u64,
            count,
            "{label}: actual inference requests"
        );
        if groups == 2 {
            assert_eq!(
                processes.len(),
                2,
                "{label}: two actual pinned worker subprocesses"
            );
            // Graph arms (weka_trace/dag_jsonl) publish no worker_status health
            // channel (no live-publisher wiring on the graph execution path);
            // their both-group contribution proof is the direct partition join
            // after the exported records are read below. Scheduled arms keep
            // the existing health checks unchanged.
            if !matches!(format, "weka_trace" | "dag_jsonl") {
                for group in ["worker_group_0", "worker_group_1"] {
                    assert!(
                        events
                            .iter()
                            .filter(|event| event["event"] == "worker_status")
                            .flat_map(|event| event["workers"].as_array().unwrap())
                            .any(|worker| worker["worker_id"] == group
                                && worker["tasks_completed"]
                                    .as_u64()
                                    .is_some_and(|count| count > 0)
                                && worker["rss_bytes"].as_u64().is_some_and(|rss| rss > 0)),
                        "{label}: no actual contribution/health from {group}"
                    );
                }
            }
        }
        let raw_text = std::fs::read_to_string(directory.path().join("profile_export_raw.jsonl"))
            .expect("current raw records");
        let stream = serde_json::Deserializer::from_str(&raw_text).into_iter::<RawRecord>();
        let mut ordered = BTreeMap::new();
        for row in stream {
            let row = row.expect("raw record retaining exact payload");
            assert_eq!(row.status, 200);
            assert!(row.error.is_none());
            let ordinal = row.metadata["global_dispatch_index"]
                .as_u64()
                .or_else(|| row.metadata["session_num"].as_u64())
                .expect("stable global record ordinal");
            let body = row.payload.get().as_bytes().to_vec();
            evidence!(
                "S1_NATIVE_RECORD {}",
                json!({"arm":label,"metadata":row.metadata,"ordinal":ordinal,"sha256":sha(&body),"body":row.payload.get()})
            );
            assert!(
                ordered.insert(ordinal, body).is_none(),
                "duplicate dispatch ordinal"
            );
        }
        assert_eq!(
            ordered.keys().copied().collect::<Vec<_>>(),
            (0..count).collect::<Vec<_>>()
        );
        let mut captured = bodies;
        captured.sort();
        let mut exported: Vec<_> = ordered.values().cloned().collect();
        exported.sort();
        assert_eq!(
            exported, captured,
            "{label}: exported payloads equal actual HTTP body bytes"
        );
        if groups == 2 && matches!(format, "weka_trace" | "dag_jsonl") {
            // Direct both-group contribution proof for graph arms. The graph path has no
            // worker_status health channel and none is claimed; contribution is
            // proven by joining each capture's x-correlation-id header to the
            // exported records' identity and by the report-admission ordinals'
            // residue classes: worker groups stride the REPORT ordinal space by
            // residue class (group-disjoint, assigned once at admission, never
            // reassigned; fallback lanes stay group-scoped), so complete
            // nonempty residue classes mean every group executed its owned
            // share.
            //
            // The two ordinal spaces are deliberately distinct: the record's
            // session_num is the group-strided report-admission ordinal, while
            // the wire x-correlation-id header carries the SOURCE trace
            // instance ("{template}::instance-N"), which the record retains
            // verbatim as its conversation_id. The capture/record join and the
            // coverage comparison therefore read the source identity on both
            // sides; only the residue proof reads the report ordinal
            // (session_num, NOT global_dispatch_index arrival order).
            let mut record_ordinals = std::collections::BTreeSet::new();
            let mut record_source_ordinals = std::collections::BTreeSet::new();
            let mut record_by_request_id = BTreeMap::new();
            for row in serde_json::Deserializer::from_str(&raw_text).into_iter::<RawRecord>() {
                let row = row.expect("raw record for session join");
                let ordinal = row.metadata["session_num"]
                    .as_u64()
                    .expect("report-admission ordinal in exported record");
                assert!(
                    record_ordinals.insert(ordinal),
                    "{label}: duplicate exported report ordinal {ordinal}"
                );
                let source = row.metadata["conversation_id"]
                    .as_str()
                    .expect("trace-instance conversation id in exported record");
                let source_ordinal: u64 = source
                    .rsplit_once("::instance-")
                    .and_then(|(_, tail)| tail.parse().ok())
                    .expect("instance ordinal in exported conversation id");
                assert!(
                    record_source_ordinals.insert(source_ordinal),
                    "{label}: duplicate exported source ordinal {source_ordinal}"
                );
                let request_id = row.metadata["x_request_id"]
                    .as_str()
                    .expect("x-request-id in exported record")
                    .to_owned();
                let body = row.payload.get().as_bytes().to_vec();
                assert!(
                    record_by_request_id
                        .insert(request_id, (source_ordinal, body))
                        .is_none(),
                    "{label}: duplicate exported x-request-id"
                );
            }
            let mut wire_ordinals = BTreeMap::new();
            let mut seen_request_ids = std::collections::BTreeSet::new();
            for capture in captures
                .iter()
                .filter(|capture| capture.route.ends_with("/chat/completions"))
            {
                let header = capture
                    .header("x-correlation-id")
                    .expect("capture carries x-correlation-id");
                let header = std::str::from_utf8(header).expect("utf8 correlation id");
                let ordinal: u64 = header
                    .rsplit_once("::instance-")
                    .and_then(|(_, tail)| tail.parse().ok())
                    .expect("instance ordinal in capture correlation id");
                assert!(
                    record_source_ordinals.contains(&ordinal),
                    "{label}: capture source ordinal {ordinal} has no exported record"
                );
                assert!(
                    wire_ordinals.insert(ordinal, ()).is_none(),
                    "{label}: duplicate capture source ordinal {ordinal}"
                );
                // Request-level bijection (the flatgraph precedent): the
                // client-generated x-request-id binds this capture to exactly
                // one exported record, and the matched pair must agree on the
                // session ordinal and the exact body bytes — a payload swapped
                // between identical A/A bodies fails here, not in the multiset.
                let request_id = capture
                    .header("x-request-id")
                    .expect("capture carries x-request-id");
                let request_id = std::str::from_utf8(request_id).expect("utf8 request id");
                assert!(
                    seen_request_ids.insert(request_id),
                    "{label}: duplicate capture x-request-id {request_id}"
                );
                let Some((record_ordinal, record_body)) = record_by_request_id.get(request_id)
                else {
                    panic!("{label}: capture x-request-id {request_id} has no exported record");
                };
                assert_eq!(
                    *record_ordinal, ordinal,
                    "{label}: x-request-id {request_id} joins mismatched session ordinals"
                );
                assert_eq!(
                    record_body.as_slice(),
                    capture.body.as_slice(),
                    "{label}: x-request-id {request_id} body mismatch (cross-session swap)"
                );
            }
            assert_eq!(
                wire_ordinals.keys().copied().collect::<Vec<_>>(),
                record_source_ordinals.iter().copied().collect::<Vec<_>>(),
                "{label}: captures and exports cover the same sessions"
            );
            assert_eq!(
                seen_request_ids.len(),
                record_by_request_id.len(),
                "{label}: capture/export x-request-id bijection incomplete"
            );
            for group in 0..groups as u64 {
                let owned: Vec<u64> = record_ordinals
                    .iter()
                    .copied()
                    .filter(|ordinal| ordinal % groups as u64 == group)
                    .collect();
                assert!(
                    !owned.is_empty(),
                    "{label}: worker_group_{group} contributed no records (residue class empty)"
                );
                evidence!(
                    "S1_NATIVE_CONTRIBUTION {}",
                    json!({"arm": label, "group": group, "ordinals": owned})
                );
            }
        }
        ordered
    }

    fn messages(bodies: &BTreeMap<u64, Vec<u8>>) -> BTreeMap<u64, Value> {
        bodies
            .iter()
            .map(|(ordinal, body)| {
                (
                    *ordinal,
                    serde_json::from_slice::<Value>(body).unwrap()["messages"].clone(),
                )
            })
            .collect()
    }

    fn weka_records(second: &str) -> String {
        let rows: Vec<_> = (0..4).map(|index| format!(r#"{{"id":"root-{index}","models":["mock-model"],"block_size":64,"hash_id_scope":"global","tool_tokens":0,"system_tokens":0,"requests":[{{"t":0.0,"type":"n","model":"mock-model","in":128,"out":2,"hash_ids":[{WIDE_A},{second}],"input_types":["text"],"output_types":["text"],"stop":"end","api_time":0.05,"think_time":0.0}}]}}"#)).collect();
        format!("[{}]", rows.join(",\n"))
    }

    pub(super) fn weka() {
        let mock = mock();
        let aa = weka_records(WIDE_A);
        let ab = weka_records(WIDE_B);
        let local_aa = messages(&run(&mock, "weka-aa-local", "weka_trace", &aa, 4, 1));
        let local_ab = messages(&run(&mock, "weka-ab-local", "weka_trace", &ab, 4, 1));
        assert_ne!(
            local_aa, local_ab,
            "wide hashes must change actual synthesized prompts"
        );
        assert_eq!(
            local_aa,
            messages(&run(&mock, "weka-aa-two", "weka_trace", &aa, 4, 2))
        );
        assert_eq!(
            local_ab,
            messages(&run(&mock, "weka-ab-two", "weka_trace", &ab, 4, 2))
        );
    }

    pub(super) fn raw_payload() {
        let mock = mock();
        let escaped = concat!(
            r#"{ "z":1e2, "messages":[{"content":""#,
            r"\u",
            "0041",
            r#"","role":"user"}], "vend"#,
            r"\u",
            "006f",
            r#"r":true, "model":"mock-model", "stream":true, "max_tokens":2 }"#,
        );
        let literal = r#"{ "z":1e2, "messages":[{"content":"A","role":"user"}], "vendor":true, "model":"mock-model", "stream":true, "max_tokens":2 }"#;
        assert_ne!(compact(escaped), compact(literal));
        assert_eq!(
            serde_json::from_str::<Value>(escaped).unwrap(),
            serde_json::from_str::<Value>(literal).unwrap()
        );
        for (name, payload) in [("escaped", escaped), ("literal", literal)] {
            let records = format!("[\n{}\n]", [payload; 4].join(",\n"));
            let expected = compact(payload).into_bytes();
            for groups in [1, 2] {
                let result = run(
                    &mock,
                    &format!("raw-{name}-{groups}"),
                    "raw_payload",
                    &records,
                    4,
                    groups,
                );
                assert!(
                    result.values().all(|body| body == &expected),
                    "raw body must retain escapes/key order/number spelling"
                );
            }
        }
    }

    fn dag_records(message: &str) -> String {
        format!("[{}]", (0..4).map(|index| format!(r#"{{"session_id":"dag-{index}","turns":[{{"messages":[{message}],"max_tokens":2}}]}}"#)).collect::<Vec<_>>().join(",\n"))
    }

    fn compiled(records: &str) -> BTreeMap<String, Vec<u8>> {
        use aiperf_core::segment_store::segment::ContentKind;
        use aiperf_workloads::dataset::graph_input_config::GraphInputConfig;
        use aiperf_workloads::dataset::{DatasetSource, LoadConfig};
        let rows: Vec<Box<RawValue>> = serde_json::from_str(records).unwrap();
        let bytes = rows
            .iter()
            .map(|row| compact(row.get()))
            .collect::<Vec<_>>()
            .join("\n");
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let bundle = runtime
            .block_on(aiperf_workloads::graph::input::compile_dag_jsonl_input(
                GraphInputConfig {
                    load: LoadConfig::new(DatasetSource::Bytes(bytes.into())),
                    root_limit: None,
                },
                &aiperf_core::tokenizers::TiktokenTokenizer::builtin(),
            ))
            .expect("actual DAG compiler");
        let store = bundle.segments;
        store
            .handles()
            .filter(|handle| store.required_node(*handle).unwrap().kind() == ContentKind::Message)
            .map(|handle| {
                (
                    store.canonical_id(handle).unwrap().to_hex(),
                    store.bytes(store.view(handle).unwrap()).unwrap().to_vec(),
                )
            })
            .collect()
    }

    pub(super) fn dag() {
        use aiperf_core::protocol::controller::join::projection::SecretFreeRun;
        let mock = mock();
        let escaped = concat!(
            r#"{"content":""#,
            r"\u",
            "0041",
            r#"","ro"#,
            r"\u",
            "006c",
            r#"e":"user","vendor":{"z":1e2}}"#,
        );
        let literal = r#"{"content":"A","role":"user","vendor":{"z":1e2}}"#;
        assert_ne!(escaped, literal);
        assert_eq!(
            serde_json::from_str::<Value>(escaped).unwrap(),
            serde_json::from_str::<Value>(literal).unwrap()
        );
        let mut identities = Vec::new();
        for (name, message) in [("escaped", escaped), ("literal", literal)] {
            let records = dag_records(message);
            let typed = request(
                Path::new("/tmp/s1-dag-compiler-only"),
                &mock.url,
                "dag_jsonl",
                &records,
                4,
                2,
            );
            let (projection, slots) = SecretFreeRun::extract(&typed.run).unwrap();
            let restored = SecretFreeRun::decode(&projection.encode().unwrap())
                .unwrap()
                .restore(&slots)
                .unwrap();
            let Dataset::File(file) = &restored.cfg.datasets.as_ref().unwrap()[0] else {
                panic!("file records")
            };
            assert_eq!(file.records.as_ref().unwrap().get(), records);
            let before = compiled(&records);
            assert_eq!(before.len(), 1, "identical compiled messages deduplicate");
            assert_eq!(
                before.values().next().unwrap().as_slice(),
                message.as_bytes()
            );
            assert_eq!(before, compiled(file.records.as_ref().unwrap().get()));
            identities.push(before.keys().next().unwrap().clone());
            evidence!(
                "S1_NATIVE_COMPILED {}",
                json!({"arm":name,"identities":before.keys().collect::<Vec<_>>(),"message":message,"sha256":sha(message.as_bytes())})
            );
            #[derive(Deserialize)]
            struct MessagePayload {
                messages: Vec<Box<RawValue>>,
            }
            for groups in [1, 2] {
                let result = run(
                    &mock,
                    &format!("dag-{name}-{groups}"),
                    "dag_jsonl",
                    &records,
                    4,
                    groups,
                );
                for body in result.values() {
                    let payload: MessagePayload = serde_json::from_slice(body).unwrap();
                    assert_eq!(payload.messages.len(), 1);
                    assert_eq!(
                        payload.messages[0].get(),
                        message,
                        "actual compiled message slice reaches HTTP"
                    );
                }
            }
        }
        assert_ne!(
            identities[0], identities[1],
            "escape spelling changes content identity"
        );
    }

    fn pool_texts(bodies: &BTreeMap<u64, Vec<u8>>) -> Vec<Vec<String>> {
        messages(bodies)
            .values()
            .map(|messages| {
                messages[0]["content"]
                    .as_array()
                    .expect("two named content groups")
                    .iter()
                    .map(|part| part["text"].as_str().unwrap().to_owned())
                    .collect()
            })
            .collect()
    }

    pub(super) fn pools() {
        let mock = mock();
        let z =
            r#""z_pool":[{"text":"z0"},{"text":"z1"},{"text":"z2"},{"text":"z3"},{"text":"z4"}]"#;
        let a =
            r#""a_pool":[{"text":"a0"},{"text":"a1"},{"text":"a2"},{"text":"a3"},{"text":"a4"}]"#;
        let records = format!("{{ {z},\n {a} }}");
        let reversed = format!("{{ {a},\n {z} }}");
        let fixture: Value = serde_json::from_str(include_str!(
            "../../../../contracts/dataset/v1/pool_review_goldens.json"
        ))
        .unwrap();
        let case = fixture["review_cases"]
            .as_array()
            .unwrap()
            .iter()
            .find(|case| case["name"] == "authored_pool_order" && case["run_seed"] == 42)
            .expect("pinned Python seed-42 oracle");
        let expected: Vec<Vec<String>> = case["turns"]
            .as_array()
            .unwrap()
            .iter()
            .map(|turn| {
                turn["texts"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .flat_map(|group| {
                        group["contents"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .map(|text| text.as_str().unwrap().to_owned())
                    })
                    .collect()
            })
            .collect();
        let local = pool_texts(&run(&mock, "pools-local", "random_pool", &records, 8, 1));
        assert_eq!(
            local, expected,
            "source order and seed assign the pinned Python draws"
        );
        assert_eq!(
            local,
            pool_texts(&run(&mock, "pools-two", "random_pool", &records, 8, 2))
        );
        let control = pool_texts(&run(
            &mock,
            "pools-reversed-local",
            "random_pool",
            &reversed,
            8,
            1,
        ));
        assert_ne!(
            local, control,
            "sorting source pools would change actual output"
        );
        assert_eq!(
            control,
            pool_texts(&run(
                &mock,
                "pools-reversed-two",
                "random_pool",
                &reversed,
                8,
                2
            ))
        );
    }
}

#[cfg(all(target_os = "linux", feature = "distributed"))]
#[test]
fn exact_projection_weka_wide_hashes_two_worker_groups() {
    let _guard = HEAVY_PROCESS_GATE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    exact_projection::weka();
}

#[cfg(all(target_os = "linux", feature = "distributed"))]
#[test]
fn exact_projection_raw_payload_bytes_two_worker_groups() {
    let _guard = HEAVY_PROCESS_GATE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    exact_projection::raw_payload();
}

#[cfg(all(target_os = "linux", feature = "distributed"))]
#[test]
fn exact_projection_dag_message_bytes_and_ids_two_worker_groups() {
    let _guard = HEAVY_PROCESS_GATE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    exact_projection::dag();
}

#[cfg(all(target_os = "linux", feature = "distributed"))]
#[test]
fn exact_projection_named_pool_source_order_two_worker_groups() {
    let _guard = HEAVY_PROCESS_GATE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    exact_projection::pools();
}

/// Wire ordering for a multi-part `console_summary`: with the
/// trusted part-bytes override forcing several parts out of an ordinary
/// summary document, every part lands on the shared sequence ahead of
/// `run_terminal`, the declared part count and per-part indices are
/// consistent, exports ride only the final part, and the concatenated
/// document decodes back to the console-document schema.
#[cfg(all(target_os = "linux", debug_assertions))]
#[test]
fn execute_emits_multi_part_console_summary_before_terminal() {
    let artifact_dir = tempfile::tempdir().expect("artifact tempdir");
    let (server, url) = spawn_single_chat_response_server();
    let mut request = minimal_valid_run_request(artifact_dir.path(), &url, 1, 1);
    request["run"]["cfg"]["export"]["console_txt"]["enabled"] = json!(true);
    request["run"]["cfg"]["export"]["genai_perf"] =
        json!({"enabled": true, "json": true, "csv": true});
    let mut child = spawn_engine_duplex_with_env(
        &["--execute-v2"],
        &[("AIPERF_TEST_CONSOLE_SUMMARY_PART_BYTES", "1024")],
    );
    write_request_frame(&mut child, &request);
    let lines = read_all_stdout_lines_until_terminal(&mut child);
    server
        .join()
        .expect("response server thread does not panic");
    let events: Vec<Value> = lines
        .iter()
        .map(|line| serde_json::from_str(line).expect("stdout line is JSON"))
        .collect();
    let terminal_index = events.len() - 1;
    assert_eq!(
        events[terminal_index]["event"], "run_terminal",
        "{events:#?}"
    );
    let terminal_sequence = events[terminal_index]["sequence"]
        .as_u64()
        .expect("run_terminal sequence");
    let parts: Vec<&Value> = events
        .iter()
        .filter(|event| event["event"] == "console_summary")
        .collect();
    assert!(
        parts.len() >= 2,
        "the part-bytes override must force a multi-part document: {events:#?}"
    );
    let declared = parts[0]["parts"].as_u64().expect("parts count") as usize;
    assert_eq!(
        declared,
        parts.len(),
        "every declared part must arrive: {events:#?}"
    );
    for (index, part) in parts.iter().enumerate() {
        assert_eq!(part["part"].as_u64().expect("part index") as usize, index);
        assert_eq!(
            part["parts"].as_u64().expect("parts count") as usize,
            declared
        );
        assert!(
            part["sequence"].as_u64().expect("part sequence") < terminal_sequence,
            "console_summary parts must precede run_terminal on the shared sequence"
        );
        if index + 1 == declared {
            assert!(
                part["exports"]
                    .as_array()
                    .is_some_and(|exports| !exports.is_empty()),
                "announced exports ride the final part: {part:#?}"
            );
        } else {
            assert_eq!(part["exports"], json!([]), "{part:#?}");
            assert!(part["duration"].is_null(), "{part:#?}");
        }
    }
    let document: String = parts
        .iter()
        .map(|part| part["document"].as_str().expect("part document"))
        .collect();
    let document: Value =
        serde_json::from_str(&document).expect("reassembled document JSON decodes");
    assert_eq!(document["schema"], "aiperf.console-document/1");
    let status = child.wait().expect("wait for engine to exit");
    assert_eq!(
        status.code(),
        Some(0),
        "terminal={}",
        events[terminal_index]
    );
}

/// A console_summary whose tail part never arrives (the child could not queue
/// it) must not fail or hang the run: the remaining parts stay on the wire in
/// order, `run_terminal` still lands, and the engine exits successfully. The
/// parent's skip-with-warning half of this contract is covered by the CLI e2e
/// in `e2e/test_exit_summary_parts.rs`.
#[cfg(all(target_os = "linux", debug_assertions))]
#[test]
fn execute_survives_a_dropped_console_summary_tail_part() {
    let artifact_dir = tempfile::tempdir().expect("artifact tempdir");
    let (server, url) = spawn_single_chat_response_server();
    let mut request = minimal_valid_run_request(artifact_dir.path(), &url, 1, 1);
    request["run"]["cfg"]["export"]["console_txt"]["enabled"] = json!(true);
    let mut child = spawn_engine_duplex_with_env(
        &["--execute-v2"],
        &[
            ("AIPERF_TEST_CONSOLE_SUMMARY_PART_BYTES", "1024"),
            ("AIPERF_TEST_CONSOLE_SUMMARY_DROP_TAIL", "1"),
        ],
    );
    write_request_frame(&mut child, &request);
    let lines = read_all_stdout_lines_until_terminal(&mut child);
    server
        .join()
        .expect("response server thread does not panic");
    let events: Vec<Value> = lines
        .iter()
        .map(|line| serde_json::from_str(line).expect("stdout line is JSON"))
        .collect();
    let terminal = events.last().expect("terminal line is last");
    assert_eq!(terminal["event"], "run_terminal", "{events:#?}");
    let parts: Vec<&Value> = events
        .iter()
        .filter(|event| event["event"] == "console_summary")
        .collect();
    assert!(
        !parts.is_empty(),
        "the head parts must still be published: {events:#?}"
    );
    let declared = parts[0]["parts"].as_u64().expect("parts count");
    assert!(
        declared >= 2,
        "the part-bytes override must force a multi-part document: {events:#?}"
    );
    assert_eq!(
        parts.len() as u64,
        declared - 1,
        "exactly the tail part is missing: {events:#?}"
    );
    for (index, part) in parts.iter().enumerate() {
        assert_eq!(part["part"].as_u64().expect("part index") as usize, index);
    }
    let status = child.wait().expect("wait for engine to exit");
    assert_eq!(status.code(), Some(0), "terminal={terminal}");
}
