// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Endpoint, tokenizer, transport, and artifact flags must affect the resolved native run.

use std::collections::BTreeMap;
use std::fs;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::Path;
use std::process::{Command, Output};

use aiperf_core::planner_protocol::{
    Dimension, Objective, ObjectiveDirection, ObservationSchema, ObservationStat,
};
use aiperf_workloads::resolve::planner::{JournalEvent, PlannerJournal};
use serde_json::{Value, json};

fn run_dry_profile(artifact_dir: &Path, extra: &[&str]) -> Output {
    dry_profile_command(artifact_dir, extra)
        .output()
        .expect("spawn native profile")
}

fn dry_profile_command(artifact_dir: &Path, extra: &[&str]) -> Command {
    let mut command = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )));
    command
        .args([
            "profile",
            "--model",
            "mock-model",
            "--tokenizer",
            "builtin",
            "--dry-run",
            "--dry-run-clock",
            "sim",
            "--request-count",
            "1",
            "--concurrency",
            "1",
            "--output-artifact-dir",
            artifact_dir.to_str().expect("UTF-8 artifact path"),
        ])
        .args(extra);
    command
}

fn dry_profile_discovery_command(artifact_dir: &Path, url: &str) -> Command {
    let mut command = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )));
    command.args([
        "profile",
        "--model",
        "auto",
        "--url",
        url,
        "--no-server-metrics",
        "--no-gpu-telemetry",
        "--wait-for-model-timeout",
        "0",
        "--request-count",
        "1",
        "--concurrency",
        "1",
        "--output-artifact-dir",
        artifact_dir.to_str().expect("UTF-8 artifact path"),
    ]);
    command
}

#[test]
fn invalid_correlation_header_booleans_fail_before_artifacts() {
    for name in [
        "AIPERF_HTTP_X_SESSION_AFFINITY_FROM_CORRELATION_ID",
        "AIPERF_HTTP_X_SMG_ROUTING_KEY_FROM_CORRELATION_ID",
        "AIPERF_HTTP_X_SESSION_ID_FROM_CORRELATION_ID",
        "AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID",
    ] {
        for value in [" true", "maybe", " 0 "] {
            let root = tempfile::tempdir().unwrap();
            let artifacts = root.path().join("must-not-exist");
            let output = dry_profile_command(&artifacts, &[])
                .env(name, value)
                .output()
                .unwrap();
            assert!(!output.status.success(), "{name}={value:?} accepted");
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(
                stderr.contains(name) && stderr.contains("rejected"),
                "{stderr}"
            );
            assert!(!stderr.contains(value), "invalid value leaked: {stderr}");
            assert!(!artifacts.exists(), "invalid settings created artifacts");
        }
    }
}

#[test]
fn invalid_http_socket_pool_and_timeout_values_fail_before_artifacts() {
    for (name, value) in [
        ("AIPERF_HTTP_SO_RCVBUF", "1023"),
        ("AIPERF_HTTP_SO_SNDBUF", "2147483648"),
        ("AIPERF_HTTP_TCP_KEEPCNT", "0"),
        ("AIPERF_HTTP_TCP_KEEPIDLE", "0"),
        ("AIPERF_HTTP_TCP_KEEPINTVL", "0"),
        ("AIPERF_HTTP_TCP_USER_TIMEOUT", "0"),
        ("AIPERF_HTTP_CONNECTION_LIMIT", "0"),
        ("AIPERF_HTTP_KEEPALIVE_TIMEOUT", "-1"),
        ("AIPERF_HTTP_TTL_DNS_CACHE", "1000001"),
        ("AIPERF_HTTP_USE_DNS_CACHE", "maybe"),
        ("AIPERF_HTTP_FORCE_CLOSE", "maybe"),
        ("AIPERF_HTTP_ENABLE_CLEANUP_CLOSED", "maybe"),
        ("AIPERF_HTTP_REQUEST_CANCELLATION_SEND_TIMEOUT", "9.5"),
        ("AIPERF_HTTP_METRICS_SCRAPE_READ_TIMEOUT", "0.5"),
    ] {
        let root = tempfile::tempdir().unwrap();
        let artifacts = root.path().join("must-not-exist");
        let output = dry_profile_command(&artifacts, &[])
            .env(name, value)
            .output()
            .unwrap();
        assert!(!output.status.success(), "{name}={value:?} accepted");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains(name) && stderr.contains("rejected"),
            "{stderr}"
        );
        assert!(!artifacts.exists(), "invalid settings created artifacts");
    }
}

#[test]
fn non_http_transports_still_reject_invalid_http_settings_before_artifacts() {
    for (transport, url) in [
        ("grpc", "grpc://example.test"),
        ("websocket", "ws://example.test"),
    ] {
        for (name, value) in [
            ("AIPERF_HTTP_SO_RCVBUF", "1023"),
            ("AIPERF_HTTP_METRICS_SCRAPE_READ_TIMEOUT", "0.5"),
        ] {
            let root = tempfile::tempdir().unwrap();
            let artifacts = root.path().join("must-not-exist");
            let output = dry_profile_discovery_command(&artifacts, url)
                .env(name, value)
                .output()
                .unwrap();
            assert!(!output.status.success(), "{transport} accepted {name}");
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(
                stderr.contains(name) && stderr.contains("rejected"),
                "{transport} produced {stderr}"
            );
            assert!(!artifacts.exists(), "invalid settings created artifacts");
        }
    }

    // Valid settings do not stop at the HTTP preamble; any later failure is
    // transport-specific rather than the rejected SO_RCVBUF value.
    let root = tempfile::tempdir().unwrap();
    let output =
        dry_profile_discovery_command(&root.path().join("valid-grpc"), "grpc://127.0.0.1:9")
            .env("AIPERF_HTTP_SO_RCVBUF", "2048")
            .output()
            .unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!stderr.contains("AIPERF_HTTP_SO_RCVBUF"), "{stderr}");
    assert!(
        stderr.contains("grpc"),
        "valid control did not reach the gRPC transport: {stderr}"
    );
}

#[test]
fn invalid_http_values_fail_before_model_discovery_contacts_the_endpoint() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind discovery listener");
    let address = listener.local_addr().expect("discovery listener address");
    listener.set_nonblocking(true).unwrap();
    let url = format!("http://{address}/v1");
    let root = tempfile::tempdir().unwrap();
    let artifacts = root.path().join("must-not-exist");
    let output = dry_profile_discovery_command(&artifacts, &url)
        .env("AIPERF_HTTP_SO_RCVBUF", "1023")
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("AIPERF_HTTP_SO_RCVBUF"), "{stderr}");
    assert!(!artifacts.exists(), "invalid settings created artifacts");
    assert!(
        matches!(listener.accept(), Err(error) if error.kind() == std::io::ErrorKind::WouldBlock),
        "invalid environment reached model discovery"
    );

    // Positive control: without the invalid value, the same discovery command
    // reaches the listener. Dropping the accepted stream avoids a live server.
    let valid_artifacts = root.path().join("valid-discovery");
    let child = dry_profile_discovery_command(&valid_artifacts, &url)
        .spawn()
        .unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    let stream = loop {
        match listener.accept() {
            Ok((stream, _)) => break stream,
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                assert!(std::time::Instant::now() < deadline, "no discovery contact");
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            Err(error) => panic!("discovery listener failed: {error}"),
        }
    };
    drop(stream);
    let _ = child.wait_with_output().unwrap();
}

#[test]
fn distributed_roles_reject_invalid_http_settings_before_execution() {
    for role in ["controller", "worker-group"] {
        let output = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .arg(role)
        .env("AIPERF_HTTP_SO_RCVBUF", "1023")
        .output()
        .unwrap();
        assert!(
            !output.status.success(),
            "{role} accepted invalid SO_RCVBUF"
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("AIPERF_HTTP_SO_RCVBUF") && stderr.contains("rejected"),
            "{role} produced {stderr}"
        );
    }
}

fn resolved_input(artifact_dir: &Path) -> Value {
    fs::read_dir(artifact_dir)
        .expect("read artifact directory")
        .filter_map(Result::ok)
        .filter(|entry| {
            entry
                .path()
                .extension()
                .is_some_and(|value| value == "json")
        })
        .filter_map(|entry| fs::read(entry.path()).ok())
        .filter_map(|bytes| serde_json::from_slice::<Value>(&bytes).ok())
        .find_map(|document| document.get("input_config").cloned())
        .expect("find resolved input_config summary")
}

fn resolved_run_info(artifact_dir: &Path) -> Value {
    fs::read_dir(artifact_dir)
        .expect("read artifact directory")
        .filter_map(Result::ok)
        .filter(|entry| {
            entry
                .path()
                .extension()
                .is_some_and(|value| value == "json")
        })
        .filter_map(|entry| fs::read(entry.path()).ok())
        .filter_map(|bytes| serde_json::from_slice::<Value>(&bytes).ok())
        .find_map(|document| document.get("run_info").cloned())
        .expect("find resolved run_info summary")
}

// Bounded capture of the exact HTTP/1 request, including the multipart submit body.
fn capture_video_request(listener: &TcpListener) -> (std::net::TcpStream, String) {
    use std::time::{Duration, Instant};
    listener.set_nonblocking(true).unwrap();
    let deadline = Instant::now() + Duration::from_secs(30);
    let mut stream = loop {
        match listener.accept() {
            Ok((stream, _)) => break stream,
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                assert!(Instant::now() < deadline, "video capture timed out");
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(error) => panic!("video capture accept: {error}"),
        }
    };
    stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .unwrap();
    let mut bytes = Vec::new();
    let end = loop {
        let mut chunk = [0; 4096];
        let size = stream.read(&mut chunk).unwrap();
        assert!(
            size > 0 && bytes.len() < 1024 * 1024,
            "bounded HTTP request"
        );
        bytes.extend_from_slice(&chunk[..size]);
        if let Some(end) = bytes.windows(4).position(|w| w == b"\r\n\r\n") {
            break end + 4;
        }
    };
    let headers = String::from_utf8(bytes[..end].to_vec()).unwrap();
    let length = headers
        .lines()
        .find_map(|line| {
            let (name, value) = line.split_once(':')?;
            name.eq_ignore_ascii_case("content-length")
                .then(|| value.trim().parse::<usize>().unwrap())
        })
        .unwrap_or(0);
    assert!(length < 1024 * 1024);
    while bytes.len() < end + length {
        let mut chunk = [0; 4096];
        let size = stream.read(&mut chunk).unwrap();
        assert!(size > 0);
        bytes.extend_from_slice(&chunk[..size]);
    }
    (stream, headers)
}

fn video_reply(stream: &mut std::net::TcpStream, content_type: &str, body: &[u8]) {
    write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len()).unwrap();
    stream.write_all(body).unwrap();
}

#[test]
fn video_foreign_download_does_not_export_endpoint_credentials() {
    let source = TcpListener::bind("127.0.0.1:0").unwrap();
    let destination = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", source.local_addr().unwrap());
    let foreign = format!("http://{}/content", destination.local_addr().unwrap());
    let server_a = std::thread::spawn(move || {
        let (mut submit, headers) = capture_video_request(&source);
        assert!(headers.starts_with("POST /v1/videos "), "{headers}");
        assert!(
            headers
                .to_ascii_lowercase()
                .contains("authorization: bearer test-video-key")
        );
        video_reply(&mut submit, "application/json", br#"{"id":"j1"}"#);
        drop(submit);
        let (mut poll, headers) = capture_video_request(&source);
        assert!(headers.starts_with("GET /v1/videos/j1 "), "{headers}");
        video_reply(
            &mut poll,
            "application/json",
            serde_json::to_string(&json!({"id":"j1", "status":"completed", "url":foreign}))
                .unwrap()
                .as_bytes(),
        );
    });
    let server_b = std::thread::spawn(move || {
        let (mut download, headers) = capture_video_request(&destination);
        // Video content downloads require a binary-classified response; a
        // text/JSON content type is rejected with VideoDownloadError before the
        // credential assertions can run.
        video_reply(&mut download, "video/mp4", b"video-bytes");
        headers
    });
    let artifacts = tempfile::tempdir().unwrap();
    let fixture = tempfile::tempdir().unwrap();
    let input = fixture.path().join("video-prompt.jsonl");
    // Credential isolation does not depend on synthetic-corpus preparation.
    // Keep the request literal so a loaded debug runner reaches the bounded
    // capture servers before their accept deadlines.
    fs::write(&input, "{\"text\":\"make a video\"}\n").unwrap();
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "profile",
        "--model",
        "mock-model",
        "--tokenizer",
        "builtin",
        "--url",
        &url,
        "--endpoint-type",
        "video_generation",
        "--download-video-content",
        "--no-server-metrics",
        "--no-gpu-telemetry",
        "--wait-for-model-timeout",
        "0",
        "--api-key",
        "test-video-key",
        "-H",
        "X-Acme-Token:test-video-token",
        "-H",
        "authorization:Bearer test-video-key",
        "--request-count",
        "1",
        "--concurrency",
        "1",
        "--workers-max",
        "1",
        "--input-file",
        input.to_str().unwrap(),
        "--custom-dataset-type",
        "single_turn",
        "--output-artifact-dir",
        artifacts.path().to_str().unwrap(),
        "--ui",
        "none",
    ])
    .env(
        "AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID",
        "true",
    )
    .env("AIPERF_HTTP_X_SESSION_ID_FROM_CORRELATION_ID", "true")
    .env("AIPERF_HTTP_X_SMG_ROUTING_KEY_FROM_CORRELATION_ID", "true")
    .output()
    .unwrap();
    assert!(
        output.status.success(),
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    server_a.join().unwrap();
    let headers = server_b.join().unwrap();
    assert!(headers.starts_with("GET /content "), "{headers}");
    let names: Vec<_> = headers
        .lines()
        .skip(1)
        .filter_map(|line| {
            line.split_once(':')
                .map(|(name, _)| name.to_ascii_lowercase())
        })
        .collect();
    assert!(names.iter().any(|name| name == "user-agent"), "{headers}");
    assert!(
        names.iter().all(|name| matches!(
            name.as_str(),
            "user-agent" | "host" | "accept" | "content-type" | "content-length"
        )),
        "foreign download leaked inherited headers: {headers}"
    );
}

fn spawn_chat_server() -> (std::thread::JoinHandle<()>, String) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind chat server");
    let address = listener.local_addr().expect("chat server address");
    let server = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept chat request");
        let mut request = [0_u8; 16 * 1024];
        let _ = stream.read(&mut request).expect("read chat request");
        let body = br#"{"object":"chat.completion","choices":[{"message":{"content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1}}"#;
        write!(
            stream,
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        )
        .expect("write chat headers");
        stream.write_all(body).expect("write chat body");
    });
    (server, format!("http://{address}"))
}

struct ChatConnectionServer {
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    task: std::thread::JoinHandle<Vec<usize>>,
}

impl ChatConnectionServer {
    fn finish(self) -> Vec<usize> {
        self.stop.store(true, std::sync::atomic::Ordering::Relaxed);
        self.task.join().expect("chat connection server")
    }
}

fn spawn_chat_server_with_connections() -> (ChatConnectionServer, String) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind chat server");
    listener.set_nonblocking(true).unwrap();
    let address = listener.local_addr().expect("chat server address");
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let stopped = stop.clone();
    let task = std::thread::spawn(move || {
        let mut accepted = Vec::new();
        loop {
            if stopped.load(std::sync::atomic::Ordering::Relaxed) {
                break;
            }
            match listener.accept() {
                Ok((mut stream, _)) => {
                    stream.set_nonblocking(true).unwrap();
                    let mut requests = 0;
                    let mut buffered = Vec::new();
                    'connection: loop {
                        if stopped.load(std::sync::atomic::Ordering::Relaxed) {
                            break;
                        }
                        let mut chunk = [0_u8; 16 * 1024];
                        match stream.read(&mut chunk) {
                            Ok(0) => break,
                            Ok(size) => {
                                buffered.extend_from_slice(&chunk[..size]);
                                while let Some(header_end) = buffered
                                    .windows(4)
                                    .position(|window| window == b"\r\n\r\n")
                                    .map(|position| position + 4)
                                {
                                    let headers = String::from_utf8_lossy(&buffered[..header_end]);
                                    let content_length = headers
                                        .lines()
                                        .find_map(|line| {
                                            let (name, value) = line.split_once(':')?;
                                            name.eq_ignore_ascii_case("content-length").then(|| {
                                                value
                                                    .trim()
                                                    .parse::<usize>()
                                                    .expect("numeric chat Content-Length")
                                            })
                                        })
                                        .unwrap_or(0);
                                    let frame_end = header_end + content_length;
                                    if buffered.len() < frame_end {
                                        break;
                                    }
                                    buffered.drain(..frame_end);
                                    requests += 1;
                                    let body = br#"{"object":"chat.completion","choices":[{"message":{"content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1}}"#;
                                    if write!(
                                        stream,
                                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n",
                                        body.len()
                                    )
                                    .is_err()
                                    {
                                        break 'connection;
                                    }
                                    if stream.write_all(body).is_err() {
                                        break 'connection;
                                    }
                                }
                            }
                            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                                std::thread::sleep(std::time::Duration::from_millis(10));
                            }
                            Err(_) => break,
                        }
                    }
                    accepted.push(requests);
                }
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
                Err(error) => panic!("accept chat connection: {error}"),
            }
        }
        accepted
    });
    (
        ChatConnectionServer { stop, task },
        format!("http://{address}"),
    )
}

fn run_connection_reuse_profile(
    url: &str,
    artifact_dir: &Path,
    force_close: Option<&str>,
) -> Output {
    let mut command = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )));
    command.args([
        "profile",
        "--model",
        "mock-model",
        "--tokenizer",
        "builtin",
        "--url",
        url,
        "--no-server-metrics",
        "--no-gpu-telemetry",
        "--wait-for-model-timeout",
        "0",
        "--request-count",
        "2",
        "--concurrency",
        "1",
        "--workers-max",
        "1",
        "--output-artifact-dir",
        artifact_dir.to_str().unwrap(),
        "--ui",
        "none",
    ]);
    command.env("AIPERF_HTTP_KEEPALIVE_TIMEOUT", "300");
    if let Some(force_close) = force_close {
        command.env("AIPERF_HTTP_FORCE_CLOSE", force_close);
    } else {
        command.env_remove("AIPERF_HTTP_FORCE_CLOSE");
    }
    command.output().unwrap()
}

#[test]
fn force_close_drives_a_fresh_connection_for_every_profile_request() {
    let (server, url) = spawn_chat_server_with_connections();
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_connection_reuse_profile(&url, artifacts.path(), Some("true"));
    let connections = server.finish();
    assert!(
        output.status.success(),
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(connections, [1, 1]);
}

#[test]
fn no_force_close_reuses_one_profile_connection() {
    let (server, url) = spawn_chat_server_with_connections();
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_connection_reuse_profile(&url, artifacts.path(), None);
    let connections = server.finish();
    assert!(
        output.status.success(),
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(connections, [2]);
}

/// Writes a `#!/bin/sh` fixture and marks it executable. The written script is
/// unix-shell-specific, so this helper (and its callers) are unix-only rather
/// than substituting a Windows-native equivalent.
#[cfg(unix)]
fn write_executable(path: &Path, source: &str) {
    use std::os::unix::fs::PermissionsExt;

    fs::write(path, source).expect("write executable fixture");
    fs::set_permissions(path, fs::Permissions::from_mode(0o755)).expect("make fixture executable");
}

fn seed_completed_adaptive_search(artifact_dir: &Path, seed: u64, exit_code: i32) {
    let journal_dir = artifact_dir.join("adaptive_search");
    fs::create_dir_all(&journal_dir).expect("create adaptive journal directory");
    let mut journal = PlannerJournal::create(&journal_dir.join("planner.journal"))
        .expect("create completed adaptive journal");
    // The journaled contract must equal what `adaptive_helper_config`
    // (src/profile.rs) computes for the authored sweep — planner "optuna"
    // with every knob at its default — because the resume check
    // (`validate_adaptive_resume_contract`) compares the two planner-config
    // maps field-by-field and fails closed on any difference. When that
    // helper grows a new optuna knob, add its default here as well.
    let planner_config = BTreeMap::from([
        ("sampler".to_owned(), Value::String("botorch".to_owned())),
        ("n_initial_points".to_owned(), Value::from(5)),
        ("implicit_sampler".to_owned(), Value::Bool(true)),
        ("terminator".to_owned(), Value::String("none".to_owned())),
        ("plateau_window".to_owned(), Value::from(8)),
        ("plateau_threshold".to_owned(), Value::from(0.01)),
        ("improvement_patience".to_owned(), Value::from(10)),
        (
            "objective_pooling".to_owned(),
            Value::String("mean".to_owned()),
        ),
        (
            "constraint_mode".to_owned(),
            Value::String("penalty".to_owned()),
        ),
    ]);
    journal
        .append(JournalEvent::SessionContractPersisted {
            resume_fingerprint: "resume/v1:sha256:unrelated-workload".to_owned(),
            planner: "optuna".to_owned(),
            planner_config: planner_config.clone(),
            seed,
            dimensions: vec![Dimension::Int {
                path: "phases.profiling.concurrency".to_owned(),
                lo: 1,
                hi: 2,
                log: false,
            }],
            observation_schema: ObservationSchema {
                objectives: vec![Objective {
                    name: "request_throughput:avg".to_owned(),
                    metric: "request_throughput".to_owned(),
                    stat: ObservationStat::Avg,
                    direction: ObjectiveDirection::Maximize,
                    threshold: None,
                }],
                constraints: Vec::new(),
            },
        })
        .expect("journal adaptive session contract");
    journal
        .append(JournalEvent::SessionInitialized {
            planner: "optuna".to_owned(),
            planner_config,
            helper_identity: "test-helper".to_owned(),
            helper_dependencies: Default::default(),
        })
        .expect("journal adaptive session identity");
    journal
        .append(JournalEvent::SearchCompleted {
            reason: "budget_exhausted".to_owned(),
            exit_code,
        })
        .expect("journal completed adaptive search");
}

#[test]
fn endpoint_and_tokenizer_flags_project_to_the_resolved_run() {
    let artifacts = tempfile::tempdir().expect("artifact directory");
    let output = run_dry_profile(
        artifacts.path(),
        &[
            "--endpoint-type",
            "chat",
            "--url-strategy",
            "round_robin",
            "--streaming",
            "--allow-empty-content",
            "--use-legacy-max-tokens",
            "--use-server-token-count",
            "--per-chunk-usage",
            "--connection-reuse-strategy",
            "never",
            "--request-content-type",
            "application/json",
            "--session-header",
            "X-Session-ID",
            "--tokenizer-revision",
            "refs/tags/v1",
            "--tokenizer-trust-remote-code",
            "--apply-chat-template",
        ],
    );
    assert!(
        output.status.success(),
        "profile failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );

    let input = resolved_input(artifacts.path());
    assert_eq!(input["endpoint"]["url_strategy"], "round_robin");
    assert_eq!(input["endpoint"]["streaming"], true);
    assert_eq!(input["endpoint"]["allow_empty_content"], true);
    assert_eq!(input["endpoint"]["use_legacy_max_tokens"], true);
    assert_eq!(input["endpoint"]["use_server_token_count"], true);
    assert_eq!(input["endpoint"]["per_chunk_usage"], true);
    assert_eq!(input["endpoint"]["connection_reuse"], "never");
    assert_eq!(
        input["endpoint"]["request_content_type"],
        "application_json"
    );
    assert_eq!(input["endpoint"]["session_header"], "X-Session-ID");
    assert_eq!(input["tokenizer"]["revision"], "refs/tags/v1");
    assert_eq!(input["tokenizer"]["trust_remote_code"], true);
    assert_eq!(input["tokenizer"]["apply_chat_template"], true);
}

#[test]
fn inactive_allow_empty_content_warns_on_stderr() {
    for (extra, streaming, endpoint_type, warns) in [
        (&["--allow-empty-content"][..], false, "chat", true),
        (
            &[
                "--streaming",
                "--allow-empty-content",
                "--endpoint-type",
                "completions",
            ][..],
            true,
            "completions",
            true,
        ),
        (
            &["--streaming", "--allow-empty-content"][..],
            true,
            "chat",
            false,
        ),
        (
            &[
                "--streaming",
                "--allow-empty-content",
                "--endpoint-type",
                "Chat",
            ][..],
            true,
            "Chat",
            false,
        ),
        (
            &[
                "--streaming",
                "--allow-empty-content",
                "--endpoint-type",
                "chat_completions",
            ][..],
            true,
            "chat_completions",
            false,
        ),
    ] {
        let artifacts = tempfile::tempdir().expect("artifact directory");
        let output = run_dry_profile(artifacts.path(), extra);
        assert!(
            output.status.success(),
            "profile failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        let warning = format!(
            "--allow-empty-content has no effect unless --streaming is set with endpoint type \
             'chat' (got streaming={}, type '{endpoint_type}'). Drop \
             --allow-empty-content to silence this warning.",
            if streaming { "True" } else { "False" },
        );
        assert_eq!(
            stderr.matches(warning.as_str()).count(),
            usize::from(warns),
            "unexpected inactive-option warning count:\n{stderr}"
        );
        if !warns {
            assert!(
                !stderr.contains("--allow-empty-content has no effect"),
                "active chat streaming must not warn:\n{stderr}"
            );
        }
    }
}

#[test]
fn allow_empty_content_warns_once_for_the_first_inactive_sweep_coordinate() {
    let artifacts = tempfile::tempdir().expect("artifact directory");
    let config_dir = tempfile::tempdir().expect("config directory");
    let config = config_dir.path().join("active-then-inactive.yaml");
    fs::write(
        &config,
        concat!(
            "schemaVersion: \"2.0\"\n",
            "benchmark:\n",
            "  model: mock-model\n",
            "  endpoint: {type: chat, url: \"http://127.0.0.1:8000\", allow_empty_content: true}\n",
            "  dataset: {prompts: {isl: 8, osl: 4}}\n",
            "  phases: {type: concurrency, requests: 1, concurrency: 1}\n",
            "multi_run: {num_runs: 2}\n",
            "sweep:\n",
            "  type: grid\n",
            "  parameters:\n",
            "    endpoint.streaming: [true, false]\n",
        ),
    )
    .expect("write active-first sweep");
    let output = dry_profile_command(
        artifacts.path(),
        &["--config", config.to_str().expect("UTF-8 config path")],
    )
    .output()
    .expect("spawn active-first sweep");
    assert!(
        output.status.success(),
        "active-first sweep failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    let warning = "--allow-empty-content has no effect unless --streaming is set with endpoint \
                   type 'chat' (got streaming=False, type 'chat'). Drop --allow-empty-content \
                   to silence this warning.";
    assert_eq!(
        stderr.matches(warning).count(),
        1,
        "the first inactive coordinate must warn exactly once:\n{stderr}"
    );
}

#[test]
fn explicit_http_transport_projects_to_the_native_transport_owner() {
    // The base selects `--transport` through a registry-built enum whose
    // lookup lowercases the value before matching, so every case spelling of
    // `http` must resolve to the same native transport.
    for spelling in ["http", "HTTP", "Http"] {
        let artifacts = tempfile::tempdir().expect("artifact directory");
        let (server, url) = spawn_chat_server();
        let output = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .args([
            "profile",
            "--model",
            "mock-model",
            "--tokenizer",
            "builtin",
            "--transport",
            spelling,
            "--url",
            &url,
            "--request-count",
            "1",
            "--num-conversations",
            "1",
            "--no-server-metrics",
            "--output-artifact-dir",
            artifacts.path().to_str().expect("UTF-8 artifact path"),
        ])
        .output()
        .expect("spawn native profile");

        // Assert before joining: a rejected spelling exits without ever
        // connecting, and the accept loop has no timeout, so joining first
        // would hang instead of failing with this message.
        assert!(
            output.status.success(),
            "--transport {spelling} failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
        server.join().expect("join chat server");
        assert_eq!(
            resolved_input(artifacts.path())["transport"],
            json!({"type": "http"}),
            "--transport {spelling} must pack as the native HTTP transport",
        );
    }
}

#[test]
fn config_v2_camel_case_fields_lower_to_the_same_typed_owners() {
    let artifacts = tempfile::tempdir().expect("artifact directory");
    let config_dir = tempfile::tempdir().expect("config directory");
    let config = config_dir.path().join("task-two.yaml");
    fs::write(
        &config,
        concat!(
            "schemaVersion: \"2.0\"\n",
            "benchmark:\n",
            "  model: mock-model\n",
            "  endpoint:\n",
            "    url: http://localhost:8000\n",
            "    type: chat\n",
            "    urlStrategy: round_robin\n",
            "    streaming: true\n",
            "    allowEmptyContent: true\n",
            "    useLegacyMaxTokens: true\n",
            "    useServerTokenCount: true\n",
            "    perChunkUsage: true\n",
            "    connectionReuse: sticky-user-sessions\n",
            "    requestContentType: application/json\n",
            "    sessionHeader: X-Session-ID\n",
            "  tokenizer:\n",
            "    name: builtin\n",
            "    revision: refs/tags/v2\n",
            "    trustRemoteCode: true\n",
            "    applyChatTemplate: true\n",
            "  dataset: {prompts: {isl: 8, osl: 4}}\n",
            "  phases: {type: concurrency, concurrency: 1, requests: 1}\n",
            "  artifacts:\n",
            "    exportOutputsJson: false\n",
            "    autoPlot: false\n",
            "    plotRequired: true\n",
        ),
    )
    .expect("write Config-v2 source");
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "profile",
        "--config",
        config.to_str().expect("UTF-8 config path"),
        "--dry-run",
        "--dry-run-clock",
        "sim",
        "--output-artifact-dir",
        artifacts.path().to_str().expect("UTF-8 artifact path"),
    ])
    .output()
    .expect("spawn native profile");
    assert!(
        output.status.success(),
        "profile failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );

    let input = resolved_input(artifacts.path());
    assert_eq!(input["endpoint"]["url_strategy"], "round_robin");
    assert_eq!(input["endpoint"]["allow_empty_content"], true);
    assert_eq!(input["endpoint"]["use_legacy_max_tokens"], true);
    assert_eq!(input["endpoint"]["use_server_token_count"], true);
    assert_eq!(input["endpoint"]["per_chunk_usage"], true);
    assert_eq!(
        input["endpoint"]["connection_reuse"],
        "sticky-user-sessions"
    );
    assert_eq!(
        input["endpoint"]["request_content_type"],
        "application_json"
    );
    assert_eq!(input["endpoint"]["session_header"], "X-Session-ID");
    assert_eq!(input["tokenizer"]["revision"], "refs/tags/v2");
    assert_eq!(input["tokenizer"]["trust_remote_code"], true);
    assert_eq!(input["tokenizer"]["apply_chat_template"], true);
    assert_eq!(input["artifacts"]["auto_plot"], false);
    assert_eq!(input["artifacts"]["plot_required"], true);
    assert!(input["artifacts"].get("outputs_path").is_none());
}

#[test]
fn artifact_aliases_control_real_paths_and_mlflow_policy() {
    let artifacts = tempfile::tempdir().expect("artifact directory");
    let mlruns = tempfile::tempdir().expect("MLflow directory");
    let tracking_uri = format!("file://{}", mlruns.path().display());
    let output = run_dry_profile(
        artifacts.path(),
        &[
            "--profile-export-file",
            "task-two_server_metrics.parquet",
            "--profile-export-level",
            "raw",
            "--no-export-outputs-json",
            "--mlflow-tracking-uri",
            &tracking_uri,
            "--mlflow-parent-run-id",
            "parent-123",
            "--mlflow-artifact-glob",
            "*.json",
            "--mlflow-artifact-glob",
            "*.csv",
        ],
    );
    assert!(
        output.status.success(),
        "profile failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );

    let input = resolved_input(artifacts.path());
    assert_eq!(input["artifacts"]["records_path"], "task-two.jsonl");
    assert_eq!(input["artifacts"]["raw_path"], "task-two_raw.jsonl");
    assert!(input["artifacts"].get("outputs_path").is_none());
    assert_eq!(input["export"]["mlflow"]["parent_run_id"], "parent-123");
    assert_eq!(
        input["export"]["mlflow"]["artifact_globs"],
        json!(["*.json", "*.csv"])
    );
    assert!(artifacts.path().join("task-two.json").is_file());
    assert!(artifacts.path().join("task-two.csv").is_file());
    assert!(artifacts.path().join("task-two.jsonl").is_file());
    assert!(artifacts.path().join("task-two_raw.jsonl").is_file());
    assert!(!artifacts.path().join("task-two_outputs.json").exists());
}

#[test]
fn raw_export_implies_outputs_unless_explicitly_disabled() {
    let artifacts = tempfile::tempdir().expect("artifact directory");
    let output = run_dry_profile(artifacts.path(), &["--profile-export-level", "raw"]);
    assert!(output.status.success());
    let input = resolved_input(artifacts.path());
    assert!(input["artifacts"].get("outputs_path").is_none());
    assert!(input["artifacts"].get("export_outputs_json").is_none());
    assert!(artifacts.path().join("outputs.json").is_file());
}

fn run_dry_profile_with_config(config: &Path, artifact_dir: &Path, extra: &[&str]) -> Output {
    Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "profile",
        "--config",
        config.to_str().expect("UTF-8 config path"),
        "--dry-run",
        "--dry-run-clock",
        "sim",
        "--output-artifact-dir",
        artifact_dir.to_str().expect("UTF-8 artifact path"),
    ])
    .args(extra)
    .output()
    .expect("spawn native profile")
}

/// CLI-over-YAML object merging at the wire, through the real binary:
/// a nested CLI object recurses into the YAML subtree and an empty CLI
/// object replaces the YAML value (the oracle's flag resolver).
#[test]
fn extra_inputs_nested_merge_and_empty_clear_project_to_the_resolved_run() {
    let artifacts = tempfile::tempdir().expect("artifact directory");
    let config_dir = tempfile::tempdir().expect("config directory");
    let config = config_dir.path().join("nested.yaml");
    fs::write(
        &config,
        concat!(
            "schemaVersion: \"2.0\"\n",
            "benchmark:\n",
            "  model: mock-model\n",
            "  endpoint:\n",
            "    url: http://localhost:8000\n",
            "    type: chat\n",
            "    extra:\n",
            "      nested: {x: 1}\n",
            "      deep: {l2: {keep: true}}\n",
            "      doomed: true\n",
            "  tokenizer:\n",
            "    name: builtin\n",
            "  dataset: {prompts: {isl: 8, osl: 4}}\n",
            "  phases: {type: concurrency, concurrency: 1, requests: 1}\n",
        ),
    )
    .expect("write Config-v2 source");
    let output = run_dry_profile_with_config(
        &config,
        artifacts.path(),
        &[
            "--extra-inputs",
            r#"{"nested":{"y":2},"deep":{"l2":{"add":3}},"doomed":{}}"#,
        ],
    );
    assert!(
        output.status.success(),
        "profile failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    let extra = &resolved_input(artifacts.path())["endpoint"]["extra"];
    assert_eq!(
        extra["nested"],
        serde_json::json!({"x": 1, "y": 2}),
        "nested CLI object recurses into the YAML subtree"
    );
    // The wire-level depth-2 guard: the one-level case alone lets a
    // one-level extend slip through.
    assert_eq!(
        extra["deep"],
        serde_json::json!({"l2": {"keep": true, "add": 3}}),
        "recursion keeps going below one level"
    );
    assert_eq!(
        extra["doomed"],
        serde_json::json!({}),
        "an empty CLI object replaces the YAML scalar"
    );
}

fn write_outputs_false_config(config_dir: &Path) -> std::path::PathBuf {
    let config = config_dir.join("outputs-false.yaml");
    fs::write(
        &config,
        concat!(
            "schemaVersion: \"2.0\"\n",
            "benchmark:\n",
            "  model: mock-model\n",
            "  endpoint:\n",
            "    url: http://localhost:8000\n",
            "    type: chat\n",
            "  tokenizer:\n",
            "    name: builtin\n",
            "  dataset: {prompts: {isl: 8, osl: 4}}\n",
            "  phases: {type: concurrency, concurrency: 1, requests: 1}\n",
            "  artifacts:\n",
            "    exportOutputsJson: false\n",
        ),
    )
    .expect("write Config-v2 source");
    config
}

#[test]
fn config_authored_outputs_false_survives_cli_raw_export_level() {
    let artifacts = tempfile::tempdir().expect("artifact directory");
    let config_dir = tempfile::tempdir().expect("config directory");
    let config = write_outputs_false_config(config_dir.path());
    let output = run_dry_profile_with_config(
        &config,
        artifacts.path(),
        &["--profile-export-level", "raw"],
    );
    assert!(
        output.status.success(),
        "profile failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );

    let input = resolved_input(artifacts.path());
    assert_eq!(input["artifacts"]["raw_path"], "profile_export_raw.jsonl");
    assert!(input["artifacts"].get("outputs_path").is_none());
    assert!(artifacts.path().join("profile_export_raw.jsonl").is_file());
    assert!(!artifacts.path().join("outputs.json").exists());
}

#[test]
fn cli_export_outputs_json_overrides_config_authored_false() {
    let artifacts = tempfile::tempdir().expect("artifact directory");
    let config_dir = tempfile::tempdir().expect("config directory");
    let config = write_outputs_false_config(config_dir.path());
    let output = run_dry_profile_with_config(
        &config,
        artifacts.path(),
        &["--profile-export-level", "raw", "--export-outputs-json"],
    );
    assert!(
        output.status.success(),
        "profile failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );

    let input = resolved_input(artifacts.path());
    assert!(input["artifacts"].get("outputs_path").is_none());
    assert_eq!(input["artifacts"]["export_outputs_json"], true);
    assert!(artifacts.path().join("outputs.json").is_file());
}

fn write_root_seed_config(config_dir: &Path, name: &str, seed_line: &str) -> std::path::PathBuf {
    let config = config_dir.join(name);
    fs::write(
        &config,
        format!(
            concat!(
                "schemaVersion: \"2.0\"\n",
                "{seed_line}",
                "benchmark:\n",
                "  model: mock-model\n",
                "  endpoint:\n",
                "    url: http://localhost:8000\n",
                "    type: chat\n",
                "  tokenizer:\n",
                "    name: builtin\n",
                "  dataset: {{prompts: {{isl: 8, osl: 4}}}}\n",
                "  phases: {{type: concurrency, concurrency: 1, requests: 1}}\n",
            ),
            // Identifier capture does not reach through `concat!`, so the
            // placeholder needs its argument named explicitly.
            seed_line = seed_line
        ),
    )
    .expect("write Config-v2 source");
    config
}

#[test]
fn root_random_seed_yaml_canonical_alias_and_omission_project_to_run_info() {
    // The document-root canonical option projects through the native binary
    // to the exported run_info envelope, in both accepted spellings. An omitted
    // seed publishes the effective root selected before materialization. Each
    // run is single-shot, so a consistent-seed multi-run fallback cannot fire.
    for (name, seed_line, expected) in [
        ("seed-canonical.yaml", "randomSeed: 7\n", Some(7)),
        ("seed-alias.yaml", "random_seed: 8\n", Some(8)),
        ("seed-omitted.yaml", "", None),
    ] {
        let artifacts = tempfile::tempdir().expect("artifact directory");
        let config_dir = tempfile::tempdir().expect("config directory");
        let config = write_root_seed_config(config_dir.path(), name, seed_line);
        let output = run_dry_profile_with_config(&config, artifacts.path(), &[]);
        assert!(
            output.status.success(),
            "{name}: profile failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
        let run_info = resolved_run_info(artifacts.path());
        let effective = run_info["random_seed"]
            .as_u64()
            .expect("effective root seed");
        if let Some(authored) = expected {
            assert_eq!(effective, authored, "{name}");
        }
        assert_eq!(
            run_info["random_seed_replay_scope"], "fresh_materialization",
            "{name}"
        );
        let input = resolved_input(artifacts.path());
        if let Some(authored) = expected {
            assert_eq!(input["random_seed"], authored, "{name}");
        } else {
            assert!(input.get("random_seed").is_none(), "{name}");
        }
    }
}

#[test]
fn root_random_seed_cli_overrides_the_yaml_authored_value() {
    let artifacts = tempfile::tempdir().expect("artifact directory");
    let config_dir = tempfile::tempdir().expect("config directory");
    let config = write_root_seed_config(config_dir.path(), "seed.yaml", "randomSeed: 7\n");
    let output = run_dry_profile_with_config(&config, artifacts.path(), &["--random-seed", "9"]);
    assert!(
        output.status.success(),
        "profile failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    let run_info = resolved_run_info(artifacts.path());
    assert_eq!(run_info["random_seed"], json!(9));
}

#[test]
fn profile_export_file_outputs_suffix_strips_to_a_clean_prefix() {
    let artifacts = tempfile::tempdir().expect("artifact directory");
    let output = run_dry_profile(
        artifacts.path(),
        &[
            "--profile-export-file",
            "task-two_outputs.json",
            "--profile-export-level",
            "raw",
        ],
    );
    assert!(
        output.status.success(),
        "profile failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );

    let input = resolved_input(artifacts.path());
    assert_eq!(input["artifacts"]["records_path"], "task-two.jsonl");
    assert_eq!(input["artifacts"]["raw_path"], "task-two_raw.jsonl");
    assert!(input["artifacts"].get("outputs_path").is_none());
    assert!(artifacts.path().join("task-two_outputs.json").is_file());
}

#[cfg(unix)]
#[test]
fn auto_plot_runs_after_success_and_plot_required_is_resolved() {
    let artifacts = tempfile::tempdir().expect("artifact directory");
    let tools = tempfile::tempdir().expect("tool directory");
    let fake_python = tools.path().join("fake-python");
    let capture = tools.path().join("plot-args.txt");
    write_executable(
        &fake_python,
        "#!/bin/sh\nprintf '%s\\n' \"$@\" > \"$AIPERF_PLOT_CAPTURE\"\n",
    );

    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "profile",
        "--model",
        "mock-model",
        "--tokenizer",
        "builtin",
        "--dry-run",
        "--dry-run-clock",
        "sim",
        "--request-count",
        "1",
        "--auto-plot",
        "--plot-required",
        "--output-artifact-dir",
        artifacts.path().to_str().expect("UTF-8 artifact path"),
    ])
    .env("AIPERF_PYTHON", &fake_python)
    .env("AIPERF_PLOT_CAPTURE", &capture)
    .output()
    .expect("spawn native profile");
    assert!(
        output.status.success(),
        "profile failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    let args = fs::read_to_string(capture).expect("auto-plot invocation capture");
    assert!(args.contains("aiperf.plot"), "captured args: {args}");
    assert!(
        args.contains(artifacts.path().to_str().expect("UTF-8 artifact path")),
        "captured args: {args}"
    );
    let input = resolved_input(artifacts.path());
    assert_eq!(input["artifacts"]["auto_plot"], true);
    assert_eq!(input["artifacts"]["plot_required"], true);
}

#[cfg(unix)]
#[test]
fn no_auto_plot_overrides_config_v2_auto_plot_true() {
    let artifacts = tempfile::tempdir().expect("artifact directory");
    let config_dir = tempfile::tempdir().expect("config directory");
    let tools = tempfile::tempdir().expect("tool directory");
    let config = config_dir.path().join("auto-plot.yaml");
    let fake_python = tools.path().join("fake-python");
    let capture = tools.path().join("plot-args.txt");
    fs::write(
        &config,
        concat!(
            "schemaVersion: \"2.0\"\n",
            "benchmark:\n",
            "  model: mock-model\n",
            "  endpoint: {url: http://localhost:8000, type: chat}\n",
            "  tokenizer: {name: builtin}\n",
            "  dataset: {prompts: {isl: 8, osl: 4}}\n",
            "  phases: {type: concurrency, concurrency: 1, requests: 1}\n",
            "  artifacts: {autoPlot: true}\n",
        ),
    )
    .expect("write Config-v2 source");
    write_executable(
        &fake_python,
        "#!/bin/sh\nprintf '%s\\n' \"$@\" > \"$AIPERF_PLOT_CAPTURE\"\n",
    );

    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "profile",
        "--config",
        config.to_str().expect("UTF-8 config path"),
        "--dry-run",
        "--dry-run-clock",
        "sim",
        "--no-auto-plot",
        "--output-artifact-dir",
        artifacts.path().to_str().expect("UTF-8 artifact path"),
    ])
    .env("AIPERF_PYTHON", &fake_python)
    .env("AIPERF_PLOT_CAPTURE", &capture)
    .output()
    .expect("spawn native profile");
    assert!(
        output.status.success(),
        "profile failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    assert!(!capture.exists(), "negative override still invoked plot");
    assert_eq!(
        resolved_input(artifacts.path())["artifacts"]["auto_plot"],
        false
    );
}

#[cfg(unix)]
#[test]
fn adaptive_search_refuses_a_mismatched_completed_journal_before_auto_plot() {
    let artifacts = tempfile::tempdir().expect("artifact directory");
    let config_dir = tempfile::tempdir().expect("config directory");
    let tools = tempfile::tempdir().expect("tool directory");
    let config = config_dir.path().join("adaptive.yaml");
    let fake_python = tools.path().join("fake-python");
    let capture = tools.path().join("plot-args.txt");
    fs::write(
        &config,
        concat!(
            "schemaVersion: \"2.0\"\n",
            "benchmark:\n",
            "  model: mock-model\n",
            "  endpoint: {url: http://localhost:8000, type: chat}\n",
            "  tokenizer: {name: builtin}\n",
            "  dataset: {prompts: {isl: 8, osl: 4}}\n",
            "  phases: {type: concurrency, concurrency: 1, requests: 1}\n",
            "  artifacts: {autoPlot: true, plotRequired: true}\n",
            "sweep:\n",
            "  type: adaptive_search\n",
            "  planner: optuna\n",
            "  maxIterations: 6\n",
            "  searchSpace:\n",
            "    - {path: phases.profiling.concurrency, lo: 1, hi: 2, kind: int}\n",
            "  objectives:\n",
            "    - {metric: request_throughput, direction: maximize}\n",
        ),
    )
    .expect("write adaptive Config-v2 source");
    seed_completed_adaptive_search(artifacts.path(), 73, 0);
    write_executable(
        &fake_python,
        "#!/bin/sh\nprintf '%s\\n' \"$@\" > \"$AIPERF_PLOT_CAPTURE\"\nexit 23\n",
    );

    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "profile",
        "--config",
        config.to_str().expect("UTF-8 config path"),
        "--dry-run",
        "--dry-run-clock",
        "sim",
        "--output-artifact-dir",
        artifacts.path().to_str().expect("UTF-8 artifact path"),
    ])
    .env("AIPERF_PYTHON", &fake_python)
    .env("AIPERF_PLOT_CAPTURE", &capture)
    .output()
    .expect("spawn native adaptive profile");
    // The seeded journal's workload resume fingerprint does not match this
    // configuration, so the search refuses it before any trial or the
    // required auto-plot runs: the plot's own exit 23 must not appear and the
    // fake interpreter is never invoked.
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        !output.status.success() && output.status.code() != Some(23),
        "a mismatched completed journal was not refused before auto-plot (status {:?}):\nstdout:\n{}\nstderr:\n{stderr}",
        output.status.code(),
        String::from_utf8_lossy(&output.stdout),
    );
    assert!(
        stderr.contains("differs from the current configuration"),
        "unexpected stderr:\n{stderr}"
    );
    assert!(
        !capture.exists(),
        "auto-plot ran for a refused adaptive journal"
    );
}

#[test]
fn completed_adaptive_search_rejects_a_changed_explicit_search_seed() {
    let artifacts = tempfile::tempdir().expect("artifact directory");
    seed_completed_adaptive_search(artifacts.path(), 73, 0);

    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "profile",
        "--model",
        "mock-model",
        "--tokenizer",
        "builtin",
        "--dry-run",
        "--dry-run-clock",
        "sim",
        "--request-count",
        "1",
        "--concurrency",
        "1",
        "--search-space",
        "phases.profiling.concurrency:1,2:int",
        "--search-metric",
        "request_throughput",
        "--search-direction",
        "maximize",
        "--search-max-iterations",
        "6",
        "--search-initial-points",
        "5",
        "--search-planner",
        "optuna",
        "--search-random-seed",
        "74",
        "--output-artifact-dir",
        artifacts.path().to_str().expect("UTF-8 artifact path"),
    ])
    .output()
    .expect("spawn native adaptive profile");

    assert!(
        !output.status.success(),
        "changed explicit seed was accepted"
    );
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("session contract differs"),
        "unexpected stderr:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn plot_interpreter_selection_failure_obeys_required_policy() {
    for (required, expected_success) in [(true, false), (false, true)] {
        let artifacts = tempfile::tempdir().expect("artifact directory");
        let mut args = vec!["--auto-plot"];
        if required {
            args.push("--plot-required");
        }
        let output = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .args([
            "profile",
            "--model",
            "mock-model",
            "--tokenizer",
            "builtin",
            "--dry-run",
            "--dry-run-clock",
            "sim",
            "--request-count",
            "1",
            "--output-artifact-dir",
            artifacts.path().to_str().expect("UTF-8 artifact path"),
        ])
        .args(args)
        .env("AIPERF_PYTHON", "")
        .output()
        .expect("spawn native profile");
        assert_eq!(
            output.status.success(),
            expected_success,
            "required={required}: stderr:\n{}",
            String::from_utf8_lossy(&output.stderr),
        );
        assert!(
            String::from_utf8_lossy(&output.stdout).contains("AIPERF_PYTHON must not be empty"),
            "required={required}: stdout:\n{}",
            String::from_utf8_lossy(&output.stdout),
        );
    }
}

#[test]
fn grpc_direct_flags_and_urls_point_to_the_supported_config_route() {
    let run_profile = |extra: &[&str]| {
        let artifacts = tempfile::tempdir().unwrap();
        let output = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .args([
            "profile",
            "--model",
            "mock-model",
            "--tokenizer",
            "builtin",
            "--request-count",
            "1",
            "--no-server-metrics",
            "--no-gpu-telemetry",
            "--output-artifact-dir",
            artifacts.path().to_str().unwrap(),
        ])
        .args(extra)
        .output()
        .unwrap();
        (artifacts, output)
    };

    // `--transport grpc` is still refused: the flag-authored transport set is
    // `http`/`sagemaker`, and the refusal names the Config v2 route.
    let (artifacts, output) = run_profile(&["--transport", "grpc"]);
    assert!(
        !output.status.success(),
        "--transport grpc unexpectedly succeeded"
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    for required in [
        "aiperf profile --config",
        "benchmark.transport.type: grpc",
        "grpc:// or grpcs://",
        "docs/rust/tutorials/grpc-transport.md",
    ] {
        assert!(
            stderr.contains(required),
            "--transport grpc missing {required:?}: {stderr}"
        );
    }
    assert!(!artifacts.path().join("aiperf-v2.json").exists());

    // A `grpc://`/`grpcs://` URL with no authored transport selects the gRPC
    // transport from its scheme, so the config-route refusal does not apply.
    // The run still fails up front because the default `chat` endpoint owns
    // no byte-native gRPC operation.
    for url in ["grpc://localhost:8001", "grpcs://localhost:8001"] {
        let (artifacts, output) = run_profile(&["--url", url]);
        assert!(!output.status.success(), "{url} unexpectedly succeeded");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            !stderr.contains("aiperf profile --config"),
            "{url} must select gRPC from its scheme instead of pointing at --config: {stderr}"
        );
        assert!(
            stderr.contains("does not own a byte-native gRPC operation"),
            "{url} must select the gRPC transport: {stderr}"
        );
        assert!(!artifacts.path().join("aiperf-v2.json").exists());
    }
}

#[test]
fn help_exposes_grpc_config_and_outage_failure_threshold_routes() {
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["profile", "--help"])
    .output()
    .unwrap();
    assert!(output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);
    for required in [
        // An omitted transport is selected from the endpoint URL scheme, so the
        // help names the gRPC schemes rather than pointing at `--config`.
        "grpcs://",
        "docs/rust/tutorials/grpc-transport.md",
        "--failed-request-threshold",
        "mixed-success run",
        "server outage",
    ] {
        assert!(stdout.contains(required), "missing {required:?}: {stdout}");
    }
}

#[test]
fn invalid_endpoint_enums_fail_before_execution() {
    let cases: &[(&[&str], &str)] = &[
        (&["--url-strategy", "random"], "--url-strategy"),
        (&["--transport", "not-a-transport"], "--transport"),
        (
            &["--connection-reuse-strategy", "sometimes"],
            "--connection-reuse-strategy",
        ),
        (
            &["--request-content-type", "text/plain"],
            "--request-content-type",
        ),
    ];
    for (args, expected) in cases {
        let artifacts = tempfile::tempdir().expect("artifact directory");
        let output = run_dry_profile(artifacts.path(), args);
        assert!(
            !output.status.success(),
            "args unexpectedly succeeded: {args:?}"
        );
        assert!(
            String::from_utf8_lossy(&output.stderr).contains(expected),
            "args: {args:?}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stderr),
        );
        assert!(!artifacts.path().join("aiperf-v2.json").exists());
    }
}

#[test]
fn uuid_and_strip_rejects_a_synthetic_dataset_target() {
    let artifacts = tempfile::tempdir().expect("artifact directory");
    let output = run_dry_profile(artifacts.path(), &["--uuid-and-strip"]);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("--uuid-and-strip"));
    assert!(!artifacts.path().join("aiperf-v2.json").exists());
}

/// Config-v2 document for endpoint option tests: `endpoint_body` is spliced
/// under `benchmark.endpoint`, four-space indented.
fn write_endpoint_config(config_dir: &Path, endpoint_body: &str) -> std::path::PathBuf {
    let config = config_dir.join("timeout.yaml");
    let mut document = concat!(
        "schemaVersion: \"2.0\"\n",
        "benchmark:\n",
        "  model: mock-model\n",
        "  endpoint:\n",
        "    url: http://localhost:8000\n",
        "    type: chat\n",
    )
    .to_owned();
    document.push_str(endpoint_body);
    document.push_str(concat!(
        "  tokenizer:\n",
        "    name: builtin\n",
        "  dataset: {prompts: {isl: 8, osl: 4}}\n",
        "  phases: {type: concurrency, concurrency: 1, requests: 1}\n",
    ));
    fs::write(&config, document).expect("write Config-v2 timeout source");
    config
}

#[test]
fn request_timeout_seconds_cli_projects_to_the_resolved_run() {
    let artifacts = tempfile::tempdir().expect("artifact directory");
    let output = run_dry_profile(artifacts.path(), &["--request-timeout-seconds", "5"]);
    assert!(
        output.status.success(),
        "profile failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    assert_eq!(
        resolved_input(artifacts.path())["endpoint"]["timeout_seconds"],
        5.0
    );
}

#[test]
fn read_idle_timeout_defaults_to_disabled_in_the_resolved_run() {
    let artifacts = tempfile::tempdir().expect("artifact directory");
    let output = run_dry_profile(artifacts.path(), &[]);
    assert!(
        output.status.success(),
        "profile failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    // The exported input_config is a sparse authorship projection: omission
    // selects the canonical disabled default rather than recording a
    // synthetic authored zero. The resolved model and schema own the 0.0 value.
    assert_eq!(
        resolved_input(artifacts.path())["endpoint"]["read_idle_timeout"],
        Value::Null
    );
}

/// The read-idle flag accepts the disable spelling its help text, the YAML
/// surface and `docs/cli-options.md` all advertise: `0` clears the deadline
/// instead of failing the flag.
#[test]
fn read_idle_timeout_seconds_cli_accepts_zero_as_disabled() {
    let artifacts = tempfile::tempdir().expect("artifact directory");
    let output = run_dry_profile(artifacts.path(), &["--read-idle-timeout-seconds", "0"]);
    assert!(
        output.status.success(),
        "profile failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    assert_eq!(
        resolved_input(artifacts.path())["endpoint"]["read_idle_timeout"],
        0.0
    );

    // A positive value still projects as authored.
    let artifacts = tempfile::tempdir().expect("artifact directory");
    let output = run_dry_profile(artifacts.path(), &["--read-idle-timeout-seconds", "45"]);
    assert!(
        output.status.success(),
        "profile failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    assert_eq!(
        resolved_input(artifacts.path())["endpoint"]["read_idle_timeout"],
        45.0
    );

    // A negative value is still refused, naming the flag.
    let artifacts = tempfile::tempdir().expect("artifact directory");
    let output = run_dry_profile(artifacts.path(), &["--read-idle-timeout-seconds", "-1"]);
    assert!(!output.status.success(), "a negative value must be refused");
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("--read-idle-timeout-seconds"),
        "stderr:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn read_idle_authorship_is_refused_on_grpc_and_websocket_cli_and_yaml() {
    for (transport, url, name, alternative) in [
        ("grpc", "grpc://localhost:8001", "gRPC", "endpoint.timeout"),
        (
            "websocket",
            "ws://localhost:8001",
            "WebSocket",
            "stream_idle_timeout_seconds",
        ),
    ] {
        for bound in ["0", "1", "300"] {
            for yaml in [false, true] {
                let root = tempfile::tempdir().unwrap();
                let artifacts = root.path().join("must-not-exist");
                let mut command = Command::new(crate::native_executable::binary(env!(
                    "CARGO_BIN_EXE_aiperf"
                )));
                command.args(["profile", "--tokenizer", "builtin"]);
                if yaml {
                    let config = write_endpoint_config(
                        root.path(),
                        &format!("    readIdleTimeout: {bound}\n"),
                    );
                    let document = fs::read_to_string(&config)
                        .unwrap()
                        .replace(
                            "    url: http://localhost:8000\n",
                            &format!("    url: {url}\n"),
                        )
                        .replace(
                            "  tokenizer:\n",
                            &format!("  transport:\n    type: {transport}\n  tokenizer:\n"),
                        );
                    fs::write(&config, document).unwrap();
                    command.arg("--config").arg(config);
                } else {
                    command.args([
                        "--model",
                        "mock-model",
                        "--url",
                        url,
                        "--read-idle-timeout-seconds",
                        bound,
                    ]);
                }
                let output = command
                    .arg("--output-artifact-dir")
                    .arg(&artifacts)
                    .output()
                    .unwrap();
                assert!(!output.status.success(), "{transport} {bound} yaml={yaml}");
                let stderr = String::from_utf8_lossy(&output.stderr);
                for required in ["readIdleTimeout", name, alternative] {
                    assert!(stderr.contains(required), "missing {required}: {stderr}");
                }
                assert!(!artifacts.join("aiperf-v2.json").exists());
            }
        }
    }
}

#[test]
fn endpoint_timeout_yaml_projects_authored_values_and_omits_unauthored_default() {
    // Authored zero means no timeout. The effective default is not authorship
    // and must remain absent from the sparse input_config projection.
    for (endpoint_body, expected) in [
        ("    timeout: 30\n", Some(30.0)),
        ("    timeout: 0\n", Some(0.0)),
        ("", None),
    ] {
        let artifacts = tempfile::tempdir().expect("artifact directory");
        let config_dir = tempfile::tempdir().expect("config directory");
        let config = write_endpoint_config(config_dir.path(), endpoint_body);
        let output = run_dry_profile_with_config(&config, artifacts.path(), &[]);
        assert!(
            output.status.success(),
            "body {endpoint_body:?}: profile failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
        let input = resolved_input(artifacts.path());
        if let Some(expected) = expected {
            assert_eq!(
                input["endpoint"]["timeout_seconds"], expected,
                "body {endpoint_body:?}"
            );
        } else {
            assert!(
                input["endpoint"].get("timeout_seconds").is_none(),
                "body {endpoint_body:?}"
            );
        }
    }
}

#[test]
fn request_timeout_seconds_cli_overrides_yaml_timeout() {
    let artifacts = tempfile::tempdir().expect("artifact directory");
    let config_dir = tempfile::tempdir().expect("config directory");
    let config = write_endpoint_config(config_dir.path(), "    timeout: 30\n");
    let output = run_dry_profile_with_config(
        &config,
        artifacts.path(),
        &["--request-timeout-seconds", "5"],
    );
    assert!(
        output.status.success(),
        "profile failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    assert_eq!(
        resolved_input(artifacts.path())["endpoint"]["timeout_seconds"],
        5.0
    );
}

#[test]
fn request_timeout_seconds_rejects_invalid_values() {
    // The stricter CLI surface requires a positive value.
    let artifacts = tempfile::tempdir().expect("artifact directory");
    let output = run_dry_profile(artifacts.path(), &["--request-timeout-seconds", "0"]);
    assert!(!output.status.success(), "zero CLI timeout was accepted");
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("--request-timeout-seconds"),
        "stderr:\n{}",
        String::from_utf8_lossy(&output.stderr),
    );
    assert!(!artifacts.path().join("aiperf-v2.json").exists());

    // YAML timeout must be finite and non-negative.
    let artifacts = tempfile::tempdir().expect("artifact directory");
    let config_dir = tempfile::tempdir().expect("config directory");
    let config = write_endpoint_config(config_dir.path(), "    timeout: -1\n");
    let output = run_dry_profile_with_config(&config, artifacts.path(), &[]);
    assert!(
        !output.status.success(),
        "negative YAML timeout was accepted"
    );
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("endpoint.timeout"),
        "stderr:\n{}",
        String::from_utf8_lossy(&output.stderr),
    );
    assert!(!artifacts.path().join("aiperf-v2.json").exists());

    // The declaration's `auto = forbidden` policy: no source may author
    // provenance Auto, so the literal `auto` is rejected on both surfaces.
    let artifacts = tempfile::tempdir().expect("artifact directory");
    let output = run_dry_profile(artifacts.path(), &["--request-timeout-seconds", "auto"]);
    assert!(!output.status.success(), "CLI `auto` timeout was accepted");
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("--request-timeout-seconds"),
        "stderr:\n{}",
        String::from_utf8_lossy(&output.stderr),
    );
    assert!(!artifacts.path().join("aiperf-v2.json").exists());

    let artifacts = tempfile::tempdir().expect("artifact directory");
    let config_dir = tempfile::tempdir().expect("config directory");
    let config = write_endpoint_config(config_dir.path(), "    timeout: auto\n");
    let output = run_dry_profile_with_config(&config, artifacts.path(), &[]);
    assert!(!output.status.success(), "YAML `auto` timeout was accepted");
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("auto"),
        "stderr:\n{}",
        String::from_utf8_lossy(&output.stderr),
    );
    assert!(!artifacts.path().join("aiperf-v2.json").exists());
}

/// The reserved `auto` endpoint type is refused through the real binary, on
/// both authoring surfaces, and the refusal rides stderr (the same-class
/// precedent is `--request-timeout-seconds auto` above). Endpoint type is not
/// auto-detectable — `--url` names the API server, not the API surface — so
/// the token fails closed rather than silently resolving to `chat`.
#[test]
fn endpoint_type_rejects_the_reserved_auto_spelling() {
    // CLI surface: the declared CLI validator names the flag.
    let artifacts = tempfile::tempdir().expect("artifact directory");
    let output = run_dry_profile(artifacts.path(), &["--endpoint-type", "auto"]);
    assert!(
        !output.status.success(),
        "CLI `auto` endpoint type was accepted"
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("--endpoint-type"),
        "the CLI refusal must name the flag; stderr:\n{stderr}"
    );
    assert!(
        stderr.contains("does not support automatic detection"),
        "the CLI refusal must say the token is not auto-detectable; stderr:\n{stderr}"
    );
    assert!(!artifacts.path().join("aiperf-v2.json").exists());

    // YAML surface: the fold's own refusal names the config key.
    let artifacts = tempfile::tempdir().expect("artifact directory");
    let config_dir = tempfile::tempdir().expect("config directory");
    let config = config_dir.path().join("auto-type.yaml");
    fs::write(
        &config,
        concat!(
            "schemaVersion: \"2.0\"\n",
            "benchmark:\n",
            "  model: mock-model\n",
            "  endpoint:\n",
            "    url: http://localhost:8000\n",
            "    type: auto\n",
            "  tokenizer:\n",
            "    name: builtin\n",
            "  dataset: {prompts: {isl: 8, osl: 4}}\n",
            "  phases: {type: concurrency, concurrency: 1, requests: 1}\n",
        ),
    )
    .expect("write Config-v2 auto-type source");
    let output = run_dry_profile_with_config(&config, artifacts.path(), &[]);
    assert!(
        !output.status.success(),
        "YAML `auto` endpoint type was accepted"
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("endpoint.type"),
        "the YAML refusal must name the config key; stderr:\n{stderr}"
    );
    assert!(
        stderr.contains("does not support automatic detection"),
        "the YAML refusal must say the token is not auto-detectable; stderr:\n{stderr}"
    );
    assert!(!artifacts.path().join("aiperf-v2.json").exists());
}

#[test]
fn request_timeout_seconds_help_text_is_rendered() {
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["profile", "--help"])
    .output()
    .expect("spawn native profile help");
    assert!(
        output.status.success(),
        "profile --help failed:\n{}",
        String::from_utf8_lossy(&output.stderr),
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        stdout.contains("--request-timeout-seconds"),
        "help missing the flag:\n{stdout}"
    );
    assert!(
        stdout.contains("Maximum time in seconds to wait for a single request to complete"),
        "help missing the declared help text:\n{stdout}"
    );
}

/// The simple scalar endpoint options (canonical option
/// declarations)
/// author in YAML under their canonical and input-only alias spellings and
/// project onto the resolved run.
#[test]
fn endpoint_scalar_options_yaml_projection_and_aliases() {
    for (endpoint_body, key, expected) in [
        ("    connection_limit: 17\n", "connection_limit", json!(17)),
        ("    connectionLimit: 18\n", "connection_limit", json!(18)),
        ("    http2: true\n", "http2", json!(true)),
        (
            "    keepalive_timeout: 45.5\n",
            "keepalive_timeout",
            json!(45.5),
        ),
        (
            "    keepaliveTimeout: 45.5\n",
            "keepalive_timeout",
            json!(45.5),
        ),
        (
            "    max_connect_retries: 3\n",
            "max_connect_retries",
            json!(3),
        ),
        (
            "    connect_retry_backoff_seconds: 0.25\n",
            "connect_retry_backoff_seconds",
            json!(0.25),
        ),
        (
            "    pollingIntervalSeconds: 2.5\n",
            "polling_interval_seconds",
            json!(2.5),
        ),
        (
            "    polling_interval_seconds: 2.5\n",
            "polling_interval_seconds",
            json!(2.5),
        ),
        ("    proxy_from_env: true\n", "proxy_from_env", json!(true)),
        ("    proxyFromEnv: true\n", "proxy_from_env", json!(true)),
        ("    ssl_verify: false\n", "ssl_verify", json!(false)),
        ("    sslVerify: false\n", "ssl_verify", json!(false)),
        ("    streaming: true\n", "streaming", json!(true)),
        (
            "    use_legacy_max_tokens: true\n",
            "use_legacy_max_tokens",
            json!(true),
        ),
        (
            "    useLegacyMaxTokens: true\n",
            "use_legacy_max_tokens",
            json!(true),
        ),
        (
            "    use_server_token_count: true\n",
            "use_server_token_count",
            json!(true),
        ),
        (
            "    useServerTokenCount: true\n",
            "use_server_token_count",
            json!(true),
        ),
        (
            "    downloadVideoContent: true\n",
            "download_video_content",
            json!(true),
        ),
        (
            "    download_video_content: true\n",
            "download_video_content",
            json!(true),
        ),
        (
            "    uds_path: /tmp/aiperf-e2e.sock\n",
            "uds_path",
            json!("/tmp/aiperf-e2e.sock"),
        ),
        (
            "    udsPath: /tmp/aiperf-e2e.sock\n",
            "uds_path",
            json!("/tmp/aiperf-e2e.sock"),
        ),
        (
            "    proxy: http://127.0.0.1:9999\n",
            "proxy",
            json!("http://127.0.0.1:9999"),
        ),
        (
            "    readinessPath: /readyz\n",
            "readiness_path",
            json!("/readyz"),
        ),
        (
            "    readiness_path: /readyz\n",
            "readiness_path",
            json!("/readyz"),
        ),
        (
            "    maxResponseBodyBytes: 4096\n",
            "max_response_body_bytes",
            json!(4096),
        ),
        (
            "    max_response_body_bytes: 4096\n",
            "max_response_body_bytes",
            json!(4096),
        ),
        (
            "    session_header: x-session-id\n",
            "session_header",
            json!("x-session-id"),
        ),
        (
            "    sessionHeader: x-session-id\n",
            "session_header",
            json!("x-session-id"),
        ),
        // The exported `input_config` redacts an authored `api_key` to the
        // `<redacted>` marker (`aiperf_core::config::redact::redact_input_config`);
        // an absent key serializes as null instead, so the marker still
        // proves the value projected. The raw key's end-to-end delivery is
        // covered by `e2e/test_api_key_redaction.rs`.
        ("    apiKey: sk-test-key\n", "api_key", json!("<redacted>")),
        ("    api_key: sk-test-key\n", "api_key", json!("<redacted>")),
        ("    path: /v1/custom\n", "path", json!("/v1/custom")),
        (
            "    waitForModelTimeout: 30\n",
            "wait_for_model_timeout",
            json!(30.0),
        ),
        (
            "    wait_for_model_timeout: 30\n",
            "wait_for_model_timeout",
            json!(30.0),
        ),
        // The interval rows pair a positive timeout: the resolved-run
        // validation rejects a non-default interval while the
        // readiness-probe timeout is disabled (pre-existing rule,
        // `aiperf_core::endpoints`).
        (
            "    waitForModelTimeout: 30\n    waitForModelInterval: 0.25\n",
            "wait_for_model_interval",
            json!(0.25),
        ),
        (
            "    wait_for_model_timeout: 30\n    wait_for_model_interval: 0.25\n",
            "wait_for_model_interval",
            json!(0.25),
        ),
    ] {
        let artifacts = tempfile::tempdir().expect("artifact directory");
        let config_dir = tempfile::tempdir().expect("config directory");
        let config = write_endpoint_config(config_dir.path(), endpoint_body);
        let output = run_dry_profile_with_config(&config, artifacts.path(), &[]);
        assert!(
            output.status.success(),
            "body {endpoint_body:?}: profile failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
        assert_eq!(
            resolved_input(artifacts.path())["endpoint"][key],
            expected,
            "body {endpoint_body:?}",
        );
    }
}

/// Authenticated forward-proxy credentials never persist in the exported config.
#[test]
fn endpoint_proxy_credentials_are_redacted_in_exported_input_config() {
    let artifacts = tempfile::tempdir().expect("artifact directory");
    let config_dir = tempfile::tempdir().expect("config directory");
    let config = write_endpoint_config(
        config_dir.path(),
        "    proxy: http://planted-proxy-user:planted-proxy-secret@proxy.test:3128\n",
    );
    let output = run_dry_profile_with_config(&config, artifacts.path(), &[]);
    assert!(
        output.status.success(),
        "profile failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );

    let input = resolved_input(artifacts.path());
    let serialized = input.to_string();
    for secret in ["planted-proxy-user", "planted-proxy-secret"] {
        assert!(
            !serialized.contains(secret),
            "proxy credential leaked into exported input_config: {serialized}"
        );
    }
    assert_eq!(
        input["endpoint"]["proxy"],
        "http://<redacted>@proxy.test:3128"
    );
}

/// Direct and readiness paths are redacted in the actual exported input_config,
/// including an endpoint credential reused as a path segment.
#[test]
fn endpoint_control_path_credentials_are_redacted_in_exported_input_config() {
    let artifacts = tempfile::tempdir().expect("artifact directory");
    let config_dir = tempfile::tempdir().expect("config directory");
    let config = write_endpoint_config(
        config_dir.path(),
        concat!(
            "    apiKey: planted-export-segment\n",
            "    path: /v1/planted-export-segment?api_key=planted-export-direct&keep=1\n",
            "    readinessPath: /ready?token=planted-export-ready\n",
        ),
    );
    let output = run_dry_profile_with_config(&config, artifacts.path(), &[]);
    assert!(
        output.status.success(),
        "profile failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );

    let secrets = [
        "planted-export-segment",
        "planted-export-direct",
        "planted-export-ready",
    ];
    for (stream, bytes) in [("stdout", &output.stdout), ("stderr", &output.stderr)] {
        let text = String::from_utf8_lossy(bytes);
        for secret in secrets {
            assert!(!text.contains(secret), "{stream} leaked {secret}");
        }
    }
    fn scan_directory(directory: &Path, secrets: &[&str]) {
        for entry in fs::read_dir(directory).expect("read artifact directory") {
            let path = entry.expect("artifact entry").path();
            if path.is_dir() {
                scan_directory(&path, secrets);
                continue;
            }
            let bytes = fs::read(&path).expect("read artifact file");
            let text = String::from_utf8_lossy(&bytes);
            for secret in secrets {
                assert!(
                    !text.contains(secret),
                    "artifact {} leaked {secret}",
                    path.display()
                );
            }
        }
    }
    scan_directory(artifacts.path(), &secrets);

    let input = resolved_input(artifacts.path());
    let serialized = input.to_string();
    for secret in secrets {
        assert!(
            !serialized.contains(secret),
            "control-path credential leaked into exported input_config: {serialized}"
        );
    }
    let endpoint = &input["endpoint"];
    assert_eq!(endpoint["path"], "/v1/<redacted>?api_key=<redacted>&keep=1");
    assert_eq!(endpoint["readiness_path"], "/ready?token=<redacted>");
}

/// Unauthored endpoint options stay absent from the exported input configuration.
#[test]
fn endpoint_options_omitted_from_sparse_input_config_when_unauthored() {
    let artifacts = tempfile::tempdir().expect("artifact directory");
    let config_dir = tempfile::tempdir().expect("config directory");
    let config = write_endpoint_config(config_dir.path(), "");
    let output = run_dry_profile_with_config(&config, artifacts.path(), &[]);
    assert!(
        output.status.success(),
        "profile failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    let endpoint = resolved_input(artifacts.path());
    assert_eq!(
        endpoint["endpoint"]["urls"],
        json!(["http://dry-run.invalid"])
    );
    // input_config records authorship, not effective endpoint defaults.
    for field in [
        "connection_limit",
        "http2",
        "keepalive_timeout",
        "max_connect_retries",
        "connect_retry_backoff_seconds",
        "polling_interval_seconds",
        "proxy_from_env",
        "ssl_verify",
        "wait_for_model_timeout",
        "wait_for_model_interval",
        "uds_path",
        "proxy",
        "readiness_path",
        "max_response_body_bytes",
        "session_header",
        "api_key",
        "path",
        "ssl_ca_bundle_path",
        "ssl_client_cert_path",
        "ssl_client_key_path",
        "streaming",
        "use_legacy_max_tokens",
        "use_server_token_count",
        "download_video_content",
    ] {
        assert!(
            endpoint["endpoint"].get(field).is_none(),
            "unauthored {field}"
        );
    }
}

/// Authored endpoint TLS material paths project from YAML in both
/// snake_case and camelCase spellings. The dry run still resolves the
/// material fail-closed, so the bodies point at real PEM fixtures written
/// into the case tempdir; only paths — never contents — may reach the
/// resolved projection.
#[test]
fn endpoint_tls_material_options_yaml_projection_and_aliases() {
    // Test-only certificate chain and key from tokio-rustls's public test
    // fixture (duplicated per file, matching the transport_http TLS suite).
    const CHAIN: &str = r#"-----BEGIN CERTIFICATE-----
MIIBszCCAVmgAwIBAgIUUg3keFcU1xXWK8BNVb1KynPulV8wCgYIKoZIzj0EAwIw
JjEkMCIGA1UEAwwbUnVzdGxzIFJvYnVzdCBSb290IC0gUnVuZyAyMCAXDTc1MDEw
MTAwMDAwMFoYDzQwOTYwMTAxMDAwMDAwWjAhMR8wHQYDVQQDDBZyY2dlbiBzZWxm
IHNpZ25lZCBjZXJ0MFkwEwYHKoZIzj0CAQYIKoZIzj0DAQcDQgAEud6w4gtZ0xbw
J3E69SSMy5TZfdIifl9L5ZY+hgEe4UiUsBWS32f6Y5NR5Jo8FO1f6o13b3+FvVHR
EHCGdvppL6NoMGYwFQYDVR0RBA4wDIIKZm9vYmFyLmNvbTAdBgNVHSUEFjAUBggr
BgEFBQcDAQYIKwYBBQUHAwIwHQYDVR0OBBYEFELvxbj5tD75n4pYFvJyr+c8qVEi
MA8GA1UdEwEB/wQFMAMBAQAwCgYIKoZIzj0EAwIDSAAwRQIhALxSSdUsrRFnwNMu
/doBqI8i8u5HdohVAheFTDwObkOMAiASSjULUtkWSD15u/7Sr01Wm9J1MpqW1pob
BVqU3CNRlA==
-----END CERTIFICATE-----
-----BEGIN CERTIFICATE-----
MIIBiTCCATCgAwIBAgIUHWiVYIvMMWoZEFYvSz46COf2FqowCgYIKoZIzj0EAwIw
HTEbMBkGA1UEAwwSUnVzdGxzIFJvYnVzdCBSb290MCAXDTc1MDEwMTAwMDAwMFoY
DzQwOTYwMTAxMDAwMDAwWjAmMSQwIgYDVQQDDBtSdXN0bHMgUm9idXN0IFJvb3Qg
LSBSdW5nIDIwWTATBgcqhkjOPQIBBggqhkjOPQMBBwNCAATAOCcBD7dXjmAZ3te5
D47cCJ9ec93PWv7BKYIL826CJsKfXQOGrBTthLm77hXLhHu6uv8E5QXNLZpfowLQ
Do1ao0MwQTAPBgNVHQ8BAf8EBQMDB4QAMB0GA1UdDgQWBBRdza76r11Ok9vRmlg6
Nn/wL/N+jTAPBgNVHRMBAf8EBTADAQH/MAoGCCqGSM49BAMCA0cAMEQCIFmZrXeK
hnfkahocvkhhNT3cDv1LWf6WBoFaCiBwZXFPAiARaKRiSCMG7PCHmSqFe82TBVmL
odHGogAVax1Dh/aYAA==
-----END CERTIFICATE-----
"#;
    const KEY: &str = r#"-----BEGIN PRIVATE KEY-----
MIGHAgEAMBMGByqGSM49AgEGCCqGSM49AwEHBG0wawIBAQQgTbAQpfjAT46fgF4B
mP15n37woNG5ZNJmwcqsred/7tmhRANCAAS53rDiC1nTFvAncTr1JIzLlNl90iJ+
X0vllj6GAR7hSJSwFZLfZ/pjk1HkmjwU7V/qjXdvf4W9UdEQcIZ2+mkv
-----END PRIVATE KEY-----
"#;

    let material_dir = tempfile::tempdir().expect("TLS material directory");
    let ca = material_dir.path().join("ca.pem");
    let cert = material_dir.path().join("cert.pem");
    let key = material_dir.path().join("key.pem");
    fs::write(&ca, CHAIN).expect("write CA bundle");
    fs::write(&cert, CHAIN).expect("write client certificate");
    fs::write(&key, KEY).expect("write client key");
    let ca = ca.to_str().expect("UTF-8 CA path").to_owned();
    let cert = cert.to_str().expect("UTF-8 cert path").to_owned();
    let key = key.to_str().expect("UTF-8 key path").to_owned();

    let cases: Vec<(String, Vec<(&str, Value)>)> = vec![
        (
            format!("    ssl_ca_bundle_path: {ca}\n"),
            vec![("ssl_ca_bundle_path", json!(ca.as_str()))],
        ),
        (
            format!("    sslCaBundlePath: {ca}\n"),
            vec![("ssl_ca_bundle_path", json!(ca.as_str()))],
        ),
        (
            format!("    ssl_client_cert_path: {cert}\n    ssl_client_key_path: {key}\n"),
            vec![
                ("ssl_client_cert_path", json!(cert.as_str())),
                ("ssl_client_key_path", json!(key.as_str())),
            ],
        ),
        (
            format!("    sslClientCertPath: {cert}\n    sslClientKeyPath: {key}\n"),
            vec![
                ("ssl_client_cert_path", json!(cert.as_str())),
                ("ssl_client_key_path", json!(key.as_str())),
            ],
        ),
    ];
    for (endpoint_body, expectations) in cases {
        let artifacts = tempfile::tempdir().expect("artifact directory");
        let config_dir = tempfile::tempdir().expect("config directory");
        let config = write_endpoint_config(config_dir.path(), &endpoint_body);
        let output = run_dry_profile_with_config(&config, artifacts.path(), &[]);
        assert!(
            output.status.success(),
            "body {endpoint_body:?}: profile failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
        let input = resolved_input(artifacts.path());
        for (key, expected) in expectations {
            assert_eq!(input["endpoint"][key], expected, "body {endpoint_body:?}",);
        }
        // The projected document carries the material paths only — PEM
        // contents must never cross into run artifacts.
        let serialized = input["endpoint"].to_string();
        assert!(
            !serialized.contains("BEGIN CERTIFICATE"),
            "body {endpoint_body:?}: endpoint projection leaked PEM contents",
        );
        assert!(
            !serialized.contains("BEGIN PRIVATE KEY"),
            "body {endpoint_body:?}: endpoint projection leaked PEM contents",
        );
    }
}

/// A client certificate without its private key (or vice versa) is a partial
/// identity; resolution fails closed before any dial.
#[test]
fn endpoint_tls_material_rejects_a_partial_client_identity() {
    for endpoint_body in [
        "    ssl_client_cert_path: /nonexistent/cert.pem\n",
        "    ssl_client_key_path: /nonexistent/key.pem\n",
    ] {
        let artifacts = tempfile::tempdir().expect("artifact directory");
        let config_dir = tempfile::tempdir().expect("config directory");
        // The both-or-neither check fires before any file read, so the paths
        // deliberately do not exist.
        let config = write_endpoint_config(config_dir.path(), endpoint_body);
        let output = run_dry_profile_with_config(&config, artifacts.path(), &[]);
        assert!(
            !output.status.success(),
            "body {endpoint_body:?}: partial identity must fail",
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("must be authored together"),
            "body {endpoint_body:?}: {stderr}",
        );
    }
}

/// The readiness-probe timing flags author in CLI and project onto
/// the resolved run.
#[test]
fn wait_for_model_cli_options_project_to_the_resolved_run() {
    let artifacts = tempfile::tempdir().expect("artifact directory");
    let output = run_dry_profile(
        artifacts.path(),
        &[
            "--wait-for-model-timeout",
            "30",
            "--wait-for-model-interval",
            "0.25",
        ],
    );
    assert!(
        output.status.success(),
        "profile failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    let endpoint = resolved_input(artifacts.path());
    assert_eq!(endpoint["endpoint"]["wait_for_model_timeout"], 30.0);
    assert_eq!(endpoint["endpoint"]["wait_for_model_interval"], 0.25);
}

/// An explicit CLI readiness-probe value replaces the YAML-authored one.
#[test]
fn wait_for_model_cli_options_override_yaml() {
    let artifacts = tempfile::tempdir().expect("artifact directory");
    let config_dir = tempfile::tempdir().expect("config directory");
    let config = write_endpoint_config(
        config_dir.path(),
        "    waitForModelTimeout: 10\n    waitForModelInterval: 5\n",
    );
    let output = run_dry_profile_with_config(
        &config,
        artifacts.path(),
        &[
            "--wait-for-model-timeout",
            "30",
            "--wait-for-model-interval",
            "1",
        ],
    );
    assert!(
        output.status.success(),
        "profile failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    let endpoint = resolved_input(artifacts.path());
    assert_eq!(endpoint["endpoint"]["wait_for_model_timeout"], 30.0);
    assert_eq!(endpoint["endpoint"]["wait_for_model_interval"], 1.0);
}

/// The folded CLI sign validators keep their rejections on the native binary
/// surface: a zero interval fails naming the flag.
#[test]
fn wait_for_model_interval_rejects_zero_on_the_cli() {
    let artifacts = tempfile::tempdir().expect("artifact directory");
    let output = run_dry_profile(artifacts.path(), &["--wait-for-model-interval", "0"]);
    assert!(!output.status.success(), "zero CLI interval was accepted");
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("--wait-for-model-interval"),
        "stderr:\n{}",
        String::from_utf8_lossy(&output.stderr),
    );
    assert!(!artifacts.path().join("aiperf-v2.json").exists());
}

/// The canonical polling-interval validator owns the rejection, message
/// included.
#[test]
fn endpoint_polling_interval_rejects_non_positive_values() {
    let artifacts = tempfile::tempdir().expect("artifact directory");
    let config_dir = tempfile::tempdir().expect("config directory");
    let config = write_endpoint_config(config_dir.path(), "    pollingIntervalSeconds: 0\n");
    let output = run_dry_profile_with_config(&config, artifacts.path(), &[]);
    assert!(
        !output.status.success(),
        "zero polling interval was accepted"
    );
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("endpoint.pollingIntervalSeconds"),
        "stderr:\n{}",
        String::from_utf8_lossy(&output.stderr),
    );
    assert!(!artifacts.path().join("aiperf-v2.json").exists());
}

/// The canonical max-response-body validator owns the rejection, message
/// included.
#[test]
fn endpoint_max_response_body_bytes_rejects_zero() {
    let artifacts = tempfile::tempdir().expect("artifact directory");
    let config_dir = tempfile::tempdir().expect("config directory");
    let config = write_endpoint_config(config_dir.path(), "    maxResponseBodyBytes: 0\n");
    let output = run_dry_profile_with_config(&config, artifacts.path(), &[]);
    assert!(
        !output.status.success(),
        "zero maxResponseBodyBytes was accepted"
    );
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("endpoint.maxResponseBodyBytes"),
        "stderr:\n{}",
        String::from_utf8_lossy(&output.stderr),
    );
    assert!(!artifacts.path().join("aiperf-v2.json").exists());
}

/// The reserved `auto` spelling fails closed on the string-valued options
/// whose declarations forbid automatic detection.
#[test]
fn endpoint_string_options_reject_the_reserved_auto_spelling() {
    for body in [
        "    uds_path: auto\n",
        "    proxy: auto\n",
        "    readinessPath: auto\n",
        "    session_header: auto\n",
        "    apiKey: auto\n",
        "    path: auto\n",
    ] {
        let artifacts = tempfile::tempdir().expect("artifact directory");
        let config_dir = tempfile::tempdir().expect("config directory");
        let config = write_endpoint_config(config_dir.path(), body);
        let output = run_dry_profile_with_config(&config, artifacts.path(), &[]);
        assert!(
            !output.status.success(),
            "body {body:?}: the reserved `auto` spelling was accepted"
        );
        assert!(
            String::from_utf8_lossy(&output.stderr)
                .contains("does not support automatic detection"),
            "body {body:?}: stderr:\n{}",
            String::from_utf8_lossy(&output.stderr),
        );
        assert!(!artifacts.path().join("aiperf-v2.json").exists());
    }
}

/// The optional string endpoint options author on the CLI —
/// including the `--custom-endpoint` visible aliases — and project onto the
/// resolved run. An explicit CLI value replaces the YAML-authored one.
#[test]
fn endpoint_string_cli_options_project_to_the_resolved_run() {
    let artifacts = tempfile::tempdir().expect("artifact directory");
    let output = run_dry_profile(
        artifacts.path(),
        &[
            "--session-header",
            "x-session-id",
            "--api-key",
            "sk-test-key",
            "--custom-endpoint",
            "/v1/custom",
        ],
    );
    assert!(
        output.status.success(),
        "profile failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    let endpoint = resolved_input(artifacts.path());
    assert_eq!(endpoint["endpoint"]["session_header"], "x-session-id");
    // The exported `input_config` redacts an authored `api_key` (see the YAML
    // projection test above); an absent key would serialize as null.
    assert_eq!(endpoint["endpoint"]["api_key"], "<redacted>");
    assert_eq!(endpoint["endpoint"]["path"], "/v1/custom");

    // Every `--custom-endpoint` visible alias authors the same field.
    for flag in ["--endpoint", "--endpoint-path"] {
        let artifacts = tempfile::tempdir().expect("artifact directory");
        let output = run_dry_profile(artifacts.path(), &[flag, "/v1/alias"]);
        assert!(
            output.status.success(),
            "{flag}: profile failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
        assert_eq!(
            resolved_input(artifacts.path())["endpoint"]["path"],
            "/v1/alias",
            "{flag} must author endpoint.path",
        );
    }

    // An explicit CLI value replaces the YAML-authored one.
    let artifacts = tempfile::tempdir().expect("artifact directory");
    let config_dir = tempfile::tempdir().expect("config directory");
    let config = write_endpoint_config(
        config_dir.path(),
        "    session_header: yaml-session\n    path: /v1/yaml\n",
    );
    let output = run_dry_profile_with_config(
        &config,
        artifacts.path(),
        &[
            "--session-header",
            "cli-session",
            "--custom-endpoint",
            "/v1/cli",
        ],
    );
    assert!(
        output.status.success(),
        "profile failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    let endpoint = resolved_input(artifacts.path());
    assert_eq!(endpoint["endpoint"]["session_header"], "cli-session");
    assert_eq!(endpoint["endpoint"]["path"], "/v1/cli");
}

/// The session-header trimmed-non-empty rule runs at surface entry on both
/// authoring surfaces, naming the surface the value arrived on.
#[test]
fn endpoint_session_header_rejects_surrounding_whitespace() {
    let artifacts = tempfile::tempdir().expect("artifact directory");
    let config_dir = tempfile::tempdir().expect("config directory");
    let config = write_endpoint_config(config_dir.path(), "    session_header: \" padded\"\n");
    let output = run_dry_profile_with_config(&config, artifacts.path(), &[]);
    assert!(
        !output.status.success(),
        "a whitespace-padded YAML session_header was accepted"
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("endpoint.session_header"),
        "the YAML rejection must name the canonical key:\n{stderr}",
    );
    assert!(!artifacts.path().join("aiperf-v2.json").exists());

    let artifacts = tempfile::tempdir().expect("artifact directory");
    let output = run_dry_profile(artifacts.path(), &["--session-header", " padded"]);
    assert!(
        !output.status.success(),
        "a whitespace-padded --session-header was accepted"
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("--session-header"),
        "the CLI rejection must name the flag:\n{stderr}",
    );
    assert!(!artifacts.path().join("aiperf-v2.json").exists());
}

/// The boolean options' two CLI shapes on the native binary: the
/// optional-value flags honor an explicit value (and it replaces the
/// YAML-authored one), and the valueless switches author `true` by presence
/// and reject an authored value. (Bare `--streaming`,
/// `--use-server-token-count`, and `--use-legacy-max-tokens` are pinned in
/// `endpoint_and_tokenizer_flags_project_to_the_resolved_run`.)
#[test]
fn endpoint_bool_cli_shapes_project_to_the_resolved_run() {
    // An explicit `false` on the optional-value flag replaces the
    // YAML-authored `true`.
    let artifacts = tempfile::tempdir().expect("artifact directory");
    let config_dir = tempfile::tempdir().expect("config directory");
    let config = write_endpoint_config(config_dir.path(), "    streaming: true\n");
    let output = run_dry_profile_with_config(&config, artifacts.path(), &["--streaming", "false"]);
    assert!(
        output.status.success(),
        "profile failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    assert_eq!(
        resolved_input(artifacts.path())["endpoint"]["streaming"],
        false
    );

    // The valueless switch authors `true` by its presence.
    let artifacts = tempfile::tempdir().expect("artifact directory");
    let output = run_dry_profile(artifacts.path(), &["--download-video-content"]);
    assert!(
        output.status.success(),
        "profile failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    assert_eq!(
        resolved_input(artifacts.path())["endpoint"]["download_video_content"],
        true
    );

    // A switch rejects an authored value, naming the flag.
    let artifacts = tempfile::tempdir().expect("artifact directory");
    let output = run_dry_profile(artifacts.path(), &["--download-video-content=true"]);
    assert!(
        !output.status.success(),
        "an authored switch value was accepted"
    );
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("--download-video-content"),
        "stderr:\n{}",
        String::from_utf8_lossy(&output.stderr),
    );
    assert!(!artifacts.path().join("aiperf-v2.json").exists());
}

/// A `{`-prefixed `--extra-inputs` token is STRICT JSON —
/// invalid input refuses (oracle `load_json_str` ValueError, exit 1 on
/// both sides); it must never fall back to a garbage key:value pair.
#[test]
fn extra_inputs_invalid_brace_prefixed_json_refuses() {
    let artifacts = tempfile::tempdir().expect("artifact directory");
    let output = run_dry_profile(artifacts.path(), &["--extra-inputs", "{\"a\":1"]);
    // A malformed --extra-inputs value is an argv-conversion
    // failure, which the exit-code policy classes as usage (exit 2). Python
    // AIPerf (cyclopts 4.23.2) exits 1 on the same input — it renders every
    // validation failure as exit 1 (mirrors the product comment in profile.rs).
    assert_eq!(
        output.status.code(),
        Some(2),
        "stdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("is not valid JSON"),
        "stderr:\n{}",
        String::from_utf8_lossy(&output.stderr),
    );
    assert!(!artifacts.path().join("aiperf-v2.json").exists());
}

/// A comma-joined pair token splits per the oracle's
/// `_parse_str_as_tuple_list` and both extras land, coerced.
#[test]
fn extra_inputs_comma_pairs_project_to_the_resolved_run() {
    let artifacts = tempfile::tempdir().expect("artifact directory");
    let output = run_dry_profile(
        artifacts.path(),
        &["--extra-inputs", "temperature:0.7,top_p:0.9"],
    );
    assert!(
        output.status.success(),
        "profile failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    let extra = &resolved_input(artifacts.path())["endpoint"]["extra"];
    assert_eq!(extra["temperature"], 0.7);
    assert_eq!(extra["top_p"], 0.9);
}

/// The oracle declares `--extra-inputs` as `Any` with `consume_multiple`, so
/// cyclopts hands the `{`-prefixed token to `_parse_str_as_tuple_list` as a
/// raw string. Its JSON branch returns the object's items without
/// `coerce_value`, leaving coercion-looking strings unchanged; only the `k:v`
/// shorthand coerces. The separate `payload_template` raw-template lift is
/// pinned at the prepare level because it infers the template endpoint type.
#[test]
fn extra_inputs_json_token_preserves_string_values() {
    let artifacts = tempfile::tempdir().expect("artifact directory");
    let output = run_dry_profile(
        artifacts.path(),
        &[
            "--extra-inputs",
            "{\"ignore_eos\":\"true\",\"limit\":\"1\",\"weight\":\"2.50\",\"note\":\"none\"}",
        ],
    );
    assert!(
        output.status.success(),
        "profile failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    let extra = &resolved_input(artifacts.path())["endpoint"]["extra"];
    assert_eq!(extra["ignore_eos"], "true");
    assert_eq!(extra["limit"], "1");
    assert_eq!(extra["weight"], "2.50");
    assert_eq!(extra["note"], "none");
}

#[test]
fn malformed_credential_header_diagnostics_never_echo_values() {
    let custom = [
        "auth",
        "token",
        "secret",
        "password",
        "passwd",
        "credential",
        "cookie",
        "apikey",
        "api-key",
        "api_key",
        "session",
        "signature",
        "sas-key",
        "access-key",
        "private-key",
    ]
    .map(|fragment| format!("X-Custom-{fragment}"));
    for (index, name) in aiperf_core::model::exchange::redact::SENSITIVE_HEADER_NAMES
        .iter()
        .copied()
        .map(str::to_owned)
        .chain(custom)
        .enumerate()
    {
        let secret = format!("REDACTION-PARSE-CANARY-{index:02}");
        for value in [
            format!(r#"{{"{name}":"Bearer {secret}",}}"#),
            format!("{name}={secret}"),
            format!("{name} Bearer {secret}"),
            format!("{name}:Bearer {secret}-head,{secret}-tail"),
        ] {
            let artifacts = tempfile::tempdir().expect("artifact directory");
            let output = run_dry_profile(artifacts.path(), &["--header", &value]);
            assert_safe_usage_failure(&output, artifacts.path(), &secret);
            let error = String::from_utf8_lossy(&output.stderr);
            assert!(error.contains("--header"), "flag guidance missing");
            assert!(error.contains("occurrence 1"), "header occurrence missing");
        }
    }
}

#[test]
fn malformed_extra_inputs_and_mlflow_tags_never_echo_values() {
    let secret = "REDACTION-OPEN-BAG-CANARY";
    for flag in ["--extra-inputs", "--mlflow-tag"] {
        for value in [
            format!(r#"{{"api_key":"{secret}",}}"#),
            format!("api_key={secret}"),
            format!("api_key {secret}"),
            format!("api_key:{secret}-head,{secret}-tail"),
        ] {
            let artifacts = tempfile::tempdir().expect("artifact directory");
            let mut arguments = vec![flag, value.as_str()];
            if flag == "--mlflow-tag" {
                arguments.extend([
                    "--mlflow-tracking-uri",
                    "http://127.0.0.1:1",
                    "--mlflow-experiment",
                    "redact",
                ]);
            }
            let output = run_dry_profile(artifacts.path(), &arguments);
            assert_safe_usage_failure(&output, artifacts.path(), secret);
            assert!(
                String::from_utf8_lossy(&output.stderr).contains(flag),
                "flag guidance missing"
            );
        }
    }
}

#[test]
fn unquoted_header_credential_refuses_before_clap_echo() {
    let secret = "REDACTION-STRAY-CANARY";
    for flag in ["--header", "-H", "-vH", "-vvH"] {
        let artifacts = tempfile::tempdir().expect("artifact directory");
        let output = run_dry_profile(artifacts.path(), &[flag, "X-Api-Key:", secret]);
        assert_safe_usage_failure(&output, artifacts.path(), secret);
        assert!(
            String::from_utf8_lossy(&output.stderr).contains("quote the complete NAME:VALUE"),
            "quoting guidance missing"
        );
    }
    for flag in [
        "--header=X-Api-Key:",
        "-HX-Api-Key:",
        "-vHX-Api-Key:",
        "-vH=X-Api-Key:",
    ] {
        let artifacts = tempfile::tempdir().expect("artifact directory");
        let output = run_dry_profile(artifacts.path(), &[flag, secret]);
        assert_safe_usage_failure(&output, artifacts.path(), secret);
    }
    for (flag, value) in [
        ("-H", "Authorization: Bearer"),
        ("-H", "X-Api-Key"),
        ("--mlflow-tag", "api_key:"),
        ("--extra-inputs", "api_key:"),
    ] {
        let artifacts = tempfile::tempdir().expect("artifact directory");
        let output = run_dry_profile(artifacts.path(), &[flag, value, secret]);
        assert_safe_usage_failure(&output, artifacts.path(), secret);
        let guidance = if flag == "--extra-inputs" {
            "requires KEY:VALUE"
        } else {
            "quote the complete NAME:VALUE"
        };
        assert!(
            String::from_utf8_lossy(&output.stderr).contains(guidance),
            "safe argument guidance missing"
        );
    }
    let artifacts = tempfile::tempdir().expect("artifact directory");
    let output = run_dry_profile(
        artifacts.path(),
        &["--header", "X-Tracking:", "--workers-max", "1"],
    );
    assert!(
        output.status.success(),
        "empty header before a flag should remain valid"
    );
    assert_eq!(
        resolved_input(artifacts.path())["endpoint"]["headers"]["X-Tracking"],
        ""
    );
}

#[test]
fn extra_inputs_multiple_values_preserve_unrelated_clap_errors() {
    for (arguments, diagnostic) in [
        (vec!["--bogus-flag"], "unexpected argument '--bogus-flag'"),
        (
            vec!["--request-count", "abc"],
            "invalid value 'abc' for '--request-count",
        ),
    ] {
        let artifacts = tempfile::tempdir().expect("artifact directory");
        let mut argv = vec!["--extra-inputs", "ignore_eos:true", "temperature:0"];
        argv.extend(arguments);
        let output = run_dry_profile(artifacts.path(), &argv);
        assert_eq!(
            output.status.code(),
            Some(2),
            "usage classification changed"
        );
        let error = String::from_utf8_lossy(&output.stderr);
        assert!(error.contains(diagnostic), "Clap diagnostic was replaced");
        assert!(!error.contains("quote the complete NAME:VALUE"));
    }
    let artifacts = tempfile::tempdir().expect("artifact directory");
    let secret = "REDACTION-INLINE-STRAY-CANARY";
    let output = run_dry_profile(artifacts.path(), &["--extra-inputs=api_key:", secret]);
    assert_safe_usage_failure(&output, artifacts.path(), secret);
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("quote the complete NAME:VALUE"),
        "inline refusal guidance missing"
    );
}

fn assert_safe_usage_failure(output: &Output, artifacts: &Path, secret: &str) {
    assert_eq!(
        output.status.code(),
        Some(2),
        "usage classification changed"
    );
    assert!(
        !String::from_utf8_lossy(&output.stdout).contains(secret),
        "credential leaked on stdout"
    );
    assert!(
        !String::from_utf8_lossy(&output.stderr).contains(secret),
        "credential leaked on stderr"
    );
    let mut directories = vec![artifacts.to_path_buf()];
    while let Some(directory) = directories.pop() {
        for entry in fs::read_dir(directory).expect("read artifact directory") {
            let path = entry.expect("artifact entry").path();
            if path.is_dir() {
                directories.push(path);
            } else {
                let bytes = fs::read(path).expect("read artifact file");
                assert!(
                    !String::from_utf8_lossy(&bytes).contains(secret),
                    "credential leaked into artifact"
                );
            }
        }
    }
}

/// `--header` carries the same tuple-list contract as
/// `--extra-inputs` (oracle `parse_str_or_dict_as_tuple_list`): a
/// `{`-prefixed token is a JSON object.
#[test]
fn header_json_token_projects_pairs() {
    let artifacts = tempfile::tempdir().expect("artifact directory");
    let output = run_dry_profile(
        artifacts.path(),
        &["--header", "{\"X-A\":\"abc\",\"X-B\":\"def\"}"],
    );
    assert!(
        output.status.success(),
        "profile failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    let headers = &resolved_input(artifacts.path())["endpoint"]["headers"];
    assert_eq!(headers["X-A"], "abc");
    assert_eq!(headers["X-B"], "def");
}

/// Comma-joined pairs split, and both sides trim
/// (oracle `_parse_str_as_tuple_list`).
#[test]
fn header_comma_pairs_split_and_trim() {
    let artifacts = tempfile::tempdir().expect("artifact directory");
    let output = run_dry_profile(artifacts.path(), &["--header", " X-A : abc , X-B : def "]);
    assert!(
        output.status.success(),
        "profile failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    let headers = &resolved_input(artifacts.path())["endpoint"]["headers"];
    assert_eq!(headers["X-A"], "abc");
    assert_eq!(headers["X-B"], "def");
}

/// Values coerce per the oracle's `coerce_value`, and the oracle's
/// `dict[str, str]` headers model then refuses non-strings (exit 1, probed:
/// pydantic string_type). The `{`-prefixed JSON branch applies no coercion
/// (`_parse_str_as_tuple_list`), so a JSON string value stays a string and
/// only a genuinely non-string JSON value is refused.
#[test]
fn header_coerced_non_string_values_refuse() {
    for header in ["X-Num:123", "X-Bool:true", "{\"X-Num\":123}"] {
        let artifacts = tempfile::tempdir().expect("artifact directory");
        let output = run_dry_profile(artifacts.path(), &["--header", header]);
        assert_eq!(
            output.status.code(),
            Some(1),
            "{header}: stdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
        assert!(
            String::from_utf8_lossy(&output.stderr).contains("value must remain a string"),
            "{header}: stderr:\n{}",
            String::from_utf8_lossy(&output.stderr),
        );
    }
}

/// The JSON branch keeps string values verbatim, so `"123"` is a valid
/// header value (oracle `_parse_str_as_tuple_list`, no `coerce_value`).
#[test]
fn header_json_string_values_stay_strings() {
    let artifacts = tempfile::tempdir().expect("artifact directory");
    let output = run_dry_profile(
        artifacts.path(),
        &["--header", "{\"X-Num\":\"123\",\"X-Flag\":\"true\"}"],
    );
    assert!(
        output.status.success(),
        "profile failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    let headers = &resolved_input(artifacts.path())["endpoint"]["headers"];
    assert_eq!(headers["X-Num"], "123");
    assert_eq!(headers["X-Flag"], "true");
}

/// The oracle accepts an empty header name (`{'': 'v'}` passes its
/// `dict[str, str]` model; probed — the run proceeds past parsing). The
/// native parse must not refuse it either.
#[test]
fn header_empty_name_is_accepted() {
    let artifacts = tempfile::tempdir().expect("artifact directory");
    let output = run_dry_profile(artifacts.path(), &["--header", ":v"]);
    assert!(
        output.status.success(),
        "profile failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    let headers = &resolved_input(artifacts.path())["endpoint"]["headers"];
    assert_eq!(headers[""], "v");
}

/// `--mlflow-tag` trims both sides, silently drops empty keys, and
/// renders coerced scalars with Python `str()` forms (oracle
/// `_parse_mlflow_tags`).
#[test]
fn mlflow_tag_oracle_forms_render() {
    let artifacts = tempfile::tempdir().expect("artifact directory");
    let output = run_dry_profile(
        artifacts.path(),
        &[
            "--mlflow-tracking-uri",
            "file:///tmp/aiperf-mlflow-pins",
            "--mlflow-tag",
            "b:true,x:none,k: v ,:dropped,i:42",
        ],
    );
    assert!(
        output.status.success(),
        "profile failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    let tags = &resolved_input(artifacts.path())["export"]["mlflow"]["tags"];
    assert_eq!(tags["b"], "True");
    assert_eq!(tags["x"], "None");
    assert_eq!(tags["k"], "v");
    assert_eq!(tags["i"], "42");
    assert!(tags.get("").is_none(), "empty key must be dropped");
}

/// A `{`-prefixed `--mlflow-tag` token is a JSON object whose
/// string values stay strings (no `coerce_value`), so `"true"` is not
/// rendered as Python `True`.
#[test]
fn mlflow_tag_json_token_projects() {
    let artifacts = tempfile::tempdir().expect("artifact directory");
    let output = run_dry_profile(
        artifacts.path(),
        &[
            "--mlflow-tracking-uri",
            "file:///tmp/aiperf-mlflow-pins",
            "--mlflow-tag",
            "{\"a\":\"1\",\"b\":\"abc\",\"c\":\"true\",\"d\":true}",
        ],
    );
    assert!(
        output.status.success(),
        "profile failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    let tags = &resolved_input(artifacts.path())["export"]["mlflow"]["tags"];
    assert_eq!(tags["a"], "1");
    assert_eq!(tags["b"], "abc");
    assert_eq!(tags["c"], "true", "JSON string values are not coerced");
    assert_eq!(tags["d"], "True", "a JSON bool renders with Python str()");
}

#[cfg(unix)]
#[test]
fn authored_artifact_alias_supports_readiness_and_owned_reruns() {
    use std::os::unix::fs::symlink;
    let parent = tempfile::tempdir().unwrap();
    let actual = parent.path().join("actual");
    fs::create_dir(&actual).unwrap();
    let alias = parent.path().join("alias");
    symlink(&actual, &alias).unwrap();
    let artifacts = alias.join("nested/run");
    for _ in 0..2 {
        let output = run_dry_profile(&artifacts, &["--no-gpu-telemetry", "--no-server-metrics"]);
        assert!(
            output.status.success(),
            "stdout={} stderr={}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        let marker: Value = serde_json::from_slice(
            &fs::read(artifacts.join(".aiperf_results_ready.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(
            marker,
            json!({"ready":true,"partial":false,"was_cancelled":false,"terminal_phase":"Succeeded"})
        );
    }
    assert!(
        actual
            .join("nested/run/.aiperf-history/run-0001/aiperf-v2.json")
            .is_file()
    );
}

#[test]
fn invalid_artifact_root_fails_before_benchmark_not_at_readiness() {
    let parent = tempfile::tempdir().unwrap();
    let blocker = parent.path().join("blocker");
    fs::write(&blocker, b"foreign").unwrap();
    let output = run_dry_profile(
        &blocker.join("run"),
        &["--no-gpu-telemetry", "--no-server-metrics"],
    );
    assert!(!output.status.success());
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    // The native parent may reject the root while creating/locking it or
    // inspecting prior artifacts; engine preparation is a later boundary.
    assert!(
        text.contains("create artifact root")
            || text.contains("inspect prior run artifacts")
            || text.contains("results artifact root preflight failed"),
        "{text}"
    );
    assert!(!text.contains("results_ready_marker_failed"), "{text}");
    assert_eq!(fs::read(blocker).unwrap(), b"foreign");
}

#[cfg(target_os = "linux")]
#[test]
fn search_only_artifact_ancestor_supports_native_readiness() {
    use std::os::unix::fs::PermissionsExt;
    use std::os::unix::process::CommandExt;
    let parent = tempfile::tempdir().unwrap();
    let ancestor = parent.path().join("search-only");
    let artifacts = ancestor.join("run");
    fs::create_dir_all(&artifacts).unwrap();
    fs::set_permissions(parent.path(), fs::Permissions::from_mode(0o755)).unwrap();
    fs::set_permissions(&artifacts, fs::Permissions::from_mode(0o777)).unwrap();
    fs::set_permissions(&ancestor, fs::Permissions::from_mode(0o111)).unwrap();
    let mut command =
        dry_profile_command(&artifacts, &["--no-gpu-telemetry", "--no-server-metrics"]);
    // Root bypasses directory-read permissions. Even root-run CI must exercise
    // the real unprivileged native parent and self-spawned engine boundary.
    if unsafe { libc::geteuid() } == 0 {
        command.uid(1000).gid(1000);
    }
    let output = command.output().expect("spawn unprivileged native profile");
    fs::set_permissions(&ancestor, fs::Permissions::from_mode(0o700)).unwrap();
    assert!(
        output.status.success(),
        "stdout={} stderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(artifacts.join(".aiperf_results_ready.json").is_file());
}

/// The oracle's `--goodput` is single-valued and refuses repeat occurrences
/// (probed: "Parameter --goodput specified multiple times"), and native
/// refuses them too rather than collecting them. A single occurrence holding space-separated
/// pairs stays valid.
#[test]
fn goodput_repeat_occurrences_refuse() {
    let artifacts = tempfile::tempdir().expect("artifact directory");
    let output = run_dry_profile(
        artifacts.path(),
        &[
            "--goodput",
            "request_latency:100",
            "--goodput",
            "time_to_first_token:50",
        ],
    );
    assert_eq!(
        output.status.code(),
        Some(2),
        "stdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("single occurrence"),
        "stderr:\n{}",
        String::from_utf8_lossy(&output.stderr),
    );
}

/// The snake-case `allow_empty_content` Config-v2 key authors the
/// resolved endpoint option. The exported `input_config` view carries authored
/// fields only, so an unauthored run prunes the key; the off default itself is
/// pinned by `config_resolution_oracle`'s resolved-dump dispositions.
#[test]
fn allow_empty_content_authors_from_the_snake_case_config_key() {
    let artifacts = tempfile::tempdir().expect("artifact directory");
    let config_dir = tempfile::tempdir().expect("config directory");
    let config = config_dir.path().join("allow-empty.yaml");
    fs::write(
        &config,
        concat!(
            "schemaVersion: \"2.0\"\n",
            "benchmark:\n",
            "  model: mock-model\n",
            "  endpoint:\n",
            "    url: http://localhost:8000\n",
            "    allow_empty_content: true\n",
            "  dataset: {prompts: {isl: 8, osl: 4}}\n",
            "  phases: {type: concurrency, concurrency: 1, requests: 1}\n",
        ),
    )
    .expect("write Config-v2 source");
    let output = run_dry_profile_with_config(&config, artifacts.path(), &[]);
    assert!(
        output.status.success(),
        "profile failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    assert_eq!(
        resolved_input(artifacts.path())["endpoint"]["allow_empty_content"],
        true
    );
}
