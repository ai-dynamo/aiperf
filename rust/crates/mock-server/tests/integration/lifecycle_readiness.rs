// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Lifecycle readiness pins anchored to the pinned oracle (62510dc2b):
//! `--models-ready-delay-seconds` serves an empty
//! model list until the window elapses,
//! `--disable-models-endpoint` returns 404 `{"detail": "Not Found"}` from
//! `/v1/models`, and `--inference-ready-delay-seconds`
//! gates the four inference paths with 503
//! `{"error": "Model not ready: workers still loading weights"}` while other
//! routes stay up (the oracle's `_INFERENCE_PATHS`).

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::process::Command;
use std::time::Duration;

use crate::announced::AnnouncedServer;

#[test]
fn inference_auth_key_is_absent_from_help_and_startup_diagnostics() {
    const MARKER: &str = "MOCK-PRIVATE-KEY-MARKER";
    for args in [vec!["--help"], vec!["--uring"]] {
        let output = Command::new(crate::binary::mock_server_bin())
            .env("MOCK_SERVER_API_KEY", MARKER)
            .args(&args)
            .output()
            .unwrap();
        for bytes in [&output.stdout, &output.stderr] {
            assert!(
                !String::from_utf8_lossy(bytes).contains(MARKER),
                "credential leaked for {args:?}"
            );
        }
        if args == ["--help"] {
            assert!(output.status.success());
            let help = String::from_utf8_lossy(&output.stdout);
            assert!(help.contains("--api-key"));
            assert!(help.contains("MOCK_SERVER_API_KEY"));
        } else {
            assert!(!output.status.success());
            assert!(String::from_utf8_lossy(&output.stderr).contains("--api-key is not supported"));
        }
    }
}

/// Spawn the mock server binary on a port it binds and announces itself.
fn spawn_server(extra_args: &[String]) -> (AnnouncedServer, SocketAddr) {
    let args: Vec<&str> = extra_args.iter().map(String::as_str).collect();
    let server = AnnouncedServer::spawn(&args);
    let addr = server.addr();
    (server, addr)
}

fn http_roundtrip(stream: &mut TcpStream, request: &str) -> std::io::Result<(u16, String)> {
    stream.write_all(request.as_bytes())?;
    let mut raw = String::new();
    stream.take(1 << 20).read_to_string(&mut raw)?;
    let status = raw
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|code| code.parse().ok())
        .unwrap_or(0);
    let body = raw.split("\r\n\r\n").nth(1).unwrap_or("").to_string();
    Ok((status, body))
}

fn http_get(stream: &mut TcpStream, path: &str) -> std::io::Result<(u16, String)> {
    http_roundtrip(
        stream,
        &format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"),
    )
}

fn http_post_json(
    stream: &mut TcpStream,
    path: &str,
    json: &str,
) -> std::io::Result<(u16, String)> {
    http_roundtrip(
        stream,
        &format!(
            "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{json}",
            json.len()
        ),
    )
}

#[test]
fn inference_auth_public_diagnostics_omit_key() {
    const MARKER: &str = "MOCK-PRIVATE-DIAGNOSTIC-MARKER";
    let (_server, addr) = spawn_server(&["--api-key".into(), MARKER.into(), "--fast".into()]);
    for path in ["/", "/health"] {
        let (status, body) = http_get(&mut TcpStream::connect(addr).unwrap(), path).unwrap();
        assert_eq!(status, 200);
        assert!(!body.contains(MARKER), "key leaked through {path}");
        let value: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert!(
            value["config"]
                .as_object()
                .unwrap()
                .get("api_key")
                .is_none()
        );
        assert_eq!(value["config"]["auth_header_name"], "Authorization");
    }
}

#[test]
fn inference_auth_multi_process_children_retain_key() {
    let (_server, addr) = spawn_server(&[
        "--api-key".into(),
        "test-secret".into(),
        "--fast".into(),
        "--processes".into(),
        "2".into(),
        "--workers".into(),
        "1".into(),
    ]);
    // New TCP connections exercise both children behind the round-robin balancer.
    for _ in 0..4 {
        let (status, body) = http_post_json(
            &mut TcpStream::connect(addr).unwrap(),
            "/v1/chat/completions",
            CHAT_BODY,
        )
        .unwrap();
        assert_eq!(status, 401);
        assert_eq!(body, r#"{"error":"Unauthorized"}"#);
    }
    for _ in 0..4 {
        assert_authenticated_chat(addr, "Authorization: Bearer test-secret");
    }
}

#[test]
fn inference_auth_rejects_missing_key() {
    let (_server, addr) = spawn_server(&["--api-key".into(), "test-secret".into()]);
    let (status, body) = http_post_json(
        &mut TcpStream::connect(addr).unwrap(),
        "/v1/chat/completions",
        CHAT_BODY,
    )
    .unwrap();
    assert_eq!(status, 401, "missing key must be rejected: {body}");
    assert_eq!(body, r#"{"error":"Unauthorized"}"#);
}

fn auth_request(addr: SocketAddr, path: &str, headers: &str) -> (u16, String) {
    http_roundtrip(
        &mut TcpStream::connect(addr).unwrap(),
        &format!("GET {path} HTTP/1.1\r\nHost: localhost\r\n{headers}Connection: close\r\n\r\n"),
    )
    .unwrap()
}

#[test]
fn inference_auth_matches_oracle_path_and_header_scope() {
    // Pin 62510dc2b, including paths not registered natively:
    // auth precedes routing, so those paths still reject unauthorized traffic.
    let paths = [
        "/generate",
        "/generate_stream",
        "/rag/api/prompt",
        "/rerank",
        "/v1/audio/transcriptions",
        "/v1/chat/completions",
        "/v1/chat/embeddings",
        "/v1/completions",
        "/v1/custom-multimodal",
        "/v1/embeddings",
        "/v1/image/infer",
        "/v1/images/edits",
        "/v1/images/generations",
        "/v1/infer",
        "/v1/messages",
        "/v1/ranking",
        "/v1/responses",
        "/v1/videos",
        "/v2/rerank",
        "/v1/videos/job/content",
    ];
    let (_server, addr) =
        spawn_server(&["--api-key".into(), "test-secret".into(), "--fast".into()]);
    for path in paths {
        for header in [
            "",
            "Authorization: wrong\r\n",
            "Authorization: bearer test-secret\r\n",
        ] {
            let (status, body) = auth_request(addr, path, header);
            assert_eq!(status, 401, "{path}: {body}");
            assert_eq!(body, r#"{"error":"Unauthorized"}"#);
        }
        for header in [
            "authorization: test-secret\r\n",
            "AUTHORIZATION: Bearer test-secret\r\n",
        ] {
            assert_ne!(auth_request(addr, path, header).0, 401, "{path}");
        }
    }
    for path in [
        "/health",
        "/v1/models",
        "/metrics",
        "/openai/v1/chat/completions",
        "/v1/videos-other",
    ] {
        assert_ne!(auth_request(addr, path, "").0, 401, "unprotected {path}");
    }
    assert_eq!(auth_request(addr, "/health", "").0, 200);
    assert_eq!(auth_request(addr, "/v1/models", "").0, 200);
}

#[test]
fn inference_auth_custom_header_and_disabled_controls() {
    let (_server, addr) = spawn_server(&[
        "--api-key".into(),
        "test-secret".into(),
        "--auth-header-name".into(),
        "X-Test-Key".into(),
    ]);
    let path = "/v1/chat/completions";
    for header in [
        "Authorization: Bearer test-secret\r\n",
        "X-Test-Key: Bearer test-secret\r\n",
    ] {
        assert_eq!(auth_request(addr, path, header).0, 401);
    }
    assert_ne!(
        auth_request(addr, path, "x-test-key: test-secret\r\n").0,
        401
    );
    let (_disabled, disabled_addr) = spawn_server(&["--fast".into()]);
    let (status, body) = http_post_json(
        &mut TcpStream::connect(disabled_addr).unwrap(),
        path,
        CHAT_BODY,
    )
    .unwrap();
    assert_eq!(status, 200, "auth disabled: {body}");
}

#[test]
fn inference_auth_blocking_engine_cannot_bypass_gate() {
    let (_server, addr) = spawn_server(&[
        "--api-key".into(),
        "test-secret".into(),
        "--blocking".into(),
        "--workers".into(),
        "1".into(),
    ]);
    let (status, _) = http_post_json(
        &mut TcpStream::connect(addr).unwrap(),
        "/v1/chat/completions",
        CHAT_BODY,
    )
    .unwrap();
    assert_eq!(status, 401);
    assert_authenticated_chat(addr, "Authorization: Bearer test-secret");
}

fn assert_authenticated_chat(addr: SocketAddr, header: &str) {
    let (status, body) = http_roundtrip(
        &mut TcpStream::connect(addr).unwrap(),
        &format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n{header}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{CHAT_BODY}",
            CHAT_BODY.len()
        ),
    )
    .unwrap();
    assert_eq!(status, 200, "authenticated inference: {body}");
    assert!(
        body.contains("choices"),
        "must reach inference handler: {body}"
    );
}

#[test]
fn inference_auth_valid_credentials_reach_inference() {
    let (_server, addr) =
        spawn_server(&["--api-key".into(), "test-secret".into(), "--fast".into()]);
    assert_authenticated_chat(addr, "Authorization: test-secret");
    assert_authenticated_chat(addr, "Authorization: Bearer test-secret");
    let (_custom, addr) = spawn_server(&[
        "--api-key".into(),
        "test-secret".into(),
        "--fast".into(),
        "--auth-header-name".into(),
        "X-Test-Key".into(),
    ]);
    assert_authenticated_chat(addr, "x-test-key: test-secret");
}

const CHAT_BODY: &str =
    r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"max_tokens":2}"#;

#[test]
fn models_ready_delay_serves_empty_list_then_populated() {
    let (_server, addr) = spawn_server(&["--models-ready-delay-seconds".into(), "1.5".into()]);
    // Within the window: 200 with an EMPTY data array (oracle parity).
    let (status, body) = http_get(&mut TcpStream::connect(addr).unwrap(), "/v1/models").unwrap();
    assert_eq!(status, 200, "in-window status: {body}");
    assert!(
        body.contains(r#""data":[]"#) || body.contains(r#""data": []"#),
        "in-window model list must be empty: {body}"
    );
    // After the window: the advertised list is populated.
    std::thread::sleep(Duration::from_millis(1700));
    let (status, body) = http_get(&mut TcpStream::connect(addr).unwrap(), "/v1/models").unwrap();
    assert_eq!(status, 200, "post-window status: {body}");
    assert!(
        !body.contains(r#""data":[]"#),
        "post-window model list must be populated: {body}"
    );
}

#[test]
fn disable_models_endpoint_returns_404_not_found() {
    let (_server, addr) = spawn_server(&["--disable-models-endpoint".into()]);
    let (status, body) = http_get(&mut TcpStream::connect(addr).unwrap(), "/v1/models").unwrap();
    assert_eq!(status, 404, "disabled models endpoint must 404: {body}");
    assert!(
        body.contains(r#""detail":"Not Found""#) || body.contains(r#""detail": "Not Found""#),
        "the oracle's body is {{\"detail\": \"Not Found\"}}: {body}"
    );
    // Other routes are unaffected (oracle: only /v1/models is gated).
    let (status, _body) = http_get(&mut TcpStream::connect(addr).unwrap(), "/health").unwrap();
    assert_eq!(status, 200, "health must stay up");
}

#[test]
fn inference_ready_delay_gates_inference_paths_with_503_then_serves() {
    let (_server, addr) = spawn_server(&["--inference-ready-delay-seconds".into(), "1.5".into()]);
    // Within the window: every _INFERENCE_PATHS member 503s with the oracle's
    // exact body; /v1/models is NOT gated.
    for path in [
        "/v1/chat/completions",
        "/v1/completions",
        "/v1/embeddings",
        "/v1/messages",
    ] {
        let payload = if path == "/v1/embeddings" {
            r#"{"model":"m","input":"hi"}"#
        } else {
            CHAT_BODY
        };
        let (status, body) =
            http_post_json(&mut TcpStream::connect(addr).unwrap(), path, payload).unwrap();
        assert_eq!(status, 503, "{path} in-window status: {body}");
        assert!(
            body.contains("Model not ready: workers still loading weights"),
            "{path} must carry the oracle's error body: {body}"
        );
    }
    let (status, _body) = http_get(&mut TcpStream::connect(addr).unwrap(), "/v1/models").unwrap();
    assert_eq!(status, 200, "/v1/models is not an inference path");
    // After the window: inference paths serve normally.
    std::thread::sleep(Duration::from_millis(1700));
    let (status, body) = http_post_json(
        &mut TcpStream::connect(addr).unwrap(),
        "/v1/chat/completions",
        CHAT_BODY,
    )
    .unwrap();
    assert_eq!(status, 200, "post-window chat must serve: {body}");
}

/// Without `--reuse-port` the default engine binds one listener without
/// `SO_REUSEPORT`, so a second server given an occupied port fails to start
/// (EADDRINUSE, non-zero exit)
/// instead of joining the port and answering part of the first server's
/// traffic. Windows is excluded because its `SO_REUSEADDR` permits rebinding
/// an occupied port.
#[cfg(unix)]
#[test]
fn default_engine_refuses_an_occupied_port() {
    let first = AnnouncedServer::spawn(&["--fast"]);
    let port = first.addr().port().to_string();
    let mut second = Command::new(crate::binary::mock_server_bin())
        .args([
            "--host",
            "127.0.0.1",
            "--port",
            &port,
            "--no-tokenizer",
            "--fast",
        ])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("spawn second aiperf-mock-server");
    let deadline = std::time::Instant::now() + Duration::from_secs(30);
    let status = loop {
        if let Some(status) = second.try_wait().expect("poll second server") {
            break status;
        }
        if std::time::Instant::now() >= deadline {
            let _ = second.kill();
            let _ = second.wait();
            panic!("a second server kept running on occupied port {port}");
        }
        std::thread::sleep(Duration::from_millis(25));
    };
    let mut stderr = String::new();
    if let Some(mut pipe) = second.stderr.take() {
        let _ = pipe.read_to_string(&mut stderr);
    }
    assert!(
        !status.success(),
        "second bind must fail: {status}: {stderr}"
    );
    assert!(
        stderr.contains("Address already in use"),
        "the failure names the occupied address: {stderr}"
    );
    let (status, _) = http_get(&mut TcpStream::connect(first.addr()).unwrap(), "/health").unwrap();
    assert_eq!(status, 200, "the first server keeps serving");
}

/// `--reuse-port` restores multi-process port sharing on the default engine:
/// a second server started with it on the first one's port binds it too, and
/// both keep running. Killing the first then proves the second really serves
/// that port rather than having exited or bound elsewhere. The first binds
/// `--port 0` so no port is reserved and released in the test; the second is
/// given that explicit port. Linux only, the one platform `--reuse-port`
/// supports.
#[cfg(target_os = "linux")]
#[test]
fn reuse_port_lets_two_default_engine_servers_share_a_port() {
    let mut first = AnnouncedServer::spawn(&["--fast", "--reuse-port"]);
    let port = first.addr().port().to_string();
    let mut command = Command::new(crate::binary::mock_server_bin());
    command.args([
        "--host",
        "127.0.0.1",
        "--port",
        &port,
        "--no-tokenizer",
        "--fast",
        "--reuse-port",
    ]);
    let mut second = AnnouncedServer::spawn_command(command);
    assert_eq!(second.addr(), first.addr(), "both bind the shared port");
    for _ in 0..8 {
        let (status, _) =
            http_get(&mut TcpStream::connect(first.addr()).unwrap(), "/health").unwrap();
        assert_eq!(status, 200);
    }
    assert!(first.is_running(), "the first server stays up");
    assert!(second.is_running(), "the second server stays up");

    first.kill_and_reap();
    let (status, _) = http_get(&mut TcpStream::connect(second.addr()).unwrap(), "/health").unwrap();
    assert_eq!(status, 200, "the second server serves the shared port");
    assert!(second.is_running(), "the second server outlives the first");
}
