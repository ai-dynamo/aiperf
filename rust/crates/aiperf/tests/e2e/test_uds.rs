// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(unix)]

use crate::common;
use common::*;

use std::time::Duration;

use aiperf_mock_server::config::{
    MockServerConfig, WebSocketAgenticScenario, WebSocketMetadataEcho, WebSocketMode,
};
use aiperf_mock_server::{app, build_router};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::UnixStream;

const UDS_REQUESTS: u32 = 6;
const UDS_OSL: usize = 8;
const UDS_CONCURRENCY: u32 = 2;

fn uds_config(socket: &str) -> String {
    format!(
        "schemaVersion: \"2.0\"\n\
         benchmark:\n\
        \x20 model: gpt-4\n\
        \x20 endpoint:\n\
        \x20   url: http://127.0.0.1:1/v1/chat/completions\n\
        \x20   type: chat\n\
        \x20   streaming: true\n\
        \x20   udsPath: {socket}\n\
        \x20   waitForModelTimeout: 0.0\n\
        \x20 dataset:\n\
        \x20   type: synthetic\n\
        \x20   entries: {UDS_REQUESTS}\n\
        \x20   prompts:\n\
        \x20     isl: {{mean: 64, stddev: 0}}\n\
        \x20     osl: {{mean: {UDS_OSL}, stddev: 0}}\n\
        \x20 phases:\n\
        \x20   - name: profiling\n\
        \x20     type: concurrency\n\
        \x20     requests: {UDS_REQUESTS}\n\
        \x20     concurrency: {UDS_CONCURRENCY}\n\
        \x20 gpuTelemetry: {{enabled: false}}\n\
        \x20 serverMetrics: {{enabled: false}}\n\
        \x20 artifacts:\n\
        \x20   raw: true\n\
        \x20   records:\n\
        \x20     - jsonl\n\
        \x20 runtime:\n\
        \x20   ui: none\n"
    )
}

fn websocket_uds_config(socket: &str) -> String {
    websocket_uds_config_with(socket, "")
}

fn websocket_uds_config_with(socket: &str, endpoint_extra: &str) -> String {
    format!(
        "schemaVersion: \"2.0\"\n\
         benchmark:\n\
        \x20 model: gpt-4\n\
        \x20 endpoint:\n\
        \x20   url: ws://127.0.0.1:1/v1/responses\n\
        \x20   type: responses\n\
        \x20   streaming: true\n\
        \x20   udsPath: {socket}\n\
        {endpoint_extra}\
        \x20   waitForModelTimeout: 0.0\n\
        \x20 dataset:\n\
        \x20   type: synthetic\n\
        \x20   entries: 2\n\
        \x20   prompts:\n\
        \x20     isl: 8\n\
        \x20     osl: 1\n\
        \x20 phases:\n\
        \x20   - name: profiling\n\
        \x20     type: concurrency\n\
        \x20     requests: 2\n\
        \x20     concurrency: 1\n\
        \x20 artifacts:\n\
        \x20   raw: true\n\
        \x20   export_outputs_json: true\n\
        \x20   records: [jsonl]\n\
        \x20 gpuTelemetry: {{enabled: false}}\n\
        \x20 serverMetrics: {{enabled: false}}\n\
        \x20 transport:\n\
        \x20   type: websocket\n\
        \x20 runtime:\n\
        \x20   ui: none\n"
    )
}

fn record_content(record: &Value) -> String {
    let mut out = String::new();
    if let Some(responses) = record.get("responses").and_then(Value::as_array) {
        for resp in responses {
            let Some(packets) = resp.get("packets").and_then(Value::as_array) else {
                continue;
            };
            for packet in packets {
                if packet.get("name").and_then(Value::as_str) != Some("data") {
                    continue;
                }
                let Some(raw) = packet.get("value").and_then(Value::as_str) else {
                    continue;
                };
                if raw.trim() == "[DONE]" {
                    continue;
                }
                if let Ok(obj) = serde_json::from_str::<Value>(raw.trim())
                    && let Some(c) = obj
                        .pointer("/choices/0/delta/content")
                        .and_then(Value::as_str)
                {
                    out.push_str(c);
                }
            }
        }
    }
    out
}

#[tokio::test]
async fn endpoint_metrics_inherit_uds_but_not_foreign_tcp_target() {
    let socket = start_uds_mock().await;
    let h = AIPerfHarness::new().await;
    let cfg_file = h.artifact_path().join("uds-metrics.yaml");
    // Derivation appends /metrics to the authored base URL. The mock exposes
    // /metrics, not /v1/chat/completions/metrics; chat lowering adds the API path.
    let config = uds_config(&socket.to_string_lossy())
        .replace("http://127.0.0.1:1/v1/chat/completions", "http://127.0.0.1:1")
        .replace(
            "serverMetrics: {enabled: false}",
            "serverMetrics: {enabled: true, urls: [\"http://127.0.0.1:0/metrics\"], formats: [json, jsonl]}",
        );
    std::fs::write(&cfg_file, config).unwrap();
    let result = h.run(&format!("--config {} --workers-max 1", cfg_file.display()));
    assert!(result.success(), "UDS inference failed: {}", result.stderr);
    let records = result.artifacts.raw_records();
    assert_eq!(records.len(), UDS_REQUESTS as usize);
    assert!(
        records
            .iter()
            .all(|record| extract_timing(record).status == Some(200))
    );
    let metrics = result.artifacts.server_metrics_json();
    let successful = metrics["summary"]["endpoints_successful"]
        .as_array()
        .unwrap();
    assert!(
        successful.contains(&json!("http://127.0.0.1:1/metrics")),
        "derived scrape must use UDS: {metrics}"
    );
    assert!(
        !successful.contains(&json!("http://127.0.0.1:0/metrics")),
        "foreign TCP target must not use UDS: {metrics}"
    );
    let rows = result.artifacts.server_metrics_jsonl();
    assert!(!rows.is_empty());
    assert!(
        rows.iter()
            .all(|row| row["endpoint_url"] == "http://127.0.0.1:1/metrics")
    );
    let _ = std::fs::remove_file(socket);
}

#[tokio::test]
async fn uds_chat_via_aiperf_profile_raw_records() {
    if cfg!(target_os = "macos") {
        return;
    }
    let socket = start_uds_mock().await;
    let socket_str = socket.to_string_lossy().into_owned();

    let h = AIPerfHarness::new().await;
    let cfg_file = h.artifact_path().join("uds.yaml");
    std::fs::write(&cfg_file, uds_config(&socket_str)).expect("write uds config");

    let r = h.run(&format!("--config {}", cfg_file.display()));
    assert!(
        r.success(),
        "uds run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        r.exit_code,
        r.stdout,
        r.stderr
    );

    let records = r.artifacts.raw_records();
    assert_eq!(
        records.len(),
        UDS_REQUESTS as usize,
        "one raw record per request over the Unix socket"
    );
    for (i, rec) in records.iter().enumerate() {
        let timing = extract_timing(rec);
        assert_eq!(
            timing.status,
            Some(200),
            "record {i}: status {:?}",
            timing.status
        );
        assert!(
            !record_content(rec).is_empty(),
            "record {i}: streamed content should be non-empty"
        );
    }
    let _ = std::fs::remove_file(&socket);
}

#[tokio::test]
async fn websocket_profile_uses_uds_for_the_upgrade_carrier() {
    if cfg!(target_os = "macos") {
        return;
    }
    let socket = start_uds_mock_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        websocket_mode: WebSocketMode::TurnSerialized,
        websocket_agentic: true,
        websocket_agentic_scenario: WebSocketAgenticScenario::Text,
        websocket_metadata_echo: Some(WebSocketMetadataEcho::CreatedOnly),
        websocket_content_events: 1,
        ..MockServerConfig::default()
    })
    .await;
    let h = AIPerfHarness::new().await;
    let cfg_file = h.artifact_path().join("websocket-uds.yaml");
    std::fs::write(&cfg_file, websocket_uds_config(&socket.to_string_lossy()))
        .expect("write WebSocket UDS config");

    let r = h.run_timeout(&format!("--config {}", cfg_file.display()), 30);
    assert!(
        r.success(),
        "WebSocket UDS run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        r.exit_code,
        r.stdout,
        r.stderr
    );

    let records = r.artifacts.raw_records();
    assert_eq!(records.len(), 2, "one raw record per WebSocket request");
    for (index, record) in records.iter().enumerate() {
        assert_eq!(
            record["metadata"]["actual_transport_route"], "websocket",
            "record {index} must use WebSocket rather than an HTTP fallback"
        );
        assert!(
            record["error"].is_null(),
            "record {index} should not report a WebSocket error: {record}"
        );
    }
    let outputs = r.artifacts.read_json_file("**/outputs.json");
    assert!(
        outputs["data"]
            .as_array()
            .is_some_and(|rows| rows.iter().any(|row| {
                row["response_text"]
                    .as_str()
                    .is_some_and(|text| !text.is_empty())
            })),
        "completed WebSocket output must be retained: {outputs}"
    );
    let _ = std::fs::remove_file(&socket);
}

#[tokio::test]
async fn websocket_uds_rejects_tls_and_proxy_before_dialing() {
    let h = AIPerfHarness::new().await;
    let cases = [
        (
            "wss-over-uds",
            websocket_uds_config_with("/tmp/aiperf-websocket-uds-unused.sock", "").replace(
                "ws://127.0.0.1:1/v1/responses",
                "WSS://uds-authority.invalid/v1/responses",
            ),
            "WSS over unsupported UDS transport",
        ),
        (
            "proxy-over-uds",
            websocket_uds_config_with(
                "/tmp/aiperf-websocket-uds-unused.sock",
                "    proxy: http://proxy.invalid:8080\n",
            ),
            "proxy with unsupported UDS transport",
        ),
    ];

    for (name, config, expected_error) in cases {
        let cfg_file = h.artifact_path().join(format!("{name}.yaml"));
        std::fs::write(&cfg_file, config).expect("write rejected WebSocket UDS config");
        let result = h.run_timeout(&format!("--config {}", cfg_file.display()), 30);
        assert!(
            !result.success(),
            "{name} unexpectedly succeeded: stdout:\n{}\nstderr:\n{}",
            result.stdout,
            result.stderr
        );
        assert!(
            result.stderr.contains(expected_error),
            "{name} did not fail closed as expected: {}",
            result.stderr
        );
    }

    let cfg_file = h.artifact_path().join("proxy-from-env-over-uds.yaml");
    std::fs::write(
        &cfg_file,
        websocket_uds_config_with(
            "/tmp/aiperf-websocket-uds-unused.sock",
            "    proxyFromEnv: true\n",
        )
        .replace(
            "ws://127.0.0.1:1/v1/responses",
            "ws://uds-authority.invalid/v1/responses",
        ),
    )
    .expect("write ambient-proxy WebSocket UDS config");
    let result = h.run_env(
        &format!("--config {}", cfg_file.display()),
        &[
            ("HTTP_PROXY", "http://proxy.invalid:8080"),
            ("HTTPS_PROXY", ""),
            ("NO_PROXY", ""),
            ("no_proxy", ""),
        ],
    );
    assert!(
        !result.success(),
        "ambient proxy plus UDS unexpectedly succeeded"
    );
    assert!(
        result
            .stderr
            .contains("proxy with unsupported UDS transport"),
        "ambient proxy did not fail closed as expected: {}",
        result.stderr
    );
}

fn temp_socket_path(tag: &str) -> std::path::PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    std::env::temp_dir().join(format!(
        "aiperf-e2e-uds-{tag}-{}-{nanos}.sock",
        std::process::id()
    ))
}

async fn start_uds_mock() -> std::path::PathBuf {
    start_uds_mock_with(MockServerConfig {
        fast: true,
        ..MockServerConfig::default()
    })
    .await
}

async fn start_uds_mock_with(config: MockServerConfig) -> std::path::PathBuf {
    let cfg = config.apply_flags();
    aiperf_mock_server::tokens::load_corpus();

    let path = temp_socket_path("chat");
    let path_str = path.to_str().unwrap().to_owned();

    let serve_path = path_str.clone();
    // A dedicated runtime prevents blocking profile execution from starving UDS.
    std::thread::spawn(move || {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .expect("uds mock runtime");
        rt.block_on(async move {
            let state = app::build_state(cfg).expect("mock-server state builds");
            let router = build_router(state);
            let _ = aiperf_mock_server::listener::serve_router_uds(router, &serve_path).await;
        });
    });

    for _ in 0..200 {
        if path.exists() && UnixStream::connect(&path_str).await.is_ok() {
            return path;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("UDS mock never became reachable at {path_str}");
}

async fn uds_request(
    path: &std::path::Path,
    method: &str,
    target: &str,
    body: Option<&str>,
) -> (String, String, String) {
    let mut stream = UnixStream::connect(path).await.expect("connect UDS");

    let mut req = format!("{method} {target} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n");
    if let Some(b) = body {
        req.push_str("Content-Type: application/json\r\n");
        req.push_str(&format!("Content-Length: {}\r\n", b.len()));
        req.push_str("\r\n");
        req.push_str(b);
    } else {
        req.push_str("\r\n");
    }
    stream.write_all(req.as_bytes()).await.expect("write req");
    stream.flush().await.expect("flush");

    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).await.expect("read resp");
    let text = String::from_utf8_lossy(&raw).into_owned();

    let (head, body) = text.split_once("\r\n\r\n").unwrap_or((text.as_str(), ""));
    let status_line = head.lines().next().unwrap_or("").to_owned();
    (status_line, head.to_owned(), body.to_owned())
}

#[tokio::test]
async fn uds_health_over_unix_socket() {
    let path = start_uds_mock().await;
    let (status, _headers, _body) = uds_request(&path, "GET", "/health", None).await;
    assert!(
        status.starts_with("HTTP/1.1 200"),
        "health status: {status}"
    );
    let _ = std::fs::remove_file(&path);
}

#[tokio::test]
async fn uds_chat_completion_over_unix_socket() {
    let path = start_uds_mock().await;

    let max_tokens = 12;
    let body = json!({
        "model": "gpt-mock",
        "messages": [{"role": "user", "content": "Hello over a unix socket, please respond."}],
        "max_tokens": max_tokens,
        "stream": false,
    })
    .to_string();

    let (status, headers, body) =
        uds_request(&path, "POST", "/v1/chat/completions", Some(&body)).await;

    assert!(
        status.starts_with("HTTP/1.1 200"),
        "chat status: {status}\nheaders:\n{headers}\nbody:\n{body}"
    );

    let resp: Value = serde_json::from_str(&body)
        .unwrap_or_else(|e| panic!("chat body was not JSON ({e}):\n{body}"));

    assert_eq!(
        resp.get("object").and_then(Value::as_str),
        Some("chat.completion"),
        "unexpected object field: {resp}"
    );
    let content = resp
        .pointer("/choices/0/message/content")
        .and_then(Value::as_str)
        .unwrap_or_else(|| panic!("missing choices[0].message.content: {resp}"));
    assert!(!content.is_empty(), "generated content should be non-empty");

    let role = resp
        .pointer("/choices/0/message/role")
        .and_then(Value::as_str);
    assert_eq!(role, Some("assistant"), "assistant role expected: {resp}");

    let completion_tokens = resp
        .pointer("/usage/completion_tokens")
        .and_then(Value::as_u64)
        .unwrap_or_else(|| panic!("missing usage.completion_tokens: {resp}"));
    assert!(
        completion_tokens > 0 && completion_tokens <= max_tokens,
        "completion_tokens {completion_tokens} outside (0, {max_tokens}]: {resp}"
    );

    let finish = resp
        .pointer("/choices/0/finish_reason")
        .and_then(Value::as_str);
    assert!(
        matches!(finish, Some("stop") | Some("length")),
        "unexpected finish_reason {finish:?}: {resp}"
    );

    let _ = std::fs::remove_file(&path);
}
