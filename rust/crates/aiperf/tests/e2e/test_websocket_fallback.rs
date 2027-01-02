// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! WebSocket HTTP/SSE fallback runtime witness: a real upgrade
//! failure (426) must dispatch the fallback POST against the deliberately
//! translated `http(s)://` origin — the same host and port the upgrade went
//! to — never the `http://ws://host…` mangling the authored `ws://` URL
//! produced when it won through the shared prepared endpoint table.

use crate::common;
use common::*;

use std::net::TcpListener as StdTcpListener;
use std::sync::{Arc, Mutex};

struct FallbackFixture {
    port: u16,
    upgrade_heads: Arc<Mutex<Vec<String>>>,
    fallback_heads: Arc<Mutex<Vec<String>>>,
    fallback_bodies: Arc<Mutex<Vec<String>>>,
    runtime: Option<tokio::runtime::Runtime>,
}

impl FallbackFixture {
    /// Answer an upgrade-shaped GET with 426 and any other request with a
    /// minimal valid Responses SSE stream, recording every request head and
    /// each fallback request's body.
    fn start() -> Self {
        let listener = StdTcpListener::bind("127.0.0.1:0").expect("bind fallback fixture");
        let port = listener.local_addr().expect("fixture addr").port();
        listener.set_nonblocking(true).expect("nonblocking");
        let upgrade_heads: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let fallback_heads: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let fallback_bodies: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .expect("fixture runtime");
        runtime.spawn({
            let upgrade_heads = upgrade_heads.clone();
            let fallback_heads = fallback_heads.clone();
            let fallback_bodies = fallback_bodies.clone();
            async move {
                let listener = tokio::net::TcpListener::from_std(listener).expect("adopt");
                loop {
                    let Ok((mut stream, _)) = listener.accept().await else {
                        return;
                    };
                    let upgrade_heads = upgrade_heads.clone();
                    let fallback_heads = fallback_heads.clone();
                    let fallback_bodies = fallback_bodies.clone();
                    tokio::spawn(async move {
                        use tokio::io::{AsyncReadExt, AsyncWriteExt};
                        let mut bytes = Vec::new();
                        let mut chunk = [0u8; 4096];
                        let header_end = loop {
                            let Ok(size) = stream.read(&mut chunk).await else {
                                return;
                            };
                            if size == 0 {
                                return;
                            }
                            bytes.extend_from_slice(&chunk[..size]);
                            if let Some(end) = bytes.windows(4).position(|w| w == b"\r\n\r\n") {
                                break end + 4;
                            }
                            assert!(bytes.len() < 1_048_576);
                        };
                        let head = String::from_utf8_lossy(&bytes[..header_end]).into_owned();
                        let is_upgrade = head.starts_with("GET ")
                            && head
                                .lines()
                                .any(|line| line.len() > 8 && line[..8].eq_ignore_ascii_case("upgrade:") && line[8..].trim().eq_ignore_ascii_case("websocket"));
                        if is_upgrade {
                            upgrade_heads.lock().unwrap().push(head);
                            let _ = stream
                                .write_all(
                                    b"HTTP/1.1 426 Upgrade Required\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                                )
                                .await;
                            let _ = stream.shutdown().await;
                            return;
                        }
                        // Read the exact declared body so the witness can
                        // assert the payload survives the fallback intact.
                        let content_length = head
                            .lines()
                            .find_map(|line| {
                                let (name, value) = line.split_once(':')?;
                                (name.trim().eq_ignore_ascii_case("content-length"))
                                    .then(|| value.trim().parse::<usize>().ok())
                                    .flatten()
                            })
                            .unwrap_or(0);
                        while bytes.len() < header_end + content_length {
                            let Ok(size) = stream.read(&mut chunk).await else {
                                return;
                            };
                            if size == 0 {
                                break;
                            }
                            bytes.extend_from_slice(&chunk[..size]);
                            assert!(bytes.len() < 4 * 1_048_576);
                        }
                        let body =
                            String::from_utf8_lossy(&bytes[header_end..]).into_owned();
                        fallback_heads.lock().unwrap().push(head);
                        fallback_bodies.lock().unwrap().push(body);
                        let frames = [
                            ("response.created", r#"{"type":"response.created","response":{"id":"resp-fallback","object":"response","status":"in_progress","created_at":1,"model":"mock-model"}}"#),
                            ("response.output_text.delta", r#"{"type":"response.output_text.delta","delta":"ok"}"#),
                            ("response.completed", r#"{"type":"response.completed","response":{"id":"resp-fallback","object":"response","status":"completed","model":"mock-model","usage":{"input_tokens":8,"output_tokens":1,"total_tokens":9}}}"#),
                        ];
                        let mut body = String::new();
                        for (event, data) in frames {
                            body.push_str(&format!("event: {event}\ndata: {data}\n\n"));
                        }
                        let _ = stream
                            .write_all(
                                format!(
                                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                                    body.len()
                                )
                                .as_bytes(),
                            )
                            .await;
                        let _ = stream.shutdown().await;
                    });
                }
            }
        });
        for _ in 0..50 {
            if std::net::TcpStream::connect(("127.0.0.1", port)).is_ok() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        Self {
            port,
            upgrade_heads,
            fallback_heads,
            fallback_bodies,
            runtime: Some(runtime),
        }
    }
}

impl Drop for FallbackFixture {
    fn drop(&mut self) {
        if let Some(runtime) = self.runtime.take() {
            runtime.shutdown_background();
        }
    }
}

fn fallback_config(port: u16) -> String {
    fallback_config_with(port, "")
}

/// The ws+http_sse fallback config; `endpoint_extra` appends endpoint-level
/// lines (two-space indented, e.g. proxy policy) and `url_scheme` selects
/// `ws` or `wss`.
fn fallback_config_with(port: u16, endpoint_extra: &str) -> String {
    fallback_config_full(port, "ws", endpoint_extra)
}

fn fallback_config_full(port: u16, url_scheme: &str, endpoint_extra: &str) -> String {
    fallback_config_on("127.0.0.1", port, url_scheme, endpoint_extra)
}

/// The full builder: the authored URL host is a parameter so proxied cells can
/// use a non-loopback name (loopback targets bypass ambient proxies by design).
fn fallback_config_on(host: &str, port: u16, url_scheme: &str, endpoint_extra: &str) -> String {
    format!(
        "schemaVersion: \"2.0\"\n\
         benchmark:\n\
        \x20 model: gpt-4\n\
        \x20 tokenizer: {{name: builtin}}\n\
        \x20 endpoint:\n\
        \x20   url: {url_scheme}://{host}:{port}/v1/responses\n\
        \x20   type: responses\n\
        \x20   streaming: true\n\
        \x20   waitForModelTimeout: 0.0\n\
         {endpoint_extra}\
        \x20 dataset:\n\
        \x20   type: synthetic\n\
        \x20   entries: 1\n\
        \x20   prompts:\n\
        \x20     isl: {{mean: 8, stddev: 0}}\n\
        \x20     osl: {{mean: 1, stddev: 0}}\n\
        \x20 phases:\n\
        \x20   - name: profiling\n\
        \x20     type: concurrency\n\
        \x20     requests: 1\n\
        \x20     concurrency: 1\n\
        \x20 gpuTelemetry: {{enabled: false}}\n\
        \x20 serverMetrics: {{enabled: false}}\n\
        \x20 transport:\n\
        \x20   type: websocket\n\
        \x20   fallback: http_sse\n\
        \x20 artifacts:\n\
        \x20   raw: true\n\
        \x20   records: [jsonl]\n\
        \x20 runtime:\n\
        \x20   ui: none\n"
    )
}

/// A minimal CONNECT proxy: records each CONNECT authority, answers 200, and
/// relays bytes bidirectionally — the tunnel witness for the proxied cells.
/// It forwards every tunnel to ONE fixed target, so the cells can use a
/// non-loopback authored host (loopback targets are never ambient-proxied by
/// design — and would degenerate the cell to direct).
struct ConnectProxy {
    port: u16,
    authorities: Arc<Mutex<Vec<String>>>,
    runtime: Option<tokio::runtime::Runtime>,
}

/// The non-loopback authored host the proxied cells use. Nothing resolves it:
/// a proxied client sends it verbatim as the CONNECT authority.
const CELL_HOST: &str = "benchmark-proxy-cell.test";

impl ConnectProxy {
    fn start_forwarding(fixture_port: u16) -> Self {
        let listener = StdTcpListener::bind("127.0.0.1:0").expect("bind proxy fixture");
        let port = listener.local_addr().expect("proxy addr").port();
        listener.set_nonblocking(true).expect("nonblocking");
        let authorities: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let proxy_authorities = authorities.clone();
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .expect("proxy runtime");
        runtime.spawn(async move {
            let listener = tokio::net::TcpListener::from_std(listener).expect("adopt");
            loop {
                let Ok((mut stream, _)) = listener.accept().await else {
                    return;
                };
                let authorities = proxy_authorities.clone();
                tokio::spawn(async move {
                    use tokio::io::{AsyncReadExt, AsyncWriteExt};
                    let mut bytes = Vec::new();
                    let mut chunk = [0u8; 4096];
                    let header_end = loop {
                        let Ok(size) = stream.read(&mut chunk).await else {
                            return;
                        };
                        if size == 0 {
                            return;
                        }
                        bytes.extend_from_slice(&chunk[..size]);
                        if let Some(end) = bytes.windows(4).position(|w| w == b"\r\n\r\n") {
                            break end + 4;
                        }
                        assert!(bytes.len() < 1_048_576);
                    };
                    let head = String::from_utf8_lossy(&bytes[..header_end]).into_owned();
                    let Some(authority) = head
                        .split_whitespace()
                        .nth(1)
                        .filter(|_| head.starts_with("CONNECT "))
                    else {
                        return;
                    };
                    authorities.lock().unwrap().push(authority.to_string());
                    let Ok(mut target) =
                        tokio::net::TcpStream::connect(("127.0.0.1", fixture_port)).await
                    else {
                        return;
                    };
                    if stream
                        .write_all(b"HTTP/1.1 200 Connection Established\r\n\r\n")
                        .await
                        .is_err()
                    {
                        return;
                    }
                    let _ = tokio::io::copy_bidirectional(&mut stream, &mut target).await;
                });
            }
        });
        for _ in 0..50 {
            if std::net::TcpStream::connect(("127.0.0.1", port)).is_ok() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        Self {
            port,
            authorities,
            runtime: Some(runtime),
        }
    }
}

impl Drop for ConnectProxy {
    fn drop(&mut self) {
        if let Some(runtime) = self.runtime.take() {
            runtime.shutdown_background();
        }
    }
}

/// The proxy environment is stripped bare before each cell sets exactly the
/// variables under test — an inherited corporate proxy must not leak into a
/// cell's decision.
const PROXY_ENV_KEYS: [&str; 8] = [
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "no_proxy",
];

#[tokio::test]
async fn websocket_upgrade_rejection_dispatches_fallback_to_the_translated_origin() {
    let h = AIPerfHarness::new().await;
    let fixture = FallbackFixture::start();
    let config_path = h.artifact_path().join("ws-fallback.yaml");
    std::fs::write(&config_path, fallback_config(fixture.port)).expect("write fallback config");

    let result = h.run(&format!("--config {}", config_path.display()));
    assert!(
        result.success(),
        "fallback run failed:\nstdout:\n{}\nstderr:\n{}",
        result.stdout,
        result.stderr
    );

    let upgrades = fixture.upgrade_heads.lock().unwrap().clone();
    assert_eq!(
        upgrades.len(),
        1,
        "exactly one WebSocket upgrade attempt: {upgrades:?}"
    );
    assert!(
        upgrades[0].starts_with("GET /v1/responses HTTP/1.1"),
        "the upgrade targeted the authored ws path: {}",
        upgrades[0]
    );

    let fallbacks = fixture.fallback_heads.lock().unwrap().clone();
    assert_eq!(
        fallbacks.len(),
        1,
        "exactly one HTTP/SSE fallback dispatch: {fallbacks:?}"
    );
    let head = &fallbacks[0];
    assert!(
        head.starts_with("POST /v1/responses HTTP/1.1"),
        "the fallback POST kept the endpoint path: {head}"
    );
    let host = head
        .lines()
        .find(|line| line.len() > 5 && line[..5].eq_ignore_ascii_case("host:"))
        .expect("fallback POST carries a Host header");
    assert_eq!(
        host.trim().to_ascii_lowercase(),
        format!("host: 127.0.0.1:{}", fixture.port),
        "the fallback POST must reach the translated origin — the same host:port the upgrade used, not host `ws` on port 80: {head}"
    );
    // Body and route metadata survive the fallback intact: the POST body is
    // the authored Responses payload for the configured model, not a
    // degraded reconstruction.
    let bodies = fixture.fallback_bodies.lock().unwrap().clone();
    assert_eq!(bodies.len(), 1, "one fallback body recorded: {bodies:?}");
    let body: serde_json::Value = serde_json::from_str(&bodies[0]).expect("fallback body is JSON");
    assert_eq!(
        body.get("model").and_then(serde_json::Value::as_str),
        Some("gpt-4"),
        "the fallback body carries the configured model: {body}"
    );
    assert!(
        body.get("input").is_some(),
        "the fallback body carries the request input: {body}"
    );
    let records = result.artifacts.raw_records();
    assert_eq!(records.len(), 1);
    assert!(
        records[0].get("error").is_none_or(|e| e.is_null()),
        "fallback request succeeded: {records:?}"
    );
}

/// The fully-empty `:@` marker survives the fallback's textual translation
/// and derives on BOTH the upgrade and the fallback POST.
#[tokio::test]
async fn empty_userinfo_marker_derives_on_upgrade_and_fallback() {
    let h = AIPerfHarness::new().await;
    let fixture = FallbackFixture::start();
    let config_path = h.artifact_path().join("ws-fallback-marker.yaml");
    std::fs::write(
        &config_path,
        fallback_config_with(fixture.port, "").replacen(
            "url: ws://127.0.0.1:",
            "url: ws://:@127.0.0.1:",
            1,
        ),
    )
    .expect("write marker fallback config");

    let result = h.run_env_without(
        &format!("--config {}", config_path.display()),
        &[],
        &PROXY_ENV_KEYS,
    );
    assert!(
        result.success(),
        "marker fallback run failed:\nstdout:\n{}\nstderr:\n{}",
        result.stdout,
        result.stderr
    );
    let upgrades = fixture.upgrade_heads.lock().unwrap().clone();
    assert_eq!(upgrades.len(), 1, "one upgrade attempt: {upgrades:?}");
    let fallbacks = fixture.fallback_heads.lock().unwrap().clone();
    assert_eq!(fallbacks.len(), 1, "one fallback dispatch: {fallbacks:?}");
    for (label, head) in [("upgrade", &upgrades[0]), ("fallback", &fallbacks[0])] {
        let auth = head.lines().find_map(|line| {
            let (name, value) = line.split_once(':')?;
            name.trim()
                .eq_ignore_ascii_case("authorization")
                .then(|| value.trim().to_string())
        });
        assert_eq!(
            auth.as_deref(),
            Some("Basic Og=="),
            "the {label} carries the marker's derived header: {head}"
        );
    }
}

/// Ambient-direct cell: with `proxyFromEnv: true` and a bogus ambient proxy,
/// the loopback target is never proxied — both the upgrade and
/// the fallback reach the fixture directly.
#[tokio::test]
async fn ambient_env_proxy_still_bypasses_loopback_fallback() {
    let h = AIPerfHarness::new().await;
    let fixture = FallbackFixture::start();
    let config_path = h.artifact_path().join("ws-fallback-ambient.yaml");
    std::fs::write(
        &config_path,
        fallback_config_with(fixture.port, "    proxyFromEnv: true\n"),
    )
    .expect("write ambient fallback config");

    let result = h.run_env_without(
        &format!("--config {}", config_path.display()),
        &[("HTTP_PROXY", "http://127.0.0.1:1")],
        &PROXY_ENV_KEYS
            .into_iter()
            .filter(|key| *key != "HTTP_PROXY")
            .collect::<Vec<_>>(),
    );
    assert!(
        result.success(),
        "ambient-direct cell failed:\nstdout:\n{}\nstderr:\n{}",
        result.stdout,
        result.stderr
    );
    assert_eq!(
        fixture.upgrade_heads.lock().unwrap().len(),
        1,
        "the upgrade reached the fixture directly (loopback is never proxied)"
    );
    assert_eq!(
        fixture.fallback_heads.lock().unwrap().len(),
        1,
        "the fallback reached the fixture directly (loopback is never proxied)"
    );
}

/// Homogeneous-proxied cell: ws and its translated http fallback resolve the
/// SAME ambient proxy, so preparation accepts and BOTH the upgrade and the
/// fallback tunnel through it to the fixture's authority.
#[tokio::test]
async fn homogeneous_env_proxy_tunnels_upgrade_and_fallback() {
    let h = AIPerfHarness::new().await;
    let fixture = FallbackFixture::start();
    let proxy = ConnectProxy::start_forwarding(fixture.port);
    let config_path = h.artifact_path().join("ws-fallback-proxied.yaml");
    // A non-loopback authored host: ambient proxy policy applies to it (a
    // loopback target is never ambient-proxied by design — and
    // would degenerate this cell to direct). The proxy fixture forwards every
    // tunnel to the real fixture regardless of the requested authority.
    std::fs::write(
        &config_path,
        fallback_config_on(CELL_HOST, fixture.port, "ws", "    proxyFromEnv: true\n"),
    )
    .expect("write proxied fallback config");

    let proxy_url = format!("http://127.0.0.1:{}", proxy.port);
    let result = h.run_env_without(
        &format!("--config {}", config_path.display()),
        &[("HTTP_PROXY", proxy_url.as_str())],
        &PROXY_ENV_KEYS
            .into_iter()
            .filter(|key| *key != "HTTP_PROXY")
            .collect::<Vec<_>>(),
    );
    assert!(
        result.success(),
        "homogeneous-proxied cell failed:\nstdout:\n{}\nstderr:\n{}",
        result.stdout,
        result.stderr
    );
    let authorities = proxy.authorities.lock().unwrap().clone();
    assert!(
        !authorities.is_empty(),
        "the proxy witnessed at least one CONNECT"
    );
    assert!(
        authorities
            .iter()
            .all(|authority| authority == &format!("{CELL_HOST}:{}", fixture.port)),
        "every CONNECT carried the authored authority: {authorities:?}"
    );
    assert_eq!(
        fixture.upgrade_heads.lock().unwrap().len(),
        1,
        "the upgrade reached the fixture through the tunnel"
    );
    let fallbacks = fixture.fallback_heads.lock().unwrap().clone();
    assert_eq!(
        fallbacks.len(),
        1,
        "the fallback reached the fixture through the tunnel"
    );
    assert!(
        fallbacks[0].starts_with("POST /v1/responses HTTP/1.1"),
        "the tunneled fallback kept the endpoint path: {}",
        fallbacks[0]
    );
}

/// Explicit-proxy cell: an authored `proxy:` applies exactly as written —
/// loopback targets included — and the fallback tunnels like any other
/// request.
#[tokio::test]
async fn explicit_proxy_tunnels_upgrade_and_fallback() {
    let h = AIPerfHarness::new().await;
    let fixture = FallbackFixture::start();
    let proxy = ConnectProxy::start_forwarding(fixture.port);
    let config_path = h.artifact_path().join("ws-fallback-explicit.yaml");
    std::fs::write(
        &config_path,
        fallback_config_with(
            fixture.port,
            &format!("    proxy: http://127.0.0.1:{}\n", proxy.port),
        ),
    )
    .expect("write explicit-proxy fallback config");

    let result = h.run_env_without(
        &format!("--config {}", config_path.display()),
        &[],
        &PROXY_ENV_KEYS,
    );
    assert!(
        result.success(),
        "explicit-proxy cell failed:\nstdout:\n{}\nstderr:\n{}",
        result.stdout,
        result.stderr
    );
    let authorities = proxy.authorities.lock().unwrap().clone();
    assert!(
        !authorities.is_empty()
            && authorities
                .iter()
                .all(|authority| authority == &format!("127.0.0.1:{}", fixture.port)),
        "every CONNECT targeted the fixture's authority: {authorities:?}"
    );
    assert_eq!(
        fixture.fallback_heads.lock().unwrap().len(),
        1,
        "the fallback reached the fixture through the explicit tunnel"
    );
}

/// HTTPS-only ambient routing must reach the selected proxy, rather than
/// refusing preparation because wss incorrectly consulted HTTP_PROXY.
/// A synthetic 407 ends the probe before TLS: this is route/CONNECT proof,
/// not a successful TLS or wss fallback exchange.
#[tokio::test]
async fn wss_uses_https_proxy_with_http_proxy_absent() {
    use std::io::{Read, Write};
    use std::time::{Duration, Instant};

    let h = AIPerfHarness::new().await;
    let listener = StdTcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    listener.set_nonblocking(true).unwrap();
    // aiperf start-up on a loaded 2 vCPU runner can exceed any short fixed
    // wait before the dial, so the probe waits generously and fails promptly
    // once the run has exited without dialing.
    let run_finished = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let proxy_run_finished = std::sync::Arc::clone(&run_finished);
    let proxy = std::thread::spawn(move || {
        let deadline = Instant::now() + Duration::from_secs(300);
        let mut stream = loop {
            // Sample the flag before accepting: a dial that lands between an
            // earlier WouldBlock and the run's exit is still queued, so only an
            // accept trial made after the run finished may conclude "never".
            let run_exited = proxy_run_finished.load(std::sync::atomic::Ordering::SeqCst);
            match listener.accept() {
                Ok((stream, _)) => break stream,
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                    assert!(
                        Instant::now() < deadline && !run_exited,
                        "HTTPS proxy was never dialed"
                    );
                    std::thread::sleep(Duration::from_millis(10));
                }
                Err(error) => panic!("proxy accept: {error}"),
            }
        };
        stream
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let mut head = Vec::new();
        while !head.ends_with(b"\r\n\r\n") {
            let mut byte = [0];
            stream.read_exact(&mut byte).unwrap();
            head.push(byte[0]);
            assert!(head.len() <= 8192);
        }
        stream.write_all(b"HTTP/1.1 407 Proxy Authentication Required\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").unwrap();
        String::from_utf8(head).unwrap()
    });
    let config_path = h.artifact_path().join("wss-https-proxy.yaml");
    std::fs::write(
        &config_path,
        fallback_config_on(CELL_HOST, 443, "wss", "    proxyFromEnv: true\n"),
    )
    .unwrap();
    let proxy_url = format!("http://127.0.0.1:{port}");
    let result = h.run_env_without(
        &format!("--config {}", config_path.display()),
        &[("HTTPS_PROXY", &proxy_url)],
        &PROXY_ENV_KEYS
            .into_iter()
            .filter(|key| *key != "HTTPS_PROXY")
            .collect::<Vec<_>>(),
    );
    run_finished.store(true, std::sync::atomic::Ordering::SeqCst);
    let head = proxy.join().unwrap_or_else(|_| {
        panic!(
            "HTTPS proxy probe failed; aiperf exit {}\nstdout:\n{}\nstderr:\n{}",
            result.exit_code, result.stdout, result.stderr
        )
    });
    assert!(
        head.starts_with(&format!("CONNECT {CELL_HOST}:443 HTTP/1.1\r\n")),
        "{head}"
    );
    assert!(
        !result.stderr.contains("identical proxy decisions"),
        "{}",
        result.stderr
    );
}
