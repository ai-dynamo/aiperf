// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Endpoint URL userinfo on the wire: the oracle's
//! aiohttp stack keeps `Host` free of credentials and derives
//! `Authorization: Basic` from URL userinfo (percent-decoded, including the
//! fully empty `:@` marker the url crate's parser discards), and fails closed
//! before any request bytes when URL credentials meet another credential
//! source. Loopback capture servers record the actual request heads — HTTP/1.1
//! and h2c, the readiness probe, the WebSocket upgrade, and the polling
//! content download's foreign-origin credential boundary.

use crate::common;
use common::*;

use aiperf_mock_server::request::capture::RequestCapture;
use std::io::Write as _;
use std::net::TcpListener as StdTcpListener;
use std::sync::{Arc, Mutex};

/// The request heads and Content-Length-delimited bodies recorded by the capture server.
struct CaptureServer {
    url_base: String,
    port: u16,
    heads: Arc<Mutex<Vec<String>>>,
    bodies: Arc<Mutex<Vec<Vec<u8>>>>,
    runtime: Option<tokio::runtime::Runtime>,
}

impl CaptureServer {
    /// Answer every connection with one minimal non-streaming chat
    /// completion, recording each request head and its declared body.
    fn start() -> Self {
        Self::start_on("127.0.0.1:0")
    }

    /// Like [`start`](Self::start), bound to an explicit loopback address
    /// (e.g. `[::1]:0` for the bracketed-IPv6 cell).
    fn start_on(bind: &str) -> Self {
        Self::start_full(bind, None)
    }

    /// Answer 401 unless the request carries exactly `required_authorization`;
    /// authed requests route GET /v1/models to a models listing (the readiness
    /// probe) and everything else to the chat completion.
    fn start_requiring_auth(required_authorization: &str) -> Self {
        Self::start_full("127.0.0.1:0", Some(required_authorization))
    }

    fn start_full(bind: &str, required_authorization: Option<&str>) -> Self {
        let required_authorization = required_authorization.map(str::to_string);
        let listener = StdTcpListener::bind(bind).expect("bind capture listener");
        let listener_addr = listener.local_addr().expect("capture addr");
        let port = listener_addr.port();
        listener.set_nonblocking(true).expect("nonblocking");
        let heads: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let server_heads = heads.clone();
        let bodies: Arc<Mutex<Vec<Vec<u8>>>> = Arc::new(Mutex::new(Vec::new()));
        let server_bodies = bodies.clone();
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .expect("capture runtime");
        runtime.spawn(async move {
            let listener = tokio::net::TcpListener::from_std(listener).expect("adopt listener");
            loop {
                let Ok((mut stream, _)) = listener.accept().await else {
                    return;
                };
                let heads = server_heads.clone();
                let bodies = server_bodies.clone();
                let required = required_authorization.clone();
                tokio::spawn(async move {
                    let mut bytes = Vec::new();
                    let mut chunk = [0u8; 4096];
                    let header_end = loop {
                        use tokio::io::AsyncReadExt;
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
                    let content_length = header_value(&head, "Content-Length")
                        .map(|value| {
                            value
                                .parse::<usize>()
                                .expect("numeric HTTP Content-Length")
                        })
                        .unwrap_or(0);
                    assert!(
                        content_length <= 8 * 1024 * 1024,
                        "capture body stays within the mock server's 8 MiB bound"
                    );
                    let request_end = header_end + content_length;
                    while bytes.len() < request_end {
                        use tokio::io::AsyncReadExt;
                        let size = stream
                            .read(&mut chunk)
                            .await
                            .expect("read captured request body");
                        assert!(size > 0, "complete declared request body");
                        bytes.extend_from_slice(&chunk[..size]);
                    }
                    let body = bytes[header_end..request_end].to_vec();
                    heads.lock().unwrap().push(head.clone());
                    bodies.lock().unwrap().push(body);
                    use tokio::io::AsyncWriteExt;
                    // The auth gate: 401 unless the request carries exactly the
                    // expected Authorization value.
                    if let Some(required) = required.as_deref() {
                        let carries = header_value(&head, "Authorization").as_deref()
                            == Some(required);
                        if !carries {
                            let _ = stream
                                .write_all(
                                    b"HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                                )
                                .await;
                            let _ = stream.shutdown().await;
                            return;
                        }
                    }
                    let body: &str = if head.starts_with("GET /v1/models") {
                        r#"{"object":"list","data":[{"id":"mock-model","object":"model"}]}"#
                    } else {
                        r#"{"id":"cap","object":"chat.completion","model":"mock-model","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}"#
                    };
                    let _ = stream
                        .write_all(
                            format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                                body.len()
                            )
                            .as_bytes(),
                        )
                        .await;
                    let _ = stream.shutdown().await;
                });
            }
        });
        // Wait for the listener to accept (poll the bound address).
        for _ in 0..50 {
            if std::net::TcpStream::connect(listener_addr).is_ok() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        Self {
            url_base: match listener_addr {
                std::net::SocketAddr::V4(addr) => format!("{}:{}", addr.ip(), addr.port()),
                std::net::SocketAddr::V6(addr) => format!("[{}]:{}", addr.ip(), addr.port()),
            },
            port,
            heads,
            bodies,
            runtime: Some(runtime),
        }
    }

    fn recorded_heads(&self) -> Vec<String> {
        self.heads.lock().unwrap().clone()
    }

    fn recorded_bodies(&self) -> Vec<Vec<u8>> {
        self.bodies.lock().unwrap().clone()
    }
}

impl Drop for CaptureServer {
    fn drop(&mut self) {
        if let Some(runtime) = self.runtime.take() {
            runtime.shutdown_background();
        }
        let _ = std::io::stdout().flush();
    }
}

fn profile_args(url: &str, extra: &str) -> String {
    format!(
        "--model mock-model --tokenizer builtin --url {url} --endpoint-type chat \
         --request-count 1 --concurrency 1 --workers-max 1 --isl 8 --osl 1 \
         --wait-for-model-timeout 0 --no-server-metrics --no-gpu-telemetry \
         --ui none {extra}"
    )
}

/// The named header's VALUE, trimmed for comparison. The header NAME matches
/// case-insensitively (RFC 9110 field names are case-insensitive; hyper emits
/// HTTP/1.1 names in lowercase); the VALUE is returned byte-exactly — Base64
/// credentials are case-sensitive, so lowercasing the value would corrupt the
/// comparison.
fn header_value(head: &str, name: &str) -> Option<String> {
    head.lines().find_map(|line| {
        let (key, value) = line.split_once(':')?;
        key.trim()
            .eq_ignore_ascii_case(name)
            .then(|| value.trim().to_string())
    })
}

#[tokio::test]
async fn empty_api_key_preserves_wire_credential_selection() {
    for (userinfo, extra, expected) in [
        ("", "--api-key ''", None),
        (
            "",
            "--api-key '' --header 'Authorization:Custom fixture'",
            Some("Custom fixture"),
        ),
        ("user:pass@", "--api-key ''", Some("Basic dXNlcjpwYXNz")),
        ("", "--api-key fixture-key", Some("Bearer fixture-key")),
        ("", "--api-key ' '", Some("Bearer")),
    ] {
        let h = AIPerfHarness::new().await;
        let server = CaptureServer::start();
        let result = h.run(&profile_args(
            &format!("http://{userinfo}{}", server.url_base),
            &format!("{extra} --export-level raw"),
        ));
        assert!(
            result.success(),
            "credential-selection cell {extra:?} / {userinfo:?} failed: {}",
            result.stderr
        );
        let heads = server.recorded_heads();
        assert_eq!(heads.len(), 1);
        assert_eq!(
            header_value(&heads[0], "Authorization").as_deref(),
            expected
        );
        if extra == "--api-key ' '" {
            let value = heads[0].lines().find_map(|line| {
                let (name, value) = line.split_once(':')?;
                name.eq_ignore_ascii_case("Authorization")
                    .then(|| value.trim_start())
            });
            assert_eq!(
                value,
                Some("Bearer  "),
                "whitespace key bytes must reach the wire"
            );
        }
        let records = result.artifacts.raw_records();
        assert_eq!(records.len(), 1);
        let raw = serde_json::to_string(&records[0]).expect("serialize raw credential fixture");
        for credential in ["Custom fixture", "dXNlcjpwYXNz", "fixture-key", "user:pass"] {
            assert!(
                !raw.contains(credential),
                "raw record exposes credential fixture"
            );
        }
    }
}

#[tokio::test]
async fn url_userinfo_derives_basic_auth_and_stays_out_of_host() {
    let h = AIPerfHarness::new().await;
    let server = CaptureServer::start();
    let result = h.run(&profile_args(
        &format!("http://user:pass@{}", server.url_base),
        "",
    ));
    assert!(result.success(), "userinfo run failed: {}", result.stderr);
    let heads = server.recorded_heads();
    assert_eq!(heads.len(), 1, "exactly one request: {heads:?}");
    let head = &heads[0];
    assert_eq!(
        header_value(head, "Host"),
        Some(format!("127.0.0.1:{}", server.port)),
        "Host must be host:port only: {head}"
    );
    assert_eq!(
        header_value(head, "Authorization"),
        Some("Basic dXNlcjpwYXNz".to_string()),
        "oracle-derived Basic header: {head}"
    );
    assert!(
        !head.contains("user:pass"),
        "no credential bytes outside Authorization: {head}"
    );
}

#[tokio::test]
async fn fully_empty_userinfo_marker_derives_basic_colon() {
    let h = AIPerfHarness::new().await;
    let server = CaptureServer::start();
    let result = h.run(&profile_args(&format!("http://:@{}", server.url_base), ""));
    assert!(
        result.success(),
        "empty-marker run failed: {}",
        result.stderr
    );
    let heads = server.recorded_heads();
    assert_eq!(heads.len(), 1, "exactly one request: {heads:?}");
    let head = &heads[0];
    assert_eq!(
        header_value(head, "Host"),
        Some(format!("127.0.0.1:{}", server.port)),
        "Host must be host:port only: {head}"
    );
    assert_eq!(
        header_value(head, "Authorization"),
        Some("Basic Og==".to_string()),
        "the fully empty marker survives to Basic `:`: {head}"
    );
}

#[tokio::test]
async fn percent_encoded_userinfo_is_decoded_before_basic() {
    let h = AIPerfHarness::new().await;
    let server = CaptureServer::start();
    let result = h.run(&profile_args(
        &format!("http://user%40corp:p%3Ass@{}", server.url_base),
        "",
    ));
    assert!(result.success(), "percent run failed: {}", result.stderr);
    let heads = server.recorded_heads();
    assert_eq!(heads.len(), 1);
    assert_eq!(
        header_value(&heads[0], "Authorization"),
        Some("Basic dXNlckBjb3JwOnA6c3M=".to_string()),
        "percent-decoded userinfo like the oracle: {}",
        heads[0]
    );
}

/// The unquoter's flush-on-literal rule end to end: a literal byte after a
/// pending incomplete escape run emits the run's SOURCE text (yarl), so the
/// userinfo survives literally — including the false-rejection shape, where a
/// pending `%E2` would otherwise merge across the literal into a phantom `€`
/// and fail the latin-1 boundary pre-wire (live-witnessed on the oracle).
#[tokio::test]
async fn pending_escape_flushes_at_a_literal_byte_preserving_userinfo() {
    let h = AIPerfHarness::new().await;
    let server = CaptureServer::start();
    for (userinfo, expected) in [
        ("u%C3x%A9:p", "Basic dSVDM3glQTk6cA=="),
        ("u%E2x%82%AC:p", "Basic dSVFMnglODIlQUM6cA=="),
    ] {
        let result = h.run(&profile_args(
            &format!("http://{userinfo}@{}", server.url_base),
            "",
        ));
        assert!(
            result.success(),
            "flush-on-literal run {userinfo} failed: {}",
            result.stderr
        );
        let heads = server.recorded_heads();
        let head = heads.last().expect("one request per run");
        assert_eq!(
            header_value(head, "Authorization"),
            Some(expected.to_string()),
            "the oracle's literal-preserving derivation for {userinfo}: {head}"
        );
    }
    assert_eq!(server.recorded_heads().len(), 2, "one request per run");
}

/// The readiness regression, witnessed end to end: a
/// readiness-gated run against an auth-required server (401 without the
/// derived Basic) must authenticate the readiness probe AND the profile
/// requests from the URL's userinfo.
#[tokio::test]
async fn readiness_probe_carries_the_derived_basic_header() {
    let h = AIPerfHarness::new().await;
    let server = CaptureServer::start_requiring_auth("Basic dXNlcjpwYXNz");
    let result = h.run(&format!(
        "--model mock-model --tokenizer builtin --url http://user:pass@{} --endpoint-type chat \
         --request-count 1 --concurrency 1 --workers-max 1 --isl 8 --osl 1 \
         --wait-for-model-timeout 30 --no-server-metrics --no-gpu-telemetry --ui none",
        server.url_base
    ));
    assert!(
        result.success(),
        "readiness-gated run against the auth-required server failed: {}",
        result.stderr
    );
    let heads = server.recorded_heads();
    assert!(
        heads.len() >= 2,
        "the readiness probe plus the profile request: {heads:?}"
    );
    // The CLI's default readiness mode is the inference probe (a bare
    // inference POST without the run's correlation headers); models mode is
    // the GET. Either way the FIRST request is the probe and the LAST is the
    // profiled dispatch.
    let probe = &heads[0];
    let probe_is_readiness = probe.starts_with("GET /v1/models")
        || (probe.starts_with("POST ") && header_value(probe, "X-Request-ID").is_none());
    assert!(
        probe_is_readiness,
        "the first request is the readiness probe (models GET or bare inference POST): {heads:?}"
    );
    assert!(
        header_value(&heads[heads.len() - 1], "X-Request-ID").is_some(),
        "the last request is the profiled dispatch: {heads:?}"
    );
    for head in &heads {
        assert_eq!(
            header_value(head, "Authorization").as_deref(),
            Some("Basic dXNlcjpwYXNz"),
            "every request — readiness included — carries the derived header: {head}"
        );
    }
}

/// The primary WebSocket path is outside the HTTP binding seam; with
/// format_headers validate-only, the upgrade must still carry the
/// URL-derived Basic header (native correctness — the oracle registers no
/// websocket transport). A real handshake server records the upgrade head;
/// tungstenite keeps userinfo out of `Host` itself
/// (tungstenite-0.26 client.rs:225-237), so the header is the whole claim.
#[tokio::test]
// The handshake callback's Err type is tungstenite's own ErrorResponse; the
// signature is its contract.
#[allow(clippy::result_large_err)]
async fn websocket_upgrade_carries_the_url_derived_basic_header() {
    let h = AIPerfHarness::new().await;
    let recorded: Arc<Mutex<Vec<Option<String>>>> = Arc::new(Mutex::new(Vec::new()));
    let listener = StdTcpListener::bind("127.0.0.1:0").expect("bind ws auth fixture");
    let port = listener.local_addr().expect("ws fixture addr").port();
    listener.set_nonblocking(true).expect("nonblocking");
    let server_recorded = recorded.clone();
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .expect("ws fixture runtime");
    runtime.spawn(async move {
        let listener = tokio::net::TcpListener::from_std(listener).expect("adopt listener");
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                return;
            };
            let recorded = server_recorded.clone();
            tokio::spawn(async move {
                let sink = recorded.clone();
                let callback = move |request: &tokio_tungstenite::tungstenite::handshake::server::Request,
                                     response: tokio_tungstenite::tungstenite::handshake::server::Response| {
                    sink.lock().unwrap().push(
                        request
                            .headers()
                            .get("authorization")
                            .and_then(|value| value.to_str().ok().map(str::to_string)),
                    );
                    Ok(response)
                };
                if let Ok(mut socket) = tokio_tungstenite::accept_hdr_async(stream, callback).await
                {
                    // Hold briefly so the client observes the completed
                    // upgrade; the witness lives in the recorded head, so the
                    // conversation's outcome is irrelevant.
                    use futures::StreamExt as _;
                    let _ = tokio::time::timeout(
                        std::time::Duration::from_millis(500),
                        socket.next(),
                    )
                    .await;
                }
            });
        }
    });
    for _ in 0..50 {
        if std::net::TcpStream::connect(("127.0.0.1", port)).is_ok() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }

    let config_path = h.artifact_path().join("ws-userinfo.yaml");
    std::fs::write(
        &config_path,
        format!(
            "schemaVersion: \"2.0\"\n\
             benchmark:\n\
            \x20 model: mock-model\n\
            \x20 tokenizer: {{name: builtin}}\n\
            \x20 endpoint:\n\
            \x20   url: ws://user:pass@127.0.0.1:{port}/mock/websocket/turns\n\
            \x20   type: responses\n\
            \x20   streaming: true\n\
            \x20   timeout: 1.0\n\
            \x20   waitForModelTimeout: 0.0\n\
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
            \x20 runtime:\n\
            \x20   ui: none\n"
        ),
    )
    .expect("write ws userinfo config");
    // The fixture completes the upgrade and then idles, so the run itself
    // fails post-upgrade — the witness is the upgrade head, not the outcome.
    let _ = h.run(&format!(
        "--config {} --tokenizer builtin",
        config_path.display()
    ));

    let upgrades = recorded.lock().unwrap().clone();
    assert!(
        !upgrades.is_empty(),
        "the upgrade reached the handshake server"
    );
    for upgrade in &upgrades {
        assert_eq!(
            upgrade.as_deref(),
            Some("Basic dXNlcjpwYXNz"),
            "every ws upgrade carries the URL-derived Basic header"
        );
    }
    runtime.shutdown_background();
}

#[tokio::test]
async fn userinfo_plus_api_key_fails_closed_before_the_wire() {
    let h = AIPerfHarness::new().await;
    let server = CaptureServer::start();
    let result = h.run(&profile_args(
        &format!("http://user:pass@{}", server.url_base),
        "--api-key sk-conflicting",
    ));
    assert!(
        !result.success(),
        "conflicting credential sources must fail closed"
    );
    assert!(
        result
            .stderr
            .contains("Cannot combine AUTHORIZATION header"),
        "oracle's conflict message: {}",
        result.stderr
    );
    assert!(
        server.recorded_heads().is_empty(),
        "no request bytes may leave the client: {:?}",
        server.recorded_heads()
    );
}

/// A Config-v2 file run (the prepared/planned authoring path, as opposed to
/// CLI flags) derives the same Basic header and keeps userinfo out of Host.
#[tokio::test]
async fn config_file_userinfo_derives_basic_and_stays_out_of_host() {
    let h = AIPerfHarness::new().await;
    let server = CaptureServer::start();
    let config_path = h.artifact_path().join("userinfo.yaml");
    std::fs::write(
        &config_path,
        format!(
            "schemaVersion: \"2.0\"\n\
             benchmark:\n\
            \x20 model: mock-model\n\
            \x20 tokenizer: {{name: builtin}}\n\
            \x20 endpoint:\n\
            \x20   url: http://user:pass@{}\n\
            \x20   type: chat\n\
            \x20   streaming: false\n\
            \x20   waitForModelTimeout: 0.0\n\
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
            \x20 runtime:\n\
            \x20   ui: none\n",
            server.url_base
        ),
    )
    .expect("write userinfo config");

    let result = h.run(&format!(
        "--config {} --tokenizer builtin",
        config_path.display()
    ));
    assert!(
        result.success(),
        "config-file userinfo run failed: {}",
        result.stderr
    );
    let heads = server.recorded_heads();
    assert_eq!(heads.len(), 1, "exactly one request: {heads:?}");
    let head = &heads[0];
    assert_eq!(
        header_value(head, "Host"),
        Some(server.url_base.clone()),
        "Host must be host:port only: {head}"
    );
    assert_eq!(
        header_value(head, "Authorization"),
        Some("Basic dXNlcjpwYXNz".to_string()),
        "config-file run derives the same Basic header: {head}"
    );
}

/// A DNS-name URL keeps its name in Host (no resolution into the header) and
/// still derives Basic auth from the userinfo.
#[tokio::test]
async fn dns_name_userinfo_derives_basic_and_keeps_the_name_in_host() {
    let h = AIPerfHarness::new().await;
    let server = CaptureServer::start();
    let result = h.run(&profile_args(
        &format!("http://user:pass@localhost:{}", server.port),
        "",
    ));
    assert!(
        result.success(),
        "dns-name userinfo run failed: {}",
        result.stderr
    );
    let heads = server.recorded_heads();
    assert_eq!(heads.len(), 1, "exactly one request: {heads:?}");
    let head = &heads[0];
    assert_eq!(
        header_value(head, "Host"),
        Some(format!("localhost:{}", server.port)),
        "Host keeps the authored DNS name: {head}"
    );
    assert_eq!(
        header_value(head, "Authorization"),
        Some("Basic dXNlcjpwYXNz".to_string()),
        "oracle-derived Basic header: {head}"
    );
    assert!(
        !head.contains("user:pass"),
        "no credential bytes outside Authorization: {head}"
    );
}

/// A bracketed-IPv6 URL keeps its brackets in Host and derives Basic auth.
///
/// Explicitly `#[ignore]`d on-demand cell: it needs a target whose IPv6
/// loopback actually binds (`bind [::1]:0`), and an environment early-return
/// reads as a pass in libtest's accounting (a skip
/// must be an explicit marker, never a silent return). Execute it on such a
/// target with
/// `cargo test --locked -p aiperf --test e2e -- --ignored --nocapture --exact
/// e2e::test_url_userinfo::bracketed_ipv6_userinfo_derives_basic_and_keeps_brackets_in_host`.
/// With `AIPERF_E2E_PROOF_DIR` and `AIPERF_E2E_PROOF_SOURCE_REVISION` set by
/// the runner, `retain_proof` preserves a credential-redacted diagnostic view
/// of the actual request line, headers, and Content-Length-delimited body beside
/// both executable hashes. The `--nocapture` stream also carries a sanitized
/// raw-head witness. Retention occurs only after native CLI success and all
/// method, target, host, authorization, and body assertions pass; an earlier
/// failure can leave no retained proof. The parse-level coverage is always-on:
/// the derivation over `[::1]` authorities
/// is unit-pinned in `aiperf_core::transport_sdk::url_auth`
/// (`https://u:p@[::1]:443/v1` → `Basic dTpw`), and the executed cells pin the
/// address-family-agnostic Host purity and derivation behavior.
#[ignore = "needs a target with working IPv6 loopback; on-demand cell (see doc comment)"]
#[tokio::test]
async fn bracketed_ipv6_userinfo_derives_basic_and_keeps_brackets_in_host() {
    let h = AIPerfHarness::new().await;
    let server = CaptureServer::start_on("[::1]:0");
    let result = h.run(&profile_args(
        &format!("http://user:pass@{}", server.url_base),
        "",
    ));
    assert!(
        result.success(),
        "bracketed-IPv6 userinfo run failed: {}",
        result.stderr
    );
    let heads = server.recorded_heads();
    assert_eq!(heads.len(), 1, "exactly one request: {heads:?}");
    let head = &heads[0];
    let bodies = server.recorded_bodies();
    assert_eq!(bodies.len(), 1, "exactly one captured body");
    let body = &bodies[0];
    let (request_line, raw_headers) = head.split_once("\r\n").expect("HTTP/1.1 head");
    let mut request_parts = request_line.split(' ');
    let method = request_parts.next().expect("request method").to_owned();
    let request_target = request_parts.next().expect("request target").to_owned();
    assert_eq!(method, "POST", "native CLI request method");
    assert_eq!(
        request_target, "/v1/chat/completions",
        "native CLI request target"
    );
    assert_eq!(request_parts.next(), Some("HTTP/1.1"));
    assert_eq!(request_parts.next(), None, "three request-line fields");
    assert_eq!(
        header_value(head, "Host"),
        Some(server.url_base.clone()),
        "Host keeps the bracketed IPv6 authority: {head}"
    );
    assert_eq!(
        header_value(head, "Authorization"),
        Some("Basic dXNlcjpwYXNz".to_string()),
        "oracle-derived Basic header: {head}"
    );
    assert!(
        !head.contains("user:pass"),
        "no credential canary outside the separately derived Authorization: {head}"
    );
    let content_length = header_value(head, "Content-Length")
        .expect("request Content-Length")
        .parse::<usize>()
        .expect("numeric request Content-Length");
    assert_eq!(content_length, body.len(), "complete captured body");
    assert!(!body.is_empty(), "the chat request carries a real body");
    let body_json: serde_json::Value =
        serde_json::from_slice(body).expect("chat request body JSON");
    assert_eq!(body_json["model"], "mock-model");
    assert!(
        body_json["messages"]
            .as_array()
            .is_some_and(|messages| !messages.is_empty()),
        "chat request includes its synthetic message"
    );
    let capture = RequestCapture {
        method,
        route: request_target,
        headers: raw_headers
            .lines()
            .filter(|line| !line.is_empty())
            .map(|line| {
                let (name, value) = line.split_once(':').expect("header field");
                (name.to_owned(), value.trim().as_bytes().to_vec())
            })
            .collect(),
        body: body.clone(),
        received_at: std::time::Instant::now(),
    };
    let sanitized_head = head
        .lines()
        .map(|line| match line.split_once(':') {
            Some((name, _)) if name.eq_ignore_ascii_case("Authorization") => {
                format!("{name}: [redacted]")
            }
            _ => line.to_owned(),
        })
        .collect::<Vec<_>>()
        .join("\n");
    assert!(!sanitized_head.contains("dXNlcjpwYXNz"));
    eprintln!("AIPERF_IPV6_USERINFO_WIRE_PASS raw-head-sanitized:\n{sanitized_head}");
    result.retain_proof(
        "e2e::test_url_userinfo::bracketed_ipv6_userinfo_derives_basic_and_keeps_brackets_in_host",
        "ipv6-loopback-canary",
        serde_json::json!({
            "credential_fixture": "synthetic-canary-only",
            "witness": "actual request line, headers, and body; sensitive fields redacted by proof capture",
            "request_body": "captured through the declared Content-Length and checked against the actual byte count"
        }),
        &[("raw-loopback-request", vec![capture])],
    );
}

/// An h2c (cleartext HTTP/2 prior-knowledge) run carries the derived Basic
/// header and an :authority free of userinfo.
#[tokio::test]
async fn http2_userinfo_derives_basic_and_keeps_userinfo_out_of_authority() {
    let h = AIPerfHarness::new().await;
    let server = H2CaptureServer::start();
    let config_path = h.artifact_path().join("userinfo-h2.yaml");
    std::fs::write(
        &config_path,
        format!(
            "schemaVersion: \"2.0\"\n\
             benchmark:\n\
            \x20 model: mock-model\n\
            \x20 tokenizer: {{name: builtin}}\n\
            \x20 endpoint:\n\
            \x20   url: http://user:pass@127.0.0.1:{}\n\
            \x20   type: chat\n\
            \x20   streaming: false\n\
            \x20   http2: true\n\
            \x20   waitForModelTimeout: 0.0\n\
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
            \x20 runtime:\n\
            \x20   ui: none\n",
            server.port
        ),
    )
    .expect("write h2 userinfo config");

    let result = h.run(&format!(
        "--config {} --tokenizer builtin",
        config_path.display()
    ));
    assert!(
        result.success(),
        "h2 userinfo run failed: {}",
        result.stderr
    );
    let requests = server.recorded_requests();
    assert_eq!(requests.len(), 1, "exactly one request: {requests:?}");
    let (authority, authorization) = &requests[0];
    // hyper's h2 client emits the :authority pseudo-header only when the
    // request URI carries an authority component (h2-0.4.16
    // frame/headers.rs:597-600); this client sends a path-only URI plus the
    // explicit `host` header, which h2 permits as the authority equivalent
    // (RFC 9113 §8.2.2). Either surface is the wire authority — both must be
    // free of userinfo.
    let effective_authority = authority
        .clone()
        .expect("h2 request carries a host header (the client always sets it)");
    assert_eq!(
        effective_authority,
        format!("127.0.0.1:{}", server.port),
        "the wire authority must be host:port only: {requests:?}"
    );
    assert!(
        !effective_authority.contains('@') && !effective_authority.contains("user"),
        "no userinfo in the h2 authority surface: {requests:?}"
    );
    assert_eq!(
        authorization.as_deref(),
        Some("Basic dXNlcjpwYXNz"),
        "the h2 HEADERS frame carries the derived Basic value: {requests:?}"
    );
}

/// Control: a URL without userinfo sends no Authorization header at all.
#[tokio::test]
async fn no_userinfo_sends_no_authorization_header() {
    let h = AIPerfHarness::new().await;
    let server = CaptureServer::start();
    let result = h.run(&profile_args(&format!("http://{}", server.url_base), ""));
    assert!(result.success(), "control run failed: {}", result.stderr);
    let heads = server.recorded_heads();
    assert_eq!(heads.len(), 1, "exactly one request: {heads:?}");
    assert_eq!(
        header_value(&heads[0], "Authorization"),
        None,
        "no userinfo must mean no Authorization header: {}",
        heads[0]
    );
}

/// The dataset `extra_headers` merge seam refuses an authored Authorization
/// over URL credentials before any request bytes leave the client
/// (silent-override probe, closed at every materializer seam).
#[tokio::test]
async fn extra_headers_authorization_over_userinfo_fails_closed_before_the_wire() {
    let h = AIPerfHarness::new().await;
    let server = CaptureServer::start();
    let input_path = h.artifact_path().join("extra-headers.jsonl");
    std::fs::write(
        &input_path,
        "{\"text\":\"hello\",\"extra_headers\":{\"Authorization\":\"Bearer sk-override\"}}\n",
    )
    .expect("write input file");
    // File datasets reject synthetic shaping flags (--isl/--osl), so this
    // cell spells the profile args without them.
    let result = h.run(&format!(
        "--model mock-model --tokenizer builtin --url http://user:pass@{}          --endpoint-type chat --request-count 1 --concurrency 1 --workers-max 1          --wait-for-model-timeout 0 --no-server-metrics --no-gpu-telemetry          --ui none --input-file {} --custom-dataset-type single_turn",
        server.url_base,
        input_path.display()
    ));
    assert!(
        !result.success(),
        "authored Authorization over URL credentials must fail closed"
    );
    // The refusal fires at materialization (execution phase), whose error
    // projection runs the fail-closed error-detail redactor: it sees the
    // message's bare `AUTHORIZATION` as a sensitive header name and consumes
    // the continuation (`redact_error_detail` → `secret_field_spans`), so the
    // run-level display shows `Cannot combine AUTHORIZATION <redacted>`. The
    // full oracle message is byte-pinned in the url_auth unit table, and the
    // config-level conflict path (the api_key test above) displays it whole.
    assert!(
        result.output().contains("Cannot combine AUTHORIZATION"),
        "oracle's conflict diagnostic: {}",
        result.output()
    );
    assert!(
        server.recorded_heads().is_empty(),
        "no request bytes may leave the client: {:?}",
        server.recorded_heads()
    );
}

/// Credential material never reaches logs or artifacts: the wire carries it
/// (that's the feature), but every diagnostic and artifact surface redacts
/// the header and never echoes the userinfo.
#[tokio::test]
async fn userinfo_credentials_stay_out_of_logs_and_artifacts() {
    let h = AIPerfHarness::new().await;
    let server = CaptureServer::start();
    let result = h.run(&profile_args(
        &format!("http://user:pass@{}", server.url_base),
        "--export-level raw",
    ));
    assert!(result.success(), "userinfo run failed: {}", result.stderr);
    assert_eq!(
        server.recorded_heads().len(),
        1,
        "the request itself carried the credentials"
    );

    // Every artifact file plus the process output streams must be free of
    // the raw credential text and its derived Basic value.
    let forbidden = ["user:pass", "dXNlcjpwYXNz"];
    for stream in [("stdout", &result.stdout), ("stderr", &result.stderr)] {
        for needle in forbidden {
            assert!(
                !stream.1.contains(needle),
                "{} leaks credential material {needle:?}",
                stream.0
            );
        }
    }
    let mut stack = vec![result.artifacts.dir.clone()];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir).expect("list artifact dir") {
            let path = entry.expect("artifact entry").path();
            if path.is_dir() {
                stack.push(path);
                continue;
            }
            let bytes = std::fs::read(&path).expect("read artifact file");
            let text = String::from_utf8_lossy(&bytes);
            for needle in forbidden {
                assert!(
                    !text.contains(needle),
                    "artifact {} leaks credential material {needle:?}",
                    path.display()
                );
            }
        }
    }

    // The same scan at -vv (extra-verbose): the debug-level dispatch line
    // redacts userinfo (the oracle logs it at debug; this
    // client is deliberately stricter).
    // The -vv run gets its own artifact dir, and ITS files (including the
    // debug-level aiperf.log) are scanned too — the claim covers every
    // verbosity.
    let verbose = h.run_in(
        &format!(
            "{} -vv",
            profile_args(
                &format!("http://user:pass@{}", server.url_base),
                "--export-level raw",
            )
        ),
        "verbose-scan",
    );
    assert!(verbose.success(), "-vv run failed: {}", verbose.stderr);
    for stream in [("stdout", &verbose.stdout), ("stderr", &verbose.stderr)] {
        for needle in forbidden {
            assert!(
                !stream.1.contains(needle),
                "-vv {} leaks credential material {needle:?}",
                stream.0
            );
        }
    }
    let mut stack = vec![verbose.artifacts.dir.clone()];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir).expect("list -vv artifact dir") {
            let path = entry.expect("artifact entry").path();
            if path.is_dir() {
                stack.push(path);
                continue;
            }
            let bytes = std::fs::read(&path).expect("read -vv artifact file");
            let text = String::from_utf8_lossy(&bytes);
            for needle in forbidden {
                assert!(
                    !text.contains(needle),
                    "-vv artifact {} leaks credential material {needle:?}",
                    path.display()
                );
            }
        }
    }
}

/// One recorded h2 request: its effective authority (`:authority` or the
/// `host` header) and its `authorization` header value.
type RecordedH2Request = (Option<String>, Option<String>);

/// A two-host submit/poll/download fixture: endpoint A answers the video
/// submit and the completed poll (whose content URL is supplied per cell),
/// host B serves the content bytes. Both record every request head so the
/// credential boundary on the server-selected content URL is provable
/// (the polling clone must not carry the endpoint's credentials to a
/// foreign content host).
struct PollingFixture {
    a_url_base: String,
    b_port: u16,
    a_heads: Arc<Mutex<Vec<String>>>,
    b_heads: Arc<Mutex<Vec<String>>>,
    runtime: Option<tokio::runtime::Runtime>,
}

impl PollingFixture {
    fn start(content_url: Arc<Mutex<Option<String>>>) -> Self {
        let a_heads: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let b_heads: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .expect("polling fixture runtime");
        let a_listener = StdTcpListener::bind("127.0.0.1:0").expect("bind fixture A");
        let a_port = a_listener.local_addr().expect("A addr").port();
        a_listener.set_nonblocking(true).expect("nonblocking");
        let b_listener = StdTcpListener::bind("127.0.0.1:0").expect("bind fixture B");
        let b_port = b_listener.local_addr().expect("B addr").port();
        b_listener.set_nonblocking(true).expect("nonblocking");

        let serve = |listener: StdTcpListener,
                     heads: Arc<Mutex<Vec<String>>>,
                     is_endpoint: bool,
                     content_url: Arc<Mutex<Option<String>>>| {
            runtime.spawn(async move {
                let listener = tokio::net::TcpListener::from_std(listener).expect("adopt");
                loop {
                    let Ok((mut stream, _)) = listener.accept().await else {
                        return;
                    };
                    let heads = heads.clone();
                    let content_url = content_url.clone();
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
                        heads.lock().unwrap().push(head.clone());
                        let is_download = head.starts_with("GET /media.mp4")
                            || head.starts_with("GET /v1/videos/job-1/content")
                            || head.starts_with("GET /v1/videos/relative.mp4");
                        let body: String = if is_download {
                            "video-bytes".to_string()
                        } else if is_endpoint && head.starts_with("POST /v1/videos ") {
                            r#"{"id":"job-1"}"#.to_string()
                        } else if is_endpoint && head.starts_with("GET /v1/videos/job-1") {
                            // A `None` reply omits the content URL entirely —
                            // the client's default append_path(poll_url,
                            // "content") shape.
                            match content_url.lock().unwrap().as_deref() {
                                Some(url) => format!(
                                    "{{\"status\":\"completed\",\"url\":\"{url}\"}}"
                                ),
                                None => r#"{"status":"completed"}"#.to_string(),
                            }
                        } else {
                            "404".to_string()
                        };
                        let status = if body == "404" { "404 Not Found" } else { "200 OK" };
                        let content_type = if is_download {
                            "video/mp4"
                        } else {
                            "application/json"
                        };
                        let _ = stream
                            .write_all(
                                format!(
                                    "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                                    body.len()
                                )
                                .as_bytes(),
                            )
                            .await;
                        let _ = stream.shutdown().await;
                    });
                }
            });
        };
        serve(a_listener, a_heads.clone(), true, content_url.clone());
        serve(b_listener, b_heads.clone(), false, content_url);
        for port in [a_port, b_port] {
            for _ in 0..50 {
                if std::net::TcpStream::connect(("127.0.0.1", port)).is_ok() {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
        }
        Self {
            a_url_base: format!("127.0.0.1:{a_port}"),
            b_port,
            a_heads,
            b_heads,
            runtime: Some(runtime),
        }
    }
}

impl Drop for PollingFixture {
    fn drop(&mut self) {
        if let Some(runtime) = self.runtime.take() {
            runtime.shutdown_background();
        }
    }
}

/// The witness matrix for the polling content download: the
/// server-selected content URL's origin decides which headers cross.
#[tokio::test]
async fn polling_content_download_keeps_credentials_on_their_own_origin() {
    let run_cell = |h: &AIPerfHarness, endpoint_url: &str, extra: &str| {
        h.run(&format!(
            "--model mock-model --tokenizer builtin --url {endpoint_url} \
             --endpoint-type video_generation --download-video-content \
             --request-count 1 --concurrency 1 --workers-max 1 --isl 8 --osl 1 \
             --wait-for-model-timeout 0 --no-server-metrics --no-gpu-telemetry \
             --ui none {extra}"
        ))
    };
    // Cell 0a — the DEFAULT content path (the poll reply carries no `url`,
    // so the client appends `content` to the poll URL, retaining the
    // endpoint's userinfo): the same credential is already attached, so the
    // download must proceed idempotently — the same-origin trap was a
    // false conflict here.
    let content: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
    let fixture = PollingFixture::start(content.clone());
    let b_port = fixture.b_port;
    let h = AIPerfHarness::new().await;
    let result = run_cell(&h, &format!("http://u:p@{}", fixture.a_url_base), "");
    assert!(
        result.success(),
        "default-path cell failed: {}",
        result.stderr
    );
    let a_heads = fixture.a_heads.lock().unwrap().clone();
    let default_head = a_heads
        .iter()
        .find(|head| head.starts_with("GET /v1/videos/job-1/content"))
        .expect("the default content path was fetched")
        .clone();
    assert_eq!(
        header_value(&default_head, "Authorization").as_deref(),
        Some("Basic dTpw"),
        "the default content path keeps the endpoint's own credential: {default_head}"
    );

    // A server-selected reference must be absolute HTTP(S). Unlike the
    // endpoint-owned fallback, a relative reply is refused before dispatch.
    *content.lock().unwrap() = Some("relative.mp4".to_string());
    let result = run_cell(&h, &format!("http://u:p@{}", fixture.a_url_base), "");
    assert!(!result.success(), "relative content URL must be refused");
    assert!(
        result
            .artifacts
            .native_json()
            .to_string()
            .contains("VideoDownloadError")
    );
    assert!(
        !fixture
            .a_heads
            .lock()
            .unwrap()
            .iter()
            .any(|head| head.starts_with("GET /v1/videos/relative.mp4")),
        "a refused relative reference must never be requested"
    );

    // Cell 1 — foreign origin, plain content URL: the endpoint's derived
    // Basic must NOT cross. The inherited header map reduces to the
    // oracle's allowlist (user-agent); only NON-CREDENTIAL headers cross.
    // LABELED benign divergence (live oracle drive): the oracle's
    // foreign download carries only Host/User-Agent/Accept; this client also
    // sends its non-credential operational headers (request-id/correlation/
    // affinity/content-type) — none are secrets.
    *content.lock().unwrap() = Some(format!("http://127.0.0.1:{b_port}/media.mp4"));
    let result = run_cell(&h, &format!("http://u:p@{}", fixture.a_url_base), "");
    assert!(result.success(), "foreign cell failed: {}", result.stderr);
    let a_heads = fixture.a_heads.lock().unwrap().clone();
    assert!(
        a_heads
            .iter()
            .all(|head| header_value(head, "Authorization").as_deref() == Some("Basic dTpw")),
        "the endpoint's own requests carry the derived header: {a_heads:?}"
    );
    let b_heads = fixture.b_heads.lock().unwrap().clone();
    assert_eq!(b_heads.len(), 1, "one content download: {b_heads:?}");
    assert_eq!(
        header_value(&b_heads[0], "Authorization"),
        None,
        "NO credential crosses to the foreign content host: {}",
        b_heads[0]
    );
    assert!(
        header_value(&b_heads[0], "User-Agent").is_some(),
        "the allowlisted user-agent survives: {}",
        b_heads[0]
    );

    // Server-selected userinfo is refused, even on the endpoint's own host
    // or when the marker is fully empty. Network-path references are also
    // invalid: only redirects, not initial content replies, resolve references.
    for url in [
        format!("http://v:q@127.0.0.1:{b_port}/media.mp4"),
        format!("http://:@127.0.0.1:{b_port}/media.mp4"),
        format!("//:@127.0.0.1:{b_port}/media.mp4"),
        format!("http://u:p@{}/media.mp4", fixture.a_url_base),
    ] {
        *content.lock().unwrap() = Some(url);
        let result = run_cell(&h, &format!("http://u:p@{}", fixture.a_url_base), "");
        assert!(
            !result.success(),
            "server-selected userinfo must be refused"
        );
        assert!(
            result
                .artifacts
                .native_json()
                .to_string()
                .contains("VideoDownloadError")
        );
        assert_eq!(
            fixture.b_heads.lock().unwrap().len(),
            1,
            "no refused foreign download"
        );
        assert!(
            !fixture
                .a_heads
                .lock()
                .unwrap()
                .iter()
                .any(|head| head.starts_with("GET /media.mp4")),
            "no refused same-origin download"
        );
    }

    // Cell 3 — same-origin absolute content URL: the endpoint's derived
    // auth stays. LABELED DIVERGENCE (live oracle drive): the
    // oracle derives per request from the content URL — no userinfo there
    // means NO auth on its download — while this implementation keeps the
    // endpoint's credentials (deliberate: same-origin only, the
    // conservative direction).
    *content.lock().unwrap() = Some(format!("http://{}/media.mp4", fixture.a_url_base));
    let result = run_cell(&h, &format!("http://u:p@{}", fixture.a_url_base), "");
    assert!(
        result.success(),
        "same-origin cell failed: {}",
        result.stderr
    );
    let a_heads = fixture.a_heads.lock().unwrap().clone();
    assert!(
        a_heads
            .iter()
            .any(|head| head.starts_with("GET /media.mp4")),
        "the same-origin content download hit the endpoint host: {a_heads:?}"
    );
    let content_head = a_heads
        .iter()
        .find(|head| head.starts_with("GET /media.mp4"))
        .expect("content head");
    assert_eq!(
        header_value(content_head, "Authorization").as_deref(),
        Some("Basic dTpw"),
        "same-origin content keeps the derived auth: {content_head}"
    );

    // Cell 4 — the Bearer variant: an
    // api-key Bearer must not cross to the foreign content host either.
    *content.lock().unwrap() = Some(format!("http://127.0.0.1:{b_port}/media.mp4"));
    let result = run_cell(
        &h,
        &format!("http://{}", fixture.a_url_base),
        "--api-key sk-bearer-secret",
    );
    assert!(result.success(), "bearer cell failed: {}", result.stderr);
    let b_heads = fixture.b_heads.lock().unwrap().clone();
    assert_eq!(
        b_heads.len(),
        2,
        "only the two allowed foreign downloads: {b_heads:?}"
    );
    let last = &b_heads[1];
    assert_eq!(
        header_value(last, "Authorization"),
        None,
        "the Bearer token must not cross either: {last}"
    );
    assert!(
        !last.contains("sk-bearer-secret"),
        "no Bearer material on the foreign host: {last}"
    );
}

/// An h2c capture server: records each request's effective authority and
/// `authorization` header, answering one minimal non-streaming chat
/// completion.
struct H2CaptureServer {
    port: u16,
    requests: Arc<Mutex<Vec<RecordedH2Request>>>,
    runtime: Option<tokio::runtime::Runtime>,
}

impl H2CaptureServer {
    fn start() -> Self {
        let listener = StdTcpListener::bind("127.0.0.1:0").expect("bind h2 capture listener");
        let port = listener.local_addr().expect("h2 capture addr").port();
        listener.set_nonblocking(true).expect("nonblocking");
        let requests: Arc<Mutex<Vec<RecordedH2Request>>> = Arc::new(Mutex::new(Vec::new()));
        let server_requests = requests.clone();
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .expect("h2 capture runtime");
        runtime.spawn(async move {
            let listener = tokio::net::TcpListener::from_std(listener).expect("adopt listener");
            loop {
                let Ok((stream, _)) = listener.accept().await else {
                    return;
                };
                let requests = server_requests.clone();
                tokio::spawn(async move {
                    let service = hyper::service::service_fn(move |request: hyper::Request<
                        hyper::body::Incoming,
                    >| {
                        let requests = requests.clone();
                        async move {
                            // :authority lands in the URI only when the
                            // client's request URI carried an authority; ours
                            // sends path-only plus the explicit host header
                            // (h2 permits it as the authority equivalent), so
                            // read both surfaces.
                            let authority = request
                                .uri()
                                .authority()
                                .map(|authority| authority.as_str().to_string())
                                .or_else(|| {
                                    request
                                        .headers()
                                        .get(hyper::header::HOST)
                                        .and_then(|value| value.to_str().ok().map(str::to_string))
                                });
                            let authorization = request
                                .headers()
                                .get(hyper::header::AUTHORIZATION)
                                .and_then(|value| value.to_str().ok().map(str::to_string));
                            requests.lock().unwrap().push((authority, authorization));
                            let body: &str = r#"{"id":"cap","object":"chat.completion","model":"mock-model","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}"#;
                            Ok::<_, std::convert::Infallible>(hyper::Response::builder()
                                .header(hyper::header::CONTENT_TYPE, "application/json")
                                .body(http_body_util::Full::new(bytes::Bytes::from(body)))
                                .unwrap())
                        }
                    });
                    let _ = hyper::server::conn::http2::Builder::new(
                        hyper_util::rt::TokioExecutor::new(),
                    )
                    .serve_connection(hyper_util::rt::TokioIo::new(stream), service)
                    .await;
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
            requests,
            runtime: Some(runtime),
        }
    }

    fn recorded_requests(&self) -> Vec<RecordedH2Request> {
        self.requests.lock().unwrap().clone()
    }
}

impl Drop for H2CaptureServer {
    fn drop(&mut self) {
        if let Some(runtime) = self.runtime.take() {
            runtime.shutdown_background();
        }
    }
}
