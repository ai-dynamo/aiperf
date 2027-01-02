// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Integration coverage for `progress_client` against a real loopback HTTP
//! server: the endpoints, the retry/timeout semantics, the
//! `connection_error` envelopes, and the download path's on-disk layout.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::AtomicUsize;

use aiperf_core::clock::RealClock;
use aiperf_kube::operator::config::OperatorConfig;
use aiperf_kube::operator::http::progress_client::{
    DownloadError, ProgressClient, ProgressRequestError,
};
use aiperf_kube::operator::http::progress_models::{PhaseKind, SystemState};
use aiperf_kube::operator::objects::environment::ManifestEnvironment;

use crate::operator_http_integration::server::{Answer, TestServer, bump};

/// A client pointed at the test server, with the retry budget pinned.
fn client_for(port: u16, max_retries: u32) -> ProgressClient {
    let env = BTreeMap::new();
    let config = OperatorConfig::from_map(&env).expect("default config");
    let manifest = ManifestEnvironment::from_map(&env);
    ProgressClient::new(RealClock::new(), &config, &manifest)
        .with_port(Some(i64::from(port)))
        .with_max_retries(Some(max_retries))
        .with_initial_backoff(Some(0.01))
        .with_jitter(Box::new(|| 1.0))
}

fn json_reply(body: serde_json::Value) -> Answer {
    Answer::Reply(
        200,
        vec![("content-type".to_owned(), "application/json".to_owned())],
        serde_json::to_vec(&body).expect("json"),
    )
}

#[tokio::test]
async fn connector_limit_covers_progress_and_download_bodies() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::connector_limit_covers_progress_and_download_bodies"
        ),
        &[("AIPERF_HTTP_CONNECTION_LIMIT", Some("2"))],
    ) {
        return;
    }

    use aiperf_core::clock;
    use aiperf_core::clock::Clock;
    use std::sync::atomic::Ordering;

    const LIMIT: usize = 2;
    const REQUESTS: usize = 6;
    let gate = Arc::new(crate::operator_http_integration::server::BodyGate::new());
    let server_gate = Arc::clone(&gate);
    let server = TestServer::start(move |_, _| Answer::GatedBody(Arc::clone(&server_gate))).await;
    let client = client_for(server.port, 0).with_compress_on_disk(false);
    let dir = tempfile::TempDir::new().expect("temp dir");
    let clock: std::rc::Rc<dyn Clock> = RealClock::new();

    let requests = futures::future::join_all((0..REQUESTS).map(|index| {
        let client = &client;
        let dest = dir.path().join(format!("{index}.json"));
        async move {
            if index % 2 == 0 {
                let progress = client.get_progress("127.0.0.1").await.expect("progress");
                assert!(progress.connection_error.is_none());
            } else {
                assert!(
                    client
                        .download_result_file("127.0.0.1", "metrics.json", &dest)
                        .await
                        .expect("download")
                );
                assert_eq!(std::fs::read(dest).expect("downloaded bytes"), b"{}");
            }
        }
    }));
    let observe = async {
        gate.entered
            .acquire_many(LIMIT as u32)
            .await
            .expect("body entries")
            .forget();
        // Headers and a body prefix have been sent. Keep those bodies stalled
        // while the remaining requests get a chance to reach the server.
        clock.clone().sleep(100_000_000).await;
        let stalled_peak = gate.peak.load(Ordering::SeqCst);
        gate.release.add_permits(REQUESTS);
        stalled_peak
    };
    let (_, stalled_peak) = clock::timeout(&clock, 5_000_000_000, async {
        futures::join!(requests, observe)
    })
    .await
    .expect("all requests finish after the bodies are released");
    assert_eq!(
        server.hit_count(),
        REQUESTS,
        "queued requests eventually run"
    );
    assert_eq!(
        stalled_peak, LIMIT,
        "the connector limit must cover stalled bodies"
    );
    assert!(gate.peak.load(Ordering::SeqCst) <= LIMIT);
}

#[tokio::test]
async fn get_progress_parses_a_full_payload() {
    let server = TestServer::start(|method, path| {
        assert_eq!((method, path), ("GET", "/api/progress"));
        json_reply(serde_json::json!({
            "phases": {
                "profiling": {
                    "phase": "profiling",
                    "phase_name": "profiling",
                    "start_ns": 10,
                    "requests_sent": 5,
                    "requests_completed": 5,
                    "requests_end_ns": 20,
                    "records_end_ns": 30,
                },
                "warmup-0": {
                    "phase": "warmup",
                    "phase_name": "warmup-0",
                    "phase_kind": "warmup",
                    "start_ns": 1,
                    "requests_end_ns": 5,
                    "records_end_ns": 6,
                },
            },
            "workers": {"ready": 4, "total": 4},
            "results_exported": true,
            "system_state": "profiling",
            "error": null,
        }))
    })
    .await;
    let client = client_for(server.port, 0);
    let progress = client
        .get_progress("127.0.0.1")
        .await
        .expect("progress parses");

    assert!(progress.connection_error.is_none());
    assert!(progress.error.is_none());
    assert!(progress.results_exported);
    assert_eq!(progress.system_state, SystemState::Profiling);
    assert_eq!(progress.workers.ready, 4);
    assert_eq!(progress.phases.len(), 2);
    let profiling = progress
        .primary_phase_stats()
        .expect("a profiling-kind primary phase");
    assert!(profiling.is_requests_complete());
    assert!(profiling.is_records_complete());
    assert!(
        progress.is_complete(),
        "exported + complete phase completes"
    );
    assert_eq!(progress.current_phase(), Some("profiling"));
    assert_eq!(
        progress
            .warmup_stats()
            .and_then(|stats| stats.phase_name.as_deref()),
        Some("warmup-0")
    );
    assert!(
        progress.is_benchmark_phase_active(),
        "current phase is profiling-kind"
    );
    assert_eq!(
        progress
            .phases
            .get("warmup-0")
            .and_then(|stats| stats.phase_kind),
        Some(PhaseKind::Warmup)
    );
}

#[tokio::test]
async fn get_progress_returns_connection_error_when_retryable_status_exhausts() {
    let hits = Arc::new(AtomicUsize::new(0));
    let server_hits = Arc::clone(&hits);
    let server = TestServer::start(move |_, _| {
        bump(&server_hits);
        Answer::Reply(503, vec![], Vec::new())
    })
    .await;
    let client = client_for(server.port, 1);
    let progress = client
        .get_progress("127.0.0.1")
        .await
        .expect("connection errors do not raise");

    assert_eq!(
        progress.connection_error.as_deref(),
        Some(
            format!(
                "Failed after 2 retries to http://127.0.0.1:{}/api/progress",
                server.port
            )
            .as_str()
        )
    );
    assert_eq!(hits.load(std::sync::atomic::Ordering::SeqCst), 2);
}

#[tokio::test]
async fn get_progress_retries_a_retryable_status_then_succeeds() {
    let hits = Arc::new(AtomicUsize::new(0));
    let server_hits = Arc::clone(&hits);
    let server = TestServer::start(move |_, _| {
        if bump(&server_hits) == 1 {
            Answer::Reply(503, vec![], Vec::new())
        } else {
            json_reply(serde_json::json!({"phases": {}}))
        }
    })
    .await;
    let client = client_for(server.port, 3);
    let progress = client
        .get_progress("127.0.0.1")
        .await
        .expect("progress parses");

    assert!(progress.connection_error.is_none());
    assert_eq!(hits.load(std::sync::atomic::Ordering::SeqCst), 2);
}

#[tokio::test]
async fn get_progress_refused_connection_uses_the_python_envelope() {
    // Nothing listens on port 1; the connect fails immediately.
    let client = client_for(1, 0);
    let progress = client
        .get_progress("127.0.0.1")
        .await
        .expect("connection errors do not raise");

    let message = progress.connection_error.expect("connection error");
    assert!(
        message.starts_with("ClientConnectorError connecting to 127.0.0.1:1 - "),
        "unexpected envelope: {message}"
    );
    assert!(
        message.ends_with("Check if controller pod is running and DNS is resolvable."),
        "unexpected envelope: {message}"
    );
}

#[tokio::test]
async fn get_progress_propagates_timeout_like_python() {
    let server = TestServer::start(|_, _| Answer::Hang).await;
    let env = BTreeMap::new();
    let mut config = OperatorConfig::from_map(&env).expect("default config");
    config.progress.request_timeout_seconds = 0.05;
    let manifest = ManifestEnvironment::from_map(&env);
    let client = ProgressClient::new(RealClock::new(), &config, &manifest)
        .with_port(Some(i64::from(server.port)))
        .with_max_retries(Some(0))
        .with_jitter(Box::new(|| 1.0));

    let result = client.get_progress("127.0.0.1").await;
    assert!(
        matches!(result, Err(ProgressRequestError::Timeout)),
        "TimeoutError is not a ClientError; it propagates: {result:?}"
    );
}

#[tokio::test]
async fn get_progress_invalid_json_propagates_without_retry() {
    let hits = Arc::new(AtomicUsize::new(0));
    let server_hits = Arc::clone(&hits);
    let server = TestServer::start(move |_, _| {
        bump(&server_hits);
        Answer::Reply(
            200,
            vec![("content-type".to_owned(), "application/json".to_owned())],
            b"not json".to_vec(),
        )
    })
    .await;
    let client = client_for(server.port, 3);
    let result = client.get_progress("127.0.0.1").await;
    assert!(
        matches!(result, Err(ProgressRequestError::BodyDecode(_))),
        "json.JSONDecodeError is a ValueError, not retried: {result:?}"
    );
    assert_eq!(hits.load(std::sync::atomic::Ordering::SeqCst), 1);
}

#[tokio::test]
async fn get_progress_wrong_content_type_is_a_client_error() {
    let hits = Arc::new(AtomicUsize::new(0));
    let server_hits = Arc::clone(&hits);
    let server = TestServer::start(move |_, _| {
        bump(&server_hits);
        Answer::Reply(
            200,
            vec![("content-type".to_owned(), "text/plain".to_owned())],
            b"{}".to_vec(),
        )
    })
    .await;
    let client = client_for(server.port, 0);
    let progress = client
        .get_progress("127.0.0.1")
        .await
        .expect("ContentTypeError is a ClientError");

    let message = progress.connection_error.expect("connection error");
    assert!(
        message.starts_with("ContentTypeError connecting to"),
        "unexpected envelope: {message}"
    );
}

#[tokio::test]
async fn get_progress_skips_malformed_phases_and_rejects_bad_error_field() {
    let server = TestServer::start(|_, _| {
        json_reply(serde_json::json!({
            "phases": {
                "good": {"phase": "profiling", "start_ns": 1},
                "bad": {"phase": "profiling", "requests_sent": -1},
                "junk": "not-an-object",
            },
            "workers": {"ready": -1},
        }))
    })
    .await;
    let client = client_for(server.port, 0);
    let progress = client
        .get_progress("127.0.0.1")
        .await
        .expect("malformed entries degrade");

    assert!(progress.phases.contains_key("good"));
    assert!(!progress.phases.contains_key("bad"));
    assert!(!progress.phases.contains_key("junk"));
    assert_eq!(progress.workers.ready, 0, "invalid workers fall back");
}

#[tokio::test]
async fn get_progress_rejects_a_non_string_error_field() {
    let server =
        TestServer::start(|_, _| json_reply(serde_json::json!({"phases": {}, "error": 5}))).await;
    let client = client_for(server.port, 0);
    let result = client.get_progress("127.0.0.1").await;
    assert!(matches!(result, Err(ProgressRequestError::Parse(_))));
}

#[tokio::test]
async fn get_progress_parses_the_optional_terminal_cause() {
    let server = TestServer::start(|_, _| {
        json_reply(serde_json::json!({
            "phases": {},
            "error": "boom",
            "failure_stage": "execution",
            "failure_code": "worker.exit",
        }))
    })
    .await;
    let progress = client_for(server.port, 0)
        .get_progress("127.0.0.1")
        .await
        .expect("typed cause parses");
    assert_eq!(progress.error.as_deref(), Some("boom"));
    assert_eq!(progress.failure_stage.as_deref(), Some("execution"));
    assert_eq!(progress.failure_code.as_deref(), Some("worker.exit"));

    // Older controllers omit both fields.
    let server =
        TestServer::start(|_, _| json_reply(serde_json::json!({"phases": {}, "error": null})))
            .await;
    let progress = client_for(server.port, 0)
        .get_progress("127.0.0.1")
        .await
        .expect("absent cause parses");
    assert!(progress.failure_stage.is_none() && progress.failure_code.is_none());
}

#[tokio::test]
async fn get_progress_rejects_a_non_string_terminal_cause() {
    for body in [
        serde_json::json!({"phases": {}, "failure_stage": 5}),
        serde_json::json!({"phases": {}, "failure_code": {"x": 1}}),
    ] {
        let server = TestServer::start(move |_, _| json_reply(body.clone())).await;
        let result = client_for(server.port, 0).get_progress("127.0.0.1").await;
        assert!(matches!(result, Err(ProgressRequestError::Parse(_))));
    }
}

#[tokio::test]
async fn check_health_does_not_retry() {
    let hits = Arc::new(AtomicUsize::new(0));
    let server_hits = Arc::clone(&hits);
    let server = TestServer::start(move |_, path| {
        bump(&server_hits);
        match path {
            "/healthz" => Answer::Reply(200, vec![], b"{\"status\":\"ok\"}".to_vec()),
            _ => Answer::Reply(500, vec![], Vec::new()),
        }
    })
    .await;
    let client = client_for(server.port, 3);

    assert!(client.check_health("127.0.0.1").await.expect("ok"));

    let server2_hits = Arc::new(AtomicUsize::new(0));
    let server2_handle = Arc::clone(&server2_hits);
    let server2 = TestServer::start(move |_, _| {
        bump(&server2_handle);
        Answer::Reply(500, vec![], Vec::new())
    })
    .await;
    let client2 = client_for(server2.port, 3);
    assert!(!client2.check_health("127.0.0.1").await.expect("ok"));
    assert_eq!(
        server2_hits.load(std::sync::atomic::Ordering::SeqCst),
        1,
        "no retry on liveness probes"
    );
}

#[tokio::test]
async fn send_shutdown_returns_status_below_400() {
    let server = TestServer::start(|method, path| {
        assert_eq!((method, path), ("POST", "/api/shutdown"));
        Answer::Reply(202, vec![], Vec::new())
    })
    .await;
    let client = client_for(server.port, 0);
    assert!(client.send_shutdown("127.0.0.1").await.expect("ok"));

    let failing = TestServer::start(|_, _| Answer::Reply(500, vec![], Vec::new())).await;
    let failing_client = client_for(failing.port, 0);
    assert!(!failing_client.send_shutdown("127.0.0.1").await.expect("ok"));
    assert_eq!(failing.hit_count(), 1, "shutdown does not retry");
}

/// `(request line, Accept, Accept-Encoding)` observed by the canned server.
type ObservedRequest = (String, Option<String>, Option<String>);

#[tokio::test]
async fn check_health_and_send_shutdown_send_aiohttp_default_headers() {
    // `ClientRequest.DEFAULT_HEADERS`: requests through an aiohttp session
    // carry `Accept: */*` and `Accept-Encoding: gzip, deflate` unless the
    // caller skips them — the health and shutdown probes use the session
    // too, so they carry the same defaults as the JSON GETs.
    let seen: Arc<std::sync::Mutex<Vec<ObservedRequest>>> =
        Arc::new(std::sync::Mutex::new(Vec::new()));
    let seen_handle = Arc::clone(&seen);
    let server = TestServer::start_with_request_headers(move |method, path, headers| {
        seen_handle.lock().expect("seen").push((
            format!("{method} {path}"),
            headers
                .get("accept")
                .and_then(|value| value.to_str().ok())
                .map(str::to_owned),
            headers
                .get("accept-encoding")
                .and_then(|value| value.to_str().ok())
                .map(str::to_owned),
        ));
        Answer::Reply(200, vec![], Vec::new())
    })
    .await;
    let client = client_for(server.port, 0);
    assert!(client.check_health("127.0.0.1").await.expect("ok"));
    assert!(client.send_shutdown("127.0.0.1").await.expect("ok"));

    let seen = seen.lock().expect("seen");
    assert_eq!(
        seen.iter()
            .map(|entry| entry.0.as_str())
            .collect::<Vec<_>>(),
        vec!["GET /healthz", "POST /api/shutdown"]
    );
    for (request, accept, accept_encoding) in seen.iter() {
        assert_eq!(accept.as_deref(), Some("*/*"), "{request} Accept");
        assert_eq!(
            accept_encoding.as_deref(),
            Some("gzip, deflate"),
            "{request} Accept-Encoding"
        );
    }
}

#[tokio::test]
async fn get_results_list_returns_the_files_array() {
    let server = TestServer::start(|_, path| match path {
        "/api/results/list" => json_reply(serde_json::json!({
            "files": [{"name": "metrics.json", "size": 12}]
        })),
        _ => Answer::Reply(404, vec![], Vec::new()),
    })
    .await;
    let client = client_for(server.port, 0);
    let files = client
        .get_results_list("127.0.0.1")
        .await
        .expect("ok")
        .expect("files");
    assert_eq!(files[0]["name"], "metrics.json");
}

#[tokio::test]
async fn get_results_list_reports_unavailable_when_unreachable() {
    let client = client_for(1, 0);
    let error = client
        .get_results_list("127.0.0.1")
        .await
        .expect_err("an unreachable controller has an unknown file set");
    assert!(
        matches!(error, ProgressRequestError::ListingUnavailable(_)),
        "unreachable controller is unavailable, not empty: {error:?}"
    );
}

#[tokio::test]
async fn get_results_list_empty_payload_is_an_empty_listing() {
    // A reachable controller that answers a falsy payload genuinely reports
    // nothing; that must stay distinct from "could not list".
    let server = TestServer::start(|_, _| json_reply(serde_json::json!({}))).await;
    let client = client_for(server.port, 0);
    let files = client.get_results_list("127.0.0.1").await.expect("ok");
    assert!(files.is_none(), "an empty payload is not an unavailability");
}

#[tokio::test]
async fn base_url_override_applies_only_to_the_api_port() {
    let server = TestServer::start(|_, _| json_reply(serde_json::json!({"phases": {}}))).await;
    let env = BTreeMap::new();
    let config = OperatorConfig::from_map(&env).expect("default config");
    let manifest = ManifestEnvironment::from_map(&env);

    // API port: the override wins over the per-CR host.
    let client = ProgressClient::new(RealClock::new(), &config, &manifest)
        .with_controller_http_url_override(Some(&server.base_url))
        .with_max_retries(Some(0))
        .with_jitter(Box::new(|| 1.0));
    let progress = client
        .get_progress("nonexistent.invalid")
        .await
        .expect("override serves the request");
    assert!(progress.connection_error.is_none());
    assert_eq!(server.hit_count(), 1);

    // Sidecar port: the override deliberately does not apply, so the request
    // goes to the (dead) direct DNS name instead.
    let sidecar = ProgressClient::new(RealClock::new(), &config, &manifest)
        .with_port(Some(9091))
        .with_controller_http_url_override(Some(&server.base_url))
        .with_max_retries(Some(0))
        .with_jitter(Box::new(|| 1.0));
    let progress = sidecar
        .get_progress("127.0.0.1")
        .await
        .expect("connection errors do not raise");
    assert!(progress.connection_error.is_some());
    assert_eq!(
        server.hit_count(),
        1,
        "the override must not serve sidecar ports"
    );
}

#[tokio::test]
async fn download_result_file_stores_zstd_passthrough_verbatim() {
    let wire = zstd::stream::encode_all(&b"compressed payload"[..], 3).expect("zstd");
    let server_wire = wire.clone();
    let server = TestServer::start(move |_, path| match path {
        "/api/results/files/metrics.bin" => Answer::Reply(
            200,
            vec![("content-encoding".to_owned(), "zstd".to_owned())],
            server_wire.clone(),
        ),
        _ => Answer::Reply(404, vec![], Vec::new()),
    })
    .await;
    let dir = tempfile::TempDir::new().expect("temp dir");
    let client = client_for(server.port, 0);

    let dest = dir.path().join("metrics.bin");
    assert!(
        client
            .download_result_file("127.0.0.1", "metrics.bin", &dest)
            .await
            .expect("download")
    );
    // Default COMPRESS_ON_DISK=true, non-json, zstd wire: verbatim .zst.
    let stored = std::fs::read(dir.path().join("metrics.bin.zst")).expect("zst written");
    assert_eq!(stored, wire, "passthrough is byte-exact");
    assert!(!dest.exists());
}

#[tokio::test]
async fn download_result_file_keeps_json_raw() {
    let plain = b"{\"export\": true}";
    let wire = zstd::stream::encode_all(&plain[..], 3).expect("zstd");
    let server = TestServer::start(move |_, path| match path {
        "/api/results/files/profile_export_aiperf.json" => Answer::Reply(
            200,
            vec![("content-encoding".to_owned(), "zstd".to_owned())],
            wire.clone(),
        ),
        _ => Answer::Reply(404, vec![], Vec::new()),
    })
    .await;
    let dir = tempfile::TempDir::new().expect("temp dir");
    let client = client_for(server.port, 0);

    let dest = dir.path().join("profile_export_aiperf.json");
    assert!(
        client
            .download_result_file("127.0.0.1", "profile_export_aiperf.json", &dest)
            .await
            .expect("download")
    );
    assert_eq!(std::fs::read(&dest).expect("raw json"), plain);
    assert!(!dir.path().join("profile_export_aiperf.json.zst").exists());
}

#[tokio::test]
async fn download_result_file_decompresses_when_compression_is_off() {
    use std::io::Write as _;
    let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::new(6));
    encoder.write_all(b"gzip wire payload").expect("gzip");
    let wire = encoder.finish().expect("gzip");
    let server = TestServer::start(move |_, path| match path {
        "/api/results/files/metrics.bin" => Answer::Reply(
            200,
            vec![("content-encoding".to_owned(), "gzip".to_owned())],
            wire.clone(),
        ),
        _ => Answer::Reply(404, vec![], Vec::new()),
    })
    .await;
    let dir = tempfile::TempDir::new().expect("temp dir");
    let client = client_for(server.port, 0).with_compress_on_disk(false);

    let dest = dir.path().join("metrics.bin");
    assert!(
        client
            .download_result_file("127.0.0.1", "metrics.bin", &dest)
            .await
            .expect("download")
    );
    assert_eq!(
        std::fs::read(&dest).expect("raw bytes"),
        b"gzip wire payload"
    );
}

fn gzip_member(payload: &[u8]) -> Vec<u8> {
    use std::io::Write as _;
    let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::new(6));
    encoder.write_all(payload).expect("gzip");
    encoder.finish().expect("gzip")
}

#[tokio::test]
async fn download_all_results_includes_a_concatenated_gzip_artifact() {
    let wire = [gzip_member(b"first|"), gzip_member(b"second")].concat();
    let server = TestServer::start(move |_, path| match path {
        "/api/results/list" => json_reply(serde_json::json!({
            "files": [{"name": "metrics.bin", "size": 12}]
        })),
        "/api/results/files/metrics.bin" => Answer::Reply(
            200,
            vec![("content-encoding".to_owned(), "gzip".to_owned())],
            wire.clone(),
        ),
        _ => Answer::Reply(404, vec![], Vec::new()),
    })
    .await;
    let dir = tempfile::TempDir::new().expect("temp dir");
    let client = client_for(server.port, 0).with_compress_on_disk(false);

    let downloaded = client
        .download_all_results("127.0.0.1", dir.path(), None)
        .await
        .expect("valid concatenated gzip downloads");

    assert_eq!(downloaded, vec!["metrics.bin"]);
    assert_eq!(
        std::fs::read(dir.path().join("metrics.bin")).expect("raw bytes"),
        b"first|second"
    );
    assert!(!dir.path().join("metrics.bin.part").exists());
}

#[tokio::test]
async fn default_compression_downloads_every_gzip_member_over_http() {
    // Native lowercases the header before dispatch; the Python oracle instead
    // compares the raw spelling and does not decode uppercase GZIP.
    for coding in ["gzip", "GZIP"] {
        let wire = [gzip_member(b"first|"), gzip_member(b"second")].concat();
        let server = TestServer::start(move |_, path| match path {
            "/api/results/list" => json_reply(serde_json::json!({
                "files": [{"name": "metrics.bin", "size": 12}]
            })),
            "/api/results/files/metrics.bin" => Answer::Reply(
                200,
                vec![("content-encoding".to_owned(), coding.to_owned())],
                wire.clone(),
            ),
            _ => Answer::Reply(404, vec![], Vec::new()),
        })
        .await;
        let dir = tempfile::TempDir::new().expect("temp dir");
        // No compression override: exercise the shipped startup default.
        let client = client_for(server.port, 0);
        let downloaded = client
            .download_all_results("127.0.0.1", dir.path(), None)
            .await
            .expect("default-mode batch download");

        assert_eq!(downloaded, vec!["metrics.bin"], "{coding}");
        let stored = std::fs::read(dir.path().join("metrics.bin.zst")).expect("zstd artifact");
        assert_eq!(
            zstd::stream::decode_all(&stored[..]).expect("complete zstd frame"),
            b"first|second",
            "{coding} must preserve every member through HTTP and transcoding"
        );
        assert!(!dir.path().join("metrics.bin").exists());
        assert!(!dir.path().join("metrics.bin.zst.part").exists());
        assert_eq!(server.hit_count(), 2, "listing and artifact were requested");
    }
}

async fn assert_default_gzip_failure_preserves_zstd(wire: Vec<u8>) {
    // Checkpoints are refreshed even when a completed artifact exists. An
    // ordinary filename would let the batch leg skip decoding entirely.
    let server = TestServer::start(move |_, path| match path {
        "/api/results/list" => json_reply(serde_json::json!({
            "files": [{"name": "checkpoints/metrics.bin", "size": 12}]
        })),
        "/api/results/files/checkpoints/metrics.bin" => Answer::Reply(
            200,
            vec![("content-encoding".to_owned(), "gzip".to_owned())],
            wire.clone(),
        ),
        _ => Answer::Reply(404, vec![], Vec::new()),
    })
    .await;
    let dir = tempfile::TempDir::new().expect("temp dir");
    let checkpoint_dir = dir.path().join("checkpoints");
    std::fs::create_dir(&checkpoint_dir).expect("checkpoint directory");
    let dest = checkpoint_dir.join("metrics.bin");
    let stored_path = checkpoint_dir.join("metrics.bin.zst");
    let part = checkpoint_dir.join("metrics.bin.zst.part");
    let previous = zstd::stream::encode_all(&b"previous valid artifact"[..], 3).expect("zstd");
    std::fs::write(&stored_path, &previous).expect("seed valid destination");
    let client = client_for(server.port, 0);

    let result = client
        .download_result_file("127.0.0.1", "checkpoints/metrics.bin", &dest)
        .await;
    assert!(matches!(result, Err(DownloadError::Gzip(_))), "{result:?}");
    assert_eq!(
        std::fs::read(&stored_path).expect("old zstd remains"),
        previous
    );
    assert!(
        !part.exists(),
        "failed direct download cleans its staging file"
    );

    let downloaded = client
        .download_all_results("127.0.0.1", dir.path(), None)
        .await
        .expect("batch records per-file decode failure");
    assert!(
        downloaded.is_empty(),
        "corrupt artifact is not a batch success"
    );
    assert_eq!(
        std::fs::read(&stored_path).expect("old zstd remains"),
        previous
    );
    assert!(
        !part.exists(),
        "failed batch download cleans its staging file"
    );
    assert!(
        !dest.exists(),
        "default mode never publishes a raw artifact"
    );
    assert_eq!(server.hit_count(), 3, "direct GET, listing, and batch GET");
}

#[tokio::test]
async fn default_compression_corrupt_first_gzip_member_preserves_existing_zstd() {
    let mut first = gzip_member(b"first member with a corrupt checksum");
    let crc_start = first.len() - 8;
    first[crc_start] ^= 0x01;
    let wire = [first, gzip_member(b"valid second member")].concat();
    assert_default_gzip_failure_preserves_zstd(wire).await;
}

#[tokio::test]
async fn default_compression_truncated_second_gzip_member_preserves_existing_zstd() {
    let mut second = gzip_member(b"second member cut inside its deflate payload");
    second.truncate(second.len() - 10);
    let wire = [gzip_member(b"complete first member"), second].concat();
    assert_default_gzip_failure_preserves_zstd(wire).await;
}

#[tokio::test]
async fn download_result_file_404_and_unsafe_names_are_false() {
    let server = TestServer::start(|_, _| Answer::Reply(404, vec![], Vec::new())).await;
    let dir = tempfile::TempDir::new().expect("temp dir");
    let client = client_for(server.port, 0);

    assert!(
        !client
            .download_result_file("127.0.0.1", "missing.bin", &dir.path().join("missing.bin"))
            .await
            .expect("404 is false")
    );
    assert!(
        !client
            .download_result_file("127.0.0.1", "../escape", &dir.path().join("escape"))
            .await
            .expect("unsafe is false")
    );
    assert_eq!(
        server.hit_count(),
        1,
        "the unsafe filename never reaches the server"
    );
}

#[tokio::test]
async fn download_result_file_downloads_a_redirect_response_without_a_location() {
    // aiohttp's redirect loop ends on a 3xx with no `Location`
    // (github.com/aio-libs/aiohttp/issues/2022) and `raise_for_status()`
    // raises only for >= 400, so Python downloads the 3xx body and reports
    // success.
    let server = TestServer::start(|_, path| match path {
        "/api/results/files/metrics.json" => {
            Answer::Reply(302, vec![], b"redirect-less body".to_vec())
        }
        _ => Answer::Reply(404, vec![], Vec::new()),
    })
    .await;
    let dir = tempfile::TempDir::new().expect("temp dir");
    let client = client_for(server.port, 0);

    let dest = dir.path().join("metrics.json");
    assert!(
        client
            .download_result_file("127.0.0.1", "metrics.json", &dest)
            .await
            .expect("download"),
        "a 302 without Location is downloaded, matching aiohttp"
    );
    assert_eq!(
        std::fs::read(&dest).expect("downloaded bytes"),
        b"redirect-less body"
    );
}

#[tokio::test]
async fn download_result_file_honors_x_filename_and_rejects_traversal() {
    let server = TestServer::start(|_, path| match path {
        "/api/results/files/rename.bin" => Answer::Reply(
            200,
            vec![("x-filename".to_owned(), "renamed.bin".to_owned())],
            b"payload".to_vec(),
        ),
        "/api/results/files/evil.bin" => Answer::Reply(
            200,
            vec![
                ("x-filename".to_owned(), "%2E%2E".to_owned()),
                ("x-filename-encoding".to_owned(), "percent".to_owned()),
            ],
            b"payload".to_vec(),
        ),
        _ => Answer::Reply(404, vec![], Vec::new()),
    })
    .await;
    let dir = tempfile::TempDir::new().expect("temp dir");
    let client = client_for(server.port, 0).with_compress_on_disk(false);

    assert!(
        client
            .download_result_file("127.0.0.1", "rename.bin", &dir.path().join("rename.bin"))
            .await
            .expect("download")
    );
    assert_eq!(
        std::fs::read(dir.path().join("renamed.bin")).expect("renamed"),
        b"payload"
    );

    let dest = dir.path().join("evil.bin");
    assert!(
        client
            .download_result_file("127.0.0.1", "evil.bin", &dest)
            .await
            .expect("download")
    );
    assert!(
        dest.exists(),
        "a `..` override is dropped; the original dest is used"
    );
    assert_eq!(std::fs::read(&dest).expect("dest bytes"), b"payload");
}

#[tokio::test]
async fn download_all_results_downloads_every_file_and_skips_bad_names() {
    let server = TestServer::start(|_, path| match path {
        "/api/results/list" => json_reply(serde_json::json!({
            "files": [
                {"name": "metrics.json", "size": 2},
                {"name": "nested/out.bin", "size": 3},
                {"name": "sub/../escape.bin", "size": 1},
                {"name": "missing.bin", "size": 1},
            ]
        })),
        "/api/results/files/metrics.json" => Answer::Reply(200, vec![], b"{}".to_vec()),
        "/api/results/files/nested/out.bin" => Answer::Reply(200, vec![], b"bin".to_vec()),
        _ => Answer::Reply(404, vec![], Vec::new()),
    })
    .await;
    let dir = tempfile::TempDir::new().expect("temp dir");
    let client = client_for(server.port, 0).with_compress_on_disk(false);

    let downloaded = client
        .download_all_results("127.0.0.1", dir.path(), None)
        .await
        .expect("batch");
    assert_eq!(downloaded, vec!["metrics.json", "nested/out.bin"]);
    assert_eq!(
        std::fs::read(dir.path().join("nested/out.bin")).expect("nested written"),
        b"bin"
    );
    assert!(!dir.path().join("escape.bin").exists());
    assert!(!dir.path().join("missing.bin").exists());
}

#[tokio::test]
async fn download_all_results_skips_regular_files_already_on_disk() {
    let server = TestServer::start(|_, path| match path {
        "/api/results/list" => json_reply(serde_json::json!({
            "files": [{"name": "metrics.json", "size": 2}]
        })),
        "/api/results/files/metrics.json" => Answer::Reply(200, vec![], b"{}".to_vec()),
        _ => Answer::Reply(404, vec![], Vec::new()),
    })
    .await;
    let dir = tempfile::TempDir::new().expect("temp dir");
    let client = client_for(server.port, 0).with_compress_on_disk(false);

    for expected_hits in [2, 3] {
        let downloaded = client
            .download_all_results("127.0.0.1", dir.path(), None)
            .await
            .expect("batch");
        assert_eq!(downloaded, vec!["metrics.json"]);
        assert_eq!(server.hit_count(), expected_hits);
        assert_eq!(
            std::fs::read(dir.path().join("metrics.json")).expect("artifact"),
            b"{}"
        );
    }
}

#[tokio::test]
async fn download_all_results_deduplicates_compressed_artifact_identity() {
    let server = TestServer::start(|_, path| match path {
        "/api/results/list" => json_reply(serde_json::json!({
            "files": [{"name": "metrics.bin", "size": 3}]
        })),
        "/api/results/files/metrics.bin" => Answer::Reply(200, vec![], b"bin".to_vec()),
        _ => Answer::Reply(404, vec![], Vec::new()),
    })
    .await;
    let dir = tempfile::TempDir::new().expect("temp dir");
    let client = client_for(server.port, 0).with_compress_on_disk(true);

    for expected_hits in [2, 3] {
        let downloaded = client
            .download_all_results("127.0.0.1", dir.path(), None)
            .await
            .expect("batch");
        assert_eq!(downloaded, vec!["metrics.bin"]);
        assert_eq!(server.hit_count(), expected_hits);
        assert!(dir.path().join("metrics.bin.zst").is_file());
    }
}

#[tokio::test]
async fn download_all_results_refreshes_checkpoints_across_generations() {
    let generation = Arc::new(AtomicUsize::new(0));
    let server = TestServer::start(move |_, path| match path {
        "/api/results/list" => json_reply(serde_json::json!({
            "files": [{"name": "checkpoints/state.json", "size": 3}]
        })),
        "/api/results/files/checkpoints/state.json" => {
            let generation = bump(&generation);
            if generation == 1 {
                Answer::Reply(200, vec![], b"old".to_vec())
            } else {
                Answer::Reply(200, vec![], b"new".to_vec())
            }
        }
        _ => Answer::Reply(404, vec![], Vec::new()),
    })
    .await;
    let dir = tempfile::TempDir::new().expect("temp dir");
    let client = client_for(server.port, 0).with_compress_on_disk(false);

    for expected_hits in [2, 4] {
        let downloaded = client
            .download_all_results("127.0.0.1", dir.path(), None)
            .await
            .expect("batch");
        assert_eq!(downloaded, vec!["checkpoints/state.json"]);
        assert_eq!(server.hit_count(), expected_hits);
    }
    assert_eq!(
        std::fs::read(dir.path().join("checkpoints/state.json")).expect("latest checkpoint"),
        b"new"
    );
}

#[tokio::test]
async fn download_all_results_reports_unavailable_when_unreachable() {
    let dir = tempfile::TempDir::new().expect("temp dir");
    let client = client_for(1, 0);
    let error = client
        .download_all_results("127.0.0.1", dir.path(), None)
        .await
        .expect_err("an unreachable controller must not read as an empty download");
    assert!(
        matches!(error, DownloadError::ListingUnavailable(_)),
        "unreachable controller is an unavailable listing: {error:?}"
    );
}

/// A results listing the serving side refuses to attest must surface as
/// unavailable, never as an empty successful download.
///
/// A persistent `503` is retryable, so the retry loop exhausts its budget and
/// `get_results_list` reports the listing as unavailable. `download_all_results`
/// must not apply `unwrap_or_default()` and return `Ok(Vec::new())` —
/// indistinguishable from "nothing to download".
#[tokio::test]
async fn download_all_results_persistent_503_is_unavailable_not_an_empty_success() {
    let server = TestServer::start(|_, path| match path {
        "/api/results/list" => Answer::Reply(
            503,
            vec![("content-type".to_owned(), "application/json".to_owned())],
            serde_json::to_vec(&serde_json::json!({
                "detail": "results listing is unavailable"
            }))
            .expect("json"),
        ),
        _ => Answer::Reply(404, vec![], Vec::new()),
    })
    .await;
    let dir = tempfile::TempDir::new().expect("temp dir");
    let client = client_for(server.port, 2);

    let error = client
        .download_all_results("127.0.0.1", dir.path(), None)
        .await
        .expect_err("a persistent 503 must not become a successful empty harvest");
    assert!(
        matches!(error, DownloadError::ListingUnavailable(_)),
        "a persistent 503 is an unavailable listing: {error:?}"
    );
    assert!(
        error.to_string().contains("503"),
        "the exhausted status survives into the error: {error}"
    );
    assert_eq!(
        server.hit_count(),
        3,
        "the retryable 503 is retried before the listing is declared unavailable"
    );
    assert_eq!(
        std::fs::read_dir(dir.path()).expect("dest dir").count(),
        0,
        "nothing was downloaded"
    );
}

#[tokio::test]
async fn download_all_results_empty_listing_is_a_successful_empty() {
    let server = TestServer::start(|_, _| json_reply(serde_json::json!({"files": []}))).await;
    let dir = tempfile::TempDir::new().expect("temp dir");
    let client = client_for(server.port, 0);
    let downloaded = client
        .download_all_results("127.0.0.1", dir.path(), None)
        .await
        .expect("a reachable empty listing is a successful empty download");
    assert!(downloaded.is_empty());
}

#[tokio::test]
async fn download_timeout_propagates_like_python() {
    // The response head and one body chunk arrive, then the body stalls
    // forever. The download session's
    // `ClientTimeout(total=RESULTS.DOWNLOAD_TIMEOUT_SECONDS)` is cumulative
    // over the body too, so the deadline must fire mid-body. Bounding the call
    // here turns a regression (a deadline that covers only the request/headers
    // phase) into a failure instead of a hang.
    let server = TestServer::start(|_, _| {
        Answer::PartialBody(
            200,
            vec![(
                "content-type".to_owned(),
                "application/octet-stream".to_owned(),
            )],
            b"partial".to_vec(),
        )
    })
    .await;
    let env = BTreeMap::new();
    let mut config = OperatorConfig::from_map(&env).expect("default config");
    config.results.download_timeout_seconds = 0.05;
    let manifest = ManifestEnvironment::from_map(&env);
    let client = ProgressClient::new(RealClock::new(), &config, &manifest)
        .with_port(Some(i64::from(server.port)))
        .with_jitter(Box::new(|| 1.0));
    let dir = tempfile::TempDir::new().expect("temp dir");

    let result = tokio::time::timeout(
        std::time::Duration::from_secs(5),
        client.download_result_file("127.0.0.1", "slow.bin", &dir.path().join("slow.bin")),
    )
    .await
    .expect("the download deadline must fire while the body is stalled");
    assert!(
        matches!(result, Err(DownloadError::Timeout)),
        "asyncio.TimeoutError propagates from download_result_file: {result:?}"
    );
}

#[tokio::test]
async fn get_progress_deadline_covers_a_stalled_body() {
    // The response head and one body chunk arrive, then the body stalls
    // forever: `ClientTimeout(total=...)` is cumulative over "request,
    // redirects, responses, data consuming" (aiohttp `ClientSession._request`),
    // so the deadline must fire mid-body. Bounding the call here turns a
    // regression (a deadline that covers only the request/headers phase) into a
    // failure instead of a hang.
    let server = TestServer::start(|_, _| {
        Answer::PartialBody(
            200,
            vec![("content-type".to_owned(), "application/json".to_owned())],
            b"{\"phases\":".to_vec(),
        )
    })
    .await;
    let env = BTreeMap::new();
    let mut config = OperatorConfig::from_map(&env).expect("default config");
    config.progress.request_timeout_seconds = 0.05;
    let manifest = ManifestEnvironment::from_map(&env);
    let client = ProgressClient::new(RealClock::new(), &config, &manifest)
        .with_port(Some(i64::from(server.port)))
        .with_max_retries(Some(0))
        .with_jitter(Box::new(|| 1.0));

    let result = tokio::time::timeout(
        std::time::Duration::from_secs(5),
        client.get_progress("127.0.0.1"),
    )
    .await
    .expect("the request deadline must fire while the body is stalled");
    assert!(
        matches!(result, Err(ProgressRequestError::Timeout)),
        "the deadline covers the body read, not just the response head: {result:?}"
    );
    assert_eq!(
        server.hit_count(),
        1,
        "the request reached the server, so the deadline fired after the head"
    );
}

#[tokio::test]
async fn get_progress_follows_redirects_like_aiohttp() {
    let server = TestServer::start(|_, path| match path {
        "/api/progress" => Answer::Reply(
            302,
            vec![("location".to_owned(), "/real/progress".to_owned())],
            Vec::new(),
        ),
        "/real/progress" => json_reply(serde_json::json!({"phases": {}, "results_exported": true})),
        _ => Answer::Reply(404, vec![], Vec::new()),
    })
    .await;
    let client = client_for(server.port, 0);
    let progress = client
        .get_progress("127.0.0.1")
        .await
        .expect("redirect followed");
    assert!(progress.connection_error.is_none());
    assert!(progress.results_exported);
}

#[tokio::test]
async fn get_progress_too_many_redirects_is_a_connection_error() {
    let server = TestServer::start(|_, _| {
        Answer::Reply(
            302,
            vec![("location".to_owned(), "/api/progress".to_owned())],
            Vec::new(),
        )
    })
    .await;
    let client = client_for(server.port, 1);
    let progress = client
        .get_progress("127.0.0.1")
        .await
        .expect("connection errors do not raise");
    let message = progress.connection_error.expect("connection error");
    assert!(
        message.starts_with("TooManyRedirects connecting to"),
        "unexpected envelope: {message}"
    );
}

#[tokio::test]
async fn get_metrics_accepts_problem_json_and_empty_bodies() {
    let hits = Arc::new(AtomicUsize::new(0));
    let server_hits = Arc::clone(&hits);
    let server = TestServer::start(move |_, _| match bump(&server_hits) {
        1 => Answer::Reply(
            200,
            vec![(
                "content-type".to_owned(),
                "application/problem+json".to_owned(),
            )],
            br#"{"detail": "x"}"#.to_vec(),
        ),
        _ => Answer::Reply(
            200,
            vec![("content-type".to_owned(), "application/json".to_owned())],
            Vec::new(),
        ),
    })
    .await;
    let client = client_for(server.port, 0);
    let first = client.get_metrics("127.0.0.1").await.expect("ok");
    assert_eq!(first.expect("problem+json parses")["detail"], "x");
    let second = client.get_metrics("127.0.0.1").await.expect("ok");
    assert!(second.is_none(), "an empty body is None, like aiohttp");
}

#[tokio::test]
async fn get_progress_treats_an_empty_or_null_body_as_a_connection_error() {
    // aiohttp's `ClientResponse.json()` returns None for an empty or
    // whitespace-only body and decodes a literal `null` body to None;
    // Python's `get_progress` maps that `data is None` to the same
    // `connection_error` as exhausted retries — never to a parse failure.
    let hits = Arc::new(AtomicUsize::new(0));
    let server_hits = Arc::clone(&hits);
    let server = TestServer::start(move |_, _| {
        let body = match bump(&server_hits) {
            1 => Vec::new(),
            2 => b"  \n".to_vec(),
            _ => b"null".to_vec(),
        };
        Answer::Reply(
            200,
            vec![("content-type".to_owned(), "application/json".to_owned())],
            body,
        )
    })
    .await;
    let client = client_for(server.port, 0);
    let expected = format!(
        "Failed after 1 retries to http://127.0.0.1:{}/api/progress",
        server.port
    );
    for case in ["empty", "whitespace-only", "literal null"] {
        let progress = client
            .get_progress("127.0.0.1")
            .await
            .unwrap_or_else(|error| panic!("a {case} body is not an error: {error:?}"));
        assert_eq!(
            progress.connection_error.as_deref(),
            Some(expected.as_str()),
            "a {case} body takes Python's `data is None` branch"
        );
        assert!(progress.phases.is_empty(), "a {case} body yields no phases");
    }
    assert_eq!(
        server.hit_count(),
        3,
        "a null payload is a success for the retry loop, not retried"
    );
}

#[tokio::test]
async fn get_progress_retries_a_corrupt_gzip_body() {
    let hits = Arc::new(AtomicUsize::new(0));
    let server_hits = Arc::clone(&hits);
    let server = TestServer::start(move |_, _| {
        bump(&server_hits);
        Answer::Reply(
            200,
            vec![
                ("content-type".to_owned(), "application/json".to_owned()),
                ("content-encoding".to_owned(), "gzip".to_owned()),
            ],
            b"not really gzip".to_vec(),
        )
    })
    .await;
    let client = client_for(server.port, 1);
    let progress = client
        .get_progress("127.0.0.1")
        .await
        .expect("connection errors do not raise");
    let message = progress.connection_error.expect("connection error");
    assert!(
        message.starts_with("ClientPayloadError connecting to"),
        "content-decode failures are the retried ClientError class: {message}"
    );
    assert_eq!(hits.load(std::sync::atomic::Ordering::SeqCst), 2);
}

#[tokio::test]
async fn a_status_connection_error_carries_the_url() {
    let server = TestServer::start(|_, _| Answer::Reply(401, vec![], Vec::new())).await;
    let client = client_for(server.port, 0);
    let progress = client
        .get_progress("127.0.0.1")
        .await
        .expect("connection errors do not raise");
    let message = progress.connection_error.expect("connection error");
    let expected = format!(
        "401, message='Unauthorized', url='http://127.0.0.1:{}/api/progress'",
        server.port
    );
    assert!(
        message.contains(&expected),
        "aiohttp's ClientResponseError shape: {message}"
    );
}

#[tokio::test]
async fn get_progress_reports_an_invalid_initial_url_as_invalid_url_client_error() {
    // aiohttp raises `InvalidUrlClientError` when the initial URL cannot be
    // parsed (the reference client's `_build_url` guard), and `get_progress` puts
    // `type(e).__name__` in the envelope. A space in the host makes the URL
    // unparsable; the request never leaves the client.
    let client = client_for(8080, 0);
    let progress = client
        .get_progress("bad host")
        .await
        .expect("connection errors do not raise");
    let message = progress.connection_error.expect("connection error");
    assert!(
        message.starts_with("InvalidUrlClientError connecting to bad host:8080 - "),
        "unexpected envelope: {message}"
    );
    assert!(
        message.ends_with("Check if controller pod is running and DNS is resolvable."),
        "unexpected envelope: {message}"
    );
}

#[tokio::test]
async fn get_progress_reports_an_unparsable_redirect_location_as_a_redirect_error() {
    // A redirect `Location` yarl cannot parse raises
    // `InvalidUrlRedirectClientError` (the reference client's redirect loop) — a
    // different class name than the initial-URL failure.
    let server = TestServer::start(|_, _| {
        Answer::Reply(
            302,
            vec![("location".to_owned(), "http://bad host/x".to_owned())],
            Vec::new(),
        )
    })
    .await;
    let client = client_for(server.port, 0);
    let progress = client
        .get_progress("127.0.0.1")
        .await
        .expect("connection errors do not raise");
    let message = progress.connection_error.expect("connection error");
    assert!(
        message.starts_with("InvalidUrlRedirectClientError connecting to 127.0.0.1:"),
        "unexpected envelope: {message}"
    );
}

#[cfg(unix)]
#[tokio::test]
async fn download_writes_the_original_path_when_a_symlink_is_in_the_way() {
    let server = TestServer::start(|_, path| match path {
        "/api/results/list" => json_reply(serde_json::json!({
            "files": [{"name": "a.json", "size": 7}]
        })),
        "/api/results/files/a.json" => Answer::Reply(200, vec![], b"new one".to_vec()),
        _ => Answer::Reply(404, vec![], Vec::new()),
    })
    .await;
    let dir = tempfile::TempDir::new().expect("temp dir");
    // dest_dir/a.json is a symlink to b.json; the resolved path stays inside
    // dest_dir, so the check passes — and Python replaces the SYMLINK, not
    // the target.
    std::fs::write(dir.path().join("b.json"), b"old one").expect("seed");
    std::os::unix::fs::symlink(dir.path().join("b.json"), dir.path().join("a.json"))
        .expect("symlink");
    let client = client_for(server.port, 0).with_compress_on_disk(false);
    let downloaded = client
        .download_all_results("127.0.0.1", dir.path(), None)
        .await
        .expect("batch");
    assert_eq!(downloaded, vec!["a.json"]);
    assert_eq!(
        std::fs::read(dir.path().join("b.json")).expect("target"),
        b"old one",
        "the symlink target is untouched"
    );
    assert_eq!(
        std::fs::read(dir.path().join("a.json")).expect("replaced symlink"),
        b"new one"
    );
    assert!(
        !dir.path().join("a.json").is_symlink(),
        "the writer replaced the symlink itself"
    );
}

#[tokio::test]
async fn a_dropped_download_removes_its_staging_file() {
    let server = TestServer::start(|_, _| {
        Answer::PartialBody(
            200,
            vec![(
                "content-type".to_owned(),
                "application/octet-stream".to_owned(),
            )],
            b"partial".to_vec(),
        )
    })
    .await;
    let env = BTreeMap::new();
    let mut config = OperatorConfig::from_map(&env).expect("default config");
    // Long download deadline; the test cancels well before it.
    config.results.download_timeout_seconds = 60.0;
    let manifest = ManifestEnvironment::from_map(&env);
    let client = ProgressClient::new(RealClock::new(), &config, &manifest)
        .with_port(Some(i64::from(server.port)))
        .with_jitter(Box::new(|| 1.0));
    let dir = tempfile::TempDir::new().expect("temp dir");
    let dest = dir.path().join("slow.bin");
    let download = client.download_result_file("127.0.0.1", "slow.bin", &dest);
    tokio::select! {
        _ = download => panic!("the hanging download finished"),
        _ = tokio::time::sleep(std::time::Duration::from_millis(200)) => {}
    }
    // The select dropped the in-flight download future; the guard must have
    // removed the staging file.
    assert!(
        !dir.path().join("slow.bin.part").exists()
            && !dir.path().join("slow.bin.zst.part").exists(),
        "no staging file survives a cancelled download"
    );
}
