// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The eval trial plane must honor the prepared endpoint profile's client
//! transport contract, not overwrite it with `ExecutionTransportPolicy`
//! defaults.
//!
//! `TrialRequestPlane::open` (`aiperf_engine::phase::agent::plane`) builds an
//! `ExecutionTransportPolicy { connection_reuse, session_header, raw_capture,
//! ..Default::default() }`, and `HttpSinkBuilder` must not copy that policy's
//! `total_timeout_ns` / `ssl_verify` / `max_connect_retries` /
//! `connect_retry_backoff_ns` over the prepared profile's `ClientConfig`, which
//! carries the authored endpoint contract the validator prepared
//! (`aiperf_engine::runtime::registry`). Each cell below mutates one prepared
//! field and witnesses it reach (or fail to reach) the dispatched request.
//! Green expectations are the authored contract honored.

use std::io::{Read as _, Write as _};
use std::net::{TcpListener, TcpStream};
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::Duration;

use serde_json::{Value, json};

use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;
use aiperf_core::dispatch::identity::{IdentityScope, absolute_lane};
use aiperf_core::endpoints::profile_validation::{
    PreparedEndpointProfile, ValidatedEndpointProfileV2,
};
use aiperf_core::model::agent::stop::AgentStopReason;
use aiperf_core::model::metrics::captured::CapturedRecord;
use aiperf_engine::kernel::agent::runner::AgentRunResult;
use aiperf_engine::kernel::agent::trajectory::TrajectoryStore;
use aiperf_engine::request::turn_execution::ExecutionTransportPolicy;
use aiperf_mock_server::{AppState, MockServerConfig, build_router, tls};
use aiperf_workloads::agent::presets;
use {
    aiperf_engine::phase::agent::plane::TrialRequestPlane,
    aiperf_engine::phase::agent::session_runner::AgentSessionRequest,
    aiperf_engine::phase::agent::session_runner::AgentTask,
};

fn identity_scope() -> IdentityScope {
    IdentityScope {
        seed: 5,
        phase: "eval".to_owned(),
        lane: absolute_lane(0, 0),
        mint: Default::default(),
    }
}

/// Validate and prepare one authored endpoint object as the eval worker does,
/// then apply the caller's prepared-client override. The override stands in
/// for any authoring path that lands the field in the validated profile (the
/// defect is the plane dropping the prepared value, not validation).
fn prepared_profile(
    endpoint: Value,
    patch: impl FnOnce(&mut ValidatedEndpointProfileV2),
) -> PreparedEndpointProfile {
    // The strict endpoint wire requires every materialized member; fixtures
    // author a partial object over the endpoint owner's declared defaults.
    let mut endpoint_value = serde_json::to_value(
        aiperf_core::config::model::endpoint::Endpoint::materialized("chat", Vec::new()),
    )
    .expect("the materialized endpoint encodes");
    endpoint_value
        .as_object_mut()
        .expect("endpoint object")
        .extend(endpoint.as_object().expect("endpoint object").clone());
    let run = aiperf_core::config::model::BenchmarkRun {
        benchmark_id: "test".to_owned(),
        artifact_dir: std::path::PathBuf::new(),
        cfg: aiperf_core::config::model::BenchmarkConfig {
            endpoint: Some(
                serde_json::from_value(endpoint_value).expect("the endpoint profile decodes"),
            ),
            ..Default::default()
        },
        cli_command: None,
        label: "test".to_owned(),
        random_seed: None,
        planned_replay_traces: Default::default(),
        authored_corpus_bounds: None,
        sweep_id: None,
        trial: 0,
        variation: None,
        variables: Default::default(),
    };
    let endpoints = aiperf_core::endpoints::EndpointRegistry::builtin().expect("builtin registry");
    let mut validated =
        aiperf_core::endpoints::profile_validation::validate_endpoint_profiles_v2(&run, &endpoints)
            .expect("the loopback profile validates")
            .into_iter()
            .next()
            .expect("one validated profile");
    patch(&mut validated);
    PreparedEndpointProfile {
        profile: validated,
        model: "mock".to_owned(),
    }
}

/// Run one agent session over the real HTTP request plane and return the
/// terminal stop plus the trial's finalized records.
fn run_agent(profile: PreparedEndpointProfile) -> (AgentStopReason, Vec<CapturedRecord>) {
    tokio::task::LocalSet::new().block_on(
        &tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("test runtime"),
        async {
            let clock: Rc<dyn Clock> = RealClock::new();
            let plane = TrialRequestPlane::open(&profile, clock, false, None, identity_scope())
                .expect("open the plane");
            let runner = plane.session_runner(Rc::new(TrajectoryStore::new()));
            let spec = (*presets::echo_spec(4, "task").expect("echo spec")).clone();
            let task = AgentTask {
                task_id: "instruction".to_owned(),
                instruction: "task".to_owned(),
                endpoint: plane.endpoint().clone(),
            };
            let trial_dir = tempfile::tempdir().expect("attempt dir");
            let outcome = runner
                .run(
                    AgentSessionRequest {
                        trajectory_metadata: None,
                        spec: Arc::new(spec),
                        task: &task,
                        tools: Some(Rc::new(presets::EchoToolDispatcher::new(
                            bytes::Bytes::from_static(b"{}"),
                        ))),
                        cancel: aiperf_workloads::agent::cancel::SessionCancel::eval(),
                        allowance: None,
                    },
                    trial_dir.path(),
                )
                .await;
            let stop = match outcome {
                AgentRunResult::Stopped(outcome) => outcome.stop,
                other => panic!("expected a stopped outcome, got {other:?}"),
            };
            let finished = plane.finish("eval").await.expect("finish the plane");
            (stop, finished.records)
        },
    )
}

/// One SSE response whose single `submit` tool call completes the session.
fn submit_sse_body() -> Vec<u8> {
    let chunk = json!({
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": {"tool_calls": [{
            "index": 0, "id": "call_0", "type": "function",
            "function": {"name": "submit", "arguments": "{}"}
        }]}, "finish_reason": "tool_calls"}],
    });
    let mut body = String::new();
    body.push_str("data: ");
    body.push_str(
        &json!({"object":"chat.completion.chunk","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}).to_string(),
    );
    body.push_str("\n\ndata: ");
    body.push_str(&chunk.to_string());
    body.push_str("\n\ndata: [DONE]\n\n");
    body.into_bytes()
}

fn write_sse(stream: &mut TcpStream, body: &[u8]) {
    let headers = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(headers.as_bytes());
    let _ = stream.write_all(body);
}

/// Drain one request's head and body so the reply never races unread bytes.
fn drain_request(stream: &mut TcpStream) {
    let mut request = Vec::new();
    let mut chunk = [0_u8; 8192];
    let header_end = loop {
        if let Some(end) = request.windows(4).position(|window| window == b"\r\n\r\n") {
            break end;
        }
        match stream.read(&mut chunk) {
            Ok(0) | Err(_) => return,
            Ok(read) => request.extend_from_slice(&chunk[..read]),
        }
    };
    let headers = String::from_utf8_lossy(&request[..header_end]).into_owned();
    let body_len = headers
        .lines()
        .filter_map(|line| line.split_once(':'))
        .find(|(name, _)| name.trim().eq_ignore_ascii_case("content-length"))
        .map_or(0, |(_, value)| value.trim().parse::<usize>().unwrap_or(0));
    while request.len() < header_end + 4 + body_len {
        match stream.read(&mut chunk) {
            Ok(0) | Err(_) => return,
            Ok(read) => request.extend_from_slice(&chunk[..read]),
        }
    }
}

/// A scripted plain-HTTP server answering `count` requests with the submit
/// SSE body, optionally after a per-response delay.
fn spawn_submit_server(count: usize, delay: Duration) -> (String, Arc<AtomicUsize>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind submit server");
    let address = listener.local_addr().expect("submit server address");
    let body = submit_sse_body();
    let arrivals = Arc::new(AtomicUsize::new(0));
    let server_arrivals = arrivals.clone();
    thread::spawn(move || {
        for _ in 0..count {
            let Ok((mut stream, _)) = listener.accept() else {
                return;
            };
            server_arrivals.fetch_add(1, Ordering::SeqCst);
            let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
            let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
            drain_request(&mut stream);
            if !delay.is_zero() {
                thread::sleep(delay);
            }
            write_sse(&mut stream, &body);
        }
    });
    (format!("http://{address}"), arrivals)
}

/// A plain-TCP server that accepts and immediately closes, counting accepts:
/// each TLS-mismatch connect trial (initial + retries) costs one accept.
/// The accept loop is nonblocking with a hard deadline so the thread can
/// never outlive the test.
fn spawn_accept_counter() -> (String, Arc<AtomicUsize>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind accept counter");
    listener
        .set_nonblocking(true)
        .expect("accept counter nonblocking");
    let address = listener.local_addr().expect("accept counter address");
    let accepts = Arc::new(AtomicUsize::new(0));
    let server_accepts = accepts.clone();
    thread::spawn(move || {
        // Bound by time, not iterations: the first connect lands only after
        // the test's agent plane boots (hundreds of ms), so an iteration cap
        // would burn through the loop on idle WouldBlock spins and exit
        // before the client ever dialed. Over-retries still surface as a
        // count above the asserted 3.
        let deadline = std::time::Instant::now() + Duration::from_secs(15);
        while std::time::Instant::now() < deadline {
            match listener.accept() {
                Ok((stream, _)) => {
                    server_accepts.fetch_add(1, Ordering::SeqCst);
                    drop(stream);
                }
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(5));
                }
                Err(_) => return,
            }
        }
    });
    (format!("{address}"), accepts)
}

/// The self-signed HTTPS mock from the `aiperf` e2e `test_tls.rs` suite, reused
/// here against the trial plane.
struct TlsChatServer {
    url: String,
    runtime: Option<tokio::runtime::Runtime>,
}

impl TlsChatServer {
    fn start() -> Self {
        let std_listener = TcpListener::bind("127.0.0.1:0").expect("bind https listener");
        let port = std_listener
            .local_addr()
            .expect("https listener addr")
            .port();
        std_listener
            .set_nonblocking(true)
            .expect("set https listener nonblocking");
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .expect("build https runtime");
        // AppState::build touches tokio primitives, so it must run inside the
        // server's runtime context, not the test's sync caller.
        let _guard = runtime.enter();
        let state: Arc<AppState> = AppState::build(MockServerConfig::default().apply_flags())
            .expect("mock-server state builds");
        let router = build_router(state);
        let acceptor = tls::self_signed_acceptor().expect("build self-signed acceptor");
        runtime.spawn(async move {
            let listener = tokio::net::TcpListener::from_std(std_listener)
                .expect("adopt std listener into tokio");
            let _ = tls::serve_http(listener, router, Some(acceptor), 0).await;
        });
        // The connect probe proves the listener is bound (kernel backlog
        // accepts), not that the TLS accept task serves; the extra sleep is
        // the real slack, and the client's own connect retries absorb the rest.
        let mut reachable = false;
        for _ in 0..50 {
            if TcpStream::connect(("127.0.0.1", port)).is_ok() {
                thread::sleep(Duration::from_millis(100));
                reachable = true;
                break;
            }
            thread::sleep(Duration::from_millis(100));
        }
        assert!(
            reachable,
            "https mock on port {port} never became reachable"
        );
        Self {
            url: format!("https://127.0.0.1:{port}"),
            runtime: Some(runtime),
        }
    }
}

impl Drop for TlsChatServer {
    fn drop(&mut self) {
        if let Some(runtime) = self.runtime.take() {
            runtime.shutdown_background();
        }
    }
}

/// Authored `ssl_verify: false` must reach the trial plane: a self-signed
/// endpoint is dialed without verification, exactly as profile mode does.
#[test]
fn prepared_ssl_verify_false_is_honored_on_the_attempt_plane() {
    let server = TlsChatServer::start();
    let profile = prepared_profile(
        json!({
            "type": "chat",
            "urls": [format!("{}/v1", server.url)],
            "streaming": true,
        }),
        |validated| validated.client.ssl_verify = false,
    );
    let (stop, records) = run_agent(profile);
    let first = records.first();
    assert!(
        first.is_some_and(|record| !record.ingest.errored),
        "the prepared ssl_verify:false must reach the attempt plane (stop {stop:?}, first record {:?})",
        first.map(|record| (
            record.ingest.errored,
            record.ingest.error_details.as_ref().map(|e| e.kind)
        ))
    );
}

/// Authored `timeout_seconds` must reach the trial plane: a response slower
/// than the prepared deadline fails the request instead of succeeding late.
/// The deadline's firing is witnessed three ways: the session finishes well
/// before the server's 1.5s delay (300ms deadline + slack), the first record
/// is errored, and the session stop is a failure, not `Submitted`. Unfixed
/// head: the deadline is dropped, the slow response arrives after ~1.5s, the
/// record succeeds, and the stop is `Submitted`.
#[test]
fn prepared_timeout_seconds_is_honored_on_the_attempt_plane() {
    let (url, arrivals) = spawn_submit_server(1, Duration::from_millis(1_500));
    let profile = prepared_profile(
        json!({
            "type": "chat",
            "urls": [format!("{url}/v1")],
            "streaming": true,
        }),
        |validated| validated.client.total_timeout_ns = Some(300_000_000),
    );
    let started = std::time::Instant::now();
    let (stop, records) = run_agent(profile);
    let elapsed = started.elapsed();
    let first = records.first();
    assert!(
        elapsed < Duration::from_secs(1)
            && arrivals.load(Ordering::SeqCst) == 1
            && first.is_some_and(|record| record.ingest.errored)
            && stop != AgentStopReason::Submitted,
        "the prepared timeout must reach the attempt plane: expected the request to \
         reach the server and be cut by the deadline (stop {stop:?}, elapsed {elapsed:?}, \
         arrivals {}, first record {:?})",
        arrivals.load(Ordering::SeqCst),
        first.map(|record| (
            record.ingest.errored,
            record.ingest.error_details.as_ref().map(|e| e.kind)
        ))
    );
}

/// Authored `max_connect_retries` must reach the trial plane: connect-phase
/// failures are retried the authored number of times (1 initial + 2 retries =
/// 3 accepts). An HTTPS URL against a plain-TCP server fails every TLS
/// handshake (a connect-phase `ErrorKind::Connect`, the retried class).
/// Unfixed head: retries default to zero and the server sees one accept.
#[test]
fn prepared_connect_retries_are_honored_on_the_attempt_plane() {
    let (address, accepts) = spawn_accept_counter();
    let profile = prepared_profile(
        json!({
            "type": "chat",
            "urls": [format!("https://{address}/v1")],
            "streaming": true,
        }),
        |validated| {
            validated.client.ssl_verify = false;
            validated.client.max_connect_retries = 2;
            validated.client.connect_retry_backoff_ns = 1_000_000;
        },
    );
    let (stop, records) = run_agent(profile);
    // Let any scheduled retry attempt land before counting.
    thread::sleep(Duration::from_millis(500));
    assert_eq!(
        accepts.load(Ordering::SeqCst),
        3,
        "1 initial attempt + 2 authored retries must reach the server \
         (stop {stop:?}, first record error {:?})",
        records
            .first()
            .and_then(|r| r.ingest.error_details.as_ref().map(|e| e.kind))
    );
}

/// Control: a default prepared client is unchanged by the policy — a plain
/// loopback session still succeeds.
#[test]
fn default_prepared_client_still_completes_plain_requests() {
    let (url, _arrivals) = spawn_submit_server(1, Duration::ZERO);
    let profile = prepared_profile(
        json!({
            "type": "chat",
            "urls": [format!("{url}/v1")],
            "streaming": true,
        }),
        |_| {},
    );
    let (_stop, records) = run_agent(profile);
    let first = records.first();
    assert!(
        first.is_some_and(|record| !record.ingest.errored),
        "the default attempt plane must keep working (first record {:?})",
        first.map(|record| (
            record.ingest.errored,
            record.ingest.error_details.as_ref().map(|e| e.kind)
        ))
    );
}

/// The shared policy constructor both issuers use (trial plane,
/// shadow_replay) carries every prepared client contract field it
/// models — never defaults.
#[test]
fn policy_from_prepared_profile_carries_the_client_contract() {
    let profile = prepared_profile(
        json!({
            "type": "chat",
            "urls": ["http://127.0.0.1:1/v1"],
            "streaming": true,
        }),
        |validated| {
            validated.client.total_timeout_ns = Some(123_000_000);
            validated.client.ssl_verify = false;
            validated.client.max_connect_retries = 7;
            validated.client.connect_retry_backoff_ns = 456_000_000;
            validated.client.uds_path = Some("/tmp/agent-plane-probe.sock".to_owned());
            validated.client.proxy = Some(aiperf_core::transport_sdk::proxy::ProxyConfig {
                host: "127.0.0.1".to_owned(),
                port: 18080,
                auth_header: None,
            });
        },
    );
    let policy = ExecutionTransportPolicy::from_prepared_profile(&profile.profile);
    assert_eq!(policy.total_timeout_ns, Some(123_000_000));
    assert!(!policy.ssl_verify, "prepared ssl_verify must carry");
    assert_eq!(policy.max_connect_retries, 7);
    assert_eq!(policy.connect_retry_backoff_ns, 456_000_000);
    assert_eq!(
        policy.uds_path.as_deref(),
        Some("/tmp/agent-plane-probe.sock"),
        "prepared uds_path must carry"
    );
    assert_eq!(
        policy.proxy, profile.profile.client.proxy,
        "prepared proxy must carry"
    );
    assert_eq!(
        policy.connection_reuse, profile.profile.connection_reuse,
        "connection reuse must carry"
    );
    assert_eq!(
        policy.session_header, profile.profile.session_header,
        "session header must carry"
    );
}
