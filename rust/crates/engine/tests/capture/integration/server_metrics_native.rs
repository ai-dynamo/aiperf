// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Actual native socket scrape deadline proof.

use aiperf_core::clock::Clock;
use aiperf_core::clock::SimClock;
use aiperf_core::transport_http_wire::config::ClientConfig;
use aiperf_core::transport_http_wire::transport::http_transport::HttpTransport;
use aiperf_engine::capture::server_metrics::ServerMetricsScrapeProbe;
use aiperf_results::server_metrics::{
    HttpMetricsFetcher, MetricsFetcher, PrometheusHttpSource, ServerMetricsScrapeMode,
    ServerMetricsScrapeOutcome, ServerMetricsSource,
};
use std::{cell::Cell, rc::Rc};
use tokio::io::AsyncWriteExt;
const INTERVAL_NS: i64 = 333_000_000;

/// Over the real transport: an endpoint that sends its
/// headers and then stalls the body is bounded by the scrape deadline on
/// the injected clock.
#[test]
fn a_real_endpoint_stalling_its_body_is_bounded_by_the_scrape_deadline() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let (stalled_tx, stalled_rx) = tokio::sync::oneshot::channel();
        let server = tokio::spawn(async move {
            let mut stream = listener.accept().await.unwrap().0;
            let mut bytes = Vec::new();
            let mut chunk = [0; 1024];
            while !bytes.windows(4).any(|window| window == b"\r\n\r\n") {
                let size = stream.read(&mut chunk).await.expect("read request");
                assert!(size > 0, "request headers ended prematurely");
                bytes.extend_from_slice(&chunk[..size]);
            }
            stream
                .write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Type: text/plain; version=0.0.4\r\n\
                      Content-Length: 4096\r\n\r\n# HELP partial",
                )
                .await
                .unwrap();
            stalled_tx.send(()).unwrap();
            // Hold the connection open until the client gives up.
            let _ = stream.read(&mut chunk).await;
        });

        let sim = Rc::new(SimClock::new());
        let clock: Rc<dyn Clock> = sim.clone();
        let transport = Rc::new(HttpTransport::new(
            clock.clone(),
            ServerMetricsScrapeProbe::client_config(30_000_000_000).unwrap(),
        ));
        let source: Rc<dyn ServerMetricsSource> = Rc::new(PrometheusHttpSource::new(
            clock,
            Rc::new(HttpMetricsFetcher::new(transport)),
            format!("http://{address}/metrics"),
        ));
        let run =
            ServerMetricsScrapeProbe::new(sim.clone(), INTERVAL_NS, vec![source.clone()]).unwrap();
        // Advance virtual time only once the body has stalled, so the
        // deadline, not a race with the server, ends the scrape.
        let pump_clock = sim.clone();
        let done = Rc::new(Cell::new(false));
        let pump_done = done.clone();
        let pump = tokio::task::spawn_local(async move {
            stalled_rx.await.unwrap();
            while !pump_done.get() {
                // Real time lets the client consume what arrived (and the
                // scrape observe a fired deadline) before the next step.
                tokio::time::sleep(std::time::Duration::from_millis(20)).await;
                if let Some(at_ns) = pump_clock.next_event_time() {
                    pump_clock.advance_to(at_ns);
                }
            }
        });
        let outcome = run
            .bounded_scrape(&source, ServerMetricsScrapeMode::Boundary)
            .await;
        done.set(true);
        assert!(
            !matches!(outcome, Some(Ok(ServerMetricsScrapeOutcome::Record(_)))),
            "a truncated body never yields a record"
        );
        let ended_ns = sim.now_ns();
        assert!(
            ended_ns > 0 && ended_ns <= ServerMetricsScrapeProbe::TIMEOUT_NS,
            "bounded by the scrape deadline, ended at {ended_ns}"
        );
        pump.abort();
        server.abort();
    });
}

/// The environment read-gap override, rather than the 30-second manager
/// deadline, ends a stalled real transport read on the injected clock.
#[test]
fn scrape_read_timeout_environment_override_bounds_a_stalled_body() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::scrape_read_timeout_environment_override_bounds_a_stalled_body"
        ),
        &[("AIPERF_HTTP_METRICS_SCRAPE_READ_TIMEOUT", Some("5"))],
    ) {
        return;
    }
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let (stalled_tx, stalled_rx) = tokio::sync::oneshot::channel();
        let server = tokio::spawn(async move {
            let mut stream = listener.accept().await.unwrap().0;
            let mut bytes = Vec::new();
            let mut chunk = [0; 1024];
            while !bytes.windows(4).any(|window| window == b"\r\n\r\n") {
                let size = stream.read(&mut chunk).await.expect("read request");
                assert!(size > 0);
                bytes.extend_from_slice(&chunk[..size]);
            }
            stream
                .write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\n\
                      Content-Length: 4096\r\n\r\n# HELP partial",
                )
                .await
                .unwrap();
            stalled_tx.send(()).unwrap();
            let _ = stream.read(&mut chunk).await;
        });

        let sim = Rc::new(SimClock::new());
        let clock: Rc<dyn Clock> = sim.clone();
        let transport = Rc::new(HttpTransport::new(
            clock.clone(),
            ServerMetricsScrapeProbe::client_config(30_000_000_000).unwrap(),
        ));
        let source: Rc<dyn ServerMetricsSource> = Rc::new(PrometheusHttpSource::new(
            clock,
            Rc::new(HttpMetricsFetcher::new(transport)),
            format!("http://{address}/metrics"),
        ));
        let run =
            ServerMetricsScrapeProbe::new(sim.clone(), INTERVAL_NS, vec![source.clone()]).unwrap();
        let pump_clock = sim.clone();
        let done = Rc::new(Cell::new(false));
        let pump_done = done.clone();
        let pump = tokio::task::spawn_local(async move {
            stalled_rx.await.unwrap();
            while !pump_done.get() {
                tokio::time::sleep(std::time::Duration::from_millis(20)).await;
                if let Some(at_ns) = pump_clock.next_event_time() {
                    pump_clock.advance_to(at_ns);
                }
            }
        });
        let outcome = run
            .bounded_scrape(&source, ServerMetricsScrapeMode::Boundary)
            .await;
        done.set(true);
        assert!(!matches!(
            outcome,
            Some(Ok(ServerMetricsScrapeOutcome::Record(_)))
        ));
        assert_eq!(sim.now_ns(), 5_000_000_000);
        assert!(sim.now_ns() < ServerMetricsScrapeProbe::TIMEOUT_NS);
        pump.abort();
        server.abort();
    });
}

/// A peer that never sends a response head is bounded by the same environment
/// value, independently of the whole-scrape manager deadline.
#[test]
fn scrape_read_timeout_environment_override_bounds_a_stalled_head() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::scrape_read_timeout_environment_override_bounds_a_stalled_head"
        ),
        &[("AIPERF_HTTP_METRICS_SCRAPE_READ_TIMEOUT", Some("5"))],
    ) {
        return;
    }
    use tokio::io::AsyncReadExt;

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let (request_tx, request_rx) = tokio::sync::oneshot::channel();
        let server = tokio::spawn(async move {
            let mut stream = listener.accept().await.unwrap().0;
            let mut bytes = Vec::new();
            let mut chunk = [0; 1024];
            while !bytes.windows(4).any(|window| window == b"\r\n\r\n") {
                let size = stream.read(&mut chunk).await.expect("read request");
                assert!(size > 0);
                bytes.extend_from_slice(&chunk[..size]);
            }
            request_tx.send(()).unwrap();
            let _ = stream.read(&mut chunk).await;
        });
        let sim = Rc::new(SimClock::new());
        let clock: Rc<dyn Clock> = sim.clone();
        let config = ServerMetricsScrapeProbe::client_config(30_000_000_000).unwrap();
        assert_eq!(config.response_head_timeout_ns, None);
        assert_eq!(config.head_idle_timeout_ns, Some(5_000_000_000));
        assert_eq!(config.read_idle_timeout_ns, Some(5_000_000_000));
        let transport = Rc::new(HttpTransport::new(clock.clone(), config));
        let source: Rc<dyn ServerMetricsSource> = Rc::new(PrometheusHttpSource::new(
            clock,
            Rc::new(HttpMetricsFetcher::new(transport)),
            format!("http://{address}/metrics"),
        ));
        let run =
            ServerMetricsScrapeProbe::new(sim.clone(), INTERVAL_NS, vec![source.clone()]).unwrap();
        let driver_clock = sim.clone();
        let driver = tokio::task::spawn_local(async move {
            request_rx.await.unwrap();
            let at = driver_clock.next_event_time().expect("response-head timer");
            driver_clock.advance_to(at);
        });
        let outcome = run
            .bounded_scrape(&source, ServerMetricsScrapeMode::Boundary)
            .await;
        assert!(!matches!(
            outcome,
            Some(Ok(ServerMetricsScrapeOutcome::Record(_)))
        ));
        assert_eq!(sim.now_ns(), 5_000_000_000);
        assert!(sim.now_ns() < ServerMetricsScrapeProbe::TIMEOUT_NS);
        driver.abort();
        server.abort();
    });
}

/// An environment override must affect the real request, not just its parsed policy.
#[test]
fn configured_whole_scrape_deadline_bounds_a_real_request_and_barrier() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::configured_whole_scrape_deadline_bounds_a_real_request_and_barrier"
        ),
        &[
            ("AIPERF_SERVER_METRICS_SCRAPE_TIMEOUT", Some("0.25")),
            ("AIPERF_SERVER_METRICS_REACHABILITY_TIMEOUT", Some("2")),
            ("AIPERF_HTTP_METRICS_SCRAPE_READ_TIMEOUT", Some("30")),
        ],
    ) {
        return;
    }
    stalled_request_deadline(
        ServerMetricsScrapeMode::Boundary,
        250_000_000,
        7_750_000_000,
    );
}

#[test]
fn configured_reachability_deadline_bounds_activation_but_not_later_scrapes() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::configured_reachability_deadline_bounds_activation_but_not_later_scrapes"
        ),
        &[
            ("AIPERF_SERVER_METRICS_SCRAPE_TIMEOUT", Some("7")),
            ("AIPERF_SERVER_METRICS_REACHABILITY_TIMEOUT", Some("2")),
            ("AIPERF_HTTP_METRICS_SCRAPE_READ_TIMEOUT", Some("30")),
        ],
    ) {
        return;
    }
    stalled_request_deadline(
        ServerMetricsScrapeMode::Activation,
        2_000_000_000,
        28_000_000_000,
    );
    stalled_request_deadline(
        ServerMetricsScrapeMode::Boundary,
        7_000_000_000,
        28_000_000_000,
    );
}

fn stalled_request_deadline(mode: ServerMetricsScrapeMode, deadline_ns: i64, barrier_ns: i64) {
    use tokio::io::AsyncReadExt;
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let (received_tx, received_rx) = tokio::sync::oneshot::channel();
        let server = tokio::spawn(async move {
            let mut stream = listener.accept().await.unwrap().0;
            read_request(&mut stream).await;
            received_tx.send(()).unwrap();
            let _ = stream.read(&mut [0; 1]).await;
        });
        let sim = Rc::new(SimClock::new());
        let config = ServerMetricsScrapeProbe::client_config(99_000_000_000).unwrap();
        assert_eq!(config.connect_timeout_ns, Some(2_000_000_000));
        let source: Rc<dyn ServerMetricsSource> = Rc::new(PrometheusHttpSource::new(
            sim.clone(),
            Rc::new(HttpMetricsFetcher::new(Rc::new(HttpTransport::new(
                sim.clone(),
                config,
            )))),
            format!("http://{address}/metrics"),
        ));
        let run =
            ServerMetricsScrapeProbe::new(sim.clone(), INTERVAL_NS, vec![source.clone()]).unwrap();
        assert_eq!(run.warmup_barrier_budget_ns(), barrier_ns);
        let driver_clock = sim.clone();
        let driver = tokio::task::spawn_local(async move {
            received_rx.await.unwrap();
            assert_eq!(driver_clock.next_event_time(), Some(deadline_ns));
            driver_clock.advance_to(deadline_ns);
        });
        assert!(
            run.bounded_scrape(&source, mode).await.is_none(),
            "whole deadline must win over the read-gap timer"
        );
        assert_eq!(sim.now_ns(), deadline_ns);
        driver.await.unwrap();
        server.abort();
    });
}

async fn read_request(stream: &mut tokio::net::TcpStream) -> String {
    use tokio::io::AsyncReadExt;
    let mut bytes = Vec::new();
    let mut chunk = [0; 1024];
    while !bytes.windows(4).any(|window| window == b"\r\n\r\n") {
        let size = stream.read(&mut chunk).await.unwrap();
        assert!(size > 0);
        bytes.extend_from_slice(&chunk[..size]);
        assert!(bytes.len() <= 16 * 1024);
    }
    String::from_utf8(bytes).unwrap()
}

/// Record exact wire headers before replying; no clocks or external services.
async fn reply_once(response: String) -> (String, tokio::task::JoinHandle<String>) {
    use tokio::io::AsyncWriteExt;
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let task = tokio::spawn(async move {
        let mut stream = listener.accept().await.unwrap().0;
        let request = read_request(&mut stream).await;
        stream.write_all(response.as_bytes()).await.unwrap();
        request
    });
    (format!("http://{address}/metrics"), task)
}

/// Header names are case-insensitive, but the Base64 credential bytes are not.
fn authorization_header(request: &str) -> Option<&str> {
    request.lines().find_map(|line| {
        let (name, value) = line.split_once(':')?;
        name.eq_ignore_ascii_case("authorization")
            .then(|| value.trim())
    })
}

#[test]
fn direct_url_basic_auth_is_scrape_local_and_stripped_on_foreign_redirects() {
    use aiperf_core::transport_http_wire::models::RequestConfig;
    use aiperf_results::server_metrics::MetricsFetcher;
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let sim = Rc::new(SimClock::new());
        let transport = Rc::new(HttpTransport::new(sim, ServerMetricsScrapeProbe::client_config(10_000_000_000).unwrap()));
        let ok = "HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
        let (inference_url, inference) = reply_once(ok.into()).await;
        transport.get(&RequestConfig::new(inference_url).header("Authorization", "Bearer inference-canary").header("X-Inference-Only", "private-inference-canary")).await;
        assert!(inference.await.unwrap().contains("inference-canary"));
        let (foreign_url, foreign) = reply_once(ok.into()).await;
        let (url, origin) = reply_once(format!("HTTP/1.1 302 Found\r\nLocation: {foreign_url}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")).await;
        let authenticated = url.replacen("http://", "http://scrape-user:p%3Aass@", 1);
        let record = HttpMetricsFetcher::new(transport.clone()).fetch(&authenticated).await;
        assert_eq!(record.status, Some(200));
        let origin = origin.await.unwrap();
        // `%3A` is the colon; the following `ass` completes the password `p:ass`.
        assert_eq!(authorization_header(&origin), Some("Basic c2NyYXBlLXVzZXI6cDphc3M="));
        assert!(!origin.contains("scrape-user:p"));
        assert!(!origin.contains("inference-canary"));
        assert!(!origin.to_ascii_lowercase().contains("x-inference-only"));
        let foreign = foreign.await.unwrap().to_ascii_lowercase();
        assert!(!foreign.contains("authorization:"));
        assert!(!foreign.contains("scrape-user"));
        assert!(!foreign.contains("inference-canary"));
        // A later credential-free scrape through the same transport cannot inherit Basic.
        let (plain_url, plain) = reply_once(ok.into()).await;
        HttpMetricsFetcher::new(transport.clone()).fetch(&plain_url).await;
        assert!(!plain.await.unwrap().to_ascii_lowercase().contains("authorization:"));
        // Error-body echoes and invalid credential derivation must not reach diagnostics.
        let echo = "scrape-user p:ass c2NyYXBlLXVzZXI6cDphc3M=";
        let (error_url, error_request) = reply_once(format!("HTTP/1.1 401 Unauthorized\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{echo}", echo.len())).await;
        let error_url = error_url.replacen("http://", "http://scrape-user:p%3Aass@", 1);
        let failed = HttpMetricsFetcher::new(transport.clone()).fetch(&error_url).await;
        error_request.await.unwrap();
        let diagnostics = format!("{failed:?}");
        for secret in ["scrape-user", "p:ass", "c2NyYXBlLXVzZXI6cDphc3M="] {
            assert!(!diagnostics.contains(secret));
        }
        let rejected = HttpMetricsFetcher::new(transport).fetch("http://bad%3Auser:private-canary@127.0.0.1:1/metrics").await;
        assert!(rejected.error.is_some());
        assert!(!format!("{rejected:?}").contains("private-canary"));
    });
}

#[test]
fn authenticated_relative_redirects_retain_auth_without_userinfo_in_the_target() {
    use aiperf_results::server_metrics::MetricsFetcher;
    use tokio::io::AsyncWriteExt;
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let mut requests = Vec::new();
            for response in [
                "HTTP/1.1 302 Found\r\nLocation: /other-metrics\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                "HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            ] {
                let mut stream = listener.accept().await.unwrap().0;
                requests.push(read_request(&mut stream).await);
                stream.write_all(response.as_bytes()).await.unwrap();
            }
            requests
        });
        let transport = Rc::new(HttpTransport::new(Rc::new(SimClock::new()), ServerMetricsScrapeProbe::client_config(10_000_000_000).unwrap()));
        let record = HttpMetricsFetcher::new(transport).fetch(&format!("http://scrape-user:p%3Aass@{address}/metrics")).await;
        assert_eq!(record.status, Some(200));
        let requests = server.await.unwrap();
        assert!(requests[0].starts_with("GET /metrics HTTP/1.1"));
        assert!(requests[1].starts_with("GET /other-metrics HTTP/1.1"));
        for request in requests {
            assert_eq!(authorization_header(&request), Some("Basic c2NyYXBlLXVzZXI6cDphc3M="));
            assert!(!request.contains("scrape-user:p"));
        }
    });
}

#[test]
fn content_type_diagnostics_redact_credentials_before_case_normalization() {
    use aiperf_core::model::exchange::redact::ENV_REDACTED_VALUE;
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let (url, request) = reply_once("HTTP/1.1 200 OK\r\nContent-Type: Application/Json; charset=PaSsCanary\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}".into()).await;
        let clock = Rc::new(SimClock::new());
        let transport = Rc::new(HttpTransport::new(clock.clone(), ServerMetricsScrapeProbe::client_config(10_000_000_000).unwrap()));
        // Exercise the content-type diagnostic itself, not a failed second
        // connection from the `/metrics` -> `/prometheus/metrics` fallback.
        let url = url.replacen("/metrics", "/prometheus/metrics", 1);
        let source = PrometheusHttpSource::new(clock, Rc::new(HttpMetricsFetcher::new(transport)), url.replacen("http://", "http://scrape-user:PaSsCanary@", 1));
        let error = source.scrape(ServerMetricsScrapeMode::Activation).await.unwrap_err().to_string();
        assert!(request.await.unwrap().starts_with("GET /prometheus/metrics HTTP/1.1\r\n"));
        assert!(!error.contains("PaSsCanary"));
        assert!(!error.contains("passcanary"));
        assert!(error.contains(&format!("Application/Json; charset={ENV_REDACTED_VALUE}")), "{error}");
    });
}

async fn read_head<S>(stream: &mut S) -> String
where
    S: tokio::io::AsyncReadExt + Unpin,
{
    let mut bytes = Vec::new();
    loop {
        let mut chunk = [0; 1024];
        let size = stream.read(&mut chunk).await.expect("read request");
        assert!(size > 0, "request headers ended prematurely");
        bytes.extend_from_slice(&chunk[..size]);
        if bytes.windows(4).any(|window| window == b"\r\n\r\n") {
            break;
        }
    }
    String::from_utf8(bytes).expect("ascii request headers")
}

async fn read_optional_head<S>(stream: &mut S) -> Option<String>
where
    S: tokio::io::AsyncReadExt + Unpin,
{
    let mut bytes = Vec::new();
    loop {
        let mut chunk = [0; 1024];
        let size = stream.read(&mut chunk).await.expect("read request");
        if size == 0 {
            assert!(bytes.is_empty(), "connection ended inside a request head");
            return None;
        }
        bytes.extend_from_slice(&chunk[..size]);
        if bytes.windows(4).any(|window| window == b"\r\n\r\n") {
            return Some(String::from_utf8(bytes).expect("ascii request headers"));
        }
    }
}

struct MetricsTunnel {
    connect: String,
    request: String,
    peer: std::net::SocketAddr,
    stream: tokio_rustls::server::TlsStream<tokio::net::TcpStream>,
}

const PROXY_ACQUISITION_STEP_NS: i64 = 25_000_000;

async fn accept_metrics_tunnel(
    proxy: &tokio::net::TcpListener,
    acceptor: &tokio_rustls::TlsAcceptor,
    clock: &Rc<SimClock>,
) -> MetricsTunnel {
    let (mut stream, peer) = proxy.accept().await.unwrap();
    let connect = read_head(&mut stream).await.to_ascii_lowercase();
    assert!(
        connect.starts_with("connect metrics.invalid:443 http/1.1"),
        "{connect}"
    );
    // This is inside proxy acquisition: the client has dialed the proxy but
    // cannot send its tunneled GET until the CONNECT and TLS handshake finish.
    clock.advance_to(clock.now_ns() + PROXY_ACQUISITION_STEP_NS);
    stream
        .write_all(b"HTTP/1.1 200 Connection established\r\n\r\n")
        .await
        .unwrap();
    let mut stream = acceptor.accept(stream).await.unwrap();
    let request = read_head(&mut stream).await.to_ascii_lowercase();
    assert!(request.starts_with("get /metrics http/1.1"), "{request}");
    const BODY: &str = "# HELP test_metric counter\n# TYPE test_metric counter\ntest_metric 1\n";
    stream
        .write_all(
            format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n{}",
                BODY.len(),
                BODY
            )
            .as_bytes(),
        )
        .await
        .unwrap();
    MetricsTunnel {
        connect,
        request,
        peer,
        stream,
    }
}

/// Two ambient-proxied scrapes through one transport open distinct live
/// tunnels, and each scrape's trace includes its controlled acquisition time.
#[test]
fn repeated_proxy_scrapes_open_fresh_connections_and_include_latency() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::repeated_proxy_scrapes_open_fresh_connections_and_include_latency"
        ),
        &[
            ("AIPERF_HTTP_TRUST_ENV", None),
            ("HTTP_PROXY", None),
            ("HTTPS_PROXY", None),
            ("ALL_PROXY", None),
            ("NO_PROXY", None),
            ("http_proxy", None),
            ("https_proxy", None),
            ("all_proxy", None),
            ("no_proxy", None),
        ],
    ) {
        return;
    }

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        use tokio_rustls::TlsAcceptor;

        let rcgen::CertifiedKey { cert, key_pair } =
            rcgen::generate_simple_self_signed(vec!["localhost".to_owned()]).unwrap();
        let server_config = rustls::ServerConfig::builder_with_provider(std::sync::Arc::new(
            rustls::crypto::aws_lc_rs::default_provider(),
        ))
        .with_safe_default_protocol_versions()
        .unwrap()
        .with_no_client_auth()
        .with_single_cert(
            vec![cert.der().clone()],
            rustls::pki_types::PrivatePkcs8KeyDer::from(key_pair.serialize_der()).into(),
        )
        .unwrap();
        let acceptor = TlsAcceptor::from(std::sync::Arc::new(server_config));
        let proxy = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let proxy_address = proxy.local_addr().unwrap();
        let _trust =
            aiperf_test_support::env_guard::EnvVarRestore::set("AIPERF_HTTP_TRUST_ENV", "true");
        let _proxy = aiperf_test_support::env_guard::EnvVarRestore::set(
            "HTTPS_PROXY",
            format!("http://{proxy_address}"),
        );
        let _no_proxy = aiperf_test_support::env_guard::EnvVarRestore::unset("NO_PROXY");
        let _no_proxy_lowercase =
            aiperf_test_support::env_guard::EnvVarRestore::unset("no_proxy");

        let sim = Rc::new(SimClock::new());
        let server_clock = sim.clone();
        let server = tokio::task::spawn_local(async move {
            let MetricsTunnel {
                connect: first_connect,
                request: first_request,
                peer: first_peer,
                mut stream,
            } = accept_metrics_tunnel(&proxy, &acceptor, &server_clock).await;
            let second_accept = accept_metrics_tunnel(&proxy, &acceptor, &server_clock);
            tokio::pin!(second_accept);
            let second = tokio::select! {
                second = &mut second_accept => second,
                reused = read_optional_head(&mut stream) => {
                    if let Some(second_get) = reused {
                        // Complete the client request so a reuse regression fails
                        // this test instead of deadlocking the fixture.
                        stream
                            .write_all(
                                b"HTTP/1.1 500 Connection Reused\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                            )
                            .await
                            .unwrap();
                        panic!("second scrape reused the first tunnel: {second_get}");
                    }
                    // A one-shot client may close its old tunnel. EOF is not
                    // reuse; only another request head on this stream is. Await
                    // the same accept instead of cancelling an in-progress
                    // CONNECT/TLS handshake and waiting for a third connection.
                    second_accept.await
                }
            };
            vec![
                (first_connect, first_request, first_peer),
                (second.connect, second.request, second.peer),
            ]
        });

        let clock: Rc<dyn Clock> = sim.clone();
        let config = ServerMetricsScrapeProbe::client_config(30_000_000_000).unwrap();
        assert!(config.proxy_from_env);
        assert!(config.proxy.is_none());
        let transport = Rc::new(HttpTransport::new(
            clock,
            ClientConfig {
                ssl_verify: false,
                ..config
            },
        ));
        let fetcher = HttpMetricsFetcher::new(transport);
        let first = fetcher.fetch("https://metrics.invalid/metrics").await;
        let second = fetcher.fetch("https://metrics.invalid/metrics").await;
        for record in [&first, &second] {
            assert!(record.error.is_none(), "{:?}", record.error);
            assert_eq!(record.status, Some(200));
            let trace = record.trace.as_ref().expect("connection trace");
            assert!(trace.connection_reused_ns.is_none());
            let connect_start = trace.tcp_connect_start_ns.expect("TCP start");
            let connect_end = trace.tcp_connect_end_ns.expect("TCP/TLS end");
            assert!(trace.tls_connect_start_ns.is_some());
            assert!(trace.tls_connect_end_ns.is_some());
            assert_eq!(
                connect_end - connect_start,
                PROXY_ACQUISITION_STEP_NS,
                "the controlled proxy acquisition must be inside the trace"
            );
            let latency = record.end_ns.expect("completed scrape") - record.start_ns;
            assert!(latency >= PROXY_ACQUISITION_STEP_NS);
        }

        let tunnels = server.await.unwrap();
        assert_eq!(tunnels.len(), 2);
        assert_ne!(tunnels[0].2, tunnels[1].2, "distinct proxy connections");
        for (connect, request, _) in tunnels {
            assert!(
                connect.starts_with("connect metrics.invalid:443 http/1.1"),
                "{connect}"
            );
            assert!(request.starts_with("get /metrics http/1.1"), "{request}");
        }
    });
}

/// `AIPERF_HTTP_TRUST_ENV=true` routes a server-metrics scrape through the
/// ambient proxy, matching the oracle's `trust_env=AioHttpDefaults.TRUST_ENV`
/// metrics session (`base_metrics_collector_mixin.py`). The proxy fixture is
/// the only responder, so a parsed Prometheus body proves the scrape traversed
/// it.
///
/// The proxy decision reads the process environment, so this runs in a fresh
/// child with every proxy variable controlled.
#[test]
fn trust_env_routes_a_metrics_scrape_through_the_ambient_proxy() {
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::trust_env_routes_a_metrics_scrape_through_the_ambient_proxy"
        ),
        &[
            ("AIPERF_HTTP_TRUST_ENV", None),
            ("HTTP_PROXY", None),
            ("HTTPS_PROXY", None),
            ("ALL_PROXY", None),
            ("NO_PROXY", None),
            ("http_proxy", None),
            ("https_proxy", None),
            ("all_proxy", None),
            ("no_proxy", None),
        ],
    ) {
        return;
    }

    const BODY: &str = "# HELP up 1\nup 1\n";
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let proxy_port = listener.local_addr().unwrap().port();
    let hits = Arc::new(AtomicUsize::new(0));
    let proxy_hits = hits.clone();
    std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let read_head = |stream: &mut std::net::TcpStream| {
            let mut head = Vec::new();
            let mut byte = [0_u8; 1];
            while !head.ends_with(b"\r\n\r\n") {
                stream.read_exact(&mut byte).unwrap();
                head.push(byte[0]);
            }
            String::from_utf8(head).unwrap()
        };
        let connect = read_head(&mut stream);
        assert!(connect.starts_with("CONNECT "), "not a CONNECT: {connect}");
        proxy_hits.fetch_add(1, Ordering::SeqCst);
        stream
            .write_all(b"HTTP/1.1 200 Connection Established\r\n\r\n")
            .unwrap();
        let request = read_head(&mut stream);
        assert!(
            request.starts_with("GET /metrics "),
            "not a metrics GET: {request}"
        );
        let wire = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/plain; version=0.0.4\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{BODY}",
            BODY.len()
        );
        stream.write_all(wire.as_bytes()).unwrap();
    });

    let _trust =
        aiperf_test_support::env_guard::EnvVarRestore::set("AIPERF_HTTP_TRUST_ENV", "true");
    let _proxy = aiperf_test_support::env_guard::EnvVarRestore::set(
        "HTTP_PROXY",
        format!("http://127.0.0.1:{proxy_port}"),
    );
    let _no_proxy = aiperf_test_support::env_guard::EnvVarRestore::unset("NO_PROXY");

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let sim = Rc::new(SimClock::new());
        let clock: Rc<dyn Clock> = sim.clone();
        let transport = Rc::new(HttpTransport::new(
            clock,
            ServerMetricsScrapeProbe::client_config(30_000_000_000).unwrap(),
        ));
        let fetcher = HttpMetricsFetcher::new(transport);
        let record = fetcher
            .fetch("http://metrics-fixture.invalid/metrics")
            .await;
        assert!(record.error.is_none(), "{:?}", record.error);
        assert_eq!(record.status, Some(200));
        let body = record
            .responses
            .iter()
            .find_map(|response| match response {
                aiperf_core::model::exchange::measure::Response::Text(text) => {
                    Some(text.text.clone())
                }
                _ => None,
            })
            .expect("the scrape body must be retained");
        assert!(body.contains("up 1"), "unexpected body: {body}");
    });
    assert_eq!(
        hits.load(Ordering::SeqCst),
        1,
        "the scrape must traverse the ambient proxy exactly once"
    );
}
