// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The scrape request target at the real transport boundary.
//!
//! The unit-level `MockFetcher` asserts the URL the source *hands* the
//! transport, which is one step short of the wire. These tests drive the real
//! [`HttpMetricsFetcher`] over a loopback listener and assert the raw request
//! line, so a path buried in the query fails even if the string handed to the
//! fetcher looked right.

use std::rc::Rc;
use std::time::Duration;

use aiperf_core::clock::Clock;
use aiperf_core::clock::SimClock;
use aiperf_core::transport_http_wire::config::ClientConfig;
use aiperf_core::transport_http_wire::transport::http_transport::HttpTransport;
use aiperf_results::server_metrics::{
    HttpMetricsFetcher, PrometheusHttpSource, ServerMetricsScrapeMode, ServerMetricsScrapeOutcome,
    ServerMetricsSource,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::task::LocalSet;

/// How long the scripted listener may wait for a scrape request before the
/// test fails instead of hanging until the job timeout.
const REQUEST_BUDGET: Duration = Duration::from_secs(5);

/// Read one complete request head from `stream`.
async fn read_request_head(stream: &mut tokio::net::TcpStream) -> String {
    let mut bytes = Vec::new();
    loop {
        let mut chunk = [0_u8; 1024];
        let size = stream.read(&mut chunk).await.expect("read the request");
        assert!(size > 0, "request headers ended prematurely");
        bytes.extend_from_slice(&chunk[..size]);
        assert!(bytes.len() <= 16 * 1024);
        if bytes.windows(4).any(|window| window == b"\r\n\r\n") {
            break;
        }
    }
    String::from_utf8(bytes).expect("the request head is UTF-8")
}

/// Write one complete HTTP response and close the connection.
async fn reply(stream: &mut tokio::net::TcpStream, content_type: &str, body: &str) {
    let response = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream
        .write_all(response.as_bytes())
        .await
        .expect("write the scrape response");
    stream.flush().await.expect("flush the scrape response");
}

/// Accept one connection, return its request line, and answer with a minimal
/// Prometheus exposition.
async fn serve_one_scrape(listener: &tokio::net::TcpListener) -> String {
    let (mut stream, _) = tokio::time::timeout(REQUEST_BUDGET, listener.accept())
        .await
        .expect("the scrape request never arrived")
        .expect("accept a scrape connection");
    let head = read_request_head(&mut stream).await;
    let request_line = head.lines().next().expect("a request line").to_string();
    reply(&mut stream, "text/plain", "# TYPE up gauge\nup 1\n").await;
    request_line
}

fn source_for(fetcher: Rc<HttpMetricsFetcher>, authored_url: &str) -> PrometheusHttpSource {
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    PrometheusHttpSource::new(clock, fetcher, authored_url)
}

/// A query-bearing `--url` must reach the wire as `GET /metrics?<query>`, not
/// `GET /?<query>/metrics`. The raw request line is the assertion.
#[tokio::test(flavor = "current_thread")]
async fn a_query_bearing_endpoint_puts_the_metrics_path_in_the_request_target() {
    LocalSet::new()
        .run_until(async {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
                .await
                .expect("bind a loopback listener");
            let address = listener.local_addr().expect("listener address");
            let server = tokio::task::spawn_local(async move { serve_one_scrape(&listener).await });

            let transport = HttpTransport::new(Rc::new(SimClock::new()), ClientConfig::default());
            let fetcher = Rc::new(HttpMetricsFetcher::new(Rc::new(transport)));
            let source = source_for(
                fetcher,
                &format!("http://{address}/?api-version=2024-01-01"),
            );

            let outcome = source
                .scrape(ServerMetricsScrapeMode::Activation)
                .await
                .expect("the query-bearing endpoint activates");
            assert!(matches!(outcome, ServerMetricsScrapeOutcome::Record(_)));

            let request_line = server.await.expect("the scripted server finished");
            assert_eq!(
                request_line, "GET /metrics?api-version=2024-01-01 HTTP/1.1",
                "the query belongs after the endpoint path, never before it"
            );
        })
        .await;
}

/// The `/prometheus/metrics` fallback must reach the wire with the operator's
/// query after the swapped path.
#[tokio::test(flavor = "current_thread")]
async fn the_prometheus_fallback_keeps_the_query_after_the_swapped_path() {
    LocalSet::new()
        .run_until(async {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
                .await
                .expect("bind a loopback listener");
            let address = listener.local_addr().expect("listener address");
            let server = tokio::task::spawn_local(async move {
                let (mut stream, _) = tokio::time::timeout(REQUEST_BUDGET, listener.accept())
                    .await
                    .expect("the primary scrape request never arrived")
                    .expect("accept the primary scrape connection");
                let primary_line = read_request_head(&mut stream)
                    .await
                    .lines()
                    .next()
                    .expect("a request line")
                    .to_string();
                // A 200 non-Prometheus answer is what triggers the fallback.
                reply(&mut stream, "application/json", "[{\"iteration_stats\":1}]").await;
                drop(stream);

                let fallback_line = serve_one_scrape(&listener).await;
                (primary_line, fallback_line)
            });

            let transport = HttpTransport::new(Rc::new(SimClock::new()), ClientConfig::default());
            let fetcher = Rc::new(HttpMetricsFetcher::new(Rc::new(transport)));
            let source = source_for(fetcher, &format!("http://{address}/metrics?tenant=blue"));

            let outcome = source
                .scrape(ServerMetricsScrapeMode::Boundary)
                .await
                .expect("the query-bearing endpoint falls back");
            assert!(matches!(outcome, ServerMetricsScrapeOutcome::Record(_)));

            let (primary_line, fallback_line) = server.await.expect("the scripted server finished");
            assert_eq!(primary_line, "GET /metrics?tenant=blue HTTP/1.1");
            assert_eq!(
                fallback_line, "GET /prometheus/metrics?tenant=blue HTTP/1.1",
                "the fallback swaps the path and keeps the operator's query"
            );
        })
        .await;
}
