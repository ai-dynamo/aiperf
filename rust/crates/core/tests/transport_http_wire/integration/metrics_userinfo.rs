// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Server-metrics URL userinfo derives `Authorization: Basic …`.
//!
//! aiohttp's `ClientRequest.update_host` turns a URL's userinfo into a Basic
//! auth header (`_basic_auth_no_warn(url.user, url.password)`), so the oracle's
//! metrics scrape authenticates against a protected `/metrics` endpoint. The
//! native metrics fetch must derive the same header.

use std::io::Write as _;
use std::net::TcpListener;
use std::rc::Rc;
use std::thread;

use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;
use aiperf_core::transport_http_wire::config::ClientConfig;
use aiperf_core::transport_http_wire::models::RequestConfig;
use aiperf_core::transport_http_wire::transport::http_transport::HttpTransport;

use crate::transport_http_wire_integration::sync_request::read_request_head;
use crate::transport_http_wire_integration::transport_http::run_local;

/// base64("user:pass"), the RFC 7617 value aiohttp derives from `user:pass@`.
const EXPECTED_AUTHORIZATION: &str = "Basic dXNlcjpwYXNz";

/// Serve one request, returning the received head so the test can inspect it.
fn serve_once(body: &'static str) -> (String, thread::JoinHandle<String>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind fixture");
    let address = listener.local_addr().expect("fixture address");
    let handle = thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept one request");
        let head = read_request_head(&mut stream);
        let wire = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        stream
            .write_all(wire.as_bytes())
            .expect("write fixture response");
        head
    });
    (format!("http://user:pass@{address}/metrics"), handle)
}

#[test]
fn metrics_url_userinfo_becomes_basic_authorization() {
    run_local(async {
        let (url, server) = serve_once("up 1\n");
        let clock: Rc<dyn Clock> = RealClock::new();
        let transport = HttpTransport::new(clock, ClientConfig::default());
        let record = transport.get_metrics(&RequestConfig::new(url)).await;

        assert!(record.error.is_none(), "{:?}", record.error);
        assert_eq!(record.status, Some(200));

        let head = server.join().expect("fixture thread");
        let authorization = head
            .lines()
            .find_map(|line| {
                let (name, value) = line.split_once(':')?;
                name.eq_ignore_ascii_case("authorization")
                    .then(|| value.trim().to_owned())
            })
            .expect("the scrape must carry an Authorization header");
        assert_eq!(authorization, EXPECTED_AUTHORIZATION);
        // The credential must not leak into the request target or Host.
        let request_line = head.lines().next().expect("request line");
        assert_eq!(request_line, "GET /metrics HTTP/1.1");
        assert!(!head.contains("user:pass"), "raw userinfo leaked: {head}");
    });
}

#[test]
fn metrics_userinfo_without_a_derivable_credential_fails_before_the_wire() {
    run_local(async {
        let clock: Rc<dyn Clock> = RealClock::new();
        let transport = HttpTransport::new(clock, ClientConfig::default());
        // A colon in the login is refused pre-wire by the oracle's RFC 7617
        // rule; the fetch reports that diagnostic instead of dialing.
        let record = transport
            .get_metrics(&RequestConfig::new("http://u%3Ax:p@127.0.0.1:1/metrics"))
            .await;
        assert!(
            record.end_ns.is_some(),
            "failed scrape must have a terminal timestamp"
        );
        let error = record.error.expect("an undecodable credential must fail");
        assert!(
            error.message.contains("not allowed in login"),
            "{}",
            error.message
        );
        assert_eq!(record.status, None, "no request may reach the wire");
    });
}

#[test]
fn metrics_userinfo_outside_latin1_fails_without_disclosing_the_credential() {
    run_local(async {
        let clock: Rc<dyn Clock> = RealClock::new();
        let transport = HttpTransport::new(clock, ClientConfig::default());
        // `€` (U+20AC) in the password cannot encode latin-1: the scrape fails
        // pre-wire, and its persisted error must not echo the character.
        let record = transport
            .get_metrics(&RequestConfig::new(
                "http://user:PWHEAD%E2%82%ACPWTAIL@127.0.0.1:1/metrics",
            ))
            .await;
        assert_eq!(record.status, None, "no request may reach the wire");
        let error = record.error.expect("a non-latin-1 credential must fail");
        assert!(
            error.message.contains("outside the latin-1 range"),
            "{}",
            error.message
        );
        let serialized = serde_json::to_string(&error).expect("serialize error details");
        for private in [
            "\u{20ac}", "%E2", "20ac", "20AC", "8364", "PWHEAD", "PWTAIL",
        ] {
            assert!(
                !serialized.contains(private),
                "{private:?} leaked into {serialized}"
            );
        }
    });
}
