// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Loopback redirect behavior at the pooled HTTP transport boundary.

use std::io::Write as _;
use std::rc::Rc;
use std::time::Duration;

use aiperf_core::clock::SimClock;
use aiperf_core::model::exchange::measure::ErrorKind;
use aiperf_core::model::exchange::measure::Response;
use aiperf_core::transport_http_wire::client::wire_headers::HeaderDict;
use aiperf_core::transport_http_wire::config::ClientConfig;
use aiperf_core::transport_http_wire::models::RequestConfig;
use aiperf_core::transport_http_wire::transport::http_transport::HttpTransport;
use aiperf_core::transport_http_wire::transport::inline_media::{HttpMediaFetcher, MediaFetcher};
use bytes::Bytes;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

use crate::transport_http_wire_integration::sync_request::{read_request, read_request_head};

async fn request_headers(stream: &mut tokio::net::TcpStream) -> String {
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
    String::from_utf8(bytes).expect("ascii request")
}

async fn request_with_body(stream: &mut tokio::net::TcpStream) -> (String, Vec<u8>) {
    let mut bytes = Vec::new();
    let header_end = loop {
        let mut chunk = [0; 1024];
        let size = stream.read(&mut chunk).await.expect("read request");
        assert!(size > 0, "request headers ended prematurely");
        bytes.extend_from_slice(&chunk[..size]);
        if let Some(start) = bytes.windows(4).position(|window| window == b"\r\n\r\n") {
            break start + 4;
        }
    };
    let headers = String::from_utf8(bytes[..header_end].to_vec()).expect("ascii headers");
    let length: usize = headers
        .lines()
        .find_map(|line| {
            line.split_once(':').and_then(|(name, value)| {
                name.eq_ignore_ascii_case("content-length")
                    .then(|| value.trim().parse().expect("numeric Content-Length"))
            })
        })
        .expect("POST has Content-Length");
    let mut body = bytes[header_end..].to_vec();
    if body.len() < length {
        let received = body.len();
        body.resize(length, 0);
        stream
            .read_exact(&mut body[received..])
            .await
            .expect("read complete request body");
    }
    body.truncate(length);
    (headers, body)
}

#[test]
fn unsigned_same_origin_temporary_redirect_reaches_final_response() {
    const BODY: &[u8] = b"{\"prompt\":\"same-body-after-307\"}";
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut initial, _) = listener.accept().await.unwrap();
            let (first, first_body) = request_with_body(&mut initial).await;
            assert!(first.starts_with("POST /start HTTP/1.1"), "{first}");
            assert_eq!(first_body, BODY);
            initial
                .write_all(b"HTTP/1.1 307 Temporary Redirect\r\nLocation: /final\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                .await
                .unwrap();
            drop(initial);

            let (mut final_stream, _) = tokio::time::timeout(Duration::from_secs(3), listener.accept())
                .await
                .expect("redirected request")
                .unwrap();
            let (second, second_body) = request_with_body(&mut final_stream).await;
            assert!(second.starts_with("POST /final HTTP/1.1"), "{second}");
            assert_eq!(second_body, first_body, "307 must replay exact body bytes");
            final_stream
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 11\r\nConnection: close\r\n\r\n{\"ok\":true}")
                .await
                .unwrap();
        });

        let transport = HttpTransport::new(Rc::new(SimClock::new()), ClientConfig::default());
        let record = transport
            .send_request_bytes(
                &RequestConfig::new(format!("http://{address}/start")),
                Bytes::from_static(BODY),
                false,
                |_| {},
            )
            .await;
        assert!(record.error.is_none(), "unexpected error: {:?}", record.error);
        assert_eq!(record.status, Some(200));
        server.await.unwrap();
    });
}

#[test]
fn prepared_redirect_replays_generated_headers() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut initial, _) = listener.accept().await.unwrap();
            let first = request_headers(&mut initial).await.to_ascii_lowercase();
            assert!(first.starts_with("post /start http/1.1"));
            initial
                .write_all(b"HTTP/1.1 307 Temporary Redirect\r\nLocation: /final\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                .await
                .unwrap();
            drop(initial);

            let (mut final_stream, _) = listener.accept().await.unwrap();
            let second = request_headers(&mut final_stream).await.to_ascii_lowercase();
            assert!(second.starts_with("post /final http/1.1"));
            for header in [
                concat!("user-agent: aiperf/", env!("CARGO_PKG_VERSION")),
                "accept: application/json",
                "content-type: application/json",
                "x-request-id: request-42",
                "x-correlation-id: session-42",
                "x-session-affinity: session-42",
            ] {
                assert!(first.contains(header), "first request omitted {header}: {first}");
                assert!(second.contains(header), "redirect omitted {header}: {second}");
            }
            final_stream
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}")
                .await
                .unwrap();
        });

        let mut cfg = RequestConfig::new(format!("http://{address}/start"));
        cfg.request_id = Some("request-42".to_string());
        cfg.correlation_id = Some("session-42".to_string());
        let url = url::Url::parse(&cfg.url).unwrap();
        let authored = HeaderDict::from_header_list(&aiperf_core::model::exchange::headers::HeaderList::from([(
            "content-type",
            "application/json",
        )]))
        .unwrap();
        let transport = HttpTransport::new(Rc::new(SimClock::new()), ClientConfig::default());
        let record = transport
            .send_prepared_request_bytes_with_first_token_filter(
                &cfg,
                &url,
                &authored,
                Bytes::from_static(b"{}"),
                false,
                |_, _| true,
            )
            .await;
        assert_eq!(record.status, Some(200), "{:?}", record.error);
        server.await.unwrap();
    });
}

#[test]
fn followed_redirect_does_not_wait_for_an_unbounded_response_body() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut first, _) = listener.accept().await.unwrap();
            assert!(request_headers(&mut first).await.starts_with("POST /start"));
            first
                .write_all(
                    b"HTTP/1.1 302 Found\r\nLocation: /final\r\nTransfer-Encoding: chunked\r\n\r\n",
                )
                .await
                .unwrap();
            let Ok(Ok((mut second, _))) =
                tokio::time::timeout(Duration::from_millis(500), listener.accept()).await
            else {
                return false;
            };
            assert!(request_headers(&mut second).await.starts_with("GET /final"));
            second
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}")
                .await
                .unwrap();
            true
        });
        let transport = HttpTransport::new(Rc::new(SimClock::new()), ClientConfig::default());
        let record = tokio::time::timeout(
            Duration::from_secs(2),
            transport.send_request_bytes(
                &RequestConfig::new(format!("http://{address}/start")),
                Bytes::from_static(b"{}"),
                false,
                |_| {},
            ),
        )
        .await
        .expect("redirect must not wait for the unfinished first body");
        assert_eq!(record.status, Some(200), "{:?}", record.error);
        assert!(server.await.unwrap());
    });
}

/// Answer a proxy `CONNECT` for `origin` and hand back the tunnelled stream,
/// asserting the proxy credential rides the `CONNECT` itself.
async fn accept_authenticated_tunnel(
    proxy: &tokio::net::TcpListener,
    origin: &str,
) -> Option<tokio::net::TcpStream> {
    let (mut stream, _) = tokio::time::timeout(Duration::from_millis(500), proxy.accept())
        .await
        .ok()?
        .unwrap();
    let connect = request_headers(&mut stream).await.to_ascii_lowercase();
    assert!(
        connect.starts_with(&format!("connect {origin} http/1.1")),
        "{connect}"
    );
    assert!(
        connect.contains("proxy-authorization: basic authed"),
        "{connect}"
    );
    stream
        .write_all(b"HTTP/1.1 200 Connection established\r\n\r\n")
        .await
        .unwrap();
    Some(stream)
}

/// A same-origin 307 through an authenticated proxy is followed without
/// reading its body, exactly as on a direct connection: aiohttp releases the
/// redirect response unread whatever the proxy, and the proxy credential rides
/// the `CONNECT`, never the redirected request. The 307 body never ends, so a
/// transport that drained it would never reach the second hop.
#[test]
fn same_origin_307_through_an_authenticated_proxy_does_not_wait_for_its_body() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let proxy = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let proxy_address = proxy.local_addr().unwrap();
        // Never resolved or dialled locally: the proxy reaches the origin.
        let origin = "origin.invalid:8000";
        let server = tokio::spawn(async move {
            let mut first = accept_authenticated_tunnel(&proxy, origin)
                .await
                .expect("first tunnel");
            let (head, body) = request_with_body(&mut first).await;
            assert!(head.starts_with("POST /start"), "{head}");
            assert_eq!(body, b"{\"q\":1}");
            first
                .write_all(
                    b"HTTP/1.1 307 Temporary Redirect\r\nLocation: /final\r\n\
                      Transfer-Encoding: chunked\r\n\r\n4\r\nmore\r\n",
                )
                .await
                .unwrap();
            let Some(mut second) = accept_authenticated_tunnel(&proxy, origin).await else {
                return false;
            };
            let (head, body) = request_with_body(&mut second).await;
            assert!(head.starts_with("POST /final"), "{head}");
            assert!(
                !head.to_ascii_lowercase().contains("proxy-authorization"),
                "the proxy credential must not reach the origin: {head}"
            );
            assert_eq!(body, b"{\"q\":1}", "307 replays the original body");
            second
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}")
                .await
                .unwrap();
            // Keep the unfinished 307 body open until the follow completed.
            drop(first);
            true
        });
        let transport = HttpTransport::new(
            Rc::new(SimClock::new()),
            ClientConfig {
                proxy: Some(aiperf_core::transport_sdk::proxy::ProxyConfig {
                    host: proxy_address.ip().to_string(),
                    port: proxy_address.port(),
                    auth_header: Some("Basic AUTHED".to_owned()),
                }),
                ..ClientConfig::default()
            },
        );
        let record = tokio::time::timeout(
            Duration::from_secs(2),
            transport.send_request_bytes(
                &RequestConfig::new(format!("http://{origin}/start")),
                Bytes::from_static(b"{\"q\":1}"),
                false,
                |_| {},
            ),
        )
        .await
        .expect("a followable 307 must not wait for its unfinished body");
        assert_eq!(record.status, Some(200), "{:?}", record.error);
        assert!(server.await.unwrap(), "the redirect was never followed");
    });
}

#[test]
fn post_302_becomes_get_without_replaying_the_body() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut initial, _) = listener.accept().await.unwrap();
            let first = request_headers(&mut initial).await;
            assert!(first.starts_with("POST /start HTTP/1.1"));
            initial
                .write_all(b"HTTP/1.1 302 Found\r\nLocation: /final\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                .await
                .unwrap();
            drop(initial);
            let (mut next, _) = listener.accept().await.unwrap();
            let second = request_headers(&mut next).await;
            assert!(second.starts_with("GET /final HTTP/1.1"), "{second}");
            assert!(!second.to_ascii_lowercase().contains("content-type:"), "{second}");
            next.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}")
                .await
                .unwrap();
        });
        let transport = HttpTransport::new(Rc::new(SimClock::new()), ClientConfig::default());
        let record = transport
            .send_request_bytes(
                &RequestConfig::new(format!("http://{address}/start")),
                Bytes::from_static(b"{\"secret\":1}"),
                false,
                |_| {},
            )
            .await;
        assert_eq!(record.status, Some(200), "{:?}", record.error);
        server.await.unwrap();
    });
}

#[test]
fn post_302_then_307_stays_get_without_entity_headers() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            for (path, status) in [
                ("POST /start", "302 Found\r\nLocation: /middle"),
                ("GET /middle", "307 Temporary Redirect\r\nLocation: /final"),
            ] {
                let (mut stream, _) = listener.accept().await.unwrap();
                let request = request_headers(&mut stream).await;
                assert!(request.starts_with(path), "{request}");
                if path.starts_with("GET") {
                    assert!(!request.to_ascii_lowercase().contains("content-type:"));
                }
                stream
                    .write_all(
                        format!(
                            "HTTP/1.1 {status}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                        )
                        .as_bytes(),
                    )
                    .await
                    .unwrap();
            }
            let (mut final_stream, _) = listener.accept().await.unwrap();
            let request = request_headers(&mut final_stream).await;
            assert!(request.starts_with("GET /final"), "{request}");
            assert!(!request.to_ascii_lowercase().contains("content-type:"));
            final_stream
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}")
                .await
                .unwrap();
        });
        let transport = HttpTransport::new(Rc::new(SimClock::new()), ClientConfig::default());
        let record = transport
            .send_request_bytes(
                &RequestConfig::new(format!("http://{address}/start")),
                Bytes::from_static(b"{\"secret\":1}"),
                false,
                |_| {},
            )
            .await;
        assert_eq!(record.status, Some(200), "{:?}", record.error);
        server.await.unwrap();
    });
}

const REDIRECT_SSE_BODY: &[u8] = b"data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"ok\"}}]}\n\n";
const REDIRECT_REPLAY_BODY: &[u8] = b"{\"redirect-body\":true}";

fn sse_data(record: &aiperf_core::model::exchange::measure::RequestRecord) -> Vec<String> {
    record
        .responses
        .iter()
        .filter_map(|response| match response {
            Response::Sse(message) => message.data().map(|data| data.into_owned()),
            _ => None,
        })
        .collect()
}

#[test]
fn redirected_post_streaming_matches_direct_sse() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let direct = {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let address = listener.local_addr().unwrap();
            let server = std::thread::spawn(move || {
                let (mut stream, _) = listener.accept().unwrap();
                assert!(read_request_head(&mut stream).starts_with("POST /start"));
                let body = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    REDIRECT_SSE_BODY.len()
                );
                stream.write_all(body.as_bytes()).unwrap();
                stream.write_all(REDIRECT_SSE_BODY).unwrap();
            });
            let transport = HttpTransport::new(Rc::new(SimClock::new()), ClientConfig::default());
            let record = transport
                .send_request_bytes(
                    &RequestConfig::new(format!("http://{address}/start")),
                    Bytes::from_static(b"{}"),
                    true,
                    |_| {},
                )
                .await;
            server.join().unwrap();
            record
        };
        assert!(direct.error.is_none(), "{:?}", direct.error);
        assert!(!sse_data(&direct).is_empty());

        for status in [301, 302, 303] {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let address = listener.local_addr().unwrap();
            let server = std::thread::spawn(move || {
                let (mut initial, _) = listener.accept().unwrap();
                assert!(read_request_head(&mut initial).starts_with("POST /start"));
                initial
                    .write_all(
                        format!(
                            "HTTP/1.1 {status}\r\nLocation: /final\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                        )
                        .as_bytes(),
                    )
                    .unwrap();
                drop(initial);
                let (mut next, _) = listener.accept().unwrap();
                let request = read_request_head(&mut next).to_ascii_lowercase();
                assert!(request.starts_with("get /final"), "{request}");
                for forbidden in ["content-type:", "content-length:", "transfer-encoding:"] {
                    assert!(!request.contains(forbidden), "{request}");
                }
                let body = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    REDIRECT_SSE_BODY.len()
                );
                next.write_all(body.as_bytes()).unwrap();
                next.write_all(REDIRECT_SSE_BODY).unwrap();
            });
            let transport = HttpTransport::new(Rc::new(SimClock::new()), ClientConfig::default());
            let redirected = transport
                .send_request_bytes(
                    &RequestConfig::new(format!("http://{address}/start")),
                    Bytes::from_static(b"{}"),
                    true,
                    |_| {},
                )
                .await;
            server.join().unwrap();
            assert!(redirected.error.is_none(), "status={status}: {:?}", redirected.error);
            assert_eq!(sse_data(&redirected), sse_data(&direct), "status={status}");
        }
    });
}

#[test]
fn replayed_post_streaming_preserves_method_body_and_sse() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        for status in [307, 308] {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let address = listener.local_addr().unwrap();
            let server = std::thread::spawn(move || {
                let (mut initial, _) = listener.accept().unwrap();
                let first_body = read_request(&mut initial);
                assert!(first_body.0.starts_with("POST /start"), "{first_body:?}");
                assert_eq!(
                    first_body.1, REDIRECT_REPLAY_BODY,
                    "status={status} must send a nonempty initial body"
                );
                initial
                    .write_all(
                        format!(
                            "HTTP/1.1 {status}\r\nLocation: /final\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                        )
                        .as_bytes(),
                    )
                    .unwrap();
                drop(initial);
                let (mut next, _) = listener.accept().unwrap();
                let (request, replayed) = read_request(&mut next);
                assert!(request.starts_with("POST /final"), "{request}");
                assert_eq!(
                    replayed, REDIRECT_REPLAY_BODY,
                    "status={status} must replay the exact nonempty body"
                );
                let body = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    REDIRECT_SSE_BODY.len()
                );
                next.write_all(body.as_bytes()).unwrap();
                next.write_all(REDIRECT_SSE_BODY).unwrap();
            });
            let transport = HttpTransport::new(Rc::new(SimClock::new()), ClientConfig::default());
            let redirected = transport
                .send_request_bytes(
                    &RequestConfig::new(format!("http://{address}/start")),
                    Bytes::from_static(REDIRECT_REPLAY_BODY),
                    true,
                    |_| {},
                )
                .await;
            server.join().unwrap();
            assert!(redirected.error.is_none(), "status={status}: {:?}", redirected.error);
            assert!(!sse_data(&redirected).is_empty(), "status={status}");
        }
    });
}

#[test]
fn non_stream_post_and_get_stay_text_across_redirects() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        for authored_get in [false, true] {
            for status in [301, 302, 303, 307, 308] {
                let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
                let address = listener.local_addr().unwrap();
                let server = std::thread::spawn(move || {
                    let (mut initial, _) = listener.accept().unwrap();
                    let first = read_request_head(&mut initial).to_ascii_lowercase();
                    assert!(
                        first.starts_with(if authored_get {
                            "get /start"
                        } else {
                            "post /start"
                        }),
                        "{first}"
                    );
                    initial
                        .write_all(
                            format!(
                                "HTTP/1.1 {status}\r\nLocation: /final\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                            )
                            .as_bytes(),
                        )
                        .unwrap();
                    drop(initial);
                    let (mut next, _) = listener.accept().unwrap();
                    let request = read_request_head(&mut next).to_ascii_lowercase();
                    let expected_method = if authored_get || matches!(status, 301..=303) {
                        "get"
                    } else {
                        "post"
                    };
                    assert!(
                        request.starts_with(&format!("{expected_method} /final")),
                        "{request}"
                    );
                    let body = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        REDIRECT_SSE_BODY.len()
                    );
                    next.write_all(body.as_bytes()).unwrap();
                    next.write_all(REDIRECT_SSE_BODY).unwrap();
                });
                let transport =
                    HttpTransport::new(Rc::new(SimClock::new()), ClientConfig::default());
                let cfg = RequestConfig::new(format!("http://{address}/start"));
                let record = if authored_get {
                    transport.get(&cfg).await
                } else {
                    transport
                        .send_request_bytes(&cfg, Bytes::from_static(b"{}"), false, |_| {})
                        .await
                };
                server.join().unwrap();
                assert!(
                    record.error.is_none(),
                    "status={status}, get={authored_get}: {:?}",
                    record.error
                );
                assert!(
                    record.responses.iter().any(|response| matches!(response, Response::Text(response) if response.text.contains("chat.completion.chunk"))),
                    "status={status}, get={authored_get}: non-stream response must retain text, got {:?}",
                    record.responses
                );
                assert!(
                    !record
                        .responses
                        .iter()
                        .any(|response| matches!(response, Response::Sse(_))),
                    "status={status}, get={authored_get}: non-stream response must not become SSE"
                );
            }
        }
    });
}

#[test]
fn request_timeout_is_shared_across_redirect_hops() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let clock = Rc::new(SimClock::new());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .unwrap();
        let address = listener.local_addr().unwrap();
        let server_clock = clock.clone();
        let server = tokio::task::spawn_local(async move {
            for (at_ns, path) in [(40, "/first"), (80, "/second")] {
                let (mut stream, _) = listener.accept().await.unwrap();
                request_headers(&mut stream).await;
                server_clock.advance_to(at_ns);
                stream
                    .write_all(format!("HTTP/1.1 307 Temporary Redirect\r\nLocation: {path}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").as_bytes())
                    .await
                    .unwrap();
            }
            let (mut stream, _) = listener.accept().await.unwrap();
            request_headers(&mut stream).await;
            server_clock.advance_to(120);
            tokio::task::yield_now().await;
            let _ = stream
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}")
                .await;
        });
        let config = ClientConfig {
            request_timeout_ns: Some(100),
            total_timeout_ns: None,
            ..ClientConfig::default()
        };
        let transport = HttpTransport::new(clock, config);
        let record = transport
            .send_request_bytes(
                &RequestConfig::new(format!("http://{address}/start")),
                Bytes::from_static(b"{}"),
                false,
                |_| {},
            )
            .await;
        assert_eq!(record.error.expect("chain budget must expire").kind, ErrorKind::Timeout);
        server.await.unwrap();
    });
}

#[test]
fn ninth_redirect_can_reach_a_final_success() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            for _ in 0..9 {
                let (mut stream, _) = listener.accept().await.unwrap();
                request_headers(&mut stream).await;
                stream
                    .write_all(b"HTTP/1.1 307 Temporary Redirect\r\nLocation: /loop\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                    .await
                    .unwrap();
            }
            let (mut stream, _) = listener.accept().await.unwrap();
            request_headers(&mut stream).await;
            stream
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}")
                .await
                .unwrap();
        });
        let transport = HttpTransport::new(Rc::new(SimClock::new()), ClientConfig::default());
        let record = transport
            .send_request_bytes(
                &RequestConfig::new(format!("http://{address}/start")),
                Bytes::from_static(b"{}"),
                false,
                |_| {},
            )
            .await;
        assert_eq!(record.status, Some(200), "{:?}", record.error);
        server.await.unwrap();
    });
}

#[test]
fn redirect_loop_is_bounded_and_reports_no_target_url() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            for _ in 0..10 {
                let (mut stream, _) = listener.accept().await.unwrap();
                request_headers(&mut stream).await;
                stream
                    .write_all(b"HTTP/1.1 307 Temporary Redirect\r\nLocation: /loop?token=private\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                    .await
                    .unwrap();
            }
            if let Ok(Ok((mut stream, _))) =
                tokio::time::timeout(Duration::from_millis(300), listener.accept()).await
            {
                request_headers(&mut stream).await;
                stream
                    .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}")
                    .await
                    .unwrap();
                true
            } else {
                false
            }
        });
        let transport = HttpTransport::new(Rc::new(SimClock::new()), ClientConfig::default());
        let record = transport
            .send_request_bytes(
                &RequestConfig::new(format!("http://{address}/start")),
                Bytes::from_static(b"{}"),
                false,
                |_| {},
            )
            .await;
        assert_eq!(record.status, Some(307));
        assert_eq!(record.response_headers["location"], "<redacted>");
        let error = record.error.expect("redirect loop must fail");
        assert_eq!(error.report_type(), "Temporary Redirect");
        assert!(error.message.contains("redirect limit exceeded"));
        assert!(!error.message.contains("private"));
        assert!(!server.await.unwrap(), "the tenth redirect must not be followed");
    });
}

#[test]
fn oversized_redirect_body_does_not_trigger_another_request() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            request_headers(&mut stream).await;
            stream
                .write_all(b"HTTP/1.1 307 Temporary Redirect\r\nLocation: /final\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}")
                .await
                .unwrap();
            tokio::time::timeout(Duration::from_millis(300), listener.accept())
                .await
                .is_ok()
        });
        let config = ClientConfig {
            max_response_body_bytes: Some(1),
            ..ClientConfig::default()
        };
        let transport = HttpTransport::new(Rc::new(SimClock::new()), config);
        let record = transport
            .send_request_bytes(
                &RequestConfig::new(format!("http://{address}/start")),
                Bytes::from_static(b"{}"),
                false,
                |_| {},
            )
            .await;
        assert_eq!(record.status, Some(307));
        assert!(record.error.unwrap().message.contains("1-byte limit"));
        assert_eq!(record.response_headers["location"], "<redacted>");
        assert!(!server.await.unwrap());
    });
}

#[test]
fn credentialed_same_origin_redirect_replays_credentials_and_redacts_them() {
    // The aiohttp oracle follows a same-origin redirect with every session
    // header (`allow_redirects=True`), so authored credentials ride the hop.
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let request = request_headers(&mut stream).await.to_ascii_lowercase();
            assert!(request.contains("cookie: session=private"), "{request}");
            assert!(request.contains("authorization: bearer secret"), "{request}");
            // Keep the intermediate body unfinished. aiohttp closes it and
            // starts the authenticated next hop immediately; waiting for EOF
            // here would deadlock the benchmark on this server.
            stream
                .write_all(b"HTTP/1.1 307 Temporary Redirect\r\nLocation: /other?token=private\r\nTransfer-Encoding: chunked\r\n\r\n")
                .await
                .unwrap();
            let (mut stream, _) = tokio::time::timeout(Duration::from_secs(3), listener.accept())
                .await
                .expect("same-origin redirect is followed")
                .unwrap();
            let request = request_headers(&mut stream).await;
            let lower = request.to_ascii_lowercase();
            assert!(request.starts_with("POST /other?token=private HTTP/1.1"), "{request}");
            assert!(lower.contains("cookie: session=private"), "{request}");
            assert!(lower.contains("authorization: bearer secret"), "{request}");
            stream
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}")
                .await
                .unwrap();
        });
        let transport = HttpTransport::new(Rc::new(SimClock::new()), ClientConfig::default());
        let record = transport
            .send_request_bytes(
                &RequestConfig::new(format!("http://{address}/start"))
                    .header("Cookie", "session=private")
                    .header("Authorization", "Bearer secret"),
                Bytes::from_static(b"{}"),
                false,
                |_| {},
            )
            .await;
        assert!(record.error.is_none(), "{:?}", record.error);
        assert_eq!(record.status, Some(200));
        assert_eq!(record.request_headers["cookie"], "<redacted>");
        assert_eq!(record.request_headers["authorization"], "<redacted>");
        server.await.unwrap();
    });
}

#[test]
fn same_origin_relative_redirect_inherits_url_basic_credentials() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            for path in ["/start", "/final"] {
                let (mut stream, _) = listener.accept().await.unwrap();
                let request = request_headers(&mut stream).await;
                assert!(request.starts_with(&format!("POST {path} HTTP/1.1")), "{request}");
                assert!(
                    request
                        .to_ascii_lowercase()
                        .contains("authorization: basic dxnlcjpwyxnz"),
                    "Basic credentials must reach both same-origin hops: {request}"
                );
                if path == "/start" {
                    stream
                        .write_all(b"HTTP/1.1 307 Temporary Redirect\r\nLocation: /final\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                        .await
                        .unwrap();
                } else {
                    stream
                        .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}")
                        .await
                        .unwrap();
                }
            }
        });
        let transport = HttpTransport::new(Rc::new(SimClock::new()), ClientConfig::default());
        let record = transport
            .send_request_bytes(
                &RequestConfig::new(format!("http://user:pass@{address}/start"))
                    .header("Authorization", "Basic dXNlcjpwYXNz"),
                Bytes::from_static(b"{}"),
                false,
                |_| {},
            )
            .await;
        assert_eq!(record.status, Some(200), "{:?}", record.error);
        server.await.unwrap();
    });
}

#[test]
fn same_origin_redirect_refuses_credentials_supplied_by_location() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            request_headers(&mut stream).await;
            stream
                .write_all(format!("HTTP/1.1 307 Temporary Redirect\r\nLocation: http://other:secret@{address}/final\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").as_bytes())
                .await
                .unwrap();
            tokio::time::timeout(Duration::from_millis(300), listener.accept())
                .await
                .is_ok()
        });
        let transport = HttpTransport::new(Rc::new(SimClock::new()), ClientConfig::default());
        let record = transport
            .send_request_bytes(
                &RequestConfig::new(format!("http://user:pass@{address}/start"))
                    .header("Authorization", "Basic dXNlcjpwYXNz"),
                Bytes::from_static(b"{}"),
                false,
                |_| {},
            )
            .await;
        assert_eq!(record.status, Some(307));
        assert!(record.error.is_some());
        assert!(!server.await.unwrap(), "Location credentials must not be followed");
    });
}

#[test]
fn caller_headers_under_generated_names_follow_same_origin_redirects() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        // An authored `Content-Type` never reaches the wire on a JSON body
        // (the transport's value replaces it, as in the oracle), so it cannot
        // carry a credential across a redirect either.
        {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let address = listener.local_addr().unwrap();
            let server = tokio::spawn(async move {
                let (mut first, _) = listener.accept().await.unwrap();
                let head = request_headers(&mut first).await;
                first
                    .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}")
                    .await
                    .unwrap();
                head
            });
            let transport = HttpTransport::new(Rc::new(SimClock::new()), ClientConfig::default());
            let record = transport
                .send_request_bytes(
                    &RequestConfig::new(format!("http://{address}/start"))
                        .header("Content-Type", "private-api-token"),
                    Bytes::from_static(b"{}"),
                    false,
                    |_| {},
                )
                .await;
            assert_eq!(record.status, Some(200), "{:?}", record.error);
            let head = server.await.unwrap();
            assert!(head.contains("\r\nContent-Type: application/json\r\n"), "{head}");
            assert!(!head.contains("private-api-token"), "{head}");
        }
        // A caller value under a generated name is an ordinary authored header:
        // a same-origin hop replays it like every other header (aiohttp oracle).
        {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let address = listener.local_addr().unwrap();
            let server = tokio::spawn(async move {
                let (mut first, _) = listener.accept().await.unwrap();
                request_headers(&mut first).await;
                first
                    .write_all(b"HTTP/1.1 307 Temporary Redirect\r\nLocation: /private\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                    .await
                    .unwrap();
                drop(first);
                let (mut second, _) =
                    tokio::time::timeout(Duration::from_secs(3), listener.accept())
                        .await
                        .expect("same-origin redirect is followed")
                        .unwrap();
                let head = request_headers(&mut second).await;
                second
                    .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}")
                    .await
                    .unwrap();
                head
            });
            let transport = HttpTransport::new(Rc::new(SimClock::new()), ClientConfig::default());
            let record = transport
                .send_request_bytes(
                    &RequestConfig::new(format!("http://{address}/start"))
                        .header("X-Request-ID", "private-api-token"),
                    Bytes::from_static(b"{}"),
                    false,
                    |_| {},
                )
                .await;
            assert_eq!(record.status, Some(200), "{:?}", record.error);
            let head = server.await.unwrap().to_ascii_lowercase();
            assert!(head.starts_with("post /private http/1.1"), "{head}");
            assert!(head.contains("x-request-id: private-api-token"), "{head}");
        }
    });
}

#[test]
fn prepared_header_and_custom_authorization_session_do_not_follow_cross_origin_redirects() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        // Same-origin hops replay credentials (see
        // `credentialed_same_origin_redirect_replays_credentials_and_redacts_them`);
        // a cross-origin target is refused before any credential leaves.
        for (prepared, session_auth, foreign) in [
            (true, false, true),
            (false, true, true),
            (true, true, true),
        ] {
            let destination = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let destination_address = destination.local_addr().unwrap();
            let destination_attempt = foreign.then(|| {
                tokio::spawn(async move {
                    tokio::time::timeout(Duration::from_millis(300), destination.accept())
                        .await
                        .is_ok()
                })
            });
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let address = listener.local_addr().unwrap();
            let server = tokio::spawn(async move {
                let (mut first, _) = listener.accept().await.unwrap();
                let request = request_headers(&mut first).await.to_ascii_lowercase();
                if session_auth {
                    assert!(request.contains("authorization: private-api-token"));
                } else {
                    assert!(request.contains("x-request-id: private-api-token"));
                }
                let location = if foreign {
                    format!("http://{destination_address}/private?token=private-location")
                } else {
                    "/private".to_string()
                };
                first
                    .write_all(
                        format!("HTTP/1.1 307 Temporary Redirect\r\nLocation: {location}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                            .as_bytes(),
                    )
                    .await
                    .unwrap();
                tokio::time::timeout(Duration::from_millis(300), listener.accept())
                    .await
                    .is_ok()
            });
            let mut cfg = RequestConfig::new(format!("http://{address}/start"));
            if session_auth {
                cfg.correlation_id = Some("private-api-token".to_string());
            }
            let transport = HttpTransport::new(Rc::new(SimClock::new()), ClientConfig::default());
            let transport = if session_auth {
                transport.with_session_header("Authorization")
            } else {
                transport
            };
            let record = if prepared {
                let url = url::Url::parse(&cfg.url).unwrap();
                let mut headers = aiperf_core::model::exchange::headers::HeaderList::new();
                if !session_auth {
                    headers.insert("x-request-id".into(), "private-api-token".into());
                }
                let headers = HeaderDict::from_header_list(&headers).unwrap();
                transport
                    .send_prepared_request_bytes_with_first_token_filter(
                        &cfg, &url, &headers, Bytes::from_static(b"{}"), false, |_, _| true,
                    )
                    .await
            } else {
                transport
                    .send_request_bytes(&cfg, Bytes::from_static(b"{}"), false, |_| {})
                    .await
            };
            assert_eq!(record.status, Some(307), "prepared={prepared}, auth={session_auth}");
            assert_eq!(record.response_headers["location"], "<redacted>");
            if foreign {
                assert!(!record.error.as_ref().unwrap().message.contains("private-location"));
            }
            if session_auth {
                assert_eq!(record.request_headers["authorization"], "<redacted>");
            }
            assert!(
                !server.await.unwrap(),
                "credential was replayed; prepared={prepared}, auth={session_auth}, foreign={foreign}"
            );
            if let Some(destination_attempt) = destination_attempt {
                assert!(
                    !destination_attempt.await.unwrap(),
                    "prepared Authorization reached the foreign origin"
                );
            }
        }
    });
}

#[test]
fn dataset_redirect_keeps_bearer_on_origin_then_strips_it_forever() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let origin = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let origin_address = origin.local_addr().unwrap();
        let destination = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let destination_address = destination.local_addr().unwrap();
        let origin_server = tokio::spawn(async move {
            for (path, location) in [
                ("/start", "/same".to_string()),
                ("/same", format!("http://{destination_address}/cdn")),
            ] {
                let (mut stream, _) = tokio::time::timeout(Duration::from_secs(3), origin.accept())
                    .await
                    .expect("origin request")
                    .unwrap();
                let request = request_headers(&mut stream).await.to_ascii_lowercase();
                assert!(request.starts_with(&format!("get {path} http/1.1")));
                assert!(request.contains("authorization: bearer private-token"));
                assert!(request.contains("cookie: session=private"));
                assert!(request.contains("proxy-authorization: basic private"));
                assert!(request.contains("x-api-key: private-key"));
                assert!(request.contains("x-custom-auth: private-custom"));
                stream
                    .write_all(format!("HTTP/1.1 302 Found\r\nLocation: {location}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").as_bytes())
                    .await
                    .unwrap();
            }
            let (mut returned, _) = tokio::time::timeout(Duration::from_secs(3), origin.accept())
                .await
                .expect("returned request")
                .unwrap();
            let request = request_headers(&mut returned).await.to_ascii_lowercase();
            assert!(request.starts_with("get /returned http/1.1"));
            for name in ["authorization:", "cookie:", "proxy-authorization:", "x-api-key:", "x-custom-auth:"] {
                assert!(!request.contains(name), "credential was reintroduced: {name}");
            }
            returned
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}")
                .await
                .unwrap();
        });
        let destination_server = tokio::spawn(async move {
            let (mut stream, _) = tokio::time::timeout(Duration::from_secs(3), destination.accept())
                .await
                .expect("CDN request")
                .unwrap();
            let request = request_headers(&mut stream).await.to_ascii_lowercase();
            assert!(request.starts_with("get /cdn http/1.1"));
            for name in ["authorization:", "cookie:", "proxy-authorization:", "x-api-key:", "x-custom-auth:"] {
                assert!(!request.contains(name), "credential reached CDN: {name}");
            }
            stream
                .write_all(format!("HTTP/1.1 307 Temporary Redirect\r\nLocation: http://{origin_address}/returned\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").as_bytes())
                .await
                .unwrap();
        });
        let transport = HttpTransport::new(Rc::new(SimClock::new()), ClientConfig::default());
        let record = transport
            .get_dataset(
                &RequestConfig::new(format!("http://{origin_address}/start"))
                    .header("Authorization", "Bearer private-token")
                    .header("Cookie", "session=private")
                    .header("Proxy-Authorization", "Basic private")
                    .header("x-api-key", "private-key")
                    .header("X-Custom-Auth", "private-custom"),
            )
            .await;
        assert_eq!(record.status, Some(200), "{:?}", record.error);
        assert!(!record.request_headers.contains_key("authorization"));
        origin_server.await.unwrap();
        destination_server.await.unwrap();
    });
}

/// Drive resolve -> CDN `/a` (foreign 302) -> CDN `/b` (the CDN's own
/// same-origin 307) -> 200 and return the two CDN request heads, lowercased.
async fn dataset_cdn_same_origin_chain(
    transport: HttpTransport,
    request: impl FnOnce(String) -> RequestConfig,
) -> (String, String) {
    let cdn = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let cdn_address = cdn.local_addr().unwrap();
    let resolve = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let resolve_address = resolve.local_addr().unwrap();
    let resolve_server = tokio::spawn(async move {
        let (mut stream, _) = tokio::time::timeout(Duration::from_secs(3), resolve.accept())
            .await
            .expect("resolve request")
            .unwrap();
        let head = request_headers(&mut stream).await.to_ascii_lowercase();
        assert!(head.starts_with("get /resolve http/1.1"), "{head}");
        stream
            .write_all(
                format!(
                    "HTTP/1.1 302 Found\r\nLocation: http://{cdn_address}/a\r\n\
                     Content-Length: 0\r\nConnection: close\r\n\r\n"
                )
                .as_bytes(),
            )
            .await
            .unwrap();
    });
    let cdn_server = tokio::spawn(async move {
        let mut heads = Vec::new();
        for (path, response) in [
            (
                "/a",
                &b"HTTP/1.1 307 Temporary Redirect\r\nLocation: /b\r\n\
                   Content-Length: 0\r\nConnection: close\r\n\r\n"[..],
            ),
            (
                "/b",
                &b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\nConnection: close\r\n\r\nrows"[..],
            ),
        ] {
            let (mut stream, _) = tokio::time::timeout(Duration::from_secs(3), cdn.accept())
                .await
                .expect("CDN request")
                .unwrap();
            let head = request_headers(&mut stream).await.to_ascii_lowercase();
            assert!(head.starts_with(&format!("get {path} http/1.1")), "{head}");
            stream.write_all(response).await.unwrap();
            heads.push(head);
        }
        (heads.remove(0), heads.remove(0))
    });
    let record = transport
        .get_dataset(&request(format!("http://{resolve_address}/resolve")))
        .await;
    assert_eq!(record.status, Some(200), "{:?}", record.error);
    resolve_server.await.unwrap();
    cdn_server.await.unwrap()
}

/// After a foreign dataset hop strips the request headers, the origin-free
/// `Range` and content coding are restored on EVERY later hop, including the
/// CDN's own same-origin redirect; restoring on foreign hops only turned a
/// bounded range read into a whole-object download at the second CDN hop.
/// Credentials stay stripped on both CDN hops.
#[test]
fn dataset_range_and_coding_survive_a_cdn_same_origin_redirect() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let (first, second) = dataset_cdn_same_origin_chain(
            HttpTransport::new(Rc::new(SimClock::new()), ClientConfig::default()),
            |url| {
                RequestConfig::new(url)
                    .header("Range", "bytes=0-3")
                    .header("Authorization", "Bearer private-token")
            },
        )
        .await;
        for (hop, head) in [("foreign", &first), ("same-origin CDN", &second)] {
            assert!(
                head.lines().any(|line| line.trim() == "range: bytes=0-3"),
                "the {hop} hop must keep the range: {head}"
            );
            assert!(
                !head.contains("authorization:"),
                "the {hop} hop must not carry the credential: {head}"
            );
        }

        let (first, second) = dataset_cdn_same_origin_chain(
            HttpTransport::new(Rc::new(SimClock::new()), ClientConfig::default())
                .with_dataset_accept_gzip(true),
            RequestConfig::new,
        )
        .await;
        for (hop, head) in [("foreign", &first), ("same-origin CDN", &second)] {
            assert!(
                head.lines()
                    .any(|line| line.trim() == "accept-encoding: gzip"),
                "the {hop} hop must keep the coding: {head}"
            );
        }
    });
}

#[test]
fn dataset_custom_header_is_redacted_in_raw_record() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let request = request_headers(&mut stream).await.to_ascii_lowercase();
            assert!(request.contains("x-custom-auth: private-custom"));
            stream
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}")
                .await
                .unwrap();
        });
        let transport = HttpTransport::new(Rc::new(SimClock::new()), ClientConfig::default());
        let record = transport
            .get_dataset(
                &RequestConfig::new(format!("http://{address}/dataset"))
                    .header("X-Custom-Auth", "private-custom"),
            )
            .await;
        assert_eq!(record.status, Some(200), "{:?}", record.error);
        assert_eq!(record.request_headers["x-custom-auth"], "<redacted>");
        server.await.unwrap();
    });
}

#[test]
fn dataset_redirect_loop_refuses_response_ten() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            for _ in 0..10 {
                let (mut stream, _) = listener.accept().await.unwrap();
                let request = request_headers(&mut stream).await.to_ascii_lowercase();
                assert!(request.contains("cookie: session=private"));
                stream
                    .write_all(b"HTTP/1.1 307 Temporary Redirect\r\nLocation: /loop?token=private\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                    .await
                    .unwrap();
            }
            tokio::time::timeout(Duration::from_millis(300), listener.accept())
                .await
                .is_ok()
        });
        let transport = HttpTransport::new(Rc::new(SimClock::new()), ClientConfig::default());
        let record = transport
            .get_dataset(
                &RequestConfig::new(format!("http://{address}/loop"))
                    .header("Cookie", "session=private"),
            )
            .await;
        assert_eq!(record.status, Some(307));
        assert_eq!(record.response_headers["location"], "<redacted>");
        assert!(record.error.unwrap().message.contains("redirect limit exceeded"));
        assert!(!server.await.unwrap(), "dataset sent an eleventh request");
    });
}

#[test]
fn terminal_three_hundred_responses_redact_location_without_following() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        for (status, reason) in [(300, "Multiple Choices"), (304, "Not Modified")] {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let address = listener.local_addr().unwrap();
            let server = tokio::spawn(async move {
                let (mut first, _) = listener.accept().await.unwrap();
                request_headers(&mut first).await;
                first
                    .write_all(
                        format!("HTTP/1.1 {status} {reason}\r\nLocation: /other?token=private-location\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                            .as_bytes(),
                    )
                    .await
                    .unwrap();
                tokio::time::timeout(Duration::from_millis(300), listener.accept())
                    .await
                    .is_ok()
            });
            let transport = HttpTransport::new(Rc::new(SimClock::new()), ClientConfig::default());
            let record = transport
                .get(&RequestConfig::new(format!("http://{address}/start")))
                .await;
            assert_eq!(record.status, Some(status));
            assert_eq!(record.response_headers["location"], "<redacted>");
            assert!(!server.await.unwrap(), "status {status} must not be followed");
        }
    });
}

#[test]
fn unsigned_foreign_origin_redirect_is_refused_without_credentials() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let destination = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .unwrap();
        let destination_address = destination.local_addr().unwrap();
        let destination_attempt = tokio::spawn(async move {
            tokio::time::timeout(Duration::from_millis(300), destination.accept())
                .await
                .is_ok()
        });
        let origin = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .unwrap();
        let origin_address = origin.local_addr().unwrap();
        let origin_server = tokio::spawn(async move {
            let (mut stream, _) = origin.accept().await.unwrap();
            request_headers(&mut stream).await;
            let response = format!(
                "HTTP/1.1 307 Temporary Redirect\r\nLocation: http://{destination_address}/steal?token=private\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            );
            stream.write_all(response.as_bytes()).await.unwrap();
        });
        let transport = HttpTransport::new(Rc::new(SimClock::new()), ClientConfig::default());
        let record = transport
            .send_request_bytes(
                &RequestConfig::new(format!("http://{origin_address}/start")),
                Bytes::from_static(b"{}"),
                false,
                |_| {},
            )
            .await;
        assert_eq!(record.status, Some(307));
        assert_eq!(record.response_headers["location"], "<redacted>");
        assert!(record.error.unwrap().message.contains("original HTTP origin"));
        origin_server.await.unwrap();
        assert!(!destination_attempt.await.unwrap());
    });
}

#[test]
fn media_fetch_does_not_retry_a_refused_cross_origin_redirect() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let destination = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .unwrap();
        let destination_address = destination.local_addr().unwrap();
        let destination_attempt = tokio::spawn(async move {
            tokio::time::timeout(Duration::from_millis(300), destination.accept())
                .await
                .is_ok()
        });
        let origin = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .unwrap();
        let origin_address = origin.local_addr().unwrap();
        let origin_server = tokio::spawn(async move {
            let (mut first, _) = origin.accept().await.unwrap();
            request_headers(&mut first).await;
            let response = format!(
                "HTTP/1.1 307 Temporary Redirect\r\nLocation: http://{destination_address}/steal?token=private\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            );
            first.write_all(response.as_bytes()).await.unwrap();
            drop(first);
            if let Ok(Ok((mut second, _))) =
                tokio::time::timeout(Duration::from_millis(300), origin.accept()).await
            {
                request_headers(&mut second).await;
                second
                    .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok")
                    .await
                    .unwrap();
                true
            } else {
                false
            }
        });
        let transport = HttpTransport::new(Rc::new(SimClock::new()), ClientConfig::default());
        let result = HttpMediaFetcher::new(&transport)
            .fetch(&format!("http://{origin_address}/image"))
            .await;
        let error = result.expect_err("refused media redirect must not return content");
        assert_eq!(error.kind, ErrorKind::Other);
        assert!(!origin_server.await.unwrap(), "media fetch retried a refused redirect");
        assert!(!destination_attempt.await.unwrap());
    });
}

#[test]
fn media_fetch_uses_one_same_origin_redirect_chain() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut first, _) = listener.accept().await.unwrap();
            assert!(request_headers(&mut first).await.starts_with("GET /image HTTP/1.1"));
            first
                .write_all(b"HTTP/1.1 307 Temporary Redirect\r\nLocation: /final\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                .await
                .unwrap();
            drop(first);
            let (mut second, _) = listener.accept().await.unwrap();
            assert!(request_headers(&mut second).await.starts_with("GET /final HTTP/1.1"));
            second
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok")
                .await
                .unwrap();
        });
        let transport = HttpTransport::new(Rc::new(SimClock::new()), ClientConfig::default());
        let fetched = HttpMediaFetcher::new(&transport)
            .fetch(&format!("http://{address}/image"))
            .await
            .expect("same-origin media redirect");
        assert_eq!(fetched.bytes, Bytes::from_static(b"ok"));
        assert_eq!(fetched.content_type.as_deref(), Some("image/png"));
        server.await.unwrap();
    });
}

#[test]
fn media_fetch_does_not_restart_the_ten_hop_limit() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            for _ in 0..10 {
                let (mut stream, _) = listener.accept().await.unwrap();
                request_headers(&mut stream).await;
                stream
                    .write_all(b"HTTP/1.1 307 Temporary Redirect\r\nLocation: /loop\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                    .await
                    .unwrap();
            }
            if let Ok(Ok((mut stream, _))) =
                tokio::time::timeout(Duration::from_millis(300), listener.accept()).await
            {
                request_headers(&mut stream).await;
                stream
                    .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}")
                    .await
                    .unwrap();
                true
            } else {
                false
            }
        });
        let transport = HttpTransport::new(Rc::new(SimClock::new()), ClientConfig::default());
        let error = tokio::time::timeout(
            Duration::from_secs(3),
            HttpMediaFetcher::new(&transport).fetch(&format!("http://{address}/image")),
        )
        .await
        .expect("media fetch completes at shared hop limit")
        .expect_err("redirect loop must fail");
        assert_eq!(error.kind, ErrorKind::Other);
        assert!(error.message.contains("redirect limit exceeded"));
        assert!(!server.await.unwrap(), "media layer issued another hop");
    });
}

#[test]
fn ambiguous_location_does_not_choose_an_arbitrary_redirect_target() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            request_headers(&mut stream).await;
            stream
                .write_all(b"HTTP/1.1 307 Temporary Redirect\r\nLocation: /first\r\nLocation: /second\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                .await
                .unwrap();
            tokio::time::timeout(Duration::from_millis(300), listener.accept())
                .await
                .is_ok()
        });
        let transport = HttpTransport::new(Rc::new(SimClock::new()), ClientConfig::default());
        let record = transport
            .send_request_bytes(
                &RequestConfig::new(format!("http://{address}/start")),
                Bytes::from_static(b"{}"),
                false,
                |_| {},
            )
            .await;
        assert_eq!(record.status, Some(307));
        assert!(record.error.is_some());
        assert!(!record.response_headers.contains_key("location"));
        assert!(!server.await.unwrap());
    });
}

#[test]
fn unsigned_cross_origin_redirect_does_not_forward_authorization() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let destination = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .unwrap();
        let destination_address = destination.local_addr().unwrap();
        let destination_attempt = tokio::spawn(async move {
            tokio::time::timeout(Duration::from_millis(300), destination.accept())
                .await
                .is_ok()
        });
        let origin = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .unwrap();
        let origin_address = origin.local_addr().unwrap();
        let origin_server = tokio::spawn(async move {
            let (mut stream, _) = origin.accept().await.unwrap();
            let first = request_headers(&mut stream).await;
            assert!(first.to_ascii_lowercase().contains("authorization: bearer secret"));
            let response = format!(
                "HTTP/1.1 307 Temporary Redirect\r\nLocation: http://{destination_address}/steal\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            );
            stream.write_all(response.as_bytes()).await.unwrap();
        });

        let transport = HttpTransport::new(Rc::new(SimClock::new()), ClientConfig::default());
        let record = transport
            .send_request_bytes(
                &RequestConfig::new(format!("http://{origin_address}/start"))
                    .header("Authorization", "Bearer secret"),
                Bytes::from_static(b"{}"),
                false,
                |_| {},
            )
            .await;
        assert_eq!(record.status, Some(307));
        assert!(record.error.is_some());
        assert_eq!(record.request_headers["authorization"], "<redacted>");
        assert_eq!(record.response_headers["location"], "<redacted>");
        origin_server.await.unwrap();
        assert!(!destination_attempt.await.unwrap());
    });
}

#[test]
fn metrics_get_follows_cross_origin_redirect_with_headers_stripped() {
    // The aiohttp oracle follows cross-origin redirects on its
    // server-metrics/DCGM probe GETs; the native transport matches that for
    // metrics GETs, but the first foreign hop drops every request header so
    // credentials can never reach a server-selected authority.
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let first_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let first_address = first_listener.local_addr().unwrap();
        let second_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let second_address = second_listener.local_addr().unwrap();
        let first_server = tokio::spawn(async move {
            let (mut stream, _) = first_listener.accept().await.unwrap();
            let request = request_headers(&mut stream).await;
            assert!(request.starts_with("GET /metrics HTTP/1.1"), "{request}");
            let lowered = request.to_ascii_lowercase();
            assert!(lowered.contains("authorization: bearer secret"), "{request}");
            assert!(lowered.contains("x-api-key: k"), "{request}");
            let response = format!(
                "HTTP/1.1 302 Found\r\nLocation: http://{second_address}/metrics\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            );
            stream.write_all(response.as_bytes()).await.unwrap();
        });
        let second_server = tokio::spawn(async move {
            let (mut stream, _) = second_listener.accept().await.unwrap();
            let request = request_headers(&mut stream).await;
            assert!(request.starts_with("GET /metrics HTTP/1.1"), "{request}");
            let lowered = request.to_ascii_lowercase();
            assert!(
                !lowered.contains("authorization"),
                "cross-origin hop carried credentials: {request}"
            );
            assert!(
                !lowered.contains("x-api-key"),
                "cross-origin hop carried credentials: {request}"
            );
            stream
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: 5\r\nConnection: close\r\n\r\nup 1\n")
                .await
                .unwrap();
        });

        let transport = HttpTransport::new(Rc::new(SimClock::new()), ClientConfig::default());
        let record = transport
            .get_metrics(
                &RequestConfig::new(format!("http://{first_address}/metrics"))
                    .header("Authorization", "Bearer secret")
                    .header("X-Api-Key", "k"),
            )
            .await;
        assert!(record.error.is_none(), "unexpected error: {:?}", record.error);
        assert_eq!(record.status, Some(200));
        first_server.await.unwrap();
        second_server.await.unwrap();
    });
}

#[test]
fn metrics_get_keeps_credentials_on_same_origin_redirect() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut initial, _) = listener.accept().await.unwrap();
            let first = request_headers(&mut initial).await;
            assert!(first.starts_with("GET /start HTTP/1.1"), "{first}");
            initial
                .write_all(b"HTTP/1.1 302 Found\r\nLocation: /metrics\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                .await
                .unwrap();
            drop(initial);

            let (mut followup, _) = listener.accept().await.unwrap();
            let second = request_headers(&mut followup).await;
            assert!(second.starts_with("GET /metrics HTTP/1.1"), "{second}");
            assert!(
                second.to_ascii_lowercase().contains("authorization: bearer secret"),
                "same-origin hop must retain credentials: {second}"
            );
            followup
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: 5\r\nConnection: close\r\n\r\nup 1\n")
                .await
                .unwrap();
        });

        let transport = HttpTransport::new(Rc::new(SimClock::new()), ClientConfig::default());
        let record = transport
            .get_metrics(
                &RequestConfig::new(format!("http://{address}/start"))
                    .header("Authorization", "Bearer secret"),
            )
            .await;
        assert!(record.error.is_none(), "unexpected error: {:?}", record.error);
        assert_eq!(record.status, Some(200));
        server.await.unwrap();
    });
}

#[test]
fn metrics_get_with_signing_credentials_never_follows_redirects() {
    // The foreign-hop header strip cannot bound per-hop re-signing
    // (apply_sigv4 signs the current URL on every hop), so a signed metrics
    // GET refuses the follow outright rather than acquiring a fresh
    // Authorization headed to a server-selected authority.
    use aiperf_core::clock::UtcMonotonicAnchor;
    use aiperf_core::transport_http_wire::sigv4::{SigV4Credentials, SigV4Request};

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let origin = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let origin_address = origin.local_addr().unwrap();
        let destination = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let destination_address = destination.local_addr().unwrap();
        let origin_server = tokio::spawn(async move {
            let (mut stream, _) = origin.accept().await.unwrap();
            let request = request_headers(&mut stream).await;
            assert!(
                request.to_ascii_lowercase().contains("authorization: aws4-hmac-sha256"),
                "the first hop must actually be signed: {request}"
            );
            let response = format!(
                "HTTP/1.1 302 Found\r\nLocation: http://{destination_address}/metrics\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            );
            stream.write_all(response.as_bytes()).await.unwrap();
        });

        let anchor =
            UtcMonotonicAnchor::new(1_440_938_160_000_000_000, 0, 0).expect("valid fixed anchor");
        let transport = HttpTransport::new(Rc::new(SimClock::new()), ClientConfig::default())
            .with_sigv4_utc_anchor(anchor)
            .with_sigv4_credentials(
                SigV4Credentials::new(
                    "AKIDEXAMPLE",
                    "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY",
                    None,
                    None,
                )
                .expect("valid fixture credentials"),
            );
        let record = transport
            .get_metrics(
                &RequestConfig::new(format!("http://{origin_address}/metrics"))
                    .sigv4(SigV4Request::explicit("us-west-2", "sagemaker", None).unwrap()),
            )
            .await;
        assert_eq!(record.status, Some(302));
        let error = record.error.expect("a signed follow must be refused");
        assert!(
            error.message.contains("metrics redirect target refused"),
            "{:?}",
            error.message
        );
        origin_server.await.unwrap();
        let leaked = tokio::time::timeout(Duration::from_millis(300), destination.accept()).await;
        assert!(leaked.is_err(), "the foreign authority must never be contacted");
    });
}

#[test]
fn metrics_get_with_prepared_tls_never_follows_cross_origin() {
    metrics_get_with_scoped_policy_never_follows_cross_origin(false);
}

#[test]
fn metrics_get_with_disabled_verification_never_follows_cross_origin() {
    metrics_get_with_scoped_policy_never_follows_cross_origin(true);
}

fn metrics_get_with_scoped_policy_never_follows_cross_origin(insecure: bool) {
    // The prepared TLS policy (custom trust and any mTLS client identity)
    // applies to every host the transport dials, so a foreign redirect target
    // would see the benchmark endpoint's client identity. Metrics GETs refuse
    // the follow instead. The refusal precedes any TLS
    // handshake with the target, so loopback HTTP fixtures suffice.
    use aiperf_core::transport_http_wire::config::PreparedTlsClientConfig;

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let origin = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let origin_address = origin.local_addr().unwrap();
        let destination = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let destination_address = destination.local_addr().unwrap();
        let origin_server = tokio::spawn(async move {
            let (mut stream, _) = origin.accept().await.unwrap();
            let request = request_headers(&mut stream).await;
            assert!(request.starts_with("GET /metrics HTTP/1.1"), "{request}");
            let response = format!(
                "HTTP/1.1 302 Found\r\nLocation: http://{destination_address}/metrics\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            );
            stream.write_all(response.as_bytes()).await.unwrap();
        });

        let client_cfg = ClientConfig {
            ssl_verify: !insecure,
            prepared_tls: if insecure {
                None
            } else {
                Some(
                    PreparedTlsClientConfig::from_provider_pem(None, None, None)
                        .expect("default roots, no client identity"),
                )
            },
            ..ClientConfig::default()
        };
        let transport = HttpTransport::new(Rc::new(SimClock::new()), client_cfg);
        let record = transport
            .get_metrics(&RequestConfig::new(format!("http://{origin_address}/metrics")))
            .await;
        assert_eq!(record.status, Some(302));
        let error = record
            .error
            .expect("a cross-origin follow with prepared TLS must be refused");
        assert!(
            error.message.contains("metrics redirect target refused"),
            "{:?}",
            error.message
        );
        origin_server.await.unwrap();
        let contacted = tokio::time::timeout(Duration::from_millis(300), destination.accept()).await;
        assert!(contacted.is_err(), "the foreign authority must never be contacted");
    });
}
#[cfg(unix)]
#[test]
fn metrics_get_with_uds_never_follows_cross_origin_or_redials_socket() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let directory = tempfile::tempdir().unwrap();
        let socket = directory.path().join("metrics.sock");
        let origin = tokio::net::UnixListener::bind(&socket).unwrap();
        let destination = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let destination_address = destination.local_addr().unwrap();
        let origin_server = tokio::spawn(async move {
            let (mut stream, _) = origin.accept().await.unwrap();
            let mut request = Vec::new();
            while !request.windows(4).any(|bytes| bytes == b"\r\n\r\n") {
                let mut chunk = [0; 1024];
                let count = stream.read(&mut chunk).await.unwrap();
                assert!(count > 0);
                request.extend_from_slice(&chunk[..count]);
            }
            assert!(request.starts_with(b"GET /metrics HTTP/1.1"));
            stream.write_all(format!(
                "HTTP/1.1 302 Found\r\nLocation: http://{destination_address}/metrics\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            ).as_bytes()).await.unwrap();
            origin
        });
        let transport = HttpTransport::new(Rc::new(SimClock::new()), ClientConfig {
            uds_path: Some(socket.to_string_lossy().into_owned()),
            ..ClientConfig::default()
        });
        let record = transport.get_metrics(&RequestConfig::new("http://uds-origin.invalid/metrics")).await;
        assert_eq!(record.status, Some(302));
        assert!(record.error.unwrap().message.contains("metrics redirect target refused"));
        let origin = origin_server.await.unwrap();
        // UDS routing ignores URL hosts: watching only foreign TCP would miss
        // a policy leak that instead redialed the original socket.
        assert!(tokio::time::timeout(Duration::from_millis(300), origin.accept()).await.is_err());
        assert!(tokio::time::timeout(Duration::from_millis(300), destination.accept()).await.is_err());
    });
}

/// A non-followable redirect's body is server-selected and can echo
/// credentials — a presigned URL, for instance — which no configured-secret
/// redaction can recognise. It must never be drained into the exported error
/// message; the followable-hop path already exports an empty one.
#[test]
fn non_followable_redirect_body_never_reaches_the_error_message() {
    const SIGNATURE: &str = "leaked-presigned-signature";
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            request_headers(&mut stream).await;
            let body = format!(
                "{{\"url\":\"https://bucket.example/object?X-Amz-Signature={SIGNATURE}\"}}"
            );
            stream
                .write_all(
                    format!(
                        "HTTP/1.1 300 Multiple Choices\r\nLocation: /other?token=private-location\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    )
                    .as_bytes(),
                )
                .await
                .unwrap();
        });
        let transport = HttpTransport::new(Rc::new(SimClock::new()), ClientConfig::default());
        let record = transport
            .get(&RequestConfig::new(format!("http://{address}/start")))
            .await;
        server.await.unwrap();
        assert_eq!(record.status, Some(300));
        assert_eq!(record.response_headers["location"], "<redacted>");
        let error = record.error.expect("terminal redirect error");
        assert_eq!(error.kind, ErrorKind::Http);
        assert_eq!(error.code, Some(300));
        assert!(
            error.message.is_empty(),
            "redirect body reached the diagnostic: {:?}",
            error.message
        );
        // The body is still retained as wire evidence; only the diagnostic is
        // stripped.
        let Some(Response::Text(response)) = record.responses.last() else {
            panic!("redirect body evidence missing");
        };
        assert!(response.text.contains(SIGNATURE));
    });
}
