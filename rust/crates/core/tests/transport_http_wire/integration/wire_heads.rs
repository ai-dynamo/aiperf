// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Raw HTTP/1.1 request heads against the oracle's aiohttp wire.
//!
//! Every expectation here is the byte sequence the pinned oracle
//! (the pinned oracle @ 62510dc2b, aiohttp 3.14.3) sends for the same request:
//! `BaseTransport.build_headers` dict order, then aiohttp's case-insensitive
//! fold (first position, last spelling and value).

use std::rc::Rc;

use aiperf_core::clock::SimClock;
use aiperf_core::model::exchange::headers::HeaderList;
use aiperf_core::transport_http_wire::client::wire_headers::HeaderDict;
use aiperf_core::transport_http_wire::config::ClientConfig;
use aiperf_core::transport_http_wire::models::{BodyEncoding, RequestConfig};
use aiperf_core::transport_http_wire::transport::http_transport::{
    DEFAULT_USER_AGENT, HttpTransport,
};
use bytes::Bytes;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::sync::mpsc;

/// A keep-alive HTTP/1.1 server that records every raw request head and
/// answers each request with an empty JSON object.
async fn capture_server() -> (String, mpsc::UnboundedReceiver<String>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let authority = listener.local_addr().unwrap().to_string();
    let (heads, received) = mpsc::unbounded_channel();
    tokio::task::spawn_local(async move {
        loop {
            let Ok((mut stream, _)) = listener.accept().await else {
                return;
            };
            let heads = heads.clone();
            tokio::task::spawn_local(async move {
                let mut buffer = Vec::new();
                loop {
                    let head_end = loop {
                        if let Some(end) = buffer.windows(4).position(|w| w == b"\r\n\r\n") {
                            break end + 4;
                        }
                        let mut chunk = [0_u8; 4096];
                        match stream.read(&mut chunk).await {
                            Ok(0) | Err(_) => return,
                            Ok(read) => buffer.extend_from_slice(&chunk[..read]),
                        }
                    };
                    let head = String::from_utf8(buffer[..head_end].to_vec()).unwrap();
                    let length = head
                        .lines()
                        .find_map(|line| {
                            let (name, value) = line.split_once(':')?;
                            name.eq_ignore_ascii_case("content-length")
                                .then(|| value.trim().parse::<usize>().unwrap())
                        })
                        .unwrap_or(0);
                    while buffer.len() < head_end + length {
                        let mut chunk = [0_u8; 4096];
                        match stream.read(&mut chunk).await {
                            Ok(0) | Err(_) => return,
                            Ok(read) => buffer.extend_from_slice(&chunk[..read]),
                        }
                    }
                    buffer.drain(..head_end + length);
                    let _ = heads.send(head);
                    if stream
                        .write_all(
                            b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\
                              Content-Length: 2\r\n\r\n{}",
                        )
                        .await
                        .is_err()
                    {
                        return;
                    }
                }
            });
        }
    });
    (authority, received)
}

fn run(test: impl std::future::Future<Output = ()>) {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, test);
}

fn transport() -> HttpTransport {
    HttpTransport::new(Rc::new(SimClock::new()), ClientConfig::default())
}

fn chat_config(authority: &str, authored: &[(&str, &str)]) -> RequestConfig {
    let mut cfg = RequestConfig::new(format!("http://{authority}/v1/chat/completions"))
        .request_id("req-1")
        .correlation_id("sess-1");
    cfg.headers = HeaderList::from_iter(authored.iter().copied());
    cfg
}

async fn send_direct(
    transport: &HttpTransport,
    cfg: &RequestConfig,
    body: &'static [u8],
    streaming: bool,
    heads: &mut mpsc::UnboundedReceiver<String>,
) -> String {
    let record = transport
        .send_request_bytes(cfg, Bytes::from_static(body), streaming, |_| {})
        .await;
    assert_eq!(record.status, Some(200), "{:?}", record.error);
    heads.recv().await.unwrap()
}

async fn send_prepared(
    transport: &HttpTransport,
    cfg: &RequestConfig,
    body: &'static [u8],
    streaming: bool,
    heads: &mut mpsc::UnboundedReceiver<String>,
) -> String {
    let url = url::Url::parse(&cfg.url).unwrap();
    let authored = HeaderDict::from_header_list(&cfg.headers).unwrap();
    let record = transport
        .send_prepared_request_bytes_with_first_token_filter(
            cfg,
            &url,
            &authored,
            Bytes::from_static(body),
            streaming,
            |_, _| true,
        )
        .await;
    assert_eq!(record.status, Some(200), "{:?}", record.error);
    heads.recv().await.unwrap()
}

/// The oracle's streaming chat head with `-H X-B:bee -H X-A:ay`.
#[test]
fn streaming_chat_head_matches_the_oracle_byte_for_byte() {
    run(async {
        let (authority, mut heads) = capture_server().await;
        let transport = transport();
        let cfg = chat_config(&authority, &[("X-B", "bee"), ("X-A", "ay")]);
        let head = send_direct(&transport, &cfg, b"{}", true, &mut heads).await;
        assert_eq!(
            head,
            format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: {authority}\r\n\
                 User-Agent: {DEFAULT_USER_AGENT}\r\nX-Request-ID: req-1\r\n\
                 X-Correlation-ID: sess-1\r\nX-B: bee\r\nX-A: ay\r\n\
                 Accept: text/event-stream\r\nContent-Type: application/json\r\n\
                 X-Session-Affinity: sess-1\r\nContent-Length: 2\r\n\r\n"
            )
        );
    });
}

/// Direct and prepared dispatch share one composer, so the same request
/// produces the same bytes on both entrypoints — including authored case
/// variants and a stale authored affinity header.
#[test]
fn direct_and_prepared_entrypoints_send_identical_heads() {
    run(async {
        let (authority, mut heads) = capture_server().await;
        let transport = transport();
        for authored in [
            &[("X-B", "bee"), ("X-A", "ay")][..],
            &[
                ("x-session-affinity", "stale"),
                ("accept", "custom"),
                ("Content-Type", "text/plain"),
                ("Z-Extra", "z"),
                ("A-Extra", "a"),
            ][..],
        ] {
            for streaming in [true, false] {
                let cfg = chat_config(&authority, authored);
                let direct = send_direct(&transport, &cfg, b"{}", streaming, &mut heads).await;
                let prepared = send_prepared(&transport, &cfg, b"{}", streaming, &mut heads).await;
                assert_eq!(
                    direct, prepared,
                    "authored={authored:?} streaming={streaming}"
                );
            }
        }
    });
}

/// `-H accept:custom` on a streaming chat: the transport's `Accept` is the
/// last spelling of the name, so the oracle sends `Accept: text/event-stream`
/// at the authored position.
#[test]
fn transport_replacement_carries_the_transport_spelling() {
    run(async {
        let (authority, mut heads) = capture_server().await;
        let transport = transport();
        let cfg = chat_config(&authority, &[("accept", "custom"), ("X-A", "1")]);
        let head = send_direct(&transport, &cfg, b"{}", true, &mut heads).await;
        assert!(
            head.contains(
                "X-Correlation-ID: sess-1\r\nAccept: text/event-stream\r\nX-A: 1\r\n\
                 Content-Type: application/json\r\n"
            ),
            "{head}"
        );
        assert!(!head.contains("accept:"), "{head}");
    });
}

/// A request's spelling is its own: an earlier lowercase or capitalised
/// authored name never leaks into a later request on the same client.
#[test]
fn spelling_is_bound_to_each_request() {
    run(async {
        let (authority, mut heads) = capture_server().await;
        let transport = transport();
        for spelling in ["x-custom", "X-Custom", "x-custom", "X-CUSTOM"] {
            let cfg = chat_config(&authority, &[(spelling, "v")]);
            let head = send_direct(&transport, &cfg, b"{}", true, &mut heads).await;
            assert!(
                head.contains(&format!("\r\n{spelling}: v\r\n")),
                "{spelling}: {head}"
            );
        }
        // Derived and transport headers keep the oracle spelling whatever
        // the authored variant was.
        let cfg = chat_config(&authority, &[("x-session-affinity", "stale")]);
        let head = send_direct(&transport, &cfg, b"{}", true, &mut heads).await;
        assert!(
            head.contains("\r\nX-Session-Affinity: sess-1\r\n"),
            "{head}"
        );
        assert!(!head.contains("x-session-affinity"), "{head}");
    });
}

/// A JSON body sends `application/json` whatever `Content-Type` is authored,
/// even a multipart value (`AioHttpTransport.get_transport_headers`).
#[test]
fn json_body_ignores_an_authored_multipart_content_type() {
    run(async {
        let (authority, mut heads) = capture_server().await;
        let transport = transport();
        for name in ["Content-Type", "content-type"] {
            let cfg = chat_config(
                &authority,
                &[(name, "multipart/form-data; boundary=bogus"), ("X-A", "1")],
            );
            let head = send_prepared(&transport, &cfg, b"{}", false, &mut heads).await;
            assert!(
                head.contains(
                    "X-Correlation-ID: sess-1\r\nContent-Type: application/json\r\nX-A: 1\r\n\
                     Accept: application/json\r\n"
                ),
                "{name}: {head}"
            );
            assert!(!head.contains("boundary"), "{name}: {head}");
        }
    });
}

/// A real multipart body: no transport `Content-Type`; aiohttp derives
/// `Content-Length` then the boundary-bearing `Content-Type` from the form,
/// after every composed header.
#[test]
fn multipart_body_carries_its_encoder_content_type_last() {
    run(async {
        let (authority, mut heads) = capture_server().await;
        let transport = transport();
        let body = b"--real\r\nContent-Disposition: form-data; name=\"a\"\r\n\r\nb\r\n--real--\r\n";
        let cfg = chat_config(&authority, &[("X-A", "1")]).body_encoding(BodyEncoding::Multipart {
            content_type: "multipart/form-data; boundary=real".to_owned(),
        });
        let head = send_prepared(&transport, &cfg, body, false, &mut heads).await;
        assert_eq!(
            head,
            format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: {authority}\r\n\
                 User-Agent: {DEFAULT_USER_AGENT}\r\nX-Request-ID: req-1\r\n\
                 X-Correlation-ID: sess-1\r\nX-A: 1\r\nAccept: application/json\r\n\
                 X-Session-Affinity: sess-1\r\nContent-Length: {}\r\n\
                 Content-Type: multipart/form-data; boundary=real\r\n\r\n",
                body.len()
            )
        );
    });
}

/// Per-turn extras keep their authored order (`Z-Extra` before `A-Extra`)
/// after the endpoint headers.
#[test]
fn authored_order_survives_to_the_wire() {
    run(async {
        let (authority, mut heads) = capture_server().await;
        let transport = transport();
        let cfg = chat_config(
            &authority,
            &[("X-Endpoint", "e"), ("Z-Extra", "z"), ("A-Extra", "a")],
        );
        let head = send_prepared(&transport, &cfg, b"{}", true, &mut heads).await;
        assert!(
            head.contains("\r\nX-Endpoint: e\r\nZ-Extra: z\r\nA-Extra: a\r\nAccept:"),
            "{head}"
        );
    });
}
