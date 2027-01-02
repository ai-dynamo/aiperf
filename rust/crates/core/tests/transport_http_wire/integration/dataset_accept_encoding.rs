// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A dataset download advertises `Accept-Encoding: gzip` and the existing
//! response decoder reproduces the identity body byte for byte.
//!
//! The dataset fetch is the one place this client asks for a coding. The
//! oracle's retired aiohttp client passed `skip_auto_headers=["Accept-Encoding"]`
//! (`AioHttpClient._request` in that retired client), so
//! advertising it is a disclosed behavior change; this suite is the evidence
//! that the change cannot alter a result, because the decoded bytes equal the
//! bytes the same server returns without the header.
//!
//! Coverage is deliberately more than one page:
//! - a large page the server compresses,
//! - a page the server leaves identity even though the header was offered
//!   (a below-threshold page whose coding is the server's choice),
//! - a byte-range request, which must NOT advertise a coding (a range of a
//!   gzip-coded representation is a partial member the decoder must reject),
//! - an explicitly authored `Accept-Encoding`, which must be preserved.

use std::io::Write as _;

use aiperf_core::clock::RealClock;
use aiperf_core::model::exchange::measure::Response;
use aiperf_core::transport_http_wire::config::ClientConfig;
use aiperf_core::transport_http_wire::models::RequestConfig;
use aiperf_core::transport_http_wire::transport::http_transport::HttpTransport;
use bytes::Bytes;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

/// A page large enough that a real Viewer compresses it, built deterministically.
fn large_page() -> Bytes {
    let mut body = String::from("{\"rows\":[");
    for index in 0..2_000 {
        if index > 0 {
            body.push(',');
        }
        body.push_str(&format!(
            "{{\"row_idx\":{index},\"row\":{{\"messages\":[{{\"role\":\"user\",\
             \"content\":\"the quick brown fox jumps over the lazy dog {index}\"}}]}}}}"
        ));
    }
    body.push_str("]}");
    Bytes::from(body)
}

/// A page small enough that a server may answer identity even when gzip is
/// offered.
fn small_page() -> Bytes {
    Bytes::from_static(b"{\"rows\":[],\"num_rows_total\":0}")
}

fn gzip(body: &[u8]) -> Vec<u8> {
    let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
    encoder.write_all(body).unwrap();
    encoder.finish().unwrap()
}

/// Read one request's head and return it lowercased.
async fn read_head(stream: &mut tokio::net::TcpStream) -> String {
    let mut request = Vec::new();
    loop {
        let mut chunk = [0; 1024];
        let read = stream.read(&mut chunk).await.unwrap();
        assert!(read > 0, "client closed before sending a request head");
        request.extend_from_slice(&chunk[..read]);
        if request.windows(4).any(|bytes| bytes == b"\r\n\r\n") {
            return String::from_utf8(request).unwrap().to_ascii_lowercase();
        }
    }
}

/// The body of one dataset download, decoded by the transport.
fn body_of(record: &aiperf_core::model::exchange::measure::RequestRecord) -> Bytes {
    assert!(record.error.is_none(), "{:?}", record.error);
    match record.responses.first() {
        Some(Response::Text(response)) => response.body.clone(),
        other => panic!("expected a text body, got {other:?}"),
    }
}

#[tokio::test(flavor = "current_thread")]
async fn dataset_download_gzip_decodes_byte_identically() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let base = format!("http://{}", listener.local_addr().unwrap());
            let large = large_page();
            let small = small_page();
            let large_gzip = gzip(&large);

            // Five requests, in order: large, small, ranged, authored, default.
            let served = tokio::task::spawn_local({
                let large = large.clone();
                let small = small.clone();
                let large_gzip = large_gzip.clone();
                async move {
                    let mut observed = Vec::new();
                    for _ in 0..5 {
                        let (mut stream, _) = listener.accept().await.unwrap();
                        let head = read_head(&mut stream).await;
                        let advertised = head
                            .lines()
                            .find_map(|line| line.strip_prefix("accept-encoding:"))
                            .map(|value| value.trim().to_owned());
                        let path = head
                            .split_whitespace()
                            .nth(1)
                            .unwrap_or_default()
                            .to_owned();
                        let (response, wire_len) = match path.as_str() {
                            // Compress when asked; the decoded body must equal
                            // the identity body.
                            "/large" if advertised.as_deref() == Some("gzip") => {
                                let mut response = format!(
                                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\
                                     Content-Encoding: gzip\r\nContent-Length: {}\r\n\
                                     Connection: close\r\n\r\n",
                                    large_gzip.len()
                                )
                                .into_bytes();
                                response.extend_from_slice(&large_gzip);
                                (response, large_gzip.len())
                            }
                            "/large" => {
                                let mut response = format!(
                                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\
                                     Content-Length: {}\r\nConnection: close\r\n\r\n",
                                    large.len()
                                )
                                .into_bytes();
                                response.extend_from_slice(&large);
                                (response, large.len())
                            }
                            // A below-threshold page the server chooses to send
                            // identity even though gzip was offered.
                            "/small" => {
                                let mut response = format!(
                                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\
                                     Content-Length: {}\r\nConnection: close\r\n\r\n",
                                    small.len()
                                )
                                .into_bytes();
                                response.extend_from_slice(&small);
                                (response, small.len())
                            }
                            "/ranged" => {
                                let mut response = String::from(
                                    "HTTP/1.1 206 Partial Content\r\n\
                                     Content-Type: application/json\r\n\
                                     Content-Range: bytes 0-9/100\r\nContent-Length: 10\r\n\
                                     Connection: close\r\n\r\n",
                                )
                                .into_bytes();
                                response.extend_from_slice(b"0123456789");
                                (response, 10)
                            }
                            "/authored" | "/default" => {
                                let mut response = format!(
                                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\
                                     Content-Length: {}\r\nConnection: close\r\n\r\n",
                                    small.len()
                                )
                                .into_bytes();
                                response.extend_from_slice(&small);
                                (response, small.len())
                            }
                            other => panic!("unexpected path {other}"),
                        };
                        stream.write_all(&response).await.unwrap();
                        stream.flush().await.unwrap();
                        observed.push((path, advertised, wire_len));
                    }
                    observed
                }
            });

            // The opt-in transport: the four cases below exercise the coding.
            let transport = HttpTransport::new(RealClock::new(), ClientConfig::default())
                .with_dataset_accept_gzip(true);

            let large_record = transport
                .get_dataset(&RequestConfig::new(format!("{base}/large")))
                .await;
            assert_eq!(large_record.status, Some(200));
            assert_eq!(
                body_of(&large_record),
                large,
                "the gzip-decoded large page must be byte-identical to identity"
            );

            let small_record = transport
                .get_dataset(&RequestConfig::new(format!("{base}/small")))
                .await;
            assert_eq!(small_record.status, Some(200));
            assert_eq!(
                body_of(&small_record),
                small,
                "a page the server leaves identity must decode unchanged"
            );

            let ranged = transport
                .get_dataset(
                    &RequestConfig::new(format!("{base}/ranged")).header("Range", "bytes=0-9"),
                )
                .await;
            assert_eq!(ranged.status, Some(206));
            assert_eq!(
                body_of(&ranged),
                Bytes::from_static(b"0123456789"),
                "a ranged dataset download keeps its bytes"
            );

            let authored_record = transport
                .get_dataset(
                    &RequestConfig::new(format!("{base}/authored"))
                        .header("Accept-Encoding", "identity"),
                )
                .await;
            assert_eq!(authored_record.status, Some(200));
            assert_eq!(body_of(&authored_record), small);

            // The default transport (no opt-in) must keep the oracle behavior:
            // no `Accept-Encoding` header at all.
            let default_transport = HttpTransport::new(RealClock::new(), ClientConfig::default());
            let default_record = default_transport
                .get_dataset(&RequestConfig::new(format!("{base}/default")))
                .await;
            assert_eq!(default_record.status, Some(200));
            assert_eq!(body_of(&default_record), small);

            let observed = served.await.unwrap();
            let by_path = |path: &str| {
                observed
                    .iter()
                    .find(|(served_path, _, _)| served_path == path)
                    .unwrap_or_else(|| panic!("{path} was not served"))
                    .clone()
            };

            let (_, advertised, wire_len) = by_path("/large");
            assert_eq!(
                advertised.as_deref(),
                Some("gzip"),
                "a dataset download must advertise gzip"
            );
            assert!(
                wire_len < large.len(),
                "the large page must actually have been compressed: {wire_len} vs {}",
                large.len()
            );

            let (_, advertised, _) = by_path("/small");
            assert_eq!(
                advertised.as_deref(),
                Some("gzip"),
                "the header is offered even when the server declines to compress"
            );

            let (_, advertised, _) = by_path("/ranged");
            assert_eq!(
                advertised, None,
                "a byte-range request must not advertise a coding"
            );

            let (_, advertised, _) = by_path("/authored");
            assert_eq!(
                advertised.as_deref(),
                Some("identity"),
                "an explicitly authored Accept-Encoding must be preserved"
            );

            let (_, advertised, _) = by_path("/default");
            assert_eq!(
                advertised, None,
                "the default (no opt-in) path must send no Accept-Encoding, matching the oracle"
            );
        })
        .await;
}

/// The coding must survive the cross-origin redirect to the CDN. The dataset
/// redirect policy clears every request header on the first foreign hop and
/// restores only origin-independent, credential-free headers; `Accept-Encoding`
/// is one of them, so the hop that actually transfers the body keeps the coding
/// the client advertised instead of silently falling back to identity.
#[tokio::test(flavor = "current_thread")]
async fn dataset_accept_gzip_survives_a_foreign_hop_redirect() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let payload = large_page();
            let payload_gzip = gzip(&payload);

            let cdn = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let cdn_address = cdn.local_addr().unwrap();
            let cdn_served = tokio::task::spawn_local({
                let payload_gzip = payload_gzip.clone();
                async move {
                    let (mut stream, _) = cdn.accept().await.unwrap();
                    let head = read_head(&mut stream).await;
                    let mut response = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\
                         Content-Encoding: gzip\r\nContent-Length: {}\r\n\
                         Connection: close\r\n\r\n",
                        payload_gzip.len()
                    )
                    .into_bytes();
                    response.extend_from_slice(&payload_gzip);
                    stream.write_all(&response).await.unwrap();
                    stream.flush().await.unwrap();
                    head
                }
            });

            let resolve = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let resolve_address = resolve.local_addr().unwrap();
            let resolve_served = tokio::task::spawn_local(async move {
                let (mut stream, _) = resolve.accept().await.unwrap();
                let head = read_head(&mut stream).await;
                stream
                    .write_all(
                        format!(
                            "HTTP/1.1 302 Found\r\nLocation: http://{cdn_address}/artifact\r\n\
                             Content-Length: 0\r\nConnection: close\r\n\r\n"
                        )
                        .as_bytes(),
                    )
                    .await
                    .unwrap();
                stream.flush().await.unwrap();
                head
            });

            let transport = HttpTransport::new(RealClock::new(), ClientConfig::default())
                .with_dataset_accept_gzip(true);
            let record = transport
                .get_dataset(&RequestConfig::new(format!(
                    "http://{resolve_address}/resolve"
                )))
                .await;
            assert_eq!(record.status, Some(200), "{:?}", record.error);
            assert_eq!(
                body_of(&record),
                payload,
                "the CDN hop's gzip body must decode byte-identically"
            );

            let resolve_head = resolve_served.await.unwrap();
            let cdn_head = cdn_served.await.unwrap();
            assert!(
                resolve_head
                    .lines()
                    .any(|line| line.trim() == "accept-encoding: gzip"),
                "the resolve hop must advertise the coding: {resolve_head}"
            );
            assert!(
                cdn_head
                    .lines()
                    .any(|line| line.trim() == "accept-encoding: gzip"),
                "the CDN hop that transfers the body must keep the coding: {cdn_head}"
            );
        })
        .await;
}

/// The coding must survive a SECOND foreign hop too. The restore is
/// re-derived from the authored config and the lane opt-in on every hop, not
/// captured from the replay set, which is cleared before the hop is decided.
/// A capture would drop the coding on the second foreign hop; this test rules
/// that out for the coding. It sets no `Range`, so the range half of the same
/// re-derivation is not exercised here. The chain is resolve -> CDN1 -> CDN2,
/// both foreign, both within `MAX_REDIRECTS`.
#[tokio::test(flavor = "current_thread")]
async fn dataset_accept_gzip_survives_two_foreign_hops() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let payload = large_page();
            let payload_gzip = gzip(&payload);

            let cdn2 = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let cdn2_address = cdn2.local_addr().unwrap();
            let cdn2_served = tokio::task::spawn_local({
                let payload_gzip = payload_gzip.clone();
                async move {
                    let (mut stream, _) = cdn2.accept().await.unwrap();
                    let head = read_head(&mut stream).await;
                    let mut response = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\
                         Content-Encoding: gzip\r\nContent-Length: {}\r\n\
                         Connection: close\r\n\r\n",
                        payload_gzip.len()
                    )
                    .into_bytes();
                    response.extend_from_slice(&payload_gzip);
                    stream.write_all(&response).await.unwrap();
                    stream.flush().await.unwrap();
                    head
                }
            });

            let cdn1 = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let cdn1_address = cdn1.local_addr().unwrap();
            let cdn1_served = tokio::task::spawn_local(async move {
                let (mut stream, _) = cdn1.accept().await.unwrap();
                let head = read_head(&mut stream).await;
                stream
                    .write_all(
                        format!(
                            "HTTP/1.1 302 Found\r\nLocation: http://{cdn2_address}/artifact\r\n\
                             Content-Length: 0\r\nConnection: close\r\n\r\n"
                        )
                        .as_bytes(),
                    )
                    .await
                    .unwrap();
                stream.flush().await.unwrap();
                head
            });

            let resolve = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let resolve_address = resolve.local_addr().unwrap();
            let resolve_served = tokio::task::spawn_local(async move {
                let (mut stream, _) = resolve.accept().await.unwrap();
                let head = read_head(&mut stream).await;
                stream
                    .write_all(
                        format!(
                            "HTTP/1.1 302 Found\r\nLocation: http://{cdn1_address}/artifact\r\n\
                             Content-Length: 0\r\nConnection: close\r\n\r\n"
                        )
                        .as_bytes(),
                    )
                    .await
                    .unwrap();
                stream.flush().await.unwrap();
                head
            });

            let transport = HttpTransport::new(RealClock::new(), ClientConfig::default())
                .with_dataset_accept_gzip(true);
            let record = transport
                .get_dataset(&RequestConfig::new(format!(
                    "http://{resolve_address}/resolve"
                )))
                .await;
            assert_eq!(record.status, Some(200), "{:?}", record.error);
            assert_eq!(
                body_of(&record),
                payload,
                "the second foreign hop's gzip body must decode byte-identically"
            );

            let resolve_head = resolve_served.await.unwrap();
            let cdn1_head = cdn1_served.await.unwrap();
            let cdn2_head = cdn2_served.await.unwrap();
            for (hop, head) in [
                ("resolve", &resolve_head),
                ("first foreign", &cdn1_head),
                ("second foreign", &cdn2_head),
            ] {
                assert!(
                    head.lines()
                        .any(|line| line.trim() == "accept-encoding: gzip"),
                    "the {hop} hop must carry the coding: {head}"
                );
            }
        })
        .await;
}

/// An authored `Accept-Encoding` must survive foreign hops and must win over
/// the generated opt-in. Authored headers are marked sensitive on the first
/// request, so a restore that filtered on `is_sensitive()` dropped the coding
/// at the first foreign hop; the re-derivation reads the authored config
/// instead and keeps the value the client actually sent. The chain is
/// resolve -> CDN1 -> CDN2, both foreign.
#[tokio::test(flavor = "current_thread")]
async fn dataset_authored_accept_encoding_survives_foreign_hops() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let payload = small_page();

            let cdn2 = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let cdn2_address = cdn2.local_addr().unwrap();
            let cdn2_served = tokio::task::spawn_local({
                let payload = payload.clone();
                async move {
                    let (mut stream, _) = cdn2.accept().await.unwrap();
                    let head = read_head(&mut stream).await;
                    let mut response = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\
                         Content-Length: {}\r\nConnection: close\r\n\r\n",
                        payload.len()
                    )
                    .into_bytes();
                    response.extend_from_slice(&payload);
                    stream.write_all(&response).await.unwrap();
                    stream.flush().await.unwrap();
                    head
                }
            });

            let cdn1 = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let cdn1_address = cdn1.local_addr().unwrap();
            let cdn1_served = tokio::task::spawn_local(async move {
                let (mut stream, _) = cdn1.accept().await.unwrap();
                let head = read_head(&mut stream).await;
                stream
                    .write_all(
                        format!(
                            "HTTP/1.1 302 Found\r\nLocation: http://{cdn2_address}/artifact\r\n\
                             Content-Length: 0\r\nConnection: close\r\n\r\n"
                        )
                        .as_bytes(),
                    )
                    .await
                    .unwrap();
                stream.flush().await.unwrap();
                head
            });

            let resolve = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let resolve_address = resolve.local_addr().unwrap();
            let resolve_served = tokio::task::spawn_local(async move {
                let (mut stream, _) = resolve.accept().await.unwrap();
                let head = read_head(&mut stream).await;
                stream
                    .write_all(
                        format!(
                            "HTTP/1.1 302 Found\r\nLocation: http://{cdn1_address}/artifact\r\n\
                             Content-Length: 0\r\nConnection: close\r\n\r\n"
                        )
                        .as_bytes(),
                    )
                    .await
                    .unwrap();
                stream.flush().await.unwrap();
                head
            });

            // The opt-in is on, so a dropped authored value would leave either
            // no coding or the generated `gzip`; both are distinguishable from
            // the authored `identity`.
            let transport = HttpTransport::new(RealClock::new(), ClientConfig::default())
                .with_dataset_accept_gzip(true);
            let record = transport
                .get_dataset(
                    &RequestConfig::new(format!("http://{resolve_address}/resolve"))
                        .header("Accept-Encoding", "identity"),
                )
                .await;
            assert_eq!(record.status, Some(200), "{:?}", record.error);
            assert_eq!(
                body_of(&record),
                payload,
                "the identity body must decode unchanged"
            );

            let resolve_head = resolve_served.await.unwrap();
            let cdn1_head = cdn1_served.await.unwrap();
            let cdn2_head = cdn2_served.await.unwrap();
            for (hop, head) in [
                ("resolve", &resolve_head),
                ("first foreign", &cdn1_head),
                ("second foreign", &cdn2_head),
            ] {
                assert!(
                    head.lines()
                        .any(|line| line.trim() == "accept-encoding: identity"),
                    "the {hop} hop must carry the authored coding: {head}"
                );
                assert!(
                    !head
                        .lines()
                        .any(|line| line.trim() == "accept-encoding: gzip"),
                    "the authored value must win over the generated opt-in on the {hop} hop: {head}"
                );
            }
        })
        .await;
}

/// An authored coding this lane does not trust is sent on the first hop (the
/// caller authored it) but dropped on a foreign hop rather than substituted
/// with the opt-in. The value is constrained to `gzip`/`identity`, so anything
/// else cannot be re-derived.
#[tokio::test(flavor = "current_thread")]
async fn dataset_untrusted_authored_accept_encoding_is_dropped_on_a_foreign_hop() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let payload = small_page();

            let cdn = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let cdn_address = cdn.local_addr().unwrap();
            let cdn_served = tokio::task::spawn_local({
                let payload = payload.clone();
                async move {
                    let (mut stream, _) = cdn.accept().await.unwrap();
                    let head = read_head(&mut stream).await;
                    let mut response = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\
                         Content-Length: {}\r\nConnection: close\r\n\r\n",
                        payload.len()
                    )
                    .into_bytes();
                    response.extend_from_slice(&payload);
                    stream.write_all(&response).await.unwrap();
                    stream.flush().await.unwrap();
                    head
                }
            });

            let resolve = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let resolve_address = resolve.local_addr().unwrap();
            let resolve_served = tokio::task::spawn_local(async move {
                let (mut stream, _) = resolve.accept().await.unwrap();
                let head = read_head(&mut stream).await;
                stream
                    .write_all(
                        format!(
                            "HTTP/1.1 302 Found\r\nLocation: http://{cdn_address}/artifact\r\n\
                             Content-Length: 0\r\nConnection: close\r\n\r\n"
                        )
                        .as_bytes(),
                    )
                    .await
                    .unwrap();
                stream.flush().await.unwrap();
                head
            });

            let transport = HttpTransport::new(RealClock::new(), ClientConfig::default())
                .with_dataset_accept_gzip(true);
            let record = transport
                .get_dataset(
                    &RequestConfig::new(format!("http://{resolve_address}/resolve"))
                        .header("Accept-Encoding", "br"),
                )
                .await;
            assert_eq!(record.status, Some(200), "{:?}", record.error);
            assert_eq!(body_of(&record), payload, "the identity body must decode unchanged");

            let resolve_head = resolve_served.await.unwrap();
            let cdn_head = cdn_served.await.unwrap();
            assert!(
                resolve_head
                    .lines()
                    .any(|line| line.trim() == "accept-encoding: br"),
                "the first hop sends the authored coding: {resolve_head}"
            );
            assert!(
                !cdn_head
                    .lines()
                    .any(|line| line.trim().starts_with("accept-encoding:")),
                "an untrusted authored coding must be dropped, not replaced by the opt-in: {cdn_head}"
            );
        })
        .await;
}
