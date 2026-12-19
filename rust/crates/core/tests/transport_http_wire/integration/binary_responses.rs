// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Real-wire binary classification preserves bytes and normalizes media types.

use aiperf_core::clock::RealClock;
use aiperf_core::model::exchange::measure::Response;
use aiperf_core::transport_http_wire::config::ClientConfig;
use aiperf_core::transport_http_wire::models::RequestConfig;
use aiperf_core::transport_http_wire::transport::http_transport::HttpTransport;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

#[tokio::test(flavor = "current_thread")]
async fn video_download_requires_a_binary_response() {
    use aiperf_core::transport_http_wire::transport::polling::{
        JsonVideoPollingProtocol, PollingOptions, submit_and_poll,
    };
    tokio::task::LocalSet::new().run_until(async {
        for content_type in ["video/mp4", "text/plain"] {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let url = format!("http://{}/v1/videos", listener.local_addr().unwrap());
            let server = tokio::task::spawn_local(async move {
                for (media_type, body) in [
                    ("application/json", r#"{"id":"job"}"#),
                    ("application/json", r#"{"id":"job","status":"completed"}"#),
                    (content_type, "video-bytes"),
                ] {
                    let (mut stream, _) = listener.accept().await.unwrap();
                    let mut request = Vec::new();
                    loop {
                        let mut chunk = [0; 1024];
                        let read = stream.read(&mut chunk).await.unwrap();
                        assert!(read > 0);
                        request.extend_from_slice(&chunk[..read]);
                        if request.windows(4).any(|bytes| bytes == b"\r\n\r\n") { break; }
                    }
                    stream.write_all(format!("HTTP/1.1 200 OK\r\nContent-Type: {media_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).as_bytes()).await.unwrap();
                }
            });
            let clock = RealClock::new();
            let transport = HttpTransport::new(clock.clone(), ClientConfig::default());
            let result = submit_and_poll(&transport, clock, &RequestConfig::new(url), bytes::Bytes::new(),
                PollingOptions {
                    timeout_ns: 5_000_000_000,
                    interval_ns: 0,
                    download_content: true,
                    max_redirects: 5,
                },
                &JsonVideoPollingProtocol).await;
            server.await.unwrap();
            if content_type == "video/mp4" {
                assert!(result.record.error.is_none(), "{:?}", result.record.error);
                assert_eq!(result.downloaded_content.unwrap().as_ref(), b"video-bytes");
                assert!(
                    result
                        .record
                        .trace
                        .as_ref()
                        .and_then(|trace| trace.response_body_eof_ns)
                        .is_some(),
                    "a drained binary download supplies the aggregate body EOF"
                );
            } else {
                assert!(result.downloaded_content.is_none());
                assert_eq!(result.record.status, None);
                let error = result.record.error.unwrap();
                assert_eq!(error.kind, aiperf_core::model::exchange::measure::ErrorKind::Other);
                assert_eq!(error.report_type(), "VideoDownloadError");
                assert_eq!(error.code, Some(500));
                assert_eq!(error.message, "No binary content returned");
                assert_eq!(
                    result
                        .record
                        .trace
                        .as_ref()
                        .and_then(|trace| trace.response_body_eof_ns),
                    None,
                    "a failed missing-binary lifecycle must not export the drained \
                     text body as its successful EOF"
                );
            }
        }
    }).await;
}

#[tokio::test(flavor = "current_thread")]
async fn non_utf8_text_body_errors_the_record() {
    // The oracle's `ClientResponse.text()` strict-decodes a text body with the
    // effective charset (an explicit `charset` parameter, else UTF-8) and
    // raises `UnicodeDecodeError` when that fails. The request is then an
    // error with no retained responses. A binary content type keeps its bytes
    // and never errors, and a charset-tagged latin-1 body decodes cleanly.
    tokio::task::LocalSet::new()
        .run_until(async {
            for (content_type, body, expect_error, expected_text) in [
                ("text/plain", vec![0xff_u8, 0xfe, 0x00], true, ""),
                ("text/plain", b"plain ascii".to_vec(), false, "plain ascii"),
                ("text/plain; charset=iso-8859-1", vec![0xe9_u8], false, "é"),
                ("application/octet-stream", vec![0xff_u8, 0xfe], false, ""),
            ] {
                let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
                let url = format!("http://{}/", listener.local_addr().unwrap());
                let body_for_server = body.clone();
                let server = tokio::task::spawn_local(async move {
                    let (mut stream, _) = listener.accept().await.unwrap();
                    let mut request = Vec::new();
                    loop {
                        let mut chunk = [0; 1024];
                        let read = stream.read(&mut chunk).await.unwrap();
                        assert!(read > 0);
                        request.extend_from_slice(&chunk[..read]);
                        if request.windows(4).any(|bytes| bytes == b"\r\n\r\n") {
                            break;
                        }
                    }
                    let head = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body_for_server.len()
                    );
                    stream.write_all(head.as_bytes()).await.unwrap();
                    stream.write_all(&body_for_server).await.unwrap();
                });
                let transport = HttpTransport::new(RealClock::new(), ClientConfig::default());
                let record = transport.get(&RequestConfig::new(url)).await;
                server.await.unwrap();
                if expect_error {
                    let error = record
                        .error
                        .as_ref()
                        .unwrap_or_else(|| panic!("{content_type}: expected a decode error"));
                    assert_eq!(
                        error.kind,
                        aiperf_core::model::exchange::measure::ErrorKind::Decode,
                        "{content_type}"
                    );
                    assert_eq!(error.report_type(), "UnicodeDecodeError", "{content_type}");
                    assert!(
                        record.responses.is_empty(),
                        "{content_type}: an errored decode retains no responses"
                    );
                } else {
                    assert!(record.error.is_none(), "{content_type}: {:?}", record.error);
                    match &record.responses[0] {
                        Response::Text(response) => {
                            assert_eq!(response.text, expected_text, "{content_type}");
                        }
                        Response::Binary(response) => {
                            assert_eq!(response.raw_bytes.as_ref(), body.as_slice());
                        }
                        other => panic!("{content_type}: unexpected response {other:?}"),
                    }
                }
            }
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn binary_and_text_content_types_match_aiohttp() {
    tokio::task::LocalSet::new().run_until(async {
        for (header, expected, binary) in [
            (None, "application/octet-stream", true),
            (Some(""), "application/octet-stream", true),
            (Some("garbage"), "application/octet-stream", true),
            (Some("text"), "application/octet-stream", true),
            (Some("IMAGE/PNG; charset=x"), "image/png", true),
            (Some("application/octet-stream"), "application/octet-stream", true),
            (Some("TEXT/PLAIN; charset=utf-8"), "text/plain", false),
        ] {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let url = format!("http://{}/", listener.local_addr().unwrap());
            let server = tokio::task::spawn_local(async move {
                let (mut stream, _) = listener.accept().await.unwrap();
                let mut request = Vec::new();
                loop {
                    let mut chunk = [0; 1024];
                    let read = stream.read(&mut chunk).await.unwrap();
                    assert!(read > 0);
                    request.extend_from_slice(&chunk[..read]);
                    if request.windows(4).any(|bytes| bytes == b"\r\n\r\n") { break; }
                }
                let content_type = header.map(|value| format!("Content-Type: {value}\r\n")).unwrap_or_default();
                stream.write_all(format!("HTTP/1.1 200 OK\r\n{content_type}Content-Length: 11\r\nConnection: close\r\n\r\n{{\"ok\":true}}").as_bytes()).await.unwrap();
            });
            let transport = HttpTransport::new(RealClock::new(), ClientConfig::default());
            let record = transport.get(&RequestConfig::new(url)).await;
            server.await.unwrap();
            assert!(record.error.is_none(), "{:?}", record.error);
            match &record.responses[0] {
                Response::Binary(response) => {
                    assert!(binary);
                    assert_eq!(response.content_type.as_deref(), Some(expected));
                    assert_eq!(response.raw_bytes.as_ref(), b"{\"ok\":true}");
                }
                Response::Text(response) => {
                    assert!(!binary);
                    assert_eq!(response.content_type.as_deref(), Some(expected));
                    assert_eq!(response.text, "{\"ok\":true}");
                }
                other => panic!("unexpected response {other:?}"),
            }
        }
    }).await;
}

/// A dataset download keeps arbitrary bytes under either octet-stream
/// spelling. Hugging Face's cached-asset CDN serves audio as
/// `binary/octet-stream`; classifying that as text failed the strict UTF-8
/// decode before the caller ever saw the body, which is what made the
/// librispeech catalog key skip every row.
#[tokio::test(flavor = "current_thread")]
async fn dataset_download_keeps_octet_stream_bytes_under_any_top_level_type() {
    tokio::task::LocalSet::new().run_until(async {
        // `fLaC` followed by bytes that are invalid UTF-8: a text
        // classification would raise UnicodeDecodeError here.
        const BODY: &[u8] = &[0x66, 0x4c, 0x61, 0x43, 0xff, 0xfe, 0x00, 0x81];
        for content_type in ["binary/octet-stream", "application/octet-stream"] {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let url = format!("http://{}/asset.flac", listener.local_addr().unwrap());
            let server = tokio::task::spawn_local(async move {
                let (mut stream, _) = listener.accept().await.unwrap();
                let mut request = Vec::new();
                loop {
                    let mut chunk = [0; 1024];
                    let read = stream.read(&mut chunk).await.unwrap();
                    assert!(read > 0);
                    request.extend_from_slice(&chunk[..read]);
                    if request.windows(4).any(|bytes| bytes == b"\r\n\r\n") {
                        break;
                    }
                }
                stream
                    .write_all(
                        format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            BODY.len()
                        )
                        .as_bytes(),
                    )
                    .await
                    .unwrap();
                stream.write_all(BODY).await.unwrap();
            });
            let transport = HttpTransport::new(RealClock::new(), ClientConfig::default());
            let record = transport.get_dataset(&RequestConfig::new(url)).await;
            server.await.unwrap();
            assert!(
                record.error.is_none(),
                "{content_type}: {:?}",
                record.error
            );
            let [Response::Binary(response)] = record.responses.as_slice() else {
                panic!(
                    "{content_type}: expected one binary response, got {:?}",
                    record.responses
                );
            };
            assert_eq!(response.raw_bytes.as_ref(), BODY, "{content_type}");
        }
    })
    .await;
}
