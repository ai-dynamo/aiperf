// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native polling, capture, and credential policy proofs.

use aiperf_core::model::exchange::measure::{ReportTypeOverride, Response};
use aiperf_core::transport_http_wire::models::RequestConfig;
use aiperf_core::transport_http_wire::transport::http_transport::HttpTransport;
use aiperf_core::transport_http_wire::transport::polling::{
    JsonVideoPollingProtocol, PollingOptions, submit_and_poll,
};
use bytes::Bytes;
use std::rc::Rc;
use std::time::Duration;

/// How long a scripted server may wait for its remaining scripted requests
/// before the test fails.
///
/// The server body is a bare `accept()` loop, so a client that stops
/// dispatching early — any drift in an authored wire policy — leaves it parked
/// in `accept()` forever. An unbounded join on that task would then hang until
/// the CI job's own timeout instead of reporting the drift.
const SCRIPTED_SERVER_BUDGET: Duration = Duration::from_secs(5);

/// A scripted poll server plus the bounded join that reads its captured
/// requests, so no test can accidentally wait on `accept()` unbounded.
struct ScriptedPollServer {
    base: String,
    server: tokio::task::JoinHandle<Vec<String>>,
}

impl ScriptedPollServer {
    /// Await the request heads the server captured, failing within
    /// [`SCRIPTED_SERVER_BUDGET`] if the client never completed the script.
    async fn requests(self) -> Vec<String> {
        tokio::time::timeout(SCRIPTED_SERVER_BUDGET, self.server)
            .await
            .expect("the scripted server did not receive every scripted request")
            .unwrap()
    }
}

async fn scripted_poll_server(responses: Vec<(u16, String)>) -> ScriptedPollServer {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let base = format!("http://{address}");
    let server = tokio::spawn(async move {
        let mut requests = Vec::new();
        for (status, body) in responses {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut request = Vec::new();
            let (head_end, length) = loop {
                if let Some(end) = request.windows(4).position(|bytes| bytes == b"\r\n\r\n") {
                    let head_end = end + 4;
                    let length = String::from_utf8_lossy(&request[..head_end])
                        .lines()
                        .find_map(|line| {
                            let (name, value) = line.split_once(':')?;
                            name.eq_ignore_ascii_case("content-length")
                                .then(|| value.trim().parse::<usize>().unwrap())
                        })
                        .unwrap_or(0);
                    break (head_end, length);
                }
                let mut bytes = [0_u8; 4096];
                let count = socket.read(&mut bytes).await.unwrap();
                assert!(count > 0);
                request.extend_from_slice(&bytes[..count]);
                assert!(request.len() <= 8192);
            };
            while request.len() < head_end + length {
                let mut bytes = [0_u8; 4096];
                let count = socket.read(&mut bytes).await.unwrap();
                assert!(count > 0);
                request.extend_from_slice(&bytes[..count]);
                assert!(request.len() <= 8192);
            }
            requests.push(String::from_utf8(request[..head_end].to_vec()).unwrap());
            let content_url = format!("http://video-user:video-pass@{address}/content");
            let body = body.replace("$CONTENT_URL", &content_url);
            socket.write_all(format!("HTTP/1.1 {status} response\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}", body.len()).as_bytes()).await.unwrap();
            socket.shutdown().await.unwrap();
        }
        requests
    });
    ScriptedPollServer { base, server }
}

#[tokio::test(flavor = "current_thread")]
async fn terminal_protocol_poll_bodies_remain_raw_only_wire_evidence() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for body in [
                r#"{"status":"failed","error":{"message":"provider rejected"}}"#,
                "not-json",
            ] {
                let server =
                    scripted_poll_server(vec![(200, r#"{"id":"job"}"#.into()), (200, body.into())])
                        .await;
                let base = &server.base;
                let clock = Rc::new(aiperf_core::clock::SimClock::new());
                let transport = HttpTransport::new(clock.clone(), Default::default());
                let result = submit_and_poll(
                    &transport,
                    clock,
                    &RequestConfig::new(format!("{base}/videos")),
                    Bytes::from_static(b"{}"),
                    PollingOptions {
                        timeout_ns: 5_000_000_000,
                        interval_ns: 0,
                        download_content: false,
                        max_redirects: 5,
                    },
                    &JsonVideoPollingProtocol,
                )
                .await;
                assert!(result.record.error.is_some());
                assert_eq!(result.record.trailing_wire_only_responses, 1);
                assert_eq!(result.record.inference_responses().unwrap().len(), 1);
                let Some(Response::Text(response)) = result.record.responses.last() else {
                    panic!("terminal poll body missing");
                };
                assert_eq!(response.body.as_ref(), body.as_bytes());
                assert_eq!(server.requests().await.len(), 2);
            }
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn server_chosen_content_userinfo_is_refused_before_wire_dispatch() {
    use base64::Engine;
    tokio::task::LocalSet::new()
        .run_until(async {
            let encoded = base64::engine::general_purpose::STANDARD.encode("video-user:video-pass");
            let authorization = format!("Basic {encoded}");
            // Only the submit and the completed poll are scripted: the URL policy
            // rejects a server-chosen content URL whose authority carries
            // userinfo before the download is dispatched, so a third scripted
            // response (a download attempt) is unreachable. Reaching it would
            // park the server in `accept()`; the join's budget turns that into
            // a failure instead of a hang.
            let server = scripted_poll_server(vec![
                (200, r#"{"id":"job"}"#.into()),
                (200, r#"{"status":"completed","url":"$CONTENT_URL"}"#.into()),
            ])
            .await;
            let base = &server.base;
            let clock = Rc::new(aiperf_core::clock::SimClock::new());
            let transport = HttpTransport::new(clock.clone(), Default::default());
            let result = submit_and_poll(
                &transport,
                clock,
                &RequestConfig::new(format!("{base}/videos")),
                Bytes::from_static(b"{}"),
                PollingOptions {
                    timeout_ns: 5_000_000_000,
                    interval_ns: 0,
                    download_content: true,
                    max_redirects: 5,
                },
                &JsonVideoPollingProtocol,
            )
            .await;
            // Exactly the submit and the poll reached the wire.
            assert_eq!(server.requests().await.len(), 2);
            let record = result.record;
            let error = record
                .error
                .as_ref()
                .expect("a userinfo content URL must fail the run");
            assert!(
                error.message.contains("invalid content URL"),
                "{}",
                error.message
            );
            assert_eq!(
                error.report_type_override,
                Some(ReportTypeOverride::Endpoint(
                    "VideoDownloadError".to_owned()
                ))
            );
            // The refused URL registers no download credentials, and neither
            // the diagnostic nor the registry may carry the scripted userinfo.
            assert!(!record.secret_values.contains_text(&authorization));
            assert!(!record.secret_values.contains_text(&encoded));
            assert!(!error.message.contains(&authorization));
            assert!(!error.message.contains(&encoded));
        })
        .await;
}

async fn capture_request(listener: &tokio::net::TcpListener) -> (tokio::net::TcpStream, String) {
    use tokio::io::AsyncReadExt;
    let (mut stream, _) =
        tokio::time::timeout(std::time::Duration::from_secs(3), listener.accept())
            .await
            .unwrap()
            .unwrap();
    let mut bytes = Vec::new();
    let end = loop {
        let mut chunk = [0; 1024];
        let size = stream.read(&mut chunk).await.unwrap();
        assert!(size > 0 && bytes.len() < 16384);
        bytes.extend_from_slice(&chunk[..size]);
        if let Some(end) = bytes.windows(4).position(|w| w == b"\r\n\r\n") {
            break end + 4;
        }
    };
    let headers = String::from_utf8(bytes[..end].to_vec()).unwrap();
    let length = headers
        .lines()
        .find_map(|line| {
            let (name, value) = line.split_once(':')?;
            name.eq_ignore_ascii_case("content-length")
                .then(|| value.trim().parse::<usize>().unwrap())
        })
        .unwrap_or(0);
    while bytes.len() < end + length {
        let mut chunk = [0; 1024];
        let size = stream.read(&mut chunk).await.unwrap();
        assert!(size > 0);
        bytes.extend_from_slice(&chunk[..size]);
    }
    (stream, headers)
}

async fn reply(stream: &mut tokio::net::TcpStream, status: &str, extra: &str, body: &[u8]) {
    use tokio::io::AsyncWriteExt;
    let content_type = if extra.contains("Content-Type:") {
        ""
    } else {
        "Content-Type: application/json\r\n"
    };
    let headers = format!(
        "HTTP/1.1 {status}\r\n{extra}{content_type}Content-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(headers.as_bytes()).await.unwrap();
    stream.write_all(body).await.unwrap();
}

#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn video_content_wire_policy_signed_unsigned_and_redirect_hops() {
    use aiperf_core::clock::SimClock;
    use aiperf_core::clock::UtcMonotonicAnchor;
    use aiperf_core::transport_http_wire::config::ClientConfig;
    use aiperf_core::transport_http_wire::sigv4::{SigV4Credentials, SigV4Request};
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        for (foreign, signed, redirects) in [
            (true, false, false),
            (true, true, false),
            (false, true, false),
            (false, false, false),
            (true, false, true),
            (false, false, true),
            (false, true, true),
        ] {
            let source = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let destination = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let source_url = format!("http://{}/v1/videos", source.local_addr().unwrap());
            let download_url = format!(
                "http://{}/content",
                if foreign {
                    destination.local_addr().unwrap()
                } else {
                    source.local_addr().unwrap()
                }
            );
            let server = tokio::spawn(async move {
                let (mut submit, _) = capture_request(&source).await;
                reply(&mut submit, "200 OK", "", br#"{"id":"j1"}"#).await;
                drop(submit);
                let (mut poll, _) = capture_request(&source).await;
                let body = serde_json::to_vec(
                    &serde_json::json!({"id":"j1", "status":"completed", "url":download_url}),
                )
                .unwrap();
                reply(&mut poll, "200 OK", "", &body).await;
                drop(poll);
                let download_listener = if foreign { &destination } else { &source };
                let (mut download, headers) = capture_request(download_listener).await;
                if redirects {
                    // A same-origin PATH reference: the hop stays on the host
                    // that served the 3xx, so `foreign` still decides the
                    // credential reduction applied to the second request.
                    reply(&mut download, "302 Found", "Location: /real.mp4\r\n", b"").await;
                    drop(download);
                    let (mut hop, hop_headers) = capture_request(download_listener).await;
                    reply(
                        &mut hop,
                        "200 OK",
                        "Content-Type: video/mp4\r\n",
                        b"video-bytes",
                    )
                    .await;
                    drop(hop);
                    (
                        headers.to_ascii_lowercase(),
                        Some(hop_headers.to_ascii_lowercase()),
                    )
                } else {
                    reply(
                        &mut download,
                        "200 OK",
                        "Content-Type: video/mp4\r\n",
                        b"video-bytes",
                    )
                    .await;
                    drop(download);
                    (headers.to_ascii_lowercase(), None)
                }
            });
            let clock = Rc::new(SimClock::new());
            let transport = HttpTransport::new(clock.clone(), ClientConfig::default())
                .with_sigv4_utc_anchor(
                    UtcMonotonicAnchor::new(1_440_938_160_000_000_000, 0, 0).unwrap(),
                )
                .with_sigv4_credentials(
                    SigV4Credentials::new(
                        "test-access",
                        "test-secret",
                        Some("test-session-token".into()),
                        None,
                    )
                    .unwrap(),
                );
            let mut config = RequestConfig::new(source_url)
                .header("X-Acme-Token", "test-token")
                .header("User-Agent", "test-agent")
                .request_id("request")
                .correlation_id("session")
                .parent_correlation_id("parent");
            if signed {
                config.sigv4 =
                    Some(SigV4Request::explicit("us-west-2", "sagemaker", None).unwrap());
            } else {
                config = config.header("authorization", "Bearer test-key");
            }
            let result = submit_and_poll(
                &transport,
                clock,
                &config,
                Bytes::from_static(b"{}"),
                PollingOptions {
                    timeout_ns: 10_000_000_000,
                    interval_ns: 1,
                    download_content: true,
                    max_redirects: 5,
                },
                &JsonVideoPollingProtocol,
            )
            .await;
            let (headers, hop_headers) = server.await.unwrap();
            assert!(headers.contains("user-agent: test-agent"), "{headers}");
            if foreign {
                for secret in [
                    "authorization:",
                    "x-acme-token:",
                    "x-request-id:",
                    "x-correlation-id:",
                    "x-session-affinity:",
                    "x-amz-security-token:",
                ] {
                    assert!(!headers.contains(secret), "{headers}");
                }
            } else {
                assert!(headers.contains("x-acme-token: test-token"), "{headers}");
                assert!(
                    headers.contains(if signed {
                        "authorization: aws4-hmac-sha256"
                    } else {
                        "authorization: bearer test-key"
                    }),
                    "{headers}"
                );
            }
            if let Some(hop) = hop_headers {
                // The content download follows the 3xx, and the credential
                // policy is re-decided for the hop rather than inherited from
                // the first request.
                assert!(hop.starts_with("get /real.mp4 "), "{hop}");
                assert!(hop.contains("user-agent: test-agent"), "{hop}");
                if foreign {
                    for secret in [
                        "authorization:",
                        "x-acme-token:",
                        "x-request-id:",
                        "x-correlation-id:",
                        "x-session-affinity:",
                        "x-amz-security-token:",
                    ] {
                        assert!(!hop.contains(secret), "{hop}");
                    }
                } else {
                    assert!(hop.contains("x-acme-token: test-token"), "{hop}");
                    assert!(
                        hop.contains(if signed {
                            "authorization: aws4-hmac-sha256"
                        } else {
                            "authorization: bearer test-key"
                        }),
                        "{hop}"
                    );
                }
            }
            assert!(result.record.error.is_none(), "{:?}", result.record.error);
            assert_eq!(
                result.downloaded_content,
                Some(Bytes::from_static(b"video-bytes"))
            );
        }
    });
}

#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn video_content_redirect_crosses_to_a_foreign_origin_without_credentials() {
    use aiperf_core::clock::SimClock;
    use aiperf_core::transport_http_wire::config::ClientConfig;
    // The presigned/S3 shape this item exists for: the endpoint answers the
    // content GET with a 3xx naming an ABSOLUTE URL on another host, and the
    // hop must arrive there carrying only the User-Agent allowlist.
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let source = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let destination = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let source_url = format!("http://{}/v1/videos", source.local_addr().unwrap());
        let content_url = format!("http://{}/content", source.local_addr().unwrap());
        let object_url = format!("http://{}/object.mp4", destination.local_addr().unwrap());
        let server = tokio::spawn(async move {
            let (mut submit, _) = capture_request(&source).await;
            reply(&mut submit, "200 OK", "", br#"{"id":"j1"}"#).await;
            drop(submit);
            let (mut poll, _) = capture_request(&source).await;
            let body = serde_json::to_vec(
                &serde_json::json!({"id":"j1", "status":"completed", "url":content_url}),
            )
            .unwrap();
            reply(&mut poll, "200 OK", "", &body).await;
            drop(poll);
            let (mut content, content_headers) = capture_request(&source).await;
            reply(
                &mut content,
                "302 Found",
                &format!("Location: {object_url}\r\n"),
                b"",
            )
            .await;
            drop(content);
            let (mut object, object_headers) = capture_request(&destination).await;
            reply(
                &mut object,
                "200 OK",
                "Content-Type: video/mp4\r\n",
                b"video-bytes",
            )
            .await;
            drop(object);
            (
                content_headers.to_ascii_lowercase(),
                object_headers.to_ascii_lowercase(),
            )
        });
        let clock = Rc::new(SimClock::new());
        let transport = HttpTransport::new(clock.clone(), ClientConfig::default());
        let config = RequestConfig::new(source_url)
            .header("X-Acme-Token", "test-token")
            .header("User-Agent", "test-agent")
            .request_id("request")
            .correlation_id("session")
            .parent_correlation_id("parent")
            .header("authorization", "Bearer test-key");
        let result = submit_and_poll(
            &transport,
            clock,
            &config,
            Bytes::from_static(b"{}"),
            PollingOptions {
                timeout_ns: 10_000_000_000,
                interval_ns: 1,
                download_content: true,
                max_redirects: 5,
            },
            &JsonVideoPollingProtocol,
        )
        .await;
        let (content_headers, object_headers) = server.await.unwrap();
        // The first request is same-origin and keeps the endpoint credentials.
        assert!(
            content_headers.contains("x-acme-token: test-token"),
            "{content_headers}"
        );
        assert!(
            content_headers.contains("authorization: bearer test-key"),
            "{content_headers}"
        );
        // The hop is foreign: only the User-Agent allowlist survives.
        assert!(
            object_headers.starts_with("get /object.mp4 "),
            "{object_headers}"
        );
        assert!(
            object_headers.contains("user-agent: test-agent"),
            "{object_headers}"
        );
        for secret in [
            "authorization:",
            "x-acme-token:",
            "x-request-id:",
            "x-correlation-id:",
            "x-session-affinity:",
        ] {
            assert!(!object_headers.contains(secret), "{object_headers}");
        }
        assert!(result.record.error.is_none(), "{:?}", result.record.error);
        assert_eq!(
            result.downloaded_content,
            Some(Bytes::from_static(b"video-bytes"))
        );
    });
}

#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn video_content_redirect_chain_stops_at_the_oracle_budget() {
    use aiperf_core::clock::SimClock;
    use aiperf_core::transport_http_wire::config::ClientConfig;
    // The oracle's budget is five hops: the sixth consecutive 3xx fails at
    // redirect validation with the refusing status as the code.
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let source = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let source_url = format!("http://{}/v1/videos", source.local_addr().unwrap());
        let content_url = format!("http://{}/content", source.local_addr().unwrap());
        let server = tokio::spawn(async move {
            let (mut submit, _) = capture_request(&source).await;
            reply(&mut submit, "200 OK", "", br#"{"id":"j1"}"#).await;
            drop(submit);
            let (mut poll, _) = capture_request(&source).await;
            let body = serde_json::to_vec(
                &serde_json::json!({"id":"j1", "status":"completed", "url":content_url}),
            )
            .unwrap();
            reply(&mut poll, "200 OK", "", &body).await;
            drop(poll);
            let mut paths = Vec::new();
            for index in 0..=5 {
                let (mut download, headers) = capture_request(&source).await;
                paths.push(headers.lines().next().unwrap_or_default().to_owned());
                reply(
                    &mut download,
                    "302 Found",
                    &format!("Location: /h{}\r\n", index + 1),
                    b"",
                )
                .await;
                drop(download);
            }
            paths
        });
        let clock = Rc::new(SimClock::new());
        let transport = HttpTransport::new(clock.clone(), ClientConfig::default());
        let result = submit_and_poll(
            &transport,
            clock,
            &RequestConfig::new(source_url),
            Bytes::from_static(b"{}"),
            PollingOptions {
                timeout_ns: 10_000_000_000,
                interval_ns: 1,
                download_content: true,
                max_redirects: 5,
            },
            &JsonVideoPollingProtocol,
        )
        .await;
        let paths = server.await.unwrap();
        assert_eq!(paths.len(), 6, "{paths:?}");
        assert!(paths[5].starts_with("GET /h5 "), "{paths:?}");
        let error = result.record.error.expect("redirect chain must fail");
        assert!(
            error.message.contains("redirect limit exceeded"),
            "{}",
            error.message
        );
        assert_eq!(error.code, Some(302));
        assert!(result.downloaded_content.is_none());
    });
}

#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn video_content_download_failure_keeps_the_observed_status_code() {
    use aiperf_core::clock::SimClock;
    use aiperf_core::model::exchange::measure::ReportTypeOverride;
    use aiperf_core::transport_http_wire::config::ClientConfig;
    // The oracle reports every download failure as a VideoDownloadError whose
    // code is the observed status (`failure(..., status if record.error else
    // 500)`); a 404 must not export a codeless error.
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let source = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let source_url = format!("http://{}/v1/videos", source.local_addr().unwrap());
        let content_url = format!("http://{}/content", source.local_addr().unwrap());
        let server = tokio::spawn(async move {
            let (mut submit, _) = capture_request(&source).await;
            reply(&mut submit, "200 OK", "", br#"{"id":"j1"}"#).await;
            drop(submit);
            let (mut poll, _) = capture_request(&source).await;
            let body = serde_json::to_vec(
                &serde_json::json!({"id":"j1", "status":"completed", "url":content_url}),
            )
            .unwrap();
            reply(&mut poll, "200 OK", "", &body).await;
            drop(poll);
            let (mut download, _) = capture_request(&source).await;
            reply(
                &mut download,
                "404 Not Found",
                "Content-Type: text/plain\r\n",
                b"missing",
            )
            .await;
            drop(download);
        });
        let clock = Rc::new(SimClock::new());
        let transport = HttpTransport::new(clock.clone(), ClientConfig::default());
        let result = submit_and_poll(
            &transport,
            clock,
            &RequestConfig::new(source_url),
            Bytes::from_static(b"{}"),
            PollingOptions {
                timeout_ns: 10_000_000_000,
                interval_ns: 1,
                download_content: true,
                max_redirects: 5,
            },
            &JsonVideoPollingProtocol,
        )
        .await;
        server.await.unwrap();
        let error = result.record.error.expect("a 404 download must fail");
        assert_eq!(error.code, Some(404), "{}", error.message);
        assert_eq!(
            error.report_type_override,
            Some(ReportTypeOverride::Endpoint(
                "VideoDownloadError".to_owned()
            ))
        );
        assert_eq!(result.record.status, None);
        assert!(result.downloaded_content.is_none());
    });
}

#[test]
fn video_content_chain_timeout_stamps_the_failure_instant() {
    use aiperf_core::clock::SimClock;
    use aiperf_core::transport_http_wire::config::ClientConfig;
    // A completed redirect followed by a stalled hop must end the lifecycle at
    // the chain deadline, not at the previous hop's end.
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let source = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let source_url = format!("http://{}/v1/videos", source.local_addr().unwrap());
        let content_url = format!("http://{}/content", source.local_addr().unwrap());
        let (stalled_tx, stalled_rx) = tokio::sync::oneshot::channel();
        let clock = Rc::new(SimClock::new());
        let server_clock = clock.clone();
        let server = tokio::task::spawn_local(async move {
            let (mut submit, _) = capture_request(&source).await;
            reply(&mut submit, "200 OK", "", br#"{"id":"j1"}"#).await;
            drop(submit);
            let (mut poll, _) = capture_request(&source).await;
            let body = serde_json::to_vec(
                &serde_json::json!({"id":"j1", "status":"completed", "url":content_url}),
            )
            .unwrap();
            reply(&mut poll, "200 OK", "", &body).await;
            drop(poll);
            let (mut content, _) = capture_request(&source).await;
            // Spend part of the chain on the completed redirect. Its next
            // hop's own request budget therefore ends strictly AFTER the
            // shared chain deadline; the two timeout labels cannot race.
            server_clock.advance_to(100_000_000);
            reply(&mut content, "302 Found", "Location: /stall\r\n", b"").await;
            drop(content);
            // Accept the hop and never answer it.
            let (stalled, _) = capture_request(&source).await;
            stalled_tx.send(()).unwrap();
            std::future::pending::<()>().await;
            drop(stalled);
        });
        let total_timeout_ns = 500_000_000;
        let transport = HttpTransport::new(
            clock.clone(),
            ClientConfig {
                total_timeout_ns: Some(total_timeout_ns),
                ..ClientConfig::default()
            },
        );
        let dispatch_clock = clock.clone();
        let dispatch = tokio::task::spawn_local(async move {
            submit_and_poll(
                &transport,
                dispatch_clock,
                &RequestConfig::new(source_url),
                Bytes::from_static(b"{}"),
                PollingOptions {
                    timeout_ns: 10_000_000_000,
                    interval_ns: 1,
                    download_content: true,
                    max_redirects: 5,
                },
                &JsonVideoPollingProtocol,
            )
            .await
        });
        tokio::time::timeout(SCRIPTED_SERVER_BUDGET, stalled_rx)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(clock.next_event_time(), Some(total_timeout_ns));
        clock.advance_to(total_timeout_ns - 1);
        tokio::task::yield_now().await;
        assert!(
            !dispatch.is_finished(),
            "chain timed out one nanosecond early"
        );
        clock.advance_to(total_timeout_ns);
        let result = tokio::time::timeout(SCRIPTED_SERVER_BUDGET, dispatch)
            .await
            .expect("the virtual chain deadline must fire")
            .unwrap();
        server.abort();
        let _ = server.await;
        let error = result.record.error.expect("a stalled hop must fail");
        assert!(
            error.message.contains("download timeout exceeded"),
            "{}",
            error.message
        );
        assert_eq!(error.code, Some(500));
        assert_eq!(result.record.status, None);
        let start_ns = result.record.start_ns;
        let end_ns = result
            .record
            .end_ns
            .expect("the failure instant must be stamped");
        assert_eq!(start_ns, 0);
        assert_eq!(end_ns, total_timeout_ns);
    });
}

/// A cancellation that lands after a redirect's headers arrive but before the
/// transport's redirect handling redacts them must not export the raw
/// `Location`: the value can carry a presigned URL's credentials in its query.
/// The cancelled attempt's headers are merged into the exported aggregate, so
/// the merge point is the last place the redaction can be applied.
///
/// The cancellation deadline is anchored to the submit's send completion.
/// A body-only idle-timer observation proves the poll headers have been parsed
/// before virtual time crosses that cancellation instant.
#[test]
fn cancelled_poll_attempt_redacts_a_server_selected_location() {
    use aiperf_core::clock::{Clock, RunOutcome, SimClock};
    use aiperf_core::transport_http_wire::config::ClientConfig;
    use std::{future::Future, pin::Pin};

    // Delegate every timer unchanged, observing only the body idle timer after
    // the server moved to t=1ns. Head-idle is disabled, so this arm is evidence
    // the target response head reached the client, not merely the socket.
    struct PollBodyClock {
        inner: Rc<SimClock>,
        body_wait: Rc<tokio::sync::Notify>,
    }
    impl Clock for PollBodyClock {
        fn now_ns(&self) -> i64 {
            self.inner.now_ns()
        }
        fn is_virtual(&self) -> bool {
            true
        }
        fn sleep(self: Rc<Self>, duration_ns: i64) -> Pin<Box<dyn Future<Output = ()>>> {
            let deadline = self.now_ns().saturating_add(duration_ns);
            self.sleep_until(deadline)
        }
        fn sleep_until(self: Rc<Self>, deadline_ns: i64) -> Pin<Box<dyn Future<Output = ()>>> {
            if deadline_ns == 3_000_000_001 {
                self.body_wait.notify_one();
            }
            self.inner.clone().sleep_until(deadline_ns)
        }
        fn drive(self: Rc<Self>, body: Pin<Box<dyn Future<Output = ()> + '_>>) -> RunOutcome {
            self.inner.clone().drive(body)
        }
    }
    const SIGNATURE: &str = "leaked-presigned-signature";
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let sim = Rc::new(SimClock::new());
        let body_wait = Rc::new(tokio::sync::Notify::new());
        let clock = Rc::new(PollBodyClock { inner: sim.clone(), body_wait: body_wait.clone() });
        let server_clock = sim.clone();
        let server = tokio::task::spawn_local(async move {
            use tokio::io::{AsyncReadExt, AsyncWriteExt};
            let (mut submit, _) = capture_request(&listener).await;
            reply(&mut submit, "200 OK", "", br#"{"id":"job"}"#).await;
            drop(submit);
            // A 300 is terminal for the redirect loop, so the transport drains
            // its body; withholding that body keeps the poll in flight until
            // the cancellation deadline fires.
            let (mut poll, _) = capture_request(&listener).await;
            server_clock.advance_to(1);
            poll.write_all(
                format!(
                    "HTTP/1.1 300 Multiple Choices\r\nLocation: https://bucket.example/object?X-Amz-Signature={SIGNATURE}\r\nContent-Length: 64\r\n\r\n"
                )
                .as_bytes(),
            )
            .await
            .unwrap();
            // Keep the body incomplete until the client abandons the
            // connection at its cancellation deadline, so the test ends as soon
            // as the leak window closes rather than on a fixed sleep.
            let mut drained = [0_u8; 64];
            while poll.read(&mut drained).await.is_ok_and(|read| read > 0) {}
        });
        let transport = HttpTransport::new(clock.clone(), ClientConfig {
            head_idle_timeout_ns: None,
            read_idle_timeout_ns: Some(3_000_000_000),
            ..ClientConfig::default()
        });
        let dispatch = tokio::task::spawn_local(async move { submit_and_poll(
            &transport,
            clock,
            &RequestConfig::new(format!("http://{address}/videos")).cancel_after_ns(2_000_000_000),
            Bytes::from_static(b"{}"),
            PollingOptions {
                timeout_ns: 5_000_000_000,
                interval_ns: 0,
                download_content: false,
                max_redirects: 5,
            },
            &JsonVideoPollingProtocol,
        )
        .await });
        tokio::time::timeout(SCRIPTED_SERVER_BUDGET, body_wait.notified())
            .await.expect("the target poll headers must reach the body reader");
        sim.advance_to(1_999_999_999);
        tokio::task::yield_now().await;
        assert!(!dispatch.is_finished(), "cancellation fired one nanosecond early");
        sim.advance_to(2_000_000_000);
        let result = tokio::time::timeout(SCRIPTED_SERVER_BUDGET, dispatch)
            .await.expect("the virtual cancellation deadline must fire").unwrap();
        assert_eq!(result.record.end_ns, Some(2_000_000_000));
        tokio::time::timeout(SCRIPTED_SERVER_BUDGET, server).await.unwrap().unwrap();
        assert!(result.record.was_cancelled(), "{:?}", result.record.error);
        assert_eq!(result.record.status, Some(499));
        assert_eq!(
            result
                .record
                .response_headers
                .get("location")
                .map(String::as_str),
            Some("<redacted>"),
            "a cancelled attempt must not export a server-selected Location"
        );
        assert!(
            !result
                .record
                .response_headers
                .values()
                .any(|value| value.contains(SIGNATURE)),
            "presigned signature leaked: {:?}",
            result.record.response_headers
        );
    });
}
