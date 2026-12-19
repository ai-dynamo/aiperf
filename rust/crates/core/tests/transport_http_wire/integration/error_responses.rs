// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Non-2xx HTTP responses carry the error body BOTH on the record's error and
//! in raw capture. Pinned-source fact (oracle HEAD `e4bb2f83`: the body is read
//! into `ErrorDetails.message` and the oracle record returns BEFORE any
//! `responses` append): the explicitly selected
//! `agentx-1.0.12` artifact contract reproduces that empty-responses
//! population at raw-row PROJECTION (`aiperf_results::records`), while native capture
//! retains the exact drained body as a `Response::Text` entry so preflight
//! diagnostics, server-metrics scrapes and native raw exports keep it. The
//! body is drained under the configured response-body bound, and the error
//! preserves code + reason type + body message.
//!
//! Registered by the harness root: `#[path = "integration/error_responses.rs"] mod
//! error_responses;` in the `transport_http_wire` integration harness root.

use aiperf_core::clock::RealClock;
use aiperf_core::model::exchange::measure::ErrorKind;
use aiperf_core::model::exchange::measure::Response;
use aiperf_core::model::exchange::measure::SseFieldName;
use aiperf_core::transport_http_wire::config::ClientConfig;
use aiperf_core::transport_http_wire::models::RequestConfig;
use aiperf_core::transport_http_wire::transport::http_transport::HttpTransport;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

/// A 500 with a body: raw capture retains the exact body as one `Response::Text`
/// entry, the drained body is the error's message, the reason phrase is its
/// type, and the record's fully-drained reusable-connection flag is preserved.
/// (The selected `agentx-1.0.12` contract's empty-responses population is a
/// raw-row projection behavior, covered in `aiperf_results::records`.) The server drains
/// the full request (head + declared body) and everything runs under finite
/// timeouts so a failure cannot hang the suite.
#[tokio::test(flavor = "current_thread")]
async fn server_error_retains_body_capture_and_error_details() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let url = format!("http://{}/v1/chat/completions", listener.local_addr().unwrap());
            let server = tokio::task::spawn_local(async move {
                let accept = tokio::time::timeout(
                    std::time::Duration::from_secs(5),
                    listener.accept(),
                )
                .await
                .expect("accept timeout")
                .unwrap();
                let (mut stream, _) = accept;
                // Drain the request head AND the declared body before
                // answering: the client's full request must be consumed.
                let mut buffer = Vec::new();
                let head_end = loop {
                    if let Some(end) = buffer.windows(4).position(|w| w == b"\r\n\r\n") {
                        break end + 4;
                    }
                    let mut chunk = [0_u8; 4096];
                    let read = tokio::time::timeout(
                        std::time::Duration::from_secs(5),
                        stream.read(&mut chunk),
                    )
                    .await
                    .expect("head read timeout")
                    .unwrap();
                    assert!(read > 0, "client closed before the full head");
                    buffer.extend_from_slice(&chunk[..read]);
                };
                let declared = String::from_utf8_lossy(&buffer[..head_end])
                    .lines()
                    .find_map(|line| {
                        let (name, value) = line.split_once(':')?;
                        name.eq_ignore_ascii_case("content-length")
                            .then(|| value.trim().parse::<usize>().unwrap())
                    })
                    .unwrap_or(0);
                assert!(head_end + declared <= 8192, "fixture request exceeds bound");
                while buffer.len() < head_end + declared {
                    let mut chunk = [0_u8; 4096];
                    let read = tokio::time::timeout(
                        std::time::Duration::from_secs(5),
                        stream.read(&mut chunk),
                    )
                    .await
                    .expect("body read timeout")
                    .unwrap();
                    assert!(read > 0, "client closed before the declared body");
                    buffer.extend_from_slice(&chunk[..read]);
                }
                let body = "upstream exploded";
                tokio::time::timeout(
                    std::time::Duration::from_secs(5),
                    stream.write_all(
                        format!(
                            "HTTP/1.1 500 Internal Server Error\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                            body.len()
                        )
                        .as_bytes(),
                    ),
                )
                .await
                .expect("write timeout")
                .unwrap();
            });
            // A finite total timeout: hang safety only, no semantic change.
            let config = ClientConfig {
                total_timeout_ns: Some(5_000_000_000),
                ..ClientConfig::default()
            };
            let transport = HttpTransport::new(RealClock::new(), config);
            let record = transport
                .send_request(
                    &RequestConfig::new(url),
                    serde_json::json!({"messages": []}),
                    true,
                    |_| {},
                )
                .await;
            tokio::time::timeout(std::time::Duration::from_secs(5), server)
                .await
                .expect("server join timeout")
                .unwrap();
            let error = record.error.expect("a 500 records an error");
            assert_eq!(record.status, Some(500));
            assert_eq!(error.kind, ErrorKind::Http);
            assert_eq!(error.code, Some(500));
            // Oracle: the reason phrase is the exported error type, and the
            // drained body is the message (pinned source).
            assert_eq!(error.report_type(), "Internal Server Error");
            assert_eq!(error.message, "upstream exploded");
            // Capture retains the exact non-success body; the selected
            // `agentx-1.0.12` artifact contract omits it only at raw-row
            // projection (aiperf_results::records), never at capture. The retained
            // frame's timestamp stays within the transport's terminal bounds.
            let [Response::Text(captured)] = record.responses.as_slice()
            else {
                panic!("raw capture retains the exact 500 body: {:?}", record.responses)
            };
            assert_eq!(captured.text, "upstream exploded");
            assert_eq!(captured.body.as_ref(), b"upstream exploded");
            assert!(Some(captured.perf_ns) <= record.end_ns);
            // The record's fully-drained reusable-connection flag is preserved
            // (the body was read to completion under the configured bound).
            // (This `Connection: close` server cannot demonstrate actual pool
            // reuse of a socket; that is the pool-reuse suite's concern.)
            assert!(record.reusable_connection);
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn collected_sse_policy_admits_legacy_envelopes_but_not_named_errors() {
    use aiperf_core::model::exchange::measure::SseErrorPolicy;

    tokio::task::LocalSet::new()
        .run_until(async {
            for streaming in [true, false] {
                for policy in [
                    SseErrorPolicy::StructuredEnvelopes,
                    SseErrorPolicy::NamedEventsOnly,
                ] {
                    for named in [false, true] {
                        let error = if named {
                            "event: error\ndata: {\"error\":{\"message\":\"stop\"}}\n\n"
                        } else {
                            "data: {\"error\":{\"message\":\"stop\"},\"choices\":[]}\n\n"
                        };
                        let body = format!(
                            "data: before\n\n{error}data: after\n\ndata: [DONE]\n\ndata: post-done\n\n"
                        );
                        let served = body.clone();
                        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
                        let url = format!("http://{}/stream", listener.local_addr().unwrap());
                        let server = tokio::task::spawn_local(async move {
                            tokio::time::timeout(std::time::Duration::from_secs(5), async {
                                let (mut stream, _) = listener.accept().await.unwrap();
                                let mut request = Vec::new();
                                let head_end = loop {
                                    if let Some(end) = request.windows(4).position(|w| w == b"\r\n\r\n") {
                                        break end + 4;
                                    }
                                    let mut chunk = [0_u8; 1024];
                                    let read = stream.read(&mut chunk).await.unwrap();
                                    assert!(read > 0);
                                    request.extend_from_slice(&chunk[..read]);
                                    assert!(request.len() <= 8192);
                                };
                                let length = String::from_utf8_lossy(&request[..head_end])
                                    .lines()
                                    .find_map(|line| {
                                        let (name, value) = line.split_once(':')?;
                                        name.eq_ignore_ascii_case("content-length")
                                            .then(|| value.trim().parse::<usize>().unwrap())
                                    })
                                    .unwrap_or(0);
                                assert!(head_end + length <= 8192);
                                while request.len() < head_end + length {
                                    let mut chunk = [0_u8; 1024];
                                    let read = stream.read(&mut chunk).await.unwrap();
                                    assert!(read > 0);
                                    request.extend_from_slice(&chunk[..read]);
                                }
                                stream
                                    .write_all(format!(
                                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{served}",
                                        served.len()
                                    ).as_bytes())
                                    .await
                                    .unwrap();
                            })
                            .await
                            .expect("bounded SSE server");
                        });
                        let transport = HttpTransport::new(
                            RealClock::new(),
                            ClientConfig {
                                total_timeout_ns: Some(5_000_000_000),
                                sse_error_policy: policy,
                                ..ClientConfig::default()
                            },
                        );
                        let record = transport
                            .send_request(
                                &RequestConfig::new(url),
                                serde_json::json!({}),
                                streaming,
                                |_| {},
                            )
                            .await;
                        server.await.unwrap();
                        assert_eq!(record.status, Some(200));
                        assert!(record.end_ns.is_some());
                        if !streaming {
                            // SSE framing is
                            // gated on authored streaming, so a non-streaming
                            // request collects the body as one text frame and
                            // classifies no SSE error under either policy.
                            assert!(record.error.is_none(), "{:?}", record.error);
                            let [Response::Text(collected)] = record.responses.as_slice() else {
                                panic!("non-stream SSE must remain text: {:?}", record.responses);
                            };
                            assert_eq!(collected.text, body);
                            continue;
                        }
                        let admitted: Vec<_> = record
                            .responses
                            .iter()
                            .map(|response| match response {
                                Response::Sse(message) => {
                                    let [packet] = message.packets.as_slice() else {
                                        panic!("expected one raw data field: {message:?}");
                                    };
                                    assert_eq!(packet.name, SseFieldName::Data);
                                    packet.value.clone().expect("raw data value, including DONE")
                                },
                                other => panic!("expected SSE, got {other:?}"),
                            })
                            .collect();
                        if policy == SseErrorPolicy::NamedEventsOnly && !named {
                            assert!(record.error.is_none());
                            assert_eq!(admitted, [
                                "before", "{\"error\":{\"message\":\"stop\"},\"choices\":[]}",
                                "after", "[DONE]", "post-done",
                            ]);
                        } else {
                            assert_eq!(record.error.unwrap().kind, ErrorKind::Sse);
                            assert_eq!(admitted, ["before"]);
                        }
                    }
                }
            }
        })
        .await;
}

/// An NDJSON `{"error": ...}` line written after the 200 response head is a
/// mid-generation failure, not a content frame. Ollama emits exactly this
/// shape (`server/routes.go` `streamResponse`: once `c.Writer.Written()` it
/// encodes `gin.H{"error": e}` as a final NDJSON line). Classification must
/// follow the execution-selected `SseErrorPolicy`, the same policy the SSE
/// reader applies to its own `data:` envelope; otherwise the failed request is
/// recorded as a successful completion with zero output tokens.
#[tokio::test(flavor = "current_thread")]
async fn ndjson_error_line_fails_under_structured_envelopes_and_is_data_under_named_events() {
    use aiperf_core::model::exchange::measure::SseErrorPolicy;
    use aiperf_core::transport_http_wire::models::StreamFraming;

    tokio::task::LocalSet::new()
        .run_until(async {
            for policy in [
                SseErrorPolicy::StructuredEnvelopes,
                SseErrorPolicy::NamedEventsOnly,
            ] {
                let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
                let url = format!("http://{}/api/generate", listener.local_addr().unwrap());
                let server = tokio::task::spawn_local(async move {
                    tokio::time::timeout(std::time::Duration::from_secs(5), async {
                        let (mut stream, _) = listener.accept().await.unwrap();
                        let mut request = Vec::new();
                        let head_end = loop {
                            if let Some(end) = request.windows(4).position(|w| w == b"\r\n\r\n") {
                                break end + 4;
                            }
                            let mut chunk = [0_u8; 1024];
                            let read = stream.read(&mut chunk).await.unwrap();
                            assert!(read > 0);
                            request.extend_from_slice(&chunk[..read]);
                            assert!(request.len() <= 8192);
                        };
                        let length = String::from_utf8_lossy(&request[..head_end])
                            .lines()
                            .find_map(|line| {
                                let (name, value) = line.split_once(':')?;
                                name.eq_ignore_ascii_case("content-length")
                                    .then(|| value.trim().parse::<usize>().unwrap())
                            })
                            .unwrap_or(0);
                        assert!(head_end + length <= 8192);
                        while request.len() < head_end + length {
                            let mut chunk = [0_u8; 1024];
                            let read = stream.read(&mut chunk).await.unwrap();
                            assert!(read > 0);
                            request.extend_from_slice(&chunk[..read]);
                        }
                        let body = concat!(
                            "{\"model\":\"llama3.2\",\"response\":\" tok0\",\"done\":false}\n",
                            "{\"error\":\"context length exceeded\"}\n",
                        );
                        stream
                            .write_all(
                                format!(
                                    "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                                    body.len()
                                )
                                .as_bytes(),
                            )
                            .await
                            .unwrap();
                    })
                    .await
                    .expect("bounded NDJSON server");
                });
                let transport = HttpTransport::new(
                    RealClock::new(),
                    ClientConfig {
                        total_timeout_ns: Some(5_000_000_000),
                        sse_error_policy: policy,
                        ..ClientConfig::default()
                    },
                );
                let record = transport
                    .send_request(
                        &RequestConfig::new(url).stream_framing(StreamFraming::Ndjson),
                        serde_json::json!({"model": "llama3.2", "prompt": "hi", "stream": true}),
                        true,
                        |_| {},
                    )
                    .await;
                server.await.unwrap();
                assert_eq!(record.status, Some(200));
                let admitted: Vec<_> = record
                    .responses
                    .iter()
                    .map(|response| match response {
                        Response::Sse(message) => message
                            .data()
                            .map(|data| data.to_string())
                            .expect("a decoded NDJSON line"),
                        other => panic!("expected an NDJSON data frame, got {other:?}"),
                    })
                    .collect();
                if policy == SseErrorPolicy::StructuredEnvelopes {
                    let error = record.error.expect("the error line must fail the request");
                    assert_eq!(error.kind, ErrorKind::Sse);
                    assert!(
                        error.message.contains("context length exceeded"),
                        "the classified error must carry the server's message: {}",
                        error.message
                    );
                    assert_eq!(
                        admitted,
                        ["{\"model\":\"llama3.2\",\"response\":\" tok0\",\"done\":false}"],
                        "only the content line before the error is admitted"
                    );
                } else {
                    assert!(
                        record.error.is_none(),
                        "NamedEventsOnly admits the line as data: {:?}",
                        record.error
                    );
                    assert_eq!(admitted.len(), 2);
                }
            }
        })
        .await;
}
