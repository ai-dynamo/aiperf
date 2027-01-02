// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `Content-Encoding: gzip` response decoding at the wire: a
//! gzipped JSON chat completion and a gzipped SSE stream must parse and
//! succeed exactly as they do on the oracle (aiohttp auto-decompresses;
//! both clients omit Accept-Encoding, so gzip is permitted by RFC 9110
//! §12.5.3).

use crate::common;
use common::*;

use std::io::{Read as _, Write as _};
use std::net::TcpListener as StdTcpListener;

fn gzip(body: &str) -> Vec<u8> {
    let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
    encoder.write_all(body.as_bytes()).expect("gzip encode");
    encoder.finish().expect("gzip finish")
}

/// Serve every connection one fixed gzip-compressed response: JSON chat
/// completion or SSE stream per `streaming`. Runs on plain std threads so the
/// fixture has no async runtime to tear down inside the async test.
fn start_gzip_server(streaming: bool) -> String {
    start_gzip_server_with_encoding(streaming, "gzip")
}

/// Like [`start_gzip_server`], emitting the `Content-Encoding` value
/// byte-exactly as given (case and whitespace included).
fn start_gzip_server_with_encoding(streaming: bool, encoding: &str) -> String {
    let listener = StdTcpListener::bind("127.0.0.1:0").expect("bind gzip fixture");
    let port = listener.local_addr().expect("fixture addr").port();
    let (content_type, body) = if streaming {
        let frames = concat!(
            "data: {\"id\":\"gz\",\"object\":\"chat.completion.chunk\",\"model\":\"mock-model\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"ok\"}}]}\n\n",
            "data: {\"id\":\"gz\",\"object\":\"chat.completion.chunk\",\"model\":\"mock-model\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\",\"usage\":{\"prompt_tokens\":8,\"completion_tokens\":1,\"total_tokens\":9}}]}\n\n",
            "data: [DONE]\n\n"
        );
        ("text/event-stream", gzip(frames))
    } else {
        let json = r#"{"id":"gz","object":"chat.completion","model":"mock-model","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":8,"completion_tokens":1,"total_tokens":9}}"#;
        ("application/json", gzip(json))
    };
    let encoding = encoding.to_string();
    std::thread::spawn(move || {
        for connection in listener.incoming() {
            let Ok(mut stream) = connection else {
                return;
            };
            let body = body.clone();
            let encoding = encoding.clone();
            std::thread::spawn(move || {
                let mut scratch = [0u8; 4096];
                let mut bytes = Vec::new();
                while !bytes.windows(4).any(|window| window == b"\r\n\r\n") {
                    let Ok(size) = stream.read(&mut scratch) else {
                        return;
                    };
                    if size == 0 {
                        return;
                    }
                    bytes.extend_from_slice(&scratch[..size]);
                }
                let _ = stream.write_all(
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nContent-Encoding: {encoding}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    )
                    .as_bytes(),
                );
                let _ = stream.write_all(&body);
                let _ = stream.flush();
            });
        }
    });
    for _ in 0..50 {
        if std::net::TcpStream::connect(("127.0.0.1", port)).is_ok() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    format!("http://127.0.0.1:{port}")
}

fn profile_args(url: &str, streaming_flag: &str) -> String {
    format!(
        "--model mock-model --tokenizer builtin --url {url} --endpoint-type chat \
         --request-count 2 --concurrency 1 --workers-max 1 --isl 8 --osl 1 \
         --wait-for-model-timeout 0 --no-server-metrics --no-gpu-telemetry \
         --export-level raw --ui none {streaming_flag}"
    )
}

/// The decoded response text across both record shapes: a JSON completion
/// carries `text`; an SSE stream carries framed `packets` values.
fn response_text(record: &serde_json::Value) -> String {
    record["responses"]
        .as_array()
        .map(|responses| {
            responses
                .iter()
                .map(|response| {
                    response["text"]
                        .as_str()
                        .map(str::to_string)
                        .unwrap_or_else(|| {
                            response["packets"]
                                .as_array()
                                .map(|packets| {
                                    packets
                                        .iter()
                                        .filter_map(|packet| packet["value"].as_str())
                                        .collect::<Vec<_>>()
                                        .join("\n")
                                })
                                .unwrap_or_default()
                        })
                })
                .collect::<Vec<_>>()
                .join("\n")
        })
        .unwrap_or_default()
}

fn assert_two_ok_records(result: &RunResult) {
    let records = result.artifacts.raw_records();
    assert_eq!(records.len(), 2, "two requests: {records:?}");
    for record in &records {
        assert!(
            record.get("error").is_none_or(|e| e.is_null()),
            "request succeeded: {record}"
        );
        assert!(
            response_text(record).contains("ok"),
            "decoded content reaches the record: {record}"
        );
    }
}

#[tokio::test]
async fn gzip_json_chat_completion_decodes_and_succeeds() {
    let h = AIPerfHarness::new().await;
    let url = start_gzip_server(false);
    let result = h.run(&profile_args(&url, "--streaming false"));
    assert!(result.success(), "gzip JSON run failed: {}", result.stderr);
    assert_two_ok_records(&result);
}

#[tokio::test]
async fn gzip_sse_chat_stream_decodes_and_succeeds() {
    let h = AIPerfHarness::new().await;
    let url = start_gzip_server(true);
    let result = h.run(&profile_args(&url, "--streaming"));
    assert!(result.success(), "gzip SSE run failed: {}", result.stderr);
    assert_two_ok_records(&result);
}

/// Content-Encoding spelling matrix (live matrix on both
/// stacks). Native behavior is RFC-correct and deliberately diverges from
/// the oracle where the oracle's aiohttp pipeline has bugs:
///
/// - `GZIP`/`Gzip`: content codings are case-insensitive tokens (RFC 9110
///   §12.5.3); native decodes. The ORACLE ERRORS with ClientPayloadError —
///   an aiohttp bug: its parser gate compares the
///   LOWERCASED value, then hands the ORIGINAL case to the case-sensitive
///   mode check. Deliberate divergence.
/// - ` gzip`/`gzip `: hyper's parser strips the RFC 9110 optional whitespace
///   before this client's gate, so native decodes. The oracle decodes the
///   leading-space shape and passes the trailing-space shape through
///   compressed (its llhttp does not strip the trailing space); the
///   trailing-space divergence is labeled, again RFC-correct on the native
///   side.
/// - `gzip, identity`: BOTH stacks pass the body through still compressed
///   (the oracle's parser gate and this client's
///   whole-value rule agree), so the run's JSON parse fails on compressed
///   bytes — the honest wire-level witness that no decoding happened.
#[tokio::test]
async fn content_encoding_spelling_matrix_matches_the_labeled_policy() {
    let h = AIPerfHarness::new().await;
    for spelling in ["GZIP", "Gzip", " gzip", "gzip "] {
        let url = start_gzip_server_with_encoding(false, spelling);
        let result = h.run(&profile_args(&url, "--streaming false"));
        assert!(
            result.success(),
            "spelling {spelling:?} decodes under the RFC-correct native rule: {}",
            result.stderr
        );
        assert_two_ok_records(&result);
    }

    let url = start_gzip_server_with_encoding(false, "gzip, identity");
    let result = h.run(&profile_args(&url, "--streaming false"));
    assert!(
        !result.success(),
        "a compound coding is delivered still-compressed (both stacks), so the run cannot parse it"
    );
}
