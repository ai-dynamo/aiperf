// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Product-level proof for the SageMaker transport overlay.
//!
//! Two complementary harnesses:
//!
//!   * `aiperf-mock-server` answers the `/endpoints/{name}/invocations…`
//!     routes in chat, completions, and embeddings shapes, so full
//!     `aiperf profile` runs pin the per-record artifacts each endpoint type
//!     produces over the overlay — including the raw
//!     `AwsEventStreamMessage` rows a streaming run exports and the
//!     error-typed record a mid-stream exception frame produces.
//!   * an in-test raw TCP capture server (the `test_sigv4_signing.rs`
//!     pattern) proves the exact wire: the quoted invocations path, the
//!     `X-Amzn-SageMaker-*` header set per streaming mode, and the SigV4
//!     `Authorization` scope the derivation filled from `--aws-region`.
//!
//! Credentials are the AWS documentation's published example pair, injected
//! through the spawned process's environment only; they never cross the
//! protocol-v2 boundary and never appear in artifacts.
use crate::common;
use common::*;

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::Value;

const ENDPOINT_NAME: &str = "my-endpoint";
const MODEL: &str = "bench-model";
const REGION: &str = "us-west-2";
/// The AWS documentation's published example credentials (not real secrets).
const ACCESS_KEY: &str = "AKIDEXAMPLE";
const SECRET_KEY: &str = "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY";

const REQUEST_COUNT: u32 = 6;
const CONCURRENCY: u32 = 2;

const AWS_ENV: &[(&str, &str)] = &[
    ("AWS_ACCESS_KEY_ID", ACCESS_KEY),
    ("AWS_SECRET_ACCESS_KEY", SECRET_KEY),
];

/// The overlay run against the mock server: any endpoint type, the endpoint
/// name implying the transport, the region supplying the derivation and the
/// signing scope.
async fn run_mock(
    endpoint_type: &str,
    streaming: bool,
    url_suffix: &str,
) -> (AIPerfHarness, RunResult) {
    // The harness owns the artifact TempDir and the in-process mock: both
    // must outlive the run's artifact reads, so the caller binds them.
    let h = AIPerfHarness::new().await;
    let streaming_flag = if streaming { "--streaming" } else { "" };
    let r = h.run_env(
        &format!(
            "--model {MODEL} --url {}{url_suffix} --endpoint-type {endpoint_type} \
             --sagemaker-endpoint-name {ENDPOINT_NAME} --aws-region {REGION} \
             {streaming_flag} --isl 32 \
             --osl 16 --osl-stddev 0 \
             --request-count {REQUEST_COUNT} --concurrency {CONCURRENCY} --workers-max 1 \
             --ui none --export-level raw",
            h.mock.url,
        ),
        AWS_ENV,
    );
    (h, r)
}

fn first_response_json(record: &Value) -> Value {
    let text = record
        .get("responses")
        .and_then(Value::as_array)
        .and_then(|responses| responses.first())
        .and_then(|response| response.get("text"))
        .and_then(Value::as_str)
        .unwrap_or("");
    serde_json::from_str(text).unwrap_or(Value::Null)
}

fn record_status(record: &Value) -> Option<u64> {
    record.get("status").and_then(Value::as_u64)
}

/// AWS SageMaker Runtime `InvokeEndpoint` over the overlay: the chat endpoint
/// type keeps its payload shape and parser while the transport routes on the
/// endpoint name.
#[tokio::test]
async fn test_sagemaker_overlay_chat_non_streaming() {
    let (_h, r) = run_mock("chat", false, "").await;
    assert!(
        r.success(),
        "sagemaker chat run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        r.exit_code,
        r.stdout,
        r.stderr
    );
    let records = r.artifacts.raw_records();
    assert_eq!(
        records.len(),
        REQUEST_COUNT as usize,
        "one record per request"
    );
    for (i, record) in records.iter().enumerate() {
        assert_eq!(record_status(record), Some(200), "record {i} status");
        let body = first_response_json(record);
        let content = body["choices"][0]["message"]["content"]
            .as_str()
            .unwrap_or_else(|| panic!("record {i}: no choices[0].message.content in {body}"));
        assert!(!content.is_empty(), "record {i}: empty content");
        assert_eq!(
            body["model"].as_str(),
            Some(ENDPOINT_NAME),
            "record {i}: the mock answers as the endpoint name"
        );
        assert_eq!(
            record["payload"]["model"].as_str(),
            Some(MODEL),
            "record {i}: the request body keeps the --model name"
        );
        assert!(
            body["usage"]["prompt_tokens"].as_u64().unwrap_or(0) > 0,
            "record {i}: missing ISL"
        );
    }
}

/// `InvokeEndpointWithResponseStream`: the mock frames real AWS eventstream
/// binary frames; the reader turns each PayloadPart line into an
/// `AwsEventStreamMessage` row (`perf_ns`/`line`/`raw_line`), and the chat
/// parser consumes the decoded lines.
#[tokio::test]
async fn test_sagemaker_overlay_chat_streaming() {
    let (_h, r) = run_mock("chat", true, "").await;
    assert!(
        r.success(),
        "sagemaker streaming chat run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        r.exit_code,
        r.stdout,
        r.stderr
    );
    let records = r.artifacts.raw_records();
    assert_eq!(
        records.len(),
        REQUEST_COUNT as usize,
        "one record per request"
    );
    for (i, record) in records.iter().enumerate() {
        assert_eq!(record_status(record), Some(200), "record {i} status");
        let responses = record
            .get("responses")
            .and_then(Value::as_array)
            .unwrap_or_else(|| panic!("record {i}: no responses array"));
        assert!(
            responses.len() > 1,
            "record {i}: expected multiple eventstream lines, got {}",
            responses.len()
        );
        let mut saw_line_shape = false;
        let full_text: String = responses
            .iter()
            .map(|response| {
                // The raw AWS eventstream row: one line per PayloadPart
                // frame, bare JSON (no `data:` prefix, no [DONE] sentinel).
                let line = response
                    .get("line")
                    .and_then(Value::as_str)
                    .unwrap_or_else(|| panic!("record {i}: response without a line: {response}"));
                saw_line_shape = true;
                assert!(
                    response.get("perf_ns").and_then(Value::as_i64).is_some(),
                    "record {i}: eventstream row missing perf_ns"
                );
                assert!(
                    response
                        .get("raw_line")
                        .and_then(Value::as_str)
                        .is_some_and(|raw| !raw.is_empty()),
                    "record {i}: eventstream row missing raw_line"
                );
                serde_json::from_str::<Value>(line)
                    .unwrap_or_else(|_| panic!("record {i}: line is not JSON: {line:?}"))["choices"]
                    [0]["delta"]["content"]
                    .as_str()
                    .map(str::to_owned)
                    .unwrap_or_default()
            })
            .collect();
        assert!(saw_line_shape, "record {i}: no eventstream rows");
        assert!(!full_text.is_empty(), "record {i}: empty streamed text");

        let first_token_ns = record["metadata"]["first_token_monotonic_ns"]
            .as_i64()
            .unwrap_or(0);
        let request_start_ns = record["metadata"]["request_start_monotonic_ns"]
            .as_i64()
            .unwrap_or(0);
        assert!(
            first_token_ns > request_start_ns,
            "record {i}: missing TTFT (first_token_ns should follow request_start_ns)"
        );
    }
}

/// The completions endpoint type over the overlay, non-streaming and
/// streaming: the mock answers `prompt` bodies completions-shaped.
#[tokio::test]
async fn test_sagemaker_overlay_completions() {
    for streaming in [false, true] {
        let (_h, r) = run_mock("completions", streaming, "").await;
        assert!(
            r.success(),
            "sagemaker completions run (streaming={streaming}) failed (exit {}):\nstderr:\n{}",
            r.exit_code,
            r.stderr
        );
        let records = r.artifacts.raw_records();
        assert_eq!(
            records.len(),
            REQUEST_COUNT as usize,
            "one record per request (streaming={streaming})"
        );
        for (i, record) in records.iter().enumerate() {
            assert_eq!(
                record_status(record),
                Some(200),
                "record {i} status (streaming={streaming})"
            );
            if streaming {
                let responses = record["responses"].as_array().unwrap();
                let text: String = responses
                    .iter()
                    .filter_map(|response| response.get("line").and_then(Value::as_str))
                    .filter_map(|line| serde_json::from_str::<Value>(line).ok())
                    .filter_map(|chunk| chunk["choices"][0]["text"].as_str().map(str::to_owned))
                    .collect();
                assert!(
                    !text.is_empty(),
                    "record {i}: empty completions streamed text"
                );
            } else {
                let body = first_response_json(record);
                let text = body["choices"][0]["text"]
                    .as_str()
                    .unwrap_or_else(|| panic!("record {i}: no choices[0].text in {body}"));
                assert!(!text.is_empty(), "record {i}: empty completions text");
            }
        }
    }
}

/// The embeddings endpoint type over the overlay: non-streaming only (the
/// endpoint does not stream), answered with an embeddings-shaped body.
#[tokio::test]
async fn test_sagemaker_overlay_embeddings() {
    let (_h, r) = run_mock("embeddings", false, "").await;
    assert!(
        r.success(),
        "sagemaker embeddings run failed (exit {}):\nstderr:\n{}",
        r.exit_code,
        r.stderr
    );
    let records = r.artifacts.raw_records();
    assert_eq!(
        records.len(),
        REQUEST_COUNT as usize,
        "one record per request"
    );
    for (i, record) in records.iter().enumerate() {
        assert_eq!(record_status(record), Some(200), "record {i} status");
        let body = first_response_json(record);
        let vector = body["data"][0]["embedding"]
            .as_array()
            .unwrap_or_else(|| panic!("record {i}: no data[0].embedding in {body}"));
        assert!(!vector.is_empty(), "record {i}: empty embedding vector");
    }
}

/// A mid-stream `exception` frame (the mock's beyond-oracle fault mode)
/// surfaces as an error-typed record carrying AWS's label. Every request
/// fails, so the run exits nonzero on the all-requests-failed guard — the
/// raw records are still exported, and the failure is attributable, never
/// silently dropped.
#[tokio::test]
async fn test_sagemaker_overlay_exception_frame_produces_error_records() {
    let (_h, r) = run_mock("chat", true, "/?mock-fault=exception").await;
    assert_eq!(
        r.exit_code, 1,
        "a fully failed run exits 1:\nstdout:\n{}\nstderr:\n{}",
        r.stdout, r.stderr
    );
    let records = r.artifacts.raw_records();
    assert_eq!(
        records.len(),
        REQUEST_COUNT as usize,
        "one record per request"
    );
    for (i, record) in records.iter().enumerate() {
        let error = record
            .get("error")
            .unwrap_or_else(|| panic!("record {i}: no error object in {record}"));
        assert_eq!(
            error.get("type").and_then(Value::as_str),
            Some("ModelStreamError"),
            "record {i}: the error type is AWS's exception label"
        );
        let message = error.get("message").and_then(Value::as_str).unwrap_or("");
        assert!(
            message.contains("AWS eventstream exception (ModelStreamError): model stream failed"),
            "record {i}: the exception text, got {message:?}"
        );
        assert!(
            message.contains("partial line buffered at failure"),
            "record {i}: the partial line is reported, got {message:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// Wire-level proof: exact bytes through a raw capture server.
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct CapturedRequest {
    path: String,
    head: String,
}

impl CapturedRequest {
    fn header(&self, name: &str) -> Option<String> {
        self.head.lines().skip(1).find_map(|line| {
            let (key, value) = line.split_once(':')?;
            key.trim()
                .eq_ignore_ascii_case(name)
                .then(|| value.trim().to_string())
        })
    }
}

/// A loopback HTTP/1.1 server that records request heads and answers the two
/// SageMaker invocation paths: chat JSON for `invocations`, genuine AWS
/// eventstream frames for `invocations-response-stream`.
struct CaptureServer {
    url: String,
    requests: Arc<Mutex<Vec<CapturedRequest>>>,
    shutdown: Arc<AtomicBool>,
    accept_thread: Option<std::thread::JoinHandle<()>>,
}

impl CaptureServer {
    fn start() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind capture server");
        let port = listener
            .local_addr()
            .expect("capture server address")
            .port();
        listener
            .set_nonblocking(true)
            .expect("capture listener nonblocking");
        let requests = Arc::new(Mutex::new(Vec::new()));
        let shutdown = Arc::new(AtomicBool::new(false));
        let accept_thread = {
            let requests = requests.clone();
            let shutdown = shutdown.clone();
            std::thread::spawn(move || {
                while !shutdown.load(Ordering::Relaxed) {
                    match listener.accept() {
                        Ok((stream, _)) => {
                            let requests = requests.clone();
                            std::thread::spawn(move || handle_connection(stream, &requests));
                        }
                        Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                            std::thread::sleep(Duration::from_millis(25));
                        }
                        Err(_) => break,
                    }
                }
            })
        };
        Self {
            url: format!("http://127.0.0.1:{port}"),
            requests,
            shutdown,
            accept_thread: Some(accept_thread),
        }
    }

    fn requests(&self) -> Vec<CapturedRequest> {
        self.requests.lock().expect("capture store").clone()
    }
}

impl Drop for CaptureServer {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
        if let Some(thread) = self.accept_thread.take() {
            let _ = thread.join();
        }
    }
}

fn find_subsequence(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

fn header_content_length(head: &str) -> usize {
    head.lines()
        .skip(1)
        .find_map(|line| {
            let (key, value) = line.split_once(':')?;
            if key.trim().eq_ignore_ascii_case("content-length") {
                value.trim().parse().ok()
            } else {
                None
            }
        })
        .unwrap_or(0)
}

fn handle_connection(mut stream: TcpStream, requests: &Arc<Mutex<Vec<CapturedRequest>>>) {
    stream.set_read_timeout(Some(Duration::from_secs(30))).ok();
    let mut buf = Vec::new();
    let mut tmp = [0u8; 8192];
    let head_end = loop {
        match stream.read(&mut tmp) {
            Ok(0) => return,
            Ok(n) => {
                buf.extend_from_slice(&tmp[..n]);
                if let Some(pos) = find_subsequence(&buf, b"\r\n\r\n") {
                    break pos + 4;
                }
                if buf.len() > 256 * 1024 {
                    return;
                }
            }
            Err(_) => return,
        }
    };
    let head = String::from_utf8_lossy(&buf[..head_end]).to_string();
    let content_length = header_content_length(&head);
    while buf.len() < head_end + content_length {
        match stream.read(&mut tmp) {
            Ok(0) => break,
            Ok(n) => buf.extend_from_slice(&tmp[..n]),
            Err(_) => return,
        }
    }
    let path = head
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .unwrap_or("")
        .to_string();
    requests
        .lock()
        .expect("capture store")
        .push(CapturedRequest {
            path: path.clone(),
            head,
        });

    let response = if path.ends_with("/invocations-response-stream") {
        // Genuine AWS eventstream framing: two PayloadPart frames carrying
        // newline-terminated bare JSON chat chunks, then EOF (no terminal
        // sentinel). Content-length rather than chunked keeps the raw
        // capture server trivially frame-correct.
        let chunks = [
            br#"{"choices":[{"delta":{"content":"wire"}}]}"#.as_slice(),
            br#"{"choices":[{"delta":{},"finish_reason":"stop"}]}"#.as_slice(),
        ];
        let mut body = Vec::new();
        for chunk in chunks {
            let mut line = chunk.to_vec();
            line.push(b'\n');
            let frame = aiperf_core::model::exchange::measure::EventStreamMessage::payload_part(
                bytes::Bytes::from(line),
            )
            .encode()
            .expect("encode the frame");
            body.extend_from_slice(&frame);
        }
        format!(
            "HTTP/1.1 200 OK\r\ncontent-type: application/vnd.amazon.eventstream\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
            body.len()
        )
        .into_bytes()
        .into_iter()
        .chain(body)
        .collect::<Vec<u8>>()
    } else {
        let body = format!(
            "{{\"id\":\"chatcmpl-sagemaker-e2e\",\"object\":\"chat.completion\",\"created\":1700000000,\
             \"model\":\"{ENDPOINT_NAME}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\
             \"content\":\"wire reply\"}},\"finish_reason\":\"stop\"}}],\
             \"usage\":{{\"prompt_tokens\":8,\"completion_tokens\":3,\"total_tokens\":11}}}}"
        );
        format!(
            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
            body.len(),
            body
        )
        .into_bytes()
    };
    let _ = stream.write_all(&response);
    let _ = stream.flush();
}

/// The wire contract, pinned on raw captured bytes: the quoted invocations
/// path per streaming mode, the `X-Amzn-SageMaker-*` header set, and the
/// SigV4 scope the derivation filled.
#[tokio::test]
async fn test_sagemaker_overlay_wire_headers_url_and_signing() {
    for streaming in [false, true] {
        let server = CaptureServer::start();
        let h = AIPerfHarness::new().await; // mock unused; assertions need raw wire bytes
        let streaming_flag = if streaming { "--streaming" } else { "" };
        let r = h.run_env(
            &format!(
                "--model {MODEL} --url {} --endpoint-type chat \
                 --sagemaker-endpoint-name {ENDPOINT_NAME} --aws-region {REGION} \
                 --sagemaker-target-model model-a.tar.gz \
                 --sagemaker-target-variant variant-b \
                 --sagemaker-inference-component-name my-component \
                 {streaming_flag} --isl 32 --osl 16 --osl-stddev 0 \
                 --request-count 2 --concurrency 1 --workers-max 1 --ui none",
                server.url
            ),
            AWS_ENV,
        );
        assert!(
            r.success(),
            "sagemaker capture run (streaming={streaming}) failed (exit {}):\nstderr:\n{}",
            r.exit_code,
            r.stderr
        );

        // Endpoint traffic only: the run also scrapes GET /metrics and
        // /prometheus/metrics on the same base URL — unsigned telemetry
        // side channels, not inference trials.
        let requests: Vec<CapturedRequest> = server
            .requests()
            .into_iter()
            .filter(|request| request.head.starts_with("POST "))
            .collect();
        assert!(
            !requests.is_empty(),
            "the capture server saw no endpoint requests (streaming={streaming})"
        );
        let operation = if streaming {
            "invocations-response-stream"
        } else {
            "invocations"
        };
        for request in &requests {
            assert_eq!(
                request.path,
                format!("/endpoints/{ENDPOINT_NAME}/{operation}"),
                "the endpoint name routes the request, not the endpoint type's path"
            );
            assert_eq!(
                request.header("content-type").as_deref(),
                Some("application/json"),
                "the overlay overrides content-type:\n{}",
                request.head
            );
            assert_eq!(
                request.header("accept").as_deref(),
                Some(if streaming { "*/*" } else { "application/json" }),
                "the Accept header follows the operation (streaming={streaming}):\n{}",
                request.head
            );
            assert_eq!(
                request.header("x-amzn-sagemaker-inference-component"),
                Some("my-component".to_owned()),
                "inference component header:\n{}",
                request.head
            );
            assert_eq!(
                request.header("x-amzn-sagemaker-target-variant"),
                Some("variant-b".to_owned()),
                "target variant header:\n{}",
                request.head
            );
            assert!(
                request
                    .header("x-amzn-sagemaker-inference-id")
                    .is_some_and(|value| !value.is_empty()),
                "the request id rides as the inference id:\n{}",
                request.head
            );
            // The streaming operation does not accept TargetModel.
            assert_eq!(
                request.header("x-amzn-sagemaker-target-model").is_some(),
                !streaming,
                "target-model presence must follow the operation (streaming={streaming}):\n{}",
                request.head
            );
            if streaming {
                assert_eq!(
                    request.header("x-amzn-sagemaker-accept").as_deref(),
                    Some("application/json"),
                    "the streaming accept override:\n{}",
                    request.head
                );
            }
            // The derivation filled sigv4: the signed scope is the authored
            // region and the transport-derived service.
            let authorization = request
                .header("authorization")
                .unwrap_or_else(|| panic!("the request went out unsigned:\n{}", request.head));
            let date = request.header("x-amz-date").expect("x-amz-date present");
            let credential = format!(
                "AWS4-HMAC-SHA256 Credential={ACCESS_KEY}/{}/{REGION}/sagemaker/aws4_request",
                &date[..8]
            );
            assert!(
                authorization.starts_with(&credential),
                "Authorization must open with {credential:?}, got {authorization:?}"
            );
        }
    }

    // A user-authored Accept is a fill boundary, not an override target:
    // streaming sends no transport Accept of its own (the oracle's aiohttp
    // would fill `*/*` only when the name is absent), while the
    // non-streaming operation's transport header overrides it (the oracle's
    // transport-headers update lands last).
    for streaming in [false, true] {
        let server = CaptureServer::start();
        let h = AIPerfHarness::new().await;
        let streaming_flag = if streaming { "--streaming" } else { "" };
        let r = h.run_env(
            &format!(
                "--model {MODEL} --url {} --endpoint-type chat \
                 --sagemaker-endpoint-name {ENDPOINT_NAME} --aws-region {REGION} \
                 --header \"Accept: application/vnd.custom+json\" \
                 {streaming_flag} --isl 32 --osl 16 --osl-stddev 0 \
                 --request-count 1 --concurrency 1 --workers-max 1 --ui none",
                server.url
            ),
            AWS_ENV,
        );
        assert!(
            r.success(),
            "sagemaker authored-Accept run (streaming={streaming}) failed (exit {}):\nstderr:\n{}",
            r.exit_code,
            r.stderr
        );
        let requests: Vec<CapturedRequest> = server
            .requests()
            .into_iter()
            .filter(|request| request.head.starts_with("POST "))
            .collect();
        assert!(
            !requests.is_empty(),
            "the capture server saw no endpoint requests (streaming={streaming})"
        );
        for request in &requests {
            assert_eq!(
                request.header("accept").as_deref(),
                Some(if streaming {
                    "application/vnd.custom+json"
                } else {
                    "application/json"
                }),
                "an authored Accept survives streaming but not the non-streaming override (streaming={streaming}):\n{}",
                request.head
            );
            if streaming {
                assert_eq!(
                    request.header("x-amzn-sagemaker-accept").as_deref(),
                    Some("application/json"),
                    "the streaming accept override rides alongside:\n{}",
                    request.head
                );
            }
        }
    }
}
