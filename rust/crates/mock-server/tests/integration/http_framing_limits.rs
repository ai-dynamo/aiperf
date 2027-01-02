// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Wire-level framing limits.
//!
//! The hand-rolled `--blocking`/`--uring` engines de-frame a request purely by
//! its `Content-Length`, so a hostile or malformed length must be refused at
//! parse time rather than wrapped into a slice of the connection buffer, and a
//! length larger than the engine buffers must be answered rather than
//! accumulated. The image endpoints likewise size a response vector from a
//! client-supplied `n`, which is bounded here.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::time::Duration;

use blake2::{Blake2s256, Digest};

use crate::announced::AnnouncedServer;

/// Whole-request ceiling of the alternative buffered engines.
const MAX_BUFFERED_REQUEST_BYTES: usize = 256 * 1024 * 1024;

/// `Content-Length` larger than the engine's buffered request ceiling.
const OVERSIZED_CONTENT_LENGTH: usize = MAX_BUFFERED_REQUEST_BYTES + 1;

/// A small complete head declaring a body exactly at the individual body
/// ceiling, then withholding that body. The head plus declared body is over the
/// whole-request ceiling, so a correct engine refuses without waiting for body
/// bytes or repeatedly rescanning a large incomplete head.
fn head_declaring_body_at_request_ceiling() -> String {
    format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: {MAX_BUFFERED_REQUEST_BYTES}\r\nConnection: close\r\n\r\n"
    )
}

/// `Content-Length` that overflows `usize` on a 64-bit target.
const OVERFLOWING_CONTENT_LENGTH: &str = "18446744073709551616";

const CHAT_BODY: &str =
    r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"max_tokens":2}"#;

/// Spawn the mock server binary on a port it binds and announces itself.
fn spawn_server(extra_args: &[&str]) -> (AnnouncedServer, SocketAddr) {
    let server = AnnouncedServer::spawn(extra_args);
    let addr = server.addr();
    (server, addr)
}

/// Write one raw request and read the response to EOF (the tests use
/// `Connection: close`, or the engine closes after refusing the request).
fn roundtrip(stream: &mut TcpStream, request: &[u8]) -> String {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    stream.write_all(request).expect("write raw request");
    let mut raw = Vec::new();
    let mut chunk = [0u8; 8192];
    loop {
        match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => raw.extend_from_slice(&chunk[..n]),
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => panic!("server did not close the connection cleanly: {e}"),
        }
    }
    String::from_utf8_lossy(&raw).into_owned()
}

fn send(addr: SocketAddr, request: &str) -> String {
    send_bytes(addr, request.as_bytes())
}

fn send_bytes(addr: SocketAddr, request: &[u8]) -> String {
    let mut stream = TcpStream::connect(addr).expect("connect");
    roundtrip(&mut stream, request)
}

fn status_of(raw: &str) -> Option<u16> {
    raw.lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|code| code.parse().ok())
}

fn chat_request(body: &str) -> String {
    format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
}

fn image_request(body: &str) -> String {
    format!(
        "POST /v1/images/generations HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
}

fn image_edit_request(n: &str) -> String {
    let boundary = "aiperf-image-count-boundary";
    let body = format!(
        "--{boundary}\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\nx\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"n\"\r\n\r\n{n}\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"x.jpg\"\r\nContent-Type: image/jpeg\r\n\r\nx\r\n--{boundary}--\r\n"
    );
    format!(
        "POST /v1/images/edits HTTP/1.1\r\nHost: localhost\r\nContent-Type: multipart/form-data; boundary={boundary}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
}

/// One image edit whose prompt is raw bytes, including non-UTF-8 input.
fn image_edit_request_with_prompt(prompt: &[u8], charset: &str) -> Vec<u8> {
    let boundary = "aiperf-text-charset-boundary";
    let prefix = format!(
        "--{boundary}\r\nContent-Disposition: form-data; name=\"prompt\"\r\nContent-Type: text/plain; charset={charset}\r\n\r\n"
    );
    let suffix = format!(
        "\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"x.jpg\"\r\nContent-Type: image/jpeg\r\n\r\nx\r\n--{boundary}--\r\n"
    );
    let body_len = prefix.len() + prompt.len() + suffix.len();
    let head = format!(
        "POST /v1/images/edits HTTP/1.1\r\nHost: localhost\r\nContent-Type: multipart/form-data; boundary={boundary}\r\nContent-Length: {body_len}\r\nConnection: close\r\n\r\n"
    );
    let mut request = Vec::with_capacity(head.len() + body_len);
    request.extend_from_slice(head.as_bytes());
    request.extend_from_slice(prefix.as_bytes());
    request.extend_from_slice(prompt);
    request.extend_from_slice(suffix.as_bytes());
    request
}

/// The blocking engine still serves ordinary requests after refusing a hostile
/// one, so a refusal must not have damaged the accept/serve path.
fn assert_still_serving(addr: SocketAddr) {
    let raw = send(addr, &chat_request(CHAT_BODY));
    assert_eq!(status_of(&raw), Some(200), "engine stopped serving: {raw}");
}

fn assert_complete_head_counts_toward_request_ceiling(extra_args: &[&str]) {
    let (_server, addr) = spawn_server(extra_args);
    let raw = send(addr, &head_declaring_body_at_request_ceiling());
    assert_eq!(status_of(&raw), Some(413), "{}", head_of(&raw));
    assert!(
        raw.contains("maximum buffered request size"),
        "the whole-request refusal must name its bound: {}",
        head_of(&raw)
    );
    assert_still_serving(addr);
}

#[test]
fn blocking_engine_answers_400_for_an_overflowing_content_length() {
    let (_server, addr) = spawn_server(&["--blocking", "--workers", "1"]);
    let request = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {OVERFLOWING_CONTENT_LENGTH}\r\nConnection: close\r\n\r\n"
    );
    let raw = send(addr, &request);
    assert_eq!(status_of(&raw), Some(400), "{raw}");
    assert!(
        raw.contains("Content-Length"),
        "the refusal must name the offending header: {raw}"
    );
    assert_still_serving(addr);
}

#[test]
fn blocking_engine_answers_413_for_a_body_past_the_buffer_ceiling() {
    let (_server, addr) = spawn_server(&["--blocking", "--workers", "1"]);
    for declared in [OVERSIZED_CONTENT_LENGTH, usize::MAX] {
        let request = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {declared}\r\nConnection: close\r\n\r\n"
        );
        let raw = send(addr, &request);
        assert_eq!(
            status_of(&raw),
            Some(413),
            "Content-Length {declared}: {raw}"
        );
        assert!(
            raw.contains("Connection: close"),
            "the refused request was never buffered, so the connection must close: {raw}"
        );
        assert!(
            raw.contains(&declared.to_string()),
            "the 413 must name the declared length {declared}: {raw}"
        );
        assert_still_serving(addr);
    }
}

#[test]
fn blocking_engine_counts_a_complete_head_toward_the_request_ceiling() {
    assert_complete_head_counts_toward_request_ceiling(&["--blocking", "--workers", "1"]);
}

#[test]
fn blocking_engine_answers_400_for_duplicate_content_lengths() {
    let (_server, addr) = spawn_server(&["--blocking", "--workers", "1"]);
    for (first, second) in [(5, 6), (5, 5)] {
        let request = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {first}\r\nContent-Length: {second}\r\nConnection: close\r\n\r\n{{}}"
        );
        let raw = send(addr, &request);
        assert_eq!(
            status_of(&raw),
            Some(400),
            "duplicate Content-Length {first}/{second}: {raw}"
        );
        assert!(
            raw.contains("Content-Length"),
            "the refusal must name the offending header: {raw}"
        );
        assert_still_serving(addr);
    }
}

#[test]
fn blocking_engine_answers_400_for_a_chunked_body() {
    let (_server, addr) = spawn_server(&["--blocking", "--workers", "1"]);
    let request = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n2\r\n{}\r\n0\r\n\r\n";
    let raw = send(addr, request);
    assert_eq!(status_of(&raw), Some(400), "{raw}");
    assert!(
        raw.contains("Transfer-Encoding"),
        "the refusal must name the offending header: {raw}"
    );
    assert_still_serving(addr);
}

#[test]
fn blocking_engine_serves_a_valid_request() {
    let (_server, addr) = spawn_server(&["--blocking", "--workers", "1"]);
    let raw = send(addr, &chat_request(CHAT_BODY));
    assert_eq!(status_of(&raw), Some(200), "{raw}");
    assert!(raw.contains("\"chat.completion\""), "{raw}");
}

#[test]
fn image_generation_rejects_an_unbounded_n() {
    let (_server, addr) = spawn_server(&[]);
    for n in [
        "1025",
        "4294967295",
        "4294967296",
        "18446744073709551616",
        "-1",
        "3.0",
        "3.5",
    ] {
        for stream in [false, true] {
            let body = format!(r#"{{"prompt":"x","n":{n},"stream":{stream}}}"#);
            let raw = send(addr, &image_request(&body));
            assert_eq!(status_of(&raw), Some(400), "n={n} stream={stream}: {raw}");
            assert!(raw.contains("n` must be between"), "{raw}");
        }
    }
    // The process survived the request instead of aborting on a huge
    // allocation, and the endpoint still serves a bounded request.
    let raw = send(addr, &image_request(r#"{"prompt":"x","n":2}"#));
    assert_eq!(status_of(&raw), Some(200), "{raw}");
    assert_eq!(raw.matches("b64_json").count(), 2, "{raw}");
}

#[test]
fn image_generation_still_serves_a_request_within_the_limit() {
    let (_server, addr) = spawn_server(&[]);
    let raw = send(addr, &image_request(r#"{"prompt":"a cat","n":1}"#));
    assert_eq!(status_of(&raw), Some(200), "{raw}");
    assert!(raw.contains("b64_json"), "{raw}");
}

#[test]
fn multipart_image_edit_rejects_an_unbounded_n() {
    let (_server, addr) = spawn_server(&[]);
    for n in ["4294967295", "4294967296"] {
        let raw = send(addr, &image_edit_request(n));
        assert_eq!(status_of(&raw), Some(400), "n={n}: {raw}");
        assert!(raw.contains("n` must be between"), "n={n}: {raw}");
    }
    // A non-numeric count is a syntax error, not a range error.
    let raw = send(addr, &image_edit_request("not-a-count"));
    assert_eq!(status_of(&raw), Some(400), "{raw}");
    assert!(raw.contains("n` must be an integer"), "{raw}");

    let raw = send(addr, &image_edit_request("2"));
    assert_eq!(status_of(&raw), Some(200), "{raw}");
    assert_eq!(raw.matches("b64_json").count(), 2, "{raw}");
}

/// A prompt body of several MiB: large enough to prove the engine buffers and
/// serves a legitimate request, not merely a 60-byte one. It is far below
/// `MAX_REQUEST_BYTES` (256 MiB) and `MAX_MULTIPART_TEXT_BYTES` (64 MiB), so
/// both must serve it.
const LARGE_BODY_BYTES: usize = 2 * 1024 * 1024;

fn large_chat_body() -> String {
    let filler = "x".repeat(LARGE_BODY_BYTES);
    format!(r#"{{"model":"m","messages":[{{"role":"user","content":"{filler}"}}],"max_tokens":2}}"#)
}

/// A multipart image edit whose `image` part carries several MiB.
///
/// Built by length arithmetic and a single `String`, so a 64 MiB part does not
/// pass through several intermediate copies.
fn image_edit_request_with_large_image(image_bytes: usize) -> String {
    let boundary = "aiperf-large-upload-boundary";
    let prefix = format!(
        "--{boundary}\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\nx\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"x.jpg\"\r\nContent-Type: image/jpeg\r\n\r\n"
    );
    let suffix = format!("\r\n--{boundary}--\r\n");
    let body_len = prefix.len() + image_bytes + suffix.len();
    let head = format!(
        "POST /v1/images/edits HTTP/1.1\r\nHost: localhost\r\nContent-Type: multipart/form-data; boundary={boundary}\r\nContent-Length: {body_len}\r\nConnection: close\r\n\r\n"
    );
    let mut request = String::with_capacity(head.len() + body_len);
    request.push_str(&head);
    request.push_str(&prefix);
    request.extend(std::iter::repeat_n('x', image_bytes));
    request.push_str(&suffix);
    request
}

/// The `--blocking` engine buffers a whole request before routing it, so a
/// multi-MiB prompt must still be served. With `MAX_REQUEST_BYTES` set to 1024
/// this test fails with 413 — that is the proof the bound is not so tight that
/// it refuses healthy runs.
#[test]
fn blocking_engine_serves_a_multi_mib_prompt() {
    let (_server, addr) = spawn_server(&["--blocking", "--workers", "1", "--fast"]);
    let raw = send(addr, &chat_request(&large_chat_body()));
    assert_eq!(status_of(&raw), Some(200), "{}", head_of(&raw));
    assert!(raw.contains("\"chat.completion\""), "{}", head_of(&raw));
}

/// The default axum engine has no request-body ceiling (`DefaultBodyLimit` is
/// disabled for large prompts); this guards against silently reintroducing one.
#[test]
fn default_engine_serves_a_multi_mib_prompt() {
    let (_server, addr) = spawn_server(&["--fast"]);
    let raw = send(addr, &chat_request(&large_chat_body()));
    assert_eq!(status_of(&raw), Some(200), "{}", head_of(&raw));
    assert!(raw.contains("\"chat.completion\""), "{}", head_of(&raw));
}

#[test]
fn blocking_engine_serves_a_multi_mib_multipart_upload() {
    let (_server, addr) = spawn_server(&["--blocking", "--workers", "1", "--fast"]);
    let raw = send(addr, &image_edit_request_with_large_image(LARGE_BODY_BYTES));
    assert_eq!(status_of(&raw), Some(200), "{}", head_of(&raw));
    assert!(raw.contains("b64_json"), "{}", head_of(&raw));
}

#[test]
fn default_engine_serves_a_multi_mib_multipart_upload() {
    let (_server, addr) = spawn_server(&["--fast"]);
    let raw = send(addr, &image_edit_request_with_large_image(LARGE_BODY_BYTES));
    assert_eq!(status_of(&raw), Some(200), "{}", head_of(&raw));
    assert!(raw.contains("b64_json"), "{}", head_of(&raw));
}

/// File parts are counted and discarded rather than retained, so the 64 MiB
/// retained-text limit must not refuse a healthy upload. Check both routing
/// paths and the exact byte count, not merely successful response framing.
#[test]
fn multipart_upload_above_64mib_is_accepted() {
    const FILE_BYTES: usize = 64 * 1024 * 1024 + 1;
    for extra_args in [
        &["--fast"][..],
        &["--blocking", "--workers", "1", "--fast"][..],
    ] {
        let (_server, addr) = spawn_server(extra_args);
        let raw = send(addr, &image_edit_request_with_large_image(FILE_BYTES));
        assert_eq!(status_of(&raw), Some(200), "{}", head_of(&raw));
        let (_, body) = raw.split_once("\r\n\r\n").expect("response body");
        let body: serde_json::Value = serde_json::from_str(body).expect("image edit JSON");
        assert_eq!(body["input_image_bytes"].as_u64(), Some(FILE_BYTES as u64));
        assert!(body["data"][0]["b64_json"].is_string());
        assert_still_serving(addr);
    }
}

#[test]
fn multipart_latin1_text_field_remains_accepted() {
    let (_server, addr) = spawn_server(&["--fast"]);
    let image = |prompt: &[u8], charset| {
        let request = image_edit_request_with_prompt(prompt, charset);
        let raw = send_bytes(addr, &request);
        assert_eq!(status_of(&raw), Some(200), "{}", head_of(&raw));
        let (_, body) = raw.split_once("\r\n\r\n").expect("response body");
        let body: serde_json::Value = serde_json::from_str(body).expect("image JSON");
        body["data"][0]["b64_json"]
            .as_str()
            .expect("image bytes")
            .to_owned()
    };
    let expected = image("c\u{61}f\u{e9}".as_bytes(), "utf-8");
    let replacement = image("c\u{61}f\u{fffd}".as_bytes(), "utf-8");
    assert_ne!(
        expected, replacement,
        "image bytes must depend on the prompt"
    );
    for charset in ["iso-8859-1", "\"ISO-8859-1\""] {
        assert_eq!(image(b"c\x61f\xe9", charset), expected, "charset={charset}");
    }
}

#[test]
fn multipart_text_past_the_part_bound_is_refused() {
    let (_server, addr) = spawn_server(&["--blocking", "--workers", "1", "--fast"]);
    let request = image_edit_request_with_prompt(&vec![b'x'; 64 * 1024 * 1024 + 1], "iso-8859-1");
    let raw = send_bytes(addr, &request);
    assert_eq!(status_of(&raw), Some(413), "{}", head_of(&raw));
    assert!(
        raw.contains("multipart part exceeds"),
        "the 413 must name the multipart bound: {}",
        head_of(&raw)
    );
    assert_still_serving(addr);
}

#[cfg(target_os = "linux")]
#[path = "../support/refusal_socket.rs"]
mod refusal_socket;

#[cfg(target_os = "linux")]
fn held_open_refusal(extra_args: &[&str]) {
    let (mut server, addr) = spawn_server(extra_args);
    for trickle in [false, true] {
        let mut peer = TcpStream::connect(addr).expect("connect held-open peer");
        let request = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: {OVERSIZED_CONTENT_LENGTH}\r\n\r\n"
        );
        peer.write_all(request.as_bytes())
            .expect("write refused request head");
        let writer = trickle.then(|| refusal_socket::TrickleWriter::start(&peer));
        let raw = roundtrip(&mut peer, b"");
        assert_eq!(status_of(&raw), Some(413), "{raw}");
        refusal_socket::assert_released(server.pid(), addr, &peer);
        drop(writer); // Release must precede stopping/joining the active writer.
        assert!(server.is_running());
        assert_still_serving(addr);
    }
}

#[cfg(target_os = "linux")]
#[test]
fn blocking_refusal_releases_stalled_and_trickling_peers() {
    held_open_refusal(&["--blocking", "--workers", "1"]);
}

#[cfg(all(target_os = "linux", feature = "uring"))]
#[test]
fn uring_refusal_releases_stalled_and_trickling_peers() {
    held_open_refusal(&["--uring", "--workers", "1"]);
}

fn alternative_engine_wire_contract(extra_args: &[&str]) {
    let (_server, addr) = spawn_server(extra_args);
    // These engines intentionally differ in keep-alive policy. A client FIN
    // delimits valid traffic without assuming the fixed-response mode closes it.
    let valid = || {
        let body = r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"max_tokens":2,"stream":true}"#;
        let mut peer = TcpStream::connect(addr).expect("connect valid request");
        peer.write_all(chat_request(body).as_bytes())
            .expect("write valid request");
        peer.shutdown(std::net::Shutdown::Write)
            .expect("client FIN");
        let raw = roundtrip(&mut peer, b"");
        assert_eq!(status_of(&raw), Some(200), "{raw}");
        assert!(raw.contains("chat.completion.chunk"), "{raw}");
        assert!(raw.contains("data: [DONE]"), "{raw}");
    };
    valid();
    for (headers, status, reason) in [
        ("Content-Length: nope\r\n".to_owned(), 400, "Content-Length"),
        (
            format!("Content-Length: {OVERFLOWING_CONTENT_LENGTH}\r\n"),
            400,
            "Content-Length",
        ),
        (
            "Content-Length: 1\r\nContent-Length: 1\r\n".to_owned(),
            400,
            "Content-Length",
        ),
        (
            "Transfer-Encoding: chunked\r\n".to_owned(),
            400,
            "Transfer-Encoding",
        ),
        (
            format!("Content-Length: {OVERSIZED_CONTENT_LENGTH}\r\n"),
            413,
            "maximum buffered request",
        ),
    ] {
        let request = format!("POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n{headers}\r\n");
        // No client FIN: EOF must be produced by the refusing server itself.
        let raw = send(addr, &request);
        assert_eq!(status_of(&raw), Some(status), "{raw}");
        assert!(raw.contains("Connection: close"), "{raw}");
        let (_, body) = raw.split_once("\r\n\r\n").expect("refusal body");
        let body: serde_json::Value = serde_json::from_str(body).expect("framed JSON refusal");
        assert!(
            body["error"]
                .as_str()
                .expect("error string")
                .contains(reason),
            "{raw}"
        );
        valid();
    }
}

#[test]
fn ludicrous_engine_serves_and_refuses_raw_framing() {
    alternative_engine_wire_contract(&["--ludicrous-speed", "--workers", "1"]);
}

#[cfg(all(target_os = "linux", feature = "uring"))]
#[test]
fn uring_engine_serves_and_refuses_raw_framing() {
    alternative_engine_wire_contract(&["--uring", "--workers", "1"]);
}

#[cfg(all(target_os = "linux", feature = "uring"))]
#[test]
fn uring_engine_counts_a_complete_head_toward_the_request_ceiling() {
    assert_complete_head_counts_toward_request_ceiling(&["--uring", "--workers", "1"]);
}

fn malformed_trailing_part(path: &str) -> String {
    let boundary = "aiperf-malformed-trailing-part";
    let body = format!(
        "--{boundary}\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\nx\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"x.jpg\"\r\nContent-Type: image/jpeg\r\n\r\nx\r\n--{boundary}\r\nnot-a-header\r\n\r\nbad\r\n--{boundary}--\r\n"
    );
    format!(
        "POST {path} HTTP/1.1\r\nHost: x\r\nContent-Type: multipart/form-data; boundary={boundary}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
}

#[test]
fn image_edit_rejects_malformed_trailing_part_headers() {
    let (_server, addr) = spawn_server(&["--fast"]);
    let raw = send(addr, &malformed_trailing_part("/v1/images/edits"));
    assert_eq!(status_of(&raw), Some(400), "{raw}");
    assert!(
        !raw.contains("b64_json"),
        "must not publish an image: {raw}"
    );
    assert_still_serving(addr);
}

fn json_content_type_contract(args: &[&str]) {
    let (_server, addr) = spawn_server(args);
    for (path, body) in [
        ("/v1/chat/completions", CHAT_BODY),
        ("/openai/v1/chat/completions", CHAT_BODY),
        (
            "/v1/completions",
            r#"{"model":"m","prompt":"hi","max_tokens":2}"#,
        ),
        (
            "/openai/v1/completions",
            r#"{"model":"m","prompt":"hi","max_tokens":2}"#,
        ),
        ("/v1/embeddings", r#"{"model":"m","input":"hi"}"#),
        ("/openai/v1/embeddings", r#"{"model":"m","input":"hi"}"#),
    ] {
        for query in ["", "?probe=1"] {
            for (header, body, expected) in [
                ("", body, 422),
                ("Content-Type:\r\n", body, 422),
                ("Content-Type: text/plain\r\n", body, 422),
                ("Content-Type: application / json\r\n", body, 422),
                ("Content-Type: application/ json\r\n", body, 422),
                ("Content-Type: application /json\r\n", body, 422),
                ("Content-Type: application/vnd.a/b+json\r\n", body, 422),
                ("Content-Type: application/json\r\n", "{", 422),
                ("Content-Type: application/json\r\n", "", 422),
                ("Content-Type: application/json\r\n", body, 200),
                (
                    "Content-Type: application/json ; charset=utf-8\r\n",
                    body,
                    200,
                ),
                ("Content-Type: application/json \r\n", body, 200),
                (
                    "Content-Type: application/json; charset=\"☃\"\r\n",
                    body,
                    200,
                ),
                (
                    "Content-Type: Application/Problem+JSON; charset=utf-8\r\n",
                    body,
                    200,
                ),
            ] {
                let request = format!(
                    "POST {path}{query} HTTP/1.1\r\nHost: x\r\n{header}Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let raw = send(addr, &request);
                assert_eq!(
                    status_of(&raw),
                    Some(expected),
                    "{args:?} {path}{query} {header:?}: {raw}"
                );
            }
            for (content_type, expected) in [
                (b"application/json\xa0".as_slice(), 200),
                (b"\xa0application/json".as_slice(), 200),
                (b"application/json\x85; charset=utf-8".as_slice(), 200),
                (b"application/\xa0json".as_slice(), 422),
                (b"application/json\xc2\xa0".as_slice(), 422),
            ] {
                let mut request =
                    format!("POST {path}{query} HTTP/1.1\r\nHost: x\r\nContent-Type: ")
                        .into_bytes();
                request.extend_from_slice(content_type);
                request.extend_from_slice(
                    format!(
                        "\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    )
                    .as_bytes(),
                );
                let raw = send_bytes(addr, &request);
                assert_eq!(
                    status_of(&raw),
                    Some(expected),
                    "{args:?} {path}{query} {content_type:?}: {raw}"
                );
            }
        }
    }
    for path in ["/v1/models", "/openai/v1/models"] {
        let raw = send(
            addr,
            &format!("GET {path}?probe=1 HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n"),
        );
        assert_eq!(status_of(&raw), Some(200), "{args:?} {path}: {raw}");
        let (_, body) = raw.split_once("\r\n\r\n").expect("model response body");
        assert_eq!(
            body, r#"{"object":"list","data":[{"id":"mock-model","object":"model"}]}"#,
            "{args:?} {path}"
        );
    }
    model_list_flag_contract(args);
    typed_json_error_contract(addr);
    custom_multimodal_object_contract(args, addr);
}

fn model_list_flag_contract(args: &[&str]) {
    for (extra, expected_status, expected_body) in [
        (
            vec!["--default-model", "custom-default"],
            200,
            r#"{"object":"list","data":[{"id":"custom-default","object":"model"}]}"#,
        ),
        (
            vec!["--models", "zeta,alpha,zeta"],
            200,
            r#"{"object":"list","data":[{"id":"alpha","object":"model"},{"id":"zeta","object":"model"}]}"#,
        ),
        (
            vec!["--models-ready-delay-seconds", "3600"],
            200,
            r#"{"object":"list","data":[]}"#,
        ),
        (
            vec!["--disable-models-endpoint"],
            404,
            r#"{"detail":"Not Found"}"#,
        ),
    ] {
        let mut configured = args.to_vec();
        configured.extend(extra);
        let (_server, addr) = spawn_server(&configured);
        for path in ["/v1/models", "/openai/v1/models"] {
            let raw = send(
                addr,
                &format!("GET {path}?probe=1 HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n"),
            );
            assert_eq!(
                status_of(&raw),
                Some(expected_status),
                "{configured:?} {path}: {raw}"
            );
            let (_, body) = raw.split_once("\r\n\r\n").expect("model response body");
            assert_eq!(body, expected_body, "{configured:?} {path}");
        }
    }
}

fn error_message(body: &str) -> String {
    let value: serde_json::Value = serde_json::from_str(body).expect("valid JSON error body");
    value
        .get("detail")
        .or_else(|| value.get("error"))
        .and_then(serde_json::Value::as_str)
        .expect("error message")
        .to_owned()
}

fn typed_json_error_contract(addr: SocketAddr) {
    for body in [
        r#"{"model":"m","messages":[{"role":7,"content":"hi"}]}"#,
        r#"{"model":"m","messages":[],"reasoning_effort":"bad\"value"}"#,
    ] {
        let raw = send(addr, &chat_request(body));
        assert_eq!(status_of(&raw), Some(422), "{raw}");
        let (_, response_body) = raw.split_once("\r\n\r\n").expect("error body");
        let message = error_message(response_body);
        if body.contains("role") {
            assert!(message.contains("messages[0].role"), "{message}");
        } else {
            assert!(message.contains("bad\"value"), "{message}");
        }
    }
}

fn custom_multimodal_object_contract(args: &[&str], addr: SocketAddr) {
    // The custom multimodal route is outside io_uring's documented minimal set.
    if args.contains(&"--uring") {
        return;
    }
    for body in ["[]", "null", "1"] {
        let request = format!(
            "POST /v1/custom-multimodal HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let raw = send(addr, &request);
        assert_eq!(status_of(&raw), Some(422), "body={body}: {raw}");
    }
    let body = "{}";
    let request = format!(
        "POST /v1/custom-multimodal HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let raw = send(addr, &request);
    assert_eq!(status_of(&raw), Some(200), "{raw}");
}

fn utf16_request_body(text: &str, little_endian: bool, bom: bool) -> Vec<u8> {
    let mut out = match (little_endian, bom) {
        (true, true) => vec![0xff, 0xfe],
        (false, true) => vec![0xfe, 0xff],
        _ => Vec::new(),
    };
    for unit in text.encode_utf16() {
        let bytes = if little_endian {
            unit.to_le_bytes()
        } else {
            unit.to_be_bytes()
        };
        out.extend_from_slice(&bytes);
    }
    out
}

fn utf32_request_body(text: &str, little_endian: bool, bom: bool) -> Vec<u8> {
    let mut out = match (little_endian, bom) {
        (true, true) => vec![0xff, 0xfe, 0x00, 0x00],
        (false, true) => vec![0x00, 0x00, 0xfe, 0xff],
        _ => Vec::new(),
    };
    for scalar in text.chars().map(u32::from) {
        let bytes = if little_endian {
            scalar.to_le_bytes()
        } else {
            scalar.to_be_bytes()
        };
        out.extend_from_slice(&bytes);
    }
    out
}

fn json_byte_decoding_contract(args: &[&str]) {
    let (_server, addr) = spawn_server(args);
    for (path, text) in [
        ("/v1/chat/completions", CHAT_BODY),
        ("/openai/v1/chat/completions", CHAT_BODY),
        (
            "/v1/completions",
            r#"{"model":"m","prompt":"hi","max_tokens":2}"#,
        ),
        (
            "/openai/v1/completions",
            r#"{"model":"m","prompt":"hi","max_tokens":2}"#,
        ),
        ("/v1/embeddings", r#"{"model":"m","input":"hi"}"#),
        ("/openai/v1/embeddings", r#"{"model":"m","input":"hi"}"#),
    ] {
        let mut utf8_bom = vec![0xef, 0xbb, 0xbf];
        utf8_bom.extend_from_slice(text.as_bytes());
        let object_prefix = text.strip_suffix('}').unwrap();
        let ignored_prefix = format!("{object_prefix},\"ignored\":\"");
        let mut ignored_surrogate = utf16_request_body(&ignored_prefix, false, true);
        ignored_surrogate.extend_from_slice(&[0xd8, 0x00]);
        ignored_surrogate.extend(utf16_request_body("\"}", false, false));
        let mut invalid_escape = utf16_request_body(&format!("{ignored_prefix}\\"), false, true);
        invalid_escape.extend_from_slice(&[0xd8, 0x00]);
        invalid_escape.extend(utf16_request_body("\"}", false, false));
        for (body, expected) in [
            (vec![0xff], 400),
            // CPython surrogatepass decodes this, then JSON syntax rejects it.
            (vec![0xfe, 0xff, 0xd8, 0x00], 422),
            // The same code unit in an ignored string is not a syntax error.
            (ignored_surrogate, 200),
            (invalid_escape, 422),
            (
                format!("{object_prefix},\"ignored\":NaN}}").into_bytes(),
                422,
            ),
            (
                format!("{object_prefix},\"ignored\":Infinity}}").into_bytes(),
                422,
            ),
            (
                format!("{object_prefix},\"ignored\":-Infinity}}").into_bytes(),
                422,
            ),
            (
                format!("{object_prefix},\"model\":\"last\"}}").into_bytes(),
                422,
            ),
            (
                format!("{object_prefix},\"ignored\":1,\"ignored\":2}}").into_bytes(),
                200,
            ),
            (format!("{text} garbage").into_bytes(), 422),
            (format!("{text} {{}}").into_bytes(), 422),
            (format!("{text} \t\r\n").into_bytes(), 200),
            (utf8_bom.clone(), 200),
            (utf16_request_body(text, false, false), 200),
            (utf16_request_body(text, true, true), 200),
            (utf32_request_body(text, false, false), 200),
            (utf32_request_body(text, true, true), 200),
        ] {
            let mut request = format!(
                "POST {path}?encoding=probe HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            )
            .into_bytes();
            request.extend_from_slice(&body);
            let raw = send_bytes(addr, &request);
            assert_eq!(
                status_of(&raw),
                Some(expected),
                "{args:?} {path} body={body:?}: {raw}"
            );
        }
    }
}

#[test]
fn axum_json_byte_decoding_contract() {
    json_byte_decoding_contract(&["--fast", "--workers", "1"]);
}

#[test]
fn blocking_json_byte_decoding_contract() {
    json_byte_decoding_contract(&["--blocking", "--workers", "1"]);
}

#[cfg(all(target_os = "linux", feature = "uring"))]
#[test]
fn uring_json_byte_decoding_contract() {
    json_byte_decoding_contract(&["--uring", "--workers", "1"]);
}

#[test]
fn axum_json_content_type_contract() {
    json_content_type_contract(&["--fast", "--workers", "1"]);
}

#[test]
fn blocking_json_content_type_contract() {
    json_content_type_contract(&["--blocking", "--workers", "1"]);
}

#[cfg(all(target_os = "linux", feature = "uring"))]
#[test]
fn uring_json_content_type_contract() {
    json_content_type_contract(&["--uring", "--workers", "1"]);
}

async fn capture_deterministic_bodies(args: &[&str]) -> Vec<Vec<u8>> {
    let mut args = args.to_vec();
    args.extend(["--random-seed", "42"]);
    let (_server, addr) = spawn_server(&args);
    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    let mut bodies = Vec::new();
    for (index, (path, request, prefix)) in [
        ("/v1/chat/completions", serde_json::json!({"model":"m","messages":[{"role":"user","content":"hi"}],"max_tokens":2}), "chatcmpl"),
        ("/v1/completions", serde_json::json!({"model":"m","prompt":"hi","max_tokens":2}), "cmpl"),
        ("/v1/chat/completions", serde_json::json!({"model":"m","messages":[{"role":"user","content":"hi"}],"max_tokens":2}), "chatcmpl"),
        ("/v1/chat/completions", serde_json::json!({"model":"m","messages":[{"role":"user","content":"hi"}],"max_tokens":2,"stream":true,"stream_options":{"include_usage":true}}), "chatcmpl"),
        ("/openai/v1/chat/completions", serde_json::json!({"model":"m","messages":[{"role":"user","content":"hi"}],"max_tokens":2}), "chatcmpl"),
        ("/openai/v1/completions", serde_json::json!({"model":"m","prompt":"hi","max_tokens":2}), "cmpl"),
    ].into_iter().enumerate() {
        let response = client.post(format!("http://{addr}{path}")).json(&request).send().await.unwrap();
        assert_eq!(response.status(), 200);
        // Preserve the entire entity body: no field removal, JSON reserialization,
        // id/timestamp normalization, or dropped SSE usage/terminal frames.
        let body = response.bytes().await.unwrap().to_vec();
        let expected_id = format!("{prefix}-{index:016x}");
        if request["stream"] == true {
            let text = std::str::from_utf8(&body).unwrap();
            assert!(text.contains("data: [DONE]"), "{text}");
            let chunks: Vec<serde_json::Value> = text.lines().filter_map(|line| {
                let data = line.strip_prefix("data: ")?;
                (data != "[DONE]").then(|| serde_json::from_str(data).unwrap())
            }).collect();
            assert!(!chunks.is_empty());
            for chunk in chunks {
                assert_eq!(chunk["id"], expected_id);
                assert_eq!(chunk["created"], 1_700_000_000);
            }
        } else {
            let value: serde_json::Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(value["id"], expected_id);
            assert_eq!(value["created"], 1_700_000_000);
        }
        bodies.push(body);
    }
    let response = client
        .post(format!("http://{addr}/v1/embeddings"))
        .json(&serde_json::json!({"model":"m","input":"hi"}))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    bodies.push(response.bytes().await.unwrap().to_vec());
    let response = client
        .post(format!("http://{addr}/openai/v1/embeddings"))
        .json(&serde_json::json!({"model":"m","input":"hi"}))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    bodies.push(response.bytes().await.unwrap().to_vec());
    bodies
}

fn body_hashes(bodies: &[Vec<u8>]) -> Vec<String> {
    bodies
        .iter()
        .map(|body| format!("{:x}", Blake2s256::digest(body)))
        .collect()
}

async fn assert_fresh_process_determinism(args: &[&str]) {
    let first = capture_deterministic_bodies(args).await;
    let second = capture_deterministic_bodies(args).await;
    assert_eq!(
        body_hashes(&first),
        body_hashes(&second),
        "BLAKE2s-256 response-body hashes across fresh processes: {args:?}"
    );
    assert_eq!(
        first, second,
        "complete response bodies across fresh processes: {args:?}"
    );
}

#[tokio::test]
async fn axum_fresh_process_response_body_determinism() {
    assert_fresh_process_determinism(&["--fast", "--workers", "4"]).await;
}

#[tokio::test]
async fn blocking_fresh_process_response_body_determinism() {
    assert_fresh_process_determinism(&["--blocking", "--workers", "4"]).await;
}

#[cfg(all(target_os = "linux", feature = "uring"))]
#[tokio::test]
async fn uring_fresh_process_response_body_determinism() {
    assert_fresh_process_determinism(&["--uring", "--workers", "1"]).await;
}

#[test]
fn video_submit_rejects_malformed_trailing_part_headers() {
    let (_server, addr) = spawn_server(&["--fast"]);
    let raw = send(addr, &malformed_trailing_part("/v1/videos"));
    assert_eq!(status_of(&raw), Some(400), "{raw}");
    assert!(!raw.contains("vid-"), "must not publish a job: {raw}");
    assert_still_serving(addr);
}

/// The first ~200 bytes of a response, for an assertion message that does not
/// dump a multi-MiB body.
fn head_of(raw: &str) -> &str {
    &raw[..raw.len().min(200)]
}
