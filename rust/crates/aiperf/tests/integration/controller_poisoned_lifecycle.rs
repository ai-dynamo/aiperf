// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A poisoned controller lifecycle is surfaced, never guessed: the real
//! controller API answers its lifecycle reads with a server error and still
//! accepts shutdown, a WebSocket subscription ends after the error without
//! stale frames, and a refused `running` publication kills and reaps the
//! execution child.

use std::io::{Read, Write};
use std::net::{Ipv4Addr, TcpStream};
use std::time::Duration;

use aiperf::distributed_role::poisoned_lifecycle_probe::ControllerApiProbe;

fn connect(port: u16) -> TcpStream {
    let stream = TcpStream::connect((Ipv4Addr::LOCALHOST, port)).expect("connect controller API");
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .expect("read timeout");
    stream
}

/// One raw HTTP exchange: `(status, content_type, body)`.
fn exchange(port: u16, method: &str, path: &str) -> (u16, String, String) {
    let mut stream = connect(port);
    let framing = if method == "GET" {
        ""
    } else {
        "Content-Length: 0\r\n"
    };
    write!(
        stream,
        "{method} {path} HTTP/1.1\r\nHost: localhost\r\n{framing}Connection: close\r\n\r\n"
    )
    .expect("write request");
    let mut raw = String::new();
    stream.read_to_string(&mut raw).expect("read response");
    let (head, body) = raw.split_once("\r\n\r\n").expect("response head");
    let status = head
        .split_whitespace()
        .nth(1)
        .and_then(|code| code.parse().ok())
        .expect("status code");
    let content_type = head
        .lines()
        .find_map(|line| {
            let (name, value) = line.split_once(':')?;
            name.eq_ignore_ascii_case("content-type")
                .then(|| value.trim().to_owned())
        })
        .unwrap_or_default();
    (status, content_type, body.to_owned())
}

fn ws_connect(port: u16) -> TcpStream {
    let mut stream = connect(port);
    write!(
        stream,
        "GET /ws HTTP/1.1\r\nHost: localhost\r\nConnection: Upgrade\r\nUpgrade: websocket\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n"
    )
    .expect("write upgrade");
    let mut head = Vec::new();
    let mut byte = [0u8; 1];
    while !head.ends_with(b"\r\n\r\n") {
        stream.read_exact(&mut byte).expect("read upgrade head");
        head.push(byte[0]);
    }
    let head = String::from_utf8(head).expect("utf-8 head");
    assert!(head.starts_with("HTTP/1.1 101"), "{head}");
    stream
}

fn ws_send_text(stream: &mut TcpStream, text: &str) {
    assert!(text.len() < 126, "test frames stay in the short form");
    let mask = [0x12u8, 0x34, 0x56, 0x78];
    let mut frame = vec![0x81, 0x80 | text.len() as u8];
    frame.extend_from_slice(&mask);
    frame.extend(
        text.bytes()
            .zip(mask.iter().cycle())
            .map(|(byte, mask)| byte ^ mask),
    );
    stream.write_all(&frame).expect("write frame");
}

fn ws_read_text(stream: &mut TcpStream) -> String {
    let mut header = [0u8; 2];
    stream.read_exact(&mut header).expect("frame header");
    let length = match header[1] & 0x7f {
        126 => {
            let mut extended = [0u8; 2];
            stream.read_exact(&mut extended).expect("frame length");
            u16::from_be_bytes(extended) as usize
        }
        127 => {
            let mut extended = [0u8; 8];
            stream.read_exact(&mut extended).expect("frame length");
            u64::from_be_bytes(extended) as usize
        }
        length => length as usize,
    };
    let mut payload = vec![0u8; length];
    stream.read_exact(&mut payload).expect("frame payload");
    String::from_utf8(payload).expect("utf-8 frame")
}

#[test]
fn a_poisoned_lifecycle_fails_lifecycle_reads_but_accepts_shutdown() {
    let root = tempfile::tempdir().expect("results root");
    let api = ControllerApiProbe::start(root.path().to_owned()).expect("controller API");
    api.poison();
    let (status, content_type, body) = exchange(api.port(), "GET", "/api/status");
    assert_eq!(status, 500, "/api/status -> {body}");
    assert_eq!(content_type, "application/json");
    let body: serde_json::Value = serde_json::from_str(&body).expect("error is JSON");
    assert_eq!(body["error"], "lifecycle_unavailable", "{body}");
    let (status, content_type, _) = exchange(api.port(), "GET", "/readyz");
    assert_eq!(status, 500);
    assert!(content_type.starts_with("text/plain"), "{content_type}");
    // Liveness does not read the lifecycle and stays up.
    assert_eq!(exchange(api.port(), "GET", "/healthz").0, 200);
    // Shutdown needs no trustworthy lifecycle: it is accepted, so the fetcher
    // is not stranded for the retention window.
    assert!(!api.shutdown_released());
    let (status, _, body) = exchange(api.port(), "POST", "/api/shutdown");
    assert_eq!(status, 200, "/api/shutdown -> {body}");
    assert!(body.contains("shutting_down"), "{body}");
    assert!(api.shutdown_released(), "the retention wait was released");
}

#[test]
fn a_poisoned_lifecycle_ends_the_websocket_without_stale_frames() {
    let root = tempfile::tempdir().expect("results root");
    let api = ControllerApiProbe::start(root.path().to_owned()).expect("controller API");
    let mut stream = ws_connect(api.port());
    // Queue a pre-subscription lifecycle frame on the socket's receiver.
    api.publish("running").expect("healthy publication");
    api.poison();
    ws_send_text(
        &mut stream,
        r#"{"type":"subscribe","message_types":["system_state"]}"#,
    );
    let ack = ws_read_text(&mut stream);
    assert!(ack.contains("subscribed"), "{ack}");
    let error = ws_read_text(&mut stream);
    let frame: serde_json::Value = serde_json::from_str(&error).expect("error frame JSON");
    assert_eq!(frame["type"], "error", "{error}");
    assert_eq!(frame["code"], "lifecycle_unavailable", "{error}");
    // The socket ends after the error: a lingering socket would time out here,
    // and no queued `running` frame may follow the error.
    let mut rest = Vec::new();
    stream
        .read_to_end(&mut rest)
        .expect("the server closes the socket after the error");
    assert!(
        !String::from_utf8_lossy(&rest).contains("system_state"),
        "stale lifecycle frame after the error: {rest:?}"
    );
}

#[cfg(unix)]
#[test]
fn a_poisoned_running_publication_kills_and_reaps_the_execution_child() {
    // `poisoned_running_publication`'s only caller is this unix-only test;
    // importing it at module scope is an unused import on the warnings-denied
    // Windows legs.
    use aiperf::distributed_role::poisoned_lifecycle_probe::poisoned_running_publication;

    let mut child = std::process::Command::new("sleep")
        .arg("30")
        .spawn()
        .expect("spawn a long-lived stand-in child");
    let pid =
        nix::unistd::Pid::from_raw(i32::try_from(child.id()).expect("child pid fits a pid_t"));
    assert!(
        poisoned_running_publication(&mut child),
        "the publication refuses with the lifecycle error"
    );
    // The production path must already have reaped the child: the kernel no
    // longer has a waitable child with this pid. `Child::try_wait` below would
    // reap a merely-killed child itself, so it cannot prove this on its own.
    assert_eq!(
        nix::sys::wait::waitpid(pid, Some(nix::sys::wait::WaitPidFlag::WNOHANG)),
        Err(nix::errno::Errno::ECHILD),
        "the child was reaped before the error returned"
    );
    let status = child
        .try_wait()
        .expect("query the child")
        .expect("the child was reaped before the error returned");
    assert!(!status.success(), "the child was killed: {status:?}");
}
