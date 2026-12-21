// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Real standalone io_uring refusal delivery and bounded socket ownership.
#![cfg(target_os = "linux")]

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::process::{Child, Command};
use std::time::{Duration, Instant};

#[path = "../../../tests/support/refusal_socket.rs"]
mod refusal_socket;

struct Server(Child);
impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// A small complete head declaring a body exactly at the 256 MiB individual
/// body ceiling, then withholding it. The head plus declared body crosses the
/// whole-request ceiling without an expensive large-head fixture.
fn head_declaring_body_at_request_ceiling() -> String {
    const MAX_REQUEST_BYTES: usize = 256 * 1024 * 1024;
    format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: {MAX_REQUEST_BYTES}\r\n\r\n"
    )
}

fn response(peer: &mut TcpStream, request: &[u8]) -> String {
    peer.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    peer.write_all(request).expect("write request");
    let mut raw = Vec::new();
    peer.take(65537)
        .read_to_end(&mut raw)
        .expect("response EOF");
    assert!(raw.len() <= 65536, "oversized test response");
    String::from_utf8(raw).expect("response text")
}

fn healthy(addr: SocketAddr) {
    let mut peer = TcpStream::connect(addr).expect("connect healthy request");
    peer.write_all(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 2\r\n\r\n{}")
        .expect("write healthy request");
    peer.shutdown(std::net::Shutdown::Write)
        .expect("client FIN");
    let raw = response(&mut peer, b"");
    assert!(raw.starts_with("HTTP/1.1 200"), "{raw}");
    assert!(
        raw.contains("chat.completion.chunk") && raw.contains("data: [DONE]"),
        "{raw}"
    );
}

// Cargo's binary variable is not available at compile time under every test
// invocation/compiler wrapper. Keep compilation independent of it, then prefer
// the runtime/embedded path and finally the sibling build artifact.
fn server_bin() -> std::path::PathBuf {
    if let Some(path) = std::env::var_os("CARGO_BIN_EXE_fastmock-uring")
        .or_else(|| option_env!("CARGO_BIN_EXE_fastmock-uring").map(std::ffi::OsString::from))
    {
        return path.into();
    }
    std::env::current_exe()
        .expect("test executable path")
        .ancestors()
        .skip(1)
        .take(5)
        .map(|dir| dir.join("fastmock-uring"))
        .find(|candidate| candidate.is_file())
        .expect("Cargo-built fastmock-uring binary next to test output")
}

fn spawn_server() -> (Server, SocketAddr) {
    let port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let addr: SocketAddr = format!("127.0.0.1:{port}").parse().unwrap();
    let mut server = Server(
        Command::new(server_bin())
            .args([port.to_string(), "--cores".into(), "1".into()])
            .spawn()
            .expect("spawn real standalone uring"),
    );
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        if TcpStream::connect(addr).is_ok() {
            break;
        }
        assert!(
            server.0.try_wait().unwrap().is_none(),
            "server exited during startup"
        );
        assert!(Instant::now() < deadline, "uring readiness timeout");
        std::thread::sleep(Duration::from_millis(10));
    }
    (server, addr)
}

#[test]
fn real_uring_counts_a_complete_head_toward_the_request_ceiling() {
    let (_server, addr) = spawn_server();
    let mut peer = TcpStream::connect(addr).unwrap();
    let raw = response(
        &mut peer,
        head_declaring_body_at_request_ceiling().as_bytes(),
    );
    assert!(raw.starts_with("HTTP/1.1 413"), "{raw}");
    assert!(
        raw.contains("maximum buffered request size"),
        "the whole-request refusal must name its bound: {raw}"
    );
    healthy(addr);
}

#[test]
fn real_uring_refusals_release_stalled_and_trickling_peers() {
    let (server, addr) = spawn_server();
    healthy(addr);
    for (headers, status) in [
        ("Content-Length: nope\r\n", "400"),
        ("Content-Length: 18446744073709551616\r\n", "400"),
        ("Content-Length: 1\r\nContent-Length: 1\r\n", "400"),
        ("Transfer-Encoding: chunked\r\n", "400"),
        ("Content-Length: 268435457\r\n", "413"),
    ] {
        let mut peer = TcpStream::connect(addr).unwrap();
        let request = format!("POST / HTTP/1.1\r\nHost: x\r\n{headers}\r\n");
        let raw = response(&mut peer, request.as_bytes());
        assert!(raw.starts_with(&format!("HTTP/1.1 {status}")), "{raw}");
        assert!(
            raw.contains("Connection: close") && raw.contains("{\"error\":"),
            "{raw}"
        );
        healthy(addr);
    }
    for trickle in [false, true] {
        let mut peer = TcpStream::connect(addr).unwrap();
        peer.write_all(b"POST / HTTP/1.1\r\nHost: x\r\nContent-Length: 268435457\r\n\r\n")
            .expect("write refused request head");
        let writer = trickle.then(|| refusal_socket::TrickleWriter::start(&peer));
        let raw = response(&mut peer, b"");
        assert!(raw.starts_with("HTTP/1.1 413"), "{raw}");
        refusal_socket::assert_released(server.0.id(), addr, &peer);
        drop(writer); // Release must precede stopping/joining the active writer.
        healthy(addr);
    }
}
