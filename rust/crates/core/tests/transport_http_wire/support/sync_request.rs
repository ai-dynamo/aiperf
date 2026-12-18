// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Blocking request reader for std-thread loopback fixtures.

use std::io::Read as _;
use std::net::TcpStream;

/// Read one complete HTTP/1.1 request: the head through the blank line, then
/// exactly the declared `Content-Length` of body bytes. Draining the body
/// before the fixture answers keeps the socket close from discarding unread
/// request bytes.
pub fn read_request(stream: &mut TcpStream) -> (String, Vec<u8>) {
    let mut bytes = Vec::new();
    let header_end = loop {
        let mut chunk = [0; 1024];
        let size = stream.read(&mut chunk).expect("read request");
        assert!(size > 0, "request headers ended prematurely");
        bytes.extend_from_slice(&chunk[..size]);
        if let Some(start) = bytes.windows(4).position(|window| window == b"\r\n\r\n") {
            break start + 4;
        }
    };
    let headers = String::from_utf8(bytes[..header_end].to_vec()).expect("ascii headers");
    let length: usize = headers
        .lines()
        .find_map(|line| {
            line.split_once(':').and_then(|(name, value)| {
                name.eq_ignore_ascii_case("content-length")
                    .then(|| value.trim().parse().expect("numeric Content-Length"))
            })
        })
        .unwrap_or(0);
    let mut body = bytes[header_end..].to_vec();
    if body.len() < length {
        let received = body.len();
        body.resize(length, 0);
        stream
            .read_exact(&mut body[received..])
            .expect("read complete request body");
    }
    body.truncate(length);
    (headers, body)
}

/// [`read_request`] for fixtures that only inspect the head.
pub fn read_request_head(stream: &mut TcpStream) -> String {
    read_request(stream).0
}
