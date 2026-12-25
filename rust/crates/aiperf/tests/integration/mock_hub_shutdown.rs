// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Joined Hub shutdown uses a real socket event, never a polling sleep.

use crate::mock_hub_fixture::mock_hub::MockHub;
use std::io::{Read, Write};

#[test]
fn immediate_drop_joins_the_worker_even_before_it_accepts() {
    for _ in 0..8 {
        drop(MockHub::start("fixture-key", Vec::new()));
    }
}

#[test]
fn idle_stop_is_idempotent_and_the_wake_is_not_a_request() {
    let mut hub = MockHub::start("fixture-key", Vec::new());
    hub.stop();
    assert!(hub.calls().is_empty());
    hub.stop();
    assert!(hub.calls().is_empty());
}

#[test]
fn shutdown_preserves_real_requests_without_recording_its_wake() {
    let mut hub = MockHub::start("fixture-key", Vec::new());
    let address = hub.url.strip_prefix("http://").unwrap();
    let mut stream = std::net::TcpStream::connect(address).unwrap();
    stream
        .write_all(b"GET /fixture HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
        .unwrap();
    let mut response = Vec::new();
    stream.read_to_end(&mut response).unwrap();
    assert!(response.starts_with(b"HTTP/1.1 "));
    hub.stop();
    let calls = hub.calls();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].method, "GET");
    assert_eq!(calls[0].path, "/fixture");
}
