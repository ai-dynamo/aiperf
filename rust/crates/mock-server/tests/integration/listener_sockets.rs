// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native Unix listener proof.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use aiperf_mock_server::listener::{bind_unix_listener, serve_router_uds};

fn temp_socket_path(tag: &str) -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    std::env::temp_dir().join(format!(
        "aiperf-mock-{tag}-{}-{nanos}-{n}.sock",
        std::process::id()
    ))
}

#[tokio::test]
async fn bind_unix_listener_unlinks_stale_socket() {
    let path = temp_socket_path("stale");
    let path_str = path.to_str().unwrap().to_owned();

    let first = bind_unix_listener(&path_str).expect("first bind");
    assert!(path.exists(), "socket file should exist after bind");
    drop(first);
    assert!(path.exists(), "stale socket file remains after drop");

    let second = bind_unix_listener(&path_str).expect("second bind unlinks stale socket");
    drop(second);
    let _ = std::fs::remove_file(&path);
}

#[tokio::test]
async fn bind_unix_listener_refuses_non_socket() {
    let path = temp_socket_path("regular");
    std::fs::write(&path, b"not a socket").expect("write file");
    let err =
        bind_unix_listener(path.to_str().unwrap()).expect_err("must refuse a non-socket path");
    assert!(err.to_string().contains("not a socket"), "err: {err}");
    assert!(path.exists(), "the regular file must be left intact");
    let _ = std::fs::remove_file(&path);
}

#[tokio::test]
async fn serve_router_uds_answers_over_unix_socket() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let path = temp_socket_path("serve");
    let path_str = path.to_str().unwrap().to_owned();

    let cfg = aiperf_mock_server::MockServerConfig {
        fast: true,
        no_tokenizer: true,
        ..aiperf_mock_server::MockServerConfig::default()
    }
    .apply_flags();
    let state = aiperf_mock_server::app::build_state(cfg).expect("mock-server state builds");
    let router = aiperf_mock_server::build_router(state);

    let serve_path = path_str.clone();
    let handle = tokio::spawn(async move {
        let _ = serve_router_uds(router, &serve_path).await;
    });

    for _ in 0..50 {
        if path.exists() {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }

    let mut stream = tokio::net::UnixStream::connect(&path_str)
        .await
        .expect("connect UDS");
    let req = "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n";
    stream.write_all(req.as_bytes()).await.expect("write");
    let mut buf = Vec::new();
    stream.read_to_end(&mut buf).await.expect("read");
    let resp = String::from_utf8_lossy(&buf);
    assert!(
        resp.starts_with("HTTP/1.1 200"),
        "expected 200 over UDS, got:\n{resp}"
    );

    handle.abort();
    let _ = std::fs::remove_file(&path);
}
