// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The reset KV-cache hook dials the authored Unix-domain socket.
//!
//! Over the real endpoint-control transport: the single-process reset hook and
//! the distributed controller both build their client from the authored
//! endpoint through `prepare_endpoint_control_hooks_from_profile_value`. An
//! authored `endpoint.uds_path` must reach that client, so the reset POST
//! arrives on the socket and never on the URL host.

#![cfg(unix)]

use std::rc::Rc;

use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;
use aiperf_engine::endpoint_control::{
    EndpointControlClientPolicy, EndpointControlHttpProviderFactory,
    NativeEndpointControlHttpProviderFactory,
};
use {
    aiperf_engine::capture::control_hooks::prepare_endpoint_control_hooks_from_profile_value,
    aiperf_engine::capture::control_hooks::run_reset_kv_cache,
};

/// Read one request head off `stream`, answer it, and return the head.
async fn answer_one_request<S>(stream: &mut S) -> String
where
    S: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin,
{
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let mut buf = vec![0u8; 4096];
    let read = stream.read(&mut buf).await.expect("read control request");
    let head = String::from_utf8_lossy(&buf[..read]).into_owned();
    stream
        .write_all(b"HTTP/1.1 204 No Content\r\nContent-Length: 0\r\n\r\n")
        .await
        .expect("write control response");
    stream.flush().await.expect("flush control response");
    head
}

/// Run one reset hook against a live socket listener and a live listener on the
/// URL host, returning the request head each one received (`None` = never
/// dialed). `author_uds_path` decides whether the profile authors the socket
/// this harness actually bound.
async fn run_reset_hook(author_uds_path: bool) -> (Option<String>, Option<String>) {
    let dir = tempfile::tempdir().expect("tempdir");
    let socket_path = dir.path().join("endpoint.sock");
    let uds_listener = tokio::net::UnixListener::bind(&socket_path).expect("bind uds");
    let tcp_listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind tcp");
    let tcp_port = tcp_listener.local_addr().expect("tcp addr").port();

    // Both listeners are bounded so a hook that (correctly) uses only one of
    // them does not park the test on an accept that will never come.
    let uds_server = tokio::task::spawn_local(async move {
        match tokio::time::timeout(std::time::Duration::from_secs(5), uds_listener.accept()).await {
            Ok(Ok((mut stream, _))) => Some(answer_one_request(&mut stream).await),
            _ => None,
        }
    });
    let tcp_server = tokio::task::spawn_local(async move {
        match tokio::time::timeout(std::time::Duration::from_secs(5), tcp_listener.accept()).await {
            Ok(Ok((mut stream, _))) => Some(answer_one_request(&mut stream).await),
            _ => None,
        }
    });

    let mut profile = serde_json::json!({
        "type": "chat",
        "urls": [format!("http://127.0.0.1:{tcp_port}/v1/chat/completions")],
        "timeout_seconds": 30.0,
        "ssl_verify": true,
        "http2": false,
        "connection_limit": 4,
        "keepalive_timeout": 15.0,
        // Bounded so a regression fails fast instead of burning the 60 s
        // default retry budget on a refused connect.
        "reset_kv_cache": {"path": "/reset_prefix_cache", "max_retry_seconds": 1.0},
    });
    if author_uds_path {
        profile["uds_path"] = serde_json::Value::String(
            socket_path
                .to_str()
                .expect("socket path is utf-8")
                .to_owned(),
        );
    }

    let clock: Rc<dyn Clock> = RealClock::new();
    let provider = NativeEndpointControlHttpProviderFactory::default()
        .prepare(clock.clone(), EndpointControlClientPolicy::default());
    let hooks =
        prepare_endpoint_control_hooks_from_profile_value(clock, provider.as_ref(), &profile)
            .expect("hooks prepare from the authored profile");
    let reset = hooks.reset_kv_cache.expect("reset hook");
    run_reset_kv_cache(&reset).await.expect("reset hook runs");

    (
        uds_server.await.expect("uds server"),
        tcp_server.await.expect("tcp server"),
    )
}

#[test]
fn reset_kv_cache_hook_dials_the_authored_uds_path_and_never_tcp() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("build runtime");
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let (uds_head, tcp_head) = run_reset_hook(true).await;

        assert!(
            uds_head
                .as_deref()
                .is_some_and(|head| head.starts_with("POST /reset_prefix_cache")),
            "the reset POST must arrive on the authored socket: {uds_head:?}"
        );
        assert!(
            tcp_head.is_none(),
            "the reset POST must not dial TCP to the URL host: {tcp_head:?}"
        );
    });
}

/// The control: with no `uds_path` the same hook dials the URL host over TCP,
/// so the assertion above is a real discriminator and not an inert listener.
#[test]
fn reset_kv_cache_hook_without_a_uds_path_dials_tcp() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("build runtime");
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let (uds_head, tcp_head) = run_reset_hook(false).await;

        assert!(
            tcp_head
                .as_deref()
                .is_some_and(|head| head.starts_with("POST /reset_prefix_cache")),
            "without a uds_path the reset POST dials the URL host: {tcp_head:?}"
        );
        assert!(
            uds_head.is_none(),
            "nothing may dial the socket when none is authored: {uds_head:?}"
        );
    });
}
