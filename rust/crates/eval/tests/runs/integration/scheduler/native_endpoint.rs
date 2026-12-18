// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Actual socket negative control for the native SSE fixture.

use super::scheduler::native_endpoint_fixture::score_endpoint;

/// Negative control for the server handle's failure propagation: a panicking
/// connection handler (here: invalid UTF-8 in the request headers) must
/// surface as a `JoinError` panic on the server task within the shared bound,
/// not vanish into the connection JoinSet while the suite keeps awaiting it.
#[tokio::test(flavor = "current_thread")]
async fn malformed_connection_failure_propagates_through_the_server_handle() {
    use tokio::io::AsyncWriteExt;
    let (url, server) = score_endpoint(None).await;
    let address = url
        .strip_prefix("http://")
        .and_then(|url| url.strip_suffix("/v1"))
        .expect("socket address");
    let mut socket = tokio::net::TcpStream::connect(address)
        .await
        .expect("connect");
    socket
        .write_all(b"\xff\xff\r\n\r\n")
        .await
        .expect("write malformed headers");
    let failure = tokio::time::timeout(std::time::Duration::from_secs(10), server)
        .await
        .expect("server surfaces the failed connection within the bound");
    let error = failure.expect_err("malformed request must fail the server task");
    assert!(error.is_panic(), "expected the handler panic, got {error}");
}
