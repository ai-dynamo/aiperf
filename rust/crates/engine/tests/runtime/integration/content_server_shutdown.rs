// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Live connection-drain bound for the run-owned content server.
//!
//! A stalled reader cannot block shutdown past the drain bound, and the server
//! aborts its connection instead of letting it finish. Media-record accounting
//! for the same aborted transfer is covered where the production drain and
//! finalization live (`runtime::execute::sidecars` tests), so it drives the real
//! `run_media_drain` and `finalize_media_metrics` rather than a local copy.

use std::io::Read;
use std::time::Duration;

use aiperf_engine::content_server::{
    ContentServerConfig, ContentServerError, ContentServerFactory, NativeContentServerFactory,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

/// Open a loopback connection whose receive buffer is small enough that a large
/// response cannot fit in kernel buffers. Without this a tuned host could
/// buffer the whole body and the server would legitimately finish the transfer.
async fn connect_with_small_receive_buffer(address: std::net::SocketAddr) -> tokio::net::TcpStream {
    let socket = tokio::net::TcpSocket::new_v4().unwrap();
    socket.set_recv_buffer_size(4096).unwrap();
    socket.connect(address).await.unwrap()
}

/// Read the response head, leaving the body unread so the response stays active.
async fn read_response_head(stream: &mut tokio::net::TcpStream) -> usize {
    let mut response_head = Vec::new();
    let mut chunk = [0_u8; 4096];
    while !response_head.windows(4).any(|window| window == b"\r\n\r\n") {
        let read = stream.read(&mut chunk).await.unwrap();
        assert!(read > 0, "server closed before writing response headers");
        response_head.extend_from_slice(&chunk[..read]);
        assert!(
            response_head.len() <= 64 * 1024,
            "response headers grew unbounded"
        );
    }
    assert!(response_head.starts_with(b"HTTP/1.1 200 OK"));
    let header_end = response_head
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .unwrap()
        + 4;
    response_head.len() - header_end
}

/// Drain whatever the kernel already accepted after the server aborts the
/// connection. Uses a blocking read with a real read timeout so the paused
/// runtime's virtual clock cannot skip past the wait while data is in flight.
fn drain_accepted_bytes(stream: tokio::net::TcpStream, received: usize) -> usize {
    let mut std_stream = stream.into_std().unwrap();
    // `into_std` preserves Tokio's nonblocking mode. Make this a real blocking
    // read so WouldBlock cannot masquerade as EOF and make the partial-byte
    // assertion pass without proving the connection was aborted.
    std_stream.set_nonblocking(false).unwrap();
    std_stream
        .set_read_timeout(Some(Duration::from_secs(1)))
        .unwrap();
    let mut received = received;
    let mut chunk = [0_u8; 64 * 1024];
    loop {
        match std_stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(read) => received += read,
            Err(error)
                if matches!(
                    error.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) =>
            {
                // An aborted connection reaches EOF promptly; a timeout here
                // means nothing more is coming.
                break;
            }
            Err(_) => break,
        }
    }
    received
}

#[tokio::test(start_paused = true)]
async fn stalled_reader_cannot_block_shutdown_past_the_drain_bound() {
    let directory = tempfile::tempdir().unwrap();
    // Enough unread bytes to fill loopback socket buffers and leave the response active.
    std::fs::write(
        directory.path().join("stalled.bin"),
        vec![0x5a; 16 * 1024 * 1024],
    )
    .unwrap();
    let mut server = NativeContentServerFactory::default()
        .start(ContentServerConfig {
            host: "127.0.0.1".into(),
            port: 0,
            content_dir: Some(directory.path().to_owned()),
            max_tracked_records: 8,
            record_sink: None,
        })
        .await
        .unwrap();

    let mut stream = connect_with_small_receive_buffer(server.local_addr()).await;
    stream
        .write_all(
            b"GET /content/stalled.bin HTTP/1.1\r\nHost: localhost\r\nConnection: keep-alive\r\n\r\n",
        )
        .await
        .unwrap();
    let mut received_body_bytes = read_response_head(&mut stream).await;

    // Keep `stream` open but consume no response body. The paused runtime advances
    // directly to the server's drain deadline; the outer deadline fails a regression
    // instead of hanging the test process.
    let started = tokio::time::Instant::now();
    let result = tokio::time::timeout(Duration::from_secs(10), server.shutdown())
        .await
        .expect("content-server shutdown exceeded its test watchdog");
    let elapsed = started.elapsed();
    let error = result.expect_err("a stalled response must report degraded shutdown");
    assert!(matches!(
        error,
        ContentServerError::ShutdownTimeout { timeout }
            if timeout == Duration::from_secs(5)
    ));
    assert!(
        elapsed >= Duration::from_secs(5),
        "shutdown returned before allowing the five-second drain ({elapsed:?})"
    );
    assert!(!server.status().enabled);

    // Drain only what the kernel already accepted. A detached connection would
    // finish the file instead of being aborted with its owning serve task.
    received_body_bytes =
        tokio::task::spawn_blocking(move || drain_accepted_bytes(stream, received_body_bytes))
            .await
            .unwrap();
    assert!(
        received_body_bytes > 0,
        "the fixture must transfer a real prefix before shutdown"
    );
    assert!(
        received_body_bytes < 16 * 1024 * 1024,
        "shutdown allowed the detached response to finish instead of aborting it"
    );
    let record = server
        .request_snapshot()
        .records
        .into_iter()
        .find(|record| record.path == "/content/stalled.bin")
        .expect("the aborted response retains its terminal record");
    assert!(
        record.error.is_some(),
        "a finished transfer would not carry an abort error: {record:?}"
    );
}
