// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Real listener/upgrade witnesses with deterministic backpressure and setup control.

use super::*;
use std::{
    io,
    pin::Pin,
    sync::atomic::{AtomicUsize, Ordering},
    task::{Context, Poll},
};
use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};

struct WriteGate {
    remaining: AtomicUsize,
    writer: futures::task::AtomicWaker,
    blocked: tokio::sync::Notify,
}

impl WriteGate {
    fn new(remaining: usize) -> Arc<Self> {
        Arc::new(Self {
            remaining: AtomicUsize::new(remaining),
            writer: futures::task::AtomicWaker::new(),
            blocked: tokio::sync::Notify::new(),
        })
    }

    fn allow(&self, bytes: usize) {
        self.remaining.store(bytes, Ordering::SeqCst);
        self.writer.wake();
    }

    async fn wait_blocked(&self) {
        loop {
            self.blocked.notified().await;
            if self.remaining.load(Ordering::SeqCst) == 0 {
                break;
            }
        }
    }
}

struct GatedSocket {
    inner: tokio::net::TcpStream,
    gate: Arc<WriteGate>,
}

impl AsyncRead for GatedSocket {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buffer: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_read(cx, buffer)
    }
}

impl AsyncWrite for GatedSocket {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        bytes: &[u8],
    ) -> Poll<io::Result<usize>> {
        self.gate.writer.register(cx.waker());
        let available = self.gate.remaining.load(Ordering::SeqCst);
        if available == 0 {
            self.gate.blocked.notify_one();
            return Poll::Pending;
        }
        let count = bytes.len().min(available);
        let result = Pin::new(&mut self.inner).poll_write(cx, &bytes[..count]);
        if let Poll::Ready(Ok(written)) = result {
            self.gate.remaining.fetch_sub(written, Ordering::SeqCst);
        }
        result
    }
    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_flush(cx)
    }
    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_shutdown(cx)
    }
}

async fn gated_server(gate: Arc<WriteGate>) -> (u16, tokio::task::JoinHandle<Result<()>>) {
    let listener = tokio::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0))
        .await
        .unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = tokio::spawn(serve_role_listener_io(
        listener,
        "results-server",
        Some(500),
        role_server_test_limits(),
        move |inner| GatedSocket {
            inner,
            gate: gate.clone(),
        },
    ));
    (port, server)
}

#[tokio::test]
async fn role_server_pending_upstream_setup_is_bounded_and_preserves_early_subscriptions() {
    use futures::{SinkExt, StreamExt};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio_tungstenite::tungstenite::Message;

    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::role_server_pending_upstream_setup_is_bounded_and_preserves_early_subscriptions"
        ),
        &[],
    ) {
        return;
    }
    for completes in [false, true] {
        let listener = tokio::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0))
            .await
            .unwrap();
        let upstream_port = listener.local_addr().unwrap().port();
        let (started_tx, started_rx) = tokio::sync::oneshot::channel();
        let resume = Arc::new(tokio::sync::Notify::new());
        let upstream_resume = resume.clone();
        let upstream = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            // Acknowledge the actual handshake, not a scheduler delay. Peeking
            // leaves it intact for the successful delayed-upgrade control.
            let mut header = [0_u8; 16 * 1024];
            let header_len = loop {
                let count = stream.peek(&mut header).await.unwrap();
                assert!(count > 0 && count < header.len());
                if let Some(end) = header[..count].windows(4).position(|w| w == b"\r\n\r\n") {
                    break end + 4;
                }
                tokio::task::yield_now().await;
            };
            if completes {
                started_tx.send(()).unwrap();
                upstream_resume.notified().await;
                let mut socket = tokio_tungstenite::accept_async(stream).await.unwrap();
                let subscription = socket.next().await.unwrap().unwrap();
                assert_eq!(
                    subscription,
                    Message::Text("subscribe-before-upstream".into())
                );
                socket.send(subscription).await.unwrap();
                while let Some(frame) = socket.next().await {
                    if frame.is_err() || frame.is_ok_and(|frame| frame.is_close()) {
                        break;
                    }
                }
            } else {
                stream.read_exact(&mut header[..header_len]).await.unwrap();
                started_tx.send(()).unwrap();
                // Establishment expiry must drop the upstream TCP owner too.
                let mut byte = [0];
                assert_eq!(stream.read(&mut byte).await.unwrap(), 0);
            }
        });
        *TEST_CONTROLLER_JOB
            .get_or_init(|| Mutex::new(None))
            .lock()
            .unwrap() = Some(serde_json::json!({
            "status": {"jobSetName": "bench-set", "runEpoch": "1777472025"}
        }));
        *TEST_CONTROLLER_ENDPOINT
            .get_or_init(|| Mutex::new(None))
            .lock()
            .unwrap() = Some(format!("127.0.0.1:{upstream_port}"));
        let (port, server) = spawn_role_server(role_server_test_limits()).await;
        let (mut socket, response) = role_test_watchdog(tokio_tungstenite::connect_async(format!(
            "ws://127.0.0.1:{port}/api/v1/jobs/bench-ns/bench/ws"
        )))
        .await
        .unwrap();
        assert_eq!(response.status(), StatusCode::SWITCHING_PROTOCOLS);
        role_test_watchdog(started_rx).await.unwrap();
        if completes {
            socket
                .send(Message::Text("subscribe-before-upstream".into()))
                .await
                .unwrap();
            resume.notify_one();
            assert_eq!(
                role_test_watchdog(socket.next()).await.unwrap().unwrap(),
                Message::Text("subscribe-before-upstream".into())
            );
            socket.close(None).await.unwrap();
            drop(socket);
        } else {
            drop(socket);
            // Disconnection during setup does not discard early frames or
            // release capacity prematurely. Recovery is finite, not immediate.
            let mut excess = tokio::net::TcpStream::connect((std::net::Ipv4Addr::LOCALHOST, port))
                .await
                .unwrap();
            let _ = excess
                .write_all(b"GET /healthz HTTP/1.1\r\nHost: localhost\r\n\r\n")
                .await;
            assert_role_connection_refused(
                role_test_watchdog(read_raw_role_response(&mut excess)).await,
            );
            tokio::time::pause();
            tokio::time::advance(ROLE_REQUEST_TIMEOUT + Duration::from_secs(1)).await;
            tokio::time::resume();
        }
        assert_role_slot_available(port).await;
        role_test_watchdog(upstream).await.unwrap();
        server.abort();
    }
}

#[derive(Clone)]
struct LogCapture(Arc<Mutex<Vec<u8>>>);

impl io::Write for LogCapture {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn capture_debug() -> Arc<Mutex<Vec<u8>>> {
    let bytes = Arc::new(Mutex::new(Vec::new()));
    let writer = LogCapture(bytes.clone());
    let subscriber = tracing_subscriber::fmt()
        .without_time()
        .with_ansi(false)
        .with_max_level(tracing::Level::DEBUG)
        .with_writer(move || writer.clone())
        .finish();
    // Every caller runs alone in its isolated child, including global tracing.
    tracing::subscriber::set_global_default(subscriber).unwrap();
    bytes
}

#[tokio::test]
async fn role_server_blocked_http_write_times_out_logs_and_releases_the_general_slot() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::role_server_blocked_http_write_times_out_logs_and_releases_the_general_slot"
        ),
        &[],
    ) {
        return;
    }
    let logs = capture_debug();
    let gate = WriteGate::new(0);
    let (port, server) = gated_server(gate.clone()).await;
    let mut client = tokio::net::TcpStream::connect((std::net::Ipv4Addr::LOCALHOST, port))
        .await
        .unwrap();
    tokio::io::AsyncWriteExt::write_all(
        &mut client,
        b"GET /healthz HTTP/1.1\r\nHost: localhost\r\n\r\n",
    )
    .await
    .unwrap();
    role_test_watchdog(gate.wait_blocked()).await;
    tokio::time::pause();
    tokio::time::advance(Duration::from_secs(61)).await;
    tokio::time::resume();
    assert_role_connection_refused(role_test_watchdog(read_raw_role_response(&mut client)).await);
    gate.allow(usize::MAX);
    assert_role_slot_available(port).await;
    let text = String::from_utf8(logs.lock().unwrap().clone()).unwrap();
    assert!(
        text.contains("role socket write progress deadline elapsed"),
        "{text}"
    );
    server.abort();
}

#[tokio::test]
async fn role_server_archive_progress_spans_multiple_write_windows_with_exact_bytes_and_eof() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::role_server_archive_progress_spans_multiple_write_windows_with_exact_bytes_and_eof"
        ),
        &[],
    ) {
        return;
    }
    let temporary = tempfile::tempdir().unwrap();
    let run = temporary.path().join("bench-ns/bench/1777472025");
    std::fs::create_dir_all(&run).unwrap();
    std::fs::write(run.join(READY_MARKER), "{}").unwrap();
    let expected = format!("{{\"payload\":\"{}\"}}", "aiperf-data-".repeat(100_000)).into_bytes();
    std::fs::write(run.join("profile_export.json"), &expected).unwrap();
    // SAFETY: this exact test runs alone in its isolated child process.
    unsafe {
        std::env::set_var("AIPERF_RESULTS_DIR", temporary.path());
    }
    let gate = WriteGate::new(128 * 1024);
    let (port, server) = gated_server(gate.clone()).await;
    let response = role_test_watchdog(reqwest::Client::builder().no_proxy().build().unwrap()
        .get(format!("http://127.0.0.1:{port}/api/v1/results/bench-ns/bench/runs/1777472025/profile_export.json"))
        .header(hyper::header::ACCEPT_ENCODING, "identity").send()).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let read = tokio::spawn(async move { response.bytes().await });
    for step in 0..4 {
        role_test_watchdog(gate.wait_blocked()).await;
        tokio::time::pause();
        tokio::time::advance(Duration::from_secs(45)).await;
        tokio::time::resume();
        // Progressing downloads can span multiple write-stall windows.
        gate.allow(if step == 3 { usize::MAX } else { 128 * 1024 });
    }
    let actual = role_test_watchdog(read).await.unwrap().unwrap();
    assert_eq!(actual.as_ref(), expected.as_slice());
    assert_role_slot_available(port).await;
    server.abort();
}

#[tokio::test]
async fn role_server_upgraded_blocked_write_times_out_and_releases_the_general_slot() {
    use futures::{SinkExt, StreamExt};
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::role_server_upgraded_blocked_write_times_out_and_releases_the_general_slot"
        ),
        &[],
    ) {
        return;
    }
    let logs = capture_debug();
    let listener = tokio::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0))
        .await
        .unwrap();
    let upstream_port = listener.local_addr().unwrap().port();
    let send = Arc::new(tokio::sync::Notify::new());
    let upstream_send = send.clone();
    let upstream = tokio::spawn(async move {
        let (stream, _) = listener.accept().await.unwrap();
        let mut socket = tokio_tungstenite::accept_async(stream).await.unwrap();
        upstream_send.notified().await;
        socket
            .send(tokio_tungstenite::tungstenite::Message::Text(
                "blocked-frame".into(),
            ))
            .await
            .unwrap();
        while let Some(frame) = socket.next().await {
            if frame.is_err() {
                break;
            }
        }
    });
    *TEST_CONTROLLER_JOB
        .get_or_init(|| Mutex::new(None))
        .lock()
        .unwrap() = Some(serde_json::json!({
        "status": {"jobSetName": "bench-set", "runEpoch": "1777472025"}
    }));
    *TEST_CONTROLLER_ENDPOINT
        .get_or_init(|| Mutex::new(None))
        .lock()
        .unwrap() = Some(format!("127.0.0.1:{upstream_port}"));
    let gate = WriteGate::new(usize::MAX);
    let (port, server) = gated_server(gate.clone()).await;
    let (mut socket, response) = role_test_watchdog(tokio_tungstenite::connect_async(format!(
        "ws://127.0.0.1:{port}/api/v1/jobs/bench-ns/bench/ws"
    )))
    .await
    .unwrap();
    assert_eq!(response.status(), StatusCode::SWITCHING_PROTOCOLS);
    gate.allow(0);
    send.notify_one();
    role_test_watchdog(gate.wait_blocked()).await;
    tokio::time::pause();
    tokio::time::advance(Duration::from_secs(61)).await;
    tokio::time::resume();
    match role_test_watchdog(socket.next()).await {
        None | Some(Err(_)) | Some(Ok(tokio_tungstenite::tungstenite::Message::Close(_))) => {}
        other => panic!("blocked upgraded write must close the connection: {other:?}"),
    }
    gate.allow(usize::MAX);
    assert_role_slot_available(port).await;
    let text = String::from_utf8(logs.lock().unwrap().clone()).unwrap();
    assert!(
        text.contains("role socket write progress deadline elapsed"),
        "{text}"
    );
    server.abort();
    upstream.abort();
}
