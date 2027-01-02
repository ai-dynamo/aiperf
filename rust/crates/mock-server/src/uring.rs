// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! io_uring thread-per-core HTTP engine for the request hot path (`--uring`).
//!
//! One monoio io_uring runtime per core, each with its own `SO_REUSEPORT`
//! listener, running the real chat/text-completions/embeddings paths with no
//! cross-core scheduling. Request framing/routing is shared with the blocking
//! engine via [`crate::http_core`]. Implies `--fast` semantics. See `http_core`
//! for the served routes.
//!
//! The first core to bind resolves `--port 0`; later cores join its bound port.
//! Because the per-core listeners need `SO_REUSEPORT`, two `--uring` (or
//! `--blocking`) instances given the same explicit port, by the same user, both
//! bind it and split its connections rather than the second failing. Use
//! `--port 0` and the announced address to keep instances apart.

use std::sync::Arc;

use monoio::io::{
    AsyncReadRent, AsyncWriteRent, AsyncWriteRentExt, CancelableAsyncReadRent, Canceller,
};
use monoio::net::{ListenerOpts, TcpListener, TcpStream};

use crate::config::MockServerConfig;
use crate::http_core::{
    MAX_REFUSAL_DRAIN_BYTES, MAX_REQUEST_BYTES, bad_request_framing, build_engine_state,
    closes_after, parse_head, request_too_large, route_fast, route_minimal,
};
use crate::state::AppState;

/// Launch one io_uring runtime per core, each serving the shared `AppState`.
pub fn run(config: &MockServerConfig) -> anyhow::Result<()> {
    let cores = if config.workers > 0 {
        config.workers
    } else {
        num_cpus::get().max(1)
    };
    let host = config.host.clone();
    let port = config.port;
    let state = build_engine_state(config)?;

    tracing::info!(
        %host, port, cores,
        "Starting AIPerf Mock Server (io_uring engine); fast chat/text/embeddings path, --fast semantics"
    );

    // Cores start one at a time so the first successful bind resolves
    // `--port 0`; every later core joins that bound port with `SO_REUSEPORT`
    // instead of drawing its own ephemeral port. Each core reports once: its
    // bound address, or `None` when its runtime or bind failed. A core whose
    // thread died without reporting (sender dropped) counts as failed.
    let mut port = port;
    let mut bound: Option<std::net::SocketAddr> = None;
    let mut started = 0usize;
    let mut handles = Vec::with_capacity(cores);
    for _ in 0..cores {
        let state = state.clone();
        let host = host.clone();
        let (start_tx, start_rx) = std::sync::mpsc::channel::<Option<std::net::SocketAddr>>();
        handles.push(
            std::thread::Builder::new()
                .name("aiperf-mock-uring".to_owned())
                .spawn(move || {
                    // Like a failed bind in `serve`, a core whose io_uring
                    // runtime cannot be built logs and stops; the other
                    // cores keep serving.
                    let mut rt = match monoio::RuntimeBuilder::<monoio::IoUringDriver>::new()
                        .with_entries(4096)
                        .enable_timer()
                        .build()
                    {
                        Ok(rt) => rt,
                        Err(error) => {
                            tracing::error!(%error, "io_uring runtime build failed");
                            let _ = start_tx.send(None);
                            return;
                        }
                    };
                    rt.block_on(serve(host, port, state, start_tx));
                })?,
        );
        if let Ok(Some(addr)) = start_rx.recv() {
            started += 1;
            port = addr.port();
            bound.get_or_insert(addr);
        }
    }
    summarize_start(started, cores)?;
    if let Some(addr) = bound {
        crate::listener::announce_listening(addr);
    }
    for h in handles {
        let _ = h.join();
    }
    Ok(())
}

/// Label a degraded start and fail when no core is serving.
fn summarize_start(started: usize, cores: usize) -> anyhow::Result<()> {
    if started == 0 {
        anyhow::bail!("io_uring engine failed to start on all {cores} cores");
    }
    if started < cores {
        tracing::warn!(
            started,
            cores,
            "io_uring serving on {started} of {cores} cores (degraded start)"
        );
    }
    Ok(())
}

async fn serve(
    host: String,
    port: u16,
    state: Arc<AppState>,
    start_tx: std::sync::mpsc::Sender<Option<std::net::SocketAddr>>,
) {
    let addr = format!("{host}:{port}");
    let opts = ListenerOpts::default().reuse_port(true).reuse_addr(true);
    let listener = match TcpListener::bind_with_config(addr.as_str(), &opts) {
        Ok(l) => l,
        Err(e) => {
            tracing::error!(%addr, "io_uring bind failed: {e}");
            let _ = start_tx.send(None);
            return;
        }
    };
    // A core that cannot name its bound address cannot tell later cores which
    // port to join, so it stops rather than serving an unannounced port.
    let local = match listener.local_addr() {
        Ok(local) => local,
        Err(e) => {
            tracing::error!(%addr, "io_uring bound address unavailable: {e}");
            let _ = start_tx.send(None);
            return;
        }
    };
    let _ = start_tx.send(Some(local));
    drop(start_tx);
    loop {
        match listener.accept().await {
            Ok((stream, _)) => {
                let _ = stream.set_nodelay(true);
                monoio::spawn(handle_conn(stream, state.clone()));
            }
            Err(_) => continue,
        }
    }
}

async fn handle_conn(mut stream: TcpStream, state: Arc<AppState>) {
    let mut acc: Vec<u8> = Vec::with_capacity(16384);
    let mut buf: Vec<u8> = vec![0u8; 65536];
    loop {
        loop {
            let head = match parse_head(&acc) {
                Ok(Some(h)) => h,
                Ok(None) => {
                    // The head itself never completed; refuse to buffer without
                    // bound rather than waiting for a terminator the client may
                    // never send.
                    if acc.len() > MAX_REQUEST_BYTES {
                        refuse(&mut stream, request_too_large(None)).await;
                        return;
                    }
                    break;
                }
                Err(error) => {
                    // Malformed framing is answered, not silently dropped: a
                    // client that sent a duplicate or overflowing header gets a
                    // status and a reason instead of "connection reset by peer".
                    refuse(&mut stream, bad_request_framing(error.message())).await;
                    return;
                }
            };
            if head.body_len > MAX_REQUEST_BYTES {
                refuse(&mut stream, request_too_large(Some(head.body_len))).await;
                return;
            }
            // The complete head occupies the same buffer as the body. Include
            // it before waiting for an individually in-bound body, and fail
            // closed if the length addition itself overflows.
            let total = match head.head_len.checked_add(head.body_len) {
                Some(total) if total <= MAX_REQUEST_BYTES => total,
                _ => {
                    refuse(&mut stream, request_too_large(None)).await;
                    return;
                }
            };
            if acc.len() < total {
                break;
            }
            let resp = route_fast(&state, &head, &acc)
                .unwrap_or_else(|| route_minimal(&state, &head, &acc));
            let close = closes_after(&head, &resp);
            let (wres, _) = stream.write_all(resp).await;
            if wres.is_err() || close {
                return;
            }
            acc.drain(..total);
        }
        let (res, b) = stream.read(buf).await;
        buf = b;
        match res {
            Ok(0) => return,
            Ok(n) => acc.extend_from_slice(&buf[..n]),
            Err(_) => return,
        }
    }
}

/// Best-effort delivery of a refusal, then close.
///
/// The refused request was never buffered, so the client may still be sending
/// it. Writing the response and closing immediately can make the kernel answer
/// those unread bytes with `RST`, discarding the response before the client
/// reads it; half-close the write side and drain a bounded amount so the status
/// usually arrives. A client that keeps sending past [`MAX_REFUSAL_DRAIN_BYTES`]
/// is still closed, so this is best-effort rather than a delivery guarantee.
async fn refuse(stream: &mut TcpStream, response: Vec<u8>) {
    let _ = stream.write_all(response).await;
    let _ = stream.shutdown().await;
    let canceller = Canceller::new();
    let cancel_handle = canceller.handle();
    let mut drain = std::pin::pin!(drain_refusal_bytes(stream, cancel_handle));
    // Keep the read future alive until cancellation completes: dropping an
    // io_uring read alone can leave its operation holding the socket and buffer.
    if monoio::time::timeout(std::time::Duration::from_millis(100), drain.as_mut())
        .await
        .is_err()
    {
        let _ = canceller.cancel();
        drain.await;
    }
}

async fn drain_refusal_bytes<R: CancelableAsyncReadRent>(
    stream: &mut R,
    cancel_handle: monoio::io::CancelHandle,
) -> usize {
    use monoio::buf::IoBufMut;

    let mut sink = vec![0u8; 8192];
    let mut drained = 0usize;
    while drained < MAX_REFUSAL_DRAIN_BYTES {
        let wanted = (MAX_REFUSAL_DRAIN_BYTES - drained).min(8192);
        let (res, buf) = stream
            .cancelable_read(sink.slice_mut(..wanted), cancel_handle.clone())
            .await;
        sink = buf.into_inner();
        match res {
            Ok(0) | Err(_) => break,
            Ok(n) => drained += n,
        }
    }
    drained
}

#[cfg(test)]
#[path = "uring_drain_tests.rs"]
mod refusal_drain_boundary_tests;

#[cfg(test)]
mod tests {
    use super::summarize_start;

    #[test]
    fn all_cores_failing_is_an_error() {
        let error = summarize_start(0, 4).expect_err("no core started");
        assert!(error.to_string().contains("all 4 cores"), "{error}");
    }

    #[test]
    fn partial_and_full_starts_are_ok() {
        assert!(summarize_start(3, 4).is_ok());
        assert!(summarize_start(4, 4).is_ok());
    }
}
