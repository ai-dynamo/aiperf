// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Blocking thread-per-connection HTTP engine for the request hot path
//! (`--blocking`).
//!
//! No async runtime at all: Unix uses N `SO_REUSEPORT` accept loops on OS
//! threads, while platforms without `SO_REUSEPORT` use one accept loop. Each
//! accepted connection is handled on its own blocking thread. This is
//! `--plaid`'s I/O model (which reaches the raw transport ceiling) but running
//! the *real* chat/text-completions/embeddings paths — a control point isolating
//! "how much does the async runtime cost?" from "how much does the real
//! per-request work cost?". Request framing/routing is shared with the io_uring
//! engine via [`crate::http_core`]. Implies `--fast` semantics.
//!
//! The first listener resolves `--port 0`; the other accept loops join its bound
//! port. Because the listeners need `SO_REUSEPORT`, two `--blocking` (or
//! `--uring`) instances given the same explicit port, by the same user, both
//! bind it and split its connections rather than the second failing. Use
//! `--port 0` and the announced address to keep instances apart.

use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::Arc;

use axum::Router;
use socket2::{Domain, Protocol, Socket, Type};

use crate::config::MockServerConfig;
use crate::http_core::{
    Head, MAX_REFUSAL_DRAIN_BYTES, MAX_REQUEST_BYTES, bad_request_framing, build_engine_state,
    closes_after, parse_head, request_too_large, route_fast,
};
use crate::state::AppState;

/// Launch blocking accept loops (default = CPU count where `SO_REUSEPORT` is
/// available, otherwise one).
pub fn run(config: &MockServerConfig) -> anyhow::Result<()> {
    let accept_loops = {
        #[cfg(unix)]
        {
            if config.workers > 0 {
                config.workers
            } else {
                num_cpus::get().max(1)
            }
        }
        #[cfg(not(unix))]
        {
            1
        }
    };
    let host: std::net::IpAddr = config
        .host
        .parse()
        .unwrap_or(std::net::IpAddr::V4(std::net::Ipv4Addr::LOCALHOST));
    let addr = std::net::SocketAddr::new(host, config.port);
    let state = build_engine_state(config)?;
    // The real axum Router handles every non-hot endpoint (full fidelity); the
    // hot chat/text/embeddings paths are served by the fast synchronous
    // renderers. Both share the same `AppState`.
    let router = crate::app::build_router(state.clone());

    tracing::info!(
        %addr, accept_loops,
        "Starting AIPerf Mock Server (blocking thread-per-connection engine); \
         fast chat/text/embeddings path + axum fallback for other routes, --fast semantics"
    );

    let listeners = bind_accept_listeners(addr, accept_loops)?;
    let mut handles = Vec::with_capacity(listeners.len());
    for listener in listeners {
        let state = state.clone();
        let router = router.clone();
        handles.push(
            std::thread::Builder::new()
                .name("aiperf-mock-accept".to_owned())
                .spawn(move || accept_loop(listener, state, router))?,
        );
    }
    for h in handles {
        let _ = h.join();
    }
    Ok(())
}

/// Bind every accept loop's listener before any loop starts serving.
///
/// The first bind resolves `--port 0` to the kernel-assigned port, and the
/// remaining `SO_REUSEPORT` listeners join that bound address, so every loop
/// serves one port. With no listener bound the engine fails instead of exiting
/// successfully without serving; a partial start serves on the bound loops and
/// is labelled degraded.
fn bind_accept_listeners(
    addr: std::net::SocketAddr,
    accept_loops: usize,
) -> anyhow::Result<Vec<std::net::TcpListener>> {
    let first = build_reuseport_listener(addr)
        .map_err(|error| anyhow::anyhow!("blocking engine failed to bind {addr}: {error}"))?;
    let bound = first.local_addr()?;
    let mut listeners = Vec::with_capacity(accept_loops);
    listeners.push(first);
    for _ in 1..accept_loops {
        match build_reuseport_listener(bound) {
            Ok(listener) => listeners.push(listener),
            Err(error) => tracing::error!(addr = %bound, "blocking bind failed: {error}"),
        }
    }
    if listeners.len() < accept_loops {
        tracing::warn!(
            started = listeners.len(),
            accept_loops,
            "blocking engine serving on fewer accept loops than requested (degraded start)"
        );
    }
    crate::listener::announce_listening(bound);
    Ok(listeners)
}

/// One accept loop per listener. Unix kernels load-balance new connections
/// across the `SO_REUSEPORT` listeners; other platforms launch one accept loop.
fn accept_loop(listener: std::net::TcpListener, state: Arc<AppState>, router: Router) {
    for stream in listener.incoming() {
        match stream {
            Ok(stream) => {
                let _ = stream.set_nodelay(true);
                let state = state.clone();
                let router = router.clone();
                // Thread exhaustion sheds this connection; the accept loop survives.
                if let Err(error) =
                    std::thread::Builder::new().spawn(move || handle_conn(stream, &state, &router))
                {
                    tracing::warn!(%error, "blocking: dropping connection, no thread to serve it");
                }
            }
            Err(_) => continue,
        }
    }
}

fn build_reuseport_listener(addr: std::net::SocketAddr) -> std::io::Result<std::net::TcpListener> {
    let domain = if addr.is_ipv4() {
        Domain::IPV4
    } else {
        Domain::IPV6
    };
    let socket = Socket::new(domain, Type::STREAM, Some(Protocol::TCP))?;
    socket.set_reuse_address(true)?;
    #[cfg(unix)]
    socket.set_reuse_port(true)?;
    socket.bind(&addr.into())?;
    socket.listen(16384)?;
    Ok(socket.into())
}

fn handle_conn(mut stream: TcpStream, state: &AppState, router: &Router) {
    let mut acc: Vec<u8> = Vec::with_capacity(16384);
    let mut buf = [0u8; 65536];
    loop {
        // Serve every fully-buffered request before blocking on another read.
        loop {
            let head = match parse_head(&acc) {
                Ok(Some(h)) => h,
                Ok(None) => {
                    // The head itself never completed; refuse to buffer without
                    // bound rather than waiting for a terminator the client may
                    // never send.
                    if acc.len() > MAX_REQUEST_BYTES {
                        refuse(&mut stream, &request_too_large(None));
                        return;
                    }
                    break;
                }
                Err(error) => {
                    // Malformed framing is answered, not silently dropped: a
                    // client that sent a duplicate or overflowing header gets a
                    // status and a reason instead of "connection reset by peer".
                    refuse(&mut stream, &bad_request_framing(error.message()));
                    return;
                }
            };
            if head.body_len > MAX_REQUEST_BYTES {
                refuse(&mut stream, &request_too_large(Some(head.body_len)));
                return;
            }
            // The complete head occupies the same buffer as the body. Include
            // it before waiting for an individually in-bound body, and fail
            // closed if the length addition itself overflows.
            let total = match head.head_len.checked_add(head.body_len) {
                Some(total) if total <= MAX_REQUEST_BYTES => total,
                _ => {
                    refuse(&mut stream, &request_too_large(None));
                    return;
                }
            };
            if acc.len() < total {
                break;
            }
            // Hot endpoints take the fast synchronous path; everything else is
            // served by the real axum Router for full fidelity.
            let resp = route_fast(state, &head, &acc)
                .unwrap_or_else(|| axum_fallback(router, &acc[..total], &head));
            let close = closes_after(&head, &resp);
            if stream.write_all(&resp).is_err() || close {
                return;
            }
            acc.drain(..total);
        }
        match stream.read(&mut buf) {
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
fn refuse(stream: &mut TcpStream, response: &[u8]) {
    let _ = stream.write_all(response);
    let _ = stream.flush();
    let _ = stream.shutdown(std::net::Shutdown::Write);
    // Bound the wait: a client that keeps its write half open without sending
    // must not pin this connection thread.
    let deadline = std::time::Instant::now() + std::time::Duration::from_millis(100);
    drain_refusal_bytes(|sink| {
        let remaining = deadline.saturating_duration_since(std::time::Instant::now());
        if remaining.is_zero() {
            return Err(std::io::ErrorKind::TimedOut.into());
        }
        stream.set_read_timeout(Some(remaining))?;
        stream.read(sink)
    });
}

fn drain_refusal_bytes(mut read: impl FnMut(&mut [u8]) -> std::io::Result<usize>) -> usize {
    let mut sink = [0u8; 8192];
    let mut drained = 0usize;
    while drained < MAX_REFUSAL_DRAIN_BYTES {
        let wanted = (MAX_REFUSAL_DRAIN_BYTES - drained).min(sink.len());
        match read(&mut sink[..wanted]) {
            Ok(0) | Err(_) => break,
            Ok(n) => drained += n,
        }
    }
    drained
}

#[cfg(test)]
mod refusal_drain_boundary_tests {
    use super::*;

    #[test]
    fn fragmented_reads_stop_at_the_exact_byte_cap() {
        for first in [1, 7, 8191] {
            let mut emitted = 0;
            let mut last_read = 0;
            let drained = drain_refusal_bytes(|sink| {
                last_read = sink.len();
                let n = if emitted == 0 { first } else { sink.len() };
                emitted += n;
                assert!(emitted <= MAX_REFUSAL_DRAIN_BYTES);
                Ok(n)
            });
            assert_eq!(drained, MAX_REFUSAL_DRAIN_BYTES);
            assert_eq!(emitted, MAX_REFUSAL_DRAIN_BYTES);
            assert_eq!(last_read, 8192 - first);
        }
    }
}

thread_local! {
    /// One current-thread Tokio runtime per connection thread, built lazily on
    /// the first non-hot request so connections that only hit the fast path
    /// never create a runtime. A build failure (the OS refusing the runtime's
    /// I/O driver or timer resources) is kept so every fallback request on
    /// this connection answers `500` instead of killing the connection thread.
    static FALLBACK_RT: std::io::Result<tokio::runtime::Runtime> =
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .inspect_err(|error| {
                tracing::error!(%error, "cannot build the fallback Tokio runtime for this connection");
            });
}

/// Drive one request through the real axum `Router` and serialize its response
/// to HTTP/1.1 bytes. Used for every endpoint the fast path does not serve.
fn axum_fallback(router: &Router, raw: &[u8], head: &Head) -> Vec<u8> {
    use tower::ServiceExt;

    let mut headers = [httparse::EMPTY_HEADER; 96];
    let mut parsed = httparse::Request::new(&mut headers);
    if parsed.parse(raw).is_err() {
        return crate::http_core::http_response(
            "400 Bad Request",
            "text/plain",
            b"",
            head.keep_alive,
        );
    }
    let method = parsed.method.unwrap_or("GET");
    let path = parsed.path.unwrap_or("/");
    let body = raw[head.head_len..head.head_len + head.body_len].to_vec();
    let mut builder = http::Request::builder().method(method).uri(path);
    for h in parsed.headers.iter() {
        if !h.name.is_empty() {
            builder = builder.header(h.name, h.value);
        }
    }
    let request = match builder.body(axum::body::Body::from(body)) {
        Ok(r) => r,
        Err(_) => {
            return crate::http_core::http_response(
                "400 Bad Request",
                "text/plain",
                b"",
                head.keep_alive,
            );
        }
    };

    FALLBACK_RT.with(|rt| {
        let rt = match rt {
            Ok(rt) => rt,
            // The initializer logged the failure once; each request still answers 500.
            Err(_) => {
                return crate::http_core::http_response(
                    "500 Internal Server Error",
                    "text/plain",
                    b"",
                    head.keep_alive,
                );
            }
        };
        rt.block_on(async move {
            let response = match router.clone().oneshot(request).await {
                Ok(r) => r,
                Err(_) => {
                    return crate::http_core::http_response(
                        "500 Internal Server Error",
                        "text/plain",
                        b"",
                        head.keep_alive,
                    );
                }
            };
            let status = response.status();
            let (parts, body) = response.into_parts();
            let bytes = axum::body::to_bytes(body, usize::MAX)
                .await
                .unwrap_or_default();

            let mut out = Vec::with_capacity(bytes.len() + 256);
            out.extend_from_slice(b"HTTP/1.1 ");
            out.extend_from_slice(status.as_str().as_bytes());
            out.push(b' ');
            out.extend_from_slice(status.canonical_reason().unwrap_or("").as_bytes());
            out.extend_from_slice(b"\r\n");
            for (name, value) in parts.headers.iter() {
                // Re-frame with our own Content-Length/Connection; collecting the
                // body converts any chunked/streaming transfer to fixed length.
                if name == http::header::CONTENT_LENGTH
                    || name == http::header::TRANSFER_ENCODING
                    || name == http::header::CONNECTION
                {
                    continue;
                }
                out.extend_from_slice(name.as_str().as_bytes());
                out.extend_from_slice(b": ");
                out.extend_from_slice(value.as_bytes());
                out.extend_from_slice(b"\r\n");
            }
            out.extend_from_slice(b"Content-Length: ");
            out.extend_from_slice(bytes.len().to_string().as_bytes());
            out.extend_from_slice(b"\r\nConnection: ");
            out.extend_from_slice(if head.keep_alive {
                b"keep-alive"
            } else {
                b"close"
            });
            out.extend_from_slice(b"\r\n\r\n");
            out.extend_from_slice(&bytes);
            out
        })
    })
}
