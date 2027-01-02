// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared TCP listener construction.
//!
//! HTTP, gRPC, and the process balancer share socket tuning here.

use std::net::SocketAddr;

use socket2::{Domain, Protocol, Socket, Type};

/// Listen backlog. Large enough that a C10K burst of SYNs doesn't get dropped;
/// the kernel silently clamps to `/proc/sys/net/core/somaxconn` (4096 on modern
/// Linux).
pub const LISTEN_BACKLOG: i32 = 16_384;

/// Announce the TCP address an HTTP engine actually bound.
///
/// Every engine logs this once its listener is bound, with the kernel-assigned
/// port when started with `--port 0`. `pid` identifies the announcing process:
/// the multi-process balancer's backends inherit its output and announce their
/// own loopback listeners, and `SO_REUSEPORT` (always set by the
/// `--uring`/`--blocking` engines, and by the default engine under
/// `--reuse-port`) lets an unrelated instance share a fixed port, so a caller
/// that spawned this process matches on its own pid rather than on whichever
/// address appears first.
///
/// The announcement is part of the startup contract, so a log level above
/// INFO does not suppress it: it is then written as a plain stdout line of the
/// same shape.
pub fn announce_listening(addr: SocketAddr) {
    use std::io::Write;

    let pid = std::process::id();
    if tracing::enabled!(tracing::Level::INFO) {
        tracing::info!(addr = %addr, pid, "Listening");
    } else {
        let _ = writeln!(std::io::stdout().lock(), "Listening addr={addr} pid={pid}");
    }
}

/// The bound address in process `pid`'s own [`announce_listening`] line.
///
/// ANSI styling (forced color) is ignored. A line from any other process, any
/// other listener's log line, or an address still showing port 0 yields `None`.
pub fn parse_listening_announcement(line: &str, pid: u32) -> Option<SocketAddr> {
    let plain = strip_ansi(line);
    let mut tokens = plain.split_whitespace();
    if !tokens.clone().any(|token| token == "Listening") {
        return None;
    }
    let own_pid = format!("pid={pid}");
    if !tokens.clone().any(|token| token == own_pid) {
        return None;
    }
    let addr: SocketAddr = tokens
        .find_map(|token| token.strip_prefix("addr="))?
        .parse()
        .ok()?;
    (addr.port() != 0).then_some(addr)
}

/// Remove ANSI CSI escape sequences (`ESC [ ... final-byte`).
fn strip_ansi(line: &str) -> String {
    let mut plain = String::with_capacity(line.len());
    let mut chars = line.chars();
    while let Some(c) = chars.next() {
        if c != '\u{1b}' {
            plain.push(c);
            continue;
        }
        if chars.next() == Some('[') {
            for c in chars.by_ref() {
                if ('@'..='~').contains(&c) {
                    break;
                }
            }
        }
    }
    plain
}

/// Build a non-blocking TCP listener with a deep backlog.
///
/// `SO_REUSEPORT` is set only when `reuse_port` is true (`--reuse-port`).
/// Every caller binds one listener per process, so within a process it would
/// distribute nothing. Its effect is to let further processes of the same user
/// bind the same port, each also with `SO_REUSEPORT`, and have the kernel spread
/// accepted connections across them: the multi-process topology `--reuse-port`
/// exists to reproduce. Without it a second bind of an occupied port fails with
/// `EADDRINUSE` instead of silently taking part of the first server's
/// connections, which is why it is off by default.
///
/// `--reuse-port` is supported on Linux only, the one platform whose
/// `SO_REUSEPORT` balances accepts across processes. Because it is an explicit
/// request, it fails loudly rather than best-effort: elsewhere, or if the
/// kernel refuses the option, building the listener returns an error instead
/// of starting a server that would not share its port as asked.
///
/// `SO_REUSEADDR` is set on unix only, where it merely permits rebinding past
/// `TIME_WAIT`. On Windows it would let a second process bind the occupied
/// port, so it is left unset there and Windows' default exclusive bind keeps
/// the same `EADDRINUSE` guarantee.
pub fn build_listener(
    addr: SocketAddr,
    reuse_port: bool,
) -> anyhow::Result<tokio::net::TcpListener> {
    #[cfg(not(target_os = "linux"))]
    anyhow::ensure!(!reuse_port, "--reuse-port is supported on Linux only");
    let domain = if addr.is_ipv4() {
        Domain::IPV4
    } else {
        Domain::IPV6
    };
    let socket = Socket::new(domain, Type::STREAM, Some(Protocol::TCP))?;
    socket.set_nonblocking(true)?;
    #[cfg(not(windows))]
    socket.set_reuse_address(true)?;
    #[cfg(target_os = "linux")]
    if reuse_port {
        use anyhow::Context;
        socket
            .set_reuse_port(true)
            .context("setting SO_REUSEPORT for --reuse-port")?;
    }
    socket.bind(&addr.into())?;
    socket.listen(LISTEN_BACKLOG)?;
    let std_listener: std::net::TcpListener = socket.into();
    let listener = tokio::net::TcpListener::from_std(std_listener)?;
    Ok(listener)
}

/// Bind a `UnixListener` at `path`, first unlinking a stale socket file so
/// `bind(2)` does not fail with `EADDRINUSE`. Only an existing *socket* is removed;
/// a non-socket file is left in place so the bind fails rather than clobbering an
/// unrelated file. The runner's UDS transport speaks HTTP/1.1 over this socket
/// (`transport::http/client/connection.rs` -> `UnixStream::connect` + h1
/// handshake), so callers serve the axum router over it with an HTTP/1-capable
/// connection builder.
#[cfg(unix)]
pub fn bind_unix_listener(path: &str) -> anyhow::Result<tokio::net::UnixListener> {
    use std::os::unix::fs::FileTypeExt;

    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_socket() => {
            std::fs::remove_file(path)?;
        }
        Ok(_) => {
            anyhow::bail!("--uds path {path} exists and is not a socket; refusing to remove it");
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(e.into()),
    }
    let listener = tokio::net::UnixListener::bind(path)?;
    Ok(listener)
}

/// Bind a Unix-domain socket at `path` and serve `router` over it as HTTP/1.1
/// until the process exits (the accept loop never returns `Ok`).
///
/// One task per accepted connection runs hyper's HTTP/1 handshake. The UDS transport
/// (`transport::http/client/connection.rs`) negotiates HTTP/1.1 only, so no h2
/// upgrade is offered. There is no `TCP_NODELAY` / `SO_REUSEPORT` tuning — those
/// are TCP socket options with no Unix-domain analogue.
#[cfg(unix)]
pub async fn serve_router_uds(router: axum::Router, path: &str) -> anyhow::Result<()> {
    use hyper_util::rt::TokioIo;
    use tower::Service;

    let listener = bind_unix_listener(path)?;
    tracing::info!(uds_path = %path, "Listening (Unix domain socket, HTTP/1.1)");

    let make_service = router.into_make_service();
    loop {
        let (stream, _peer) = match listener.accept().await {
            Ok(v) => v,
            Err(e) => {
                tracing::warn!(error = %e, "UDS accept error");
                continue;
            }
        };

        let tower_service = match make_service.clone().call(()).await {
            Ok(svc) => svc,
            Err(e) => {
                tracing::warn!(error = %e, "UDS make_service error");
                continue;
            }
        };

        tokio::spawn(async move {
            let io = TokioIo::new(stream);
            let hyper_service =
                hyper::service::service_fn(move |req: hyper::Request<hyper::body::Incoming>| {
                    tower_service.clone().call(req)
                });
            if let Err(e) = hyper::server::conn::http1::Builder::new()
                .serve_connection(io, hyper_service)
                .with_upgrades()
                .await
            {
                tracing::warn!(error = %e, "UDS connection error");
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn announcement_is_matched_on_the_announcing_pid() {
        let line = "2026-12-16T01:08:07.692098Z  INFO Listening addr=127.0.0.1:43907 pid=42\n";
        let expected: Option<SocketAddr> = "127.0.0.1:43907".parse().ok();
        assert_eq!(parse_listening_announcement(line, 42), expected);
        assert_eq!(
            parse_listening_announcement(line, 7),
            None,
            "another process's listener"
        );
        assert_eq!(
            parse_listening_announcement("INFO Listening addr=127.0.0.1:43907 pid=420", 42),
            None,
            "a pid prefix is not a match"
        );
        assert_eq!(
            parse_listening_announcement("INFO Listening addr=127.0.0.1:0 pid=42", 42),
            None,
            "an unresolved port 0"
        );
        assert_eq!(
            parse_listening_announcement("INFO KServe gRPC listening addr=127.0.0.1:1 pid=42", 42),
            None,
            "not the HTTP announcement"
        );
    }

    #[test]
    fn announcement_ignores_forced_color() {
        let line = "\u{1b}[32m INFO\u{1b}[0m Listening \u{1b}[3maddr\u{1b}[0m\u{1b}[2m=\u{1b}[0m127.0.0.1:5 \u{1b}[3mpid\u{1b}[0m\u{1b}[2m=\u{1b}[0m9";
        let expected: Option<SocketAddr> = "127.0.0.1:5".parse().ok();
        assert_eq!(parse_listening_announcement(line, 9), expected);
    }
}
