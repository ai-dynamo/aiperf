// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Serve a mock-server HTTP router in-process on an ephemeral loopback port.
//!
//! The listener is bound once, on port 0, and handed to the server. Reserving a
//! port with a throwaway listener and re-binding it after drop is a TOCTOU race
//! that any concurrent process (a shared dev host, a loaded CI runner) can win,
//! failing the test with `AddrInUse`. A suite that spawns through
//! this function gets that rule for free, so it cannot drift between them.
//!
//! Not every in-process suite routes through it, and not every one that binds
//! its own listener is free of the race. `websocket_sockets.rs`,
//! `websocket_wire.rs` and the `https_serves_*` cases in `tls_integration.rs`
//! bind their own loopback listener and keep it, so they are race-free.
//! `grpc_integration.rs` (`spawn_grpc`, `spawn_grpc_embedding`) and
//! `tls_integration.rs` (`grpcs_listener_negotiates_h2_alpn`) reserve a port
//! with a throwaway listener, drop it, and re-bind the address — the
//! race this function exists to remove. They are unconverted rather than exempt.

use std::net::SocketAddr;
use std::sync::Arc;

use aiperf_mock_server::AppState;

/// Bind `127.0.0.1:0`, serve `state`'s router on it, and return the bound
/// address and the server task.
pub async fn serve(state: Arc<AppState>) -> (SocketAddr, tokio::task::JoinHandle<()>) {
    let tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let bound = tcp.local_addr().unwrap();
    let app = aiperf_mock_server::build_router(state);
    let handle = tokio::spawn(async move {
        axum::serve(tcp, app.into_make_service()).await.unwrap();
    });
    // The socket is already listening. Connections queue until axum is polled;
    // no wall-time startup grace is needed to make the listener ready.
    (bound, handle)
}
