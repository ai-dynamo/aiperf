// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Timing-free access to actual native WebSocket sink ownership.

use std::rc::Rc;

use crate::transport::websocket_wire::connector::WebSocket;
use aiperf_core::clock::Clock;
use aiperf_core::config::model::transport::WebSocketTransportConfig;
use aiperf_core::endpoints::PreparedEndpointTable;
use aiperf_core::model::exchange::dispatch::RequestObserver;
use aiperf_core::model::exchange::headers::HeaderList;
use aiperf_core::model::exchange::measure::TurnResponseObserver;
use aiperf_core::request_execution::token_accounting::RecordTokenAccounting;
use anyhow::Result;
use {
    aiperf_core::request_execution::dispatch::DispatchResult,
    aiperf_core::request_execution::dispatch::PendingRequestReport,
    aiperf_core::request_execution::dispatch::PreparedTurn,
};

use crate::transports::http::sink::TransportSinkConfig;
use {
    crate::request::ws_execution::CachedSocket,
    crate::request::ws_execution::WebSocketTransportSink,
};

/// Owns the production TCP/TLS WebSocket sink without changing its dispatch path.
pub struct NativeWebSocketProbe(WebSocketTransportSink);

impl NativeWebSocketProbe {
    /// The production age at which retained sockets rotate.
    pub const SOCKET_ROTATION_NS: i64 = super::SOCKET_ROTATION_NS;

    /// Builds the same native sink with all authored policies supplied explicitly.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        clock: Rc<dyn Clock>,
        base_urls: Vec<String>,
        model: String,
        transport: TransportSinkConfig,
        config: WebSocketTransportConfig,
        endpoints: PreparedEndpointTable,
        capture_raw: bool,
        token_accounting: Option<RecordTokenAccounting>,
    ) -> Result<Self> {
        WebSocketTransportSink::new(
            clock,
            base_urls,
            model,
            transport,
            config,
            endpoints,
            capture_raw,
            token_accounting,
        )
        .map(Self)
    }

    /// Returns the exact clock retained by the native sink.
    pub fn clock(&self) -> Rc<dyn Clock> {
        self.0.clock.clone()
    }

    /// Reads the native sink's raw capture policy.
    pub fn captures_raw(&self) -> bool {
        self.0.capture_raw
    }

    /// Replaces the accounting owner used by actual dispatch and report completion.
    pub fn set_token_accounting(&mut self, accounting: Option<RecordTokenAccounting>) {
        self.0.token_accounting = accounting;
    }

    /// Places an already-upgraded socket into the actual retained socket pool.
    pub fn cache_socket(
        &self,
        socket: WebSocket,
        affinity_key: Option<String>,
        url: String,
        headers: HeaderList,
        connected_ns: i64,
        retained_ns: i64,
    ) {
        self.0.idle.borrow_mut().push(CachedSocket {
            affinity_key,
            url,
            headers,
            connected_ns,
            retained_ns,
            socket,
        });
    }

    /// Dispatches through the production operation owner into the supplied report.
    pub async fn dispatch(
        &self,
        turn: PreparedTurn,
        observer: &dyn RequestObserver,
        first: &dyn Fn(i64),
        responses: Option<&dyn TurnResponseObserver>,
        report: &mut PendingRequestReport,
    ) -> Result<DispatchResult> {
        self.0
            .dispatch_inner(turn, observer, first, responses, report)
            .await
    }

    /// Closes retained native sockets using the production cleanup path.
    pub async fn shutdown_idle_sockets(&self) {
        self.0.shutdown_idle_sockets().await;
    }
}
