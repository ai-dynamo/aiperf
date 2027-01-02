// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Scripted connect failures shared by virtual and native connection proofs.

use aiperf_core::clock::Clock;
use aiperf_core::model::exchange::measure::ErrorDetails;
use aiperf_core::model::exchange::measure::ErrorKind;
use aiperf_core::model::exchange::measure::TraceData;
use aiperf_core::transport_sdk::resolver::DnsResolver;
use async_trait::async_trait;
use std::{cell::Cell, net::SocketAddr, rc::Rc};

/// A resolver that fails the connect phase for its first `fail_first`
/// invocations, then resolves. Used to exercise connect-retry policy
/// without a live socket: a resolver `Connect` error is a genuine
/// pre-send establishment failure, so it drives the same retry path as a
/// refused TCP handshake while remaining fully deterministic.
pub(crate) struct FlakyResolver {
    pub(crate) calls: Cell<u32>,
    pub(crate) fail_first: u32,
    pub(crate) addr_port: u16,
    pub(crate) kind: ErrorKind,
}

#[async_trait(?Send)]
impl DnsResolver for FlakyResolver {
    async fn resolve(
        &self,
        _host: &str,
        _port: u16,
        _dns_cache_ttl_ns: Option<i64>,
        _clock: &Rc<dyn Clock>,
        _trace: &mut TraceData,
    ) -> Result<Vec<SocketAddr>, ErrorDetails> {
        let n = self.calls.get() + 1;
        self.calls.set(n);
        if n <= self.fail_first {
            return Err(ErrorDetails {
                kind: self.kind,
                code: None,
                message: format!("synthetic {:?} failure #{n}", self.kind),
                cause: None,
                cause_chain: None,
                response_observation: None,
                timeout_deadline: None,
                report_type_override: None,
            });
        }
        Ok(vec![SocketAddr::from(([127, 0, 0, 1], self.addr_port))])
    }
}
