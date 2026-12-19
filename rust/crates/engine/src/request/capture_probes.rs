// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Request and capture composition probes.

use crate::request::turn_execution::local_backend::CoLocatedExecutor;
use aiperf_core::clock::Clock;
use aiperf_core::request_execution::dispatch::RequestExecutor;
use anyhow::Result;
use std::rc::Rc;

/// Owns the configured, co-located HTTP composition for real session-close proofs.
pub struct ColocatedSessionProbe {
    executor: Rc<CoLocatedExecutor<crate::transports::http::sink::TransportSink>>,
    dispatcher: Rc<crate::capture::execute::capture::ConfiguredDispatcher>,
}

impl ColocatedSessionProbe {
    /// Configures the supplied transport, materializer, capture and model inputs.
    pub fn new(
        sink: crate::transports::http::sink::TransportSink,
        materializer: Option<Box<dyn aiperf_workloads::multiturn::CreditMaterializer>>,
        clock: Rc<dyn Clock>,
        capture: Rc<crate::capture::execute::capture::RunCapture>,
        model: String,
    ) -> Result<Self> {
        let executor = Rc::new(CoLocatedExecutor::new(sink, materializer, clock));
        let dispatcher = Rc::new(crate::capture::execute::capture::ConfiguredDispatcher::new(
            executor.clone(),
            model,
            capture,
        ));
        dispatcher.reports.configure()?;
        Ok(Self {
            executor,
            dispatcher,
        })
    }

    /// Returns the configured dispatcher used by the scheduled runtime.
    pub fn dispatcher(&self) -> Rc<dyn aiperf_workloads::scheduling::scheduled::TurnDispatcher> {
        self.dispatcher.clone()
    }

    /// Retains the same co-located executor used by the configured dispatcher.
    pub fn executor(&self) -> Rc<dyn RequestExecutor> {
        self.executor.clone()
    }

    /// Seals the original report pump independently of session task finalization.
    pub async fn seal_reports(&self) -> Result<()> {
        self.dispatcher.reports.seal_reports().await
    }

    /// Seeds the actual transport's Responses continuation for a fixture session.
    pub fn seed_responses_continuation(&self, session: &str, response: &str) {
        self.executor
            .sink()
            .seed_responses_continuation(session, response);
    }

    /// Reads the actual transport's surviving Responses continuation.
    pub fn has_responses_continuation(&self, session: &str) -> bool {
        self.executor.sink().has_responses_continuation(session)
    }
}
