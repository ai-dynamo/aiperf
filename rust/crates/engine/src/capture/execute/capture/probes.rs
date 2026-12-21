// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Capture-backed dispatcher probes available to external native boundary proofs.

use aiperf_core::request_execution::dispatch::RequestExecutor;
use anyhow::Result;
use std::rc::Rc;

/// Retains the actual dispatcher and return demultiplexer for caller-authored phases.
pub struct CreditPhaseProbe {
    dispatcher: Rc<crate::capture::execute::capture::ConfiguredDispatcher>,
    returns: Rc<aiperf_workloads::scheduling::scheduled::CreditReturnDemux>,
}

impl CreditPhaseProbe {
    /// Configures the actual report path with caller-owned capture and model inputs.
    pub fn new(
        backend: Rc<dyn RequestExecutor>,
        capture: Rc<crate::capture::execute::capture::RunCapture>,
        model: String,
    ) -> Result<Self> {
        let dispatcher = Rc::new(crate::capture::execute::capture::ConfiguredDispatcher::new(
            backend, model, capture,
        ));
        dispatcher.reports.configure()?;
        let returns =
            aiperf_workloads::scheduling::scheduled::CreditReturnDemux::new(dispatcher.clone());
        Ok(Self {
            dispatcher,
            returns,
        })
    }

    /// Borrows the original dispatcher for caller-authored phase construction.
    pub fn dispatcher(&self) -> Rc<dyn aiperf_workloads::scheduling::scheduled::TurnDispatcher> {
        self.dispatcher.clone()
    }

    /// Attaches the supplied phase to the actual shared return stream.
    pub fn attach_phase(
        &self,
        runtime: Rc<aiperf_workloads::scheduling::scheduled::ScheduledRuntime>,
    ) {
        self.returns.attach(runtime);
    }

    /// Detaches a phase after its outstanding credits have settled.
    pub fn detach_phase(
        &self,
        runtime: &Rc<aiperf_workloads::scheduling::scheduled::ScheduledRuntime>,
    ) {
        self.returns.detach(runtime);
    }

    /// Cancels only one phase's outstanding credits, leaving the placement active.
    pub fn cancel_phase(runtime: &aiperf_workloads::scheduling::scheduled::ScheduledRuntime) {
        runtime.cancel_outstanding_credits();
    }

    /// Cancels the shared placement rather than one phase's outstanding credits.
    pub fn cancel_placement(&self) {
        aiperf_workloads::scheduling::scheduled::TurnCreditTransport::cancel_credits(
            self.dispatcher.as_ref(),
        );
    }

    /// Seals the same report pump used by the configured dispatcher.
    pub async fn seal_reports(&self) -> Result<()> {
        self.dispatcher.reports.seal_reports().await
    }
}
