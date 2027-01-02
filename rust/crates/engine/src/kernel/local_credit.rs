// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Fail-closed composition of the centralized credit protocol.
//!
//! A placement hosts its credits only when its [`RequestExecutor`] returns a
//! transport of its own. A backend that returns `None` owns no credit routing
//! or report tail, and the executor trait exposes no way to synthesize one, so
//! composition labels that placement unsupported: every operation fails closed
//! and [`CreditTransport::transport_fault`] reports the reason. Once credit
//! routing is engaged, the absent report stream must never be read as a clean
//! end-of-stream. Built-in executors supply placement-owned transports; this
//! carrier defends injected and plugin executor extensions.

use std::cell::Cell;
use std::rc::Rc;

use aiperf_core::request_execution::credit::{
    CreditIssue, CreditTransport, CreditTransportFault, RoutedCredit,
};
use aiperf_core::request_execution::dispatch::{RequestExecutor, WorkerCreditReport};
use anyhow::Result;
use async_trait::async_trait;

/// The backend's own credit owner, or a labelled fault carrier when the
/// placement has none.
pub fn credit_transport_for(executor: &Rc<dyn RequestExecutor>) -> Rc<dyn CreditTransport> {
    executor
        .clone()
        .credit_transport()
        .unwrap_or_else(|| Rc::new(LocalCreditTransport::new(executor.clone())))
}

/// An unsupported-placement carrier: it owns no credits and reports the fault.
///
/// Constructed only for a [`RequestExecutor`] whose `credit_transport` is
/// `None`. Every routing attempt fails with the recorded fault, cancellation
/// and worker-loss calls are logged as faults rather than silently no-oped,
/// and [`CreditTransport::transport_fault`] labels the missing transport so a
/// receiver can tell it apart from a completed stream.
pub struct LocalCreditTransport {
    executor: Rc<dyn RequestExecutor>,
    fault: CreditTransportFault,
    /// Cancellation attempts that could not reach a worker. A diagnostic
    /// counter: it makes the otherwise unobservable no-op assertable.
    cancellation_attempts: Cell<u64>,
}

impl LocalCreditTransport {
    /// Wrap `executor` as an unsupported placement, recording why.
    pub fn new(executor: Rc<dyn RequestExecutor>) -> Self {
        let fault = CreditTransportFault::new(
            "unsupported",
            "the execution backend returned None from RequestExecutor::credit_transport, so it \
             owns no credit routing or report tail",
        );
        tracing::debug!(
            placement = fault.placement(),
            detail = fault.detail(),
            "credit routing will fail if this placement is selected"
        );
        Self {
            executor,
            fault,
            cancellation_attempts: Cell::new(0),
        }
    }
}

#[async_trait(?Send)]
impl CreditTransport for LocalCreditTransport {
    fn send_credit(&self, _credit: RoutedCredit) -> Result<()> {
        Err(self.fault.clone().into())
    }

    fn send_credit_with_issue(
        &self,
        _credit: RoutedCredit,
        _issue: std::sync::Arc<dyn CreditIssue>,
    ) -> Result<()> {
        Err(self.fault.clone().into())
    }

    async fn next_credit_report(&self) -> Option<WorkerCreditReport> {
        tracing::error!(
            placement = self.fault.placement(),
            "credit report stream ended without a transport; this is a fault, not a completed stream"
        );
        None
    }

    fn cancel_credits(&self) {
        let attempts = self.cancellation_attempts.get() + 1;
        self.cancellation_attempts.set(attempts);
        tracing::error!(
            placement = self.fault.placement(),
            attempts,
            "credit cancellation cannot reach a worker: placement has no credit transport"
        );
    }

    fn close_session(&self, session_id: &str) {
        self.executor.close_session(session_id);
    }

    fn local_worker_losses(&self) -> u64 {
        tracing::error!(
            placement = self.fault.placement(),
            "execution worker loss is unobservable: placement has no credit transport"
        );
        0
    }

    fn transport_fault(&self) -> Option<CreditTransportFault> {
        Some(self.fault.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::capture::execute::capture_service::test_executor::InertExecutor;

    fn unsupported() -> Rc<LocalCreditTransport> {
        Rc::new(LocalCreditTransport::new(Rc::new(InertExecutor)))
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_placement_without_a_transport_reports_a_fault_not_a_clean_end() {
        let transport = unsupported();
        // `None` is the only end-of-stream a missing transport can produce.
        assert!(transport.next_credit_report().await.is_none());
        let fault = transport
            .transport_fault()
            .expect("an absent credit transport must be reported as a fault");
        assert_eq!(fault.placement(), "unsupported");
        assert!(
            fault.to_string().contains("credit_transport"),
            "the fault names the missing capability: {fault}"
        );
    }

    #[test]
    fn cancellation_and_worker_loss_on_a_missing_transport_are_observable() {
        let transport = unsupported();
        transport.cancel_credits();
        transport.cancel_credits();
        assert_eq!(
            transport.cancellation_attempts.get(),
            2,
            "every cancellation attempt is counted instead of silently no-oped"
        );
        assert_eq!(transport.local_worker_losses(), 0);
        assert!(transport.transport_fault().is_some());
    }

    #[test]
    fn credit_transport_for_labels_a_backend_that_owns_no_transport() {
        let executor: Rc<dyn RequestExecutor> = Rc::new(InertExecutor);
        let transport = credit_transport_for(&executor);
        assert!(
            transport.transport_fault().is_some(),
            "composition must never install an unlabelled transport"
        );
    }
}
