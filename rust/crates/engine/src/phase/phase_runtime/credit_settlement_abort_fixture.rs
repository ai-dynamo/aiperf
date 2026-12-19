// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Abort real credit settlement before first poll or during child admission.

use super::*;
use aiperf_core::dispatch::turn::TurnToSend;
use aiperf_core::model::exchange::dispatch::RequestObserver;
use aiperf_core::model::exchange::measure::TurnDispatchOutcome;
use aiperf_workloads::timing::scheduler::LocalTaskScheduler;
use std::cell::Cell;
use std::cell::RefCell;
use std::rc::Weak;
use {
    aiperf_core::request_execution::credit::CreditCancellation,
    aiperf_core::request_execution::credit::CreditResponses,
};
use {
    aiperf_workloads::scheduling::scheduled::ScheduledRuntime,
    aiperf_workloads::scheduling::scheduled::TurnCreditReport,
    aiperf_workloads::scheduling::scheduled::TurnCreditReportKind,
    aiperf_workloads::scheduling::scheduled::TurnCreditTransport,
    aiperf_workloads::scheduling::scheduled::TurnDispatcher,
    aiperf_workloads::scheduling::scheduled::Workload,
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum AbortPoint {
    BeforeSettlement,
    ChildAdmission,
}

pub(super) struct AbortSettlement {
    pub point: AbortPoint,
    pub inner: Rc<ConfiguredDispatcher>,
    pub runtime: RefCell<Weak<ScheduledRuntime>>,
    pub issued: RefCell<HashMap<uuid::Uuid, i64>>,
    pub aborted: Cell<bool>,
    pub abort_ready: Rc<tokio::sync::Notify>,
}

impl AbortSettlement {
    fn queue_abort(&self) {
        if self.aborted.replace(true) {
            return;
        }
        let runtime = self.runtime.borrow().upgrade().unwrap();
        let scheduler = runtime.scheduler();
        let abort_ready = self.abort_ready.clone();
        scheduler.execute_async(Box::pin(async move {
            runtime.cancel_outstanding_credits();
            runtime.scheduler().cancel_all();
            abort_ready.notify_one();
        }));
    }
}

#[async_trait::async_trait(?Send)]
impl TurnDispatcher for AbortSettlement {
    async fn finish_reports(&self) -> anyhow::Result<()> {
        self.inner.finish_reports().await
    }

    fn close_session(&self, session: &str) {
        self.inner.close_session(session);
    }

    fn discard_turn(&self, uuid: uuid::Uuid) {
        self.inner.discard_turn(uuid);
    }

    fn inference_dimensions(
        &self,
        turn: &TurnToSend,
    ) -> aiperf_core::model::metrics::ModelEndpoint {
        self.inner.inference_dimensions(turn)
    }

    async fn dispatch_turn(
        &self,
        _turn: TurnToSend,
        _observer: &dyn RequestObserver,
        _on_first_token: &dyn Fn(i64),
    ) -> anyhow::Result<TurnDispatchOutcome> {
        anyhow::bail!("abort fixture requires actual credit dispatch")
    }

    fn credit_transport(&self) -> Option<&dyn TurnCreditTransport> {
        Some(self)
    }
}

#[async_trait::async_trait(?Send)]
impl TurnCreditTransport for AbortSettlement {
    fn send_credit(
        &self,
        turn: TurnToSend,
        cancellation: CreditCancellation,
        responses: CreditResponses,
    ) -> anyhow::Result<()> {
        let runtime = self.runtime.borrow().upgrade().unwrap();
        self.issued
            .borrow_mut()
            .insert(turn.uuid, runtime.now_ns() - runtime.start_ns());
        let is_child = turn.conversation_id == "child";
        self.inner
            .credit_transport()
            .unwrap()
            .send_credit(turn, cancellation, responses)?;
        if self.point == AbortPoint::ChildAdmission && is_child {
            // Child admission happens while the returned parent's callback is
            // suspended at its ready-batch barrier. Abort before it can resume.
            self.queue_abort();
        }
        Ok(())
    }

    async fn next_credit_report(&self) -> Option<TurnCreditReport> {
        let report = self
            .inner
            .credit_transport()
            .unwrap()
            .next_credit_report()
            .await?;
        if self.point == AbortPoint::BeforeSettlement
            && matches!(
                report.kind,
                TurnCreditReportKind::CreditReturn(_) | TurnCreditReportKind::Cancelled
            )
        {
            // The reader queues settlement only after this method returns.
            self.queue_abort();
        }
        Some(report)
    }

    fn cancel_credits(&self) {
        self.inner.credit_transport().unwrap().cancel_credits();
    }

    fn local_worker_losses(&self) -> u64 {
        self.inner.credit_transport().unwrap().local_worker_losses()
    }
}

pub(super) struct BindAbortRuntime {
    pub inner: Rc<dyn Workload>,
    pub dispatcher: Rc<AbortSettlement>,
}

#[async_trait::async_trait(?Send)]
impl Workload for BindAbortRuntime {
    fn name(&self) -> &'static str {
        self.inner.name()
    }
    async fn setup(&self) -> anyhow::Result<()> {
        self.inner.setup().await
    }
    fn session_stats_contract(&self) -> aiperf_workloads::timing::phase::SessionStatsContract {
        self.inner.session_stats_contract()
    }
    async fn execute(&self, runtime: Rc<ScheduledRuntime>) -> anyhow::Result<()> {
        *self.dispatcher.runtime.borrow_mut() = Rc::downgrade(&runtime);
        self.inner.execute(runtime).await
    }
    fn sending_sealed(&self) -> anyhow::Result<()> {
        self.inner.sending_sealed()
    }
    fn on_sending_complete(&self) {
        self.inner.on_sending_complete();
    }
    fn on_phase_complete(&self) {
        self.inner.on_phase_complete();
    }
    fn user_control_snapshot(
        &self,
    ) -> Option<aiperf_workloads::scheduling::scheduled::UserControlSnapshot> {
        self.inner.user_control_snapshot()
    }
    fn branch_stats_snapshot(
        &self,
    ) -> Option<aiperf_core::model::report::report_output::BranchStats> {
        self.inner.branch_stats_snapshot()
    }
    fn has_credit_timestamps(&self) -> bool {
        self.inner.has_credit_timestamps()
    }
}
