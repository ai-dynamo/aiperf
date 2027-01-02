// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Run-owned scheduled report receiver and sealed-cohort lifetime.

use super::*;
use anyhow::Context;
use std::future::Future;
use tokio::sync::{mpsc, oneshot};
use {
    aiperf_core::request_execution::dispatch::CreditReportKind,
    aiperf_core::request_execution::dispatch::RequestReportDelivery,
    aiperf_core::request_execution::dispatch::RequestReportError,
};

/// Run-owned receiver and sealed-cohort lifetime.
pub struct CaptureReportPump {
    backend: Rc<dyn RequestExecutor>,
    credits: Rc<dyn aiperf_core::request_execution::credit::CreditTransport>,
    capture: Rc<RunCapture>,
    receiver: RefCell<Option<mpsc::UnboundedReceiver<RequestReportDelivery>>>,
    sender: RefCell<Option<mpsc::UnboundedSender<RequestReportDelivery>>>,
    task: RefCell<Option<tokio::task::JoinHandle<()>>>,
    stop: RefCell<Option<oneshot::Sender<()>>>,
    failure: RefCell<Option<anyhow::Error>>,
    has_failed: Cell<bool>,
    configured: Cell<bool>,
    credit_routing_engaged: Cell<bool>,
    sealed: Cell<bool>,
    processors: RefCell<Option<processors::ProcessorSet>>,
    issues: RefCell<HashMap<Uuid, Arc<processors::ProcessorIssueCustody>>>,
    processor_seal:
        RefCell<Option<tokio::task::JoinHandle<Result<Vec<processors::WorkerRecordOutcome>>>>>,
    processor_join: RefCell<Option<tokio::task::JoinHandle<Result<()>>>>,
    has_processor_join_failed: Cell<bool>,
    error_order: RefCell<Option<Rc<error_order::ErrorOrderPump>>>,
}

impl CaptureReportPump {
    pub fn new(
        backend: Rc<dyn RequestExecutor>,
        credits: Rc<dyn aiperf_core::request_execution::credit::CreditTransport>,
        capture: Rc<RunCapture>,
    ) -> Rc<Self> {
        let (sender, receiver) = mpsc::unbounded_channel();
        Rc::new(Self {
            backend,
            credits,
            capture,
            receiver: RefCell::new(Some(receiver)),
            sender: RefCell::new(Some(sender)),
            task: RefCell::new(None),
            stop: RefCell::new(None),
            failure: RefCell::new(None),
            has_failed: Cell::new(false),
            configured: Cell::new(false),
            credit_routing_engaged: Cell::new(false),
            sealed: Cell::new(false),
            processors: RefCell::new(None),
            issues: RefCell::new(HashMap::new()),
            processor_seal: RefCell::new(None),
            processor_join: RefCell::new(None),
            has_processor_join_failed: Cell::new(false),
            error_order: RefCell::new(None),
        })
    }

    /// Configure the backend with this run's measurement and report channel.
    pub fn configure(&self) -> Result<()> {
        ensure!(
            self.processors.borrow().is_none(),
            "record processor startup already attempted"
        );
        ensure!(
            !self.configured.get(),
            "scheduled reports already configured"
        );
        let sender = self
            .sender
            .borrow_mut()
            .take()
            .context("missing scheduled report sender")?;
        self.backend.configure_measurement(
            self.capture.metrics_config.clone(),
            self.capture.origin_ns,
            sender,
        )?;
        self.configured.set(true);
        Ok(())
    }

    /// Install matching destinations before admission. Keep thread custody even
    /// when backend configuration fails: the caller must shut down execution
    /// workers before joining these processors.
    pub fn configure_processors(
        self: &Rc<Self>,
        recipes: Vec<(String, processors::WorkerCaptureRecipe)>,
    ) -> Result<()> {
        ensure!(
            !self.configured.get(),
            "scheduled reports already configured"
        );
        ensure!(
            recipes.len() == self.backend.execution_workers().len(),
            "processor count differs from admitted execution worker count"
        );
        ensure!(
            self.processors.borrow().is_none(),
            "record processor startup already attempted"
        );
        let processors = processors::ProcessorSet::spawn(recipes)?;
        let mut destinations = processors.destinations();
        if self.capture.folds_records() {
            let order = Rc::new(error_order::ErrorOrderPump::new(&self.capture));
            destinations = destinations
                .into_iter()
                .map(|destination| order.destination(destination))
                .collect();
            self.capture.track_summary_errors();
            *self.error_order.borrow_mut() = Some(order);
        }
        *self.processors.borrow_mut() = Some(processors);
        self.backend.configure_worker_measurement(
            self.capture.metrics_config.clone(),
            self.capture.origin_ns,
            destinations,
        )?;
        self.sender.borrow_mut().take();
        self.receiver.borrow_mut().take();
        *self.capture.processor_reports.borrow_mut() = Rc::downgrade(self);
        self.configured.set(true);
        Ok(())
    }

    pub fn processor_issue(
        &self,
        issue: super::super::capture::CaptureIssue,
    ) -> Result<Arc<processors::ProcessorIssueCustody>> {
        let uuid = issue.identity().0;
        ensure!(
            !self.issues.borrow().contains_key(&uuid),
            "processor issue already routed"
        );
        let custody = self
            .processors
            .borrow()
            .as_ref()
            .context("record processors are not configured")?
            .issue(issue)?;
        self.issues.borrow_mut().insert(uuid, custody.clone());
        Ok(custody)
    }

    pub fn fail_processor_routing(&self, error: anyhow::Error) {
        self.failure.borrow_mut().get_or_insert(error);
    }

    pub fn has_processors(&self) -> bool {
        self.processors.borrow().is_some()
    }

    /// Hold one worker's record-processor intake before its seal.
    ///
    /// A `test-support` hook, gated with the rest of this crate's fixture
    /// surface; it is `pub` rather than `pub(crate)` because the feature exists
    /// precisely so a downstream crate's tests can reach it.
    #[cfg(any(test, feature = "test-util"))]
    #[expect(
        clippy::unwrap_used,
        reason = "test-util fixture: a failure here aborts the calling test"
    )]
    pub fn gate_processor_intake_for_test(&self, worker: usize) -> oneshot::Sender<()> {
        self.processors
            .borrow()
            .as_ref()
            .unwrap()
            .gate_intake_for_test(worker)
    }

    /// Terminal routing consumes coordinator custody, not the processor's owned
    /// issue. A never-forwarded envelope returns to the residual capture once.
    pub fn route_disposition(
        &self,
        disposition: super::super::capture::RecordDisposition,
    ) -> Result<Option<super::super::capture::RecordDisposition>> {
        let uuid = disposition.credit.turn_uuid;
        let custody = self
            .issues
            .borrow()
            .get(&uuid)
            .cloned()
            .context("terminal lacks routed issue custody")?;
        let residual = self
            .processors
            .borrow()
            .as_ref()
            .context("record processors are not configured")?
            .disposition(&custody, disposition)?;
        self.issues.borrow_mut().remove(&uuid);
        if let Some(order) = self.error_order.borrow().as_ref() {
            order.terminal(uuid)?;
        }
        if residual.is_some() {
            let issue = custody
                .take_residual()?
                .context("residual issue custody already consumed")?;
            self.capture.admit_assigned(issue)?;
            self.capture.report_slots.borrow_mut().remove(&uuid);
            self.capture.unaccepted.borrow_mut().insert(uuid);
        }
        Ok(residual)
    }

    pub fn route_discard(&self, uuid: Uuid) -> Result<()> {
        let result = (|| -> Result<()> {
            let custody = self.issues.borrow().get(&uuid).cloned();
            if let Some(custody) = custody {
                let forwarded = self
                    .processors
                    .borrow()
                    .as_ref()
                    .context("record processors are not configured")?
                    .discard(&custody, uuid)?;
                if !forwarded {
                    let issue = custody
                        .take_residual()?
                        .context("residual issue custody already consumed")?;
                    self.capture.admit(issue);
                }
            }
            self.issues.borrow_mut().remove(&uuid);
            Ok(())
        })();
        self.capture.discard(uuid);
        if let Some(order) = self.error_order.borrow().as_ref() {
            order.discard(uuid);
        }
        result
    }

    pub fn record_residual_error(&self, uuid: Uuid) -> Result<()> {
        self.error_order
            .borrow()
            .as_ref()
            .context("processor residual error lacks ordering owner")?
            .residual(uuid)
    }

    pub fn rebuild_error_summary(
        &self,
        accumulator: &mut MetricsAccumulator,
        records: Vec<error_order::ErrorSummaryRecord>,
    ) -> Result<()> {
        self.error_order
            .borrow()
            .as_ref()
            .context("processor summary lacks ordering owner")?
            .rebuild(accumulator, records)
    }

    /// Complete residual artifact acceptance before sending processor seals.
    /// Finalized rows retain coordinator identity and never enter processor folds.
    pub fn transfer_residual_outputs(&self, records: Vec<CapturedRecord>) -> Result<()> {
        ensure!(
            self.sealed.get(),
            "execution reports must seal before residual output transfer"
        );
        self.processors
            .borrow()
            .as_ref()
            .context("record processors are not configured")?
            .residual_outputs(records)
    }

    /// A processor seal is independent of worker shutdown. The caller retains
    /// outcomes until execution workers have joined, then joins processors.
    pub async fn seal_processors(&self) -> Result<Vec<processors::WorkerRecordOutcome>> {
        ensure!(
            self.sealed.get(),
            "execution reports must seal before processors"
        );
        if self.processor_seal.borrow().is_none() {
            let processors = self.processors.borrow();
            let Some(processors) = processors.as_ref() else {
                return Ok(Vec::new());
            };
            let seal = processors.begin_seal()?;
            *self.processor_seal.borrow_mut() = Some(tokio::spawn(seal));
        }
        let result = std::future::poll_fn(|cx| {
            let mut seal = self.processor_seal.borrow_mut();
            let Some(seal) = seal.as_mut() else {
                return std::task::Poll::Ready(Err(anyhow!("processor seal already collected")));
            };
            std::pin::Pin::new(seal)
                .poll(cx)
                .map(|result| result.context("joining processor seal"))
        })
        .await;
        self.processor_seal.borrow_mut().take();
        let outcomes = result??;
        if let Err(error) = self.check_failure(Ok(())) {
            // Outcomes already own closed selected shards. A late routing failure
            // revokes publication but still owes every successful shard its drain.
            for outcome in outcomes {
                if let Some(selected) = outcome.selected {
                    let _ = selected.drain().await;
                }
            }
            return Err(error);
        }
        Ok(outcomes)
    }

    /// Call only after backend shutdown has joined every execution worker.
    pub async fn join_processors(&self) -> Result<()> {
        ensure!(
            !self.has_processor_join_failed.get(),
            "record processor join failure was already reported"
        );
        if self.processor_join.borrow().is_none() {
            if let Some(processors) = self.processors.borrow_mut().take() {
                #[cfg(any(test, feature = "test-util"))]
                let inventory = crate::kernel::thread_inventory::current();
                *self.processor_join.borrow_mut() = Some(tokio::task::spawn_blocking(move || {
                    #[cfg(any(test, feature = "test-util"))]
                    {
                        crate::kernel::thread_inventory::observe(inventory, || processors.join())
                    }
                    #[cfg(not(any(test, feature = "test-util")))]
                    processors.join()
                }));
            } else {
                return self.check_failure(Ok(()));
            }
        }
        let result = std::future::poll_fn(|cx| {
            let mut join = self.processor_join.borrow_mut();
            let Some(join) = join.as_mut() else {
                return std::task::Poll::Ready(Err(anyhow!("processor join already collected")));
            };
            std::pin::Pin::new(join)
                .poll(cx)
                .map(|result| result.context("joining record processor owner"))
        })
        .await;
        self.processor_join.borrow_mut().take();
        self.issues.borrow_mut().clear();
        let result = result.and_then(|result| result);
        self.has_processor_join_failed.set(result.is_err());
        self.check_failure(result)
    }

    /// Start the one run-owned reader before admitting asynchronous work.
    /// Construction itself is synchronous, including outside a LocalSet.
    pub fn start(self: &Rc<Self>) -> Result<()> {
        ensure!(
            self.configured.get(),
            "scheduled reports are not configured"
        );
        ensure!(!self.sealed.get(), "scheduled report cohort is sealed");
        if let Some(order) = self.error_order.borrow().as_ref() {
            order.start();
        }
        if let Some(receiver) = self.receiver.borrow_mut().take() {
            let (stop, mut stopped) = oneshot::channel();
            *self.stop.borrow_mut() = Some(stop);
            let owner = Rc::downgrade(self);
            let capture = self.capture.clone();
            let task = tokio::task::spawn_local(async move {
                let mut receiver = receiver;
                loop {
                    tokio::select! {
                        biased;
                        delivery = receiver.recv() => {
                            let Some(delivery) = delivery else {
                                if let Some(owner) = owner.upgrade() {
                                    owner.failure.borrow_mut().get_or_insert_with(|| anyhow!(RequestReportError::DeliveryClosed));
                                }
                                break;
                            };
                            if let Err(error) = capture.accept_report(delivery)
                                && let Some(owner) = owner.upgrade()
                            {
                                owner.failure.borrow_mut().get_or_insert(error);
                            }
                        }
                        _ = &mut stopped => break,
                    }
                }
            });
            *self.task.borrow_mut() = Some(task);
        }
        Ok(())
    }

    /// Await the original backend report barrier and inspect receiver failure.
    pub async fn finish_reports(self: &Rc<Self>) -> Result<()> {
        self.start()?;
        let result = self.backend.finish_reports().await;
        let order = self.error_order.borrow().clone();
        let ordered = match order {
            Some(order) => order.flush().await,
            None => Ok(()),
        };
        self.check_failure(crate::kernel::shutdown::finish_with_shutdown(
            result,
            ordered,
            "error ordering barrier",
        ))
    }

    /// Record that the centralized issuer engaged this run's credit stream.
    /// Direct dispatch and setup aborts never call this, so an unsupported
    /// placement cannot manufacture a fault for a cohort that owns no credit.
    pub(crate) fn note_credit_routing_engaged(&self) {
        self.credit_routing_engaged.set(true);
    }

    fn engaged_credit_transport_fault(&self) -> Option<anyhow::Error> {
        if !self.credit_routing_engaged.get() {
            return None;
        }
        self.credits.transport_fault().map(|fault| {
            anyhow::Error::new(fault).context("credit report stream lost its transport")
        })
    }

    /// Seal the original report cohort and supervise its receiver.
    pub async fn seal_reports(self: &Rc<Self>) -> Result<()> {
        if self.sealed.get() {
            return self.check_failure(Ok(()));
        }
        // Setup can fail before a destination is installed. No reports were
        // admitted then, but the backend still owes its seal before shutdown.
        if self.configured.get() {
            self.start()?;
        }
        let abandoned = self
            .processors
            .borrow()
            .as_ref()
            .map(|processors| processors.begin_abandon())
            .transpose();
        let abandoned = match abandoned {
            Ok(Some(abandoned)) => abandoned.await,
            Ok(None) => Ok(()),
            Err(error) => Err(error),
        };
        let joined_terminals = crate::kernel::shutdown::finish_with_shutdown(
            self.capture.abandon_unjoined_reports(),
            abandoned,
            "processor abandonment",
        );
        // The phase demux has detached after its execution drain. Continue the
        // bounded execution receiver while cleanup seals the final report cohort:
        // producers reserve that capacity before publishing their report tail.
        let seal = self.backend.seal_reports();
        tokio::pin!(seal);
        // Configuration alone does not engage the credit protocol: independent
        // dispatch and setup aborts may configure measurement without issuing a
        // credit. Only an engaged stream makes an unsupported transport fatal.
        let mut has_credits = self.credit_routing_engaged.get();
        let result = loop {
            tokio::select! {
                biased;
                result = &mut seal => {
                    // The credit EOF and backend seal can become ready together.
                    // Inspect the fault on this arm too; otherwise select! could
                    // randomly discard a lost transport behind a successful seal.
                    if let Some(fault) = self.engaged_credit_transport_fault() {
                        break crate::kernel::shutdown::finish_with_shutdown(
                            result,
                            Err(fault),
                            "credit transport seal",
                        );
                    }
                    break result;
                },
                report = self.credits.next_credit_report(), if has_credits => {
                    match report {
                        Some(report) => {
                            if let CreditReportKind::CreditReturn(measured) = report.kind {
                                // No execution credit is returned here a second time.
                                // Any abandoned terminal still supplies its original
                                // scalar/control facts to the capture join.
                                let _ = self.capture.capture_terminal_dispatch(report.uuid, Ok(*measured));
                            }
                        }
                        None => {
                            if let Some(fault) = self.engaged_credit_transport_fault() {
                                break Err(fault);
                            }
                            has_credits = false;
                        },
                    }
                }
            }
        };
        // Every READY notice was admitted before its report acknowledgement.
        // FIFO Stop follows the completed backend barrier and drains those notices.
        // The order owner retains its task if this seal waiter is cancelled.
        let order = self.error_order.borrow().clone();
        let ordered = match order {
            Some(order) => order.close().await,
            None => Ok(()),
        };
        let result =
            crate::kernel::shutdown::finish_with_shutdown(result, ordered, "error ordering seal");
        // The backend barrier accounts for acknowledgements, not channel EOF.
        self.sealed.set(true);
        if let Some(stop) = self.stop.borrow_mut().take() {
            let _ = stop.send(());
        }
        let task = self.task.borrow_mut().take();
        let joined = match task {
            Some(task) => task.await.context("joining scheduled report receiver"),
            None => Ok(()),
        };
        let result =
            crate::kernel::shutdown::finish_with_shutdown(result, joined, "report receiver");
        let result = crate::kernel::shutdown::finish_with_shutdown(
            joined_terminals,
            result,
            "final backend report seal",
        );
        self.check_failure(result)
    }

    fn check_failure(&self, result: Result<()>) -> Result<()> {
        let failure = self.failure.borrow_mut().take();
        if let Some(error) = failure {
            self.has_failed.set(true);
            return crate::kernel::shutdown::finish_with_shutdown(
                Err(error),
                result,
                "backend report barrier",
            );
        }
        if result.is_err() {
            self.has_failed.set(true);
            return result;
        }
        ensure!(
            !self.has_failed.get(),
            "scheduled report failure was already reported"
        );
        Ok(())
    }
}

impl Drop for CaptureReportPump {
    fn drop(&mut self) {
        if let Some(task) = self.task.get_mut().take() {
            task.abort();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Context;

    use aiperf_core::model::exchange::dispatch::{ReplayTerminalStatus, RequestObserver};
    use aiperf_core::request_execution::credit::{
        CreditCancellation, CreditResponses, CreditTransport, CreditTransportFault, RoutedCredit,
    };
    use aiperf_workloads::scheduling::scheduled::{TurnCreditTransport, TurnDispatcher};
    use async_trait::async_trait;

    fn capture() -> Rc<RunCapture> {
        Rc::new(RunCapture::from_policy(
            Rc::new(aiperf_core::clock::SimClock::new()),
            0,
            MetricsConfig::default(),
            RunCapturePolicy {
                is_raw_enabled: false,
                needs_live_record: false,
                needs_adaptive_record: false,
                is_exact_fold: true,
                drops_agentic_overflow_records: false,
            },
            Rc::new(aiperf_core::model::distributed::DirectIssuanceAuthority::new()),
            HashMap::new(),
        ))
    }

    fn dispatcher(backend: Rc<dyn RequestExecutor>) -> Rc<ConfiguredDispatcher> {
        Rc::new(ConfiguredDispatcher::new(
            backend,
            "test-model".into(),
            capture(),
        ))
    }

    fn pump() -> Rc<CaptureReportPump> {
        dispatcher(Rc::new(super::super::test_executor::InertExecutor))
            .reports
            .clone()
    }

    struct AcceptThenLoseCredits;

    #[async_trait(?Send)]
    impl CreditTransport for AcceptThenLoseCredits {
        fn send_credit(&self, _credit: RoutedCredit) -> Result<()> {
            Ok(())
        }

        async fn next_credit_report(
            &self,
        ) -> Option<aiperf_core::request_execution::dispatch::WorkerCreditReport> {
            None
        }

        fn cancel_credits(&self) {}

        fn close_session(&self, _session_id: &str) {}

        fn local_worker_losses(&self) -> u64 {
            0
        }

        fn transport_fault(&self) -> Option<CreditTransportFault> {
            Some(CreditTransportFault::new(
                "injected-test-placement",
                "the accepted credit's report transport was lost",
            ))
        }
    }

    fn dispatcher_with_lost_credits(backend: Rc<dyn RequestExecutor>) -> Rc<ConfiguredDispatcher> {
        Rc::new(ConfiguredDispatcher::new_with_credits(
            backend,
            "test-model".into(),
            capture(),
            Rc::new(AcceptThenLoseCredits),
        ))
    }

    fn route_one_credit(dispatcher: &ConfiguredDispatcher) {
        dispatcher.reports.configure().unwrap();
        dispatcher
            .send_credit(
                crate::capture::fixture_turns::dag_turn(0, None, None),
                CreditCancellation::none(),
                CreditResponses::none(),
            )
            .unwrap();
        assert!(dispatcher.reports.credit_routing_engaged.get());
    }

    fn assert_lost_transport(error: &anyhow::Error) {
        assert!(
            format!("{error:#}").contains("credit transport unavailable"),
            "the seal names the lost transport: {error:#}"
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn setup_failure_still_seals_the_backend_without_starting_a_receiver() {
        let pump = pump();
        pump.configured.set(false);
        assert!(pump.start().is_err());
        pump.seal_reports().await.unwrap();
        assert!(pump.sealed.get());
        assert!(pump.task.borrow().is_none());
        pump.seal_reports().await.unwrap();
    }

    #[tokio::test(flavor = "current_thread")]
    async fn cancelled_processor_waits_keep_the_original_tasks_for_retry() {
        let pump = pump();
        pump.sealed.set(true);
        let (send, receive) = oneshot::channel();
        *pump.processor_seal.borrow_mut() = Some(tokio::spawn(async move {
            receive.await.context("test seal owner closed")
        }));
        {
            let wait = pump.seal_processors();
            tokio::pin!(wait);
            assert!(futures::poll!(wait.as_mut()).is_pending());
        }
        assert!(pump.processor_seal.borrow().is_some());
        assert!(send.send(Vec::new()).is_ok());
        assert!(pump.seal_processors().await.unwrap().is_empty());

        let (send, receive) = oneshot::channel();
        *pump.processor_join.borrow_mut() = Some(tokio::spawn(async move {
            receive.await.context("test join owner closed")?
        }));
        {
            let wait = pump.join_processors();
            tokio::pin!(wait);
            assert!(futures::poll!(wait.as_mut()).is_pending());
        }
        assert!(pump.processor_join.borrow().is_some());
        assert!(send.send(Err(anyhow!("original join failure"))).is_ok());
        assert!(
            pump.join_processors()
                .await
                .unwrap_err()
                .to_string()
                .contains("original join failure")
        );
        assert!(pump.join_processors().await.is_err());
    }

    struct IgnoreObserver;

    impl RequestObserver for IgnoreObserver {
        fn on_arrival(&self, _uuid: Uuid, _arrival_ns: i64, _input: usize, _output: usize) {}
        fn on_admit(&self, _uuid: Uuid, _admit_ns: i64, _reused: usize) {}
        fn on_token(&self, _uuid: Uuid, _at_ns: i64) {}
        fn on_terminal(&self, _uuid: Uuid, _status: ReplayTerminalStatus) {}
    }

    #[tokio::test(flavor = "current_thread")]
    async fn direct_dispatch_without_credits_seals_without_a_transport_fault() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let (release, released) = oneshot::channel();
                let dispatcher = dispatcher(Rc::new(
                    super::super::test_executor::SealPendingExecutor::new(released),
                ));
                dispatcher.reports.configure().unwrap();
                let error = dispatcher
                    .dispatch_turn_cancellable(
                        crate::capture::fixture_turns::dag_turn(0, None, None),
                        &IgnoreObserver,
                        &|_| {},
                        tokio_util::sync::CancellationToken::new(),
                    )
                    .await
                    .expect_err("the inert backend refuses direct execution");
                assert!(
                    error
                        .to_string()
                        .contains("capture fixture accepts no operations")
                );
                assert!(!dispatcher.reports.credit_routing_engaged.get());

                let seal = dispatcher.reports.seal_reports();
                tokio::pin!(seal);
                assert!(
                    futures::poll!(seal.as_mut()).is_pending(),
                    "an unused credit stream must not decide the seal"
                );
                release.send(()).unwrap();
                seal.await.unwrap();
                assert!(dispatcher.reports.sealed.get());
            })
            .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn routed_credit_fault_is_not_discarded_by_an_immediately_ready_seal() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let dispatcher = dispatcher_with_lost_credits(Rc::new(
                    super::super::test_executor::InertExecutor,
                ));
                route_one_credit(&dispatcher);
                let error = dispatcher
                    .reports
                    .seal_reports()
                    .await
                    .expect_err("the ready backend seal must not discard the credit fault");
                assert_lost_transport(&error);
                assert!(dispatcher.reports.has_failed.get());
            })
            .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn routed_credit_fault_fails_the_credit_arm_before_a_pending_seal() {
        tokio::task::LocalSet::new()
            .run_until(async {
                let (_release, released) = oneshot::channel();
                let dispatcher = dispatcher_with_lost_credits(Rc::new(
                    super::super::test_executor::SealPendingExecutor::new(released),
                ));
                route_one_credit(&dispatcher);
                let error = dispatcher
                    .reports
                    .seal_reports()
                    .await
                    .expect_err("a routed credit's lost transport must fail the seal");
                assert_lost_transport(&error);
                assert!(dispatcher.reports.has_failed.get());
            })
            .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn late_routing_failure_prevents_successful_processor_seal() {
        let pump = pump();
        pump.sealed.set(true);
        *pump.processor_seal.borrow_mut() = Some(tokio::spawn(async { Ok(Vec::new()) }));
        pump.fail_processor_routing(anyhow!("late routing failure"));
        assert!(
            pump.seal_processors()
                .await
                .err()
                .unwrap()
                .to_string()
                .contains("late routing failure")
        );
        assert!(pump.join_processors().await.is_err());
    }
}
