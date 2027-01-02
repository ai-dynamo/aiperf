// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Sole co-located owner of accepted operations and their reporting tails.

use super::*;
use {
    crate::request::turn_execution::report_lifecycle::materialize_operation,
    crate::request::turn_execution::report_lifecycle::relay_execution,
    crate::request::turn_execution::report_lifecycle::run_prepared_command,
};

struct LocalState<S> {
    sink: Rc<S>,
    clock: Rc<dyn Clock>,
    materializer: Option<Rc<dyn CreditMaterializer>>,
    observer: RefCell<Option<Rc<NativeMetricsObserver>>>,
    origin_ns: Cell<Option<i64>>,
    reports: Rc<WorkerReports>,
    jobs: RefCell<JoinSet<()>>,
    cancellation: PlacementCancellation,
    credit_tx: CreditReportTx,
    credit_rx: RefCell<mpsc::UnboundedReceiver<CreditReportEnvelope>>,
    credits: RefCell<HashMap<Uuid, Arc<CreditLease>>>,
    pending_credits: RefCell<VecDeque<RoutedCredit>>,
    sealing: Cell<bool>,
    cleanup: RefCell<Option<std::result::Result<(), String>>>,
}

pub struct CoLocatedExecutor<S> {
    state: Rc<LocalState<S>>,
}

/// Adopt a constructed local sink without adding a transport-owned ledger.
pub fn colocated_executor<S: WorkerSink + 'static>(
    sink: S,
    materializer: Option<Box<dyn CreditMaterializer>>,
    clock: Rc<dyn Clock>,
) -> Rc<dyn RequestExecutor> {
    Rc::new(CoLocatedExecutor::new(sink, materializer, clock))
}

impl<S: WorkerSink + 'static> CoLocatedExecutor<S> {
    pub fn new(
        sink: S,
        materializer: Option<Box<dyn CreditMaterializer>>,
        clock: Rc<dyn Clock>,
    ) -> Self {
        let (main, credit_rx) = mpsc::unbounded_channel();
        Self {
            state: Rc::new(LocalState {
                sink: Rc::new(sink),
                clock,
                materializer: materializer.map(Rc::from),
                observer: RefCell::new(None),
                origin_ns: Cell::new(None),
                reports: Rc::new(WorkerReports::default()),
                jobs: RefCell::new(JoinSet::new()),
                cancellation: PlacementCancellation::new(),
                credit_tx: CreditReportTx { main, worker: 0 },
                credit_rx: RefCell::new(credit_rx),
                credits: RefCell::new(HashMap::new()),
                pending_credits: RefCell::new(VecDeque::new()),
                sealing: Cell::new(false),
                cleanup: RefCell::new(None),
            }),
        }
    }

    #[cfg(any(test, feature = "test-util"))]
    pub fn sink(&self) -> &S {
        self.state.sink.as_ref()
    }

    #[cfg(test)]
    pub(super) fn reports_for_test(&self) -> Rc<WorkerReports> {
        self.state.reports.clone()
    }

    #[cfg(test)]
    pub fn materializer(&self) -> Option<&dyn CreditMaterializer> {
        self.state.materializer.as_deref()
    }

    fn observer(&self) -> Result<Rc<NativeMetricsObserver>> {
        self.state
            .observer
            .borrow()
            .clone()
            .ok_or_else(|| anyhow!("co-located measurement was not configured"))
    }

    fn origin(&self) -> Result<i64> {
        self.state
            .origin_ns
            .get()
            .ok_or_else(|| anyhow!("co-located origin was not configured"))
    }

    fn admit_credit(
        &self,
        credit: RoutedCredit,
    ) -> std::result::Result<(), Box<(anyhow::Error, RoutedCredit)>> {
        let observer = match self.observer() {
            Ok(observer) => observer,
            Err(error) => return Err(Box::new((error, credit))),
        };
        let origin = match self.origin() {
            Ok(origin) => origin,
            Err(error) => return Err(Box::new((error, credit))),
        };
        let uuid = credit.turn.request.uuid;
        let ticket = match self.state.reports.accept(uuid, credit.context.report) {
            Ok(ticket) => ticket,
            Err(error) => return Err(Box::new((error, credit))),
        };
        self.reap();
        let lease = Arc::new(CreditLease::accepted());
        lease.mark_running();
        let command = CreditCommand {
            report_lease: ticket.lease.clone(),
            turn: credit.turn,
            context: credit.context,
            worker: 0,
            events: self.state.credit_tx.clone(),
            lease: lease.clone(),
            cancellation: self.state.cancellation.clone(),
            turn_cancellation: credit.cancellation,
            responses: credit.responses,
        };
        self.state.credits.borrow_mut().insert(uuid, lease);
        let prepared = materialize_credit(
            self.state.materializer.as_deref(),
            self.state.sink.grpc_materialization_policy(),
            command,
            |turn| self.state.sink.materialized_endpoint_url(turn),
        );
        let sink = self.state.sink.clone();
        let materializer = self.state.materializer.clone();
        self.state.jobs.borrow_mut().spawn_local(async move {
            match prepared {
                Ok(command) => {
                    execute_worker_credit(
                        sink,
                        Some(observer),
                        command,
                        None,
                        materializer,
                        origin,
                        ticket,
                    )
                    .await
                }
                Err(failure) => {
                    execute_credit_materialization_failure(
                        sink.clock(),
                        observer,
                        *failure,
                        origin,
                        ticket,
                    )
                    .await
                }
            }
        });
        Ok(())
    }

    fn flush_pending_credits(&self) {
        loop {
            if !self.state.reports.has_tail_capacity() {
                return;
            }
            let credit = self.state.pending_credits.borrow_mut().pop_front();
            let Some(credit) = credit else {
                return;
            };
            if let Err(failure) = self.admit_credit(credit) {
                let (error, credit) = *failure;
                // A deferred placement cannot return its error to the original
                // synchronous caller. Retain it for recovery instead of dropping
                // the credit or claiming that it ran. Seal refuses to complete
                // while this queue is nonempty.
                tracing::error!(%error, "co-located credit admission failed after tail capacity reopened");
                self.state.pending_credits.borrow_mut().push_front(credit);
                return;
            }
        }
    }

    fn reap(&self) {
        while let Some(result) = self.state.jobs.borrow_mut().try_join_next() {
            if result.is_err() {
                tracing::error!("co-located owned task panicked");
            }
        }
    }

    fn scheduled_turn(&self, turn: TurnToSend, model: &str) -> PreparedTurn {
        // Only a gRPC-materializing sink keeps the deferred identity. Building
        // it unconditionally would charge the dominant HTTP path three string
        // clones per turn for a value it discards.
        let deferred = self
            .state
            .sink
            .grpc_materialization_policy()
            .is_some()
            .then(|| aiperf_core::model::exchange::credit::CreditIdentity {
                cache_bust: turn.cache_bust.clone(),
                conversation_id: turn.conversation_id.clone(),
                x_correlation_id: turn.x_correlation_id.clone(),
                turn_index: turn.turn_index,
                num_turns: turn.num_turns,
            });
        let mut prepared = PreparedTurn::from_turn(turn, model);
        if let Some(identity) = deferred {
            prepared.deferred.get_or_insert(identity);
        }
        prepared
    }

    #[allow(clippy::too_many_arguments)]
    async fn execute(
        &self,
        turn: PreparedCreditDispatch,
        mut context: MeasuredContext,
        first: &dyn Fn(i64),
        on_transport_start: Option<&dyn Fn(i64)>,
        responses: Option<&dyn TurnResponseObserver>,
        cancellation: CancellationToken,
    ) -> Result<MeasuredOutcome> {
        let observer = self.observer()?;
        let origin = self.origin()?;
        let uuid = turn.uuid();
        report_lifecycle::wait_for_tail_capacity(&self.state.reports).await;
        let ticket = self.state.reports.accept(uuid, context.report)?;
        self.reap();
        // Materialization stays in submission order, before operation tasks race.
        let prepared = match turn {
            PreparedCreditDispatch::Turn(turn) => materialize_operation(
                self.state.sink.as_ref(),
                self.state.materializer.clone(),
                *turn,
                &mut context,
            ),
            PreparedCreditDispatch::Grpc(dispatch) => {
                Ok((PreparedCreditDispatch::Grpc(dispatch), None))
            }
        };
        let (events, receiver) = mpsc::unbounded_channel();
        let sink = self.state.sink.clone();
        let wants_responses = responses.is_some();
        // The one per-request cancellation scope: a child of whatever token the
        // caller supplied (the placement latch, or the workload's per-turn
        // token). Cancelling it on an early drop must not travel back up, which
        // is why the callers hand in a plain handle rather than building their
        // own child — a second child node would only add tree churn per request.
        let cancellation = cancellation.child_token();
        let mut cancellation_guard = CancellationTokenGuard::new(cancellation.clone());
        self.state
            .jobs
            .borrow_mut()
            .spawn_local(run_prepared_command(
                sink,
                observer,
                prepared,
                uuid,
                context,
                events,
                wants_responses,
                on_transport_start.is_some(),
                cancellation,
                origin,
                ticket,
            ));
        let result = relay_execution(receiver, first, on_transport_start, responses).await;
        if result.is_ok() {
            cancellation_guard.disarm();
        }
        result
    }
}

#[async_trait(?Send)]
impl<S: WorkerSink + 'static> RequestExecutor for CoLocatedExecutor<S> {
    fn report_tail_throttled(&self) -> bool {
        self.state
            .reports
            .run_tail_throttled
            .load(Ordering::Acquire)
    }

    fn supports_transport_start(&self) -> bool {
        // Derive from the actual sink: dry-run and gRPC sinks keep the
        // no-start default, so the workload keeps issue-time scheduling.
        self.state.sink.supports_transport_start()
    }

    fn set_run_origin(&self, origin_ns: i64) -> Result<()> {
        ensure!(
            self.state
                .origin_ns
                .get()
                .is_none_or(|original| original == origin_ns),
            "execution origin differs from its configured value"
        );
        self.state.origin_ns.set(Some(origin_ns));
        self.state.sink.set_run_origin(origin_ns);
        Ok(())
    }

    fn inference_dimensions(&self, turn: &TurnToSend) -> ModelEndpoint {
        WorkerSink::inference_dimensions(self.state.sink.as_ref(), turn)
    }

    fn supports_response_streaming(&self) -> bool {
        WorkerSink::supports_response_streaming(self.state.sink.as_ref())
    }

    fn configure_measurement(
        &self,
        config: MetricsConfig,
        origin_ns: i64,
        reports: mpsc::UnboundedSender<RequestReportDelivery>,
    ) -> Result<()> {
        ensure!(
            self.state.observer.borrow().is_none(),
            "co-located measurement was configured twice"
        );
        RequestExecutor::set_run_origin(self, origin_ns)?;
        self.state.reports.configure(Arc::new(reports))?;
        *self.state.observer.borrow_mut() = Some(Rc::new(NativeMetricsObserver::new(
            self.state.clock.clone(),
            origin_ns,
            config,
        )));
        Ok(())
    }

    fn is_response_settled(&self, uuid: Uuid) -> bool {
        self.state
            .observer
            .borrow()
            .as_ref()
            .is_some_and(|observer| observer.is_response_settled(uuid))
    }

    fn close_session(&self, session_id: &str) {
        if let Some(materializer) = &self.state.materializer {
            materializer.close_session(session_id);
        }
        self.state.sink.close_session(session_id);
    }

    async fn execute_measured(
        &self,
        turn: PreparedTurn,
        context: MeasuredContext,
        first: &dyn Fn(i64),
    ) -> Result<MeasuredOutcome> {
        self.execute(
            PreparedCreditDispatch::Turn(Box::new(turn)),
            context,
            first,
            None,
            None,
            self.state.cancellation.token(),
        )
        .await
    }

    async fn execute_measured_cancellable(
        &self,
        turn: PreparedTurn,
        context: MeasuredContext,
        first: &dyn Fn(i64),
        cancellation: CancellationToken,
    ) -> Result<MeasuredOutcome> {
        self.execute(
            PreparedCreditDispatch::Turn(Box::new(turn)),
            context,
            first,
            None,
            None,
            cancellation,
        )
        .await
    }

    async fn execute_measured_streaming(
        &self,
        turn: PreparedTurn,
        context: MeasuredContext,
        first: &dyn Fn(i64),
        responses: &dyn TurnResponseObserver,
    ) -> Result<MeasuredOutcome> {
        self.execute(
            PreparedCreditDispatch::Turn(Box::new(turn)),
            context,
            first,
            None,
            Some(responses),
            self.state.cancellation.token(),
        )
        .await
    }

    async fn execute_measured_streaming_cancellable(
        &self,
        turn: PreparedTurn,
        context: MeasuredContext,
        first: &dyn Fn(i64),
        responses: &dyn TurnResponseObserver,
        cancellation: CancellationToken,
    ) -> Result<MeasuredOutcome> {
        self.execute(
            PreparedCreditDispatch::Turn(Box::new(turn)),
            context,
            first,
            None,
            Some(responses),
            cancellation,
        )
        .await
    }

    async fn execute_measured_with_start(
        &self,
        turn: PreparedTurn,
        context: MeasuredContext,
        first: &dyn Fn(i64),
        on_transport_start: &dyn Fn(i64),
    ) -> Result<MeasuredOutcome> {
        self.execute(
            PreparedCreditDispatch::Turn(Box::new(turn)),
            context,
            first,
            Some(on_transport_start),
            None,
            self.state.cancellation.token(),
        )
        .await
    }

    async fn execute_measured_cancellable_with_start(
        &self,
        turn: PreparedTurn,
        context: MeasuredContext,
        first: &dyn Fn(i64),
        on_transport_start: &dyn Fn(i64),
        cancellation: CancellationToken,
    ) -> Result<MeasuredOutcome> {
        self.execute(
            PreparedCreditDispatch::Turn(Box::new(turn)),
            context,
            first,
            Some(on_transport_start),
            None,
            cancellation,
        )
        .await
    }

    async fn execute_measured_streaming_with_start(
        &self,
        turn: PreparedTurn,
        context: MeasuredContext,
        first: &dyn Fn(i64),
        responses: &dyn TurnResponseObserver,
        on_transport_start: &dyn Fn(i64),
    ) -> Result<MeasuredOutcome> {
        self.execute(
            PreparedCreditDispatch::Turn(Box::new(turn)),
            context,
            first,
            Some(on_transport_start),
            Some(responses),
            self.state.cancellation.token(),
        )
        .await
    }

    async fn execute_measured_streaming_cancellable_with_start(
        &self,
        turn: PreparedTurn,
        context: MeasuredContext,
        first: &dyn Fn(i64),
        responses: &dyn TurnResponseObserver,
        on_transport_start: &dyn Fn(i64),
        cancellation: CancellationToken,
    ) -> Result<MeasuredOutcome> {
        self.execute(
            PreparedCreditDispatch::Turn(Box::new(turn)),
            context,
            first,
            Some(on_transport_start),
            Some(responses),
            cancellation,
        )
        .await
    }

    async fn execute_turn_measured(
        &self,
        turn: TurnToSend,
        model: &str,
        context: MeasuredContext,
        first: &dyn Fn(i64),
    ) -> Result<MeasuredOutcome> {
        self.execute_measured(self.scheduled_turn(turn, model), context, first)
            .await
    }

    async fn execute_turn_measured_cancellable(
        &self,
        turn: TurnToSend,
        model: &str,
        context: MeasuredContext,
        first: &dyn Fn(i64),
        cancellation: CancellationToken,
    ) -> Result<MeasuredOutcome> {
        self.execute_measured_cancellable(
            self.scheduled_turn(turn, model),
            context,
            first,
            cancellation,
        )
        .await
    }

    async fn execute_turn_measured_with_start(
        &self,
        turn: TurnToSend,
        model: &str,
        context: MeasuredContext,
        first: &dyn Fn(i64),
        on_transport_start: &dyn Fn(i64),
    ) -> Result<MeasuredOutcome> {
        self.execute_measured_with_start(
            self.scheduled_turn(turn, model),
            context,
            first,
            on_transport_start,
        )
        .await
    }

    async fn execute_turn_measured_cancellable_with_start(
        &self,
        turn: TurnToSend,
        model: &str,
        context: MeasuredContext,
        first: &dyn Fn(i64),
        on_transport_start: &dyn Fn(i64),
        cancellation: CancellationToken,
    ) -> Result<MeasuredOutcome> {
        self.execute_measured_cancellable_with_start(
            self.scheduled_turn(turn, model),
            context,
            first,
            on_transport_start,
            cancellation,
        )
        .await
    }

    async fn execute_prepared_grpc_measured(
        &self,
        dispatch: PreparedGrpcDispatch,
        context: MeasuredContext,
        first: &dyn Fn(i64),
    ) -> Result<MeasuredOutcome> {
        self.execute(
            PreparedCreditDispatch::Grpc(Box::new(dispatch)),
            context,
            first,
            None,
            None,
            self.state.cancellation.token(),
        )
        .await
    }

    async fn execute_prepared_grpc_measured_cancellable(
        &self,
        dispatch: PreparedGrpcDispatch,
        context: MeasuredContext,
        first: &dyn Fn(i64),
        cancellation: CancellationToken,
    ) -> Result<MeasuredOutcome> {
        self.execute(
            PreparedCreditDispatch::Grpc(Box::new(dispatch)),
            context,
            first,
            None,
            None,
            cancellation,
        )
        .await
    }

    fn credit_transport(self: Rc<Self>) -> Option<Rc<dyn CreditTransport>> {
        Some(self)
    }

    async fn finish_reports(&self) -> Result<()> {
        ensure!(
            self.state.pending_credits.borrow().is_empty(),
            "cannot finish reports while routed credits await tail capacity"
        );
        let cohort = self.state.reports.cohort();
        let result = self.state.reports.wait(cohort).await;
        self.reap();
        result
    }

    async fn seal_reports(&self) -> Result<()> {
        ensure!(
            self.state.pending_credits.borrow().is_empty(),
            "cannot seal reports while routed credits await tail capacity"
        );
        self.state.reports.accepting.set(false);
        if !self.state.sealing.replace(true) {
            let state = self.state.clone();
            self.state.jobs.borrow_mut().spawn_local(async move {
                state.reports.wait_operations().await;
                let cleanup = std::panic::AssertUnwindSafe(state.sink.shutdown())
                    .catch_unwind()
                    .await;
                *state.cleanup.borrow_mut() = Some(match cleanup {
                    Ok(result) => result.map_err(|error| format!("{error:#}")),
                    Err(_) => Err("transport cleanup panicked".to_owned()),
                });
                state.reports.sealed.set(true);
                state.reports.changed.notify_waiters();
            });
        }
        loop {
            let changed = self.state.reports.changed.notified();
            tokio::pin!(changed);
            changed.as_mut().enable();
            if self.state.reports.sealed.get() {
                break;
            }
            changed.await;
        }
        let reports = self.state.reports.wait(self.state.reports.cohort()).await;
        let cleanup = self.state.cleanup.borrow();
        match (reports, cleanup.as_ref()) {
            (Ok(()), Some(Ok(()))) => Ok(()),
            (Err(error), Some(Err(cleanup))) => {
                Err(error.context(format!("transport cleanup also failed: {cleanup}")))
            }
            (Err(error), _) => Err(error),
            (_, Some(Err(cleanup))) => Err(anyhow!("transport cleanup failed: {cleanup}")),
            _ => Err(anyhow!("transport cleanup did not complete")),
        }
    }

    fn drain_records(&self, end_ns: i64) -> Result<Vec<(Uuid, RecordIngest)>> {
        ensure!(
            self.state.reports.sealed.get() && self.state.reports.entries.borrow().is_empty(),
            "cannot extract observer records before final sealed report completion"
        );
        Ok(self
            .state
            .observer
            .borrow_mut()
            .take()
            .map(|observer| {
                observer
                    .take_finalizer_at(end_ns)
                    .finish_with_records()
                    .records
            })
            .unwrap_or_default())
    }

    async fn shutdown(&self) -> Result<()> {
        ensure!(
            self.state.reports.sealed.get() && self.state.reports.entries.borrow().is_empty(),
            "cannot join execution infrastructure before report seal"
        );
        loop {
            let joined =
                poll_fn(|context| self.state.jobs.borrow_mut().poll_join_next(context)).await;
            match joined {
                Some(Err(_)) => return Err(anyhow!("co-located infrastructure task panicked")),
                Some(Ok(())) => {}
                None => return Ok(()),
            }
        }
    }
}

#[async_trait(?Send)]
impl<S: WorkerSink + 'static> CreditTransport for CoLocatedExecutor<S> {
    fn send_credit(&self, credit: RoutedCredit) -> Result<()> {
        // Match the threaded placement's spill semantics: `send_credit` stays
        // synchronous, but a full report tail stops *admission* rather than
        // accepting another report obligation. The issuer's return receive is
        // the pump that admits the FIFO as processor acknowledgements release
        // bytes; the receive itself remains ungated.
        self.observer()?;
        self.origin()?;
        self.flush_pending_credits();
        if !self.state.reports.has_tail_capacity() {
            self.state.reports.note_tail_throttle();
        }
        if !self.state.reports.has_tail_capacity()
            || !self.state.pending_credits.borrow().is_empty()
        {
            self.state.pending_credits.borrow_mut().push_back(credit);
            return Ok(());
        }
        self.admit_credit(credit).map_err(|failure| {
            let (error, _credit) = *failure;
            error
        })
    }

    async fn next_credit_report(&self) -> Option<WorkerCreditReport> {
        loop {
            // Register before inspecting capacity so an acknowledgement between
            // the flush and the poll cannot strand a deferred credit.
            let changed = self.state.reports.changed.notified();
            tokio::pin!(changed);
            changed.as_mut().enable();
            self.flush_pending_credits();
            // This receive is deliberately *not* gated on the tail: it drains
            // `credit_rx`, including the events an operation needs before it
            // can deliver and release its report. Keep capacity notifications
            // armed even when the FIFO is empty: send_credit may defer work
            // after this receive parks, and select! preconditions do not update
            // while it is pending. A released tail must still wake the pump.
            let envelope = poll_fn(|context| self.state.credit_rx.borrow_mut().poll_recv(context));
            tokio::pin!(envelope);
            let envelope = tokio::select! {
                biased;
                envelope = &mut envelope => envelope,
                () = changed => continue,
            };
            let envelope = envelope?;
            if matches!(
                &envelope.report.kind,
                CreditReportKind::CreditReturn(_) | CreditReportKind::ExecutionDeliveryFailed(_)
            ) && self
                .state
                .credits
                .borrow_mut()
                .remove(&envelope.report.uuid)
                .is_none()
            {
                continue;
            }
            return Some(envelope.report);
        }
    }

    fn cancel_credits(&self) {
        self.state.cancellation.cancel();
    }
    fn close_session(&self, session_id: &str) {
        RequestExecutor::close_session(self, session_id);
    }
    fn local_worker_losses(&self) -> u64 {
        0
    }

    fn transport_fault(
        &self,
    ) -> Option<aiperf_core::request_execution::credit::CreditTransportFault> {
        // The placement retains its report sender for the whole run; EOF is clean.
        None
    }
}
