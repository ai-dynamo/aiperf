// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Worker-local operation settlement followed by the same task's report tail.

use super::*;
use aiperf_core::request_execution::dispatch::PreparedEndpointBinding;

pub(super) struct FrozenOperation<'a> {
    pub execution: Result<MeasuredOutcome>,
    pub report: PendingRequestReport,
    observer: &'a NativeMetricsObserver,
    report_error: Option<RequestReportError>,
}

impl FrozenOperation<'_> {
    pub(super) fn delivery_error(&self) -> RequestReportError {
        self.report_error
            .clone()
            .unwrap_or(RequestReportError::InvalidLifecycle)
    }

    pub(super) fn take_execution(&mut self) -> Result<MeasuredOutcome> {
        std::mem::replace(
            &mut self.execution,
            Err(anyhow!("execution projection already transferred")),
        )
    }

    pub(super) async fn deliver(
        mut self,
        mut ticket: ReportTicket,
        _observer: &NativeMetricsObserver,
    ) {
        match self.report_error.clone() {
            Some(error) => {
                let _ = aiperf_core::request_execution::measure::reconcile_failed_request_report(
                    self.observer,
                    &mut self.report,
                );
                ticket.deliver_result(Err(error)).await;
            }
            None => ticket.deliver(self.observer, &mut self.report).await,
        }
    }
}

pub(super) fn freeze_operation<'a>(
    observer: &'a NativeMetricsObserver,
    mut report: PendingRequestReport,
    settlement: OperationSettlement,
    result: Result<DispatchResult>,
) -> FrozenOperation<'a> {
    let settlement = report.settlement.unwrap_or(settlement);
    let frozen = aiperf_core::request_execution::measure::freeze_request_report(
        observer,
        &mut report,
        settlement,
    );
    let (execution, report_error) = match frozen {
        Ok(observations) => match report.control {
            Some(control) => (
                Ok(MeasuredOutcome {
                    uuid: report.uuid,
                    settlement,
                    observations,
                    control,
                    result,
                }),
                None,
            ),
            None => (
                Err(anyhow!("operation control facts were not frozen")),
                Some(RequestReportError::InvalidLifecycle),
            ),
        },
        Err(error) => (
            Err(anyhow!("freezing accepted operation report: {error:?}")),
            Some(error),
        ),
    };
    FrozenOperation {
        execution,
        report,
        observer,
        report_error,
    }
}

pub(super) fn backend_failure<'a>(
    observer: &'a NativeMetricsObserver,
    clock: &dyn Clock,
    origin_ns: i64,
    uuid: Uuid,
    context: &MeasuredContext,
    error: anyhow::Error,
    terminal: ReplayTerminalStatus,
) -> FrozenOperation<'a> {
    let mut report =
        PendingRequestReport::new(uuid, context.report, context.control_policy.clone());
    aiperf_core::request_execution::measure::begin_measured_request(observer, uuid, context);
    report.control = Some(OperationControlFacts {
        context_overflow: false,
    });
    let _ = report.prove_exchange_absent(
        aiperf_core::request_execution::dispatch::PayloadAbsenceReason::PreparationFailedWithoutPayload,
    );
    let _ = report.prove_response_absent(
        aiperf_core::request_execution::dispatch::PayloadAbsenceReason::PreparationFailedWithoutPayload,
    );
    freeze_operation(
        observer,
        report,
        OperationSettlement {
            terminal,
            at_ns: clock.now_ns().saturating_sub(origin_ns),
        },
        Err(error),
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn drive_operation<'a, S: WorkerSink>(
    sink: &S,
    observer: &'a NativeMetricsObserver,
    dispatch: PreparedCreditDispatch,
    mut context: MeasuredContext,
    on_first_token: &dyn Fn(i64),
    on_transport_start: &dyn Fn(i64),
    responses: Option<&dyn TurnResponseObserver>,
    cancellation: CancellationToken,
    origin_ns: i64,
) -> FrozenOperation<'a> {
    let uuid = dispatch.uuid();
    // This slot outlives the cancellable future, including its unwinding/drop.
    let mut report =
        PendingRequestReport::new(uuid, context.report, context.control_policy.clone());
    let turn = match &dispatch {
        PreparedCreditDispatch::Turn(turn) => turn.as_ref(),
        PreparedCreditDispatch::Grpc(dispatch) => dispatch.turn(),
    };
    report.data_policy = Some(turn.data_policy);
    let PreparedEndpointBinding::Prepared(endpoint) = &turn.endpoint;
    report.prepared_endpoint = Some(endpoint.clone());
    let mut registered = false;
    let operation = async {
        match dispatch {
            PreparedCreditDispatch::Turn(mut turn) => {
                let preparation = sink.prepare_measurement(&mut turn, &mut context)?;
                aiperf_core::request_execution::measure::begin_measured_request(
                    observer, uuid, &context,
                );
                registered = true;
                let result = {
                    let dispatch = sink.dispatch_collect_streaming_with_start(
                        *turn,
                        observer,
                        on_first_token,
                        on_transport_start,
                        responses,
                        &mut report,
                    );
                    tokio::pin!(dispatch);
                    tokio::select! {
                        biased;
                        result = &mut dispatch => result,
                        () = cancellation.cancelled() => {
                            if observer.is_response_settled(uuid) {
                                dispatch.await
                            } else {
                                Err(PlacementCancelled.into())
                            }
                        }
                    }
                };
                // Modeled placement belongs to execution, never to reporting.
                drop(preparation);
                result
            }
            PreparedCreditDispatch::Grpc(dispatch) => {
                let (mut turn, operation) = dispatch.into_parts();
                let preparation = sink.prepare_measurement(&mut turn, &mut context)?;
                let dispatch = PreparedGrpcDispatch::new(turn, operation);
                aiperf_core::request_execution::measure::begin_measured_request(
                    observer, uuid, &context,
                );
                registered = true;
                ensure!(
                    responses.is_none(),
                    "gRPC execution workers do not stream live response frames"
                );
                let result = sink
                    .dispatch_prepared_grpc_collect_cancellable(
                        dispatch,
                        observer,
                        on_first_token,
                        cancellation.clone(),
                        &mut report,
                    )
                    .await;
                drop(preparation);
                result
            }
        }
    };
    let result = std::panic::AssertUnwindSafe(operation).catch_unwind().await;
    let result = match result {
        Ok(result) => result,
        Err(_) => Err(anyhow!("execution operation panicked")),
    };
    let terminal = if result
        .as_ref()
        .err()
        .is_some_and(|error| error.is::<PlacementCancelled>())
    {
        ReplayTerminalStatus::Canceled
    } else {
        result
            .as_ref()
            .map_or(ReplayTerminalStatus::Failed, |result| {
                result.outcome.terminal
            })
    };
    let at_ns = result.as_ref().map_or_else(
        |_| sink.clock().now_ns().saturating_sub(origin_ns),
        |result| result.outcome.end_ns.saturating_sub(origin_ns),
    );
    // Only a failure before entering the producer proves preparation absence.
    // Missing facts after dispatch are not evidence that no payload was made.
    if !registered {
        aiperf_core::request_execution::measure::begin_measured_request(observer, uuid, &context);
        let _ = report.freeze_control(None);
        let reason =
            aiperf_core::request_execution::dispatch::PayloadAbsenceReason::PreparationFailedWithoutPayload;
        let _ = report.prove_exchange_absent(reason);
        let _ = report.prove_response_absent(reason);
    }
    let settlement = report
        .settlement
        .unwrap_or(OperationSettlement { terminal, at_ns });
    // All borrows owned by the inner future have ended here, including typed
    // transport cleanup. The producer reconciles only its surviving evidence.
    let finalized = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        sink.finalize_dispatch_report(&mut report, settlement)
    }));
    match finalized {
        Ok(Ok(())) => {}
        Ok(Err(error)) => {
            report.latch_report_error(error);
            if report.can_stage_native_observations() {
                let _ = report.reject_native_observations();
            }
        }
        Err(_) => {
            report.latch_report_error(RequestReportError::TaskPanicked);
            if report.can_stage_native_observations() {
                let _ = report.reject_native_observations();
            }
        }
    }
    freeze_operation(observer, report, settlement, result)
}

pub(super) fn materialize_operation(
    sink: &impl WorkerSink,
    materializer: Option<Rc<dyn CreditMaterializer>>,
    turn: PreparedTurn,
    context: &mut MeasuredContext,
) -> Result<(PreparedCreditDispatch, Option<MaterializedSessionGuard>)> {
    let Some(identity) = turn.deferred.clone() else {
        return Ok((PreparedCreditDispatch::Turn(Box::new(turn)), None));
    };
    let uuid = turn.request.uuid;
    let materializer =
        materializer.ok_or_else(|| anyhow!("deferred operation has no worker materializer"))?;
    let session = MaterializedSessionGuard::new(materializer.clone(), identity.clone(), uuid);
    let (materialized, operation) = match sink.grpc_materialization_policy() {
        Some(capture) => {
            let (turn, operation) =
                materializer.materialize_grpc(identity, uuid, capture, context.credit_phase)?;
            ensure!(
                turn.uuid == uuid,
                "worker-local gRPC materialization changed authoritative request UUID"
            );
            (turn, Some(operation))
        }
        None => (
            materializer.materialize(identity, uuid, context.credit_phase)?,
            None,
        ),
    };
    context.input_length = materialized.input_length;
    context.metadata.client_input_tokens = Some(materialized.input_tokens);
    context.requested_output_length = materialized.max_output_tokens;
    context.metadata.requested_output_tokens_authored = materialized.max_output_tokens_authored;
    let model = materialized.effective_model.clone();
    let mut prepared = PreparedTurn::from_turn(materialized, &turn.model);
    prepared.request.uuid = uuid;
    prepared.request.cancel_after_ns = turn.request.cancel_after_ns;
    prepared.request.url_index = turn.request.url_index;
    prepared.request.is_final_turn = turn.request.is_final_turn;
    MaterializedDimensions {
        model,
        endpoint_url: sink.materialized_endpoint_url(&prepared),
    }
    .refresh(context);
    let dispatch = match operation {
        Some(operation) => {
            prepared.endpoint_aware = true;
            PreparedCreditDispatch::Grpc(Box::new(PreparedGrpcDispatch::new(prepared, operation)))
        }
        None => PreparedCreditDispatch::Turn(Box::new(prepared)),
    };
    Ok((dispatch, Some(session)))
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn run_prepared_command<S: WorkerSink + 'static>(
    sink: Rc<S>,
    observer: Rc<NativeMetricsObserver>,
    prepared: Result<(PreparedCreditDispatch, Option<MaterializedSessionGuard>)>,
    uuid: Uuid,
    context: MeasuredContext,
    events: mpsc::UnboundedSender<WorkerEvent>,
    wants_responses: bool,
    wants_start: bool,
    cancellation: CancellationToken,
    origin_ns: i64,
    ticket: ReportTicket,
) {
    let first_sent = Cell::new(false);
    let first = |ttft| {
        if !first_sent.replace(true) {
            let _ = events.send(WorkerEvent::FirstToken(ttft));
        }
    };
    // Report the captured client HTTP start to the coordinator before the
    // request is sent. The unbounded send never waits for queue
    // capacity; a closed receiver retains the admission-anchor fallback.
    let transport_start = |start_ns: i64| {
        if wants_start {
            let _ = events.send(WorkerEvent::Started(start_ns));
        }
    };
    let responses = wants_responses.then(|| WorkerResponseObserver::new(events.clone()));
    let (mut frozen, session, typed) = match prepared {
        Ok((dispatch, session)) => {
            let typed = matches!(dispatch, PreparedCreditDispatch::Grpc(_));
            let frozen = drive_operation(
                sink.as_ref(),
                observer.as_ref(),
                dispatch,
                context,
                &first,
                &transport_start,
                responses
                    .as_ref()
                    .map(|responses| responses as &dyn TurnResponseObserver),
                cancellation,
                origin_ns,
            )
            .await;
            (frozen, session, typed)
        }
        Err(error) => (
            backend_failure(
                observer.as_ref(),
                sink.clock(),
                origin_ns,
                uuid,
                &context,
                error,
                ReplayTerminalStatus::Failed,
            ),
            None,
            false,
        ),
    };
    drop(responses);
    ticket.freeze_report(&frozen.report);
    let forwarding = async {
        let mut reply = WorkerReply {
            outcome: frozen.take_execution(),
        };
        let terminal_response = reply
            .outcome
            .as_mut()
            .ok()
            .and_then(|outcome| outcome.result.as_mut().ok())
            .filter(|result| should_commit_terminal(result.outcome.terminal, typed))
            .map(|result| (result.outcome.to_turn_response(), result.grpc_commit.take()));
        if let (Some(session), Some((response, commit))) = (session, terminal_response) {
            if typed {
                let (accepted, acceptance) = oneshot::channel();
                let (commitment, committed) = oneshot::channel();
                if events
                    .send(WorkerEvent::GrpcCompleted(Box::new(GrpcWorkerCompletion {
                        reply,
                        accepted,
                        committed,
                    })))
                    .is_ok()
                    && acceptance.await.is_ok()
                {
                    let result = session.commit(response, commit).await;
                    let _ = commitment.send(result);
                }
            } else {
                if let Err(error) = session.commit(response, commit).await
                    && let Ok(outcome) = &mut reply.outcome
                {
                    outcome.result = Err(error.context("committing materialized operation"));
                }
                let _ = events.send(WorkerEvent::Completed(Box::new(reply)));
            }
        } else {
            let _ = events.send(WorkerEvent::Completed(Box::new(reply)));
        }
    };
    if std::panic::AssertUnwindSafe(forwarding)
        .catch_unwind()
        .await
        .is_err()
    {
        frozen
            .report
            .latch_report_error(RequestReportError::TaskPanicked);
    }
    ticket.operation_done(&frozen.report);
    frozen.deliver(ticket, observer.as_ref()).await;
}

pub(super) async fn execute_credit_materialization_failure(
    clock: &dyn Clock,
    observer: Rc<NativeMetricsObserver>,
    failure: CreditMaterializationFailure,
    origin_ns: i64,
    ticket: ReportTicket,
) {
    let CreditMaterializationFailure {
        uuid,
        worker,
        context,
        events,
        lease,
        error,
    } = failure;
    let _guard = CreditTaskGuard::new(&lease);
    let mut frozen = backend_failure(
        observer.as_ref(),
        clock,
        origin_ns,
        uuid,
        &context,
        error,
        ReplayTerminalStatus::Failed,
    );
    ticket.operation_done(&frozen.report);
    if let Ok(outcome) = frozen.take_execution() {
        events
            .publish_terminal(
                &lease,
                WorkerCreditReport {
                    origin: aiperf_core::request_execution::dispatch::CreditReportOrigin::Worker,
                    uuid,
                    worker,
                    kind: CreditReportKind::CreditReturn(Box::new(outcome)),
                },
            )
            .await;
    }
    frozen.deliver(ticket, observer.as_ref()).await;
}

/// Wait until the worker's unaccepted report tail is back under its budget.
///
/// Registers the notification before checking the predicate so a release that
/// lands between select iterations cannot be missed.
pub(super) async fn wait_for_tail_capacity(reports: &super::WorkerReports) {
    loop {
        let changed = reports.changed.notified();
        tokio::pin!(changed);
        changed.as_mut().enable();
        if reports.has_tail_capacity() {
            return;
        }
        reports.note_tail_throttle();
        changed.await;
    }
}

pub(super) async fn run_worker_loop<S: WorkerSink + 'static>(
    receiver: mpsc::UnboundedReceiver<WorkerMessage>,
    sink: Rc<S>,
    materializer: Option<Box<dyn CreditMaterializer>>,
    clock: Rc<dyn Clock>,
    record_label: Option<Arc<str>>,
    credit_reports: CreditReportTx,
    report_tail_throttled: Arc<AtomicBool>,
) -> bool {
    run_worker_loop_with_reports(
        receiver,
        sink,
        materializer,
        clock,
        record_label,
        credit_reports,
        Rc::new(WorkerReports::with_run_tail_throttled(
            report_tail_throttled,
        )),
    )
    .await
}

pub(super) async fn run_worker_loop_with_reports<S: WorkerSink + 'static>(
    mut receiver: mpsc::UnboundedReceiver<WorkerMessage>,
    sink: Rc<S>,
    materializer: Option<Box<dyn CreditMaterializer>>,
    clock: Rc<dyn Clock>,
    record_label: Option<Arc<str>>,
    credit_reports: CreditReportTx,
    reports: Rc<WorkerReports>,
) -> bool {
    let materializer: Option<Rc<dyn CreditMaterializer>> = materializer.map(Rc::from);
    let mut observer: Option<Rc<NativeMetricsObserver>> = None;
    let mut origin_ns = 0;
    let mut jobs = JoinSet::new();
    let mut tasks = HashMap::new();
    let mut credit_tasks: HashMap<tokio::task::Id, (Uuid, Arc<CreditLease>)> = HashMap::new();
    let mut receiving = true;
    let mut sealing = false;
    let mut explicit_seal = false;
    let mut cleanup_started = false;
    let cleanup = Rc::new(RefCell::new(None::<std::result::Result<(), String>>));
    let mut barriers: Vec<(u64, oneshot::Sender<Result<()>>)> = Vec::new();
    let mut seals: Vec<(u64, oneshot::Sender<Result<()>>)> = Vec::new();
    loop {
        if sealing && reports.operations_done() && !cleanup_started {
            cleanup_started = true;
            let sink = sink.clone();
            let reports = reports.clone();
            let cleanup = cleanup.clone();
            jobs.spawn_local(async move {
                let result = std::panic::AssertUnwindSafe(sink.shutdown())
                    .catch_unwind()
                    .await;
                *cleanup.borrow_mut() = Some(match result {
                    Ok(result) => result.map_err(|error| format!("{error:#}")),
                    Err(_) => Err("worker transport cleanup panicked".to_owned()),
                });
                reports.sealed.set(true);
                reports.changed.notify_waiters();
                false
            });
        }
        barriers.retain_mut(|(cohort, reply)| {
            if reports.cohort_done(*cohort) {
                let (replacement, _) = oneshot::channel();
                let reply = std::mem::replace(reply, replacement);
                let _ = reply.send(reports.cohort_result(*cohort));
                false
            } else {
                true
            }
        });
        if reports.sealed.get() {
            seals.retain_mut(|(cohort, reply)| {
                if !reports.cohort_done(*cohort) {
                    return true;
                }
                let result = reports.cohort_result(*cohort);
                let result = match (result, cleanup.borrow().as_ref()) {
                    (Ok(()), Some(Ok(()))) => Ok(()),
                    (Err(error), Some(Err(cleanup))) => {
                        Err(error.context(format!("transport cleanup also failed: {cleanup}")))
                    }
                    (Err(error), _) => Err(error),
                    (_, Some(Err(cleanup))) => Err(anyhow!("transport cleanup failed: {cleanup}")),
                    _ => Err(anyhow!("transport cleanup did not complete")),
                };
                let (replacement, _) = oneshot::channel();
                let _ = std::mem::replace(reply, replacement).send(result);
                false
            });
        }
        if !receiving && jobs.is_empty() {
            break;
        }
        if receiving && !reports.has_tail_capacity() {
            reports.note_tail_throttle();
        }
        tokio::select! {
            // Admission pauses while the unaccepted report tail is at its budget.
            // The precondition is evaluated only when this `select!`
            // is entered, so the take re-checks capacity on every poll: a tail
            // that reaches the budget while this branch is parked leaves the
            // next message queued instead of admitting it. A throttled take
            // registers no waker: the unconditional `changed` arm re-runs the
            // loop when a worker-side report ticket releases bytes after the
            // record processor acknowledges. Nothing is dropped, reordered or
            // replayed, so a run that never reaches the budget emits
            // byte-identical artifacts.
            message = poll_fn(|cx| {
                if reports.has_tail_capacity() {
                    receiver.poll_recv(cx)
                } else {
                    reports.note_tail_throttle();
                    Poll::Pending
                }
            }), if receiving && reports.has_tail_capacity() => {
                match message {
                    Some(WorkerMessage::Configure { config, origin_ns: origin, reports: sender }) => {
                        if observer.is_some() || reports.configure(sender).is_err() {
                            tracing::error!("execution worker rejected repeated measurement configuration");
                            continue;
                        }
                        origin_ns = origin;
                        sink.set_run_origin(origin);
                        observer = Some(Rc::new(NativeMetricsObserver::new(clock.clone(), origin, config)));
                    }
                    Some(WorkerMessage::Command(command)) => {
                        let WorkerCommand { report_lease, turn, mut context, events, wants_responses, cancellation } = *command;
                        let uuid = turn.request.uuid;
                        let Some(observer) = observer.clone() else {
                            publish_worker_command_error(&events, "measurement was not configured").await; continue;
                        };
                        let ticket = match reports.accept_lease(report_lease) {
                            Ok(ticket) => ticket,
                            Err(error) => { publish_worker_command_error(&events, format!("{error:#}")).await; continue; }
                        };
                        if context.metadata.worker_id.is_none() { context.metadata.worker_id = record_label.clone(); }
                        let prepared = materialize_operation(sink.as_ref(), materializer.clone(), turn, &mut context);
                        let sink = sink.clone();
                        let job = jobs.spawn_local(async move {
                            run_prepared_command(sink, observer, prepared, uuid, context, events,
                                wants_responses, false, cancellation.token(), origin_ns, ticket).await;
                            false
                        });
                        tasks.insert(job.id(), uuid);
                    }
                    Some(WorkerMessage::CancellableGrpc(command)) => {
                        let CancellableGrpcCommand { report_lease, turn, mut context, events, cancellation } = *command;
                        let uuid = turn.request.uuid;
                        let Some(observer) = observer.clone() else {
                            publish_worker_command_error(&events, "measurement was not configured").await; continue;
                        };
                        let ticket = match reports.accept_lease(report_lease) {
                            Ok(ticket) => ticket,
                            Err(error) => { publish_worker_command_error(&events, format!("{error:#}")).await; continue; }
                        };
                        if context.metadata.worker_id.is_none() { context.metadata.worker_id = record_label.clone(); }
                        let prepared = materialize_operation(sink.as_ref(), materializer.clone(), turn, &mut context);
                        let sink = sink.clone();
                        let job = jobs.spawn_local(async move {
                            run_prepared_command(sink, observer, prepared, uuid, context, events,
                                false, false, cancellation, origin_ns, ticket).await;
                            false
                        });
                        tasks.insert(job.id(), uuid);
                    }
                    Some(WorkerMessage::Credit(mut command)) => {
                        let uuid = command.turn.request.uuid;
                        if !command.lease.mark_running() {
                            if command.turn.request.is_final_turn {
                                if let (Some(materializer), Some(identity)) = (&materializer, &command.turn.deferred) {
                                    materializer.close_session(&identity.x_correlation_id);
                                }
                                sink.close_session(&command.turn.runtime_session_id);
                            }
                            // A recovered queued credit never ran an operation.
                            // Retire only its still-unclaimed reporting obligation;
                            // recovery that already owns delivery must not get a duplicate.
                            if command.report_lease.delivery.compare_exchange(0, 4, Ordering::AcqRel, Ordering::Acquire).is_ok() {
                                match reports.accept_lease(command.report_lease.clone()) {
                                    Ok(ticket) => {
                                        if let Some(issue) = command.report_lease.issue.get()
                                            && let Err(error) = issue.forward(command.worker)
                                        {
                                            tracing::error!(%uuid, %error, "recovered queued issue could not be forwarded");
                                            ticket.fail_without_delivery(RequestReportError::DeliveryClosed);
                                        } else {
                                            jobs.spawn_local(async move {
                                                ticket.fail_unstarted(RequestReportError::InvalidLifecycle).await;
                                                true
                                            });
                                        }
                                    }
                                    Err(error) => {
                                        let _ = command.report_lease.failure.set(RequestReportError::InvalidLifecycle);
                                        command.report_lease.delivery.store(3, Ordering::Release);
                                        tracing::error!(%uuid, error = %error, "worker rejected recovered queued report");
                                    },
                                }
                            }
                            continue;
                        }
                        let Some(observer) = observer.clone() else { continue; };
                        let ticket = match reports.accept_lease(command.report_lease.clone()) {
                            Ok(ticket) => ticket,
                            Err(error) => { tracing::error!(%uuid, error = %error, "worker rejected accepted credit"); continue; }
                        };
                        if let Some(issue) = command.report_lease.issue.get()
                            && let Err(error) = issue.forward(command.worker)
                        {
                            tracing::error!(%uuid, %error, "worker could not forward owned issue");
                            command.lease.mark_abandoned();
                            if command.turn.request.is_final_turn {
                                if let (Some(materializer), Some(identity)) = (&materializer, &command.turn.deferred) {
                                    materializer.close_session(&identity.x_correlation_id);
                                }
                                sink.close_session(&command.turn.runtime_session_id);
                            }
                            ticket.fail_without_delivery(RequestReportError::DeliveryClosed);
                            let events = command.events;
                            let lease = command.lease;
                            jobs.spawn_local(async move {
                                publish_abandoned_credit(&events, uuid, &lease).await;
                                true
                            });
                            continue;
                        }
                        // Credit reports leave through their own retained owner,
                        // not the worker's drain. Stamp actual execution identity
                        // before measurement, including materialization failures.
                        if command.context.metadata.worker_id.is_none() {
                            command.context.metadata.worker_id = record_label.clone();
                        }
                        let lease = command.lease.clone();
                        let prepared = materialize_credit(materializer.as_deref(), sink.grpc_materialization_policy(), *command,
                            |turn| sink.materialized_endpoint_url(turn));
                        let sink = sink.clone();
                        let materializer = materializer.clone();
                        let label = record_label.clone();
                        let job = jobs.spawn_local(async move {
                            match prepared {
                                Ok(command) => execute_worker_credit(sink, Some(observer), command, label,
                                    materializer, origin_ns, ticket).await,
                                Err(failure) => execute_credit_materialization_failure(sink.clock(), observer,
                                    *failure, origin_ns, ticket).await,
                            }
                            true
                        });
                        tasks.insert(job.id(), uuid);
                        credit_tasks.insert(job.id(), (uuid, lease));
                    }
                    Some(WorkerMessage::FinishReports { cohort, reply }) => barriers.push((cohort, reply)),
                    Some(WorkerMessage::SealReports { cohort, reply }) => {
                        reports.accepting.set(false); sealing = true; explicit_seal = true;
                        seals.push((cohort, reply));
                    }
                    Some(WorkerMessage::CloseSession(session)) => {
                        if reports.sealed.get() {
                            reports.failures.borrow_mut().push((reports.cohort(), Uuid::nil(), RequestReportError::InvalidLifecycle));
                        } else {
                            if let Some(materializer) = &materializer { materializer.close_session(&session); }
                            sink.close_session(&session);
                        }
                    }
                    Some(WorkerMessage::Drain { end_ns, reply }) => {
                        let result = if !reports.sealed.get() || !reports.entries.borrow().is_empty() {
                            Err(anyhow!("cannot extract observer records before final sealed report completion"))
                        } else {
                            observer.take().context("sealed observer already extracted").map(|observer| {
                                let mut records = observer.take_finalizer_at(end_ns).finish_with_records().records;
                                for (_, record) in &mut records { attribute_worker(Some(record), record_label.as_deref()); }
                                records
                            })
                        };
                        let _ = reply.send(result);
                    }
                    Some(WorkerMessage::TransferRecords { end_ns, reply }) => {
                        let result = (|| -> Result<()> {
                            ensure!(reports.sealed.get() && reports.entries.borrow().is_empty(),
                                "cannot transfer observer records before final sealed report completion");
                            let destination = reports.sender.borrow().clone()
                                .context("sealed observer lacks its paired report destination")?;
                            let observer = observer.take().context("sealed observer already extracted")?;
                            let mut records = observer.take_finalizer_at(end_ns).finish_with_records().records;
                            for (_, record) in &mut records { attribute_worker(Some(record), record_label.as_deref()); }
                            destination.transfer_records(records)
                        })();
                        let _ = reply.send(result);
                    }
                    #[cfg(any(test, feature = "test-util"))]
                    Some(WorkerMessage::PauseWorker { entered, release }) => { let _ = entered.send(()); let _ = release.await; }
                    #[cfg(feature = "test-util")]
                    Some(WorkerMessage::CreditTaskStats { reply }) => {
                        let abandoned = credit_tasks.values().filter(|(_, lease)| lease.current_state() == CreditState::Abandoned).count();
                        let _ = reply.send((credit_tasks.len(), abandoned));
                    }
                    #[cfg(test)]
                    Some(WorkerMessage::PanicWorker) => panic!("injected execution worker panic"),
                    None => { receiving = false; sealing = true; reports.accepting.set(false); }
                }
            }
            joined = jobs.join_next_with_id(), if !jobs.is_empty() => {
                match joined {
                    Some(Ok((id, _))) => {
                        tasks.remove(&id);
                        if let Some((uuid, lease)) = credit_tasks.remove(&id)
                            && lease.current_state() == CreditState::Abandoned
                        { publish_abandoned_credit(&credit_reports, uuid, &lease).await; }
                    }
                    Some(Err(error)) => {
                        let id = error.id();
                        if let Some(uuid) = tasks.remove(&id) { tracing::error!(%uuid, "owned execution/report task panicked"); }
                        if let Some((uuid, lease)) = credit_tasks.remove(&id) {
                            publish_abandoned_credit(&credit_reports, uuid, &lease).await;
                        }
                    }
                    None => {}
                }
            }
            // Re-arm admission as soon as the processor releases report-tail
            // bytes. `enable()` before the check closes the lost-wakeup window
            // between select iterations, so a paused worker cannot stall.
            _ = wait_for_tail_capacity(&reports), if receiving && !reports.has_tail_capacity() => {}
            () = reports.changed.notified() => {}
        }
    }
    explicit_seal && matches!(cleanup.borrow().as_ref(), Some(Ok(())))
}

#[async_trait(?Send)]
impl<B: ExecutionSinkBuilder> RequestExecutor for ThreadPerCoreExecutor<B> {
    fn report_tail_throttled(&self) -> bool {
        self.report_tail_throttled.load(Ordering::Acquire)
    }

    fn execution_workers(&self) -> &[ExecutionWorker] {
        &self.execution_workers
    }

    fn is_response_settled(&self, _uuid: Uuid) -> bool {
        false
    }
    fn set_run_origin(&self, origin: i64) -> Result<()> {
        ensure!(
            self.run_origin_ns
                .get()
                .is_none_or(|original| original == origin),
            "execution origin differs from its configured value"
        );
        self.run_origin_ns.set(Some(origin));
        Ok(())
    }
    fn inference_dimensions(&self, turn: &TurnToSend) -> ModelEndpoint {
        WorkerSink::inference_dimensions(&self.dimension_sink, turn)
    }
    fn supports_response_streaming(&self) -> bool {
        WorkerSink::supports_response_streaming(&self.dimension_sink)
    }
    fn configure_measurement(
        &self,
        config: MetricsConfig,
        origin_ns: i64,
        reports: mpsc::UnboundedSender<RequestReportDelivery>,
    ) -> Result<()> {
        let reports: Arc<dyn RequestReportDestination> = Arc::new(reports);
        self.configure_worker_measurement(config, origin_ns, vec![reports; self.inflight.len()])
    }
    fn configure_worker_measurement(
        &self,
        config: MetricsConfig,
        origin_ns: i64,
        reports: Vec<Arc<dyn RequestReportDestination>>,
    ) -> Result<()> {
        ensure!(
            self.report_senders.borrow().is_none(),
            "measurement was configured twice"
        );
        let senders = self.senders.borrow();
        let senders = senders
            .as_ref()
            .ok_or_else(|| anyhow!("execution backend is shut down"))?;
        ensure!(
            reports.len() == senders.len(),
            "report destination count differs from execution worker count"
        );
        RequestExecutor::set_run_origin(self, origin_ns)?;
        // Retain the identical destinations for never-delivered recovery reports.
        // Configuration failure closes admission through the caller's startup path.
        *self.report_senders.borrow_mut() = Some(reports.clone());
        for (sender, reports) in senders.iter().zip(reports) {
            sender
                .send(WorkerMessage::Configure {
                    config: config.clone(),
                    origin_ns,
                    reports,
                })
                .map_err(|_| anyhow!("execution worker rejected measurement configuration"))?;
        }
        Ok(())
    }
    async fn execute_measured(
        &self,
        turn: PreparedTurn,
        context: MeasuredContext,
        first: &dyn Fn(i64),
    ) -> Result<MeasuredOutcome> {
        self.execute_command(turn, context, first, None, None).await
    }
    async fn execute_measured_cancellable(
        &self,
        turn: PreparedTurn,
        context: MeasuredContext,
        first: &dyn Fn(i64),
        cancellation: CancellationToken,
    ) -> Result<MeasuredOutcome> {
        self.execute_command(turn, context, first, None, Some(cancellation))
            .await
    }
    async fn execute_measured_streaming(
        &self,
        turn: PreparedTurn,
        context: MeasuredContext,
        first: &dyn Fn(i64),
        responses: &dyn TurnResponseObserver,
    ) -> Result<MeasuredOutcome> {
        self.execute_command(turn, context, first, Some(responses), None)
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
        self.execute_command(turn, context, first, Some(responses), Some(cancellation))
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
    fn credit_transport(self: Rc<Self>) -> Option<Rc<dyn CreditTransport>> {
        Some(self)
    }
    fn close_session(&self, session: &str) {
        CreditTransport::close_session(self, session);
    }
    async fn finish_reports(&self) -> Result<()> {
        self.report_barrier(false).await
    }
    async fn seal_reports(&self) -> Result<()> {
        self.admission_closed.set(true);
        self.report_barrier(true).await
    }
    fn drain_records(&self, end_ns: i64) -> Result<Vec<(Uuid, RecordIngest)>> {
        ensure!(
            self.reports_sealed.get(),
            "cannot extract records before final sealed report completion"
        );
        let senders = self
            .senders
            .borrow()
            .as_ref()
            .cloned()
            .ok_or_else(|| anyhow!("execution backend is shut down"))?;
        let mut replies = Vec::new();
        let mut errors = Vec::new();
        for sender in &senders {
            let (reply, receive) = std::sync::mpsc::sync_channel(1);
            if sender.send(WorkerMessage::Drain { end_ns, reply }).is_err() {
                errors.push("execution worker rejected sealed record extraction".to_owned());
            } else {
                replies.push(receive);
            }
        }
        let mut records = Vec::new();
        for reply in replies {
            match reply.recv() {
                Ok(Ok(worker)) => records.extend(worker),
                Ok(Err(error)) => errors.push(format!("{error:#}")),
                Err(_) => errors.push("worker closed before sealed record extraction".to_owned()),
            }
        }
        ensure!(
            errors.is_empty(),
            "record extraction failed: {}",
            errors.join("; ")
        );
        Ok(records)
    }
    fn transfer_records(&self, end_ns: i64) -> Result<()> {
        ensure!(
            self.reports_sealed.get(),
            "cannot transfer records before final sealed report completion"
        );
        let senders = self
            .senders
            .borrow()
            .as_ref()
            .cloned()
            .context("execution backend is shut down")?;
        let mut replies = Vec::new();
        let mut errors = Vec::new();
        for sender in &senders {
            let (reply, receive) = std::sync::mpsc::sync_channel(1);
            if sender
                .send(WorkerMessage::TransferRecords { end_ns, reply })
                .is_err()
            {
                errors.push("execution worker rejected paired observer transfer".to_owned());
            } else {
                replies.push(receive);
            }
        }
        for reply in replies {
            match reply.recv() {
                Ok(Ok(())) => {}
                Ok(Err(error)) => errors.push(format!("{error:#}")),
                Err(_) => errors.push("worker closed before paired observer transfer".to_owned()),
            }
        }
        ensure!(
            errors.is_empty(),
            "observer transfer failed: {}",
            errors.join("; ")
        );
        Ok(())
    }
    async fn shutdown(&self) -> Result<()> {
        ensure!(
            self.reports_sealed.get(),
            "cannot join execution infrastructure before report seal"
        );
        drop(self.senders.borrow_mut().take());
        let threads = self.threads.take();
        #[cfg(any(test, feature = "test-util"))]
        let inventory = crate::kernel::thread_inventory::current();
        tokio::task::spawn_blocking(move || {
            #[cfg(any(test, feature = "test-util"))]
            {
                crate::kernel::thread_inventory::observe(inventory, || join_worker_threads(threads))
            }
            #[cfg(not(any(test, feature = "test-util")))]
            join_worker_threads(threads)
        })
        .await
        .map_err(|_| anyhow!("execution infrastructure join task panicked"))?
    }
}

impl<B: ExecutionSinkBuilder> ThreadPerCoreExecutor<B> {
    pub(super) fn register_report(
        &self,
        worker: usize,
        uuid: Uuid,
        sequence: u64,
        demand: aiperf_core::request_execution::dispatch::ReportDemand,
    ) -> Result<Arc<ReportLease>> {
        ensure!(
            self.report_senders.borrow().is_some(),
            "report delivery was not configured"
        );
        let mut registry = self.report_registries[worker].borrow_mut();
        registry.prune();
        // A UUID whose obligation already resolved must not fail the duplicate
        // check below.
        if registry
            .leases
            .get(&uuid)
            .is_some_and(|lease| lease.delivery.load(Ordering::Acquire) == 2)
        {
            registry.leases.remove(&uuid);
        }
        ensure!(
            !registry.leases.contains_key(&uuid),
            "request UUID already owns a report obligation"
        );
        let lease = ReportLease::new(uuid, sequence, demand);
        registry.leases.insert(uuid, lease.clone());
        registry.order.push_back(uuid);
        Ok(lease)
    }

    pub(super) fn recover_worker_reports(&self, worker: usize) {
        let leases: Vec<_> = self.report_registries[worker]
            .borrow()
            .leases
            .values()
            .cloned()
            .collect();
        for lease in leases {
            let state = lease.delivery.load(Ordering::Acquire);
            if matches!(state, 2..=4) {
                continue;
            }
            if lease
                .delivery
                .compare_exchange(state, 4, Ordering::AcqRel, Ordering::Acquire)
                .is_err()
            {
                continue;
            }
            let _ = lease.failure.set(RequestReportError::TaskPanicked);
            if matches!(state, 1 | 6) {
                // Already delivered to the run pump. Losing its acknowledgement
                // is a backend failure, not permission to deliver a second row.
                lease.delivery.store(3, Ordering::Release);
                continue;
            }
            if let Some(issue) = lease.issue.get()
                && let Err(error) = issue.forward(worker)
            {
                tracing::error!(uuid = %lease.uuid, %error, "recovery could not forward owned issue");
                lease.delivery.store(3, Ordering::Release);
                continue;
            }
            let (accepted, acknowledgement) = oneshot::channel();
            let sender = self
                .report_senders
                .borrow()
                .as_ref()
                .and_then(|senders| senders.get(worker))
                .cloned();
            if sender.is_some_and(|sender| {
                sender
                    .deliver(RequestReportDelivery {
                        uuid: lease.uuid,
                        result: Err(RequestReportError::TaskPanicked),
                        accepted,
                    })
                    .is_ok()
            }) {
                self.recovery_report_acks
                    .borrow_mut()
                    .push(RecoveryReportAck {
                        lease,
                        acknowledgement,
                    });
            } else {
                lease.delivery.store(3, Ordering::Release);
            }
        }
    }

    pub(super) async fn finish_recovered_reports(&self, cohort: u64) {
        let acknowledgements = {
            let mut all = self.recovery_report_acks.borrow_mut();
            let mut current = Vec::new();
            let mut later = Vec::new();
            for acknowledgement in all.drain(..) {
                if acknowledgement.lease.sequence <= cohort {
                    current.push(acknowledgement);
                } else {
                    later.push(acknowledgement);
                }
            }
            *all = later;
            current
        };
        for RecoveryReportAck {
            lease,
            acknowledgement,
        } in acknowledgements
        {
            let _ = acknowledgement.await;
            lease.delivery.store(3, Ordering::Release);
        }
    }

    pub(super) fn origin(&self) -> Result<i64> {
        self.run_origin_ns
            .get()
            .ok_or_else(|| anyhow!("execution origin is not configured"))
    }
    pub(super) fn next_submission(&self) -> Result<u64> {
        ensure!(
            !self.admission_closed.get(),
            "execution admission is closed"
        );
        let sequence = self
            .submission_sequence
            .get()
            .checked_add(1)
            .ok_or_else(|| anyhow!("execution acceptance sequence exhausted"))?;
        self.submission_sequence.set(sequence);
        Ok(sequence)
    }
    fn scheduled_turn(&self, turn: TurnToSend, model: &str) -> PreparedTurn {
        // Only a gRPC-materializing sink keeps the deferred identity. Building
        // it unconditionally would charge the dominant HTTP path three string
        // clones per turn for a value it discards.
        let deferred = self
            .dimension_sink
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
    async fn execute_command(
        &self,
        turn: PreparedTurn,
        context: MeasuredContext,
        first: &dyn Fn(i64),
        responses: Option<&dyn TurnResponseObserver>,
        external_cancellation: Option<CancellationToken>,
    ) -> Result<MeasuredOutcome> {
        self.origin()?;
        let sequence = self.next_submission()?;
        let cancellation = external_cancellation.unwrap_or_default().child_token();
        if cancellation.is_cancelled() {
            CreditTransport::close_session(self, &turn.runtime_session_id);
            return Err(PlacementCancelled.into());
        }
        let uuid = turn.request.uuid;
        let session = turn.runtime_session_id.clone();
        let (worker, sender, _inflight, _settle) = {
            let senders = self.senders.borrow();
            let senders = senders
                .as_ref()
                .ok_or_else(|| anyhow!("execution backend is shut down"))?;
            let worker = self.route_via_centralized_router(&turn)?;
            (
                worker,
                senders[worker].clone(),
                InflightGuard::new(&self.inflight[worker].inflight),
                CentralizedSettleGuard {
                    adapter: &self.centralized_router,
                    worker,
                    uuid,
                },
            )
        };
        let report_lease = self.register_report(worker, uuid, sequence, context.report)?;
        let mut admission = PendingReportAdmission {
            registry: &self.report_registries[worker],
            uuid,
            accepted: false,
        };
        let (events, receiver) = mpsc::unbounded_channel();
        let mut guard = CancellationTokenGuard::new(cancellation.clone());
        // Use the token-carrying command for every admitted request, so external
        // cancellation reaches the operation even while the caller relays frames.
        let command = if self.dimension_sink.grpc_materialization_policy().is_some() {
            WorkerMessage::CancellableGrpc(Box::new(CancellableGrpcCommand {
                report_lease,
                turn,
                context,
                events,
                cancellation: cancellation.clone(),
            }))
        } else {
            let placement = PlacementCancellation::from_token(cancellation.clone());
            WorkerMessage::Command(Box::new(WorkerCommand {
                report_lease,
                turn,
                context,
                events,
                wants_responses: responses.is_some(),
                cancellation: placement,
            }))
        };
        // An unbounded lane never blocks, so there is nothing to race the
        // cancellation against: check it, then hand the command over. The
        // ordering the biased select enforced is preserved — a cancelled
        // placement still refuses the command before it reaches the worker.
        let accepted = if cancellation.is_cancelled() {
            Ok(false)
        } else {
            sender.send(command).map(|()| true)
        };
        let accepted = match accepted {
            Ok(accepted) => accepted,
            Err(_) => {
                return Err(anyhow!("worker stopped before accepting operation"));
            }
        };
        if !accepted {
            CreditTransport::close_session(self, &session);
            return Err(PlacementCancelled.into());
        }
        // No await between queue acceptance and custody transfer. A dropped
        // accepted waiter must leave its report owned by the worker.
        admission.accepted = true;
        let result = relay_execution(receiver, first, None, responses).await;
        if result.is_ok() {
            guard.disarm();
        }
        result
    }
    async fn report_barrier(&self, seal: bool) -> Result<()> {
        let cohort = self.submission_sequence.get();
        let senders = self
            .senders
            .borrow()
            .as_ref()
            .cloned()
            .ok_or_else(|| anyhow!("execution backend is shut down"))?;
        let mut errors = Vec::new();
        let mut replies = Vec::new();
        for (worker, sender) in senders.iter().enumerate() {
            let (reply, receive) = oneshot::channel();
            let message = if seal {
                WorkerMessage::SealReports { cohort, reply }
            } else {
                WorkerMessage::FinishReports { cohort, reply }
            };
            if sender.send(message).is_err() {
                self.handle_worker_exit(WorkerExitNotice {
                    worker,
                    reason: WorkerExitReason::Unexpected,
                });
                errors.push("worker rejected report barrier".to_owned());
            } else {
                replies.push((worker, receive));
            }
        }
        for (worker, reply) in replies {
            match reply.await {
                Ok(Ok(())) => {}
                Ok(Err(error)) => errors.push(format!("{error:#}")),
                Err(_) => {
                    self.handle_worker_exit(WorkerExitNotice {
                        worker,
                        reason: WorkerExitReason::Unexpected,
                    });
                    errors.push("worker closed before report barrier".to_owned());
                }
            }
        }
        self.finish_recovered_reports(cohort).await;
        let mut outstanding = false;
        for registry in &self.report_registries {
            for lease in registry
                .borrow()
                .leases
                .values()
                .filter(|lease| lease.sequence <= cohort)
            {
                let state = lease.delivery.load(Ordering::Acquire);
                if !matches!(state, 2 | 3) {
                    outstanding = true;
                }
                if let Some(error) = lease.failure.get() {
                    errors.push(format!("report {} failed: {error:?}", lease.uuid));
                }
            }
        }
        if outstanding {
            errors.push("accepted report cohort remains unresolved".to_owned());
        }
        if seal && !outstanding {
            self.reports_sealed.set(true);
        }
        ensure!(
            errors.is_empty(),
            "execution/report barrier failed: {}",
            errors.join("; ")
        );
        Ok(())
    }
}

pub(super) async fn relay_execution(
    mut events: mpsc::UnboundedReceiver<WorkerEvent>,
    on_first_token: &dyn Fn(i64),
    on_transport_start: Option<&dyn Fn(i64)>,
    responses: Option<&dyn TurnResponseObserver>,
) -> Result<MeasuredOutcome> {
    while let Some(event) = events.recv().await {
        match event {
            WorkerEvent::Started(start_ns) => {
                if let Some(on_transport_start) = on_transport_start {
                    on_transport_start(start_ns);
                }
            }
            WorkerEvent::FirstToken(ttft) => on_first_token(ttft),
            WorkerEvent::Response(response) => {
                let responses = responses
                    .ok_or_else(|| anyhow!("worker sent an unrequested response frame"))?;
                poll_fn(|context| responses.poll_ready(context)).await?;
                responses.start_send(response)?;
            }
            WorkerEvent::Completed(reply) => return reply.outcome,
            WorkerEvent::GrpcCompleted(completion) => {
                let GrpcWorkerCompletion {
                    reply,
                    accepted,
                    committed,
                } = *completion;
                accepted
                    .send(())
                    .map_err(|_| anyhow!("worker dropped gRPC completion acceptance"))?;
                let mut outcome = reply.outcome?;
                if let Err(error) = committed
                    .await
                    .map_err(|_| anyhow!("worker dropped gRPC commitment"))?
                {
                    outcome.result = Err(error.context("committing terminal gRPC response"));
                }
                return Ok(outcome);
            }
        }
    }
    Err(anyhow!(
        "execution delivery closed before an accepted operation settled"
    ))
}
