// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! One native graph node's original operation and independently owned report.

use super::*;
use crate::graph::execution::report_tasks::GraphReportRegistration;
use aiperf_results::playback::bundle::PlaybackArtifactFailure;
use {
    crate::graph::execution::operation::GraphPreparedDispatch,
    crate::graph::execution::operation::GraphRequestReport,
};
use {
    crate::graph::execution::terminal_capture::GraphResponseFacts,
    crate::graph::execution::terminal_capture::GraphTerminalContext,
};

#[derive(Clone, Copy, PartialEq, Eq)]
struct OriginalModelTerminal {
    uuid: Uuid,
    terminal: ReplayTerminalStatus,
    start_ns: i64,
    end_ns: i64,
}

/// Reserves causal evidence at the producer terminal, not its reporting return.
struct PlaybackTerminalObserver {
    sink: Rc<EngineGraphSink>,
    uuid: Uuid,
    node_id: String,
    original: Cell<Option<OriginalModelTerminal>>,
    failed: Cell<bool>,
    taken: Cell<bool>,
    reservation:
        RefCell<Option<crate::graph::execution::playback_capture::ordering::ReservedModelTerminal>>,
}

impl PlaybackTerminalObserver {
    fn new(sink: Rc<EngineGraphSink>, uuid: Uuid, node_id: String) -> Self {
        Self {
            sink,
            uuid,
            node_id,
            original: Cell::new(None),
            failed: Cell::new(false),
            taken: Cell::new(false),
            reservation: RefCell::new(None),
        }
    }

    fn reserve(
        &self,
        terminal: ReplayTerminalStatus,
        elapsed_ns: Option<u64>,
        at_ns: i64,
    ) -> Result<(), RequestReportError> {
        let observed_ns = at_ns
            .checked_add(self.sink.run_origin_ns)
            .and_then(|at| u64::try_from(at).ok())
            .ok_or(RequestReportError::InvalidLifecycle)?;
        let mut capture = self
            .sink
            .playback_capture
            .try_borrow_mut()
            .map_err(|_| RequestReportError::InvalidLifecycle)?;
        // An absent capture is a deliberately disabled optional artifact (budget
        // exhaustion or an earlier degradation), never a required-evidence
        // failure: this node simply records no reservation.
        let Some(capture) = capture.as_mut() else {
            return Ok(());
        };
        let mut slot = self
            .reservation
            .try_borrow_mut()
            .map_err(|_| RequestReportError::InvalidLifecycle)?;
        *slot = Some(
            capture
                .reserve_model_call_terminal(
                    &self.node_id,
                    // The record-level settlement, deliberately: a post-send
                    // policy cancellation settles Failed (the errored 499
                    // record, per the transport-boundary parity rule) and is
                    // recorded as "failed" here even though the reply-status
                    // tail below resolves the graph node as cancelled.
                    match terminal {
                        ReplayTerminalStatus::Completed => "completed",
                        ReplayTerminalStatus::Rejected => "rejected",
                        ReplayTerminalStatus::Canceled => "cancelled",
                        ReplayTerminalStatus::Failed => "failed",
                    },
                    elapsed_ns,
                    observed_ns,
                )
                .map_err(|_| RequestReportError::InvalidLifecycle)?,
        );
        Ok(())
    }

    fn take_reservation(
        &self,
        fallback: OperationSettlement,
    ) -> Result<
        Option<crate::graph::execution::playback_capture::ordering::ReservedModelTerminal>,
        RequestReportError,
    > {
        if self.taken.replace(true) || self.failed.get() {
            return Err(RequestReportError::InvalidLifecycle);
        }
        if self.original.get().is_none() {
            // Prewire failure/cancellation has no producer-known wire span.
            self.reserve(fallback.terminal, None, fallback.at_ns)?;
        }
        // `None` is the disabled-capture case: the required report proceeds
        // without an optional playback reservation.
        self.reservation
            .try_borrow_mut()
            .map_err(|_| RequestReportError::InvalidLifecycle)
            .map(|mut slot| slot.take())
    }
}

impl RequestObserver for PlaybackTerminalObserver {
    fn on_arrival(&self, _: Uuid, _: i64, _: usize, _: usize) {}
    fn on_admit(&self, _: Uuid, _: i64, _: usize) {}
    fn on_token(&self, _: Uuid, _: i64) {}
    fn on_terminal(&self, _: Uuid, _: ReplayTerminalStatus) {}

    fn on_operation_settled(
        &self,
        uuid: Uuid,
        terminal: ReplayTerminalStatus,
        original_start_ns: i64,
        original_end_ns: i64,
    ) {
        let original = OriginalModelTerminal {
            uuid,
            terminal,
            start_ns: original_start_ns,
            end_ns: original_end_ns,
        };
        if uuid != self.uuid || original_end_ns < original_start_ns {
            self.failed.set(true);
            return;
        }
        if let Some(previous) = self.original.get() {
            if previous != original {
                self.failed.set(true);
            }
            return;
        }
        // Independent of Pending settlement and report freeze success. A failed
        // reservation never permits a later callback/finalizer to invent one.
        self.original.set(Some(original));
        let reserved = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.reserve(
                terminal,
                Some(original_end_ns.abs_diff(original_start_ns)),
                original_end_ns,
            )
        }));
        if !matches!(reserved, Ok(Ok(()))) {
            self.failed.set(true);
        }
    }
}

#[cfg(test)]
#[path = "node_task_tests.rs"]
mod tests;

pub(super) struct AcceptedGraphNode {
    pub(super) node_id: String,
    /// Shared authored node handed over from the sink's bound map. Ownership
    /// moves into the accepted task as an `Rc` pointer instead of a deep clone.
    pub(super) node: Rc<LlmNode>,
    pub(super) context: GraphDispatchContext,
    pub(super) uuid: Uuid,
    pub(super) issue: Option<GraphNodeIssueAssociation>,
    pub(super) selected_text_authorized: bool,
    pub(super) max_output_tokens: usize,
    pub(super) input_tokens: Option<u64>,
}

impl AcceptedGraphNode {
    fn terminal(&self) -> GraphTerminalContext<'_> {
        GraphTerminalContext {
            node_id: &self.node_id,
            node: &self.node,
            context: &self.context,
            uuid: self.uuid,
            issue: self.issue,
            selected_text_authorized: self.selected_text_authorized,
            max_output_tokens: self.max_output_tokens,
            input_tokens: self.input_tokens,
        }
    }
}

/// Resources retained by the original accepted node task through reconciliation.
pub(super) struct AcceptedGraphOperation {
    pub(super) transport: Rc<dyn Dispatcher>,
    pub(super) dispatch: GraphPreparedDispatch,
    pub(super) report: GraphRequestReport,
    pub(super) registration: GraphReportRegistration,
    pub(super) cancellation: CancellationToken,
    pub(super) first: tokio::sync::oneshot::Sender<()>,
    pub(super) reply: tokio::sync::oneshot::Sender<Result<GraphReply<OpenAiChatMessage>>>,
}

impl EngineGraphSink {
    pub(super) async fn run_accepted_node(
        self: Rc<Self>,
        node: AcceptedGraphNode,
        operation: AcceptedGraphOperation,
    ) -> Result<ReportCompletionReceipt, RequestReportError> {
        let AcceptedGraphOperation {
            transport,
            dispatch,
            mut report,
            registration,
            cancellation,
            first,
            reply,
        } = operation;
        // Pending survives unwinding of dispatch, required capture, ordinary
        // completion, and publication. Reconciliation is explicit below.
        let result = std::panic::AssertUnwindSafe(async {
            let is_profiling = node.context.trace_subphase == TraceSubphase::Profiling;
            let first = RefCell::new(Some(first));
            let mut delivery_failure = None;
            let first_failure = RefCell::new(None);
            let on_first = |_: i64| {
                if let Some(first) = first.borrow_mut().take() {
                    if is_profiling
                        && self
                            .events
                            .emit(GraphExecutionEvent::FirstToken {
                                trace_id: self.trace_id.clone(),
                                uuid: node.uuid,
                            })
                            .is_err()
                    {
                        *first_failure.borrow_mut() = Some(RequestReportError::DeliveryClosed);
                    }
                    let _ = first.send(());
                }
            };
            let playback_observer = (is_profiling && self.playback_capture.borrow().is_some())
                .then(|| {
                    Rc::new(PlaybackTerminalObserver::new(
                        self.clone(),
                        node.uuid,
                        node.node_id.clone(),
                    ))
                });
            let request_observer: Rc<dyn RequestObserver> = match &playback_observer {
                Some(playback) => Rc::new(aiperf_core::dispatch::observer::ObserverTee::new(vec![
                    self.request_observer.clone(),
                    playback.clone(),
                ])),
                None => self.request_observer.clone(),
            };
            let started_ns = self.clock.now_ns();
            let replay_text_policy = dispatch.replay_text_policy();
            let (result, settlement, observations) = report
                .dispatch(
                    dispatch,
                    cancellation,
                    super::operation::GraphDispatchEnvironment {
                        transport: transport.as_ref(),
                        observer: request_observer.as_ref(),
                        first: &on_first,
                        clock: self.clock.as_ref(),
                        run_origin_ns: self.run_origin_ns,
                    },
                )
                .await;
            if let Some(idle) = &self.idle_observer {
                idle.on_terminal_at(node.uuid, settlement.terminal, settlement.at_ns);
            }
            let facts = result.as_ref().ok().map(|result| GraphResponseFacts {
                start_ns: result.outcome.start_ns,
                end_ns: result.outcome.end_ns,
                terminal: result.outcome.terminal,
                provider_origin: result.provider_origin,
            });
            let request_started_ns = facts.map_or(started_ns, |facts| facts.start_ns);
            if let (Ok(observations), Some(control)) = (observations, report.pending.control)
                && is_profiling
                && self
                    .events
                    .emit(GraphExecutionEvent::NodeFinished {
                        trace_id: self.trace_id.clone(),
                        node_id: Some(node.node_id.clone()),
                        issue: node.issue,
                        finished: GraphNodeFinished {
                            uuid: node.uuid,
                            phase: self.phase,
                            request_started_ns,
                            latency_started_ns: observations
                                .and_then(|observations| observations.dispatch_start_ns)
                                .map_or(request_started_ns, |start| {
                                    start.saturating_add(self.run_origin_ns)
                                }),
                            run_origin_ns: self.run_origin_ns,
                            settlement,
                            control,
                            observations,
                            has_response: result.is_ok(),
                        },
                    })
                    .is_err()
            {
                delivery_failure = Some(RequestReportError::DeliveryClosed);
            }
            let ordinal = self.reports.reserve_ordinal(is_profiling)?;
            if settlement.terminal == ReplayTerminalStatus::Completed {
                accumulate_prefix_cache_blocks(
                    &mut self.prefix_cache_blocks.borrow_mut(),
                    node.context.phase,
                    node.context.trace_subphase,
                    metadata_u64(&node.node, "theoretical_prefix_cache_hit_blocks")
                        .map(|value| value as i64),
                    metadata_u64(&node.node, "theoretical_prefix_cache_total_blocks")
                        .map(|value| value as i64),
                );
            }
            // A post-send policy cancellation settles the record as an
            // errored RequestCancellationError (499) at the transport
            // boundary, but the graph's reply-status tail treats cancellation
            // as neither errored nor completed: recognize it by the
            // outcome's cancellation evidence, not the record terminal.
            let cancelled_outcome = settlement.terminal == ReplayTerminalStatus::Canceled
                || result.as_ref().ok().is_some_and(|result| {
                    result.outcome.terminal == ReplayTerminalStatus::Failed
                        && result.outcome.model_response.error_kind.as_deref() == Some("cancelled")
                });
            if is_profiling
                && let Some(entry) = self.branch_roster.get(&node.node_id)
                && let Some(session) = self.branch_outcomes.borrow_mut().get_mut(&entry.session)
            {
                // Oracle `callback_handler.py` classifies a child only on its
                // `is_final_turn` return: an error there is `on_child_errored`,
                // a success `on_child_leaf_reached`. An earlier turn's error
                // neither completes nor errors the session. A cancellation is
                // left unclassified.
                match settlement.terminal {
                    ReplayTerminalStatus::Completed => session.terminal_ok |= entry.terminal,
                    ReplayTerminalStatus::Canceled => {}
                    _ if cancelled_outcome => {}
                    ReplayTerminalStatus::Rejected | ReplayTerminalStatus::Failed => {
                        session.errored |= entry.terminal
                    }
                }
            }
            registration.set_retained_bytes(report.pending.retained_bytes());
            registration.operation_finished();
            let is_overflow = self.phase == Phase::Warmup
                && facts.is_some()
                && settlement.terminal == ReplayTerminalStatus::Failed
                && report
                    .pending
                    .control
                    .is_some_and(|control| control.context_overflow);
            let execution = match result {
                Ok(result) if result.provider_origin.is_some() => {
                    Err(TraceError::ProviderFailure.into())
                }
                Ok(result) => Ok(match result.outcome.terminal {
                    ReplayTerminalStatus::Completed => {
                        self.capture_reply_tokens(
                            &node.node,
                            result.outcome.captured_reply_tokens(),
                        );
                        completed_graph_reply(result.outcome, replay_text_policy)
                    }
                    ReplayTerminalStatus::Canceled => GraphReply::cancelled(),
                    // The matched string is the outcome's public projection of
                    // `ErrorKind::Cancelled` (via `absorb_transport_error`).
                    // The typed kind is not on `TurnDispatchOutcome`, but it is
                    // reachable at this seam: `report.pending.error_details`
                    // still carries `kind: ErrorKind` here, and this function
                    // already reads `report.pending.control` alongside it.
                    // Matching the typed kind instead of the string would be a
                    // local change, not a core API change — it is deferred, not
                    // forced.
                    //
                    // Ordered before the warmup-overflow arm deliberately. The
                    // two are disjoint in practice: overflow is classified on
                    // the error *message* (via `freeze_control` ->
                    // `is_context_overflow_response`), and a cancelled exchange
                    // carries "HTTP operation cancelled", which no default
                    // overflow substring matches. Even if a user-set substring
                    // did match, resolving the cancellation first is the
                    // correct answer, since a cancelled warmup node must not
                    // complete the trace early.
                    ReplayTerminalStatus::Failed
                        if result.outcome.model_response.error_kind.as_deref()
                            == Some("cancelled") =>
                    {
                        GraphReply::cancelled()
                    }
                    ReplayTerminalStatus::Failed | ReplayTerminalStatus::Rejected
                        if is_overflow =>
                    {
                        GraphReply::trace_completed()
                    }
                    ReplayTerminalStatus::Failed | ReplayTerminalStatus::Rejected => {
                        GraphReply::failed()
                    }
                }),
                Err(_) if settlement.terminal == ReplayTerminalStatus::Canceled => {
                    Ok(GraphReply::cancelled())
                }
                Err(error) => Err(error),
            };
            let ready = if let Some(playback) = &playback_observer {
                let required = async {
                    let reservation = playback.take_reservation(settlement)?;
                    let ready = report.complete(true).await?;
                    let (input_tokens, output_tokens) = {
                        let ingest = ready
                            .ingest
                            .as_ref()
                            .ok_or(RequestReportError::MissingRequestedIngest)?;
                        (ingest.tokens.input, ingest.tokens.output_sequence_length())
                    };
                    Ok::<_, RequestReportError>((ready, reservation, input_tokens, output_tokens))
                }
                .await;
                match required {
                    Ok((ready, reservation, input_tokens, output_tokens)) => {
                        // The optional playback capture's admission/ordering failure
                        // disables the capture and is latched for the bundle failure
                        // marker; it never replaces the completed required report.
                        // A node whose capture was disabled while it was in
                        // flight has no reservation to complete; its report
                        // still publishes.
                        let completion = match reservation {
                            Some(reservation) => {
                                let mut capture_cell = self.playback_capture.borrow_mut();
                                capture_cell.as_mut().map(|capture| {
                                    capture.complete_model_call_terminal(
                                        reservation,
                                        input_tokens,
                                        output_tokens,
                                    )
                                })
                            }
                            None => None,
                        };
                        let failed = match completion {
                            Some(Ok(receipt)) => receipt.wait().await.is_err(),
                            Some(Err(_)) => true,
                            None => false,
                        };
                        if failed {
                            *self.playback_capture.borrow_mut() = None;
                            self.playback_capture_failure
                                .set(Some(PlaybackArtifactFailure::CaptureFailed));
                        }
                        Some(ready)
                    }
                    Err(error) => {
                        report.pending.latch_report_error(error.clone());
                        // Evidence failure prevents a successful causal reply,
                        // but never replaces an existing provider/tool error or
                        // a genuine failed/cancelled operation classification.
                        let execution = match execution {
                            Err(original) => Err(original
                                .context(format!("required graph model evidence failed: {error}"))),
                            Ok(original)
                                if matches!(
                                    original.status,
                                    aiperf_workloads::graph::sink::GraphReplyStatus::Completed
                                        | aiperf_workloads::graph::sink::GraphReplyStatus::TraceCompleted
                                ) =>
                            {
                                Err(anyhow!("required graph model evidence failed: {error}"))
                            }
                            original => original,
                        };
                        let _ = reply.send(execution);
                        return Err(error);
                    }
                }
            } else {
                None
            };
            // The original native task keeps running if this execution waiter was
            // cancelled, dropped, or force-aborted after receiving the reply.
            let _ = reply.send(execution);
            let ready = match ready {
                Some(ready) => ready,
                None => report.complete(false).await?,
            };
            registration.set_retained_bytes(ready.retained_bytes());
            let receipt = ready.receipt;
            let publication = match facts {
                Some(facts) => self.finish_response_report(node.terminal(), facts, ready, ordinal),
                None => self.finish_failed_report(node.terminal(), ready, ordinal),
            };
            if let Err(error) = publication {
                let _ = self.events.emit(GraphExecutionEvent::ReportFailure {
                    trace_id: self.trace_id.clone(),
                    error: error.to_string(),
                });
                return Err(RequestReportError::DeliveryClosed);
            }
            if let Some(error) = delivery_failure.or(first_failure.into_inner()) {
                return Err(error);
            }
            Ok(receipt)
        })
        .catch_unwind()
        .await
        .unwrap_or(Err(RequestReportError::TaskPanicked));
        let reconciled = report.reconcile();
        match (result, reconciled) {
            (Ok(receipt), Ok(())) => Ok(receipt),
            (Err(error), _) | (Ok(_), Err(error)) => Err(error),
        }
    }
}
