// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! How an admitted turn reaches its backend.
//!
//! [`ScheduledRuntime::issue_turn_internal`] owns admission and accounting;
//! a [`TurnPlacement`] owns what happens next. [`AwaitedPlacement`] parks one
//! local future per request for its whole lifetime (`independent`).
//! [`CreditPlacement`] is the centralized single issuer: it
//! routes the turn as a credit through the dispatcher's
//! [`TurnCreditTransport`] and returns to scheduling, and the worker that owns
//! the credit reports back out of band. The turn's capabilities travel with
//! it unchanged on either placement: its per-turn cancellation and its live
//! response observer.

use std::rc::Rc;

use tokio::sync::{mpsc, oneshot};
use tokio_util::sync::CancellationToken;

use crate::scheduling::admission::{AdmissionObserver, AllowanceAdmission};
use crate::timing::scheduler::LocalTaskScheduler;
use aiperf_core::model::exchange::credit::IssuedCredit;
use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
use aiperf_core::model::exchange::measure::RequestTrace;
use aiperf_core::request_execution::credit::{CreditCancellation, CreditResponses};

use crate::scheduling::ledger_facts::DispositionOrigin;

use super::{
    CompletionHandler, FirstTokenHandler, OutstandingCredit, ScheduledRuntime, TerminalRecording,
    TurnLifecycleObserver, UnsettledTurn,
};
use aiperf_core::dispatch::turn::TurnToSend;
use aiperf_core::model::exchange::measure::{
    ModelResponseMetadata, TurnDispatchOutcome, TurnResponseObserver,
};

/// One admitted, accounted turn handed to a placement.
pub struct PlacedTurn {
    pub turn: TurnToSend,
    pub credit: IssuedCredit,
    pub record_index: usize,
    pub issued_ns: i64,
    pub on_first_token: FirstTokenHandler,
    pub on_complete: CompletionHandler,
    pub cancellation: Option<CancellationToken>,
    pub responses: Option<Rc<dyn TurnResponseObserver>>,
    pub turn_lifecycle_observer: Option<Rc<dyn TurnLifecycleObserver>>,
    pub allowance_admission: Option<AllowanceAdmission>,
}

/// Strategy for driving an admitted turn to its terminal settlement.
pub trait TurnPlacement {
    /// Hand `placed` to the backend. Every placed turn settles exactly once
    /// through [`ScheduledRuntime::settle_turn`], including failures.
    fn place(&self, runtime: &Rc<ScheduledRuntime>, placed: PlacedTurn);

    /// Whether turns return out of band on the dispatcher's credit stream,
    /// which the run's single [`super::CreditReturnDemux`] reader routes back
    /// to the phase that issued them.
    fn routes_credits(&self) -> bool;
}

/// One local future per request, awaiting the backend for the request's
/// whole lifetime.
pub struct AwaitedPlacement;

impl TurnPlacement for AwaitedPlacement {
    fn place(&self, runtime: &Rc<ScheduledRuntime>, placed: PlacedTurn) {
        let PlacedTurn {
            turn,
            credit,
            record_index,
            issued_ns,
            on_first_token,
            on_complete,
            cancellation,
            responses,
            turn_lifecycle_observer,
            allowance_admission,
        } = placed;
        let runtime = runtime.clone();
        let mut unsettled = UnsettledTurn::new(
            runtime.clone(),
            turn.uuid,
            DispositionOrigin::DroppedAwaitedDispatch,
        );
        runtime
            .scheduler
            .clone()
            .execute_async(Box::pin(async move {
                // Capture the copyable UUID so dispatch can own `turn`; `credit`
                // retains the lifecycle snapshot.
                let turn_uuid = turn.uuid;
                let recorder = runtime.recorder.clone();
                let clock = runtime.clock.clone();
                let start_ns = runtime.start_ns;
                let first_token = move |ttft_ns: i64| {
                    recorder.borrow_mut().first_token(
                        record_index,
                        clock.now_ns(),
                        start_ns,
                        ttft_ns,
                    );
                    if let Some(observer) = &turn_lifecycle_observer {
                        observer.on_first_token(turn_uuid);
                    }
                    on_first_token(ttft_ns);
                };
                // The captured client HTTP start. The worker captures it at the
                // endpoint-dispatch record boundary; delivery to the workload's
                // installed observer is queued through the report relay and may
                // be dropped under channel pressure.
                let on_transport_start = {
                    let runtime = runtime.clone();
                    move |transport_start_ns: i64| {
                        runtime.report_transport_start(turn_uuid, transport_start_ns);
                    }
                };

                // One cancellation input: the native token goes straight into the
                // endpoint-owned cancellable dispatch. Before response settlement
                // cancellation drops dispatch; during accounting it retains the
                // genuine response through terminal. No bridge task converts it.
                let admission_observer =
                    allowance_admission
                        .as_ref()
                        .map(|allowance| AdmissionObserver {
                            inner: runtime.observer.as_ref(),
                            allowance,
                        });
                let observer: &dyn aiperf_core::model::exchange::dispatch::RequestObserver =
                    admission_observer
                        .as_ref()
                        .map_or(runtime.observer.as_ref(), |observer| observer);
                let dispatch_result = match (cancellation.as_ref(), responses.as_deref()) {
                    (Some(cancellation), _) if cancellation.is_cancelled() => Ok(None),
                    (Some(cancellation), Some(responses)) => {
                        runtime
                            .dispatcher
                            .dispatch_turn_streaming_cancellable_with_start(
                                turn,
                                observer,
                                &first_token,
                                responses,
                                &on_transport_start,
                                cancellation.clone(),
                            )
                            .await
                    }
                    (Some(cancellation), None) => {
                        runtime
                            .dispatcher
                            .dispatch_turn_cancellable_with_start(
                                turn,
                                observer,
                                &first_token,
                                &on_transport_start,
                                cancellation.clone(),
                            )
                            .await
                    }
                    (None, Some(responses)) => runtime
                        .dispatcher
                        .dispatch_turn_streaming_with_start(
                            turn,
                            observer,
                            &first_token,
                            responses,
                            &on_transport_start,
                        )
                        .await
                        .map(Some),
                    (None, None) => runtime
                        .dispatcher
                        .dispatch_turn_with_start(turn, observer, &first_token, &on_transport_start)
                        .await
                        .map(Some),
                };
                let outcome = match dispatch_result {
                    Ok(None) => cancelled_outcome(&runtime, turn_uuid, issued_ns),
                    Ok(Some(outcome)) => outcome,
                    Err(error) => {
                        tracing::warn!(
                            uuid = %turn_uuid,
                            error = %error,
                            "scheduled turn dispatch failed"
                        );
                        failed_outcome(&runtime, turn_uuid, issued_ns, error)
                    }
                };
                runtime
                    .settle_turn(
                        credit,
                        record_index,
                        outcome,
                        on_complete,
                        DispositionOrigin::AwaitedDispatch,
                        &mut unsettled,
                    )
                    .await;
                unsettled.mark_settled();
            }));
    }

    fn routes_credits(&self) -> bool {
        false
    }
}

/// The centralized single issuer: route the turn as a credit and return to
/// scheduling without leaving a future behind.
pub struct CreditPlacement;

impl TurnPlacement for CreditPlacement {
    fn place(&self, runtime: &Rc<ScheduledRuntime>, placed: PlacedTurn) {
        let PlacedTurn {
            turn,
            credit,
            record_index,
            issued_ns,
            on_first_token,
            on_complete,
            cancellation,
            responses,
            turn_lifecycle_observer: _,
            allowance_admission: _,
        } = placed;
        let turn_uuid = turn.uuid;
        // A turn its workload cancelled before issuance never reaches a
        // worker, exactly as the awaited path never dispatches it.
        if cancellation
            .as_ref()
            .is_some_and(CancellationToken::is_cancelled)
        {
            // Issuance already emitted this UUID's `accepted` fact. The
            // witness exists before the task does, so `cancel_all` winning
            // the first poll still leaves exactly one disposition.
            let mut unsettled = UnsettledTurn::new(
                runtime.clone(),
                turn_uuid,
                DispositionOrigin::DroppedCreditSettlement,
            );
            let runtime = runtime.clone();
            runtime
                .scheduler
                .clone()
                .execute_async(Box::pin(async move {
                    let outcome = cancelled_outcome(&runtime, turn_uuid, issued_ns);
                    runtime
                        .settle_turn(
                            credit,
                            record_index,
                            outcome,
                            on_complete,
                            DispositionOrigin::PreCancelledPlacement,
                            &mut unsettled,
                        )
                        .await;
                    unsettled.mark_settled();
                }));
            return;
        }
        // The worker observes one token per credit: the workload's per-turn
        // token (as a child, so cancelling the credit never cancels the
        // workload's turn) or a fresh one. Phase-wide cancellation cancels
        // these tokens, never the run-shared transport, so an overlapping
        // (seamless) phase's credits are untouched.
        let routed_cancellation = cancellation
            .as_ref()
            .map_or_else(CancellationToken::new, CancellationToken::child_token);
        let phase_cancelled = runtime.are_credits_cancelled.get();
        if phase_cancelled {
            routed_cancellation.cancel();
        }
        let cancellation =
            cancellation.map_or_else(CreditCancellation::none, CreditCancellation::from_token);
        let (responses, relay) = ResponseRelay::open(runtime, responses);
        runtime.outstanding_credits.borrow_mut().insert(
            turn_uuid,
            OutstandingCredit {
                credit,
                record_index,
                on_first_token: Rc::from(on_first_token),
                on_complete,
                relay,
                cancellation,
                routed_cancellation: routed_cancellation.clone(),
                phase_cancelled,
                _enrolment: runtime.scheduler.begin_external_task(),
            },
        );
        let send_start_ns = crate::scheduling::credit_timeline::stamp(runtime.clock.as_ref());
        let routed = if runtime.are_credit_reports_closed() {
            // The report stream has ended: a worker could take this credit but
            // never return it, so it is refused before routing and fails the
            // phase rather than stranding its drain enrolment.
            const REPORTS_CLOSED: &str =
                "credit report stream has ended; no worker can return a credit routed now";
            runtime.record_fatal_error(anyhow::anyhow!(REPORTS_CLOSED));
            Err(anyhow::anyhow!(REPORTS_CLOSED))
        } else {
            match runtime.dispatcher.credit_transport() {
                Some(transport) => transport.send_credit(
                    turn,
                    CreditCancellation::from_token(routed_cancellation),
                    responses,
                ),
                None => Err(anyhow::anyhow!(
                    "credit placement selected over a dispatcher with no credit transport"
                )),
            }
        };
        if let Some(send_start_ns) = send_start_ns {
            tracing::debug!(
                target: crate::scheduling::credit_timeline::TARGET,
                uuid = %turn_uuid,
                issued_ns,
                send_start_ns,
                send_ns = runtime.clock.now_ns() - send_start_ns,
                "issuer routed credit"
            );
        }
        if let Err(error) = routed {
            // No worker took the credit, so no worker report can ever remove
            // it. Take it out of the outstanding map now, synchronously, and
            // settle it off the issuing call through the same terminal path a
            // worker-reported failure takes. The queued task owns the drain
            // enrolment and an abort witness, so `cancel_all` before its first
            // poll still releases the enrolment and records one disposition.
            let outstanding = runtime.outstanding_credits.borrow_mut().remove(&turn_uuid);
            if let Some(outstanding) = outstanding {
                runtime.queue_local_settlement(
                    outstanding,
                    move |runtime, credit| runtime.credit_outcome(credit, Err(error)),
                    TerminalRecording::Recorded,
                    DispositionOrigin::RouteFailure,
                );
            }
        }
    }

    fn routes_credits(&self) -> bool {
        true
    }
}

/// Issuer half of a credit's live response observation.
///
/// The worker streams frames on the credit's private unbounded stream; one
/// local task forwards them into the workload's observer with the observer's
/// own backpressure, so a slow observer never parks the worker producing the
/// frames — it only delays this credit's own forwarding. Settlement waits for
/// the forwarder to drain, so the observer sees every frame before the turn's
/// completion runs.
pub struct ResponseRelay {
    drained: Option<oneshot::Receiver<anyhow::Result<()>>>,
}

impl ResponseRelay {
    fn open(
        runtime: &Rc<ScheduledRuntime>,
        observer: Option<Rc<dyn TurnResponseObserver>>,
    ) -> (CreditResponses, Self) {
        let Some(observer) = observer else {
            return (CreditResponses::none(), Self { drained: None });
        };
        let (sender, mut receiver) = mpsc::unbounded_channel();
        let (drained_tx, drained_rx) = oneshot::channel();
        runtime.scheduler.execute_async(Box::pin(async move {
            let mut result = Ok(());
            while let Some(response) = receiver.recv().await {
                let forwarded =
                    match std::future::poll_fn(|context| observer.poll_ready(context)).await {
                        Ok(()) => observer.start_send(response),
                        Err(error) => Err(error),
                    };
                if let Err(error) = forwarded {
                    // The worker may already have sent its last frame and
                    // returned success. Carry the observer's original error to
                    // settlement instead of relying on another worker send.
                    tracing::debug!(error = %error, "response observer refused a credit frame");
                    result = Err(error);
                    break;
                }
            }
            drop(receiver);
            let _ = drained_tx.send(result);
        }));
        (
            CreditResponses::stream(sender),
            Self {
                drained: Some(drained_rx),
            },
        )
    }

    /// The forwarder's completion, when this credit streams responses.
    pub fn into_pending(self) -> Option<oneshot::Receiver<anyhow::Result<()>>> {
        self.drained
    }

    /// A relay for a credit with no response observer.
    pub fn none() -> Self {
        Self { drained: None }
    }
}

/// The terminal a turn cancelled by its owning workload settles with.
pub fn cancelled_outcome(
    runtime: &ScheduledRuntime,
    turn_uuid: uuid::Uuid,
    issued_ns: i64,
) -> TurnDispatchOutcome {
    runtime
        .observer
        .on_terminal(turn_uuid, ReplayTerminalStatus::Canceled);
    TurnDispatchOutcome {
        completion_error: aiperf_core::model::exchange::measure::observe::CompletionError::Absent,
        chat_capture: None,
        start_ns: issued_ns,
        end_ns: runtime.clock.now_ns(),
        last_content_ns: None,
        terminal: ReplayTerminalStatus::Canceled,
        response_text: String::new(),
        model_response: ModelResponseMetadata {
            error_kind: Some("dispatch_cancelled".to_string()),
            error_message: Some("dispatch cancelled by the owning workload".to_string()),
            ..ModelResponseMetadata::default()
        },
        prompt_tokens: None,
        completion_tokens: None,
        http: RequestTrace::default(),
    }
}

/// The terminal a turn whose dispatch failed settles with.
pub fn failed_outcome(
    runtime: &ScheduledRuntime,
    turn_uuid: uuid::Uuid,
    issued_ns: i64,
    error: anyhow::Error,
) -> TurnDispatchOutcome {
    let frozen = error.downcast_ref::<super::OperationDispatchFailure>();
    let terminal = frozen.map_or(ReplayTerminalStatus::Failed, |failure| failure.terminal);
    runtime.observer.on_terminal(turn_uuid, terminal);
    TurnDispatchOutcome {
        completion_error: aiperf_core::model::exchange::measure::observe::CompletionError::Present,
        chat_capture: None,
        start_ns: frozen.map_or(issued_ns, |failure| failure.start_ns),
        end_ns: frozen.map_or_else(|| runtime.clock.now_ns(), |failure| failure.end_ns),
        last_content_ns: None,
        terminal,
        response_text: String::new(),
        model_response: ModelResponseMetadata {
            error_kind: Some("turn_dispatch_error".to_string()),
            error_message: Some(error.to_string()),
            context_overflow: frozen.is_some_and(|failure| failure.context_overflow),
            ..ModelResponseMetadata::default()
        },
        prompt_tokens: None,
        completion_tokens: None,
        http: RequestTrace::default(),
    }
}
