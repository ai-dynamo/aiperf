// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native graph producer lifetime and residual report reconciliation.

use super::*;
use aiperf_core::model::exchange::dispatch::ObservedRequestScalars;
use aiperf_core::request_execution::dispatch::DispatchResult;

#[cfg(test)]
#[path = "operation_tests.rs"]
mod tests;

/// Actual graph transport command; no scheduler, credit, or placement adapter.
pub enum GraphPreparedDispatch {
    Http(Box<PreparedTurn>),
    Grpc(Box<PreparedGrpcDispatch>),
}

impl GraphPreparedDispatch {
    /// Select baseline replay semantics from the actual prepared endpoint,
    /// never from response shape: Anthropic thinking and tool blocks must not
    /// be treated as OpenAI reasoning to strip from a successor. A Responses
    /// terminal failure event can override this baseline in the outcome.
    pub(crate) fn replay_text_policy(&self) -> GraphReplayTextPolicy {
        match self {
            Self::Http(turn) => {
                let PreparedEndpointBinding::Prepared(reference) = &turn.endpoint;
                if reference.endpoint_id.as_str() == "chat" {
                    GraphReplayTextPolicy::AnswerElseReasoning
                } else {
                    GraphReplayTextPolicy::Flat
                }
            }
            Self::Grpc(_) => GraphReplayTextPolicy::Flat,
        }
    }
}

/// Borrowed services used only while the original operation is polled.
pub struct GraphDispatchEnvironment<'a> {
    pub transport: &'a dyn Dispatcher,
    pub observer: &'a dyn RequestObserver,
    pub first: &'a dyn Fn(i64),
    pub clock: &'a dyn Clock,
    pub run_origin_ns: i64,
}

#[derive(Debug, thiserror::Error)]
#[error("graph operation cancelled")]
struct GraphOperationCancelled;

/// Cancellation belongs to the graph execution waiter, not its report tail.
pub struct GraphOperationWaiter(pub CancellationToken);

impl Drop for GraphOperationWaiter {
    fn drop(&mut self) {
        self.0.cancel();
    }
}

/// Kept outside both caught futures by the original native graph task.
pub struct GraphRequestReport {
    pub pending: PendingRequestReport,
    observer: Rc<NativeMetricsObserver>,
}

impl GraphRequestReport {
    pub fn new(observer: Rc<NativeMetricsObserver>, pending: PendingRequestReport) -> Self {
        Self { pending, observer }
    }

    pub async fn dispatch(
        &mut self,
        dispatch: GraphPreparedDispatch,
        cancellation: CancellationToken,
        environment: GraphDispatchEnvironment<'_>,
    ) -> (
        Result<DispatchResult>,
        OperationSettlement,
        Result<Option<ObservedRequestScalars>, RequestReportError>,
    ) {
        let GraphDispatchEnvironment {
            transport,
            observer,
            first,
            clock,
            run_origin_ns,
        } = environment;
        let uuid = self.pending.uuid;
        let result = {
            let operation = async {
                match dispatch {
                    GraphPreparedDispatch::Http(turn) => {
                        let dispatch =
                            transport.dispatch_collect(*turn, observer, first, &mut self.pending);
                        tokio::pin!(dispatch);
                        tokio::select! {
                            biased;
                            result = &mut dispatch => result,
                            () = cancellation.cancelled() => {
                                if self.observer.is_response_settled(uuid) {
                                    dispatch.await
                                } else {
                                    Err(GraphOperationCancelled.into())
                                }
                            }
                        }
                    }
                    GraphPreparedDispatch::Grpc(dispatch) => {
                        transport
                            .dispatch_prepared_grpc_collect_cancellable(
                                *dispatch,
                                observer,
                                first,
                                cancellation,
                                &mut self.pending,
                            )
                            .await
                    }
                }
            };
            std::panic::AssertUnwindSafe(operation)
                .catch_unwind()
                .await
                .unwrap_or_else(|_| Err(anyhow!("graph transport operation panicked")))
        };
        // All producer borrows and cancellation guards have actually left scope.
        let fallback = OperationSettlement {
            terminal: result.as_ref().map_or_else(
                |error| {
                    if error.is::<GraphOperationCancelled>() {
                        ReplayTerminalStatus::Canceled
                    } else {
                        ReplayTerminalStatus::Failed
                    }
                },
                |result| result.outcome.terminal,
            ),
            at_ns: result.as_ref().map_or_else(
                |_| clock.now_ns().saturating_sub(run_origin_ns),
                |result| result.outcome.end_ns.saturating_sub(run_origin_ns),
            ),
        };
        let settlement = self.pending.settlement.unwrap_or(fallback);
        let observations = self.freeze(transport, settlement);
        let settlement = self.pending.settlement.unwrap_or(settlement);
        (result, settlement, observations)
    }

    /// The actual producer future must have ended before this hook runs.
    pub fn freeze(
        &mut self,
        transport: &dyn Dispatcher,
        settlement: OperationSettlement,
    ) -> Result<Option<ObservedRequestScalars>, RequestReportError> {
        let finalized = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            transport.finalize_dispatch_report(&mut self.pending, settlement)
        }))
        .unwrap_or(Err(RequestReportError::TaskPanicked));
        if let Err(error) = finalized {
            self.pending.latch_report_error(error);
            // An unfinished recovery is not an authoritative empty observation set.
            // Preserve facts the producer already staged or emitted successfully.
            if self.pending.can_stage_native_observations() {
                let _ = self.pending.reject_native_observations();
            }
        }
        let settlement = self.pending.settlement.unwrap_or(settlement);
        let observations =
            freeze_request_report(self.observer.as_ref(), &mut self.pending, settlement);
        if let Err(error) = &observations {
            self.pending.latch_report_error(error.clone());
        }
        observations
    }

    pub async fn complete(
        &mut self,
        required_counts: bool,
    ) -> Result<ReadyRequestReport, RequestReportError> {
        let completed = std::panic::AssertUnwindSafe(async {
            if required_counts && self.pending.report_error().is_none() {
                let counts =
                    std::mem::replace(&mut self.pending.counts, RequestTokenCounts::NotRequested);
                self.pending.counts = match counts {
                    RequestTokenCounts::Pending(counts) => RequestTokenCounts::Ready(
                        counts
                            .resolve_required()
                            .await
                            .map_err(RequestReportError::TokenCounts)?,
                    ),
                    counts => counts,
                };
            }
            complete_request_report(self.observer.as_ref(), &mut self.pending).await
        })
        .catch_unwind()
        .await
        .unwrap_or(Err(RequestReportError::TaskPanicked));
        if let Err(error) = &completed {
            self.pending.latch_report_error(error.clone());
            let _ = reconcile_failed_request_report(self.observer.as_ref(), &mut self.pending);
        }
        completed
    }

    /// Explicit original-owner reconciliation after its caught future ends.
    /// Never invoked by Drop and never retries client count work.
    pub fn reconcile(&mut self) -> Result<(), RequestReportError> {
        reconcile_failed_request_report(self.observer.as_ref(), &mut self.pending)
    }
}
