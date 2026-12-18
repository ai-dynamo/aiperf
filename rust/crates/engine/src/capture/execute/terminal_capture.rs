// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Independent operation control and authoritative ready-report capture.

use aiperf_core::request_execution::dispatch::MeasuredOutcome;
use anyhow::Context;
use anyhow::{Result, anyhow, ensure};
use std::rc::Rc;
use uuid::Uuid;
use {
    crate::capture::execute::capture::CapturePhaseProcessor,
    crate::capture::execute::capture::RunCapture,
};
use {
    aiperf_core::model::exchange::dispatch::ReplayTerminalStatus,
    aiperf_core::model::exchange::measure::TurnDispatchOutcome,
};
use {
    aiperf_core::request_execution::dispatch::IngestDemand,
    aiperf_core::request_execution::dispatch::IngestReceipt,
    aiperf_core::request_execution::dispatch::PayloadReceipt,
    aiperf_core::request_execution::dispatch::ReadyRequestReport,
    aiperf_core::request_execution::dispatch::ReportCompletionReceipt,
    aiperf_core::request_execution::dispatch::RequestReportDelivery,
    aiperf_core::request_execution::dispatch::RequestReportError,
};

impl RunCapture {
    /// Join coordinator disposition with the independently delivered ready report.
    /// Local live fanout is attached by the receiving capture, never transported.
    pub fn accept_disposition(
        self: &Rc<Self>,
        disposition: super::capture::RecordDisposition,
        fanout: Option<Rc<super::live_fanout::LiveFanout>>,
    ) -> Result<()> {
        self.validate_disposition(&disposition)?;
        let uuid = disposition.credit.turn_uuid;
        let mut slots = self.report_slots.borrow_mut();
        let slot = slots
            .get_mut(&uuid)
            .context("disposition lacks its capture issue")?;
        ensure!(
            slot.terminal.is_none(),
            "scheduled terminal delivered twice"
        );
        ensure!(
            disposition.settlement.is_none_or(|settlement| {
                settlement.terminal == disposition.outcome.terminal
                    && slot.settlement.is_none_or(|ready| ready == settlement)
            }) && disposition
                .control
                .is_none_or(|control| { slot.control.is_none_or(|ready| ready == control) }),
            "record disposition and report authority differ"
        );
        slot.settlement = disposition.settlement.or(slot.settlement);
        slot.control = disposition.control.or(slot.control);
        if let Some(retry_of) = disposition.retry_of {
            self.retry_links.borrow_mut().insert(uuid, retry_of);
        }
        if let Some(settlement) = disposition.settlement
            && settlement.terminal == ReplayTerminalStatus::Canceled
        {
            self.cancel_pending_request(uuid, self.origin_ns.saturating_add(settlement.at_ns));
        }
        slot.terminal = Some(super::capture::CaptureTerminal {
            credit: disposition.credit,
            outcome: disposition.outcome,
            phase: disposition.phase,
            identity: disposition.identity,
            has_credit_timestamp: disposition.has_credit_timestamp,
            fanout,
        });
        drop(slots);
        self.finish_ready_report(uuid)
    }

    /// Join the original measured operation's terminal control facts into capture.
    pub fn capture_terminal_dispatch(
        &self,
        uuid: Uuid,
        measured: Result<MeasuredOutcome>,
    ) -> Result<TurnDispatchOutcome> {
        let measured = match measured {
            Ok(measured) => measured,
            Err(error) => {
                if let Some(slot) = self.report_slots.borrow_mut().get_mut(&uuid) {
                    slot.execution_delivery_failed = true;
                }
                return Err(error);
            }
        };
        ensure!(
            measured.uuid == uuid,
            "scheduled operation identity mismatch"
        );
        if let Some(slot) = self.report_slots.borrow_mut().get_mut(&uuid) {
            ensure!(
                slot.settlement
                    .is_none_or(|settlement| settlement == measured.settlement)
                    && slot
                        .control
                        .is_none_or(|control| control == measured.control),
                "scheduled operation and report authority differ"
            );
            slot.settlement = Some(measured.settlement);
            slot.control = Some(measured.control);
        }
        if measured.settlement.terminal == ReplayTerminalStatus::Canceled {
            self.cancel_pending_request(
                uuid,
                self.origin_ns.saturating_add(measured.settlement.at_ns),
            );
        }
        self.context_overflow
            .borrow_mut()
            .insert(uuid, measured.control.context_overflow);
        if self.adaptive_issued.borrow_mut().remove(&uuid) {
            let request_started_ns = measured
                .result
                .as_ref()
                .map(|result| result.outcome.start_ns)
                .unwrap_or_else(|_| {
                    measured.observations.as_ref().map_or(
                        self.origin_ns.saturating_add(measured.settlement.at_ns),
                        |observed| {
                            self.origin_ns.saturating_add(
                                observed
                                    .dispatch_start_ns
                                    .unwrap_or(observed.credit_issued_ns),
                            )
                        },
                    )
                });
            let effective_started_ns = self
                .request_starts
                .borrow()
                .get(&uuid)
                .copied()
                .flatten()
                .unwrap_or(request_started_ns);
            let sample = measured.observations.as_ref().and_then(|observed| {
                aiperf_workloads::adaptive::RequestSample::from_request_scalars(
                    effective_started_ns,
                    self.origin_ns,
                    observed,
                )
            });
            self.operation_samples.borrow_mut().insert(
                uuid,
                super::capture::OperationSample {
                    request_started_ns,
                    sample,
                    is_excluded: self.drops_agentic_overflow_records
                        && measured.control.context_overflow,
                },
            );
        }
        let mut outcome = measured
            .result
            .map_err(|source| {
                let facts = aiperf_workloads::scheduling::scheduled::OperationDispatchFailure {
                    message: source.to_string(),
                    start_ns: measured
                        .observations
                        .as_ref()
                        .and_then(|observed| observed.dispatch_start_ns)
                        .map(|start| self.origin_ns.saturating_add(start))
                        .or_else(|| self.request_starts.borrow().get(&uuid).copied().flatten())
                        .unwrap_or_else(|| {
                            self.origin_ns.saturating_add(measured.settlement.at_ns)
                        }),
                    end_ns: self.origin_ns.saturating_add(measured.settlement.at_ns),
                    terminal: measured.settlement.terminal,
                    context_overflow: measured.control.context_overflow,
                };
                source.context(facts)
            })?
            .outcome;
        outcome.model_response.context_overflow = measured.control.context_overflow;
        if outcome.is_context_overflow()
            && let Some(capture) = &mut outcome.chat_capture
        {
            capture.failure =
                Some(aiperf_core::model::exchange::measure::DispatchFailure::ContextOverflow);
            capture.message = None;
        }
        Ok(outcome)
    }

    pub fn accept_report(self: &Rc<Self>, delivery: RequestReportDelivery) -> Result<()> {
        let RequestReportDelivery {
            uuid,
            result,
            accepted,
        } = delivery;
        let accepted = super::capture::ReportAcknowledgement::new(accepted);
        let result = result.and_then(|ready| self.capture_ready_report(uuid, ready));
        match result {
            Ok(receipt) => {
                if self.discarded.borrow().contains(&uuid) {
                    self.report_slots.borrow_mut().remove(&uuid);
                    return accepted
                        .send(Ok(receipt))
                        .map_err(|_| anyhow!(RequestReportError::DeliveryClosed));
                }
                let waits_for_terminal = {
                    let mut slots = self.report_slots.borrow_mut();
                    let Some(slot) = slots.get_mut(&uuid) else {
                        let _ = accepted.send(Err(RequestReportError::InvalidLifecycle));
                        return Err(RequestReportError::InvalidLifecycle.into());
                    };
                    slot.ready = true;
                    slot.receipt = Some(receipt);
                    slot.demand.ingest != IngestDemand::None
                };
                if waits_for_terminal {
                    let mut slots = self.report_slots.borrow_mut();
                    let Some(slot) = slots.get_mut(&uuid) else {
                        let _ = accepted.send(Err(RequestReportError::InvalidLifecycle));
                        return Err(RequestReportError::InvalidLifecycle.into());
                    };
                    slot.acknowledgement = Some(accepted);
                    drop(slots);
                    self.finish_ready_report(uuid)
                } else {
                    accepted
                        .send(Ok(receipt))
                        .map_err(|_| RequestReportError::DeliveryClosed)?;
                    self.finish_ready_report(uuid)
                }
            }
            Err(error) => {
                self.fail_report_capture(uuid, error.clone());
                let _ = accepted.send(Err(error.clone()));
                if let Some(selected) = &self.selected_outputs {
                    selected.abort();
                }
                Err(error.into())
            }
        }
    }

    fn capture_ready_report(
        &self,
        uuid: Uuid,
        mut ready: ReadyRequestReport,
    ) -> Result<ReportCompletionReceipt, RequestReportError> {
        let demand = {
            let mut slots = self.report_slots.borrow_mut();
            let slot = slots
                .get_mut(&uuid)
                .ok_or(RequestReportError::InvalidLifecycle)?;
            if slot.ready
                || slot
                    .settlement
                    .is_some_and(|settlement| settlement != ready.settlement)
                || slot.control.is_some_and(|control| control != ready.control)
            {
                return Err(RequestReportError::InvalidLifecycle);
            }
            slot.settlement = Some(ready.settlement);
            slot.control = Some(ready.control);
            slot.demand
        };
        let expected_ingest = match demand.ingest {
            IngestDemand::None => IngestReceipt::NotRequested,
            IngestDemand::Snapshot => IngestReceipt::Snapshotted,
            IngestDemand::Consume => IngestReceipt::Consumed,
        };
        if ready.uuid != uuid
            || ready.receipt.uuid != uuid
            || ready.receipt.ingest != expected_ingest
            || ready.ingest.is_some() != (demand.ingest != IngestDemand::None)
            || (!demand.raw_exchange && ready.receipt.raw_exchange != PayloadReceipt::NotRequested)
            || (demand.raw_exchange && ready.receipt.raw_exchange == PayloadReceipt::NotRequested)
            || (!demand.response_capture
                && ready.receipt.response_capture != PayloadReceipt::NotRequested)
            || (demand.response_capture
                && ready.receipt.response_capture == PayloadReceipt::NotRequested)
            || ready.exchange.is_some() != (ready.receipt.raw_exchange == PayloadReceipt::Captured)
            || ready.response.is_some()
                != (ready.receipt.response_capture == PayloadReceipt::Captured)
        {
            return Err(RequestReportError::InvalidLifecycle);
        }
        if self.discarded.borrow().contains(&uuid) {
            return Ok(ready.receipt);
        }
        self.context_overflow
            .borrow_mut()
            .insert(uuid, ready.control.context_overflow);
        if let Some(exchange) = ready.exchange.take() {
            self.record_http_exchange(uuid, exchange.request_payload, exchange.record)
                .map_err(|_| RequestReportError::DeliveryClosed)?;
        }
        if let Some(response) = ready.response.take() {
            self.record_model_output(
                uuid,
                &response.flat_response_text,
                response.model_response.reasoning.as_deref(),
                response.model_response.output_token_ids.as_deref(),
            )
            .map_err(|_| RequestReportError::DeliveryClosed)?;
        }
        if let Some(ingest) = ready.ingest.take() {
            self.record_live(uuid, ingest);
        }
        Ok(ready.receipt)
    }

    pub(super) fn finish_ready_report(self: &Rc<Self>, uuid: Uuid) -> Result<()> {
        let slot = {
            let mut slots = self.report_slots.borrow_mut();
            if !slots
                .get(&uuid)
                .is_some_and(|slot| slot.ready && slot.terminal.is_some())
            {
                return Ok(());
            }
            slots
                .remove(&uuid)
                .context("missing scheduled report join")?
        };
        let terminal = slot.terminal.context("missing scheduled terminal")?;
        let result = if self.discarded.borrow().contains(&uuid) {
            Ok(())
        } else {
            CapturePhaseProcessor {
                capture: self.clone(),
                phase: terminal.phase,
                identity: terminal.identity,
                has_credit_timestamp: terminal.has_credit_timestamp,
                fanout: terminal.fanout,
            }
            .process_ready(&terminal.credit, &terminal.outcome)
        };
        self.request_starts.borrow_mut().remove(&uuid);
        if let Some(accepted) = slot.acknowledgement {
            let receipt = result
                .as_ref()
                .map(|_| slot.receipt)
                .map_err(|_| RequestReportError::DeliveryClosed)
                .and_then(|receipt| receipt.ok_or(RequestReportError::InvalidLifecycle));
            if accepted.send(receipt).is_err() {
                return result
                    .and_then(|_| Err(anyhow!("scheduled report acknowledgement closed")));
            }
        }
        result
    }
}
