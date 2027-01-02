// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Worker-local registration, operation freeze, and owned report completion.

use anyhow::Result;
use uuid::Uuid;

use crate::model::exchange::dispatch::ObservedRequestScalars;
use crate::model::exchange::measure::ModelResponseMetadata;
use crate::model::exchange::measure::RequestRecord;
use crate::model::exchange::measure::Response;
use crate::model::exchange::measure::RichTraceData;
use crate::model::exchange::measure::TraceData;
use crate::model::metrics::RecordIngest;
use crate::model::metrics::observer_metadata::ReportObserver;

use {
    crate::request_execution::dispatch::CountReceipt,
    crate::request_execution::dispatch::IngestDemand,
    crate::request_execution::dispatch::IngestReceipt,
    crate::request_execution::dispatch::MeasuredContext,
    crate::request_execution::dispatch::NativeTokenObservation,
    crate::request_execution::dispatch::OperationSettlement,
    crate::request_execution::dispatch::PayloadReceipt,
    crate::request_execution::dispatch::PendingRequestReport,
    crate::request_execution::dispatch::RawRequestExchange,
    crate::request_execution::dispatch::ReadyRequestReport,
    crate::request_execution::dispatch::ReportCompletionReceipt,
    crate::request_execution::dispatch::ReportPayload,
    crate::request_execution::dispatch::ReportResponseCapture,
    crate::request_execution::dispatch::RequestReportError,
    crate::request_execution::dispatch::RequestTokenCounts,
};

#[cfg(test)]
#[path = "measure/report_tests.rs"]
mod report_tests;

/// Register issue-time facts before constructing the cancellable inner future.
/// This does not create a terminal or a received-response witness.
pub fn begin_measured_request(
    observer: &(impl ReportObserver + ?Sized),
    uuid: Uuid,
    context: &MeasuredContext,
) {
    observer.register_metadata(uuid, context.metadata.clone());
    observer.on_arrival(
        uuid,
        context.arrival_ns,
        context.input_length,
        context.requested_output_length,
    );
}

/// Freeze original operation facts without publishing native terminal/response.
/// The operation owner retains its producer terminal witness outside cancellation.
pub fn freeze_request_report(
    observer: &(impl ReportObserver + ?Sized),
    report: &mut PendingRequestReport,
    settlement: OperationSettlement,
) -> Result<Option<ObservedRequestScalars>, RequestReportError> {
    report.freeze_settlement(settlement)?;
    if report.control.is_none() {
        return Err(RequestReportError::InvalidLifecycle);
    }
    // Keep genuine operation progress independent of reporting failure, but do
    // not present an ambiguous live prefix as complete scalar authority.
    if reconcile_native_observations(observer, report).is_err() {
        return Ok(None);
    }
    Ok(observer.request_scalars(report.uuid))
}

fn reconcile_native_observations(
    observer: &(impl ReportObserver + ?Sized),
    report: &mut PendingRequestReport,
) -> Result<(), RequestReportError> {
    let Some(observations) = report.take_native_observations()? else {
        return Ok(());
    };
    for token in observations.tokens {
        match token {
            NativeTokenObservation::Classified { at_ns, kind } => {
                observer.on_classified_token(report.uuid, at_ns, kind);
            }
            NativeTokenObservation::OutputTokens { at_ns, tokens } => {
                observer.on_output_tokens(report.uuid, at_ns, tokens);
            }
            NativeTokenObservation::EmptyContent { at_ns } => {
                observer.on_empty_content_frame(report.uuid, at_ns);
            }
        }
    }
    observer.on_usage(report.uuid, observations.usage);
    if let Some(load) = observations.load_report.as_ref() {
        observer.on_load_report(report.uuid, load);
    }
    observer.on_endpoint_metrics(report.uuid, observations.endpoint_metrics);
    if observations.spec_decode_zero_step {
        observer.on_spec_decode_zero_step(report.uuid);
    }
    if let Some(acceptance) = observations.spec_decode_acceptance.as_ref() {
        observer.on_spec_decode_acceptance(report.uuid, acceptance);
    }
    Ok(())
}

/// Reconcile original operation authority after a failed reporting trial.
/// No count work is retried, no classification is invented, and no successful
/// receipt is produced. The owner retains the slot through error acknowledgement.
/// Repeated cleanup is harmless; moved native payloads are not emitted twice.
pub fn reconcile_failed_request_report(
    observer: &(impl ReportObserver + ?Sized),
    report: &mut PendingRequestReport,
) -> Result<(), RequestReportError> {
    report.completion_started = true;
    reconcile_native_report(observer, report)
}

fn reconcile_native_report(
    observer: &(impl ReportObserver + ?Sized),
    report: &mut PendingRequestReport,
) -> Result<(), RequestReportError> {
    if report.native_reconciled {
        return Ok(());
    }
    let settlement = report
        .settlement
        .ok_or(RequestReportError::InvalidLifecycle)?;
    let observations = reconcile_native_observations(observer, report);
    if let Some(error) = report.error_details.take() {
        observer.record_error(report.uuid, error);
    }
    if let Some(response) = report.native_response.take() {
        // Producer metadata carries raw-clock cancellation observation independently
        // of terminal classification and optional exchange retention.
        observer.record_response(report.uuid, response);
    }
    observer.on_terminal_at(report.uuid, settlement.terminal, settlement.at_ns);
    report.native_reconciled = true;
    observations
}

/// Complete an owned report in the same tracked local task as its operation.
/// This owns neither spawning nor delivery, acknowledgement, final sealing, or
/// ordinary-output draining. No report failure revises the frozen operation.
pub async fn complete_request_report(
    observer: &(impl ReportObserver + ?Sized),
    report: &mut PendingRequestReport,
) -> Result<ReadyRequestReport, RequestReportError> {
    if let Some(error) = report.report_error().cloned() {
        let _ = reconcile_failed_request_report(observer, report);
        return Err(error);
    }
    if report.completion_started || report.control.is_none() {
        report.latch_report_error(RequestReportError::InvalidLifecycle);
        reconcile_failed_request_report(observer, report)?;
        return Err(RequestReportError::InvalidLifecycle);
    }
    report.completion_started = true;
    if let Err(error) = reconcile_native_observations(observer, report) {
        let _ = reconcile_failed_request_report(observer, report);
        return Err(error);
    }
    let settlement = report
        .settlement
        .ok_or(RequestReportError::InvalidLifecycle)?;
    let control = report.control.ok_or(RequestReportError::InvalidLifecycle)?;
    let counts = match std::mem::replace(&mut report.counts, RequestTokenCounts::NotRequested) {
        RequestTokenCounts::NotRequested => Ok(None),
        RequestTokenCounts::Ready(counts) => Ok(Some(counts)),
        RequestTokenCounts::Pending(counts) => counts.resolve().await.map(Some),
    };
    if let Ok(Some(counts)) = &counts {
        counts.emit(observer, report.uuid);
    }
    reconcile_native_report(observer, report)?;
    let count_receipt = match counts.map_err(RequestReportError::TokenCounts)? {
        Some(_) => CountReceipt::Processed,
        None => CountReceipt::NotRequested,
    };
    let raw_exchange = payload_receipt(
        &report.exchange,
        report.demand.raw_exchange,
        RequestReportError::MissingRequestedExchange,
    )?;
    let response_capture = payload_receipt(
        &report.response,
        report.demand.response_capture,
        RequestReportError::MissingRequestedResponse,
    )?;
    let (mut ingest, ingest_receipt) = match report.demand.ingest {
        IngestDemand::None => (None, IngestReceipt::NotRequested),
        IngestDemand::Snapshot => (
            Some(
                observer
                    .snapshot_record(report.uuid, 0)
                    .ok_or(RequestReportError::MissingRequestedIngest)?,
            ),
            IngestReceipt::Snapshotted,
        ),
        IngestDemand::Consume => (
            Some(
                observer
                    .drain_terminal_record(report.uuid, 0)
                    .ok_or(RequestReportError::MissingRequestedIngest)?,
            ),
            IngestReceipt::Consumed,
        ),
    };
    if let Some(ingest) = ingest.as_mut() {
        ingest.context_overflow = control.context_overflow;
    }
    let exchange = if report.demand.raw_exchange {
        take_captured_payload(&mut report.exchange)
    } else {
        None
    };
    let mut response = if report.demand.response_capture {
        take_captured_payload(&mut report.response)
    } else {
        None
    };
    if let Some(response) = response.as_mut() {
        response.model_response.context_overflow = control.context_overflow;
    }
    Ok(ReadyRequestReport {
        uuid: report.uuid,
        settlement,
        control,
        ingest,
        exchange,
        response,
        receipt: ReportCompletionReceipt {
            uuid: report.uuid,
            counts: count_receipt,
            ingest: ingest_receipt,
            raw_exchange,
            response_capture,
        },
    })
}

fn payload_receipt<T>(
    payload: &ReportPayload<T>,
    requested: bool,
    missing: RequestReportError,
) -> Result<PayloadReceipt, RequestReportError> {
    if !requested {
        return Ok(PayloadReceipt::NotRequested);
    }
    match payload {
        ReportPayload::Captured(_) => Ok(PayloadReceipt::Captured),
        ReportPayload::ProvenAbsent(reason) => Ok(PayloadReceipt::ObservedAbsent(*reason)),
        ReportPayload::Unresolved => Err(missing),
    }
}

fn captured_payload<T>(payload: &ReportPayload<T>) -> Option<&T> {
    match payload {
        ReportPayload::Captured(value) => Some(value),
        _ => None,
    }
}

fn take_captured_payload<T>(payload: &mut ReportPayload<T>) -> Option<T> {
    if !matches!(payload, ReportPayload::Captured(_)) {
        return None;
    }
    match std::mem::replace(payload, ReportPayload::Unresolved) {
        ReportPayload::Captured(value) => Some(value),
        _ => None,
    }
}

/// Logical owned string/JSON payload size, excluding allocator overhead.
pub(crate) fn json_payload_bytes(value: &serde_json::Value) -> usize {
    match value {
        serde_json::Value::String(text) => text.len(),
        serde_json::Value::Array(values) => values.iter().fold(
            values
                .len()
                .saturating_mul(std::mem::size_of::<serde_json::Value>()),
            |size, value| size.saturating_add(json_payload_bytes(value)),
        ),
        serde_json::Value::Object(values) => values.iter().fold(0usize, |size, (key, value)| {
            size.saturating_add(key.len())
                .saturating_add(json_payload_bytes(value))
        }),
        _ => 0,
    }
}

fn text_bytes(text: &Option<String>) -> usize {
    text.as_ref().map_or(0, String::len)
}

fn trace_bytes(trace: &TraceData) -> usize {
    trace
        .request_chunks
        .len()
        .saturating_add(trace.response_chunks.len())
        .saturating_mul(std::mem::size_of::<(i64, u64)>())
        .saturating_add(text_bytes(&trace.response_reason))
        .saturating_add(text_bytes(&trace.local_ip))
        .saturating_add(text_bytes(&trace.remote_ip))
}

fn headers_bytes(headers: &std::collections::BTreeMap<String, String>) -> usize {
    headers.iter().fold(0usize, |size, (key, value)| {
        size.saturating_add(key.len()).saturating_add(value.len())
    })
}

fn rich_trace_bytes(trace: &RichTraceData) -> usize {
    std::mem::size_of::<RichTraceData>()
        .saturating_add(trace_bytes(&trace.trace))
        .saturating_add(trace.request_headers.as_ref().map_or(0, headers_bytes))
        .saturating_add(trace.response_headers.as_ref().map_or(0, headers_bytes))
}

fn record_bytes(record: &RequestRecord) -> usize {
    let bytes = std::mem::size_of::<RequestRecord>()
        .saturating_add(headers_bytes(&record.request_headers))
        .saturating_add(headers_bytes(&record.response_headers))
        .saturating_add(record.error.as_ref().map_or(0, |error| error.message.len()))
        .saturating_add(
            record
                .cleanup_error
                .as_ref()
                .map_or(0, |error| error.message.len()),
        )
        .saturating_add(record.trace.as_ref().map_or(0, trace_bytes));
    record.responses.iter().fold(bytes, |size, response| {
        let payload = match response {
            Response::Text(text) => text
                .text
                .len()
                .saturating_add(text.body.len())
                .saturating_add(text_bytes(&text.content_type)),
            Response::Binary(binary) => binary
                .raw_bytes
                .len()
                .saturating_add(text_bytes(&binary.content_type)),
            Response::AwsEventStream(event) => {
                event.line.len().saturating_add(event.raw_line.len())
            }
            Response::Sse(event) => event.packets.iter().fold(0usize, |size, field| {
                let name = match &field.name {
                    crate::model::exchange::measure::sse::SseFieldName::Other(name) => name.len(),
                    _ => 0,
                };
                size.saturating_add(name)
                    .saturating_add(text_bytes(&field.value))
            }),
        };
        size.saturating_add(std::mem::size_of::<Response>())
            .saturating_add(payload)
    })
}

fn exchange_bytes(exchange: &RawRequestExchange) -> usize {
    exchange
        .request_payload
        .len()
        .saturating_add(record_bytes(&exchange.record))
}

fn model_response_bytes(model: &ModelResponseMetadata) -> usize {
    [
        &model.content,
        &model.reasoning,
        &model.response_id,
        &model.finish_reason,
        &model.error_kind,
        &model.error_message,
    ]
    .into_iter()
    .fold(
        std::mem::size_of::<ModelResponseMetadata>(),
        |size, text| size.saturating_add(text_bytes(text)),
    )
    .saturating_add(model.output_token_ids.as_ref().map_or(0, |ids| {
        ids.len().saturating_mul(std::mem::size_of::<u32>())
    }))
    .saturating_add(model.prompt_token_ids.as_ref().map_or(0, |ids| {
        ids.len().saturating_mul(std::mem::size_of::<u32>())
    }))
    .saturating_add(
        model
            .assistant_message
            .as_ref()
            .map_or(0, json_payload_bytes),
    )
    .saturating_add(model.assistant_raw_messages.as_ref().map_or(0, |messages| {
        messages.iter().fold(
            std::mem::size_of_val(messages.as_slice()),
            |size, message| size.saturating_add(json_payload_bytes(message)),
        )
    }))
}

fn response_bytes(response: &ReportResponseCapture) -> usize {
    response
        .flat_response_text
        .len()
        .saturating_add(model_response_bytes(&response.model_response))
}

/// Saturating logical retained payload, not RSS or a quota. Shared tokenizer,
/// policy and secret-provenance allocations, allocator slack, and native observer
/// storage are excluded; shared raw byte handles are charged per retained report.
pub(crate) fn pending_report_retained_bytes(report: &PendingRequestReport) -> usize {
    let counts = match &report.counts {
        RequestTokenCounts::Pending(counts) => counts.retained_bytes(),
        _ => 0,
    };
    std::mem::size_of::<PendingRequestReport>()
        .saturating_add(counts)
        .saturating_add(report.native_observations_retained_bytes())
        .saturating_add(
            report
                .response_projection
                .as_ref()
                .map_or(0, |projection| projection.retained_bytes()),
        )
        .saturating_add(
            report
                .error_details
                .as_ref()
                .map_or(0, |error| error.message.len()),
        )
        .saturating_add(
            report
                .native_response
                .as_ref()
                .and_then(|response| response.trace_data.as_deref())
                .map_or(0, rich_trace_bytes),
        )
        .saturating_add(captured_payload(&report.exchange).map_or(0, exchange_bytes))
        .saturating_add(captured_payload(&report.response).map_or(0, response_bytes))
}

/// Same estimate after report completion; observer-owned rows are now charged
/// through their moved payloads, excluding shared metadata and allocator slack.
pub(crate) fn ready_report_retained_bytes(report: &ReadyRequestReport) -> usize {
    let ingest = report
        .ingest
        .as_ref()
        .map_or(0, record_ingest_retained_bytes);
    std::mem::size_of::<ReadyRequestReport>()
        .saturating_add(ingest)
        .saturating_add(report.exchange.as_ref().map_or(0, exchange_bytes))
        .saturating_add(report.response.as_ref().map_or(0, response_bytes))
}

/// Saturating logical payload of a transferred metric row, excluding allocator
/// slack and shared metadata. Used for both ready reports and retained transfers.
pub fn record_ingest_retained_bytes(ingest: &RecordIngest) -> usize {
    std::mem::size_of::<RecordIngest>()
        .saturating_add(
            ingest
                .gaps_ns
                .len()
                .saturating_mul(std::mem::size_of::<i64>()),
        )
        .saturating_add(ingest.trace_data.as_deref().map_or(0, rich_trace_bytes))
        .saturating_add(
            ingest
                .error_details
                .as_ref()
                .map_or(0, |error| error.message.len()),
        )
        .saturating_add(std::mem::size_of_val(ingest.metric_overrides.as_slice()))
        .saturating_add(ingest.correlation_id.len())
        .saturating_add(text_bytes(&ingest.worker_id))
        .saturating_add(text_bytes(&ingest.conversation_id))
        .saturating_add(text_bytes(&ingest.phase_name))
        .saturating_add(text_bytes(&ingest.source_kind))
        .saturating_add(match &ingest.phase_kind {
            Some(std::borrow::Cow::Owned(value)) => value.len(),
            _ => 0,
        })
        .saturating_add(text_bytes(&ingest.dimensions.endpoint_url))
        .saturating_add(text_bytes(&ingest.dimensions.model))
        .saturating_add(text_bytes(&ingest.parent_correlation_id))
        .saturating_add(text_bytes(&ingest.root_correlation_id))
        .saturating_add(text_bytes(&ingest.cache_bust_marker))
        .saturating_add(text_bytes(&ingest.cache_bust_target))
}
