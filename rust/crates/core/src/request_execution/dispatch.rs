// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Transport-neutral request, result, and measurement types.

use std::fmt;

use anyhow::{Result, anyhow};
use async_trait::async_trait;
use bytes::Bytes;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use crate::model::exchange::dispatch::Dispatchable;
use crate::model::exchange::dispatch::ObservedEndpointMetrics;
use crate::model::exchange::dispatch::ObservedLoadReport;
use crate::model::exchange::dispatch::ObservedSpecDecodeAcceptance;
use crate::model::exchange::dispatch::ObservedTokenKind;
use crate::model::exchange::dispatch::ObservedUsage;
use crate::model::exchange::dispatch::RequestObserver;

use crate::request_execution::credit::CreditTransport;
use crate::segment_store::body_plan::RequestBody;

use crate::dispatch::turn::TurnToSend;
use crate::model::exchange::credit::CreditIdentity;
use crate::model::exchange::credit::PreparedEndpointReference;
use crate::model::exchange::credit::TurnDataPolicy;
use crate::model::exchange::credit::TurnEndpoint;
use crate::model::exchange::endpoint::CurrentTurnBoundary;
use crate::model::exchange::measure::RequestRecord;
use crate::model::exchange::measure::TurnDispatchOutcome;
use crate::model::exchange::measure::TurnResponseObserver;
use crate::model::metrics::observer_metadata::RequestMetricMetadata;
use {
    crate::model::metrics::MetricsConfig, crate::model::metrics::ModelEndpoint,
    crate::model::metrics::RecordIngest,
};

/// A transport-neutral inference request.
#[derive(Clone)]
pub struct Request {
    /// Stable per-request identifier used to correlate observer events.
    pub uuid: Uuid,
    /// Prompt length in tokens, for measurement accounting.
    pub input_length: usize,
    /// Maximum number of output tokens to request.
    pub max_output_tokens: usize,
    /// Prompt text placed on the wire.
    pub prompt_text: Option<String>,
    /// The request body, in whichever form the dataset seam produced. Absent
    /// for a synthetic request that carries only `prompt_text` and lets the
    /// transport build a body from the shared chat builder.
    pub body: Option<RequestBody>,
    /// Per-request HTTP headers supplied by the dataset/endpoint seam.
    pub headers: crate::model::exchange::headers::HeaderList,
    /// Per-request URL query parameters supplied by the dataset/endpoint seam.
    pub parameters: crate::model::exchange::query::QueryParams,
    /// Endpoint path selected by the request formatter. Absolute URLs are also
    /// accepted for a turn-specific target.
    pub endpoint_path: Option<String>,
    /// Whether the response uses server-sent events.
    pub streaming: bool,
    /// Optional session correlation id forwarded to the transport.
    pub x_correlation_id: Option<String>,
    /// Whether this request is the final turn for its correlated session.
    pub is_final_turn: bool,
    /// Response retention policy the record-collecting dispatch path applies.
    pub response_capture: crate::model::exchange::transport::ResponseCapture,
    /// Fixed cancellation delay armed at transport send-complete.
    pub cancel_after_ns: Option<i64>,
    /// Effective endpoint index for this request.
    pub url_index: Option<u32>,
    /// Wire image count known from composition, when trustworthy without
    /// re-parsing the body. `None` means the dispatch path derives `num_images`
    /// by parsing the serialized body (raw payloads, history-accumulating turns).
    pub image_count: Option<u32>,
    /// Requested sequence count (`n`) fixed by the compiled request program.
    ///
    /// A chat/completions body's `n` is a property of the compiled envelope, not
    /// of the individual dispatch, so a producer that built the body from a
    /// [`BodyPlan`](crate::segment_store::body_plan::BodyPlan) reports it here.
    /// `None` means the dispatch path must decode the serialized body to read it
    /// (raw payloads, overrides that can rewrite the field).
    ///
    /// This is a dispatch-path field only. `project_request` does not copy it
    /// into `crate::model::exchange::transport::TransportRequest`, so a
    /// transport-plugin dispatch always decodes the body for `n`. That is
    /// deliberately conservative: a plugin owns the body it sends and may
    /// rewrite it, so the compiled plan's value is not evidence about what the
    /// plugin put on the wire.
    pub num_choices: Option<u64>,
    /// Pre-known recorded response latency (api_time) in nanoseconds, lowered from
    /// a recorded trace. Consumed only by the `dry_run` transport under the
    /// `recorded` latency model to reproduce the recorded timeline exactly; `None`
    /// on every non-recorded path (analytic fallback).
    pub recorded_api_time_ns: Option<i64>,
    /// Pre-known recorded time-to-first-token in nanoseconds, when the trace
    /// supplies it. Splits the recorded api_time into TTFT + generated-token span;
    /// `None` falls back to an even split of the recorded api_time.
    pub recorded_ttft_ns: Option<i64>,
    /// How many trailing items of the endpoint's message array belong to the
    /// current (last authored) turn, plus the merge details a continuation
    /// rewrite must undo. A Responses continuation rewrite keeps exactly that
    /// tail instead of inferring a boundary from the last assistant-shaped
    /// element.
    pub current_turn_boundary: Option<CurrentTurnBoundary>,
    /// Whether the turn was built with a one-token generation override, as a
    /// priming request is (`TurnToSend::asks_for_one_token`). A reasoning
    /// parser may hold that one token back, so the HTTP dispatch accepts a
    /// contentless 2xx reply to it as a completed answer instead of an invalid
    /// inference result.
    pub asks_for_one_token: bool,
}

impl fmt::Debug for Request {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Request")
            .field("uuid", &self.uuid)
            .field("input_length", &self.input_length)
            .field("max_output_tokens", &self.max_output_tokens)
            .field("asks_for_one_token", &self.asks_for_one_token)
            .field("has_prompt_text", &self.prompt_text.is_some())
            // Summarized, never rendered: a multimodal body runs to megabytes,
            // and this `Debug` is reached from tracing.
            .field(
                "body",
                &self.body.as_ref().map(|body| match body {
                    RequestBody::Wire(bytes) => format!("wire({} bytes)", bytes.len()),
                    RequestBody::Views(body) => {
                        format!("views({} bytes)", bytes::Buf::remaining(body))
                    }
                    RequestBody::Plan(_) => "plan".to_string(),
                    RequestBody::WebSocket(plan) => {
                        format!("websocket({} messages)", plan.messages().len())
                    }
                    RequestBody::Value(_) => "value".to_string(),
                }),
            )
            .field("header_names", &self.headers.keys().collect::<Vec<_>>())
            .field(
                "parameter_names",
                &self.parameters.keys().collect::<Vec<_>>(),
            )
            .field(
                "endpoint_path",
                &self.endpoint_path.as_deref().map(|_| "<redacted>"),
            )
            .field("streaming", &self.streaming)
            .field(
                "x_correlation_id",
                &self.x_correlation_id.as_deref().map(|_| "<redacted>"),
            )
            .field("is_final_turn", &self.is_final_turn)
            .field("response_capture", &self.response_capture)
            .field("cancel_after_ns", &self.cancel_after_ns)
            .field("url_index", &self.url_index)
            .field("image_count", &self.image_count)
            .field("num_choices", &self.num_choices)
            .field("recorded_api_time_ns", &self.recorded_api_time_ns)
            .field("recorded_ttft_ns", &self.recorded_ttft_ns)
            .field("current_turn_boundary", &self.current_turn_boundary)
            .finish()
    }
}

impl Dispatchable for Request {
    fn uuid(&self) -> Uuid {
        self.uuid
    }
    fn input_length(&self) -> usize {
        self.input_length
    }
    fn max_output_tokens(&self) -> usize {
        self.max_output_tokens
    }
}

/// Content-free origin proof for a failed ordinary HTTP model dispatch.
///
/// The HTTP dispatch owner creates this only from a failed pre-decision terminal
/// with a transient status or structured provider transport error. It is not an
/// error diagnostic and carries no request, endpoint, or response content.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProviderDispatchOrigin {
    _private: (),
}

impl ProviderDispatchOrigin {
    /// Mark an ordinary HTTP terminal whose provider origin was evidenced.
    pub const fn evidenced_http_terminal() -> Self {
        Self { _private: () }
    }
}

/// Execution-only transport result; report payloads have separate ownership.
#[derive(Clone, Debug)]
pub struct DispatchResult {
    /// Native gRPC replay authority, distinct from its JSON artifact projection.
    pub grpc_commit: Option<Box<crate::endpoints::GrpcSequenceCommit>>,
    /// Actual operation result, preserving provider-failed `Ok` outcomes.
    pub outcome: TurnDispatchOutcome,
    /// Producer-owned proof of ordinary HTTP provider failure.
    pub provider_origin: Option<ProviderDispatchOrigin>,
}

/// Authoritative row disposition requested by the run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IngestDemand {
    /// Aggregate-only reporting must not look up a reclaimed native row.
    None,
    /// Retain native authority and return a non-consuming row.
    Snapshot,
    /// Transfer the complete native row to its consumer.
    Consume,
}

/// Resolved reporting obligations, not additional configuration knobs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReportDemand {
    /// Native row disposition.
    pub ingest: IngestDemand,
    /// Existing raw-artifact and content policy requires an exchange.
    pub raw_exchange: bool,
    /// Selected/native output policy requires response capture.
    pub response_capture: bool,
}

/// Original operation terminal, frozen independently of report completion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OperationSettlement {
    /// Actual completed, failed, rejected or canceled operation.
    pub terminal: crate::model::exchange::dispatch::ReplayTerminalStatus,
    /// Original terminal timestamp relative to the run origin.
    pub at_ns: i64,
}

/// Causal control facts classified from producer authority before redaction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OperationControlFacts {
    /// The existing configured request-record policy classified overflow.
    pub context_overflow: bool,
}

/// Runtime-resolved existing overflow policy, with no upward crate dependency.
#[derive(Clone)]
pub struct OperationControlPolicy {
    /// The run's already-resolved request-record matching policy.
    pub context_overflow_substrings: std::sync::Arc<[String]>,
    /// Existing product matcher supplied by runtime composition.
    pub classify_context_overflow: fn(Option<&str>, &[String]) -> bool,
}

impl fmt::Debug for OperationControlPolicy {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("OperationControlPolicy { .. }")
    }
}

/// Owned client accounting, separate from the operation's execution result.
#[derive(Debug)]
pub enum RequestTokenCounts {
    /// This operation requested no client report computation.
    NotRequested,
    /// Prepared observer-free computation; not submitted until resolved.
    Pending(crate::request_execution::token_accounting::PendingTokenCounts),
    /// Required evidence already resolved this exact computation.
    Ready(crate::request_execution::token_accounting::RecordTokenCounts),
}

/// The original exchange, moved once under existing retention authority.
#[derive(Debug)]
pub struct RawRequestExchange {
    /// Canonical request payload before transport-specific preparation.
    pub request_payload: Bytes,
    /// Original producer record, never reconstructed from a partial ingest.
    pub record: RequestRecord,
}

/// Response fields independently demanded by reporting.
#[derive(Debug)]
pub struct ReportResponseCapture {
    /// Exact text selected by the producer.
    pub flat_response_text: String,
    /// Existing endpoint-normalized response metadata.
    pub model_response: crate::model::exchange::measure::ModelResponseMetadata,
}

/// Closed reasons an actual payload owner can prove it produced no payload.
/// These are not inferred from `Err`, terminal status, or a missing value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PayloadAbsenceReason {
    /// Preparation failed and no canonical/partial payload was produced.
    PreparationFailedWithoutPayload,
    /// Cancellation produced no canonical/partial payload.
    CanceledWithoutPayload,
    /// The transport owner proves it produced no exchange.
    NoExchangeProduced,
    /// The response owner proves it produced no capturable model response.
    NoResponseProduced,
}

/// Payload presence is unresolved, captured, or explicitly proven absent.
#[derive(Debug)]
pub enum ReportPayload<T> {
    /// No owner has accounted for this payload obligation yet.
    Unresolved,
    /// The actual authorized payload was captured.
    Captured(T),
    /// Its owner proved absence; this never means a received response settled.
    ProvenAbsent(PayloadAbsenceReason),
}

/// One original native token observation, without content or client tokenization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NativeTokenObservation {
    /// A content frame whose token count is not known exactly.
    Classified {
        /// Original timestamp relative to the run origin.
        at_ns: i64,
        /// Original output/reasoning classification.
        kind: ObservedTokenKind,
    },
    /// One frame carrying an exact number of output token IDs.
    OutputTokens {
        /// Original timestamp relative to the run origin.
        at_ns: i64,
        /// Number of IDs in this frame, not one synthetic frame per ID.
        tokens: u64,
    },
    /// A retained content frame that contributes no new tokens.
    EmptyContent {
        /// Original timestamp relative to the run origin.
        at_ns: i64,
    },
}

/// Producer-reconstructed facts awaiting the original explicit measurement owner.
/// The producer derives these only from its already-authorized bounded capture.
#[derive(Default)]
pub struct DeferredNativeObservations {
    /// Full provider usage, preserving width, absent fields and explicit zeroes.
    pub usage: ObservedUsage,
    /// Original ordered frame facts; capacity is charged to the same pending slot.
    pub tokens: Vec<NativeTokenObservation>,
    /// Existing endpoint modality facts, without synthesizing missing coverage.
    pub endpoint_metrics: ObservedEndpointMetrics,
    /// Existing parsed load-header facts under the producer's bounds and redaction.
    pub load_report: Option<ObservedLoadReport>,
    /// Existing validated acceptance facts, with original endpoint attribution.
    pub spec_decode_acceptance: Option<ObservedSpecDecodeAcceptance>,
    /// The original parser explicitly observed no speculative verification steps.
    pub spec_decode_zero_step: bool,
}

impl fmt::Debug for DeferredNativeObservations {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("DeferredNativeObservations")
            .field("usage", &self.usage)
            .field("token_frames", &self.tokens.len())
            .field("endpoint_metrics", &self.endpoint_metrics)
            .field("has_load_report", &self.load_report.is_some())
            .field(
                "has_spec_decode_acceptance",
                &self.spec_decode_acceptance.is_some(),
            )
            .field("spec_decode_zero_step", &self.spec_decode_zero_step)
            .finish()
    }
}

impl DeferredNativeObservations {
    fn has_finite_values(&self) -> bool {
        let finite = |value: Option<f64>| value.is_none_or(f64::is_finite);
        finite(self.usage.prompt_audio_seconds)
            && finite(self.endpoint_metrics.video_inference_seconds)
            && finite(self.endpoint_metrics.video_peak_memory_mb)
            && self.load_report.as_ref().is_none_or(|load| {
                [
                    load.cpu_utilization,
                    load.mem_utilization,
                    load.application_utilization,
                    load.rps_fractional,
                    load.eps,
                ]
                .into_iter()
                .all(finite)
                    && load
                        .named_metrics
                        .values()
                        .chain(load.utilization.values())
                        .all(|value| value.is_finite())
            })
            && self
                .spec_decode_acceptance
                .as_ref()
                .is_none_or(|acceptance| {
                    acceptance.mean_acceptance_length.is_finite()
                        && acceptance.draft_acceptance_rate.is_finite()
                })
    }

    fn retained_bytes(&self) -> usize {
        let mut size = std::mem::size_of::<Self>().saturating_add(
            self.tokens
                .capacity()
                .saturating_mul(std::mem::size_of::<NativeTokenObservation>()),
        );
        if let Some(load) = &self.load_report {
            size = size.saturating_add(load.raw.capacity());
            for (key, _) in load.named_metrics.iter().chain(load.utilization.iter()) {
                size = size
                    .saturating_add(key.capacity())
                    .saturating_add(std::mem::size_of::<(String, f64)>());
            }
        }
        if let Some(acceptance) = &self.spec_decode_acceptance {
            size = size
                .saturating_add(acceptance.engine.capacity())
                .saturating_add(
                    acceptance
                        .acceptance_histogram
                        .len()
                        .saturating_mul(std::mem::size_of::<(u64, u64)>()),
                );
            for counts in [&acceptance.per_step_accepted, &acceptance.per_step_drafted]
                .into_iter()
                .flatten()
            {
                size = size
                    .saturating_add(counts.capacity().saturating_mul(std::mem::size_of::<u64>()));
            }
        }
        size
    }
}

#[derive(Debug, Default)]
enum NativeObservationState {
    #[default]
    Unregistered,
    Armed,
    Emitting,
    Emitted,
    Invalid,
    Staged(Box<DeferredNativeObservations>),
}

/// The original bounded nonstream Chat projection, retained across producer waits.
/// Raw wire evidence, when requested, remains independently owned by the exchange.
pub enum PendingResponseProjection {
    /// In-progress existing semantic parser, with its authored bounds unchanged.
    Parsing(Box<crate::endpoints::openai::chat_json::ChatJsonProjector>),
    /// Completed modeled JSON moved from that parser, never a raw-body substitute.
    Ready(serde_json::Value),
}

impl fmt::Debug for PendingResponseProjection {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Parsing(_) => "PendingResponseProjection::Parsing { .. }",
            Self::Ready(_) => "PendingResponseProjection::Ready { .. }",
        })
    }
}

impl PendingResponseProjection {
    pub(crate) fn retained_bytes(&self) -> usize {
        match self {
            Self::Parsing(parser) => parser.retained_bytes(),
            Self::Ready(value) => crate::request_execution::measure::json_payload_bytes(value),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ResponseCaptureWitness {
    OpenEmpty,
    Produced,
}

/// Borrowed producer observation authority, split from the same pending exchange.
/// It owns no callback, observer, clock, count work, or reporting `Drop`.
pub struct ResponseCaptureObservation<'a> {
    witness: &'a mut Option<ResponseCaptureWitness>,
    report_error: &'a mut Option<RequestReportError>,
    raw_omitted: &'a mut bool,
    is_absent: bool,
    completion_started: bool,
}

impl ResponseCaptureObservation<'_> {
    /// Record production before a frame can fail parsing, retention or delivery.
    pub fn mark_produced(&mut self) -> Result<(), RequestReportError> {
        *self.witness = Some(ResponseCaptureWitness::Produced);
        if self.completion_started || self.is_absent {
            self.report_error
                .get_or_insert(RequestReportError::InvalidLifecycle);
            return Err(RequestReportError::InvalidLifecycle);
        }
        Ok(())
    }

    /// Preserve an actual raw-capture omission decision before the producer waits.
    /// This neither marks model output produced nor proves a payload absent.
    pub fn mark_raw_omitted(&mut self) -> Result<(), RequestReportError> {
        *self.raw_omitted = true;
        if self.completion_started {
            self.report_error
                .get_or_insert(RequestReportError::InvalidLifecycle);
            return Err(RequestReportError::InvalidLifecycle);
        }
        Ok(())
    }
}

/// Producer-owned partial reduction retained across a dropped dispatch future.
///
/// A transport that folds response frames as they arrive instead of retaining
/// them keeps its running reduction here, so a cancelled or abandoned
/// operation can still reconcile the partial content it observed. The type is
/// opaque to this crate: the producer owns both the state and its meaning.
pub trait PartialReduction: std::fmt::Debug + Send {
    /// Borrow the concrete producer state for in-place folding.
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any;
    /// Recover the concrete producer state by value.
    fn into_any(self: Box<Self>) -> Box<dyn std::any::Any>;
}

/// Operation-owned report slot created before its cancellable dispatch future.
/// It owns no observer, clock, borrowed input, future, or reporting `Drop`.
#[derive(Debug)]
pub struct PendingRequestReport {
    /// Stable identity registered before either delivery path.
    pub uuid: Uuid,
    /// Frozen reporting obligations.
    pub demand: ReportDemand,
    /// Owned client accounting.
    pub counts: RequestTokenCounts,
    /// Original operation terminal; absent until genuinely settled.
    pub settlement: Option<OperationSettlement>,
    /// Explicit producer classification; absence is not `false`.
    pub control: Option<OperationControlFacts>,
    /// Transport response facts, including moved optional rich trace.
    pub native_response: Option<crate::model::metrics::observer_metadata::NativeResponseMetadata>,
    /// Actual compound transport selection, copied from its existing route event.
    pub transport_route: Option<crate::model::exchange::dispatch::ObservedTransportRoute>,
    /// Producer retention authority for post-drop partial reconciliation.
    /// Missing authority must never default to ordinary content retention.
    pub data_policy: Option<TurnDataPolicy>,
    /// Exact prepared adapter identity for producer-owned partial decoding.
    /// Missing or mismatched identity cannot select a fallback parser.
    pub prepared_endpoint: Option<PreparedEndpointReference>,
    /// Original bounded semantic parser or its completed modeled projection.
    pub response_projection: Option<PendingResponseProjection>,
    /// Producer-owned partial reduction for a folded (non-retained) response
    /// stream. Present only while a folding transport owns the operation, and
    /// retained after a dropped future so partial content still reconciles.
    pub partial_reduction: Option<Box<dyn PartialReduction>>,
    /// Producer-owned diagnosis, not a report-processing failure.
    pub error_details: Option<crate::model::exchange::measure::ErrorDetails>,
    /// Raw exchange only when authorized and requested.
    pub(crate) exchange: ReportPayload<RawRequestExchange>,
    /// Independent response retention only when requested.
    pub(crate) response: ReportPayload<ReportResponseCapture>,
    control_policy: OperationControlPolicy,
    response_capture_witness: Option<ResponseCaptureWitness>,
    raw_omitted: bool,
    prepared_single_choice: Option<bool>,
    prepared_input_tokens: Option<usize>,
    prepared_num_images: Option<usize>,
    native_observations: NativeObservationState,
    report_error: Option<RequestReportError>,
    pub(crate) completion_started: bool,
    pub(crate) native_reconciled: bool,
}

impl PendingRequestReport {
    /// Allocate an empty slot before constructing the inner dispatch future.
    pub fn new(uuid: Uuid, demand: ReportDemand, control_policy: OperationControlPolicy) -> Self {
        Self {
            uuid,
            demand,
            control_policy,
            response_capture_witness: None,
            raw_omitted: false,
            prepared_single_choice: None,
            prepared_input_tokens: None,
            prepared_num_images: None,
            native_observations: NativeObservationState::Unregistered,
            report_error: None,
            completion_started: false,
            native_reconciled: false,
            counts: RequestTokenCounts::NotRequested,
            settlement: None,
            control: None,
            native_response: None,
            transport_route: None,
            data_policy: None,
            prepared_endpoint: None,
            response_projection: None,
            partial_reduction: None,
            error_details: None,
            exchange: ReportPayload::Unresolved,
            response: ReportPayload::Unresolved,
        }
    }

    /// Retain the first reporting failure without changing operation authority.
    pub fn latch_report_error(&mut self, error: RequestReportError) {
        self.report_error.get_or_insert(error);
    }

    /// Inspect a reporting failure without consuming it before acknowledgement.
    pub fn report_error(&self) -> Option<&RequestReportError> {
        self.report_error.as_ref()
    }

    /// Whether the producer explicitly observed raw-capture omission.
    /// `false` is not proof that raw capture completed.
    pub fn raw_omitted(&self) -> bool {
        self.raw_omitted
    }

    /// Inspect the original prewire attribution decision, independent of raw/count demand.
    /// `None` means unrecorded, not single-choice or the parser's absent-input policy.
    pub fn prepared_single_choice(&self) -> Option<bool> {
        self.prepared_single_choice
    }

    /// Capture the actual resolved single-choice predicate before sending the request.
    /// Evaluate the producer's existing extraction/absence policy, never guess `n = 1`.
    pub fn set_prepared_single_choice(
        &mut self,
        is_single_choice: bool,
    ) -> Result<(), RequestReportError> {
        if self.completion_started
            || self.settlement.is_some()
            || !matches!(
                self.native_observations,
                NativeObservationState::Unregistered | NativeObservationState::Armed
            )
            || self
                .prepared_single_choice
                .is_some_and(|original| original != is_single_choice)
        {
            return Err(self.invalid_lifecycle());
        }
        self.prepared_single_choice = Some(is_single_choice);
        Ok(())
    }

    /// Original validated sent-ID array length, independent of raw/count demand.
    /// Unavailable is not zero or the request's authored input sizing hint.
    pub fn prepared_input_tokens(&self) -> Option<usize> {
        self.prepared_input_tokens
    }

    /// Retain only the original validated sent `u32` ID array's length before wire.
    /// This neither resolves private count work nor authorizes provider-usage replacement.
    pub fn set_prepared_input_tokens(&mut self, tokens: usize) -> Result<(), RequestReportError> {
        if self.completion_started
            || self.settlement.is_some()
            || !matches!(
                self.native_observations,
                NativeObservationState::Unregistered | NativeObservationState::Armed
            )
            || self
                .prepared_input_tokens
                .is_some_and(|original| original != tokens)
        {
            return Err(self.invalid_lifecycle());
        }
        self.prepared_input_tokens = Some(tokens);
        Ok(())
    }

    /// Original input-image metric baseline, independent of raw/count demand.
    /// The producer applies its existing zero-to-absent policy before capture.
    pub fn prepared_num_images(&self) -> Option<usize> {
        self.prepared_num_images
    }

    /// Retain the original canonical input-image baseline before live reduction.
    /// This is neither a response metric nor permission to infer unavailable input.
    pub fn set_prepared_num_images(&mut self, images: usize) -> Result<(), RequestReportError> {
        if self.completion_started
            || self.settlement.is_some()
            || !matches!(
                self.native_observations,
                NativeObservationState::Unregistered | NativeObservationState::Armed
            )
            || self
                .prepared_num_images
                .is_some_and(|original| original != images)
        {
            return Err(self.invalid_lifecycle());
        }
        self.prepared_num_images = Some(images);
        Ok(())
    }

    /// Arm deferred recovery before any live token or usage observation can occur.
    /// Unregistered producers are never assumed to have an unobserved trace.
    pub fn arm_native_observations(&mut self) -> Result<(), RequestReportError> {
        if self.completion_started {
            return Err(self.reject_native_observations());
        }
        match self.native_observations {
            NativeObservationState::Unregistered | NativeObservationState::Armed => {
                self.native_observations = NativeObservationState::Armed;
                Ok(())
            }
            _ => Err(self.reject_native_observations()),
        }
    }

    /// Mark live emission before its first observer callback, including first output.
    /// A later error or panic leaves an ambiguous prefix that must never be replayed.
    pub fn begin_native_observations(&mut self) -> Result<(), RequestReportError> {
        if self.completion_started
            || !matches!(self.native_observations, NativeObservationState::Armed)
        {
            return Err(self.reject_native_observations());
        }
        self.native_observations = NativeObservationState::Emitting;
        Ok(())
    }

    /// Confirm successful completion of the producer's synchronous native reduction.
    pub fn finish_native_observations(&mut self) -> Result<(), RequestReportError> {
        if self.completion_started
            || !matches!(self.native_observations, NativeObservationState::Emitting)
        {
            return Err(self.reject_native_observations());
        }
        self.native_observations = NativeObservationState::Emitted;
        Ok(())
    }

    /// Whether this producer explicitly armed a trace that live callbacks never began.
    pub fn can_stage_native_observations(&self) -> bool {
        !self.completion_started
            && matches!(self.native_observations, NativeObservationState::Armed)
    }

    /// Move bounded producer-derived facts into the same report without observing them.
    pub fn stage_native_observations(
        &mut self,
        observations: DeferredNativeObservations,
    ) -> Result<(), RequestReportError> {
        if !self.can_stage_native_observations() {
            return Err(self.reject_native_observations());
        }
        if !observations.has_finite_values() {
            self.native_observations = NativeObservationState::Invalid;
            return Err(self.reject_native_observations());
        }
        self.native_observations = NativeObservationState::Staged(Box::new(observations));
        Ok(())
    }

    pub(crate) fn take_native_observations(
        &mut self,
    ) -> Result<Option<DeferredNativeObservations>, RequestReportError> {
        if matches!(
            self.native_observations,
            NativeObservationState::Emitting | NativeObservationState::Invalid
        ) {
            return Err(self.invalid_lifecycle());
        }
        if !matches!(self.native_observations, NativeObservationState::Staged(_)) {
            return Ok(None);
        }
        match std::mem::replace(
            &mut self.native_observations,
            NativeObservationState::Emitted,
        ) {
            NativeObservationState::Staged(observations) => Ok(Some(*observations)),
            _ => Err(self.invalid_lifecycle()),
        }
    }

    pub(crate) fn native_observations_retained_bytes(&self) -> usize {
        match &self.native_observations {
            NativeObservationState::Staged(observations) => observations.retained_bytes(),
            _ => 0,
        }
    }

    /// Reject genuinely indeterminate whole-trace recovery without fabricating facts.
    /// Unknown/armed provenance becomes invalid; valid staged/emitted facts survive.
    /// Returns a lifecycle error while preserving the first report-error latch and
    /// original operation authority. This performs no observation or count work.
    pub fn reject_native_observations(&mut self) -> RequestReportError {
        if matches!(
            self.native_observations,
            NativeObservationState::Unregistered | NativeObservationState::Armed
        ) {
            self.native_observations = NativeObservationState::Invalid;
        }
        self.invalid_lifecycle()
    }

    fn invalid_lifecycle(&mut self) -> RequestReportError {
        self.latch_report_error(RequestReportError::InvalidLifecycle);
        RequestReportError::InvalidLifecycle
    }

    /// Arm producer-owned evidence that no model payload exists yet.
    /// Re-entry never erases a previous observation, including across fallback.
    pub fn begin_response_capture(&mut self) -> Result<(), RequestReportError> {
        if self.completion_started {
            return Err(self.invalid_lifecycle());
        }
        if self.response_capture_witness.is_none() {
            if !matches!(self.response, ReportPayload::Unresolved) {
                return Err(self.invalid_lifecycle());
            }
            self.response_capture_witness = Some(ResponseCaptureWitness::OpenEmpty);
        }
        Ok(())
    }

    /// Record actual model payload production before fallible capture or a wait.
    /// This does not announce native response settlement.
    pub fn mark_response_produced(&mut self) -> Result<(), RequestReportError> {
        self.capture_parts().1.mark_produced()
    }

    /// Borrow the original exchange, witness and bounded parser independently.
    /// The exclusive pending borrow keeps the copied lifecycle flags stable.
    // The tuple is the disjoint-borrow seam: each element borrows a different
    // report field, so naming it would only move the same list one level out.
    #[allow(clippy::type_complexity)]
    pub fn capture_parts(
        &mut self,
    ) -> (
        Option<&mut RawRequestExchange>,
        ResponseCaptureObservation<'_>,
        &mut Option<PendingResponseProjection>,
        &mut Option<Box<dyn PartialReduction>>,
    ) {
        let exchange = match &mut self.exchange {
            ReportPayload::Captured(exchange) => Some(exchange),
            _ => None,
        };
        let observation = ResponseCaptureObservation {
            witness: &mut self.response_capture_witness,
            report_error: &mut self.report_error,
            raw_omitted: &mut self.raw_omitted,
            is_absent: matches!(self.response, ReportPayload::ProvenAbsent(_)),
            completion_started: self.completion_started,
        };
        (
            exchange,
            observation,
            &mut self.response_projection,
            &mut self.partial_reduction,
        )
    }

    /// Finalize explicit open-empty evidence only after the producer future ends.
    /// Unknown or observed-but-uncaptured output stays unresolved, never absent.
    /// No observer, clock, count work, or IO participates in this transition.
    pub fn finalize_open_response_capture(
        &mut self,
        reason: PayloadAbsenceReason,
    ) -> Result<(), RequestReportError> {
        if !self.demand.response_capture || !matches!(self.response, ReportPayload::Unresolved) {
            return Ok(());
        }
        if !matches!(
            reason,
            PayloadAbsenceReason::NoResponseProduced | PayloadAbsenceReason::CanceledWithoutPayload
        ) {
            return Err(self.invalid_lifecycle());
        }
        if self.response_capture_witness == Some(ResponseCaptureWitness::OpenEmpty) {
            self.prove_response_absent(reason)?;
        }
        Ok(())
    }

    /// Inspect exchange presence without overwriting its provenance.
    pub fn exchange(&self) -> &ReportPayload<RawRequestExchange> {
        &self.exchange
    }

    /// Inspect response presence without overwriting its provenance.
    pub fn response(&self) -> &ReportPayload<ReportResponseCapture> {
        &self.response
    }

    /// Mutate an already-captured exchange without changing its presence proof.
    pub fn exchange_mut(&mut self) -> Option<&mut RawRequestExchange> {
        match &mut self.exchange {
            ReportPayload::Captured(exchange) => Some(exchange),
            _ => None,
        }
    }

    /// Mutate already-captured response output without changing its presence proof.
    pub fn response_mut(&mut self) -> Option<&mut ReportResponseCapture> {
        match &mut self.response {
            ReportPayload::Captured(response) => Some(response),
            _ => None,
        }
    }

    /// Capture the authorized original exchange exactly once.
    pub fn capture_exchange(
        &mut self,
        exchange: RawRequestExchange,
    ) -> Result<(), RequestReportError> {
        if self.completion_started || !matches!(self.exchange, ReportPayload::Unresolved) {
            return Err(self.invalid_lifecycle());
        }
        self.exchange = ReportPayload::Captured(exchange);
        Ok(())
    }

    /// Capture authorized response output exactly once.
    pub fn capture_response(
        &mut self,
        mut response: ReportResponseCapture,
    ) -> Result<(), RequestReportError> {
        self.mark_response_produced()?;
        if !matches!(self.response, ReportPayload::Unresolved) {
            return Err(self.invalid_lifecycle());
        }
        // Ordered raw items are continuation-only data. The outcome carries
        // them to the session commit; reports retain the singular projection.
        response.model_response.assistant_raw_messages = None;
        self.response = ReportPayload::Captured(response);
        Ok(())
    }

    /// Record owner-proven exchange absence, never an inferred missing value.
    pub fn prove_exchange_absent(
        &mut self,
        reason: PayloadAbsenceReason,
    ) -> Result<(), RequestReportError> {
        if self.completion_started || reason == PayloadAbsenceReason::NoResponseProduced {
            return Err(self.invalid_lifecycle());
        }
        match &self.exchange {
            ReportPayload::Unresolved => self.exchange = ReportPayload::ProvenAbsent(reason),
            ReportPayload::ProvenAbsent(original) if *original == reason => {}
            _ => return Err(self.invalid_lifecycle()),
        }
        Ok(())
    }

    /// Record owner-proven response absence without a received-response witness.
    pub fn prove_response_absent(
        &mut self,
        reason: PayloadAbsenceReason,
    ) -> Result<(), RequestReportError> {
        if self.completion_started
            || reason == PayloadAbsenceReason::NoExchangeProduced
            || self.response_capture_witness == Some(ResponseCaptureWitness::Produced)
        {
            return Err(self.invalid_lifecycle());
        }
        match &self.response {
            ReportPayload::Unresolved => self.response = ReportPayload::ProvenAbsent(reason),
            ReportPayload::ProvenAbsent(original) if *original == reason => {}
            _ => return Err(self.invalid_lifecycle()),
        }
        Ok(())
    }

    /// Freeze original terminal authority; identical repeated freezes are harmless.
    pub fn freeze_settlement(
        &mut self,
        settlement: OperationSettlement,
    ) -> Result<(), RequestReportError> {
        if self
            .settlement
            .is_some_and(|original| original != settlement)
        {
            return Err(self.invalid_lifecycle());
        }
        self.settlement = Some(settlement);
        Ok(())
    }

    /// Freeze a classification of original producer evidence, never missing data.
    pub fn freeze_control(
        &mut self,
        original_error: Option<&crate::model::exchange::measure::ErrorDetails>,
    ) -> Result<(), RequestReportError> {
        let control = OperationControlFacts {
            context_overflow: original_error.is_some_and(|error| {
                (self.control_policy.classify_context_overflow)(
                    Some(error.message.as_str()),
                    &self.control_policy.context_overflow_substrings,
                )
            }),
        };
        if self.control.is_some_and(|original| original != control) {
            return Err(self.invalid_lifecycle());
        }
        self.control = Some(control);
        Ok(())
    }

    /// Logical retained payload estimate; shared allocations may be counted twice.
    /// This is telemetry, not an enforced memory quota.
    pub fn retained_bytes(&self) -> usize {
        crate::request_execution::measure::pending_report_retained_bytes(self)
    }
}

/// Whether requested client computation completed, preserving best-effort absence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CountReceipt {
    /// No client computation requested.
    NotRequested,
    /// Requested computation ran successfully.
    Processed,
}

/// Native row disposition actually completed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IngestReceipt {
    /// No row requested.
    NotRequested,
    /// A complete authoritative row was snapshotted.
    Snapshotted,
    /// A complete authoritative row was moved.
    Consumed,
}

/// Payload obligation actually completed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PayloadReceipt {
    /// No payload requested.
    NotRequested,
    /// The requested payload was captured.
    Captured,
    /// Its actual owner proved absence without satisfying a response witness.
    ObservedAbsent(PayloadAbsenceReason),
}

/// Demand-aware completion proof for one accepted identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReportCompletionReceipt {
    /// Accepted request identity.
    pub uuid: Uuid,
    /// Client computation disposition.
    pub counts: CountReceipt,
    /// Native row disposition.
    pub ingest: IngestReceipt,
    /// Raw exchange disposition.
    pub raw_exchange: PayloadReceipt,
    /// Response capture disposition.
    pub response_capture: PayloadReceipt,
}

/// Fully reconciled report; execution credit is independent of this delivery.
#[derive(Debug)]
pub struct ReadyRequestReport {
    /// Accepted request identity.
    pub uuid: Uuid,
    /// Frozen original operation terminal.
    pub settlement: OperationSettlement,
    /// Same frozen classification delivered on the operation path.
    pub control: OperationControlFacts,
    /// Requested authoritative row; intentionally absent in aggregate-only mode.
    pub ingest: Option<RecordIngest>,
    /// Authorized requested raw exchange.
    pub exchange: Option<RawRequestExchange>,
    /// Requested response output.
    pub response: Option<ReportResponseCapture>,
    /// Exact completed obligations.
    pub receipt: ReportCompletionReceipt,
}

impl ReadyRequestReport {
    /// Logical retained payload estimate, not an allocation limit.
    pub fn retained_bytes(&self) -> usize {
        crate::request_execution::measure::ready_report_retained_bytes(self)
    }
}

/// A processing/lifecycle failure, never an inference/provider classification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RequestReportError {
    /// The owned client computation failed.
    TokenCounts(crate::request_execution::token_accounting::TokenCountProcessingError),
    /// A requested native row was unavailable.
    MissingRequestedIngest,
    /// A requested raw exchange was unavailable.
    MissingRequestedExchange,
    /// A requested response capture was unavailable.
    MissingRequestedResponse,
    /// The tracked report task panicked; diagnostic payload is deliberately absent.
    TaskPanicked,
    /// The configured receiver or its acceptance acknowledgement closed.
    DeliveryClosed,
    /// Admission, freeze or finalization order was invalid.
    InvalidLifecycle,
}

impl fmt::Display for RequestReportError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::TokenCounts(_) => "request report token processing failed",
            Self::MissingRequestedIngest => "request report missing requested ingest",
            Self::MissingRequestedExchange => "request report missing requested exchange",
            Self::MissingRequestedResponse => "request report missing requested response",
            Self::TaskPanicked => "request report task panicked",
            Self::DeliveryClosed => "request report delivery closed",
            Self::InvalidLifecycle => "request report lifecycle is invalid",
        })
    }
}

impl std::error::Error for RequestReportError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::TokenCounts(error) => Some(error),
            _ => None,
        }
    }
}

/// Run-owned receiver delivery with an acceptance receipt, not a disk flush.
#[derive(Debug)]
pub struct RequestReportDelivery {
    /// Identity retained even on processing failure.
    pub uuid: Uuid,
    /// Complete report or explicit processing failure.
    pub result: Result<ReadyRequestReport, RequestReportError>,
    /// Acknowledges capture/ordinary-writer enqueue, not disk IO.
    pub accepted: tokio::sync::oneshot::Sender<Result<ReportCompletionReceipt, RequestReportError>>,
}

/// Owned report intake implemented by the capture composition layer.
///
/// A processor destination can share its ordered intake with issue envelopes
/// without exposing capture-specific messages to request execution.
pub trait RequestReportDestination: Send + Sync {
    /// Transfer the original delivery, returning custody if intake is closed.
    /// Returning the owned envelope avoids allocating merely to report rejection.
    #[allow(clippy::result_large_err)]
    fn deliver(&self, delivery: RequestReportDelivery) -> Result<(), RequestReportDelivery>;

    /// Accept the sealed observer's owned records on the same ordered intake.
    /// Unsupported destinations fail rather than silently dropping retained rows.
    fn transfer_records(&self, _records: Vec<(Uuid, RecordIngest)>) -> Result<()> {
        Err(anyhow!(
            "report destination does not accept sealed observer records"
        ))
    }
}

impl RequestReportDestination for tokio::sync::mpsc::UnboundedSender<RequestReportDelivery> {
    fn deliver(&self, delivery: RequestReportDelivery) -> Result<(), RequestReportDelivery> {
        self.send(delivery).map_err(|error| error.0)
    }
}

/// Coordinator-known facts registered by a worker-local metrics observer.
///
/// `metadata` excludes `phase`, `session_num`, `has_credit_timestamp`, and the
/// global `request_index`; the coordinator adds them after joining drained
/// records by UUID.
#[derive(Clone, Debug)]
pub struct MeasuredContext {
    /// Active materialization phase, separate from post-join metric labels.
    pub credit_phase: crate::model::exchange::credit::CreditPhase,
    /// Arrival timestamp in nanoseconds relative to the run origin.
    pub arrival_ns: i64,
    /// Coordinator-known input length forwarded to the worker's `on_arrival`.
    pub input_length: usize,
    /// Coordinator-known requested output length forwarded to `on_arrival`.
    pub requested_output_length: usize,
    /// Issue-time request metadata (turn index, conversation, correlation,
    /// dimensions, audio duration); no `request_index`/`phase`/`session_num`.
    pub metadata: RequestMetricMetadata,
    /// Resolved reporting demand; the operation path does not await this work.
    pub report: ReportDemand,
    /// Existing runtime-resolved overflow classification policy.
    pub control_policy: OperationControlPolicy,
}

/// Frozen operation delivery, independent of client report work.
#[derive(Debug)]
pub struct MeasuredOutcome {
    /// Accepted identity, including accepted cancellation and preparation errors.
    pub uuid: Uuid,
    /// Original operation terminal and run-relative timestamp.
    pub settlement: OperationSettlement,
    /// Native count-free observations copied before reconciliation.
    pub observations: Option<crate::model::exchange::dispatch::ObservedRequestScalars>,
    /// Same original producer classification used by the ready report.
    pub control: OperationControlFacts,
    /// Actual operation result; an errored accepted operation is still delivered.
    pub result: Result<DispatchResult>,
}

/// An owned, scheduler-free execution command.
///
/// The scheduling-only [`TurnToSend`] retains an `Rc` session backend so that
/// continuations can be materialized locally. This projection deliberately
/// removes that scheduler state: every remaining field is owned and `Send`, and
/// the endpoint's stable identity is carried by the worker-local prepared
/// binding key in [`PreparedEndpointReference`]. Local backends retain the
/// already-resolved prepared adapter allocation.
///
/// Consumed by HTTP, gRPC, graph, and dry-run execution.
#[derive(Clone)]
pub struct PreparedTurn {
    /// Runtime-owned session identity used for sticky transport affinity.
    pub runtime_session_id: String,
    /// Direct-parent placement identity, separate from materializer and HTTP
    /// session keys. A shared lineage root is never a routing authority.
    pub parent_correlation_id: Option<String>,
    /// Authored SPAWN child placement; roots and FORK children are false.
    pub is_spawn: bool,
    /// DAG branch-scoped Responses continuation identity. Absent on every
    /// non-graph path, whose continuation state keys by the runtime session.
    pub responses_continuation_keys: Option<ResponsesContinuationKeys>,
    /// Transport-ready request fields.
    pub request: Request,
    /// Effective model selected for this turn.
    pub model: String,
    /// Worker-resolved endpoint binding selected during preparation.
    pub endpoint: PreparedEndpointBinding,
    /// Whether the request came from the endpoint-aware dataset seam.
    pub endpoint_aware: bool,
    /// Whether this session's context permits using live server-side Responses history.
    pub allows_response_chaining: bool,
    /// Content retention/cache/diagnostic policy fixed by materialization.
    pub data_policy: TurnDataPolicy,
    /// Present when the issuer routed this credit WITHOUT materializing its
    /// body. Every body-bearing field above is then a placeholder and the
    /// receiving worker rebuilds the request from the resident dataset, the way
    /// Python's `Credit` carries ids and lets the worker build the request.
    pub deferred: Option<CreditIdentity>,
}

/// Branch-scoped Responses continuation identity for DAG-lowered graph nodes.
///
/// Continuation state is keyed per branch (the oracle's per-branch
/// `x_correlation_id` scope), not per trace: sibling FORK branches must each
/// find the parent's chain head. A FORK branch whose own key is empty reads
/// the parent branch's key WITHOUT consuming it — oracle
/// `session_manager.seed_from_parent` copies `previous_response_id` into each
/// child, so every sibling chains the parent.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResponsesContinuationKeys {
    /// This branch's own continuation-state key.
    pub session: String,
    /// The FORK parent branch's key, consulted only when `session` has no
    /// entry. Present only on nodes entered via a FORK branch.
    pub fork_parent: Option<String>,
}

/// One worker-local gRPC dispatch prepared atomically by its endpoint.
///
/// The endpoint-owned response sequence may be neither `Clone` nor `Send`, so
/// this carrier is created only after the execution worker receives a deferred
/// turn and is consumed on that same worker.
pub struct PreparedGrpcDispatch {
    turn: PreparedTurn,
    operation: crate::endpoints::PreparedGrpcOperation,
}

impl PreparedGrpcDispatch {
    /// Pair a scheduler-free turn with the gRPC operation prepared for its UUID.
    pub fn new(turn: PreparedTurn, operation: crate::endpoints::PreparedGrpcOperation) -> Self {
        Self { turn, operation }
    }

    /// Borrow the turn whose request identity was used during preparation.
    pub const fn turn(&self) -> &PreparedTurn {
        &self.turn
    }

    /// Consume the carrier at the worker-local runtime composition seam.
    pub fn into_parts(self) -> (PreparedTurn, crate::endpoints::PreparedGrpcOperation) {
        (self.turn, self.operation)
    }
}

fn redacted_identifier(_: &str) -> &'static str {
    "<redacted>"
}

fn redacted_optional_identifier(value: Option<&str>) -> Option<&'static str> {
    value.map(|_| "<redacted>")
}

impl fmt::Debug for PreparedTurn {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PreparedTurn")
            .field(
                "runtime_session_id",
                &redacted_identifier(&self.runtime_session_id),
            )
            .field(
                "parent_correlation_id",
                &redacted_optional_identifier(self.parent_correlation_id.as_deref()),
            )
            .field("is_spawn", &self.is_spawn)
            .field("request", &self.request)
            .field("model", &self.model)
            .field("endpoint", &self.endpoint)
            .field("endpoint_aware", &self.endpoint_aware)
            .field("allows_response_chaining", &self.allows_response_chaining)
            .field("data_policy", &self.data_policy)
            .finish()
    }
}

#[cfg(test)]
mod prepared_turn_debug_tests {
    use super::*;

    fn prepared_turn(parent: Option<&str>) -> PreparedTurn {
        use crate::model::exchange::credit::{PreparedEndpointReference, TurnDataPolicy};
        PreparedTurn {
            runtime_session_id: "runtime-secret".into(),
            parent_correlation_id: parent.map(str::to_owned),
            is_spawn: false,
            responses_continuation_keys: None,
            request: Request {
                uuid: uuid::Uuid::nil(),
                input_length: 1,
                max_output_tokens: 1,
                prompt_text: None,
                body: None,
                headers: Default::default(),
                parameters: Default::default(),
                endpoint_path: None,
                streaming: false,
                x_correlation_id: None,
                is_final_turn: true,
                response_capture: crate::model::exchange::transport::ResponseCapture::Auto,
                cancel_after_ns: None,
                url_index: None,
                image_count: None,
                num_choices: None,
                recorded_api_time_ns: None,
                recorded_ttft_ns: None,
                current_turn_boundary: None,
                asks_for_one_token: false,
            },
            model: "model".into(),
            endpoint: PreparedEndpointBinding::Prepared(PreparedEndpointReference {
                key: crate::model::exchange::endpoint_models::EndpointKey::from_index(0),
                endpoint_id: crate::registry::registry_id::RegistryId::new("chat").unwrap(),
            }),
            endpoint_aware: false,
            allows_response_chaining: false,
            data_policy: TurnDataPolicy::ordinary(),
            deferred: None,
        }
    }

    #[test]
    fn identifiers_have_exact_redacted_shapes() {
        assert_eq!(redacted_identifier("runtime-secret"), "<redacted>");
        assert_eq!(redacted_optional_identifier(None), None);
        assert_eq!(
            redacted_optional_identifier(Some("parent-secret")),
            Some("<redacted>")
        );
        assert!(!redacted_identifier("runtime-secret").contains("runtime-secret"));
        assert!(
            !redacted_optional_identifier(Some("parent-secret"))
                .unwrap()
                .contains("parent-secret")
        );
    }

    #[test]
    fn debug_wiring_omits_runtime_and_parent_canaries() {
        let turn = prepared_turn(Some("parent-secret"));
        let debug = format!("{turn:?}");
        assert!(!debug.contains("runtime-secret"), "{debug}");
        assert!(!debug.contains("parent-secret"), "{debug}");
        assert!(
            debug.contains("runtime_session_id: \"<redacted>\""),
            "{debug}"
        );
        assert!(
            debug.contains("parent_correlation_id: Some(\"<redacted>\")"),
            "{debug}"
        );
        let absent = format!("{:?}", prepared_turn(None));
        assert!(absent.contains("parent_correlation_id: None"), "{absent}");
    }
}

/// Endpoint selection retained by one scheduler-free execution command.
#[derive(Clone)]
pub enum PreparedEndpointBinding {
    /// Protocol-v2 worker-local prepared binding.
    Prepared(PreparedEndpointReference),
}

impl fmt::Debug for PreparedEndpointBinding {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Prepared(reference) => formatter
                .debug_tuple("PreparedEndpointBinding")
                .field(reference)
                .finish(),
        }
    }
}

impl PreparedTurn {
    /// Remove scheduler-local session state and build one owned execution command.
    pub fn from_turn(turn: TurnToSend, model: &str) -> Self {
        let is_final_turn = turn.is_final_turn();
        let asks_for_one_token = turn.asks_for_one_token();
        let allows_response_chaining = turn.session.backend.allows_response_chaining();
        let runtime_session_id = turn.x_correlation_id.clone();
        let deferred = turn.deferred_body.then(|| CreditIdentity {
            cache_bust: turn.cache_bust.clone(),
            conversation_id: turn.conversation_id.clone(),
            x_correlation_id: turn.x_correlation_id.clone(),
            turn_index: turn.turn_index,
            num_turns: turn.num_turns,
        });
        // A deferred credit has no body yet; the worker's materialization sets
        // this from what it actually builds.
        let endpoint_aware = turn.request_body.is_some();
        let data_policy = turn.data_policy;
        let model = turn
            .effective_model
            .clone()
            .unwrap_or_else(|| model.to_string());
        let endpoint = match turn.endpoint {
            TurnEndpoint::Prepared(reference) => PreparedEndpointBinding::Prepared(reference),
        };
        Self {
            runtime_session_id,
            parent_correlation_id: turn.parent_correlation_id,
            is_spawn: turn.is_spawn,
            responses_continuation_keys: None,
            request: Request {
                uuid: turn.uuid,
                input_length: turn.input_length,
                max_output_tokens: turn.max_output_tokens,
                prompt_text: None,
                body: turn.request_body,
                headers: turn.request_headers,
                parameters: turn.request_parameters,
                endpoint_path: turn.endpoint_path,
                streaming: turn.streaming,
                x_correlation_id: Some(turn.request_correlation_id),
                is_final_turn,
                response_capture: turn.response_capture,
                cancel_after_ns: turn.cancel_after_ns,
                url_index: turn.url_index,
                image_count: turn.image_count,
                num_choices: turn.num_choices,
                recorded_api_time_ns: None,
                recorded_ttft_ns: None,
                current_turn_boundary: turn.current_turn_boundary,
                asks_for_one_token,
            },
            model,
            endpoint,
            endpoint_aware,
            allows_response_chaining,
            data_policy,
            deferred,
        }
    }
}

/// One worker's out-of-band report about a credit the issuer sent it.
///
/// The Rust counterpart of Python's `WorkerToRouterMessage`. `--dispatch
/// centralized` sends a credit to a worker and returns; the worker owns the
/// whole round-trip and reports back on the placement's single shared return
/// stream, tagged by `uuid` because the reports of every in-flight credit are
/// interleaved on it. Per-credit ordering is preserved by that stream, so
/// `FirstToken` still precedes `CreditReturn`.
pub struct WorkerCreditReport {
    /// Request this report belongs to.
    pub uuid: Uuid,
    /// Index of the reporting worker within its placement.
    ///
    /// Echoed back because a returned credit has to release the in-flight depth
    /// of the worker that held it, and the coordinator deliberately keeps no
    /// per-request routing table to look that up in.
    pub worker: usize,
    /// What the worker observed.
    pub kind: CreditReportKind,
    /// Whether the worker delivered this report or local recovery made it.
    pub origin: CreditReportOrigin,
}

/// Who produced a credit report: the worker holding the credit, or local
/// recovery after that worker's loss or abandonment.
///
/// Provenance only. Settlement policy is identical for both origins; a
/// synthetic return is never a worker acknowledgement.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CreditReportOrigin {
    /// The worker that held the credit sent this report.
    #[default]
    Worker,
    /// Local worker-loss or abandoned-task recovery synthesized this report.
    SyntheticRecovery,
}

/// The kinds of report a worker sends back about a credit.
pub enum CreditReportKind {
    /// First token observed, in nanoseconds since dispatch start. Releases the
    /// issuer's prefill slot while the request keeps decoding.
    FirstToken(i64),
    /// The credit is returned: terminal outcome, always the last report for a
    /// given `uuid`. Returning it is what releases the issuer's admission slot
    /// and the worker's in-flight depth.
    CreditReturn(Box<MeasuredOutcome>),
    /// Release accepted credit exactly once when execution projection cannot be
    /// delivered honestly. This is a fatal lifecycle failure, not a provider
    /// outcome; the backend retains the actual operation/report obligation.
    ExecutionDeliveryFailed(RequestReportError),
}

/// One admitted execution thread in stable placement-index order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExecutionWorker {
    /// Actual execution thread name, also used to name its paired processor.
    pub thread_name: String,
    /// Record identity stamped by this execution worker, when configured.
    pub record_label: Option<std::sync::Arc<str>>,
}

/// Pluggable execution placement behind the one logical turn dispatcher.
///
/// Implementations may execute on the caller's reactor, a thread-per-core
/// local pool, or a remote transport such as ZMQ. Scheduling, phase policy,
/// admission, adaptive control, and record capture remain above this seam and
/// therefore do not change when execution placement changes.
#[async_trait(?Send)]
pub trait RequestExecutor {
    /// Admitted execution threads in the same index space as report destinations.
    /// Co-located and virtual placements have no sibling processor topology.
    fn execution_workers(&self) -> &[ExecutionWorker] {
        &[]
    }

    /// Whether this placement ever paused admission at its report-tail budget.
    /// The final report uses this to distinguish recorder-conditioned throughput
    /// from an unthrottled run. Placements without that ledger return false.
    fn report_tail_throttled(&self) -> bool {
        false
    }

    /// Release worker-local transport state for a settled session.
    /// Placements without session-owned resources keep the no-op default.
    fn close_session(&self, _session_id: &str) {}

    /// Set the shared run origin after backend startup and before dispatch.
    fn set_run_origin(&self, start_ns: i64) -> Result<()>;

    /// Whether endpoint-normalized response frames can cross this placement.
    fn supports_response_streaming(&self) -> bool {
        false
    }

    /// Whether this transport reports the captured client HTTP start through
    /// `dispatch_collect_streaming_with_start` before sending. Default false.
    fn supports_transport_start(&self) -> bool {
        false
    }

    /// Resolve labels using the same endpoint/model selection as execution.
    fn inference_dimensions(&self, turn: &TurnToSend) -> ModelEndpoint;

    /// Configure worker-local metric accumulation.
    ///
    /// Called once after [`set_run_origin`](Self::set_run_origin) and before any
    /// [`execute_measured`](Self::execute_measured). Builds one
    /// [`aiperf_results::metrics::observer::NativeMetricsObserver`] per execution worker from the
    /// single resolved [`MetricsConfig`] so every worker accumulator shares an
    /// identical configuration. Backends that do not support worker-local
    /// measurement reject the call.
    fn configure_measurement(
        &self,
        _config: MetricsConfig,
        _origin_ns: i64,
        _reports: tokio::sync::mpsc::UnboundedSender<RequestReportDelivery>,
    ) -> Result<()> {
        Err(anyhow!(
            "selected HTTP execution placement does not support worker-local measurement"
        ))
    }

    /// Configure one distinct report destination per execution worker.
    ///
    /// The destinations are indexed by stable placement worker index, including
    /// reports recovered after worker loss. Unsupported placements fail before
    /// admission rather than falling back to a shared destination.
    fn configure_worker_measurement(
        &self,
        _config: MetricsConfig,
        _origin_ns: i64,
        _reports: Vec<std::sync::Arc<dyn RequestReportDestination>>,
    ) -> Result<()> {
        Err(anyhow!(
            "execution placement does not support per-worker report destinations"
        ))
    }

    /// Execute one prepared request while accumulating its metrics into the
    /// worker-local observer (no per-token replay across the coordinator).
    async fn execute_measured(
        &self,
        _turn: PreparedTurn,
        _context: MeasuredContext,
        _on_first_token: &dyn Fn(i64),
    ) -> Result<MeasuredOutcome> {
        Err(anyhow!(
            "selected HTTP execution placement does not support worker-local measurement"
        ))
    }

    /// Execute one scheduled turn while it still retains its session binding.
    ///
    /// Most transports reduce the turn to the scheduler-free command at this
    /// seam. Byte-native gRPC implementations override it so endpoint-owned
    /// operation materialization happens before that binding is discarded.
    async fn execute_turn_measured(
        &self,
        turn: TurnToSend,
        model: &str,
        context: MeasuredContext,
        on_first_token: &dyn Fn(i64),
    ) -> Result<MeasuredOutcome> {
        self.execute_measured(
            PreparedTurn::from_turn(turn, model),
            context,
            on_first_token,
        )
        .await
    }

    /// Scheduled-turn execution with the captured client HTTP-start
    /// observation.
    async fn execute_turn_measured_with_start(
        &self,
        turn: TurnToSend,
        model: &str,
        context: MeasuredContext,
        on_first_token: &dyn Fn(i64),
        _on_transport_start: &dyn Fn(i64),
    ) -> Result<MeasuredOutcome> {
        self.execute_turn_measured(turn, model, context, on_first_token)
            .await
    }

    /// Whether response accounting has begun on the owning execution worker.
    /// Co-located measured sinks expose their observer's settlement witness.
    fn is_response_settled(&self, uuid: Uuid) -> bool;

    /// Execute a scheduled turn while retaining an endpoint-owned cancellation
    /// operation until its cleanup reaches terminal. Accepted cancellation is
    /// returned with its frozen measured terminal.
    async fn execute_turn_measured_cancellable(
        &self,
        turn: TurnToSend,
        model: &str,
        context: MeasuredContext,
        on_first_token: &dyn Fn(i64),
        cancellation: CancellationToken,
    ) -> Result<MeasuredOutcome>;

    /// Cancellable scheduled-turn execution with the captured client HTTP-start
    /// observation.
    async fn execute_turn_measured_cancellable_with_start(
        &self,
        turn: TurnToSend,
        model: &str,
        context: MeasuredContext,
        on_first_token: &dyn Fn(i64),
        _on_transport_start: &dyn Fn(i64),
        cancellation: CancellationToken,
    ) -> Result<MeasuredOutcome> {
        self.execute_turn_measured_cancellable(turn, model, context, on_first_token, cancellation)
            .await
    }

    /// Execute one endpoint-materialized byte-native gRPC operation.
    ///
    /// The default is deliberately fail-closed: reducing a gRPC operation to
    /// an HTTP-compatible body would violate the endpoint's wire contract.
    async fn execute_prepared_grpc_measured(
        &self,
        _dispatch: PreparedGrpcDispatch,
        _context: MeasuredContext,
        _on_first_token: &dyn Fn(i64),
    ) -> Result<MeasuredOutcome> {
        Err(anyhow!(
            "selected execution placement does not support prepared gRPC operations"
        ))
    }

    /// Execute a prepared byte-native gRPC operation through endpoint-owned
    /// cleanup when scheduled cancellation fires.
    async fn execute_prepared_grpc_measured_cancellable(
        &self,
        dispatch: PreparedGrpcDispatch,
        context: MeasuredContext,
        on_first_token: &dyn Fn(i64),
        cancellation: CancellationToken,
    ) -> Result<MeasuredOutcome> {
        let _ = (dispatch, context, on_first_token, cancellation);
        Err(anyhow!(
            "selected execution placement does not support cancellable prepared gRPC operations"
        ))
    }

    /// Worker-local measured execution with live response-frame forwarding.
    async fn execute_measured_streaming(
        &self,
        _turn: PreparedTurn,
        _context: MeasuredContext,
        _on_first_token: &dyn Fn(i64),
        _responses: &dyn TurnResponseObserver,
    ) -> Result<MeasuredOutcome> {
        Err(anyhow!(
            "selected HTTP execution placement does not support worker-local measurement"
        ))
    }

    /// Stream a measured response while the owning worker arbitrates cancellation.
    async fn execute_measured_streaming_cancellable(
        &self,
        turn: PreparedTurn,
        context: MeasuredContext,
        on_first_token: &dyn Fn(i64),
        responses: &dyn TurnResponseObserver,
        cancellation: CancellationToken,
    ) -> Result<MeasuredOutcome>;

    /// This placement's own [`CreditTransport`], when it routes credits
    /// across execution workers it owns.
    ///
    /// `None` is an unsupported placement for the centralized credit protocol,
    /// not a co-located one the runtime completes later: this trait exposes no
    /// credit routing or report tail of its own, so no transport can be
    /// synthesized over it. Composition records that as a labelled fault and
    /// every operation fails closed; a receiver that sees the report stream
    /// end must consult [`CreditTransport::transport_fault`] rather than treat
    /// it as a completed stream.
    fn credit_transport(self: std::rc::Rc<Self>) -> Option<std::rc::Rc<dyn CreditTransport>> {
        None
    }

    /// Execute one prepared request through endpoint-owned cancellation.
    ///
    /// Accepted cancellation is returned as a measured terminal. The owning
    /// backend retains the task and its report obligation if the waiter drops.
    async fn execute_measured_cancellable(
        &self,
        turn: PreparedTurn,
        context: MeasuredContext,
        on_first_token: &dyn Fn(i64),
        cancellation: CancellationToken,
    ) -> Result<MeasuredOutcome>;

    /// Execute with the captured client HTTP-start observation. Placements that
    /// cannot observe it keep the no-start default.
    async fn execute_measured_with_start(
        &self,
        turn: PreparedTurn,
        context: MeasuredContext,
        on_first_token: &dyn Fn(i64),
        _on_transport_start: &dyn Fn(i64),
    ) -> Result<MeasuredOutcome> {
        self.execute_measured(turn, context, on_first_token).await
    }

    /// Cancellable execution with the captured client HTTP-start observation.
    async fn execute_measured_cancellable_with_start(
        &self,
        turn: PreparedTurn,
        context: MeasuredContext,
        on_first_token: &dyn Fn(i64),
        _on_transport_start: &dyn Fn(i64),
        cancellation: CancellationToken,
    ) -> Result<MeasuredOutcome> {
        self.execute_measured_cancellable(turn, context, on_first_token, cancellation)
            .await
    }

    /// Streaming execution with the captured client HTTP-start observation.
    async fn execute_measured_streaming_with_start(
        &self,
        turn: PreparedTurn,
        context: MeasuredContext,
        on_first_token: &dyn Fn(i64),
        responses: &dyn TurnResponseObserver,
        _on_transport_start: &dyn Fn(i64),
    ) -> Result<MeasuredOutcome> {
        self.execute_measured_streaming(turn, context, on_first_token, responses)
            .await
    }

    /// Cancellable streaming execution with the captured client HTTP-start
    /// observation.
    async fn execute_measured_streaming_cancellable_with_start(
        &self,
        turn: PreparedTurn,
        context: MeasuredContext,
        on_first_token: &dyn Fn(i64),
        responses: &dyn TurnResponseObserver,
        _on_transport_start: &dyn Fn(i64),
        cancellation: CancellationToken,
    ) -> Result<MeasuredOutcome> {
        self.execute_measured_streaming_cancellable(
            turn,
            context,
            on_first_token,
            responses,
            cancellation,
        )
        .await
    }

    /// Wait for the stable currently accepted cohort without sealing producers.
    async fn finish_reports(&self) -> Result<()>;

    /// Stop admission, settle operations, perform report-producing cleanup,
    /// seal the final cohort, and await all report acceptance receipts.
    async fn seal_reports(&self) -> Result<()>;

    /// Drain every worker observer into flat `(uuid, record)` pairs after all
    /// dispatched turns reach terminal.
    ///
    /// Each record carries the worker's dense-local `request_index`; the
    /// coordinator reassigns the global dispatch ordinal and rewrites `admit_ns`
    /// during its uuid-join, then re-ingests in dispatch order. The owning
    /// backend rejects extraction before its final sealed report barrier.
    fn drain_records(&self, _end_ns: i64) -> Result<Vec<(Uuid, RecordIngest)>> {
        Err(anyhow!(
            "selected execution placement does not support sealed record extraction"
        ))
    }

    /// Move each sealed observer directly into its paired report destination.
    /// Execution workers remain alive until transfer completes; no records are
    /// returned through the coordinator. Unsupported placements fail closed.
    fn transfer_records(&self, _end_ns: i64) -> Result<()> {
        Err(anyhow!(
            "execution placement does not support paired observer transfer"
        ))
    }

    /// Drain backend-owned execution resources after all dispatched turns have
    /// reached terminal. In-process direct execution owns no extra resources;
    /// thread pools and remote clients override this lifecycle hook.
    async fn shutdown(&self) -> Result<()> {
        Ok(())
    }
}

/// Object-safe [`PreparedTurn`] dispatch used by graph workers.
///
/// The trait is `#[async_trait(?Send)]` because each graph worker owns its sink
/// in `Rc`/`RefCell` on a thread-local `LocalSet`.
#[async_trait(?Send)]
pub trait Dispatcher {
    /// Reconcile producer capture after the inner future ends or is dropped.
    /// Overrides preserve transport-owned partials and apply retention/redaction;
    /// reporting errors must not replace the genuine operation result.
    fn finalize_dispatch_report(
        &self,
        report: &mut PendingRequestReport,
        settlement: OperationSettlement,
    ) -> Result<(), RequestReportError> {
        let reason = if settlement.terminal
            == crate::model::exchange::dispatch::ReplayTerminalStatus::Canceled
        {
            PayloadAbsenceReason::CanceledWithoutPayload
        } else {
            PayloadAbsenceReason::NoResponseProduced
        };
        report.finalize_open_response_capture(reason)
    }

    /// Execute one owned scheduler-free command, retaining its terminal
    /// response facts, and invoke `on_first_token` once with TTFT in nanoseconds.
    async fn dispatch_collect(
        &self,
        turn: PreparedTurn,
        observer: &dyn RequestObserver,
        on_first_token: &dyn Fn(i64),
        report: &mut PendingRequestReport,
    ) -> Result<DispatchResult>;

    /// The same operation with optional live endpoint-normalized response frames.
    async fn dispatch_collect_streaming(
        &self,
        turn: PreparedTurn,
        observer: &dyn RequestObserver,
        on_first_token: &dyn Fn(i64),
        responses: Option<&dyn TurnResponseObserver>,
        report: &mut PendingRequestReport,
    ) -> Result<DispatchResult> {
        if responses.is_some() {
            return Err(anyhow!(
                "selected transport does not support response streaming"
            ));
        }
        self.dispatch_collect(turn, observer, on_first_token, report)
            .await
    }

    /// Execute one command while observing the captured client HTTP start
    /// before the request is sent. Transports that cannot observe it keep the
    /// no-start default.
    async fn dispatch_collect_streaming_with_start(
        &self,
        turn: PreparedTurn,
        observer: &dyn RequestObserver,
        on_first_token: &dyn Fn(i64),
        _on_transport_start: &dyn Fn(i64),
        responses: Option<&dyn TurnResponseObserver>,
        report: &mut PendingRequestReport,
    ) -> Result<DispatchResult> {
        self.dispatch_collect_streaming(turn, observer, on_first_token, responses, report)
            .await
    }

    /// Resolve report dimensions using the same endpoint selection as dispatch.
    fn inference_dimensions(&self, request: &Request) -> ModelEndpoint;

    /// Whether the transport can publish live response frames before terminal
    /// completion.
    fn supports_response_streaming(&self) -> bool {
        false
    }

    /// Whether this transport reports the captured client HTTP start through
    /// `dispatch_collect_streaming_with_start` before sending. Default false.
    fn supports_transport_start(&self) -> bool {
        false
    }

    /// Dispatch one endpoint-materialized opaque gRPC operation.
    ///
    /// The default fails closed so no generic JSON request path can accidentally
    /// reach gRPC.
    async fn dispatch_prepared_grpc_collect(
        &self,
        dispatch: PreparedGrpcDispatch,
        observer: &dyn RequestObserver,
        on_first_token: &dyn Fn(i64),
        report: &mut PendingRequestReport,
    ) -> Result<DispatchResult> {
        let _ = (dispatch, observer, on_first_token, report);
        Err(anyhow!(
            "selected transport does not support prepared gRPC dispatch"
        ))
    }

    /// Keep endpoint-owned cancellation cleanup causal to the operation result.
    async fn dispatch_prepared_grpc_collect_cancellable(
        &self,
        dispatch: PreparedGrpcDispatch,
        observer: &dyn RequestObserver,
        on_first_token: &dyn Fn(i64),
        cancellation: CancellationToken,
        report: &mut PendingRequestReport,
    ) -> Result<DispatchResult> {
        let _ = (dispatch, observer, on_first_token, cancellation, report);
        Err(anyhow!(
            "selected transport does not support cancellable prepared gRPC dispatch"
        ))
    }
}

/// Raw-request operation seam for paced and simulator execution.
#[async_trait(?Send)]
pub trait RawRequestDispatcher: crate::model::exchange::dispatch::RequestSink<Request> {
    /// Resolve dimensions from the actual raw request.
    fn inference_dimensions(&self, request: &Request) -> ModelEndpoint;

    /// Execute without inventing a prepared-turn or generic backend authority.
    async fn dispatch_request(
        &self,
        request: Request,
        observer: &dyn RequestObserver,
        on_first_token: &dyn Fn(i64),
        report: &mut PendingRequestReport,
    ) -> Result<DispatchResult>;
}

#[cfg(test)]
mod tests;
